
/// Put at the end of a version's main.rs by tools/bench/suite.py, which leaves out the parts between
/// `//? <file>: <text>` and `//? end` where that file of the version doesn't have the text.
///
///   suite cut <jobs> <folder>            make the clips from the music (new versions only)
///   suite run <jobs> <folder> <seconds>  time the jobs, each for at least that long
#[allow(dead_code)]
mod suite {
    use anyhow::{anyhow, bail, ensure, Context, Result};
    use ffmpeg_next::ffi::*;
    use std::ptr::{null, null_mut};
    use std::sync::Mutex;

    /// What the decoders were given, while a clip is cut.
    pub static TAP: Mutex<Option<Vec<Vec<u8>>>> = Mutex::new(None);
    pub fn tap(data: &[u8]) {
        if let Some(t) = TAP.lock().unwrap().as_mut() {
            t.push(data.to_vec());
        }
    }

    /// Cycles outside the kernel where they can be counted, and seconds.
    struct Clock {
        #[cfg(not(windows))]
        counter: i32,
    }
    #[derive(Clone, Copy)]
    struct Spent {
        secs: f64,
        cycles: u64,
    }
    impl Clock {
        fn new() -> Self {
            #[cfg(not(windows))]
            {
                let mut attr = [0u64; 14];
                attr[0] = 112 << 32; // the structure's size; type and event 0 are cycles
                attr[4] = 3; // say for how long it was wanted and for how long it ran, too
                attr[5] = 1 << 5 | 1 << 6; // neither kernel nor hypervisor
                Clock { counter: unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) as i32 } }
            }
            #[cfg(windows)]
            Clock {}
        }
        #[cfg(not(windows))]
        fn count(&self) -> [u64; 3] {
            let mut n = [0u64; 3];
            unsafe { libc::read(self.counter, n.as_mut_ptr().cast(), 24) };
            n
        }
        #[cfg(windows)]
        fn count(&self) -> [u64; 3] {
            [0; 3]
        }
        fn time(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<Spent> {
            let (a, t) = (self.count(), std::time::Instant::now());
            f()?;
            let (secs, b) = (t.elapsed().as_secs_f64(), self.count());
            let [cycles, wanted, ran] = [0, 1, 2].map(|i| b[i] - a[i]);
            // With other counters in its way it only ran for a part, and counted too little.
            Ok(Spent { secs, cycles: if ran > 0 && ran == wanted { cycles } else { 0 } })
        }
        /// The least each of these takes, by turns, for at least `secs` each and three times.
        /// (Twice where one takes over a second.)
        fn race(&self, secs: f64, runs: &mut [&mut dyn FnMut() -> Result<()>]) -> Result<Vec<Spent>> {
            let mut best = vec![Spent { secs: f64::MAX, cycles: u64::MAX }; runs.len()];
            let mut turns = 3;
            let mut turn = 0;
            while turn < turns {
                for n in 0..runs.len() {
                    let i = if turn % 2 == 0 { n } else { runs.len() - 1 - n };
                    let begun = std::time::Instant::now();
                    loop {
                        let s = self.time(runs[i])?;
                        best[i].secs = best[i].secs.min(s.secs);
                        best[i].cycles = best[i].cycles.min(s.cycles);
                        if begun.elapsed().as_secs_f64() >= secs / 3.0 {
                            break;
                        }
                    }
                    if best[i].secs > 1.0 {
                        turns = 2;
                    }
                }
                turn += 1;
            }
            Ok(best)
        }
    }
    #[cfg(not(windows))]
    impl Drop for Clock {
        fn drop(&mut self) {
            unsafe { libc::close(self.counter) };
        }
    }

    /// A checksum of each channel, added up, so that the channels' order doesn't matter.
    struct Sums(Vec<u64>);
    impl Sums {
        fn new(channels: usize) -> Self {
            Sums(vec![0xcbf2_9ce4_8422_2325; channels])
        }
        fn add(&mut self, c: usize, v: u32) {
            self.0[c] = (self.0[c] ^ v as u64).wrapping_mul(0x100_0000_01b3);
        }
        fn all<T: Copy>(&mut self, data: &[T], f: impl Fn(T) -> u32) {
            let n = self.0.len();
            data.iter().enumerate().for_each(|(i, v)| self.add(i % n, f(*v)));
        }
        fn sum(&self) -> u64 {
            self.0.iter().fold(0, |a, v| a.wrapping_add(*v))
        }
    }

    /// FFmpeg's decoder, on one thread, with packets in memory.
    struct Ff {
        id: AVCodecID,
        par: *mut AVCodecParameters,
        packets: Vec<*mut AVPacket>,
    }
    impl Ff {
        /// All packets of a file.
        fn file(path: &str) -> Result<Ff> {
            unsafe {
                let mut f = null_mut();
                let c = std::ffi::CString::new(path)?;
                ensure!(avformat_open_input(&mut f, c.as_ptr(), null(), null_mut()) >= 0, "FFmpeg can't open it");
                ensure!(avformat_find_stream_info(f, null_mut()) >= 0, "FFmpeg finds no stream");
                let s = av_find_best_stream(f, AVMediaType::AVMEDIA_TYPE_AUDIO, -1, -1, null_mut(), 0);
                ensure!(s >= 0, "FFmpeg finds no audio");
                let st = *(*f).streams.add(s as usize);
                let par = avcodec_parameters_alloc();
                avcodec_parameters_copy(par, (*st).codecpar);
                let mut packets = vec![];
                loop {
                    let p = av_packet_alloc();
                    if av_read_frame(f, p) < 0 {
                        break;
                    }
                    if (*p).stream_index == s {
                        packets.push(p);
                    }
                }
                avformat_close_input(&mut f);
                Ok(Ff { id: (*par).codec_id, par, packets })
            }
        }
        fn packets(id: AVCodecID, rate: u32, channels: usize, data: &[Vec<u8>]) -> Ff {
            unsafe {
                let par = avcodec_parameters_alloc();
                (*par).codec_type = AVMediaType::AVMEDIA_TYPE_AUDIO;
                (*par).codec_id = id;
                (*par).sample_rate = rate as i32;
                av_channel_layout_default(&mut (*par).ch_layout, channels as i32);
                let packets = data
                    .iter()
                    .map(|d| {
                        let p = av_packet_alloc();
                        av_new_packet(p, d.len() as i32);
                        std::ptr::copy_nonoverlapping(d.as_ptr(), (*p).data, d.len());
                        p
                    })
                    .collect();
                Ff { id, par, packets }
            }
        }
        /// Decodes everything. Gives the frames of sound, and with `sums` a checksum of them.
        fn decode(&self, sums: bool) -> Result<(usize, usize, u64)> {
            use AVSampleFormat::*;
            unsafe {
                let codec = avcodec_find_decoder(self.id);
                ensure!(!codec.is_null(), "FFmpeg has no decoder for it");
                let mut c = avcodec_alloc_context3(codec);
                avcodec_parameters_to_context(c, self.par);
                (*c).thread_count = 1;
                (*c).request_sample_fmt = AV_SAMPLE_FMT_DSD;
                ensure!(avcodec_open2(c, codec, null_mut()) >= 0, "FFmpeg can't open the decoder");
                let mut f = av_frame_alloc();
                let (mut n, mut ch, mut sum) = (0, 0, Sums(vec![]));
                for p in self.packets.iter().copied().chain([null_mut()]) {
                    avcodec_send_packet(c, p);
                    while avcodec_receive_frame(c, f) >= 0 {
                        let len = (*f).nb_samples as usize;
                        ch = (*f).ch_layout.nb_channels as usize;
                        n += len;
                        if sums {
                            if sum.0.is_empty() {
                                sum = Sums::new(ch);
                            }
                            let plane = |i: usize| *(*f).extended_data.add(i);
                            macro_rules! add {
                                ($t:ty, planar, $f:expr) => {
                                    for i in 0..ch {
                                        for v in std::slice::from_raw_parts(plane(i) as *const $t, len) {
                                            sum.add(i, $f(*v));
                                        }
                                    }
                                };
                                ($t:ty, $f:expr) => {
                                    sum.all(std::slice::from_raw_parts(plane(0) as *const $t, len * ch), $f)
                                };
                            }
                            match (*c).sample_fmt {
                                AV_SAMPLE_FMT_S16 => add!(i16, |v| (v as i32 as u32) << 16),
                                AV_SAMPLE_FMT_S16P => add!(i16, planar, |v| (v as i32 as u32) << 16),
                                AV_SAMPLE_FMT_S32 => add!(i32, |v| v as u32),
                                AV_SAMPLE_FMT_S32P => add!(i32, planar, |v| v as u32),
                                AV_SAMPLE_FMT_DSD => add!(u8, |v| v as u32),
                                other => bail!("FFmpeg gives {other:?}"),
                            }
                        }
                    }
                }
                av_frame_free(&mut f);
                avcodec_free_context(&mut c);
                Ok((n, ch, sum.sum()))
            }
        }
        /// Everything as interleaved samples, left-justified
        fn pcm(&self) -> Result<Vec<i32>> {
            use AVSampleFormat::*;
            unsafe {
                let codec = avcodec_find_decoder(self.id);
                let mut c = avcodec_alloc_context3(codec);
                avcodec_parameters_to_context(c, self.par);
                ensure!(avcodec_open2(c, codec, null_mut()) >= 0, "FFmpeg can't open the decoder");
                let (mut f, mut out) = (av_frame_alloc(), vec![]);
                for p in self.packets.iter().copied().chain([null_mut()]) {
                    avcodec_send_packet(c, p);
                    while avcodec_receive_frame(c, f) >= 0 {
                        let n = (*f).nb_samples as usize * (*f).ch_layout.nb_channels as usize;
                        let d = *(*f).extended_data;
                        match (*c).sample_fmt {
                            AV_SAMPLE_FMT_S16 => out.extend(std::slice::from_raw_parts(d as *const i16, n).iter().map(|v| (*v as i32) << 16)),
                            AV_SAMPLE_FMT_S32 => out.extend_from_slice(std::slice::from_raw_parts(d as *const i32, n)),
                            other => bail!("FFmpeg gives {other:?}"),
                        }
                    }
                }
                av_frame_free(&mut f);
                avcodec_free_context(&mut c);
                Ok(out)
            }
        }
        fn rate(&self) -> f64 {
            unsafe { (*self.par).sample_rate as f64 }
        }
        fn channels(&self) -> usize {
            unsafe { (*self.par).ch_layout.nb_channels as usize }
        }
        fn bits(&self) -> u32 {
            unsafe { (*self.par).bits_per_raw_sample as u32 }
        }
    }
    impl Drop for Ff {
        fn drop(&mut self) {
            unsafe {
                self.packets.iter_mut().for_each(|p| av_packet_free(p));
                avcodec_parameters_free(&mut self.par);
            }
        }
    }

    /// Packets in a file: codec, rate, channels, and each packet with its length before it.
    struct Packets {
        codec: String,
        rate: u32,
        channels: usize,
        data: Vec<Vec<u8>>,
    }
    impl Packets {
        fn write(&self, path: &str) -> Result<()> {
            let mut out = format!("{:<8}", self.codec).into_bytes();
            out.extend(self.rate.to_le_bytes());
            out.extend((self.channels as u32).to_le_bytes());
            for d in &self.data {
                out.extend((d.len() as u32).to_le_bytes());
                out.extend(d);
            }
            Ok(std::fs::write(path, out)?)
        }
        fn read(path: &str) -> Result<Packets> {
            let b = std::fs::read(path)?;
            let number = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            let mut p = Packets { codec: String::from_utf8_lossy(&b[..8]).trim().into(), rate: number(8), channels: number(12) as usize, data: vec![] };
            let mut at = 16;
            while at < b.len() {
                let n = number(at) as usize;
                p.data.push(b[at + 4..at + 4 + n].to_vec());
                at += 4 + n;
            }
            Ok(p)
        }
    }

    /// The channels' order and mask for a number of them. It makes no difference to the speed.
    fn layout(channels: usize) -> (Vec<i32>, u32) {
        let (map, mask): (&[i32], u32) = match channels {
            1 => (&[2], 4),
            2 => (&[0, 1], 3),
            3 => (&[0, 1, 2], 7),
            4 => (&[0, 1, 4, 5], 0x33),
            5 => (&[0, 1, 2, 4, 5], 0x37),
            6 => (&[0, 1, 2, 3, 4, 5], 0x3f),
            _ => (&[0, 1, 2, 3, 4, 5, 6, 7], 0xff),
        };
        (map.to_vec(), mask)
    }

    pub fn run(args: &[String]) {
        let folder = &args[2];
        for l in std::fs::read_to_string(&args[1]).unwrap().lines() {
            let f: Vec<&str> = l.split('\t').collect();
            let r = match args[0].as_str() {
                "cut" => cut(&f, folder).map(|_| "ok".to_string()),
                _ => job(f[0], &format!("{folder}/{}", f[1]), folder, args[3].parse().unwrap()),
            };
            match r {
                Ok(s) => println!("{l}\t{s}"),
                Err(e) => println!("{l}\terror\t{}", format!("{e:#}").replace(['\n', '\t'], " ")),
            }
        }
    }

    /// Fields: clip's name, subtrack, start, seconds, file
    fn cut(f: &[&str], folder: &str) -> Result<()> {
        let (out, sub, start, secs, path) = (format!("{folder}/{}", f[0]), f[1].parse::<u32>()?, f[2].parse::<f64>()?, f[3].parse::<f64>()?, f[4]);
        let _ = (&out, sub, start, secs, path);
        //? src/mlp/mod.rs: crate::suite::tap
        if out.ends_with(".dst") {
            let d = crate::sacd::open_disc(path)?;
            let (a, t) = d.locate(sub)?;
            ensure!(a.dst, "not DST");
            let mut r = crate::sacd::FrameReader::new(path, a, t.start_lsn + (t.length_lsn as f64 * start * 75.0 / t.frames as f64) as u32)?;
            let data: Vec<_> = (0..(secs * 75.0) as usize).map_while(|_| r.next().ok().flatten()).map(|f| f.data).collect();
            return Packets { codec: "dst".into(), rate: a.dsd_rate / 8, channels: a.channels as usize, data }.write(&out);
        }
        if out.ends_with(".dff") {
            let t = crate::track::Track { path: path.into(), subtrack: sub, ..Default::default() };
            let mut s = crate::dsdsrc::Dsd::open(&t)?.context("no DSD")?;
            let bytes = |secs: f64| (secs * s.rate as f64) as usize / 4704 * 4704 * s.channels;
            let (skip, want) = (bytes(start), bytes(secs));
            let mut at = 0;
            let mut dsd: Vec<u8> = vec![];
            while dsd.len() < want {
                let Some(d) = s.next()? else { break };
                let from = skip.saturating_sub(at).min(d.len());
                at += d.len();
                dsd.extend(&d[from..]);
            }
            dsd.truncate(want);
            ensure!(dsd.len() == want, "too short");
            let chunk = |id: &[u8], d: Vec<u8>| [id, &(d.len() as u64).to_be_bytes(), &d].concat();
            let names: &[&[u8]] = &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "];
            let mut chnl = (s.channels as u16).to_be_bytes().to_vec();
            let order: &[usize] = match s.channels {
                5 => &[0, 1, 2, 4, 5],
                6 => &[0, 1, 2, 3, 4, 5],
                _ => &[0, 1],
            };
            order.iter().for_each(|i| chnl.extend(if s.channels > 2 && *i < 2 { [b"MLFT", b"MRGT"][*i] as &[u8] } else { names[*i] }));
            let prop = [b"SND ".to_vec(), chunk(b"FS  ", (s.rate * 8).to_be_bytes().to_vec()), chunk(b"CHNL", chnl), chunk(b"CMPR", b"DSD \x0enot compressed\0".to_vec())].concat();
            let body = [b"DSD ".to_vec(), chunk(b"FVER", vec![1, 5, 0, 0]), chunk(b"PROP", prop), chunk(b"DSD ", dsd)].concat();
            return Ok(std::fs::write(&out, chunk(b"FRM8", body))?);
        }
        let mut d = crate::decode::Decoder::open(path, sub)?;
        d.seek(start)?;
        *TAP.lock().unwrap() = Some(vec![]);
        let (rate, channels, mut n) = (d.fmt.rate, d.fmt.channels as usize, 0);
        while (n as f64) < secs * rate as f64 {
            let Some(c) = d.next()? else { break };
            n += c.data.len() / channels;
        }
        ensure!(n as f64 > secs * 0.9 * rate as f64, "too short");
        let mut data = TAP.lock().unwrap().take().unwrap();
        let codec = out.rsplit('.').next().unwrap().to_string();
        if codec == "dts" {
            // The first packets after a seek may lack what they build on.
            let sound = |from: usize| {
                let (mut d, mut out) = (crate::dts::Decoder::new(), vec![]);
                data[from..].iter().take(8).all(|p| d.decode(p, &mut out).is_ok_and(|g| g.sound))
            };
            let first = (0..data.len().min(400)).find(|i| sound(*i)).context("no sound start")?;
            data.drain(..first);
        } else {
            let first = data.iter().position(|d| d.get(4..7) == Some(&[0xf8, 0x72, 0x6f])).context("no sync")?;
            data.drain(..first);
        }
        return Packets { codec, rate, channels, data }.write(&out);
        //? end
        #[allow(unreachable_code)]
        Err(anyhow!("this version can't"))
    }

    fn show(name: &str, s: Spent) -> String {
        format!("{name}={:.9}/{}", s.secs, if s.cycles == u64::MAX { 0 } else { s.cycles })
    }

    /// Gives fields: seconds of music, then what each took, then checksums.
    fn job(kind: &str, path: &str, folder: &str, secs: f64) -> Result<String> {
        let clock = Clock::new();
        let against = |ff: &Ff, len: f64, own: &mut dyn FnMut(Option<&mut Sums>) -> Result<()>| -> Result<String> {
            let (_, ch, theirs) = ff.decode(true)?;
            let mut s = Sums::new(ch);
            own(Some(&mut s))?;
            let r = clock.race(secs, &mut [&mut || ff.decode(false).map(drop), &mut || own(None)])?;
            Ok(format!("{len:.4}\t{}\t{}\t{}", show("ffmpeg", r[0]), show("own", r[1]), if s.sum() == theirs { "same" } else { "DIFFERS" }))
        };
        let _ = (&against, folder);
        match kind {
            //? src/flac/decoder.rs: portable_code_only
            "flac" => {
                use crate::flac::decoder::{Decoder, Justify, Options};
                let (ff, file) = (Ff::file(path)?, std::fs::read(path)?);
                let len = ff.decode(false)?.0 as f64 / ff.rate();
                let mut out = Vec::new();
                against(&ff, len, &mut |mut sums| {
                    let mut d = Decoder::with_options(&file[..], Options::default())?;
                    while d.read_interleaved(&mut out, Justify::Left)?.is_some() {
                        if let Some(s) = &mut sums {
                            s.all(&out, |v| v as u32);
                        }
                        out.clear();
                    }
                    Ok(())
                })
            }
            //? end
            //? src/wavpack/mod.rs: pub fn open
            // (With a .wvc beside it, which FFmpeg doesn't know, only barfoo's decoder.)
            "wv" | "wvc" => {
                use crate::wavpack::Decoder;
                let mut own = |mut sums: Option<&mut Sums>| {
                    let mut d = Decoder::open(path)?.context("not for barfoo's decoder")?;
                    while d.read()? {
                        if let Some(s) = &mut sums {
                            s.all(&d.data, |v| v as u32);
                            //? src/wavpack/mod.rs: pub dsd
                            s.all(&d.dsd, |v| v as u32);
                            //? end
                        }
                        d.data.clear();
                        //? src/wavpack/mod.rs: pub dsd
                        d.dsd.clear();
                        //? end
                    }
                    Ok(())
                };
                let ff = Ff::file(path)?;
                let (n, ch, _) = ff.decode(false)?;
                // FFmpeg counts a DSD file's rate in bytes here, as barfoo does.
                let len = n as f64 / ff.rate();
                if kind == "wv" {
                    return against(&ff, len, &mut own);
                }
                let mut s = Sums::new(ch);
                own(Some(&mut s))?;
                let r = clock.race(secs, &mut [&mut || own(None)])?;
                Ok(format!("{len:.4}\t{}\t{:016x}", show("own", r[0]), s.sum()))
            }
            //? end
            //? src/dst.rs: pub fn at_once(&self)
            "dst" => {
                let mut p = Packets::read(path)?;
                // FFmpeg takes minutes on small cores: as many frames as it does in a second, but a half at least.
                let few = Ff::packets(AVCodecID::AV_CODEC_ID_DST, p.rate, p.channels, &p.data[..10]);
                let each = clock.time(&mut || few.decode(false).map(drop))?.secs / 10.0;
                p.data.truncate(((1.0 / each) as usize).max(40));
                let ff = Ff::packets(AVCodecID::AV_CODEC_ID_DST, p.rate, p.channels, &p.data);
                against(&ff, p.data.len() as f64 / 75.0, &mut |mut sums| {
                    let mut d = crate::dst::DstFrames::new(p.channels, p.rate as usize / 75);
                    for c in p.data.chunks(d.at_once()) {
                        for f in d.decode(c) {
                            let f = f?;
                            if let Some(s) = &mut sums {
                                s.all(&f, |v| v as u32);
                            }
                        }
                    }
                    Ok(())
                })
            }
            //? end
            //? src/dts/mod.rs: pub struct Decoded
            "dts" => {
                let p = Packets::read(path)?;
                let ff = Ff::packets(AVCodecID::AV_CODEC_ID_DTS, p.rate, p.channels, &p.data);
                let len = ff.decode(false)?.0 as f64 / p.rate as f64;
                let mut out = Vec::new();
                against(&ff, len, &mut |mut sums| {
                    let mut d = crate::dts::Decoder::new();
                    for u in &p.data {
                        d.decode(u, &mut out).map_err(|e| anyhow!("{e}"))?;
                        if let Some(s) = &mut sums {
                            s.all(&out, |v| v as u32);
                        }
                        out.clear();
                    }
                    Ok(())
                })
            }
            //? end
            //? src/mlp/mod.rs: pub fn decode
            "mlp" | "thd" => {
                let p = Packets::read(path)?;
                let id = if kind == "thd" { AVCodecID::AV_CODEC_ID_TRUEHD } else { AVCodecID::AV_CODEC_ID_MLP };
                let ff = Ff::packets(id, p.rate, p.channels, &p.data);
                let len = ff.decode(false)?.0 as f64 / p.rate as f64;
                let mut out = Vec::new();
                against(&ff, len, &mut |mut sums| {
                    let mut d = crate::mlp::Decoder::new();
                    for u in &p.data {
                        d.decode(u, &mut out).map_err(|e| anyhow!("{e}"))?;
                        if let Some(s) = &mut sums {
                            s.all(&out, |v| v as u32);
                        }
                        out.clear();
                    }
                    Ok(())
                })
            }
            //? end
            //? src/atmos/mod.rs: pub struct Renderer
            "atmos-7.1.4" | "atmos-headphones" => {
                let p = Packets::read(path)?;
                let mut out = Vec::new();
                let mut own = || {
                    let mut d = crate::mlp::Decoder::with_objects();
                    let mut r = crate::atmos::Renderer::new(&kind[6..], p.rate).context("no such layout")?;
                    let mut total = 0;
                    for u in &p.data {
                        let n = d.decode(u, &mut out).map_err(|e| anyhow!("{e}"))?;
                        out.clear();
                        let f = d.format().context("no format")?;
                        let (Some(bed), Some(o)) = (f.objects, d.objects()) else { bail!("no objects") };
                        if n > 0 {
                            r.render(&o.samples[..f.channels()], bed, &o.metadata, f.unit(), n, &mut out);
                        }
                        total += n;
                        out.clear();
                    }
                    Ok(total)
                };
                let len = own()? as f64 / p.rate as f64;
                let r = clock.race(secs, &mut [&mut || own().map(drop)])?;
                Ok(format!("{len:.4}\t{}\t-", show("own", r[0])))
            }
            //? end
            //? src/flac/encoder/mod.rs: pub fn new_seekable
            _ if kind.starts_with("encflac") => {
                use crate::flac::encoder::{Config, Encoder};
                let ff = Ff::file(path)?;
                let (pcm, ch) = (ff.pcm()?, ff.channels());
                let pcm = &pcm[..pcm.len().min(clip(kind, ff.rate()) * ch)];
                let mut size = 0;
                let r = clock.race(secs, &mut [&mut || {
                    let mut c = Config::new(ff.rate() as u32, ch as u32, ff.bits());
                    c.level = kind[7..].parse()?;
                    c.streamable_subset = false;
                    let mut e = Encoder::new_seekable(std::io::Cursor::new(Vec::with_capacity(pcm.len() * 4 + 65536)), c)?;
                    for s in pcm.chunks(65536 * ch) {
                        e.write_interleaved_left_justified(s)?;
                    }
                    size = e.finish()?.into_inner().len();
                    Ok(())
                }])?;
                Ok(format!("{:.4}\t{}\t{size}", pcm.len() as f64 / ch as f64 / ff.rate(), show("own", r[0])))
            }
            //? end
            //? src/wavpack/encode.rs: pub fn write
            _ if kind.starts_with("encwv") || kind.starts_with("enchyb") => {
                let ff = Ff::file(path)?;
                let (pcm, ch) = (ff.pcm()?, ff.channels());
                let pcm = &pcm[..pcm.len().min(clip(kind, ff.rate()) * ch)];
                let (map, mask) = layout(ch);
                let out = format!("{folder}/out-{}.wv", std::process::id());
                // encwv<quality>, enchyb<quality>, enchybc<quality>: with a correction file
                let (hybrid, exact, quality) = (kind.starts_with("enchyb"), kind.starts_with("enchybc"), kind[kind.len() - 1..].parse()?);
                let kbps = (if ff.rate() > 50000.0 { 900 } else { 320 }) * ch as u32 / 2;
                let _ = (exact, kbps);
                let r = clock.race(secs, &mut [&mut || {
                    #[allow(unused_mut)]
                    let mut e = crate::wavpack::Encoder::new(std::fs::File::create(&out)?, &map, mask, ff.bits() as _, ff.rate() as _, quality)?;
                    if hybrid {
                        //? src/wavpack/encode.rs: pub fn hybrid
                        e = e.hybrid(kbps, if exact { Some(std::fs::File::create(format!("{out}c"))?) } else { None });
                        #[cfg(any())]
                        //? end
                        bail!("no hybrid files yet");
                    }
                    for s in pcm.chunks(65536 * ch) {
                        e.write(s)?;
                    }
                    e.finish()?;
                    Ok(())
                }]);
                let size = std::fs::metadata(&out).map_or(0, |m| m.len());
                let _ = (std::fs::remove_file(&out), std::fs::remove_file(format!("{out}c")));
                Ok(format!("{:.4}\t{}\t{size}", pcm.len() as f64 / ch as f64 / ff.rate(), show("own", r?[0])))
            }
            //? end
            //? src/wavpack/mod.rs: DsdEncoder
            "encdsdfast" | "encdsdhigh" => {
                // (The samples are the last part of the file, which `cut` wrote.)
                let b = std::fs::read(path)?;
                let find = |id: &[u8]| b.windows(4).position(|w| w == id).context("not a DFF");
                let (fs, ch) = (find(b"FS  ")? + 12, find(b"CHNL")? + 12);
                let rate = u32::from_be_bytes(b[fs..fs + 4].try_into()?) / 8;
                let ch = u16::from_be_bytes(b[ch..ch + 2].try_into()?) as usize;
                let start = find(b"not ")? + 15 + 12;
                let dsd = &b[start..];
                let dsd = &dsd[..dsd.len().min(3 * rate as usize * ch)];
                let ((map, mask), out) = (layout(ch), format!("{folder}/out-{}.wv", std::process::id()));
                let r = clock.race(secs, &mut [&mut || {
                    let mut e = crate::wavpack::DsdEncoder::new(std::fs::File::create(&out)?, &map, mask, rate, kind == "encdsdhigh")?;
                    for c in dsd.chunks(65536 * ch) {
                        e.write(c)?;
                    }
                    e.finish()?;
                    Ok(())
                }]);
                let size = std::fs::metadata(&out).map_or(0, |m| m.len());
                let _ = std::fs::remove_file(&out);
                Ok(format!("{:.4}\t{}\t{size}", dsd.len() as f64 / ch as f64 / rate as f64, show("own", r?[0])))
            }
            //? end
            _ => bail!("this version has no {kind}"),
        }
    }

    /// Samples a channel to encode: slow kinds get less of the clip.
    fn clip(kind: &str, rate: f64) -> usize {
        (rate * if kind == "encwv4" { 1.0 } else { 4.0 }) as usize
    }
}
