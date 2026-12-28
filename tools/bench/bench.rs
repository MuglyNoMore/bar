
/// Put at the end of a version's main.rs by tools/bench/bench.py, which leaves out the parts between
/// `//? <file>: <text>` and `//? end` where that file of the version doesn't have the text.
mod speed {
    use crate::decode::Decoder;
    use anyhow::Result;

    const START: u64 = 0xcbf2_9ce4_8422_2325;
    fn add(h: &mut u64, v: u64) {
        *h = (*h ^ v).wrapping_mul(0x100_0000_01b3);
    }

    /// The least a piece of work took: seconds of processor time, and cycles outside the kernel (0: can't be counted).
    struct Best {
        cpu: f64,
        cycles: u64,
        counter: i32,
    }
    impl Best {
        fn new() -> Self {
            let mut attr = [0u64; 14];
            attr[0] = 112 << 32; // the structure's size; type and event 0 are cycles
            attr[4] = 3; // say for how long it was wanted and for how long it ran, too
            attr[5] = 1 << 1 | 1 << 5 | 1 << 6; // threads too, neither kernel nor hypervisor
            let counter = unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) as i32 };
            Best { cpu: f64::MAX, cycles: u64::MAX, counter }
        }
        /// Seconds; cycles, and for how long the counter was wanted and ran
        fn now(&self) -> (f64, [u64; 3]) {
            let mut n = [0u64; 3];
            unsafe { libc::read(self.counter, n.as_mut_ptr().cast(), 24) };
            let mut t: libc::timespec = unsafe { std::mem::zeroed() };
            unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) };
            (t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9, n)
        }
        fn time<T>(&mut self, f: impl FnOnce() -> T) -> T {
            let a = self.now();
            let r = f();
            let b = self.now();
            self.cpu = self.cpu.min(b.0 - a.0);
            let [cycles, wanted, ran] = [0, 1, 2].map(|i| b.1[i] - a.1[i]);
            // With other counters in its way it only ran for a part, and counted too little.
            if ran > 0 && ran == wanted {
                self.cycles = self.cycles.min(cycles);
            }
            r
        }
        /// One line: name, checksum, multiple of real time, million cycles for a second of audio
        fn show(&self, name: &str, hash: u64, secs: f64) {
            let cycles = if self.cycles == u64::MAX { 0 } else { self.cycles };
            println!("{name}\t{hash:016x}\t{:.3}\t{:.5}", secs / self.cpu, cycles as f64 / 1e6 / secs);
        }
    }
    /// A processor has only a few counters.
    impl Drop for Best {
        fn drop(&mut self) {
            unsafe { libc::close(self.counter) };
        }
    }

    struct Job {
        id: String,
        sub: u32,
        start: f64,
        len: f64,
        path: String,
    }

    pub fn run(args: &[String]) {
        let (what, passes, folder) = (args[0].as_str(), args[2].parse().unwrap(), &args[3]);
        for l in std::fs::read_to_string(&args[1]).unwrap().lines() {
            let f: Vec<&str> = l.splitn(5, '\t').collect();
            let path = f[4].strip_prefix('@').map_or(f[4].to_string(), |p| format!("{folder}/{p}"));
            let j = Job { id: f[0].into(), sub: f[1].parse().unwrap(), start: f[2].parse().unwrap(), len: f[3].parse().unwrap(), path };
            let r = match what {
                "decode" => decode(&j, passes),
                "encode" => encode(&j, passes, folder),
                "encodedsd" => encode_dsd(&j, passes, folder),
                "dst" => dst(&j, passes),
                _ => panic!("{what}?"),
            };
            if let Err(e) = r {
                println!("{}\terror\t{}", j.id, format!("{e:#}").replace(['\n', '\t'], " "));
            }
        }
    }

    fn open(j: &Job) -> Result<Decoder> {
        let mut d = Decoder::open(&j.path, j.sub)?;
        if j.start > 0.0 {
            d.seek(j.start)?;
        }
        Ok(d)
    }

    fn decode(j: &Job, passes: usize) -> Result<()> {
        let (mut best, mut hash, mut secs) = (Best::new(), START, 0.0);
        for p in 0..=passes {
            let mut d = open(j)?;
            let (rate, ch) = (d.fmt.rate as f64, d.fmt.channels as usize);
            let mut frames = 0;
            let mut left = (j.len * rate) as usize * ch;
            let mut all = |hash: &mut u64| -> Result<()> {
                while (frames as f64) < j.len * rate {
                    let Some(c) = d.next()? else { break };
                    frames += c.data.len() / ch;
                    if p == 0 {
                        let n = c.data.len().min(left);
                        left -= n;
                        c.data[..n].iter().for_each(|v| add(hash, *v as u32 as u64));
                    }
                }
                Ok(())
            };
            // The first pass makes the checksum and has the file read from the network.
            if p == 0 { all(&mut hash)? } else { best.time(|| all(&mut hash))? }
            secs = frames as f64 / rate;
        }
        best.show(&j.id, hash, secs);
        Ok(())
    }

    fn hash_file(path: &str) -> Result<u64> {
        let mut h = START;
        std::fs::read(path)?.iter().for_each(|b| add(&mut h, *b as u64));
        Ok(h)
    }

    /// The files stay in the folder, for jobs that decode them.
    fn encode(j: &Job, passes: usize, folder: &str) -> Result<()> {
        let mut d = open(j)?;
        let fmt = d.fmt.clone();
        let ch = fmt.channels as usize;
        let want = (j.len * fmt.rate as f64) as usize * ch;
        let mut pcm: Vec<i32> = vec![];
        while pcm.len() < want {
            let Some(c) = d.next()? else { break };
            pcm.extend(c.data);
        }
        pcm.truncate(want);
        let secs = pcm.len() as f64 / ch as f64 / fmt.rate as f64;
        let _ = (passes, folder, secs);
        //? src/flac/encoder/mod.rs: pub fn new_seekable
        for level in [0, 5, 8] {
            let (mut best, out) = (Best::new(), format!("{folder}/{}-flac{level}.flac", j.id));
            for _ in 0..passes {
                let mut c = crate::flac::encoder::Config::new(fmt.rate, ch as u32, fmt.bits as u32);
                c.level = level;
                c.streamable_subset = false;
                let f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&out)?);
                best.time(|| -> Result<()> {
                    let mut e = crate::flac::encoder::Encoder::new_seekable(f, c)?;
                    for s in pcm.chunks(65536 * ch) {
                        e.write_interleaved_left_justified(s)?;
                    }
                    e.finish()?;
                    Ok(())
                })?;
            }
            best.show(&format!("{}-flac{level}", j.id), hash_file(&out)?, secs);
        }
        //? end
        //? src/wavpack/encode.rs: pub fn write
        for quality in [0, 1, 2, 3] {
            let (mut best, out) = (Best::new(), format!("{folder}/{}-wv{quality}.wv", j.id));
            for _ in 0..passes {
                let f = std::fs::File::create(&out)?;
                best.time(|| -> Result<()> {
                    let mut e = crate::wavpack::Encoder::new(f, &fmt.chmap, crate::convert::channel_mask(&fmt.chmap), fmt.bits, fmt.rate, quality)?;
                    for s in pcm.chunks(65536 * ch) {
                        e.write(s)?;
                    }
                    e.finish()?;
                    Ok(())
                })?;
            }
            best.show(&format!("{}-wv{quality}", j.id), hash_file(&out)?, secs);
        }
        //? end
        //? src/wavpack/encode.rs: pub fn hybrid
        for both in [false, true] {
            let (mut best, out) = (Best::new(), format!("{folder}/{}-hybrid{}.wv", j.id, if both { "c" } else { "" }));
            let kbps = if fmt.rate > 50000 { 900 } else { 320 };
            for _ in 0..passes {
                let f = std::fs::File::create(&out)?;
                let c = if both { Some(std::fs::File::create(format!("{out}c"))?) } else { None };
                best.time(|| -> Result<()> {
                    let mut e = crate::wavpack::Encoder::new(f, &fmt.chmap, crate::convert::channel_mask(&fmt.chmap), fmt.bits, fmt.rate, 1)?
                        .hybrid(kbps * ch as u32 / 2, c);
                    for s in pcm.chunks(65536 * ch) {
                        e.write(s)?;
                    }
                    e.finish()?;
                    Ok(())
                })?;
            }
            best.show(&format!("{}-hybrid{}", j.id, if both { "c" } else { "" }), hash_file(&out)?, secs);
        }
        //? end
        Ok(())
    }

    fn encode_dsd(j: &Job, passes: usize, folder: &str) -> Result<()> {
        let _ = (j, passes, folder);
        //? src/wavpack/mod.rs: DsdEncoder
        let t = crate::track::Track { path: j.path.clone(), subtrack: j.sub, ..Default::default() };
        let mut s = crate::dsdsrc::Dsd::open(&t)?.ok_or_else(|| anyhow::anyhow!("no DSD"))?;
        let want = (j.len * s.rate as f64) as usize * s.channels;
        let mut dsd: Vec<u8> = vec![];
        while dsd.len() < want {
            let Some(d) = s.next()? else { break };
            dsd.extend(d);
        }
        dsd.truncate(want);
        for (high, name) in [(false, "fast"), (true, "high")] {
            let (mut best, out) = (Best::new(), format!("{folder}/{}-{name}.wv", j.id));
            for _ in 0..passes {
                let f = std::fs::File::create(&out)?;
                best.time(|| -> Result<()> {
                    let mut e = crate::wavpack::DsdEncoder::new(f, &s.chmap, crate::convert::channel_mask(&s.chmap), s.rate, high)?;
                    for c in dsd.chunks(65536 * s.channels) {
                        e.write(c)?;
                    }
                    e.finish()?;
                    Ok(())
                })?;
            }
            best.show(&format!("{}-{name}", j.id), hash_file(&out)?, dsd.len() as f64 / s.channels as f64 / s.rate as f64);
        }
        //? end
        Ok(())
    }

    /// The DST decoder alone, on frames in memory, from a third of the way into the track in the middle.
    fn dst(j: &Job, passes: usize) -> Result<()> {
        let d = crate::sacd::open_disc(&j.path)?;
        let a = if j.id.contains("2ch") { &d.stereo } else { &d.multi };
        let a = a.as_ref().filter(|a| a.dst).ok_or_else(|| anyhow::anyhow!("no DST there"))?;
        let t = &a.tracks[a.tracks.len() / 2];
        let mut r = crate::sacd::FrameReader::new(&j.path, a, t.start_lsn + t.length_lsn / 3)?;
        let frames: Vec<_> = (0..(j.len * 75.0) as usize).map_while(|_| r.next().ok().flatten()).collect();
        let (ch, bytes, secs) = (a.channels as usize, (a.dsd_rate / 8 / 75) as usize, frames.len() as f64 / 75.0);
        let mut one = crate::dst::DstDecoder::new(ch, bytes);
        let mut out = vec![0u8; one.frame_bytes()];
        let (mut best, mut hash) = (Best::new(), START);
        for f in &frames {
            one.decode(&f.data, &mut out)?;
            out.iter().for_each(|v| add(&mut hash, *v as u64));
        }
        for _ in 0..passes {
            best.time(|| frames.iter().for_each(|f| drop(std::hint::black_box(one.decode(&f.data, &mut out)))));
        }
        best.show(&format!("{}-one", j.id), hash, secs);
        //? src/dst.rs: pub fn at_once(&self)
        let packed: Vec<&[u8]> = frames.iter().map(|f| &f.data[..]).collect();
        let mut many = crate::dst::DstFrames::new(ch, bytes);
        let n = many.at_once();
        let (mut best, mut hash) = (Best::new(), START);
        for c in packed.chunks(n) {
            many.decode(c).iter().flatten().flatten().for_each(|v| add(&mut hash, *v as u64));
        }
        for _ in 0..passes {
            best.time(|| packed.chunks(n).for_each(|c| drop(std::hint::black_box(many.decode(c)))));
        }
        best.show(&format!("{}-many", j.id), hash, secs);
        //? end
        Ok(())
    }
}
