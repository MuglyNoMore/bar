use super::*;
use crate::avcodec::{Decoder, Got};
use crate::demux::{open, open_reader, Input};
use std::io::Cursor;
use crate::testing::{ffmpeg, floats, path, sum, told};

pub fn made(name: &str, args: &[&str]) -> String {
    let path = path(name);
    ffmpeg(&[&["-f", "lavfi", "-i", "aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=48000:d=3"][..], args, &[&path]].concat());
    path
}

pub fn all(i: &mut Input) -> Vec<Packet> {
    let (mut p, mut v) = (Packet::default(), vec![]);
    while i.read(&mut p).unwrap() {
        v.push(p.clone());
    }
    v
}

/// The packets are FFmpeg's, and so are their times, as far as those tell.
pub fn as_ffmpeg(path: &str, got: &[Packet], clock: u32) {
    let t = String::from_utf8(told(path, &["-map", "0:a:0", "-c", "copy", "-f", "framecrc"])).unwrap();
    let unit = t.lines().find_map(|l| l.strip_prefix("#tb 0: ")).map(|l| l.split_once('/').unwrap()).map(|(a, b)| a.parse::<f64>().unwrap() / b.parse::<f64>().unwrap()).unwrap();
    let want: Vec<Vec<String>> = t.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(',').map(|f| f.trim().to_string()).collect()).collect();
    assert_eq!(got.len(), want.len(), "{path}");
    // Vorbis' first packet has no time of its own.
    let k = usize::from(got[0].frames == 0 && got.len() > 1);
    let first = want[k][2].parse::<i64>().unwrap();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!((g.data.len().to_string(), format!("0x{:08x}", sum(&g.data))), (w[4].clone(), w[5].clone()), "{path}, packet {i}");
        let (ours, theirs) = ((g.time.unwrap() - got[k].time.unwrap()) as f64 / f64::from(clock), (w[2].parse::<i64>().unwrap() - first) as f64 * unit);
        assert!(i < k || (ours - theirs).abs() < 0.0021, "{path}, packet {i}: {ours} for {theirs}");
    }
}

/// Decoded by libavcodec. The place of the first sample, and all of them.
pub fn decoded(i: &mut Input, channels: usize) -> (i64, Vec<i32>) {
    let mut d = Decoder::new(i.stream()).unwrap();
    let (mut out, mut p, mut first, mut next) = (vec![], Packet::default(), None, 0);
    loop {
        match d.receive() {
            Got::Frame(a) => {
                let at = a.at.unwrap();
                assert!(first.is_none() || at == next, "{at} for {next}");
                (first, next) = (first.or(Some(at)), at + a.len as i64);
                a.interleave(&mut out, channels);
            }
            Got::More => if i.read(&mut p).unwrap() { assert!(d.send(&p)) } else { d.finish() },
            Got::End => return (first.unwrap_or(0), out),
            Got::Failed(e) => panic!("{e}"),
        }
    }
}

/// Whole, and from several places on, the same samples come at the same places.
pub fn sought_as_whole(i: &mut Input, whole: &[i32], channels: usize) {
    let frames = (whole.len() / channels) as i64;
    let rate = f64::from(i.stream().clock);
    for to in [0, 1, frames / 7, frames / 3, frames / 2 + 11, frames - 5000, frames - 1, 100] {
        i.seek(to as f64 / rate).unwrap();
        let (at, got) = decoded(i, channels);
        assert!(at <= to, "from {at} for {to}");
        let skip = (to - at) as usize * channels;
        assert_eq!(got.len() / channels, (frames - at) as usize, "to {to}");
        let apart = got[skip..].iter().zip(&whole[to as usize * channels..]).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        // What Opus keeps of the past never quite ends, and FFmpeg's MP2 decoder rounds to 16 bits by what came before.
        assert!(apart <= match i.stream().params.codec { Some(Codec::Opus) => 1 << 10, Some(Codec::Mp2) => 1 << 17, _ => 0 }, "to {to}: apart {apart}");
    }
    assert!(i.damage().is_empty());
}

/// Every codec that `ffmpeg` puts into Matroska.
#[test]
fn packets_as_ffmpeg() {
    let list: [(&str, Codec, &[&str]); 25] = [
        ("flac", Codec::Flac, &[]), ("alac", Codec::Alac, &[]), ("tta", Codec::Tta, &[]), ("wavpack", Codec::WavPack, &[]), ("wavpack", Codec::WavPack, &["-ac", "6", "-ar", "44100"]),
        ("mlp", Codec::Mlp, &["-strict", "-2"]), ("truehd", Codec::TrueHd, &["-strict", "-2"]), ("truehd", Codec::TrueHd, &["-strict", "-2", "-ar", "96000", "-ac", "6"]), ("dca", Codec::Dts, &["-strict", "-2"]),
        ("ac3", Codec::Ac3, &["-ac", "6"]), ("eac3", Codec::Eac3, &["-ar", "44100"]), ("aac", Codec::Aac, &[]), ("aac", Codec::Aac, &["-ar", "22050", "-ac", "1"]), ("libopus", Codec::Opus, &[]),
        ("vorbis", Codec::Vorbis, &["-strict", "-2"]), ("mp2", Codec::Mp2, &[]), ("libmp3lame", Codec::Mp3, &["-ar", "44100"]), ("wmav2", Codec::Wma2, &[]), ("adpcm_ms", Codec::Other("adpcm_ms"), &[]),
        ("pcm_alaw", Codec::Other("pcm_alaw"), &[]), ("pcm_u8", Codec::Pcm(Pcm { bits: 8, kind: PcmKind::Unsigned, big: false }), &[]), ("pcm_s16le", Codec::Pcm(Pcm { bits: 16, kind: PcmKind::Signed, big: false }), &[]),
        ("pcm_s24be", Codec::Pcm(Pcm { bits: 24, kind: PcmKind::Signed, big: true }), &["-ac", "6"]), ("pcm_f32le", Codec::Pcm(Pcm { bits: 32, kind: PcmKind::Float, big: false }), &[]),
        ("pcm_f64le", Codec::Pcm(Pcm { bits: 64, kind: PcmKind::Float, big: false }), &[]),
    ];
    for (n, (name, codec, args)) in list.into_iter().enumerate() {
        let path = made(&format!("{n}.mka"), &[&["-c:a", name], args].concat());
        let mut i = open(&path, Want::Tags).unwrap();
        let s = i.stream().clone();
        assert_eq!(s.params.codec, Some(codec));
        let pick = |what: &str, usual: u32| args.iter().position(|a| *a == what).map_or(usual, |i| args[i + 1].parse().unwrap());
        assert_eq!((s.params.rate, u32::from(s.params.channels)), (pick("-ar", 48_000), pick("-ac", 2)), "{name}");
        let got = all(&mut i);
        as_ffmpeg(&path, &got, s.clock);
        let (first, end) = (got[0].time.unwrap(), got.last().map(|p| p.time.unwrap() + i64::from(p.frames)).unwrap());
        println!("{name} {args:?}: {} packets from {first} to {end}, length {:?}, ends {:?}", got.len(), s.length, got.last().unwrap().end);
        assert!((s.seconds(s.length.ticks().unwrap()) - 3.0).abs() < 0.12, "{name}");
        assert!(i.damage().is_empty());
        // From anywhere on it gives the packets it gave before, with their times.
        for to in [0.0, 0.7, 1.5, 2.3, 2.99, 7.0] {
            i.seek(to).unwrap();
            let again = all(&mut i);
            let from = got.len() - again.len();
            assert!(!again.is_empty() && again[0].time.unwrap() <= s.ticks(to).max(first), "{name} to {to}: {:?}", again.first().map(|p| p.time));
            for (a, b) in again.iter().zip(&got[from..]).skip(1) {
                assert!((&a.data, a.time, a.end) == (&b.data, b.time, b.end), "{name} to {to}: {:?} for {:?}", (a.time, a.end), (b.time, b.end));
            }
            let far = f64::from(preroll(&s.params, got[2].frames.max(4096)) as u32 + 3 * got[2].frames.max(4096)) / f64::from(s.clock);
            assert!(to > 3.0 || again[0].time.unwrap() as f64 / f64::from(s.clock) > to - far - 0.1, "{name}: too early for {to}");
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// The sound of lossy codecs begins and ends where FFmpeg lets it, and is the same after a seek. (Not so WMA 1 at 48 kHz, which
/// goes on through a table of noise.)
#[test]
fn sound_as_ffmpeg() {
    for (name, args) in [("aac", &["-b:a", "128k"][..]), ("libopus", &["-b:a", "128k"]), ("vorbis", &["-strict", "-2"]), ("libmp3lame", &["-b:a", "128k", "-ar", "44100"]), ("mp2", &[]), ("adpcm_ms", &[]), ("wmav1", &["-ar", "44100"]), ("wmav2", &[])] {
        let path = made(&format!("{name}.mka"), &[&["-c:a", name], args].concat());
        let mut i = open(&path, Want::Audio).unwrap();
        let (at, ours) = decoded(&mut i, 2);
        let want = floats(&path, 0);
        println!("{name}: {} samples from {at} on for {}, length {:?}", ours.len() / 2, want.len() / 2, i.stream().length);
        assert_eq!(at, 0);
        assert!(ours == want, "{name}: {} for {}", ours.len(), want.len());
        sought_as_whole(&mut i, &ours, 2);
        std::fs::remove_file(path).unwrap();
    }
}

fn element(id: u32, size: Option<u8>, body: &[u8]) -> Vec<u8> {
    let mut v: Vec<u8> = id.to_be_bytes().into_iter().skip_while(|b| *b == 0).collect();
    match size {
        // As many bytes as asked for, with all bits set where the size isn't told.
        Some(0) => v.extend([0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]),
        Some(n) => v.extend(&(body.len() as u64 | 1 << (7 * n)).to_be_bytes()[8 - usize::from(n)..]),
        None => v.extend((body.len() as u64 | 1 << 56).to_be_bytes()),
    }
    v.extend(body);
    v
}

fn e(id: u32, body: &[u8]) -> Vec<u8> {
    element(id, None, body)
}

/// How a test's file is written.
#[derive(Clone, Copy, Default)]
struct How {
    lacing: u8,
    unknown: bool,
    strip: usize,
    zlib: bool,
    cues: bool,
    bare: bool,
    groups: bool,
    /// Ticks of a sample, though the times are whole milliseconds.
    fine: bool,
}

/// A file of these packets, `each` samples long at 48 kHz.
fn written(codec: &str, private: &[u8], packets: &[Packet], each: i64, h: How) -> Vec<u8> {
    use id::*;
    const CUE_TRACK: u32 = 0xf7;
    let mut entry = [e(NUMBER, &[1]), e(UID, &[9]), e(KIND, &[2]), e(CODEC, codec.as_bytes()), e(PRIVATE, private), e(AUDIO, &[e(RATE, &48_000f64.to_be_bytes()), e(CHANNELS, &[2])].concat())].concat();
    let common = &packets[0].data[..h.strip];
    let packing = [(h.strip > 0).then(|| [e(ALGORITHM, &[3]), e(SETTINGS, common)].concat()), h.zlib.then(|| e(ALGORITHM, &[0]))].into_iter().flatten();
    let packing: Vec<u8> = packing.enumerate().flat_map(|(i, c)| e(ENCODING, &[e(ORDER, &[i as u8]), e(COMPRESSION, &c)].concat())).collect();
    if !packing.is_empty() {
        entry.extend(e(ENCODINGS, &packing));
    }
    let length = (packets.len() as i64 * each) as f64 / if h.fine { 0.999_936 } else { 48.0 };
    let mut info = e(SCALE, &if h.fine { 20_832u32 } else { 1_000_000 }.to_be_bytes());
    let time_of = |i: usize| { let ms = (i as i64 * each * 10 / 48 + 5) / 10; if h.fine { (ms * 1_000_000 + 10_416) / 20_832 } else { ms } };
    if !h.bare {
        info.extend(e(DURATION, &length.to_be_bytes()));
    }
    let head = [e(EBML, &e(DOC_TYPE, b"matroska"))].concat();
    let list = |at: usize| if h.cues { e(SEEK_HEAD, &e(SEEK, &[e(SEEK_ID, &CUES.to_be_bytes()), e(SEEK_POSITION, &(at as u32).to_be_bytes())].concat())) } else { vec![] };
    let mut body = [list(0), e(VOID, &[0; 20]), e(INFO, &info), e(TRACKS, &e(TRACK, &entry))].concat();
    let mut cues = vec![];
    let pack = |d: &[u8]| {
        use std::io::Write;
        assert!(d.starts_with(common));
        let d = &d[h.strip..];
        if !h.zlib { return d.to_vec() }
        let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::fast());
        z.write_all(d).unwrap();
        z.finish().unwrap()
    };
    let mut i = 0;
    while i < packets.len() {
        let time = time_of(i);
        let mut cluster = [e(CRC, &[0; 4]), e(TIMESTAMP, &(time as u32).to_be_bytes())].concat();
        cues.extend(e(CUE, &[e(CUE_TIME, &(time as u32).to_be_bytes()), e(CUE_PLACE, &[e(CUE_TRACK, &[1]), e(CUE_CLUSTER, &(body.len() as u32).to_be_bytes())].concat())].concat()));
        for _ in 0..6 {
            if i >= packets.len() { break }
            let mut lot: Vec<Vec<u8>> = packets[i..].iter().take(if h.lacing == 0 { 1 } else { 5 }).map(|p| pack(&p.data)).collect();
            if h.lacing == 2 {
                let same = lot.iter().take_while(|p| p.len() == lot[0].len()).count();
                lot.truncate(same);
            }
            let stamp = time_of(i) - time;
            let mut block = vec![0x81];
            block.extend((stamp as i16).to_be_bytes());
            block.push(h.lacing << 1);
            if h.lacing > 0 { block.push(lot.len() as u8 - 1) }
            let sizes: Vec<i64> = lot.iter().map(|p| p.len() as i64).collect();
            match h.lacing {
                1 => for s in &sizes[..sizes.len() - 1] { block.extend(vec![255; *s as usize / 255]); block.push((s % 255) as u8) },
                3 => for (i, s) in sizes[..sizes.len() - 1].iter().enumerate() {
                    if i == 0 { block.extend((*s as u32 | 1 << 28).to_be_bytes()) } else { block.extend(((s - sizes[i - 1] + (1 << 20) - 1) as u32 | 1 << 21).to_be_bytes()[1..].iter()) }
                },
                _ => {}
            }
            block.extend(lot.concat());
            cluster.extend(if h.groups { e(GROUP, &[e(BLOCK, &block), e(0x9b, &[20])].concat()) } else { element(SIMPLE, Some(4), &block) });
            i += lot.len();
        }
        body.extend(if h.unknown { element(CLUSTER, Some(0), &cluster) } else { e(CLUSTER, &cluster) });
    }
    if h.cues {
        let list = list(body.len());
        body[..list.len()].copy_from_slice(&list);
        body.extend(e(CUES, &cues));
    }
    [head, if h.unknown { element(SEGMENT, Some(0), &body) } else { e(SEGMENT, &body) }].concat()
}

fn input(data: Vec<u8>) -> Input {
    Input::new(open_reader(Reader::new(Cursor::new(data)).unwrap(), "", Want::Pictures).unwrap(), 0)
}

/// Lacing, packed tracks, sizes that aren't told, files without cues or a length.
#[test]
fn every_way_to_write_it() {
    let path = made("ways.mka", &["-c:a", "ac3", "-b:a", "192k"]);
    let mut i = open(&path, Want::Audio).unwrap();
    let packets = all(&mut i);
    std::fs::remove_file(path).unwrap();
    let hows = [
        How::default(), How { cues: true, ..Default::default() }, How { lacing: 1, ..Default::default() }, How { lacing: 2, groups: true, ..Default::default() }, How { lacing: 3, cues: true, ..Default::default() },
        How { unknown: true, ..Default::default() }, How { unknown: true, bare: true, lacing: 3, ..Default::default() }, How { strip: 2, ..Default::default() }, How { strip: 2, lacing: 1, ..Default::default() },
        How { zlib: true, ..Default::default() }, How { zlib: true, strip: 2, lacing: 3, groups: true, ..Default::default() }, How { bare: true, groups: true, ..Default::default() },
    ];
    for (n, h) in hows.into_iter().enumerate() {
        let mut i = input(written("A_AC3", &[], &packets, 1536, h));
        let got = all(&mut i);
        assert_eq!(got.len(), packets.len(), "{n}");
        for (k, (a, b)) in got.iter().zip(&packets).enumerate() {
            assert!(a.data == b.data && a.time == Some(1536 * k as i64) && a.frames == 1536, "{n}, packet {k} at {:?}", a.time);
        }
        let l = i.stream().length.ticks().unwrap();
        assert!((l - 1536 * packets.len() as i64).abs() <= 48, "{n}: {l}");
        for to in [0, 1536 * 5, 1536 * 40 + 700, 1536 * 70] {
            i.seek(f64::from(to) / 48_000.0).unwrap();
            let again = all(&mut i);
            let at = again[0].time.unwrap();
            assert!(at <= i64::from(to) && at + 1536 * 8 > i64::from(to) && at % 1536 == 0 && again[0].data == packets[at as usize / 1536].data, "{n} to {to}: {at}");
        }
        assert!(i.damage().is_empty(), "{n}");
    }
}

/// Several frames of AC-3 in a block are no E-AC-3, unless one of them is.
#[test]
fn blocks_of_ac3() {
    // 128 bytes at 48 kHz, and an enhanced frame of 16.
    let plain = [&[0x0b, 0x77, 0, 0, 0, 8 << 3, 2 << 5][..], &[0; 121]].concat();
    let more = [&[0x0b, 0x77, 0x40, 7, 0x34, 16 << 3][..], &[0; 10]].concat();
    for (block, codec, samples) in [(vec![&plain], Codec::Ac3, 1536), (vec![&plain, &plain, &plain], Codec::Ac3, 4608), (vec![&plain, &more], Codec::Eac3, 1536)] {
        let data: Vec<u8> = block.into_iter().flatten().copied().collect();
        let mut i = input(written("A_AC3", &[], &vec![Packet { data: data.clone(), ..Default::default() }; 20], samples, How::default()));
        assert_eq!(i.stream().params.codec, Some(codec));
        let got = all(&mut i);
        assert!(got.len() == 20 && got.iter().all(|p| p.data == data && i64::from(p.frames) == samples), "{codec:?}");
    }
}

/// A WAVEFORMATEX says the same as in a WAV: also with a GUID that has no number, and with the rare numbers.
#[test]
fn formats_of_windows() {
    let plain = [&[0x0b, 0x77, 0, 0, 0, 8 << 3, 2 << 5][..], &[0; 121]].concat();
    let format = |tag: u16, extra: &[u8]| [&tag.to_le_bytes()[..], &2u16.to_le_bytes(), &48_000u32.to_le_bytes(), &96_000u32.to_le_bytes(), &2u16.to_le_bytes(), &8u16.to_le_bytes(), &(extra.len() as u16).to_le_bytes(), extra].concat();
    // Bits, speakers and AC-3's GUID.
    let ac3 = [8, 0, 3, 0, 0, 0, 0x2c, 0x80, 0x6d, 0xe0, 0x46, 0xdb, 0xcf, 0x11, 0xb4, 0xd1, 0, 0x80, 0x5f, 0x6c, 0xbb, 0xea];
    for (private, codec, samples) in [(format(0xfffe, &ac3), Codec::Ac3, 1536), (format(0x6c75, &[]), Codec::Other("pcm_mulaw"), 64)] {
        let i = input(written("A_MS/ACM", &private, &vec![Packet { data: plain.clone(), ..Default::default() }; 20], samples, How::default()));
        let p = &i.stream().params;
        assert_eq!((p.codec, p.rate, p.channels), (Some(codec), 48_000, 2));
    }
}

/// A block shorter than a tick: seeks still find the very sample.
#[test]
fn short_packets_keep_their_places() {
    for rate in ["48000", "96000", "44100"] {
        let path = made(&format!("short{rate}.mka"), &["-c:a", "truehd", "-strict", "-2", "-ar", rate]);
        let mut i = open(&path, Want::Audio).unwrap();
        let whole = all(&mut i);
        for to in [0.31, 0.5, 1.234, 1.9, 2.71] {
            i.seek(to).unwrap();
            let got = all(&mut i);
            let (n, unit) = (whole.len() - got.len(), i64::from(whole[0].frames));
            assert!(whole[n].data == got[0].data && got[0].time == Some(n as i64 * unit), "{rate} to {to}: {:?} for {}", got[0].time, n as i64 * unit);
            // Decoding can begin there.
            assert_eq!(got[0].data[4..7], [0xf8, 0x72, 0x6f]);
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// A shorter packet at the end doesn't make the others' places uncertain, however few there are.
#[test]
fn few_packets_and_a_short_one() {
    for n in [2, 7, 8, 9, 31, 32, 33] {
        let path = made(&format!("few{n}.mka"), &["-c:a", "pcm_s16le", "-ar", "44100", "-af", &format!("aresample=44100,atrim=end_sample={},asetnsamples=1000:p=0", 1000 * n - 300)]);
        let mut i = open(&path, Want::Audio).unwrap();
        let whole = all(&mut i);
        assert_eq!(whole.iter().map(|p| p.frames).collect::<Vec<_>>(), [vec![1000; n - 1], vec![700]].concat());
        for k in 0..n {
            i.seek((k as f64 * 1000.0 + 500.0) / 44_100.0).unwrap();
            let got = all(&mut i);
            let first = n - got.len();
            assert!(first <= k && got[0].time == Some(1000 * first as i64) && got[0].data == whole[first].data, "{n}, from {k}: {:?}", got[0].time);
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// Times in milliseconds that another program wrote with finer ticks don't pull the packets about.
#[test]
fn coarse_times_in_fine_ticks() {
    let path = made("coarse.mka", &["-c:a", "truehd", "-strict", "-2"]);
    let packets = all(&mut open(&path, Want::Audio).unwrap());
    std::fs::remove_file(path).unwrap();
    for h in [How { fine: true, ..Default::default() }, How { fine: true, cues: true, ..Default::default() }, How { fine: true, bare: true, ..Default::default() }, How::default()] {
        let mut i = input(written("A_TRUEHD", &[], &packets, 40, h));
        let got = all(&mut i);
        assert!(got.len() == packets.len() && got.iter().enumerate().all(|(k, p)| p.time == Some(40 * k as i64)));
        assert!((i.stream().length.ticks().unwrap() - 40 * packets.len() as i64).abs() <= 48);
        for to in [0.4, 1.17, 2.6] {
            i.seek(to).unwrap();
            let k = got.len() - all(&mut i).len();
            i.seek(to).unwrap();
            let mut p = Packet::default();
            assert!(i.read(&mut p).unwrap() && p.time == Some(40 * k as i64) && p.data == packets[k].data && 40 * k as i64 <= (to * 48_000.0) as i64);
        }
        // Right before a place where decoding can begin, that one is too late.
        for k in (1000..packets.len()).filter(|k| packets[*k].data[4..7] == [0xf8, 0x72, 0x6f]).take(12) {
            for before in [1, 8, 20, 39] {
                let (to, mut p) = (40 * k as i64 - before, Packet::default());
                i.seek(i.stream().seconds(to)).unwrap();
                assert!(i.read(&mut p).unwrap() && p.time.unwrap() <= to, "{:?} for {to}", p.time);
            }
        }
        assert!(i.damage().is_empty());
    }
}

#[test]
fn tags_and_pictures() {
    let (cover, path) = (path("cover.png"), path("tags.mka"));
    std::fs::write(&cover, [&b"\x89PNG\r\n\x1a\n"[..], &[7; 300]].concat()).unwrap();
    ffmpeg(&["-f", "lavfi", "-i", "sine=d=1", "-attach", &cover, "-metadata:s:t", "mimetype=image/png", "-metadata:s:t", "filename=cover.png", "-metadata", "title=A title", "-metadata", "ARTIST=Someone", "-metadata", "track=3",
        "-metadata:s:a", "language=fre", "-metadata:s:a", "title=Stream", "-c:a", "flac", &path]);
    let i = open(&path, Want::Pictures).unwrap();
    let get = |t: &[(String, String)], k: &str| t.iter().find(|t| t.0.eq_ignore_ascii_case(k)).map(|t| t.1.clone());
    let (info, s) = (i.info(), i.stream());
    println!("{:?} {:?}", info.tags, s.tags);
    assert_eq!((get(&info.tags, "title"), get(&info.tags, "artist"), get(&info.tags, "track")), (Some("A title".into()), Some("Someone".into()), Some("3".into())));
    assert_eq!((get(&s.tags, "title"), get(&s.tags, "language")), (Some("Stream".into()), Some("fre".into())));
    let png = std::fs::read(&cover).unwrap();
    assert_eq!((info.picture_count, &info.pictures[..]), (1, &[Picture { kind: 3, mime: "image/png".into(), description: String::new(), data: png }][..]));
    assert_eq!(open(&path, Want::Tags).unwrap().info().picture_count, 1);
    assert!(open(&path, Want::Audio).unwrap().info().tags.iter().all(|t| t.0 != "ARTIST"));
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(cover).unwrap();
}

/// All values that one tag has of a field are kept; another tag's come in their place.
#[test]
fn several_values() {
    let part = |id: u32, d: &[u8]| [&id.to_be_bytes()[2..], &[0x80 | d.len() as u8], d].concat();
    let tag = |k: &str, v: &str| part(id::SIMPLE_TAG, &[part(id::TAG_NAME, k.as_bytes()), part(id::TAG_TEXT, v.as_bytes())].concat());
    let mut to = Vec::new();
    simple(&tag("ARTIST", "All"), &mut to, "", 0, &mut 0);
    simple(&[tag("ARTIST", "A"), tag("TITLE", "x"), tag("Artist", "B"), tag("TITLE", "y"), tag("ARTIST", "A")].concat(), &mut to, "", 0, &mut 0);
    assert_eq!(to, [("ARTIST", "A; B"), ("TITLE", "y")].map(|(k, v)| (k.to_string(), v.to_string())));
}

/// A tag's name stands before those of all tags in it: a long one must not be multiplied.
#[test]
fn a_long_name_with_many_tags_in_it() {
    let inner = |name: &[u8], value: &[u8]| e(0x67c8, &[e(0x45a3, name), e(0x4487, value)].concat());
    let many: Vec<u8> = (0..20_000).flat_map(|_| inner(b"A", b"v")).collect();
    let nest = |name: &[u8]| e(0x67c8, &[&e(0x45a3, name)[..], &many].concat());
    let mut found = Vec::new();
    simple(&[nest(&[b'x'; 1 << 20]), inner(b"TITLE", b"T"), e(0x67c8, &[&e(0x45a3, b"ALBUM")[..], &e(0x4487, b"L"), &inner(b"SORT", b"S")].concat())].concat(), &mut found, "", 0, &mut 0);
    let bytes: usize = found.iter().map(|(k, v)| k.len() + v.len()).sum();
    assert!(bytes < 1 << 20, "{bytes}");
    let has = |k: &str, v: &str| assert!(found.iter().any(|f| f.0 == k && f.1 == v), "{k}: {found:?}");
    has("TITLE", "T");
    has("ALBUM", "L");
    has("ALBUM/SORT", "S");
}

/// Damage in the middle is passed over and named, and what follows keeps its time.
#[test]
fn damage_is_passed_over() {
    let path = made("holes.mka", &["-c:a", "ac3", "-b:a", "192k"]);
    let packets = all(&mut open(&path, Want::Audio).unwrap());
    std::fs::remove_file(path).unwrap();
    for h in [How::default(), How { unknown: true, ..Default::default() }] {
        let file = written("A_AC3", &[], &packets, 1536, h);
        let mut bad = file.clone();
        let from = file.len() / 2;
        bad[from..from + 5000].fill(0x55);
        let mut i = input(bad);
        let got = all(&mut i);
        let at = i.damage();
        println!("{} of {} packets, damage {at:?}", got.len(), packets.len());
        assert!(got.len() < packets.len() && got.len() + 20 > packets.len() && !at.is_empty());
        let last = got.last().unwrap();
        assert_eq!((last.time, &last.data), (Some(1536 * (packets.len() as i64 - 1)), &packets.last().unwrap().data));
    }
}

/// Where a cluster's time is lost, its packets don't go back to the times of the one before.
#[test]
fn a_cluster_without_its_head() {
    let path = made("headless.mka", &["-c:a", "ac3", "-b:a", "192k"]);
    let packets = all(&mut open(&path, Want::Audio).unwrap());
    std::fs::remove_file(path).unwrap();
    let mut file = written("A_AC3", &[], &packets, 1536, How { lacing: 3, ..Default::default() });
    let at = file.windows(4).enumerate().filter(|w| w.1 == id::CLUSTER.to_be_bytes()).nth(2).unwrap().0;
    // Its id, checksum and time.
    file[at..at + 38].fill(0x55);
    let mut i = input(file);
    let got = all(&mut i);
    assert!(got.len() == packets.len() && got.iter().enumerate().all(|(k, p)| p.time == Some(1536 * k as i64)), "{:?}", got.iter().map(|p| p.time.unwrap() / 1536).collect::<Vec<_>>());
    assert_eq!(i.damage().len(), 1);
}

/// A list of contents that names a place no file has is no reason not to open it.
#[test]
fn places_beyond_all_files() {
    struct Disk(Cursor<Vec<u8>>);
    impl std::io::Read for Disk {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(to)
        }
    }
    impl std::io::Seek for Disk {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            if matches!(to, std::io::SeekFrom::Start(n) if i64::try_from(n).is_err()) {
                return Err(std::io::ErrorKind::InvalidInput.into());
            }
            self.0.seek(to)
        }
    }
    let packets = vec![Packet { data: vec![1; 192], ..Default::default() }; 50];
    let mut file = written("A_PCM/INT/LIT", &[], &packets, 48, How::default());
    // The filling before the file's own list has room for it.
    let one = |id, body: &[u8]| element(id, Some(1), body);
    let list = [one(id::SEEK_HEAD, &one(id::SEEK, &[one(id::SEEK_ID, &id::TAGS.to_be_bytes()), one(id::SEEK_POSITION, &[0xff; 8])].concat())), one(id::VOID, &[0])].concat();
    let at = file.windows(29).position(|w| w == e(id::VOID, &[0; 20])).unwrap();
    file[at..at + 29].copy_from_slice(&list);
    let bits = file.windows(2).position(|w| w == [0x9f, 0x01]).unwrap();
    // The channels' element gives way to the bits of a sample: 2 bytes of id, one of size, the number and filling.
    file[bits..bits + 10].copy_from_slice(&[one(id::BITS, &[16]), one(id::VOID, &[0; 4])].concat());
    let mut d = open_reader(Reader::new(Disk(Cursor::new(file))).unwrap(), "", Want::Pictures).unwrap();
    let mut p = Packet::default();
    assert!(d.read(&mut p).unwrap() && p.data == packets[0].data && p.frames == 96);
}

/// AC-3 in the ways to write it that FFmpeg's program doesn't use.
pub fn made_up() -> Vec<(&'static str, Vec<u8>)> {
    let path = made("fuzz.mka", &["-c:a", "ac3", "-b:a", "96k", "-t", "0.6"]);
    let packets = all(&mut open(&path, Want::Audio).unwrap());
    std::fs::remove_file(path).unwrap();
    let how = |how| written("A_AC3", &[], &packets, 1536, how);
    vec![("x.mka", how(How { lacing: 3, cues: true, strip: 2, ..Default::default() })), ("y.mka", how(How { lacing: 1, unknown: true, bare: true, ..Default::default() })), ("z.mka", how(How { lacing: 2, ..Default::default() }))]
}

/// Files listed in `BARFOO_REAL`, which are only read: the first packets against FFmpeg's.
#[test]
#[ignore]
fn real_files() {
    for path in std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap().lines() {
        let begin = std::time::Instant::now();
        let mut i = open(path, Want::Tags).unwrap();
        let s = i.stream().clone();
        println!("{path}\n  opened in {:?}: {:?} {} Hz, {} channels, {} bits, {:?}, {} pictures, tags {:?} {:?}", begin.elapsed(), s.params.codec, s.params.rate, s.params.channels, s.params.bits, i.length(), i.info().picture_count, i.info().tags, s.tags);
        let (mut p, mut got) = (Packet::default(), vec![]);
        while got.len() < 3000 && i.read(&mut p).unwrap() {
            got.push(p.clone());
        }
        let list = crate::testing::path("real.crc");
        ffmpeg(&["-i", path, "-map", "0:a:0", "-c", "copy", "-frames:a", &got.len().to_string(), "-f", "framecrc", &list]);
        let t = std::fs::read_to_string(&list).unwrap();
        std::fs::remove_file(&list).unwrap();
        let sizes: Vec<usize> = t.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(',').nth(4).unwrap().trim().parse().unwrap()).collect();
        let same = sizes.iter().zip(&got).take_while(|(a, b)| **a == b.data.len()).count();
        println!("  {same} of {} packets the same, damage {:?}", got.len(), i.damage());
        assert!(same == got.len().min(sizes.len()));
        // A place found by seeking is the one that reading on comes to.
        let at = got[got.len() / 2].time.unwrap();
        let begin = std::time::Instant::now();
        i.seek(s.seconds(at)).unwrap();
        assert!(i.read(&mut p).unwrap());
        let k = got.iter().position(|q| q.time == p.time).unwrap_or_else(|| panic!("no packet was at {:?}, wanted {at}", p.time));
        assert!(got[k].data == p.data);
        println!("  sought in {:?}: {} packets before", begin.elapsed(), got.len() / 2 - k);
        let begin = std::time::Instant::now();
        i.seek(i.length().unwrap() * 0.8).unwrap();
        assert!(i.read(&mut p).unwrap());
        println!("  to 80% in {:?}: {:?} of {:?}", begin.elapsed(), p.time, s.ticks(i.length().unwrap() * 0.8));
        if std::fs::metadata(path).unwrap().len() < 200_000_000 {
            // Reading up to there gives it the same time.
            let (mut q, mut end, mut n) = (Packet::default(), None, 0);
            i.seek(0.0).unwrap();
            while i.read(&mut q).unwrap() && q.data != p.data {
                if end.is_some() && end != q.time {
                    println!("  packet {n} is at {:?}, not {end:?}", q.time);
                }
                (end, n) = (q.time.map(|t| t + i64::from(q.frames)), n + 1);
            }
            println!("  read through: packet {n} at {:?}", q.time);
            assert!(q.time == p.time);
        }
    }
}

#[test]
fn names_and_steps_have_an_end() {
    let inner = e(id::SIMPLE_TAG, &[e(id::TAG_NAME, b"b"), e(id::TAG_TEXT, b"v")].concat());
    let read = |n: usize| {
        let mut to = vec![];
        simple(&e(id::SIMPLE_TAG, &[e(id::TAG_NAME, &vec![b'a'; n]), inner.clone()].concat()), &mut to, "", 0, &mut 0);
        to
    };
    assert_eq!(read(2), [("aa/b".to_string(), "v".to_string())]);
    assert!(read(2000).is_empty());
    let refused = |n: usize| Entry::parse(&e(id::ENCODINGS, &e(id::ENCODING, &e(id::SCOPE, &[1])).repeat(n))).refused.is_some();
    assert!(!refused(MOST_STEPS) && refused(MOST_STEPS + 1));
}
