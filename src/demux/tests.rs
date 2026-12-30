use crate::avcodec::{Decoder, Got};
use crate::demux::frames::{ac3, adts, mpeg, Cutter, Framer, Kind};
use crate::demux::*;
use crate::testing::{ffmpeg, floats, told};

fn made(name: &str, args: &[&str]) -> String {
    let path = crate::testing::path(name);
    let mut a = vec!["-f", "lavfi", "-i", "aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=44100:d=5"];
    a.extend(args);
    a.push(&path);
    ffmpeg(&a);
    path
}

/// The sizes and times of FFmpeg's packets.
fn packets(path: &str) -> Vec<(usize, i64)> {
    let t = String::from_utf8(told(path, &["-c", "copy", "-f", "framecrc"])).unwrap();
    t.lines().filter(|l| !l.starts_with('#')).map(|l| { let f: Vec<_> = l.split(',').map(str::trim).collect(); (f[4].parse().unwrap(), f[2].parse().unwrap()) }).collect()
}

fn cut<K: Kind>(kind: K, data: &[u8], step: usize) -> Vec<Packet> {
    let (mut c, mut out, mut p) = (Cutter::new(kind), vec![], Packet::default());
    for d in data.chunks(step) {
        c.push(d, None);
        while c.pop(&mut p) { out.push(p.clone()); }
    }
    c.end();
    while c.pop(&mut p) { out.push(p.clone()); }
    out
}

fn decode(params: Params, packets: &[Packet], mut time: i64, length: Option<i64>) -> Vec<i32> {
    let (rate, channels) = (params.rate, params.channels as usize);
    let mut d = Decoder::open(&params, rate, length).unwrap();
    let (mut out, mut i, mut next) = (vec![], 0, time.max(0));
    loop {
        match d.receive() {
            Got::Frame(a) => { assert!(a.at == Some(next) || out.is_empty(), "{:?} for {next}", a.at); next = a.at.unwrap() + a.len as i64; a.interleave(&mut out, channels); }
            Got::More if i == packets.len() => { d.finish(); i += 1 }
            Got::More => { assert!(d.send_data(&packets[i].data, Some(time))); time += packets[i].frames as i64; i += 1; }
            Got::End => return out,
            Got::Failed(e) => panic!("{e}"),
        }
    }
}

#[test]
fn frames_as_ffmpegs() {
    for (name, args) in [("a.mp2", &["-b:a", "192k"][..]), ("b.mp2", &["-ar", "24000", "-b:a", "64k"]), ("c.ac3", &["-b:a", "256k"]), ("d.ac3", &["-ar", "48000", "-ac", "1"]), ("e.eac3", &["-ar", "48000", "-b:a", "192k"]), ("f.eac3", &["-ar", "32000"]), ("g.aac", &["-b:a", "128k"]), ("h.aac", &["-ar", "22050", "-ac", "1"])] {
        let path = made(name, args);
        let data = std::fs::read(&path).unwrap();
        let want = packets(&path);
        for step in [1, 977, 1 << 20] {
            let got = if name.contains("mp2") { cut(mpeg::Mpeg, &data, step) } else if name.contains("aac") { cut(adts::Adts, &data, step) } else { cut(ac3::Ac3, &data, step) };
            assert_eq!(got.iter().map(|p| p.data.len()).collect::<Vec<_>>(), want.iter().map(|p| p.0).collect::<Vec<_>>(), "{name} by {step}");
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// The times of the packets alone give what FFmpeg makes with skip counts.
#[test]
fn an_mp3_is_trimmed_by_its_times() {
    for (name, args) in [("g.mp3", &["-b:a", "192k"][..]), ("h.mp3", &["-q:a", "5"]), ("i.mp3", &["-ar", "24000", "-ac", "1"])] {
        let path = made(name, args);
        let data = std::fs::read(&path).unwrap();
        let start = data.windows(4).position(|w| mpeg::Header::parse(w).is_some_and(|h| h.layer == 3)).unwrap();
        let h = mpeg::Header::parse(&data[start..]).unwrap();
        let x = start + h.xing();
        assert!(matches!(&data[x..x + 4], b"Xing" | b"Info"));
        let be = |at: usize, n: usize| data[at..at + n].iter().fold(0i64, |v, b| v << 8 | i64::from(*b));
        let (frames, pad) = (be(x + 8, 4), be(x + 141, 3));
        let (delay, padding) = (pad >> 12, pad & 0xfff);
        let audio = cut(mpeg::Mpeg, &data[start + h.len..], 4096);
        assert_eq!(audio.len() as i64, frames);
        let length = (frames * i64::from(h.samples) - delay - padding).min(frames * i64::from(h.samples) - delay - 529);
        let p = Params { codec: Some(Codec::Mp3), rate: h.rate, channels: if h.mono { 1 } else { 2 }, ..Default::default() };
        let ours = decode(p, &audio, -(delay + 529), Some(length));
        assert!(ours == floats(&path, 0), "{name}: {} samples for {}", ours.len(), floats(&path, 0).len());
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn ac3_as_ffmpeg() {
    for name in ["j.ac3", "k.eac3"] {
        let path = made(name, &["-ar", "48000", "-b:a", "192k"]);
        let audio = cut(ac3::Ac3, &std::fs::read(&path).unwrap(), 5000);
        let h = ac3::Header::parse(&audio[0].data).unwrap();
        assert_eq!((h.enhanced, h.channels, h.rate, h.samples), (name.contains("eac3"), 2, 48_000, 1536));
        let p = Params { codec: Some(if h.enhanced { Codec::Eac3 } else { Codec::Ac3 }), rate: h.rate, channels: h.channels, ..Default::default() };
        assert!(decode(p, &audio, 0, None) == floats(&path, 0));
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn times_go_to_the_first_frame_that_begins() {
    let mut c = Cutter::new(mpeg::Mpeg);
    let mut frame = vec![0; 417];
    frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
    let stream = frame.repeat(6);
    // The second piece begins in a frame, the third holds the start of none.
    for (from, to, t) in [(0, 500, 10), (500, 900, 20), (900, 1100, 30), (1100, stream.len(), 40)] { c.push(&stream[from..to], Some(t)); }
    c.end();
    let (mut p, mut times) = (Packet::default(), vec![]);
    while c.pop(&mut p) { times.push(p.time); }
    assert_eq!(times, [Some(10), None, Some(20), Some(40), None, None]);
}

#[test]
fn junk_ends() {
    let mut x = 1u32;
    let noise: Vec<u8> = (0..300_000).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as u8 }).collect();
    cut(mpeg::Mpeg, &noise, 1000);
    cut(ac3::Ac3, &noise, 1000);
    cut(adts::Adts, &noise, 1000);
}

#[test]
fn a_reader_reads() {
    let data: Vec<u8> = (0..200_000u32).map(|v| (v * 7 >> 3) as u8).collect();
    let mut r = Reader::new(std::io::Cursor::new(data.clone())).unwrap();
    assert_eq!((r.be32().unwrap(), r.le24().unwrap(), r.at()), (u32::from_be_bytes(data[..4].try_into().unwrap()), u32::from_le_bytes([data[4], data[5], data[6], 0]), 7));
    assert_eq!(r.peek(100).unwrap(), &data[7..107]);
    assert_eq!(r.bytes(150_000).unwrap(), &data[7..150_007]);
    r.seek(65_000).unwrap();
    assert_eq!(r.u8().unwrap(), data[65_000]);
    r.seek(199_998).unwrap();
    assert!(io::cut_off(&r.be32().unwrap_err()) && io::cut_off(&r.bytes(1 << 60).unwrap_err()));
}

#[test]
fn every_name_is_ffmpegs() {
    use Codec::*;
    for c in [Mp2, Mp3, Aac, Ac3, Eac3, Vorbis, Opus, Speex, Musepack7, Musepack8, Wma1, Wma2, WmaPro, Dts].into_iter().chain(OTHERS.map(other)) {
        Decoder::open(&Params { codec: Some(c), ..Default::default() }, 1, None).err().map(|e| assert!(!e.to_string().contains("know") && !e.to_string().contains("lacks"), "{e}"));
    }
}

/// A stream's packets, out of any container FFmpeg reads.
fn taken(path: &str, frames: u32) -> Vec<Packet> {
    let data = told(path, &["-map", "0:a", "-c", "copy", "-f", "data"]);
    let mut at = 0;
    let v: Vec<_> = packets(path).iter().map(|(n, _)| { at += n; Packet { data: data[at - n..at].to_vec(), time: None, frames, end: None } }).collect();
    assert_eq!(at, data.len());
    v
}

fn find(data: &[u8], what: &[u8]) -> usize {
    data.windows(what.len()).position(|w| w == what).unwrap()
}

/// Adts frames hold a header FFmpeg's decoder reads by itself: no configuration is needed.
#[test]
fn adts_as_ffmpeg() {
    let path = made("i.aac", &["-b:a", "128k"]);
    let audio = cut(adts::Adts, &std::fs::read(&path).unwrap(), 5000);
    let p = Params { codec: Some(Codec::Aac), rate: 44_100, channels: 2, ..Default::default() };
    assert!(decode(p, &audio, 0, None) == floats(&path, 0));
    std::fs::remove_file(path).unwrap();
}

/// The largest difference, as a share of full scale, and how many samples from the first there are that differ.
fn apart(a: &[i32], b: &[i32]) -> (f64, usize) {
    let d = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
    (f64::from(d) / 2147483648.0, a.iter().zip(b).rposition(|(a, b)| a != b).map_or(0, |n| n + 1))
}

/// The difference's level against the music's, over the first tenth of a second.
fn noise(a: &[i32], b: &[i32]) -> f64 {
    let sum = |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).take(8820).map(|(a, b)| f(f64::from(*a), f64::from(*b)).powi(2)).sum::<f64>();
    10.0 * (sum(&|a, b| a - b) / sum(&|_, b| b)).log10()
}

/// Opened, played whole, then from a place in the middle, with the codec's lead.
fn whole_and_sought(name: &str, p: &Params, packets: &[Packet], first: i64, length: Option<i64>, want: &[i32]) -> f64 {
    let ours = decode(p.clone(), packets, first, length);
    let frames = packets[0].frames;
    let n = p.channels as usize;
    println!("{name}: {} samples for {}, apart {:?}", ours.len(), want.len(), apart(&ours, want));
    for lead in [0, 1, 2, 3, 4, 10, 20, 30, 40, 58] {
        let k = 60;
        let mut d = Decoder::open(p, p.rate, length).unwrap();
        for q in &packets[..3] { d.send_data(&q.data, None); while let Got::Frame(_) = d.receive() {} }
        d.reset();
        let (mut out, mut at) = (vec![], None);
        for (i, q) in packets.iter().enumerate().skip(k - lead) {
            assert!(d.send_data(&q.data, Some(first + i as i64 * i64::from(frames))));
            while let Got::Frame(a) = d.receive() { at = at.or(a.at); a.interleave(&mut out, n); }
        }
        let target = first + k as i64 * i64::from(frames);
        let from = at.unwrap();
        let cut = (target - from).max(0) as usize * n;
        println!("  {lead} packets before: begins at {} from there, apart {:?}, noise {:.0} dB", from - target, apart(&out[cut..], &want[(target.max(from) as usize) * n..]), noise(&out[cut..], &want[(target.max(from) as usize) * n..]));
    }
    noise(&ours, want)
}

/// How the times do for codecs in containers. Prints figures, too.
#[test]
fn others_by_their_times() {
    let path = made("l.m4a", &["-b:a", "160k"]);
    let p = Params { codec: Some(Codec::Aac), rate: 44_100, channels: 2, extra: vec![0x12, 0x10], ..Default::default() };
    let want = floats(&path, 0);
    whole_and_sought("aac", &p, &taken(&path, 1024), -1024, Some(220_500), &want);
    assert!(decode(p, &taken(&path, 1024), -1024, Some(220_500)) == want);
    std::fs::remove_file(path).unwrap();

    let path = made("m.mka", &["-ar", "48000", "-c:a", "libopus", "-b:a", "128k"]);
    let file = std::fs::read(&path).unwrap();
    let head = &file[find(&file, b"OpusHead")..][..19];
    let skip = i64::from(u16::from_le_bytes([head[10], head[11]]));
    let p = Params { codec: Some(Codec::Opus), rate: 48_000, channels: 2, extra: head.to_vec(), ..Default::default() };
    let want = floats(&path, 0);
    whole_and_sought(&format!("opus, skip {skip}"), &p, &taken(&path, 960), -skip, Some(240_000), &want);
    assert!(decode(p, &taken(&path, 960), -skip, Some(240_000)) == want);
    std::fs::remove_file(path).unwrap();

    let path = made("n.wma", &["-c:a", "wmav2", "-b:a", "128k"]);
    let file = std::fs::read(&path).unwrap();
    let w = &file[find(&file, &[0x61, 1, 2, 0, 0x44, 0xac, 0, 0])..][..28];
    let p = Params { codec: Some(Codec::Wma2), rate: 44_100, channels: 2, bits: w[14], bit_rate: 128_000, block: u16::from_le_bytes([w[12], w[13]]).into(), tag: 0x161, extra: w[18..28].to_vec(), ..Default::default() };
    println!("wma: {:?}, times {:?}", p, &packets(&path)[..4]);
    let off = whole_and_sought("wma2", &p, &taken(&path, 2048), -4096, None, &floats(&path, 0));
    assert!(off < -80.0, "wma2: {off} dB");
    std::fs::remove_file(path).unwrap();

    let path = made("q.mka", &["-c:a", "vorbis", "-strict", "-2", "-b:a", "128k"]);
    let file = std::fs::read(&path).unwrap();
    let at = find(&file, &[0x63, 0xa2]) + 2;
    let wide = file[at].leading_zeros() as usize + 1;
    let size = file[at..at + wide].iter().fold(0, |v, b| v << 8 | usize::from(*b)) & ((1 << (7 * wide)) - 1);
    let p = Params { codec: Some(Codec::Vorbis), rate: 44_100, channels: 2, extra: file[at + wide..][..size].to_vec(), ..Default::default() };
    println!("vorbis: times {:?}", &packets(&path)[..4]);
    let off = whole_and_sought("vorbis", &p, &taken(&path, 1024), -1024, None, &floats(&path, 0));
    assert_eq!(off, f64::NEG_INFINITY, "vorbis");
    std::fs::remove_file(path).unwrap();

    let path = made("o.mp3", &["-b:a", "128k"]);
    let mut all = taken(&path, 1152);
    if all[0].data.windows(4).any(|w| w == b"Info") { all.remove(0); }
    let p = Params { codec: Some(Codec::Mp3), rate: 44_100, channels: 2, ..Default::default() };
    let off = whole_and_sought("mp3", &p, &all, -1105, Some(220_500), &floats(&path, 0));
    assert_eq!(off, f64::NEG_INFINITY, "mp3");
    std::fs::remove_file(path).unwrap();

    let path = made("p.ac3", &["-ar", "48000", "-b:a", "192k"]);
    let p = Params { codec: Some(Codec::Ac3), rate: 48_000, channels: 2, ..Default::default() };
    let off = whole_and_sought("ac3", &p, &taken(&path, 1536), 0, None, &floats(&path, 0));
    // Its dither is random.
    assert!(off < -40.0, "ac3: {off} dB");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn contents_tell_the_format() {
    use sniff::Kind as K;
    for (name, args, kind) in [("r.mp3", &["-b:a", "128k"][..], K::Mp3), ("s.mp2", &["-b:a", "192k"], K::Mp3), ("t.ac3", &["-b:a", "192k"], K::Ac3), ("u.eac3", &["-b:a", "192k"], K::Ac3), ("v.m4a", &["-b:a", "128k"], K::Mp4),
        ("w.mka", &["-c:a", "aac"], K::Matroska), ("d.aac", &["-b:a", "96k"], K::Adts), ("x.wma", &["-c:a", "wmav2"], K::Asf), ("y.tta", &[], K::Tta), ("z.flac", &[], K::Flac), ("a.ts", &["-c:a", "mp2"], K::Ts), ("b.m2ts", &["-c:a", "ac3", "-mpegts_m2ts_mode", "1"], K::Ts), ("c.wav", &[], K::Riff)] {
        let path = made(name, args);
        assert_eq!(sniff::sniff(&mut Reader::open(&path).unwrap(), "xyz").unwrap(), Some(kind), "{name}");
        std::fs::remove_file(path).unwrap();
    }
}

/// A recording cut within a packet or damaged at its start, and a film with an atom of its maker's in front.
#[test]
fn contents_that_begin_oddly() {
    let told = |d: &[u8]| sniff::sniff(&mut Reader::new(std::io::Cursor::new(d.to_vec())).unwrap(), "").unwrap();
    let mut packet = [0x11u8; 188];
    packet[0] = 0x47;
    let mut stream = packet.repeat(40);
    assert_eq!(told(&stream[100..]), Some(sniff::Kind::Ts));
    stream[2 * 188] = 0;
    assert_eq!(told(&stream), Some(sniff::Kind::Ts));
    let film = [&[0, 0, 0, 16][..], b"abcd", &[0; 8], &[0, 0, 0, 16], b"moov", &[0; 8]].concat();
    assert_eq!(told(&film), Some(sniff::Kind::Mp4));
    assert_eq!(told(b"plain text, and nothing else"), None);
}

/// Files listed in `BARFOO_REAL`, which are only read: frames against what their Xing header counts, and for some all samples
/// against FFmpeg's, made from a copy.
#[test]
#[ignore]
fn real_mp3s() {
    let (mut junk, mut counts, mut same) = (0, 0, 0);
    let list = std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap();
    for (i, path) in list.lines().enumerate() {
        let data = std::fs::read(path).unwrap();
        let mut at = 0;
        while let Some(n) = sniff::tag(&data[at..]) { at += n as usize; }
        let h = mpeg::Header::parse(&data[at..]).unwrap();
        let x = at + h.xing();
        let be = |at: usize, n: usize| data[at..at + n].iter().fold(0i64, |v, b| v << 8 | i64::from(*b));
        let (mut frames, mut delay, mut padding, mut lame, mut start) = (None, 0, 0, false, at);
        if matches!(&data[x..x + 4], b"Xing" | b"Info") {
            start = at + h.len;
            let flags = be(x + 4, 4);
            frames = (flags & 1 == 1).then(|| be(x + 8, 4));
            let y = x + 8 + (0..4).map(|b| if flags >> b & 1 == 0 { 0 } else if b == 2 { 100 } else { 4 }).sum::<usize>();
            lame = [&b"LAME"[..], b"Lavf", b"Lavc"].contains(&&data[y..y + 4]);
            if lame { (delay, padding) = (be(y + 21, 3) >> 12, be(y + 21, 3) & 0xfff); }
        }
        let mut c = Cutter::new(mpeg::Mpeg);
        let (mut p, mut all) = (Packet::default(), vec![]);
        let end = if data[data.len() - 128..].starts_with(b"TAG") { data.len() - 128 } else { data.len() };
        c.push(&data[start..end], None);
        c.end();
        while c.pop(&mut p) { all.push(p.clone()); }
        let over = end - start - all.iter().map(|p| p.data.len()).sum::<usize>();
        junk += usize::from(over > 0);
        if frames.is_some_and(|f| f == all.len() as i64) { counts += 1 } else { println!("{i}: {} frames, header {frames:?}, junk {over}", all.len()); }
        if i % 5 == 0 {
            let spf = i64::from(h.samples);
            let first = if lame { -(delay + 529) } else { 0 };
            let whole = all.len() as i64 * spf;
            let length = if lame { (whole - delay - padding).min(whole + first) } else { whole };
            let copy = std::env::temp_dir().join(format!("barfoo-demux-{}-real.mp3", std::process::id())).to_string_lossy().into_owned();
            std::fs::write(&copy, &data).unwrap();
            let p = Params { codec: Some(Codec::Mp3), rate: h.rate, channels: if h.mono { 1 } else { 2 }, ..Default::default() };
            let (ours, want) = (decode(p, &all, first, Some(length)), floats(&copy, 0));
            println!("{i}: {} samples for {}, apart {:?}, lame {lame}, delay {delay}, padding {padding}", ours.len(), want.len(), apart(&ours, &want));
            same += usize::from(ours == want);
            std::fs::remove_file(copy).unwrap();
        }
    }
    println!("{} files, {junk} with junk, {counts} counts right, {same} the same", list.lines().count());
}

#[test]
#[ignore]
fn real_kinds() {
    let mut n = std::collections::BTreeMap::<(String, String), usize>::new();
    for path in std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap().lines() {
        let ext = path.rsplit_once('.').unwrap().1.to_lowercase();
        let kind = Reader::open(path).and_then(|mut r| sniff::sniff(&mut r, "")).map_or_else(|e| e.to_string(), |k| format!("{k:?}"));
        *n.entry((ext, kind)).or_default() += 1;
    }
    println!("{n:?}");
}
