//! Streams that FFmpeg makes and takes apart, and made-up ones as discs have them.

use super::*;
use crate::demux::{open, open_reader, Input};
use std::collections::HashMap;
use std::io::Cursor;
use crate::testing::{ffmpeg, path, sum};

/// What FFmpeg makes of some seconds of sound.
fn made(name: &str, channels: usize, rate: u32, args: &[&str]) -> String {
    let sound: Vec<_> = (0..channels).map(|c| format!("0.3*sin({}*2*PI*t*(1+t))+0.02*random({c})", 200 + 90 * c)).collect();
    let source = format!("aevalsrc={}:s={rate}:d=4:c={}", sound.join("|"), ["", "mono", "stereo", "", "quad(side)", "5.0(side)", "5.1(side)", "", "7.1"][channels]);
    let path = path(name);
    ffmpeg(&[&["-f", "lavfi", "-i", &source, "-strict", "-2"][..], args, &[&path]].concat());
    path
}

/// Stamp, size and sum of FFmpeg's packets of the last of these streams, counted among those with sound. It gives nothing of a
/// core without its TrueHD.
fn theirs(path: &str, streams: &[usize]) -> Vec<(i64, usize, u32)> {
    let to = format!("{path}.txt");
    let maps: Vec<_> = streams.iter().flat_map(|s| ["-map".to_string(), format!("0:a:{s}")]).collect();
    let maps: Vec<_> = maps.iter().map(String::as_str).collect();
    ffmpeg(&[&["-copyts", "-correct_ts_overflow", "0", "-f", "mpegts", "-i", path][..], &maps, &["-c", "copy", "-f", "framecrc", &to]].concat());
    let last = format!("{},", streams.len() - 1);
    let text = std::fs::read_to_string(&to).unwrap();
    std::fs::remove_file(to).unwrap();
    assert!(text.contains("#tb 0: 1/90000"), "{path}");
    text.lines().filter(|l| l.starts_with(&last)).map(|l| {
        let f: Vec<_> = l.split(',').map(str::trim).collect();
        (f[2].parse().unwrap(), f[4].parse().unwrap(), u32::from_str_radix(&f[5][2..], 16).unwrap())
    }).collect()
}

impl Ts {
    /// The stream with this PID, from the beginning, and its number. One of TrueHD has its AC-3 core under the same: `core` takes
    /// that.
    fn choose(&mut self, pid: u16, core: bool) -> Result<usize> {
        let i = self.found.iter().position(|f| (f.listed.pid, f.listed.core) == (pid, core)).ok_or_else(|| anyhow::anyhow!("it is missing"))?;
        self.select(i);
        Ok(i)
    }
}

fn ours(ts: &mut Ts) -> Vec<Packet> {
    let (mut p, mut v) = (Packet::default(), vec![]);
    while ts.read(&mut p).unwrap() {
        v.push(p.clone());
    }
    v
}

fn all(i: &mut Input) -> Vec<Packet> {
    let (mut p, mut v) = (Packet::default(), vec![]);
    while i.read(&mut p).unwrap() {
        v.push(p.clone());
    }
    v
}

/// The same packets from ours' first on, with the same stamps where they have their own. Says how many more FFmpeg has before and
/// behind.
fn as_ffmpeg(what: &str, ours: &[Packet], theirs: &[(i64, usize, u32)]) -> (usize, usize) {
    let have: Vec<_> = ours.iter().map(|p| (p.data.len(), sum(&p.data))).collect();
    let skip = theirs.iter().position(|t| (t.1, t.2) == have[0]).unwrap_or_else(|| panic!("{what}: FFmpeg hasn't the first packet, {:x?}, but {:x?}", have[0], theirs[0]));
    let rest = &theirs[skip..];
    for (i, ((h, p), t)) in have.iter().zip(ours).zip(rest).enumerate() {
        assert_eq!(*h, (t.1, t.2), "{what}, packet {i} of {} and {}", ours.len(), rest.len());
        // FFmpeg counts on where they start again.
        assert!(p.time.is_none_or(|time| time == t.0.rem_euclid(WRAP)), "{what}, packet {i}: {:?} for {}", p.time, t.0);
    }
    assert!(rest.len() >= ours.len(), "{what}: {} packets for {}", ours.len(), rest.len());
    (skip, rest.len() - ours.len())
}

/// Read whole its packets follow each other from 0 on, and from other places on they are the same.
fn sought_as_whole(what: &str, i: &mut Input) {
    let whole = all(i);
    let (codec, clock) = (i.stream().params.codec.unwrap(), i64::from(i.stream().clock));
    let end = whole.iter().fold(0, |at, p| {
        assert!(p.frames > 0 && p.time == Some(at), "{what}: {:?} for {at}", p.time);
        at + i64::from(p.frames)
    });
    let length = i.stream().length;
    assert!(matches!(length, Length::Given(l) if l.abs_diff(end) <= 2), "{what}: {length:?} for {end}");
    let lead = preroll(&i.stream().params, whole[0].frames);
    for to in [end / 2, 0, 1, clock / 3, end / 7 * 6, end - 1, end + clock, -5, 2 * clock + 7] {
        i.seek(to as f64 / clock as f64).unwrap();
        let got = all(i);
        let (first, n) = (got[0].time.unwrap(), whole.len() - got.len());
        assert!(got.iter().zip(&whole[n..]).all(|(a, b)| (a.time, a.frames, &a.data) == (b.time, b.frames, &b.data)), "{what}, {to}");
        // MLP has a sync every 128 units at most.
        let many = if codec == Codec::TrueHd { 129 } else { 1 };
        let want = (to - lead).clamp(0, end - 1);
        assert!(first <= want && want - first <= many * i64::from(whole[0].frames), "{what}: {first} for {to}");
    }
    assert!(i.damage().is_empty(), "{what}");
}

const DISC: &[&str] = &["-mpegts_m2ts_mode", "1"];

/// All that FFmpeg's muxer and barfoo both know, alone and beside another stream.
#[test]
fn ffmpegs_streams_as_ffmpeg() {
    let list: [(&str, usize, u32, Codec, &[&str], &[&str]); 21] = [
        ("mp2.ts", 2, 48_000, Codec::Mp2, &["-c:a", "mp2"], &[]),
        ("mp2.ts", 1, 24_000, Codec::Mp2, &["-c:a", "mp2"], &[]),
        ("mp3.ts", 2, 44_100, Codec::Mp3, &["-c:a", "libmp3lame", "-q:a", "3"], &[]),
        ("aac.ts", 2, 44_100, Codec::Aac, &["-c:a", "aac"], &[]),
        ("aac.ts", 6, 48_000, Codec::Aac, &["-c:a", "aac"], &["-mpegts_flags", "system_b"]),
        ("ac3.ts", 6, 48_000, Codec::Ac3, &["-c:a", "ac3"], &[]),
        ("ac3.ts", 2, 44_100, Codec::Ac3, &["-c:a", "ac3"], &["-mpegts_flags", "system_b"]),
        ("ac3.m2ts", 6, 48_000, Codec::Ac3, &["-c:a", "ac3"], DISC),
        ("eac3.ts", 6, 48_000, Codec::Eac3, &["-c:a", "eac3"], &[]),
        ("eac3.ts", 2, 32_000, Codec::Eac3, &["-c:a", "eac3"], &["-mpegts_flags", "system_b"]),
        ("eac3.m2ts", 6, 48_000, Codec::Eac3, &["-c:a", "eac3"], DISC),
        ("dts.ts", 6, 48_000, Codec::Dts, &["-c:a", "dca", "-b:a", "1411k"], &[]),
        ("dts.m2ts", 2, 48_000, Codec::Dts, &["-c:a", "dca", "-b:a", "768k"], DISC),
        ("truehd.ts", 2, 48_000, Codec::TrueHd, &["-c:a", "truehd"], &[]),
        ("truehd.m2ts", 6, 96_000, Codec::TrueHd, &["-c:a", "truehd"], DISC),
        ("s302m.ts", 2, 48_000, Codec::Other("s302m"), &["-c:a", "s302m"], &[]),
        ("s302m.ts", 6, 48_000, Codec::Other("s302m"), &["-c:a", "s302m", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"], &[]),
        ("pcm.m2ts", 2, 48_000, Codec::BlurayPcm, &["-c:a", "pcm_bluray", "-sample_fmt", "s16"], DISC),
        ("pcm.m2ts", 6, 96_000, Codec::BlurayPcm, &["-c:a", "pcm_bluray", "-sample_fmt", "s32"], DISC),
        ("pcm.m2ts", 8, 48_000, Codec::BlurayPcm, &["-c:a", "pcm_bluray", "-sample_fmt", "s32"], DISC),
        ("pcm.m2ts", 1, 192_000, Codec::BlurayPcm, &["-c:a", "pcm_bluray", "-sample_fmt", "s16"], DISC),
    ];
    for (i, (name, channels, rate, codec, args, more)) in list.into_iter().enumerate() {
        let what = format!("{name}, {channels} at {rate}, {more:?}");
        let two: &[&str] = &["-map", "0:a", "-map", "0:a", "-metadata:s:a:1", "language=deu"];
        for beside in [&[][..], two].into_iter().skip(usize::from(i % 4 != 0)) {
            let path = made(name, channels, rate, &[beside, args, more].concat());
            let mut ts = Ts::new(Reader::open(&path).unwrap()).unwrap();
            let streams = ts.info.streams.clone();
            assert_eq!(streams.len(), if beside.is_empty() { 1 } else { 2 }, "{what}");
            for (n, s) in streams.iter().enumerate() {
                let p = &s.params;
                assert_eq!((p.codec, p.rate, usize::from(p.channels)), (Some(codec), rate, channels), "{what}");
                assert!(p.mask == 0 || p.mask.count_ones() as usize == channels, "{what}");
                assert_eq!(s.tags.len(), n, "{what}");
                ts.choose(ts.found[n].listed.pid, false).unwrap();
                let got = ours(&mut ts);
                // On discs FFmpeg lists a core for each TrueHD.
                let its = if codec == Codec::TrueHd && more == DISC { 2 * n } else { n };
                assert_eq!(as_ffmpeg(&what, &got, &theirs(&path, &[its])), (0, 0), "{what}");
                assert!(got[0].time.is_some() && ts.damage().is_empty(), "{what}");
                let mut i = Input::new(open_reader(Reader::open(&path).unwrap(), "", Want::Tags).unwrap(), n);
                assert_eq!(i.stream().tags, s.tags);
                sought_as_whole(&what, &mut i);
            }
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// Makes a transport stream.
struct Maker {
    out: Vec<u8>,
    form: Form,
    counters: HashMap<u16, u8>,
    /// Packets of the picture after each of the others.
    picture: usize,
}

impl Maker {
    fn new(form: Form, picture: usize) -> Self {
        Maker { out: vec![], form, counters: HashMap::new(), picture }
    }

    /// Takes as much of `data` as a packet holds.
    fn packet<'a>(&mut self, pid: u16, begins: bool, data: &'a [u8]) -> &'a [u8] {
        let (now, rest) = data.split_at(data.len().min(184));
        let counter = self.counters.entry(pid).or_default();
        self.out.extend(&[0x12, 0x34, 0x56, 0x78][..self.form.lead]);
        self.out.extend([0x47, u8::from(begins) << 6 | (pid >> 8) as u8, pid as u8, *counter | if now.len() < 184 { 0x30 } else { 0x10 }]);
        *counter = *counter + 1 & 15;
        if now.len() < 184 {
            let spare = 183 - now.len();
            self.out.push(spare as u8);
            self.out.extend((0..spare).map(|i| if i == 0 { 0 } else { 0xff }));
        }
        self.out.extend(now);
        self.out.extend(vec![0xee; self.form.size - self.form.lead - PACKET]);
        for _ in 0..if pid == 0x1011 { 0 } else { self.picture } {
            // Sync bytes and stream numbers in it are nobody's.
            self.packet(0x1011, false, &[0x47, 0x51, 0x00, 0x11].repeat(46));
        }
        rest
    }

    fn pes(&mut self, pid: u16, kind: Option<u8>, stamp: Option<i64>, known: bool, data: &[u8]) {
        let mut b = vec![0, 0, 1, if kind.is_some() { 0xfd } else { 0xbd }, 0, 0, 0x81, 0, 0];
        if let Some(t) = stamp {
            b[7] |= 0x80;
            b.extend([0x21 | (t >> 29) as u8 & 14, (t >> 22) as u8, (t >> 14) as u8 | 1, (t >> 7) as u8, (t << 1) as u8 | 1]);
        }
        if let Some(k) = kind {
            b[7] |= 1;
            b.extend([0x01, 0x81, k]);
        }
        // Room for more, as some leave.
        b.extend([0xff; 3]);
        b[8] = (b.len() - 9) as u8;
        b.extend(data);
        if known {
            let n = (b.len() - 6) as u16;
            b[4..6].copy_from_slice(&n.to_be_bytes());
        }
        let mut rest = self.packet(pid, true, &b);
        while !rest.is_empty() {
            rest = self.packet(pid, false, rest);
        }
    }

    /// A programme with these streams: PID, type and descriptors.
    fn tables(&mut self, streams: &[(u16, u8, &[u8])]) {
        let section = |table: u8, body: &[u8]| {
            let mut s = vec![0, table, 0xb0, 0, 0, 1, 0xc1, 0, 0];
            s.extend(body);
            let n = (s.len() - 4 + 4) as u16;
            s[2..4].copy_from_slice(&(0xb000 | n).to_be_bytes());
            s.extend(crc32(!0, &s[1..]).to_be_bytes());
            s
        };
        self.packet(0, true, &section(0, &[0, 0, 0xe0, 0x1f, 0, 1, 0xe1, 0]));
        // The disc's own descriptor, and one that is long, so that the table takes two packets.
        let mut body = vec![0xf0, 0x01, 0xf0, 206, 5, 4, b'H', b'D', b'M', b'V', 0x88, 198];
        body.extend([0x42; 198]);
        for (pid, kind, more) in streams {
            body.extend([*kind, 0xe0 | (pid >> 8) as u8, *pid as u8, 0xf0, more.len() as u8]);
            body.extend(*more);
        }
        let s = section(2, &body);
        let rest = self.packet(0x100, true, &s);
        assert!(self.packet(0x100, false, rest).is_empty());
    }

    fn write(&self, name: &str) -> String {
        let path = path(name);
        std::fs::write(&path, &self.out).unwrap();
        path
    }

    fn ts(&self) -> Ts {
        Ts::new(Reader::new(Cursor::new(self.out.clone())).unwrap()).unwrap()
    }
}

fn units(codec: Codec, name: &str, channels: usize, args: &[&str]) -> Vec<Vec<u8>> {
    let path = made(name, channels, 48_000, args);
    let (mut f, mut p, mut v) = (framer(codec).unwrap(), Packet::default(), vec![]);
    f.push(&std::fs::read(&path).unwrap(), None);
    f.end();
    while f.pop(&mut p) {
        v.push(p.data.clone());
    }
    std::fs::remove_file(path).unwrap();
    v
}

fn pcm(kind: u8, bits: u8, size: usize, seed: u8) -> Vec<u8> {
    let mut b = (size as u16).to_be_bytes().to_vec();
    b.extend([kind, bits << 6]);
    b.extend((0..size).map(|i| (i as u8).wrapping_mul(31) ^ seed));
    b
}

/// TrueHD with AC-3 beside it under one PID, DTS whose core and extension have PES packets of their own, E-AC-3 that adds to
/// AC-3, and PCM, with stamps that start again on the way.
#[test]
fn a_disc_as_ffmpeg() {
    let truehd = units(Codec::TrueHd, "x.thd", 6, &["-c:a", "truehd"]);
    let ac3 = units(Codec::Ac3, "x.ac3", 6, &["-c:a", "ac3"]);
    let dts = crate::dts::made::for_a_file(1, 300);
    for (form, picture) in [(FORMS[1], 3), (FORMS[0], 0), (FORMS[2], 1)] {
        let mut m = Maker::new(form, picture);
        m.tables(&[(0x1100, 0x83, &[]), (0x1101, 0x86, b"\x0a\x04eng\0"), (0x1102, 0x80, &[]), (0x1103, 0x90, &[]), (0x1104, 0x81, &[])]);
        // Mostly a second before the end of the stamps.
        let begin = if picture == 0 { 900_000 } else { WRAP - 90_000 };
        let mut events: Vec<(i64, u16, Option<u8>, &[u8])> = vec![];
        let bytes: Vec<Vec<u8>> = truehd.chunks(20).map(|u| u.concat()).collect();
        bytes.iter().enumerate().for_each(|(i, u)| events.push((i as i64 * 20 * 75, 0x1100, Some(0x72), u)));
        ac3.iter().enumerate().for_each(|(i, u)| events.extend([(i as i64 * 2880, 0x1100, Some(0x76), &u[..]), (i as i64 * 2880, 0x1104, Some(0x71), &u[..])]));
        for (i, u) in dts.iter().enumerate() {
            let core = (8..).step_by(4).find(|i| u[*i..].starts_with(&[0x64, 0x58, 0x20, 0x25])).unwrap();
            events.extend([(i as i64 * 960, 0x1101, Some(0x71), &u[..core]), (i as i64 * 960, 0x1101, Some(0x72), &u[core..])]);
        }
        let samples: Vec<_> = (0..800).map(|i| pcm(0x91, 3, 6 * 3 * 240, i as u8)).collect();
        samples.iter().enumerate().for_each(|(i, u)| events.push((i as i64 * 450, 0x1102, None, u)));
        events.sort_by_key(|e| e.0);
        for (at, pid, kind, data) in &events {
            m.pes(*pid, *kind, Some((begin + at) % WRAP), *pid != 0x1102, data);
        }
        let what = format!("{form:?}");
        let mut ts = m.ts();
        let told: Vec<_> = ts.info.streams.iter().zip(&ts.found).map(|(s, f)| (f.listed.pid, s.params.codec.unwrap(), s.params.rate, s.params.channels, s.params.bits, s.params.dts)).collect();
        let kind = frames::params(Codec::Dts, &dts[0]).unwrap();
        assert_eq!(kind.dts, Dts::Lossless);
        assert_eq!(told, [
            (0x1100, Codec::TrueHd, 48_000, 6, 24, Dts::Core), (0x1100, Codec::Ac3, 48_000, 6, 0, Dts::Core), (0x1101, Codec::Dts, kind.rate, kind.channels, kind.bits, Dts::Lossless),
            (0x1102, Codec::BlurayPcm, 48_000, 6, 24, Dts::Core), (0x1104, Codec::Ac3, 48_000, 6, 0, Dts::Core),
        ], "{what}");
        assert_eq!(ts.info.streams[2].tags, [("language".to_string(), "eng".to_string())]);
        let path = m.write("disc.m2ts");
        let list = [(0x1100, false, &truehd), (0x1100, true, &ac3), (0x1101, false, &dts), (0x1102, false, &samples), (0x1104, false, &ac3)];
        for (n, (pid, core, want)) in list.into_iter().enumerate() {
            assert_eq!(ts.choose(pid, core).unwrap(), n);
            let got = ours(&mut ts);
            assert!(got.iter().map(|p| &p.data).eq(want), "{what}, {n}: {} for {}", got.len(), want.len());
            // Packets that begin a PES packet have its stamp, whole to the tick.
            let at = |i: usize| (begin + i as i64 * [75, 2880, 960, 450, 2880][n]) % WRAP;
            assert!(got.iter().enumerate().all(|(i, p)| p.time == (n > 0 || i % 20 == 0).then(|| at(i))), "{what}, {n}");
            assert!(ts.damage().is_empty(), "{what}, {n}");
            if form.size != 204 {
                // FFmpeg's parsers give a wrong stamp to the first packet after they start again.
                let compared: Vec<_> = got.iter().map(|p| Packet { time: p.time.filter(|_| picture == 0), ..p.clone() }).collect();
                assert_eq!(as_ffmpeg(&format!("{what}, {n}"), &compared, &theirs(&path, if core { &[0, 1] } else { std::slice::from_ref(&n) })), (0, 0));
            }
            sought_as_whole(&format!("{what}, {n}"), &mut Input::new(open_reader(Reader::open(&path).unwrap(), "", Want::Audio).unwrap(), n));
            // From the middle on.
            let half = m.out.len() / 2;
            assert_eq!(ts.jump(half as u64 + 77).unwrap(), half as u64 + 77);
            let later = ours(&mut ts);
            assert!(later.len() > got.len() / 3 && later.iter().rev().zip(got.iter().rev()).all(|(a, b)| a.data == b.data && (a.time.is_none() || a.time == b.time)), "{what}, {n}");
            assert!(later[1..].iter().any(|p| p.time.is_some()) && ts.damage().is_empty(), "{what}, {n}");
        }
        assert!(ts.choose(0x1101, true).is_err() && ts.choose(0x1011, false).is_err());
        std::fs::remove_file(path).unwrap();
    }
}

/// PCM in a clip where the tables, or the clip before, have DTS, and DTS that is called PCM.
#[test]
fn contents_against_tables() {
    let (dts, mut m) = (crate::dts::made::for_a_file(3, 60), Maker::new(FORMS[1], 2));
    m.tables(&[(0x1100, 0x86, &[]), (0x1101, 0x80, &[]), (0x1102, 0x85, &[]), (0x1103, 0x86, &[])]);
    let samples: Vec<_> = (0..40).map(|i| pcm(0x34, 1, 2 * 2 * 960, i)).collect();
    let mut want = vec![];
    for (part, packets) in [&dts[..30], &samples, &dts[30..]].into_iter().enumerate() {
        for (i, p) in packets.iter().enumerate() {
            let t = part as i64 * 1_000_000 + i as i64 * 960;
            m.pes(0x1100, Some(0x72), Some(t), true, p);
            want.push((p.clone(), Some(t)));
        }
        // Another clip counts anew.
        m.counters.clear();
    }
    // One whose first clip has PCM. DTS has a PES packet for the core and one for the rest.
    let mut turned = vec![];
    for (part, packets) in [&samples, &dts, &samples].into_iter().enumerate() {
        for (i, p) in packets.iter().enumerate() {
            let core = (8..p.len() - 4).step_by(4).find(|i| p[*i..].starts_with(&[0x64, 0x58, 0x20, 0x25])).filter(|_| part == 1);
            m.pes(0x1103, Some(0x71), Some(i as i64 * 960), true, &p[..core.unwrap_or(p.len())]);
            if let Some(at) = core {
                m.pes(0x1103, Some(0x72), Some(i as i64 * 960), true, &p[at..]);
            }
            turned.push(p);
        }
        m.counters.clear();
    }
    dts.iter().enumerate().for_each(|(i, p)| m.pes(0x1101, None, Some(i as i64 * 960), true, p));
    samples.iter().enumerate().for_each(|(i, p)| m.pes(0x1102, None, Some(i as i64 * 960), true, p));
    let mut ts = m.ts();
    assert_eq!(ts.info.streams.iter().map(|s| s.params.codec.unwrap()).collect::<Vec<_>>(), [Codec::Dts, Codec::Dts, Codec::BlurayPcm, Codec::BlurayPcm]);
    ts.choose(0x1100, false).unwrap();
    assert!(ours(&mut ts).into_iter().map(|p| (p.data, p.time)).eq(want));
    assert!(ts.damage().is_empty());
    for (pid, want) in [(0x1101, &dts), (0x1102, &samples)] {
        ts.choose(pid, false).unwrap();
        assert!(ours(&mut ts).iter().map(|p| &p.data).eq(want));
    }
    ts.choose(0x1103, false).unwrap();
    assert!(ours(&mut ts).iter().map(|p| &p.data).eq(turned));
    assert!(ts.damage().is_empty());
}

/// What is missing costs the frames it was in, and is told; what is there twice isn't.
#[test]
fn missing_and_repeated_packets() {
    let ac3 = units(Codec::Ac3, "y.ac3", 2, &["-c:a", "ac3"]);
    let mut m = Maker::new(FORMS[0], 1);
    m.tables(&[(0x1100, 0x81, &[])]);
    // Frames that go on in the next PES packet.
    let bytes = ac3.concat();
    bytes.chunks(1000).enumerate().for_each(|(i, d)| m.pes(0x1100, None, Some(i as i64), true, d));
    let packets = m.out.as_chunks::<PACKET>().0.to_vec();
    let read = |packets: &[[u8; PACKET]]| {
        let mut ts = Ts::new(Reader::new(Cursor::new(packets.concat())).unwrap()).unwrap();
        ts.choose(0x1100, false).unwrap();
        (ours(&mut ts), ts.damage())
    };
    let wanted: Vec<_> = (3..packets.len()).filter(|i| packets[*i][2] == 0).collect();
    assert_eq!(read(&packets).0.len(), ac3.len());
    let mut twice = packets.clone();
    for i in wanted.iter().rev().step_by(3) {
        twice.insert(*i, packets[*i]);
    }
    let (got, damage) = read(&twice);
    assert!(got.iter().map(|p| &p.data).eq(&ac3) && damage.is_empty());
    for n in [1, 2, 5, 14] {
        let mut less = packets.clone();
        let at = wanted.len() / 2;
        less.drain(wanted[at]..wanted[at] + n);
        let (got, damage) = read(&less);
        assert!(!damage.is_empty() && got.len() + 4 + n >= ac3.len() && got.len() < ac3.len(), "{n}: {} of {}, {damage:?}", got.len(), ac3.len());
        assert!(got.iter().all(|p| ac3.contains(&p.data)), "{n}");
    }
    // A hole of zeros, and junk of an odd length.
    for hole in [vec![0; 200_000], vec![0x47; 12_345], (0..70_001u32).map(|i| (i * i >> 7) as u8).collect()] {
        let half = packets.len() / 2 * PACKET;
        let mut out = m.out.clone();
        out.splice(half..half + 1000, hole);
        let mut ts = Ts::new(Reader::new(Cursor::new(out)).unwrap()).unwrap();
        ts.choose(0x1100, false).unwrap();
        let got = ours(&mut ts);
        assert!(got.len() + 6 >= ac3.len() && got.iter().all(|p| ac3.contains(&p.data)) && !ts.damage().is_empty(), "{} of {}", got.len(), ac3.len());
    }
}

/// PCM that comes twice isn't damage, nor is an empty packet, and a hole in a PES packet that doesn't say how long it is is.
#[test]
fn holes_in_pcm() {
    for known in [true, false] {
        let mut m = Maker::new(FORMS[1], 0);
        m.tables(&[(0x1102, 0x80, &[])]);
        let samples: Vec<_> = (0..60).map(|i| pcm(0x31, 1, 2 * 2 * 240, i)).collect();
        samples.iter().enumerate().for_each(|(i, p)| m.pes(0x1102, None, Some(i as i64 * 450), known, p));
        let units = m.out.as_chunks::<192>().0.to_vec();
        let read = |units: &[[u8; 192]]| {
            let mut ts = Ts::new(Reader::new(Cursor::new(units.concat())).unwrap()).unwrap();
            ts.choose(0x1102, false).unwrap();
            (ours(&mut ts), ts.damage())
        };
        let twice: Vec<_> = units.iter().flat_map(|u| [*u, *u]).collect();
        let (got, damage) = read(&twice);
        assert!(got.iter().map(|p| &p.data).eq(&samples) && damage.is_empty(), "{known}: {damage:?}");
        // One that only counts, and brings nothing.
        let (mut more, half) = (units.clone(), units.len() / 2);
        let mut empty = [0xff; 192];
        empty[4..10].copy_from_slice(&[0x47, 0x11, 0x02, 0x30 | units[half][7] & 15, 183, 0]);
        more[half..].iter_mut().for_each(|u| u[7] = u[7] & 0xf0 | u[7] + 1 & 15);
        more.insert(half, empty);
        let (got, damage) = read(&more);
        assert!(got.iter().map(|p| &p.data).eq(&samples) && damage.is_empty(), "{known}: {damage:?}");
        // The third of one's packets is missing.
        let begins = (3..units.len()).filter(|i| units[*i][5] & 0x40 != 0).nth(30).unwrap();
        let mut less = units.clone();
        less.remove(begins + 2);
        let (got, damage) = read(&less);
        let last = if known { 30 } else { 29 };
        assert_eq!((got.len(), damage), (60, vec![last * 450]), "{known}");
        assert!(got.iter().zip(&samples).enumerate().all(|(i, (p, want))| (p.data == *want) == (i != 30)));
    }
}

/// Without tables, and with one that doesn't say what the private data is, the contents tell.
#[test]
fn contents_without_tables() {
    let ac3 = units(Codec::Ac3, "untold.ac3", 2, &["-c:a", "ac3"]);
    for table in [false, true] {
        let mut m = Maker::new(FORMS[0], 1);
        if table {
            m.tables(&[(0x1102, 0x06, b"\x0a\x04eng\0")]);
        }
        ac3.iter().enumerate().for_each(|(i, p)| m.pes(0x1102, None, Some(i as i64 * 2880), true, p));
        let mut ts = m.ts();
        assert_eq!((ts.info.streams.len(), ts.choose(0x1102, false).unwrap()), (1, 0));
        assert_eq!(ts.info.streams[0].params.codec, Some(Codec::Ac3));
        assert!(ours(&mut ts).iter().map(|p| &p.data).eq(&ac3));
    }
}

/// TrueHD is known by itself too, with the AC-3 under its PID and without.
#[test]
fn truehd_without_tables() {
    let truehd = units(Codec::TrueHd, "untold.thd", 6, &["-c:a", "truehd"]);
    let ac3 = units(Codec::Ac3, "beside.ac3", 6, &["-c:a", "ac3"]);
    for beside in [true, false] {
        let mut m = Maker::new(FORMS[1], 1);
        let mut next = ac3.iter().enumerate().filter(|_| beside).peekable();
        for (i, u) in truehd.chunks(20).enumerate() {
            while let Some((n, a)) = next.next_if(|(n, _)| n * 2880 <= i * 1500) {
                m.pes(0x1100, Some(0x76), Some(n as i64 * 2880), true, a);
            }
            m.pes(0x1100, Some(0x72), Some(i as i64 * 1500), true, &u.concat());
        }
        let mut ts = m.ts();
        let codecs: Vec<_> = ts.info.streams.iter().map(|s| s.params.codec.unwrap()).collect();
        assert_eq!(codecs, if beside { &[Codec::TrueHd, Codec::Ac3][..] } else { &[Codec::TrueHd] });
        ts.choose(0x1100, false).unwrap();
        assert!(ours(&mut ts).iter().map(|p| &p.data).eq(&truehd));
    }
}

/// A Blu-ray's PCM in a loose clip plays, from any place.
#[test]
fn a_clip_with_pcm_plays() {
    // The layout, its channels, and how it is stored.
    for (kind, channels, bits, size) in [(0x31u8, 2, 1u8, 2 * 2 * 240), (0x91, 6, 3, 6 * 3 * 240), (0x11, 1, 3, 2 * 3 * 240)] {
        let mut m = Maker::new(FORMS[1], 1);
        m.tables(&[(0x1102, 0x80, &[])]);
        let packets: Vec<_> = (0..300).map(|i| pcm(kind, bits, size, i as u8)).collect();
        packets.iter().enumerate().for_each(|(i, p)| m.pes(0x1102, None, Some(9000 + i as i64 * 450), true, p));
        let (mut unpacker, mut want) = (crate::bluray::lpcm::Unpacker::default(), Vec::new());
        packets.iter().for_each(|p| assert!(unpacker.unpack(p, &mut want).is_some()));
        let path = m.write(&format!("loose-{kind}.m2ts"));
        let mut d = crate::decode::Decoder::open(&path, 0).unwrap();
        assert_eq!((d.codec.as_str(), d.fmt.rate, d.fmt.channels, d.fmt.bits), ("pcm_bluray", 48_000, channels, if bits == 1 { 16 } else { 24 }));
        for at in [0, 100, 240 * 150 + 7, 240 * 299] {
            if at > 0 {
                d.seek(at as f64 / 48_000.0).unwrap();
            }
            let mut got = Vec::new();
            while let Some(b) = d.next().unwrap() {
                got.extend_from_slice(&b.data);
            }
            assert!(got == want[at * usize::from(channels)..], "{kind:x} from {at}: {} of {}", got.len(), want.len());
        }
        std::fs::remove_file(path).unwrap();
    }
}

/// A programme that has no table doesn't make it read on for one.
#[test]
fn a_programme_without_a_table() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static FARTHEST: AtomicU64 = AtomicU64::new(0);
    struct Watched(Cursor<Vec<u8>>);
    impl std::io::Read for Watched {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(to)?;
            FARTHEST.fetch_max(self.0.position(), Relaxed);
            Ok(n)
        }
    }
    impl std::io::Seek for Watched {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut m = Maker::new(FORMS[0], 0);
    let mut s = vec![0, 0, 0xb0, 17, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 2, 0xe2, 0];
    s.extend(crc32(!0, &s[1..]).to_be_bytes());
    m.packet(0, true, &s);
    m.tables(&[(0x1102, 0x81, &[])]);
    let ac3 = units(Codec::Ac3, "p.ac3", 2, &["-c:a", "ac3"]);
    ac3.iter().enumerate().for_each(|(i, p)| m.pes(0x1102, None, Some(i as i64 * 2880), true, p));
    while m.out.len() < 16 << 20 {
        m.packet(0x1011, false, &[0; 184]);
    }
    let mut ts = Ts::new(Reader::new(Watched(Cursor::new(m.out))).unwrap()).unwrap();
    assert!(FARTHEST.load(Relaxed) < NEAR + (1 << 20), "{}", FARTHEST.load(Relaxed));
    ts.choose(0x1102, false).unwrap();
    assert!(ours(&mut ts).iter().map(|p| &p.data).eq(&ac3));
}

/// Sound that begins far into the picture, and pauses: nothing of it is lost by looking for it, nor called damage.
#[test]
fn sound_with_long_pauses() {
    let ac3 = units(Codec::Ac3, "q.ac3", 2, &["-c:a", "ac3"]);
    let pause = |m: &mut Maker, bytes: usize| {
        let end = m.out.len() + bytes;
        while m.out.len() < end {
            m.packet(0x1011, false, &[0; 184]);
        }
    };
    // Near the end there is sound, or none.
    for (middle, end) in [(12 << 20, 0), (3 << 20, 18 << 20)] {
        let mut m = Maker::new(FORMS[1], 40);
        m.tables(&[(0x1102, 0x81, &[])]);
        pause(&mut m, 6 << 20);
        for (i, p) in ac3.iter().enumerate() {
            if i == ac3.len() / 2 {
                pause(&mut m, middle);
            }
            m.pes(0x1102, None, Some(5000 + i as i64 * 2880), true, p);
        }
        pause(&mut m, end);
        let mut d = open_reader(Reader::new(Cursor::new(m.out)).unwrap(), "m2ts", Want::Audio).unwrap();
        assert_eq!(d.info().streams[0].length, Length::Given(ac3.len() as i64 * 1536));
        let mut p = Packet::default();
        for to in [0, 1, ac3.len() / 3, ac3.len() / 2, ac3.len() - 1] {
            d.seek(to as i64 * 1536 + 7).unwrap();
            for (i, want) in ac3.iter().enumerate().skip(to.saturating_sub(1)) {
                assert!(d.read(&mut p).unwrap() && (p.time, &p.data) == (Some(i as i64 * 1536), want), "{to}, {i}: {:?}", p.time);
            }
            assert!(!d.read(&mut p).unwrap() && d.damage().is_empty(), "{to}");
        }
    }
}

/// What is altered or cut off neither stops it nor makes it go on for ever.
#[test]
fn damaged_streams_end() {
    let dts = crate::dts::made::for_a_file(2, 20);
    let truehd = units(Codec::TrueHd, "z.thd", 2, &["-c:a", "truehd"]);
    let mut m = Maker::new(FORMS[1], 1);
    m.tables(&[(0x1100, 0x83, &[]), (0x1101, 0x86, b"\x0a\x04eng\0"), (0x1102, 0x80, &[])]);
    for i in 0..20 {
        m.pes(0x1100, Some(0x72), Some(i as i64 * 960), true, &truehd[i * 10..i * 10 + 10].concat());
        m.pes(0x1101, Some(0x72), Some(i as i64 * 960), true, &dts[i]);
        m.pes(0x1102, None, Some(i as i64 * 960), i % 2 == 0, &pcm(0x34, 1, 2 * 2 * 960, 1));
    }
    let mut rng = crate::mlp::made::Rng(5);
    let mut below = |n: usize| rng.from(0, n as i64 - 1) as usize;
    let begun = std::time::Instant::now();
    let mut read = 0;
    for i in 0..6000 {
        let mut b = m.out[..m.out.len().min(60_000)].to_vec();
        if i < 4096 {
            b[i] = below(256) as u8;
        } else if i % 2 == 0 {
            b.truncate(below(b.len()));
        }
        for _ in 0..if i < 4096 { 0 } else { below(20) } {
            if !b.is_empty() {
                let at = below(b.len());
                b[at] = below(256) as u8;
            }
        }
        let Ok(mut d) = open_reader(Reader::new(Cursor::new(b)).unwrap(), "m2ts", Want::Audio) else { continue };
        let mut p = Packet::default();
        for n in 0..d.info().streams.len() {
            d.select(n);
            while d.read(&mut p).unwrap_or(false) {
                read += 1;
            }
            let _ = d.seek(below(30_000) as i64);
            let _ = d.read(&mut p);
        }
        if begun.elapsed().as_secs() >= 5 {
            println!("{i} streams");
            break;
        }
    }
    assert!(read > 1000, "{read}");
}

/// The source fails in the middle: what came before is given, and then it says so.
#[test]
fn an_error_isnt_the_end() {
    struct Bad(Cursor<Vec<u8>>, u64);
    impl std::io::Read for Bad {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let left = self.1.saturating_sub(self.0.position()) as usize;
            if left == 0 {
                return Err(std::io::Error::other("the disc can't be read"));
            }
            let n = to.len().min(left);
            self.0.read(&mut to[..n])
        }
    }
    impl std::io::Seek for Bad {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut m = Maker::new(FORMS[1], 5);
    m.tables(&[(0x1102, 0x80, &[])]);
    (0..400).for_each(|i| m.pes(0x1102, None, Some(i * 960), true, &pcm(0x34, 1, 2 * 2 * 960, i as u8)));
    let mut ts = Ts::new(Reader::new(Bad(Cursor::new(m.out.clone()), m.out.len() as u64 / 2)).unwrap()).unwrap();
    ts.choose(0x1102, false).unwrap();
    let mut p = Packet::default();
    let mut n = 0;
    let e = loop {
        match ts.read(&mut p) {
            Ok(true) => n += 1,
            Ok(false) => panic!("the end"),
            Err(e) => break e,
        }
    };
    assert!((195..=200).contains(&n), "{n}");
    assert!(e.chain().any(|e| e.to_string().contains("can't be read")));
    assert!(Ts::new(Reader::new(Cursor::new(vec![0; 3 << 20])).unwrap()).is_err());
    assert!(open("nothing.ts", Want::Audio).is_err());
}

/// Sound that is over long before the picture has its length, and can be sought.
#[test]
fn sound_that_ends_early() {
    let mut m = Maker::new(FORMS[1], 3);
    m.tables(&[(0x1102, 0x80, &[])]);
    (0..500).for_each(|i| m.pes(0x1102, None, Some(700 + i * 450), true, &pcm(0x31, 1, 2 * 2 * 240, i as u8)));
    for _ in 0..100_000 {
        m.packet(0x1011, false, &[0; 184]);
    }
    let mut d = open_reader(Reader::new(Cursor::new(m.out)).unwrap(), "m2ts", Want::Audio).unwrap();
    assert_eq!(d.info().streams[0].length, Length::Given(500 * 240));
    let mut p = Packet::default();
    d.seek(499 * 240 + 5).unwrap();
    assert!(d.read(&mut p).unwrap() && p.time == Some(499 * 240) && !d.read(&mut p).unwrap());
}

/// Pieces of discs' clips against FFmpeg's packets. `BARFOO_TS` is a list of files, which are only read.
#[test]
#[ignore]
fn real_clips_as_ffmpeg() {
    use std::io::{Read, Seek, SeekFrom};
    let list = std::fs::read_to_string(std::env::var("BARFOO_TS").unwrap()).unwrap();
    for name in list.lines().filter(|l| !l.is_empty()) {
        let mut f = std::fs::File::open(name).unwrap();
        let len = f.metadata().unwrap().len();
        println!("{} MB: {}", len >> 20, name.rsplit(['\\', '/']).nth(3).unwrap_or(name));
        const PIECE: u64 = 24 << 20;
        for from in [0, len / 2, len.saturating_sub(PIECE)] {
            let from = from / 6144 * 6144;
            let mut b = vec![];
            f.seek(SeekFrom::Start(from)).unwrap();
            (&mut f).take(PIECE).read_to_end(&mut b).unwrap();
            let path = path("piece.m2ts");
            std::fs::write(&path, &b).unwrap();
            let mut ts = Ts::new(Reader::open(&path).unwrap()).unwrap();
            let streams = ts.info.streams.clone();
            for (n, s) in streams.iter().enumerate() {
                let p = &s.params;
                if p.rate == 0 {
                    println!("  {:#x} {:?}: nothing", ts.found[n].listed.pid, p.codec);
                    continue;
                }
                ts.select(n);
                let got = ours(&mut ts);
                let damage = ts.damage();
                let with = [n.saturating_sub(1), n];
                let theirs = theirs(&path, if n > 0 && ts.found[n - 1].listed.pid == ts.found[n].listed.pid { &with } else { &with[1..] });
                // The stamps by themselves: FFmpeg gives the first unit of TrueHD that of the units before it that it left out.
                let bare: Vec<_> = got.iter().map(|p| Packet { time: None, ..p.clone() }).collect();
                let more = as_ffmpeg(name, &bare, &theirs);
                let off: Vec<_> = got.iter().zip(&theirs[more.0..]).enumerate().filter(|(_, (p, t))| p.time.is_some_and(|time| time != t.0.rem_euclid(WRAP))).map(|(i, _)| i).collect();
                let mut kinds: Vec<_> = got.iter().filter_map(|p| frames::params(s.params.codec?, &p.data)).map(|p| (p.rate, p.channels, p.mask, p.bits, p.dts)).collect();
                kinds.dedup();
                let untimed = got.iter().filter(|p| p.time.is_none()).count();
                println!("  {:#x} {:?} {:?} {} Hz {} ch {:#x} {} bits: {} packets, {untimed} without a stamp, {} for FFmpeg, more there {more:?} of {:?}, stamps that differ {off:?}, damage {damage:?}, kinds {:?}", ts.found[n].listed.pid, p.codec.unwrap(), p.dts, p.rate, p.channels, p.mask, p.bits, got.len(), theirs.len(), theirs[..more.0 + 1].iter().map(|t| t.1).collect::<Vec<_>>(), &kinds[..kinds.len().min(6)]);
            }
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// The same files whole, where they are: how long opening and seeking takes, and whether the times agree from wherever it is read.
#[test]
#[ignore]
fn real_files_sought() {
    let list = std::fs::read_to_string(std::env::var("BARFOO_TS").unwrap()).unwrap();
    for name in list.lines().filter(|l| !l.is_empty()) {
        let begun = std::time::Instant::now();
        let mut d = open_reader(Reader::open(name).unwrap(), "m2ts", Want::Audio).unwrap();
        println!("opened in {} ms: {}", begun.elapsed().as_millis(), name.rsplit(['\\', '/']).nth(3).unwrap_or(name));
        for (n, s) in d.info().streams.clone().into_iter().enumerate().filter(|(_, s)| s.params.rate > 0) {
            let (Length::Given(len), clock) = (s.length, i64::from(s.clock)) else { println!("  {n} {:?}", s.length); continue };
            d.select(n);
            let (mut p, mut read, mut took) = (Packet::default(), HashMap::new(), vec![]);
            // From the later place first, so that they are found on different ways.
            for (i, to) in [len / 3 + clock, len / 3 + clock / 2, len / 3, len / 7 * 6, len - clock].into_iter().enumerate() {
                let begun = std::time::Instant::now();
                d.seek(to).unwrap();
                assert!(d.read(&mut p).unwrap(), "{to}");
                took.push(begun.elapsed().as_millis());
                assert!(p.time.unwrap() <= to, "{to}: {:?}", p.time);
                let mut same = 0;
                while i < 3 && p.time.unwrap() < len / 3 + 2 * clock {
                    if let Some(before) = read.insert(p.time, sum(&p.data)) {
                        assert_eq!(before, sum(&p.data), "{:?}", p.time);
                        same += 1;
                    }
                    if !d.read(&mut p).unwrap() {
                        break;
                    }
                }
                assert!(i == 0 || i > 2 || same > 5, "{i}: {same} of {}", read.len());
            }
            println!("  {n} {:?} {} Hz, {:.3} s, {} packets, seeks in {took:?} ms, damage {:?}", s.params.codec.unwrap(), s.params.rate, len as f64 / clock as f64, read.len(), d.damage());
        }
    }
}

/// How fast a disc's stream is gone through, from memory. Prints figures.
#[test]
#[ignore]
fn speed() {
    let truehd = units(Codec::TrueHd, "s.thd", 6, &["-c:a", "truehd"]);
    let mut m = Maker::new(FORMS[1], 9);
    m.tables(&[(0x1100, 0x83, &[])]);
    let mut i = 0;
    while m.out.len() < 100 << 20 {
        m.pes(0x1100, Some(0x72), Some(i * 1500), true, &truehd.chunks(20).nth(i as usize % (truehd.len() / 20)).unwrap().concat());
        i += 1;
    }
    let mut ts = m.ts();
    ts.choose(0x1100, false).unwrap();
    let mut p = Packet::default();
    let mut best = f64::MAX;
    for _ in 0..10 {
        ts.jump(0).unwrap();
        let begun = std::time::Instant::now();
        while ts.read(&mut p).unwrap() {}
        best = best.min(begun.elapsed().as_secs_f64());
    }
    let path = m.write("speed.m2ts");
    let run = |args: &[&str]| (0..5).map(|_| {
        let begun = std::time::Instant::now();
        ffmpeg(args);
        begun.elapsed()
    }).min().unwrap();
    let start = run(&["-f", "mpegts", "-i", &path, "-map", "0:a:0", "-c", "copy", "-t", "0.01", "-f", "null", "nul"]);
    let whole = run(&["-f", "mpegts", "-i", &path, "-map", "0:a:0", "-c", "copy", "-f", "null", "nul"]);
    println!("ffmpeg takes {whole:?}, and {start:?} for the beginning");
    std::fs::remove_file(path).unwrap();
    println!("{} MB in {best:.4} s, {:.0} MB/s, {} packets", m.out.len() >> 20, m.out.len() as f64 / 1e6 / best, i * 20);
}
