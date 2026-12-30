//! Files of every kind there is, damaged in every way: something plays or an error says why not, soon, and once.

use super::*;
use crate::bluray::{stream::tests as clips, units};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// What a receiver takes.
const SINK: [&str; 5] = ["ac3", "eac3", "dts", "dtshd", "truehd"];

struct Kind {
    name: String,
    subtrack: u32,
    bytes: Vec<u8>,
    /// The file itself says how long it is.
    told: bool,
}

/// Packets of Opus in Ogg pages, one on each.
fn ogg(mka: &str) -> Vec<u8> {
    let mut input = demux::open(mka, Want::Audio).unwrap();
    let mut packets = vec![(0, input.stream().params.extra.clone()), (0, b"OpusTags\x04\0\0\0test\0\0\0\0".to_vec())];
    let (mut p, mut at) = (demux::Packet::default(), 0);
    while input.read(&mut p).unwrap() {
        at += u64::from(p.frames);
        packets.push((at, p.data.clone()));
    }
    let last = packets.len() - 1;
    let page = |(i, (at, data)): (usize, &(u64, Vec<u8>))| {
        let mut lacing = vec![255; data.len() / 255];
        lacing.push((data.len() % 255) as u8);
        let flags = if i == 0 { 2 } else if i == last { 4 } else { 0 };
        let mut b = [&b"OggS\0"[..], &[flags], &at.to_le_bytes(), &[7, 0, 0, 0], &(i as u32).to_le_bytes(), &[0; 4], &[lacing.len() as u8], &lacing, data].concat();
        let sum = b.iter().fold(0u32, |c, v| (0..8).fold(c ^ u32::from(*v) << 24, |c, _| c << 1 ^ if c >> 31 == 1 { 0x04c1_1db7 } else { 0 }));
        b[22..26].copy_from_slice(&sum.to_le_bytes());
        b
    };
    packets.iter().enumerate().flat_map(page).collect()
}

/// One file of each kind, of so many seconds.
fn kinds(secs: f64) -> Vec<Kind> {
    let mut all: Vec<Kind> = Vec::new();
    let mut add = |name: &str, subtrack: u32, told: bool, bytes: Vec<u8>| all.push(Kind { name: name.into(), subtrack, bytes, told });
    let frames = (secs * 48_000.0) as usize;
    let samples = made(2, frames, 16);
    let source = Temp::new("kinds.wav", &wide_wav(48_000, 2, &samples));
    // By the `ffmpeg` program, all at once.
    let by_ffmpeg = [
        ("a.wav", "pcm_s16le", true), ("b.wav", "pcm_u8", true), ("c.wav", "pcm_s24le", true), ("d.wav", "pcm_f32le", true), ("e.wav", "adpcm_ima_wav", true),
        ("f.aiff", "pcm_s16be", true), ("g.w64", "pcm_s16le", true), ("j.flac", "flac", true), ("i.mka", "libopus", true),
        ("k.mka", "flac", true), ("l.mp4", "flac", true), ("m.m4a", "alac", true), ("n.mka", "alac", true), ("o.mov", "pcm_s24le", true), ("p.mka", "pcm_s16le", true),
        ("q.tta", "tta", true), ("r.mka", "tta", true), ("s.wv", "wavpack", true), ("t.mka", "wavpack", true), ("u.mp3", "libmp3lame", true), ("v.mp2", "mp2", false),
        ("w.m4a", "aac", true), ("x.aac", "aac", false), ("y.mka", "aac", true), ("z.ac3", "ac3", false), ("aa.eac3", "eac3", false), ("ab.mka", "eac3", true),
        ("ac.dts", "dca", false), ("ad.wav", "dca", false), ("ae.ts", "ac3", false), ("af.wma", "wmav2", true), ("ag.asf", "wmav1", true), ("ah.mka", "vorbis", true),
        ("ai.thd", "truehd", false), ("aj.mlp", "mlp", false),
    ];
    let files: Vec<Temp> = by_ffmpeg.iter().map(|(name, ..)| Temp::new(name, b"")).collect();
    let mut args = vec!["-i", source.path()];
    for ((name, codec, _), file) in by_ffmpeg.iter().zip(&files) {
        args.extend(["-c:a", codec, "-strict", "-2"]);
        if name.ends_with(".m4a") || name.ends_with(".mp4") || name.ends_with(".mov") {
            args.extend(["-movflags", "+faststart"]);
        }
        args.push(file.path());
    }
    ffmpeg(&args);
    add("h.opus", 0, false, ogg(files[by_ffmpeg.iter().position(|f| f.1 == "libopus").unwrap()].path()));
    by_ffmpeg.iter().zip(&files).for_each(|((name, _, told), file)| add(name, 0, *told, std::fs::read(&file.0).unwrap()));

    let right: Vec<i32> = samples.iter().map(|v| v >> 16).collect();
    let plan = |version, level| crate::ape::made::Plan { version, level, depth: 16, channels: 2, wide: false };
    add("ba.ape", 0, true, crate::ape::made::file(plan(3990, 2000), 48_000, &right, 10_000, &[], &[]));
    add("bb.ape", 0, true, crate::ape::made::file(plan(3950, 1000), 48_000, &right, 0, &[], &[]));
    let tak = crate::tak::made::encode(&samples, 2, 16, 48_000, crate::tak::made::Way { taps: 32, parts: 2 });
    add("bc.tak", 0, true, crate::tak::made::file(&tak, None, true, &[]));
    let shape = crate::wmal::made::Shape { rate: 48_000, channels: 2, bits: 16, mask: 3, flags: 0x1a1, block: 12_288 };
    let wma: Vec<(usize, Vec<u8>)> = crate::wmal::made::as_windows(&samples, shape.clone(), &[(16, 12)], false).into_iter().map(|p| (p.first * shape.frame(), p.data)).collect();
    add("bd.wma", 0, true, asf(&shape, frames, &wma));
    add("be.dts", 0, false, crate::dts::made::for_a_file(1, (secs * 93.75) as usize).concat());
    {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        add("bf.thd", 0, false, random_stream(&mut Rng(7), Plan { rate_code: 0, assignment: 0, units: (secs * 1200.0) as usize, spare: 0, loud: false, kind }).concat());
    }

    use crate::dsdfile::made as dsd;
    let bytes = (secs * 352_800.0) as usize;
    let bits = crate::bench::made_dsd(bytes, 2);
    add("ca.dsf", 0, true, dsd::dsf(2, 2, bytes as u64 * 8, &dsd::blocks(&bits, 2)));
    let names = [b"SLFT", b"SRGT"];
    add("cb.dff", 0, true, dsd::dff(&[dsd::prop(&names, b"DSD "), dsd::chunk(b"DSD ", &bits)]));
    let packed = crate::dst::made::frames(2, (secs * 75.0) as usize);
    add("cc.dff", 0, true, dsd::dff(&[dsd::prop(&names, b"DST "), dsd::packed(packed.len() as u32, &packed)]));
    for high in [false, true] {
        let file = Temp::new("dsd.wv", b"");
        let mut e = crate::wavpack::DsdEncoder::new(std::fs::File::create(&file.0).unwrap(), &[0, 1], 3, 352_800, high).unwrap();
        e.write(&bits).unwrap();
        e.finish().unwrap();
        add(if high { "cd.wv" } else { "ce.wv" }, 0, true, std::fs::read(&file.0).unwrap());
    }

    let of = |file: &str| std::fs::read(file).unwrap();
    add("da.iso", 1, true, of(sacd("kinds", 170, &[(0, 120), (120, 50)], &[]).path()));
    {
        use crate::dvda::tests as dvd;
        const PACKS: u32 = 140;
        let aob: Vec<u8> = (0..PACKS as u64).flat_map(|i| dvd::lpcm_pack(i * 502 * 90_000 / 48_000)).collect();
        let mut ifo = dvd::ats_ifo(1, &[(256, &[(0, PACKS - 1)])]);
        ifo[2048 + 256 + 16 + 10..][..4].copy_from_slice(&(PACKS * 502 * 15 / 8).to_be_bytes());
        add("db.iso", 10101, true, dvd::image(&[("ATS_01_0.IFO", ifo.len() as u32, ifo), ("ATS_01_1.AOB", aob.len() as u32, aob)]));
    }
    let video = crate::dvdv::tests::disc("kinds", &[(0, &[(0, 49), (50, 99), (100, 149)])], 150);
    add("dc.iso", crate::dvdv::subtrack(1, 0, 2), true, of(&video.path()));
    all
}

/// The ways: cut short, some bytes changed, a stretch of noughts, a part missing in the middle.
fn damage(bytes: &[u8], way: usize, seed: u32) -> Vec<u8> {
    let mut b = bytes.to_vec();
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    let mut random = |to: usize| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x as usize % to.max(1)
    };
    let len = b.len();
    match way {
        0 => b.truncate(len / 5 + random(len * 3 / 5)),
        1 => (0..20).for_each(|_| {
            let at = random(len);
            b[at] = random(256) as u8;
        }),
        // Mostly in the headers.
        2 => (0..4).for_each(|_| {
            let at = random(len.min(600));
            b[at] ^= 1 << random(8);
        }),
        3 => {
            let at = random(len * 9 / 10);
            let to = (at + len / 20 + 1).min(len);
            b[at..to].fill(0);
        }
        _ => {
            let at = len / 4 + random(len / 2);
            b.drain(at..at + len / 8);
        }
    }
    b
}

/// Plays up to `most` seconds. Says how many there were, and whether it came to an end.
fn play(s: &mut Stream, most: f64, what: &str) -> (f64, bool) {
    let mut secs = 0.0;
    while secs < most {
        match s.next() {
            Ok(Some(c)) => {
                assert!(c.pos.is_finite() && c.pos >= 0.0, "{what}: at {}", c.pos);
                assert!(c.data.len() <= 1 << 23, "{what}: {} samples at once", c.data.len());
                secs += c.data.len() as f64 / f64::from(s.fmt().channels.max(1)) / f64::from(s.fmt().rate.max(1));
            }
            Ok(None) | Err(_) => return (secs, true),
        }
    }
    (secs, false)
}

/// Everything that is done with a track of `long` seconds.
fn use_it(mut s: Stream, long: f64, what: &str) {
    // Bursts of DTS-HD and TrueHD may stand for more, and what is missing may be silence for ten seconds.
    let before = crate::errlog::reported_here();
    let (secs, ended) = play(&mut s, 60.0, what);
    // One whose clock is damaged has silence between its packets, for as long as it says that it is.
    let told = if let Stream::Pcm(d) = &s { d.diag.expected } else { None };
    assert!(ended || told.is_some_and(|t| t > secs), "{what}: {secs} s and more, of {told:?}");
    let said = crate::errlog::reported_here() - before;
    assert!(said <= 1, "{what}: said {said} times");
    for to in [0.0, long / 2.0, long / 2.0, long + 5.0, long - 0.1, 1e12, 0.0] {
        if s.seek(to).is_ok() {
            play(&mut s, 0.1, what);
        }
    }
}

/// As a whole and passed through, or resampled and as part of a cue sheet, which only files are.
fn tracks(kind: &Kind, file: &Temp, parts: bool) -> Vec<(Track, u32, bool)> {
    let track = Track { path: file.path().into(), subtrack: kind.subtrack, ..Default::default() };
    let part = Track { subtrack: 1, start: 0.2, end: 0.6, ..track.clone() };
    match (parts, kind.subtrack) {
        (false, _) => vec![(track.clone(), 0, false), (track, 0, true)],
        (true, 0) => vec![(track, 96_000, false), (part, 44_100, false)],
        (true, _) => vec![(track, 96_000, false)],
    }
}

/// As short as shows everything.
const SHORT: f64 = 0.6;

fn try_all(kind: &Kind, bytes: &[u8], parts: bool, what: &str) {
    let file = Temp::new(&kind.name, bytes);
    let sink = SINK.map(String::from);
    for (track, rate, passed) in tracks(kind, &file, parts) {
        let pcm = crate::config::Resampling { rate, keep_lower: false, ..Default::default() };
        let opened = Stream::open_local(&track, if passed { &sink } else { &[] }, Output { pcm, ..Default::default() });
        if let Ok(s) = opened {
            use_it(s, SHORT, &format!("{what}, at {rate}, {passed}, from {}", track.start));
        }
    }
    let _ = probe(file.path());
}

/// `BARFOO_DAMAGE`: how many rounds, each with other damage.
#[test]
fn damaged_files_end() {
    init();
    let seeds = std::env::var("BARFOO_DAMAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for (k, kind) in kinds(SHORT).into_iter().enumerate() {
        for way in 0..5 {
            for seed in 0..seeds {
                let what = format!("{}, way {way}, {seed}", kind.name);
                let at = std::time::Instant::now();
                try_all(&kind, &damage(&kind.bytes, way, seed + 7 * way as u32 + 1), (way + seed as usize + k) % 2 == 0, &what);
                assert!(at.elapsed().as_secs() < 20, "{what}: {:?}", at.elapsed());
            }
        }
    }
}

/// The same for a Blu-ray, whose units are damaged.
#[test]
fn damaged_songs_end() {
    init();
    let dts = crate::dts::made::for_a_file(1, 188);
    let pcm = clips::pcm(0, 1, 600.0, 400);
    let mlp = {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        random_stream(&mut Rng(7), Plan { rate_code: 0, assignment: 0, units: 2400, spare: 0, loud: false, kind })
    };
    let timed = |units: Vec<Vec<u8>>, each: f64| units.into_iter().enumerate().map(|(i, u)| (600.0 + i as f64 * each, u)).collect::<Vec<_>>();
    for (coding, units) in [(units::DTS_MA, timed(dts, 512.0 / 48_000.0)), (units::PCM, pcm), (units::TRUEHD, timed(mlp, 1.0 / 1200.0))] {
        for seed in 0..6 {
            let mut parts = units.clone();
            for i in 0..=seed as usize * 5 {
                let at = (i * 977 + seed as usize * 131) % parts.len();
                parts[at].1 = damage(&parts[at].1, i % 5, seed + i as u32);
            }
            let whole = clips::clip(600.0, 1.0, coding, units.clone());
            for song in [(0.0, 1.0), (1.0, 2.0)] {
                let what = format!("{coding:x}, {seed}, from {}", song.0);
                let run = clips::disc(&[whole.clone(), clips::clip(600.0, 2.0, coding, parts.clone())], |_| 0.2);
                let Ok(disc) = crate::bdsrc::Disc::new(run, song.0) else { continue };
                let pcm = crate::config::Resampling { rate: 44_100, ..Default::default() };
                let Ok(d) = Decoder::open_song("disc", 0, None, disc, song, pcm) else { continue };
                use_it(Stream::Pcm(d), 1.0, &what);
            }
        }
    }
}

/// A file that has much less than it says is told of, once. Those that don't say how long they are can't be.
#[test]
fn files_that_are_cut_off_say_so() {
    init();
    for kind in kinds(2.5) {
        if kind.subtrack > 0 {
            continue;
        }
        let file = Temp::new(&kind.name, &kind.bytes[..kind.bytes.len() * 9 / 20]);
        for rate in [0, 96_000] {
            let before = crate::errlog::reported_here();
            let d = Stream::open_local(&Track { path: file.path().into(), ..Default::default() }, &[], Output { pcm: crate::config::Resampling { rate, keep_lower: false, ..Default::default() }, ..Default::default() });
            // Where it is one frame there is nothing to be had, which is an error.
            let Ok(mut s) = d else {
                assert_eq!(kind.name, "bb.ape");
                continue;
            };
            let (secs, ended) = play(&mut s, 60.0, &kind.name);
            assert!(ended && secs < 2.4, "{}: {secs} s", kind.name);
            assert!(s.next().is_ok_and(|c| c.is_none()));
            drop(s);
            let said = crate::errlog::reported_here() - before;
            // The packet that was cut through is damage of its own.
            assert!((usize::from(kind.told)..=2).contains(&said), "{}: said {said} times", kind.name);
        }
    }
}

/// What can't be read any more once so much was.
struct Gone {
    file: std::io::Cursor<Vec<u8>>,
    most: Arc<AtomicU64>,
}

impl std::io::Read for Gone {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        if self.file.position() + to.len() as u64 > self.most.load(Ordering::Relaxed) {
            return Err(std::io::Error::other("the share is gone"));
        }
        self.file.read(to)
    }
}

impl std::io::Seek for Gone {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.file.seek(to)
    }
}

/// A share that stops answering, or a file that is cut off while it plays: what was read is heard, then it is said, once.
#[test]
fn files_that_go_away_say_so() {
    init();
    for kind in kinds(2.0) {
        let ext = kind.name.rsplit('.').next().unwrap();
        let most = Arc::new(AtomicU64::new(u64::MAX));
        let gone = Gone { file: std::io::Cursor::new(kind.bytes.clone()), most: most.clone() };
        let opened = demux::Reader::new(gone).and_then(|r| demux::open_reader(r, ext, Want::Audio)).and_then(|d| Decoder::open_demuxed("gone", 0, None, Output::default(), demux::Input::new(d, 0)));
        if let Ok(mut d) = opened {
            most.store(kind.bytes.len() as u64 / 2, Ordering::Relaxed);
            let before = crate::errlog::reported_here();
            let mut frames = 0;
            let ended = loop {
                match d.next() {
                    Ok(Some(c)) => frames += c.data.len() / d.fmt.channels as usize,
                    Ok(None) => break None,
                    Err(e) => break Some(e),
                }
            };
            // Small files, and those that are one frame, were read at once.
            if kind.bytes.len() > 200_000 && frames as f64 / f64::from(d.fmt.rate) < 1.9 {
                assert!(ended.is_some_and(|e| format!("{e:#}").contains("gone")), "{}: {frames}", kind.name);
            }
            assert!(crate::errlog::reported_here() - before <= 1, "{}", kind.name);
            // It may come back.
            most.store(u64::MAX, Ordering::Relaxed);
            d.seek(0.5).unwrap();
            assert!(d.next().unwrap().is_some(), "{}", kind.name);
        }
        let file = Temp::new(&kind.name, &kind.bytes);
        let mut s = Stream::open_local(&Track { path: file.path().into(), subtrack: kind.subtrack, ..Default::default() }, &[], Output::default()).unwrap();
        std::fs::OpenOptions::new().write(true).open(&file.0).unwrap().set_len(kind.bytes.len() as u64 / 3).unwrap();
        let before = crate::errlog::reported_here();
        let (secs, ended) = play(&mut s, 60.0, &kind.name);
        let said = crate::errlog::reported_here() - before;
        assert!(ended && said <= 1, "{}: {secs} s, said {said} times", kind.name);
    }
}

/// What the codec leaves open: the dither of AC-3 and MP2 and the noise in WMA are never the same, and other lossy codecs find
/// their feet. libavcodec keeps the shape of AAC's last window over a seek: a file's first packet is heard with it where nothing
/// says that it isn't sound.
fn leeway(d: &Decoder) -> u32 {
    if d.codec.contains("ac3") {
        1 << 28
    } else if d.codec == "mp2" {
        1 << 18
    } else if d.codec == "wmav1" || d.diag.path.ends_with(".aac") {
        1 << 24
    } else if d.resampler.is_some() || d.dsd.is_some() || d.av.is_some() {
        1 << 10
    } else {
        0
    }
}

/// The tracks of a cue sheet have each sample of the file once, wherever it is cut.
#[test]
fn parts_of_every_kind_join() {
    init();
    for kind in kinds(2.0).iter().filter(|k| k.subtrack == 0) {
        let file = Temp::new(&kind.name, &kind.bytes);
        for rate in [0, 96_000] {
            let pcm = crate::config::Resampling { rate, precision: 32, keep_lower: false };
            let play = |start: f64, end: f64| {
                let track = Track { path: file.path().into(), subtrack: 1, start, end, ..Default::default() };
                let Stream::Pcm(mut d) = Stream::open_local(&track, &[], Output { pcm, ..Default::default() }).unwrap() else { panic!("{}", kind.name) };
                let all = rest(&mut d);
                let (most, ch, hz) = (leeway(&d), d.fmt.channels as usize, f64::from(d.fmt.rate));
                // Again after a seek, and from its middle.
                for on in [0.0, 0.1] {
                    if end < 60.0 {
                        d.seek(on).unwrap();
                        let from = (((start + on) * hz).round() - (start * hz).round()) as usize * ch;
                        assert!(apart_by(&rest(&mut d), &all[from..]) <= most, "{}, {rate}, from {start} and {on}", kind.name);
                    }
                }
                (all, most)
            };
            let (whole, most) = play(0.0, 60.0);
            let all = [play(0.0, 0.456_78).0, play(0.456_78, 1.2).0, play(1.2, 60.0).0].concat();
            let off = apart_by(&all, &whole);
            assert!(off <= most, "{}, {rate}: {} for {}, {off}", kind.name, all.len(), whole.len());
        }
    }
}

/// The largest difference, or the most there can be when one is longer.
fn apart_by(a: &[i32], b: &[i32]) -> u32 {
    if a.len() == b.len() { a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0) } else { u32::MAX }
}

/// Whole files: all there is from the start, also after seeks, the same from any place, nothing past the end, and no complaint.
#[test]
fn whole_files_from_everywhere() {
    init();
    for kind in kinds(2.0) {
        let file = Temp::new(&kind.name, &kind.bytes);
        let track = Track { path: file.path().into(), subtrack: kind.subtrack, ..Default::default() };
        for rate in [0, 96_000] {
            let before = crate::errlog::reported_here();
            let pcm = crate::config::Resampling { rate, keep_lower: false, ..Default::default() };
            let Stream::Pcm(mut d) = Stream::open_local(&track, &[], Output { pcm, ..Default::default() }).unwrap() else { panic!("{}", kind.name) };
            let (ch, hz) = (d.fmt.channels as usize, f64::from(d.fmt.rate));
            let whole = rest(&mut d);
            let secs = whole.len() as f64 / ch as f64 / hz;
            assert!((1.0..2.7).contains(&secs), "{}, {rate}: {secs} s", kind.name);
            for to in [0.0, secs / 2.0, secs / 2.0, secs - 0.05, secs + 0.5, 1e12, -3.0, 0.3, 0.0] {
                d.seek(to).unwrap();
                let first = d.next().unwrap();
                let what = format!("{}, {rate}, to {to}", kind.name);
                if to > secs {
                    // A DVD-Audio plays from the pack that is nearest.
                    assert!(kind.name == "db.iso" || first.is_none() && d.next().unwrap().is_none(), "{what}: {}", first.unwrap().pos);
                    continue;
                }
                let first = first.unwrap_or_else(|| panic!("{what}: nothing"));
                let (mut got, at) = (first.data, (first.pos * hz).round() as usize * ch);
                assert!((first.pos - to.max(0.0)).abs() < 0.4, "{what}: at {}", first.pos);
                if to == secs / 2.0 {
                    got.extend(rest(&mut d));
                    assert_eq!(at + got.len(), whole.len(), "{what}: from {at}");
                }
                while got.len() < ch * hz as usize / 5 {
                    let Some(c) = d.next().unwrap() else { break };
                    got.extend(c.data);
                }
                // The sound of the DVD-Video's cells is 40 samples longer than they are.
                let most = if kind.name == "dc.iso" { 0 } else { apart_by(&got, &whole[at..at + got.len()]) };
                assert!(most <= leeway(&d), "{what}, {}: {most}", d.codec);
            }
            drop(d);
            // The made-up TrueHD has checksums that aren't right, and a frame of the DST is damaged.
            assert!(crate::errlog::reported_here() == before || ["bf.thd", "cc.dff"].contains(&&kind.name[..]), "{}, {rate}", kind.name);
        }
    }
}
