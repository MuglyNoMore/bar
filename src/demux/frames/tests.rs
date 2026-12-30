//! Packets against FFmpeg's, of streams it makes and of made-up ones, and what damage does.

use super::*;
use crate::demux::{sniff, Dts, Reader};
use crate::mlp::made as units;
use std::collections::HashMap;
use crate::testing::{ffmpeg, path, sum};

/// The same numbers every time.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }

    /// Less than `n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// What FFmpeg's encoder makes of a second of sound for these speakers.
fn made(name: &str, layout: &str, rate: u32, args: &[&str]) -> Vec<u8> {
    let count = speakers()[layout].count_ones();
    let sound: Vec<_> = (0..count).map(|c| format!("0.3*sin({}*2*PI*t*(1+t))+0.02*random({c})", 200 + 90 * c)).collect();
    let source = format!("aevalsrc={}:s={rate}:d=1:channel_layout={layout}", sound.join("|"));
    let path = path(name);
    let mut a = vec!["-f", "lavfi", "-i", &source, "-strict", "-2"];
    a.extend(args);
    a.push(&path);
    ffmpeg(&a);
    let data = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    data
}

/// The channels of FFmpeg's layouts, as WAVEFORMATEXTENSIBLE's bits.
fn speakers() -> &'static HashMap<String, u64> {
    static ALL: std::sync::LazyLock<HashMap<String, u64>> = std::sync::LazyLock::new(|| {
        let o = crate::config::tool("ffmpeg").args(["-hide_banner", "-layouts"]).output().unwrap().stdout;
        let text = String::from_utf8(o).unwrap();
        let mut all: HashMap<_, _> = text.lines().filter_map(|l| l.split_once(' ')).map(|(n, c)| (n.to_string(), places(c.trim()))).filter(|(_, m)| *m != 0).collect();
        for more in ["FC+LFE", "FL+FR+LFE+BC"] {
            all.insert(more.into(), places(more));
        }
        all
    });
    &ALL
}

/// Of `FL+FR` and so on; 0 for anything else.
fn places(names: &str) -> u64 {
    const NAMES: [&str; 38] = ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL", "TFC", "TFR", "TBL", "TBC", "TBR", "", "", "", "", "", "", "", "", "", "", "", "DL", "DR", "WL", "WR", "SDL", "SDR", "LFE2", "TSL", "TSR"];
    names.split('+').map(|n| NAMES.iter().position(|m| *m == n).map(|i| 1 << i)).try_fold(0, |m, b| Some(m | b?)).unwrap_or(0)
}

/// FFmpeg's list for a stream, each packet's duration in ticks, size and sum, and what is said at its start.
fn listed(data: &[u8], format: &str, args: &[&str]) -> (Vec<(i64, usize, u32)>, HashMap<String, String>) {
    let from = path("stream");
    let to = format!("{from}.txt");
    std::fs::write(&from, data).unwrap();
    let mut a = vec!["-f", format, "-i", &from];
    a.extend(args);
    a.extend(["-f", "framecrc", &to]);
    ffmpeg(&a);
    let text = std::fs::read_to_string(&to).unwrap();
    std::fs::remove_file(from).unwrap();
    std::fs::remove_file(to).unwrap();
    let told = text.lines().filter_map(|l| l.strip_prefix('#')?.split_once(": ")).map(|(k, v)| (k.trim_end_matches(" 0").to_string(), v.to_string())).collect();
    let packets = text.lines().filter(|l| !l.starts_with('#')).map(|l| {
        let f: Vec<_> = l.split(',').map(str::trim).collect();
        (f[3].parse().unwrap(), f[4].parse().unwrap(), u32::from_str_radix(&f[5][2..], 16).unwrap())
    });
    (packets.collect(), told)
}

/// The rate and places of the channels that FFmpeg decodes a stream to.
fn decoded(data: &[u8], format: &str) -> (u32, u64) {
    let (_, told) = listed(data, format, &[]);
    let layout = &told["channel_layout_name"];
    let mask = speakers().get(layout).copied().unwrap_or_else(|| places(layout.split_once('(').expect(layout).1.trim_end_matches(')')));
    assert!(mask != 0, "{layout}");
    (told["sample_rate"].parse().unwrap(), mask)
}

/// Cut by pieces of `step` bytes. What comes out is what went in, in its order.
fn cut(codec: Codec, data: &[u8], step: usize) -> Vec<Packet> {
    let (mut f, mut p, mut out, mut end) = (framer(codec).unwrap(), Packet::default(), Vec::<Packet>::new(), 0);
    let mut take = |f: &mut Box<dyn Framer>| {
        while f.pop(&mut p) {
            let at = f.at() as usize;
            assert!(at >= end && !p.data.is_empty() && data[at..].starts_with(&p.data), "{codec:?} at {at}");
            end = at + p.data.len();
            out.push(p.clone());
        }
    };
    for d in data.chunks(step) {
        f.push(d, None);
        take(&mut f);
    }
    f.end();
    take(&mut f);
    out
}

/// Packets as FFmpeg cuts them, however the data comes. Durations are in FFmpeg's ticks, which are rounded.
fn as_ffmpeg(codec: Codec, format: &str, data: &[u8], what: &str) -> Vec<Packet> {
    let (theirs, told) = listed(data, format, &["-c", "copy"]);
    let ours = cut(codec, data, 1 << 20);
    let first = params(codec, &ours[0].data).unwrap();
    let clock = if codec == Codec::Dts { dts::clock(&ours[0].data).unwrap() } else { first.rate };
    let tick: f64 = told["tb"].split_once('/').map(|(a, b)| a.parse::<f64>().unwrap() / b.parse::<f64>().unwrap()).unwrap();
    assert_eq!(ours.len(), theirs.len(), "{what}");
    for (i, (p, (duration, size, crc))) in ours.iter().zip(&theirs).enumerate() {
        assert_eq!((p.data.len(), sum(&p.data)), (*size, *crc), "{what}, packet {i}");
        let ticks = f64::from(p.frames) / f64::from(clock) / tick;
        // Without a core FFmpeg goes by the highest rate that the substream names, which made-up ones do at random.
        let sure = first.dts != Dts::Lossless || dts::Header::parse(&p.data).is_some();
        assert!(!sure || (ticks - *duration as f64).abs() < 1.0, "{what}, packet {i}: {} samples for {duration} of {tick}", p.frames);
    }
    for step in [1, 977] {
        assert!(cut(codec, data, step).iter().map(|p| (&p.data, p.frames)).eq(ours.iter().map(|p| (&p.data, p.frames))), "{what} by {step}");
    }
    ours
}

#[test]
fn ffmpegs_dts_as_ffmpeg() {
    for (layout, rate) in [("mono", 48_000), ("stereo", 44_100), ("stereo", 8_000), ("quad(side)", 48_000), ("5.0(side)", 32_000), ("5.1(side)", 44_100), ("5.1(side)", 48_000), ("5.1(side)", 24_000), ("stereo", 11_025), ("5.1(side)", 12_000), ("mono", 22_050), ("stereo", 16_000)] {
        let what = format!("{layout} at {rate}");
        let data = made(&format!("{rate}-{}.dts", speakers()[layout]), layout, rate, &["-c:a", "dca", "-b:a", if rate < 32_000 { "384k" } else { "1411k" }]);
        let ours = as_ffmpeg(Codec::Dts, "dts", &data, &what);
        let p = params(Codec::Dts, &ours[0].data).unwrap();
        assert_eq!((p.rate, p.mask, u32::from(p.channels), p.bits, p.dts), (rate, speakers()[layout], speakers()[layout].count_ones(), 0, Dts::Core), "{what}");
        assert_eq!(decoded(&data, "dts"), (p.rate, p.mask), "{what}");
    }
}

#[test]
fn ffmpegs_mlp_as_ffmpeg() {
    for (truehd, layout, rate, format) in [
        (false, "stereo", 44_100, "s16p"), (false, "stereo", 192_000, "s32p"), (false, "5.1", 96_000, "s32p"), (false, "mono", 48_000, "s16p"), (false, "quad", 88_200, "s32p"), (false, "5.0", 48_000, "s32p"), (false, "4.1", 176_400, "s16p"),
        (true, "stereo", 48_000, "s16p"), (true, "stereo", 176_400, "s32p"), (true, "5.1(side)", 96_000, "s32p"), (true, "5.0(side)", 192_000, "s32p"), (true, "4.0", 44_100, "s32p"), (true, "2.1", 88_200, "s16p"),
    ] {
        let (name, codec) = if truehd { ("truehd", Codec::TrueHd) } else { ("mlp", Codec::Mlp) };
        let what = format!("{name}, {layout} at {rate}");
        let data = made(&format!("{rate}-{}.{name}", speakers()[layout]), layout, rate, &["-c:a", name, "-sample_fmt", format, "-f", name]);
        let ours = as_ffmpeg(codec, name, &data, &what);
        let p = params(codec, &ours[0].data).unwrap();
        assert_eq!((p.codec, p.rate, u32::from(p.channels)), (Some(codec), rate, speakers()[layout].count_ones()), "{what}");
        assert!(truehd || p.bits == if format == "s16p" { 16 } else { 24 }, "{what}: {} bits", p.bits);
    }
}

/// All arrangements that FFmpeg writes, with an LFE and without.
#[test]
fn ac3_has_ffmpegs_channels() {
    for codec in ["ac3", "eac3"] {
        for (i, layout) in ["mono", "stereo", "3.0(back)", "3.0", "quad(side)", "4.0", "5.0(side)", "FC+LFE", "2.1", "FL+FR+LFE+BC", "3.1", "4.1", "5.1(side)"].into_iter().enumerate() {
            let rate = [48_000, 44_100, 32_000][i % 3];
            let data = made(&format!("{i}.{codec}"), layout, rate, &["-c:a", codec, "-b:a", if i % 2 == 0 { "192k" } else { "384k" }]);
            let which = if codec == "ac3" { Codec::Ac3 } else { Codec::Eac3 };
            let ours = as_ffmpeg(which, codec, &data, &format!("{codec}, {layout}"));
            let p = params(which, &ours[0].data).unwrap();
            assert_eq!((p.codec, p.rate, p.mask, u32::from(p.channels)), (Some(which), rate, speakers()[layout], speakers()[layout].count_ones()), "{codec}, {layout}");
            assert_eq!(decoded(&data, codec), (p.rate, p.mask), "{codec}, {layout}");
        }
    }
}

/// A silent E-AC-3 frame of 1536 samples at 48 kHz, 256 bytes long: an independent substream, or a dependent one with a map of
/// channels.
fn silent(dependent: bool, id: u32, mode: u32, lfe: bool, map: Option<u32>) -> Vec<u8> {
    let channels = [2, 1, 2, 3, 3, 4, 4, 5][mode as usize];
    let mut out: Vec<bool> = vec![];
    let mut put = |v: u32, n: usize| out.extend((0..n).rev().map(|i| v >> i & 1 == 1));
    for (v, n) in [(0x0b77, 16), (dependent.into(), 2), (id, 3), (127, 11), (0, 2), (3, 2), (mode, 3), (lfe.into(), 1), (16, 5), (27, 5), (0, 1)] {
        put(v, n);
    }
    if dependent {
        put(map.is_some().into(), 1);
        put(map.unwrap_or(0), if map.is_some() { 16 } else { 0 });
    }
    // Nothing about mixing, no further information; exponents for the frame, and none of the finer means.
    put(0, 3 + 2 + 2 + 8);
    // No coupling.
    put(0, if mode > 1 { 6 } else { 0 });
    put(0, 5 * channels);
    put(0x20, if lfe { 6 } else { 0 });
    put(0, if dependent { 0 } else { 5 * channels });
    // The lowest offset: no bits for any mantissa.
    put(0, 6 + 4 + 1);
    for block in 0..6 {
        // Dynamic range, spectral extension.
        put(0, 2);
        if mode == 2 {
            put(0, if block == 0 { 4 } else { 1 });
        }
        if block == 0 {
            put(0, 6 * channels);
            for _ in 0..channels {
                put(15, 4);
                (0..24).for_each(|_| put(62, 7));
                put(0, 2);
            }
            if lfe {
                put(15, 4);
                (0..2).for_each(|_| put(62, 7));
            }
        }
        // For whoever makes AC-3 of it.
        put(0, usize::from(!dependent));
    }
    assert!(out.len() <= 254 * 8);
    out.resize(254 * 8, false);
    let mut bytes: Vec<u8> = out.as_chunks::<8>().0.iter().map(|b| b.iter().fold(0, |v, b| v << 1 | u8::from(*b))).collect();
    let crc = bytes[2..].iter().fold(0u16, |crc, b| (0..8).fold(crc ^ u16::from(*b) << 8, |c, _| c << 1 ^ if c & 0x8000 != 0 { 0x8005 } else { 0 }));
    bytes.extend(crc.to_be_bytes());
    bytes
}

/// Dependent substreams go into the packet of the independent one, and add the channels that FFmpeg finds there.
#[test]
fn dependent_substreams_add_channels() {
    let frames = |codec, args: &[&str]| -> Vec<Vec<u8>> { cut(codec, &made("first.x", "5.1(side)", 48_000, args), 1 << 20).into_iter().map(|p| p.data).take(8).collect() };
    let six = frames(Codec::Eac3, &["-c:a", "eac3", "-b:a", "384k", "-f", "eac3"]);
    let core = frames(Codec::Ac3, &["-c:a", "ac3", "-b:a", "384k", "-f", "ac3"]);
    // One channel or two for each bit of the map, those that discs have, and none.
    let mut maps: Vec<_> = (0..15).map(|b| (Some(0x8000 >> b), if matches!(b, 5 | 6 | 9..=11 | 13) { 2 } else { 1 }, false)).collect();
    maps.extend([(Some(0x1a00), 6, false), (Some(0x1810), 6, false), (Some(0xa000), 2, false), (Some(0x1800), 2, false), (Some(0x0201), 2, true), (Some(0xf800), 7, false), (None, 2, false), (None, 7, true)]);
    for first in [&six, &core] {
        for (map, mode, lfe) in &maps {
            let more = silent(true, 0, *mode, *lfe, *map);
            let data: Vec<u8> = first.iter().flat_map(|a| [a.clone(), more.clone()]).flatten().collect();
            let what = format!("{map:04x?}, {mode}, beside {}", if first == &six { "E-AC-3" } else { "AC-3" });
            let ours = as_ffmpeg(Codec::Eac3, "eac3", &data, &what);
            assert_eq!(ours.len(), first.len(), "{what}");
            let p = params(Codec::Eac3, &ours[0].data).unwrap();
            assert_eq!((p.codec, p.rate, p.mask, u32::from(p.channels)), (Some(Codec::Eac3), 48_000, decoded(&data, "eac3").1, p.mask.count_ones()), "{what}");
        }
    }
    // 7.1 with a pair above in two dependent substreams.
    let data: Vec<u8> = six.iter().flat_map(|a| [a.clone(), silent(true, 0, 2, false, Some(0x0200)), silent(true, 1, 2, false, Some(0x0010))]).flatten().collect();
    // FFmpeg's decoder says nothing of such packets, and gives nothing.
    let ours = cut(Codec::Eac3, &data, 777);
    assert!(ours.iter().map(|p| p.data.len()).sum::<usize>() == data.len() && ours.len() == six.len());
    assert!(ours.iter().all(|p| ac3::layout(&p.data) == Some((10, 0x563f))));
    // Every arrangement by itself.
    for mode in 1..8 {
        for lfe in [false, true] {
            let data = silent(false, 0, mode, lfe, None).repeat(8);
            let p = params(Codec::Eac3, &as_ffmpeg(Codec::Eac3, "eac3", &data, "alone")[0].data).unwrap();
            assert_eq!((p.rate, p.mask, u32::from(p.channels)), (48_000, decoded(&data, "eac3").1, p.mask.count_ones()), "{mode}, {lfe}");
        }
    }
}

/// Words with the low byte first are known, wherever they begin.
#[test]
fn turned_ac3_is_turned_back() {
    for (name, codec, which) in [("t.ac3", "ac3", Codec::Ac3), ("t.eac3", "eac3", Codec::Eac3)] {
        let data = made(name, "stereo", 48_000, &["-c:a", codec]);
        let mut turned = data.clone();
        ac3::turn(&mut turned);
        assert_eq!((ac3::turned(&data), ac3::turned(&turned)), (None, Some(0)));
        turned.splice(0..0, [0; 101]);
        assert_eq!(kind(&turned), Some(sniff::Kind::Ac3));
        let at = ac3::turned(&turned).unwrap();
        ac3::turn(&mut turned[at..]);
        assert_eq!((at, &turned[at..]), (101, &data[..]));
        assert_eq!(cut(which, &turned[at..], 999).len(), cut(which, &data, 999).len());
    }
}

/// Opening for playing reads the beginning and looks for tags at the end, nothing in between.
#[test]
fn playing_begins_after_little_reading() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Counted(std::io::Cursor<Vec<u8>>, std::sync::Arc<AtomicUsize>);
    impl std::io::Read for Counted {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let n = std::io::Read::read(&mut self.0, to)?;
            self.1.fetch_add(n, Ordering::Relaxed);
            Ok(n)
        }
    }
    impl std::io::Seek for Counted {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            std::io::Seek::seek(&mut self.0, to)
        }
    }
    let count = std::sync::Arc::new(AtomicUsize::new(0));
    // 2 MB.
    let data = std::io::Cursor::new(silent(false, 0, 2, false, None).repeat(8 << 10));
    let r = Reader::new(Counted(data, count.clone())).unwrap();
    let mut d = crate::demux::open_reader(r, "eac3", crate::demux::Want::Audio).unwrap();
    assert!(d.read(&mut crate::demux::Packet::default()).unwrap());
    let read = count.load(Ordering::Relaxed);
    assert!(read < 400 << 10, "{read} bytes");
}

/// What the contents alone say.
fn kind(data: &[u8]) -> Option<sniff::Kind> {
    sniff::sniff(&mut Reader::new(std::io::Cursor::new(data.to_vec())).unwrap(), "").unwrap()
}

/// A core as other forms store it, filled up to `len` bytes where that isn't 0.
fn stored(core: &[u8], form: dts::Form, len: usize) -> Vec<u8> {
    use dts::Form::*;
    let mut words: Vec<u16> = if matches!(form, Be14 | Le14) {
        let bits = 8 * core.len();
        let mut b = Bits { data: core, at: 0 };
        // The sign goes into the two upper bits.
        (0..bits.div_ceil(14)).map(|_| b.get(14) as u16).map(|w| w | if w & 0x2000 != 0 { 0xc000 } else { 0 }).collect()
    } else {
        core.chunks(2).map(|w| u16::from_be_bytes([w[0], w.get(1).copied().unwrap_or(0)])).collect()
    };
    words.resize(words.len().max(len / 2), 0);
    words.iter().flat_map(|w| if matches!(form, Le14 | Le16) { w.to_le_bytes() } else { w.to_be_bytes() }).collect()
}

/// Streams of all kinds: the packets that were put together come out, as from FFmpeg, and what is said of them holds.
#[test]
fn random_dts_as_ffmpeg() {
    let mut kinds = [0; 4];
    for seed in 0..80 {
        let (what, packets) = crate::dts::made::random(seed, 12);
        let data = packets.concat();
        let ours = as_ffmpeg(Codec::Dts, "dts", &data, &format!("{seed}, {what}"));
        assert!(ours.iter().map(|p| &p.data).eq(&packets), "{seed}, {what}");
        assert_eq!(kind(&data), Some(sniff::Kind::Dts), "{seed}, {what}");
        let p = params(Codec::Dts, &ours[0].data).unwrap();
        kinds[p.dts as usize] += 1;
        if p.dts == Dts::Express {
            // Its sound isn't real.
            assert!(what.starts_with("Express"));
            continue;
        }
        let mut d = crate::dts::Decoder::new();
        if p.dts == Dts::Lossless {
            let samples: Vec<_> = ours.iter().map(|p| d.decode(&p.data, &mut vec![]).unwrap().samples).collect();
            let f = d.format().unwrap();
            assert_eq!((p.rate, usize::from(p.channels), u16::from(p.bits), p.mask.count_ones()), (f.rate, f.channels(), f.bits, u32::from(p.channels)), "{seed}, {what}");
            let clock = dts::clock(&ours[0].data).unwrap();
            assert!(ours.iter().zip(samples).all(|(p, n)| p.frames as usize * f.rate as usize == n * clock as usize), "{seed}, {what}");
        } else {
            assert_eq!((p.rate, p.mask), decoded(&data, "dts"), "{seed}, {what}");
            for form in [dts::Form::Le16, dts::Form::Be14, dts::Form::Le14] {
                // Only a core has other forms.
                if p.dts == Dts::Core {
                    let packets: Vec<_> = packets.iter().map(|p| stored(p, form, 0)).collect();
                    let ours = as_ffmpeg(Codec::Dts, "dts", &packets.concat(), &format!("{seed}, {form:?}, {what}"));
                    assert!(ours.iter().map(|p| &p.data).eq(&packets), "{seed}, {form:?}, {what}");
                    let q = params(Codec::Dts, &ours[0].data).unwrap();
                    assert_eq!((q.rate, q.mask, q.channels), (p.rate, p.mask, p.channels), "{seed}, {form:?}, {what}");
                }
            }
        }
    }
    assert!(kinds.iter().all(|n| *n > 2), "{kinds:?}");
}

/// Frames on CDs are as far apart as the PCM they stand for, whatever their headers say.
#[test]
fn cds_keep_their_distance() {
    use dts::Form::*;
    let data = made("cd.dts", "5.1(side)", 44_100, &["-c:a", "dca", "-b:a", "960k"]);
    let frames: Vec<_> = cut(Codec::Dts, &data, 1 << 20).into_iter().map(|p| p.data).collect();
    let said = frames[0].len();
    let size = |f: &[u8]| (Bits { data: f, at: 46 }.get(14) + 1) as usize;
    assert_eq!(size(&frames[0]), said);
    // The header's own number, less one, is in the 14 bits from the 46th on.
    let says = |f: &[u8], n: usize| {
        let mut f = f.to_vec();
        let v = u32::from_be_bytes(f[4..8].try_into().unwrap()) & !(0x3fff << 4) | (n as u32 - 1) << 4;
        f[4..8].copy_from_slice(&v.to_be_bytes());
        assert_eq!(size(&f), n);
        f
    };
    for (form, n) in [(Le14, said), (Le14, 1792), (Le14, 1793), (Le14, 1800), (Be14, 1793), (Le16, 2049), (Le16, 2048), (Le16, said), (Be16, 2049), (Be16, said)] {
        let what = format!("{form:?}, {n} of {said}");
        let mut all: Vec<_> = frames.iter().map(|f| stored(&says(f, n), form, 2048)).collect();
        assert!(all.iter().all(|f| f.len() == 2048), "{what}");
        assert!(cut(Codec::Dts, &all.concat(), 5000).iter().map(|p| &p.data).eq(&all), "{what}");
        // Silence in front, between two tracks and behind.
        let quiet = [vec![0; 10_000], all[..20].concat(), vec![0; 350_000], all[20..].concat(), vec![0; 100_000]].concat();
        for step in [1 << 16, 3001] {
            let ours = cut(Codec::Dts, &quiet, step);
            assert_eq!(ours.len(), all.len(), "{what} with silence");
            // Where nothing follows the header and the frames before it tell.
            let good = ours.iter().zip(&all).filter(|(p, f)| p.data == **f).count();
            assert!(good >= all.len() - 2 && ours.iter().zip(&all).all(|(p, f)| p.data.iter().zip(f).all(|(a, b)| a == b)), "{what} with silence: {:?}", ours.iter().map(|p| p.data.len()).collect::<Vec<_>>());
        }
        // A sync word that is damaged costs its frame only, and data that is missing the one it is missing from.
        all[7][1] ^= 0x55;
        let ours = cut(Codec::Dts, &all.concat(), 7000);
        assert!(ours.iter().map(|p| &p.data).eq(all[..7].iter().chain(&all[8..])), "{what}, no sync: {:?}", ours.iter().map(|p| p.data.len()).collect::<Vec<_>>());
        all[7][1] ^= 0x55;
        all[9].truncate(700);
        let ours = cut(Codec::Dts, &all.concat(), 7000);
        assert!(ours.iter().map(|p| &p.data).eq(&all), "{what}, cut short: {:?}", ours.iter().map(|p| p.data.len()).collect::<Vec<_>>());
    }
}

/// Discs' streams begin in the middle now and then: substreams without their core aren't a packet of such a stream.
#[test]
fn substreams_without_their_core_are_passed_over() {
    for seed in [1, 2, 5] {
        let packets = crate::dts::made::for_a_file(seed, 10);
        let core = dts::Header::parse(&packets[0]).unwrap().len.next_multiple_of(4);
        let mut data = packets[0][core..].to_vec();
        data.extend(packets[1..].concat());
        for step in [1, 3000, 1 << 20] {
            assert!(cut(Codec::Dts, &data, step).iter().map(|p| &p.data).eq(&packets[1..]), "{seed} by {step}");
        }
        // Cut off at the end.
        data.truncate(data.len() - 9);
        assert!(cut(Codec::Dts, &data, 1 << 20).iter().map(|p| &p.data).eq(&packets[1..9]), "{seed}");
    }
}

fn mlp_stream(rng: &mut units::Rng, round: usize, length: usize) -> Vec<Vec<u8>> {
    use units::*;
    let kind = match round % 5 {
        0 | 1 => MLP,
        2 => Kind { truehd: true, six: 0xf, eight: 0x4f, substreams: 3, ..MLP },
        3 => Kind { truehd: true, six: 1, eight: 1, substreams: 1 + round / 5 % 2, ..MLP },
        _ => Kind::atmos(rng),
    };
    random_stream(rng, Plan { rate_code: [0, 1, 2, 8, 9, 10][round % 6], assignment: (round % 21) as u8, units: length, spare: 0, loud: false, kind })
}

#[test]
fn random_mlp_as_ffmpeg() {
    let mut rng = units::Rng(0x5eed_0f1e_2d3c_4b5a);
    for round in 0..60 {
        let units = mlp_stream(&mut rng, round, 60);
        let truehd = units[0][7] == 0xba;
        let (codec, name) = if truehd { (Codec::TrueHd, "truehd") } else { (Codec::Mlp, "mlp") };
        let data = units.concat();
        let ours = as_ffmpeg(codec, name, &data, &format!("round {round}, {name}"));
        assert!(ours.iter().map(|p| &p.data).eq(&units), "round {round}");
        assert_eq!(kind(&data), Some(sniff::Kind::Mlp), "round {round}");
        let p = params(codec, &ours[0].data).unwrap();
        let mut d = crate::mlp::Decoder::new();
        d.decode(&ours[0].data, &mut vec![]).unwrap();
        let f = d.format().unwrap();
        assert_eq!((p.codec, p.rate, usize::from(p.channels)), (Some(codec), f.rate, f.channels()), "round {round}");
    }
}

/// Units without a major sync belong to the one before: after a search the first is one that has it.
#[test]
fn mlp_begins_at_a_major_sync() {
    let mut rng = units::Rng(77);
    for round in 0..30 {
        let units = mlp_stream(&mut rng, round, 60);
        let syncs: Vec<_> = (0..60).filter(|n| units[*n][4..].starts_with(&[0xf8, 0x72, 0x6f])).collect();
        let next = syncs[1];
        // The stream begins within the first unit.
        let mut late = units.concat();
        late.drain(..5);
        assert!(cut(Codec::Mlp, &late, 100).iter().map(|p| &p.data).eq(&units[next..]), "round {round}");
        // Damage within a unit's head only doesn't stop those behind it, damage of its length does up to the next sync.
        let hurt = (1..next).max_by_key(|n| units[*n].len()).unwrap();
        for (byte, all) in [(2, true), (1, false)] {
            let mut u = units.clone();
            u[hurt][byte] ^= 0x10;
            let ours = cut(Codec::Mlp, &u.concat(), 100);
            if all {
                assert!(ours.iter().map(|p| &p.data).eq(&u), "round {round}");
            } else {
                assert!(ours.iter().rev().map(|p| &p.data).zip(units.iter().rev()).take(60 - next).all(|(a, b)| a == b) && ours.len() >= 60 - next + hurt, "round {round}: {} of 60", ours.len());
            }
        }
    }
}

/// Times go to the first frame that begins in the data they came with.
#[test]
fn times_are_the_first_frames() {
    let dts = crate::dts::made::for_a_file(2, 12);
    let mut f = framer(Codec::Dts).unwrap();
    let (mut p, mut times) = (Packet::default(), vec![]);
    let mut take = |f: &mut Box<dyn Framer>, times: &mut Vec<_>| while f.pop(&mut p) {
        times.push(p.time);
    };
    // Two packets, one that is cut into two, then one with a time each.
    let mut pieces = vec![(dts[..2].concat(), 0), (dts[2][..700].to_vec(), 20), ([&dts[2][700..], &dts[3]].concat(), 30)];
    pieces.extend((4..12).map(|n| (dts[n].clone(), 10 * n as i64)));
    for (data, t) in &pieces {
        f.push(data, Some(*t));
        take(&mut f, &mut times);
    }
    f.end();
    take(&mut f, &mut times);
    assert_eq!(times, [Some(0), None, Some(20), Some(30), Some(40), Some(50), Some(60), Some(70), Some(80), Some(90), Some(100), Some(110)]);
    // From the middle of one: what comes first is still the first that begins there.
    f.reset();
    times.clear();
    f.push(&[&dts[5][900..], &dts[6]].concat(), Some(7));
    f.push(&dts[7], Some(8));
    f.end();
    take(&mut f, &mut times);
    assert_eq!((times, f.at()), (vec![Some(7), Some(8)], (dts[5].len() - 900 + dts[6].len()) as u64));

    // A unit of MLP that had to be looked for has none, unless its data began with it.
    let units = mlp_stream(&mut units::Rng(5), 2, 60);
    let syncs: Vec<_> = (0..60).filter(|n| units[*n][4..].starts_with(&[0xf8, 0x72, 0x6f])).collect();
    let next = syncs[1];
    let mut f = framer(Codec::TrueHd).unwrap();
    let mut times = vec![];
    f.push(&units[1..next + 2].concat(), Some(1));
    f.push(&units[next + 2..next + 4].concat(), Some(2));
    f.end();
    take(&mut f, &mut times);
    assert_eq!(times, [None, None, Some(2), None]);
    f.reset();
    times.clear();
    f.push(&units[1..next].concat(), Some(1));
    f.push(&units[next..next + 2].concat(), Some(2));
    f.end();
    take(&mut f, &mut times);
    assert_eq!(times, [Some(2), None]);
}

/// A piece of a stream of each codec, 20 KB or so.
fn streams() -> Vec<(&'static str, Codec, Vec<Vec<u8>>)> {
    let mut rng = units::Rng(0x1234_5678_9abc_def1);
    let mut all = vec![];
    for (name, codec, args) in [("d.mp3", Codec::Mp3, &["-b:a", "128k"][..]), ("d.mp2", Codec::Mp2, &["-b:a", "192k"]), ("d.aac", Codec::Aac, &["-b:a", "128k"]), ("d.ac3", Codec::Ac3, &["-b:a", "192k"]), ("d.eac3", Codec::Eac3, &["-b:a", "192k"])] {
        all.push((name, codec, cut(codec, &made(name, "stereo", 48_000, args), 1 << 20).into_iter().map(|p| p.data).collect()));
    }
    let two = made("e.eac3", "stereo", 48_000, &["-b:a", "192k"]);
    all.push(("dependent", Codec::Eac3, cut(Codec::Eac3, &two, 1 << 20).iter().map(|p| [p.data.clone(), silent(true, 0, 2, false, Some(0x0200))].concat()).collect()));
    let core = made("d.dts", "5.1(side)", 44_100, &["-c:a", "dca", "-b:a", "960k"]);
    let core: Vec<_> = cut(Codec::Dts, &core, 1 << 20).into_iter().map(|p| p.data).collect();
    all.push(("CD", Codec::Dts, core.iter().map(|p| stored(p, dts::Form::Le14, 2048)).collect()));
    all.push(("core", Codec::Dts, core));
    all.push(("DTS-HD", Codec::Dts, crate::dts::made::for_a_file(1, 20)));
    all.push(("no core", Codec::Dts, (0..).map(|s| crate::dts::made::random(s, 30)).find(|(w, p)| w.contains("core: None") && dts::kind(&p[0]) == Dts::Lossless).unwrap().1));
    all.push(("Express", Codec::Dts, crate::dts::made::random(2, 30).1));
    all.push(("MLP", Codec::Mlp, mlp_stream(&mut rng, 20, 200)));
    all.push(("TrueHD", Codec::TrueHd, mlp_stream(&mut rng, 2, 200)));
    all.push(("Atmos", Codec::TrueHd, mlp_stream(&mut rng, 4, 200)));
    for (_, _, p) in &mut all {
        let mut len = 0;
        p.retain(|p| { len += p.len(); len < 40_000 });
        assert!(p.len() > 5);
    }
    all
}

/// Every byte of the first 4 KB changed, one at a time: nothing panics or goes on for ever, and frames that are far enough
/// behind come out as they were. After it MLP and TrueHD wait for a major sync.
#[test]
fn a_changed_byte_costs_little() {
    let mut rng = Rng(0xdead_beef);
    for (name, codec, packets) in streams() {
        let mut data = packets.concat();
        let whole: Vec<_> = cut(codec, &data, 1 << 20).into_iter().map(|p| p.data).collect();
        assert_eq!(whole, packets, "{name}");
        let (mut most, mut where_) = (0, 0);
        for at in 0..data.len().min(4096) {
            let was = data[at];
            data[at] = match at % 3 { 0 => was ^ 1 << rng.below(8), 1 => [0, 0xff][rng.below(2)], _ => rng.next() as u8 };
            let ours = cut(codec, &data, 1 + rng.below(9000));
            if let Some(p) = ours.first() {
                params(codec, &p.data);
            }
            data[at] = was;
            let hurt = (0..packets.len()).scan(0, |n, i| { *n += packets[i].len(); Some(*n) }).position(|end| at < end).unwrap();
            let same = ours.iter().rev().zip(packets.iter().rev()).take_while(|(a, b)| a.data == **b).count();
            let lost = packets.len().saturating_sub(same + hurt);
            if lost > most {
                (most, where_) = (lost, at);
            }
        }
        // E-AC-3's length may be made a multiple of what it was.
        let limit = match codec { Codec::Mlp | Codec::TrueHd => 200, Codec::Eac3 => 6, _ => 3 };
        println!("{name}: up to {most} of {} packets are lost or changed, by byte {where_}", packets.len());
        assert!(most <= limit, "{name}: {most} lost");
    }
}

/// Pieces taken out, put in twice, overwritten and cut off, and lengths raised by it: no panic, no end that doesn't come, and
/// no more held than a frame can be long.
#[test]
fn damage_is_survived() {
    let mut rng = Rng(0xfeed_f00d);
    for (name, codec, packets) in streams() {
        let good = packets.concat();
        for round in 0..200 {
            let mut data = good.clone();
            for _ in 0..1 + rng.below(6) {
                let (at, most) = (rng.below(data.len()), [4, 40, 5000][rng.below(3)]);
                let n = 1 + rng.below(most);
                let end = (at + n).min(data.len());
                match rng.below(6) {
                    0 => drop(data.drain(at..end)),
                    1 => { let piece = data[at..end].to_vec(); let to = rng.below(data.len()); drop(data.splice(to..to, piece)); }
                    2 => data[at..end].iter_mut().for_each(|b| *b = rng.next() as u8),
                    3 => data[at..end].fill([0, 0xff][rng.below(2)]),
                    4 => data.truncate(at.max(1)),
                    _ => data[at] ^= 1 << rng.below(8),
                }
                if data.is_empty() {
                    data.push(0);
                }
            }
            let ours = cut(codec, &data, 1 + rng.below(9000));
            for p in ours.iter().take(3) {
                params(codec, &p.data);
            }
            assert!(ours.iter().map(|p| p.data.len()).sum::<usize>() <= data.len(), "{name}, round {round}");
        }
    }
}

/// Lengths that promise megabytes aren't waited for, and streams with nothing in them don't pile up.
#[test]
fn little_is_held() {
    let mut rng = Rng(3);
    let noise: Vec<u8> = (0..400_000).map(|_| rng.next() as u8).collect();
    // A substream of a megabyte by its header, whose checksum is wrong, again and again.
    let long: Vec<u8> = [0x64, 0x58, 0x20, 0x25, 0, 0x3f, 0xff, 0xff, 0xff, 0xff, 0xe0, 0, 1, 2, 3, 4].repeat(25_000);
    let mut core = crate::dts::made::for_a_file(1, 1)[0][..2100].to_vec();
    core.extend(&long);
    for data in [&noise, &long, &core, &vec![0; 400_000], &vec![0xff; 400_000]] {
        let (mut frames, mut units, mut p) = (dts::Frames::default(), mlp::Units::default(), Packet::default());
        for d in data.chunks(1000) {
            frames.push(d, Some(1));
            while frames.pop(&mut p) {}
            units.push(d, Some(1));
            while units.pop(&mut p) {}
            assert!(frames.held.buf.len() < 300_000 && units.held.buf.len() < 40_000, "{} and {} are held", frames.held.buf.len(), units.held.buf.len());
            assert!(frames.held.times.len() < 300 && units.held.times.len() < 40);
        }
    }
}
