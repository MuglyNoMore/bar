/*
 * TAK decoder
 * Copyright (c) 2012 Paul B Mahol
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

// Tests of barfoo's port of that decoder. See COPYING.DTS for the LGPL text.

//! Comparisons with FFmpeg's program, on streams made up at random and on encoded samples. Where there is none, a
//! checksum of what it gave is left.

use super::made::*;
use super::*;
use crate::alac::tests::ffmpeg;
use crate::demux::played::{damage, Played};
use crate::testing::Temp;
use crate::demux::tak::stored_md5;

/// What barfoo makes of a stream, for a comparison with FFmpeg.
struct Ours {
    what: String,
    file: Vec<u8>,
    samples: Vec<i32>,
    fmt: PcmFormat,
    /// The stream names its speakers.
    layout: bool,
}

impl Ours {
    /// By this processor's code and by the portable one, which must do the same.
    fn new(s: &Stream, layout: bool, what: String) -> Self {
        let mut d = Decoder::new(&s.config).unwrap();
        let mut samples = vec![];
        for (n, p) in s.frames.iter().enumerate() {
            let [plain, fast] = [true, false].map(|plain| {
                PLAIN.set(plain);
                let mut out = vec![7];
                let got = d.decode(p, &mut out);
                PLAIN.set(false);
                let count = got.unwrap_or_else(|e| panic!("{what}, frame {n}, plain {plain}: {e}"));
                assert_eq!((out[0], out.len()), (7, count * s.info.channels + 1), "{what}, frame {n}, plain {plain}");
                out
            });
            same(&fast[1..], &plain[1..], s.info.channels, &format!("{what}, frame {n}"));
            samples.extend_from_slice(&fast[1..]);
        }
        let fmt = d.format().unwrap();
        assert_eq!((fmt.rate, fmt.channels as usize, fmt.bits as u32), (s.info.rate, s.info.channels, s.info.bits.max(16)), "{what}");
        Ours { what, file: file(s, None, true, b""), samples, fmt, layout }
    }

    fn sum(&self) -> u64 {
        self.samples.iter().fold(0, |s, v| (s ^ *v as u32 as u64).wrapping_mul(0x100_0000_01b3))
    }
}

#[track_caller]
fn same(ours: &[i32], theirs: &[i32], channels: usize, what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    if let Some(at) = ours.iter().zip(theirs).position(|(a, b)| a != b) {
        let wrong = ours.iter().zip(theirs).filter(|(a, b)| a != b).count();
        panic!("{what}: sample {} of channel {} is {:x} and not {:x}; {wrong} of {} are wrong", at / channels, at % channels, ours[at], theirs[at], ours.len());
    }
}

/// FFmpeg makes the same of all.
fn as_ffmpeg(all: &[Ours]) {
    let files: Vec<Vec<u8>> = all.iter().map(|o| o.file.clone()).collect();
    let Some(theirs) = by_ffmpeg(&files) else { return };
    for (ours, theirs) in all.iter().zip(&theirs) {
        assert_eq!(ours.fmt.rate, theirs.rate, "{}", ours.what);
        assert!(!ours.layout || ours.fmt.chmap == theirs.chmap, "{}: {:?}, FFmpeg {:?}", ours.what, ours.fmt.chmap, theirs.chmap);
        same(&ours.samples, &theirs.samples, ours.fmt.channels.into(), &format!("{}, FFmpeg", ours.what));
    }
}

fn by_ffmpeg(files: &[Vec<u8>]) -> Option<Vec<ffmpeg::Theirs>> {
    ffmpeg::files("tak", &["-err_detect", "crccheck+explode"], files)
}

/// To try a single round again: `BARFOO_TAK_ROUND`.
fn only() -> Option<u64> {
    std::env::var("BARFOO_TAK_ROUND").ok().and_then(|r| r.parse().ok())
}

fn round(name: &str, rounds: std::ops::Range<u64>, mut one: impl FnMut(&mut Rng, u64)) {
    let only = only();
    for r in rounds.filter(|r| only.is_none_or(|o| o == *r)) {
        let seed = name.bytes().fold(r + 1, |s, b| s.wrapping_mul(0x100_0000_01b3) ^ b as u64);
        one(&mut Rng(seed | 1), r);
    }
}

#[test]
fn random_streams_as_ffmpeg() {
    // What FFmpeg's samples come to. Another one is right only after a change of the streams, and with FFmpeg there.
    const SUM: u64 = 0xea29_1645_7dd2_5a16;
    let (mut sum, mut all) = (0u64, vec![]);
    round("tak", 0..600, |rng, r| {
        let kind = random::Kind::random(rng);
        let s = random::stream(rng, &kind, 5);
        let ours = Ours::new(&s, kind.layout.is_some_and(|l| !l.is_empty()), format!("round {r}, {:?}", kind.info));
        sum = sum.rotate_left(1) ^ ours.sum();
        all.push(ours);
    });
    as_ffmpeg(&all);
    assert!(only().is_some() || sum == SUM, "{sum:#018x}");
}

/// Taps, from small ones to those that need more than 32 bits on the way.
#[test]
fn taps_by_all_ways() {
    round("taps", 0..30_000, |rng, r| {
        let mut f = Filter::new();
        (f.count, f.quant) = (rng.of(&filter::TAPS[..15]), rng.from(3, 10) as u32);
        let size = rng.from(6, 7) as u32;
        let mut k = random::coefficients(rng, f.count, size);
        if rng.one_in(3) {
            // The largest make them grow step by step, past where 32 bits are too few.
            k[2..f.count].iter_mut().for_each(|k| if rng.one_in(2) { *k = -512 });
        }
        let [a, b] = [true, false].map(|plain| {
            PLAIN.set(plain);
            f.make(&k);
            PLAIN.set(false);
            f.taps
        });
        assert!(a == b, "round {r}: {} taps", f.count);
    });
}

#[test]
fn encoded_samples_come_back() {
    let mut all = vec![];
    for (bits, rate, channels) in [(16, 44_100, 2), (24, 96_000, 2), (24, 48_000, 6), (8, 22_050, 1), (16, 48_000, 5), (24, 192_000, 2), (16, 8000, 3)] {
        for taps in filter::TAPS.into_iter().take(15) {
            let samples = crate::bench::music(rate as usize * 3 / 2, channels, bits, rate);
            let s = encode(&samples, channels, bits, rate, Way { taps, parts: 1 + taps / 4 % 4 });
            let what = format!("{bits}/{rate}, {channels} channels, {taps} taps");
            let ours = Ours::new(&s, false, what);
            assert!(ours.samples == samples, "{}", ours.what);
            all.push(ours);
        }
    }
    as_ffmpeg(&all);
}

/// A damaged packet is an error, and the next good one comes out as it should.
#[test]
fn damaged_packets() {
    round("packets", 0..150, |rng, r| {
        let kind = random::Kind::random(rng);
        let s = random::stream(rng, &kind, 3);
        for plain in [true, false] {
            PLAIN.set(plain);
            let mut d = Decoder::new(&s.config).unwrap();
            let mut good = Vec::new();
            for f in &s.frames {
                good.clear();
                d.decode(f, &mut good).unwrap();
                let mut bad = f.clone();
                match rng.from(0, 2) {
                    0 => bad.truncate(rng.from(0, f.len() - 1)),
                    1 => bad[rng.from(0, f.len() - 1)] ^= 1 << rng.from(0, 7),
                    _ => bad.fill(rng.next() as u8),
                }
                let mut out = vec![1, 2, 3];
                assert!(d.decode(&bad, &mut out).is_err() && out == [1, 2, 3], "round {r}");
                out.clear();
                d.decode(f, &mut out).unwrap();
                assert!(out == good, "round {r}");
            }
            PLAIN.set(false);
        }
    });
}

/// With checksums that are never wrong: nothing worse than an error comes of damage, and the same by all ways.
#[test]
fn nonsense_by_all_ways() {
    crc::TRUST.set(true);
    let (mut fine, mut all) = (0, 0);
    round("nonsense packets", 0..700, |rng, r| {
        let kind = random::Kind::random(rng);
        let s = random::stream(rng, &kind, 2);
        let mut d = Decoder::new(&s.config).unwrap();
        for f in &s.frames {
            for _ in 0..4 {
                let mut bad = f.clone();
                // Past the header, or the rest is hardly ever reached.
                let from = Header::read(f).unwrap().len.min(f.len() - 1);
                for _ in 0..rng.of(&[1, 1, 3, 20]) {
                    let at = rng.from(from, f.len() - 1);
                    bad[at] = rng.next() as u8;
                }
                if rng.one_in(6) {
                    let at = rng.from(from, f.len() - 1);
                    bad[at..].iter_mut().for_each(|b| *b = rng.next() as u8);
                }
                if rng.one_in(6) {
                    bad.truncate(rng.from(from, f.len()));
                }
                let mut results = [true, false].map(|plain| {
                    PLAIN.set(plain);
                    let mut out = Vec::new();
                    let n = d.decode(&bad, &mut out).ok();
                    PLAIN.set(false);
                    (n, out)
                });
                all += 1;
                fine += results[0].0.is_some() as u32;
                let [a, b] = &mut results;
                assert_eq!(a.0, b.0, "round {r}, {:?}", kind.info);
                let wrong = a.1.iter().zip(&b.1).position(|(a, b)| a != b);
                assert!(wrong.is_none(), "round {r}, {:?}: sample {wrong:?} of {:?}", kind.info, a.0);
            }
        }
    });
    println!("{fine} of {all} decoded");
}

/// The filter over a pair of channels, up to the last sample of slices that end with it.
#[test]
fn filtered_pairs_by_all_ways() {
    let mut rng = Rng(3);
    for n in (257..300).chain([512, 520, 528, 4096, 11025]) {
        for (mode, long) in [(6, false), (6, true), (7, false), (7, true)] {
            let mut p = Pair { mode, first: 0, second: 1, shift: rng.from(0, 9) as u32, factor: 0, taps: [0; 16], long, begin: rng.one_in(2), end: rng.one_in(2) };
            p.taps.iter_mut().for_each(|t| *t = (rng.next() as i16) >> 2);
            let mut sound = || (0..n).map(|_| rng.next() as i32 >> 8).collect::<Vec<i32>>();
            let (first, second) = (sound(), sound());
            let [a, b] = [true, false].map(|plain| {
                let (mut first, mut second) = (first.clone(), second.clone());
                PLAIN.set(plain);
                pairs::undo(&p, &mut first, &mut second);
                PLAIN.set(false);
                (first, second)
            });
            assert!(a == b, "{n} samples, {p:?}");
        }
    }
}

/// Take out what a stream says of its length.
fn without_length(s: &mut Stream) {
    let clear = |data: &mut [u8], from: usize| (from..from + 35).for_each(|i| data[i / 8] &= !(1 << (i % 8)));
    clear(&mut s.config, 14);
    let f = &mut s.frames[0];
    let h = Header::read(f).unwrap();
    let len = h.len;
    clear(f, if h.last.is_some() { 56 } else { 40 } + 14);
    let crc = crc::crc24(&f[..len - 3]).to_le_bytes();
    f[len - 3..len].copy_from_slice(&crc[..3]);
}

const TAG: &[u8] = b"APETAGEX\xd0\x07\0\0\x30\0\0\0\x01\0\0\0\0\0\0\xa0\0\0\0\0\0\0\0\0\
\x01\0\0\0\0\0\0\0Title\0\xff\xa0APETAGEX\xd0\x07\0\0\x30\0\0\0\x01\0\0\0\0\0\0\x80\0\0\0\0\0\0\0\0";

#[test]
fn files_as_ffmpeg() {
    let old = [&b"TAG"[..], &[b' '; 125]].concat();
    let (mut files, mut sounds) = (vec![], vec![]);
    round("files", 0..48, |rng, r| {
        let (bits, rate, channels) = rng.of(&[(16, 44_100, 2), (24, 96_000, 2), (24, 48_000, 6), (8, 22_050, 1), (24, 192_000, 2), (16, 8000, 3)]);
        // From a few samples to 20 frames, and just as many as fill them.
        let frame = if rate > 65_536 { MOST } else { rate as usize / 4 };
        let len = rng.of(&[1, 9, 100, frame, frame * 7, frame + 3, frame * 3 - 1]) + if rng.one_in(2) { frame * rng.from(0, 12) } else { rng.from(0, frame * 9) };
        let samples = crate::bench::music(len, channels, bits, rate);
        let mut s = encode(&samples, channels, bits, rate, Way { taps: rng.of(&[4, 32]), parts: 1 });
        let unknown = rng.one_in(3);
        if unknown {
            without_length(&mut s);
        }
        let md5 = rng.one_in(2).then_some([r as u8; 16]);
        let last = rng.one_in(2);
        let extra = rng.of(&[0, 1, 2, 3]);
        let extra = [&[][..], TAG, &old, &[TAG, &old].concat()][extra].to_vec();
        let what = format!("round {r}: {bits}/{rate}/{channels}, {len} samples, unknown {unknown}, last {last}, {} behind", extra.len());
        let mut data = file(&s, md5, last, &extra);
        // FFmpeg takes a tag for a part of the last frame, which it can't be without the block that says where that ends.
        files.push(data.clone());
        if rng.one_in(4) {
            // A tag in front.
            data.splice(0..0, *b"ID3\x04\0\0\0\0\x01\x02").for_each(drop);
            data.splice(10..10, [0xff; 130]).for_each(drop);
        }
        let f = Temp::new("files.tak", &data);
        let mut r = f.open().unwrap();
        assert_eq!((r.fmt.rate, r.fmt.channels as usize, r.fmt.bits as u32, r.frames), (rate, channels, bits.max(16), Some(len as u64)), "{what}");
        assert!(r.tags.contains(&("encoder".into(), "TAK 2.3.1".into())), "{what}: {:?}", r.tags);
        assert_eq!(stored_md5(f.path()), md5.map(|m| (m, bits as u8)));
        let track = crate::decode::probe_file(f.path()).unwrap().remove(0);
        assert_eq!((track.rate, track.channels as usize), (rate, channels), "{what}");
        assert!((track.duration - len as f64 / rate as f64).abs() < 1e-6, "{what}: {}", track.duration);
        for _ in 0..2 {
            let out = r.rest();
            assert!(out == samples, "{what}: {} samples", out.len() / channels);
            r.seek(0);
        }
        assert!(damage(f.path()).is_empty(), "{what}");
        for i in 0..40 {
            let to = match i {
                0 => len,
                1 => len + 7,
                2 => len - 1,
                _ if i % 2 == 0 => rng.from(0, len / frame) * frame,
                _ => rng.from(0, len),
            };
            r.seek(to);
            let first = r.read();
            assert_eq!(first.is_some(), to < len, "{what}, seek to {to}");
            let Some(mut rest) = first else { continue };
            assert_eq!(r.at, to as u64, "{what}, seek to {to}");
            assert!(samples[to * channels..].starts_with(&rest), "{what}, seek to {to}");
            if i % 8 == 0 {
                rest.extend(r.rest());
                assert!(rest == samples[to * channels..], "{what}, seek to {to}");
            }
        }
        sounds.push((what, samples));
    });
    if let Some(theirs) = by_ffmpeg(&files) {
        theirs.iter().zip(&sounds).for_each(|(theirs, (what, samples))| assert!(theirs.samples == *samples, "{what}: FFmpeg"));
    }
}

/// Files that say less than they could, or something wrong.
#[test]
fn odd_files() {
    let (rate, frame) = (8000, 2000);
    let samples = crate::bench::music(9000, 2, 16, rate);
    let encoded = || encode(&samples, 2, 16, rate, Way { taps: 8, parts: 1 });
    let s = encoded();
    let with = |data: &[u8]| Temp::new("odd.tak", data);
    for other in [&b""[..], b"tBa", b"fLaC with something behind it", b"ID3\x04\0\0\0\0\0\x05", b"tBaK", b"tBaK\0\0\0\0"] {
        let f = with(other);
        assert!(f.open().is_err() && stored_md5(f.path()).is_none());
    }
    assert!(Played::open(&format!("{}.none", with(b"").path())).is_err());
    // A damaged MD5 is none, and a damaged stream info comes from the first frame.
    let good = file(&s, Some([9; 16]), true, b"");
    let md5 = good.windows(16).position(|w| w == [9; 16]).unwrap();
    let start = good.windows(2).position(|w| w == SYNC).unwrap();
    let mut bad = good.clone();
    bad[md5 + 3] ^= 1;
    let f = with(&bad);
    assert!(stored_md5(f.path()).is_none() && f.open().unwrap().rest() == samples && damage(f.path()).is_empty());
    bad[9] ^= 4;
    // The block that ends them has no length.
    bad[start - 2] = 9;
    let f = with(&bad);
    let mut r = f.open().unwrap();
    assert!(r.frames == Some(9000) && r.rest() == samples && damage(f.path()).is_empty());
    // With neither there is nothing to begin with.
    bad[start + 9] ^= 1;
    assert!(with(&bad).open().is_err());
    // More or fewer samples than it says: all of them play.
    for says in [9500, 8500, 90_000, 1] {
        let mut s = encoded();
        s.config = config(&Info { samples: says, ..s.info }, None);
        let f = with(&file(&s, None, false, b""));
        let mut r = f.open().unwrap();
        assert!(r.frames == Some(9000) && r.rest() == samples && damage(f.path()) == [9000], "{says}");
        // Without the last frame, too.
        s.frames.pop();
        let f = with(&file(&s, None, false, b""));
        let mut r = f.open().unwrap();
        assert!(r.rest() == samples[..8000 * 2] && damage(f.path()) == if says > 8000 { vec![8000] } else { vec![] }, "{says}");
        assert_eq!(r.frames, Some(if says == 9500 || says == 8500 { says } else { 8000 }));
    }
    // One cut from a longer file begins at its first frame.
    let mut s = encoded();
    s.frames.drain(..2);
    s.config = config(&Info { samples: 0, ..s.info }, None);
    let f = with(&file(&s, None, false, TAG));
    let mut r = f.open().unwrap();
    assert_eq!(r.frames, Some(9000 - 2 * frame as u64));
    let rest = &samples[2 * 2 * frame..];
    assert!(r.rest() == rest && damage(f.path()).is_empty());
    r.seek(4000);
    assert!(r.read().is_some_and(|b| rest[2 * 4000..].starts_with(&b)) && r.at == 4000);
    // So many bytes of damage that no frame could have them.
    for lost in [0, 1, 4] {
        for unknown in [false, true] {
            let mut s = encoded();
            if unknown {
                s.config = config(&Info { samples: 0, ..s.info }, None);
            }
            s.frames[lost] = vec![0; 1_300_000];
            let f = with(&file(&s, None, false, b""));
            let mut expected = samples.clone();
            if lost == 4 { expected.truncate(2 * 4 * frame) } else { expected[2 * lost * frame..][..2 * frame].fill(0) }
            let mut r = f.open().unwrap();
            assert!(r.rest() == expected, "{lost}, {unknown}");
            assert_eq!(damage(f.path()), if lost == 4 && unknown { vec![] } else { vec![(lost * frame) as u64] }, "{lost}, {unknown}");
            for to in [1, 2001, 4000, 7999] {
                r.seek(to);
                assert!(r.rest() == expected[2 * to..], "{lost}, {unknown}, from {to}");
            }
        }
    }
}

/// `barfoo verify` compares with the MD5 of a file, if it has a good one.
#[test]
fn files_against_their_md5() {
    use md5::{Digest, Md5};
    crate::decode::init();
    for (bits, channels) in [(16, 2), (24, 2), (8, 1)] {
        let samples = crate::bench::music(9000, channels, bits, 8000);
        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes().into_iter().skip(4 - bits as usize / 8)).collect();
        let s = encode(&samples, channels, bits, 8000, Way { taps: 8, parts: 1 });
        let verify = |md5: Option<[u8; 16]>, damage: usize| {
            let mut data = file(&s, md5, true, b"");
            let at = data.len() - 100;
            data[at] ^= damage as u8;
            crate::verify(vec![Temp::new("verify.tak", &data).path().into()])
        };
        let good = Some(<[u8; 16]>::from(Md5::digest(&bytes)));
        // Bytes have no sign in WAV files, and here they come out as 16 bits.
        let (yes, no) = if bits == 8 { ((0, 0, 1), (0, 0, 1)) } else { ((1, 0, 0), (0, 1, 0)) };
        assert_eq!((verify(good, 0), verify(good, 1), verify(Some([1; 16]), 0), verify(None, 0)), (yes, no, no, (0, 0, 1)), "{bits} bits");
    }
}

/// One that gets shorter while it is open ends early, and says so.
#[test]
fn a_file_gets_shorter() {
    let (rate, frame) = (192_000, MOST);
    let samples = crate::bench::music(frame * 20, 2, 24, rate);
    let s = encode(&samples, 2, 24, rate, Way { taps: 8, parts: 1 });
    let good = file(&s, None, true, b"");
    let start = good.windows(2).position(|w| w == SYNC).unwrap();
    let third = start + s.frames[..13].iter().map(Vec::len).sum::<usize>();
    let f = Temp::new("shorter.tak", &good);
    let mut r = f.open().unwrap();
    std::fs::OpenOptions::new().write(true).open(f.path()).unwrap().set_len(third as u64).unwrap();
    assert!(r.rest() == samples[..13 * 2 * frame]);
    let before = crate::errlog::reported_here();
    drop(r);
    assert!(crate::errlog::reported_here() > before);
    // The same when it is opened then.
    let mut r = f.open().unwrap();
    assert!(r.frames == Some(13 * frame as u64) && r.rest() == samples[..13 * 2 * frame] && damage(f.path()) == [13 * frame as u64]);
}

/// Every speaker a stream names has its place, and one that names none has the usual ones.
#[test]
fn speakers() {
    let info = Info { codec: 4, rate: 48_000, channels: 4, bits: 24, samples: 1, frame: 12_000, speakers: [-1; 6] };
    let map = |layout: Option<&[u32]>| Decoder::new(&config(&info, layout)).unwrap().format().unwrap().chmap;
    assert_eq!(map(Some(&[1, 2, 5, 6])), [0, 1, 4, 5]);
    assert_eq!(map(Some(&[2, 1, 10, 11])), [1, 0, 9, 10]);
    // None, unknown, and one that was there before.
    assert_eq!(map(Some(&[1, 0, 63, 1])), [0, -1, -1, -1]);
    let usual = crate::speakers::order(crate::speakers::default_mask(4), 4);
    assert!(map(None) == usual && map(Some(&[0; 4])) == usual && map(Some(&[])) == usual);
}

/// What can't be decoded is refused.
#[test]
fn unknown_formats() {
    let good = Info { codec: 2, rate: 44_100, channels: 2, bits: 16, samples: 1, frame: 11_025, speakers: [-1; 6] };
    let data = config(&good, None);
    assert_eq!(Info::parse(&data).unwrap(), good);
    assert!(Info::parse(&data[..8]).is_err() && Info::parse(&[]).is_err() && Info::parse(&[0xff; 40]).is_err());
    for bad in [Info { codec: 3, ..good }, Info { bits: 20, ..good }, Info { channels: 3, ..good }, Info { codec: 4, channels: 7, ..good }] {
        assert!(Decoder::new(&config(&bad, None)).is_err(), "{bad:?}");
    }
    // A frame's length of a kind that there isn't.
    let mut bad = data.clone();
    bad[1] |= 0x3c;
    assert!(Info::parse(&bad).unwrap_err().to_string().contains("frame length"));
    // Nothing is known of the stream until a frame says it.
    let s = encode(&crate::bench::music(30_000, 2, 16, 44_100), 2, 16, 44_100, Way { taps: 4, parts: 1 });
    let mut d = Decoder::new(&[]).unwrap();
    let mut out = Vec::new();
    assert!(d.format().is_none() && d.decode(&s.frames[1], &mut out).is_err() && out.is_empty());
    assert!(d.decode(&s.frames[0], &mut out).is_ok() && d.decode(&s.frames[1], &mut out).is_ok());
    d.reset();
    assert!(d.format().is_none() && d.decode(&s.frames[1], &mut out).is_err());
    assert!(d.decode(&[], &mut out).is_err() && d.decode(&SYNC, &mut out).is_err());
}

/// What is damaged is silent, and all else is where it was.
#[test]
fn damaged_files() {
    round("damaged", 0..60, |rng, r| {
        let (bits, rate, channels) = rng.of(&[(16, 44_100, 2), (24, 96_000, 2), (24, 48_000, 6)]);
        let frame = if rate > 65_536 { MOST } else { rate as usize / 4 };
        let len = frame * rng.from(3, 12) + rng.from(1, frame);
        let samples = crate::bench::music(len, channels, bits, rate);
        let s = encode(&samples, channels, bits, rate, Way { taps: 16, parts: 2 });
        let count = s.frames.len();
        let whole = file(&s, None, rng.one_in(2), TAG);
        let start = whole.windows(2).position(|w| w == SYNC).unwrap();
        let starts: Vec<usize> = s.frames.iter().scan(start, |at, f| Some(std::mem::replace(at, *at + f.len()))).collect();
        let mut data = whole.clone();
        let mut lost = vec![false; count];
        let way = rng.from(0, 3);
        for _ in 0..rng.from(1, 3) {
            let n = rng.from(0, count - 1);
            let (at, size) = (starts[n], s.frames[n].len());
            match way {
                // In what is behind the header, in the header, or a frame that isn't there at all.
                0 => data[at + rng.from(64, size - 1)] ^= rng.from(1, 255) as u8,
                1 => data[at + rng.from(0, 7)] ^= rng.from(1, 255) as u8,
                2 => data[at..at + size].fill(rng.of(&[0, 0xff])),
                _ => {}
            }
            lost[n] |= way < 3;
        }
        if way == 3 {
            // One that was cut out. Without the first the file would be one cut from a longer one.
            let n = rng.from(1, count - 2);
            data.drain(starts[n]..starts[n + 1]);
            lost[n] = true;
        }
        let what = format!("round {r}: way {way}, {lost:?}");
        let expected: Vec<i32> = samples.chunks(frame * channels).zip(&lost).flat_map(|(f, lost)| f.iter().map(|v| if *lost { 0 } else { *v }).collect::<Vec<_>>()).collect();
        // Nothing tells how much was lost at the end, but for a frame's own header.
        let sound = if way == 0 { len } else { (lost.iter().rposition(|l| !l).map_or(0, |n| n + 1) * frame).min(len) };
        let f = Temp::new("damaged.tak", &data);
        let mut r = f.open().unwrap();
        // So many are missing at the end that it was cut off.
        let cut_off = len - sound > (len / 16).max(frame);
        assert_eq!(r.frames, Some(if cut_off { sound } else { len } as u64), "{what}");
        let out = r.rest();
        assert!(out == expected[..sound * channels], "{what}: {} of {sound}", out.len() / channels);
        let damage = damage(f.path());
        for (n, lost) in lost.iter().enumerate() {
            let place = (n * frame) as u64;
            // Of frames lost one after another the first will do.
            assert!(!lost || damage.contains(&place) || n > 0 && damage.iter().any(|d| *d < place), "{what}: {damage:?}");
        }
        assert!(!damage.is_empty() && damage.iter().all(|d| lost[*d as usize / frame]), "{what}: {damage:?}");
        for _ in 0..10 {
            let to = rng.from(0, len);
            r.seek(to);
            let first = r.read();
            assert!(first.is_none() || r.at == to as u64, "{what}, seek to {to}");
            let mut rest = first.unwrap_or_default();
            rest.extend(r.rest());
            assert!(rest == expected[to.min(sound) * channels..sound * channels], "{what}, seek to {to}");
        }
        // Cut off anywhere.
        let cut = rng.from(0, whole.len());
        if let Ok(mut r) = Temp::new("cut.tak", &whole[..cut]).open() {
            let out = r.rest();
            // The frame that was cut is silent, if its header is there.
            let whole = starts.iter().zip(&s.frames).filter(|(at, f)| *at + f.len() <= cut).count() * frame;
            let (sound, silence) = out.split_at(whole.min(len) * channels);
            assert!(samples.starts_with(sound) && silence.len() <= frame * channels && silence.iter().all(|v| *v == 0), "{what}, cut at {cut}");
        } else {
            assert!(cut < start + s.frames[0].len(), "{what}, cut at {cut}");
        }
    });
}

/// Files of nonsense and those with bytes changed anywhere never do more than fail.
#[test]
fn nonsense_in_files() {
    round("nonsense", 0..300, |rng, r| {
        let samples = crate::bench::music(9000, 2, 16, 8000);
        let mut data = file(&encode(&samples, 2, 16, 8000, Way { taps: 8, parts: 1 }), Some([1; 16]), true, TAG);
        for _ in 0..rng.from(1, 20) {
            // Mostly in the metadata.
            let most = if rng.one_in(3) { data.len() } else { 250 };
            let at = rng.from(4, most - 1);
            data[at] = rng.next() as u8;
        }
        if rng.one_in(4) {
            data[4..].iter_mut().for_each(|b| *b = rng.next() as u8 >> rng.from(0, 7));
        }
        let f = Temp::new("nonsense.tak", &data);
        let _ = (stored_md5(f.path()), crate::decode::probe_file(f.path()));
        if let Ok(mut r) = f.open() {
            let mut reads = 0;
            while r.read().is_some() {
                reads += 1;
                assert!(reads < 1 << 20);
            }
            for _ in 0..5 {
                r.seek(rng.from(0, 16_000));
                r.read();
            }
        }
        let _ = r;
    });
}

/// Samples of music, in files named `<bits>-<rate>-<channels>-<anything>.raw` that hold interleaved
/// 32-bit ones, in the folder `BARFOO_TAK_CLIPS`.
fn clips() -> Vec<(String, u32, u32, usize, Vec<i32>)> {
    let folder = std::env::var("BARFOO_TAK_CLIPS").expect("BARFOO_TAK_CLIPS");
    let mut all: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "raw"))
        .map(|p| {
            let name = p.file_stem().unwrap().to_str().unwrap().to_string();
            let n: Vec<usize> = name.split('-').take(3).map(|n| n.parse().unwrap()).collect();
            let samples = std::fs::read(&p).unwrap().as_chunks().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
            (name, n[0] as u32, n[1] as u32, n[2], samples)
        })
        .collect();
    all.sort();
    all
}

/// Music comes back as it was, and as FFmpeg has it.
#[test]
#[ignore = "needs music"]
fn clips_come_back() {
    for (name, bits, rate, channels, samples) in clips() {
        for (taps, parts) in [(12, 1), (32, 2), (80, 3), (160, 4), (256, 2)] {
            let s = encode(&samples, channels, bits, rate, Way { taps, parts });
            let ours = Ours::new(&s, false, format!("{name}, {taps} taps"));
            assert!(ours.samples == samples, "{}", ours.what);
            as_ffmpeg(&[ours]);
            let size = s.frames.iter().map(Vec::len).sum::<usize>();
            println!("{name}, {taps} taps: {:.1}%", size as f64 * 800.0 / (samples.len() * bits as usize) as f64);
        }
    }
}
