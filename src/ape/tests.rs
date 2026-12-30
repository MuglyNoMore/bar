/*
 * Monkey's Audio lossless audio decoder
 * Copyright (c) 2007 Benjamin Zores <ben@geexbox.org>
 *  based upon libdemac from Dave Chapman.
 *
 * This file is based on FFmpeg's.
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

//! Comparisons with FFmpeg's program on streams made up at random, and with what they were made of.

use super::made::*;
use super::*;
use crate::alac::tests::ffmpeg;
use crate::demux::played::damage;
use crate::testing::Temp;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }
    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}

/// Sound of every kind, in pieces: waves, noise of all sizes, silence, single clicks, the loudest there
/// is, and channels that are alike or opposite.
fn sound(rng: &mut Rng, frames: usize, channels: usize, depth: u32) -> Vec<i32> {
    let top = (1i64 << (depth - 1)) - 1;
    let mut out = Vec::with_capacity(frames * channels);
    while out.len() < frames * channels {
        let len = 1 + rng.below(frames / 2 + 1);
        let size = top >> rng.below(depth as usize);
        let kind = rng.below(8);
        let step = (rng.below(1000) + 1) as f64 / 3000.0;
        let relation = rng.below(4);
        for i in 0..len {
            let noise = |rng: &mut Rng, size: i64| rng.next() as i64 % (2 * size + 1) - size;
            let first = match kind {
                0 => 0,
                1 => noise(rng, size),
                2 => if rng.below(200) == 0 { noise(rng, top) } else { 0 },
                3 => if (i as f64 * step) as i64 % 2 == 0 { top } else { -top - 1 },
                _ => (((i as f64 * step).sin() * 0.9 * size as f64) as i64 + noise(rng, size / 50 + 1)).clamp(-top - 1, top),
            };
            for c in 0..channels {
                let v = match (c, relation) {
                    (0, _) | (_, 0) => first,
                    (_, 1) => -1 - first,
                    _ => (first / 2 + noise(rng, size / 20 + 1)).clamp(-top - 1, top),
                };
                out.push(v as i32);
            }
        }
    }
    out.truncate(frames * channels);
    out
}

/// A version of each kind there is, and the levels it has.
const VERSIONS: [u16; 16] = [3800, 3810, 3820, 3830, 3850, 3860, 3880, 3890, 3900, 3910, 3920, 3930, 3950, 3970, 3980, 3990];

fn plans() -> impl Iterator<Item = Plan> {
    VERSIONS.into_iter().flat_map(|version| {
        [1000, 2000, 3000, 4000, 5000].into_iter().filter(move |l| *l < 5000 || version >= 3930).flat_map(move |level| {
            [8, 16, 24].into_iter().flat_map(move |depth| (1..=2).map(move |channels| Plan { version, level, depth, channels, wide: false }))
        })
    })
}

fn ours(plan: &Plan) -> Decoder {
    Decoder::new(&plan.config(), 44_100, plan.channels as u16, plan.depth as u8).unwrap()
}

fn justified(samples: &[i32], depth: u32) -> Vec<i32> {
    samples.iter().map(|v| v << (32 - depth)).collect()
}

#[track_caller]
fn same(ours: &[i32], theirs: &[i32], what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}");
    if let Some(i) = ours.iter().zip(theirs).position(|(a, b)| a != b) {
        let n = ours.iter().zip(theirs).filter(|(a, b)| a != b).count();
        panic!("{what}: sample {i} of {} is {:x} and not {:x}, {n} are wrong", ours.len(), ours[i], theirs[i]);
    }
}

#[test]
fn made_frames_as_ffmpeg() {
    let mut rng = Rng(1);
    let (mut files, mut sounds) = (vec![], vec![]);
    for (n, plan) in plans().enumerate() {
        let mut ours = ours(&plan);
        for round in 0..6 {
            let frames = [1, 4, 5, 63, 300, 5000][round] + rng.below(300);
            let mut s = sound(&mut rng, frames, plan.channels, plan.depth);
            if plan.version < 3910 && plan.depth == 24 {
                // What the predictors leave of louder ones is too much for their codes.
                s.iter_mut().for_each(|v| *v >>= 6);
            }
            match round {
                4 => s.fill(0),
                5 if plan.channels == 2 => s.chunks_mut(2).for_each(|v| v[1] = v[0]),
                _ => {}
            }
            let what = format!("{plan:?}, round {round}");
            let expected = justified(&s, plan.depth);
            let p = packet(plan, if plan.version < 3810 { rng.below(32) } else { rng.below(4) } as u32, &s);
            let mut out = vec![7];
            assert_eq!(ours.decode(&p, &mut out).expect(&what), frames, "{what}");
            same(&out[1..], &expected, &what);
            // From 3.83 to 3.89 FFmpeg looks for the marks of special frames in the wrong place.
            let special = s.iter().all(|v| *v == 0) || plan.channels == 2 && s.chunks(2).all(|v| v[0] == v[1]);
            // One of the first four of each, and one of the others.
            if (round == n % 4 || round == 4 + n % 2) && !(special && (3821..3900).contains(&plan.version)) {
                files.push(file(plan, 44_100, &s, frames, &[], &[]));
                sounds.push((what, expected));
            }
        }
    }
    let Some(theirs) = ffmpeg::files("ape", STRICT, &files) else { return };
    theirs.iter().zip(&sounds).for_each(|(theirs, (what, expected))| same(&theirs.samples, expected, &format!("FFmpeg, {what}")));
}

/// FFmpeg ends at a frame's damage.
const STRICT: &[&str] = &["-err_detect", "crccheck+explode"];

#[test]
fn more_channels_and_wide_ones_come_back() {
    let mut rng = Rng(2);
    for level in [1000, 2000, 3000, 4000, 5000] {
        for (channels, depth, wide) in [(3, 16, false), (6, 24, false), (8, 8, false), (2, 24, true), (1, 24, true)] {
            let plan = Plan { version: 3990, level, depth, channels, wide };
            let mut d = ours(&plan);
            for _ in 0..3 {
                let frames = 1 + rng.below(4000);
                let s = sound(&mut rng, frames, channels, depth);
                let p = packet(plan, 0, &s);
                let mut out = vec![];
                assert_eq!(d.decode(&p, &mut out).expect(&format!("{plan:?}")), frames);
                same(&out, &justified(&s, depth), &format!("{plan:?}"));
            }
        }
    }
}

#[test]
fn damaged_frames_give_errors() {
    let mut rng = Rng(3);
    for plan in plans().filter(|p| p.depth != 8) {
        let mut d = ours(&plan);
        let mut s = sound(&mut rng, 1500, plan.channels, plan.depth);
        s.iter_mut().for_each(|v| *v >>= if plan.depth == 24 { 6 } else { 0 });
        s[7] = 3;
        let good = packet(plan, 0, &s);
        for round in 0..12 {
            let mut p = good.clone();
            match round {
                0 => p.truncate(rng.below(p.len())),
                1 => p.truncate(12),
                2 => (0..4).for_each(|i| p[i] = 255),
                3 => p[8..].iter_mut().for_each(|v| *v = rng.next() as u8),
                4 => p[12..].fill(0),
                5 => p[12..].fill(255),
                _ => {
                    let at = 8 + rng.below(p.len() - 8);
                    p[at] ^= 1 << rng.below(8);
                }
            }
            let mut out = vec![1, 2, 3];
            let got = d.decode(&p, &mut out);
            if got.is_err() {
                assert_eq!(out, [1, 2, 3]);
            } else if plan.version >= 3900 && out[3..].iter().any(|v| *v != 0) {
                // Only what doesn't matter was changed: the byte that is ignored, or some at the end. (Or
                // the mark of silence, which nothing checks.)
                same(&out[3..], &justified(&s, plan.depth), &format!("{plan:?}, round {round}"));
            }
            out.clear();
            d.decode(&good, &mut out).unwrap();
            same(&out, &justified(&s, plan.depth), &format!("{plan:?} after round {round}"));
        }
    }
}

/// A WAV file's header, with a mask where there are more than two channels.
fn wave(channels: usize, mask: u32) -> Vec<u8> {
    let mut h = b"RIFF\0\0\0\0WAVEfmt \x28\0\0\0\xfe\xff".to_vec();
    h.extend([channels as u8, 0]);
    h.extend(48_000u32.to_le_bytes());
    h.extend([0, 0, 0, 0, 0, 0, 16, 0, 22, 0, 16, 0]);
    h.extend(mask.to_le_bytes());
    h.extend([1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
    h.extend(b"data\0\0\0\0");
    h
}

#[test]
fn made_files_as_ffmpeg() {
    let mut rng = Rng(4);
    let (mut files, mut sounds) = (vec![], vec![]);
    for (i, version) in VERSIONS.into_iter().enumerate() {
        for level in [1000, 4000] {
            let plan = Plan { version, level, depth: [16, 24, 8][i % 3], channels: 1 + (i + level as usize / 1000) % 2, wide: false };
            let per_frame = if version >= 3980 { 7000 } else { frame_length(version, level) };
            let frames = per_frame * 2 + 1 + rng.below(per_frame);
            let mut s = sound(&mut rng, frames, plan.channels, plan.depth);
            // (FFmpeg can't do special frames before 3.90.)
            s.iter_mut().enumerate().for_each(|(i, v)| *v = (*v >> if plan.depth == 24 { 6 } else { 1 }) + (i % 37 == 0) as i32);
            let header = if i % 2 == 0 { wave(plan.channels, 0) } else { vec![] };
            let made = file(plan, 44_100, &s, per_frame, &header, &[9; 13]);
            // A tag in front and one behind.
            let id3 = [&b"ID3\x04\0\0\0\0\x01\x05"[..], &[0; 133]].concat();
            let apev2 = [&b"\x04\0\0\0\0\0\0\0Title\0Four"[..], b"APETAGEX\xd0\x07\0\0\x32\0\0\0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"].concat();
            // (FFmpeg opens none with the first.)
            files.push([&made[..], &apev2].concat());
            let made = [&id3[..], &made, &apev2].concat();
            let path = Temp::new("made.ape", &made);
            let what = format!("{plan:?}");
            let expected = justified(&s, plan.depth);
            let mut r = path.open().expect(&what);
            assert_eq!((r.frames, r.fmt.rate, r.fmt.channels as usize, r.fmt.bits as u32), (Some(frames as u64), 44_100, plan.channels, plan.depth.max(16)), "{what}");
            let track = crate::decode::probe_file(path.path()).unwrap().remove(0);
            assert!(track.rate == 44_100 && (track.duration - frames as f64 / 44_100.0).abs() < 1e-6 && track.title == "Four", "{what}");
            same(&r.rest(), &expected, &what);
            for to in [0, 1, per_frame - 1, per_frame, frames - 1, frames, rng.below(frames), rng.below(frames)] {
                r.seek(to);
                let first = r.read();
                assert!(first.is_none() || r.at == to as u64, "{what} from {to}");
                let mut rest = first.unwrap_or_default();
                rest.extend(r.rest());
                same(&rest, &expected[to * plan.channels..], &format!("{what} from {to}"));
            }
            assert!(damage(path.path()).is_empty(), "{what}");
            sounds.push((what, expected));
        }
    }
    let Some(theirs) = ffmpeg::files("ape", STRICT, &files) else { return };
    theirs.iter().zip(&sounds).for_each(|(theirs, (what, expected))| same(&theirs.samples, expected, &format!("FFmpeg, {what}")));
}

#[test]
fn speakers_come_from_the_wave_header() {
    let plan = Plan { version: 3990, level: 2000, depth: 16, channels: 4, wide: false };
    let s = sound(&mut Rng(5), 9000, 4, 16);
    for (mask, speakers) in [(0x33, [0, 1, 4, 5]), (0x3, [0, 1, 2, 8])] {
        let path = Temp::new("speakers.ape", &file(plan, 48_000, &s, 4000, &wave(4, mask), &[]));
        let mut r = path.open().unwrap();
        // A mask for other channels than there are says nothing.
        let usual = crate::speakers::order(crate::speakers::default_mask(4), 4);
        assert_eq!(r.fmt.chmap, if mask == 0x3 { usual } else { speakers.to_vec() });
        same(&r.rest(), &justified(&s, 16), "four channels");
    }
}

/// Files of a kind that may be another one than the decoder takes them for: the checksums tell.
#[test]
fn unknown_kinds() {
    let mut rng = Rng(11);
    for (channels, version) in [(2, 3995u16), (4, 3990), (4, 3999)] {
        let plan = Plan { version: 3990, level: 2000, depth: 16, channels, wide: false };
        let mut s = sound(&mut rng, 45_000, channels, 16);
        s.iter_mut().for_each(|v| *v |= 1);
        let mut made = file(plan, 44_100, &s, 5000, &[], &[]);
        made[4..6].copy_from_slice(&version.to_le_bytes());
        let mut expected = justified(&s, 16);
        same(&Temp::new("later.ape", &made).open().unwrap().rest(), &expected, &format!("{version}, {channels} channels"));
        let place = |i: usize| u32::from_le_bytes(made[76 + 4 * i..80 + 4 * i].try_into().unwrap()) as usize;
        let places = [0, 1, 2].map(place);
        // With some damage it still is of a known kind.
        made[places[0] + 1000] ^= 4;
        expected[..5000 * channels].fill(0);
        same(&Temp::new("later.ape", &made).open().unwrap().rest(), &expected, &format!("{version}, {channels} channels, damaged"));
        made[places[1] + 1000] ^= 4;
        made[places[2] + 1000] ^= 4;
        let path = Temp::new("unknown.ape", &made);
        let e = format!("{:#}", path.open().err().unwrap());
        assert!(e.contains(&format!("3.99 with {channels} channels")), "{e}");
        // What it says of itself can be read all the same.
        assert_eq!(crate::decode::probe_file(path.path()).unwrap()[0].channels as usize, channels);
    }
    // Signed bytes and floating point.
    let plan = Plan { version: 3990, level: 2000, depth: 16, channels: 2, wide: false };
    let made = file(plan, 44_100, &sound(&mut rng, 4000, 2, 16), 5000, &[], &[]);
    for flags in [0x800u16, 0x1000] {
        let mut made = made.clone();
        made[54..56].copy_from_slice(&flags.to_le_bytes());
        let e = format!("{:#}", Temp::new("float.ape", &made).open().err().unwrap());
        assert!(e.contains("floating point"), "{e}");
    }
}

/// Files whose last predictor counts in 64 bits, and clicks in silence before 3.90, which take more room than samples do.
#[test]
fn unusual_files_come_back() {
    let mut rng = Rng(12);
    for channels in [1, 2] {
        let plan = Plan { version: 3990, level: 2000, depth: 24, channels, wide: true };
        let s = sound(&mut rng, 100_000, channels, 24);
        let path = Temp::new("wide.ape", &file(plan, 96_000, &s, 9000, &[], &[]));
        let (mut r, expected) = (path.open().unwrap(), justified(&s, 24));
        same(&r.rest(), &expected, "wide");
        for to in [50_000, 8999, 99_999] {
            r.seek(to);
            same(&r.rest(), &expected[to * channels..], &format!("wide from {to}"));
        }
        assert!(damage(path.path()).is_empty());
    }
    let plan = Plan { version: 3870, level: 1000, depth: 16, channels: 1, wide: false };
    let frame = frame_length(3870, 1000);
    let s: Vec<i32> = (0..3 * frame).map(|i| if i % 200 == 199 { 8000 } else { 0 }).collect();
    let made = file(plan, 44_100, &s, frame, &[], &[]);
    assert!(made.len() / 3 > frame * 128, "{} bytes", made.len());
    same(&Temp::new("clicks.ape", &made).open().unwrap().rest(), &justified(&s, 16), "clicks");
}

#[test]
fn damage_is_silence() {
    let plan = Plan { version: 3990, level: 2000, depth: 16, channels: 2, wide: false };
    let mut s = sound(&mut Rng(6), 45_000, 2, 16);
    s.iter_mut().for_each(|v| *v |= 1);
    let made = file(plan, 44_100, &s, 10_000, &[], &[5; 80]);
    let expected = justified(&s, 16);
    let place = |i: usize| u32::from_le_bytes(made[76 + 4 * i..80 + 4 * i].try_into().unwrap()) as usize;
    let mut bad = made.clone();
    bad[place(1) + 1000] ^= 4;
    let path = Temp::new("damaged.ape", &bad);
    let mut r = path.open().unwrap();
    let got = r.rest();
    assert!(got[20_000..40_000].iter().all(|v| *v == 0));
    same(&got[..20_000], &expected[..20_000], "before");
    same(&got[40_000..], &expected[40_000..], "after");
    assert_eq!(damage(path.path()), [10_000]);
    for to in [15_000, 20_000, 30_001] {
        r.seek(to);
        same(&r.rest(), &got[2 * to..], &format!("from {to}"));
    }
    // A place that is far behind the file's end costs that frame alone.
    let mut bad = made.clone();
    bad[76 + 4 * 2 + 3] = 0xf0;
    let path = Temp::new("list.ape", &bad);
    let got = path.open().unwrap().rest();
    assert!(got.len() == expected.len() && got[..40_000] == expected[..40_000] && got[60_000..] == expected[60_000..]);
    assert_eq!(damage(path.path()), [20_000]);
    // The lengths of the sound and of what is behind it, one of them wrong.
    for (at, wrong) in [(24, 100u32), (24, u32::MAX), (28, 9), (32, u32::MAX), (32, 5000)] {
        let mut bad = made.clone();
        bad[at..at + 4].copy_from_slice(&wrong.to_le_bytes());
        same(&Temp::new("lengths.ape", &bad).open().unwrap().rest(), &expected, &format!("{wrong} at {at}"));
    }
    // A file that ends early.
    let path = Temp::new("short.ape", &made[..place(3) + 150]);
    let got = path.open().unwrap().rest();
    same(&got[..60_000], &expected[..60_000], "what is there");
    assert_eq!((got.len(), damage(path.path())), (80_000, vec![30_000, 40_000]));
    // Headers with anything in them.
    let mut rng = Rng(7);
    for i in 0..3000 {
        let mut b = made[..4000].to_vec();
        for _ in 0..1 + i % 3 {
            b[4 + rng.below(120)] = rng.next() as u8;
        }
        if i % 2 == 0 {
            // A version with the old header.
            b[4..6].copy_from_slice(&(3800 + 10 * rng.below(18) as u16).to_le_bytes());
        }
        let path = Temp::new("fuzz.ape", &b);
        let _ = crate::decode::probe_file(path.path());
        if let Ok(mut r) = path.open() {
            for _ in 0..4 {
                r.read();
            }
            r.seek(rng.below(1000) * 44_100);
            r.read();
        }
    }
}

#[test]
fn many_as_one_by_one() {
    let mut rng = Rng(8);
    for level in [1000, 2000, 3000, 4000, 5000] {
        for (channels, depth, wide) in [(2, 16, false), (1, 16, false), (2, 24, false), (1, 24, false), (2, 8, false), (5, 24, false), (2, 24, true)] {
            for version in [3950, 3980, 3990] {
                if channels > 2 && version < 3990 {
                    continue;
                }
                let plan = Plan { version, level, depth, channels, wide };
                let mut d = ours(&plan);
                for round in 0..6 {
                    // The last are of the wrong length, silent, alike or damaged.
                    let frames = 1 + rng.below(3000);
                    let count = 1 + rng.below(17);
                    let mut packets = vec![];
                    let mut expected = vec![];
                    for i in 0..count {
                        let mut s = sound(&mut rng, frames, channels, depth);
                        match rng.below(if round < 3 { 1000 } else { 12 }) {
                            0 => s.fill(0),
                            1 => s.chunks_mut(channels).for_each(|v| v.fill(v[0])),
                            2 if i + 1 == count => s.truncate((1 + rng.below(frames)) * channels),
                            _ => {}
                        }
                        let mut p = packet(plan, rng.below(4) as u32, &s);
                        let damaged = round == 5 && rng.below(4) == 0 && s.iter().any(|v| *v != 0);
                        if damaged {
                            p.truncate(8 + 4 * rng.below(6));
                        }
                        packets.push(p);
                        expected.push(if damaged { None } else { Some(justified(&s, depth)) });
                    }
                    let (mut out, mut done) = (vec![5], vec![]);
                    let packets: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
                    d.decode_many(&packets, &mut out, &mut done);
                    let what = format!("{plan:?}, {count} of {frames}, round {round}");
                    assert!(done.iter().map(|n| n.as_ref().ok().map(|n| n * channels)).eq(expected.iter().map(|e| e.as_ref().map(|e| e.len()))), "{what}");
                    assert_eq!(out[0], 5);
                    same(&out[1..], &expected.into_iter().flatten().flatten().collect::<Vec<_>>(), &what);
                }
            }
        }
    }
}

/// The lanes give the right samples by themselves: `decode_many` does again one by one what they got wrong.
#[cfg(target_arch = "x86_64")]
#[test]
fn eight_really_go_together() {
    if !x86::avx2() {
        return;
    }
    let mut rng = Rng(12);
    let (mut all, mut together) = (0, 0);
    for level in [1000, 2000, 3000, 4000, 5000] {
        for channels in [1, 2, 5] {
            for depth in [8, 16, 24] {
                let plan = Plan { version: 3990, level, depth, channels, wide: false };
                let mut d = ours(&plan);
                for frames in [128, 127, 129, 1001, 3000] {
                    let sounds: Vec<_> = (0..3 + rng.below(6)).map(|_| sound(&mut rng, frames, channels, depth)).collect();
                    let packets: Vec<_> = sounds.iter().map(|s| packet(plan, rng.below(4) as u32, s)).collect();
                    let packets: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
                    let mut out = vec![];
                    all += 1;
                    // What hardly ever comes up in music they leave to the others.
                    let Some(done) = d.row(&packets, &mut out) else {
                        println!("{plan:?}, {frames}: one by one");
                        continue;
                    };
                    together += 1;
                    // A silent one, or one whose channels are alike, goes by itself.
                    assert!(done.0 <= packets.len() && (done.0 == 0 || done.1 == frames), "{plan:?}: {done:?}");
                    same(&out, &sounds[..done.0].iter().flat_map(|s| justified(s, depth)).collect::<Vec<_>>(), &format!("{plan:?}, {frames}"));
                }
            }
        }
    }
    assert!(20 * together > 19 * all, "{together} of {all}");
}

/// What `f` gives with the portable code.
#[cfg(target_arch = "x86_64")]
fn plainly<T>(f: impl FnOnce() -> T) -> T {
    x86::PLAIN.set(true);
    let v = f();
    x86::PLAIN.set(false);
    v
}

#[cfg(target_arch = "x86_64")]
#[test]
fn vectors_do_as_the_portable_code() {
    let mut rng = Rng(9);
    let more = [1000, 2000, 3000, 4000, 5000].into_iter().flat_map(|level| {
        [(3, 16, false), (6, 24, false), (2, 24, true), (1, 24, true)].map(|(channels, depth, wide)| Plan { version: 3990, level, depth, channels, wide })
    });
    let (mut good, mut errors) = (0, 0);
    for plan in plans().chain(more) {
        let (mut plain, mut fast) = (plainly(|| ours(&plan)), ours(&plan));
        assert_eq!(plainly(|| plain.at_once()), 1);
        for round in 0..6 {
            let frames = [1, 17, 512, 513, 2000, 3000][round] + rng.below(20);
            let packets: Vec<Vec<u8>> = (0..9).map(|i| {
                let mut s = sound(&mut rng, frames, plan.channels, plan.depth);
                if plan.version < 3910 && plan.depth == 24 {
                    s.iter_mut().for_each(|v| *v >>= 6);
                }
                let mut p = packet(plan, rng.below(4) as u32, &s);
                // Half of them have something wrong in them.
                match if i % 2 == 0 { 9 } else { rng.below(5) } {
                    0 => p.truncate(rng.below(p.len())),
                    1 => { let at = rng.below(p.len()); p[at] ^= 1 << rng.below(8) }
                    2 => { let at = rng.below(p.len()); p[at..].iter_mut().for_each(|v| *v = rng.next() as u8) }
                    3 => { let at = rng.below(p.len()); p[at..].fill([0, 255][rng.below(2)]) }
                    4 => for _ in 0..8 { let at = rng.below(p.len()); p[at] = rng.next() as u8 },
                    _ => {}
                }
                p
            }).collect();
            let what = format!("{plan:?}, round {round}");
            let (mut many, mut together) = (vec![], vec![]);
            fast.decode_many(&packets.iter().map(|p| &p[..]).collect::<Vec<_>>(), &mut many, &mut together);
            let mut many = &many[..];
            assert_eq!(together.len(), packets.len());
            for (i, p) in packets.iter().enumerate() {
                let (mut a, mut b) = (vec![], vec![]);
                let expected = plainly(|| plain.decode(p, &mut a));
                let one = fast.decode(p, &mut b);
                assert_eq!(expected.as_ref().ok(), one.as_ref().ok(), "{what}, packet {i}");
                assert_eq!(expected.as_ref().ok(), together[i].as_ref().ok(), "{what}, packet {i} with others");
                same(&b, &a, &format!("{what}, packet {i}"));
                let (its, rest) = many.split_at(a.len());
                same(its, &a, &format!("{what}, packet {i} with others"));
                many = rest;
                *if expected.is_ok() { &mut good } else { &mut errors } += 1;
            }
        }
    }
    assert!(good > 5000 && errors > 1000, "{good} good, {errors} damaged");
}

/// Each filter by itself, in stretches of any length: with values of all sizes, none, and weights that run over.
#[cfg(target_arch = "x86_64")]
#[test]
fn filters_do_as_the_portable_ones() {
    let mut rng = Rng(9);
    for (taps, shift) in filter::FILTERS.iter().flat_map(|f| f.iter().copied()) {
        for old in [false, true] {
            for round in 0..12 {
                let (mut fast, mut plain) = (Filter::new(taps, shift), Filter::new(taps, shift));
                if round >= 8 {
                    // As if music had moved them there.
                    let from = flat_weights(&mut rng, taps);
                    for f in [&mut fast, &mut plain] {
                        filter::flat(&mut f.weights).copy_from_slice(&from);
                    }
                }
                for stretch in 0..12 {
                    let len = match stretch % 4 { 0 => BLOCK, 1 => 128, 2 => 1 + rng.below(BLOCK), _ => 1 + rng.below(40) };
                    let size = 1 << rng.below([4, 12, 17, 24][round % 4]);
                    let mut data: Vec<i32> = (0..len).map(|_| if rng.below(4) < stretch % 3 { 0 } else { rng.below(2 * size + 1) as i32 - size as i32 }).collect();
                    let mut same = data.clone();
                    fast.run(old, &mut data);
                    plainly(|| plain.run(old, &mut same));
                    assert!(data == same, "{taps} taps, old {old}, round {round}, stretch {stretch} of {len}");
                    assert_eq!((fast.mean, filter::flat(&mut fast.weights).last()), (plain.mean, filter::flat(&mut plain.weights).last()));
                }
            }
        }
    }
}

/// Weights of which some are close to the ends of what 16 bits hold.
#[cfg(target_arch = "x86_64")]
fn flat_weights(rng: &mut Rng, taps: usize) -> Vec<i16> {
    (0..taps).map(|_| match rng.below(20) { 0 => i16::MAX - rng.below(9) as i16, 1 => i16::MIN + rng.below(9) as i16, _ => rng.below(200) as i16 - 100 }).collect()
}

/// The filters of eight frames at once by themselves, as a wrong one would only cost time: the frames are then decoded one by one.
#[cfg(target_arch = "x86_64")]
#[test]
fn lanes_filter_as_the_portable_code() {
    if !x86::avx2() {
        return;
    }
    let mut rng = Rng(11);
    for (taps, shift) in filter::FILTERS.iter().flat_map(|f| f.iter().copied()) {
        let mut fast = lanes::filter::Filter::new(taps);
        let mut tried = 0;
        for round in 0..8 {
            let mut plain: Vec<Filter> = (0..8).map(|_| Filter::new(taps, shift)).collect();
            // Long filters run away on some of this, until weights leave their 16 bits, or sums their 32 only by being
            // rounded. Lanes don't do that right.
            let mut away = [false; 8];
            fast.reset();
            for stretch in 0..12 + taps / 64 {
                // Only the last one may be shorter.
                let last = stretch == 11 + taps / 64;
                let len = if last { 1 + rng.below(lanes::STEP) } else { lanes::STEP };
                let mut data = vec![lanes::Eight::default(); len];
                for lane in 0..8 {
                    let (size, up) = (1 << rng.below([4, 12, 16, 20][round % 4]), 1 + rng.below(12));
                    for (i, v) in data.iter_mut().enumerate() {
                        let x = rng.below(size + 1) as i32;
                        // Of either sign, or many of one after another, or nothing.
                        v.0[lane] = match (lane + stretch) % 4 { 0 => 0, 1 if i / up % 2 == 0 => size as i32, 1 => -(size as i32), _ if rng.below(2) == 0 => x, _ => -x };
                    }
                }
                let mut same: Vec<Vec<i32>> = (0..8).map(|lane| data.iter().map(|v| v.0[lane]).collect()).collect();
                let given = same.clone();
                // SAFETY: `avx2` asked for all it needs.
                unsafe { fast.run(&mut data) };
                for (lane, (plain, same)) in plain.iter_mut().zip(&mut same).enumerate() {
                    away[lane] |= filter::flat(&mut plain.weights).iter().any(|w| w.unsigned_abs() > 31000);
                    plainly(|| plain.run(false, same));
                    away[lane] |= same.iter().zip(&given[lane]).any(|(to, v)| to.wrapping_sub(*v) == 1 << (31 - shift));
                    assert!(away[lane] || data.iter().map(|v| v.0[lane]).eq(same.iter().copied()), "{taps} taps, round {round}, stretch {stretch} of {len}, lane {lane}");
                    tried += !away[lane] as usize;
                }
            }
        }
        assert!(tried > 200, "{taps} taps: {tried}");
    }
}

/// The last predictors of eight frames in 16 bits do as those in 32, and leave alone what is too large.
#[cfg(target_arch = "x86_64")]
#[test]
fn narrow_predictors_as_the_wide_ones() {
    if !x86::avx2() {
        return;
    }
    use lanes::{Eight, STEP, last::{samples, Last}};
    let mut rng = Rng(12);
    let mut tried = [0; 2];
    for round in 0..200 {
        let (mut narrow, mut wide) = ([Last::new(), Last::new()], [Last::new(), Last::new()]);
        for block in 0..30 {
            let n = if block == 29 { 1 + rng.below(STEP) } else { STEP };
            let mut values = [[Eight::default(); STEP]; 2];
            for lane in 0..8 {
                let size = 1 << rng.below(if round % 2 == 0 { 9 } else { 15 });
                values.iter_mut().flatten().for_each(|v| v.0[lane] = rng.below(2 * size + 1) as i32 - size as i32);
            }
            let (mut a, mut b) = ([[Eight::default(); STEP]; 2], [[Eight::default(); STEP]; 2]);
            let mut wait = 0;
            // SAFETY: `avx2` asked for all it needs.
            unsafe {
                samples(&mut narrow, &values, n, &mut a, &mut wait);
                samples(&mut wide, &values, n, &mut b, &mut u32::MAX.clone());
            }
            tried[(wait > 0) as usize] += 1;
            for (a, b) in a.iter().zip(&b) {
                assert!(a[..n].iter().zip(&b[..n]).all(|(a, b)| a.0 == b.0), "round {round}, block {block}");
            }
        }
    }
    assert!(tried[0] > 1000 && tried[1] > 100, "{tried:?}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn samples_written_as_the_portable_code_does() {
    let mut rng = Rng(10);
    for depth in [8, 16, 24] {
        for len in 0..70 {
            let s: Vec<i32> = (0..len).map(|_| (rng.next() as i32) >> (32 - depth) << (32 - depth)).collect();
            let (mut a, mut b) = (vec![1], vec![1]);
            raw_plain(&s, depth, &mut a);
            if x86::avx2() {
                // SAFETY: the processor has AVX2.
                unsafe { x86::raw(&s, depth, &mut b) };
                assert_eq!(a, b, "{len} of {depth} bits");
            }
        }
    }
}
