//! All ways to decode against each other and against FFmpeg's program, which is only used here, as a check.

use super::*;
use crate::alac::tests::ffmpeg;
use crate::demux::played::damage;
use crate::testing::Temp;
use crate::mlp::made::Rng;

/// What all ways make of each frame: they must agree.
fn by_all(head: &[u8], frames: &[Vec<u8>], what: &str) -> Vec<Result<Vec<i32>>> {
    let h = Header::parse(head).unwrap();
    let mut plain = Decoder::with(h, Path::Plain);
    let all: Vec<Result<Vec<i32>>> = frames
        .iter()
        .map(|p| {
            let mut out = vec![7];
            let n = plain.decode(p, &mut out);
            assert_eq!((out[0], out.len()), (7, 1 + n.as_ref().unwrap_or(&0) * h.channels), "{what}");
            n.map(|_| out.split_off(1))
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    if x86::usable() {
        let mut fast = Decoder::with(h, Path::Avx2);
        for (n, (p, a)) in frames.iter().zip(&all).enumerate() {
            let mut out = vec![7];
            let got = fast.decode(p, &mut out);
            assert_eq!(got.is_ok(), a.is_ok(), "{what}, frame {n}: {got:?}");
            assert!(out[1..] == *a.as_ref().map_or(&[][..], |a| &a[..]), "{what}, frame {n}");
            // `decode` takes frames of odd lengths another way, which mustn't hide anything.
            let (mut one, mut other) = (vec![], vec![]);
            let rows = a.as_ref().ok().map(|a| a.len() / h.channels);
            let ends = rows.map_or(h.ends(), |n| Ends { last: n, all: n });
            assert_eq!(plain.lot(&[p], ends, &mut one).ok(), fast.lot(&[p], ends, &mut other).ok(), "{what}, frame {n}");
            assert!(one == other && rows.is_none_or(|_| one == *a.as_ref().unwrap()), "{what}, frame {n}, directly");
        }
        let refs: Vec<&[u8]> = frames.iter().map(|p| &p[..]).collect();
        let (mut out, mut done) = (vec![], vec![]);
        fast.decode_many(&refs, &mut out, &mut done);
        let rows = |r: &Result<usize>| r.as_ref().ok().copied();
        assert!(done.iter().map(rows).eq(all.iter().map(|a| a.as_ref().ok().map(|a| a.len() / h.channels))), "{what}");
        assert!(out.iter().eq(all.iter().flatten().flatten()), "{what}, together");
        // All of the same length really go together.
        for (refs, all) in refs.chunks(x86::PACKETS).zip(all.chunks(x86::PACKETS)) {
            if all.len() == x86::PACKETS && all.iter().all(|a| a.as_ref().is_ok_and(|a| a.len() == h.frame() * h.channels)) {
                out.clear();
                assert_eq!(fast.lot(refs, h.ends(), &mut out).ok(), Some(h.frame()), "{what}, together");
                assert!(out.iter().eq(all.iter().flatten().flatten()), "{what}, together");
            }
        }
    }
    all
}

#[test]
fn streams_come_back() {
    for (bits, rate) in [(8, 11_025), (16, 44_100), (24, 48_000), (20, 44_100), (12, 8000)] {
        for channels in 1..=8 {
            let up = 32 - bits;
            let x: Vec<i32> = crate::bench::music(rate as usize * 11 / 2, channels, bits, rate).iter().map(|v| v >> up << (32 - bits.next_multiple_of(8))).collect();
            let (head, frames) = made::stream(bits, channels, rate, &x);
            let what = format!("{bits} bits, {channels} channels");
            let all = by_all(&head, &frames, &what);
            assert_eq!(all.len(), 6);
            assert!(all.iter().flatten().flatten().eq(&x), "{what}");
        }
    }
}

/// What FFmpeg's encoder makes of music: it has a second of it in each frame, as all TTA.
#[test]
fn ffmpegs_streams_come_back() {
    // Mono, stereo and what the layouts have for more channels.
    let masks = [0x4, 0x3, 0xb, 0x33, 0x37, 0x3f, 0x13f, 0x63f];
    let sounds: Vec<_> = [8, 16, 24]
        .into_iter()
        .flat_map(|bits| masks.into_iter().zip(1..).map(move |(mask, n)| ffmpeg::Sound { bits, rate: 8000, mask, samples: crate::bench::music(30_000, n, bits, 8000) }))
        .collect();
    let Some(made) = ffmpeg::encoded("tta", "tta", &sounds) else { return };
    for (s, (theirs, frames)) in sounds.iter().zip(&made) {
        let channels = s.mask.count_ones() as usize;
        let (head, ours) = made::stream(s.bits, channels, 8000, &s.samples);
        let what = format!("{} bits, {channels} channels", s.bits);
        let all = by_all(&head, frames, &what);
        assert!(all.iter().flatten().flatten().eq(&s.samples), "{what}");
        assert_eq!(Decoder::new(&head).unwrap().fmt.chmap, crate::speakers::positions(s.mask.into()).collect::<Vec<_>>(), "{what}");
        assert!(ours == *frames && head == *theirs, "{what}: made otherwise");
    }
}

#[test]
fn made_streams_by_all_ways_and_ffmpeg() {
    let mut rng = Rng(0x77a1_0001);
    let (mut files, mut sounds) = (vec![], vec![]);
    for round in 0..600 {
        let bits = [16, 24, 8, 16, 24][round % 5];
        let channels = [2, 1, 2, 3, 4, 2, 5, 6, 2, 7, 8][round % 11];
        let rate = if round % 7 == 0 { rng.from(1, 40) } else { rng.from(100, 1500) } as u32;
        let frame = rate as usize * 256 / 245;
        let rows = frame * rng.from(0, 6) as usize + rng.from(1, frame as i64) as usize;
        let x = crate::alac::tests::any_sound(&mut rng, rows, channels, bits);
        let (head, frames) = made::stream(bits, channels, rate, &x);
        let what = format!("round {round}, {bits} bits, {channels} channels, {rate} Hz, {rows} rows");
        assert!(by_all(&head, &frames, &what).iter().flatten().flatten().eq(&x), "{what}");
        files.push(made::file(&head, &frames));
        sounds.push((what, Decoder::new(&head).unwrap().fmt, x));
    }
    let Some(theirs) = ffmpeg::files("tta", &["-err_detect", "crccheck+explode"], &files) else { return };
    for (theirs, (what, fmt, x)) in theirs.iter().zip(&sounds) {
        assert_eq!(theirs.rate, fmt.rate, "{what}");
        // (FFmpeg leaves 1 and 5 channels to the container, and takes 8 for a layout with wide speakers.)
        assert!([1, 5, 8].contains(&fmt.channels) || fmt.chmap == theirs.chmap, "{what}: {:?}", theirs.chmap);
        assert!(theirs.samples == *x, "{what}");
    }
}

/// Numbers that no samples give, up to the largest that are taken, and changes between them and small ones.
#[test]
fn any_numbers_by_all_ways() {
    let mut rng = Rng(0x77a1_0004);
    for round in 0..300 {
        let (bits, channels, rate) = ([16, 24, 8][round % 3], [2, 1, 3, 2, 6][round % 5], rng.from(20, 700) as u32);
        let (mut head, _) = made::stream(bits, channels, rate, &vec![0; channels]);
        let frame = Header::parse(&head).unwrap().frame();
        head[14..18].copy_from_slice(&(frame as u32 * 5).to_le_bytes());
        let mut range = (0, 1 << 27);
        let frames: Vec<_> = (0..5)
            .map(|_| {
                let x: Vec<u32> = (0..frame * channels)
                    .map(|_| {
                        if rng.from(0, 80) == 0 {
                            // Also such whose parameters are the highest, with codes that are short all the same.
                            let high = 1 << rng.from(16, 27);
                            range = [(0, high), (high / 2, high), (1 << 26, (1 << 26) + high / 8)][rng.from(0, 2) as usize];
                        }
                        rng.from(range.0, range.1 - 1) as u32
                    })
                    .collect();
                made::numbers(channels, &x)
            })
            .collect();
        assert!(by_all(&head, &frames, &format!("round {round}, {channels} channels")).iter().all(Result::is_ok), "round {round}");
    }
}

/// Containers may not know how long a stream is.
#[test]
fn lengths_may_be_wrong() {
    let mut rng = Rng(0x77a1_0002);
    for total in [0, 1, 1000, 1500, 123_456] {
        for rows in [1, 7, 130, 999, 1044, 1045, 1500] {
            let x: Vec<i32> = (0..rows * 2).map(|_| (rng.from(-3000, 3000) as i32) << 16).collect();
            let (mut head, frames) = made::stream(16, 2, 1000, &x);
            head[14..18].copy_from_slice(&u32::to_le_bytes(total));
            let all = by_all(&head, &frames, "wrong length");
            assert!(all.iter().flatten().flatten().eq(&x), "{rows} rows, {total} in the head");
        }
    }
}

/// Whatever is in a frame, it gives an error or some samples, the same by all ways, and the next good one decodes.
#[test]
fn damaged_packets() {
    let mut rng = Rng(0x77a1_0003);
    let mut fine = 0;
    for round in 0..1500 {
        let bits = [16, 24, 8][round % 3];
        let channels = [2, 1, 3, 2, 6][round % 5];
        let rate = rng.from(20, 900) as u32;
        let frame = rate as usize * 256 / 245;
        let x = crate::alac::tests::any_sound(&mut rng, frame * 5, channels, bits);
        let (head, good) = made::stream(bits, channels, rate, &x);
        let mut bad = good.clone();
        let hidden = round % 4 != 0;
        for p in &mut bad {
            let len = p.len() as i64 - 4;
            match rng.from(0, 5) {
                0 => {}
                1 => p.truncate(rng.from(0, len + 3) as usize),
                2 => p.splice(rng.from(0, len) as usize..len as usize, (0..rng.from(0, 40)).map(|_| 0xff)).for_each(drop),
                3 => (0..len as usize).for_each(|i| p[i] = rng.from(0, 255) as u8),
                4 => (0..rng.from(1, 8)).for_each(|_| p[rng.from(0, len - 1).max(0) as usize] ^= 1 << rng.from(0, 7)),
                _ => (rng.from(0, len) as usize..len as usize).for_each(|i| p[i] = 0xff),
            }
            // With checksums that hide it.
            if hidden && p.len() >= 4 {
                let len = p.len() - 4;
                let sum = crc32fast::hash(&p[..len]);
                p[len..].copy_from_slice(&sum.to_le_bytes());
            }
        }
        let all = by_all(&head, &bad, &format!("round {round}"));
        for ((a, p), x) in all.iter().zip(&bad).zip(x.chunks(frame * channels)) {
            assert!(hidden || a.is_err() || a.as_ref().is_ok_and(|a| a == x), "round {round}");
            fine += a.is_ok() as usize;
            assert!(p.len() >= 5 || a.is_err());
        }
        assert!(by_all(&head, &good, &format!("round {round}, {bits} bits, {channels} channels, good")).iter().flatten().flatten().eq(&x));
    }
    println!("{fine} frames of 7500 gave samples");
}

/// Kinds that aren't played, and heads that make no sense.
#[test]
fn heads() {
    let (head, _) = made::stream(16, 2, 44_100, &[0; 2]);
    let with = |at: usize, v: &[u8]| {
        let mut head = head.clone();
        head[at..at + v.len()].copy_from_slice(v);
        Decoder::new(&head)
    };
    assert_eq!(with(0, b"TTA1").unwrap().fmt, PcmFormat { rate: 44_100, channels: 2, bits: 16, chmap: vec![0, 1], spdif: None });
    assert_eq!(with(8, &[8, 0]).map(|d| (d.fmt.bits, d.header.bits)).unwrap(), (16, 8));
    assert_eq!(with(8, &[24, 0]).map(|d| (d.fmt.bits, d.header.bits)).unwrap(), (24, 24));
    for (at, v) in [(0, &b"TTA2"[..]), (4, &[2, 0]), (4, &[3, 0]), (4, &[0, 0]), (6, &[0, 0]), (6, &[9, 0]), (8, &[0, 0]), (8, &[32, 0]), (10, &[0; 4]), (10, &[0xff; 4])] {
        assert!(with(at, v).is_err(), "{at} {v:?}");
    }
    assert!(Decoder::new(&head[..21]).is_err());
}

#[test]
fn files() {
    for (bits, channels, rate, rows) in [(16, 2, 1000, 9000), (24, 2, 1000, 1044 * 6), (8, 1, 1200, 77), (16, 6, 500, 2000), (24, 1, 300, 5000)] {
        let what = format!("{bits} bits, {channels} channels, {rows} rows");
        let x = crate::bench::music(rows, channels, bits, rate);
        let (head, frames) = made::stream(bits, channels, rate, &x);
        let file = made::file(&head, &frames);
        // Tags before and after it.
        let id3 = |n: u8, foot: usize| [&b"ID3\x04\0"[..], &[if foot != 0 { 0x10 } else { 0 }, 0, 0, n >> 7, n & 127], &vec![0x54; n as usize + foot]].concat();
        let tagged = [&id3(200, 10)[..], &id3(3, 0), &file, b"APETAGEX", &[1; 200], b"TAG", &[0; 125]].concat();
        for data in [&file, &tagged] {
            let temp = Temp::new("files.tta", data);
            let track = crate::decode::probe_file(temp.path()).unwrap().remove(0);
            assert_eq!((track.rate, track.channels as usize), (rate, channels), "{what}");
            assert!((track.duration - rows as f64 / rate as f64).abs() < 1e-6, "{what}: {}", track.duration);
            let mut r = temp.open().unwrap();
            assert_eq!((r.frames, r.fmt.rate, r.fmt.channels as usize, r.fmt.bits as u32), (Some(rows as u64), rate, channels, bits.max(16)), "{what}");
            assert!(r.rest() == x && damage(temp.path()).is_empty(), "{what}");
            let mut rng = Rng(rows as u64);
            for i in 0..40 {
                let to = [0, rows as i64 - 1, rows as i64, rows as i64 + 9, 1044, rng.from(0, rows as i64)][(i as usize).min(5)] as usize;
                r.seek(to);
                // Not always to the end before the next one.
                if i % 3 == 0 {
                    match r.read() {
                        Some(b) => assert!(r.at == to as u64 && x[to * channels..].starts_with(&b), "{what} from {to}"),
                        None => assert!(to >= rows),
                    }
                    continue;
                }
                assert!(r.rest() == x[(to * channels).min(x.len())..], "{what} from {to}");
            }
        }
    }
}

/// The codes for a click after soft noise are longer than hundreds of samples.
#[test]
fn clicks_in_silence() {
    let mut rng = Rng(3);
    let x: Vec<i32> = (0..2 * 3500).map(|i| if i % 600 > 597 { 1 << 29 } else { rng.from(-1, 1) as i32 * 256 }).collect();
    let (head, frames) = made::stream(24, 2, 1000, &x);
    assert!(frames[0].len() > 1044 * 2 * 64, "{} bytes", frames[0].len());
    let mut data = made::file(&head, &frames);
    for table in [0, 1] {
        // The table's own checksum may be wrong, too.
        data[22 + 4 * frames.len()] ^= table;
        let temp = Temp::new("clicks.tta", &data);
        assert!(temp.open().unwrap().rest() == x && damage(temp.path()).is_empty());
    }
}

#[test]
fn damaged_files() {
    let (rate, frame, rows) = (1000u32, 1044, 1044 * 7 + 300);
    let x = crate::bench::music(rows, 2, 16, rate);
    let (head, frames) = made::stream(16, 2, rate, &x);
    let file = made::file(&head, &frames);
    let begin = |n: usize| head.len() + 4 * frames.len() + 4 + frames[..n].iter().map(Vec::len).sum::<usize>();
    // What is heard, and where damage is noted.
    let open = |data: &[u8]| {
        let temp = Temp::new("damaged.tta", data);
        temp.open().map(|mut r| (r.rest(), damage(temp.path())))
    };
    let silent = |lost: &[usize]| {
        let mut want = x.clone();
        lost.iter().for_each(|n| want[n * frame * 2..((n + 1) * frame).min(rows) * 2].fill(0));
        want
    };
    let places = |lost: &[usize]| lost.iter().map(|n| (n * frame) as u64).collect::<Vec<_>>();
    // Frames that are damaged are silence, wherever they are.
    for bad in [&[2][..], &[0, 1, 2, 3], &[5, 7], &[0]] {
        let mut data = file.clone();
        bad.iter().for_each(|n| data[begin(*n) + 50] ^= 4);
        assert!(open(&data).unwrap() == (silent(bad), places(bad)), "{bad:?}");
    }
    // A file that was cut off ends early, with silence for a frame of which there is a part.
    for (len, whole) in [(begin(7), 7), (begin(6) + 9, 6), (begin(2) - 1, 1)] {
        let (got, damage) = open(&file[..len]).unwrap();
        let part = (len != begin(whole)) as usize;
        assert!(got == silent(&[whole])[..(whole + part) * frame * 2], "{len}");
        assert_eq!(damage, places(&[whole, whole + 1][..1 + part]), "{len}");
    }
    assert!(open(&file[..begin(1) - 1]).is_err() && open(&file[..begin(0)]).is_err());
    // With a damaged table the frames are found one after the other, or what is known of those behind them helps.
    let table = |bad: &[(usize, u8)]| {
        let mut data = file.clone();
        bad.iter().for_each(|(at, v)| data[*at] ^= v);
        data
    };
    let entry = |n: usize| 22 + 4 * n;
    for bad in [&[(entry(0), 0x41)][..], &[(entry(2), 0x41)], &[(entry(8), 0x41)], &[(entry(2) + 3, 0x80)], &[(entry(1), 1), (entry(5), 9), (entry(7), 7)]] {
        let data = table(bad);
        assert!(open(&data).unwrap() == (x.clone(), vec![]), "{bad:?}");
        let (got, damage) = open(&data[..begin(5) + 70]).unwrap();
        assert!(got.starts_with(&x[..5 * frame * 2]) && got[5 * frame * 2..].iter().all(|v| *v == 0) && damage[0] == 5 * frame as u64, "{bad:?}, cut off");
        // Others that are damaged themselves.
        for lost in [&[0][..], &[3], &[7], &[0, 3, 7]] {
            let mut data = data.clone();
            lost.iter().for_each(|n| data[begin(*n) + 50] ^= 4);
            assert!(open(&data).unwrap() == (silent(lost), places(lost)), "{bad:?}, {lost:?}");
        }
    }
    // Where an entry and its frame are damaged, the next one is as far before the end as the table says. If it lies about those too, the
    // rest is missing.
    let mut data = table(&[(entry(3), 0x41)]);
    data[begin(3) + 50] ^= 4;
    assert!(open(&data).unwrap() == (silent(&[3]), places(&[3])));
    data[entry(6)] ^= 1;
    assert!(open(&data).unwrap() == (x[..3 * frame * 2].to_vec(), places(&[3])));
    // Without its table or with a damaged head there is no way in.
    assert!(open(&file[..40]).is_err());
    for at in [7, 15, 19] {
        let mut data = file.clone();
        data[at] ^= 1;
        assert!(open(&data).is_err(), "{at}");
    }
    // As many samples as there can be need a table that isn't there.
    let mut long = head.clone();
    long[14..18].fill(0xff);
    let sum = crc32fast::hash(&long[..18]);
    long[18..].copy_from_slice(&sum.to_le_bytes());
    assert!(open(&[&long[..], &file[22..]].concat()).is_err());
    for data in [&b""[..], b"TTA1", b"fLaC................................", b"ID3\x04\0\0\x7f\x7f\x7f\x7f............................"] {
        assert!(open(data).is_err());
    }
}
