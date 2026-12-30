use super::made::{self, Kind, Packet, Rng, Shape};
use super::*;
use crate::alac::tests::ffmpeg;

/// Decodes `packets`, whose damage it counts, and tells for each stretch of sound in which packet its first frame begins.
struct Heard {
    out: Vec<i32>,
    /// Where each stretch begins in `out`, and that packet's place.
    parts: Vec<(usize, usize)>,
    bad: usize,
}

fn hear(shape: &Shape, packets: &[Vec<u8>], from: usize, fast: bool) -> Heard {
    let mut d = Decoder::with(shape.rate, shape.channels, shape.block, &shape.extra(), fast).unwrap();
    let mut h = Heard { out: vec![], parts: vec![], bad: 0 };
    for i in from..=packets.len() {
        let before = h.out.len();
        let got = match packets.get(i) {
            Some(p) => d.decode(p, &mut h.out),
            None => d.finish(&mut h.out),
        };
        match got {
            Ok(n) => assert_eq!(n * shape.channels, h.out.len() - before),
            Err(_) => h.bad += 1,
        }
        if h.out.len() > before {
            h.parts.push((before, i.min(packets.len() - 1) - d.behind()));
        }
    }
    h
}

/// The portable code, and the other where there is any.
fn ways() -> impl Iterator<Item = bool> {
    #[cfg(target_arch = "x86_64")]
    let fast = x86::here();
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    [false, true].into_iter().filter(move |f| !f || fast)
}

/// Flags as in the codec's configuration: with 4 log2 of the most tiles in a frame, and what else there is.
fn stream(rng: &mut Rng, kind: Kind, flags: u16, frames: usize) -> (Shape, Vec<Packet>, Vec<i32>) {
    let channels = rng.of(&[1, 2, 2, 3, 6, 8]);
    let tiles = match kind {
        // FFmpeg is wrong where there is only one.
        Kind::Common => rng.from(1, 5),
        Kind::Windows => rng.from(0, 5),
        Kind::All => rng.from(0, 7),
    };
    let block = if flags & 0x40 != 0 { 250_000 } else { rng.of(&[4000, 12288, 13375]) };
    let flags = flags | (tiles as u16) << 3;
    let shape = Shape { rate: rng.of(&[44100, 48000, 96000]), channels, bits: rng.of(&[16, 24]), mask: speakers::default_mask(channels) as u32, flags, block };
    let (packets, sound) = made::random(rng, shape.clone(), frames, kind);
    let shift = 32 - shape.bits;
    (shape, packets, sound.iter().map(|v| v << shift).collect())
}

fn data(packets: &[Packet]) -> Vec<Vec<u8>> {
    packets.iter().map(|p| p.data.clone()).collect()
}

#[test]
fn made_streams_come_back() {
    // (Those without 0x100 come from old encoders; with 0x40 a frame begins with its length.)
    let kinds = [(Kind::All, 0x180), (Kind::All, 0x80), (Kind::All, 0x1c0), (Kind::Windows, 0x182), (Kind::Common, 0x184), (Kind::All, 0x106)];
    for round in 0..120 {
        let mut rng = Rng(round * 77 + 5);
        let (kind, flags) = kinds[round as usize % kinds.len()];
        let (shape, packets, sound) = stream(&mut rng, kind, flags, 8);
        let data = data(&packets);
        // From the beginning, and from somewhere else.
        for from in [0, rng.from(0, data.len() - 1)] {
            for fast in ways() {
                let h = hear(&shape, &data, from, fast);
                assert_eq!(h.bad, 0, "round {round}, {shape:?} from {from}, fast: {fast}");
                assert!(from > 0 || h.out == sound, "round {round}, {shape:?}, fast: {fast}");
                let ends = h.parts[1.min(h.parts.len())..].iter().map(|p| p.0).chain([h.out.len()]);
                for ((at, packet), end) in h.parts.iter().zip(ends) {
                    let there = &sound[packets[*packet].first * shape.frame() * shape.channels..];
                    assert!(h.out[*at..end] == there[..end - at], "round {round}, {shape:?} from {from}, packet {packet}, fast: {fast}");
                }
            }
        }
    }
}

/// The sound that Windows' encoder was given for `windows_own_packets`: a few plucked strings, right-justified.
fn plucked(frames: usize, channels: usize, bits: u32) -> Vec<i32> {
    let (mut x, mut strings, mut out) = (1u32, vec![[0i64; 2]; channels], Vec::new());
    for i in 0..frames {
        for (c, s) in strings.iter_mut().enumerate() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 1500 == 100 {
                s[1] += (1 << (bits.min(18) + 3)) / (c as i64 + 2);
            }
            s[0] += s[1] >> 5;
            s[1] -= (s[0] >> 4) + (s[1] >> 8);
            out.push(if i < 100 { 0 } else { (s[0] >> 4) as i32 + (x >> 30) as i32 });
        }
    }
    out
}

/// Two channels and six, 16 bits and 24, with the encoder's settings from its fastest to its slowest: other predictors each.
#[test]
fn windows_own_packets() {
    let mut data = &include_bytes!("testdata/windows.bin")[..];
    let number = |data: &mut &[u8]| data.split_off(..4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut streams = 0;
    while let Some(rate) = number(&mut data) {
        let [channels, bits, block, frames, count] = std::array::from_fn(|_| number(&mut data).unwrap() as usize);
        let extra = data.split_off(..18).unwrap();
        let packets: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                let len = number(&mut data).unwrap() as usize;
                let mut p = data.split_off(..len).unwrap().to_vec();
                // What is left out here are zeros.
                p.resize(block, 0);
                p
            })
            .collect();
        for fast in ways() {
            let mut d = Decoder::with(rate, channels, block, extra, fast).unwrap();
            assert_eq!((d.format().bits as usize, d.format().rate, d.format().chmap.len()), (bits, rate, channels));
            let mut out = vec![];
            for p in &packets {
                d.decode(p, &mut out).unwrap();
            }
            d.finish(&mut out).unwrap();
            let wanted: Vec<i32> = plucked(frames, channels, bits as u32).iter().map(|v| v << (32 - bits)).collect();
            assert!(out == wanted, "stream {streams}, fast: {fast}");
        }
        streams += 1;
    }
    assert_eq!(streams, 5);
}

/// Only with what FFmpeg does right: `made::Kind::Common`.
#[test]
fn common_streams_as_ffmpeg() {
    let streams: Vec<_> = (0..40)
        .map(|round| {
            let (shape, packets, sound) = stream(&mut Rng(round * 31 + 9), Kind::Common, 0x180, 8);
            (shape, data(&packets), sound)
        })
        .collect();
    let tracks: Vec<_> = streams
        .iter()
        .map(|(s, packets, _)| {
            // A WAVEFORMATEX.
            let mut private = [0x163, s.channels as u16].map(u16::to_le_bytes).concat();
            private.extend([s.rate, 0].map(u32::to_le_bytes).concat());
            private.extend([s.block as u16, s.bits as u16, 18].map(u16::to_le_bytes).concat());
            private.extend(s.extra());
            ffmpeg::Track { codec: "A_MS/ACM", private, rate: s.rate, channels: s.channels, packets }
        })
        .collect();
    let Some(theirs) = ffmpeg::packets(&[], &tracks) else { return };
    for (round, (theirs, (shape, _, sound))) in theirs.iter().zip(&streams).enumerate() {
        assert!(theirs.rate == shape.rate && theirs.samples == *sound, "round {round}, {shape:?}");
    }
}

/// Whatever comes, there is no panic, both ways do the same, and what is after the damage is right again as soon as a
/// packet sets the filters anew. Before that nothing wrong is heard, unless all lengths still add up: a few bits can change
/// so that nothing shows it.
#[test]
fn damaged_packets() {
    let mut whole = 0;
    for round in 0..120 {
        let mut rng = Rng(round * 13 + 1);
        let flags = rng.of(&[0x180, 0x180, 0x80, 0x1c0]);
        let (shape, packets, sound) = stream(&mut rng, Kind::All, flags, 10);
        let mut data = data(&packets);
        let hit = rng.from(0, data.len() - 1);
        let size = data[hit].len();
        let kind = rng.from(0, 6);
        match kind {
            0 => data[hit].iter_mut().for_each(|b| *b = rng.next() as u8),
            1 => data[hit].fill(0),
            2 => data[hit].fill(0xff),
            3 => data[hit].truncate(rng.from(0, size - 1)),
            4 => data[hit] = data[rng.from(0, packets.len() - 1)].clone(),
            _ => (0..rng.of(&[1, 1, 3, 100])).for_each(|_| data[hit][rng.from(0, size - 1)] ^= 1 << rng.from(0, 7)),
        }
        let all: Vec<Heard> = ways().map(|fast| hear(&shape, &data, 0, fast)).collect();
        let h = &all[0];
        assert!(all.iter().all(|o| o.out == h.out && o.parts == h.parts && o.bad == h.bad), "round {round}, {shape:?}: not the same");
        let next = (hit + 1..packets.len()).find(|i| packets[*i].key && packets[*i].first > packets[hit].first).unwrap_or(packets.len());
        // Of what began before it, what ended there too: that is where the next frame begins.
        let begins = |i: &usize| packets.get(i + 1).is_none_or(|p| p.first > packets[*i].first);
        let sound_before = |p: usize| (p + 1..hit).any(|i| begins(&i));
        let ends = h.parts[1.min(h.parts.len())..].iter().map(|p| p.0).chain([h.out.len()]);
        for ((at, packet), end) in h.parts.iter().zip(ends).filter(|((_, p), _)| *p >= next || sound_before(*p) || (1..4).contains(&kind)) {
            let there = &sound[packets[*packet].first * shape.frame() * shape.channels..];
            let len = (end - at).min(there.len());
            assert!(h.out[*at..*at + len] == there[..len], "round {round}, {shape:?}: packet {packet} with {hit} damaged ({kind}), {next}");
            whole += (*packet >= next) as usize;
        }
    }
    assert!(whole > 40, "{whole}");
}

#[test]
fn several_packets_as_one() {
    let (shape, packets, sound) = stream(&mut Rng(5), Kind::All, 0x180, 30);
    let mut data = data(&packets);
    assert!(data.len() > 4);
    for fast in ways() {
        assert!(hear(&shape, &[data.concat()], 0, fast).out == sound);
    }
    // What came before the damage isn't there either, as with one packet.
    data[2].fill(0xff);
    for fast in ways() {
        let mut d = Decoder::with(shape.rate, shape.channels, shape.block, &shape.extra(), fast).unwrap();
        let mut out = vec![7];
        assert!(d.decode(&data[..4].concat(), &mut out).is_err() && out == [7]);
    }
}

#[test]
fn packets_that_are_missing() {
    for round in 0..60 {
        let mut rng = Rng(round * 17 + 2);
        let (shape, packets, sound) = stream(&mut rng, Kind::All, 0x180, 10);
        let gone = rng.from(0, packets.len() - 1);
        let (mut data, mut first) = (data(&packets), packets.iter().map(|p| p.first).collect::<Vec<_>>());
        data.remove(gone);
        first.remove(gone);
        for fast in ways() {
            let h = hear(&shape, &data, 0, fast);
            // Without the first nothing is missed, and without the last perhaps a frame's end.
            match gone {
                0 => assert_eq!(h.bad, 0, "round {round}"),
                _ if gone < packets.len() - 1 => assert_eq!(h.bad, 1, "round {round}"),
                _ => assert!(h.bad < 2, "round {round}"),
            }
            let ends = h.parts[1.min(h.parts.len())..].iter().map(|p| p.0).chain([h.out.len()]);
            for ((at, packet), end) in h.parts.iter().zip(ends) {
                let there = &sound[first[*packet] * shape.frame() * shape.channels..];
                assert!(h.out[*at..end] == there[..end - at], "round {round}, {shape:?}, packet {packet} without {gone}, fast: {fast}");
            }
        }
    }
}

#[test]
fn nonsense_is_refused() {
    let mut rng = Rng(77);
    let mut out = vec![];
    for _ in 0..3000 {
        let extra: Vec<u8> = (0..rng.from(0, 20)).map(|_| rng.next() as u8).collect();
        let _ = Decoder::new(rng.next() as u32, rng.from(0, 300), rng.next() as usize, &extra);
        // One that can be, and something for it.
        let shape = Shape { rate: 44100, channels: rng.from(1, 8), bits: rng.of(&[16, 24]), mask: rng.next() as u32, flags: rng.next() as u16, block: rng.from(1, 3000) };
        for fast in ways() {
            let mut d = Decoder::with(shape.rate, shape.channels, shape.block, &shape.extra(), fast).unwrap();
            let mut rng = Rng(rng.0);
            for number in 0..4 {
                let mut p: Vec<u8> = (0..shape.block).map(|_| rng.next() as u8).collect();
                p[0] = p[0] & 15 | number << 4;
                let _ = d.decode(&p, &mut out);
            }
            let _ = d.finish(&mut out);
            out.clear();
        }
        rng.next();
    }
}

/// Silence takes a few bits a frame, so a packet could hold any amount of it.
#[test]
fn no_end_of_silence() {
    let shape = Shape { rate: 96000, channels: 8, bits: 24, mask: 0x63f, flags: 0x180, block: 13375 };
    let packets = made::as_windows(&vec![0; 1000 * 8 * 4096], shape.clone(), &[(8, 12)], false);
    assert_eq!(packets.len(), 1);
    let h = hear(&shape, &data(&packets), 0, false);
    assert!(h.bad == 1 && h.out.len() <= MOST + 8 * 4096);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn codes_as_the_plain_ones() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(11);
    for round in 0..3000 {
        // Any bits are codes. With more ones than zeros there are long ones, and those that change the width.
        let ones = rng.of(&[0, 0, 1, 3]);
        let mut data: Vec<u8> = (0..rng.from(0, 700)).map(|_| (0..ones).fold(rng.next() as u8, |b, _| b | rng.next() as u8)).collect();
        if rng.one_in(4) && data.len() > 40 {
            let at = rng.from(0, data.len() - 30);
            data[at..at + rng.from(1, 30)].fill(rng.of(&[0, 0xff]));
        }
        let movave = rng.of(&[5, 5, 5, 5, 4, 7, 0]);
        let n = rng.from(0, 500);
        let mut store = Store::default();
        store.add(&data, 0, data.len() * 8);
        let mut read = |sum: u32, fast: bool| {
            let (mut b, mut out, mut sum): (bits::Bits, _, _) = (store.bits(), vec![0; n], sum);
            codes::read(&mut b, &mut out, &mut sum, movave, fast);
            (b.at, out, sum)
        };
        let sum = (rng.next() as u32) >> rng.from(0, 31);
        assert!(read(sum, false) == read(sum, true), "round {round}, sum {sum}, movave {movave}, {n} from {} bytes", data.len());
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn signs_and_stereo_as_the_plain_loops() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(12);
    for n in [0, 1, 7, 8, 9, 31, 32, 100, 2048] {
        let from: [Vec<i32>; 2] = [0; 2].map(|_: i32| (0..n).map(|_| rng.next() as i32).collect());
        let ([mut a, mut b], [mut c, mut d]) = (from.clone(), from);
        codes::signs(&mut a);
        lms::stereo(&mut a, &mut b);
        // SAFETY: the processor was asked.
        unsafe {
            x86::signs(&mut c);
            x86::stereo(&mut c, &mut d);
        }
        assert!(a == c && b == d, "{n}");
    }
}

/// Something like what a predictor misses, `loud` times as loud as usual.
#[cfg(target_arch = "x86_64")]
fn missed(rng: &mut Rng, n: usize, bits: u32, loud: i32) -> Vec<i32> {
    let most = (1i64 << (bits - 6)) as u64;
    let mut size = 1 + rng.next() % most;
    (0..n)
        .map(|_| {
            if rng.next() % 50 == 0 {
                size = 1 + rng.next() % most;
            }
            ((rng.next() % size) as i32 - (size / 2) as i32) * loud
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[test]
fn predictors_as_the_plain_ones() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(3);
    for round in 0..600 {
        let bits = [16, 24][round % 2];
        let order = [8, 16, 32, 64, 256, 24, 48, 128][rng.next() as usize % 8];
        let scale = [12, 11, 9, 14, 0][rng.next() as usize % 5];
        let loud = [1, 1, 8, 40][rng.next() as usize % 4];
        let mut plain = [Lms::new(order, scale), Lms::new(order, scale)];
        let mut fast = plain.clone();
        let mut speed = 16;
        for step in 0..6 {
            if step == 1 || rng.next() % 4 == 0 {
                let all = rng.next() % 3 > 0;
                plain.iter_mut().chain(&mut fast).for_each(|l| l.change(speed == 8, all));
                speed = 24 - speed;
            }
            let n = [2048, 1, 300, 17, 700, 256][rng.next() as usize % 6];
            let mut a = [missed(&mut rng, n + 8, bits, loud), missed(&mut rng, n + 8, bits, loud)];
            let from = a.clone();
            let mut b = [vec![0; n + 8], vec![0; n + 8]];
            plain.iter_mut().zip(&mut a).for_each(|(l, v)| l.undo(&mut v[..n], speed, bits));
            let ([f, g], [l, r]) = (&mut fast, &mut b);
            // SAFETY: the processor was asked.
            unsafe { x86::lms::two([f, g], [&from[0], &from[1]], [l, r], n, speed, bits) };
            let wrong: Vec<_> = a.iter().zip(&b).map(|(a, b)| a[..n].iter().zip(b).position(|(a, b)| a != b)).collect();
            assert!(wrong == [None; 2], "round {round} step {step} order {order} scale {scale} bits {bits} n {n}: {wrong:?}");
            for (p, f) in plain.iter().zip(&fast) {
                assert!(p.coefs == f.coefs && p.past == f.past && p.steps == f.steps && p.room == f.room, "round {round} step {step} order {order} scale {scale} bits {bits} n {n}: state");
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn two_channels_as_the_plain_loop() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(5);
    for round in 0..200 {
        let (bits, scale) = (rng.of(&[16, 24]), rng.of(&[8, 8, 0, 12, 15]));
        let loud = rng.of(&[1, 1, 8, 40]);
        let mut plain = Joint::new(2, scale, 2);
        plain.coefs.iter_mut().for_each(|c| *c = (rng.next() % 200) as i16 - 100);
        if rng.one_in(20) {
            // Close to where they wrap.
            plain.coefs[1] = i16::MAX - 20;
        }
        let mut fast = plain.clone();
        for _ in 0..4 {
            let n = rng.of(&[2048, 1, 300, 17, 256]);
            let from = [missed(&mut rng, n + 8, bits, loud), missed(&mut rng, n + 8, bits, loud)];
            let mut a = from.clone();
            plain.undo(&mut a, n, &[true; 2], bits);
            let mut b = [vec![0; n + 8], vec![0; n + 8]];
            let [l, r] = &mut b;
            // SAFETY: the processor was asked.
            unsafe { x86::lms::joint(&mut fast, [&from[0], &from[1]], [l, r], n, bits) };
            let wrong: Vec<_> = a.iter().zip(&b).map(|(a, b)| a[..n].iter().zip(b).position(|(a, b)| a != b)).collect();
            assert!(wrong == [None; 2], "round {round}, {bits} bits, scale {scale}, {n}: {wrong:?}");
            assert!(plain.coefs == fast.coefs && plain.now == fast.now && plain.past == fast.past, "round {round}: state");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn short_filter_as_the_plain_one() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(7);
    for round in 0..400 {
        let (coef, scale) = rng.of(&[(61, 6), (61, 6), (61, 6), (7, 3), (128, 7), (1, 0)]);
        // The loudest leave the range in which the product fits.
        let loud = rng.of(&[1, 100, 1 << 12]);
        let n = rng.from(1, 600);
        let from = [missed(&mut rng, n, 24, loud), missed(&mut rng, n, 24, loud)];
        let mut last = [[0; 16]; 2];
        last.iter_mut().for_each(|l| l[0] = rng.of(&[0, -5, 1000, 1 << 24, 1 << 30, i32::MIN]));
        let (mut a, mut b, mut end) = (from.clone(), from.clone(), [last[0][0], last[1][0]]);
        for (v, last) in a.iter_mut().zip(&mut last) {
            lms::short(v, last, &[coef], scale);
        }
        let ([l, r], [x, y]) = (&mut b, &mut end);
        // SAFETY: the processor was asked.
        unsafe { x86::short(l, r, [x, y], coef, scale) };
        assert!(a == b && [last[0][0], last[1][0]] == end, "round {round}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn side_by_side() {
    if !x86::here() {
        return;
    }
    let mut rng = Rng(9);
    for n in 2..=8 {
        for len in [0, 1, 7, 8, 9, 40, 100] {
            let planes: Vec<Vec<i32>> = (0..n).map(|_| (0..len + 8).map(|_| rng.next() as i32).collect()).collect();
            let mut out = vec![0; n * len];
            // SAFETY: the processor was asked.
            unsafe {
                if n == 2 {
                    x86::pairs(&planes[0][..len], &planes[1][..len], 8, &mut out);
                } else {
                    x86::many(&planes, len, 8, &mut out);
                }
            }
            assert!(out.iter().enumerate().all(|(i, v)| *v == planes[i % n][i / n] << 8), "{n} channels, {len} frames");
        }
    }
}
