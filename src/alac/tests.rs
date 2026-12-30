//! All ways to decode against each other and against FFmpeg's program, which is only used here, as a check.

pub mod ffmpeg;

use super::made::*;
use super::*;
use crate::mlp::made::Rng;

thread_local! {
    /// Packets that `by_all` could do with vectors.
    static VECTORS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What all ways make of each packet: they must agree.
fn by_all(config: &[u8], packets: &[Vec<u8>], what: &str) -> Vec<Result<Vec<i32>>> {
    let c = Config::parse(config).unwrap();
    let mut plain = Decoder::with(c, Path::Plain);
    let all: Vec<Result<Vec<i32>>> = packets
        .iter()
        .map(|p| {
            let mut out = vec![7];
            let n = plain.decode(p, &mut out);
            assert_eq!((out[0], out.len()), (7, 1 + n.as_ref().unwrap_or(&0) * c.channels), "{what}");
            n.map(|_| out.split_off(1))
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    if x86::usable() {
        let mut fast = Decoder::with(c, Path::Avx2);
        for (n, (p, a)) in packets.iter().zip(&all).enumerate() {
            let mut out = vec![7];
            // SAFETY: the processor has what it takes.
            let vectors = unsafe { x86::decode(&mut fast, &[p], &mut vec![]) };
            VECTORS.with(|v| v.set(v.get() + matches!(vectors, Ok(Some(_))) as usize));
            let got = fast.decode(p, &mut out);
            assert_eq!(got.is_ok(), a.is_ok(), "{what}, packet {n}: {got:?}");
            assert!(out[1..] == *a.as_ref().map_or(&[][..], |a| &a[..]), "{what}, packet {n}");
        }
        let refs: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
        let (mut out, mut done) = (vec![], vec![]);
        fast.decode_many(&refs, &mut out, &mut done);
        let frames = |r: &Result<usize>| r.as_ref().ok().copied();
        assert!(done.iter().map(frames).eq(all.iter().map(|a| a.as_ref().ok().map(|a| a.len() / c.channels))), "{what}");
        assert!(out.iter().eq(all.iter().flatten().flatten()), "{what}, together");
    }
    all
}

/// Something of any kind: music, silence with little in it, noise as loud as can be, jumps from end to end.
pub fn any_sound(rng: &mut Rng, frames: usize, channels: usize, bits: u32) -> Vec<i32> {
    let kind = rng.from(0, 5);
    let mut x = if kind < 3 { crate::bench::music(frames, channels, bits, 44_100) } else { vec![0; frames * channels] };
    let cut = |v: i64| (v as i32) << (32 - bits);
    match kind {
        3 => x.iter_mut().for_each(|v| *v = if rng.from(0, 60) == 0 { cut(rng.from(-3, 3)) } else { 0 }),
        4 => x.iter_mut().for_each(|v| *v = cut(rng.from(-(1 << (bits - 1)), (1 << (bits - 1)) - 1))),
        5 => x.iter_mut().for_each(|v| *v = if rng.from(0, 1) == 0 { i32::MIN } else { cut((1 << (bits - 1)) - 1) }),
        _ => {}
    }
    if rng.from(0, 3) == 0 {
        let at = rng.from(0, frames as i64 - 1) as usize;
        x[at * channels..].fill(0);
    }
    x
}

fn any_shape(rng: &mut Rng, bits: u32) -> Shape {
    let order = [4, 8, 4, 5, 6, 8, 31, 0, rng.from(1, 30) as usize][rng.from(0, 8) as usize];
    let mut s = Shape::usual(order, bits);
    if rng.from(0, 2) == 0 {
        s.point = rng.from(1, 15) as u32;
    }
    s.twice = rng.from(0, 9) == 0;
    if rng.from(0, 4) == 0 {
        s.pace = rng.from(0, 7) as u32;
    }
    if rng.from(0, 1) == 0 {
        s.mix = (rng.from(0, 6) as u32, rng.from(-128, 127) as i32);
    }
    if rng.from(0, 1) == 0 {
        // (A pair of 32 bits needs some, as its difference takes one more.)
        s.low = 8 * rng.from((bits == 32) as i64, 2.min(bits as i64 / 8 - 1)) as u32;
    }
    s.raw = rng.from(0, 19) == 0;
    if rng.from(0, 9) == 0 {
        s.coefs[..order.min(30)].iter_mut().for_each(|c| *c = rng.from(-32768, 32767) as i16);
    }
    s
}

/// A round of made-up packets, and where in `x` each begins.
struct Round {
    what: String,
    frames: usize,
    channels: usize,
    config: Vec<u8>,
    shapes: Vec<Shape>,
    packets: Vec<Vec<u8>>,
    x: Vec<i32>,
    ours: Vec<Vec<i32>>,
}

#[test]
fn made_streams_by_all_ways_and_ffmpeg() {
    let mut rng = Rng(0xa1ac_0001);
    let rounds: Vec<Round> = (0..900)
        .map(|round| {
            let bits = [16, 24, 20, 32, 16, 24][round % 6];
            let channels = [2, 1, 2, 3, 4, 2, 5, 6, 2, 7, 8][round % 11];
            let frames = if rng.from(0, 3) == 0 { rng.from(1, 300) as usize } else { 1000 };
            let packets = rng.from(1, 6) as usize;
            let last = rng.from(1, frames as i64) as usize;
            let (mut all, mut shapes) = (vec![], vec![]);
            let x = any_sound(&mut rng, frames * packets + last, channels, bits);
            for x in x.chunks(frames * channels) {
                // Packets done together differ in their orders too.
                let s = any_shape(&mut rng, bits);
                all.push(packet(&s, frames, bits, channels, x));
                shapes.push(s);
            }
            let config = config(frames as u32, bits as u8, channels as u8, 44_100);
            let what = format!("round {round}, {bits} bits, {channels} channels, {frames} frames");
            let ours: Vec<Vec<i32>> = by_all(&config, &all, &what).into_iter().enumerate().map(|(n, a)| a.unwrap_or_else(|e| panic!("{what}, packet {n}: {e}"))).collect();
            // What was put in comes out, unless its mix needed more bits than there are.
            let whole = ours.iter().flatten().zip(&x).filter(|(a, b)| a == b).count();
            assert!(channels > 1 || whole == x.len(), "{what}");
            Round { what, frames, channels, config, shapes, packets: all, x, ours }
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    assert!(VECTORS.get() > 1000 || !x86::usable());
    let tracks: Vec<_> = rounds.iter().map(|r| ffmpeg::Track { codec: "A_ALAC", private: r.config.clone(), rate: 44_100, channels: r.channels, packets: &r.packets }).collect();
    let Some(theirs) = ffmpeg::packets(&["-err_detect", "crccheck+explode"], &tracks) else { return };
    let (mut same, mut refused) = (0, 0);
    for (r, theirs) in rounds.iter().zip(&theirs) {
        let what = &r.what;
        assert!(theirs.chmap.is_empty() || (theirs.rate, &theirs.chmap) == (44_100, &Decoder::new(&r.config).unwrap().fmt.chmap), "{what}: {:?}", theirs.chmap);
        for (n, (a, s)) in r.ours.iter().zip(&r.shapes).enumerate() {
            match theirs.packet(n) {
                Some(b) if a == b => same += 1,
                // Not what it was made from: FFmpeg takes the weights of a mix for unsigned and a mean of 0 for 1, and rounds
                // sums that run over in 64 bits.
                Some(_) => {
                    let put = r.x[n * r.frames * r.channels..].iter().zip(a).all(|(x, a)| x == a);
                    assert!(put || r.channels > 1 && s.mix.1 < 0, "{what}, packet {n}: {s:?}");
                }
                None => refused += 1,
            }
        }
    }
    println!("{same} packets the same as FFmpeg's, which refused {refused}");
    assert!(same > 2000 && refused < 200);
}

/// Samples come back at every bit depth, layout and order that Apple's encoder and others use, with the usual shape.
#[test]
fn usual_streams_come_back() {
    for bits in [16, 20, 24, 32] {
        for channels in 1..=8 {
            for order in [4, 8, 6, 31, 0] {
                let x = crate::bench::music(10_000, channels, bits, 96_000);
                let (config, packets) = stream(&Shape::usual(order, bits), bits, channels, 96_000, &x);
                let what = format!("{bits} bits, {channels} channels, order {order}");
                let all = by_all(&config, &packets, &what);
                assert_eq!(all.iter().flatten().map(Vec::len).collect::<Vec<_>>(), [4096, 4096, 1808].map(|n| n * channels), "{what}");
                assert!(all.iter().flatten().flatten().eq(&x), "{what}");
            }
        }
    }
}

/// Numbers of four packets come at once, also where one of them is silent, has long rows of zeros or is as loud as can be.
#[test]
#[cfg(target_arch = "x86_64")]
fn four_go_together() {
    if !x86::usable() {
        return;
    }
    let mut rng = Rng(0xa1ac_0003);
    for round in 0..480 {
        let (bits, channels, order) = ([16, 24, 20][round % 3], 1 + round / 3 % 8, [4, 8, 6][round / 24 % 3]);
        let frames = [1, 2, 3, 255, 256, 257, 700][rng.from(0, 6) as usize];
        let c = Config::parse(&config(frames as u32, bits as u8, channels as u8, 44_100)).unwrap();
        let count = if channels == 1 { x86::LANES } else { x86::FOUR };
        let usual = round % 2 == 0;
        let mut x = vec![];
        for _ in 0..count {
            x.extend(if usual { crate::bench::music(frames, channels, bits, 44_100) } else { any_sound(&mut rng, frames, channels, bits) });
        }
        let packets: Vec<Vec<u8>> = x.chunks(frames * channels).map(|x| packet(&Shape::usual(order, bits), frames, bits, channels, x)).collect();
        let refs: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
        let what = format!("round {round}, {bits} bits, {channels} channels, {frames} frames");
        let (mut d, mut out) = (Decoder::with(c, Path::Avx2), vec![7]);
        assert_eq!(d.at_once(), count);
        // SAFETY: the processor has what it takes.
        let done = unsafe { x86::decode(&mut d, &refs, &mut out) }.unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(done == Some(frames) || !usual && done.is_none(), "{what}: {done:?}");
        assert!(&out[1..] == if done.is_some() { &x[..] } else { &[] }, "{what}");
        by_all(&config(frames as u32, bits as u8, channels as u8, 44_100), &packets, &what);
    }
}

#[test]
fn ffmpegs_streams_come_back() {
    use crate::speakers::{order, positions};
    let mut sounds = vec![];
    for (bits, rate) in [(16, 44_100), (24, 48_000), (24, 192_000)] {
        for mask in [0x4u32, 0x3, 0x7, 0x107, 0x37, 0x3f, 0x13f, 0xff] {
            let channels = mask.count_ones() as usize;
            for samples in [crate::bench::music(30_000, channels, bits, rate), any_sound(&mut Rng(0x77 + mask as u64), 9000, channels, bits)] {
                sounds.push(ffmpeg::Sound { bits, rate, mask, samples });
            }
        }
    }
    let Some(made) = ffmpeg::encoded("alac", "mp4", &sounds) else { return };
    for (s, (config, packets)) in sounds.iter().zip(&made) {
        let (mask, channels) = (s.mask.into(), s.mask.count_ones() as usize);
        let what = format!("{} bits, {channels} channels", s.bits);
        let fmt = Decoder::new(config).unwrap().fmt;
        assert_eq!((fmt.rate, fmt.bits as u32, &fmt.chmap), (s.rate, s.bits, &order(mask, channels)), "{what}");
        assert_eq!(positions(mask).count(), channels);
        assert!(by_all(config, packets, &what).iter().flatten().flatten().eq(&s.samples), "{what}");
    }
}

#[test]
fn configurations() {
    let plain = config(4096, 24, 6, 96_000);
    let atom = |name: &[u8], body: &[u8]| [&(8 + body.len() as u32).to_be_bytes()[..], name, body].concat();
    let alac = atom(b"alac", &[&[0; 4][..], &plain].concat());
    let chan = atom(b"chan", &[0, 0, 0, 0, 0, 0x7c, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0]);
    let frma = atom(b"frma", b"alac");
    for (n, b) in [plain.clone(), [&plain[..], &chan].concat(), alac.clone(), [&frma[..], &alac].concat(), [&frma[..], &alac, &chan].concat()].iter().enumerate() {
        let d = Decoder::new(b).unwrap_or_else(|e| panic!("{n}: {e}"));
        assert_eq!((d.fmt.rate, d.fmt.channels, d.fmt.bits, d.config.bits, d.config.frames), (96_000, 6, 24, 24, 4096), "{n}");
        // Whatever is missing is said.
        for len in 0..b.len().min(24) {
            assert!(Decoder::new(&b[..len]).is_err());
        }
    }
    let odd = |at: usize, v: u8| {
        let mut b = plain.clone();
        b[at] = v;
        Decoder::new(&b).is_err()
    };
    assert!(odd(0, 1) && odd(4, 1) && odd(5, 17) && odd(5, 0) && odd(8, 0) && odd(9, 0) && odd(9, 9) && odd(20, 1));
    assert!([0, 1, 2, 3, 20, 21, 22, 23].iter().all(|at| !odd(*at, plain[*at])));
    let (twenty, thirty_two) = (Decoder::new(&config(4096, 20, 2, 44_100)).unwrap(), Decoder::new(&config(4096, 32, 1, 44_100)).unwrap());
    assert_eq!((twenty.config.bits, twenty.fmt.bits, thirty_two.config.bits, thirty_two.fmt.bits), (20, 24, 32, 32));
}

/// What isn't audio is passed over, wherever it is, and a packet may lack its end.
#[test]
fn other_elements() {
    let x = crate::bench::music(500, 2, 16, 44_100);
    let config = config(500, 16, 2, 44_100);
    let audio = packet(&Shape::usual(4, 16), 500, 16, 2, &x);
    // Data, aligned, and long; and fillings, short and long.
    let others = |w: &mut Writer| {
        w.put(4, 3);
        w.put(0b0000_1, 5);
        w.put(3, 8);
        w.put(0, w.free % 8);
        (0..3).for_each(|_| w.put(0xff, 8));
        w.put(4, 3);
        w.put(0, 5);
        w.put(255, 8);
        w.put(2, 8);
        (0..257).for_each(|_| w.put(0x55, 8));
        w.put(6, 3);
        w.put(2, 4);
        (0..2).for_each(|_| w.put(0xff, 8));
        w.put(6, 3);
        w.put(15, 4);
        w.put(3, 8);
        (0..17).for_each(|_| w.put(0xff, 8));
    };
    let mut whole = Writer::default();
    others(&mut whole);
    audio.iter().for_each(|b| whole.put(*b as u32, 8));
    let all: Vec<u8> = (0..audio.len() * 8).map(|i| audio[i / 8] >> (7 - i % 8) & 1).collect();
    // The end is the last three ones.
    let end = all.iter().rposition(|b| *b == 1).unwrap() - 2;
    let mut closed = Writer::default();
    all[..end].iter().for_each(|b| closed.put(*b as u32, 1));
    let bare = closed.data.clone();
    others(&mut closed);
    closed.put(7, 3);
    for (n, p) in [whole.data, closed.data].iter().enumerate() {
        assert!(by_all(&config, std::slice::from_ref(p), "with others")[0].as_ref().unwrap_or_else(|e| panic!("{n}: {e}")) == &x, "{n}");
    }
    if end.next_multiple_of(8) - end < 3 {
        assert!(by_all(&config, &[bare], "without an end")[0].as_ref().unwrap() == &x);
    }
    // One of its channels alone: the other is silent.
    let mono = packet(&Shape::usual(4, 16), 500, 16, 1, &x[..500]);
    let out = by_all(&config, &[mono], "half").remove(0).unwrap();
    assert!(out.chunks(2).zip(&x).all(|(o, x)| o == [*x, 0]));
}

#[test]
fn more_low_bits_than_there_can_be() {
    let x = crate::bench::music(500, 2, 16, 44_100);
    let mut p = packet(&Shape::usual(4, 16), 500, 16, 2, &x);
    // The element's number, and how many bytes are sent as they are: now two.
    p[2] ^= 0x08;
    assert!(by_all(&config(500, 16, 2, 44_100), &[p], "nothing but low bits")[0].is_err());
}

/// Channels may be paired otherwise than they usually are.
#[test]
fn any_pairs() {
    let mut rng = Rng(0xa1ac_0002);
    for round in 0..400 {
        let mut kinds = vec![rng.from(1, 2) as usize];
        while kinds.iter().sum::<usize>() < 7 && rng.from(0, 4) != 0 {
            kinds.push(rng.from(1, 2) as usize);
        }
        let channels = kinds.iter().sum::<usize>();
        let (bits, frames) = ([16, 24][round % 2], rng.from(1, 300) as usize);
        let x = crate::bench::music(frames * 3, channels, bits, 44_100);
        let all: Vec<Vec<u8>> = x.chunks(frames * channels).map(|x| elements(&Shape::usual(8, bits), frames, bits, &kinds, x)).collect();
        let what = format!("round {round}, {kinds:?}");
        assert!(by_all(&config(frames as u32, bits as u8, channels as u8, 44_100), &all, &what).iter().flatten().flatten().eq(&x), "{what}");
    }
}

/// Damage gives an error or some sound, the same by all ways, and the next packet is whole again.
#[test]
fn damaged_packets() {
    let mut rng = Rng(0xa1ac_dead);
    let mut errors = 0;
    for round in 0..3000 {
        let bits = [16, 24, 20, 32][round % 4];
        let channels = [2, 2, 1, 6][round / 4 % 4];
        // Four packets, so that they go together.
        let x = any_sound(&mut rng, 1600, channels, bits);
        let good: Vec<Vec<u8>> = x.chunks(400 * channels).map(|x| packet(&any_shape(&mut rng, bits), 400, bits, channels, x)).collect();
        let config = config(400, bits as u8, channels as u8, 48_000);
        let mut bad = good.clone();
        let p = &mut bad[1];
        match rng.from(0, 4) {
            0 => p.truncate(rng.from(0, p.len() as i64 - 1) as usize),
            1 => p.iter_mut().for_each(|b| *b = rng.from(0, 255) as u8),
            2 => p.fill(0xff),
            _ => {
                for _ in 0..rng.from(1, 4) {
                    let at = rng.from(0, p.len() as i64 - 1).min(rng.from(0, p.len() as i64 - 1));
                    p[at as usize] ^= 1 << rng.from(0, 7);
                }
            }
        }
        let what = format!("round {round}, {bits} bits, {channels} channels");
        let (all, sound) = (by_all(&config, &bad, &what), by_all(&config, &good, &what));
        errors += all[1].is_err() as u32;
        for i in [0, 2, 3] {
            assert!(all[i].as_ref().unwrap() == sound[i].as_ref().unwrap(), "{what}");
        }
    }
    assert!(errors > 1000, "{errors}");
}
