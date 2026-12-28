//! Comparisons with FFmpeg's decoder, on real files and on streams made up at random.

use super::made::*;
use super::*;
use ffmpeg_next as ff;

/// What FFmpeg makes of one packet: its rate, its channels' ids, and the samples as barfoo gives
/// them.
type Theirs = std::result::Result<(u32, Vec<i32>, Vec<i32>), ff::Error>;

/// FFmpeg's samples, with its core decoded exactly even where nothing lossless goes with it.
pub fn by_ffmpeg(packets: &[Vec<u8>]) -> Vec<Theirs> {
    ff::init().unwrap();
    let codec = ff::decoder::find(ff::codec::Id::DTS).expect("FFmpeg's decoder");
    let mut ctx = ff::codec::context::Context::new_with_codec(codec);
    unsafe { (*ctx.as_mut_ptr()).flags |= ff::ffi::AV_CODEC_FLAG_BITEXACT as i32 };
    let mut dec = ctx.decoder().audio().unwrap();
    let mut frame = ff::frame::Audio::empty();
    packets
        .iter()
        .map(|p| {
            dec.send_packet(&ff::Packet::copy(p))?;
            dec.receive_frame(&mut frame)?;
            let (n, channels) = (frame.samples(), frame.channels() as usize);
            let mut out = vec![0; n * channels];
            for c in 0..channels {
                let plane = unsafe { *(*frame.as_ptr()).extended_data.add(c) };
                for (i, to) in out[c..].iter_mut().step_by(channels).enumerate() {
                    *to = match frame.format() {
                        ff::format::Sample::I32(_) => unsafe { (plane as *const i32).add(i).read() },
                        ff::format::Sample::I16(_) => (unsafe { (plane as *const i16).add(i).read() } as i32) << 16,
                        f => panic!("{f:?} from FFmpeg"),
                    };
                }
            }
            let ids = (0..channels as u32).map(|i| unsafe { ff::ffi::av_channel_layout_channel_from_index(&(*frame.as_ptr()).ch_layout, i) as i32 });
            Ok((frame.rate(), ids.collect(), out))
        })
        .collect()
}

/// Compare a stream's packets with FFmpeg's. How many could be decoded, and how many of those
/// were lossless.
fn compare(packets: &[Vec<u8>], what: &str) -> (usize, usize) {
    let (mut good, mut lossless) = (0, 0);
    let mut d = Decoder::new();
    for (n, (p, theirs)) in packets.iter().zip(by_ffmpeg(packets)).enumerate() {
        let mut out = Vec::new();
        let mut got = d.decode(p, &mut out);
        if let (Err(Error::Waiting), Ok((rate, ids, _))) = (got, &theirs) {
            // Only the core: in FFmpeg's format, as there is no other.
            let mask = d.core.speakers(&Header::read(p).unwrap()).unwrap().iter().fold(0, |m, s| m | 1 << s);
            d.format = Some(Format { rate: *rate, bits: 24, channels: speaker::channels(mask) });
            assert_eq!(&d.format().unwrap().chmap(), ids, "{what}, packet {n}: channels");
            d.reset();
            got = d.decode(p, &mut out);
        }
        match (got, theirs) {
            (Ok(g), Ok((rate, ids, samples))) => {
                let f = d.format().unwrap();
                assert_eq!((f.rate, f.chmap(), g.samples), (rate, ids, samples.len() / f.channels()), "{what}, packet {n}");
                if let Some(at) = out.iter().zip(&samples).position(|(a, b)| a != b) {
                    if std::env::var("BARFOO_DTS_ROUND").is_ok() {
                        println!("ours {:x?}\ntheirs {:x?}", out[at % f.channels()..].iter().step_by(f.channels()).take(40).collect::<Vec<_>>(), samples[at % f.channels()..].iter().step_by(f.channels()).take(40).collect::<Vec<_>>());
                    }
                    let (c, wrong) = (f.channels(), out.iter().zip(&samples).filter(|(a, b)| a != b).count());
                    panic!("{what}, packet {n}: sample {} of channel {} is {:x} and not {:x}; {wrong} of {} are wrong, sound: {}", at / c, at % c, out[at], samples[at], out.len(), g.sound);
                }
                good += 1;
                lossless += usize::from(g.sound);
            }
            (Err(_), Err(_)) => {}
            (ours, theirs) => panic!("{what}, packet {n} of {}: {ours:?}, but FFmpeg {:?}", packets.len(), theirs.map(|t| (t.0, t.1, t.2.len()))),
        }
    }
    (good, lossless)
}

/// The DTS packets of a file.
pub fn packets(path: &str) -> Vec<Vec<u8>> {
    ff::init().unwrap();
    let mut ictx = ff::format::input(path).unwrap();
    let stream = ictx.streams().find(|s| s.parameters().id() == ff::codec::Id::DTS).expect("a DTS stream").index();
    let mut all = Vec::new();
    let mut p = ff::Packet::empty();
    while p.read(&mut ictx).is_ok() {
        if p.stream() == stream {
            all.push(p.data().unwrap().to_vec());
        }
    }
    all
}

/// Files of one's own, whose paths are in `BARFOO_DTS_FILES`, separated by colons.
#[test]
#[ignore = "needs files"]
fn files_as_ffmpeg() {
    for path in std::env::var("BARFOO_DTS_FILES").unwrap().split(':') {
        let packets = packets(path);
        let (good, lossless) = compare(&packets, path);
        println!("{path}: {} packets, {good} decoded, {lossless} lossless", packets.len());
    }
}

fn round(name: &str, rounds: std::ops::Range<u64>, mut one: impl FnMut(&mut Rng, u64)) {
    // To try a single one again: BARFOO_DTS_ROUND.
    let only: Option<u64> = std::env::var("BARFOO_DTS_ROUND").ok().and_then(|r| r.parse().ok());
    for r in rounds.filter(|r| only.is_none_or(|o| o == *r)) {
        let seed = name.bytes().fold(r + 1, |s, b| s.wrapping_mul(0x100_0000_01b3) ^ b as u64);
        one(&mut Rng(seed | 1), r);
    }
}

#[test]
fn random_cores_as_ffmpeg() {
    round("cores", 0..400, |rng, r| {
        let k = Kind::random(rng);
        let packets: Vec<Vec<u8>> = (0..6)
            .map(|n| {
                let (mut frame, outside) = {
                    let goes_on = n > 0 && !rng.one_in(3);
                    core_frame(rng, &k, goes_on)
                };
                if !outside.is_empty() {
                    let full = n == 0 || rng.one_in(2);
                    frame.extend(exss(rng, &outside, full, true, None));
                }
                frame
            })
            .collect();
        assert_eq!(compare(&packets, &format!("round {r}, {k:?}")).0, 6);
    });
}

#[test]
fn random_lossless_as_ffmpeg() {
    round("lossless", 0..600, |rng, r| {
        let l = Lossless::random(rng);
        let packets = lossless_stream(rng, &l, 6);
        assert_eq!(compare(&packets, &format!("round {r}, {l:?}")), (6, 6));
    });
}

thread_local! {
    /// Take headers as they are, whatever their checks say.
    pub static CARELESS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Damage never makes it panic, go on for ever or give a wrong number of samples. Without the
/// headers' checks it gets everywhere.
#[test]
fn damaged_streams_are_survived() {
    let mut errors = 0;
    round("damage", 0..3000, |rng, r| {
        CARELESS.set(r % 2 == 1);
        let mut packets = if rng.one_in(4) {
            let k = Kind::random(rng);
            (0..3)
                .map(|n| {
                    let (mut f, o) = core_frame(rng, &k, n > 0);
                    if !o.is_empty() {
                        f.extend(exss(rng, &o, true, true, None));
                    }
                    f
                })
                .collect()
        } else {
            let l = Lossless::random(rng);
            lossless_stream(rng, &l, 4)
        };
        let mut d = Decoder::new();
        for (n, p) in packets.iter_mut().enumerate() {
            if n > 0 && rng.one_in(8) {
                p.truncate(rng.from(0, p.len()));
            } else if n > 0 {
                // Mostly in the headers, which lie at the beginning or behind the core.
                for _ in 0..rng.from(1, 4) {
                    let from = if rng.one_in(2) { p.windows(4).position(|w| w == 0x41a2_9547u32.to_be_bytes()).unwrap_or(0) } else { 0 };
                    let reach = rng.of(&[p.len() - from, 200.min(p.len() - from)]);
                    let at = from + rng.from(0, reach - 1);
                    p[at] ^= 1 << rng.from(0, 7);
                }
            }
            let mut out = Vec::new();
            match d.decode(p, &mut out) {
                Ok(g) => assert_eq!(out.len(), g.samples * d.format().unwrap().channels()),
                Err(_) => errors += 1,
            }
        }
        CARELESS.set(false);
    });
    assert!(errors > 100 || std::env::var("BARFOO_DTS_ROUND").is_ok());
}

/// The code for each kind of processor gives the same.
#[test]
fn all_versions_agree() {
    round("versions", 0..300, |rng, r| {
        let l = Lossless::random(rng);
        let packets = lossless_stream(rng, &l, 4);
        let all = [0, 1, u8::MAX].map(|most| {
            fast::MOST.set(most);
            let mut d = Decoder::new();
            let mut out = Vec::new();
            packets.iter().for_each(|p| assert!(d.decode(p, &mut out).unwrap().sound));
            fast::MOST.set(u8::MAX);
            out
        });
        assert!(all[0] == all[1] && all[0] == all[2], "round {r}, {l:?}");
    });
}

/// From any packet on a stream without a core comes out as it did from the beginning, as soon as
/// a frame starts, though its frames lie across the packets.
#[test]
fn begins_anywhere() {
    let mut late = 0;
    round("begin", 0..200, |rng, r| {
        let l = Lossless { core: None, sets: vec![(0x3f, 0x3f), (0x180, 3)], speakers: true, ..Lossless::random(rng) };
        let packets = lossless_stream(rng, &l, 6);
        let decode = |d: &mut Decoder, p: &[u8]| { let mut out = Vec::new(); d.decode(p, &mut out).map(|_| out) };
        let mut d = Decoder::new();
        let whole: Vec<_> = packets.iter().map(|p| decode(&mut d, p).unwrap()).collect();
        for from in 1..6 {

            d.reset();
            let mut begun = false;
            for n in from..6 {
                match decode(&mut d, &packets[n]) {
                    Ok(out) => {
                        assert!(out == whole[n], "round {r}: packet {n} from {from}");
                        begun = true;
                    }
                    Err(e) => {
                        assert!(!begun && n == from, "round {r}: packet {n} from {from}: {e}");
                        late += 1;
                    }
                }
            }
        }
    });
    assert!(late > 0);
}

/// A packet whose lossless part can't be read: what was kept of a frame isn't joined to a later one.
#[test]
fn frames_are_not_joined_over_a_gap() {
    round("kept", 0..300, |rng, _| {
        let l = Lossless::random(rng);
        let packets = lossless_stream(rng, &l, 6);
        let (mut whole, mut d) = (Decoder::new(), Decoder::new());
        for (n, packet) in packets.iter().enumerate() {
            let mut hurt = packet.clone();
            if n == 2 {
                // The extension substream's header, wherever it begins.
                let at = hurt.windows(4).rposition(|w| w == exss::SYNC.to_be_bytes()).unwrap();
                hurt[at + 6] ^= 1;
            }
            let (mut good, mut got) = (vec![], vec![]);
            whole.decode(packet, &mut good).unwrap();
            if d.decode(&hurt, &mut got).is_ok_and(|g| n > 2 && g.sound) {
                let far = got.iter().zip(&good).filter(|(a, b)| a.abs_diff(**b) > 1 << 24).count();
                assert!(far * 4 <= got.len(), "packet {n}: {far} of {}", got.len());
            }
        }
    });
}
