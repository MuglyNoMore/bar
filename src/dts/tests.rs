//! Comparisons with FFmpeg's program, on real files and on streams made up at random.

use super::made::*;
use super::*;
use crate::alac::tests::ffmpeg::{self, Theirs};
use crate::demux::{self, Codec, Input, Reader, Want};

/// Compares streams with FFmpeg's, whose core is decoded exactly even where nothing lossless goes with it. How many packets
/// of each could be decoded, and how many of those were lossless. None without FFmpeg.
fn compare(streams: &[(String, Vec<Vec<u8>>)]) -> Option<Vec<(usize, usize)>> {
    let tracks: Vec<_> = streams.iter().map(|(_, packets)| ffmpeg::Track { codec: "A_DTS", private: vec![], rate: 48_000, channels: 2, packets }).collect();
    let theirs = ffmpeg::packets(&["-flags", "+bitexact"], &tracks)?;
    Some(streams.iter().zip(theirs).map(|((what, packets), theirs)| same(packets, &theirs, what)).collect())
}

fn same(packets: &[Vec<u8>], theirs: &Theirs, what: &str) -> (usize, usize) {
    let (mut good, mut lossless) = (0, 0);
    let mut d = Decoder::new();
    for (n, p) in packets.iter().enumerate() {
        let mut out = Vec::new();
        let mut got = d.decode(p, &mut out);
        if let Err(Error::Waiting) = got {
            // Only the core: in FFmpeg's format, as there is no other.
            let mask = d.core.speakers(&Header::read(p).unwrap()).unwrap().iter().fold(0, |m, s| m | 1 << s);
            d.format = Some(Format { rate: theirs.rate, bits: 24, channels: speaker::channels(mask) });
            d.reset();
            got = d.decode(p, &mut out);
        }
        let (g, samples) = match (got, theirs.packet(n)) {
            (Ok(g), Some(samples)) => (g, samples),
            (Err(_), None) => continue,
            (got, samples) => panic!("{what}, packet {n}: {:?}, but FFmpeg makes {:?} samples", got.map(|g| g.samples), samples.map(<[i32]>::len)),
        };
        let f = d.format().unwrap();
        let c = f.channels();
        assert_eq!((f.rate, f.chmap(), g.samples * c, out.len()), (theirs.rate, theirs.chmap.clone(), out.len(), samples.len()), "{what}, packet {n}");
        if let Some(at) = out.iter().zip(samples).position(|(a, b)| a != b) {
            if std::env::var("BARFOO_DTS_ROUND").is_ok() {
                println!("ours {:x?}\ntheirs {:x?}", out[at % c..].iter().step_by(c).take(40).collect::<Vec<_>>(), samples[at % c..].iter().step_by(c).take(40).collect::<Vec<_>>());
            }
            let wrong = out.iter().zip(samples).filter(|(a, b)| a != b).count();
            panic!("{what}, packet {n}: sample {} of channel {} is {:x} and not {:x}; {wrong} of {} are wrong, sound: {}", at / c, at % c, out[at], samples[at], out.len(), g.sound);
        }
        good += 1;
        lossless += usize::from(g.sound);
    }
    (good, lossless)
}

/// The DTS packets of a file.
pub fn packets(path: &str) -> Vec<Vec<u8>> {
    let demux = demux::open_reader(Reader::open(path).unwrap(), path.rsplit('.').next().unwrap(), Want::Audio).unwrap();
    let stream = demux.info().streams.iter().position(|s| s.params.codec == Some(Codec::Dts)).expect("a DTS stream");
    let mut input = Input::new(demux, stream);
    let (mut all, mut p) = (vec![], demux::Packet::default());
    while input.read(&mut p).unwrap() {
        all.push(p.data.clone());
    }
    all
}

/// Files of one's own, whose paths are in `BARFOO_DTS_FILES`, separated as in `PATH`.
#[test]
#[ignore = "needs files"]
fn files_as_ffmpeg() {
    for path in std::env::split_paths(&std::env::var_os("BARFOO_DTS_FILES").unwrap()) {
        let path = path.to_str().unwrap();
        let stream = [(path.to_string(), packets(path))];
        let (good, lossless) = compare(&stream).expect("FFmpeg")[0];
        println!("{path}: {} packets, {good} decoded, {lossless} lossless", stream[0].1.len());
    }
}

/// Channels whose speakers don't exist are damage, and not a format with nothing in it.
#[test]
fn channels_without_a_speaker() {
    let l = Lossless { core: None, sets: vec![(3 << 28, 3)], rate: 48_000, two_bands: false, pcm_bits: 24, storage_bits: 24, samples: 9, speakers: true, other: false };
    let mut d = Decoder::new();
    for packet in lossless_stream(&mut Rng(5), &l, 3) {
        assert_eq!(d.decode(&packet, &mut Vec::new()), Err(Error::Damaged("channels without a speaker")));
        assert_eq!(d.format(), None);
    }
    for packet in for_a_file(1, 20) {
        let mut out = Vec::new();
        assert_eq!(d.decode(&packet, &mut out).map(|g| g.samples), Ok(512));
        assert_eq!((d.format().unwrap().channels(), out.len()), (8, 8 * 512));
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
    let mut streams = vec![];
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
        streams.push((format!("round {r}, {k:?}"), packets));
    });
    assert!(compare(&streams).is_none_or(|all| all.iter().all(|(good, _)| *good == 6)));
}

#[test]
fn random_lossless_as_ffmpeg() {
    let mut streams = vec![];
    round("lossless", 0..600, |rng, r| {
        let l = Lossless::random(rng);
        streams.push((format!("round {r}, {l:?}"), lossless_stream(rng, &l, 6)));
    });
    assert!(compare(&streams).is_none_or(|all| all.iter().all(|n| *n == (6, 6))));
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
