//! What only a stream's first packets say of it. MP4's own fields are of little use: they say two channels of all AC-3, E-AC-3
//! and TrueHD, and no rate of the last.

use super::super::frames::{ac3, mpeg};
use super::super::{self as demux, Codec, Params};
use crate::avcodec::{Decoder, Got};
use anyhow::Result;

/// Where to stop looking. TrueHD has a header in one of 128 packets at least.
const PACKETS: usize = 8;
const UNITS: usize = 256;

/// Corrects `p` by what the packets say that `next` gives. `hides`: AAC may be more than its configuration says.
pub fn learn(p: &mut Params, clock: u32, hides: bool, mut next: impl FnMut(&mut Vec<u8>) -> Result<bool>) -> Result<()> {
    let Some(codec) = p.codec else { return Ok(()) };
    let mut data = Vec::new();
    match codec {
        Codec::Ac3 | Codec::Eac3 => {
            for _ in 0..PACKETS {
                if !next(&mut data)? {
                    break;
                }
                if let Some((h, mask)) = ac3_speakers(&data) {
                    p.codec = Some(if h.enhanced { Codec::Eac3 } else { Codec::Ac3 });
                    (p.rate, p.channels, p.mask) = (h.rate, mask.count_ones() as u16, mask);
                    break;
                }
            }
        }
        Codec::Mp3 | Codec::Mp2 => {
            for _ in 0..PACKETS {
                if !next(&mut data)? {
                    break;
                }
                // The frames of old QuickTime files don't begin with the samples.
                let whole = |d: &[u8]| mpeg::Header::parse(d).filter(|h| d.len() <= h.len + 4 || mpeg::Header::parse(&d[h.len..]).is_some_and(|n| n.rate == h.rate));
                if let Some(h) = (0..data.len().min(4096)).find_map(|at| whole(&data[at..])) {
                    p.codec = Some(if h.layer == 3 { Codec::Mp3 } else { Codec::Mp2 });
                    (p.rate, p.channels) = (h.rate, if h.mono { 1 } else { 2 });
                    p.mask = usual(p.channels);
                    break;
                }
            }
        }
        Codec::TrueHd | Codec::Mlp => {
            let mut d = crate::mlp::Decoder::new();
            let mut out = Vec::new();
            for _ in 0..UNITS {
                if !next(&mut data)? {
                    break;
                }
                out.clear();
                let _ = d.decode(&data, &mut out);
                if let Some(f) = d.format() {
                    p.codec = Some(if f.truehd { Codec::TrueHd } else { Codec::Mlp });
                    (p.rate, p.bits, p.channels, p.mask) = (f.rate, f.bits, f.channels() as u16, speakers(&f.chmap()));
                    break;
                }
            }
        }
        Codec::Dts => {
            let mut d = crate::dts::Decoder::new();
            let (mut out, mut held) = (Vec::new(), Vec::new());
            for _ in 0..PACKETS {
                if !next(&mut data)? {
                    break;
                }
                out.clear();
                if d.decode(&data, &mut out).is_ok() {
                    if let Some(f) = d.format() {
                        p.dts = demux::Dts::Lossless;
                        (p.rate, p.bits, p.channels, p.mask) = (f.rate, f.bits as u8, f.channels() as u16, speakers(&f.chmap()));
                        return Ok(());
                    }
                }
                held.push(std::mem::take(&mut data));
            }
            if p.dts == demux::Dts::Lossless {
                p.dts = demux::Dts::HighRes;
            }
            decoded(p, clock, held.iter());
        }
        Codec::Aac if hides || p.rate == 0 || p.channels == 0 => {
            let mut held = Vec::new();
            for _ in 0..PACKETS / 2 {
                if !next(&mut data)? {
                    break;
                }
                held.push(std::mem::take(&mut data));
            }
            decoded(p, clock, held.iter());
        }
        Codec::Vorbis if p.extra.len() > 3 => {
            // Two lengths in Xiph's way, then the first header.
            let at = 3 + p.extra[1..].iter().take_while(|b| **b == 255).count();
            let at = at + p.extra.get(at - 1..).unwrap_or_default().iter().take_while(|b| **b == 255).count();
            if let Some([1, b'v', b'o', b'r', b'b', b'i', b's', _, _, _, _, channels, a, b, c, d]) = p.extra.get(at..at + 16) {
                (p.rate, p.channels) = (u32::from_le_bytes([*a, *b, *c, *d]), u16::from(*channels));
                const MASKS: [u64; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];
                p.mask = MASKS.get(usize::from(p.channels).wrapping_sub(1)).copied().unwrap_or(0);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Rate and channels of what comes out of libavcodec.
fn decoded<'a>(p: &mut Params, clock: u32, packets: impl Iterator<Item = &'a Vec<u8>>) {
    let Ok(mut d) = Decoder::open(p, clock, None) else { return };
    let (mut rate, mut channels, mut mask) = (0, 0, 0);
    for data in packets {
        d.send_data(data, None);
        loop {
            match d.receive() {
                Got::Frame(a) => (rate, channels, mask) = (a.rate, a.channels as u16, a.mask()),
                Got::More | Got::End | Got::Failed(_) => break,
            }
        }
    }
    if rate > 0 && channels > 0 {
        (p.rate, p.channels, p.mask) = (rate, channels, mask);
    }
}

/// One or two channels are where one thinks.
fn usual(channels: u16) -> u64 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        _ => 0,
    }
}

/// FFmpeg's channel ids as a set, if they are in its order.
fn speakers(ids: &[i32]) -> u64 {
    let mut mask = 0u64;
    for id in ids {
        if !(0..64).contains(id) || mask >> id != 0 {
            return 0;
        }
        mask |= 1 << id;
    }
    mask
}

/// The first frame's header in a packet, and the speakers of it and of the dependent substreams behind it (ETSI TS 102 366,
/// tables 4.3 and E.1.4). Surrounds are at the sides, as FFmpeg has them.
pub fn ac3_speakers(d: &[u8]) -> Option<(ac3::Header, u64)> {
    let first = ac3::Header::parse(d)?;
    const MODES: [u64; 8] = [0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607];
    let mode = if first.enhanced { d[4] >> 1 & 7 } else { d[6] >> 5 };
    let mut mask = MODES[usize::from(mode)] | if first.lfe { 0x8 } else { 0 };
    let mut at = first.len;
    while let Some(d) = d.get(at..) {
        let Some(h) = ac3::Header::parse(d).filter(|h| h.dependent) else { break };
        at += h.len;
        if d[2] >> 6 != 1 {
            // Another programme.
            continue;
        }
        let bit = |n: usize| d.get(n / 8).is_some_and(|b| b >> (7 - n % 8) & 1 == 1);
        // Up to the dialogue level: the sync word, 29 bits. Then the compression, for both of two single channels.
        let mode = d[4] >> 1 & 7;
        let mut at = 50;
        for _ in 0..if mode == 0 { 2 } else { 1 } {
            at += if bit(at) { 9 } else { 1 } + 5;
        }
        at -= 5;
        if !bit(at) {
            // libavcodec then leaves its channels out.
            continue;
        }
        const MAP: [u64; 16] = [0x1, 0x4, 0x2, 0x200, 0x400, 0xc0, 0x30, 0x100, 0x800, 0x6_0000_0000, 0x1_8000_0000, 0x5000, 0x2000, 0x2_8000, 0x8_0000_0000, 0x8];
        for (n, speakers) in MAP.iter().enumerate() {
            if bit(at + 1 + n) {
                mask |= speakers;
            }
        }
    }
    Some((first, mask))
}
