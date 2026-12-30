//! AC-3's and E-AC-3's frames (ETSI TS 102 366).

use super::{Bits, Frame, Head, Kind};

const KBPS: [u16; 19] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];

/// What a syncframe's first bytes say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub enhanced: bool,
    pub len: usize,
    pub rate: u32,
    pub samples: u32,
    /// Channels without those of dependent substreams.
    pub channels: u16,
    pub lfe: bool,
    /// Another substream than the first independent one: it goes with that one.
    pub dependent: bool,
}

impl Header {
    /// Seven bytes are enough.
    pub fn parse(b: &[u8]) -> Option<Header> {
        let b: &[u8; 7] = b.first_chunk()?;
        let bsid = b[5] >> 3;
        if b[0] != 0x0b || b[1] != 0x77 || bsid > 16 {
            return None;
        }
        const RATES: [u32; 3] = [48_000, 44_100, 32_000];
        let code = usize::from(b[4] >> 6);
        let count = |mode: u8| FULL[usize::from(mode)].count_ones() as u16;
        if bsid > 10 {
            let kind = b[2] >> 6;
            let (rate, blocks) = match (code, usize::from(b[4] >> 4 & 3)) {
                (3, 3) => return None,
                (3, low) => (RATES[low] / 2, 6),
                (c, n) => (RATES[c], [1, 2, 3, 6][n]),
            };
            let len = 2 * ((usize::from(b[2] & 7) << 8 | usize::from(b[3])) + 1);
            let lfe = b[4] & 1 == 1;
            let channels = count(b[4] >> 1 & 7) + u16::from(lfe);
            return (kind != 3 && len >= 8).then_some(Header { enhanced: true, len, rate, samples: blocks * 256, channels, lfe, dependent: kind == 1 || b[2] >> 3 & 7 != 0 });
        }
        let (rate, size) = (*RATES.get(code)?, usize::from(b[4] & 63));
        let kbps = u32::from(*KBPS.get(size / 2)?);
        let words = 96_000 * kbps / rate + u32::from(code == 1 && size & 1 == 1);
        let mode = b[6] >> 5;
        // Mix levels, which only some modes have, come before the LFE's bit.
        let skip = u8::from(mode & 1 == 1 && mode != 1) + u8::from(mode & 4 == 4) + u8::from(mode == 2);
        let lfe = b[6] >> (4 - 2 * skip) & 1 == 1;
        let halved = u32::from(bsid.max(8) - 8);
        Some(Header { enhanced: false, len: words as usize * 2, rate: rate >> halved, samples: 1536, channels: count(mode) + u16::from(lfe), lfe, dependent: false })
    }
}

/// The speakers of each arrangement in the 3 bits of `acmod`, as WAVEFORMATEXTENSIBLE's bits. Two programs of one channel
/// are left and right. The surrounds are those at the sides.
const FULL: [u64; 8] = [0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607];
const LFE: u64 = 0x8;

/// The places that a dependent substream can name (table E.1.4), the highest bit first: left, centre, right, the two surrounds,
/// those between left, centre and right, the pair behind, the one behind, above, the direct surrounds, the wide pair, the pair
/// above in front, the middle one there, the pair above behind, the second LFE, the LFE.
const PLACES: [u64; 16] =
    [0x1, 0x4, 0x2, 0x200, 0x400, 0xc0, 0x30, 0x100, 0x800, 3 << 33, 3 << 31, 0x5000, 0x2000, 0x28000, 1 << 35, LFE];

/// The channels a packet is decoded to and where they belong: those of its first substream, with what the dependent ones
/// that go with it add.
pub fn layout(packet: &[u8]) -> Option<(u16, u64)> {
    let first = Header::parse(packet)?;
    let mut mask = arrangement(packet, &first);
    let mut at = first.len;
    while let Some((b, h)) = packet.get(at..).and_then(|b| Some((b, Header::parse(b)?))).filter(|(_, h)| h.dependent) {
        // Another program's substreams follow.
        if b[2] >> 6 != 1 {
            break;
        }
        // Others aren't decoded.
        if (h.samples, h.rate) == (first.samples, first.rate) {
            let map = places(b);
            let more = (0..16).filter(|i| map >> (15 - i) & 1 == 1).fold(mask, |m, i| m | PLACES[i]);
            if more.count_ones() <= 16 {
                mask = more;
            }
        }
        at += h.len;
    }
    Some((mask.count_ones() as u16, mask))
}

fn arrangement(b: &[u8], h: &Header) -> u64 {
    let mode = if h.enhanced { b[4] >> 1 & 7 } else { b[6] >> 5 };
    FULL[usize::from(mode)] | if h.lfe { LFE } else { 0 }
}

/// A dependent substream's map of channels, 0 if it has none: then it only has other ones for places there are.
fn places(b: &[u8]) -> u32 {
    let mut b = Bits { data: b, at: 36 };
    let mode = b.get(3);
    b.skip(1 + 5);
    // The level of speech and compression, twice for two programs.
    for _ in 0..if mode == 0 { 2 } else { 1 } {
        b.skip(5);
        if b.flag() {
            b.skip(8);
        }
    }
    if b.flag() { b.get(16) } else { 0 }
}

/// Turns round what is stored in words of 16 bits with the low byte first.
pub fn turn(b: &mut [u8]) {
    b.as_chunks_mut::<2>().0.iter_mut().for_each(|w| w.swap(0, 1));
}

/// Where the first frame of a stream begins whose words have the low byte first. From there on it is for `turn`. None if `b`,
/// its beginning, has no two such frames in a row.
pub fn turned(b: &[u8]) -> Option<usize> {
    let head = |at: usize| {
        let mut h: [u8; 8] = *b.get(at..)?.first_chunk()?;
        turn(&mut h);
        Header::parse(&h)
    };
    (0..b.len()).filter(|&i| b[i..].starts_with(&[0x77, 0x0b])).find(|&i| head(i).is_some_and(|h| head(i + h.len).is_some_and(|n| n.rate == h.rate)))
}

pub struct Ac3;

impl Kind for Ac3 {
    const JOINS: bool = true;
    fn head(&self, b: &[u8]) -> Head {
        if b.len() < 7 {
            return Head::Short;
        }
        match Header::parse(b) {
            Some(h) => Head::Frame(Frame { len: h.len, samples: h.samples, joins: h.dependent, same: h.rate }),
            None => Head::No,
        }
    }
}
