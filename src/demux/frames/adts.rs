//! AAC's ADTS frames (ISO 13818-7, 14496-3).

use super::{Bits, Frame, Head, Kind};

const RATES: [u32; 13] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350];

/// What a frame's seven bytes say. With HE-AAC rate and channels are the core's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub len: usize,
    pub rate: u32,
    /// 0: a program config element in the frame says it. 7 stands for 7.1.
    pub config: u8,
    pub samples: u32,
}

impl Header {
    pub fn parse(b: &[u8]) -> Option<Header> {
        let b: &[u8; 7] = b.first_chunk()?;
        if b[0] != 0xff || b[1] & 0xf6 != 0xf0 {
            return None;
        }
        let len = usize::from(b[3] & 3) << 11 | usize::from(b[4]) << 3 | usize::from(b[5] >> 5);
        let rate = *RATES.get(usize::from(b[2] >> 2 & 15))?;
        (len > 7).then_some(Header { len, rate, config: (b[2] & 1) << 2 | b[3] >> 6, samples: 1024 * (u32::from(b[6] & 3) + 1) })
    }
}

/// How many channels the frame has by its header, or by the program config element it begins with. FFmpeg writes that into a
/// stream's first frame only.
pub fn channels(b: &[u8]) -> Option<u16> {
    let h = Header::parse(b)?;
    if h.config > 0 {
        return Some([0, 1, 2, 3, 4, 5, 6, 8][usize::from(h.config)]);
    }
    // A checksum follows the header, after the places of further blocks.
    let begin = if b[1] & 1 == 1 { 7 } else { 9 + 2 * usize::from(b[6] & 3) };
    let mut b = Bits { data: b.get(begin..h.len.min(b.len()))?, at: 0 };
    if b.get(3) != 5 {
        return None;
    }
    // Its number, the profile and the rate.
    b.skip(4 + 2 + 4);
    let elements = b.get(4) + b.get(4) + b.get(4);
    let lfe = b.get(2);
    b.skip(3 + 4);
    // How to mix it down.
    for bits in [4, 4, 3] {
        if b.flag() {
            b.skip(bits);
        }
    }
    let mut n = lfe;
    for _ in 0..elements {
        n += 1 + b.get(1);
        b.skip(4);
    }
    (n > 0 && !b.over()).then_some(n as u16)
}

pub struct Adts;

impl Kind for Adts {
    fn head(&self, b: &[u8]) -> Head {
        if b.len() < 7 {
            return Head::Short;
        }
        match Header::parse(b) {
            Some(h) => Head::Frame(Frame { len: h.len, samples: h.samples, joins: false, same: u32::from_be_bytes([b[1], b[2], b[3] & 0xc0, 0]) }),
            None => Head::No,
        }
    }
}
