//! MPEG audio's frames, layers I to III (ISO 11172-3 and 13818-3, and MPEG 2.5).

use super::{Frame, Head, Kind};

/// What a frame's four bytes say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// 1, 2 or 3.
    pub layer: u8,
    /// MPEG 2 or 2.5: half the samples.
    pub low: bool,
    pub rate: u32,
    pub kbps: u32,
    pub mono: bool,
    pub len: usize,
    pub samples: u32,
}

const KBPS: [[u16; 15]; 5] = [
    [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];

impl Header {
    pub fn parse(b: &[u8]) -> Option<Header> {
        let b: &[u8; 4] = b.first_chunk()?;
        let (version, layer, bitrate, rate) = (b[1] >> 3 & 3, 4 - (b[1] >> 1 & 3), b[2] >> 4, b[2] >> 2 & 3);
        // Free format (bitrate 0) has no length of its own.
        if b[0] != 0xff || b[1] & 0xe0 != 0xe0 || version == 1 || layer == 4 || matches!(bitrate, 0 | 15) || rate == 3 {
            return None;
        }
        let low = version != 3;
        let table = match (low, layer) {
            (false, l) => usize::from(l) - 1,
            (true, 1) => 3,
            (true, _) => 4,
        };
        let kbps = u32::from(KBPS[table][usize::from(bitrate)]);
        let rate = [44_100, 48_000, 32_000][usize::from(rate)] >> [2, 0, 1, 0][usize::from(version)];
        let padding = u32::from(b[2] >> 1 & 1);
        let (len, samples) = match layer {
            1 => ((12_000 * kbps / rate + padding) * 4, 384),
            3 if low => (72_000 * kbps / rate + padding, 576),
            _ => (144_000 * kbps / rate + padding, 1152),
        };
        Some(Header { layer, low, rate, kbps, mono: b[3] >> 6 == 3, len: len as usize, samples })
    }

    /// Version, layer and rate stay the same in all of a stream's frames; the rates of each version are its own.
    pub fn same_stream(&self, other: &Header) -> bool {
        (self.layer, self.rate) == (other.layer, other.rate)
    }

    /// Where a Xing or Info header begins in a layer III frame.
    pub fn xing(&self) -> usize {
        4 + match (self.low, self.mono) {
            (false, false) => 32,
            (true, true) => 9,
            _ => 17,
        }
    }
}

pub struct Mpeg;

impl Kind for Mpeg {
    fn head(&self, b: &[u8]) -> Head {
        if b.len() < 4 {
            return Head::Short;
        }
        match Header::parse(b) {
            // Version, layer and rate don't change within a stream.
            Some(h) => Head::Frame(Frame { len: h.len, samples: h.samples, joins: false, same: u32::from_be_bytes([b[0], b[1], b[2], 0]) & 0xfffe_0c00 }),
            None => Head::No,
        }
    }
}
