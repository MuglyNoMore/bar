//! How many samples a packet holds, told by its codec's first bytes without decoding it. Matroska rounds its times and Ogg gives
//! only one for a page: with these numbers both come out to the sample.

use super::frames::{ac3, adts, mpeg};
use super::{Codec, Params};

/// In a stream with a clock of `Params::rate`.
#[derive(Clone, Debug)]
pub struct Samples {
    how: How,
    rate: u32,
}

#[derive(Clone, Debug)]
enum How {
    Unknown,
    /// Every packet the same.
    Each(u32),
    /// PCM: bytes for a sample of all channels.
    Bytes(usize),
    Mpeg,
    Ac3 { enhanced: bool },
    /// Frames with headers of their own, or one frame of so many samples.
    Adts,
    Dts,
    /// MLP and TrueHD: samples in an access unit.
    Units(u32),
    Opus,
    Vorbis(Vorbis),
    Flac { variable: bool },
    Alac(u32),
    WavPack,
}

impl Samples {
    pub fn new(p: &Params) -> Self {
        let how = match p.codec {
            Some(Codec::Mp2 | Codec::Mp3 | Codec::Other("mp1")) => How::Mpeg,
            Some(Codec::Ac3) => How::Ac3 { enhanced: false },
            Some(Codec::Eac3) => How::Ac3 { enhanced: true },
            Some(Codec::Aac) => match Aac::parse(&p.extra) {
                Some(a) => How::Each((u64::from(a.frame) * u64::from(p.rate) / u64::from(a.core.max(1))) as u32),
                None => How::Adts,
            },
            Some(Codec::Dts) => How::Dts,
            Some(Codec::Mlp | Codec::TrueHd) => How::Units(40 * (p.rate / 44_100)),
            Some(Codec::Opus) => How::Opus,
            Some(Codec::Vorbis) => Vorbis::new(&p.extra).map_or(How::Unknown, How::Vorbis),
            Some(Codec::Flac) => How::Flac { variable: false },
            Some(Codec::Alac) => alac(&p.extra).map_or(How::Unknown, |a| How::Alac(a.frame)),
            Some(Codec::Tta) => How::Each((u64::from(p.rate) * 256 / 245) as u32),
            Some(Codec::WavPack) => How::WavPack,
            Some(Codec::Pcm(s)) if p.channels > 0 => How::Bytes(usize::from(s.bits.max(8)) / 8 * usize::from(p.channels)),
            Some(Codec::Other("pcm_alaw" | "pcm_mulaw")) if p.channels > 0 => How::Bytes(p.channels.into()),
            Some(Codec::Speex) => speex(&p.extra).map_or(How::Unknown, |s| How::Each(s.frame)),
            _ => How::Unknown,
        };
        Samples { how, rate: p.rate }
    }

    /// So many in every packet. 0: it isn't known.
    pub fn each(n: u32) -> Self {
        Samples { how: if n > 0 { How::Each(n) } else { How::Unknown }, rate: 0 }
    }

    /// Can they be told at all?
    pub fn known(&self) -> bool {
        !matches!(self.how, How::Unknown)
    }

    /// What comes next doesn't follow on from what came before.
    pub fn reset(&mut self) {
        if let How::Vorbis(v) = &mut self.how {
            v.before = 0;
        }
    }

    /// Samples of each channel that come out for this packet, the next of its stream. 0 when it doesn't say, or for a first
    /// packet of Vorbis, from which nothing comes.
    pub fn of(&mut self, b: &[u8]) -> u32 {
        let rate = self.rate;
        match &mut self.how {
            How::Unknown => 0,
            How::Each(n) => *n,
            How::Bytes(n) => (b.len() / *n) as u32,
            How::Mpeg => frames(b, |b| mpeg::Header::parse(b).map(|h| (h.len, h.samples))),
            How::Ac3 { .. } => frames(b, |b| ac3::Header::parse(b).map(|h| (h.len, if h.dependent { 0 } else { h.samples }))),
            How::Adts => frames(b, |b| adts::Header::parse(b).map(|h| (h.len, h.samples))),
            How::Dts => core(b).map_or(0, |(n, own)| (u64::from(n) * u64::from(rate) / u64::from(own)) as u32),
            How::Units(n) => {
                let unit = *n;
                frames(b, |b| Some((usize::from(u16::from_be_bytes(*b.first_chunk()?) & 0xfff) * 2, unit)).filter(|u| u.0 >= 4))
            }
            How::Opus => opus(b),
            How::Vorbis(v) => v.of(b),
            How::Flac { variable } => {
                *variable = b.get(1).is_some_and(|b| b & 1 == 1);
                flac(b).unwrap_or(0)
            }
            How::Alac(n) => match b.get(..7) {
                // A frame with a length of its own, which only the last one should have.
                Some(b) if b[2] & 0x10 != 0 => (b[2..].iter().fold(0u64, |v, b| v << 8 | u64::from(*b)) >> 1) as u32,
                _ => *n,
            },
            How::WavPack => b.get(20..24).map_or(0, |n| u32::from_le_bytes(n.try_into().unwrap())),
        }
    }

    /// Every packet begins at a multiple of this many samples from where the first one does. `first`: what `of` said of that.
    /// 0 when nothing can be said.
    pub fn step(&self, first: u32) -> u32 {
        match &self.how {
            How::Unknown | How::Flac { variable: true } => 0,
            How::Ac3 { enhanced: true } => 256,
            // 2.5 ms.
            How::Opus => 120,
            How::Vorbis(v) => v.step(),
            _ => first,
        }
    }

    /// The most a usual packet has, when the first had so many.
    pub fn longest(&self, first: u32) -> u32 {
        if let How::Vorbis(v) = &self.how { v.blocks[1] / 2 } else { first }
    }
}

/// What a packet usually has with codecs that have a header for it. Else a tenth of a second.
pub fn usual(p: &Params) -> u32 {
    match p.codec {
        Some(Codec::Opus) => 960,
        Some(Codec::Flac) => p.extra.get(2..4).map_or(4096, |b| u32::from(b[0]) << 8 | u32::from(b[1])),
        Some(Codec::Speex) => speex(&p.extra).map_or(320, |s| s.frame),
        _ => p.rate / 10,
    }
}

/// The samples of whole frames in a row. `one`: a frame's length and samples.
fn frames(mut b: &[u8], one: impl Fn(&[u8]) -> Option<(usize, u32)>) -> u32 {
    let mut sum = 0u32;
    while let Some((len, n)) = one(b) {
        sum = sum.saturating_add(n);
        b = b.get(len.max(1)..).unwrap_or_default();
    }
    sum
}

/// Samples in a DTS core's frame, and its rate (ETSI TS 102 114, 5.3.1).
fn core(b: &[u8]) -> Option<(u32, u32)> {
    const RATES: [u32; 16] = [0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 0, 0];
    let b: &[u8; 9] = b.first_chunk()?;
    let rate = RATES[usize::from(b[8] >> 2 & 15)];
    (b.starts_with(&[0x7f, 0xfe, 0x80, 0x01]) && rate > 0).then(|| (32 * ((u32::from(b[4] & 1) << 6 | u32::from(b[5] >> 2)) + 1), rate))
}

/// A packet's length at 48 kHz, by its first byte or two (RFC 6716, 3.1).
fn opus(b: &[u8]) -> u32 {
    let Some(&toc) = b.first() else { return 0 };
    let one = match toc >> 3 {
        c @ 0..=11 => [480, 960, 1920, 2880][usize::from(c & 3)],
        c @ 12..=15 => 480 << (c & 1),
        c => 120 << (c & 3),
    };
    let n = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => b.get(1).map_or(0, |n| u32::from(n & 63)),
    };
    // Longer ones than 120 ms aren't allowed.
    Some(one * n).filter(|n| *n <= 5760).unwrap_or(0)
}

/// The size of a FLAC frame's block (RFC 9639, 9.1).
fn flac(b: &[u8]) -> Option<u32> {
    let (first, code) = (*b.get(4)?, b.get(2)? >> 4);
    if b[0] != 0xff || b[1] & 0xfe != 0xf8 {
        return None;
    }
    // The frame's number is coded like a character of UTF-8.
    let at = 4 + match first.leading_ones() { 0 => 1, n @ 2..=7 => n as usize, _ => return None };
    Some(match code {
        0 => return None,
        1 => 192,
        2..=5 => 576 << (code - 2),
        6 => u32::from(*b.get(at)?) + 1,
        7 => u32::from(u16::from_be_bytes(*b.get(at..)?.first_chunk()?)) + 1,
        _ => 256 << (code - 8),
    })
}

/// What Vorbis' headers say of its packets' lengths.
#[derive(Clone, Debug)]
pub struct Vorbis {
    /// The short and the long block.
    blocks: [u32; 2],
    /// Which modes are long, a bit for each, and the bits a mode's number takes.
    long: u64,
    bits: u32,
    /// The block before.
    before: u32,
}

impl Vorbis {
    /// From the three headers in Xiph's lacing.
    pub fn new(extra: &[u8]) -> Option<Self> {
        let [id, _, setup] = headers(extra)?;
        Self::parse(id, setup)
    }

    /// The modes stand at the end of the setup header, whose other parts can't be passed over without reading all of them. So
    /// this goes backwards: a mode is 41 bits, 32 of them 0, and their number stands before the first.
    pub fn parse(id: &[u8], setup: &[u8]) -> Option<Self> {
        let sizes = *id.get(28)?;
        let blocks = [1 << (sizes & 15), 1 << (sizes >> 4)];
        if !id.starts_with(b"\x01vorbis") || !setup.starts_with(b"\x05vorbis") || !(6..=13).contains(&(sizes & 15)) || !(sizes & 15..=13).contains(&(sizes >> 4)) {
            return None;
        }
        // The lowest bit of a byte comes first.
        let bits = |at: usize, n: usize| (at..at + n).rev().fold(0u32, |v, i| v << 1 | u32::from(setup[i / 8] >> (i % 8) & 1));
        let last = setup.iter().rposition(|b| *b != 0)?;
        let mut at = 8 * last + 7 - setup[last].leading_zeros() as usize;
        let (mut long, mut found) = (0u64, None);
        for n in 1..=64u32 {
            // Where the packet's kind and name end.
            let Some(from) = at.checked_sub(41).filter(|a| *a >= 56 + 6) else { break };
            at = from;
            if bits(at + 1, 32) != 0 || bits(at + 33, 8) > 63 {
                break;
            }
            long = long << 1 | u64::from(bits(at, 1));
            // Zeros in a mode before look like a number, too: the last that fits is it.
            if bits(at - 6, 6) + 1 == n {
                found = Some((n, long));
            }
        }
        let (n, long) = found?;
        Some(Vorbis { blocks, long, bits: 32 - (n - 1).leading_zeros(), before: 0 })
    }

    fn of(&mut self, b: &[u8]) -> u32 {
        // Headers can come again in the middle, and hold no sound.
        let Some(&first) = b.first().filter(|b| *b & 1 == 0) else { return 0 };
        let mode = u32::from(first >> 1) & ((1 << self.bits) - 1);
        let now = self.blocks[(self.long >> mode & 1) as usize];
        let before = std::mem::replace(&mut self.before, now);
        if before == 0 { 0 } else { (before + now) / 4 }
    }

    fn step(&self) -> u32 {
        self.blocks[0] / if self.blocks[1] > self.blocks[0] { 4 } else { 2 }
    }
}

/// The three packets that `Params::extra` holds for Vorbis.
pub fn headers(extra: &[u8]) -> Option<[&[u8]; 3]> {
    let mut b = extra.strip_prefix(&[2])?;
    let mut lengths = [0usize; 2];
    for l in &mut lengths {
        loop {
            let (first, rest) = b.split_first()?;
            (*l, b) = (*l + usize::from(*first), rest);
            if *first < 255 {
                break;
            }
        }
    }
    let (a, rest) = b.split_at_checked(lengths[0])?;
    let (c, d) = rest.split_at_checked(lengths[1])?;
    Some([a, c, d])
}

/// The other way round.
pub fn laced(headers: [&[u8]; 3]) -> Vec<u8> {
    let mut extra = vec![2];
    for h in &headers[..2] {
        extra.extend(std::iter::repeat_n(255, h.len() / 255));
        extra.push((h.len() % 255) as u8);
    }
    extra.extend(headers.concat());
    extra
}

/// What an AudioSpecificConfig says (ISO 14496-3, 1.6.2.1 and 4.4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aac {
    /// The rate of the coded part, and the one that is heard: SBR doubles it.
    pub core: u32,
    pub rate: u32,
    /// 0 when a list of elements in the config or in the stream has them.
    pub channels: u16,
    /// Samples in a frame at the core's rate.
    pub frame: u32,
}

impl Aac {
    pub fn parse(extra: &[u8]) -> Option<Aac> {
        const RATES: [u32; 13] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350];
        let mut at = 0;
        let mut get = |n: usize| {
            let v = (at..at + n).try_fold(0u32, |v, i| Some(v << 1 | u32::from(extra.get(i / 8)? >> (7 - i % 8) & 1)));
            at += n;
            v
        };
        let object = |get: &mut dyn FnMut(usize) -> Option<u32>| match get(5)? { 31 => Some(32 + get(6)?), n => Some(n) };
        let rate = |get: &mut dyn FnMut(usize) -> Option<u32>| match get(4)? { 15 => get(24), n => RATES.get(n as usize).copied() };
        let mut kind = object(&mut get)?;
        let core = rate(&mut get).filter(|r| *r > 0)?;
        let config = get(4)? as usize;
        let mut heard = core;
        if matches!(kind, 5 | 29) {
            heard = rate(&mut get)?;
            kind = object(&mut get)?;
        }
        // SBR can also be told at the end, for decoders that know it.
        let short = get(1).unwrap_or(0) == 1;
        if heard == core && matches!(kind, 1..=4) && config != 0 {
            if get(1) == Some(1) {
                get(14);
            }
            get(1);
            if get(11) == Some(0x2b7) && object(&mut get) == Some(5) && get(1) == Some(1) {
                heard = rate(&mut get).unwrap_or(core);
            }
        }
        let channels = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8, 0][config];
        let frame = match (kind, short) { (23 | 39, false) => 512, (23 | 39, true) => 480, (_, false) => 1024, (_, true) => 960 };
        Some(Aac { core, rate: heard, channels, frame })
    }
}

/// Rate, channels and bits by FLAC's stream info (RFC 9639, 8.2).
pub fn flac_info(info: &[u8]) -> Option<(u32, u16, u8)> {
    let packed = u32::from_be_bytes(*info.get(10..)?.first_chunk()?);
    (packed >> 12 > 0).then_some((packed >> 12, (packed >> 9 & 7) as u16 + 1, (packed >> 4 & 31) as u8 + 1))
}

/// The speakers that comments name in a FLAC file's head. 0: none.
pub fn flac_mask(head: &[u8]) -> u64 {
    let mut b = head.strip_prefix(b"fLaC").unwrap_or_default();
    while let Some((h, rest)) = b.split_first_chunk::<4>() {
        let Some((body, next)) = rest.split_at_checked(u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize) else { break };
        if h[0] & 127 == 4 {
            let Ok((_, fields, _)) = crate::flac::metadata_edit::comment_fields(body, 4096) else { break };
            let mask = fields.iter().filter_map(|f| std::str::from_utf8(f).ok()?.split_once('=')).find(|f| f.0.eq_ignore_ascii_case("WAVEFORMATEXTENSIBLE_CHANNEL_MASK"));
            return mask.and_then(|(_, v)| u64::from_str_radix(v.trim_start_matches("0x").trim_start_matches("0X"), 16).ok()).unwrap_or(0);
        }
        b = next;
    }
    0
}

/// What ALAC's config says, which may be the end of a longer cookie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alac {
    pub frame: u32,
    pub bits: u8,
    pub channels: u16,
    pub rate: u32,
}

pub fn alac(extra: &[u8]) -> Option<Alac> {
    // In the longer form, sizes and names stand before it.
    let mut b = extra;
    while let Some(b"frma" | b"alac") = b.get(4..8) {
        b = b.get(12..)?;
    }
    let b: &[u8; 24] = b.first_chunk()?;
    let long = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    Some(Alac { frame: long(0), bits: b[5], channels: b[9].into(), rate: long(20) })
}

/// What Speex's header packet says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speex {
    pub rate: u32,
    pub channels: u16,
    /// Samples in a packet.
    pub frame: u32,
    /// Header packets after the comments.
    pub more: u32,
}

pub fn speex(b: &[u8]) -> Option<Speex> {
    let b: &[u8; 80] = b.first_chunk()?;
    let long = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (rate, channels, size, many) = (long(36), long(48), long(56), long(64).max(1));
    let sound = b.starts_with(b"Speex   ") && (1..=192_000).contains(&rate) && (1..=2).contains(&channels) && (1..=1280).contains(&size) && many <= 64;
    sound.then(|| Speex { rate, channels: channels as u16, frame: size * many, more: long(68) })
}
