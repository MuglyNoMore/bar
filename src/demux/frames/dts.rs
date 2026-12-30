//! DTS's frames (ETSI TS 102 114): a core, which may be stored in four ways, with the extension substreams behind it, or such
//! substreams alone.
//!
//! How long a core is by its header can't be relied on. On CDs its frames are as far apart as the PCM they stand for is long,
//! and the header may say less, or a few bytes more. So a frame ends where the next sync word is: at the place the header says,
//! else as far behind or before that as the last time, else at the first one that others follow.

use super::{Bits, Framer, Held, Packet};
use crate::demux::Dts;
use crate::dts::{crc16, exss, lossy, Decoder};
use std::borrow::Cow;

/// How a core is stored: in words of 16 bits or with 14 bits in each, the high byte first or the low one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Be16,
    Le16,
    Be14,
    Le14,
}

impl Form {
    /// What stands at the start of `b`, by its sync word and the six bits after it, which are the same in all but the last
    /// frame of a stream.
    fn of(b: &[u8]) -> Option<Form> {
        match b {
            [0x7f, 0xfe, 0x80, 0x01, 0xfc..=0xff, ..] => Some(Form::Be16),
            [0xfe, 0x7f, 0x01, 0x80, _, 0xfc..=0xff, ..] => Some(Form::Le16),
            [0x1f, 0xff, 0xe8, 0x00, 0x07, 0xf0..=0xff, ..] => Some(Form::Be14),
            [0xff, 0x1f, 0x00, 0xe8, 0xf0..=0xff, 0x07, ..] => Some(Form::Le14),
            _ => None,
        }
    }

    fn little(self) -> bool {
        matches!(self, Form::Le16 | Form::Le14)
    }

    fn packed(self) -> bool {
        matches!(self, Form::Be14 | Form::Le14)
    }
}

/// What a core's first bytes say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub form: Form,
    /// Bytes as they are stored, by the header.
    pub len: usize,
    pub rate: u32,
    pub samples: u32,
    /// The core's own, with the LFE.
    pub channels: u16,
    /// Where they belong, as WAVEFORMATEXTENSIBLE's bits. 0 for the rare arrangements of more than five.
    pub mask: u64,
    /// The extension within the core: 0 is XCH (a channel behind), 2 is X96 (twice the rate), 6 is XXCH.
    pub extension: Option<u8>,
    /// What stays the same in all of a stream's frames.
    same: u32,
}

/// The bytes that `Header::parse` takes, so that 14 bits of a word are enough, too.
const HEAD: usize = 16;

impl Header {
    pub fn parse(b: &[u8]) -> Option<Header> {
        const RATES: [u32; 16] = [0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 0, 0];
        const CHANNELS: [u16; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];
        const PLACES: [u64; 10] = [0x4, 0x3, 0x3, 0x3, 0x3, 0x7, 0x103, 0x107, 0x603, 0x607];
        let form = Form::of(b)?;
        let mut told = [0; HEAD];
        let mut bits = 0u128;
        for (to, w) in told.as_chunks_mut::<2>().0.iter_mut().zip(b.first_chunk::<HEAD>()?.as_chunks::<2>().0) {
            let w = if form.little() { u16::from_le_bytes(*w) } else { u16::from_be_bytes(*w) };
            bits = if form.packed() { bits << 14 | u128::from(w & 0x3fff) } else { bits << 16 | u128::from(w) };
            *to = w.to_be_bytes();
        }
        if form.packed() {
            told = (bits << 16).to_be_bytes();
        }
        let mut b = Bits { data: &told, at: 32 + 1 + 5 };
        b.skip(1);
        let blocks = b.get(7) + 1;
        let size = b.get(14) as usize + 1;
        let mode = b.get(6);
        let code = b.get(4);
        // The bitrate, a reserved bit, dynamic range, time stamps, auxiliary data, HDCD.
        b.skip(10);
        let id = b.get(3) as u8;
        let extended = b.flag();
        b.skip(1);
        let lfe = b.get(2);
        let rate = RATES[code as usize];
        if rate == 0 || blocks < 6 || size < 96 || lfe == 3 || mode > 15 {
            return None;
        }
        Some(Header {
            form,
            len: if form.packed() { (8 * size).div_ceil(14) * 2 } else { size },
            rate,
            samples: blocks * 32,
            channels: CHANNELS[mode as usize] + u16::from(lfe > 0),
            mask: PLACES.get(mode as usize).map_or(0, |m| m | if lfe > 0 { 8 } else { 0 }),
            extension: extended.then_some(id),
            same: blocks << 16 | mode << 8 | code << 1 | u32::from(lfe > 0),
        })
    }

    /// The packet with its core in words of 16 bits, the high byte first.
    fn plain<'a>(&self, packet: &'a [u8]) -> Cow<'a, [u8]> {
        if self.form == Form::Be16 {
            return packet.into();
        }
        let (mut out, mut held, mut bits) = (Vec::with_capacity(packet.len() + 8), 0u64, 0);
        for w in packet.as_chunks::<2>().0 {
            let w = if self.form.little() { u16::from_le_bytes(*w) } else { u16::from_be_bytes(*w) };
            let n = if self.form.packed() { 14 } else { 16 };
            (held, bits) = (held << n | u64::from(w) & ((1 << n) - 1), bits + n);
            if bits >= 32 {
                bits -= 32;
                out.extend(((held >> bits) as u32).to_be_bytes());
            }
        }
        out.extend(((held << (32 - bits)) as u32).to_be_bytes());
        out.into()
    }
}

/// An extension substream's own header, by its first bytes.
#[derive(Clone, Copy)]
struct Substream {
    index: u32,
    head: usize,
    len: usize,
}

impl Substream {
    fn parse(b: &[u8]) -> Option<Substream> {
        if !b.starts_with(&exss::SYNC.to_be_bytes()) || b.len() < 10 {
            return None;
        }
        let mut b = Bits { data: b, at: 40 };
        let index = b.get(2);
        let wide = 4 * b.get(1) as usize;
        let (head, len) = (b.get(8 + wide) as usize + 1, b.get(16 + wide) as usize + 1);
        (head >= 10 && len >= head).then_some(Substream { index, head, len })
    }

    /// Is the header's checksum right? None: `b` hasn't all of it.
    fn sound(self, b: &[u8]) -> Option<bool> {
        let told = b.get(5..self.head)?;
        Some(crc16(told) == 0)
    }
}

/// What a packet has beside its core.
pub fn kind(packet: &[u8]) -> Dts {
    match content(packet).map_or(0, |c| c.parts) {
        p if p & exss::XLL != 0 => Dts::Lossless,
        p if p & exss::LBR != 0 && Header::parse(packet).is_none() => Dts::Express,
        p if p & (exss::XBR | exss::XXCH | exss::X96) != 0 => Dts::HighRes,
        _ => Dts::Core,
    }
}

/// What the packet's first extension substream says it has.
fn content(packet: &[u8]) -> Option<exss::Content> {
    let core = Header::parse(packet).filter(|h| h.form == Form::Be16).map_or(0, |h| h.len.next_multiple_of(4));
    exss::content(packet.get(core..)?).filter(|_| packet[core..].starts_with(&exss::SYNC.to_be_bytes()))
}

/// The rate, channels, their places (0: not known) and bits (0: lossy) that a packet is decoded to. It is decoded to find out,
/// as headers name extensions that aren't there; where it can't be, they are all there is. The rate isn't always what
/// `Packet::frames` counts in: that is `clock`.
pub fn format(packet: &[u8]) -> Option<(u32, u16, u64, u8)> {
    let places = |ids: &[i32]| (ids.len() as u16, ids.iter().fold(0, |m, id| m | 1 << id));
    let (core, more) = (Header::parse(packet), content(packet));
    match (core, more) {
        (_, more) if more.is_some_and(|c| c.parts & exss::XLL != 0) => {
            let mut d = Decoder::new();
            let _ = d.decode(packet, &mut Vec::new());
            match (d.format(), more) {
                (Some(f), _) => {
                    let (channels, mask) = places(&f.chmap());
                    Some((f.rate, channels, mask, f.bits as u8))
                }
                (_, Some(c)) if c.rate > 0 => Some((c.rate, c.channels as u16, 0, if c.bits > 16 { 24 } else { 16 })),
                _ => None,
            }
        }
        (None, Some(c)) if c.rate > 0 && c.parts != 0 => Some((express(packet, &c).map_or(c.rate, |(rate, _)| rate), c.channels as u16, 0, 0)),
        (Some(h), _) => Some(match lossy(&h.plain(packet)) {
            Some((rate, ids)) => {
                let (channels, mask) = places(&ids);
                (rate, channels, mask, 0)
            }
            None => (h.rate, h.channels, h.mask, 0),
        }),
        _ => None,
    }
}

/// How many samples a second `Packet::frames` counts: the core's, where there is one.
pub fn clock(packet: &[u8]) -> Option<u32> {
    Header::parse(packet).map(|h| h.rate).or_else(|| format(packet).map(|f| f.0))
}

/// Rate and samples of a packet of DTS Express, which only tells them now and then.
fn express(packet: &[u8], c: &exss::Content) -> Option<(u32, u32)> {
    const SYNC: [u8; 4] = [0x0a, 0x80, 0x19, 0x21];
    let part = packet.get(c.first.0..)?.strip_prefix(&SYNC)?;
    let &[2, code, ..] = part else { return None };
    let rate = *exss::RATES.get(usize::from(code))?;
    Some((rate, match rate { ..=12_000 => 1024, ..=24_000 => 2048, ..=48_000 => 4096, ..=96_000 => 8192, _ => 16_384 }))
}

/// How many samples of each channel substreams without a core have. None where they don't say.
fn samples(packet: &[u8]) -> Option<u32> {
    let c = content(packet)?;
    if c.parts & exss::LBR != 0 {
        return express(packet, &c).map(|(_, n)| n);
    }
    // The lossless part's own header: its version, its length, that of a frame, and in how many segments of what size it is.
    let part = packet.get(c.first.0..)?;
    let mut b = Bits { data: part.strip_prefix(&[0x41, 0xa2, 0x95, 0x47])?, at: 4 };
    let head = b.get(8) as usize + 1;
    let wide = b.get(5) as usize + 1;
    b.skip(wide + 4);
    let bits = b.get(4) + b.get(4);
    // The first set of channels: its size, its channels, a flag for each, and their bits. Above 96 kHz it has two bands.
    let mut set = Bits { data: part.get(head..)?, at: 10 };
    let channels = set.get(4) as usize + 1;
    set.skip(channels + 5 + 5);
    let rate = exss::RATES[set.get(4) as usize];
    (c.parts == exss::XLL && !b.over() && !set.over() && bits <= 16).then(|| if rate > 96_000 { 2 } else { 1 } << bits)
}

/// How far behind the end that a header names the next sync word is looked for: more than the longest frame on a CD.
const FAR: usize = 1 << 15;

enum End {
    /// Bytes, and samples.
    At(usize, u32),
    /// More has to come first.
    More,
    /// No frame begins here, or none that can be used: so many bytes to pass over.
    No(usize),
}

/// The framer. A packet is a core with all substreams behind it, or one substream.
#[derive(Default)]
pub struct Frames {
    pub(super) held: Held,
    /// `Header::same` of the stream so far.
    same: Option<u32>,
    /// Frames are as far apart as the PCM they stand for, as on CDs.
    disc: bool,
    /// Else: how much farther than its header says a frame reaches, and how far the next sync word was from there after the last.
    late: isize,
    off: isize,
    /// Up to here no sync word was found behind the frame that is looked at.
    sought: usize,
    /// Of the last packet: not all substreams say it.
    samples: u32,
}

/// `Header::same` of substreams alone.
const ALONE: u32 = 1 << 31;

/// `same` of the frame that begins at `b`, a core stored in this form or a substream (None), if one does.
fn begins(b: &[u8], form: Option<Form>) -> Option<u32> {
    match form {
        Some(f) if Form::of(b) == Some(f) => Header::parse(b).map(|h| h.same),
        Some(_) => None,
        None => Substream::parse(b).filter(|s| s.index == 0).map(|_| ALONE),
    }
}

impl Frames {
    fn pass(&mut self, n: usize) {
        self.held.from += n;
        self.sought = 0;
    }

    /// Where the frame at the start of what is held ends. There are `HEAD` bytes or more.
    fn end_of(&mut self) -> End {
        let (b, ended) = (self.held.rest(), self.held.ended);
        let core = Header::parse(b);
        let form = core.map(|h| h.form);
        let mut said = core.map_or(0, |h| h.len);
        if core.is_none_or(|h| h.form == Form::Be16) {
            let mut last = None;
            loop {
                let at = said.next_multiple_of(4);
                let next = b.get(at..).unwrap_or_default();
                if next.len() < HEAD && !ended {
                    return End::More;
                }
                match Substream::parse(next).filter(|s| last.is_none_or(|l| s.index > l)) {
                    // A length that may be wrong isn't waited for if it is that long.
                    Some(s) if s.len <= FAR || s.sound(next) == Some(true) => (last, said) = (Some(s.index), at + s.len),
                    Some(s) if s.sound(next).is_none() && !ended => return End::More,
                    _ => break,
                }
            }
            if said == 0 {
                return End::No(1);
            }
        }
        let its = core.map_or(ALONE, |h| h.same);
        let believed = self.same == Some(its);
        let samples = core.map(|h| h.samples).or_else(|| samples(&b[..said.min(b.len())])).unwrap_or(self.samples);
        let pcm = core.map_or(0, |h| 4 * h.samples as usize);
        let late = match said.saturating_add_signed(self.late) {
            _ if self.disc && core.is_some() => pcm,
            // The length that a header had was wrong.
            n if n < 96 => said,
            n => n,
        };
        let stands = |at: usize| b.get(at..).filter(|b| b.len() >= HEAD);
        if let Some(next) = stands(said) {
            let other = Form::of(next);
            if core.is_none() && other.is_some() {
                // Its core isn't there.
                return End::No(said);
            }
            // Another kind of stream may follow, too.
            if begins(next, form).or_else(|| begins(next, other)).is_some_and(|same| believed || same == its || self.same == Some(same)) {
                (self.disc, self.late, self.off) = (self.disc && said == pcm, 0, 0);
                return End::At(said, samples);
            }
        } else if !ended {
            return End::More;
        }
        if believed && late != said {
            match stands(late) {
                Some(next) if begins(next, form) == Some(its) => {
                    self.off = self.late;
                    return End::At(late, samples);
                }
                None if !ended => return End::More,
                _ => {}
            }
        }
        // It isn't where it should be.
        let until = said + FAR;
        let mut found = None;
        self.sought = self.sought.max(if core.is_some() { 96 } else { HEAD });
        while let Some(at) = (self.sought..until.min((b.len() + 1).saturating_sub(HEAD))).find(|&at| begins(&b[at..], form).is_some()) {
            self.sought = at;
            let next = &b[at..];
            // How far it reaches, if it is one. Of substreams the checksum tells.
            let its = match Header::parse(next) {
                Some(h) => h.len,
                None => match Substream::parse(next).map(|s| (s.len, s.sound(next))) {
                    Some((len, Some(true))) => len,
                    Some((_, None)) if !ended => return End::More,
                    _ => {
                        self.sought += 1;
                        continue;
                    }
                },
            };
            // Within what should be this frame another must follow it, by its header or as far on as this. What the end cuts
            // off can't be told.
            let places = [at + its, at + its.next_multiple_of(4), (at + its).saturating_add_signed(self.late), 2 * at];
            let follows = |to: usize| stands(to).map_or(ended, |b| begins(b, form).is_some() || form == Some(Form::Be16) && Substream::parse(b).is_some());
            if at >= said || places.into_iter().any(follows) {
                found = Some(at);
                break;
            }
            if !ended && places.into_iter().any(|to| stands(to).is_none()) {
                return End::More;
            }
            self.sought += 1;
        }
        let Some(at) = found else {
            if !ended && b.len() < until + HEAD {
                self.sought = self.sought.max(b.len() - HEAD);
                return End::More;
            }
            let have = b.len();
            return if !believed {
                // Alone it is only believed if it is all there is.
                if (said..said + 4).contains(&have) { End::At(said, samples) } else { End::No(1) }
            } else if have >= said.min(late) {
                End::At(late.min(have), samples)
            } else {
                End::No(have)
            };
        };
        if !believed && begins(&b[at..], form) != Some(its) {
            return End::No(1);
        }
        let off = at as isize - said as isize;
        // The distance of all frames, and not the damage of one: that of the PCM they stand for, or what it was before.
        let steady = at == pcm || off != 0 && off == self.off || (0..64).contains(&off) || off < 0 && stands(2 * at).is_some_and(|b| begins(b, form).is_some());
        self.off = off;
        if steady {
            (self.disc, self.late) = (at == pcm, off);
            return End::At(at, samples);
        }
        // Cut short, or with something between it and the next.
        End::At(at.min(late), samples)
    }
}

impl Framer for Frames {
    held!();

    fn reset(&mut self) {
        *self = Frames { held: std::mem::take(&mut self.held), ..Default::default() };
        self.held.reset();
    }

    fn pop(&mut self, to: &mut Packet) -> bool {
        const EXTENSION: [u8; 4] = exss::SYNC.to_be_bytes();
        loop {
            let b = self.held.rest();
            let places = (b.len() + 1).saturating_sub(HEAD);
            let start = (0..places).find(|&i| matches!(b[i], 0x7f | 0xfe | 0x1f | 0xff | 0x64) && (Form::of(&b[i..]).is_some() || b[i..].starts_with(&EXTENSION)));
            match start {
                Some(0) => {}
                Some(n) => self.pass(n),
                None => {
                    self.pass(places);
                    return false;
                }
            }
            match self.end_of() {
                End::At(len, samples) => {
                    self.same = Some(Header::parse(self.held.rest()).map_or(ALONE, |h| h.same));
                    (self.samples, self.sought) = (samples, 0);
                    self.held.give(len, samples, to);
                    return true;
                }
                End::More => return false,
                End::No(n) => self.pass(n.min(self.held.rest().len())),
            }
        }
    }
}
