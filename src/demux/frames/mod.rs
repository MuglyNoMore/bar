//! Cuts streams that are nothing but one frame after another, bare in a file or in a transport stream, a DVD or a container
//! that doesn't keep to frames, into the packets their decoders take.

/// What all framers have that keep their data in `held`.
macro_rules! held {
    () => {
        fn push(&mut self, data: &[u8], time: Option<i64>) {
            self.held.push(data, time);
        }

        fn end(&mut self) {
            self.held.ended = true;
        }

        fn at(&self) -> u64 {
            self.held.given
        }
    };
}

pub mod ac3;
pub mod adts;
pub mod dts;
pub mod mlp;
pub mod mpeg;

use super::{Codec, Packet, Params};
use std::collections::VecDeque;

/// Data goes in as it comes, packets come out.
pub trait Framer: Send {
    /// `time` is that of the first frame that begins in `data`.
    fn push(&mut self, data: &[u8], time: Option<i64>);
    /// The next packet, once it is there and what follows it has been seen, too.
    fn pop(&mut self, to: &mut Packet) -> bool;
    /// Nothing more comes: what is whole comes out, a frame that is cut off doesn't.
    fn end(&mut self);
    /// Forgets everything, for a seek.
    fn reset(&mut self);
    /// Where the packet last given began, in bytes from the start or the last reset.
    fn at(&self) -> u64;
}

/// The framer for a codec's bare stream. None: what comes in one piece from the container is a packet.
pub fn framer(codec: Codec) -> Option<Box<dyn Framer>> {
    Some(match codec {
        Codec::Mp2 | Codec::Mp3 => Box::new(Cutter::new(mpeg::Mpeg)),
        Codec::Aac => Box::new(Cutter::new(adts::Adts)),
        Codec::Ac3 | Codec::Eac3 => Box::new(Cutter::new(ac3::Ac3)),
        Codec::Dts => Box::<dts::Frames>::default(),
        Codec::Mlp | Codec::TrueHd => Box::<mlp::Units>::default(),
        _ => return None,
    })
}

/// What a packet from `framer(codec)` says of its stream, the codec included, as one framer serves several. With no sync
/// in it, as in most of MLP's: None. HE-AAC's rate and channels are the core's, as only decoding tells the others.
pub fn params(codec: Codec, packet: &[u8]) -> Option<Params> {
    let new = |codec, rate, channels, mask| Params { codec: Some(codec), rate, channels, mask, ..Default::default() };
    Some(match codec {
        Codec::Mp2 | Codec::Mp3 => {
            let h = mpeg::Header::parse(packet)?;
            let (channels, mask) = if h.mono { (1, 4) } else { (2, 3) };
            Params { bit_rate: h.kbps * 1000, ..new(if h.layer == 3 { Codec::Mp3 } else { Codec::Mp2 }, h.rate, channels, mask) }
        }
        Codec::Aac => {
            let h = adts::Header::parse(packet)?;
            new(Codec::Aac, h.rate, adts::channels(packet).unwrap_or(0), 0)
        }
        Codec::Ac3 | Codec::Eac3 => {
            let (h, (channels, mask)) = (ac3::Header::parse(packet)?, ac3::layout(packet)?);
            // Blu-rays have an AC-3 frame with E-AC-3's dependent substreams behind it.
            new(if h.enhanced || packet.len() > h.len { Codec::Eac3 } else { Codec::Ac3 }, h.rate, channels, mask)
        }
        Codec::Dts => {
            let (rate, channels, mask, bits) = dts::format(packet)?;
            Params { bits, dts: dts::kind(packet), ..new(Codec::Dts, rate, channels, mask) }
        }
        Codec::Mlp | Codec::TrueHd => {
            let h = mlp::Header::parse(packet.get(4..)?)?;
            Params { bits: h.bits, ..new(if h.truehd { Codec::TrueHd } else { Codec::Mlp }, h.rate, h.channels, 0) }
        }
        _ => return None,
    })
}

/// Reads bits, the highest first. Past the end they are 0.
pub(crate) struct Bits<'a> {
    pub data: &'a [u8],
    pub at: usize,
}

impl Bits<'_> {
    /// At most 32.
    pub fn get(&mut self, n: usize) -> u32 {
        let v = (self.at..self.at + n).fold(0, |v, i| v << 1 | self.data.get(i / 8).map_or(0, |b| u32::from(b >> (7 - i % 8) & 1)));
        self.at += n;
        v
    }

    pub fn flag(&mut self) -> bool {
        self.get(1) == 1
    }

    pub fn skip(&mut self, n: usize) {
        self.at += n;
    }

    pub fn over(&self) -> bool {
        self.at > 8 * self.data.len()
    }
}

/// What has come and isn't given out yet, and the times that came with it.
#[derive(Default)]
struct Held {
    buf: Vec<u8>,
    /// Where in `buf` the next packet is looked for.
    from: usize,
    /// Where `buf` begins, counted from the start or the last reset.
    base: u64,
    /// Where data with a time began.
    times: VecDeque<(u64, i64)>,
    /// Where the packet last given began.
    given: u64,
    ended: bool,
}

impl Held {
    fn rest(&self) -> &[u8] {
        &self.buf[self.from..]
    }

    fn at(&self) -> u64 {
        self.base + self.from as u64
    }

    fn push(&mut self, data: &[u8], time: Option<i64>) {
        if self.from >= self.buf.len() / 2 {
            self.buf.drain(..self.from);
            self.base += self.from as u64;
            self.from = 0;
        }
        // Where nothing is found, stamps would pile up.
        while self.times.get(1).is_some_and(|(p, _)| *p <= self.at()) {
            self.times.pop_front();
        }
        if let Some(t) = time.filter(|_| !data.is_empty()) {
            self.times.push_back((self.base + self.buf.len() as u64, t));
        }
        self.buf.extend_from_slice(data);
    }

    /// A packet of the next `len` bytes.
    fn give(&mut self, len: usize, samples: u32, to: &mut Packet) {
        self.given = self.at();
        to.data.clear();
        to.data.extend_from_slice(&self.rest()[..len]);
        (to.time, to.frames, to.end) = (None, samples, None);
        while let Some((_, t)) = self.times.pop_front_if(|(p, _)| *p <= self.given) {
            to.time = Some(t);
        }
        self.from += len;
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.times.clear();
        (self.from, self.base, self.given, self.ended) = (0, 0, 0, false);
    }
}

/// What a frame's first bytes say.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub len: usize,
    /// Samples of each channel.
    pub samples: u32,
    /// It goes into the packet of the one before: E-AC-3's dependent substreams.
    pub joins: bool,
    /// What stays the same in all of a stream's frames. Another value is believed once a further frame has it, too.
    pub same: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Frame(Frame),
    /// Can't be told without more bytes.
    Short,
    No,
}

pub trait Kind: Send {
    /// Some frames join the one before: a packet is only over when the next one is seen.
    const JOINS: bool = false;
    /// What begins at `b`. A length must be more than 0.
    fn head(&self, b: &[u8]) -> Head;
}

/// The framer for streams whose frames say in their first bytes how long they are.
pub struct Cutter<K> {
    pub kind: K,
    held: Held,
    /// What of the packet that is being put together is there.
    have: usize,
    samples: u32,
    same: Option<u32>,
    /// Up to here within the frame that is looked at no other begins.
    sought: usize,
}

impl<K: Kind> Cutter<K> {
    pub fn new(kind: K) -> Self {
        Cutter { kind, held: Held::default(), have: 0, samples: 0, same: None, sought: 0 }
    }

    fn pass(&mut self, n: usize) {
        self.held.from += n;
        (self.same, self.sought) = (None, 0);
    }

    /// Does a frame of this stream begin at `at` of what comes next, and how long is it? None: it isn't there yet.
    fn next(&self, at: usize) -> Option<Option<usize>> {
        match self.held.rest().get(self.have + at..).filter(|b| !b.is_empty()).map(|b| self.kind.head(b)) {
            None | Some(Head::Short) => None,
            Some(Head::Frame(f)) => Some(Some(f.len).filter(|_| self.same.is_none_or(|s| s == f.same))),
            Some(Head::No) => Some(None),
        }
    }

    /// How long a frame of `len` bytes by its head really is: where another follows, at its end or, if there is none, within it.
    /// None: more has to come first, or it is cut off.
    fn length(&mut self, len: usize) -> Option<usize> {
        let (have, ended) = (self.held.rest().len() - self.have, self.held.ended);
        if have >= len {
            match self.next(len) {
                None if !ended => return None,
                Some(None) => {}
                _ => return Some(len),
            }
        } else if !ended {
            return None;
        }
        while self.sought < len.min(have) {
            match self.next(self.sought) {
                Some(Some(its)) if self.sought > 0 => match self.next(self.sought + its) {
                    Some(Some(_)) => return Some(self.sought),
                    None if !ended => return None,
                    None if self.sought + its <= have => return Some(self.sought),
                    _ => {}
                },
                None if !ended => return None,
                _ => {}
            }
            self.sought += 1;
        }
        (have >= len).then_some(len)
    }

    fn give(&mut self, to: &mut Packet) -> bool {
        self.sought = 0;
        self.held.give(std::mem::take(&mut self.have), self.samples, to);
        true
    }
}

impl<K: Kind> Framer for Cutter<K> {
    held!();

    fn reset(&mut self) {
        self.held.reset();
        (self.have, self.same, self.sought) = (0, None, 0);
    }

    fn pop(&mut self, to: &mut Packet) -> bool {
        loop {
            let (rest, ended) = (&self.held.rest()[self.have..], self.held.ended);
            let frame = match if rest.is_empty() { Head::Short } else { self.kind.head(rest) } {
                Head::Short if ended => return self.have > 0 && self.give(to),
                Head::Short => return false,
                Head::Frame(f) if f.len == 0 => None,
                Head::Frame(f) => Some(f),
                Head::No => None,
            };
            let Some(f) = frame.filter(|f| self.have == 0 || f.joins) else {
                if self.have > 0 {
                    return self.give(to);
                }
                self.pass(1);
                continue;
            };
            if self.have == 0 && self.same != Some(f.same) {
                // Only with another one behind it: bytes that look like a frame are common.
                match rest.get(f.len..).map(|b| if b.is_empty() { Head::Short } else { self.kind.head(b) }) {
                    None | Some(Head::Short) if !ended => return false,
                    Some(Head::Frame(next)) if next.same == f.same => {}
                    Some(Head::Short) if rest.len() == f.len => {}
                    _ => {
                        self.pass(1);
                        continue;
                    }
                }
            }
            if self.have == 0 && f.joins {
                // What it belongs to isn't there.
                if rest.len() < f.len && !ended {
                    return false;
                }
                self.pass(f.len.min(rest.len()));
                continue;
            }
            self.same = Some(f.same);
            let Some(len) = self.length(f.len) else {
                if !ended {
                    return false;
                }
                if self.have > 0 {
                    return self.give(to);
                }
                // Cut off.
                self.held.from = self.held.buf.len();
                return false;
            };
            if self.have == 0 {
                self.samples = f.samples;
            }
            (self.have, self.sought) = (self.have + len, 0);
            if !K::JOINS {
                return self.give(to);
            }
        }
    }
}

#[cfg(test)]
mod tests;
