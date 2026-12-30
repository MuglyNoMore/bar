//! MPEG transport streams (ISO/IEC 13818-1), those of Blu-rays (192 bytes a packet) among them.
//!
//! `Ts` gives the stream's own stamps in 1/90000 s, 33 bits, neither moved to 0 nor carried on where they start again: a
//! playlist's clips have times of their own. `open` is for files: it counts samples from 0, as all other containers do.
//!
//! Most of a disc's stream is its picture. Of packets that aren't wanted only the first four bytes are looked at.

use super::frames::{self, dts, framer, Framer};
use super::{other, preroll, Codec, Count, Demux, Dts, Info, Length, Packet, Params, Reader, Stream, Want};
use crate::crc::crc32;
use anyhow::{bail, Result};
use std::collections::VecDeque;

/// Ticks a second of the stamps.
pub const CLOCK: u32 = 90_000;
/// They start again after so many.
const WRAP: i64 = 1 << 33;

const PACKET: usize = 188;
/// How much is looked at in one go: ten of the units of 32 packets that discs have.
const AT_ONCE: usize = 10 * 32 * 192;
/// How far from the start each stream's first packet is looked for, and how far if there was none at all.
const NEAR: u64 = 5 << 20;
const FAR: u64 = 64 << 20;
/// Without packets in as many bytes it is something else, or encrypted.
const NO_PACKETS: u64 = 2 << 20;
/// A PES packet that doesn't say how long it is comes in parts of this size.
const PART: usize = 256 << 10;

/// More programmes, or streams with sound, than this are damage: each packet is compared with all of them.
const MOST: usize = 256;

/// How packets lie in a file: how far apart they are, and where in that the packet itself begins. The time before each packet
/// on discs and the check bytes after it in broadcasts aren't needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Form {
    size: usize,
    lead: usize,
}

const FORMS: [Form; 3] = [Form { size: 188, lead: 0 }, Form { size: 192, lead: 4 }, Form { size: 204, lead: 0 }];

impl Form {
    /// Where in `b` packets begin: at least three of them, eight if there is room.
    fn find(self, b: &[u8]) -> Option<usize> {
        (0..b.len().saturating_sub(self.lead)).find(|&i| {
            b[i + self.lead] == 0x47 && {
                let mut syncs = b[i + self.lead..].iter().step_by(self.size).take(8);
                syncs.len() >= 3 && syncs.all(|b| *b == 0x47)
            }
        })
    }
}

/// Do packets begin somewhere in `b`?
pub(super) fn begins(b: &[u8]) -> bool {
    FORMS.iter().any(|f| f.find(b).is_some())
}

/// A set of PIDs.
struct Pids([u64; 128]);

impl Pids {
    fn new(pids: impl IntoIterator<Item = u16>) -> Self {
        let mut s = Pids([0; 128]);
        pids.into_iter().for_each(|p| s.0[usize::from(p >> 6 & 127)] |= 1 << (p & 63));
        s
    }
}

/// What to do after a packet.
enum Then {
    GoOn,
    Stop,
    /// Stop, and give this one again.
    Again,
}

#[derive(PartialEq)]
enum Ran {
    Stopped,
    End,
    /// No packet begins where one should.
    Lost,
}

/// The transport packets of a file or playlist.
struct Packets {
    r: Reader,
    form: Form,
    /// Where to stop.
    until: u64,
}

impl Packets {
    /// Has as much as can be held, but for what is after an error of the source: that comes when all before it is used up.
    fn fill(&mut self, least: usize) -> Result<&[u8]> {
        if self.r.held().len() < least {
            let got = self.r.peek(AT_ONCE).map(|_| ());
            if self.r.held().len() < least {
                got?;
            }
        }
        Ok(self.r.held())
    }

    /// Goes through what comes, and shows `f` the packets with one of the `wanted` PIDs.
    fn run(&mut self, wanted: &Pids, mut f: impl FnMut(&[u8]) -> Then) -> Result<Ran> {
        let Form { size, lead } = self.form;
        loop {
            let left = self.until.saturating_sub(self.r.at());
            let b = self.fill(size)?;
            let b = &b[..b.len().min(left.min(1 << 30) as usize) / size * size];
            if b.is_empty() {
                return Ok(Ran::End);
            }
            let (mut done, mut ran) = (0, None);
            'all: for many in b.chunks(32 * size) {
                let (mut hits, mut bad) = (0u32, 0u32);
                for (i, p) in many.chunks_exact(size).enumerate() {
                    let pid = usize::from(p[lead + 1] & 31) << 8 | usize::from(p[lead + 2]);
                    hits |= ((wanted.0[pid >> 6] >> (pid & 63) & 1) as u32) << i;
                    bad |= u32::from(p[lead] != 0x47) << i;
                }
                hits |= bad;
                while hits != 0 {
                    let i = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let then = if bad >> i & 1 == 1 { None } else { Some(f(&many[i * size + lead..][..PACKET])) };
                    ran = match then {
                        Some(Then::GoOn) => continue,
                        Some(Then::Stop) => {
                            done += size;
                            Some(Ran::Stopped)
                        }
                        Some(Then::Again) => Some(Ran::Stopped),
                        None => Some(Ran::Lost),
                    };
                    done += i * size;
                    break 'all;
                }
                done += many.len();
            }
            self.r.skip(done as u64)?;
            if let Some(ran) = ran {
                return Ok(ran);
            }
        }
    }

    /// No whole packet is left, not only none before `until`.
    fn ended(&self) -> bool {
        self.r.held().len() < self.form.size
    }

    /// To the next place where packets begin. False if there is none.
    fn find(&mut self) -> Result<bool> {
        loop {
            let form = self.form;
            let got = self.r.peek(AT_ONCE).map(|_| ());
            let b = self.r.held();
            let (at, have) = (form.find(b), b.len());
            if at.is_none() && have < AT_ONCE {
                got?;
            }
            // Those at the end weren't seen with enough behind them.
            self.r.skip(at.unwrap_or(if have < AT_ONCE { have } else { have - 3 * form.size }) as u64)?;
            if at.is_some() || have < AT_ONCE || self.r.at() >= self.until {
                return Ok(at.is_some());
            }
        }
    }
}

/// Puts the sections of a table together.
#[derive(Default)]
struct Sections {
    data: Vec<u8>,
    begun: bool,
}

/// What a packet brings, which may be nothing, and whether something begins in it. None: it has no place for that, and isn't
/// counted.
fn payload(ts: &[u8]) -> Option<(bool, &[u8])> {
    let from = match ts[3] >> 4 & 3 {
        1 => 4,
        3 => 5 + usize::from(ts[4]),
        _ => return None,
    };
    ts.get(from..).map(|p| (ts[1] & 0x40 != 0, p))
}

impl Sections {
    /// Takes a packet, and shows `f` each section that is whole and valid now.
    fn push(&mut self, ts: &[u8], mut f: impl FnMut(&[u8])) {
        let Some((begins, mut p)) = payload(ts).filter(|(_, p)| !p.is_empty()) else { return };
        if begins {
            // How much of the section before is still to come.
            let (old, new) = p[1..].split_at(usize::from(p[0]).min(p.len() - 1));
            if self.begun {
                self.data.extend_from_slice(old);
                self.whole(&mut f);
            }
            self.data.clear();
            (self.begun, p) = (true, new);
        }
        if self.begun {
            self.data.extend_from_slice(p);
            self.whole(&mut f);
        }
    }

    fn whole(&mut self, f: &mut impl FnMut(&[u8])) {
        let mut at = 0;
        while let Some(d) = self.data.get(at..).filter(|d| d.len() >= 3) {
            if d[0] == 0xff {
                // Only stuffing follows.
                (at, self.begun) = (self.data.len(), false);
                break;
            }
            let Some(section) = d.get(..3 + (usize::from(d[1] & 15) << 8 | usize::from(d[2]))) else { break };
            // Valid now, and not only later on.
            if section.len() >= 12 && section[5] & 1 == 1 && crc32(!0, section) == 0 {
                f(section);
            }
            at += section.len();
        }
        self.data.drain(..at);
    }
}

fn be16(b: &[u8], at: usize) -> usize {
    b.get(at..at + 2).map_or(0, |b| usize::from(b[0]) << 8 | usize::from(b[1]))
}

/// The PIDs of the tables that say what is in the programmes.
fn programmes(section: &[u8]) -> impl Iterator<Item = u16> + '_ {
    let list = if section[0] == 0 { &section[8..section.len() - 4] } else { &[] };
    list.as_chunks::<4>().0.iter().filter(|p| p[..2] != [0, 0]).map(|p| (be16(p, 2) & 0x1fff) as u16)
}

fn descriptors(mut b: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let (head, rest) = b.split_first_chunk::<2>()?;
        let (data, rest) = rest.split_at_checked(head[1].into())?;
        b = rest;
        Some((head[0], data))
    })
}

/// A stream by the tables.
#[derive(Clone, Debug, PartialEq)]
struct Listed {
    pid: u16,
    codec: Codec,
    /// The AC-3 that goes with TrueHD, under its PID.
    core: bool,
    language: Option<String>,
}

/// The streams with sound that a programme's table names. `disc`: packets are as on Blu-rays.
fn listed(section: &[u8], disc: bool, to: &mut Vec<Listed>) {
    if section[0] != 2 {
        return;
    }
    let body = &section[..section.len() - 4];
    let more = |at: usize| body.get(at + 2..).map(|b| &b[..(be16(body, at) & 0xfff).min(b.len())]).unwrap_or_default();
    let own = more(10);
    let disc = disc || descriptors(own).any(|(tag, d)| tag == 5 && (d.starts_with(b"HDMV") || d.starts_with(b"HDPR")));
    let mut at = 12 + own.len();
    while at + 5 <= body.len() && to.len() < MOST {
        let (kind, pid, its) = (body[at], (be16(body, at + 1) & 0x1fff) as u16, more(at + 3));
        at += 5 + its.len();
        let Some(codec) = codec(kind, disc, its).filter(|_| to.iter().all(|l| l.pid != pid)) else { continue };
        let language = descriptors(its).find(|(tag, d)| *tag == 10 && d.len() >= 3).map(|(_, d)| String::from_utf8_lossy(&d[..3]).into_owned());
        to.push(Listed { pid, codec, core: false, language });
        if codec == Codec::TrueHd {
            to.push(Listed { pid, codec: Codec::Ac3, core: true, language: None });
        }
    }
}

/// By the type of a stream and its descriptors. MPEG audio is `Mp3` until a frame has told its layer.
fn codec(kind: u8, disc: bool, its: &[u8]) -> Option<Codec> {
    Some(match kind {
        0x03 | 0x04 => Codec::Mp3,
        0x0f | 0x1c => Codec::Aac,
        0x80 if disc => Codec::BlurayPcm,
        0x81 => Codec::Ac3,
        0x82 | 0x85 | 0x86 | 0x8a => Codec::Dts,
        0x83 => Codec::TrueHd,
        // The second for the sound that is mixed in, as is A2.
        0x84 | 0xa1 if disc => Codec::Eac3,
        0xa2 if disc => Codec::Dts,
        0x87 => Codec::Eac3,
        // Private data: DVB's descriptors, or a registered name.
        0x06 => return descriptors(its).find_map(|(tag, d)| {
            Some(match (tag, d) {
                (0x6a, _) | (5, b"AC-3") => Codec::Ac3,
                (0x7a, _) | (5, b"EAC3") => Codec::Eac3,
                (0x7b, _) | (5, b"DTS1" | b"DTS2" | b"DTS3") => Codec::Dts,
                (0x7c, _) => Codec::Aac,
                (5, b"BSSD") => const { other("s302m") },
                _ => return None,
            })
        }),
        _ => return None,
    })
}

/// What a PES packet's header says.
#[derive(Debug, PartialEq)]
pub(crate) struct Header {
    pub len: usize,
    pub stamp: Option<i64>,
    /// The extension of the stream's number, which tells apart what shares a PID.
    pub kind: Option<u8>,
}

impl Header {
    pub fn parse(b: &[u8]) -> Option<Header> {
        if b.len() < 9 || b[..3] != [0, 0, 1] || b[6] >> 6 != 2 {
            return None;
        }
        let (flags, len) = (b[7], 9 + usize::from(b[8]));
        let b = b.get(..len)?;
        let size = |flags: u8, parts: &[(u8, usize)]| parts.iter().filter(|(f, _)| flags & f != 0).map(|(_, n)| n).sum::<usize>();
        // Both stamps, the clock, its rate, how to play it faster, copyright, a checksum.
        let mut at = 9 + size(flags, &[(0x80, 5), (0x40, 5), (0x20, 6), (0x10, 3), (8, 1), (4, 1), (2, 2)]);
        let mut kind = None;
        if let Some(more) = b.get(at).filter(|_| flags & 1 != 0) {
            at += 1 + size(*more, &[(0x80, 16)]);
            if more & 0x40 != 0 {
                at += 1 + usize::from(*b.get(at).unwrap_or(&0));
            }
            at += size(*more, &[(0x20, 2), (0x10, 2)]);
            kind = b.get(at + 1).filter(|k| more & 1 != 0 && **k & 0x80 == 0).copied();
        }
        Some(Header { len, stamp: crate::dvd::pts(b), kind })
    }
}

/// A Blu-ray's PCM packet by its four bytes in front: the rate, channels, their places, bits, and samples of each channel. None
/// if it isn't one.
fn lpcm(b: &[u8]) -> Option<(u32, u16, u64, u8, u32)> {
    let (&[_, _, kind, bits], samples) = b.split_first_chunk()?;
    let mask: u64 = match kind >> 4 {
        1 => 0x4,
        3 => 0x3,
        4 => 0x7,
        5 => 0x103,
        6 => 0x107,
        7 => 0x603,
        8 => 0x607,
        9 => 0x60f,
        10 => 0x637,
        11 => 0x63f,
        _ => return None,
    };
    let rate = match kind & 15 {
        1 => 48_000,
        4 => 96_000,
        5 => 192_000,
        _ => return None,
    };
    let bits = [0, 16, 20, 24][usize::from(bits >> 6)];
    let channels = mask.count_ones();
    // An odd one has a silent one beside it.
    let frame = channels.next_multiple_of(2) as usize * if bits == 16 { 2 } else { 3 };
    (bits > 0 && be16(b, 0) == samples.len() && !samples.is_empty() && samples.len() % frame == 0).then(|| (rate, channels as u16, mask, bits, (samples.len() / frame) as u32))
}

/// The same of SMPTE 302M's: 48 kHz, two to eight channels, each sample with four bits more.
fn s302m(b: &[u8]) -> Option<(u16, u8, u32)> {
    let (head, samples) = b.split_first_chunk::<4>()?;
    let (channels, bits) = (2 + 2 * u16::from(head[2] >> 6), 16 + 4 * (head[3] >> 4 & 3));
    let frame = usize::from(channels) * usize::from(bits + 4);
    (be16(head, 0) == samples.len() && bits <= 24).then(|| (channels, bits, (8 * samples.len() / frame) as u32))
}

/// Clips may have DTS where the first one has PCM, and the reverse.
fn cutter(codec: Codec) -> Option<Box<dyn Framer>> {
    framer(if codec == Codec::BlurayPcm { Codec::Dts } else { codec })
}

/// Do these bytes begin a DTS frame, or what extends one?
fn is_dts(b: &[u8]) -> bool {
    b.starts_with(&[0x7f, 0xfe, 0x80, 0x01]) || b.starts_with(&[0x64, 0x58, 0x20, 0x25])
}

/// What a disc's stream has where its first PES packet shows that the tables are wrong.
fn told(codec: Codec, b: &[u8]) -> Codec {
    if !matches!(codec, Codec::BlurayPcm | Codec::Ac3 | Codec::Eac3 | Codec::Dts | Codec::TrueHd) {
        codec
    } else if lpcm(b).is_some() {
        Codec::BlurayPcm
    } else if is_dts(b) {
        Codec::Dts
    } else if b.get(4..).and_then(frames::mlp::Header::parse).is_some_and(|h| h.truehd) {
        Codec::TrueHd
    } else if let Some(h) = frames::ac3::Header::parse(b).filter(|_| matches!(codec, Codec::BlurayPcm | Codec::Dts)) {
        if h.enhanced { Codec::Eac3 } else { Codec::Ac3 }
    } else {
        codec
    }
}

enum Took {
    More,
    /// There may be something to `pop`.
    Ready,
    /// There may be, and the packet must come again after that.
    Before,
}

/// Puts one stream together: transport packets to PES packets, and these to the codec's.
struct Track {
    pid: u16,
    codec: Codec,
    /// None: a PES packet is what a decoder takes. So it is with PCM, also on discs, where DTS may come later.
    framer: Option<Box<dyn Framer>>,
    /// The last PES packet went through the framer.
    framed: bool,
    /// Two streams share the PID, and this is TrueHD, or the AC-3 beside it.
    core: Option<bool>,
    /// The first PES packet was looked at.
    told: bool,
    /// The PES packet being read, and how long it is to be. None: up to the next that begins what comes belongs to none.
    pes: Vec<u8>,
    size: Option<usize>,
    /// Its beginning was given already.
    begun: bool,
    /// Of the packet before, and what it brought.
    counter: Option<u8>,
    last: Vec<u8>,
    /// `pes` is a packet to be given, with this time and so many samples.
    whole: Option<(Option<i64>, u32)>,
    /// Nothing goes on from what the framer has.
    cut: bool,
    /// The last stamp, and where something was missing.
    stamp: i64,
    damage: Vec<i64>,
}

const UNKNOWN: usize = usize::MAX;

impl Track {
    fn new(pid: u16, codec: Codec, core: Option<bool>) -> Self {
        Track { pid, codec, framer: cutter(codec), framed: false, core, told: false, pes: Vec::new(), size: None, begun: false, counter: None, last: Vec::new(), whole: None, cut: false, stamp: 0, damage: Vec::new() }
    }

    /// Goes on at another place.
    fn reset(&mut self) {
        self.pes.clear();
        (self.size, self.counter, self.whole, self.cut) = (None, None, None, false);
        if let Some(f) = &mut self.framer {
            f.reset();
        }
    }

    /// Something is missing here, or nothing more comes: what is whole is given.
    fn cut_off(&mut self) {
        if self.size.is_some() {
            self.close();
        }
        self.counter = None;
        if let Some(f) = &mut self.framer {
            f.end();
            self.cut = true;
        }
    }

    fn take(&mut self, ts: &[u8]) -> Took {
        let Some((begins, data)) = payload(ts) else { return Took::More };
        let counter = ts[3] & 15;
        if let Some(last) = self.counter {
            if counter == last && self.last == data {
                // The same again, which is allowed.
                return Took::More;
            }
            if counter != last + 1 & 15 {
                // A clip that begins isn't damage. Of a PES packet that says how long it is `close` sees that it is short.
                if !begins && self.size.is_none_or(|n| n == UNKNOWN) {
                    self.damage.push(self.stamp);
                }
                self.cut_off();
                return Took::Before;
            }
        }
        if begins {
            if self.size.is_some() {
                self.close();
                return Took::Before;
            }
            self.pes.clear();
            (self.size, self.begun) = (Some(UNKNOWN), false);
        }
        self.counter = Some(counter);
        self.last.clear();
        self.last.extend_from_slice(data);
        let Some(size) = &mut self.size else { return Took::More };
        let had = self.pes.len();
        self.pes.extend_from_slice(data);
        if !self.begun && had < 6 && self.pes.len() >= 6 {
            if self.pes[..3] != [0, 0, 1] {
                self.damage.push(self.stamp);
                self.size = None;
                return Took::More;
            }
            // 0: up to the next.
            *size = Some(be16(&self.pes, 4)).filter(|n| *n > 0).map_or(UNKNOWN, |n| 6 + n);
        }
        if self.pes.len() >= *size {
            self.pes.truncate(*size);
            self.close();
            return Took::Ready;
        }
        if self.pes.len() >= PART {
            // Only a framer has use for the rest.
            if self.close() && self.whole.is_none() {
                self.pes.clear();
                (self.size, self.begun) = (Some(UNKNOWN), true);
            }
            return Took::Ready;
        }
        Took::More
    }

    /// The PES packet is over, or a part of it. Says whether it is this stream's.
    fn close(&mut self) -> bool {
        let short = self.size.take().is_some_and(|n| n != UNKNOWN && self.pes.len() < n);
        let head = if self.begun {
            Header { len: 0, stamp: None, kind: None }
        } else if let Some(h) = Header::parse(&self.pes) {
            h
        } else {
            // Those without such a header are padding and the like.
            if short {
                self.damage.push(self.stamp);
            }
            return false;
        };
        let data = &self.pes[head.len..];
        if let Some(core) = self.core.filter(|_| !self.begun) {
            // 72 is TrueHD.
            let its = match head.kind {
                Some(k) => k == 0x76,
                None => data.starts_with(&[0x0b, 0x77]) && frames::params(Codec::TrueHd, data).is_none(),
            };
            if its != core {
                return false;
            }
        }
        self.stamp = head.stamp.unwrap_or(self.stamp);
        if short {
            self.damage.push(self.stamp);
        }
        if !std::mem::replace(&mut self.told, true) {
            let codec = told(self.codec, data);
            if codec != self.codec {
                (self.codec, self.framer) = (codec, cutter(codec));
            }
        }
        let pcm = lpcm(data).filter(|_| matches!(self.codec, Codec::BlurayPcm | Codec::Dts));
        self.framed = pcm.is_none() && (self.framed || self.codec != Codec::BlurayPcm || is_dts(data));
        if let Some(f) = &mut self.framer {
            if self.framed {
                f.push(data, head.stamp);
                return true;
            }
            f.end();
            self.cut = true;
        }
        if data.is_empty() {
            return true;
        }
        let frames = if self.codec == Codec::Other("s302m") { s302m(data).map_or(0, |p| p.2) } else { pcm.map_or(0, |p| p.4) };
        self.whole = Some((head.stamp, frames));
        self.pes.drain(..head.len);
        true
    }

    /// The next packet. All must be taken before more goes in.
    fn pop(&mut self, to: &mut Packet) -> bool {
        if let Some(f) = &mut self.framer {
            if f.pop(to) {
                return true;
            }
            if std::mem::take(&mut self.cut) {
                f.reset();
            }
        }
        let Some((time, frames)) = self.whole.take() else { return false };
        std::mem::swap(&mut to.data, &mut self.pes);
        (to.time, to.frames, to.end) = (time, frames, None);
        true
    }

    /// Takes a packet and shows `f` all that is whole then.
    fn all(&mut self, ts: &[u8], p: &mut Packet, mut f: impl FnMut(Codec, &Packet)) {
        loop {
            let took = self.take(ts);
            while !matches!(took, Took::More) && self.pop(p) {
                f(self.codec, p);
            }
            if !matches!(took, Took::Before) {
                return;
            }
        }
    }
}

/// What a packet of the stream says of it, and how many samples a second its `frames` count.
fn params(codec: Codec, p: &[u8]) -> Option<(Params, u32)> {
    let found = match codec {
        Codec::BlurayPcm => lpcm(p).map(|(rate, channels, mask, bits, _)| Params { codec: Some(codec), rate, channels, mask, bits, ..Default::default() }),
        Codec::Other("s302m") => s302m(p).map(|(channels, bits, _)| Params { codec: Some(codec), rate: 48_000, channels, bits, ..Default::default() }),
        _ => frames::params(codec, p),
    }?;
    let clock = if codec == Codec::Dts { dts::clock(p)? } else { found.rate };
    (found.rate > 0 && clock > 0).then_some((found, clock))
}

/// What was found out about a stream beside `Info`.
#[derive(Clone, Debug)]
struct Found {
    listed: Listed,
    /// How many samples a second its packets' `frames` count. 0: it has no packets.
    clock: u32,
    /// The stamp of its first packet.
    first: i64,
}

pub struct Ts {
    packets: Packets,
    info: Info,
    found: Vec<Found>,
    /// Where the first packet is.
    start: u64,
    track: Option<Track>,
    /// It is to be read from the start.
    rewind: bool,
    /// Packets came since it was moved.
    going: bool,
    over: bool,
}

/// A file from its beginning on, with times that count from 0.
pub fn open(r: Reader, _: Want) -> Result<Box<dyn Demux>> {
    Ok(Box::new(File::new(Ts::new(r)?)?))
}

impl Ts {
    /// Reads the tables, and as much of each stream as tells its rate and channels. Those that have nothing near the start are
    /// listed without. There are no tags.
    pub fn new(mut r: Reader) -> Result<Self> {
        let head = r.peek(AT_ONCE)?;
        let form = FORMS.into_iter().filter_map(|f| Some((f.find(head)?, f))).min_by_key(|(at, _)| *at);
        let mut packets = Packets { r, form: form.map_or(FORMS[1], |f| f.1), until: NO_PACKETS };
        if !packets.find()? {
            bail!("it has no transport packets, or is encrypted");
        }
        let start = packets.r.at();
        let mut s = Ts { packets, info: Info::default(), found: Vec::new(), start, track: None, rewind: false, going: false, over: false };
        s.find_streams()?;
        Ok(s)
    }

    fn find_streams(&mut self) -> Result<()> {
        // For each programme its table, once it has come.
        let (mut tables, mut list) = (Vec::<(u16, Sections, bool)>::new(), Vec::new());
        let mut first = Sections::default();
        let disc = self.packets.form.size == 192;
        self.packets.until = self.start + FAR;
        loop {
            let count = |tables: &[(u16, Sections, bool)]| (tables.len(), tables.iter().filter(|t| t.2).count());
            let known = count(&tables);
            let ran = self.packets.run(&Pids::new(tables.iter().map(|t| t.0).chain([0])), |ts| {
                let pid = (be16(ts, 1) & 0x1fff) as u16;
                if pid == 0 {
                    first.push(ts, |s| {
                        for p in programmes(s) {
                            if tables.len() < MOST && tables.iter().all(|t| t.0 != p) {
                                tables.push((p, Sections::default(), false));
                            }
                        }
                    });
                }
                for (_, sections, came) in tables.iter_mut().filter(|t| t.0 == pid) {
                    sections.push(ts, |s| {
                        listed(s, disc, &mut list);
                        *came |= s[0] == 2;
                    });
                }
                if count(&tables) == known { Then::GoOn } else { Then::Stop }
            })?;
            match ran {
                Ran::Stopped if tables.iter().any(|t| !t.2) => {}
                Ran::Lost if self.packets.find()? => {}
                _ => break,
            }
            // Some programmes may only be named.
            if !list.is_empty() {
                self.packets.until = self.packets.until.min(self.start + NEAR);
            }
        }
        if list.is_empty() {
            list = self.guess()?;
        }
        if list.is_empty() && tables.iter().all(|t| !t.2) {
            bail!("a transport stream without tables, and without sound that is known by itself");
        }
        self.info.streams = list.iter().map(|l: &Listed| Stream {
            params: Params { codec: Some(l.codec), ..Default::default() },
            clock: CLOCK,
            tags: l.language.iter().map(|l| ("language".to_string(), l.clone())).collect(),
            ..Default::default()
        }).collect();
        self.found = list.into_iter().map(|listed| Found { listed, clock: 0, first: 0 }).collect();
        self.find_params()
    }

    /// The streams with sound by their contents: a piece of a recording may have no tables, and a table may only say "private data".
    fn guess(&mut self) -> Result<Vec<Listed>> {
        const KINDS: [Codec; 5] = [Codec::Mp3, Codec::Aac, Codec::Ac3, Codec::Dts, Codec::TrueHd];
        let mut pids = Vec::<u16>::new();
        self.packets.r.jump(self.start)?;
        self.packets.until = self.start + NEAR;
        loop {
            let ran = self.packets.run(&Pids([u64::MAX; 128]), |ts| {
                // A PES packet of private data or sound.
                if let Some((true, [0, 0, 1, 0xbd | 0xc0..=0xdf | 0xfd, ..])) = payload(ts) {
                    let pid = (be16(ts, 1) & 0x1fff) as u16;
                    if pids.len() < 16 && !pids.contains(&pid) {
                        pids.push(pid);
                    }
                }
                Then::GoOn
            })?;
            if ran != Ran::Lost || !self.packets.find()? {
                break;
            }
        }
        let mut tracks: Vec<Track> = pids.iter().flat_map(|pid| KINDS.map(|c| Track::new(*pid, c, (c == Codec::TrueHd).then_some(false)))).collect();
        // The frames of each kind, and their bytes.
        let mut found = vec![(0u32, 0usize); tracks.len()];
        self.packets.r.jump(self.start)?;
        self.survey(&mut tracks, self.start + NEAR, |i, codec, p| {
            if codec == KINDS[i % KINDS.len()] && params(codec, &p.data).is_some() {
                found[i].0 += 1;
                found[i].1 += p.data.len();
            }
            true
        })?;
        Ok(pids.iter().zip(found.chunks(KINDS.len())).flat_map(|(pid, all)| {
            let of = |codec, core| Listed { pid: *pid, codec, core, language: None };
            // Only its units with a sync count, so the AC-3 beside it would seem to be more.
            if all[KINDS.len() - 1].0 >= 3 {
                return vec![of(Codec::TrueHd, false), of(Codec::Ac3, true)];
            }
            KINDS.into_iter().zip(all).filter(|(_, f)| f.0 >= 3).max_by_key(|(_, f)| f.1).map(|(codec, _)| of(codec, false)).into_iter().collect()
        }).collect())
    }

    /// A track for each stream.
    fn tracks(&self) -> Vec<Track> {
        self.found.iter().map(|f| Track::new(f.listed.pid, f.listed.codec, self.shared(&f.listed))).collect()
    }

    fn shared(&self, l: &Listed) -> Option<bool> {
        self.found.iter().any(|f| f.listed.pid == l.pid && f.listed.core).then_some(l.core)
    }

    /// Shows `f` the packets of all streams from here to `until`, by their numbers, as long as it says true.
    fn survey(&mut self, tracks: &mut [Track], until: u64, mut f: impl FnMut(usize, Codec, &Packet) -> bool) -> Result<()> {
        let wanted = Pids::new(tracks.iter().map(|t| t.pid));
        let (mut p, mut more) = (Packet::default(), true);
        self.packets.until = until;
        loop {
            let ran = self.packets.run(&wanted, |ts| {
                let pid = (be16(ts, 1) & 0x1fff) as u16;
                for (i, t) in tracks.iter_mut().enumerate().filter(|(_, t)| t.pid == pid) {
                    t.all(ts, &mut p, |codec, p| more &= f(i, codec, p));
                }
                if more { Then::GoOn } else { Then::Stop }
            })?;
            if ran != Ran::Lost || !self.packets.find()? {
                break;
            }
        }
        if more && self.packets.ended() {
            for (i, t) in tracks.iter_mut().enumerate() {
                t.cut_off();
                while t.pop(&mut p) {
                    f(i, t.codec, &p);
                }
            }
        }
        Ok(())
    }

    fn find_params(&mut self) -> Result<()> {
        let mut tracks = self.tracks();
        // What is known of each: what a packet said, its samples up to a packet with a stamp, and that.
        let mut known = vec![(None::<(Codec, (Params, u32))>, 0u64, None); tracks.len()];
        // Not every packet of DTS-HD says where its channels go, nor every one of AAC how many there are.
        let vague = |told: &Option<(Codec, (Params, u32))>| told.as_ref().is_none_or(|(_, (p, _))| p.channels == 0 || p.mask == 0 && p.dts == Dts::Lossless);
        for until in [NEAR, FAR] {
            if until == NEAR {
                self.packets.r.jump(self.start)?;
            }
            self.survey(&mut tracks, self.start + until, |i, codec, p| {
                let (told, samples, stamp) = &mut known[i];
                if vague(told) {
                    *told = params(codec, &p.data).map(|t| (codec, t)).filter(|(_, (p, _))| told.as_ref().is_none_or(|(_, (old, _))| p.channels > 0 && (old.channels == 0 || p.mask != 0))).or(told.take());
                }
                if stamp.is_none() {
                    *stamp = p.time;
                    *samples += if stamp.is_none() { u64::from(p.frames) } else { 0 };
                }
                known.iter().any(|(told, _, stamp)| vague(told) || stamp.is_none())
            })?;
            if known.iter().any(|(told, _, _)| told.is_some()) {
                break;
            }
        }
        for ((told, samples, stamp), (s, f)) in known.into_iter().zip(self.info.streams.iter_mut().zip(&mut self.found)) {
            let (Some((codec, (params, clock))), Some(stamp)) = (told, stamp) else { continue };
            (f.listed.codec, f.clock) = (codec, clock);
            f.first = (stamp - (samples * u64::from(CLOCK) / u64::from(clock)) as i64).rem_euclid(WRAP);
            s.params = params;
        }
        // The tables don't say whether TrueHD has its core beside it, as on discs.
        let missing = |i: usize| {
            let l = &self.found[i].listed;
            l.core && self.found[i].clock == 0 && self.found.iter().any(|f| f.listed.pid == l.pid && f.clock > 0)
        };
        for i in (0..self.found.len()).rev().filter(|i| missing(*i)).collect::<Vec<_>>() {
            self.found.remove(i);
            self.info.streams.remove(i);
        }
        Ok(())
    }

    pub fn select(&mut self, stream: usize) {
        self.track = self.found.get(stream).map(|f| Track::new(f.listed.pid, f.listed.codec, self.shared(&f.listed)));
        self.rewind = true;
    }

    /// The chosen stream's next packet into `to`, with its stamp if it has one of its own. False at the end. One of DTS may have
    /// PCM packets between, and the reverse, as the clips have it: their first bytes tell.
    pub fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if self.rewind {
            self.jump(self.start)?;
        }
        let Some(track) = &mut self.track else { bail!("no stream was chosen") };
        let wanted = Pids::new([track.pid]);
        loop {
            if track.pop(to) {
                return Ok(true);
            }
            if self.over {
                return Ok(false);
            }
            let from = self.packets.r.at();
            let ran = self.packets.run(&wanted, |ts| match track.take(ts) {
                Took::More => Then::GoOn,
                Took::Ready => Then::Stop,
                Took::Before => Then::Again,
            })?;
            self.going |= self.packets.r.at() != from;
            match ran {
                Ran::Stopped => {}
                Ran::End => {
                    // At `until` it may go on later.
                    if self.packets.ended() {
                        track.cut_off();
                    }
                    self.over = true;
                }
                Ran::Lost => {
                    // The place that was sought needn't be a packet's.
                    if self.going {
                        track.damage.push(track.stamp);
                    }
                    track.cut_off();
                    self.over = !self.packets.find()?;
                }
            }
        }
    }

    /// Goes on from this byte, or where the source lands instead, with the next PES packet that begins. All that was held is
    /// forgotten.
    pub fn jump(&mut self, to: u64) -> Result<u64> {
        let at = self.packets.r.jump(to)?;
        if let Some(t) = &mut self.track {
            t.reset();
        }
        self.packets.until = u64::MAX;
        (self.rewind, self.going, self.over) = (false, false, false);
        Ok(at)
    }

    /// The stamps at which something was missing since the last call.
    pub fn damage(&mut self) -> Vec<i64> {
        self.track.as_mut().map_or(Vec::new(), |t| std::mem::take(&mut t.damage))
    }
}

/// `Ts` for a file: its times are samples from the stream's first on.
struct File {
    ts: Ts,
    stream: usize,
    count: Count,
    /// Packets read ahead.
    ready: VecDeque<Packet>,
    /// One that is done with, for its memory.
    spare: Packet,
    /// Nothing was counted yet since it was moved.
    moved: bool,
}

/// How many packets may come before one with a stamp: more than a PES packet of TrueHD has.
const UNSTAMPED: usize = 512;

impl File {
    fn new(ts: Ts) -> Result<Self> {
        let mut s = File { ts, stream: 0, count: Count::new(0), ready: VecDeque::new(), spare: Packet::default(), moved: true };
        s.find_ends()?;
        s.select(0);
        Ok(s)
    }

    /// A stamp as a number of samples.
    fn samples(&self, stream: usize, stamp: i64) -> i64 {
        let f = &self.ts.found[stream];
        // They are those of a day at most, so that what is far behind is before the start.
        let ticks = (stamp - f.first + WRAP / 2).rem_euclid(WRAP) - WRAP / 2;
        (ticks * i64::from(f.clock) + i64::from(CLOCK) / 2).div_euclid(CLOCK.into())
    }

    /// How long the streams are, by the last stamps.
    fn find_ends(&mut self) -> Result<()> {
        let (start, len) = (self.ts.start, self.ts.packets.r.len());
        let mut ends = vec![None; self.ts.found.len()];
        for back in [1 << 20, 4 << 20, 16 << 20] {
            let mut tracks = self.ts.tracks();
            self.ts.packets.r.jump(len.saturating_sub(back).max(start))?;
            self.ts.packets.find()?;
            self.ts.survey(&mut tracks, u64::MAX, |i, _, p| {
                let end: &mut Option<(i64, i64)> = &mut ends[i];
                match (p.time, &mut *end) {
                    (Some(t), _) => *end = Some((t, p.frames.into())),
                    (None, Some((_, n))) => *n += i64::from(p.frames),
                    _ => {}
                }
                true
            })?;
            if ends.iter().zip(&self.ts.found).all(|(e, f)| e.is_some() || f.clock == 0) || back >= len {
                break;
            }
        }
        for (i, end) in ends.into_iter().enumerate() {
            if self.ts.found[i].clock == 0 {
                continue;
            }
            let end = if let Some((stamp, n)) = end { Some(self.samples(i, stamp) + n) } else { self.early_end(i)? };
            let length = end.filter(|l| *l > 0);
            let s = &mut self.ts.info.streams[i];
            (s.clock, s.length) = (self.ts.found[i].clock, length.map_or(Length::Unknown, Length::Given));
        }
        Ok(())
    }

    /// The end of a stream that has nothing near the file's: looks for the last place that has some of it.
    fn early_end(&mut self, stream: usize) -> Result<Option<i64>> {
        self.select(stream);
        let (mut low, mut high) = (self.ts.start, self.ts.packets.r.len());
        while high - low > 1 << 20 {
            let half = low + (high - low) / 2;
            *(if self.time_at(half, NEAR)?.is_some() { &mut low } else { &mut high }) = half;
        }
        self.time_at(low, NEAR)?;
        self.ts.packets.until = high.saturating_add(NEAR);
        let (mut p, mut end) = (Packet::default(), None);
        for over in [false, true] {
            // Nothing comes behind the last one that would show it to be whole.
            if let Some(t) = self.ts.track.as_mut().filter(|_| over) {
                t.cut_off();
            }
            while self.read(&mut p)? {
                end = p.time.map(|t| t + i64::from(p.frames)).or(end);
            }
        }
        Ok(end)
    }

    /// Reads on until the time is known, and gives all packets up to there theirs.
    fn read_ahead(&mut self) -> Result<bool> {
        loop {
            let mut p = std::mem::take(&mut self.spare);
            if !self.ts.read(&mut p)? {
                return Ok(!self.ready.is_empty());
            }
            let n = p.frames;
            let mut stamp = p.time.map(|t| self.samples(self.stream, t));
            if let Some(t) = stamp.as_mut().filter(|_| std::mem::take(&mut self.moved)) {
                // Stamps aren't exact to the sample, but packets are of one length.
                let whole = (*t + i64::from(n / 2)).div_euclid(i64::from(n.max(1))) * i64::from(n);
                if whole.abs_diff(*t) <= u64::from(self.ts.found[self.stream].clock / (CLOCK / 2) + 1) {
                    *t = whole;
                }
            }
            p.time = self.count.time(stamp, n);
            let known = p.time.is_some();
            if let Some(mut at) = p.time {
                for p in self.ready.iter_mut().rev().take_while(|p| p.time.is_none()) {
                    at -= i64::from(p.frames);
                    p.time = Some(at);
                }
            }
            self.ready.push_back(p);
            if known || self.ready.len() >= UNSTAMPED {
                return Ok(true);
            }
        }
    }

    /// Goes to a byte, and says which time the first packet from there on has. None: there is none, or it is further than that.
    fn time_at(&mut self, byte: u64, far: u64) -> Result<Option<i64>> {
        self.ts.jump(byte)?;
        // What is only looked at isn't missed.
        self.ts.damage();
        self.ts.packets.until = byte.saturating_add(far);
        self.ready.clear();
        self.count.reset();
        self.moved = true;
        self.read_ahead()?;
        self.ts.packets.until = u64::MAX;
        self.ts.over = false;
        Ok(self.ready.front().and_then(|p| p.time))
    }

    /// `Demux::seek`.
    fn go(&mut self, to: i64) -> Result<()> {
        let Some(s) = self.ts.info.streams.get(self.stream) else { bail!("no stream was chosen") };
        let (params, second) = (s.params.clone(), i64::from(s.clock));
        let codec = params.codec.unwrap_or(Codec::Pcm(super::Pcm { bits: 16, kind: super::PcmKind::Signed, big: true }));
        let (start, size) = (self.ts.start, self.ts.packets.form.size as u64);
        let (mut low, mut high) = (start, self.ts.packets.r.len());
        let mut first = self.time_at(start, FAR)?;
        let to = to.saturating_sub(preroll(&params, self.ready.front().map_or(0, |p| p.frames)));
        let mut near = first;
        while high - low > (1 << 20) && near.is_some_and(|t| to.saturating_sub(t) > second / 2) {
            let half = low + (high - low) / 2 / size * size;
            match self.time_at(half, NEAR)? {
                Some(t) if t <= to => (low, near) = (half, Some(t)),
                _ => high = half,
            }
            first = None;
        }
        if first.is_none() {
            self.time_at(low, NEAR)?;
        }
        // On to the last packet before it from which it can be decoded. In MLP that is one with a sync.
        let begins = |p: &Packet| !matches!(codec, Codec::TrueHd | Codec::Mlp) || frames::params(codec, &p.data).is_some();
        let mut at = 0;
        loop {
            while let Some(p) = self.ready.get(at) {
                if p.time.is_some_and(|t| t > to) {
                    return Ok(());
                }
                if begins(p) {
                    self.ready.drain(..at);
                    at = 0;
                }
                at += 1;
            }
            let had = self.ready.len();
            self.read_ahead()?;
            if self.ready.len() == had {
                return Ok(());
            }
        }
    }
}

impl Demux for File {
    fn info(&self) -> &Info {
        &self.ts.info
    }

    fn select(&mut self, stream: usize) {
        self.stream = stream;
        self.ts.select(stream);
        self.ready.clear();
        self.moved = true;
        // The stamps are rounded, or somewhat off.
        self.count = Count::new(i64::from(self.ts.found.get(stream).map_or(0, |f| f.clock)) / 1000);
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if self.ready.is_empty() && !self.read_ahead()? {
            return Ok(false);
        }
        if let Some(p) = self.ready.pop_front() {
            self.spare = std::mem::replace(to, p);
        }
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let noted = self.ts.damage();
        let went = self.go(to);
        if let Some(t) = &mut self.ts.track {
            t.damage.splice(..0, noted);
        }
        went
    }

    fn damage(&mut self) -> Vec<i64> {
        self.ts.damage().into_iter().map(|t| self.samples(self.stream, t)).collect()
    }
}

#[cfg(test)]
mod tests;
