//! Bitstreams that go as 16-bit stereo PCM, in WAV, W64 or AIFF: DTS as on CDs, and the bursts of IEC 61937 (S/PDIF) with AC-3, DTS, MPEG
//! audio or AAC in them.
//!
//! Their frames are as far apart as the PCM they stand for is long. So where one stands tells its time: silence before the
//! first and between others counts as such, and leaves holes between the packets' times. A seek is a matter of arithmetic.

use crate::demux::frames::{self, ac3, dts, framer, Framer};
use crate::demux::{preroll, Codec, Demux, Info, Length, Packet, Params, Reader, Stream};
use anyhow::Result;
use std::collections::VecDeque;

const CHUNK: usize = 32 << 10;
/// Bytes of a sample of both channels.
const FRAME: u64 = 4;
/// How far into the sound a stream is looked for that begins with silence, as `pcm` does: six seconds of a CD.
const SEARCHED: u64 = 1 << 20;
/// How much of what isn't silent is looked at: several of the longest frames there are.
const SAMPLE: usize = 128 << 10;

/// What a stretch of PCM turns out to be.
pub enum Found {
    Nothing,
    /// Frames of DTS that follow each other without regard to the PCM.
    Packed,
    Paced(Start),
}

pub struct Start {
    framer: Box<dyn Framer>,
    params: Params,
    /// Samples of PCM a second at the pace of the sound, whatever the header says.
    clock: u32,
    lead: i64,
    /// Bytes from one frame to the next.
    apart: u64,
}

/// Reads from `from` on, and leaves the reader anywhere.
pub fn find(r: &mut Reader, from: u64, to: u64) -> Result<Found> {
    r.seek(from)?;
    let mut b = Vec::new();
    // Whole samples that are silent are left out.
    while b.is_empty() && r.at() < to.min(from + SEARCHED) {
        let n = (to - r.at()).min(CHUNK as u64) as usize;
        if r.append(&mut b, n)? == 0 {
            break;
        }
        let silent = b.iter().take_while(|v| **v == 0).count();
        if silent == b.len() {
            b.clear();
        }
    }
    let more = (to - r.at().min(to)).min((SAMPLE - b.len().min(SAMPLE)) as u64) as usize;
    r.append(&mut b, more)?;
    if b.windows(4).any(|w| w == SYNC) {
        let mut f = Bursts::default();
        let found = packets(&mut f, &b);
        if let (Some(kind), true) = (f.kind, follow(&found, r.at() >= to)) {
            for (_, p) in &found {
                let Some(params) = frames::params(kind.codec, &p.data) else { continue };
                let samples = frames_in(kind.codec, &p.data);
                if samples > 0 && params.rate > 0 {
                    // A frame of E-AC-3 takes four times as long as the sound in it, and so on.
                    let own = if kind.codec == Codec::Dts { dts::clock(&p.data).unwrap_or(params.rate) } else { params.rate };
                    let clock = (u64::from(own) * u64::from(kind.ticks) / u64::from(samples)) as u32;
                    return Ok(Found::Paced(start(Box::new(Bursts::default()), params, clock, kind.ticks)));
                }
            }
        }
    }
    let mut f = framer(Codec::Dts).expect("DTS has one");
    let found = packets(&mut *f, &b);
    let paced = found.windows(2).filter(|w| w[1].0 - w[0].0 == FRAME * u64::from(w[0].1.frames)).count();
    if !follow(&found, r.at() >= to) {
        return Ok(Found::Nothing);
    }
    if 2 * paced < found.len() - 1 {
        return Ok(Found::Packed);
    }
    // The first packet may be damaged.
    for (_, p) in &found {
        if let (Some(params), Some(clock)) = (frames::params(Codec::Dts, &p.data), dts::clock(&p.data)) {
            f.reset();
            return Ok(Found::Paced(start(f, params, clock, p.frames)));
        }
    }
    Ok(Found::Nothing)
}

fn start(framer: Box<dyn Framer>, params: Params, clock: u32, ticks: u32) -> Start {
    let clock = clock.max(1);
    let lead = match params.codec {
        Some(Codec::Dts) => preroll(&params, ticks) * i64::from(clock) / i64::from(params.rate.max(1)),
        _ => preroll(&params, ticks),
    };
    Start { framer, lead, params, clock, apart: FRAME * u64::from(ticks) }
}

/// The packets in `b`, and where they stand.
fn packets(f: &mut dyn Framer, b: &[u8]) -> Vec<(u64, Packet)> {
    let (mut out, mut p) = (Vec::new(), Packet::default());
    f.push(b, None);
    f.end();
    while f.pop(&mut p) {
        out.push((f.at(), std::mem::take(&mut p)));
    }
    out
}

/// One alone is only believed when there is no room for another.
fn follow(found: &[(u64, Packet)], whole: bool) -> bool {
    found.len() > 1 || whole && !found.is_empty()
}

/// The samples of a channel in a burst.
fn frames_in(codec: Codec, data: &[u8]) -> u32 {
    let Some(mut f) = framer(codec) else { return 0 };
    packets(&mut *f, data).iter().map(|(_, p)| p.frames).sum()
}

pub struct Disc {
    r: Reader,
    from: u64,
    to: u64,
    framer: Box<dyn Framer>,
    /// Where the framer's bytes begin.
    base: u64,
    /// Where the next frame should be.
    next: u64,
    ended: bool,
    lead: i64,
    apart: u64,
    /// Read already.
    held: VecDeque<Packet>,
    damage: Vec<i64>,
    buf: Vec<u8>,
    info: Info,
}

impl Disc {
    pub fn open(r: Reader, from: u64, to: u64, s: Start, told: impl FnOnce(Stream) -> Info) -> Result<Box<dyn Demux>> {
        let length = Length::Exact(((to - from) / FRAME) as i64);
        let stream = Stream { clock: s.clock, length, default: true, tags: Vec::new(), params: s.params };
        let mut d = Disc { r, from, to, framer: s.framer, base: from, next: from, ended: false, lead: s.lead, apart: s.apart, held: VecDeque::new(), damage: Vec::new(), buf: Vec::new(), info: told(stream) };
        d.jump(from)?;
        Ok(Box::new(d))
    }

    fn jump(&mut self, to: u64) -> Result<()> {
        self.r.seek(to)?;
        self.framer.reset();
        self.held.clear();
        (self.base, self.next, self.ended) = (to, to, false);
        Ok(())
    }

    fn time(&self, at: u64) -> i64 {
        ((at - self.from) / FRAME) as i64
    }

    fn take(&mut self, to: &mut Packet) -> Result<bool> {
        while !self.framer.pop(to) {
            if self.ended {
                return Ok(false);
            }
            let n = self.to.saturating_sub(self.r.at()).min(CHUNK as u64) as usize;
            self.buf.resize(n, 0);
            let got = self.r.read(&mut self.buf)?;
            self.framer.push(&self.buf[..got], None);
            if got < CHUNK {
                self.ended = true;
                self.framer.end();
            }
        }
        let at = self.base + self.framer.at();
        // Before the first one after a seek there is always something.
        if at > self.next && self.next > self.base && !self.silent(self.next, at)? {
            self.damage.push(self.time(self.next));
        }
        to.time = Some(self.time(at));
        self.next = at + FRAME * u64::from(to.frames);
        Ok(true)
    }

    fn silent(&mut self, from: u64, to: u64) -> Result<bool> {
        let back = self.r.at();
        self.r.seek(from)?;
        let silent = self.r.peek((to - from).min(4096) as usize)?.iter().all(|b| *b == 0);
        self.r.seek(back)?;
        Ok(silent)
    }
}

impl Demux for Disc {
    fn info(&self) -> &Info {
        &self.info
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        match self.held.pop_front() {
            Some(p) => *to = p,
            None => return self.take(to),
        }
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let last = (self.to - self.from) / FRAME;
        let want = (to.saturating_sub(self.lead)).clamp(0, last as i64);
        // The framer finds its feet within one frame.
        self.jump(self.from + (want as u64 * FRAME).saturating_sub(2 * self.apart))?;
        let mut before = None;
        loop {
            let mut p = Packet::default();
            if !self.take(&mut p)? {
                break;
            }
            if p.time.is_some_and(|t| t > want) {
                self.held.extend(before.take());
                self.held.push_back(p);
                break;
            }
            before = Some(p);
        }
        self.held.extend(before);
        self.damage.clear();
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

/// Pa and Pb, in words with the low byte first.
const SYNC: [u8; 4] = [0x72, 0xf8, 0x1f, 0x4e];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Burst {
    codec: Codec,
    /// Samples of PCM from this burst to the next.
    ticks: u32,
    /// Its length is in bytes and not in bits.
    bytes: bool,
}

impl Burst {
    /// By Pc, the word that says what is in it.
    fn new(pc: u16) -> Option<Burst> {
        let new = |codec, ticks| Some(Burst { codec, ticks, bytes: false });
        match pc & 0x7f {
            1 => new(Codec::Ac3, 1536),
            4 => new(Codec::Mp2, 384),
            5 | 6 | 10 => new(Codec::Mp3, 1152),
            7 => new(Codec::Aac, 1024),
            8 => new(Codec::Mp2, 768),
            9 => new(Codec::Mp2, 2304),
            11 => new(Codec::Dts, 512),
            12 => new(Codec::Dts, 1024),
            13 => new(Codec::Dts, 2048),
            17 => Some(Burst { codec: Codec::Dts, ticks: 512 << (pc >> 8 & 7).min(5), bytes: true }),
            21 => Some(Burst { codec: Codec::Eac3, ticks: 6144, bytes: true }),
            _ => None,
        }
    }
}

/// Takes the packets out of bursts, those of the first one's kind.
#[derive(Default)]
struct Bursts {
    kind: Option<Burst>,
    buf: Vec<u8>,
    from: usize,
    base: u64,
    given: u64,
    ended: bool,
}

/// The four words before the data.
const HEAD: usize = 8;

impl Bursts {
    fn pass(&mut self, n: usize) {
        self.from += n;
    }
}

impl Framer for Bursts {
    fn push(&mut self, data: &[u8], _: Option<i64>) {
        self.buf.drain(..self.from);
        self.base += self.from as u64;
        self.from = 0;
        self.buf.extend_from_slice(data);
    }

    fn end(&mut self) {
        self.ended = true;
    }

    fn reset(&mut self) {
        *self = Bursts { kind: self.kind, buf: std::mem::take(&mut self.buf), ..Default::default() };
        self.buf.clear();
    }

    fn at(&self) -> u64 {
        self.given
    }

    fn pop(&mut self, to: &mut Packet) -> bool {
        loop {
            let b = &self.buf[self.from..];
            let Some(at) = b.windows(HEAD).position(|w| w.starts_with(&SYNC)) else {
                self.pass(b.len().saturating_sub(HEAD - 1));
                return false;
            };
            let head = &b[at..];
            let word = |i: usize| u16::from_le_bytes([head[2 * i], head[2 * i + 1]]);
            let len = usize::from(word(3));
            let Some(kind) = Burst::new(word(2)).filter(|k| self.kind.is_none_or(|s| s.codec == k.codec) && len > 0) else {
                self.pass(at + 4);
                continue;
            };
            let len = if kind.bytes { len } else { len.div_ceil(8) };
            let end = HEAD + len.next_multiple_of(2);
            if head.len() < end {
                if self.ended {
                    self.pass(at + 4);
                    continue;
                }
                self.pass(at);
                return false;
            }
            to.data.clear();
            to.data.extend_from_slice(&head[HEAD..end]);
            ac3::turn(&mut to.data);
            to.data.truncate(len);
            // DTS-HD has a start code and a length of its own in there.
            if let (Codec::Dts, true, Some([1, 0, 0, 0, 0, 0, 0, 0, 0xfe, 0xfe, a, b])) = (kind.codec, kind.bytes, to.data.first_chunk::<12>()) {
                let len = usize::from(u16::from_be_bytes([*a, *b]));
                to.data.drain(..12);
                to.data.truncate(len);
            }
            (to.time, to.frames, to.end) = (None, kind.ticks, None);
            self.kind = Some(kind);
            self.pass(at);
            self.given = self.base + self.from as u64;
            self.from += end;
            return true;
        }
    }
}
