//! Sound from packets that barfoo decodes itself: ALAC, TTA, Monkey's Audio, TAK, WMA Lossless, WavPack in Matroska, and PCM from any
//! container.
//!
//! Samples are counted. A packet's own time only counts at the beginning, after a seek, after damage and where it shows a hole, as a
//! container's clock may be a rough one.

use super::{PcmFormat, FAILURES_IN_A_ROW};
use crate::demux::{self, Codec, Length, Packet, PacketDecoder};
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::ops::Range;

/// Frames of silence given at once.
const QUIET: i64 = 1 << 16;
/// A hole that is longer isn't believed where the file doesn't say how long it is, in seconds.
const LONG: i64 = 10;
/// No time is later, in samples: a damaged file may tell any.
const FAR: i128 = 1 << 60;
/// Packets given to a decoder at once, at most.
const MOST: usize = 32;
/// How many packets' times are kept: a frame of WMA Lossless may begin that many before the one it ends in.
const KEPT: usize = 256;

/// What comes next.
enum Piece {
    Quiet(i64),
    /// Where it is in `made`.
    Sound(Range<usize>),
}

pub struct Packets {
    input: demux::Input,
    dec: Box<dyn PacketDecoder>,
    /// No rate until something was decoded.
    pub fmt: PcmFormat,
    float: Option<u8>,
    /// How many i32 a sample of all channels takes.
    stride: usize,
    /// Read and decoded together. Their memory is used again.
    lot: Vec<Packet>,
    done: Vec<Result<usize>>,
    made: Vec<i32>,
    pieces: VecDeque<Piece>,
    times: VecDeque<Option<i64>>,
    /// Samples are counted from what is heard first. Where what is decoded next goes, if that is known, and how many samples failed
    /// just before that.
    next: Option<i64>,
    lost: i64,
    /// What `pieces` holds, and where the sound ends if the file says so to the sample.
    from: i64,
    to: i64,
    end: Option<i64>,
    /// Nothing before this is heard.
    heard: i64,
    /// Samples in a packet, if they lie at multiples of that.
    unit: i64,
    begun: bool,
    /// Where the first sound since then was.
    first: Option<i64>,
    ended: bool,
    failures: u32,
    failed: Option<anyhow::Error>,
    damage: Vec<f64>,
    /// What was last read, interleaved and left-justified, and where it starts. Floats are as `pcm::Unpacker` gives them.
    pub data: Vec<i32>,
    at: i64,
}

impl Packets {
    pub fn open(input: demux::Input) -> Result<Self> {
        let dec = demux::decoder(&input.stream().params)?;
        let fmt = PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None };
        let mut s = Packets {
            input, dec, fmt, float: None, stride: 1, lot: Vec::new(), done: Vec::new(), made: Vec::new(), pieces: VecDeque::new(), times: VecDeque::new(),
            next: None, lost: 0, from: 0, to: 0, end: None, heard: 0, unit: 0, begun: false, first: None, ended: false, failures: 0, failed: None, damage: Vec::new(),
            data: Vec::new(), at: 0,
        };
        while !s.pieces.iter().any(|p| matches!(p, Piece::Sound(_))) {
            if let Some(e) = s.failed.take() {
                return Err(e);
            }
            if s.ended {
                return Err(anyhow!("no sound that can be decoded"));
            }
            s.more();
        }
        Ok(s)
    }

    pub fn codec(&self) -> &'static str {
        self.input.stream().params.codec.map_or("", |c| c.name())
    }

    pub fn float_bits(&self) -> Option<u8> {
        self.float
    }

    /// How long it should be, in seconds, where that is certain.
    pub fn declared(&self) -> Option<f64> {
        self.input.declared()
    }

    /// How long it is, in seconds, where that is certain.
    pub fn sure_length(&self) -> Option<f64> {
        self.input.sure_length()
    }

    fn seconds(&self, sample: i64) -> f64 {
        sample as f64 / f64::from(self.fmt.rate.max(1))
    }

    /// Where the block in `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.seconds(self.at)
    }

    pub fn damage(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.damage)
    }

    fn samples(&self, ticks: i64) -> i64 {
        let clock = i128::from(self.input.stream().clock.max(1));
        ((i128::from(ticks) * i128::from(self.fmt.rate) * 2 + clock).div_euclid(clock * 2)).clamp(-FAR, FAR) as i64
    }

    /// Where so many samples go that have this time. It doesn't count if it is off by no more than half of them.
    fn place(&self, time: Option<i64>, frames: i64) -> i64 {
        let rate = i64::from(self.fmt.rate.max(1));
        let clock = i64::from(self.input.stream().clock.max(1));
        let expected = self.next.map(|n| n + self.lost);
        let Some(mut t) = time else { return expected.unwrap_or(self.to) };
        // One that is only as exact as the container's clock.
        let rough = if clock % rate == 0 { 0 } else { rate / clock + 1 };
        if rough > 0 && self.unit > 0 {
            let whole = (t + self.unit / 2).div_euclid(self.unit) * self.unit;
            t = if whole.abs_diff(t) <= rough as u64 { whole } else { t };
        }
        let before = expected.unwrap_or(self.to);
        // A hole.
        let known = self.input.sure_length().is_some_and(|l| self.seconds(t) <= l);
        if t > before && !known && t - before > LONG * rate {
            return before;
        }
        let Some(expected) = expected else { return t };
        let far = t.abs_diff(expected) > (frames / 2).max(2 * rough).max(rate / 500) as u64;
        if far && (t > expected || self.lost > 0 && self.next.is_some_and(|n| t >= n)) { t } else { expected }
    }

    /// `frames` from `place` on come next: those in `made` from `word` on, or silence.
    fn add(&mut self, place: i64, frames: i64, word: Option<usize>) {
        let (start, stop) = (place.max(self.to), place.saturating_add(frames).min(self.end.unwrap_or(i64::MAX)));
        if start >= stop {
            return;
        }
        if start > self.to {
            self.pieces.push_back(Piece::Quiet(start - self.to));
        }
        self.to = stop;
        let Some(word) = word else { return self.pieces.push_back(Piece::Quiet(stop - start)) };
        let (from, to) = (word + (start - place) as usize * self.stride, word + (stop - place) as usize * self.stride);
        match self.pieces.back_mut() {
            Some(Piece::Sound(r)) if r.end == from => r.end = to,
            _ => self.pieces.push_back(Piece::Sound(from..to)),
        }
    }

    /// Reads and decodes some packets more. What goes wrong is in `failed`, for when what came before was given.
    fn more(&mut self) {
        // Just after a seek the first one alone, so that sound comes soon.
        let most = if self.begun { self.dec.at_once().clamp(1, MOST) } else { 1 };
        let mut n = 0;
        while n < most && !self.ended {
            if self.lot.len() == n {
                self.lot.push(Packet::default());
            }
            match self.input.read(&mut self.lot[n]) {
                Ok(true) => n += 1,
                Ok(false) => self.ended = true,
                Err(e) => {
                    self.failed = Some(e);
                    break;
                }
            }
        }
        self.made.clear();
        if n == 1 {
            self.done.push(self.dec.decode(&self.lot[0].data, &mut self.made));
        } else if n > 1 {
            let packets: [&[u8]; MOST] = std::array::from_fn(|i| self.lot.get(i).map_or(&[][..], |p| &p.data));
            self.dec.decode_many(&packets[..n], &mut self.made, &mut self.done);
        }
        if let (0, Some(fmt)) = (self.fmt.rate, self.dec.format()) {
            self.float = self.dec.float_bits();
            self.stride = usize::from(fmt.channels) * if self.float == Some(64) { 2 } else { 1 };
            self.fmt = fmt;
            if let Length::Exact(l) = self.input.stream().length {
                self.end = Some(self.samples(l));
            }
        }
        if self.input.stream().params.codec == Some(Codec::Tak) && self.dec.format().is_some_and(|f| (f.rate, f.channels) != (self.fmt.rate, self.fmt.channels)) {
            // Its frames may bring a format of their own. Those after it are taken for the file's again.
            self.dec.reset();
            self.made.clear();
            self.done.iter_mut().for_each(|d| *d = Err(anyhow!("TAK that changes its format")));
        }
        let first = self.seconds(self.heard);
        self.damage.extend(self.input.damage().into_iter().filter(|t| *t >= first));
        let (mut done, mut word) = (std::mem::take(&mut self.done), 0);
        for (i, got) in done.drain(..).enumerate() {
            let time = self.lot[i].time.map(|t| self.samples(t));
            if self.times.len() == KEPT {
                self.times.pop_front();
            }
            self.times.push_back(time);
            match got {
                Ok(0) => {}
                Ok(frames) => {
                    let n = frames as i64;
                    let place = match self.dec.behind() {
                        0 => self.place(time, n),
                        // This packet has the time of the first frame that begins in it, which is where these end. The packet they
                        // began in has that of a frame that may not have been decodable.
                        b => self.place(time.map(|t| t - n).or_else(|| self.times.iter().rev().nth(b).copied().flatten()), 0),
                    };
                    if place == 0 && self.unit == 0 {
                        self.unit = frames as i64;
                    }
                    self.first.get_or_insert(place);
                    let stop = self.lot[i].end.map_or(i64::MAX, |e| self.samples(e));
                    let heard = (frames as i64).min(stop.saturating_sub(place)).max(0);
                    self.add(place, heard, Some(word));
                    word += frames * self.stride;
                    (self.next, self.lost, self.begun, self.failures) = (Some(place + heard), 0, true, 0);
                }
                Err(e) => {
                    self.failures += 1;
                    if self.failures >= FAILURES_IN_A_ROW {
                        self.failed = Some(e.context(format!("the decoder failed {} times in a row", self.failures)));
                        self.ended = true;
                    }
                    if self.fmt.rate == 0 {
                        continue;
                    }
                    let frames = i64::from(self.lot[i].frames).min(LONG * i64::from(self.fmt.rate));
                    let place = self.place(time, frames);
                    if place + frames.max(1) > self.heard {
                        self.damage.push(self.seconds(place));
                    }
                    self.lost += place - self.next.map_or(place, |n| n + self.lost) + frames;
                    self.next.get_or_insert(place);
                }
            }
        }
        self.done = done;
        if self.ended && self.fmt.rate > 0 {
            let word = self.made.len();
            if self.dec.finish(&mut self.made).is_err() {
                self.damage.push(self.seconds(self.next.unwrap_or(self.to)));
            }
            let time = if self.next.is_none() { self.times.back().copied().flatten() } else { None };
            let (place, frames) = (self.place(time, 0), (self.made.len() - word) / self.stride);
            self.first.get_or_insert(place);
            self.add(place - self.lost, self.lost, None);
            self.add(place, frames as i64, Some(word));
        }
    }

    /// Reads the next block into `data`. False at the end.
    pub fn read(&mut self) -> Result<bool> {
        self.data.clear();
        while self.pieces.is_empty() {
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
            if self.ended || self.end.is_some_and(|e| self.to >= e) {
                return Ok(false);
            }
            self.more();
        }
        self.at = self.from;
        match self.pieces.pop_front().context("nothing was decoded")? {
            Piece::Quiet(n) => {
                self.data.resize(n.min(QUIET) as usize * self.stride, 0);
                if n > QUIET {
                    self.pieces.push_front(Piece::Quiet(n - QUIET));
                }
            }
            Piece::Sound(r) if self.pieces.is_empty() => {
                std::mem::swap(&mut self.data, &mut self.made);
                self.data.truncate(r.end);
                self.data.drain(..r.start);
            }
            Piece::Sound(r) => self.data.extend_from_slice(&self.made[r]),
        }
        self.from += (self.data.len() / self.stride) as i64;
        Ok(true)
    }

    /// The next block starts exactly at `secs`, unless the sound is over by then.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let to = (secs.max(0.0) * f64::from(self.fmt.rate)).round() as i64;
        let mut back = 0.0;
        loop {
            self.go(to, back)?;
            if self.input.stream().params.codec != Some(Codec::WmaLossless) {
                return Ok(());
            }
            // Decoding can only begin with a packet's first frame. The container just says that there is one in the packet that could be
            // decoded alone, so this may take a few of them.
            while !self.begun && !self.ended && self.failed.is_none() {
                self.more();
            }
            if self.first.is_some_and(|f| f <= to) || back >= self.seconds(to) {
                return Ok(());
            }
            back = back * 2.0 + 2.0;
        }
    }

    /// Begins at `to`, with packets from so many seconds before.
    fn go(&mut self, to: i64, back: f64) -> Result<()> {
        self.input.seek((self.seconds(to) - back).max(0.0))?;
        self.input.damage();
        self.dec.reset();
        self.pieces.clear();
        self.times.clear();
        self.damage.clear();
        self.data.clear();
        (self.from, self.to, self.heard) = (to, to, to);
        (self.next, self.first, self.lost, self.begun, self.ended, self.failures, self.failed) = (None, None, 0, false, false, 0, None);
        Ok(())
    }
}
