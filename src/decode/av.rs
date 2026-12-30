//! What libavcodec decodes, on its way to a track's format: where its frames lie, what is missing between them, and frames of
//! another kind than the first.

use super::{PcmFormat, Resampler};
use crate::avcodec::{Decoder, Sample};
use crate::demux::Packet;
use crate::fit::{Fit, Kind};
use anyhow::{Context, Result};

/// Samples of silence given at once.
const QUIET: i64 = 1 << 15;

/// What becomes of a hole that the frames' times show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Holes {
    /// Nothing.
    Leave,
    /// Silence, where packets are missing. Times may be rough: less than 10 ms is no hole, and more than 10 s isn't believed.
    Fill,
    /// The stream goes as PCM, and its place there is its time: silence of any length, also at the end, and nothing twice.
    Exact,
}

/// A frame's kind, and how its samples are stored.
#[derive(Clone, PartialEq)]
struct Stored {
    kind: Kind,
    sample: Sample,
    planar: bool,
}

/// A stretch of a stream: a frame, or silence.
pub struct Block {
    pub frames: usize,
    pub rate: u32,
    /// Where it begins, in seconds, where that is known.
    pub at: Option<f64>,
    silent: bool,
}

pub struct Av {
    pub dec: Decoder,
    /// Files' packets are read into this one.
    pub packet: Packet,
    holes: Holes,
    /// The first frame's, which the track's format was made from, and the last one's.
    own: Option<Stored>,
    now: Option<Stored>,
    /// Brings frames of other kinds to the track's format, and whether the last block went through it.
    fit: Fit,
    fitted: bool,
    /// Samples are counted from what is heard first. Where what comes next should lie by what was given, and where the last frame
    /// ended by its own time.
    due: Option<i64>,
    after: i64,
    /// Silence that comes before the frame that was received last, whether that wasn't given yet, how much of it was heard
    /// already, and where the rest begins.
    quiet: i64,
    held: bool,
    cut: usize,
    start: Option<f64>,
    over: bool,
    /// How many times as loud it is made, where nothing resamples it.
    pub gain: f64,
}

impl Av {
    pub fn new(dec: Decoder, holes: Holes, precision: u8) -> Self {
        Av {
            dec, holes, packet: Packet::default(), own: None, now: None, fit: Fit::new(precision), fitted: false,
            due: Some(0), after: 0, quiet: 0, held: false, cut: 0, start: None, over: false, gain: 1.0,
        }
    }

    /// Is there something to be given, without another frame?
    pub fn waits(&self) -> bool {
        self.quiet > 0 || self.held
    }

    pub fn exact(&self) -> bool {
        self.holes == Holes::Exact
    }

    /// The format that the stream is delivered in, unless it is resampled, and how its samples are stored.
    pub fn format(&self) -> Option<(PcmFormat, Sample, bool)> {
        self.own.as_ref().map(|o| (o.kind.format(), o.sample, o.planar))
    }

    /// The last frame's format becomes the track's.
    pub fn adopt(&mut self) {
        self.own = self.now.clone();
    }

    /// Is the last frame of another kind than the first?
    pub fn odd(&self) -> bool {
        self.now != self.own
    }

    /// Did what was given last go through `fit`?
    pub fn fitted(&self) -> bool {
        self.fitted
    }

    pub fn rate(&self) -> u32 {
        self.now.as_ref().map_or(0, |n| n.kind.rate)
    }

    /// The decoder gave a frame. False when nothing of it is to be heard.
    pub fn arrived(&mut self) -> bool {
        let Some(f) = self.dec.frame() else { return false };
        let new = Stored { kind: f.kind(), sample: f.sample, planar: f.planar };
        let rate = i64::from(f.rate.max(1));
        let len = f.len as i64;
        (self.quiet, self.cut) = (0, 0);
        // Times are samples of the first kind's rate.
        let own = self.own.get_or_insert_with(|| new.clone()).kind.rate;
        let same = new.kind.rate == own && self.now.as_ref().is_none_or(|n| n.kind.rate == own);
        let due = self.due.filter(|_| same);
        match (f.at, due) {
            (Some(at), Some(due)) => {
                let gap = at - due;
                self.after = match self.holes {
                    Holes::Exact => {
                        (self.quiet, self.cut) = (gap.max(0), (-gap).clamp(0, len) as usize);
                        self.due = Some(due.max(at + len));
                        at + len
                    }
                    _ => {
                        // Times that waver around the right ones make no holes, and a clock that is a little slow none that grow.
                        let hole = gap.min(at - self.after);
                        if self.holes == Holes::Fill && (rate / 100..=10 * rate).contains(&hole) {
                            self.quiet = hole;
                        }
                        self.due = Some(if gap.abs() > 10 * rate { at } else { due + self.quiet } + len);
                        at + len
                    }
                };
            }
            (Some(at), None) => (self.due, self.after) = (Some(at + len), at + len),
            (None, Some(due)) => (self.due, self.after) = (Some(due + len), due + len),
            (None, None) => self.due = None,
        }
        let f = f.after(self.cut);
        let counted = f.at.filter(|_| self.holes != Holes::Leave).map(|a| a as f64 / rate as f64);
        self.start = f.secs.or(counted);
        self.held = f.len > 0;
        self.now = Some(new);
        self.waits()
    }

    /// Nothing more comes. True when silence is still missing up to `end`; `from` is where that begins if nothing was decoded.
    pub fn ended(&mut self, end: Option<f64>, from: f64) -> bool {
        let rate = f64::from(self.rate());
        let Some(end) = end.filter(|_| self.exact() && !std::mem::replace(&mut self.over, true)) else { return false };
        let due = self.due.unwrap_or((from * rate).round() as i64);
        self.quiet = ((end * rate).round() as i64 - due).max(0);
        self.start = Some((due + self.quiet) as f64 / rate.max(1.0));
        self.quiet > 0
    }

    /// What comes next.
    pub fn next(&mut self) -> Option<Block> {
        let rate = self.rate();
        if self.quiet > 0 {
            let at = self.start.map(|s| s - self.quiet as f64 / f64::from(rate.max(1)));
            let n = self.quiet.min(QUIET);
            self.quiet -= n;
            return Some(Block { frames: n as usize, rate, at, silent: true });
        }
        if !std::mem::take(&mut self.held) {
            return None;
        }
        let frames = self.dec.frame()?.len - self.cut;
        Some(Block { frames, rate, at: self.start, silent: false })
    }

    /// Makes output of what `next` gave, but for its first `early` samples.
    pub fn make(&mut self, block: &Block, early: usize, resampler: Option<&mut Resampler>, to: &PcmFormat) -> Result<Vec<i32>> {
        let (odd, mut out) = (self.odd(), Vec::new());
        let mut resampler = resampler;
        if odd != self.fitted {
            // What went another way before comes first.
            if self.fitted {
                self.fit.finish(&mut out, to)?;
            } else if let Some(r) = &mut resampler {
                out = r.drain()?;
                r.reset()?;
            }
            self.fitted = odd;
        }
        let now = self.now.as_ref().context("no frame")?;
        let (channels, start) = (now.kind.chmap.len(), out.len());
        let frame = if block.silent { None } else { Some(self.dec.frame().context("no frame")?.after(self.cut + early)) };
        let n = block.frames.saturating_sub(early);
        let mut resampler = resampler.filter(|_| !odd);
        if let Some(r) = resampler.as_mut().filter(|r| !r.buffered_pcm) {
            let new = match &frame {
                Some(f) => r.run_audio(f)?,
                None => r.silence(n)?,
            };
            if out.is_empty() { out = new } else { out.extend(new) }
            return Ok(out);
        }
        match &frame {
            Some(f) => f.interleave_by(&mut out, channels, self.gain),
            None => out.resize(start + n * channels, 0),
        }
        if odd {
            self.fit.run(&mut out, start, &now.kind, to)?;
        } else if let Some(r) = resampler {
            let new = r.run_pcm(&out[start..])?;
            out.truncate(start);
            out.extend(new);
        }
        Ok(out)
    }

    /// What `fit` still holds, at the end.
    pub fn rest(&mut self, to: &PcmFormat) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        self.fit.finish(&mut out, to)?;
        Ok(out)
    }

    /// For a seek.
    pub fn reset(&mut self) {
        self.dec.reset();
        self.fit.reset();
        self.now = self.own.clone();
        (self.fitted, self.due, self.after, self.over) = (false, None, 0, false);
        (self.quiet, self.held, self.cut, self.start) = (0, false, 0, None);
    }
}
