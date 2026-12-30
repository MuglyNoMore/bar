// After Apple's reference decoder, ALACDecoder.cpp, matrix_dec.c and their headers (Apple Lossless,
// https://github.com/macosforge/alac). Changed for barfoo: other data flow, all sizes checked, damaged data
// never stops it.
//
// Copyright (c) 2011 Apple Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0: see COPYING.alac at the root of this repository for the
// full text.

//! Apple Lossless (ALAC). Decodes packets and knows nothing of the file around them, which is an MP4, a CAF
//! or a Matroska.
//!
//! A packet is a row of elements, each a channel or a pair of them, that say how many bits wide they are
//! and have no state from the packet before. A channel's residuals are Golomb codes whose parameter follows
//! their mean ([`codes`]). They go through a predictor of up to 30 coefficients, which move by one step at a
//! time ([`predict`]). A pair is a mix of its two channels, to be taken apart again. Of wide samples the
//! lowest one or two bytes may be sent as they are, before the residuals.

mod codes;
pub mod made;
mod predict;
#[cfg(test)]
pub mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::decode::PcmFormat;
use anyhow::{bail, ensure, Context, Result};

/// The most channels there are layouts for.
const CHANNELS: usize = 8;
/// Longer frames than this are taken for damage. Encoders make 4096.
const LONGEST: usize = 1 << 20;
/// Bytes that must be readable after a packet: codes are read eight bytes at a time.
const SLACK: usize = 16;

/// The channels' speakers by their number, and for each channel in the order of the packets its place among them.
#[rustfmt::skip]
const LAYOUTS: [(&[i32], &[u8]); CHANNELS] = [
    (&[2], &[0]),
    (&[0, 1], &[0, 1]),
    (&[0, 1, 2], &[2, 0, 1]),
    (&[0, 1, 2, 8], &[2, 0, 1, 3]),
    (&[0, 1, 2, 4, 5], &[2, 0, 1, 3, 4]),
    (&[0, 1, 2, 3, 4, 5], &[2, 0, 1, 4, 5, 3]),
    (&[0, 1, 2, 3, 4, 5, 8], &[2, 0, 1, 4, 5, 6, 3]),
    (&[0, 1, 2, 3, 4, 5, 6, 7], &[2, 6, 7, 0, 1, 4, 5, 3]),
];

/// What the codec's configuration says (its "magic cookie").
#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    /// Frames in a packet, but for the last one.
    frames: usize,
    bits: u32,
    /// How fast the codes' mean moves, where it begins, and the largest parameter it leads to.
    pace: u32,
    mean: u32,
    most: u32,
    channels: usize,
    rate: u32,
}

impl Config {
    /// `b`: the 24 bytes of it alone, or with one or two atoms around it (`frma`, `alac`) and one after it (`chan`,
    /// which says nothing that the number of channels doesn't).
    fn parse(mut b: &[u8]) -> Result<Self> {
        for name in [b"frma", b"alac"] {
            if b.get(4..8) == Some(name) {
                b = b.get(12..).context("truncated ALAC configuration")?;
            }
        }
        let b: &[u8; 24] = b.first_chunk().context("truncated ALAC configuration")?;
        let word = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let c = Self {
            frames: word(0) as usize,
            bits: b[5].into(),
            pace: b[6].into(),
            mean: b[7].into(),
            most: b[8].into(),
            channels: b[9].into(),
            rate: word(20),
        };
        ensure!(b[4] == 0, "unknown version of ALAC");
        ensure!(matches!(c.bits, 16 | 20 | 24 | 32), "ALAC with {} bits", c.bits);
        ensure!((1..=CHANNELS).contains(&c.channels), "ALAC with {} channels", c.channels);
        ensure!((1..=LONGEST).contains(&c.frames), "ALAC packets of {} samples", c.frames);
        ensure!((1..=1_536_000).contains(&c.rate), "ALAC at {} Hz", c.rate);
        ensure!(c.most != 0, "invalid ALAC configuration");
        Ok(c)
    }
}

/// The bits of a packet, the highest first.
struct Bits<'a> {
    /// With `SLACK` bytes more than there are.
    data: &'a [u8],
    at: usize,
    end: usize,
}

impl Bits<'_> {
    /// Up to 32 bits. What is after the end is an error.
    fn get(&mut self, n: u32) -> Result<u32> {
        let v = window(self.data, self.at).context("truncated ALAC packet")?;
        self.skip(n as usize)?;
        Ok((v >> 1 >> (63 - n)) as u32)
    }
    fn signed(&mut self, n: u32) -> Result<i32> {
        Ok(self.get(n)?.wrapping_shl(32 - n) as i32 >> (32 - n))
    }
    fn skip(&mut self, n: usize) -> Result<()> {
        ensure!(n <= self.end - self.at, "truncated ALAC packet");
        self.at += n;
        Ok(())
    }
}

/// The 57 bits and more from bit `at` on, highest first.
#[inline(always)]
fn window(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(*data.get(at >> 3..)?.first_chunk()?) << (at & 7))
}

/// How a channel's residuals become samples.
#[derive(Clone, Copy, Default)]
struct Channel {
    /// Whether they are differences of differences.
    twice: bool,
    /// The bits below the point in the coefficients.
    point: u32,
    /// Goes into the codes' pace.
    pace: u32,
    order: usize,
    /// For the newest sample first.
    coefs: [i16; 32],
}

impl Channel {
    fn read(bits: &mut Bits) -> Result<Self> {
        let (a, b) = (bits.get(8)?, bits.get(8)?);
        let mut c = Self { twice: a >> 4 != 0, point: a & 15, pace: b >> 5, order: b as usize & 31, coefs: [0; 32] };
        for v in &mut c.coefs[..c.order] {
            *v = bits.get(16)? as i16;
        }
        Ok(c)
    }
}

/// What makes a pair's channels of what was sent for them, and the low bits.
#[derive(Clone, Copy, Default)]
struct Mix {
    shift: u32,
    weight: i32,
    /// The bits that are sent as they are, for each sample: 0, 8 or 16. They begin at `low_at`.
    low: u32,
    low_at: usize,
    /// How far samples without their low bits are from the top of an i32.
    up: u32,
}

/// A channel or a pair: all but its codes.
#[derive(Clone, Copy)]
struct Element {
    /// How many channels, and where in `out`'s frames they go.
    n: usize,
    to: [usize; 2],
    /// Its samples follow as they are, frame by frame. The rest then says nothing.
    raw: bool,
    /// Bits of a residual.
    width: u32,
    channels: [Channel; 2],
    mix: Mix,
}

/// How far into a packet's elements reading is.
#[derive(Default)]
struct Walk {
    channels: usize,
    /// The packet's length, once an element said it.
    frames: Option<usize>,
}

impl Config {
    /// Goes to the next element with audio and reads its head. None after the last one.
    fn element(&self, bits: &mut Bits, walk: &mut Walk) -> Result<Option<Element>> {
        loop {
            // (Some encoders leave the end out.)
            if walk.channels == self.channels && bits.end - bits.at < 3 {
                return Ok(None);
            }
            match bits.get(3)? {
                // One channel, a pair, or one for low frequencies.
                kind @ (0 | 1 | 3) => return self.head(bits, walk, if kind == 1 { 2 } else { 1 }).map(Some),
                // Other data.
                4 => {
                    let (_, aligned) = (bits.get(4)?, bits.get(1)? != 0);
                    let mut n = bits.get(8)?;
                    if n == 255 {
                        n += bits.get(8)?;
                    }
                    if aligned {
                        bits.skip(bits.at.wrapping_neg() & 7)?;
                    }
                    bits.skip(n as usize * 8)?;
                }
                // Filling.
                6 => {
                    let mut n = bits.get(4)?;
                    if n == 15 {
                        n += bits.get(8)?;
                        n -= 1;
                    }
                    bits.skip(n as usize * 8)?;
                }
                7 => return Ok(None),
                kind => bail!("ALAC element of an unknown kind ({kind})"),
            }
        }
    }

    fn head(&self, bits: &mut Bits, walk: &mut Walk, n: usize) -> Result<Element> {
        ensure!(walk.channels + n <= self.channels, "ALAC packet with too many channels");
        let order = LAYOUTS[self.channels - 1].1;
        let to = [order[walk.channels] as usize, order[walk.channels + n - 1] as usize];
        walk.channels += n;
        // Its number, and twelve bits that are always 0.
        ensure!(bits.get(16)? & 0xfff == 0, "invalid ALAC element");
        let flags = bits.get(4)?;
        let (short, low, raw) = (flags & 8 != 0, (flags >> 1 & 3) * 8, flags & 1 != 0);
        let frames = if short { bits.get(32)? as usize } else { self.frames };
        ensure!((1..=self.frames).contains(&frames), "invalid length of an ALAC packet");
        ensure!(walk.frames.is_none_or(|f| f == frames), "ALAC elements of different lengths");
        walk.frames = Some(frames);
        ensure!(low < 24, "invalid ALAC element");
        let mut e = Element { n, to, raw, width: self.bits, channels: [Channel::default(); 2], mix: Mix { up: 32 - self.bits, ..Default::default() } };
        if raw {
            ensure!(bits.end - bits.at >= frames * n * self.bits as usize, "truncated ALAC packet");
            return Ok(e);
        }
        // The difference of two channels takes a bit more.
        e.width = (self.bits + n as u32 - 1).saturating_sub(low);
        ensure!((1..=32).contains(&e.width) && low < self.bits, "invalid ALAC element");
        let (shift, weight) = (bits.get(8)?.min(31), bits.signed(8)?);
        for ch in &mut e.channels[..n] {
            *ch = Channel::read(bits)?;
        }
        e.mix = Mix { shift, weight, low, low_at: bits.at, up: e.mix.up + low };
        bits.skip(low as usize * frames * n)?;
        Ok(e)
    }

    /// The parameters of an element's channel's codes.
    fn codes(&self, e: &Element, c: usize) -> codes::Params {
        codes::Params { pace: self.pace * e.channels[c].pace / 4, mean: self.mean, most: self.most, width: e.width }
    }
}

/// Which code decodes. All give the same.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Path {
    /// The fastest here. `BARFOO_ALAC=plain` forces the portable code, for testing.
    fn best() -> Self {
        static BEST: std::sync::OnceLock<Path> = std::sync::OnceLock::new();
        *BEST.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            if std::env::var_os("BARFOO_ALAC").is_none_or(|v| v != "plain") && x86::usable() {
                return Path::Avx2;
            }
            Path::Plain
        })
    }
}

pub struct Decoder {
    config: Config,
    /// At least 16 bits, as elsewhere.
    pub fmt: PcmFormat,
    path: Path,
    /// The packet, with `SLACK`.
    packet: Vec<u8>,
    /// An element's channels: residuals, then samples.
    one: Vec<[i32; 1]>,
    two: Vec<[i32; 2]>,
    #[cfg(target_arch = "x86_64")]
    work: x86::Work,
}

impl Decoder {
    /// From the codec's configuration as MP4, CAF or Matroska carry it, with its atoms or without.
    pub fn new(config: &[u8]) -> Result<Self> {
        Ok(Self::with(Config::parse(config)?, Path::best()))
    }

    fn with(config: Config, path: Path) -> Self {
        let bits = match config.bits {
            16 => 16,
            20 | 24 => 24,
            _ => 32,
        };
        let chmap = LAYOUTS[config.channels - 1].0.to_vec();
        let fmt = PcmFormat { rate: config.rate, channels: config.channels as u16, bits, chmap, spdif: None };
        Self {
            config,
            fmt,
            path,
            packet: Vec::new(),
            one: Vec::new(),
            two: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            work: Default::default(),
        }
    }

    /// Packets don't depend on each other: nothing needs forgetting.
    pub fn reset(&mut self) {}

    /// Appends a packet's samples, interleaved and left-justified, in the order of `fmt.chmap`. How many frames.
    /// After an error `out` is as it was.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        #[cfg(target_arch = "x86_64")]
        if self.path == Path::Avx2 {
            // SAFETY: the processor has what it takes.
            if let Some(frames) = unsafe { x86::decode(self, &[packet], out)? } {
                return Ok(frames);
            }
        }
        let begin = out.len();
        let done = self.plain(packet, out);
        if done.is_err() {
            out.truncate(begin);
        }
        done
    }

    /// How many packets `decode_many` does side by side.
    pub fn at_once(&self) -> usize {
        match self.path {
            Path::Plain => 1,
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => if self.config.channels == 1 { x86::LANES } else { x86::FOUR },
        }
    }

    /// Several packets, one after the other in `out`, which is faster than one by one. What `decode` gives for
    /// each is added to `done`.
    pub fn decode_many(&mut self, packets: &[&[u8]], out: &mut Vec<i32>, done: &mut Vec<Result<usize>>) {
        for lot in packets.chunks(self.at_once()) {
            #[cfg(target_arch = "x86_64")]
            if lot.len() > 1 {
                // SAFETY: the processor has what it takes, or it would be one at once.
                if let Ok(Some(frames)) = unsafe { x86::decode(self, lot, out) } {
                    done.extend(lot.iter().map(|_| Ok(frames)));
                    continue;
                }
            }
            for packet in lot {
                done.push(self.decode(packet, out));
            }
        }
    }

    fn plain(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        self.packet.clear();
        self.packet.extend_from_slice(packet);
        self.packet.resize(packet.len() + SLACK, 0);
        let begin = out.len();
        let mut bits = Bits { data: &self.packet, at: 0, end: packet.len() * 8 };
        let mut walk = Walk::default();
        while let Some(e) = self.config.element(&mut bits, &mut walk)? {
            // Channels that aren't there are silent.
            out.resize(begin + walk.frames.unwrap_or(0) * self.config.channels, 0);
            match e.n {
                1 => element(&self.config, &mut bits, e, &mut self.one, &mut out[begin..])?,
                _ => element(&self.config, &mut bits, e, &mut self.two, &mut out[begin..])?,
            }
        }
        walk.frames.context("ALAC packet without audio")
    }
}

/// A channel or a pair, to its places in a packet's `out`.
fn element<const N: usize>(c: &Config, bits: &mut Bits, e: Element, samples: &mut Vec<[i32; N]>, out: &mut [i32]) -> Result<()> {
    let frames = out.len() / c.channels;
    if samples.len() < frames {
        samples.resize(frames, [0; N]);
    }
    let samples = &mut samples[..frames];
    if e.raw {
        for v in samples.as_flattened_mut() {
            *v = bits.signed(c.bits)?;
        }
    } else {
        for i in 0..N {
            codes::read(bits, c.codes(&e, i), samples, i)?;
        }
        let mut channels: [Channel; N] = std::array::from_fn(|i| e.channels[i]);
        predict::all(&mut channels, e.width, samples);
    }
    finish(samples, e.mix, bits.data, out, c.channels, e.to);
    Ok(())
}

/// The channels taken apart, with their low bits, left-justified in their places `to` among `channels`.
fn finish<const N: usize>(samples: &[[i32; N]], mix: Mix, data: &[u8], out: &mut [i32], channels: usize, to: [usize; 2]) {
    let mut at = mix.low_at;
    for (v, out) in samples.iter().zip(out.chunks_exact_mut(channels)) {
        let mut v = *v;
        if N == 2 && mix.weight != 0 {
            v[0] = v[0].wrapping_add(v[1]).wrapping_sub(mix.weight.wrapping_mul(v[1]) >> mix.shift);
            v[1] = v[0].wrapping_sub(v[1]);
        }
        for (v, to) in v.iter().zip(to) {
            let mut v = v.wrapping_shl(mix.up);
            if mix.low != 0 {
                // They were passed over once, so they are there.
                let bits = window(data, at).unwrap_or(0) >> (64 - mix.low);
                v |= (bits as i32) << (mix.up - mix.low);
                at += mix.low as usize;
            }
            out[to] = v;
        }
    }
}
