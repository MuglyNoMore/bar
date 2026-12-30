/*
 * TAK decoder
 * Copyright (c) 2012 Paul B Mahol
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

// Ported to Rust for barfoo from FFmpeg 9.1's libavcodec/takdec.c and tak.c. See COPYING.DTS for the LGPL text.

//! TAK (Tom's lossless Audio Kompressor): integer PCM of 8, 16 and 24 bits, up to six channels.
//!
//! A frame starts at a byte with a header of its own and a CRC-24 behind it, and ends with a CRC-24 of
//! everything between. No frame needs another one, but for the format, which not each has.
//! Each channel is cut into up to eight parts, each with a predictor of up to 256 taps that works on
//! 16-bit samples. What the predictors missed by is in codes whose kind changes every few milliseconds.
//! Then pairs of channels are put together from their difference, and first to third differences summed.

mod bits;
mod codes;
pub mod crc;
mod filter;
pub mod made;
mod pairs;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::decode::PcmFormat;
use anyhow::{bail, ensure, Result};
use bits::Bits;
use codes::Segments;
use filter::Filter;

/// The first two bytes of a frame.
pub const SYNC: [u8; 2] = [0xff, 0xa0];
const LAST: u32 = 1;
const HAS_INFO: u32 = 2;
const HAS_METADATA: u32 = 4;
/// The longest frame.
const MOST: usize = 16_384;
/// Room behind a channel's samples, for vectors.
const SPARE: usize = 64;

/// What `BARFOO_TAK` says: `plain` forces the portable code.
#[cfg(target_arch = "x86_64")]
fn wanted(what: &str) -> bool {
    std::env::var_os("BARFOO_TAK").is_some_and(|v| v == what)
}

#[cfg(test)]
thread_local! {
    /// Take the portable code whatever the processor has.
    static PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the processor has AVX2 and what always comes with it.
#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    use std::is_x86_feature_detected as has;
    static HAS: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !wanted("plain") && has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("pclmulqdq"));
    #[cfg(test)]
    if PLAIN.get() {
        return false;
    }
    *HAS
}

/// What a stream says of itself: the container's configuration, and some frames repeat it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    /// 2 for mono and stereo, 4 for more channels.
    codec: u32,
    pub rate: u32,
    pub channels: usize,
    pub bits: u32,
    /// All of the stream's samples in a channel; 0 when unknown.
    pub samples: u64,
    /// How many each frame has but for the last one.
    pub frame: usize,
    /// The speakers' ids, as in `PcmFormat::chmap`; -1 for none. All of them when none is given.
    speakers: [i8; 6],
}

impl Info {
    /// Read the stream info block, without its checksum.
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut bits = Bits::new(data);
        let info = Self::read(&mut bits)?;
        ensure!(!bits.over(), "truncated TAK stream info");
        Ok(info)
    }

    fn read(bits: &mut Bits) -> Result<Self> {
        let codec = bits.take(6);
        // The encoder's profile.
        bits.take(4);
        let kind = bits.take(4) as usize;
        let samples = bits.take(32) as u64 | (bits.take(3) as u64) << 32;
        let data = bits.take(3);
        let rate = bits.take(18) + 6000;
        let depth = bits.take(5) + 8;
        let channels = bits.take(4) as usize + 1;
        let mut speakers = [-1i8; 6];
        if bits.flag() {
            // How many of the bits count.
            bits.take(5);
            if bits.flag() {
                for c in 0..channels {
                    let id = bits.take(6) as i8 - 1;
                    if c < 6 && id < 18 && !speakers[..c].contains(&id) {
                        speakers[c] = id;
                    }
                }
            }
        }
        // Another format of the samples, or lossyWAV's, isn't known.
        ensure!(matches!(codec, 2 | 4), "TAK codec {codec} isn't supported");
        ensure!(data == 0, "TAK data type {data} isn't supported");
        ensure!(matches!(depth, 8 | 16 | 24), "TAK with {depth} bits isn't supported");
        ensure!(channels <= if codec == 2 { 2 } else { 6 }, "TAK with {channels} channels isn't supported");
        let quarter = rate as usize * 8 >> 5;
        let (frame, most) = match kind {
            0..=3 => (rate as usize * [3, 4, 6, 8][kind] >> 5, MOST),
            4..=9 => ([4096, 8192, 16384, 512, 1024, 2048][kind - 4], quarter),
            _ => (0, 0),
        };
        ensure!((1..=most).contains(&frame), "invalid TAK frame length");
        Ok(Self { codec, rate, channels, bits: depth, samples, frame, speakers })
    }

    /// Samples come in the stream's order, and `chmap` says which speaker each channel is.
    pub fn format(&self) -> PcmFormat {
        let mut chmap: Vec<i32> = self.speakers[..self.channels].iter().map(|&s| s as i32).collect();
        if chmap.iter().all(|&s| s < 0) {
            chmap = crate::speakers::order(crate::speakers::default_mask(self.channels), self.channels);
        }
        PcmFormat { rate: self.rate, channels: self.channels as u16, bits: self.bits.max(16) as u8, chmap, spdif: None }
    }

    /// The speakers as WAVEFORMATEXTENSIBLE has them. 0 unless each channel has one.
    pub fn mask(&self) -> u64 {
        self.speakers[..self.channels].iter().try_fold(0, |m, s| (*s >= 0).then(|| m | 1 << s)).unwrap_or(0)
    }

    /// The length of a run of codes of one kind, and what a part's length is a multiple of.
    fn steps(&self) -> (usize, usize) {
        let step = (self.rate as usize + 511 >> 9).next_multiple_of(4);
        let shift = match self.rate {
            0..11_025 => 3,
            11_025..22_050 => 2,
            22_050..44_100 => 1,
            _ => 0,
        };
        (step << shift, step << 1)
    }
}

/// A frame's header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub number: u32,
    /// How many samples the last frame has.
    pub last: Option<usize>,
    pub info: Option<Info>,
    /// Its length in bytes, with its checksum.
    len: usize,
}

impl Header {
    /// Enough for any header.
    pub const MOST: usize = 64;

    /// Read and check the header at the start of `data`.
    pub fn read(data: &[u8]) -> Result<Self> {
        ensure!(data.starts_with(&SYNC), "no TAK frame");
        let mut bits = Bits::new(data);
        bits.take(16);
        let flags = bits.take(3);
        let number = bits.take(21);
        let last = (flags & LAST != 0).then(|| {
            let n = bits.take(14) as usize + 1;
            bits.take(2);
            n
        });
        let info = if flags & HAS_INFO != 0 {
            let info = Info::read(&mut bits);
            // Where the frame before this one is.
            if bits.take(6) != 0 {
                bits.take(25);
            }
            bits.align();
            Some(info)
        } else {
            None
        };
        ensure!(flags & HAS_METADATA == 0, "TAK frames with metadata aren't supported");
        let len = bits.at() / 8 + 3;
        ensure!(crc::good(data, 0, len), "damaged TAK frame header");
        // Only with the right checksum is an unknown format one.
        Ok(Self { number, last, info: info.transpose()?, len })
    }

    /// The stream info of the header that `data` begins with, as a file's block has it.
    pub fn config<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        self.info?;
        data.get(if self.last.is_some() { 7 } else { 5 }..self.len - 3)
    }
}

/// How two channels were made into others.
#[derive(Clone, Copy, Debug)]
struct Pair {
    /// 0 to 7, as in stereo.
    mode: u32,
    first: usize,
    second: usize,
    shift: u32,
    factor: i32,
    /// For modes 6 and 7: 8 or 16 taps, and whether the samples before and after those they reach
    /// are differences too.
    taps: [i16; 16],
    long: bool,
    begin: bool,
    end: bool,
}

pub struct Decoder {
    /// What the container says, and what counts now.
    given: Option<Info>,
    info: Option<Info>,
    /// Channel after channel, `stride` apart.
    planes: Vec<i32>,
    stride: usize,
    segments: Segments,
    filter: Box<Filter>,
}

/// One bit, and if it is set four more: 0 to 16.
fn optional(bits: &mut Bits) -> u32 {
    if bits.flag() { bits.take(4) + 1 } else { 0 }
}

impl Decoder {
    /// `config` is the stream info block (without its checksum), which containers carry as extradata.
    /// It may be empty: then nothing can be decoded before a frame that has it.
    pub fn new(config: &[u8]) -> Result<Self> {
        let info = if config.is_empty() { None } else { Some(Info::parse(config)?) };
        Ok(Self { given: info, info, planes: Vec::new(), stride: 0, segments: Segments::new(), filter: Box::new(Filter::new()) })
    }

    /// Begin anew, as after a seek.
    pub fn reset(&mut self) {
        self.info = self.given;
    }

    /// The format of what `decode` gives, by the last frame that said it.
    pub fn format(&self) -> Option<PcmFormat> {
        self.info.map(|i| i.format())
    }

    /// Decode the frame at the start of `packet` and append its samples to `out`, interleaved and
    /// left-justified. How many each channel got.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let header = Header::read(packet)?;
        let Some(info) = header.info.or(self.info) else { bail!("no TAK stream info yet") };
        let n = header.last.unwrap_or(info.frame);
        self.stride = MOST + SPARE;
        self.planes.resize(self.stride * info.channels, 0);
        let mut bits = Bits::at_byte(packet, header.len);
        let len = |bits: &Bits| bits.at().div_ceil(8) + 3;
        if n < 16 {
            for c in 0..info.channels {
                for v in &mut self.planes[c * self.stride..][..n] {
                    *v = bits.signed(info.bits);
                }
            }
            ensure!(crc::good(packet, header.len, len(&bits)), "damaged TAK frame");
            self.give(&info, n, [32 - info.bits; 6], out);
        } else {
            let (shifts, sums, pairs, count) = self.channels(&mut bits, &info, n)?;
            // Before anything more is done with it.
            ensure!(crc::good(packet, header.len, len(&bits)), "damaged TAK frame");
            for p in &pairs[..count] {
                let (first, second) = two(&mut self.planes, self.stride, p.first, p.second);
                pairs::undo(p, &mut first[..n], &mut second[..n]);
            }
            for c in 0..info.channels {
                pairs::sum(sums[c], &mut self.planes[c * self.stride..][..n]);
            }
            self.give(&info, n, shifts.map(|s| s + 32 - info.bits), out);
        }
        self.info = Some(info);
        Ok(n)
    }

    /// All channels as they are coded: how far each is to be shifted and how often summed, and the pairs
    /// to put together.
    #[allow(clippy::type_complexity)]
    fn channels(&mut self, bits: &mut Bits, info: &Info, n: usize) -> Result<([u32; 6], [u32; 6], [Pair; 6], usize)> {
        let (mut shifts, mut sums) = ([0; 6], [0; 6]);
        let none = Pair { mode: 0, first: 0, second: 1, shift: 0, factor: 0, taps: [0; 16], long: false, begin: false, end: false };
        let mut pairs = [none; 6];
        let mut count = 0;
        let mut channel = |s: &mut Self, bits: &mut Bits, c: usize| -> Result<()> {
            (shifts[c], sums[c]) = s.channel(bits, info, c, n)?;
            Ok(())
        };
        if info.codec == 2 {
            for c in 0..info.channels {
                channel(self, bits, c)?;
            }
            if info.channels == 2 {
                // A second pair of parameters may follow, whose place is all that is known.
                if bits.flag() {
                    bits.take(6);
                }
                pairs[0].mode = bits.take(3);
                pair(bits, &mut pairs[0], n)?;
                count = 1;
            }
            return Ok((shifts, sums, pairs, count));
        }
        if !bits.flag() {
            for c in 0..info.channels {
                channel(self, bits, c)?;
            }
            return Ok((shifts, sums, pairs, 0));
        }
        // Each entry has a channel, and perhaps another one that it is a difference to: a new one,
        // or one from before.
        let entries = bits.take(4) as usize + 1;
        ensure!(entries <= info.channels, "invalid TAK channels");
        let mut list = [(0, None); 6];
        let mut seen = 0u32;
        for e in &mut list[..entries] {
            let c = bits.take(4) as usize;
            ensure!(c < info.channels && seen >> c & 1 == 0, "invalid TAK channels");
            if bits.flag() {
                let kind = bits.take(2) as usize;
                let other = bits.take(4) as usize;
                ensure!(other < info.channels && other != c && (seen >> other & 1 == 0) == (kind == 1), "invalid TAK channels");
                seen |= 1 << other;
                e.1 = Some((kind, other));
            }
            e.0 = c;
            seen |= 1 << c;
        }
        ensure!(seen == (1 << info.channels) - 1, "TAK channels are missing");
        for &(c, other) in &list[..entries] {
            if let Some((1, other)) = other {
                channel(self, bits, other)?;
            }
            channel(self, bits, c)?;
            if let Some((kind, other)) = other {
                let p = &mut pairs[count];
                (p.mode, p.first, p.second) = ([1, 3, 4, 6][kind], other, c);
                pair(bits, p, n)?;
                count += 1;
            }
        }
        Ok((shifts, sums, pairs, count))
    }

    fn channel(&mut self, bits: &mut Bits, info: &Info, c: usize, n: usize) -> Result<(u32, u32)> {
        let plane = c * self.stride;
        let (run, step) = info.steps();
        let shift = optional(bits);
        ensure!(shift < info.bits, "invalid TAK shift");
        self.planes[plane] = bits.signed(info.bits - shift);
        let sums = bits.take(2);
        let parts = bits.take(3) as usize + 1;
        let mut lens = [0; 8];
        let (mut left, mut before) = (n - 1, 0);
        for len in &mut lens[..parts - 1] {
            let end = bits.take(6) as usize;
            ensure!(end > before && (end - before) * step < left, "invalid TAK part");
            *len = (end - before) * step;
            left -= *len;
            before = end;
        }
        lens[parts - 1] = left;
        let (mut at, mut before) = (plane + 1, 0);
        for &len in &lens[..parts] {
            self.part(bits, run, at, len, before)?;
            ensure!(!bits.over(), "truncated TAK frame");
            at += len;
            before = len;
        }
        Ok((shift, sums))
    }

    /// `len` samples from `at` on, behind `before` others that a predictor may begin with.
    fn part(&mut self, bits: &mut Bits, run: usize, at: usize, len: usize, before: usize) -> Result<()> {
        if !bits.flag() {
            self.segments.read(bits, run, len)?;
            return codes::residuals(bits, &self.segments, &mut self.planes[at..at + len]);
        }
        let taps = filter::TAPS[bits.take(4) as usize];
        let start = if before > 0 && bits.flag() {
            ensure!(taps <= before, "invalid TAK predictor");
            at - taps
        } else {
            ensure!(taps <= len, "invalid TAK predictor");
            let sums = bits.take(2);
            ensure!(sums < 3, "invalid TAK predictor");
            self.segments.read(bits, run, taps)?;
            let first = &mut self.planes[at..at + taps];
            codes::residuals(bits, &self.segments, first)?;
            pairs::sum(sums, first);
            at
        };
        self.filter.read(bits, taps)?;
        self.segments.read(bits, run, at + len - start - taps)?;
        // Vectors read and write a little more than there is.
        self.filter.run(bits, &self.segments, &mut self.planes[start..at + len + SPARE])
    }

    /// Append `n` samples of each channel, shifted up.
    fn give(&self, info: &Info, n: usize, up: [u32; 6], out: &mut Vec<i32>) {
        let planes: [&[i32]; 6] = std::array::from_fn(|c| if c < info.channels { &self.planes[c * self.stride..][..n] } else { &[] });
        pairs::interleave(&planes[..info.channels], &up, out);
    }
}

/// Read how a pair of `n` samples was made, but for its mode.
fn pair(bits: &mut Bits, p: &mut Pair, n: usize) -> Result<()> {
    match p.mode {
        4 | 5 => {
            p.shift = optional(bits);
            p.factor = bits.signed(10);
        }
        6 | 7 => {
            ensure!(n > 256, "invalid TAK channel pair");
            p.shift = optional(bits);
            p.long = bits.flag();
            p.begin = bits.flag();
            p.end = bits.flag();
            for four in p.taps[..if p.long { 16 } else { 8 }].chunks_exact_mut(4) {
                let size = 14 - bits.take(3);
                four.iter_mut().for_each(|t| *t = bits.signed(size) as i16);
            }
        }
        _ => {}
    }
    Ok(())
}

/// Two different channels.
fn two(planes: &mut [i32], stride: usize, a: usize, b: usize) -> (&mut [i32], &mut [i32]) {
    let [a, b] = planes.get_disjoint_mut([a * stride..(a + 1) * stride, b * stride..(b + 1) * stride]).expect("two channels");
    (a, b)
}
