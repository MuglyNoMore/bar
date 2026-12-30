/*
 * Monkey's Audio lossless audio decoder
 * Copyright (c) 2007 Benjamin Zores <ben@geexbox.org>
 *  based upon libdemac from Dave Chapman.
 *
 * This file is based on FFmpeg's.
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

//! Monkey's Audio (APE), after FFmpeg's libavcodec/apedec.c.
//!
//! A file is cut into frames of a second or more, each of which stands alone. A frame is a stream of
//! differences, coded with a range coder (Rice codes before 3.90), from which the encoder's predictors
//! are undone one after the other: up to three adaptive filters with 16 to 1280 weights, and then one
//! with nine for both channels. Each frame has a checksum, so what is damaged can't go unnoticed (but
//! before 3.90, where it isn't checked).
//!
//! Files of 32 bits, signed bytes and floating point aren't decoded, as by FFmpeg.

mod filter;
#[cfg(target_arch = "x86_64")]
mod lanes;
pub mod made;
mod old;
#[cfg(target_arch = "x86_64")]
mod one;
mod predict;
mod range;
mod rice;
#[cfg(target_arch = "x86_64")]
mod taps;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::decode::PcmFormat;
use anyhow::{bail, ensure, Context, Result};
use filter::{Filter, FILTERS};
use predict::{Pair, Stage, Wide};
use range::{Coder, Scale};

/// How many samples of each channel are decoded at a time.
const BLOCK: usize = 1024;
/// Far more than a frame has at any level.
const LONGEST: usize = 1 << 22;
/// No more numbers than this are decoded together: eight of the longest frames there are, in stereo.
#[cfg(target_arch = "x86_64")]
const TOGETHER: usize = 1 << 25;
const MOST_CHANNELS: u16 = 32;
/// Files of all later versions say 3.99.
const NEWEST: u16 = 3999;
/// The configuration's flags for signed bytes, as from an AIFF, and floating point, from 3.98 on.
const OTHER_SAMPLES: u16 = 0x1800;

/// Special frames: silence (both bits, for stereo), and stereo with both channels alike.
const SILENCE: u32 = 3;
const ALIKE: u32 = 4;

/// Decodes frames as FFmpeg's demuxer gives them: the number of samples, how much of the data
/// comes before the frame (in bytes, or bits before 3.81), both in 32 bits, and the data in words of
/// 32 bits.
pub struct Decoder {
    pub fmt: PcmFormat,
    version: u16,
    level: u16,
    /// Bits of a sample in the file.
    depth: u32,
    /// Whether the last predictor counts in 64 bits.
    wide: bool,
    /// The frame's bytes in their order.
    data: Vec<u8>,
    /// Each channel's.
    filters: Vec<Vec<Filter>>,
    /// A block of each channel, or a frame of both before 3.93.
    values: Vec<Vec<i32>>,
    /// A block of samples as a WAV file has them.
    raw: Vec<u8>,
    /// For eight frames at once.
    #[cfg(target_arch = "x86_64")]
    lanes: Option<lanes::Lanes>,
}

/// What of a frame comes before its values.
struct Head {
    frames: usize,
    crc: u32,
    flags: u32,
    /// Where the values begin: a byte, or a bit before 3.90.
    at: usize,
}

impl Head {
    /// Whether the lane that did this frame got the checksum that the frame has.
    #[cfg(target_arch = "x86_64")]
    fn good(&self, sum: Option<u32>) -> bool {
        sum.is_some_and(|s| s >> 1 == self.crc)
    }
}

impl Decoder {
    /// `config` is what FFmpeg has as extra data: the version, level and flags in 16 bits each.
    pub fn new(config: &[u8], rate: u32, channels: u16, bits: u8) -> Result<Self> {
        ensure!(config.len() == 6, "invalid Monkey's Audio configuration");
        let word = |i| u16::from_le_bytes([config[i], config[i + 1]]);
        let (version, level) = (word(0), word(2));
        ensure!((3800..=NEWEST).contains(&version), "unsupported Monkey's Audio version {version}");
        ensure!(matches!(level, 1000 | 2000 | 3000 | 4000 | 5000) && (level < 5000 || version >= 3930), "invalid Monkey's Audio level {level}");
        ensure!(matches!(bits, 8 | 16 | 24), "{bits}-bit Monkey's Audio isn't supported");
        ensure!(version < 3980 || word(4) & OTHER_SAMPLES == 0, "Monkey's Audio with signed bytes or floating point isn't supported");
        let most = if version >= 3990 { MOST_CHANNELS } else { 2 };
        ensure!((1..=most).contains(&channels) && (1..=1_536_000).contains(&rate), "invalid Monkey's Audio format");
        let chmap = crate::speakers::order(crate::speakers::default_mask(channels as usize), channels as usize);
        let filters = if version >= 3930 { FILTERS[level as usize / 1000 - 1] } else { &[] };
        Ok(Self {
            fmt: PcmFormat { rate, channels, bits: bits.max(16), chmap, spdif: None },
            version,
            level,
            depth: bits as u32,
            wide: false,
            data: Vec::new(),
            filters: (0..channels).map(|_| filters.iter().map(|&(taps, shift)| Filter::new(taps, shift)).collect()).collect(),
            values: vec![Vec::new(); channels as usize],
            raw: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            lanes: None,
        })
    }

    /// Nothing goes on from one frame to the next, so this only forgets which version made the file.
    pub fn reset(&mut self) {
        self.wide = false;
    }

    /// Decodes a frame, and adds its samples to `out`: interleaved, left-justified. How many of each
    /// channel. After an error `out` is as it was.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let start = out.len();
        let done = self.frame(packet, out);
        if done.is_err() {
            out.truncate(start);
        }
        done
    }

    /// How many frames `decode_many` does at once. Fewer take as long.
    pub fn at_once(&self) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.version >= 3990 && !self.wide && x86::avx2() {
            return 8;
        }
        1
    }

    /// Decodes several frames, one after the other in `out`. What `decode` gives for each is added to
    /// `done`. On x86-64 with AVX2 this is several times as fast as one by one, best with eight of the
    /// same length.
    pub fn decode_many(&mut self, packets: &[&[u8]], out: &mut Vec<i32>, done: &mut Vec<Result<usize>>) {
        for lot in packets.chunks(self.at_once()) {
            #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
            let mut left = lot;
            #[cfg(target_arch = "x86_64")]
            while left.len() > 1 && self.at_once() > 1 {
                let Some((n, frames)) = self.row(left, out) else { break };
                done.extend((0..n).map(|_| Ok(frames)));
                left = &left[n..];
                // The one that didn't fit to those before.
                if let [next, rest @ ..] = left {
                    done.push(self.decode(next, out));
                    left = rest;
                }
            }
            done.extend(left.iter().map(|packet| self.decode(packet, out)));
        }
    }

    /// The first ones of these up to eight frames at once, as many as are of one length. How many, and how long they are: none if one
    /// by one is as fast, as all lanes take as long as two or three frames by themselves. None if one is damaged.
    #[cfg(target_arch = "x86_64")]
    fn row(&mut self, packets: &[&[u8]], out: &mut Vec<i32>) -> Option<(usize, usize)> {
        let channels = self.fmt.channels as usize;
        let mut heads: Vec<Head> = Vec::with_capacity(8);
        for p in packets {
            // Lanes can't count further, and put all but the beginning in order themselves.
            match self.head(p, 16).ok().filter(|h| h.flags & (SILENCE | ALIKE) == 0 && p.len() >= h.at + 12 && p.len() < 1 << 27) {
                Some(h) if heads.first().is_none_or(|f| f.frames == h.frames) && (heads.len() + 1) * h.frames * channels <= TOGETHER => heads.push(h),
                _ => break,
            }
        }
        let n = heads.len();
        if n < if self.level > 3000 { 3 } else { 2 } {
            return Some((0, 0));
        }
        let frames = heads[0].frames;
        let size = frames * channels;
        out.reserve(size * n);
        let mut to = out.spare_capacity_mut()[..size * n].chunks_exact_mut(size);
        let lanes = self.lanes.get_or_insert_with(|| lanes::Lanes::new(channels, FILTERS[self.level as usize / 1000 - 1]));
        // Lanes without a frame do the first one again, and what they find goes nowhere.
        let from = std::array::from_fn(|i| {
            let i = if i < n { i } else { 0 };
            (&packets[i][8..], heads[i].at)
        });
        // SAFETY: `at_once` asked for all it needs.
        let sums = unsafe { lanes.decode(frames, self.depth, from, std::array::from_fn(|_| to.next())) };
        if !heads.iter().zip(sums).all(|(h, sum)| h.good(sum)) {
            return None;
        }
        // SAFETY: `lanes` wrote that many.
        unsafe { out.set_len(out.len() + size * n) };
        Some((n, frames))
    }

    fn frame(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let head = self.head(packet, usize::MAX)?;
        let (channels, start) = (self.fmt.channels as usize, out.len());
        let silent = if channels == 1 || head.flags & ALIKE != 0 { head.flags & SILENCE != 0 } else { head.flags & SILENCE == SILENCE };
        if silent {
            out.resize(start + head.frames * channels, 0);
            return Ok(head.frames);
        }
        if self.version < 3930 {
            self.old(&head, out)?;
            return Ok(head.frames);
        }
        if self.recent(&head, out)? {
            return Ok(head.frames);
        }
        #[cfg(target_arch = "x86_64")]
        if self.filters.iter().flatten().any(|f| f.absurd) {
            out.truncate(start);
            self.filters.iter_mut().flatten().for_each(|f| f.plain = true);
            let good = self.recent(&head, out);
            self.filters.iter_mut().flatten().for_each(|f| f.plain = false);
            if good? {
                return Ok(head.frames);
            }
        }
        // Some 24-bit files were made with the last predictor in 64 bits. Only the checksum tells.
        if self.version >= 3950 && self.depth == 24 {
            self.wide = !self.wide;
            out.truncate(start);
            if self.recent(&head, out)? {
                return Ok(head.frames);
            }
            self.wide = !self.wide;
        }
        bail!("Monkey's Audio checksum mismatch")
    }

    /// Puts the data in order, or only its first `most` bytes, and reads what comes before the values.
    fn head(&mut self, packet: &[u8], most: usize) -> Result<Head> {
        let (sizes, data) = packet.split_at_checked(8).context("truncated Monkey's Audio frame")?;
        let word = |i: usize| u32::from_le_bytes(sizes[i..i + 4].try_into().unwrap()) as usize;
        let (frames, skip) = (word(0), word(4));
        let longest = if self.version < 3930 { 73728 } else { LONGEST / self.fmt.channels as usize * 2 };
        ensure!((1..=longest).contains(&frames), "invalid length of a Monkey's Audio frame");
        // Those before 3.95 may need two bytes more.
        let more = if self.version < 3950 { 2 } else { 0 };
        let words = data[..data.len().min(most)].as_chunks::<4>().0;
        self.data.clear();
        self.data.reserve(words.len() * 4 + more + range::slack(self.fmt.channels as usize));
        self.data.extend(words.iter().flat_map(|&[a, b, c, d]| [d, c, b, a]));
        self.data.resize(words.len() * 4 + more, 0);
        if self.version >= 3900 {
            ensure!(skip <= 3 && self.data.len() >= skip + 6, "truncated Monkey's Audio frame");
            let long = |i: usize| u32::from_be_bytes(self.data[i..i + 4].try_into().unwrap());
            let (mut crc, mut flags, mut at) = (long(skip), 0, skip + 4);
            if crc >> 31 != 0 {
                ensure!(self.data.len() >= at + 4, "truncated Monkey's Audio frame");
                (crc, flags, at) = (crc & 0x7fff_ffff, long(at), at + 4);
            }
            // The first byte says nothing.
            return Ok(Head { frames, crc, flags, at: at + 1 });
        }
        let mut b = rice::Bits::new(&self.data, if self.version < 3810 { skip } else { skip.saturating_mul(8) }.min(self.data.len() * 8));
        let (mut crc, mut flags) = (b.get(32), 0);
        if self.version > 3820 && crc >> 31 != 0 {
            (crc, flags) = (crc & 0x7fff_ffff, b.get(32));
        }
        ensure!(!b.over(), "truncated Monkey's Audio frame");
        Ok(Head { frames, crc, flags, at: b.at() })
    }

    /// Frames before 3.93, whose channels come one after the other.
    fn old(&mut self, head: &Head, out: &mut Vec<i32>) -> Result<()> {
        let one = self.fmt.channels == 1 || head.flags & ALIKE != 0;
        let mut good = true;
        let coded = if one { 1 } else { 2 };
        for v in &mut self.values[..coded] {
            v.clear();
            v.resize(head.frames, 0);
        }
        if self.version < 3900 {
            let mut b = rice::Bits::new(&self.data, head.at);
            for v in &mut self.values[..coded] {
                good &= if self.version < 3860 { rice::read_3800(&mut b, v) } else { rice::read_3860(&mut b, &mut Scale::default(), self.version > 3880, v) };
            }
        } else {
            let end = self.data.len();
            self.data.resize(end + range::slack(coded), 0);
            let mut coder = Coder::new(&self.data, head.at);
            for (i, v) in self.values[..coded].iter_mut().enumerate() {
                if i == 1 {
                    coder.restart(&self.data);
                }
                let mut scale = Scale::default();
                for v in v.chunks_mut(BLOCK) {
                    coder.read_3900(&self.data, std::slice::from_mut(&mut scale), self.version < 3910, &mut [v]);
                    good &= !coder.bad && coder.end() <= end;
                    if !good {
                        break;
                    }
                }
            }
        }
        ensure!(good, "damaged Monkey's Audio frame");
        for v in &mut self.values[..coded] {
            old::channel(self.version, self.level, v);
        }
        if coded == 2 {
            self.values.swap(0, 1);
        }
        let mut crc = 0;
        for at in (0..head.frames).step_by(BLOCK) {
            let n = BLOCK.min(head.frames - at);
            crc = self.finish(one, at, n, crc, out);
        }
        if coded == 2 {
            self.values.swap(0, 1);
        }
        ensure!(self.version < 3900 || crc >> 1 == head.crc, "Monkey's Audio checksum mismatch");
        Ok(())
    }

    /// Frames from 3.93 on, whose channels come by turns. Whether they are as the checksum says.
    fn recent(&mut self, head: &Head, out: &mut Vec<i32>) -> Result<bool> {
        let one = self.fmt.channels == 1 || head.flags & ALIKE != 0;
        let coded = if one { 1 } else { self.fmt.channels as usize };
        for v in &mut self.values[..coded] {
            v.resize(v.len().max(BLOCK), 0);
        }
        self.filters.iter_mut().flatten().for_each(Filter::reset);
        let end = self.data.len();
        self.data.resize(end + range::slack(coded), 0);
        let mut coder = Coder::new(&self.data, head.at);
        let mut scales = vec![Scale::default(); coded];
        let mut stages = vec![Stage::default(); coded];
        let mut pair = Pair::new();
        let mut wides = vec![Wide::default(); if self.wide { coded } else { 0 }];
        let (mut left, mut crc) = (head.frames, 0);
        out.reserve(head.frames * self.fmt.channels as usize);
        while left > 0 {
            let n = left.min(BLOCK);
            {
                let mut blocks: Vec<&mut [i32]> = self.values[..coded].iter_mut().map(|v| &mut v[..n]).collect();
                if self.version >= 3990 {
                    coder.read_3990(&self.data, &mut scales, &mut blocks);
                } else {
                    coder.read_3900(&self.data, &mut scales, false, &mut blocks);
                }
            }
            if coder.bad || coder.end() > end {
                self.data.truncate(end);
                bail!("damaged Monkey's Audio frame");
            }
            for (v, filters) in self.values.iter_mut().zip(&mut self.filters).take(coded) {
                for f in filters {
                    f.run(self.version < 3980, &mut v[..n]);
                }
            }
            if self.version < 3950 {
                for (v, s) in self.values.iter_mut().zip(&mut stages) {
                    s.early(&mut v[..n]);
                }
                if coded == 2 {
                    self.values.swap(0, 1);
                }
            } else if let ([y, x], false) = (&mut self.values[..coded], self.wide) {
                pair.run(&mut y[..n], &mut x[..n]);
            } else if let [y, x] = &mut self.values[..coded] {
                Wide::stereo((&mut wides[..]).try_into().unwrap(), &mut y[..n], &mut x[..n]);
            } else if self.wide {
                self.values.iter_mut().zip(&mut wides).for_each(|(v, s)| s.mono(&mut v[..n]));
            } else {
                self.values.iter_mut().zip(&mut stages).for_each(|(v, s)| s.mono(&mut v[..n]));
            }
            crc = self.finish(one, 0, n, crc, out);
            if self.version < 3950 && coded == 2 {
                self.values.swap(0, 1);
            }
            left -= n;
        }
        self.data.truncate(end);
        Ok(crc >> 1 == head.crc)
    }

    /// Makes samples of `n` values of each channel from `at` on, and goes on with the checksum.
    fn finish(&mut self, one: bool, at: usize, n: usize, crc: u32, out: &mut Vec<i32>) -> u32 {
        let shift = 32 - self.depth;
        let start = out.len();
        match (&self.values[..], one) {
            ([v, ..], true) => {
                let v = &v[at..at + n];
                match self.fmt.channels {
                    1 => out.extend(v.iter().map(|v| v << shift)),
                    _ => out.extend(v.iter().flat_map(|v| [v << shift; 2])),
                }
            }
            ([y, x], _) => out.extend(y[at..at + n].iter().zip(&x[at..at + n]).flat_map(|(&y, &x)| {
                let left = x.wrapping_sub(y / 2);
                [left << shift, left.wrapping_add(y) << shift]
            })),
            (all, _) => {
                for i in at..at + n {
                    out.extend(all.iter().map(|v| v[i] << shift));
                }
            }
        }
        self.raw_crc(crc, &out[start..])
    }

    /// Goes on with the checksum of samples as the file has them.
    fn raw_crc(&mut self, crc: u32, new: &[i32]) -> u32 {
        self.raw.clear();
        #[cfg(target_arch = "x86_64")]
        if x86::avx2() {
            // SAFETY: the processor has it.
            unsafe { x86::raw(new, self.depth, &mut self.raw) };
            return more(crc, &self.raw);
        }
        raw_plain(new, self.depth, &mut self.raw);
        more(crc, &self.raw)
    }
}

/// Goes on with ZIP's CRC-32 of a frame's samples as a WAV file has them. It begins with 0.
fn more(crc: u32, data: &[u8]) -> u32 {
    let mut all = crc32fast::Hasher::new_with_initial(crc);
    all.update(data);
    all.finalize()
}

/// Adds samples, which are left-justified, as a WAV file has them.
fn raw_plain(samples: &[i32], depth: u32, out: &mut Vec<u8>) {
    match depth {
        8 => out.extend(samples.iter().map(|v| (v >> 24) as u8 ^ 128)),
        16 => out.extend(samples.iter().flat_map(|v| ((v >> 16) as i16).to_le_bytes())),
        _ => out.extend(samples.iter().flat_map(|v| {
            let [_, a, b, c] = v.to_le_bytes();
            [a, b, c]
        })),
    }
}

#[cfg(test)]
mod tests;
