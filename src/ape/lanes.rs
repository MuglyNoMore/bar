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

//! Eight frames of version 3.99 or later at once, one in each lane of AVX2's vectors. Frames stand
//! alone, so what makes one slow, that each step waits for the one before, costs nothing here.
//!
//! What hardly ever comes up isn't done here: a lane that doesn't end with the right checksum is
//! decoded again by itself, which tells what is wrong with it, if anything.

mod coder;
pub mod filter;
pub mod last;

use coder::{Coders, Scales};
use filter::Filter;
use last::Last;
use std::{arch::x86_64::*, mem::MaybeUninit};

/// How many samples of each channel go through all steps before the next.
pub const STEP: usize = 128;

/// All numbers of some rows.
fn flat(rows: &[Eight]) -> &[i32] {
    // SAFETY: a row is eight numbers and nothing else.
    unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len() * 8) }
}

/// A number for each lane.
#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
pub struct Eight(pub [i32; 8]);

impl Eight {
    const ZERO: Self = Eight([0; 8]);
    #[inline]
    #[target_feature(enable = "avx2")]
    fn get(&self) -> __m256i {
        // SAFETY: it has the size and alignment.
        unsafe { _mm256_load_si256(self.0.as_ptr().cast()) }
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn set(&mut self, v: __m256i) {
        // SAFETY: as above.
        unsafe { _mm256_store_si256(self.0.as_mut_ptr().cast(), v) }
    }
}

const fn eight(v: i32) -> Eight {
    Eight([v; 8])
}

/// Two numbers of 16 bits in one of 32.
const fn pair(a: u32, b: u32) -> i32 {
    (a | b << 16) as i32
}

/// The same for both halves of the lanes.
const fn four([a, b, c, d]: [i32; 4]) -> Eight {
    Eight([a, b, c, d, a, b, c, d])
}

/// Both halves of a number of 32 bits as its lower one.
const TWICE: Eight = four([0x0100_0100, 0x0504_0504, 0x0908_0908, 0x0d0c_0d0c]);

/// What is needed for eight frames of some format.
pub struct Lanes {
    data: Vec<u8>,
    filters: Vec<Vec<Filter>>,
    /// A block of each channel.
    values: Vec<[Eight; STEP]>,
    /// The samples made of it.
    made: Vec<[Eight; STEP]>,
    /// Some samples as a WAV file has them.
    raw: Vec<u8>,
}

/// Where the values come from.
struct Source<'a> {
    data: &'a [u8],
    ends: Eight,
    coders: Coders,
    scales: Vec<Scales>,
    /// Which lanes wanted more than there is, a bit each.
    over: u8,
}

impl Source<'_> {
    /// The next `n` values of each channel.
    #[target_feature(enable = "avx2,fma")]
    fn read(&mut self, values: &mut [[Eight; STEP]], n: usize) {
        if self.scales.iter().all(|s| s.quiet()) {
            self.values::<true>(values, n);
        } else {
            self.values::<false>(values, n);
        }
        self.coders.hold(&self.ends, &mut self.over);
    }

    #[target_feature(enable = "avx2,fma")]
    fn values<const Q: bool>(&mut self, values: &mut [[Eight; STEP]], n: usize) {
        let data = self.data.as_ptr();
        let mut coders = self.coders;
        // SAFETY: the data goes on for what a block can take after the last end.
        unsafe {
            if let ([a, b], [y, x]) = (&mut self.scales[..], &mut *values) {
                // What nobody waits for, a value's sign and the next scale, comes while the next value's
                // division goes on.
                let mut begun = coders.begin(data);
                for (y, x) in y.iter_mut().zip(x).take(n) {
                    let v = coders.next::<Q>(data, begun, a);
                    begun = coders.begin(data);
                    y.set(a.follow(v));
                    let v = coders.next::<Q>(data, begun, b);
                    begun = coders.begin(data);
                    x.set(b.follow(v));
                }
            } else {
                for i in 0..n {
                    for (s, v) in self.scales.iter_mut().zip(&mut *values) {
                        let begun = coders.begin(data);
                        let x = coders.next::<Q>(data, begun, s);
                        v[i].set(s.follow(x));
                    }
                }
            }
        }
        self.coders = coders;
    }
}

impl Lanes {
    pub fn new(channels: usize, filters: &[(usize, u32)]) -> Self {
        Lanes {
            data: Vec::new(),
            filters: (0..channels).map(|_| filters.iter().map(|&(taps, _)| Filter::new(taps)).collect()).collect(),
            values: vec![[Eight::ZERO; STEP]; channels],
            made: vec![[Eight::ZERO; STEP]; channels],
            raw: Vec::new(),
        }
    }

    /// Decodes eight frames of `frames` samples into a slice for each: interleaved, left-justified. It
    /// fills all of them. Whether they are right only their checksums tell, which are what this gives,
    /// or nothing for those that wanted more data than there is. `at` is where the values of each begin.
    /// Lanes without a slice come to nothing.
    #[target_feature(enable = "avx2,fma")]
    pub fn decode(&mut self, frames: usize, depth: u32, packets: [(&[u8], usize); 8], mut out: [Option<&mut [MaybeUninit<i32>]>; 8]) -> [Option<u32>; 8] {
        let channels = self.values.len();
        assert!(out.iter().flatten().all(|o| o.len() == frames * channels));
        self.data.clear();
        let mut starts = [0; 8];
        let mut ends = Eight::ZERO;
        for (i, (packet, at)) in packets.into_iter().enumerate() {
            starts[i] = self.data.len() + at;
            assert!(at + 4 <= packet.len());
            shifted(packet, &mut self.data);
            ends.0[i] = self.data.len() as i32;
        }
        assert!(self.data.len() < 1 << 30);
        // A value takes 16 bytes at most.
        self.data.resize(self.data.len() + STEP * channels * 16 + 64, 0);
        self.filters.iter_mut().flatten().for_each(Filter::reset);
        let mut source = Source { data: &self.data, ends, coders: Coders::new(&self.data, starts), scales: vec![Scales::new(); channels], over: 0 };
        let mut last: Vec<Last> = (0..channels).map(|_| Last::new()).collect();
        let mut crcs = [0; 8];
        // Values of 24 bits never fit.
        let mut wait = if depth > 16 { u32::MAX } else { 0 };
        for t in (0..frames).step_by(STEP) {
            let n = STEP.min(frames - t);
            source.read(&mut self.values, n);
            for (v, filters) in self.values.iter_mut().zip(&mut self.filters) {
                filters.iter_mut().for_each(|f| f.run(&mut v[..n]));
            }
            last::samples(&mut last, &self.values, n, &mut self.made, &mut wait);
            deliver(&self.made, n, depth, &mut out, t, &mut crcs, &mut self.raw);
        }
        std::array::from_fn(|i| (source.over >> i & 1 == 0).then_some(crcs[i]))
    }
}

/// Puts `n` samples of each channel and lane where they belong, from sample `t` on, and goes on with
/// the lanes' checksums.
#[target_feature(enable = "avx2,fma")]
fn deliver(values: &[[Eight; STEP]], n: usize, depth: u32, out: &mut [Option<&mut [MaybeUninit<i32>]>; 8], t: usize, crcs: &mut [u32; 8], raw: &mut Vec<u8>) {
    let channels = values.len();
    let count = _mm_cvtsi32_si128(32 - depth as i32);
    let mut put = |i: usize, block: &[i32]| {
        if let Some(out) = &mut out[i] {
            out[t * channels..][..n * channels].write_copy_of_slice(&block[..n * channels]);
            raw.clear();
            super::x86::raw(&block[..n * channels], depth, raw);
            crcs[i] = super::more(crcs[i], raw);
        }
    };
    // All of a lane together first: their frames are as far from each other as is worst for the cache.
    let mut block = [[Eight::ZERO; STEP / 4]; 8];
    match values {
        [y, x] => {
            for (r, (y, x)) in y[..n.next_multiple_of(4)].as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0).enumerate() {
                turned(&[y[0], x[0], y[1], x[1], y[2], x[2], y[3], x[3]], count, &mut block, r);
            }
            block.iter().enumerate().for_each(|(i, b)| put(i, flat(b)));
        }
        [v] => {
            for (r, rows) in v[..n.next_multiple_of(8)].as_chunks::<8>().0.iter().enumerate() {
                turned(rows, count, &mut block, r);
            }
            block.iter().enumerate().for_each(|(i, b)| put(i, flat(b)));
        }
        _ => {
            let mut block = vec![0; STEP * channels];
            for i in 0..8 {
                for (c, v) in values.iter().enumerate() {
                    block[c..].iter_mut().step_by(channels).zip(v).for_each(|(b, v)| *b = v.0[i] << (32 - depth));
                }
                put(i, &block);
            }
        }
    }
}

/// Eight rows of a number for each lane as a row for each lane, number `r` of `out`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn turned(rows: &[Eight; 8], count: __m128i, out: &mut [[Eight; STEP / 4]; 8], r: usize) {
    let v = |i: usize| _mm256_sll_epi32(rows[i].get(), count);
    let (a, b, c, d) = (v(0), v(1), v(2), v(3));
    let (e, f, g, h) = (v(4), v(5), v(6), v(7));
    let two = |a, b| (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let ((a, b), (c, d), (e, f), (g, h)) = (two(a, b), two(c, d), two(e, f), two(g, h));
    let four = |a, b| (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
    let ((a, c), (b, d), (e, g), (f, h)) = (four(a, c), four(b, d), four(e, g), four(f, h));
    for (i, (a, e)) in [(a, e), (c, g), (b, f), (d, h)].into_iter().enumerate() {
        out[i][r].set(_mm256_permute2x128_si256::<0x20>(a, e));
        out[i + 4][r].set(_mm256_permute2x128_si256::<0x31>(a, e));
    }
}

/// Adds the words of a packet in the order of their bits, all one bit further on.
#[target_feature(enable = "avx2")]
fn shifted(packet: &[u8], out: &mut Vec<u8>) {
    let words = packet.as_chunks::<4>().0;
    let Some(first) = words.first() else { return };
    let one = |before: u32, w: &[u8; 4]| (before << 31 | u32::from_le_bytes(*w) >> 1).to_be_bytes();
    out.reserve(4 * words.len());
    out.extend_from_slice(&one(0, first));
    let turn = _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
    let mut at = 1;
    for eight in words[1..].as_chunks::<8>().0 {
        // SAFETY: there are eight words, and as many from the one before on.
        let (v, before) = unsafe { (_mm256_loadu_si256(eight.as_ptr().cast()), _mm256_loadu_si256(eight.as_ptr().cast::<u32>().sub(1).cast())) };
        let v = _mm256_or_si256(_mm256_srli_epi32::<1>(v), _mm256_slli_epi32::<31>(before));
        let mut to = [0; 32];
        // SAFETY: there is room for 32 bytes.
        unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm256_shuffle_epi8(v, turn)) };
        out.extend_from_slice(&to);
        at += 8;
    }
    for i in at..words.len() {
        out.extend_from_slice(&one(u32::from_le_bytes(words[i - 1]), &words[i]));
    }
}
