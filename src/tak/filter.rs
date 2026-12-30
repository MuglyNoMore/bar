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

// Ported to Rust for barfoo from FFmpeg 9.1's libavcodec/takdec.c. See COPYING.DTS for the LGPL text.

//! The predictors: up to 256 taps of 16 bits, made from reflection coefficients.

use super::bits::Bits;
use super::codes::{self, unfold, Segments};
use anyhow::{ensure, Result};

/// How many taps there can be. The last one isn't used, but does something: it only changes the sign.
pub const TAPS: [usize; 16] = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 0];
pub const MOST_TAPS: usize = 256;

/// A predictor's sum is shifted down by `quant`, kept to 14 bits and shifted up by `shift`. It works on
/// samples shifted down by the same, of which it sees the lowest 16 bits.
pub struct Filter {
    pub taps: [i16; MOST_TAPS],
    pub count: usize,
    pub quant: u32,
    pub shift: u32,
    /// The samples it sees, from the first it begins with, behind `LEAD` others that count for nothing.
    pub past: Vec<i16>,
    /// What the table says of codes that aren't put together yet.
    #[cfg(target_arch = "x86_64")]
    pub said: Vec<u16>,
}
pub const LEAD: usize = 16;

/// The step from the taps of a predictor to one with one more, `k`: each and its mirror image change.
fn step_up(taps: &mut [i32], k: i32) {
    let (low, high) = taps.split_at_mut(taps.len() / 2);
    let by = |v: i32| k.wrapping_mul(v).wrapping_add(256) >> 9;
    let odd = high.len() - low.len();
    if odd == 1 {
        high[0] = high[0].wrapping_add(by(high[0]));
    }
    for (a, b) in low.iter_mut().zip(high[odd..].iter_mut().rev()) {
        (*a, *b) = (a.wrapping_add(by(*b)), b.wrapping_add(by(*a)));
    }
}

/// The taps for the reflection coefficients `k`, the newest sample's first, with 15 bits behind the point.
fn steps(k: &[i32], taps: &mut [i32; MOST_TAPS]) {
    #[cfg(target_arch = "x86_64")]
    if super::avx2() {
        // SAFETY: asked just now.
        return unsafe { super::x86::steps(k, taps) };
    }
    for (i, &k) in k.iter().enumerate() {
        step_up(&mut taps[..i], k);
        taps[i] = k * 64;
    }
}

impl Filter {
    pub fn new() -> Self {
        Self {
            taps: [0; MOST_TAPS],
            count: 0,
            quant: 0,
            shift: 0,
            past: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            said: Vec::new(),
        }
    }

    /// Read a predictor with `count` taps. The oldest sample's is the first.
    pub fn read(&mut self, bits: &mut Bits, count: usize) -> Result<()> {
        self.count = count;
        self.shift = super::optional(bits);
        let size = bits.take(1) + 6;
        self.quant = 10;
        if bits.flag() {
            self.quant -= bits.take(3) + 1;
            ensure!(self.quant >= 3, "invalid TAK predictor");
        }
        let mut k = [0i32; MOST_TAPS];
        k[0] = bits.signed(10);
        k[1] = bits.signed(10);
        k[2] = bits.signed(size) << (10 - size);
        k[3] = bits.signed(size) << (10 - size);
        if count > 4 {
            let most = size - bits.take(1);
            for four in k[4..count].chunks_exact_mut(4) {
                let len = most - bits.take(2);
                four.iter_mut().for_each(|k| *k = bits.signed(len) << (10 - size));
            }
        }
        self.make(&k);
        Ok(())
    }

    /// The taps for reflection coefficients of 10 bits, of which all but the first two are multiples of 8.
    pub fn make(&mut self, k: &[i32; MOST_TAPS]) {
        let mut taps = [0i32; MOST_TAPS];
        steps(&k[..self.count], &mut taps);
        let down = 15 - self.quant;
        for (to, tap) in self.taps[..self.count].iter_mut().rev().zip(&taps) {
            *to = ((tap.wrapping_add(1 << (down - 1)) >> down) as i16).wrapping_neg();
        }
    }

    /// Read what `segments` hold and predict all but the first samples, which are in `plane` already.
    pub fn run(&mut self, bits: &mut Bits, segments: &Segments, plane: &mut [i32]) -> Result<()> {
        self.past.resize(LEAD + plane.len() + MOST_TAPS, 0);
        for (to, v) in self.past[LEAD..].iter_mut().zip(&plane[..self.count]) {
            *to = (v >> self.shift) as i16;
        }
        #[cfg(target_arch = "x86_64")]
        if super::avx2() && self.count > 0 {
            // SAFETY: asked just now.
            return unsafe { super::x86::run(self, bits, segments, plane) };
        }
        codes::all(bits, segments, &mut plane[self.count..])?;
        let end = self.count + segments.iter().map(|s| s.1).sum::<usize>();
        let plane = &mut plane[..end];
        if self.count == 0 {
            plane.iter_mut().for_each(|v| *v = unfold(*v as u32).wrapping_neg());
        } else {
            self.predict(plane);
        }
        Ok(())
    }

    /// Eight samples at a time. All that they take from those before them is summed first, as the
    /// compiler can do in vectors: the samples to come are zeros meanwhile.
    fn predict(&mut self, plane: &mut [i32]) {
        // Whole sixteens of taps, with zeros for older samples.
        let count = self.count.next_multiple_of(16);
        let mut taps = [0i16; MOST_TAPS];
        let taps = &mut taps[..count];
        taps[count - self.count..].copy_from_slice(&self.taps[..self.count]);
        // For each of eight what it gives to those after it.
        let near: [i32; 8] = std::array::from_fn(|i| taps[count - 1 - i] as i32);
        let (quant, shift) = (self.quant, self.shift);
        for (codes, at) in plane[self.count..].chunks_mut(8).zip((LEAD + self.count..).step_by(8)) {
            self.past[at..at + 8].fill(0);
            let past = &self.past[at - count..at + 8];
            let mut sums = [1i32 << (quant - 1); 8];
            for (i, s) in sums.iter_mut().enumerate() {
                // As many sums as the compiler wants to see to use its best instructions.
                let mut parts = [0i32; 16];
                for (p, t) in past[i..i + count].as_chunks::<16>().0.iter().zip(taps.as_chunks::<16>().0) {
                    for (s, (p, t)) in parts.iter_mut().zip(p.iter().zip(t)) {
                        *s = s.wrapping_add(*p as i32 * *t as i32);
                    }
                }
                *s = parts.iter().fold(*s, |s, v| s.wrapping_add(*v));
            }
            let mut last = [0i32; 8];
            for (i, v) in codes.iter_mut().enumerate() {
                let sum = (0..i).fold(sums[i], |s, j| s.wrapping_add(last[j].wrapping_mul(near[i - 1 - j])));
                let missed = unfold(*v as u32).wrapping_neg();
                let p = (sum >> quant).clamp(-8192, 8191);
                *v = (p << shift).wrapping_add(missed);
                // `v` shifted down, without waiting for it.
                last[i] = p.wrapping_add(missed >> shift) as i16 as i32;
            }
            for (to, v) in self.past[at..at + 8].iter_mut().zip(last) {
                *to = v as i16;
            }
        }
    }
}
