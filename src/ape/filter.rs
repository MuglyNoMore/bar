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

//! The adaptive filters of versions from 3.93 on, after apedec.c: 16 to 1280 weights that move with
//! the signs of what comes in and of what came out before.

use super::BLOCK;

/// Taps and shift of each filter, in the order they are undone, for the levels from 1000 to 5000.
pub const FILTERS: [&[(usize, u32)]; 5] = [&[], &[(16, 11)], &[(64, 11)], &[(32, 10), (256, 13)], &[(16, 11), (256, 13), (1280, 15)]];

/// By how many bits a sum is shifted.
#[cfg(target_arch = "x86_64")]
pub const fn shift_of(taps: usize) -> u32 {
    let (mut i, mut found) = (0, 0);
    while i < FILTERS.len() {
        let mut j = 0;
        while j < FILTERS[i].len() {
            if FILTERS[i][j].0 == taps {
                found = FILTERS[i][j].1;
            }
            j += 1;
        }
        i += 1;
    }
    found
}

/// Sixteen numbers, the size and alignment of a vector.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Row(pub [i16; 16]);

/// One channel's filter.
pub struct Filter {
    pub taps: usize,
    pub shift: u32,
    pub weights: Vec<Row>,
    /// The last `taps` outputs, held to 16 bits, and room for a block's and a row more. Then the same again with the
    /// steps by which each moves its weight.
    pub past: Vec<Row>,
    pub steps: Vec<Row>,
    /// The mean size of the outputs.
    pub mean: u32,
    #[cfg(target_arch = "x86_64")]
    pub ahead: super::taps::Ahead,
    /// Whether outputs were so large that only the portable code can be trusted, and whether to use that.
    #[cfg(target_arch = "x86_64")]
    pub absurd: bool,
    #[cfg(target_arch = "x86_64")]
    pub plain: bool,
}

impl Filter {
    pub fn new(taps: usize, shift: u32) -> Self {
        let zeros = |n: usize| vec![Row([0; 16]); n / 16];
        Filter {
            taps,
            shift,
            weights: zeros(taps),
            past: zeros(taps + BLOCK + 16),
            steps: zeros(taps + BLOCK + 16),
            mean: 0,
            #[cfg(target_arch = "x86_64")]
            ahead: super::taps::Ahead::new(taps),
            #[cfg(target_arch = "x86_64")]
            absurd: false,
            #[cfg(target_arch = "x86_64")]
            plain: false,
        }
    }

    pub fn reset(&mut self) {
        for rows in [&mut self.weights, &mut self.past, &mut self.steps] {
            rows.fill(Row([0; 16]));
        }
        self.mean = 0;
        #[cfg(target_arch = "x86_64")]
        {
            self.absurd = false;
            self.ahead.reset();
        }
    }

    /// Undoes the filter over up to a block. `old` is for versions before 3.98.
    pub fn run(&mut self, old: bool, data: &mut [i32]) {
        #[cfg(target_arch = "x86_64")]
        if super::x86::avx2() && !self.plain {
            // SAFETY: `avx2` asked for all it needs.
            return unsafe { super::taps::filter(self, old, data) };
        }
        match (self.taps, old) {
            (16, false) => self.plain::<16, false>(data),
            (32, false) => self.plain::<32, false>(data),
            (64, false) => self.plain::<64, false>(data),
            (256, false) => self.plain::<256, false>(data),
            (1280, false) => self.plain::<1280, false>(data),
            (16, true) => self.plain::<16, true>(data),
            (32, true) => self.plain::<32, true>(data),
            (64, true) => self.plain::<64, true>(data),
            (256, true) => self.plain::<256, true>(data),
            (1280, true) => self.plain::<1280, true>(data),
            _ => unreachable!(),
        }
    }

    fn plain<const N: usize, const OLD: bool>(&mut self, data: &mut [i32]) {
        assert!(data.len() <= BLOCK);
        let weights: &mut [i16; N] = flat(&mut self.weights).try_into().unwrap();
        let past = flat(&mut self.past);
        let steps = flat(&mut self.steps);
        for (i, v) in data.iter_mut().enumerate() {
            let sum = apply(weights, past[i..i + N].try_into().unwrap(), steps[i..i + N].try_into().unwrap(), v.signum() as i16);
            let out = v.wrapping_add(((sum >> (self.shift - 1)) + 1) >> 1);
            *v = out;
            past[i + N] = out.clamp(-32768, 32767) as i16;
            let new = &mut steps[i + N - 8..i + N + 1];
            if OLD {
                new[8] = out.signum() as i16 * 4;
                new[4] >>= 1;
                new[0] >>= 1;
            } else {
                new[8] = step(out, &mut self.mean);
                new[7] >>= 1;
                new[6] >>= 1;
                new[0] >>= 1;
            }
        }
        past.copy_within(data.len()..data.len() + N, 0);
        steps.copy_within(data.len()..data.len() + N, 0);
    }
}

pub fn flat(rows: &mut [Row]) -> &mut [i16] {
    // SAFETY: a row is sixteen numbers and nothing else.
    unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast(), rows.len() * 16) }
}

/// The sum of the products, and then each weight moved by its step.
#[inline(always)]
fn apply<const N: usize>(weights: &mut [i16; N], past: &[i16; N], steps: &[i16; N], sign: i16) -> i32 {
    let mut sum = 0i32;
    for i in 0..N {
        sum = sum.wrapping_add(weights[i] as i32 * past[i] as i32);
        weights[i] = weights[i].wrapping_add(steps[i].wrapping_mul(sign));
    }
    sum
}

/// The step an output begins with: larger for one that is above the mean.
#[inline(always)]
fn step(out: i32, mean: &mut u32) -> i16 {
    let (size, m) = (out.unsigned_abs() as u64, *mean as u64);
    let step = 8 << ((size > 3 * m) as u32 + (3 * size > 4 * m) as u32);
    let ahead = out.unsigned_abs().wrapping_sub(*mean) as i32;
    *mean = mean.wrapping_add((ahead / 16) as u32);
    out.signum() as i16 * step
}
