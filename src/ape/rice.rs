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

//! The Rice codes of versions before 3.90, after apedec.c.

use super::range::{signed, Scale};

/// Reads from the highest bit of each byte on. Past the end there are zeros.
pub struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    end: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8], at: usize) -> Self {
        Bits { data, at, end: data.len() * 8 }
    }

    pub fn at(&self) -> usize {
        self.at
    }

    /// Whether more was read than there is.
    pub fn over(&self) -> bool {
        self.at > self.end
    }

    /// At least 57 bits that come next, from the highest on.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let at = self.at >> 3;
        let word = match self.data.get(at..at + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().unwrap()),
            None => self.last(at),
        };
        word << (self.at & 7)
    }

    #[cold]
    fn last(&self, at: usize) -> u64 {
        (0..8).fold(0, |v, i| v << 8 | *self.data.get(at.saturating_add(i)).unwrap_or(&0) as u64)
    }

    /// A number of `n` bits, up to 32.
    #[inline(always)]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = (self.peek() >> 1 >> (63 - n)) as u32;
        self.at += n as usize;
        v
    }

    /// How many zeros there are before a one.
    #[inline(always)]
    fn zeros(&mut self) -> u32 {
        let n = self.peek().leading_zeros();
        if n < 57 {
            self.at += n as usize + 1;
            return n;
        }
        self.many_zeros()
    }

    #[cold]
    fn many_zeros(&mut self) -> u32 {
        let mut all = 0;
        while self.at < self.end {
            let n = self.peek().leading_zeros().min(56);
            all += n;
            self.at += n as usize;
            if n < 56 {
                self.at += 1;
                return all;
            }
        }
        // The data ended first.
        self.at = self.end + 1;
        0
    }

    /// Zeros, a one, and `k` bits, up to 24.
    #[inline(always)]
    fn code(&mut self, k: u32) -> u32 {
        let p = self.peek();
        let n = p.leading_zeros();
        if n + 1 + k <= 57 {
            self.at += (n + 1 + k) as usize;
            return n << k | (p << n << 1 >> 1 >> (63 - k)) as u32;
        }
        self.zeros() << k | self.get(k)
    }
}

fn bits_of(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// A channel of 3.80 to 3.85: the scale follows the sum of the last 64 values.
pub fn read_3800(b: &mut Bits, out: &mut [i32]) -> bool {
    // (Wrapping sums, as damaged data can hold anything.)
    let (len, mut sum) = (out.len(), 0u32);
    for v in &mut out[..len.min(5)] {
        *v = b.code(10) as i32;
        sum = sum.wrapping_add(*v as u32);
    }
    if len > 5 {
        let mut k = bits_of(sum / 10);
        for i in 5..len.min(64) {
            if k >= 24 {
                return false;
            }
            out[i] = b.code(k) as i32;
            sum = sum.wrapping_add(out[i] as u32);
            k = bits_of(sum / ((i as u32 + 1) * 2));
        }
        if k >= 24 {
            return false;
        }
        k = bits_of(sum >> 7);
        for i in 64..len {
            if k > 24 || b.over() {
                return false;
            }
            out[i] = b.code(k) as i32;
            sum = sum.wrapping_add(out[i] as u32).wrapping_sub(out[i - 64] as u32);
            k = bits_of(sum >> 7);
        }
    }
    for v in out {
        *v = signed(*v as u32);
    }
    !b.over()
}

/// A channel of 3.86 to 3.89. After 3.88 a long run of zeros makes the scale larger.
pub fn read_3860(b: &mut Bits, scale: &mut Scale, late: bool, out: &mut [i32]) -> bool {
    let Scale { mut k, mut sum } = *scale;
    for v in out {
        let mut n = b.zeros();
        if late && n >= 16 {
            k = k.saturating_add(n / 16 * 4);
            n &= 15;
        }
        if k > 25 {
            return false;
        }
        let x = (n << k).wrapping_add(b.get(k));
        sum = sum.wrapping_add(x).wrapping_sub(sum.wrapping_add(8) >> 4);
        if k != 0 && sum < 1 << (k + 4) {
            k -= 1;
        } else if sum >= 1 << (k + 5) && k < 24 {
            k += 1;
        }
        *v = signed(x);
    }
    *scale = Scale { k, sum };
    !b.over()
}
