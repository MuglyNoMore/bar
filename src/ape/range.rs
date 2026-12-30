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

//! The range coder of versions from 3.90 on, after apedec.c.

/// How a channel's values are scaled: 3.99 and later divide by `sum`, older ones shift by `k`.
#[derive(Clone, Copy)]
pub struct Scale {
    pub k: u32,
    pub sum: u32,
}

impl Default for Scale {
    fn default() -> Self {
        Scale { k: 10, sum: 16 << 10 }
    }
}

impl Scale {
    #[inline(always)]
    pub fn follow(&mut self, x: u32) {
        self.sum = self.sum.wrapping_add((x.wrapping_add(1) >> 1).wrapping_sub(self.sum.wrapping_add(16) >> 5));
        if self.k != 0 && self.sum < 1 << (self.k + 4) {
            self.k -= 1;
        } else if self.sum >= 1 << (self.k + 5) && self.k < 24 {
            self.k += 1;
        }
    }
}

/// How often each symbol comes, of 65536: the frequencies of all before it. Those from 65493 on are
/// single ones, the last of which means that the value follows in a longer form.
pub const COUNTS_3970: [u32; 22] = [
    0, 14824, 28224, 39348, 47855, 53994, 58171, 60926, 62682, 63786, 64463, 64878, 65126, 65276, 65365, 65419, 65450, 65469, 65480, 65487, 65491, 65493,
];
pub const COUNTS_3980: [u32; 22] = [
    0, 19578, 36160, 48417, 56323, 60899, 63265, 64435, 64971, 65232, 65351, 65416, 65447, 65466, 65476, 65482, 65485, 65488, 65490, 65491, 65492, 65493,
];
pub const LAST: u32 = 63;

/// For each 32nd of the frequencies the symbol of the first. The next one's may begin in between.
const fn guesses(counts: &[u32; 22]) -> [u8; 2048] {
    let mut t = [0; 2048];
    let (mut i, mut s) = (0, 0);
    while i < 2048 {
        while s < 20 && counts[s + 1] <= i as u32 * 32 {
            s += 1;
        }
        t[i] = s as u8;
        i += 1;
    }
    t
}
static GUESSES_3970: [u8; 2048] = guesses(&COUNTS_3970);
static GUESSES_3980: [u8; 2048] = guesses(&COUNTS_3980);

/// Bytes that must be readable after the data: what a block of each channel can take beyond its end. A
/// value has 16 bytes at most.
pub fn slack(channels: usize) -> usize {
    super::BLOCK * channels * 16 + 64
}

/// Signed values are kept as odd numbers for positive ones and even ones for the rest.
#[inline(always)]
pub fn signed(x: u32) -> i32 {
    ((x >> 1) ^ (x & 1).wrapping_sub(1)).wrapping_add(1) as i32
}

#[derive(Clone, Copy, Default)]
pub struct Coder {
    pub low: u32,
    pub range: u32,
    /// The bits to come, `left` of them from the highest on; those after them are to be ignored.
    pub bits: u64,
    pub left: u32,
    /// Where the bits after those come from.
    pub at: usize,
    /// Something can't be right.
    pub bad: bool,
}

#[inline(always)]
fn load(data: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(data[at..at + 8].try_into().unwrap())
}

impl Coder {
    /// Begins with the byte at `at`.
    pub fn new(data: &[u8], at: usize) -> Self {
        let bits = load(data, at);
        Coder { low: (bits >> 57) as u32, range: 1 << 7, bits: bits << 7, left: 57, at: at + 8, bad: false }
    }

    /// The first byte that was not needed so far.
    pub fn end(&self) -> usize {
        (self.at * 8 + 1 - self.left as usize) / 8
    }

    /// At least 56 bits are then there, which is enough for two steps.
    #[inline(always)]
    pub fn refill(&mut self, data: &[u8]) {
        self.bits |= load(data, self.at) >> self.left;
        self.at += (63 - self.left as usize) >> 3;
        self.left |= 56;
    }

    /// Makes the range larger than 2^23 by whole bytes, and says by how many bits.
    #[inline(always)]
    pub fn normalize(&mut self) -> u32 {
        let n = self.range.wrapping_sub(1).leading_zeros().wrapping_sub(1) & 24;
        self.range <<= n;
        self.low = self.low << n | (self.bits >> 1 >> (63 - n)) as u32;
        self.bits <<= n;
        self.left -= n;
        n
    }

    /// One of `total` alike, or `1 << shift` where that is quicker to divide by.
    #[inline(always)]
    fn even(&mut self, part: u32) -> u32 {
        let v = self.low / part;
        self.low -= v * part;
        self.range = part;
        v
    }

    /// A number of `n` bits.
    #[inline(always)]
    fn straight(&mut self, data: &[u8], n: u32) -> u32 {
        self.refill(data);
        self.normalize();
        self.even(self.range >> n)
    }

    #[inline(always)]
    fn symbol(&mut self, data: &[u8], counts: &[u32; 22], guesses: &[u8; 2048]) -> u32 {
        self.refill(data);
        self.normalize();
        let part = self.range >> 16;
        let at = self.low / part;
        if at >= 65493 {
            self.bad |= at > 65535;
            self.low -= at * part;
            self.range = part;
            return at.wrapping_sub(65535 - LAST) & 63;
        }
        let mut s = guesses[at as usize >> 5] as usize & 31;
        while at >= counts[(s + 1).min(21)] {
            s += 1;
        }
        self.low -= part * counts[s.min(21)];
        self.range = part * (counts[(s + 1).min(21)] - counts[s.min(21)]);
        s as u32
    }

    /// How many times the pivot is in the next value.
    #[inline(always)]
    pub fn over_3990(&mut self, data: &[u8]) -> u32 {
        let mut over = self.symbol(data, &COUNTS_3980, &GUESSES_3980);
        if over == LAST {
            over = self.straight(data, 16) << 16;
            over |= self.straight(data, 16);
            self.refill(data);
        }
        over
    }

    /// The rest of the value, after `over_3990`.
    #[inline(always)]
    pub fn base_3990(&mut self, data: &[u8], pivot: u32) -> u32 {
        self.normalize();
        if pivot < 0x10000 {
            return self.even(self.range / pivot);
        }
        let bits = 16 - pivot.leading_zeros();
        let high = self.even(self.range / ((pivot >> bits) + 1));
        (high << bits).wrapping_add(self.straight(data, bits))
    }

    #[inline(always)]
    pub fn plain_3990(&mut self, data: &[u8], pivot: u32) -> u32 {
        self.over_3990(data).wrapping_mul(pivot).wrapping_add(self.base_3990(data, pivot))
    }

    #[inline(always)]
    fn value_3990(&mut self, data: &[u8], scale: &mut Scale) -> i32 {
        let x = self.plain_3990(data, (scale.sum >> 5).max(1));
        scale.sum = scale.sum.wrapping_add((x.wrapping_add(1) >> 1).wrapping_sub(scale.sum.wrapping_add(16) >> 5));
        signed(x)
    }

    #[inline(always)]
    pub fn plain_3900(&mut self, data: &[u8], k: u32, early: bool) -> u32 {
        let mut over = self.symbol(data, &COUNTS_3970, &GUESSES_3970);
        let k = if over == LAST {
            over = 0;
            self.straight(data, 5)
        } else {
            k.saturating_sub(1)
        };
        let x = if k <= 16 || early {
            self.bad |= k > 23;
            self.straight(data, k.min(23))
        } else {
            let low = self.straight(data, 16);
            low | self.straight(data, k - 16) << 16
        };
        // (In the longer form `k` can be 32, but nothing is shifted then.)
        x.wrapping_add(over.wrapping_shl(k))
    }

    #[inline(always)]
    fn value_3900(&mut self, data: &[u8], scale: &mut Scale, early: bool) -> i32 {
        let x = self.plain_3900(data, scale.k, early);
        scale.follow(x);
        signed(x)
    }

    /// The values of up to two channels by turns, for 3.99.
    pub fn read_3990(&mut self, data: &[u8], scales: &mut [Scale], out: &mut [&mut [i32]]) {
        #[cfg(target_arch = "x86_64")]
        if super::x86::avx2() {
            // SAFETY: `avx2` asked for all it needs.
            return unsafe { super::one::read::<true>(self, data, scales, out) };
        }
        match (scales, out) {
            ([a, b], [y, x]) => {
                for (y, x) in y.iter_mut().zip(x.iter_mut()) {
                    *y = self.value_3990(data, a);
                    *x = self.value_3990(data, b);
                }
            }
            (scales, out) => {
                for i in 0..out[0].len() {
                    for (scale, out) in scales.iter_mut().zip(out.iter_mut()) {
                        out[i] = self.value_3990(data, scale);
                    }
                }
            }
        }
    }

    /// The same for 3.90 to 3.98. `early` is for what comes before 3.91.
    pub fn read_3900(&mut self, data: &[u8], scales: &mut [Scale], early: bool, out: &mut [&mut [i32]]) {
        #[cfg(target_arch = "x86_64")]
        if !early && super::x86::avx2() {
            // SAFETY: as above.
            return unsafe { super::one::read::<false>(self, data, scales, out) };
        }
        for i in 0..out[0].len() {
            for (scale, out) in scales.iter_mut().zip(out.iter_mut()) {
                out[i] = self.value_3900(data, scale, early);
            }
        }
    }

    /// Begins anew where a channel ends, before 3.93.
    pub fn restart(&mut self, data: &[u8]) {
        self.refill(data);
        self.normalize();
        *self = Coder { bad: self.bad, ..Coder::new(data, self.end() - 1) };
    }
}
