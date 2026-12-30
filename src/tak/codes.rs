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

//! The codes of what the predictors missed by.
//!
//! There are 50 kinds. One has `n` bits, the lowest first, and more behind them where those are at least
//! some limit: a bit whether it is a longer code, and then for most a number of zeros and a one. All limits
//! are multiples of a sixteenth of 2^n, so the highest four of the `n` bits and what follows tell a code's
//! length and what is to be added to the `n` bits, by one of two tables. The kinds of less than four bits
//! have tables of their own.

use super::bits::Bits;
use anyhow::{ensure, Result};

/// A code's kind, from 1 on: its bits, from where on there are more, what each zero is worth, from where on
/// there are zeros (with the longer code's bit on top), and where the longest begin.
pub const fn kind(k: usize) -> [u32; 5] {
    // From the fifth on every two are twice the two before.
    const FIRST: [[u32; 5]; 6] = [[1, 1, 1, 3, 8], [2, 3, 1, 7, 6], [3, 5, 2, 14, 13], [3, 3, 3, 13, 24], [4, 11, 4, 28, 25], [4, 6, 6, 26, 48]];
    if k <= 6 {
        return FIRST[k - 1];
    }
    let up = (k as u32 - 5) / 2;
    let f = FIRST[4 + (k - 5) % 2];
    [f[0] + up, f[1] << up, f[2] << up, f[3] << up, f[4] << up]
}
pub const KINDS: usize = 50;

/// How many bits a table is asked with. A code that they don't show whole is one of `LONG`.
pub const ASKED: u32 = 10;
/// Tables have how many more bits a code takes than `n`, and above those what to add to the `n` bits.
pub const LONG: u16 = 0x80;
pub type Table = [u16; 1 << ASKED];

/// The table for the kind `k`, one of the first six.
pub const fn table<const N: usize>(k: usize) -> [u16; N] {
    let [n, limit, step, zeros, _] = kind(k);
    let mut t = [0; N];
    let mut i = 0;
    while i < t.len() as u32 {
        let low = i & ((1 << n) - 1);
        let rest = i >> n;
        let (len, add) = if low < limit {
            (0, 0)
        } else if rest & 1 == 0 {
            (1, 0)
        } else if low + (1 << n) < zeros {
            (1, (1 << n) - limit)
        } else if rest >> 1 == 0 {
            (LONG as u32, 0)
        } else {
            let z = (rest >> 1).trailing_zeros();
            (z + 2, (1 << n) - limit + step * z)
        };
        t[i as usize] = (len | add << 8) as u16;
        i += 1;
    }
    t
}
static TABLES: [Table; 6] = [table(1), table(2), table(3), table(4), table(5), table(6)];

/// How to read a kind of codes.
#[derive(Clone, Copy)]
pub struct Reading {
    pub table: &'static Table,
    pub n: u32,
    /// Where the bits begin that the table is asked with, and how far what it says is shifted up.
    pub from: u32,
    /// Which bits are a part of the value.
    pub mask: u32,
}

/// Which of the six tables the kind `k` has.
pub const fn table_of(k: usize) -> usize {
    if k > 4 { 4 + (k - 5) % 2 } else { k - 1 }
}

pub fn reading(k: usize) -> Reading {
    let n = kind(k)[0];
    Reading { table: &TABLES[table_of(k)], n, from: n.saturating_sub(4), mask: (1 << n) - 1 }
}

/// Any code, one step after another.
#[cold]
#[inline(never)]
pub fn long(bits: &mut Bits, k: usize) -> Result<u32> {
    let [n, limit, step, zeros, longest] = kind(k);
    let v = bits.take(n);
    if v < limit || !bits.flag() {
        return Ok(v);
    }
    let v = v + (1 << n);
    if v < zeros {
        return Ok(v - limit);
    }
    let z = bits.zeros(9);
    if z < 9 {
        return Ok(v + step * z - limit);
    }
    let size = match bits.take(3) {
        0 => return Ok(v + longest),
        7 => 7 + bits.take(5),
        size => size,
    };
    ensure!(size < 30, "invalid TAK code");
    Ok(v.wrapping_add(step.wrapping_mul(bits.take(size) + 1)).wrapping_add(longest))
}

/// Runs of codes: their kind, with 0 for silence, and length.
pub struct Segments {
    all: [(u8, u16); 128],
    count: usize,
}

impl Segments {
    pub fn new() -> Self {
        Self { all: [(0, 0); 128], count: 0 }
    }

    /// Read how `len` codes are laid out. A new kind can come after each `run` of them.
    pub fn read(&mut self, bits: &mut Bits, run: usize, len: usize) -> Result<()> {
        self.count = 0;
        if !bits.flag() {
            return self.add(bits.take(6) as i32, len);
        }
        // What is left over belongs to the last run when it is less than half of one.
        let (mut runs, mut last) = (len / run, len % run);
        if last < run / 2 {
            last += run;
        } else {
            runs += 1;
        }
        ensure!((2..=128).contains(&runs), "invalid TAK codes");
        let mut k = bits.take(6) as i32;
        self.add(k, run)?;
        for i in 1..runs {
            k = match bits.zeros(6) {
                0 => k,
                1 => k - 1,
                2 => k + 1,
                6 => bits.take(6) as i32,
                z if bits.flag() => k + 1 - z as i32,
                z => k + z as i32 - 1,
            };
            self.add(k, if i == runs - 1 { last } else { run })?;
        }
        Ok(())
    }

    fn add(&mut self, k: i32, len: usize) -> Result<()> {
        ensure!((0..=KINDS as i32).contains(&k), "invalid TAK code");
        match self.all[..self.count].last_mut() {
            Some(s) if s.0 == k as u8 => s.1 += len as u16,
            _ => {
                self.all[self.count] = (k as u8, len as u16);
                self.count += 1;
            }
        }
        Ok(())
    }

    pub fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.all[..self.count].iter().map(|&(k, len)| (k as usize, len as usize))
    }
}

/// Codes hold numbers around 0, those below it at odd places.
#[inline(always)]
pub fn unfold(v: u32) -> i32 {
    (v >> 1) as i32 ^ -(v as i32 & 1)
}

/// Read codes of the kind `k` until `out` is full.
#[inline(always)]
pub fn read(bits: &mut Bits, k: usize, out: &mut [i32]) -> Result<()> {
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    // As many as 57 bits hold for certain.
    match kind(k)[0] {
        0..=8 => groups::<4>(bits, k, out),
        9..=12 => groups::<3>(bits, k, out),
        13..=22 => groups::<2>(bits, k, out),
        _ => groups::<1>(bits, k, out),
    }
}

#[inline(always)]
fn groups<const G: usize>(bits: &mut Bits, k: usize, out: &mut [i32]) -> Result<()> {
    let r = reading(k);
    let (groups, rest) = out.as_chunks_mut::<G>();
    for group in groups {
        let mut word = bits.peek();
        let mut used = 0;
        for to in group {
            let e = r.table[(word >> r.from) as usize % (1 << ASKED)];
            if e & LONG != 0 {
                bits.skip(used);
                *to = long(bits, k)? as i32;
                (word, used) = (bits.peek(), 0);
                continue;
            }
            *to = ((word as u32 & r.mask) + ((e as u32 >> 8) << r.from)) as i32;
            let len = r.n + (e as u32 & 0x7f);
            word >>= len;
            used += len;
        }
        bits.skip(used);
    }
    for to in rest {
        *to = long(bits, k)? as i32;
    }
    Ok(())
}

/// Read all of `segments` as they are coded.
pub fn all(bits: &mut Bits, segments: &Segments, out: &mut [i32]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if super::avx2() {
        // SAFETY: asked just now.
        return unsafe { super::x86::codes(bits, segments, out) };
    }
    all_with(bits, segments, out)
}

#[inline(always)]
pub fn all_with(bits: &mut Bits, segments: &Segments, out: &mut [i32]) -> Result<()> {
    let mut at = 0;
    for (k, len) in segments.iter() {
        read(bits, k, &mut out[at..at + len])?;
        ensure!(!bits.over(), "truncated TAK frame");
        at += len;
    }
    Ok(())
}

/// Read the numbers in `segments` where there is no predictor.
pub fn residuals(bits: &mut Bits, segments: &Segments, out: &mut [i32]) -> Result<()> {
    all(bits, segments, out)?;
    out.iter_mut().for_each(|v| *v = unfold(*v as u32));
    Ok(())
}
