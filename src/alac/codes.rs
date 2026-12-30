// After Apple's reference decoder, ag_dec.c (Apple Lossless, https://github.com/macosforge/alac). Changed for
// barfoo: no branch on whether a code has its last bit, checked for where the packet ends.
//
// Copyright (c) 2011 Apple Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0: see COPYING.alac at the root of this repository for the
// full text.

//! The residuals' codes. Each is a number of ones up to 8, a zero, and `k` bits, or one less where they would
//! be 0 or 1. Nine ones are followed by the number as it is. `k` follows the mean of the numbers before it,
//! and where that is near 0 the next code is the length of a row of zeros.

use super::{window, Bits};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub pace: u32,
    pub mean: u32,
    pub most: u32,
    /// The bits of a number sent as it is.
    pub width: u32,
}

/// The pace all encoders use.
pub const USUAL: u32 = 40;
/// Ones that say that no code follows.
pub const ESCAPE: u32 = 9;
/// The mean, times 512, below which a row of zeros follows.
pub const QUIET: u32 = 128;

/// Where reading is: what comes next, and what it depends on.
#[derive(Clone, Copy)]
pub struct State {
    /// The bit.
    pub at: usize,
    pub mean: u32,
    /// After a row of zeros a number can't be 0: 1, else 0.
    pub least: u32,
}

impl State {
    pub fn new(bits: &Bits, p: Params) -> Self {
        Self { at: bits.at, mean: p.mean, least: 0 }
    }

    /// The next number, folded: 0, -1, 1, -2...
    #[inline(always)]
    pub fn number(&mut self, data: &[u8], p: Params) -> Result<u32> {
        let w = window(data, self.at).context("truncated ALAC packet")?;
        let k = (31 - ((self.mean >> 9) + 3).leading_zeros()).min(p.most);
        let ones = (!w).leading_zeros();
        let n = if ones < ESCAPE {
            let v = ((w << (ones + 1)) >> (64 - k)) as u32;
            self.at += (ones + k + (v > 1) as u32) as usize;
            // Ones times 2^k - 1, and what follows less 1.
            (ones << k) + v - ones - (v != 0) as u32
        } else {
            self.at += (ESCAPE + p.width) as usize;
            ((w << ESCAPE) >> (64 - p.width)) as u32
        };
        let folded = n.wrapping_add(self.least);
        self.least = 0;
        let slower = self.mean.wrapping_sub(p.pace.wrapping_mul(self.mean) >> 9);
        self.mean = if n > 0xffff { 0xffff } else { slower.wrapping_add(p.pace.wrapping_mul(folded)) };
        Ok(folded)
    }

    /// The length of a row of zeros, which follows where the mean is below `QUIET`.
    #[inline(always)]
    pub fn row(&mut self, data: &[u8], p: Params) -> Result<usize> {
        let w = window(data, self.at).context("truncated ALAC packet")?;
        let k = self.mean.leading_zeros() - 24 + ((self.mean + 16) >> 6);
        let ones = (!w).leading_zeros();
        let n = if ones < ESCAPE {
            let v = ((w << (ones + 1)) >> (64 - k)) as u32;
            self.at += (ones + k + (v > 1) as u32) as usize;
            ones * ((1 << k.min(p.most)) - 1) + v.saturating_sub(1)
        } else {
            self.at += ESCAPE as usize + 16;
            ((w << ESCAPE) >> 48) as u32
        };
        self.mean = 0;
        self.least = (n < 0xffff) as u32;
        Ok(n as usize)
    }
}

/// As many residuals as there are samples, to their channel `c`.
pub fn read<const N: usize>(bits: &mut Bits, p: Params, out: &mut [[i32; N]], c: usize) -> Result<()> {
    match p.pace {
        // (Said here once more, so that it is a constant.)
        USUAL => all(bits, Params { pace: USUAL, ..p }, out, c),
        _ => all(bits, p, out, c),
    }
}

#[inline(always)]
fn all<const N: usize>(bits: &mut Bits, p: Params, out: &mut [[i32; N]], c: usize) -> Result<()> {
    let mut s = State::new(bits, p);
    let mut i = 0;
    while i < out.len() {
        let n = s.number(bits.data, p)?;
        out[i][c] = (n >> 1) as i32 ^ -((n & 1) as i32);
        i += 1;
        if s.mean < QUIET && i < out.len() {
            let n = s.row(bits.data, p)?;
            let row = out.get_mut(i..i + n).context(ROW)?;
            row.iter_mut().for_each(|v| v[c] = 0);
            i += n;
        }
    }
    s.end(bits)
}

pub const ROW: &str = "invalid row of zeros in an ALAC packet";

impl State {
    /// All were read: goes on after them.
    pub fn end(self, bits: &mut Bits) -> Result<()> {
        ensure!(self.at <= bits.end, "truncated ALAC packet");
        bits.at = self.at;
        Ok(())
    }
}
