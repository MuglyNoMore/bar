//! The numbers' codes: ones and a zero, and some bits, the lowest first. Without any ones a number has as many bits as the
//! first of two parameters says. With ones it is larger than that can hold, and what is over has the second parameter,
//! which the ones but for the first are multiples of. Each parameter goes one up or down at a time, after the sum of
//! the latest numbers.

use anyhow::{ensure, Context, Result};

/// The most bits of a code that is read in one go. Shorter ones have parameters below 26, whose bounds have 31 bits.
pub const LONGEST: u32 = 26;
/// All numbers are below this: filters are never further from samples of 24 bits.
const MOST: u32 = 1 << 27;
/// Below which sum a parameter goes down, and above which it goes up.
pub const LOW: [u32; 32] = bounds(false);
pub const HIGH: [u32; 32] = bounds(true);

/// Sums stay below 16 times `MOST`, for which 26 is the highest.
const fn bounds(high: bool) -> [u32; 32] {
    let mut b = [if high { u32::MAX } else { 0 }; 32];
    let mut k = 0;
    while k < 26 {
        if high {
            b[k] = 32 << k;
        } else {
            b[k + 1] = 16 << (k + 1);
        }
        k += 1;
    }
    b
}

/// A parameter and sixteen times the mean of the numbers it is for.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Mean {
    pub k: u32,
    pub sum: u32,
}

impl Mean {
    #[inline(always)]
    fn add(&mut self, v: u32) {
        self.sum = self.sum.wrapping_sub(self.sum >> 4).wrapping_add(v);
        let k = (self.k & 31) as usize;
        self.k = self.k + (self.sum > HIGH[k]) as u32 - (self.sum < LOW[k]) as u32;
    }
}

/// A channel's two.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Rice {
    pub first: Mean,
    pub second: Mean,
}

impl Rice {
    pub const NEW: Self = {
        let mean = Mean { k: 10, sum: 1 << 14 };
        Self { first: mean, second: mean }
    };
}

pub struct Bits<'a> {
    /// With at least eight bytes more than there are.
    pub data: &'a [u8],
    pub at: usize,
    pub end: usize,
}

impl Bits<'_> {
    /// The 57 bits and more from here on, the first one lowest.
    #[inline(always)]
    fn window(&self) -> Result<u64> {
        let bytes = self.data.get(self.at >> 3..).and_then(|d| d.first_chunk()).context("truncated TTA frame")?;
        Ok(u64::from_le_bytes(*bytes) >> (self.at & 7))
    }

    /// The last bits, of which there are fewer than eight.
    pub fn rest(&self) -> Result<u64> {
        Ok(self.window()? & ((1 << (self.end - self.at)) - 1))
    }
}

impl Rice {
    /// The next number, folded: 0, 1, -1, 2...
    #[inline(always)]
    pub fn number(&mut self, bits: &mut Bits) -> Result<u32> {
        let Some((v, length)) = self.short(bits.window()?) else { return self.long(bits) };
        bits.at += length as usize;
        Ok(v)
    }

    /// The number of the code that `w` begins with, and how long that is. None when it is longer than `LONGEST`. Without a branch on
    /// whether there are ones, as that is hard to foretell.
    #[inline(always)]
    fn short(&mut self, w: u64) -> Option<(u32, u32)> {
        let ones = (!w).trailing_zeros();
        let above = (ones != 0) as u32;
        let k = if ones != 0 { self.second.k } else { self.first.k };
        let length = ones + 1 + k;
        if length > LONGEST {
            return None;
        }
        let v = ((w >> (ones + 1)) as u32 & !(u32::MAX << k)) + ((ones - above) << k);
        let mut second = self.second;
        second.add(v);
        self.second = if ones != 0 { second } else { self.second };
        let v = v + (above << self.first.k);
        self.first.add(v);
        Some((v, length))
    }

    /// What `number` does to the parameters for a number.
    pub fn follow(&mut self, v: u32) {
        match v.checked_sub(1 << self.first.k) {
            Some(v) => drop(self.above(v)),
            None => self.first.add(v),
        }
    }

    #[inline(always)]
    fn above(&mut self, v: u32) -> u32 {
        self.second.add(v);
        let v = v.wrapping_add(1 << self.first.k);
        self.first.add(v);
        v
    }

    /// One of any length.
    #[cold]
    fn long(&mut self, bits: &mut Bits) -> Result<u32> {
        let mut ones = 0u32;
        loop {
            ensure!(bits.at < bits.end, "truncated TTA frame");
            let n = (!bits.window()?).trailing_zeros().min(56);
            bits.at += n as usize;
            ones += n;
            if n < 56 {
                break;
            }
        }
        bits.at += 1;
        let k = if ones == 0 { self.first.k } else { self.second.k };
        let low = bits.window()? as u32 & ((1 << k) - 1);
        bits.at += k as usize;
        if ones == 0 {
            self.first.add(low);
            return Ok(low);
        }
        let v = low as u64 + (((ones - 1) as u64) << k);
        ensure!(v + (1 << self.first.k) < u64::from(MOST), "damaged TTA frame");
        Ok(self.above(v as u32))
    }
}

/// The next numbers of two channels.
#[inline(always)]
pub fn two([a, b]: &mut [Rice; 2], bits: &mut Bits) -> Result<[u32; 2]> {
    // Enough for two codes, unless one of them is very long.
    let window = bits.window()?;
    let Some((first, length)) = a.short(window) else { return Ok([a.long(bits)?, b.number(bits)?]) };
    bits.at += length as usize;
    let Some((second, length)) = b.short(window >> length) else { return Ok([first, b.long(bits)?]) };
    bits.at += length as usize;
    Ok([first, second])
}

/// Odd numbers are above 0.
#[inline(always)]
pub fn unfold(v: u32) -> i32 {
    let below = (v & 1).wrapping_sub(1);
    ((v.wrapping_add(1) >> 1) ^ below).wrapping_sub(below) as i32
}
