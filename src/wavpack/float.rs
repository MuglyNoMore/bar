//! WavPack floating-point restoration. See reference/wavpack-5.9.0/src/unpack_floats.c
//! and COPYING.WavPack. Keep the IEEE bits until playback or MD5 verification.
use super::finish::Extra;
use anyhow::{ensure, Result};

/// A block's floats, made from whole numbers and what those couldn't hold.
pub(super) struct Floats<'a> {
    flags: u32,
    pub shift: u32,
    pub max_exp: u32,
    /// How many of the low bits that a sample lacks are zeros at least, and how many are sent at most,
    /// unless that is 0.
    pub min_zeros: u32,
    pub max_ones: u32,
    pub extra: Extra<'a>,
    expected: Option<u32>,
    pub sum: u32,
}
impl<'a> Floats<'a> {
    pub fn new(fields: &[&'a [u8]; 64]) -> Result<Self> {
        let [flags, shift, max_exp, _] = <[u8; 4]>::try_from(fields[8])?.map(u32::from);
        ensure!(shift < 32, "invalid WavPack float shift");
        let (mut extra, expected, new) = Extra::of(fields)?;
        let (min_zeros, max_ones) = if new { (extra.get(5)?, extra.get(5)?) } else { (0, 0) };
        Ok(Self { flags, shift, max_exp, min_zeros, max_ones, extra, expected, sum: u32::MAX })
    }
    pub fn as_expected(&self) -> bool {
        self.expected.is_none_or(|sum| sum == self.sum)
    }
    /// Whether there is anything besides the whole numbers, and a checksum.
    #[cfg(target_arch = "x86_64")]
    pub fn sent(&self) -> bool {
        self.expected.is_some()
    }
    /// Whether the low bits that a sample lacks are ones.
    #[cfg(target_arch = "x86_64")]
    pub fn ones(&self) -> bool {
        self.flags & 1 != 0
    }
    /// Whether they are sent.
    #[cfg(target_arch = "x86_64")]
    pub fn low_sent(&self) -> bool {
        self.sent() && self.flags & 5 == 4
    }
    /// Whether something is sent for each zero.
    #[cfg(target_arch = "x86_64")]
    pub fn zeros_sent(&self) -> bool {
        self.sent() && self.flags & 8 != 0
    }
    pub fn apply(&mut self, mut xs: &mut [i32]) -> Result<()> {
        // Exponents then never reach the bottom, and no sample has a bit of its own that tells how it goes on.
        #[cfg(target_arch = "x86_64")]
        let usual = (24..=254).contains(&self.max_exp) && (self.flags & 3 != 2 || !self.sent()) && super::x86::avx2();
        while !xs.is_empty() {
            #[cfg(target_arch = "x86_64")]
            if usual && xs.len() >= 8 {
                // SAFETY: the processor has what it takes.
                let done = unsafe { super::x86::samples::floats(xs, self) };
                xs = &mut xs[done..];
            }
            let some = xs.len().min(8);
            let (now, rest) = xs.split_at_mut(some);
            for v in now {
                *v = self.one(*v)?;
            }
            xs = rest;
        }
        Ok(())
    }
    fn one(&mut self, v: i32) -> Result<i32> {
        let (flags, sent, bits) = (self.flags, self.expected.is_some(), &mut self.extra);
        let mut exp = self.max_exp;
        let mut sign = u32::from(v < 0);
        let mut m = (v << self.shift).unsigned_abs();
        if v == 0 {
            exp = 0;
            if sent && flags & 8 != 0 {
                // Values too small to survive alignment, and negative zero.
                if bits.get(1)? != 0 {
                    m = bits.get(23)?;
                    if self.max_exp >= 25 { exp = bits.get(8)?; }
                    sign = bits.get(1)?;
                } else if flags & 16 != 0 {
                    sign = bits.get(1)?;
                }
            }
        } else if m >= 1 << 24 {
            if sent {
                ensure!(m == 1 << 24, "invalid WavPack float exception");
                exp = 255;
                m = if bits.get(1)? == 0 { 0 } else { bits.get(23)? };
            } else {
                let n = 8 - m.leading_zeros();
                m >>= n;
                exp = (exp + n) & 255;
            }
        } else {
            // Normalise up to the hidden bit, stopping at subnormal values.
            let n = (m.leading_zeros() - 8).min(exp.saturating_sub(1));
            exp = exp.saturating_sub(n);
            if m << n < 1 << 23 { exp = 0; }
            if n > 0 {
                m <<= n;
                if flags & 1 != 0 || (sent && flags & 2 != 0 && bits.get(1)? != 0) {
                    m |= (1 << n) - 1;
                } else if sent && flags & 4 != 0 {
                    let zeros = self.min_zeros.min(n).max(if self.max_ones == 0 { 0 } else { n.saturating_sub(self.max_ones) });
                    m |= bits.get(n - zeros)? << zeros;
                }
            }
        }
        m &= 0x7fffff;
        self.sum = self.sum.wrapping_mul(27).wrapping_add(m * 9 + exp * 3 + sign);
        Ok((sign << 31 | exp << 23 | m) as i32)
    }
}
