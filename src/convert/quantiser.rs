//! From floating point to whole numbers, with TPDF dither: noise of one step peak that is the difference of two random numbers. These come from one
//! xorshift generator of 64 bits. Eight lanes make its numbers together, each a stretch of them.

use crate::vectors::vectors;

const LANES: usize = 8;
/// Differences in a lane's stretch.
const EACH: usize = 128;
const ALL: usize = LANES * EACH;

/// The generator's first state.
const SEED: u64 = 0x2545_f491_4f6c_dd1d;

#[inline(always)]
const fn step(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^ state << 17
}

/// What each bit of a state has become so many steps later. Shifts and exclusive ors are all that the generator does: a whole state becomes the
/// exclusive or of what its bits become.
const fn later(steps: usize) -> [u64; 64] {
    let (mut later, mut bit) = ([0; 64], 0);
    while bit < 64 {
        let (mut state, mut n) = (1 << bit, 0);
        while n < steps {
            state = step(state);
            n += 1;
        }
        later[bit] = state;
        bit += 1;
    }
    later
}

/// Where the lanes begin.
const FIRST: [u64; LANES] = {
    let (later, mut all, mut n) = (later(2 * EACH), [SEED; LANES], 1);
    while n < LANES {
        let (mut state, mut bit) = (0, 0);
        while bit < 64 {
            state ^= later[bit] & (all[n - 1] >> bit & 1).wrapping_neg();
            bit += 1;
        }
        all[n] = state;
        n += 1;
    }
    all
};

/// `(a - b) as f64 / 2^53` for numbers below 2^53, in a way that every processor has vectors for. The halves of the difference plus 2^53 become the
/// last bits of 2^84 and of 2^52, and what is too much is taken off: all of it is exact.
#[inline(always)]
fn apart(a: u64, b: u64) -> f64 {
    const OVER: f64 = (1u128 << 84) as f64 + 3.0 * (1u64 << 52) as f64;
    let d = a + (1 << 53) - b;
    let (high, low) = (f64::from_bits(0x4530 << 48 | d >> 32), f64::from_bits(0x4330 << 48 | d & 0xffff_ffff));
    ((high - OVER) + low) * (1.0 / (1u64 << 53) as f64)
}

vectors! {
    /// The next stretch of every lane. Afterwards the lanes are where those that follow begin.
    fn fill(lanes: &mut [u64; LANES], noise: &mut [f64; ALL]) {
        const LATER: [u64; 64] = later(2 * ALL);
        let mut rows = [[0.0; LANES]; EACH];
        let mut s = std::mem::take(lanes);
        for (bit, later) in LATER.iter().enumerate() {
            for (to, s) in lanes.iter_mut().zip(&s) {
                *to ^= later & (s >> bit & 1).wrapping_neg();
            }
        }
        for row in &mut rows {
            for (to, s) in row.iter_mut().zip(&mut s) {
                let first = step(*s);
                *s = step(first);
                *to = apart(first >> 11, *s >> 11);
            }
        }
        for (lane, to) in noise.as_chunks_mut::<EACH>().0.iter_mut().enumerate() {
            for (to, row) in to.iter_mut().zip(&rows) {
                *to = row[lane];
            }
        }
    }
}

vectors! {
    /// As many samples as there are places in `to`. Returns how many were beyond what `bits` hold.
    fn reduce(data: &[f64], noise: &[f64], bits: u8, to: &mut [i32]) -> u64 {
        let scale = (1u64 << (bits - 1)) as f64;
        let (low, high, shift) = (-scale, scale - 1.0, 32 - u32::from(bits));
        let mut clipped = 0;
        for ((to, x), noise) in to.iter_mut().zip(data).zip(noise) {
            let v = (x * scale + noise).round();
            clipped += u64::from(v < low) + u64::from(v > high);
            // Written so that nothing but numbers of 32 bits is left.
            let v = if v == v { v } else { 0.0 };
            let v = if v < high { v } else { high };
            let v = if v > low { v } else { low };
            // SAFETY: as said.
            *to = unsafe { v.to_int_unchecked::<i32>() } << shift;
        }
        clipped
    }
}

/// Quantises to `bits` with dither (none at 32 bits), counting clipped samples.
pub struct Quantiser {
    bits: u8,
    /// Where the lanes begin next.
    lanes: [u64; LANES],
    /// In steps of the numbers that come out; so many of them are used up.
    noise: [f64; ALL],
    used: usize,
    pub clipped: u64,
}

impl Quantiser {
    pub fn new(bits: u8) -> Self {
        // Without dither the noise stays nothing.
        Quantiser { bits, lanes: FIRST, noise: [0.0; ALL], used: if bits < 32 { ALL } else { 0 }, clipped: 0 }
    }

    /// Puts `data`, whose full scale is 1, behind what is in `out`, left-justified in i32.
    pub fn run(&mut self, mut data: &[f64], out: &mut Vec<i32>) {
        let from = out.len();
        out.resize(from + data.len(), 0);
        let mut to = &mut out[from..];
        while !data.is_empty() {
            if self.used == ALL {
                fill(&mut self.lanes, &mut self.noise);
                self.used = 0;
            }
            let n = data.len().min(ALL - self.used);
            let (now, later) = std::mem::take(&mut to).split_at_mut(n);
            self.clipped += reduce(data, &self.noise[self.used..], self.bits, now);
            if self.bits < 32 {
                self.used += n;
            }
            (data, to) = (&data[n..], later);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the definition says, with pieces of any size.
    #[test]
    fn as_one_by_one() {
        let mut x = SEED;
        let data: Vec<f64> = (0..20_000).map(|i| {
            x = step(x);
            let v = x as i64 as f64 / 9223372036854775808.0;
            match i % 7 {
                0 => v * 1.1,
                1 => v / 65536.0,
                // Halves of a step.
                2 => ((x >> 48) as f64 - 32767.5) / 32768.0,
                3 => (x >> 40 & 0xff) as f64 / 16777216.0 - 1.0,
                4 => 1.0 - (x >> 40 & 0xff) as f64 / 16777216.0,
                5 if i % 11 == 0 => [f64::NAN, 0.0, -0.0, 1e300, -1e300][i % 5],
                _ => v,
            }
        }).collect();
        for bits in [16, 17, 20, 24, 31, 32] {
            let mut state = SEED;
            let mut uniform = || {
                state = step(state);
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            let (scale, mut clipped) = ((1u64 << (bits - 1)) as f64, 0);
            let want: Vec<i32> = data.iter().map(|x| {
                let noise = if bits < 32 { uniform() - uniform() } else { 0.0 };
                let v = (x * scale + noise).round();
                clipped += u64::from(v < -scale || v > scale - 1.0);
                (v.clamp(-scale, scale - 1.0) as i64 as i32) << (32 - bits)
            }).collect();
            assert!(clipped > 100);
            for piece in [1, 3, 1000, 1024, 20_000] {
                let (mut q, mut got) = (Quantiser::new(bits), Vec::new());
                data.chunks(piece).for_each(|d| q.run(d, &mut got));
                assert!(got == want, "{bits} bits, pieces of {piece}");
                assert_eq!(q.clipped, clipped, "{bits} bits, pieces of {piece}");
            }
        }
    }
}
