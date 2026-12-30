//! What makes samples of the numbers.

/// How far the coefficients move, the oldest value's first.
pub const STEPS: [i32; 8] = [1, 1, 1, 1, 1, 2, 2, 4];

/// The bits below the point of the filter's sum, and how close to 1 the weight of the sample before is.
pub fn shifts(bits: u32) -> (u32, u32) {
    match bits.div_ceil(8) {
        1 => (10, 4),
        2 => (9, 5),
        _ => (10, 5),
    }
}

/// What a channel's filter knows.
#[derive(Clone, Copy)]
pub struct Filter {
    pub coefs: [i32; 8],
    /// What they are for: the last five differences of differences of differences between the filter's own results, the last one
    /// of differences of differences, the last difference, and the last result.
    pub old: [i32; 8],
    /// The last sample.
    pub last: i32,
    /// Samples so far, up to `YOUNG`.
    age: usize,
}

/// For so many samples not all coefficients move: the first four begin one after the other, the fourth with the second sample.
pub const YOUNG: usize = 4;

impl Filter {
    pub const fn new() -> Self {
        Self { coefs: [0; 8], old: [0; 8], last: 0, age: 0 }
    }

    /// Every `step`th value of `v` from a number to a sample.
    #[inline(always)]
    pub fn run(&mut self, bits: u32, mut v: &mut [i32], step: usize) {
        while self.age < YOUNG && !v.is_empty() {
            self.go::<true>(bits, &mut v[..1], 1);
            self.age += 1;
            v = v.get_mut(step..).unwrap_or_default();
        }
        self.go::<false>(bits, v, step);
    }

    #[inline(always)]
    fn go<const FIRST: bool>(&mut self, bits: u32, v: &mut [i32], step: usize) {
        let (point, near) = shifts(bits);
        let Self { mut coefs, mut old, mut last, age } = *self;
        for v in v.iter_mut().step_by(step) {
            let error = *v;
            let mut sum: i32 = 1 << (point - 1);
            for i in 0..8 {
                sum = sum.wrapping_add(coefs[i].wrapping_mul(old[i]));
            }
            let new = error.wrapping_add(sum >> point);
            // Towards what would have been better. (Values of 0 count as above 0.)
            let sign = error.signum();
            for i in 0..8 {
                if FIRST && i + age < YOUNG {
                    continue;
                }
                let below = old[i] >> 31;
                coefs[i] = coefs[i].wrapping_add(((sign * STEPS[i]) ^ below) - below);
            }
            old.copy_within(1..5, 0);
            let first = new.wrapping_sub(old[7]);
            let second = first.wrapping_sub(old[6]);
            old[4] = second.wrapping_sub(old[5]);
            (old[5], old[6], old[7]) = (second, first, new);
            last = new.wrapping_add(near_to(last, near));
            *v = last;
        }
        *self = Self { coefs, old, last, age };
    }
}

/// `v` less a 2^`near`th of it, which is rounded up.
#[inline(always)]
fn near_to(v: i32, near: u32) -> i32 {
    v.wrapping_sub(v.wrapping_add((1 << near) - 1) >> near)
}

/// The channels from their differences, `up` from the lowest bits.
#[inline(always)]
pub fn apart(v: &mut [i32], channels: usize, up: u32) {
    for v in v.chunks_exact_mut(channels) {
        if channels > 1 {
            v[channels - 1] = v[channels - 1].wrapping_add(v[channels - 2] / 2);
            for c in (0..channels - 1).rev() {
                v[c] = v[c + 1].wrapping_sub(v[c]);
            }
        }
        v.iter_mut().for_each(|v| *v <<= up);
    }
}
