//! From 32 bits to 24: rounding, gain and dither of samples left-justified in i32. All are plain loops that the compiler makes vectors of,
//! on x86-64 compiled for AVX2 as well. And channels put side by side, whatever makes whole numbers of them.

/// Compiles a loop for AVX2 as well.
macro_rules! vectors {
    ($(#[$doc:meta])* $see:vis fn $name:ident($($arg:ident: $type:ty),*) $body:block) => {
        $(#[$doc])*
        $see fn $name($($arg: $type),*) {
            #[inline(always)]
            fn plain($($arg: $type),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn wide($($arg: $type),*) {
                    plain($($arg),*)
                }
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has it.
                    return unsafe { wide($($arg),*) };
                }
            }
            plain($($arg),*)
        }
    };
}

/// The nearest 24-bit value, halves upwards.
#[inline(always)]
fn nearest(v: i32) -> i32 {
    ((v >> 8) + (v >> 7 & 1)).min(0x7f_ffff) << 8
}

vectors! {
    pub fn round(samples: &mut [i32]) {
        samples.iter_mut().for_each(|v| *v = nearest(*v));
    }
}

vectors! {
    /// `round` after a multiplication, whose fraction is dropped.
    pub fn amplify(samples: &mut [i32], gain: f64) {
        for v in samples {
            // Written so that nothing but numbers of 32 bits is left.
            let x = f64::from(*v) * gain;
            let x = if x < 2147483647. { x } else { 2147483647. };
            let x = if x > -2147483648. { x } else { -2147483648. };
            // SAFETY: as said.
            *v = nearest(unsafe { x.to_int_unchecked() });
        }
    }
}

vectors! {
    /// `round` with noise, `bytes` having two for each sample.
    fn add(samples: &mut [i32], bytes: &[u8]) {
        for (v, b) in samples.iter_mut().zip(bytes.chunks_exact(2)) {
            let noise = i32::from(b[0]) - i32::from(b[1]);
            *v = ((*v >> 8) + ((*v & 0xff) + noise + 128 >> 8)).clamp(-0x80_0000, 0x7f_ffff) << 8;
        }
    }
}

/// How four samples of a channel become whole numbers.
#[cfg(target_arch = "x86_64")]
pub trait Four {
    type From;
    /// # Safety
    /// They must be there, and the processor have what this takes.
    unsafe fn four(p: *const Self::From) -> std::arch::x86_64::__m128i;
}

/// Puts channels side by side, four frames at a time and four channels together, or two or one. Gives how many frames are done: all but the
/// last three at most.
///
/// # Safety
/// Each of `from` must have `frames` samples, `to` room for all, and the processor what `F` takes: it is put in place, so the caller must be compiled for that.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub unsafe fn rows<F: Four>(from: &[*const F::From], frames: usize, to: *mut i32) -> usize {
    use std::arch::x86_64::*;
    let (n, done) = (from.len(), frames / 4 * 4);
    for at in (0..done).step_by(4) {
        let to = to.add(at * n);
        // Not a closure: that wouldn't be compiled for what the caller is.
        macro_rules! load {
            ($c:expr) => {
                F::four(from.get_unchecked($c).add(at))
            };
        }
        let mut c = 0;
        while c + 4 <= n {
            let (e, f, g, h) = (load!(c), load!(c + 1), load!(c + 2), load!(c + 3));
            let (e, f) = (_mm_unpacklo_epi32(e, f), _mm_unpackhi_epi32(e, f));
            let (g, h) = (_mm_unpacklo_epi32(g, h), _mm_unpackhi_epi32(g, h));
            _mm_storeu_si128(to.add(c).cast(), _mm_unpacklo_epi64(e, g));
            _mm_storeu_si128(to.add(n + c).cast(), _mm_unpackhi_epi64(e, g));
            _mm_storeu_si128(to.add(2 * n + c).cast(), _mm_unpacklo_epi64(f, h));
            _mm_storeu_si128(to.add(3 * n + c).cast(), _mm_unpackhi_epi64(f, h));
            c += 4;
        }
        if c + 2 <= n {
            let (e, f) = (load!(c), load!(c + 1));
            let (e, f) = (_mm_unpacklo_epi32(e, f), _mm_unpackhi_epi32(e, f));
            if n == 2 {
                _mm_storeu_si128(to.cast(), e);
                _mm_storeu_si128(to.add(4).cast(), f);
                continue;
            }
            _mm_storel_epi64(to.add(c).cast(), e);
            _mm_storel_epi64(to.add(n + c).cast(), _mm_unpackhi_epi64(e, e));
            _mm_storel_epi64(to.add(2 * n + c).cast(), f);
            _mm_storel_epi64(to.add(3 * n + c).cast(), _mm_unpackhi_epi64(f, f));
            c += 2;
        }
        if c < n {
            let four: [i32; 4] = std::mem::transmute(load!(c));
            for (i, v) in four.into_iter().enumerate() {
                to.add(i * n + c).write(v);
            }
        }
    }
    done
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Row([u8; 32]);
const ROWS: usize = 64;

/// Triangular (TPDF) dither of one 24-bit step peak, which turns the rounding error into benign, signal-independent noise. Two random bytes
/// a sample come from an xorshift generator of 64 bits.
pub struct Dither {
    /// Bits 24 to 31 of the generator's states: `ROWS` rows that are over, and the next ones, of which `used` bytes are used up.
    rows: [Row; 2 * ROWS],
    used: usize,
}

/// The generator's first state.
const SEED: u64 = 0x2545_f491_4f6c_dd1d;

const fn step(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^ state << 17
}

const FIRST: [Row; 2 * ROWS] = {
    let (mut rows, mut state, mut i) = ([Row([0; 32]); 2 * ROWS], SEED, ROWS * 32);
    while i < 2 * ROWS * 32 {
        state = step(state);
        rows[i / 32].0[i % 32] = (state >> 24) as u8;
        i += 1;
    }
    rows
};

/// Each state is the exclusive or of those so many before it: the generator's characteristic polynomial. The same holds with all distances
/// doubled, as squaring that polynomial doubles its exponents; and so with whole rows.
macro_rules! terms {
    ($do:ident) => {
        $do!(8 11 12 13 14 15 17 18 20 22 25 27 31 32 34 36 37 41 44 48 51 52 55 64)
    };
}

/// The next states, after those that are over.
fn advance(rows: &mut [Row; 2 * ROWS]) {
    rows.copy_within(ROWS.., 0);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has it.
        return unsafe { fill_wide(rows) };
    }
    fill(rows);
}

/// Makes the later half of the rows from the earlier one.
fn fill(rows: &mut [Row; 2 * ROWS]) {
    for i in ROWS..2 * ROWS {
        let mut sum = [0; 32];
        macro_rules! each {
            ($($back:literal)*) => { $(sum.iter_mut().zip(&rows[i - $back].0).for_each(|(s, r)| *s ^= r);)* };
        }
        terms!(each);
        rows[i].0 = sum;
    }
}

/// The same. The compiler takes `vxorps`, which some processors can start only once a cycle.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill_wide(rows: &mut [Row; 2 * ROWS]) {
    macro_rules! each {
        ($first:literal $($back:literal)*) => {
            // SAFETY: goes from the middle to the end, reading at most as many rows before it.
            unsafe {
                std::arch::asm!(
                    "2:",
                    concat!("vmovdqa {s}, [{row} - 32 * ", $first, "]"),
                    $(concat!("vpxor {s}, {s}, [{row} - 32 * ", $back, "]"),)*
                    "vmovdqa [{row}], {s}",
                    "add {row}, 32",
                    "cmp {row}, {end}",
                    "jne 2b",
                    s = out(ymm_reg) _, row = inout(reg) rows[ROWS..].as_mut_ptr() => _, end = in(reg) rows.as_ptr_range().end, options(nostack)
                );
            }
        };
    }
    terms!(each);
    // The compiler doesn't see that this is needed.
    std::arch::x86_64::_mm256_zeroupper();
}

impl Dither {
    pub fn new() -> Self {
        Dither { rows: FIRST, used: 0 }
    }

    /// Reduce 32-bit samples to 24 bits.
    pub fn run(&mut self, mut samples: &mut [i32]) {
        while !samples.is_empty() {
            if self.used == ROWS * 32 {
                advance(&mut self.rows);
                self.used = 0;
            }
            // SAFETY: rows are bytes, one after the other.
            let bytes = unsafe { std::slice::from_raw_parts(self.rows[ROWS..].as_ptr().cast::<u8>(), ROWS * 32) };
            let left = &bytes[self.used..];
            let (now, later) = samples.split_at_mut((left.len() / 2).min(samples.len()));
            add(now, left);
            self.used += 2 * now.len();
            samples = later;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples of all sizes, with those at the ends of the range and around the edges of rounding.
    fn samples(n: usize) -> Vec<i32> {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        (0..n)
            .map(|i| {
                state = step(state);
                let x = (state >> 32) as i32;
                match i % 5 {
                    0 => x,
                    1 => x >> 20,
                    2 => i32::MAX - (x & 0x3ff),
                    3 => i32::MIN + (x & 0x3ff),
                    _ => (x >> 9 << 8) + 128 - (x & 1),
                }
            })
            .collect()
    }

    fn compare(run: impl Fn(&mut [i32]), one: impl Fn(i32) -> i32) {
        for n in [0, 1, 7, 8, 33, 5000] {
            let all = samples(n);
            let mut got = all.clone();
            run(&mut got);
            assert_eq!(got, all.iter().map(|v| one(*v)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn rounding_and_gain_as_one_by_one() {
        compare(round, |v| ((v.saturating_add(128) >> 8).min(0x7f_ffff)) << 8);
        for gain in [0., 0.5, 0.7079457843841379, 1.0000001, 1.4125375446227544, 1.9952623149688795, 8.] {
            compare(|v| amplify(v, gain), |v| (((v as f64 * gain) as i64 + 128 >> 8).clamp(-0x80_0000, 0x7f_ffff) << 8) as i32);
        }
    }

    /// The dither as its definition says, with packets of any size.
    #[test]
    fn dither_as_one_by_one() {
        let all = samples(20000);
        let mut state = SEED;
        let mut next = || {
            state = step(state);
            (state >> 24) as i64 & 0xff
        };
        let expected: Vec<i32> = all
            .iter()
            .map(|v| {
                let noise = next() - next();
                (((*v as i64 + noise + 128) >> 8).clamp(-0x80_0000, 0x7f_ffff) << 8) as i32
            })
            .collect();
        let (mut rows, mut plain) = (FIRST, FIRST);
        advance(&mut rows);
        plain.copy_within(ROWS.., 0);
        fill(&mut plain);
        assert!(rows.iter().zip(&plain).all(|(a, b)| a.0 == b.0), "the portable code");
        for packet in [1, 3, 1000, 1024, 20000] {
            let mut got = all.clone();
            let mut dither = Dither::new();
            got.chunks_mut(packet).for_each(|p| dither.run(p));
            assert!(got == expected, "packets of {packet}");
        }
    }
}
