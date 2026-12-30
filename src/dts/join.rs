// Part of barfoo's DTS decoder, under the GNU Lesser General Public License, version 2.1 or later:
// see COPYING.DTS at the root of this repository for the full text.

//! The joining of two bands with AVX2 and FMA, in `f64`: `Set::join` in xll.rs has the plain steps.
//!
//! A number is kept as 1.5 * 2^52 + an offset + itself. There an `f64` has no bits for a fraction, so that taking
//! a product away rounds it, all in one instruction. `times` rounds halves upwards and the processor to even
//! ones, therefore
//! - 2^28 is added to what is multiplied, more than any of them has, and
//! - the factors are the next larger `f64`, which moves halves a little further up, but nothing else past one: it
//!   adds less than 2^29 times the factor's last place, half of what the product's last place is at most.
//!
//! What 2^28 times a factor adds to the result is a whole number, and is known: the offsets, which the plan has. They
//! are chosen so that none is left at the end.
//!
//! From input below 2^26 no number becomes larger than 3.46 times that, or 228 more by rounding.

use super::tables::BAND_JOIN;
use std::arch::x86_64::*;

/// 1.5 * 2^52.
const WHOLE: f64 = (3u64 << 51) as f64;
/// What is added to what is multiplied.
const MORE: i64 = 1 << 28;
/// The bits that input may have.
const MOST: u32 = 26;
const STEPS: usize = 28;
/// So many samples of a band go through all steps before the next ones, in the first level's cache.
const BLOCK: usize = 224;

/// Take what is multiplied, less `less`, times `by` from the other band's.
#[derive(Clone, Copy)]
#[repr(C)]
struct Step {
    less: [f64; 4],
    by: [f64; 4],
}

#[repr(align(32))]
struct Plan {
    /// Those up to where the lower band is moved by one sample, and then three for each.
    first: [Step; 7],
    more: [[Step; 3]; 7],
    /// What the samples begin with, and those of the lower band from before.
    low: f64,
    high: f64,
    past: [f64; 8],
}

static PLAN: Plan = {
    const fn all(v: f64) -> [f64; 4] {
        [v; 4]
    }
    /// The factor of a step, and its bits.
    const fn factor(k: usize) -> (i64, u32) {
        if k < 4 {
            return (BAND_JOIN[k] as i64, 22);
        }
        let (at, step) = ((k - 4) / 3, (k - 4) % 3);
        (BAND_JOIN[if step == 1 { 12 + at } else { 4 + at }] as i64, 23)
    }
    /// How far the offsets have moved before the step `k`, of the lower band and of the upper one: by turns the one and the
    /// other changes, but the lower one twice in a row where it moves by a sample.
    const fn moved(k: usize) -> [i64; 2] {
        let (mut to, mut i) = ([0; 2], 0);
        while i < k {
            let (by, bits) = factor(i);
            to[which(i)] -= (MORE >> bits) * by;
            i += 1;
        }
        to
    }
    const fn which(k: usize) -> usize {
        if k < 4 { k % 2 } else { ((k - 4) % 3 == 1) as usize }
    }
    let end = moved(STEPS);
    let mut plan = Plan { first: [Step { less: all(0.0), by: all(0.0) }; 7], more: [[Step { less: all(0.0), by: all(0.0) }; 3]; 7], low: WHOLE - end[0] as f64, high: WHOLE - end[1] as f64, past: [WHOLE; 8] };
    let mut k = 0;
    while k < STEPS {
        let (by, bits) = factor(k);
        let from = 1 - which(k);
        let near = (by as f64 / (1u64 << bits) as f64).to_bits();
        let step = Step {
            less: all(WHOLE + (moved(k)[from] - end[from] - MORE) as f64),
            // Upwards also when it is negative.
            by: all(f64::from_bits(if by > 0 { near + 1 } else { near - 1 })),
        };
        if k < 7 {
            plan.first[k] = step;
        } else {
            plan.more[(k - 7) / 3][(k - 7) % 3] = step;
            if k % 3 == 1 {
                plan.past[8 - (k - 4) / 3] = WHOLE + (moved(k)[0] - end[0]) as f64;
            }
        }
        k += 1;
    }
    plan
};

/// Some steps for `U` vectors of both bands, the lower one first.
#[inline(always)]
unsafe fn steps<const U: usize, const N: usize>(steps: &[Step; N], low: &mut [__m256d; U], high: &mut [__m256d; U]) {
    let mut k = 0;
    while k < N {
        let (less, by) = (_mm256_loadu_pd(steps[k].less.as_ptr()), _mm256_loadu_pd(steps[k].by.as_ptr()));
        let mut u = 0;
        while u < U {
            if k % 2 == 0 {
                low[u] = _mm256_fnmadd_pd(_mm256_sub_pd(high[u], less), by, low[u]);
            } else {
                high[u] = _mm256_fnmadd_pd(_mm256_sub_pd(low[u], less), by, high[u]);
            }
            u += 1;
        }
        k += 1;
    }
}

/// The first seven steps, from whole numbers to `f64`.
#[inline(always)]
unsafe fn first<const U: usize>(from: [*const i32; 2], low: *mut f64, high: *mut f64) {
    let (mut l, mut h) = ([_mm256_setzero_pd(); U], [_mm256_setzero_pd(); U]);
    let (begin_low, begin_high) = (_mm256_castpd_si256(_mm256_set1_pd(PLAN.low)), _mm256_castpd_si256(_mm256_set1_pd(PLAN.high)));
    let mut u = 0;
    while u < U {
        l[u] = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_cvtepi32_epi64(_mm_loadu_si128(from[0].add(4 * u).cast())), begin_low));
        h[u] = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_cvtepi32_epi64(_mm_loadu_si128(from[1].add(4 * u).cast())), begin_high));
        u += 1;
    }
    steps(&PLAN.first, &mut l, &mut h);
    store(low, high, &l, &h);
}

#[inline(always)]
unsafe fn load<const U: usize>(low: *const f64, high: *const f64) -> ([__m256d; U], [__m256d; U]) {
    let (mut l, mut h) = ([_mm256_setzero_pd(); U], [_mm256_setzero_pd(); U]);
    let mut u = 0;
    while u < U {
        (l[u], h[u]) = (_mm256_loadu_pd(low.add(4 * u)), _mm256_loadu_pd(high.add(4 * u)));
        u += 1;
    }
    (l, h)
}

#[inline(always)]
unsafe fn store<const U: usize>(low: *mut f64, high: *mut f64, l: &[__m256d; U], h: &[__m256d; U]) {
    let mut u = 0;
    while u < U {
        _mm256_storeu_pd(low.add(4 * u), l[u]);
        _mm256_storeu_pd(high.add(4 * u), h[u]);
        u += 1;
    }
}

/// Three steps more.
#[inline(always)]
unsafe fn middle<const U: usize>(by: &[Step; 3], low: *mut f64, high: *mut f64) {
    let (mut l, mut h) = load::<U>(low, high);
    steps(by, &mut l, &mut h);
    store(low, high, &l, &h);
}

/// The last three, and both bands' samples by turns.
#[inline(always)]
unsafe fn last<const U: usize>(low: *const f64, high: *const f64, to: *mut i32) {
    let (mut l, mut h) = load::<U>(low, high);
    steps(&PLAN.more[6], &mut l, &mut h);
    let mut u = 0;
    while u < U {
        let both = _mm256_blend_epi32::<0xaa>(_mm256_castpd_si256(h[u]), _mm256_slli_epi64::<32>(_mm256_castpd_si256(l[u])));
        _mm256_storeu_si256(to.add(8 * u).cast(), both);
        u += 1;
    }
}

/// Join a lower and an upper band, with the lower one's last eight samples from before, to `to`. False when that must
/// be done by the plain steps: something is too loud, or the number of samples no multiple of eight.
pub fn join(past: &[i32; 8], low: &[i32], high: &[i32], to: &mut [i32]) -> bool {
    // The first one of the past isn't used.
    if super::fast::level() == 0 || low.len() % 8 != 0 || past[1..].iter().any(|v| v.unsigned_abs() >= 1 << MOST) {
        return false;
    }
    assert!(high.len() == low.len() && to.len() == 2 * low.len());
    // SAFETY: the processor has them, and the lengths are right.
    unsafe { blocks(past, low, high, to) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn blocks(past: &[i32; 8], low: &[i32], high: &[i32], to: &mut [i32]) -> bool {
    // The lower band's have eight from before in front of them, of which each three steps take one more.
    #[repr(align(64))]
    struct Rows([f64; 8 + 2 * BLOCK]);
    let mut rows = Rows([0.0; 8 + 2 * BLOCK]);
    for (k, to) in rows.0[..8].iter_mut().enumerate() {
        *to = past[k] as f64 + PLAN.past[k];
    }
    let rows = rows.0.as_mut_ptr();
    let (l, h) = (rows, rows.add(8 + BLOCK));
    let limit = _mm256_set1_epi32(1 << MOST);
    let mut all = _mm256_setzero_si256();
    let samples = low.len();
    let mut at = 0;
    while at < samples {
        let n = BLOCK.min(samples - at);
        let from = [low.as_ptr().add(at), high.as_ptr().add(at)];
        for t in (0..n).step_by(8) {
            for from in from {
                all = _mm256_or_si256(all, _mm256_add_epi32(_mm256_loadu_si256(from.add(t).cast()), limit));
            }
        }
        // As many together as there are registers for, and at the end two and two.
        let mut t = 0;
        while t + 28 <= n {
            first::<7>(from.map(|f| f.add(t)), l.add(8 + t), h.add(t));
            t += 28;
        }
        while t < n {
            // `t` is no multiple of eight here: the last eight again, rather than past the end.
            let last = t.min(n - 8);
            first::<2>(from.map(|f| f.add(last)), l.add(8 + last), h.add(last));
            t += 8;
        }
        for (i, by) in PLAN.more[..6].iter().enumerate() {
            let low = l.add(7 - i);
            let mut t = 0;
            while t + 16 <= n {
                middle::<4>(by, low.add(t), h.add(t));
                t += 16;
            }
            while t < n {
                middle::<2>(by, low.add(t), h.add(t));
                t += 8;
            }
        }
        let to = to.as_mut_ptr().add(2 * at);
        let mut t = 0;
        while t + 16 <= n {
            last::<4>(l.add(1 + t), h.add(t), to.add(2 * t));
            t += 16;
        }
        while t < n {
            last::<2>(l.add(1 + t), h.add(t), to.add(2 * t));
            t += 8;
        }
        for k in [0, 4] {
            _mm256_storeu_pd(l.add(k), _mm256_loadu_pd(l.add(n + k)));
        }
        at += n;
    }
    // Any other bit is set where one was too large.
    _mm256_testz_si256(all, _mm256_set1_epi32(!((2 << MOST) - 1))) != 0
}
