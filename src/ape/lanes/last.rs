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

//! The last predictor of eight frames at once, as in predict.rs.

use super::*;

/// One channel's state in eight frames. What the other channel's weights are for are that one's last
/// values too: an output less 31/32 of the one before is the value it was made of.
pub struct Last {
    own_weights: [Eight; 4],
    other_weights: [Eight; 5],
    /// The last value, and the differences of each and the one before, from the oldest on: a block's
    /// after four older ones.
    value: Eight,
    steps: [Eight; STEP + 4],
    out: Eight,
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn dot<const N: usize>(weights: &mut [Eight; N], x: [&Eight; N], to: __m256i) -> __m256i {
    let mut sum = _mm256_setzero_si256();
    for i in 0..N {
        let w = weights[i].get();
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(w, x[i].get()));
        weights[i].set(_mm256_add_epi32(w, _mm256_sign_epi32(to, x[i].get())));
    }
    sum
}

impl Last {
    pub fn new() -> Self {
        Last {
            own_weights: [eight(360), eight(317), eight(-109), eight(98)],
            other_weights: [Eight::ZERO; 5],
            value: Eight::ZERO,
            steps: [Eight::ZERO; STEP + 4],
            out: Eight::ZERO,
        }
    }

    /// The output number `t` of a block. The other channel is `ahead` by one, or not.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn next(&mut self, t: usize, v: __m256i, other: &Last, ahead: bool) -> __m256i {
        let to = _mm256_max_epi32(_mm256_min_epi32(v, _mm256_set1_epi32(1)), _mm256_set1_epi32(-1));
        let own: &[Eight; 4] = self.steps[t..t + 4].try_into().unwrap();
        let o = t + ahead as usize;
        let theirs: &[Eight; 4] = other.steps[o..o + 4].try_into().unwrap();
        let a = dot(&mut self.own_weights, [&self.value, &own[3], &own[2], &own[1]], to);
        let b = dot(&mut self.other_weights, [&other.value, &theirs[3], &theirs[2], &theirs[1], &theirs[0]], to);
        self.end(t, v, _mm256_add_epi32(a, _mm256_srai_epi32::<1>(b)))
    }

    /// The same for one channel alone.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn next_alone(&mut self, t: usize, v: __m256i) -> __m256i {
        let to = _mm256_max_epi32(_mm256_min_epi32(v, _mm256_set1_epi32(1)), _mm256_set1_epi32(-1));
        let own: &[Eight; 4] = self.steps[t..t + 4].try_into().unwrap();
        let a = dot(&mut self.own_weights, [&self.value, &own[3], &own[2], &own[1]], to);
        self.end(t, v, a)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn end(&mut self, t: usize, v: __m256i, sum: __m256i) -> __m256i {
        let value = _mm256_add_epi32(v, _mm256_srai_epi32::<10>(sum));
        self.steps[t + 4].set(_mm256_sub_epi32(value, self.value.get()));
        self.value.set(value);
        let before = self.out.get();
        let out = _mm256_add_epi32(value, _mm256_srai_epi32::<5>(_mm256_sub_epi32(_mm256_slli_epi32::<5>(before), before)));
        self.out.set(out);
        out
    }

    /// Goes on to the next block after `n` outputs.
    pub fn turn(&mut self, n: usize) {
        self.steps.copy_within(n..n + 4, 0);
    }
}

/// Two neighbours of 16 bits in each lane: the lower halves of both.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn halves(a: __m256i, b: __m256i) -> __m256i {
    _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b))
}

/// A channel's state where all of it fits into 16 bits, in pairs. Then a multiplication does two terms.
#[derive(Clone, Copy)]
struct Narrow {
    /// For its last value and difference, the two before that, and the same of the other channel and one more.
    weights: [Eight; 5],
    /// The last value and difference, the two before that, and the one before those.
    past: [__m256i; 3],
    value: __m256i,
    out: __m256i,
}

impl Narrow {
    /// `wide` gets bits above the lowest 16 from numbers that don't fit, here and below.
    #[target_feature(enable = "avx2,fma")]
    fn new(from: &Last, wide: &mut __m256i) -> Self {
        let mut n = Narrow { weights: [Eight::ZERO; 5], past: [_mm256_setzero_si256(); 3], value: from.value.get(), out: from.out.get() };
        let (own, other) = (&from.own_weights, &from.other_weights);
        for (to, (a, b)) in n.weights.iter_mut().zip([(own[0], own[1]), (own[2], own[3]), (other[0], other[1]), (other[2], other[3]), (other[4], Eight::ZERO)]) {
            to.set(halves(a.get(), b.get()));
            // They move by one a sample.
            for w in [a.get(), b.get()] {
                *wide = _mm256_or_si256(*wide, _mm256_add_epi32(_mm256_abs_epi32(w), _mm256_set1_epi32(0x8000 + STEP as i32)));
            }
        }
        let steps = &from.steps;
        n.past = [halves(n.value, steps[3].get()), halves(steps[2].get(), steps[1].get()), halves(steps[0].get(), _mm256_setzero_si256())];
        for v in [&from.value, &steps[0], &steps[1], &steps[2], &steps[3]] {
            *wide = _mm256_or_si256(*wide, _mm256_add_epi32(v.get(), _mm256_set1_epi32(0x8000)));
        }
        n
    }

    /// `Last::next`, with what is in the other channel's `past`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn next(&mut self, v: __m256i, theirs: &[__m256i; 3], wide: &mut __m256i) -> __m256i {
        let to = _mm256_sign_epi16(_mm256_set1_epi16(1), _mm256_sign_epi32(_mm256_set1_epi32(pair(1, 1)), v));
        let mut sums = [_mm256_setzero_si256(); 2];
        for (i, x) in [&self.past[0], &self.past[1], &theirs[0], &theirs[1], &theirs[2]].into_iter().enumerate() {
            let w = self.weights[i].get();
            sums[(i > 1) as usize] = _mm256_add_epi32(sums[(i > 1) as usize], _mm256_madd_epi16(w, *x));
            self.weights[i].set(_mm256_add_epi16(w, _mm256_sign_epi16(to, *x)));
        }
        let value = _mm256_add_epi32(v, _mm256_srai_epi32::<10>(_mm256_add_epi32(sums[0], _mm256_srai_epi32::<1>(sums[1]))));
        let step = _mm256_sub_epi32(value, self.value);
        self.value = value;
        let [a, b, _] = self.past;
        self.past = [halves(value, step), halves(_mm256_srli_epi32::<16>(a), b), _mm256_srli_epi32::<16>(b)];
        let room = _mm256_set1_epi32(0x8000);
        *wide = _mm256_or_si256(*wide, _mm256_or_si256(_mm256_add_epi32(value, room), _mm256_add_epi32(step, room)));
        self.out = _mm256_add_epi32(value, _mm256_srai_epi32::<5>(_mm256_sub_epi32(_mm256_slli_epi32::<5>(self.out), self.out)));
        self.out
    }

    /// Back into 32 bits.
    #[target_feature(enable = "avx2,fma")]
    fn put(&self, to: &mut Last) {
        let low = |v: __m256i| _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(v));
        let high = |v: __m256i| _mm256_srai_epi32::<16>(v);
        for i in 0..2 {
            to.own_weights[2 * i].set(low(self.weights[i].get()));
            to.own_weights[2 * i + 1].set(high(self.weights[i].get()));
            to.other_weights[2 * i].set(low(self.weights[2 + i].get()));
            to.other_weights[2 * i + 1].set(high(self.weights[2 + i].get()));
        }
        to.other_weights[4].set(low(self.weights[4].get()));
        to.steps[3].set(high(self.past[0]));
        to.steps[2].set(low(self.past[1]));
        to.steps[1].set(high(self.past[1]));
        to.steps[0].set(low(self.past[2]));
        to.value.set(self.value);
        to.out.set(self.out);
    }
}

/// `samples` for two channels where everything fits into 16 bits. If something doesn't, whether that shows, and
/// nothing is changed.
#[target_feature(enable = "avx2,fma")]
fn narrow(last: &mut [Last; 2], values: &[[Eight; STEP]; 2], n: usize, out: &mut [[Eight; STEP]; 2]) -> bool {
    let mut wide = _mm256_setzero_si256();
    let (mut a, mut b) = (Narrow::new(&last[0], &mut wide), Narrow::new(&last[1], &mut wide));
    let ([y, x], [left, right]) = (values, out);
    for t in 0..n {
        let difference = a.next(y[t].get(), &b.past, &mut wide);
        let middle = b.next(x[t].get(), &a.past, &mut wide);
        let (l, r) = sides(difference, middle);
        left[t].set(l);
        right[t].set(r);
    }
    if _mm256_testz_si256(wide, _mm256_set1_epi32(!0xffff)) == 0 {
        return false;
    }
    a.put(&mut last[0]);
    b.put(&mut last[1]);
    true
}

/// The left and right channel.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn sides(difference: __m256i, middle: __m256i) -> (__m256i, __m256i) {
    let half = _mm256_srai_epi32::<1>(_mm256_add_epi32(difference, _mm256_srli_epi32::<31>(difference)));
    let left = _mm256_sub_epi32(middle, half);
    (left, _mm256_add_epi32(left, difference))
}

/// After a block that `narrow` couldn't do so many are left to the other way.
const WAIT: u32 = 16;

/// Makes samples of `n` values of all channels, in `out`. Two of them are the difference and what is in the
/// middle, any others know nothing of each other. `wait` is how many blocks not to try `narrow` with.
#[target_feature(enable = "avx2,fma")]
pub fn samples(last: &mut [Last], values: &[[Eight; STEP]], n: usize, out: &mut [[Eight; STEP]], wait: &mut u32) {
    if let ([_, _], [_, _], [_, _]) = (&*last, values, &*out) {
        let last: &mut [Last; 2] = last.try_into().unwrap();
        let (values, out): (&[[Eight; STEP]; 2], &mut [[Eight; STEP]; 2]) = (values.try_into().unwrap(), out.try_into().unwrap());
        if *wait == 0 {
            if narrow(last, values, n, out) {
                return;
            }
            *wait = WAIT;
        }
        *wait -= 1;
        let ([a, b], [y, x], [left, right]) = (last, values, out);
        for t in 0..n {
            let difference = a.next(t, y[t].get(), b, false);
            let middle = b.next(t, x[t].get(), a, true);
            let (l, r) = sides(difference, middle);
            left[t].set(l);
            right[t].set(r);
        }
        a.turn(n);
        b.turn(n);
    } else {
        for ((last, v), out) in last.iter_mut().zip(values).zip(out) {
            for t in 0..n {
                out[t].set(last.next_alone(t, v[t].get()));
            }
            last.turn(n);
        }
    }
}
