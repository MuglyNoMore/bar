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

//! The range coder of 3.99 for eight frames at once.

use super::*;
use crate::ape::range::{Coder, Scale, COUNTS_3980};

/// The range coders, as in range.rs. The data is one bit further on, so that whole bytes come next.
#[derive(Clone, Copy)]
pub struct Coders {
    low: __m256i,
    range: __m256i,
    at: __m256i,
    /// How many bytes were taken already that only the next value needs.
    ahead: __m256i,
}

/// By how many whole bytes a range is too small, as 0, -1 and so on: how bytes go round to make it
/// larger, which of the next ones come in below, and what it was divided by.
const ROUND: Eight = four([0x0302_0100, 0x0003_0201, 0x0100_0302, 0x0201_0003]);
const TAKE: Eight = four([0x8080_8080u32 as i32, 0x8000_0102u32 as i32, 0x8080_0001u32 as i32, 0x8080_8000u32 as i32]);
const SMALLER: Eight = four([0x3f80_0000, 0, 0x3780_0000, 0x3b80_0000]);
/// The first byte of each lane.
const PLACES: Eight = four([0, 0x0404_0404, 0x0808_0808, 0x0c0c_0c0c]);

/// The first symbols' frequencies above those of all before each, and their inverses, from the last
/// place back. The thirteenth stands for all rare ones, which are left to `Mend`.
const SYMBOLS: [Eight; 2] = {
    let mut t = [[0; 8]; 2];
    let mut i = 0;
    while i < 12 {
        let at = (16 - i) % 16;
        t[at / 8][at % 8] = pair(COUNTS_3980[i], COUNTS_3980[i + 1] - COUNTS_3980[i]);
        i += 1;
    }
    [Eight(t[0]), Eight(t[1])]
};
const INVERSES: [Eight; 2] = {
    let mut t = [[0; 8]; 2];
    let mut i = 0;
    while i < 12 {
        let at = (16 - i) % 16;
        t[at / 8][at % 8] = (1.0 / (COUNTS_3980[i + 1] - COUNTS_3980[i]) as f32).to_bits() as i32;
        i += 1;
    }
    [Eight(t[0]), Eight(t[1])]
};
/// What a symbol's place must be above, less 32768: two of twelve in each.
const ABOVE: [Eight; 6] = {
    let mut t = [Eight::ZERO; 6];
    let mut i = 0;
    while i < 6 {
        t[i] = eight(pair((COUNTS_3980[2 * i + 1] - 1) ^ 0x8000, (COUNTS_3980[2 * i + 2] - 1) ^ 0x8000));
        i += 1;
    }
    t
};

/// The largest `pivot` where a quotient's estimate is one too small at most.
const QUIET: i32 = 1 << 11;

/// 2^52, whose last place is one.
const WHOLE: f64 = (1u64 << 52) as f64;

/// Four numbers for each half of the lanes.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Four([f64; 4]);

/// The lanes' numbers from 0 to 2^32 as `f64`: those of the lower halves of both halves, and the rest.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn doubles(v: __m256i) -> [__m256d; 2] {
    let (high, whole) = (_mm256_set1_epi32(0x4330_0000), _mm256_set1_pd(WHOLE));
    [_mm256_sub_pd(_mm256_castsi256_pd(_mm256_unpacklo_epi32(v, high)), whole), _mm256_sub_pd(_mm256_castsi256_pd(_mm256_unpackhi_epi32(v, high)), whole)]
}

/// 1/`v` and hardly more.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn inverses(v: __m256i) -> [__m256d; 2] {
    let one = _mm256_set1_pd(1.0 + 4.0 * f64::EPSILON);
    let [a, b] = doubles(v);
    [_mm256_div_pd(one, a), _mm256_div_pd(one, b)]
}

/// `v` divided by what has these inverses, rounded down.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn quotients(v: __m256i, inverses: [__m256d; 2]) -> __m256i {
    // Rounding to a whole number of what is half less rounds down.
    let half_less = _mm256_set1_pd(WHOLE - 0.5);
    let [a, b] = doubles(v);
    let (a, b) = (_mm256_fmadd_pd(a, inverses[0], half_less), _mm256_fmadd_pd(b, inverses[1], half_less));
    _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(_mm256_castpd_ps(a), _mm256_castpd_ps(b)))
}

/// A channel's scale: `sum` as in range.rs, what to divide by, a little less than that, and its
/// inverses.
#[derive(Clone, Copy)]
pub struct Scales {
    sum: Eight,
    pivot: Eight,
    less: Eight,
    inverses: [Four; 2],
}

impl Scales {
    #[target_feature(enable = "avx2,fma")]
    pub fn new() -> Self {
        let mut s = Scales { sum: Eight::ZERO, pivot: Eight::ZERO, less: Eight::ZERO, inverses: [Four([0.0; 4]); 2] };
        s.renew(_mm256_set1_epi32(Scale::default().sum as i32));
        s
    }

    /// Whether everybody's pivot is far below what `next::<true>` is for.
    #[target_feature(enable = "avx2,fma")]
    pub fn quiet(&self) -> bool {
        self.pivot.0.iter().all(|p| (0..QUIET / 2).contains(p))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn renew(&mut self, sum: __m256i) {
        let pivot = _mm256_max_epu32(_mm256_srli_epi32::<5>(sum), _mm256_set1_epi32(1));
        self.sum.set(sum);
        self.pivot.set(pivot);
        self.less.set(_mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(pivot), _mm256_set1_ps(1.0 - 1.0 / 1048576.0))));
        for (to, v) in self.inverses.iter_mut().zip(inverses(pivot)) {
            // SAFETY: it has the size and alignment.
            unsafe { _mm256_store_pd(to.0.as_mut_ptr(), v) };
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn inverses(&self) -> [__m256d; 2] {
        // SAFETY: as above.
        unsafe { [_mm256_load_pd(self.inverses[0].0.as_ptr()), _mm256_load_pd(self.inverses[1].0.as_ptr())] }
    }

    /// Follows a value, and gives it its sign.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub fn follow(&mut self, x: __m256i) -> __m256i {
        let half = _mm256_srli_epi32::<1>(_mm256_add_epi32(x, _mm256_set1_epi32(1)));
        let sum = self.sum.get();
        let less = _mm256_srli_epi32::<5>(_mm256_add_epi32(sum, _mm256_set1_epi32(16)));
        self.renew(_mm256_add_epi32(sum, _mm256_sub_epi32(half, less)));
        _mm256_sign_epi32(half, _mm256_xor_si256(_mm256_slli_epi32::<31>(x), _mm256_set1_epi32(0x8000_0001u32 as i32)))
    }
}

/// What `Coders::begin` found.
pub struct Begun {
    used: __m256i,
    range: __m256i,
    part: __m256i,
    one_part: __m256,
    next: __m256i,
}

impl Coders {
    /// Each lane begins with a byte at `at` of `data`.
    #[target_feature(enable = "avx2,fma")]
    pub fn new(data: &[u8], at: [usize; 8]) -> Self {
        // One byte less than there could be, as a range of 2^31 doesn't fit.
        let low = Eight(at.map(|at| (u32::from_be_bytes([0, data[at], data[at + 1], data[at + 2]]) & 0x7f_ffff) as i32));
        Coders { low: low.get(), range: _mm256_set1_epi32(1 << 23), at: Eight(at.map(|at| at as i32 + 3)).get(), ahead: _mm256_setzero_si256() }
    }

    /// Lanes that went past their end go no further, and are marked in `over`.
    #[target_feature(enable = "avx2,fma")]
    pub fn hold(&mut self, ends: &Eight, over: &mut u8) {
        *over |= _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_sub_epi32(self.at, self.ahead), ends.get()))) as u8;
        self.at = _mm256_min_epu32(self.at, _mm256_add_epi32(ends.get(), self.ahead));
    }

    /// Begins the next value of each lane, with what takes long: `next` goes on with it.
    ///
    /// # Safety
    /// `data` must go on for 32 bytes after all places.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn begin(&self, data: *const u8) -> Begun {
        let used = missing(self.range);
        let range = _mm256_shuffle_epi8(self.range, rounds(used));
        let part = _mm256_srli_epi32::<16>(range);
        let one_part = _mm256_div_ps(_mm256_set1_ps(1.0), _mm256_cvtepi32_ps(part));
        // SAFETY: as the caller says.
        let next = unsafe { _mm256_i32gather_epi32::<1>(data.cast(), self.at) };
        Begun { used, range, part, one_part, next }
    }

    /// The next value of each lane, still without its sign: `Scales::follow` comes next. `Q` is quicker,
    /// where all of `scales` are below `QUIET`.
    ///
    /// # Safety
    /// As above.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn next<const Q: bool>(&mut self, data: *const u8, begun: Begun, scales: &Scales) -> __m256i {
        let Begun { used, range, part, one_part, next } = begun;
        let low = longer(self.low, used, next, _mm256_setzero_si256());

        // The symbol, by a quotient that may be a little off.
        let place = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(low), one_part));
        let place = _mm256_xor_si256(_mm256_shuffle_epi8(place, TWICE.get()), _mm256_set1_epi16(-32768));
        let above = |i: usize| _mm256_cmpgt_epi16(place, ABOVE[i].get());
        let a = _mm256_add_epi16(above(0), above(1));
        let b = _mm256_add_epi16(above(2), above(3));
        let c = _mm256_add_epi16(above(4), above(5));
        // Counted down from 0, in the lowest bits.
        let symbol = _mm256_add_epi16(_mm256_add_epi16(a, b), c);
        let symbol = _mm256_add_epi16(symbol, _mm256_srli_epi32::<16>(symbol));
        let high = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(symbol));
        let lookup = |t: &[Eight; 2]| {
            let (few, more) = (_mm256_permutevar8x32_epi32(t[0].get(), symbol), _mm256_permutevar8x32_epi32(t[1].get(), symbol));
            _mm256_blendv_ps(_mm256_castsi256_ps(few), _mm256_castsi256_ps(more), high)
        };
        let counts = _mm256_castps_si256(lookup(&SYMBOLS));
        // Both products in 16-bit halves.
        let parts = _mm256_blend_epi16::<0xaa>(part, range);
        let (lower, upper) = (_mm256_mullo_epi16(parts, counts), _mm256_mulhi_epu16(parts, counts));
        let left = _mm256_sub_epi32(low, _mm256_blend_epi16::<0xaa>(lower, _mm256_slli_epi32::<16>(upper)));
        let size = _mm256_blend_epi16::<0xaa>(_mm256_srli_epi32::<16>(lower), upper);
        // It is right if what is left is within the range.
        let good = _mm256_andnot_si256(left, _mm256_cmpgt_epi32(size, left));

        let more = missing(size);
        let size = _mm256_shuffle_epi8(size, rounds(more));
        let left = longer(left, more, next, used);
        let used = _mm256_add_epi32(used, more);
        let pivot = scales.pivot.get();
        let limit = if Q { QUIET } else { 0x8000 };
        // A range of 2^31 has the sign's bit.
        let fine = _mm256_andnot_si256(size, _mm256_and_si256(good, _mm256_cmpgt_epi32(_mm256_set1_epi32(limit), pivot)));
        if _mm256_movemask_ps(_mm256_castsi256_ps(fine)) != 255 {
            let mut m = Mend { low: Eight::ZERO, range: Eight::ZERO, at: Eight::ZERO, ahead: Eight::ZERO, x: Eight::ZERO, symbol: Eight::ZERO };
            m.low.set(left);
            m.range.set(size);
            m.at.set(_mm256_sub_epi32(self.at, used));
            m.symbol.set(_mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(), symbol), _mm256_set1_epi32(0xffff)));
            let bad = !_mm256_movemask_ps(_mm256_castsi256_ps(good)) & 255;
            // SAFETY: as the caller says.
            unsafe { m.mend(data, bad, low, range, _mm256_sub_epi32(_mm256_sub_epi32(self.at, used), _mm256_sub_epi32(_mm256_setzero_si256(), more)), scales) };
            *self = Coders { low: m.low.get(), range: m.range.get(), at: m.at.get(), ahead: m.ahead.get() };
            return m.x.get();
        }

        // The rest: one of `pivot` alike.
        let part = quotients(size, scales.inverses());
        let base;
        if Q {
            // The range's inverse is known without another division.
            let shorter = _mm256_permutevar_ps(_mm256_castsi256_ps(SMALLER.get()), more);
            let inverse = _mm256_mul_ps(_mm256_mul_ps(one_part, lookup(&INVERSES)), _mm256_mul_ps(shorter, _mm256_castsi256_ps(scales.less.get())));
            let n = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(left), inverse));
            (base, self.low) = counted(left, n, part);
        } else {
            (base, self.low) = count(left, part);
        }
        self.range = part;
        self.at = _mm256_sub_epi32(self.at, used);
        self.ahead = _mm256_setzero_si256();
        // Both have 15 bits at most.
        let symbol = _mm256_sub_epi16(_mm256_setzero_si256(), symbol);
        _mm256_add_epi32(_mm256_madd_epi16(symbol, pivot), base)
    }
}

/// How many whole bytes make ranges larger than 2^23, as 0, -1 or -2.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn missing(range: __m256i) -> __m256i {
    let small = _mm256_cmpgt_epi32(_mm256_set1_epi32((1 << 23) + 1), range);
    let smaller = _mm256_cmpgt_epi32(_mm256_set1_epi32((1 << 15) + 1), range);
    _mm256_add_epi32(small, smaller)
}

/// How to move `missing` bytes round, as those at the top are zero.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn rounds(missing: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_castps_si256(_mm256_permutevar_ps(_mm256_castsi256_ps(ROUND.get()), missing)), PLACES.get())
}

/// Puts as many bytes of `next` below `low`, after those `used` before.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn longer(low: __m256i, missing: __m256i, next: __m256i, used: __m256i) -> __m256i {
    let from = _mm256_sub_epi8(PLACES.get(), _mm256_shuffle_epi8(used, PLACES.get()));
    let take = _mm256_add_epi8(_mm256_castps_si256(_mm256_permutevar_ps(_mm256_castsi256_ps(TAKE.get()), missing)), from);
    _mm256_or_si256(_mm256_shuffle_epi8(low, rounds(missing)), _mm256_shuffle_epi8(next, take))
}

/// How many times `part` is in `low`, up to 2^16 or a little more, and what is left.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn count(low: __m256i, part: __m256i) -> (__m256i, __m256i) {
    // The divisor is a little too large, so that this is right or one too few.
    let above = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(part)), _mm256_set1_epi32(4)));
    counted(low, _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(low), above)), part)
}

/// The same with an estimate, which is right or one too few.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn counted(low: __m256i, n: __m256i, part: __m256i) -> (__m256i, __m256i) {
    let left = _mm256_sub_epi32(low, _mm256_mullo_epi32(n, part));
    let fits = _mm256_cmpgt_epi32(part, left);
    let n = _mm256_add_epi32(_mm256_sub_epi32(n, _mm256_set1_epi32(-1)), fits);
    (n, _mm256_sub_epi32(left, _mm256_andnot_si256(fits, part)))
}

/// A lane's coder by itself, and the data from its place on.
///
/// # Safety
/// `data` must go on for 32 bytes after `at`.
#[inline]
unsafe fn alone<'a>(data: *const u8, low: i32, range: i32, at: i32) -> (&'a [u8], Coder) {
    // SAFETY: as the caller says.
    let data = unsafe { std::slice::from_raw_parts(data.add(at as usize), 32) };
    let bits = u64::from_be_bytes(data[..8].try_into().unwrap());
    (data, Coder { low: low as u32, range: range as u32, bits, left: 56, at: 7, bad: false })
}

/// The state after the symbol, where some lane needs more than the usual.
struct Mend {
    low: Eight,
    range: Eight,
    at: Eight,
    /// As in `Coders`.
    ahead: Eight,
    symbol: Eight,
    x: Eight,
}

impl Mend {
    /// Reads the symbols of the lanes in `bad` again, and then everybody's rest.
    ///
    /// # Safety
    /// `data` must go on for 32 bytes after all places.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mend(&mut self, data: *const u8, bad: i32, low: __m256i, range: __m256i, at: __m256i, scales: &Scales) {
        if bad != 0 {
            let [mut lows, mut ranges, mut places] = [Eight::ZERO; 3];
            lows.set(low);
            ranges.set(range);
            places.set(at);
            for i in (0..8).filter(|i| bad >> i & 1 != 0) {
                // SAFETY: as the caller says.
                let (data, mut c) = unsafe { alone(data, lows.0[i], ranges.0[i], places.0[i]) };
                self.symbol.0[i] = c.over_3990(data) as i32;
                c.refill(data);
                c.normalize();
                (self.low.0[i], self.range.0[i]) = (c.low as i32, c.range as i32);
                self.at.0[i] = places.0[i] + (c.at as i32 * 8 - c.left as i32) / 8;
            }
        }
        let (low, range, pivot) = (self.low.get(), self.range.get(), scales.pivot.get());
        let large = _mm256_cmpgt_epi32(pivot, _mm256_set1_epi32(0x7fff));
        let base;
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_or_si256(range, large))) == 0 {
            let part = quotients(range, scales.inverses());
            let (n, low) = count(low, part);
            self.low.set(low);
            self.range.set(part);
            base = n;
        } else {
            // SAFETY: as the caller says.
            base = unsafe { self.large(data, pivot) };
        }
        self.x.set(_mm256_add_epi32(_mm256_mullo_epi32(self.symbol.get(), pivot), base));
    }

    /// The rest for larger pivots and ranges. From 2^16 on it comes in two steps: first the highest 16
    /// bits, and then the others.
    ///
    /// # Safety
    /// As above.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn large(&mut self, data: *const u8, pivot: __m256i) -> __m256i {
        let (low, range) = (self.low.get(), self.range.get());
        let float = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_srli_epi32::<8>(pivot)));
        let bits = _mm256_max_epi32(_mm256_sub_epi32(_mm256_srli_epi32::<23>(float), _mm256_set1_epi32(127 + 7)), _mm256_setzero_si256());
        let two = _mm256_cmpgt_epi32(bits, _mm256_setzero_si256());
        let first = _mm256_sub_epi32(_mm256_srlv_epi32(pivot, bits), two);
        let mut part = quotients(range, inverses(first));
        // The largest range by the smallest pivot, or a part that needs three bytes more: one by one.
        let strange = _mm256_or_si256(part, _mm256_cmpgt_epi32(_mm256_set1_epi32((1 << 7) + 1), part));
        if _mm256_movemask_ps(_mm256_castsi256_ps(strange)) != 0 {
            // SAFETY: as the caller says.
            return unsafe { self.one_by_one(data, pivot) };
        }
        let (high, mut low) = count(low, part);
        let at = self.at.get();
        // SAFETY: as the caller says.
        let next = unsafe { _mm256_i32gather_epi32::<1>(data.cast(), at) };
        let used = missing(part);
        part = _mm256_shuffle_epi8(part, rounds(used));
        low = longer(low, used, next, _mm256_setzero_si256());
        if _mm256_movemask_ps(_mm256_castsi256_ps(part)) != 0 {
            // SAFETY: as the caller says.
            return unsafe { self.one_by_one(data, pivot) };
        }
        self.at.set(_mm256_sub_epi32(at, used));
        self.ahead.set(_mm256_andnot_si256(two, _mm256_sub_epi32(_mm256_setzero_si256(), used)));
        let size = _mm256_srlv_epi32(part, bits);
        let (lower, less) = count(low, size);
        self.low.set(_mm256_blendv_epi8(low, less, two));
        self.range.set(_mm256_blendv_epi8(part, size, two));
        _mm256_add_epi32(_mm256_sllv_epi32(high, bits), _mm256_and_si256(lower, two))
    }

    /// The same without vectors, for whatever may come.
    ///
    /// # Safety
    /// As above.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn one_by_one(&mut self, data: *const u8, pivot: __m256i) -> __m256i {
        let [mut pivots, mut out] = [Eight::ZERO; 2];
        pivots.set(pivot);
        for i in 0..8 {
            // SAFETY: as the caller says.
            let (data, mut c) = unsafe { alone(data, self.low.0[i], self.range.0[i], self.at.0[i]) };
            out.0[i] = c.base_3990(data, pivots.0[i] as u32) as i32;
            c.refill(data);
            let before = (c.at * 8) as i32 - c.left as i32;
            c.normalize();
            // Bits, which may be fewer than none after the next step.
            let mut used = (c.at * 8) as i32 - c.left as i32;
            if c.range == 1 << 31 {
                // A byte back, as that doesn't fit.
                (c.low, c.range, used) = (c.low >> 8, c.range >> 8, used - 8);
            }
            (self.low.0[i], self.range.0[i]) = (c.low as i32, c.range as i32);
            self.at.0[i] += used / 8;
            self.ahead.0[i] = (used - before) / 8;
        }
        out.get()
    }
}
