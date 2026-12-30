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

//! The adaptive filters of one frame on x86-64 with AVX2.
//!
//! A sample's sum has the products of all weights, which are moved by a step each before the next one's.
//! In long filters all but the newest sixteen weights only move after eight samples. What the seven of them after the
//! first miss by that is the sum of the products of the steps and the outputs some places later, for all
//! distances from one to seven. These sums slide on with a few products for each sample (`Ahead::late`).
//!
//! What eight samples move a weight by are two sums of four steps with some sign each. They are kept for
//! all sixteen ways of the signs (`fours`), so that the weights are moved in one go.
//!
//! None of that needs the last eight outputs, so the sums for the next eight samples are made in parts
//! between these, whose own work is one long chain.

use super::filter::{flat, shift_of, Filter};
use super::BLOCK;
use std::arch::x86_64::*;

/// What a filter has besides, if it has more than 64 weights.
pub struct Ahead {
    /// Where the next sample's outputs and steps begin.
    at: usize,
    /// Sixteen rows of sums of a step and the three after it, plus 128. A bit of the row's number is set
    /// for each that counts negative, the lowest for the first.
    fours: Vec<u8>,
    /// The next eight samples' sums, in parts, as if the weights stayed the same meanwhile.
    sums: Sums,
    /// The sums of the products of each step but for the newest sixteen and the output so many places later.
    late: Late,
    /// Where `fours` don't do as some of the signs are none.
    mixed: Vec<u8>,
}

#[repr(C, align(32))]
struct Sums([[i32; 8]; 8]);
#[repr(C, align(32))]
struct Late([i32; 8]);

/// Outputs of this size, which no encoder's are near, are for the portable code.
const ABSURD: u32 = 1 << 28;

/// Weights up to this size stay within 16 bits for a block.
const NEAR: i16 = i16::MAX - 4 * (BLOCK as i16 + 1);

/// The length of a row of `fours`.
const fn row(taps: usize) -> usize {
    taps + BLOCK + 32
}

impl Ahead {
    pub fn new(taps: usize) -> Self {
        Ahead { at: 0, fours: vec![128; if taps > 64 { 16 * row(taps) } else { 0 }], sums: Sums([[0; 8]; 8]), late: Late([0; 8]), mixed: vec![0; 2 * taps] }
    }

    pub fn reset(&mut self) {
        self.at = 0;
        self.fours.fill(128);
        (self.sums, self.late) = (Sums([[0; 8]; 8]), Late([0; 8]));
    }

    /// Adds to `known` the sums for `n` values, whose first is number `t`, of all but the newest sixteen weights. Then
    /// `rows` are to go through all these weights, which moves them on and makes the sums for the next eight.
    /// `from` is where the slices begin in the filter's own.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
    fn begin<const N: usize>(&mut self, from: usize, past: &[i16], steps: &[i16], t: usize, n: usize, rows: &mut Rows, known: &mut Known) {
        let m = N - 16;
        // SAFETY: there are eight.
        let v = unsafe { _mm256_load_si256(known.signs.as_ptr().cast()) };
        let below = _mm256_movemask_ps(_mm256_castsi256_ps(v)) as usize;
        let none = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, _mm256_setzero_si256()))) as usize;

        // The last eight that are needed.
        let new = t + N - 20;
        let (a, b, c, d) = (half(&steps[new..]), half(&steps[new + 1..]), half(&steps[new + 2..]), half(&steps[new + 3..]));
        let (ab, a_b) = (_mm_add_epi16(a, b), _mm_sub_epi16(a, b));
        let (cd, c_d) = (_mm_add_epi16(c, d), _mm_sub_epi16(c, d));
        let mut put = [_mm_setzero_si128(); 8];
        for (i, p) in put.iter_mut().enumerate() {
            let (one, two) = (if i & 2 == 0 { ab } else { a_b }, if i & 4 == 0 { cd } else { c_d });
            // Bits 0 to 2 of the number, the lowest of which only says that all are turned round.
            *p = if i & 1 == 0 { _mm_add_epi16(one, two) } else { _mm_sub_epi16(one, two) };
        }
        let size = row(N);
        let fours = &mut self.fours[..16 * size];
        for (i, p) in put.into_iter().enumerate() {
            let number = (i >> 1 & 1) << 1 | ((i >> 2 & 1) ^ (i & 1)) << 3 | (i & 1) << 2;
            let both = _mm_packs_epi16(p, _mm_sub_epi16(_mm_setzero_si128(), p));
            let both = _mm_xor_si128(both, _mm_set1_epi8(-128));
            let to = |fours: &mut [u8], number: usize| fours[number * size + from + new..][..8].as_mut_ptr();
            // SAFETY: eight bytes each.
            unsafe {
                _mm_storel_epi64(to(fours, number).cast(), both);
                _mm_storeh_pd(to(fours, number ^ 15).cast(), _mm_castsi128_pd(both));
            }
        }

        // The parts of the sums, and what the steps since they were made add to them: a sample's sign times
        // what its step has to do with those after it, which move down by one place for each.
        let s = |i: usize| -> __m256i {
            // SAFETY: it has the size and alignment.
            unsafe { _mm256_load_si256(self.sums.0[i].as_ptr().cast()) }
        };
        let low = _mm256_hadd_epi32(_mm256_hadd_epi32(s(0), s(1)), _mm256_hadd_epi32(s(2), s(3)));
        let high = _mm256_hadd_epi32(_mm256_hadd_epi32(s(4), s(5)), _mm256_hadd_epi32(s(6), s(7)));
        let mut sums = _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(low, high), _mm256_permute2x128_si256::<0x31>(low, high));
        self.sums = Sums([[0; 8]; 8]);
        // SAFETY: as above.
        let mut late = unsafe { _mm256_load_si256(self.late.0.as_ptr().cast()) };
        let on = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
        for (k, (sum, sign)) in known.sums.iter_mut().zip(&known.signs).enumerate().take(n) {
            *sum = _mm_cvtsi128_si32(_mm256_castsi256_si128(sums));
            sums = _mm256_add_epi32(_mm256_permutevar8x32_epi32(sums, on), _mm256_sign_epi32(late, _mm256_set1_epi32(*sign)));
            // One step more, and the oldest less.
            let part = |i: usize| _mm256_madd_epi16(_mm256_cvtepu16_epi32(half(&past[i + 1..])), _mm256_set1_epi16(steps[i]));
            late = _mm256_add_epi32(late, _mm256_sub_epi32(part(t + k + m), part(t + k)));
        }
        // SAFETY: as above.
        unsafe { _mm256_store_si256(self.late.0.as_mut_ptr().cast(), late) };

        for (i, (below, none)) in [(below & 15, none & 15), (below >> 4, none >> 4)].into_iter().enumerate() {
            let at = from + t + 4 * i;
            let one = &fours[below * size + at..][..N];
            let to = if none == 0 {
                one.as_ptr()
            } else {
                // The mean of what they are if those without a sign had one or the other.
                let two = &fours[(below | none) * size + at..][..N];
                let mixed = &mut self.mixed[i * N..][..N];
                for ((to, a), b) in mixed.as_chunks_mut::<32>().0.iter_mut().zip(one.as_chunks::<32>().0).zip(two.as_chunks::<32>().0) {
                    // SAFETY: there are 32 bytes each.
                    unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), _mm256_avg_epu8(_mm256_loadu_si256(a.as_ptr().cast()), _mm256_loadu_si256(b.as_ptr().cast()))) };
                }
                mixed.as_ptr()
            };
            if i == 0 { rows.first = to } else { rows.second = to }
        }
        rows.past = past[t + n..][..N].as_ptr();
    }

    /// Everything anew from the filter's state after `t` more samples.
    #[cold]
    fn again<const N: usize>(&mut self, from: usize, weights: &[i16], past: &[i16], steps: &[i16], t: usize) {
        let (past, steps) = (&past[t..t + N], &steps[t..t + N]);
        for (number, to) in self.fours.chunks_exact_mut(row(N)).enumerate() {
            for (to, four) in to[from + t..].iter_mut().zip(steps.windows(4)) {
                let sum = four.iter().enumerate().fold(0, |sum, (i, s)| if number >> i & 1 == 0 { sum + s } else { sum - s });
                *to = (sum + 128) as u8;
            }
        }
        let sum = |a: &[i16], b: &[i16]| a.iter().zip(b).fold(0i32, |s, (a, b)| s.wrapping_add(*a as i32 * *b as i32));
        self.sums = Sums(std::array::from_fn(|k| [sum(weights, &past[k..]), 0, 0, 0, 0, 0, 0, 0]));
        self.late = Late(std::array::from_fn(|k| sum(&steps[..N - 16], &past[k + 1..])));
    }
}

/// Where the next rows of sixteen weights are, the outputs that belong to them, and what they move by: the
/// sums of the first four steps and of the others.
#[derive(Clone, Copy)]
struct Rows {
    weights: *mut i16,
    past: *const i16,
    first: *const u8,
    second: *const u8,
}

impl Rows {
    /// Moves `R` rows of weights on, and adds their products to the sums.
    ///
    /// # Safety
    /// There must be so many rows, with eight more outputs behind the last.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn some<const R: usize>(&mut self, sums: &mut Sums) {
        let s = sums.0.as_mut_ptr().cast::<__m256i>();
        let mut sum = [_mm256_setzero_si256(); 8];
        for (k, sum) in sum.iter_mut().enumerate() {
            *sum = _mm256_load_si256(s.add(k));
        }
        let [a, b, c, d, e, f, g, h] = &mut sum;
        macro_rules! one {
            ($sum:tt, $at:tt) => {
                concat!("vpmaddwd {x}, {y}, [{past} + 32 * barfoo_r + ", $at, "]\n", "vpaddd ", $sum, ", ", $sum, ", {x}\n")
            };
        }
        std::arch::asm!(
            ".set barfoo_r, 0",
            ".rept {rows}",
            "vmovdqu {x:x}, [{first} + 16 * barfoo_r]",
            "vpaddb {x:x}, {x:x}, [{second} + 16 * barfoo_r]",
            "vpmovsxbw {y}, {x:x}",
            "vpaddw {y}, {y}, [{weights} + 32 * barfoo_r]",
            "vmovdqu [{weights} + 32 * barfoo_r], {y}",
            one!("{a}", "0"),
            one!("{b}", "2"),
            one!("{c}", "4"),
            one!("{d}", "6"),
            one!("{e}", "8"),
            one!("{f}", "10"),
            one!("{g}", "12"),
            one!("{h}", "14"),
            ".set barfoo_r, barfoo_r + 1",
            ".endr",
            rows = const R,
            first = in(reg) self.first,
            second = in(reg) self.second,
            weights = in(reg) self.weights,
            past = in(reg) self.past,
            a = inout(ymm_reg) *a, b = inout(ymm_reg) *b, c = inout(ymm_reg) *c, d = inout(ymm_reg) *d,
            e = inout(ymm_reg) *e, f = inout(ymm_reg) *f, g = inout(ymm_reg) *g, h = inout(ymm_reg) *h,
            x = out(ymm_reg) _, y = out(ymm_reg) _,
            options(nostack, preserves_flags),
        );
        for (k, sum) in sum.iter().enumerate() {
            _mm256_store_si256(s.add(k), *sum);
        }
        (self.weights, self.past) = (self.weights.add(16 * R), self.past.add(16 * R));
        (self.first, self.second) = (self.first.add(16 * R), self.second.add(16 * R));
    }
}

/// The sum of the products of the weights for one value, and the weights moved on.
#[target_feature(enable = "avx2")]
fn one(weights: &mut [i16], past: &[i16], steps: &[i16], value: i32) -> i32 {
    let sign = value.signum() as i16;
    weights.iter_mut().zip(past).zip(steps).fold(0i32, |sum, ((w, p), s)| {
        let old = *w;
        *w = old.wrapping_add(s * sign);
        sum.wrapping_add(old as i32 * *p as i32)
    })
}

/// How much each of the newest sixteen steps counts, the newest first, for a value below, at and above zero.
/// The steps are kept as what they come to in the end, 1, 2 or 4.
#[repr(C, align(32))]
struct Weighing([[i16; 16]; 3]);

const fn weighing(old: bool) -> Weighing {
    let mut t = [[0; 16]; 3];
    let mut age = 0;
    while age < 16 {
        let by = match (old, age) {
            (true, 0..4) => 4,
            (false, 0) => 8,
            (false, 1) => 4,
            (_, 0..8) => 2,
            _ => 1,
        };
        t[0][age] = -by;
        t[2][age] = by;
        age += 1;
    }
    Weighing(t)
}
static OLD_WEIGHING: Weighing = weighing(true);
static NEW_WEIGHING: Weighing = weighing(false);

/// What is known of eight values before their samples are made: the sums of all but the newest sixteen
/// weights, and in which row of `Weighing` they are, in bytes from its middle.
#[repr(C, align(32))]
struct Known {
    sums: [i32; 8],
    signs: [i32; 8],
}

impl Known {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(values: &[i32]) -> Self {
        let mut signs = [0; 8];
        // Nothing may wait here for what was only just stored piece by piece, or for all that is before it.
        let eight: &[i32; 8] = match values.try_into() {
            Ok(v) => v,
            Err(_) => {
                signs[..values.len()].copy_from_slice(values);
                &signs
            }
        };
        // SAFETY: there are eight numbers in each.
        unsafe {
            let v = _mm256_sign_epi32(_mm256_set1_epi32(32), _mm256_loadu_si256(eight.as_ptr().cast()));
            _mm256_storeu_si256(signs.as_mut_ptr().cast(), v);
        }
        Known { sums: [0; 8], signs }
    }
}

/// `Filter::run`. The steps in `f` are kept in another way than there, but nobody else looks at them.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
pub fn filter(f: &mut Filter, old: bool, data: &mut [i32]) {
    match (f.taps, old) {
        (16, false) => short::<16, false>(f, data),
        (32, false) => short::<32, false>(f, data),
        (64, false) => short::<64, false>(f, data),
        (256, false) => run::<256, false>(f, data),
        (1280, false) => run::<1280, false>(f, data),
        (16, true) => short::<16, true>(f, data),
        (32, true) => short::<32, true>(f, data),
        (64, true) => short::<64, true>(f, data),
        (256, true) => run::<256, true>(f, data),
        (1280, true) => run::<1280, true>(f, data),
        _ => unreachable!(),
    }
    f.absurd |= data.iter().fold(false, |b, v| b | (v.wrapping_add(ABSURD as i32) as u32 > 2 * ABSURD));
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(v: &[i16]) -> __m256i {
    let v: &[i16; 16] = v[..16].try_into().unwrap();
    // SAFETY: there are sixteen numbers.
    unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn half(v: &[i16]) -> __m128i {
    let v: &[i16; 8] = v[..8].try_into().unwrap();
    // SAFETY: there are eight numbers.
    unsafe { _mm_loadu_si128(v.as_ptr().cast()) }
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
fn run<const N: usize, const OLD: bool>(f: &mut Filter, data: &mut [i32]) {
    assert!(data.len() <= BLOCK && f.taps == N);
    let ahead = &mut f.ahead;
    if ahead.at + data.len() > BLOCK {
        let from = ahead.at;
        flat(&mut f.past).copy_within(from..from + N, 0);
        flat(&mut f.steps).copy_within(from..from + N, 0);
        ahead.fours.chunks_exact_mut(row(N)).for_each(|r| r.copy_within(from..from + N, 0));
        ahead.at = 0;
    }
    let from = ahead.at;
    ahead.at += data.len();
    // One more than is needed: numbers of 16 bits are written as such of 32.
    let past = &mut flat(&mut f.past)[from..from + N + data.len() + 1];
    let steps = &mut flat(&mut f.steps)[from..from + N + data.len() + 1];
    let (weights, newest) = flat(&mut f.weights).split_at_mut(N - 16);
    let mut n = Newest::new(newest, &past[N - 16..N], &steps[N - 16..N], f.mean);
    // Those that may run over their 16 bits have to be moved one by one.
    let near = !weights.iter().fold(false, |b, w| b | (w.wrapping_add(NEAR) as u16 > 2 * NEAR as u16));
    let none = Rows { weights: weights.as_mut_ptr(), past: std::ptr::null(), first: std::ptr::null(), second: std::ptr::null() };
    if near {
        for (i, eight) in data.chunks_mut(8).enumerate() {
            let (mut known, mut rows) = (Known::new(eight), none);
            ahead.begin::<N>(from, past, steps, 8 * i, eight.len(), &mut rows, &mut known);
            // SAFETY: there is room for all samples behind the first `N`, and `begin` made `rows` for all weights.
            unsafe { n.some::<N, OLD, true>(eight, past.as_mut_ptr().add(N + 8 * i), steps.as_mut_ptr().add(N + 8 * i), &known, &mut rows, &mut ahead.sums) };
        }
    } else {
        for (i, v) in data.chunks_mut(1).enumerate() {
            let mut known = Known::new(v);
            known.sums[0] = one(weights, &past[i..], &steps[i..], v[0]);
            // SAFETY: as above, but none of `rows` are looked at.
            unsafe { n.some::<N, OLD, false>(v, past.as_mut_ptr().add(N + i), steps.as_mut_ptr().add(N + i), &known, &mut none.clone(), &mut ahead.sums) };
        }
        ahead.again::<N>(from, weights, past, steps, data.len());
    }
    n.put(newest, &mut f.mean);
}

/// The value number `$k`, from `v` + its sum to its output and step. `$older` is for more rows of weights, whose
/// products go to `t1` too, and `$more` what that has besides.
///
/// Sizes are compared in 32 bits: from `ABSURD` on this isn't what the portable code does.
macro_rules! value {
    ($n:expr, $k:expr, $values:expr, $past:expr, $steps:expr, $known:expr, $sizes:expr, $older:expr, { $($more:tt)* }) => {
        std::arch::asm!(
            "movsxd {row}, dword ptr [{known} + 4 * {k} + 32]",
            "vpmaddwd {t0:x}, {w:x}, {last:x}",
            "vpmaddwd {t1}, {w}, {x}",
            "vpmullw {t2}, {s}, [{weighing} + {row} + 32]",
            $older,
            "vextracti128 {t3:x}, {t1}, 1",
            "vpaddw {w}, {w}, {t2}",
            "vpaddd {t1:x}, {t1:x}, {t3:x}",
            "vpshufd {t3:x}, {t1:x}, 0xee",
            "vpaddd {t1:x}, {t1:x}, {t3:x}",
            "vpshufd {t3:x}, {t1:x}, 0x55",
            "vpaddd {t1:x}, {t1:x}, {t3:x}",
            "vmovd {t3:x}, dword ptr [{known} + 4 * {k}]",
            "vpaddd {t1:x}, {t1:x}, {t3:x}",
            "vpaddd {t0:x}, {t0:x}, {t1:x}",
            "vpsrad {t0:x}, {t0:x}, {shift} - 1",
            "vpaddd {t0:x}, {t0:x}, {sizes:x}",
            "vpsrad {t0:x}, {t0:x}, 1",
            "vmovd {t3:x}, dword ptr [{v} + 4 * {k}]",
            "vpaddd {t0:x}, {t0:x}, {t3:x}",
            "vmovd dword ptr [{v} + 4 * {k}], {t0:x}",
            "vpblendd {t0:x}, {t3:x}, {t0:x}, 1",
            // The last one moves in behind the empty place.
            "vpslldq {t3:x}, {last:x}, 2",
            "vinserti128 {t1}, {t1}, {x:x}, 1",
            "vpalignr {x}, {x}, {t1}, 14",
            "vpblendd {x}, {x}, {t3}, 1",
            "vpackssdw {last:x}, {t0:x}, {t0:x}",
            "vmovd dword ptr [{past} + 2 * {k}], {last:x}",
            ".if {old}",
            "vpsignd {t2:x}, {sizes:x}, {t0:x}",
            ".else",
            // One, two for more than 4/3 of the mean, or four for more than three times it.
            "vpabsd {t1:x}, {t0:x}",
            "vpsubd {t1:x}, {t1:x}, {mean:x}",
            "vpaddd {t2:x}, {mean:x}, {mean:x}",
            "vpcmpgtd {t2:x}, {t1:x}, {t2:x}",
            "vpaddd {t3:x}, {t1:x}, {t1:x}",
            "vpaddd {t3:x}, {t3:x}, {t1:x}",
            "vpcmpgtd {t3:x}, {t3:x}, {mean:x}",
            "vpaddd {t2:x}, {t2:x}, {t3:x}",
            "vpermilps {t2:x}, {sizes:x}, {t2:x}",
            "vpsignd {t2:x}, {t2:x}, {t0:x}",
            "vpsrad {t3:x}, {t1:x}, 31",
            "vpsrld {t3:x}, {t3:x}, 28",
            "vpaddd {t1:x}, {t1:x}, {t3:x}",
            "vpsrad {t1:x}, {t1:x}, 4",
            "vpaddd {mean:x}, {mean:x}, {t1:x}",
            ".endif",
            "vmovd dword ptr [{steps} + 2 * {k}], {t2:x}",
            "vpslldq {t2:x}, {t2:x}, 14",
            "vinserti128 {t2}, {t2}, {s:x}, 1",
            "vpalignr {s}, {s}, {t2}, 14",
            k = in(reg) $k,
            row = out(reg) _,
            known = in(reg) $known,
            weighing = in(reg) if OLD { &OLD_WEIGHING } else { &NEW_WEIGHING },
            v = in(reg) $values.as_mut_ptr(),
            past = in(reg) $past,
            steps = in(reg) $steps,
            w = inout(ymm_reg) $n.w,
            x = inout(ymm_reg) $n.x,
            s = inout(ymm_reg) $n.s,
            last = inout(xmm_reg) $n.last,
            mean = inout(xmm_reg) $n.mean,
            sizes = in(xmm_reg) $sizes,
            t0 = out(ymm_reg) _, t1 = out(ymm_reg) _, t2 = out(ymm_reg) _, t3 = out(ymm_reg) _,
            shift = const shift_of(N),
            old = const OLD as i32,
            $($more)*
            options(nostack),
        )
    };
}

/// What a step is by how many of the two sizes are exceeded, counted down.
#[repr(C, align(16))]
struct Steps([i32; 4]);
static STEPS: Steps = Steps([1, 0, 4, 2]);

/// The newest sixteen weights, outputs and steps, the newest first.
struct Newest {
    w: __m256i,
    /// Without the newest output, whose place is empty: it comes too late for all these.
    x: __m256i,
    s: __m256i,
    /// That one, in the lowest place of 32 bits.
    last: __m128i,
    mean: __m128i,
}

impl Newest {
    #[target_feature(enable = "avx2")]
    fn new(weights: &[i16], past: &[i16], steps: &[i16], mean: u32) -> Self {
        let turned = |v: &[i16]| -> [i16; 16] { std::array::from_fn(|i| v[15 - i]) };
        let mut x = turned(past);
        let last = std::mem::take(&mut x[0]);
        Newest { w: load(&turned(weights)), x: load(&x), s: load(&turned(steps)), last: _mm_cvtsi32_si128(last as u16 as i32), mean: _mm_cvtsi32_si128(mean as i32) }
    }

    /// The weights where they came from, and the mean.
    #[target_feature(enable = "avx2")]
    fn put(&self, weights: &mut [i16], mean: &mut u32) {
        let mut w = [0i16; 16];
        // SAFETY: there is room for sixteen.
        unsafe { _mm256_storeu_si256(w.as_mut_ptr().cast(), self.w) };
        weights.iter_mut().zip(w.iter().rev()).for_each(|(to, w)| *to = *w);
        *mean = _mm_cvtsi128_si32(self.mean) as u32;
    }

    /// Up to eight values, whose outputs and steps go to `past` and `steps`. With `ROWS` all `rows` of the `N` weights
    /// go in between.
    ///
    /// # Safety
    /// There must be room for one more than there are values, and `rows` must hold so many weights.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
    unsafe fn some<const N: usize, const OLD: bool, const ROWS: bool>(&mut self, values: &mut [i32], past: *mut i16, steps: *mut i16, known: &Known, rows: &mut Rows, parts: &mut Sums) {
        let sizes = _mm_load_si128(STEPS.0.as_ptr().cast());
        for k in 0..8 {
            if k < values.len() {
                value!(self, k, values, past, steps, known, sizes, "", {});
            }
            match (N, k) {
                _ if !ROWS => {}
                (1280, 0..7) => rows.some::<10>(parts),
                (1280, _) => rows.some::<9>(parts),
                (256, 0 | 2 | 4) => rows.some::<4>(parts),
                (256, 6) => rows.some::<3>(parts),
                _ => {}
            }
        }
    }
}

/// Filters of up to 64 weights, all of which stay in registers.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
fn short<const N: usize, const OLD: bool>(f: &mut Filter, data: &mut [i32]) {
    assert!(data.len() <= BLOCK && f.taps == N && N <= 64);
    let past = &mut flat(&mut f.past)[..N + data.len() + 1];
    let steps = &mut flat(&mut f.steps)[..N + data.len() + 1];
    let weights = flat(&mut f.weights);
    let mut n = Newest::new(&weights[N - 16..], &past[N - 16..N], &steps[N - 16..N], f.mean);
    let mut w: [__m256i; 3] = std::array::from_fn(|r| if 16 * r + 16 < N { load(&weights[16 * r..]) } else { load(&[0; 16]) });
    let [a, b, c] = &mut w;
    // SAFETY: it has the size and alignment.
    let sizes = unsafe { _mm_load_si128(STEPS.0.as_ptr().cast()) };
    /// A row of weights that isn't the newest.
    macro_rules! older {
        ($w:tt, $at:tt) => {
            concat!(
                "vpmaddwd {t3}, ", $w, ", [{past} + 2 * {k} - 2 * {taps} + ", $at, "]\n",
                "vpaddd {t1}, {t1}, {t3}\n",
                "vmovdqu {t3}, [{steps} + 2 * {k} - 2 * {taps} + ", $at, "]\n",
                "vpsignw {t3}, {t3}, {sign}\n",
                "vpaddw ", $w, ", ", $w, ", {t3}\n",
            )
        };
    }
    for (i, eight) in data.chunks_mut(8).enumerate() {
        let known = Known::new(eight);
        // SAFETY: there is room for all samples and one more behind the first `N`.
        let (past, steps) = unsafe { (past.as_mut_ptr().add(N + 8 * i), steps.as_mut_ptr().add(N + 8 * i)) };
        for k in 0..eight.len() {
            // SAFETY: as above.
            unsafe {
                match N {
                    16 => value!(n, k, eight, past, steps, &known, sizes, "", {}),
                    32 => value!(n, k, eight, past, steps, &known, sizes, concat!("vpbroadcastw {sign}, word ptr [{known} + 4 * {k} + 32]\n", older!("{a}", "0")), {
                        taps = const N, sign = out(ymm_reg) _, a = inout(ymm_reg) *a,
                    }),
                    _ => value!(n, k, eight, past, steps, &known, sizes, concat!("vpbroadcastw {sign}, word ptr [{known} + 4 * {k} + 32]\n", older!("{a}", "0"), older!("{b}", "32"), older!("{c}", "64")), {
                        taps = const N, sign = out(ymm_reg) _, a = inout(ymm_reg) *a, b = inout(ymm_reg) *b, c = inout(ymm_reg) *c,
                    }),
                }
            }
        }
    }
    n.put(&mut weights[N - 16..], &mut f.mean);
    for (r, w) in w.iter().enumerate().take(N / 16 - 1) {
        // SAFETY: there is room for sixteen.
        unsafe { _mm256_storeu_si256(weights[16 * r..][..16].as_mut_ptr().cast(), *w) };
    }
    past.copy_within(data.len()..data.len() + N, 0);
    steps.copy_within(data.len()..data.len() + N, 0);
}
