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

//! The adaptive filters of eight frames at once, as in ape/filter.rs.
//!
//! In long ones all but the newest eight weights only move after eight samples, as in ape/taps.rs. What moves
//! them is then summed in 8 bits. Most of these weights need no output of the stretch that is under way. They do all
//! of it first, a few rows at a time, which then stay in the nearest cache.

use super::*;
use crate::ape::filter::shift_of;

/// Filters with more weights than this go another way.
const LONG: usize = 64;

/// Such filters keep a few outputs and steps more than count.
const LEAD: usize = 8;
const fn lead(taps: usize) -> usize {
    if taps > LONG { LEAD } else { 0 }
}

/// How many of the oldest steps such a filter keeps only in `fours`.
const fn dropped(taps: usize) -> usize {
    if taps > LONG { taps - 16 } else { 0 }
}

/// How many of the rows of weights need nothing that is new in a stretch: the last one's outputs and steps
/// are known by the time it begins.
const fn far(taps: usize) -> usize {
    (taps - STEP - LEAD) / 2
}

/// How many of these go through a stretch together: with their outputs and steps they take half of the nearest cache.
const TOGETHER: usize = 64;

/// How many outputs there is room for before `past` and `fours` begin anew.
const fn room(taps: usize) -> usize {
    if taps > LONG { 8 * STEP } else { STEP }
}

/// One channel's filter in eight frames. Two neighbours of 16 bits are one number of 32 for each
/// lane, so a row of `past` is an output and the one after it, and each second row makes a window.
pub struct Filter {
    pub taps: usize,
    weights: Vec<Eight>,
    past: Vec<Eight>,
    /// Where a long filter's next stretch begins in `past` and `fours`.
    at: usize,
    /// The steps as they are after eight more outputs. Newer ones count two, four or eight times.
    steps: Vec<Eight>,
    /// For long filters: a step and the three after it, 8 bits each, the second and third of them the other way
    /// round. Then only the newest sixteen and a stretch's are in `steps`.
    fours: Vec<Eight>,
    /// The sums of the products of each step but for the newest eight and the output one to seven places later.
    late: [Eight; 7],
    /// The last steps to go into these, and out of them, in one row for each place.
    edges: [Eight; 15],
    mean: Eight,
    /// The newest output and step.
    last: Eight,
    last_step: Eight,
}

impl Filter {
    pub fn new(taps: usize) -> Self {
        let rows = |n| vec![Eight::ZERO; n];
        Filter {
            taps,
            weights: rows(taps / 2),
            past: rows(lead(taps) + taps + room(taps)),
            at: 0,
            steps: rows(taps - dropped(taps) + STEP),
            fours: rows(if taps > LONG { LEAD + taps + room(taps) } else { 0 }),
            late: [Eight::ZERO; 7],
            edges: [Eight::ZERO; 15],
            mean: Eight::ZERO,
            last: Eight::ZERO,
            last_step: Eight::ZERO,
        }
    }

    pub fn reset(&mut self) {
        for rows in [&mut self.weights, &mut self.past, &mut self.steps, &mut self.fours] {
            rows.fill(Eight::ZERO);
        }
        self.at = 0;
        (self.late, self.edges) = ([Eight::ZERO; 7], [Eight::ZERO; 15]);
        [self.mean, self.last, self.last_step] = [Eight::ZERO; 3];
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn run(&mut self, data: &mut [Eight]) {
        assert!(data.len() <= STEP);
        match self.taps {
            16 => self.sixteen(data),
            32 => self.each::<32>(data),
            64 => self.each::<64>(data),
            256 => self.long::<256>(data),
            1280 => self.long::<1280>(data),
            _ => unreachable!(),
        }
        self.turn(data.len());
    }

    #[target_feature(enable = "avx2,fma")]
    fn each<const N: usize>(&mut self, data: &mut [Eight]) {
        let (eights, rest) = data.as_chunks_mut::<8>();
        let mut t = 0;
        for v in eights {
            let sums = self.eight::<N>(t, v);
            self.newest::<N, 4>(t, v, &sums);
            t += 8;
        }
        for v in rest {
            let sum = self.one::<N>(t, v);
            self.newest::<N, 4>(t, std::slice::from_mut(v), &[sum]);
            t += 1;
        }
    }

    /// The sums of eight outputs from `t` on, but for the newest eight weights, which are the only ones
    /// to need these outputs. The other weights are loaded and stored only once.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn eight<const N: usize>(&mut self, t: usize, values: &[Eight; 8]) -> [__m256i; 8] {
        let rows = N / 2 - 4;
        let (past, steps, weights) = (&self.past[t..t + N], &self.steps[t..t + N], &mut self.weights[..rows]);
        let mut signed = [Eight::ZERO; 8];
        for (s, v) in signed.iter_mut().zip(values) {
            s.set(signs(v.get()));
        }
        let mut sums = [_mm256_setzero_si256(); 8];
        let [a, b, c, d, e, f, g, h] = &mut sums;
        /// What a sample adds to its sum and to the weights, `$at` bytes into the rows.
        macro_rules! one {
            ($sum:tt, $sign:tt, $at:tt) => {
                concat!(
                    "vpmaddwd {x}, {w}, [{past} + ", $at, "]\n",
                    "vmovdqa {y}, [{steps} + ", $at, "]\n",
                    "vpsignw {y}, {y}, ", $sign, "\n",
                    "vpaddd ", $sum, ", ", $sum, ", {x}\n",
                    "vpaddw {w}, {w}, {y}\n",
                )
            };
        }
        // SAFETY: the last row's eighth sample is within `past` and `steps`, as `rows` leaves out four.
        unsafe {
            std::arch::asm!(
                "2:",
                "vmovdqa {w}, [{weights}]",
                one!("{a}", "{sa}", "0"),
                one!("{b}", "{sb}", "32"),
                one!("{c}", "{sc}", "64"),
                one!("{d}", "{sd}", "96"),
                one!("{e}", "{se}", "128"),
                one!("{f}", "[{signs} + 160]", "160"),
                one!("{g}", "[{signs} + 192]", "192"),
                one!("{h}", "[{signs} + 224]", "224"),
                "vmovdqa [{weights}], {w}",
                "add {past}, 64",
                "add {steps}, 64",
                "add {weights}, 32",
                "cmp {weights}, {end}",
                "jne 2b",
                past = inout(reg) past.as_ptr() => _,
                steps = inout(reg) steps.as_ptr() => _,
                weights = inout(reg) weights.as_mut_ptr() => _,
                end = in(reg) weights.as_ptr().add(rows),
                signs = in(reg) signed.as_ptr(),
                a = inout(ymm_reg) *a, b = inout(ymm_reg) *b, c = inout(ymm_reg) *c, d = inout(ymm_reg) *d,
                e = inout(ymm_reg) *e, f = inout(ymm_reg) *f, g = inout(ymm_reg) *g, h = inout(ymm_reg) *h,
                sa = in(ymm_reg) signed[0].get(), sb = in(ymm_reg) signed[1].get(), sc = in(ymm_reg) signed[2].get(),
                sd = in(ymm_reg) signed[3].get(), se = in(ymm_reg) signed[4].get(),
                w = out(ymm_reg) _, x = out(ymm_reg) _, y = out(ymm_reg) _,
                options(nostack),
            );
        }
        sums
    }

    /// `each` for more weights than `LONG`. Only a frame's last stretch may have a length that eight doesn't divide.
    #[target_feature(enable = "avx2,fma")]
    fn long<const N: usize>(&mut self, data: &mut [Eight]) {
        // The values' signs in each byte. What isn't there has none.
        let mut signed = [Eight::ZERO; STEP];
        for (s, v) in signed.iter_mut().zip(&*data) {
            s.set(_mm256_sign_epi32(_mm256_set1_epi32(0x0101_0101), v.get()));
        }
        let mut sums = [Eight::ZERO; STEP];
        let times = data.len().div_ceil(8);
        let (signed, sums) = (&signed.as_chunks::<8>().0[..times], &mut sums.as_chunks_mut::<8>().0[..times]);
        for (i, weights) in self.weights[..far(N)].chunks_mut(TOGETHER).enumerate() {
            let from = self.at + LEAD + 2 * TOGETHER * i;
            for (t, (signed, sums)) in signed.iter().zip(&mut *sums).enumerate() {
                rows(weights, &self.past[from + 8 * t..], &self.fours[from + 8 * t..], signed, sums);
            }
        }
        for (i, (v, (signed, sums))) in data.chunks_mut(8).zip(signed.iter().zip(sums)).enumerate() {
            self.near::<N>(8 * i, signed, sums);
            let sums = [sums[0].get(), sums[1].get(), sums[2].get(), sums[3].get(), sums[4].get(), sums[5].get(), sums[6].get(), sums[7].get()];
            self.newest::<N, 4>(8 * i, v, &sums);
        }
    }

    /// Adds to the sums of eight outputs from `t` on what is still missing but for the newest eight weights.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn near<const N: usize>(&mut self, t: usize, signed: &[Eight; 8], sums: &mut [Eight; 8]) {
        let from = self.at + t + LEAD;
        // The last eight that are needed.
        let steps = &self.steps[t + N - 12 - dropped(N)..][..12];
        for (i, four) in self.fours[from + N - 12..][..8].iter_mut().enumerate() {
            let (new, old) = (_mm256_slli_epi16::<8>(steps[i + 2].get()), _mm256_and_si256(steps[i].get(), _mm256_set1_epi16(0xff)));
            four.set(_mm256_or_si256(new, old));
        }

        // A step that is new to those that count and the oldest, whose sign is turned: from the ninth before `t`
        // on. And the outputs that they may be multiplied with: each belongs to one for each distance.
        self.edges.copy_within(8.., 0);
        let mut outputs = [_mm256_setzero_si256(); 8];
        let (new, old) = (&self.past[from + N - 9..][..8], &self.past[from - 2..][..8]);
        let fours = &self.fours[from - 1..][..8];
        for k in 0..8 {
            let step = _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(fours[k].get()));
            self.edges[7 + k].set(_mm256_blend_epi16::<0xaa>(steps[k + 3].get(), _mm256_slli_epi32::<16>(_mm256_sub_epi32(_mm256_setzero_si256(), step))));
            outputs[k] = _mm256_blend_epi16::<0xaa>(new[k].get(), old[k].get());
        }
        // What the weights would have moved by meanwhile: each sample's sign times what its step has to do with
        // the output `d` places later. These sums stay behind by as much as they need outputs that aren't there.
        for d in 1..8 {
            let mut sum = self.late[d - 1].get();
            for k in 0..8 {
                if k > d {
                    sums[k - 1].set(_mm256_add_epi32(sums[k - 1].get(), _mm256_sign_epi32(sum, signed[k - 1 - d].get())));
                }
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(outputs[k], self.edges[k + 7 - d].get()));
            }
            sums[7].set(_mm256_add_epi32(sums[7].get(), _mm256_sign_epi32(sum, signed[7 - d].get())));
            self.late[d - 1].set(sum);
        }
        let from = from + 2 * far(N);
        rows(&mut self.weights[far(N)..N / 2 - 4], &self.past[from..], &self.fours[from..], signed, sums);
    }

    /// The sum of one output from `t` on, as `eight`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn one<const N: usize>(&mut self, t: usize, value: &Eight) -> __m256i {
        let rows = N / 2 - 4;
        let sign = signs(value.get());
        let (past, steps) = (&self.past[t..t + N], &self.steps[t..t + N]);
        let mut sum = _mm256_setzero_si256();
        for (j, w) in self.weights[..rows].iter_mut().enumerate() {
            let old = w.get();
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(old, past[2 * j].get()));
            w.set(_mm256_add_epi16(old, _mm256_sign_epi16(steps[2 * j].get(), sign)));
        }
        sum
    }

    /// Outputs from `t` on, with the last `R` rows of weights, which stay in registers. `sums` are those
    /// of all other weights, if there are any. The processor has one port for multiplications and shifts
    /// and two for all the rest, which are the busy ones: hence the products where signs would do.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn newest<const N: usize, const R: usize>(&mut self, t: usize, values: &mut [Eight], sums: &[__m256i]) {
        let from = t + N - 2 * R;
        let past = &mut self.past[self.at + lead(N) + from..][..2 * R + values.len()];
        let steps = &mut self.steps[from - dropped(N)..from - dropped(N) + 2 * R + values.len()];
        let weights: &mut [Eight; R] = (&mut self.weights[N / 2 - R..N / 2]).try_into().unwrap();
        let mut w = [_mm256_setzero_si256(); R];
        for j in 0..R {
            w[j] = weights[j].get();
        }
        let (mut last, mut last_step, mut mean) = (self.last.get(), self.last_step.get(), self.mean.get());
        // The two newest outputs and their steps.
        let mut new = past[2 * R - 2].get();
        let mut new_steps = steps[2 * R - 2].get();
        for (i, v) in values.iter_mut().enumerate() {
            let (past, steps): (&mut [Eight], &mut [Eight]) = (&mut past[i..i + 2 * R], &mut steps[i..i + 2 * R]);
            let value = v.get();
            let sign = signs(value);
            let twice = _mm256_sign_epi16(_mm256_set1_epi16(2), sign);
            let more = _mm256_sign_epi16(_mm256_set1_epi32(pair(4, 8)), sign);
            let mut sum = if R * 2 == N { _mm256_setzero_si256() } else { sums[i] };
            for j in 0..R - 1 {
                let s = steps[2 * j].get();
                let s = if j + 4 >= R { _mm256_mullo_epi16(s, twice) } else { _mm256_sign_epi16(s, sign) };
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w[j], past[2 * j].get()));
                w[j] = _mm256_add_epi16(w[j], s);
            }
            sum = _mm256_add_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(1 << (shift_of(N) - 1))), _mm256_madd_epi16(w[R - 1], new));
            w[R - 1] = _mm256_add_epi16(w[R - 1], _mm256_mullo_epi16(new_steps, more));
            let out = _mm256_add_epi32(value, _mm256_sra_epi32(sum, _mm_cvtsi32_si128(shift_of(N) as i32)));
            v.set(out);
            // The newest is in the upper half.
            new = _mm256_shuffle_epi8(_mm256_packs_epi32(last, out), TURNS.get());
            past[2 * R - 1].set(new);
            last = out;
            // The step is one, two for more than 4/3 of the mean, or four for more than three times it.
            let size = _mm256_abs_epi32(out);
            let ahead = _mm256_sub_epi32(size, mean);
            let above = _mm256_cmpgt_epi32(ahead, _mm256_slli_epi32::<1>(mean));
            let near = _mm256_cmpgt_epi32(_mm256_add_epi32(ahead, _mm256_slli_epi32::<1>(ahead)), mean);
            let step = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_set1_epi32(1), near), _mm256_slli_epi32::<1>(above));
            let step = _mm256_sign_epi32(step, out);
            new_steps = _mm256_blend_epi16::<0xaa>(last_step, _mm256_slli_epi32::<16>(step));
            steps[2 * R - 1].set(new_steps);
            last_step = step;
            let up = _mm256_srli_epi32::<28>(_mm256_srai_epi32::<31>(ahead));
            mean = _mm256_add_epi32(mean, _mm256_srai_epi32::<4>(_mm256_add_epi32(ahead, up)));
        }
        for j in 0..R {
            weights[j].set(w[j]);
        }
        self.last.set(last);
        self.last_step.set(last_step);
        self.mean.set(mean);
    }

    /// `newest::<16, 8>` in assembly: all weights stay in registers, and nothing else is moved about.
    #[target_feature(enable = "avx2,fma")]
    fn sixteen(&mut self, data: &mut [Eight]) {
        assert!(self.taps == 16 && data.len() <= STEP && self.past.len() >= 16 + STEP && self.steps.len() >= 16 + STEP);
        if data.is_empty() {
            return;
        }
        /// What is constant: both halves one; steps of one, four and two, in the upper half, by how many
        /// of the two sizes are exceeded, counted down; how much the newest two steps count, and the
        /// others; the rounding; how packed numbers go back into pairs.
        static CONSTANTS: [Eight; 6] =
            [eight(pair(1, 1)), four([1 << 16, 0, 4 << 16, 2 << 16]), eight(pair(4, 8)), eight(pair(2, 2)), eight(1 << (shift_of(16) - 1)), TURNS];
        let weights = self.weights.as_mut_ptr();
        // The newest step in the upper half.
        let step = _mm256_slli_epi32::<16>(self.last_step.get());
        /// A row of the older eight weights, and of the newer ones but the last.
        macro_rules! older {
            ($w:tt, $at:tt, $x:tt) => {
                concat!(
                    "vpmaddwd ", $x, ", ", $w, ", [{past} + ", $at, "]\n",
                    "vmovdqa ymm9, [{steps} + ", $at, "]\n",
                    "vpsignw ymm9, ymm9, ymm11\n",
                    "vpaddw ", $w, ", ", $w, ", ymm9\n",
                )
            };
        }
        macro_rules! newer {
            ($w:tt, $at:tt) => {
                concat!(
                    "vpmaddwd ymm10, ", $w, ", [{past} + ", $at, "]\n",
                    "vpmullw ymm9, ymm11, [{steps} + ", $at, "]\n",
                    "vpaddd ymm8, ymm8, ymm10\n",
                    "vpaddw ", $w, ", ", $w, ", ymm9\n",
                )
            };
        }
        // SAFETY: `data` ends at `end`, and the rows go no further than asked for above.
        unsafe {
            let (last, step_out, mean): (__m256i, __m256i, __m256i);
            std::arch::asm!(
                "vmovdqa ymm0, [{w}]",
                "vmovdqa ymm1, [{w} + 32]",
                "vmovdqa ymm2, [{w} + 64]",
                "vmovdqa ymm3, [{w} + 96]",
                "vmovdqa ymm4, [{w} + 128]",
                "vmovdqa ymm5, [{w} + 160]",
                "vmovdqa ymm6, [{w} + 192]",
                "vmovdqa ymm7, [{w} + 224]",
                "vmovdqa ymm15, [{past} + 448]",
                "2:",
                "vmovdqa ymm11, [{k}]",
                "vpsignd ymm11, ymm11, [{v}]",
                older!("ymm0", "0", "ymm8"),
                "vpaddd ymm8, ymm8, [{k} + 128]",
                older!("ymm1", "64", "ymm10"),
                "vpaddd ymm8, ymm8, ymm10",
                older!("ymm2", "128", "ymm10"),
                "vpaddd ymm8, ymm8, ymm10",
                older!("ymm3", "192", "ymm10"),
                "vpaddd ymm8, ymm8, ymm10",
                "vmovdqa ymm9, [{k} + 64]",
                "vmovdqa ymm10, [{k} + 96]",
                "vpsignw ymm9, ymm9, ymm11",
                "vpsignw ymm11, ymm10, ymm11",
                "vpmaddwd ymm15, ymm15, ymm7",
                "vpmullw ymm9, ymm9, [{steps} + 448]",
                "vpaddw ymm7, ymm7, ymm9",
                newer!("ymm4", "256"),
                newer!("ymm5", "320"),
                newer!("ymm6", "384"),
                "vpaddd ymm8, ymm8, ymm15",
                "vpsrad ymm8, ymm8, {shift}",
                "vpaddd ymm8, ymm8, [{v}]",
                "vmovdqa [{v}], ymm8",
                "vpackssdw ymm15, ymm13, ymm8",
                "vpshufb ymm15, ymm15, [{k} + 160]",
                "vmovdqa ymm13, ymm8",
                "vmovdqa [{past} + 480], ymm15",
                "vpabsd ymm9, ymm8",
                "vpsubd ymm9, ymm9, ymm12",
                "vpslld ymm10, ymm12, 1",
                "vpslld ymm11, ymm9, 1",
                "vpcmpgtd ymm10, ymm9, ymm10",
                "vpaddd ymm11, ymm11, ymm9",
                "vpcmpgtd ymm11, ymm11, ymm12",
                "vpaddd ymm10, ymm10, ymm11",
                "vmovaps ymm11, [{k} + 32]",
                "vpermilps ymm10, ymm11, ymm10",
                "vpsrld ymm11, ymm14, 16",
                "vpsignd ymm14, ymm10, ymm8",
                "vpor ymm11, ymm11, ymm14",
                "vmovdqa [{steps} + 480], ymm11",
                "vpsrad ymm10, ymm9, 31",
                "vpsrld ymm10, ymm10, 28",
                "vpaddd ymm9, ymm9, ymm10",
                "vpsrad ymm9, ymm9, 4",
                "vpaddd ymm12, ymm12, ymm9",
                "add {past}, 32",
                "add {steps}, 32",
                "add {v}, 32",
                "cmp {v}, {end}",
                "jne 2b",
                "vmovdqa [{w}], ymm0",
                "vmovdqa [{w} + 32], ymm1",
                "vmovdqa [{w} + 64], ymm2",
                "vmovdqa [{w} + 96], ymm3",
                "vmovdqa [{w} + 128], ymm4",
                "vmovdqa [{w} + 160], ymm5",
                "vmovdqa [{w} + 192], ymm6",
                "vmovdqa [{w} + 224], ymm7",
                w = in(reg) weights,
                k = in(reg) CONSTANTS.as_ptr(),
                past = inout(reg) self.past.as_mut_ptr() => _,
                steps = inout(reg) self.steps.as_mut_ptr() => _,
                end = in(reg) data.as_mut_ptr().add(data.len()),
                v = inout(reg) data.as_mut_ptr() => _,
                shift = const shift_of(16),
                inout("ymm12") self.mean.get() => mean,
                inout("ymm13") self.last.get() => last,
                inout("ymm14") step => step_out,
                out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm15") _,
                options(nostack),
            );
            self.mean.set(mean);
            self.last.set(last);
            self.last_step.set(_mm256_srai_epi32::<16>(step_out));
        }
    }

    /// Goes on to the next block after `n` outputs.
    pub fn turn(&mut self, n: usize) {
        self.steps.copy_within(n..n + self.taps - dropped(self.taps), 0);
        self.at += n;
        if self.at + STEP > room(self.taps) {
            let from = self.at..self.at + lead(self.taps) + self.taps;
            if self.taps > LONG {
                self.fours.copy_within(from.clone(), 0);
            }
            self.past.copy_within(from, 0);
            self.at = 0;
        }
    }
}

/// Adds to the sums of eight outputs what some rows of weights make of those before, and moves the weights on.
/// `past` and `fours` begin with what the first of them has to do with the first output.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn rows(weights: &mut [Eight], past: &[Eight], fours: &[Eight], signed: &[Eight; 8], sums: &mut [Eight; 8]) {
    let n = weights.len();
    assert!(n > 0 && n % 2 == 0 && past.len() >= 2 * n + 8 && fours.len() >= 2 * n + 8);
    /// What a sample adds to what four weights are moved by.
    macro_rules! step {
        ($sign:tt, $at:tt) => {
            concat!("vmovdqa {x}, [{fours} + ", $at, "]\n", "vpsignb {x}, {x}, ", $sign, "\n", "vpaddb {y}, {y}, {x}\n")
        };
    }
    /// What a row of weights adds to a sample's sum.
    macro_rules! one {
        ($sum:tt, $at:tt) => {
            concat!("vpmaddwd {x}, {w}, [{past} + ", $at, "]\n", "vpaddd ", $sum, ", ", $sum, ", {x}\n")
        };
    }
    let mut s = [_mm256_setzero_si256(); 8];
    for (s, sum) in s.iter_mut().zip(&*sums) {
        *s = sum.get();
    }
    let [a, b, c, d, e, f, g, h] = &mut s;
    // SAFETY: two rows of weights go with ten rows of `past` and eight of `fours`, and the next two
    // with those four further on: there are as many, as asked for above.
    unsafe {
        std::arch::asm!(
            ".p2align 5",
            "2:",
            "vmovdqa {y}, [{fours} - 128]",
            "vpsignb {y}, {y}, {sa}",
            step!("{sb}", "-96"),
            step!("{sc}", "-64"),
            step!("{sd}", "-32"),
            step!("{se}", "0"),
            step!("[{signs} + 160]", "32"),
            step!("[{signs} + 192]", "64"),
            step!("[{signs} + 224]", "96"),
            "vmovdqa {w}, [{weights}]",
            one!("{a}", "-128"), one!("{b}", "-96"), one!("{c}", "-64"), one!("{d}", "-32"),
            one!("{e}", "0"), one!("{f}", "32"), one!("{g}", "64"), one!("{h}", "96"),
            "vpsllw {x}, {y}, 8",
            "vpsraw {x}, {x}, 8",
            "vpaddw {w}, {w}, {x}",
            "vmovdqa [{weights}], {w}",
            "vmovdqa {w}, [{weights} + 32]",
            one!("{a}", "-64"), one!("{b}", "-32"), one!("{c}", "0"), one!("{d}", "32"),
            one!("{e}", "64"), one!("{f}", "96"), one!("{g}", "128"), one!("{h}", "160"),
            "vpsraw {y}, {y}, 8",
            "vpaddw {w}, {w}, {y}",
            "vmovdqa [{weights} + 32], {w}",
            "sub {past}, -128",
            "sub {fours}, -128",
            "add {weights}, 64",
            "cmp {weights}, {end}",
            "jne 2b",
            past = inout(reg) past.as_ptr().add(4) => _,
            fours = inout(reg) fours.as_ptr().add(4) => _,
            weights = inout(reg) weights.as_mut_ptr() => _,
            end = in(reg) weights.as_ptr().add(n),
            signs = in(reg) signed.as_ptr(),
            a = inout(ymm_reg) *a, b = inout(ymm_reg) *b, c = inout(ymm_reg) *c, d = inout(ymm_reg) *d,
            e = inout(ymm_reg) *e, f = inout(ymm_reg) *f, g = inout(ymm_reg) *g, h = inout(ymm_reg) *h,
            sa = in(ymm_reg) signed[0].get(), sb = in(ymm_reg) signed[1].get(), sc = in(ymm_reg) signed[2].get(),
            sd = in(ymm_reg) signed[3].get(), se = in(ymm_reg) signed[4].get(),
            w = out(ymm_reg) _, x = out(ymm_reg) _, y = out(ymm_reg) _,
            options(nostack),
        );
    }
    for (s, sum) in s.iter().zip(sums) {
        sum.set(*s);
    }
}

/// The numbers of two registers packed into one, side by side in pairs again.
const TURNS: Eight = four([0x0908_0100, 0x0b0a_0302, 0x0d0c_0504, 0x0f0e_0706]);

/// Something with the sign of the lane's value, or nothing, in both halves.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn signs(value: __m256i) -> __m256i {
    _mm256_sign_epi32(_mm256_set1_epi32(pair(1, 1)), value)
}
