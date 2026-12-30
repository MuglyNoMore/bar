/*
 * DSD to PCM conversion
 * based on BSD licensed dsd2pcm by Sebastian Gesemann
 * Copyright (c) 2009, 2011 Sebastian Gesemann. All rights reserved.
 * Copyright (c) 2014 Peter Ross
 *
 * This file is part of FFmpeg.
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

// Rust implementation for Barfoo using FFmpeg 9.1's libswresample/dsd2pcm.c
// coefficients. See COPYING.DTS for the LGPL text.

// Centre to edge of the symmetric 96-tap low-pass filter. A set bit is +1,
// a clear bit -1. Each byte advances the filter by eight samples.
const HALF: [f64; 48] = [
     0.09950731974056658,    0.09562845727714668,    0.08819647126516944,
     0.07782552527068175,    0.06534876523171299,    0.05172629311427257,
     0.0379429484910187,     0.02490921351762261,    0.0133774746265897,
     0.003883043418804416,  -0.003284703416210726,  -0.008080250212687497,
    -0.01067241812471033,   -0.01139427235000863,   -0.0106813877974587,
    -0.009007905078766049,  -0.006828859761015335,  -0.004535184322001496,
    -0.002425035959059578,  -0.0006922187080790708,  0.0005700762133516592,
     0.001353838005269448,   0.001713709169690937,   0.001742046839472948,
     0.001545601648013235,   0.001226696225277855,   0.0008704322683580222,
     0.0005381636200535649,  0.000266446345425276,   7.002968738383528e-05,
    -5.279407053811266e-05, -0.0001140625650874684, -0.0001304796361231895,
    -0.0001189970287491285, -9.396247155265073e-05, -6.577634378272832e-05,
    -4.07492895872535e-05,  -2.17407957554587e-05,  -9.163058931391722e-06,
    -2.017460145032201e-06,  1.249721855219005e-06,  2.166655190537392e-06,
     1.930520892991082e-06,  1.319400334374195e-06,  7.410039764949091e-07,
     3.423230509967409e-07,  1.244182214744588e-07,  3.130441005359396e-08
];

// Precompute both orientations so that neither half needs bit reversal
// in the convolution. Each row indexes one byte, oldest to newest.
static WEIGHTS: [[f64; 256]; 12] = {
    let mut table = [[0.0; 256]; 12];
    let mut byte = 0u8;
    loop {
        let mut group = 0;
        while group < 6 {
            let mut sum = 0.0;
            let mut bit = 0;
            while bit < 8 {
                let tap = HALF[group * 8 + bit];
                sum += if byte & (128 >> bit) == 0 { -tap } else { tap };
                bit += 1;
            }
            table[6 + group][byte as usize] = sum;
            table[5 - group][byte.reverse_bits() as usize] = sum;
            group += 1;
        }
        if byte == 255 { break; }
        byte += 1;
    }
    table
};

// The reference starts with 0x69 silence in both halves. Its oldest
// five bytes are already in reversed order when the first byte arrives.
const INITIAL: [u8; BEFORE] = [0x96, 0x96, 0x96, 0x96, 0x96, 0x69, 0x69, 0x69, 0x69, 0x69, 0x69];

/// Bytes a sample needs besides the newest.
const BEFORE: usize = 11;
/// Samples made at once, and the bytes they need.
const WIDE: usize = 8;
const WINDOW: usize = BEFORE + WIDE;

/// What the filter's samples are: `f32` the reference's, `f64` the same sums not rounded, for a resampler that works in it.
pub(super) trait Sample: Copy + Default {
    fn of(sum: f64) -> Self;
    /// # Safety
    /// The processor must have AVX2 and FMA.
    #[cfg(target_arch = "x86_64")]
    unsafe fn fast(before: &[u8; BEFORE], input: &[u8], stride: usize, lsb: bool, out: &mut [Self]);
}

impl Sample for f32 {
    #[inline(always)]
    fn of(sum: f64) -> f32 {
        sum as f32
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn fast(before: &[u8; BEFORE], input: &[u8], stride: usize, lsb: bool, out: &mut [f32]) {
        x86::run(before, input, stride, lsb, out);
    }
}

impl Sample for f64 {
    #[inline(always)]
    fn of(sum: f64) -> f64 {
        sum
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn fast(before: &[u8; BEFORE], input: &[u8], stride: usize, lsb: bool, out: &mut [f64]) {
        x86::run_double(before, input, stride, lsb, out);
    }
}

pub(super) struct Filter {
    /// The last bytes, their first sample in the highest bit.
    before: [u8; BEFORE],
    /// Those with a packet's behind them, for the portable code. Kept for its memory.
    bytes: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    fast: bool,
}

/// Eight samples as the reference makes them. Reading each byte once for all of them takes half as long as
/// one sample after another.
#[inline(always)]
fn exact<S: Sample>(w: &[u8; WINDOW]) -> [S; WIDE] {
    // Add symmetric pairs from the edges inwards before rounding to float.
    let mut sums = [0.0; WIDE];
    for i in 0..6 {
        let (old, new) = (&WEIGHTS[i], &WEIGHTS[11 - i]);
        for j in 0..WIDE {
            sums[j] += old[w[i + j] as usize] + new[w[11 - i + j] as usize];
        }
    }
    let mut samples = [S::default(); WIDE];
    for j in 0..WIDE {
        samples[j] = S::of(sums[j]);
    }
    samples
}

impl Filter {
    pub fn new() -> Self {
        Self {
            before: INITIAL,
            bytes: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            fast: x86::usable(),
        }
    }

    /// Without what only some processors can do.
    #[cfg(test)]
    pub fn plain(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            self.fast = false;
        }
    }

    pub fn reset(&mut self) {
        self.before = INITIAL;
    }

    /// One channel, starting at its first byte of these. `out` has a place for each `stride` bytes.
    pub fn run<S: Sample>(&mut self, input: &[u8], stride: usize, lsb: bool, out: &mut [S]) {
        let len = input.len().div_ceil(stride);
        assert!(out.len() == len);
        match () {
            // SAFETY: `usable` found AVX2 and FMA.
            #[cfg(target_arch = "x86_64")]
            _ if self.fast => unsafe { S::fast(&self.before, input, stride, lsb, out) },
            _ => self.portable(input, stride, lsb, out),
        }
        // The last bytes, behind what is left of those before.
        let new = len.min(BEFORE);
        self.before.copy_within(new.., 0);
        for (b, &i) in self.before[BEFORE - new..].iter_mut().zip(input.iter().step_by(stride).skip(len - new)) {
            *b = if lsb { i.reverse_bits() } else { i };
        }
    }

    fn portable<S: Sample>(&mut self, input: &[u8], stride: usize, lsb: bool, samples: &mut [S]) {
        self.bytes.clear();
        self.bytes.extend_from_slice(&self.before);
        match (stride, lsb) {
            (1, false) => self.bytes.extend_from_slice(input),
            (_, false) => self.bytes.extend(input.iter().step_by(stride)),
            (_, true) => self.bytes.extend(input.iter().step_by(stride).map(|b| b.reverse_bits())),
        }
        let len = samples.len();
        let (whole, rest) = samples.as_chunks_mut::<WIDE>();
        for (n, out) in whole.iter_mut().enumerate() {
            *out = exact(self.bytes[n * WIDE..].first_chunk().unwrap());
        }
        if !rest.is_empty() {
            // The bytes that aren't there count only for samples that aren't either.
            let mut w = [0; WINDOW];
            let left = &self.bytes[len - rest.len()..];
            w[..left.len()].copy_from_slice(left);
            rest.copy_from_slice(&exact(&w)[..rest.len()]);
        }
    }
}

/// Four samples in a vector.
///
/// Adding in the reference's order needs a load for every number, as neighbouring samples take theirs from
/// different bytes. The other way round, what one byte adds to twelve samples is three loads of four. That is
/// another order, so the numbers here are whole ones, whose sum is exact, and as near to `WEIGHTS` as 64 bits
/// allow: the true result is known to within `SURE`. Where all of that range rounds to one float, that
/// is the sample; else, in music for one turn of the loop in 300, those at hand are made again by `exact`. The tests
/// derive the bound.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{exact, BEFORE, WEIGHTS, WIDE};
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// A weight is `upper * STEP + lower * FINE`. No sum of twelve upper parts has more than the 24 bits of
    /// a float, so that a fused multiplication and addition rounds only once.
    pub(super) const STEP: f32 = 7.59e-8;
    pub(super) const FINE: f32 = 1.0 / (1u64 << 52) as f32;
    /// How far the lower part, as a float, may be from the truth.
    pub(super) const SURE: f32 = 3.3e-14;

    /// For each byte what it adds to twelve samples, from the one that it is the newest byte of on: four of
    /// them in each part, as `[lower, upper]`.
    #[repr(C, align(64))]
    pub(super) struct Rows<T>(pub(super) [[[T; 4]; 256]; 3]);

    /// For bytes with the first sample in the highest bit, and in the lowest.
    pub(super) static ROWS: [Rows<[i32; 2]>; 2] = [rows(false), rows(true)];

    const fn rows(lsb: bool) -> Rows<[i32; 2]> {
        const fn round(v: f64) -> i32 {
            (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32
        }
        let mut rows = Rows([[[[0; 2]; 4]; 256]; 3]);
        let mut byte = 0;
        while byte < 256 {
            let bits = if lsb { (byte as u8).reverse_bits() } else { byte as u8 };
            let mut i = 0;
            while i < 12 {
                let weight = WEIGHTS[11 - i][bits as usize];
                let upper = round(weight / STEP as f64);
                rows.0[i / 4][byte][i % 4] = [round((weight - upper as f64 * STEP as f64) / FINE as f64), upper];
                i += 1;
            }
            byte += 1;
        }
        rows
    }

    /// One of an `f64`'s lowest bits between 4 and 8.
    pub(super) const UNIT: f64 = 1.0 / (1u64 << 50) as f64;
    /// What sums of `f64` samples begin at. No sum of weights gets to 2.
    pub(super) const MIDDLE: f64 = 6.0;

    /// The same in units, those of the sample that a byte is the newest of with the bits of `MIDDLE`. So a sum has these once, and is
    /// a number as it is: exact, but for what is less than half a unit in each of twelve weights.
    pub(super) static DOUBLE: [Rows<i64>; 2] = [double(false), double(true)];

    const fn double(lsb: bool) -> Rows<i64> {
        let mut rows = Rows([[[0; 4]; 256]; 3]);
        let mut byte = 0;
        while byte < 256 {
            let bits = if lsb { (byte as u8).reverse_bits() } else { byte as u8 };
            let mut i = 0;
            while i < 12 {
                let units = WEIGHTS[11 - i][bits as usize] / UNIT;
                rows.0[i / 4][byte][i % 4] = (if units < 0.0 { units - 0.5 } else { units + 0.5 }) as i64 + if i == 0 { MIDDLE.to_bits() as i64 } else { 0 };
                i += 1;
            }
            byte += 1;
        }
        rows
    }

    pub(super) fn usable() -> bool {
        static USABLE: OnceLock<bool> = OnceLock::new();
        *USABLE.get_or_init(|| {
            std::env::var_os("BARFOO_DSD").is_none_or(|v| v != "plain") && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        })
    }

    /// How many samples are made at once: their sums, then the samples.
    const BLOCK: usize = 256;
    /// How many the loops make in one turn.
    const TURN: usize = 16;

    /// Sums that aren't complete yet: for the second to fourth byte of a group of four and then the first, those that wait
    /// for one more byte of that place; in the same order those that wait for two; and what the last group had for the
    /// samples of the next. The last row is for `add_double`.
    #[repr(C, align(32))]
    struct Open([[i64; 4]; 12]);

    impl Open {
        fn new() -> Self {
            let mut open = Open([[0; 4]; 12]);
            open.0[11] = [MIDDLE.to_bits() as i64; 4];
            open
        }
    }

    /// Finished sums, as `[lower, upper]`.
    #[repr(C, align(64))]
    struct Sums([[i32; 2]; BLOCK]);

    /// The bytes before a packet, as they came: a turn that fills the open sums.
    fn first(before: &[u8; BEFORE], lsb: bool) -> [u8; TURN] {
        let mut first = [0; TURN];
        for (to, &b) in first[TURN - BEFORE..].iter_mut().zip(before) {
            *to = if lsb { b.reverse_bits() } else { b };
        }
        first
    }

    /// The last bytes of a packet, as if there were enough for a turn.
    fn last(input: &[u8], stride: usize) -> [u8; TURN] {
        let mut last = [0; TURN];
        for (to, &b) in last.iter_mut().zip(input.iter().step_by(stride)) {
            *to = b;
        }
        last
    }

    /// The samples of a packet in `f64`. They are within `12 * UNIT` of the portable code's.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn run_double(before: &[u8; BEFORE], input: &[u8], stride: usize, lsb: bool, out: &mut [f64]) {
        assert!(stride > 0 && out.len() == input.len().div_ceil(stride));
        let rows = &DOUBLE[lsb as usize];
        let (mut open, mut some) = (Open::new(), [0.0; TURN]);
        let (whole, rest) = out.as_chunks_mut::<TURN>();
        // SAFETY: a turn takes that many bytes and gives that many samples. In `input` there is a byte for each sample, `stride` apart.
        unsafe {
            add_double(rows, &mut open, first(before, lsb).as_ptr(), 1, some.as_mut_ptr(), 1);
            if !whole.is_empty() {
                add_double(rows, &mut open, input.as_ptr(), stride, whole.as_mut_ptr().cast(), whole.len());
            }
            if !rest.is_empty() {
                add_double(rows, &mut open, last(&input[whole.len() * TURN * stride..], stride).as_ptr(), 1, some.as_mut_ptr(), 1);
                rest.copy_from_slice(&some[..rest.len()]);
            }
        }
    }

    /// The samples of a packet, one for each `stride` bytes of `input`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn run(before: &[u8; BEFORE], input: &[u8], stride: usize, lsb: bool, out: &mut [f32]) {
        assert!(stride > 0 && out.len() == input.len().div_ceil(stride));
        let rows = &ROWS[lsb as usize];
        let mut open = Open::new();
        let mut sums = Sums([[0; 2]; BLOCK]);
        let first = first(before, lsb);
        // SAFETY: a turn takes that many bytes and gives that many sums.
        unsafe { add(rows, &mut open, first.as_ptr(), 1, sums.0.as_mut_ptr(), 1) };

        let mut again = Again { first: &first, input, stride, lsb, samples: [0.0; WIDE], words: [0; 3], n: 0 };
        let (whole, rest) = out.as_chunks_mut::<TURN>();
        let turns = whole.len();
        for (n, out) in whole.chunks_mut(BLOCK / TURN).enumerate() {
            let at = n * BLOCK;
            // SAFETY: there is a byte for each sample, `stride` apart, and room for a block's sums.
            let mut doubts = unsafe {
                add(rows, &mut open, input.as_ptr().add(at * stride), stride, sums.0.as_mut_ptr(), out.len());
                finish(&sums, out)
            };
            while doubts != 0 {
                let turn = doubts.trailing_zeros() as usize;
                doubts &= doubts - 1;
                again.make(n * (BLOCK / TURN) + turn, &mut out[turn]);
            }
        }
        if !rest.is_empty() {
            let last = last(&input[turns * TURN * stride..], stride);
            let mut samples = [[0.0; TURN]];
            // SAFETY: as for the first.
            let doubts = unsafe {
                add(rows, &mut open, last.as_ptr(), 1, sums.0.as_mut_ptr(), 1);
                finish(&sums, &mut samples)
            };
            if doubts != 0 {
                again.make(turns, &mut samples[0]);
            }
            rest.copy_from_slice(&samples[0][..rest.len()]);
        }
    }

    /// Makes `add` and its like: `$add` adds, `$give` writes the sums in `ymm12`.
    ///
    /// Takes in 16 bytes a turn, `stride` apart, and gives as many sums. Each byte's row is three vectors: one completes four sums, the others go
    /// into open ones. The samples of the four bytes of a group begin one after another. So the sums of the third and the fourth are moved by two
    /// places to those of the first and the second, and then these two by one.
    macro_rules! adder {
        ($(#[$doc:meta])* $name:ident, $row:ty, $out:ty, $add:literal, $give:literal) => {
            $(#[$doc])*
            ///
            /// # Safety
            /// `from` is good for that many bytes, `to` for as many sums.
            #[target_feature(enable = "avx2")]
            unsafe fn $name(rows: &Rows<$row>, open: &mut Open, from: *const u8, stride: usize, to: *mut $out, turns: usize) {
                assert!(turns > 0);
                // SAFETY: the caller sees to `from` and `to`. A row begins 32 bytes after the one before, 256 of them in each part.
                unsafe {
                    asm!(
                        "vmovdqa ymm0, [{open}]", "vmovdqa ymm1, [{open} + 32]", "vmovdqa ymm2, [{open} + 64]", "vmovdqa ymm3, [{open} + 96]",
                        "vmovdqa ymm4, [{open} + 128]", "vmovdqa ymm5, [{open} + 160]", "vmovdqa ymm6, [{open} + 192]", "vmovdqa ymm7, [{open} + 224]",
                        "vmovdqa ymm8, [{open} + 256]", "vmovdqa ymm9, [{open} + 288]", "vmovdqa ymm10, [{open} + 320]",
                        ".p2align 5", "2:",
                        concat!(
                            "movzx {b:e}, byte ptr [{from}]; shl {b:e}, 5; ", $add, " ymm7, ymm7, [{rows} + {b} + 8192]; ", $add,
                            " ymm12, ymm3, [{rows} + {b}]; vmovdqa ymm3, [{rows} + {b} + 16384]; movzx {b:e}, byte ptr [{from} + {s}]; shl {b:e}, 5; ", $add,
                            " ymm11, ymm0, [{rows} + {b}]; vmovdqa ymm0, [{rows} + {b} + 16384]; ", $add,
                            " ymm4, ymm4, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + 2*{s}]; shl {b:e}, 5; ", $add,
                            " ymm13, ymm1, [{rows} + {b}]; vmovdqa ymm1, [{rows} + {b} + 16384]; vperm2i128 ymm9, ymm9, ymm13, 0x21; ", $add,
                            " ymm5, ymm5, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + {s3}]; ", $add, " ymm12, ymm12, ymm9; add {from}, {s4}; shl {b:e}, 5; ",
                            $add, " ymm9, ymm2, [{rows} + {b}]; vperm2i128 ymm10, ymm10, ymm9, 0x21; vmovdqa ymm2, [{rows} + {b} + 16384]; ", $add,
                            " ymm6, ymm6, [{rows} + {b} + 8192]; ", $add, " ymm11, ymm11, ymm10; movzx {b:e}, byte ptr [{from}]; vpermq ymm11, ymm11, 0x93; shl {b:e}, 5; ",
                            $add, " ymm3, ymm3, [{rows} + {b} + 8192]; vpblendd ymm8, ymm8, ymm11, 0xfc; ", $add, " ymm12, ymm12, ymm8; ", $give, " [{to}], ymm12; ", $add,
                            " ymm12, ymm7, [{rows} + {b}]; vmovdqa ymm7, [{rows} + {b} + 16384]; movzx {b:e}, byte ptr [{from} + {s}]; shl {b:e}, 5; ", $add,
                            " ymm8, ymm4, [{rows} + {b}]; vmovdqa ymm4, [{rows} + {b} + 16384]; ", $add,
                            " ymm0, ymm0, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + 2*{s}]; shl {b:e}, 5; ", $add, " ymm1, ymm1, [{rows} + {b} + 8192]; ", $add,
                            " ymm10, ymm5, [{rows} + {b}]; vmovdqa ymm5, [{rows} + {b} + 16384]; movzx {b:e}, byte ptr [{from} + {s3}]; vperm2i128 ymm13, ymm13, ymm10, 0x21; shl {b:e}, 5; add {from}, {s4}; ",
                            $add, " ymm12, ymm12, ymm13; ", $add, " ymm13, ymm6, [{rows} + {b}]; vmovdqa ymm6, [{rows} + {b} + 16384]; ", $add,
                            " ymm2, ymm2, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from}]; vperm2i128 ymm9, ymm9, ymm13, 0x21; ", $add,
                            " ymm8, ymm8, ymm9; vpermq ymm8, ymm8, 0x93; vpblendd ymm11, ymm11, ymm8, 0xfc; ", $add, " ymm12, ymm12, ymm11; ", $give,
                            " [{to} + 32], ymm12; shl {b:e}, 5; ", $add, " ymm12, ymm3, [{rows} + {b}]; vmovdqa ymm3, [{rows} + {b} + 16384]; ", $add,
                            " ymm7, ymm7, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + {s}]; shl {b:e}, 5; ", $add,
                            " ymm11, ymm0, [{rows} + {b}]; vmovdqa ymm0, [{rows} + {b} + 16384]; ", $add,
                            " ymm4, ymm4, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + 2*{s}]; shl {b:e}, 5; ", $add,
                            " ymm14, ymm1, [{rows} + {b}]; vmovdqa ymm1, [{rows} + {b} + 16384]; ", $add,
                            " ymm5, ymm5, [{rows} + {b} + 8192]; vperm2i128 ymm10, ymm10, ymm14, 0x21; movzx {b:e}, byte ptr [{from} + {s3}]; shl {b:e}, 5; ", $add,
                            " ymm15, ymm2, [{rows} + {b}]; add {from}, {s4}; ", $add, " ymm6, ymm6, [{rows} + {b} + 8192]; vmovdqa ymm2, [{rows} + {b} + 16384]; ", $add,
                            " ymm12, ymm12, ymm10; movzx {b:e}, byte ptr [{from}]; vperm2i128 ymm13, ymm13, ymm15, 0x21; ", $add,
                            " ymm11, ymm11, ymm13; shl {b:e}, 5; vpermq ymm11, ymm11, 0x93; vpblendd ymm8, ymm8, ymm11, 0xfc; ", $add, " ymm3, ymm3, [{rows} + {b} + 8192]; ",
                            $add, " ymm12, ymm12, ymm8; ", $give, " [{to} + 64], ymm12; ", $add,
                            " ymm12, ymm7, [{rows} + {b}]; vmovdqa ymm7, [{rows} + {b} + 16384]; movzx {b:e}, byte ptr [{from} + {s}]; shl {b:e}, 5; ", $add,
                            " ymm8, ymm4, [{rows} + {b}]; vmovdqa ymm4, [{rows} + {b} + 16384]; ", $add,
                            " ymm0, ymm0, [{rows} + {b} + 8192]; movzx {b:e}, byte ptr [{from} + 2*{s}]; shl {b:e}, 5; ", $add, " ymm1, ymm1, [{rows} + {b} + 8192]; ", $add,
                            " ymm9, ymm5, [{rows} + {b}]; vmovdqa ymm5, [{rows} + {b} + 16384]; movzx {b:e}, byte ptr [{from} + {s3}]; add {from}, {s4}; shl {b:e}, 5; ",
                            $add, " ymm10, ymm6, [{rows} + {b}]; vperm2i128 ymm15, ymm15, ymm10, 0x21; ", $add, " ymm8, ymm8, ymm15; vpermq ymm8, ymm8, 0x93; ", $add,
                            " ymm2, ymm2, [{rows} + {b} + 8192]; vmovdqa ymm6, [{rows} + {b} + 16384]; vperm2i128 ymm14, ymm14, ymm9, 0x21; ", $add,
                            " ymm12, ymm12, ymm14; vpblendd ymm11, ymm11, ymm8, 0xfc; ", $add, " ymm12, ymm12, ymm11; ", $give, " [{to} + 96], ymm12; add {to}, 128; ",
                        ),
                        "dec {turns}", "jnz 2b",
                        "vmovdqa [{open}], ymm0", "vmovdqa [{open} + 32], ymm1", "vmovdqa [{open} + 64], ymm2", "vmovdqa [{open} + 96], ymm3",
                        "vmovdqa [{open} + 128], ymm4", "vmovdqa [{open} + 160], ymm5", "vmovdqa [{open} + 192], ymm6", "vmovdqa [{open} + 224], ymm7",
                        "vmovdqa [{open} + 256], ymm8", "vmovdqa [{open} + 288], ymm9", "vmovdqa [{open} + 320], ymm10",
                        "vzeroupper",
                        open = in(reg) open, rows = in(reg) rows, b = out(reg) _, to = inout(reg) to => _, turns = inout(reg) turns => _,
                        from = inout(reg) from => _, s = in(reg) stride, s3 = in(reg) stride.wrapping_mul(3), s4 = in(reg) stride.wrapping_mul(4),
                        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _,
                        out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm12") _, out("ymm13") _,
                        out("ymm14") _, out("ymm15") _,
                        options(nostack),
                    );
                }
            }
        };
    }
    adder! {
        /// Sums of both parts.
        add, [i32; 2], [i32; 2], "vpaddd", "vmovdqa"
    }
    adder! {
        /// The samples themselves: sums that are the bits of an `f64` between 4 and 8, less `MIDDLE`.
        add_double, i64, f64, "vpaddq", "vsubpd ymm12, ymm12, [{open} + 352]; vmovupd"
    }

    /// Samples from sums, each rounded from the least and the most that it may be. Gives a bit for each turn where some of
    /// them differ.
    #[target_feature(enable = "avx2,fma")]
    fn finish(sums: &Sums, out: &mut [[f32; TURN]]) -> u32 {
        assert!(!out.is_empty() && out.len() <= BLOCK / TURN);
        let mut doubts = 0u32;
        // SAFETY: there are sums for all of `out`.
        unsafe {
            asm!(
                "xor {turn:e}, {turn:e}",
                ".p2align 5", "2:",
                "vmovaps ymm6, [{sums} + 96]", "vmovaps ymm5, [{sums} + 64]", "vshufps ymm7, ymm5, ymm6, 0x88", "vcvtdq2ps ymm7, ymm7",
                "vmovaps ymm0, [{sums}]", "vshufps ymm8, ymm5, ymm6, 0xdd", "vmovaps ymm1, [{sums} + 32]", "vshufps ymm2, ymm0, ymm1, 0x88",
                "vcvtdq2ps ymm2, ymm2", "vmovaps ymm9, ymm7", "vshufps ymm3, ymm0, ymm1, 0xdd", "vcvtdq2ps ymm8, ymm8", "vmovaps ymm4, ymm2",
                "vcvtdq2ps ymm3, ymm3", "vfmadd213ps ymm7, ymm15, ymm12", "vfmadd213ps ymm4, ymm15, ymm13", "vfmadd213ps ymm9, ymm15, ymm13",
                "vfmadd231ps ymm7, ymm8, ymm14", "vfmadd231ps ymm9, ymm8, ymm14", "vpcmpeqd ymm9, ymm9, ymm7", "vfmadd213ps ymm2, ymm15, ymm12",
                "vpermq ymm7, ymm7, 0xd8", "vfmadd231ps ymm2, ymm3, ymm14", "vmovups [{to} + 32], ymm7", "vfmadd231ps ymm4, ymm3, ymm14",
                "vpcmpeqd ymm4, ymm4, ymm2", "vpand ymm4, ymm4, ymm9", "vmovmskps {same:e}, ymm4", "vpermq ymm2, ymm2, 0xd8",
                "vmovups [{to}], ymm2", "add {sums}, 128", "add {to}, 64",
                "cmp {same:e}, 0xff", "jne 4f",
                "3:", "inc {turn:e}", "cmp {turn:e}, {turns:e}", "jne 2b", "jmp 5f",
                "4:", "bts {doubts:e}, {turn:e}", "jmp 3b",
                "5:",
                sums = inout(reg) sums => _, to = inout(reg) out.as_mut_ptr() => _, turns = in(reg) out.len(), turn = out(reg) _,
                doubts = inout(reg) doubts, same = out(reg) _,
                in("ymm12") _mm256_set1_ps(-SURE), in("ymm13") _mm256_set1_ps(SURE), in("ymm14") _mm256_set1_ps(STEP), in("ymm15") _mm256_set1_ps(FINE),
                out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _,
                out("ymm7") _, out("ymm8") _, out("ymm9") _,
                options(nostack),
            );
        }
        doubts
    }

    /// For samples that aren't certain. Digital silence has only such ones, as its sums are zero, and any rounding error shows.
    struct Again<'a> {
        /// The last bytes before the packet's, as they came.
        first: &'a [u8; TURN],
        input: &'a [u8],
        stride: usize,
        lsb: bool,
        /// The last samples made, the eight bytes that begin with theirs and those before, and which eight they are.
        samples: [f32; WIDE],
        words: [u64; 3],
        n: usize,
    }

    impl Again<'_> {
        /// Eight bytes, the first two times of those before the packet's. Zeros for those after its end, whose samples
        /// nobody wants.
        #[inline(always)]
        fn word(&self, n: usize) -> u64 {
            let Some(n) = n.checked_sub(TURN / WIDE) else {
                return u64::from_le_bytes(*self.first[n * WIDE..].first_chunk().unwrap());
            };
            let bytes = self.input.get(n * WIDE * self.stride..).unwrap_or(&[]);
            if bytes.len() > (WIDE - 1) * self.stride {
                (0..WIDE).fold(0, |word, i| word >> 8 | (bytes[i * self.stride] as u64) << 56)
            } else {
                bytes.iter().step_by(self.stride).enumerate().fold(0, |word, (i, &b)| word | (b as u64) << (8 * i))
            }
        }

        /// The samples of a turn.
        #[inline(never)]
        fn make(&mut self, turn: usize, out: &mut [f32; TURN]) {
            for (i, out) in out.as_chunks_mut::<WIDE>().0.iter_mut().enumerate() {
                let n = (turn + 1) * (TURN / WIDE) + i;
                let [old, before, last] = self.words;
                let (a, b) = if n == self.n + 1 { (before, last) } else { (self.word(n - 2), self.word(n - 1)) };
                let c = self.word(n);
                // The same bytes give the same samples, and only the last three of the first word count.
                if self.n == 0 || ((a ^ old) >> 40 | b ^ before | c ^ last) != 0 {
                    let mut bytes = [0; 3 * WIDE];
                    for (to, word) in bytes.as_chunks_mut().0.iter_mut().zip([a, b, c]) {
                        *to = word.to_le_bytes();
                    }
                    if self.lsb {
                        bytes = bytes.map(u8::reverse_bits);
                    }
                    self.samples = exact(bytes.last_chunk().unwrap());
                }
                (self.words, self.n) = ([a, b, c], n);
                *out = self.samples;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference's own order, one sample after another. `last`: the bytes before, the oldest first.
    fn one_by_one(last: &mut [u8; BEFORE], bytes: impl Iterator<Item = u8>) -> Vec<f64> {
        bytes
            .map(|b| {
                let mut w = [b; 12];
                w[..BEFORE].copy_from_slice(last);
                last.copy_from_slice(&w[1..]);
                let mut sum = 0.0;
                for i in 0..6 {
                    sum += WEIGHTS[i][w[i] as usize] + WEIGHTS[11 - i][w[11 - i] as usize];
                }
                sum
            })
            .collect()
    }

    /// Bytes of many kinds: noise, music, near and digital silence, and patterns that come again.
    fn kinds(len: usize) -> Vec<Vec<u8>> {
        let mut x = 1u32;
        let mut noise = move || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            x >> 8
        };
        let mut all = vec![(0..len).map(|_| noise() as u8).collect::<Vec<_>>()];
        for level in [0.0, 1e-7, 1e-5, 1e-3, 0.1, 0.6, 3.0] {
            // A second-order modulator.
            let (mut a, mut b, mut t) = (0f64, 0f64, 0f64);
            all.push((0..len * 8).map(|_| {
                t += 1.0;
                let bit = b + noise() as f64 / 1e8 > 0.08;
                let out = if bit { 1.0 } else { -1.0 };
                a = (a + level * ((t * 0.001).sin() + (t * 0.03).sin()) / 2.0 - out).clamp(-9.0, 9.0);
                b = (b + a - out / 2.0).clamp(-9.0, 9.0);
                bit
            }).collect::<Vec<_>>().chunks(8).map(|c| c.iter().fold(0, |byte, &bit| byte << 1 | bit as u8)).collect());
        }
        for pattern in [&[0x69][..], &[0x96], &[0], &[255], &[0x55], &[0x66, 0x99], &[0x69, 0x69, 0x96], &[1, 2, 4, 8, 16, 32, 64, 128], &[0x33, 0x55, 0xcc, 0x0f, 0xf1]] {
            all.push(pattern.iter().copied().cycle().take(len).collect());
        }
        // Silence with a bit changed now and then.
        all.push((0..len).map(|_| if noise() % 50 == 0 { 0x69 ^ 1 << (noise() % 8) } else { 0x69 }).collect());
        all
    }

    #[test]
    fn all_ways_as_one_by_one() {
        let kinds = kinds(6000);
        for plain in [false, true] {
            let mut filter = Filter::new();
            if plain {
                filter.plain();
            }
            for (k, kind) in kinds.iter().enumerate() {
                for (n, lens) in [&[1][..], &[7, 0, 9], &[15, 16, 17], &[10, 11, 12, 13], &[255, 256, 257, 300], &[4096], &[5000, 3]].into_iter().enumerate() {
                    let (stride, lsb) = (1 + (n + k) % 8, (n + k / 8) % 2 == 1);
                    filter.reset();
                    let mut last = INITIAL;
                    let mut left = if lens[0] < 100 { &kind[..700] } else { &kind[..] };
                    for &len in lens.iter().cycle() {
                        if left.is_empty() {
                            break;
                        }
                        let packet;
                        (packet, left) = left.split_at(len.min(left.len()));
                        // Other channels in between, but none behind the last byte.
                        let mut bytes = vec![0xa5; (packet.len() * stride).saturating_sub(stride - 1)];
                        for (to, &b) in bytes.iter_mut().step_by(stride).zip(packet) {
                            *to = if lsb { b.reverse_bits() } else { b };
                        }
                        let expected = one_by_one(&mut last, packet.iter().copied());
                        let (mut got, mut double) = (vec![0f32; expected.len()], vec![0f64; expected.len()]);
                        let before = filter.before;
                        filter.run(&bytes, stride, lsb, &mut double);
                        filter.before = before;
                        filter.run(&bytes, stride, lsb, &mut got);
                        let near = expected.iter().zip(&double).all(|(a, b)| (a - b).abs() < 1.5e-14);
                        assert!(near && got.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| (*v as f32).to_bits())), "kind {k}, {len} bytes, stride {stride}, lsb {lsb}, plain {plain}");
                    }
                }
            }
        }
    }

    /// Why a sample is right when what is `SURE` less and what is `SURE` more round to the same float: no bytes
    /// whatever make the vectors' sum differ more from the reference's.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sums_are_as_near_as_said() {
        use x86::{DOUBLE, FINE, MIDDLE, ROWS, STEP, SURE, UNIT};
        let (step, fine, sure) = (STEP as f64, FINE as f64, SURE as f64);
        for (lsb, rows) in ROWS.iter().enumerate() {
            // The most that twelve bytes can add up to, of the weights, of both parts and of what these leave out.
            let (mut whole, mut upper, mut lower, mut left) = (0.0, 0, 0, 0.0);
            for i in 0..12 {
                let (mut w, mut u, mut l, mut e) = (0f64, 0, 0, 0f64);
                for byte in 0..=255u8 {
                    let weight = WEIGHTS[11 - i][if lsb == 1 { byte.reverse_bits() } else { byte } as usize];
                    let [low, high] = rows.0[i / 4][byte as usize][i % 4];
                    w = w.max(weight.abs());
                    u = u.max(high.unsigned_abs() as u64);
                    l = l.max(low.unsigned_abs() as u64);
                    // All of this is exact: the products have at most 48 bits, and the differences are small.
                    e = e.max((weight - high as f64 * step - low as f64 * fine).abs());
                }
                (whole, upper, lower, left) = (whole + w, upper + u, lower + l, left + e);
            }
            // Those for `f64`: half a unit for each weight, and never as far as where their lowest bit is another.
            let off = (0..12).map(|i| {
                let of = |byte: u8| DOUBLE[lsb].0[i / 4][byte as usize][i % 4] - if i == 0 { MIDDLE.to_bits() as i64 } else { 0 };
                (0..=255u8).map(|byte| (of(byte) as f64 * UNIT - WEIGHTS[11 - i][if lsb == 1 { byte.reverse_bits() } else { byte } as usize]).abs()).fold(0.0, f64::max)
            });
            assert!(off.sum::<f64>() <= 6.0 * UNIT && whole + 6.0 * UNIT < 2.0);
            // The upper sum is a float as it is. The lower one doesn't overflow.
            assert!(upper <= 1 << 24 && lower < 1 << 31, "{upper} {lower}");
            // The reference rounds eleven times, sums that are less than 2.
            assert!(whole < 2.0, "{whole}");
            let reference = 11.0 * 2f64.powi(-53);
            // The lower sum has up to 31 bits, 7 more than a float.
            let as_float = 64.0 * fine;
            // It is less than 2^-21 then, and rounded once more when `SURE` is added.
            assert!((lower as f64 + 64.0) * fine + sure < 2f64.powi(-21));
            let with_sure = 2f64.powi(-46);
            assert!(left + reference + as_float + with_sure < sure, "{left:e}");
        }
    }
}
