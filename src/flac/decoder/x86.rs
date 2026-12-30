// Vector kernels for the decoder on x86-64. The arithmetic is that of FLAC__lpc_restore_signal
// and FLAC__lpc_restore_signal_wide in src/libFLAC/lpc.c; the method is not libFLAC's.
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! Hand-written vector code for undoing linear prediction, two or four channels at a time:
//! AVX2, with loops of their own for Intel's processors ([`short_loop`], and [`double_loop`] with FMA), and AVX-512 for one case
//! that AVX2 has too few registers for.
//!
//! # Why several channels
//!
//! Each sample is `residual + (sum of coefficient * earlier sample) >> shift`, and the newest
//! of those earlier samples is the one just computed. However the sum is arranged, a sample
//! cannot be finished sooner than a multiply, two additions and a shift after the one before
//! it: six cycles. The scalar loops in `restore.rs` already run close to that. A vector
//! register does not make the chain shorter, but the channels of a frame are separate chains,
//! and one vector instruction can advance two of them: one channel lives in the low half of
//! each 256-bit register and another in the high half. A second pair of channels in a second
//! set of registers fills cycles that the first pair spends waiting. On the processor this was
//! written on (a Zen 4), a pair takes about as long as one channel does in the scalar code,
//! and four channels take about a third longer than a pair while the sums fit in the
//! registers.
//!
//! # The transposed form
//!
//! The usual way keeps the last `order` samples and forms their dot product with the
//! coefficients for every sample. Here the sums are kept instead. `acc[m]` is what is known
//! so far of the sum for the sample `m` places ahead, and when a sample `x` is known it is
//! multiplied by every coefficient at once and each product is added to the sum of the later
//! sample it belongs to:
//!
//! ```text
//! acc[m + 1 + j] += coefficient[j] * x        for every j, x being the sample at place m
//! ```
//!
//! Only the product with `coefficient[0]` is in the chain from one sample to the next, and it
//! is done on its own; the other products have a sample period or more to arrive. The samples
//! are taken in blocks (four at a time with 32-bit sums, two with 64-bit sums), so that the
//! sums stay put in their registers while a block is worked through and move along by a whole
//! register at its end. That needs the coefficients laid out once for each place in the block
//! (`taps`).
//!
//! The sums are the same sums of the same products as in the scalar code, taken in a different
//! order, and wrapping addition does not care about order, so the results are identical for
//! any input, including damaged streams whose values overflow.
//!
//! # Safety
//!
//! Every function here that uses AVX2 is marked `#[target_feature(enable = "avx2")]`. The
//! only callers are the copy of the frame decoder that is itself compiled with AVX2 enabled
//! (and reached only after `is_x86_feature_detected!` said so) and the tests, which ask the
//! processor first. Memory is touched only through slices and fixed-size array references.
//! There are five `unsafe` blocks outside the tests: the unaligned load and the unaligned
//! store of four `i32`s through such a reference; the calls of the AVX-512 loop and of
//! [`double_loop`], which are made only after the processor has been asked for AVX-512F and
//! AVX-512BW, or FMA; and the assembly of the latter, whose places are those of four slices.

use std::arch::x86_64::*;

use super::super::cores::slow_vpmulld;
use super::restore;

/// Loads four samples.
#[inline(always)]
fn load4(v: &[i32; 4]) -> __m128i {
    // SAFETY: `v` is a valid reference to 16 readable bytes, the load is unaligned, and SSE2
    // is part of the x86-64 baseline.
    unsafe { _mm_loadu_si128(v.as_ptr().cast()) }
}

/// Stores four samples.
#[inline(always)]
fn store4(v: &mut [i32; 4], x: __m128i) {
    // SAFETY: `v` is a valid exclusive reference to 16 writable bytes, the store is
    // unaligned, and SSE2 is part of the x86-64 baseline.
    unsafe { _mm_storeu_si128(v.as_mut_ptr().cast(), x) }
}

/// The four values of `values` from `at` on, or zeros if there are not four.
#[inline(always)]
fn four_at(values: &[i32], at: usize) -> __m128i {
    match values.get(at..).and_then(|tail| tail.first_chunk::<4>()) {
        Some(four) => load4(four),
        None => load4(&[0; 4]),
    }
}

/// The largest predictor order.
const MAX_ORDER: usize = 32;

/// One channel whose prediction is to be undone: `data` starts with one warm-up sample per
/// coefficient, followed by the residual.
pub(super) struct Channel<'a> {
    pub data: &'a mut [i32],
    pub coefficients: &'a [i32],
    pub shift: u32,
}

/// The plain loop over `data[from..to]` with 32-bit arithmetic.
#[inline(always)]
fn plain_narrow(data: &mut [i32], coefficients: &[i32], shift: u32, from: usize, to: usize) {
    let order = coefficients.len();
    if from < order || to > data.len() {
        return;
    }
    for i in from..to {
        let mut sum = 0i32;
        for (&c, &h) in coefficients.iter().zip(data[i - order..i].iter().rev()) {
            sum = sum.wrapping_add(c.wrapping_mul(h));
        }
        data[i] = data[i].wrapping_add(sum >> shift);
    }
}

/// The plain loop over `data[from..to]` with 64-bit arithmetic.
#[inline(always)]
fn plain_wide(data: &mut [i32], coefficients: &[i32], shift: u32, from: usize, to: usize) {
    let order = coefficients.len();
    if from < order || to > data.len() {
        return;
    }
    for i in from..to {
        let mut sum = 0i64;
        for (&c, &h) in coefficients.iter().zip(data[i - order..i].iter().rev()) {
            sum = sum.wrapping_add(i64::from(c).wrapping_mul(i64::from(h)));
        }
        data[i] = i64::from(data[i]).wrapping_add(sum >> shift) as i32;
    }
}

/// Where the coefficients sit in [`Start::taps`]: coefficient `j` is at `TAPS_ORIGIN + j`.
const TAPS_ORIGIN: usize = 4;

/// What a vector loop needs to start one channel at sample `from`. `T` is the type of the
/// sums, `i32` or `i64`.
struct Start<T> {
    /// The first coefficient: the one in the chain from sample to sample.
    first: i32,
    /// The other coefficients, coefficient `j` at `TAPS_ORIGIN + j`, among zeros.
    taps: [i32; TAPS_ORIGIN + MAX_ORDER + 4],
    /// `acc[m]`: the terms of the sum for sample `from + m` that involve only samples before
    /// `from`. So `acc[0]` is the complete sum for sample `from`.
    acc: [T; MAX_ORDER + 4],
    shift: u32,
}

macro_rules! start_from_history {
    ($ty:ty) => {
        impl Start<$ty> {
            /// `data[from - order..from]` must hold finished samples.
            fn new(data: &[i32], from: usize, coefficients: &[i32], shift: u32) -> Self {
                let order = coefficients.len().min(MAX_ORDER);
                let mut start = Start {
                    first: coefficients.first().copied().unwrap_or(0),
                    taps: [0; TAPS_ORIGIN + MAX_ORDER + 4],
                    acc: [0; MAX_ORDER + 4],
                    shift,
                };
                let Some(history) = from.checked_sub(order).and_then(|begin| data.get(begin..from)) else {
                    return start;
                };
                for j in 1..order {
                    start.taps[TAPS_ORIGIN + j] = coefficients[j];
                }
                // Term j of the sum for sample `from + m` is coefficient j times sample
                // `from + m - 1 - j`, which is history[order + m - 1 - j] when j is m or more.
                for m in 0..order {
                    let mut acc: $ty = 0;
                    for j in m..order {
                        acc = acc.wrapping_add(
                            <$ty>::from(coefficients[j]).wrapping_mul(<$ty>::from(history[order + m - 1 - j])),
                        );
                    }
                    start.acc[m] = acc;
                }
                start
            }
        }
    };
}
start_from_history!(i32);
start_from_history!(i64);

/// The samples of every channel from `from` on, in fours, and how many fours all of them have.
#[inline(always)]
fn in_fours<'a, 'c, const P: usize>(
    channels: &'a mut [[Channel<'c>; 2]; P],
    from: usize,
) -> ([[&'a mut [[i32; 4]]; 2]; P], usize) {
    let fours = channels
        .each_mut()
        .map(|pair| pair.each_mut().map(|channel| channel.data.get_mut(from..).unwrap_or_default().as_chunks_mut::<4>().0));
    let count = fours.iter().flatten().map(|channel| channel.len()).min().unwrap_or(0);
    // Cut here, no place in the loops need be checked.
    (fours.map(|pair| pair.map(|channel| &mut channel[..count])), count)
}

/// The vector loop for `P` pairs of channels with 32-bit sums. `R` registers for each pair
/// hold the sums of the next `4 * R` samples, of which a block of four touches those up to
/// `order + 3` places ahead: the orders may be up to `4 * R - 4`. Works on every channel
/// from `from` on in fours and returns the index it stopped at.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn narrow_loop<const P: usize, const R: usize>(
    channels: &mut [[Channel<'_>; 2]; P],
    from: usize,
    starts: &[[Start<i32>; 2]; P],
) -> usize {
    let zero = _mm256_setzero_si256();
    // Element 0 of each half is the one that counts in `first`, `shift` and `sum`.
    let mut first = [zero; P];
    let mut shift = [zero; P];
    let mut sum = [zero; P];
    let mut acc = [[zero; R]; P];
    // taps[p][s][k]: what the sample at place s of a block is multiplied by for the sums in
    // register k. Element e of register k is the sum 4k + e places from the block's start, so
    // it takes coefficient 4k + e - s - 1; the first coefficient is left out (its slot is 0).
    let mut taps = [[[zero; R]; 4]; P];
    for p in 0..P {
        let [a, b] = &starts[p];
        first[p] = _mm256_setr_epi32(a.first, 0, 0, 0, b.first, 0, 0, 0);
        shift[p] = _mm256_setr_epi32(a.shift as i32, 0, 0, 0, b.shift as i32, 0, 0, 0);
        sum[p] = _mm256_setr_epi32(a.acc[0], 0, 0, 0, b.acc[0], 0, 0, 0);
        for k in 0..R {
            acc[p][k] = _mm256_set_m128i(four_at(&b.acc, 4 * k), four_at(&a.acc, 4 * k));
            for s in 0..4 {
                let at = TAPS_ORIGIN + 4 * k - s - 1;
                taps[p][s][k] = _mm256_set_m128i(four_at(&b.taps, at), four_at(&a.taps, at));
            }
        }
    }

    let (fours, count) = in_fours(channels, from);
    for block in 0..count {
        let mut residual = [zero; P];
        for p in 0..P {
            residual[p] = _mm256_set_m128i(load4(&fours[p][1][block]), load4(&fours[p][0][block]));
        }
        // The block's samples as they are found: element 0 of each half is one of them.
        let mut samples = [[zero; 4]; P];
        // One sample of every channel: the one at place `$s` of the block. (A macro, used
        // four times, because the compiler does not always unroll a loop this large, and
        // everything here depends on the sums staying in registers.)
        macro_rules! step {
            ($s:literal, $residual:expr, $gathered:expr) => {
                for p in 0..P {
                    // The sample's residual and its sum, both in element 0 of each half.
                    let x = _mm256_add_epi32($residual(residual[p]), _mm256_srav_epi32(sum[p], shift[p]));
                    // The chain: the next sample's sum is what has been gathered for it so
                    // far plus the newest sample times the first coefficient. (The low 32
                    // bits of the 64-bit product are the wrapping product.)
                    sum[p] = _mm256_add_epi32($gathered(&acc[p]), _mm256_mul_epu32(x, first[p]));
                    // Off the chain: the newest sample times every other coefficient, each
                    // product added to the sum of the sample it belongs to. The last two
                    // samples of a block reach nothing in the first register.
                    let newest = _mm256_shuffle_epi32::<0>(x);
                    for k in $s / 2..R {
                        acc[p][k] = _mm256_add_epi32(acc[p][k], _mm256_mullo_epi32(newest, taps[p][$s][k]));
                    }
                    samples[p][$s] = x;
                }
            };
        }
        // Two samples side by side in elements 0 and 1, to free a register.
        macro_rules! join {
            ($first:literal, $second:literal) => {
                for p in 0..P {
                    samples[p][$first] = _mm256_unpacklo_epi32(samples[p][$first], samples[p][$second]);
                }
            };
        }
        step!(0, |r| r, |acc: &[__m256i; R]| _mm256_srli_si256::<4>(acc[0]));
        step!(1, |r| _mm256_srli_si256::<4>(r), |acc: &[__m256i; R]| _mm256_srli_si256::<8>(acc[0]));
        join!(0, 1);
        step!(2, |r| _mm256_srli_si256::<8>(r), |acc: &[__m256i; R]| _mm256_srli_si256::<12>(acc[0]));
        step!(3, |r| _mm256_srli_si256::<12>(r), |acc: &[__m256i; R]| acc[1]);
        join!(2, 3);
        for p in 0..P {
            let out = _mm256_unpacklo_epi64(samples[p][0], samples[p][2]);
            store4(&mut fours[p][0][block], _mm256_castsi256_si128(out));
            store4(&mut fours[p][1][block], _mm256_extracti128_si256::<1>(out));
            // The next block's sums are one register along.
            let sums = acc[p];
            acc[p] = std::array::from_fn(|k| if k + 1 < R { sums[k + 1] } else { zero });
        }
    }
    from + 4 * count
}

/// The vector loop for `P` pairs of channels with 64-bit sums. A register holds two sums of
/// each channel, and the samples are taken in blocks of two: the orders may be up to
/// `2 * R - 2`. The shifts must be at most 32.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn wide_loop<const P: usize, const R: usize>(
    channels: &mut [[Channel<'_>; 2]; P],
    from: usize,
    starts: &[[Start<i64>; 2]; P],
) -> usize {
    let zero = _mm256_setzero_si256();
    // The signed multiply reads the low half of each 64-bit element, so a coefficient needs
    // no sign extension. Element 0 of each half is the one that counts in `first`, `shift`
    // and `sum`.
    let mut first = [zero; P];
    let mut shift = [zero; P];
    let mut sum = [zero; P];
    let mut acc = [[zero; R]; P];
    // taps[p][s][k] as in the 32-bit loop, with two sums to a register: element e of register
    // k takes coefficient 2k + e - s - 1.
    let mut taps = [[[zero; R]; 2]; P];
    for p in 0..P {
        let [a, b] = &starts[p];
        first[p] = _mm256_setr_epi32(a.first, 0, 0, 0, b.first, 0, 0, 0);
        shift[p] = _mm256_setr_epi64x(i64::from(a.shift), 0, i64::from(b.shift), 0);
        sum[p] = _mm256_setr_epi64x(a.acc[0], 0, b.acc[0], 0);
        for k in 0..R {
            acc[p][k] = _mm256_setr_epi64x(a.acc[2 * k], a.acc[2 * k + 1], b.acc[2 * k], b.acc[2 * k + 1]);
            for s in 0..2 {
                let at = TAPS_ORIGIN + 2 * k - s - 1;
                taps[p][s][k] =
                    _mm256_setr_epi32(a.taps[at], 0, a.taps[at + 1], 0, b.taps[at], 0, b.taps[at + 1], 0);
            }
        }
    }

    let (fours, count) = in_fours(channels, from);
    for block in 0..count {
        let mut residual = [zero; P];
        for p in 0..P {
            residual[p] = _mm256_set_m128i(load4(&fours[p][1][block]), load4(&fours[p][0][block]));
        }
        // The four samples as they are found: element 0 of each half is one of them.
        let mut samples = [[zero; 4]; P];
        // One sample of every channel: sample `$index` of the four, at place `$s` of its
        // block of two. (A macro for the same reason as in the 32-bit loop.)
        macro_rules! step {
            ($index:literal, $s:literal, $residual:expr, $gathered:expr) => {
                for p in 0..P {
                    // The sample is the residual plus the low 32 bits of the shifted sum.
                    // With a shift of at most 32 those bits all come from the sum itself, so
                    // a logical shift gives them as well as an arithmetic one would. Only
                    // element 0 of each half means anything; the multiplies below read
                    // nothing above it.
                    let x = _mm256_add_epi32($residual(residual[p]), _mm256_srlv_epi64(sum[p], shift[p]));
                    sum[p] = _mm256_add_epi64($gathered(&acc[p]), _mm256_mul_epi32(x, first[p]));
                    // Nothing reaches the first register: its two sums are this block's own.
                    let newest = _mm256_shuffle_epi32::<0>(x);
                    for k in 1..R {
                        acc[p][k] = _mm256_add_epi64(acc[p][k], _mm256_mul_epi32(newest, taps[p][$s][k]));
                    }
                    samples[p][$index] = x;
                }
            };
        }
        // The next block's sums are one register along.
        macro_rules! next_block {
            () => {
                for p in 0..P {
                    let sums = acc[p];
                    acc[p] = std::array::from_fn(|k| if k + 1 < R { sums[k + 1] } else { zero });
                }
            };
        }
        // Two samples side by side in elements 0 and 1, to free a register.
        macro_rules! join {
            ($first:literal, $second:literal) => {
                for p in 0..P {
                    samples[p][$first] = _mm256_unpacklo_epi32(samples[p][$first], samples[p][$second]);
                }
            };
        }
        step!(0, 0, |r| r, |acc: &[__m256i; R]| _mm256_srli_si256::<8>(acc[0]));
        step!(1, 1, |r| _mm256_srli_si256::<4>(r), |acc: &[__m256i; R]| acc[1]);
        next_block!();
        join!(0, 1);
        step!(2, 0, |r| _mm256_srli_si256::<8>(r), |acc: &[__m256i; R]| _mm256_srli_si256::<8>(acc[0]));
        step!(3, 1, |r| _mm256_srli_si256::<12>(r), |acc: &[__m256i; R]| acc[1]);
        next_block!();
        join!(2, 3);
        for p in 0..P {
            let out = _mm256_unpacklo_epi64(samples[p][0], samples[p][2]);
            store4(&mut fours[p][0][block], _mm256_castsi256_si128(out));
            store4(&mut fours[p][1][block], _mm256_extracti128_si256::<1>(out));
        }
    }
    from + 4 * count
}

/// Whether [`short_loop`] takes a channel from sample `from` on: the coefficients and the samples they meet first fit in 16
/// bits, and no sum of products can leave 32.
fn is_short(channel: &Channel<'_>, from: usize) -> bool {
    let history = from.checked_sub(channel.coefficients.len()).and_then(|begin| channel.data.get(begin..from));
    channel.coefficients.iter().all(|&c| i16::try_from(c).is_ok())
        && channel.coefficients.iter().map(|c| c.unsigned_abs()).sum::<u32>() < 1 << 16
        && history.is_some_and(|history| history.iter().all(|&x| i16::try_from(x).is_ok()))
}

/// [`narrow_loop`] for Intel's processors, on which its multiplications take two steps each and its shifts three, for samples of
/// 16 bits: two of them share a multiplication (`vpmaddwd`). It stops before the first four samples of which one needs more
/// bits, as those of a side channel may, and gives where that is. [`is_short`] says which channels it takes.
///
/// Two products of each sample are made on their own, in 64 bits, as they are wanted sooner than the pair is complete: that with
/// the first coefficient for the next sample, and with the second for the one after. All sums have 2^31 added. That makes them
/// positive, so that a 64-bit shift does, which is one step, and is taken off again from the residual.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn short_loop<const P: usize, const R: usize>(channels: &mut [[Channel<'_>; 2]; P], from: usize, starts: &[[Start<i32>; 2]; P]) -> usize {
    let zero = _mm256_setzero_si256();
    let half = _mm256_set1_epi32(i32::MIN);
    // As in `narrow_loop`, element 0 of each half is the one that counts in `first`, `second`, `shift` and `sum`; its upper
    // neighbour in `sum` is zero.
    let mut first = [zero; P];
    let mut second = [zero; P];
    let mut shift = [zero; P];
    let mut less = [zero; P];
    let mut sum = [zero; P];
    let mut acc = [[zero; R]; P];
    // What a pair of samples is multiplied by for the sums in register k, the earlier one's coefficients in the low halves:
    // `near` for the first two samples of a block, `far` for the last two.
    let mut near = [[zero; R]; P];
    let mut far = [[zero; R]; P];
    // Coefficients `$low..` and `$high..` in the halves of four elements.
    macro_rules! pairs {
        ($start:expr, $low:expr, $high:expr) => {
            _mm_blend_epi16::<0xaa>(four_at(&$start.taps, $low), _mm_slli_epi32::<16>(four_at(&$start.taps, $high)))
        };
    }
    for p in 0..P {
        let [a, b] = &starts[p];
        first[p] = _mm256_setr_epi32(a.first, 0, 0, 0, b.first, 0, 0, 0);
        second[p] = _mm256_setr_epi32(a.taps[TAPS_ORIGIN + 1], 0, 0, 0, b.taps[TAPS_ORIGIN + 1], 0, 0, 0);
        shift[p] = _mm256_setr_epi64x(i64::from(a.shift), 0, i64::from(b.shift), 0);
        less[p] = _mm256_set_m128i(_mm_set1_epi32(i32::MIN >> b.shift), _mm_set1_epi32(i32::MIN >> a.shift));
        for k in 0..R {
            acc[p][k] = _mm256_xor_si256(half, _mm256_set_m128i(four_at(&b.acc, 4 * k), four_at(&a.acc, 4 * k)));
            let at = TAPS_ORIGIN + 4 * k;
            near[p][k] = _mm256_set_m128i(pairs!(b, at - 1, at - 2), pairs!(a, at - 1, at - 2));
            if k > 0 {
                far[p][k] = _mm256_set_m128i(pairs!(b, at - 3, at - 4), pairs!(a, at - 3, at - 4));
            }
        }
        // `second` sees to these.
        near[p][0] = _mm256_blend_epi16::<0x10>(near[p][0], zero);
        far[p][1] = _mm256_blend_epi16::<0x01>(far[p][1], zero);
        sum[p] = _mm256_blend_epi32::<0b1110_1110>(acc[p][0], zero);
    }

    // Element 1 of each half, with zeros above it. (A shift would take a multiplication's place.)
    let one = std::hint::black_box(_mm256_broadcastsi128_si256(_mm_setr_epi8(4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)));

    let (fours, count) = in_fours(channels, from);
    for block in 0..count {
        let mut residual = [zero; P];
        for p in 0..P {
            residual[p] = _mm256_add_epi32(less[p], _mm256_set_m128i(load4(&fours[p][1][block]), load4(&fours[p][0][block])));
        }
        let mut samples = [[zero; 4]; P];
        let mut early = [zero; P];
        // The sample at place `$s`; then the next one's sum from what is gathered for it, `$gathered`. The sample takes the place
        // of its residual, and the next residual is moved to the front.
        macro_rules! step {
            ($s:literal, $p:ident, $gathered:expr) => {
                let x = _mm256_add_epi32(residual[$p], _mm256_srlv_epi64(sum[$p], shift[$p]));
                sum[$p] = _mm256_add_epi64($gathered, _mm256_mul_epi32(x, first[$p]));
                residual[$p] = _mm256_alignr_epi8::<4>(x, residual[$p]);
                samples[$p][$s] = x;
            };
        }
        for p in 0..P {
            step!(0, p, _mm256_shuffle_epi8(acc[p][0], one));
            early[p] = _mm256_add_epi64(_mm256_unpackhi_epi32(acc[p][0], zero), _mm256_mul_epi32(samples[p][0], second[p]));
        }
        for p in 0..P {
            step!(1, p, early[p]);
            let pair = _mm256_shuffle_epi32::<0>(_mm256_unpacklo_epi16(samples[p][0], samples[p][1]));
            for k in 0..R {
                acc[p][k] = _mm256_add_epi32(acc[p][k], _mm256_madd_epi16(pair, near[p][k]));
            }
        }
        for p in 0..P {
            step!(2, p, _mm256_srli_si256::<12>(acc[p][0]));
            early[p] = _mm256_add_epi64(_mm256_blend_epi32::<0b1110_1110>(acc[p][1], zero), _mm256_mul_epi32(samples[p][2], second[p]));
        }
        for p in 0..P {
            step!(3, p, early[p]);
            let pair = _mm256_shuffle_epi32::<0>(_mm256_unpacklo_epi16(samples[p][2], samples[p][3]));
            // The next block's sums are one register along.
            for k in 1..R {
                acc[p][k - 1] = _mm256_add_epi32(acc[p][k], _mm256_madd_epi16(pair, far[p][k]));
            }
            acc[p][R - 1] = half;
        }
        let mut beyond = zero;
        for p in 0..P {
            beyond = _mm256_or_si256(beyond, _mm256_add_epi32(residual[p], _mm256_set1_epi32(0x8000)));
        }
        if _mm256_testz_si256(beyond, _mm256_set1_epi32(!0xffff)) == 0 {
            return from + 4 * block;
        }
        for p in 0..P {
            store4(&mut fours[p][0][block], _mm256_castsi256_si128(residual[p]));
            store4(&mut fours[p][1][block], _mm256_extracti128_si256::<1>(residual[p]));
        }
    }
    from + 4 * count
}

/// Whether [`double_loop`] takes a channel: no sum of products can leave the bits a double is exact in, whatever the samples, and
/// the shift reaches none of those above.
fn is_exact_in_doubles(channel: &Channel<'_>) -> bool {
    channel.shift <= 19 && channel.coefficients.iter().map(|&c| u64::from(c.unsigned_abs())).sum::<u64>() <= 1 << 19
}

/// What [`double_loop`] needs of a pair of channels, each with a half of every register.
#[repr(C, align(32))]
struct DoublePair {
    /// The first coefficient and the shift, in element 0 of each half.
    first: [i32; 8],
    shift: [i64; 4],
    /// The sums, two of each channel to a register, with 2^52 + 2^51 added.
    acc: [[f64; 4]; DOUBLE_REGISTERS],
    /// `taps[k][s]`: what the sample at place s of a block is multiplied by for the sums in register k. Element e of that takes
    /// coefficient 2k + e - s - 1; the first coefficient is left out.
    taps: [[[f64; 4]; 4]; DOUBLE_REGISTERS],
}

/// The sums a block of four samples touches with the highest order, in twos.
const DOUBLE_REGISTERS: usize = MAX_ORDER / 2 + 2;
/// Added to every sum: a double's lowest bits are then the sum as a whole number.
const NOUGHT: f64 = (3u64 << 51) as f64;

impl DoublePair {
    /// For orders up to `order`.
    fn new([a, b]: &[Start<i64>; 2], order: usize) -> DoublePair {
        let mut new = DoublePair {
            first: [a.first, 0, 0, 0, b.first, 0, 0, 0],
            shift: [i64::from(a.shift), 0, i64::from(b.shift), 0],
            acc: [[NOUGHT; 4]; DOUBLE_REGISTERS],
            taps: [[[0.0; 4]; 4]; DOUBLE_REGISTERS],
        };
        for k in 0..DOUBLE_REGISTERS.min(order / 2 + 3) {
            for (half, of) in [a, b].into_iter().enumerate() {
                for e in 0..2 {
                    new.acc[k][2 * half + e] = of.acc[2 * k + e] as f64 + NOUGHT;
                    for s in 0..4 {
                        let tap = (TAPS_ORIGIN + 2 * k + e).checked_sub(s + 1).and_then(|at| of.taps.get(at));
                        new.taps[k][s][2 * half + e] = f64::from(tap.copied().unwrap_or(0));
                    }
                }
            }
        }
        new
    }
}

/// The next sample of the pair at `$st` in element 0 of ymm8's halves, and the product with the first coefficient, which the sum
/// after it begins with. The sample takes the place of its residual, and the next residual is moved to the front. Then the
/// sample's bits as those of a double, 2^52 + 2^31 too large.
macro_rules! double_sample {
    ($st:literal, $sum:literal, $residual:literal) => {
        concat!(
            "vpsrlvq ymm8, ", $sum, ", [{", $st, "} + 32]\n",
            "vpaddd ymm8, ymm8, ", $residual, "\n",
            "vpalignr ", $residual, ", ymm8, ", $residual, ", 4\n",
            "vpmuldq ", $sum, ", ymm8, [{", $st, "}]\n",
            "vpshufb ymm8, ymm8, ymm14\n",
            "vpxor ymm8, ymm8, ymm15\n",
        )
    };
}
/// A block of four samples of the pair at `$st`, in four pieces, which take turns with those of another pair: `$sum`, `$residual`
/// and four registers for the samples as doubles are the pair's own, ymm8 and ymm9 anyone's.
macro_rules! double_piece {
    (0, $st:literal, $sum:literal, $residual:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            double_sample!($st, $sum, $residual),
            "vpermilpd ymm9, [{", $st, "} + 64], 15\n",
            "vpaddq ", $sum, ", ", $sum, ", ymm9\n",
            "vsubpd ", $d0, ", ymm8, ymm15\n",
            // {d3} has register 1 of the sums for now.
            "vmovapd ", $d3, ", [{", $st, "} + 640 + 128]\n",
            "vfmadd213pd ", $d3, ", ", $d0, ", [{", $st, "} + 64 + 32]\n",
        )
    };
    (1, $st:literal, $sum:literal, $residual:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            double_sample!($st, $sum, $residual),
            "vpaddq ", $sum, ", ", $sum, ", ", $d3, "\n",
            "vsubpd ", $d1, ", ymm8, ymm15\n",
            "vfmadd231pd ", $d3, ", ", $d1, ", [{", $st, "} + 640 + 128 + 32]\n",
        )
    };
    (2, $st:literal, $sum:literal, $residual:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            double_sample!($st, $sum, $residual),
            "vpermilpd ymm9, ", $d3, ", 15\n",
            "vpaddq ", $sum, ", ", $sum, ", ymm9\n",
            "vsubpd ", $d2, ", ymm8, ymm15\n",
        )
    };
    (3, $st:literal, $sum:literal, $residual:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            double_sample!($st, $sum, $residual),
            "vmovapd ymm9, [{", $st, "} + 640 + 256]\n",
            "vfmadd213pd ymm9, ", $d0, ", [{", $st, "} + 64 + 64]\n",
            "vfmadd231pd ymm9, ", $d1, ", [{", $st, "} + 640 + 256 + 32]\n",
            "vfmadd231pd ymm9, ", $d2, ", [{", $st, "} + 640 + 256 + 64]\n",
            "vpaddq ", $sum, ", ", $sum, ", ymm9\n",
            "vsubpd ", $d3, ", ymm8, ymm15\n",
            "vfmadd231pd ymm9, ", $d3, ", [{", $st, "} + 640 + 256 + 96]\n",
            "vmovapd [{", $st, "} + 64], ymm9\n",
        )
    };
}
/// The products of a pair's four samples for the sums in register `$k`, which become the next block's register `$k - 2`.
macro_rules! double_far {
    ($k:literal, $st:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            "vmovapd ymm8, [{", $st, "} + 640 + 128*", $k, "]\n",
            "vfmadd213pd ymm8, ", $d0, ", [{", $st, "} + 64 + 32*", $k, "]\n",
            "vfmadd231pd ymm8, ", $d1, ", [{", $st, "} + 640 + 128*", $k, " + 32]\n",
            "vfmadd231pd ymm8, ", $d2, ", [{", $st, "} + 640 + 128*", $k, " + 64]\n",
            "vfmadd231pd ymm8, ", $d3, ", [{", $st, "} + 640 + 128*", $k, " + 96]\n",
            "vmovapd [{", $st, "} + 32*", $k, "], ymm8\n",
        )
    };
    // The last register, which the first two samples don't reach.
    (last $k:literal, $st:literal, $d0:literal, $d1:literal, $d2:literal, $d3:literal) => {
        concat!(
            "vmovapd ymm8, [{", $st, "} + 640 + 128*", $k, " + 64]\n",
            "vfmadd213pd ymm8, ", $d2, ", [{", $st, "} + 64 + 32*", $k, "]\n",
            "vfmadd231pd ymm8, ", $d3, ", [{", $st, "} + 640 + 128*", $k, " + 96]\n",
            "vmovapd [{", $st, "} + 32*", $k, "], ymm8\n",
        )
    };
}
/// [`double_loop`]'s loop for the sums up to register `$last`.
macro_rules! double_blocks {
    ($pairs:ident, $data:ident, $count:ident; $($k:literal)*; $last:literal) => {{
        // SAFETY: `$data` are places in four slices with room for `$count` times four samples from there on, and `$pairs` has what
        // is read and written of it: registers up to `$last` are fewer than DOUBLE_REGISTERS. AVX2 and FMA are there.
        unsafe {
            std::arch::asm!(
                "vpermilpd ymm12, [{s} + 64], 10",
                "vpermilpd ymm13, [{t} + 64], 10",
                ".p2align 5",
                "2:",
                "vmovdqu xmm10, [{a} + {i}]",
                "vinserti128 ymm10, ymm10, [{b} + {i}], 1",
                "vmovdqu xmm11, [{c} + {i}]",
                "vinserti128 ymm11, ymm11, [{d} + {i}], 1",
                double_piece!(0, "s", "ymm12", "ymm10", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_piece!(0, "t", "ymm13", "ymm11", "ymm4", "ymm5", "ymm6", "ymm7"),
                double_piece!(1, "s", "ymm12", "ymm10", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_piece!(1, "t", "ymm13", "ymm11", "ymm4", "ymm5", "ymm6", "ymm7"),
                double_piece!(2, "s", "ymm12", "ymm10", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_piece!(2, "t", "ymm13", "ymm11", "ymm4", "ymm5", "ymm6", "ymm7"),
                double_piece!(3, "s", "ymm12", "ymm10", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_piece!(3, "t", "ymm13", "ymm11", "ymm4", "ymm5", "ymm6", "ymm7"),
                "vmovdqu [{a} + {i}], xmm10",
                "vextracti128 [{b} + {i}], ymm10, 1",
                "vmovdqu [{c} + {i}], xmm11",
                "vextracti128 [{d} + {i}], ymm11, 1",
                $(double_far!($k, "s", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_far!($k, "t", "ymm4", "ymm5", "ymm6", "ymm7"),)*
                double_far!(last $last, "s", "ymm0", "ymm1", "ymm2", "ymm3"),
                double_far!(last $last, "t", "ymm4", "ymm5", "ymm6", "ymm7"),
                "add {i}, 16",
                "cmp {i}, {end}",
                "jb 2b",
                s = in(reg) &mut $pairs[0],
                t = in(reg) &mut $pairs[1],
                a = in(reg) $data[0],
                b = in(reg) $data[1],
                c = in(reg) $data[2],
                d = in(reg) $data[3],
                i = inout(reg) 0usize => _,
                end = in(reg) 16 * $count,
                out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
                out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm12") _, out("ymm13") _,
                // Element 0 of each half twice, each as the low half of an element of 64 bits.
                in("ymm14") _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, -1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1)),
                in("ymm15") _mm256_set1_pd(((1u64 << 52) + (1 << 31)) as f64),
                options(nostack),
            );
        }
    }};
}

/// [`wide_loop`] for two pairs on Intel's processors without AVX-512, of which many multiply whole numbers on one port and doubles
/// on two. The products off the chain from sample to sample are of doubles, fused with their additions, and exact
/// ([`is_exact_in_doubles`]); that on the chain is a whole number, added to the bits of the double.
///
/// The samples are taken in blocks of four, so that the sums further off, which don't all fit in registers, are loaded and stored
/// once for four products. In assembly, as the compiler moves about half as much again.
#[target_feature(enable = "avx2,fma")]
fn double_loop(channels: &mut [[Channel<'_>; 2]; 2], from: usize, starts: &[[Start<i64>; 2]; 2], order: usize) -> usize {
    let (mut fours, count) = in_fours(channels, from);
    if count == 0 {
        return from;
    }
    let mut pairs = starts.each_ref().map(|pair| DoublePair::new(pair, order));
    let [[a, b], [c, d]] = &mut fours;
    let data = [a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), d.as_mut_ptr()];
    match order {
        0..=4 => double_blocks!(pairs, data, count; ; 3),
        5..=6 => double_blocks!(pairs, data, count; 3; 4),
        7..=8 => double_blocks!(pairs, data, count; 3 4; 5),
        9..=10 => double_blocks!(pairs, data, count; 3 4 5; 6),
        11..=12 => double_blocks!(pairs, data, count; 3 4 5 6; 7),
        13..=14 => double_blocks!(pairs, data, count; 3 4 5 6 7; 8),
        15..=16 => double_blocks!(pairs, data, count; 3 4 5 6 7 8; 9),
        17..=20 => double_blocks!(pairs, data, count; 3 4 5 6 7 8 9 10; 11),
        21..=24 => double_blocks!(pairs, data, count; 3 4 5 6 7 8 9 10 11 12; 13),
        _ => double_blocks!(pairs, data, count; 3 4 5 6 7 8 9 10 11 12 13 14 15 16; 17),
    }
    from + 4 * count
}

/// True if this processor has the AVX-512 instructions that the loops for four channels in
/// one set of registers use.
#[inline]
pub(super) fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
}

/// Four 128-bit values side by side in a 512-bit register, the first lowest.
#[target_feature(enable = "avx512f")]
#[inline]
fn side_by_side(values: [__m128i; 4]) -> __m512i {
    let low = _mm256_set_m128i(values[1], values[0]);
    let high = _mm256_set_m128i(values[3], values[2]);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
}

/// The samples of four channels from `from` on, in fours, and how many fours all of them have.
#[inline(always)]
fn four_in_fours<'a, 'c>(channels: &'a mut [Channel<'c>; 4], from: usize) -> ([&'a mut [[i32; 4]]; 4], usize) {
    let fours =
        channels.each_mut().map(|channel| channel.data.get_mut(from..).unwrap_or_default().as_chunks_mut::<4>().0);
    let count = fours.iter().map(|channel| channel.len()).min().unwrap_or(0);
    (fours, count)
}

/// [`wide_loop`] for four channels in 512-bit registers: each channel has a quarter of every
/// register, and with thirty-two registers no sum has to wait in memory, which is what holds
/// the two-pair loop back at high orders. The orders may be up to `2 * R - 2`; the shifts
/// must be at most 32.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
fn wide_loop_512<const R: usize>(channels: &mut [Channel<'_>; 4], from: usize, starts: &[Start<i64>; 4]) -> usize {
    let zero = _mm512_setzero_si512();
    let first = side_by_side(starts.each_ref().map(|start| _mm_cvtsi32_si128(start.first)));
    let shift = side_by_side(starts.each_ref().map(|start| _mm_set_epi64x(0, i64::from(start.shift))));
    let mut sum = side_by_side(starts.each_ref().map(|start| _mm_set_epi64x(0, start.acc[0])));
    let mut acc = [zero; R];
    let mut taps = [[zero; R]; 2];
    for k in 0..R {
        acc[k] = side_by_side(starts.each_ref().map(|start| _mm_set_epi64x(start.acc[2 * k + 1], start.acc[2 * k])));
        for s in 0..2 {
            let at = TAPS_ORIGIN + 2 * k - s - 1;
            taps[s][k] =
                side_by_side(starts.each_ref().map(|start| _mm_setr_epi32(start.taps[at], 0, start.taps[at + 1], 0)));
        }
    }

    let (fours, count) = four_in_fours(channels, from);
    let [fours_0, fours_1, fours_2, fours_3] = fours;
    for block in 0..count {
        let residual = side_by_side([
            load4(&fours_0[block]),
            load4(&fours_1[block]),
            load4(&fours_2[block]),
            load4(&fours_3[block]),
        ]);
        // As in `wide_loop`.
        macro_rules! step {
            ($s:literal, $residual:expr, $gathered:expr) => {{
                let x = _mm512_add_epi32($residual, _mm512_srlv_epi64(sum, shift));
                sum = _mm512_add_epi64($gathered, _mm512_mul_epi32(x, first));
                let newest = _mm512_shuffle_epi32::<0>(x);
                for k in 1..R {
                    acc[k] = _mm512_add_epi64(acc[k], _mm512_mul_epi32(newest, taps[$s][k]));
                }
                x
            }};
        }
        macro_rules! next_block {
            () => {
                let sums = acc;
                acc = std::array::from_fn(|k| if k + 1 < R { sums[k + 1] } else { zero });
            };
        }
        let x0 = step!(0, residual, _mm512_bsrli_epi128::<8>(acc[0]));
        let x1 = step!(1, _mm512_bsrli_epi128::<4>(residual), acc[1]);
        next_block!();
        let low = _mm512_unpacklo_epi32(x0, x1);
        let x2 = step!(0, _mm512_bsrli_epi128::<8>(residual), _mm512_bsrli_epi128::<8>(acc[0]));
        let x3 = step!(1, _mm512_bsrli_epi128::<12>(residual), acc[1]);
        next_block!();
        let out = _mm512_unpacklo_epi64(low, _mm512_unpacklo_epi32(x2, x3));
        store4(&mut fours_0[block], _mm512_castsi512_si128(out));
        store4(&mut fours_1[block], _mm512_extracti32x4_epi32::<1>(out));
        store4(&mut fours_2[block], _mm512_extracti32x4_epi32::<2>(out));
        store4(&mut fours_3[block], _mm512_extracti32x4_epi32::<3>(out));
    }
    from + 4 * count
}

/// The highest order the 64-bit vector loops take, but for [`double_loop`]: beyond it the sums no longer
/// fit in the registers and the scalar loops are faster.
pub(super) const WIDE_MAX_ORDER: usize = 18;

/// Up to this order, two pairs of channels side by side with 32-bit sums are quicker than
/// one pair after the other. Beyond it the sums of four channels do not fit in the sixteen
/// registers of AVX2. (Measured on a Zen 4, like the two limits below.)
const NARROW_FOUR_MAX_ORDER: usize = 16;

/// The same for 64-bit sums, which take twice the registers.
const WIDE_FOUR_MAX_ORDER: usize = 10;

/// Which loops suit the processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loops {
    /// [`narrow_loop`] and [`wide_loop`].
    General,
    /// [`short_loop`] where it takes the channels: Intel's processors.
    Short,
    /// That and [`double_loop`]: those of Intel's without AVX-512.
    ShortAndDouble,
}

impl Loops {
    /// For `len` samples: what the others need before they start takes its time.
    #[inline]
    fn best(len: usize) -> Loops {
        if len < 64 || !slow_vpmulld() {
            Loops::General
        } else if has_avx512() || !std::is_x86_feature_detected!("fma") {
            Loops::Short
        } else {
            Loops::ShortAndDouble
        }
    }
}

/// True if undoing predictors of orders up to `order` in four channels at once
/// ([`lpc_restore_four`]) is quicker than two and two.
#[inline]
pub(super) fn four_at_once_pays(order: usize, wide: bool) -> bool {
    if Loops::best(usize::MAX) == Loops::ShortAndDouble {
        true
    } else if wide {
        order <= WIDE_FOUR_MAX_ORDER || (order <= WIDE_MAX_ORDER && has_avx512())
    } else {
        order <= NARROW_FOUR_MAX_ORDER
    }
}

/// Undoes linear prediction in four channels at once, with 64-bit arithmetic if `wide` and
/// 32-bit if not. The loop is the one for two pairs in 256-bit registers, or, for 64-bit sums
/// of orders that one handles badly, the AVX-512 loop where the processor has it.
#[target_feature(enable = "avx2")]
pub(super) fn lpc_restore_four(channels: [[Channel<'_>; 2]; 2], wide: bool) {
    let loops = Loops::best(channels[0][0].data.len());
    if wide {
        let order = channels.iter().flatten().map(|channel| channel.coefficients.len()).max().unwrap_or(0);
        lpc_restore_wide(channels, order > WIDE_FOUR_MAX_ORDER, loops);
    } else {
        lpc_restore_narrow(channels, loops);
    }
}

/// Undoes linear prediction in two channels at once.
#[target_feature(enable = "avx2")]
pub(super) fn lpc_restore_pair(channels: [Channel<'_>; 2], wide: bool) {
    let loops = Loops::best(channels[0].data.len());
    if wide {
        lpc_restore_wide([channels], false, loops);
    } else {
        lpc_restore_narrow([channels], loops);
    }
}

/// Undoes linear prediction in `P` pairs of channels at once with 32-bit arithmetic: the same
/// results as [`restore::lpc_restore`] on each. The shifts are 0 to 31.
#[target_feature(enable = "avx2")]
fn lpc_restore_narrow<const P: usize>(mut channels: [[Channel<'_>; 2]; P], loops: Loops) {
    let len = channels[0][0].data.len();
    let mut from = 0;
    let mut suitable = P > 0;
    for channel in channels.iter_mut().flatten() {
        channel.shift &= 31;
        let order = channel.coefficients.len();
        from = from.max(order);
        suitable &= (1..=MAX_ORDER).contains(&order) && channel.data.len() == len;
    }
    if !suitable || len < from + 4 {
        // Nothing for the vector loop to do, or not channels it can take together.
        for channel in channels.iter_mut().flatten() {
            restore::lpc_restore(channel.data, channel.coefficients, channel.shift, true);
        }
        return;
    }
    // Bring the channels of lower order up to where the highest starts, and all to a multiple of four, as loads and stores that
    // straddle cache lines take longer.
    let order = from;
    from = from.next_multiple_of(4).min(len - 4);
    for channel in channels.iter_mut().flatten() {
        plain_narrow(channel.data, channel.coefficients, channel.shift, channel.coefficients.len(), from);
    }
    macro_rules! starts {
        () => {
            channels.each_ref().map(|pair| {
                pair.each_ref().map(|channel| Start::<i32>::new(channel.data, from, channel.coefficients, channel.shift))
            })
        };
    }
    if loops != Loops::General && channels.iter().flatten().all(|channel| is_short(channel, from)) {
        let starts = starts!();
        from = match order {
            0..=4 => short_loop::<P, 2>(&mut channels, from, &starts),
            5..=8 => short_loop::<P, 3>(&mut channels, from, &starts),
            9..=12 => short_loop::<P, 4>(&mut channels, from, &starts),
            13..=16 => short_loop::<P, 5>(&mut channels, from, &starts),
            17..=24 => short_loop::<P, 7>(&mut channels, from, &starts),
            _ => short_loop::<P, 9>(&mut channels, from, &starts),
        };
    }
    let mut done = from;
    if len >= from + 4 {
        let starts = starts!();
        done = match order {
            0..=4 => narrow_loop::<P, 2>(&mut channels, from, &starts),
            5..=8 => narrow_loop::<P, 3>(&mut channels, from, &starts),
            9..=12 => narrow_loop::<P, 4>(&mut channels, from, &starts),
            13..=16 => narrow_loop::<P, 5>(&mut channels, from, &starts),
            17..=24 => narrow_loop::<P, 7>(&mut channels, from, &starts),
            _ => narrow_loop::<P, 9>(&mut channels, from, &starts),
        };
    }
    for channel in channels.iter_mut().flatten() {
        plain_narrow(channel.data, channel.coefficients, channel.shift, done, len);
    }
}

/// Undoes linear prediction in `P` pairs of channels at once with 64-bit arithmetic: the same
/// results as [`restore::lpc_restore_wide`] on each. `wider` sends two pairs through the
/// AVX-512 loop on processors that have it.
#[target_feature(enable = "avx2")]
fn lpc_restore_wide<const P: usize>(mut channels: [[Channel<'_>; 2]; P], wider: bool, loops: Loops) {
    let len = channels[0][0].data.len();
    let mut from = 0;
    let mut suitable = P > 0;
    for channel in channels.iter_mut().flatten() {
        channel.shift &= 63;
        let order = channel.coefficients.len();
        from = from.max(order);
        suitable &= (1..=MAX_ORDER).contains(&order) && channel.shift <= 32 && channel.data.len() == len;
    }
    let double = P == 2 && loops == Loops::ShortAndDouble && from > 6 && channels.iter().flatten().all(is_exact_in_doubles);
    suitable &= double || from <= WIDE_MAX_ORDER;
    if !suitable || len < from + 4 {
        for channel in channels.iter_mut().flatten() {
            restore::lpc_restore_wide(channel.data, channel.coefficients, channel.shift, true);
        }
        return;
    }
    let order = from;
    from = from.next_multiple_of(4).min(len - 4);
    let starts = channels.each_mut().map(|pair| {
        pair.each_mut().map(|channel| {
            plain_wide(channel.data, channel.coefficients, channel.shift, channel.coefficients.len(), from);
            Start::<i64>::new(channel.data, from, channel.coefficients, channel.shift)
        })
    });
    let done = 'done: {
        if P == 2 && wider && has_avx512() {
            let four = <&mut [Channel<'_>; 4]>::try_from(channels.as_flattened_mut());
            let four_starts = <&[Start<i64>; 4]>::try_from(starts.as_flattened());
            if let (Ok(four), Ok(starts)) = (four, four_starts) {
                // SAFETY: `wide_loop_512` needs AVX-512F and AVX-512BW beyond what this
                // function has, and `has_avx512` has just said that the processor has both.
                break 'done unsafe {
                    match order {
                        0..=4 => wide_loop_512::<3>(four, from, starts),
                        5..=6 => wide_loop_512::<4>(four, from, starts),
                        7..=8 => wide_loop_512::<5>(four, from, starts),
                        9..=10 => wide_loop_512::<6>(four, from, starts),
                        11..=12 => wide_loop_512::<7>(four, from, starts),
                        13..=14 => wide_loop_512::<8>(four, from, starts),
                        15..=16 => wide_loop_512::<9>(four, from, starts),
                        _ => wide_loop_512::<10>(four, from, starts),
                    }
                };
            }
        }
        if double {
            let four = <&mut [[Channel<'_>; 2]; 2]>::try_from(&mut channels[..]);
            let four_starts = <&[[Start<i64>; 2]; 2]>::try_from(&starts[..]);
            if let (Ok(four), Ok(starts)) = (four, four_starts) {
                // SAFETY: beyond what this function has the loop needs FMA, which `Loops::best` has asked for.
                break 'done unsafe { double_loop(four, from, starts, order) };
            }
        }
        match order {
            0..=4 => wide_loop::<P, 3>(&mut channels, from, &starts),
            5..=6 => wide_loop::<P, 4>(&mut channels, from, &starts),
            7..=8 => wide_loop::<P, 5>(&mut channels, from, &starts),
            9..=10 => wide_loop::<P, 6>(&mut channels, from, &starts),
            11..=12 => wide_loop::<P, 7>(&mut channels, from, &starts),
            13..=14 => wide_loop::<P, 8>(&mut channels, from, &starts),
            15..=16 => wide_loop::<P, 9>(&mut channels, from, &starts),
            _ => wide_loop::<P, 10>(&mut channels, from, &starts),
        }
    };
    for channel in channels.iter_mut().flatten() {
        plain_wide(channel.data, channel.coefficients, channel.shift, done, len);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::made::Lcg;
    use super::*;

    /// The loops of lpc.c, written out plainly.
    fn reference(data: &mut [i32], c: &[i32], shift: u32, wide: bool) {
        for i in c.len()..data.len() {
            if wide {
                let mut sum = 0i64;
                for (j, &cj) in c.iter().enumerate() {
                    sum = sum.wrapping_add(i64::from(cj).wrapping_mul(i64::from(data[i - 1 - j])));
                }
                data[i] = i64::from(data[i]).wrapping_add(sum >> shift) as i32;
            } else {
                let mut sum = 0i32;
                for (j, &cj) in c.iter().enumerate() {
                    sum = sum.wrapping_add(cj.wrapping_mul(data[i - 1 - j]));
                }
                data[i] = data[i].wrapping_add(sum >> shift);
            }
        }
    }

    /// The loops this processor can run.
    fn all_loops() -> impl Iterator<Item = Loops> {
        let double = std::is_x86_feature_detected!("fma").then_some(Loops::ShortAndDouble);
        [Loops::General, Loops::Short].into_iter().chain(double)
    }

    /// Runs one pair through the kernels and the reference and compares.
    fn check(a: &[i32], ca: &[i32], sa: u32, b: &[i32], cb: &[i32], sb: u32, wide: bool, what: &str) {
        let (mut want_a, mut want_b) = (a.to_vec(), b.to_vec());
        reference(&mut want_a, ca, sa, wide);
        reference(&mut want_b, cb, sb, wide);
        for loops in all_loops() {
            let (mut got_a, mut got_b) = (a.to_vec(), b.to_vec());
            let pair = [
                Channel { data: &mut got_a, coefficients: ca, shift: sa },
                Channel { data: &mut got_b, coefficients: cb, shift: sb },
            ];
            // SAFETY: the callers have checked that the processor has AVX2.
            unsafe {
                if wide {
                    lpc_restore_wide([pair], false, loops);
                } else {
                    lpc_restore_narrow([pair], loops);
                }
            }
            let (oa, ob, len) = (ca.len(), cb.len(), a.len());
            assert_eq!(got_a, want_a, "first channel: orders {oa} and {ob}, length {len}, wide {wide}, {loops:?}, {what}");
            assert_eq!(got_b, want_b, "second channel: orders {oa} and {ob}, length {len}, wide {wide}, {loops:?}, {what}");
        }
    }

    /// Runs four channels through the kernels for four and compares with the reference: as
    /// two pairs in 256-bit registers with every kind of loop, and once more in 512-bit
    /// registers if the processor has them.
    fn check_four(data: [&[i32]; 4], coefficients: [&[i32]; 4], shifts: [u32; 4], wide: bool, what: &str) {
        let mut want = data.map(|d| d.to_vec());
        for i in 0..4 {
            reference(&mut want[i], coefficients[i], shifts[i], wide);
        }
        let widest = (wide && has_avx512()).then_some((true, Loops::General));
        for (wider, loops) in all_loops().map(|loops| (false, loops)).chain(widest) {
            let mut got = data.map(|d| d.to_vec());
            let [g0, g1, g2, g3] = &mut got;
            let channels = [
                [
                    Channel { data: g0, coefficients: coefficients[0], shift: shifts[0] },
                    Channel { data: g1, coefficients: coefficients[1], shift: shifts[1] },
                ],
                [
                    Channel { data: g2, coefficients: coefficients[2], shift: shifts[2] },
                    Channel { data: g3, coefficients: coefficients[3], shift: shifts[3] },
                ],
            ];
            // SAFETY: the callers have checked that the processor has AVX2.
            unsafe {
                if wide {
                    lpc_restore_wide(channels, wider, loops);
                } else {
                    lpc_restore_narrow(channels, loops);
                }
            }
            let orders = coefficients.map(|c| c.len());
            for i in 0..4 {
                let length = data[i].len();
                assert_eq!(
                    got[i], want[i],
                    "channel {i} of four: orders {orders:?}, length {length}, wide {wide}, 512-bit {wider}, {loops:?}, {what}"
                );
            }
        }
    }

    /// Values of every size, with the extremes well represented.
    fn varied(rng: &mut Lcg, len: usize, bits: u32) -> Vec<i32> {
        (0..len)
            .map(|_| match rng.below(16) {
                0 => i32::MAX >> (32 - bits),
                1 => i32::MIN >> (32 - bits),
                2 => 0,
                3 => -1,
                _ => rng.signed(bits),
            })
            .collect()
    }

    #[test]
    fn pairs_match_the_plain_loops_at_every_order() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(2026);
        for order_a in 1..=32usize {
            for order_b in 1..=32usize {
                let from = order_a.max(order_b);
                // Lengths around the start of the vector loop and around its step of four.
                let lengths = [from + 1, from + 3, from + 4, from + 5, from + 7, from + 8, from + 9, from + 63, 200];
                let length = lengths[(order_a * 7 + order_b) % lengths.len()];
                for wide in [false, true] {
                    // Music-like: small residual, 12 or 15-bit coefficients.
                    let precision = if wide { 15 } else { 12 };
                    let ca: Vec<i32> = (0..order_a).map(|_| rng.signed(precision)).collect();
                    let cb: Vec<i32> = (0..order_b).map(|_| rng.signed(precision)).collect();
                    let a: Vec<i32> = (0..length).map(|_| rng.signed(if wide { 20 } else { 10 })).collect();
                    let b: Vec<i32> = (0..length).map(|_| rng.signed(if wide { 20 } else { 10 })).collect();
                    let (sa, sb) = (rng.below(16) as u32, rng.below(16) as u32);
                    check(&a, &ca, sa, &b, &cb, sb, wide, "small values");
                }
            }
        }
    }

    #[test]
    fn pairs_wrap_as_the_plain_loops_do() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(77);
        for round in 0..3000 {
            let order_a = 1 + rng.below(32);
            let order_b = if round % 3 == 0 { order_a } else { 1 + rng.below(32) };
            let from = order_a.max(order_b);
            let length = from + 1 + rng.below(70);
            let wide = round % 2 == 0;
            // Coefficients and samples of any size up to the full 32 bits: every sum wraps.
            let coefficient_bits = [15, 16, 32][rng.below(3)];
            let sample_bits = [16, 24, 32][rng.below(3)];
            let ca = varied(&mut rng, order_a, coefficient_bits);
            let cb = varied(&mut rng, order_b, coefficient_bits);
            let a = varied(&mut rng, length, sample_bits);
            let b = varied(&mut rng, length, sample_bits);
            // Every shift each width allows (the stream format stops at 15).
            let limit = if wide { 64 } else { 32 };
            let (sa, sb) = (rng.below(limit) as u32, rng.below(limit) as u32);
            check(&a, &ca, sa, &b, &cb, sb, wide, "extreme values");
        }
    }

    #[test]
    fn pairs_at_the_limits_of_32_bit_prediction() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every coefficient at one end of the 15-bit range and every sample at one end of the
        // sample range: the largest sums a stream can ask for, in both arithmetic widths.
        for order in 1..=32usize {
            for (coefficient, sample) in [(16383, 32767), (-16384, -32768), (16383, -32768), (-16384, 32767)] {
                for bits in [16u32, 17, 24, 32] {
                    let sample = if bits == 16 { sample } else { (i64::from(sample) << (bits - 16)).min(i64::from(i32::MAX)) as i32 };
                    let ca = vec![coefficient; order];
                    let cb: Vec<i32> = (0..order).map(|j| if j % 2 == 0 { coefficient } else { -coefficient }).collect();
                    let a = vec![sample; order + 41];
                    let b: Vec<i32> = (0..order + 41).map(|i| if i % 3 == 0 { sample } else { !sample }).collect();
                    for shift in [0, 1, 14, 15] {
                        check(&a, &ca, shift, &b, &cb, 15 - shift, false, "limits");
                        check(&a, &ca, shift, &b, &cb, 15 - shift, true, "limits");
                    }
                }
            }
        }
    }

    #[test]
    fn a_fixed_predictor_can_ride_as_one_of_the_pair() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(5);
        let fixed: [&[i32]; 4] = [&[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
        for (index, coefficients) in fixed.iter().enumerate() {
            let order = index + 1;
            for bits in [8, 16, 24, 32] {
                for length in [order + 4, order + 6, 37, 300] {
                    let other_order = 1 + rng.below(12);
                    if length < other_order + 4 {
                        continue;
                    }
                    let other: Vec<i32> = (0..other_order).map(|_| rng.signed(15)).collect();
                    let a = varied(&mut rng, length, bits);
                    let b = varied(&mut rng, length, bits);
                    let mut want = a.clone();
                    restore::fixed_restore(&mut want, order);
                    for wide in [false, true] {
                        let (mut got, mut partner) = (a.clone(), b.clone());
                        let mut want_partner = b.clone();
                        reference(&mut want_partner, &other, 9, wide);
                        let pair = [
                            Channel { data: &mut got, coefficients, shift: 0 },
                            Channel { data: &mut partner, coefficients: &other, shift: 9 },
                        ];
                        // SAFETY: the processor has AVX2 (checked above).
                        unsafe {
                            lpc_restore_pair(pair, wide);
                        }
                        assert_eq!(got, want, "fixed order {order}, {bits} bits, length {length}, wide {wide}");
                        assert_eq!(partner, want_partner, "partner of fixed order {order}, wide {wide}");
                    }
                }
            }
        }
    }

    #[test]
    fn fours_match_the_plain_loops() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(404);
        for round in 0..4000 {
            // Orders spread over the whole range, with rounds where all four are the same or
            // all are small, as in real streams.
            let top = [4, 8, 12, 16, 18, 32][round % 6];
            let orders: [usize; 4] = match round % 5 {
                0 => [1 + rng.below(top); 4],
                _ => [1 + rng.below(top), 1 + rng.below(top), 1 + rng.below(top), 1 + rng.below(top)],
            };
            let from = orders.iter().copied().max().unwrap_or(1);
            let length = from + [1, 3, 4, 5, 7, 8, 9, 12, 13, 31, 64, 67][rng.below(12)];
            let wide = round % 2 == 0;
            let extreme = round % 3 == 0;
            let coefficient_bits = if extreme { [15, 16, 32][rng.below(3)] } else if wide { 15 } else { 12 };
            let sample_bits = if extreme { [16, 24, 32][rng.below(3)] } else if wide { 20 } else { 10 };
            let coefficients = orders.map(|order| varied(&mut rng, order, coefficient_bits));
            let data = [(); 4].map(|_| varied(&mut rng, length, sample_bits));
            let limit = if !extreme { 16 } else if wide { 64 } else { 32 };
            let shifts = [(); 4].map(|_| rng.below(limit) as u32);
            check_four(
                [&data[0], &data[1], &data[2], &data[3]],
                [&coefficients[0], &coefficients[1], &coefficients[2], &coefficients[3]],
                shifts,
                wide,
                if extreme { "extreme values" } else { "small values" },
            );
        }
    }

    /// The residual that the predictor leaves of `samples`, after the warm-up samples.
    fn residual_of(samples: &[i32], c: &[i32], shift: u32) -> Vec<i32> {
        let mut residual = samples.to_vec();
        for i in c.len()..samples.len() {
            let sum: i64 = c.iter().enumerate().map(|(j, &cj)| i64::from(cj) * i64::from(samples[i - 1 - j])).sum();
            residual[i] = (i64::from(samples[i]) - (sum >> shift)) as i32;
        }
        residual
    }

    #[test]
    fn samples_of_16_bits_and_just_beyond() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(1616);
        for round in 0..3000 {
            let top = [4, 8, 12, 16, 24, 32][round % 6];
            let orders = [(); 4].map(|_| 1 + rng.below(top));
            let length = 33 + rng.below(120);
            // As large as the coefficients may be for sums that stay within 32 bits.
            let limit = 65535 / top as i32;
            let coefficients = orders.map(|order| {
                let c = varied(&mut rng, order, 15);
                c.into_iter().map(|c| c.clamp(-limit, limit)).collect::<Vec<i32>>()
            });
            let shifts = [(); 4].map(|_| rng.below(16) as u32);
            let mut samples = [(); 4].map(|_| varied(&mut rng, length, 16));
            // In most rounds one channel has a sample that needs a bit more, by one or by much.
            if round % 4 != 0 {
                let beyond = [32768, -32769, 65535, -65536][rng.below(4)];
                samples[rng.below(4)][rng.below(length)] = beyond;
            }
            let data = [0, 1, 2, 3].map(|i| residual_of(&samples[i], &coefficients[i], shifts[i]));
            for (i, data) in data.iter().enumerate() {
                let mut back = data.clone();
                reference(&mut back, &coefficients[i], shifts[i], true);
                assert_eq!(back, samples[i]);
            }
            let [a, b, c, d] = &data;
            let [ca, cb, cc, cd] = &coefficients;
            check_four([a, b, c, d], [ca, cb, cc, cd], shifts, false, "16 bits");
            check(a, ca, shifts[0], b, cb, shifts[1], false, "16 bits");
            check(c, cc, shifts[2], d, cd, shifts[3], false, "16 bits");
        }
    }

    #[test]
    fn the_largest_sums_that_doubles_hold() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every sample and coefficient at an end of its range, also a little beyond what `is_exact_in_doubles` takes.
        for order in [7usize, 8, 11, 16, 17, 20, 21, 24, 25, 32] {
            for coefficient in [16383, -16384, -16385, 32767] {
                for sample in [i32::MAX, i32::MIN] {
                    for shift in [0, 15, 19, 20] {
                        let coefficients = [vec![coefficient; order], vec![-coefficient; order], vec![coefficient; 1], vec![-coefficient; 6]];
                        let data = [vec![sample; order + 41], vec![!sample; order + 41], vec![sample; order + 41], vec![!sample; order + 41]];
                        let [a, b, c, d] = &data;
                        let [ca, cb, cc, cd] = &coefficients;
                        check_four([a, b, c, d], [ca, cb, cc, cd], [shift, 0, shift, 15], true, "largest sums");
                    }
                }
            }
        }
    }

    #[test]
    fn fours_that_the_vector_loop_does_not_take() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(31);
        // Unequal lengths and too few samples: every channel must still come out right.
        for lengths in [[40, 40, 40, 41], [9, 9, 9, 9], [33, 20, 33, 33], [2, 2, 2, 2]] {
            for wide in [false, true] {
                let coefficients = [(); 4].map(|_| {
                    let order = 1 + rng.below(8);
                    varied(&mut rng, order, 15)
                });
                let coefficients = if lengths[0] == 2 { coefficients.map(|c| c[..1].to_vec()) } else { coefficients };
                let data = lengths.map(|length| varied(&mut rng, length, 24));
                check_four(
                    [&data[0], &data[1], &data[2], &data[3]],
                    [&coefficients[0], &coefficients[1], &coefficients[2], &coefficients[3]],
                    [3, 14, 0, 9],
                    wide,
                    "left to the scalar code",
                );
            }
        }
    }

    #[test]
    fn pairs_that_the_vector_loop_does_not_take() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Lcg(9);
        // Too short for a single step of four, unequal lengths, and orders the 64-bit loop
        // leaves to the scalar code: the results must still be right.
        for (order_a, order_b, len_a, len_b) in
            [(1, 1, 2, 2), (8, 3, 9, 9), (8, 3, 11, 11), (4, 4, 30, 31), (20, 2, 64, 64), (32, 32, 33, 33)]
        {
            for wide in [false, true] {
                let ca: Vec<i32> = (0..order_a).map(|_| rng.signed(15)).collect();
                let cb: Vec<i32> = (0..order_b).map(|_| rng.signed(15)).collect();
                let a = varied(&mut rng, len_a, 24);
                let b = varied(&mut rng, len_b, 24);
                check(&a, &ca, 13, &b, &cb, 14, wide, "left to the scalar code");
            }
        }
    }
}
