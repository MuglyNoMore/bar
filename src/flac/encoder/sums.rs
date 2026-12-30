// Written for this crate. The routines these stand in for are ported from libFLAC (src/libFLAC/lpc.c, stream_encoder.c).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! The sums of the residuals' magnitudes in each partition for all predictors, fixed and linear, that are tried on a
//! channel, without the residuals, in AVX2. The encoder needs no more to choose among them; the
//! residual is made afterwards, for what is written.
//!
//! A block goes through in pieces of [`PIECE`] samples, each with all the predictors, so that everything
//! but the sums stays in the first-level cache. The predictions are those of `x86.rs`: `vpmaddwd` on pairs of
//! samples, which for more than 16 bits are cut in two.
//!
//! # Safety
//!
//! As in `x86.rs`: what needs AVX2 is private, and reached only through the table that `install` there fills after detecting it.

use std::arch::x86_64::*;

use super::super::fixed;
use super::super::lpc::{self, MAX_LPC_ORDER, MOST_ORDER};
use super::super::md5;
use super::frame::{Quantized, PARTITIONS, SIGNAL_PREFIX};
use super::x86::{coefficient_pairs, load_epi32, store_epi32};

/// Samples of a piece at the most.
const PIECE: usize = 512;
/// Samples before a piece that its predictions may need, and a few more.
const BEFORE: usize = 16;
/// Samples of a residual that go with a block of MD5.
const HASHED: usize = 256;
/// Where samples of more than 16 bits are cut.
const LOW: u32 = 12;

/// "Pairs" of a piece's samples (see [`lpc::SignalForms`]), those before it first.
#[repr(align(64))]
struct Pairs([i32; BEFORE + PIECE]);

/// How samples go into pairs.
#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// They fit in 16 bits.
    Whole,
    /// Cut in two. Below 2 to this power in magnitude.
    Cut(u32),
}

/// Calls `$by_pairs!` with whether the samples are cut and whether the shift is no more than [`LOW`].
macro_rules! by_form {
    ($by_pairs:ident, $form:expr, $it:expr) => {
        match $form {
            Form::Whole => $by_pairs!(false, false),
            Form::Cut(_) if $it.shift <= LOW => $by_pairs!(true, true),
            Form::Cut(_) => $by_pairs!(true, false),
        }
    };
}

/// What there is to a predictor.
#[derive(Clone, Copy)]
struct Try {
    coefficients: [__m256i; MOST_ORDER / 2],
    order: usize,
    shift: u32,
    /// All the residuals' magnitudes, or-ed.
    any: __m256i,
    /// Likewise the predictions before their shift, without the low bits.
    top: __m256i,
}

/// All samples' magnitudes or-ed, where a negative one is taken as its complement.
#[target_feature(enable = "avx2")]
fn magnitude(samples: &[i32]) -> u32 {
    let (eights, rest) = samples.as_chunks::<8>();
    let mut all = _mm256_setzero_si256();
    for eight in eights {
        let v = load_epi32(eight);
        all = _mm256_or_si256(all, _mm256_xor_si256(v, _mm256_srai_epi32::<31>(v)));
    }
    or_lanes(all) | rest.iter().fold(0, |all, &v| all | (v ^ (v >> 31)) as u32)
}

#[target_feature(enable = "avx2")]
fn or_lanes(v: __m256i) -> u32 {
    let mut lanes = [0; 8];
    store_epi32(&mut lanes, v);
    lanes.iter().fold(0, |all, &lane| all | lane as u32)
}

/// How a block of samples of `bps` bits can be done, if it can.
#[target_feature(enable = "avx2")]
fn form(block: &[i32], bps: u32) -> Option<Form> {
    // The side channel of 16 bits has 17, but seldom uses them; of 32-bit files many hold less.
    let bits = if bps == 17 || bps > 25 { 32 - magnitude(block).leading_zeros() } else { bps - 1 };
    match bits {
        ..=15 if bps <= 17 => Some(Form::Whole),
        // the upper part has to fit in 16 bits
        ..=27 => Some(Form::Cut(bits)),
        _ => None,
    }
}

/// Whether the sums over products are exact in 32 bits for this predictor, and its coefficients of 16 bits.
fn exact(form: Form, bps: u32, q: &Quantized) -> bool {
    let coefficients = &q.qlp_coeff[..q.order as usize];
    if !(1..=MOST_ORDER as u32).contains(&q.order) || !(0..32).contains(&q.shift) || coefficients.iter().any(|&c| i32::from(c as i16) != c) {
        return false;
    }
    match form {
        // (Nothing looks at these residuals for one that doesn't fit.)
        Form::Whole => {
            lpc::max_prediction_before_shift_bps(bps, &q.qlp_coeff, q.order) <= 32 && lpc::max_residual_bps(bps, &q.qlp_coeff, q.order, q.shift) <= 32
        }
        Form::Cut(bits) => {
            // The upper parts are at most 2^(bits - LOW) in magnitude, or 1; the lower ones, shifted, add as much as 1 to each.
            let (all, limit) = (weight(q), i32::MAX as u64);
            all * ((1 << bits.saturating_sub(LOW)) + 1) <= limit && all << LOW <= limit
        }
    }
}

/// The coefficients' magnitudes added up.
fn weight(q: &Quantized) -> u64 {
    q.qlp_coeff[..q.order as usize].iter().map(|c| u64::from(c.unsigned_abs())).sum()
}

/// Makes the pairs of the `n` samples from `from` on and of those before them: of the samples, or of their upper and lower parts.
/// `signal` is a channel's whole buffer.
#[target_feature(enable = "avx2")]
fn make_pairs<const CUT: bool>(signal: &[i32], from: usize, n: usize, pairs: &mut [Pairs; 2]) {
    let skip = if from == 0 { BEFORE } else { 0 };
    if from == 0 {
        // Of the samples before the first none is used, but with an odd order the first of all is the newer one of a pair.
        let x = signal[SIGNAL_PREFIX];
        pairs[0].0[BEFORE - 1] = if CUT { x >> LOW } else { x } << 16;
        pairs[1].0[BEFORE - 1] = (x & ((1 << LOW) - 1)) << 16;
    }
    let signal = &signal[SIGNAL_PREFIX + from + skip - BEFORE..][..n + BEFORE - skip + 1];
    let [high, low] = pairs;
    let (high, low) = (&mut high.0[skip..BEFORE + n], &mut low.0[skip..BEFORE + n]);
    let mask = _mm256_set1_epi32((1 << LOW) - 1);
    let samples = signal.as_chunks::<8>().0.iter().zip(signal[1..].as_chunks::<8>().0);
    for (((a, b), high), low) in samples.zip(high.as_chunks_mut::<8>().0).zip(low.as_chunks_mut::<8>().0) {
        let (a, b) = (load_epi32(a), load_epi32(b));
        if CUT {
            let upper = _mm256_blend_epi16::<0xaa>(_mm256_srai_epi32::<{ LOW as i32 }>(a), _mm256_slli_epi32::<{ 16 - LOW as i32 }>(b));
            store_epi32(high, upper);
            store_epi32(low, _mm256_or_si256(_mm256_and_si256(a, mask), _mm256_slli_epi32::<16>(_mm256_and_si256(b, mask))));
        } else {
            store_epi32(high, _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b)));
        }
    }
}

/// What becomes of the residuals: `STORE` puts them where their samples are in the block, otherwise their magnitudes are
/// added up by partitions of `step` samples. `CUT` and `LEFT` (a shift of no more than [`LOW`]) are what the samples and the predictor are like.
///
/// With `H` and `L` the sums over the upper and the lower parts, the prediction before its shift by `q` is `4096 * H + L`. Shifted it is
/// `(H << (12 - q)) + (L >> q)` where `q` is at most 12, as the first part is a multiple of `2^q`, and otherwise `(H + (L >> 12)) >> (q - 12)`.
///
/// `pairs` are those of the samples `x`; `first` says that these are the beginning of the block.
///
/// With `HASH` the blocks of MD5 go along with it, each with [`HASHED`] samples: that chain leaves most of the processor idle.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn piece<const K: usize, const CUT: bool, const LEFT: bool, const STORE: bool, const HASH: bool>(
    pairs: &[Pairs; 2],
    x: &[i32],
    first: bool,
    it: &mut Try,
    step: usize,
    sums: &mut [u64],
    out: &mut [i32],
    blocks: &[[u8; 64]],
    state: &mut [u32; 4],
) {
    const { assert!(2 * K <= BEFORE) };
    let n = x.len();
    assert!(n <= PIECE && n % 8 == 0 && it.order <= 16 && step % 8 == 0 && step >= 16);
    assert!(if STORE { out.len() == n } else { sums.len() * step == n });
    let c: [__m256i; K] = *it.coefficients.first_chunk().unwrap();
    let (mut any, mut top) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    let (one, other) = match (CUT, LEFT) {
        (true, true) => (LOW - it.shift, it.shift),
        (true, false) => (it.shift - LOW, 0),
        _ => (it.shift, 0),
    };
    let (one, other) = (_mm_cvtsi32_si128(one as i32), _mm_cvtsi32_si128(other as i32));
    let (high, low) = (pairs[0].0.as_ptr(), pairs[1].0.as_ptr());
    // The sum over the pairs before the eight samples from `$t` on, which is at most n - 8.
    macro_rules! products {
        ($pairs:ident, $t:expr) => {{
            let mut sum = _mm256_setzero_si256();
            for j in 0..K {
                // SAFETY: from BEFORE + t - 2K on, which isn't below 0, to BEFORE + n - 2 at the most.
                let samples = unsafe { _mm256_loadu_si256($pairs.add(BEFORE + $t - 2 * K + 2 * j).cast()) };
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(samples, c[j]));
            }
            sum
        }};
    }
    // The residuals of the eight samples from `$t` on, and the prediction without its low bits.
    macro_rules! eight {
        ($t:expr) => {{
            let t: usize = $t;
            debug_assert!(t + 8 <= n);
            let sum = products!(high, t);
            let (prediction, before) = if !CUT {
                (_mm256_sra_epi32(sum, one), sum)
            } else {
                let below = products!(low, t);
                if LEFT {
                    (_mm256_add_epi32(_mm256_sll_epi32(sum, one), _mm256_sra_epi32(below, other)), sum)
                } else {
                    let both = _mm256_add_epi32(sum, _mm256_srai_epi32::<{ LOW as i32 }>(below));
                    (_mm256_sra_epi32(both, one), both)
                }
            };
            // SAFETY: there are eight samples from t on.
            let samples = unsafe { _mm256_loadu_si256(x.as_ptr().add(t).cast()) };
            (_mm256_sub_epi32(samples, prediction), before)
        }};
    }
    macro_rules! store {
        ($t:expr) => {
            let t = $t;
            let (residual, _) = eight!(t);
            // SAFETY: there is room for as many as there are samples.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(t).cast(), residual) };
        };
    }
    // Adds the magnitudes of the eight residuals from `$t` on to `$sum`, less those in the lanes of `$without`.
    macro_rules! add {
        ($sum:ident, $t:expr $(, $without:expr)?) => {
            let (residual, before) = eight!($t);
            let (magnitude, before) = (_mm256_abs_epi32(residual), _mm256_abs_epi32(before));
            $(let (magnitude, before) = (_mm256_andnot_si256($without, magnitude), _mm256_andnot_si256($without, before));)?
            if CUT {
                any = _mm256_or_si256(any, magnitude);
                top = _mm256_or_si256(top, before);
            }
            $sum = _mm256_add_epi32($sum, magnitude);
        };
    }
    // Eight sums to one.
    macro_rules! total {
        ($sum:ident) => {{
            let four = _mm256_add_epi64(_mm256_blend_epi32::<0xaa>($sum, _mm256_setzero_si256()), _mm256_srli_epi64::<32>($sum));
            let two = _mm_add_epi64(_mm256_castsi256_si128(four), _mm256_extracti128_si256::<1>(four));
            _mm_cvtsi128_si64(_mm_add_epi64(two, _mm_unpackhi_epi64(two, two))) as u64
        }};
    }
    if HASH {
        assert!(blocks.len() * HASHED == n && step % (HASHED / 8) == 0 && (STORE || !first));
        let mut sum = _mm256_setzero_si256();
        let mut totals = sums.iter_mut();
        for (i, block) in blocks.iter().enumerate() {
            let mut words = *state;
            macro_rules! then_group {
                ($at:literal $group:ident) => {
                    let from = i * HASHED + $at * HASHED / 8;
                    for j in 0..HASHED / 64 {
                        if STORE {
                            store!(from + 8 * j);
                        } else {
                            add!(sum, from + 8 * j);
                        }
                    }
                    if !STORE && (from + HASHED / 8) % step == 0 {
                        if let Some(total) = totals.next() {
                            *total = total!(sum);
                        }
                        sum = _mm256_setzero_si256();
                    }
                    md5::x86::$group(&mut words, block);
                };
            }
            then_group!(0 group_0);
            then_group!(1 group_1);
            then_group!(2 group_2);
            then_group!(3 group_3);
            then_group!(4 group_4);
            then_group!(5 group_5);
            then_group!(6 group_6);
            then_group!(7 group_7);
            for (state, word) in state.iter_mut().zip(words) {
                *state = state.wrapping_add(word);
            }
        }
        (it.any, it.top) = (_mm256_or_si256(it.any, any), _mm256_or_si256(it.top, top));
        return;
    }
    if STORE {
        for t in (0..n).step_by(8) {
            store!(t);
        }
        return;
    }
    for (partition, total) in sums.iter_mut().enumerate() {
        let mut t = partition * step;
        let end = t + step;
        let mut sum = _mm256_setzero_si256();
        if first && partition == 0 {
            // The first samples have no prediction.
            let order = _mm256_set1_epi32(it.order as i32);
            let at = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            add!(sum, 0, _mm256_cmpgt_epi32(order, at));
            add!(sum, 8, _mm256_cmpgt_epi32(order, _mm256_add_epi32(at, _mm256_set1_epi32(8))));
            t = 16;
        }
        while t < end {
            add!(sum, t);
            t += 8;
        }
        *total = total!(sum);
    }
    (it.any, it.top) = (_mm256_or_si256(it.any, any), _mm256_or_si256(it.top, top));
}

/// [`piece`] for a predictor, with what waits of `md5` where that goes along.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn piece_of<const STORE: bool>(
    form: Form,
    pairs: &[Pairs; 2],
    x: &[i32],
    first: bool,
    it: &mut Try,
    step: usize,
    sums: &mut [u64],
    out: &mut [i32],
    md5: Option<&mut md5::Deferred<'_>>,
) {
    // Levels that take more than eight samples for a prediction have few blocks left by now.
    if let Some(md5) = md5.filter(|_| it.order <= 8 && x.len() % HASHED == 0 && step % (HASHED / 8) == 0 && (STORE || !first)) {
        let (blocks, mut state) = md5.waiting();
        let count = x.len() / HASHED;
        if let Some(blocks) = blocks.get(..count) {
            macro_rules! by_pairs {
                ($cut:literal, $left:literal) => {
                    match it.order.div_ceil(2) {
                        1 => piece::<1, $cut, $left, STORE, true>(pairs, x, first, it, step, sums, out, blocks, &mut state),
                        2 => piece::<2, $cut, $left, STORE, true>(pairs, x, first, it, step, sums, out, blocks, &mut state),
                        3 => piece::<3, $cut, $left, STORE, true>(pairs, x, first, it, step, sums, out, blocks, &mut state),
                        _ => piece::<4, $cut, $left, STORE, true>(pairs, x, first, it, step, sums, out, blocks, &mut state),
                    }
                };
            }
            by_form!(by_pairs, form, it);
            return md5.taken(count, state);
        }
    }
    macro_rules! by_pairs {
        ($cut:literal, $left:literal) => {
            match it.order.div_ceil(2) {
                1 => piece::<1, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
                2 => piece::<2, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
                3 => piece::<3, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
                4 => piece::<4, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
                5 => piece::<5, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
                _ => piece::<6, $cut, $left, STORE, false>(pairs, x, first, it, step, sums, out, &[], &mut [0; 4]),
            }
        };
    }
    by_form!(by_pairs, form, it);
}

#[target_feature(enable = "avx2")]
fn try_of(q: &Quantized) -> Try {
    let order = q.order as usize;
    let pairs = order.div_ceil(2);
    let mut coefficients = [_mm256_setzero_si256(); MOST_ORDER / 2];
    // Of six pairs the last `pairs`, which are the nearest: the ones before them are zeros.
    let all: [__m256i; MOST_ORDER / 2] = coefficient_pairs(&q.qlp_coeff, order);
    coefficients[..pairs].copy_from_slice(&all[all.len() - pairs..]);
    Try { coefficients, order, shift: q.shift as u32, any: _mm256_setzero_si256(), top: _mm256_setzero_si256() }
}

/// A [`SumsFn`](super::frame::SumsFn).
#[allow(clippy::too_many_arguments)]
pub fn sums(
    signal: &[i32],
    blocksize: u32,
    bps: u32,
    tries: &[Quantized],
    max_partition_order: u32,
    wrap: bool,
    sums: &mut [[u64; PARTITIONS]],
    md5: Option<&mut md5::Deferred<'_>>,
) -> u32 {
    // SAFETY: the kernels are only installed where there is AVX2.
    unsafe { sums_avx2(signal, blocksize, bps, tries, max_partition_order, wrap, sums, md5) }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
fn sums_avx2(
    signal: &[i32],
    blocksize: u32,
    bps: u32,
    tries: &[Quantized],
    max_partition_order: u32,
    wrap: bool,
    sums: &mut [[u64; PARTITIONS]],
    mut md5: Option<&mut md5::Deferred<'_>>,
) -> u32 {
    let n = blocksize as usize;
    let (partitions, step) = (1usize << max_partition_order, n >> max_partition_order);
    if partitions > PARTITIONS || partitions * step != n || step % 8 != 0 || !(16..=PIECE).contains(&step) {
        return 0;
    }
    let block = &signal[SIGNAL_PREFIX..SIGNAL_PREFIX + n];
    let Some(form) = form(block, bps) else { return 0 };
    let mut done = 0u32;
    const MOST: usize = 16;
    let mut all: [Try; MOST] = [try_of(&Quantized { qlp_coeff: [0; MAX_LPC_ORDER], order: 1, precision: 0, shift: 0 }); MOST];
    for (i, (q, it)) in tries.iter().zip(&mut all).enumerate() {
        if exact(form, bps, q) {
            *it = try_of(q);
            done |= 1 << i;
        }
    }
    if done == 0 {
        return 0;
    }
    let mut pairs = [const { Pairs([0; BEFORE + PIECE]) }; 2];
    let at_once = PIECE / step;
    for from in (0..partitions).step_by(at_once) {
        let to = (from + at_once).min(partitions);
        let x = &block[from * step..to * step];
        match form {
            Form::Whole => make_pairs::<false>(signal, from * step, x.len(), &mut pairs),
            Form::Cut(_) => make_pairs::<true>(signal, from * step, x.len(), &mut pairs),
        }
        for (i, (it, sums)) in all.iter_mut().zip(sums.iter_mut()).enumerate() {
            if done >> i & 1 != 0 {
                piece_of::<false>(form, &pairs, x, from == 0, it, step, &mut sums[from..to], &mut [], md5.as_deref_mut());
            }
        }
    }
    for (i, (it, q)) in all.iter().zip(tries).enumerate() {
        if let (Form::Cut(bits), true) = (form, done >> i & 1 != 0) {
            // How far from 0 a prediction can have been.
            let top = u64::from(or_lanes(it.top));
            let furthest = if it.shift <= LOW { (top << (LOW - it.shift)) + (weight(q) << LOW >> it.shift) + 1 } else { (top >> (it.shift - LOW)) + 1 };
            // A lane holds an eighth of a partition's.
            let fits = u64::from(or_lanes(it.any)) * (step as u64 / 8) <= u64::from(u32::MAX);
            if furthest + (1 << bits) > i32::MAX as u64 || !(wrap || fits) {
                done &= !(1 << i);
            }
        }
        if wrap {
            sums[i][..partitions].iter_mut().for_each(|sum| *sum &= 0xffff_ffff);
        }
    }
    done
}

/// Samples whose sums are taken together for the fixed predictors: no partition is smaller, and 32 bits hold them eight by eight.
const FIXED: usize = 64;
/// The largest block for the fixed predictors.
const FIXED_MOST: usize = 8192;

/// A [`FixedFn`](super::frame::FixedFn).
pub fn fixed(
    signal: &[i32],
    blocksize: u32,
    bps: u32,
    max_partition_order: u32,
    bits: &mut [f32; 5],
    sums: &mut [u64],
    md5: Option<&mut md5::Deferred<'_>>,
) -> Option<u32> {
    let step = blocksize >> max_partition_order;
    if bps > 25 || step % FIXED as u32 != 0 || step << max_partition_order != blocksize || !(FIXED..=FIXED_MOST).contains(&(blocksize as usize)) {
        return None;
    }
    // SAFETY: the kernels are only installed where there is AVX2.
    Some(unsafe { fixed_avx2(signal, blocksize as usize, step as usize, bits, &mut sums[..1 << max_partition_order], md5) })
}

/// `signal` has [`SIGNAL_PREFIX`] zeros before the block. The samples go through from the first on, and what comes of the first four, which
/// have fewer before them than the predictors take, is taken off again.
#[target_feature(enable = "avx2")]
fn fixed_avx2(signal: &[i32], n: usize, step: usize, bits: &mut [f32; 5], sums: &mut [u64], md5: Option<&mut md5::Deferred<'_>>) -> u32 {
    const { assert!(SIGNAL_PREFIX == 4) };
    let data = &signal[..n + 4];
    assert!(n % FIXED == 0 && n <= FIXED_MOST);
    // For each stretch the sums of orders 0 to 3, and those of order 4.
    let mut rows = [[0u64; 4]; FIXED_MOST / FIXED];
    let mut fourth = [0u64; FIXED_MOST / FIXED];
    // Four steps of eight samples each, half a stretch, from `$at` on, which is at most n - 32.
    macro_rules! half {
        ($acc:ident, $at:expr) => {
            for i in 0..4 {
                // SAFETY: the samples from at + 8i on are after the four zeros; there are eight, and four before them.
                let from = unsafe { data.as_ptr().add(4 + $at + 8 * i) };
                debug_assert!(4 + $at + 8 * i + 8 <= data.len());
                macro_rules! back {
                    ($by:literal) => {
                        unsafe { _mm256_loadu_si256(from.sub($by).cast()) }
                    };
                }
                let (d0, d1, d2, d3, d4) = (back!(0), back!(1), back!(2), back!(3), back!(4));
                let (a0, a1) = (_mm256_sub_epi32(d0, d1), _mm256_sub_epi32(d1, d2));
                let (a2, a3) = (_mm256_sub_epi32(d2, d3), _mm256_sub_epi32(d3, d4));
                let (b0, b1, b2) = (_mm256_sub_epi32(a0, a1), _mm256_sub_epi32(a1, a2), _mm256_sub_epi32(a2, a3));
                let (c0, c1) = (_mm256_sub_epi32(b0, b1), _mm256_sub_epi32(b1, b2));
                $acc[0] = _mm256_add_epi32($acc[0], _mm256_abs_epi32(d0));
                $acc[1] = _mm256_add_epi32($acc[1], _mm256_abs_epi32(a0));
                $acc[2] = _mm256_add_epi32($acc[2], _mm256_abs_epi32(b0));
                $acc[3] = _mm256_add_epi32($acc[3], _mm256_abs_epi32(c0));
                $acc[4] = _mm256_add_epi32($acc[4], _mm256_abs_epi32(_mm256_sub_epi32(c0, c1)));
            }
        };
    }
    // The end of stretch `$stretch`.
    macro_rules! keep {
        ($acc:ident, $stretch:expr) => {
            let mut wide = $acc;
            for x in &mut wide {
                *x = _mm256_add_epi64(_mm256_blend_epi32::<0xaa>(*x, _mm256_setzero_si256()), _mm256_srli_epi64::<32>(*x));
            }
            let a = _mm256_add_epi64(_mm256_unpacklo_epi64(wide[0], wide[1]), _mm256_unpackhi_epi64(wide[0], wide[1]));
            let b = _mm256_add_epi64(_mm256_unpacklo_epi64(wide[2], wide[3]), _mm256_unpackhi_epi64(wide[2], wide[3]));
            let all = _mm256_add_epi64(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
            let last = _mm_add_epi64(_mm256_castsi256_si128(wide[4]), _mm256_extracti128_si256::<1>(wide[4]));
            // SAFETY: a row has room for four.
            unsafe { _mm256_storeu_si256(rows[$stretch].as_mut_ptr().cast(), all) };
            fourth[$stretch] = _mm_cvtsi128_si64(_mm_add_epi64(last, _mm_unpackhi_epi64(last, last))) as u64;
        };
    }
    let mut done = 0;
    if let Some(md5) = md5 {
        // A block of MD5 to four stretches: one of its eight groups to each half.
        let (blocks, mut state) = md5.waiting();
        let count = blocks.len().min(n / (4 * FIXED));
        for (i, block) in blocks[..count].iter().enumerate() {
            let mut words = state;
            macro_rules! stretch {
                ($i:literal $first:ident $second:ident) => {
                    let mut acc = [_mm256_setzero_si256(); 5];
                    half!(acc, (4 * i + $i) * FIXED);
                    md5::x86::$first(&mut words, block);
                    half!(acc, (4 * i + $i) * FIXED + FIXED / 2);
                    md5::x86::$second(&mut words, block);
                    keep!(acc, 4 * i + $i);
                };
            }
            stretch!(0 group_0 group_1);
            stretch!(1 group_2 group_3);
            stretch!(2 group_4 group_5);
            stretch!(3 group_6 group_7);
            for (state, word) in state.iter_mut().zip(words) {
                *state = state.wrapping_add(word);
            }
        }
        md5.taken(count, state);
        done = 4 * count;
    }
    for i in done..n / FIXED {
        let mut acc = [_mm256_setzero_si256(); 5];
        half!(acc, i * FIXED);
        half!(acc, i * FIXED + FIXED / 2);
        keep!(acc, i);
    }

    let (rows, fourth) = (&rows[..n / FIXED], &fourth[..n / FIXED]);
    let first: [[u32; 5]; 4] = std::array::from_fn(|i| fixed::total_errors_32(&data[i..i + 5]));
    let mut errors = [0u64; 5];
    for (row, fourth) in rows.iter().zip(fourth) {
        for (error, x) in errors.iter_mut().zip(row.iter().chain([fourth])) {
            *error += x;
        }
    }
    for i in &first {
        for (error, &x) in errors.iter_mut().zip(i) {
            *error -= u64::from(x);
        }
    }
    let order = fixed::best_predictor_for_errors(errors, n as u32 - 4, bits);
    let k = order as usize;
    for (i, sum) in sums.iter_mut().enumerate() {
        let stretches = i * step / FIXED..(i + 1) * step / FIXED;
        *sum = if k < 4 { rows[stretches].iter().map(|row| row[k]).sum() } else { fourth[stretches].iter().sum() };
    }
    sums[0] -= first[..k].iter().map(|i| u64::from(i[k])).sum::<u64>();
    order
}

/// A [`LaterFn`](super::frame::LaterFn).
pub fn residual(signal: &[i32], blocksize: u32, bps: u32, q: &Quantized, out: &mut [i32], md5: Option<&mut md5::Deferred<'_>>) -> bool {
    // SAFETY: as above.
    unsafe { residual_avx2(signal, blocksize, bps, q, out, md5) }
}

#[target_feature(enable = "avx2")]
fn residual_avx2(signal: &[i32], blocksize: u32, bps: u32, q: &Quantized, out: &mut [i32], mut md5: Option<&mut md5::Deferred<'_>>) -> bool {
    let n = blocksize as usize;
    let block = &signal[SIGNAL_PREFIX..SIGNAL_PREFIX + n];
    let form = match form(block, bps) {
        Some(form) if n % 8 == 0 && exact(form, bps, q) => form,
        _ => return false,
    };
    let mut it = try_of(q);
    let mut pairs = [const { Pairs([0; BEFORE + PIECE]) }; 2];
    for (i, (x, out)) in block.chunks(PIECE).zip(out[..n].chunks_mut(PIECE)).enumerate() {
        match form {
            Form::Whole => make_pairs::<false>(signal, i * PIECE, x.len(), &mut pairs),
            Form::Cut(_) => make_pairs::<true>(signal, i * PIECE, x.len(), &mut pairs),
        }
        piece_of::<true>(form, &pairs, x, i == 0, &mut it, HASHED / 8, &mut [], out, md5.as_deref_mut());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::frame;
    use super::*;

    /// The fixed predictors' sums, and the choice among them, are the portable routines', and the hash is right.
    #[test]
    fn fixed_sums_as_the_portable_ones() {
        if frame::Kernels::new(12, false).later.is_none() {
            eprintln!("notice: this processor has no AVX2; its sums are not tested");
            return;
        }
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bytes: Vec<u8> = (0..40_000).map(|_| random() as u8).collect();
        let mut orders = [0; 5];
        for (blocksize, partition_order) in [(4096u32, 6u32), (4096, 5), (4096, 4), (4096, 0), (8192, 6), (64, 0), (192, 0), (128, 1), (2560, 3)] {
            for bps in [4u32, 8, 16, 17, 20, 24, 25] {
                for kind in 0..8 {
                    let (least, most) = (i32::MIN >> (32 - bps), i32::MAX >> (32 - bps));
                    let block: Vec<i32> = (0..blocksize as usize)
                        .map(|i| match kind {
                            0 => (random() >> 32) as i32 >> (32 - bps),
                            // The largest residuals there are.
                            1 => [least, most][i % 2],
                            2 => least,
                            3 => [least, most, 0, -1, 1][random() as usize % 5],
                            // From smooth to rough, so that every order is the best somewhere.
                            _ => (f64::from(most) * 0.9 * (i as f64 * [0.004, 0.05, 0.4, 1.4][kind - 4]).sin()) as i32 + (random() % 2) as i32,
                        })
                        .collect();
                    let signal = [&[0; SIGNAL_PREFIX][..], &block, &[most]].concat();
                    for (before, hashed) in [(0usize, 0usize), (5, 1000), (0, 30_000)] {
                        let what = format!("{blocksize} in {partition_order}, {bps} bits, kind {kind}, {hashed} bytes");
                        let (mut md5, mut whole) = (md5::Md5::new(), md5::Md5::new());
                        md5.update(&bytes[..before]);
                        whole.update(&bytes[..before + hashed]);
                        let mut deferred = md5.defer(&bytes[before..before + hashed]);
                        let mut got = [0; PARTITIONS];
                        let mut bits = [[0.0; 5]; 2];
                        let order = fixed(&signal, blocksize, bps, partition_order, &mut bits[0], &mut got, (hashed > 0).then_some(&mut deferred)).unwrap();
                        drop(deferred);
                        assert_eq!(md5.finalize(), whole.finalize(), "{what}");
                        assert_eq!(order, super::fixed::compute_best_predictor_wide(&signal, SIGNAL_PREFIX + 4, blocksize - 4, &mut bits[1]), "{what}");
                        assert_eq!(bits[0], bits[1], "{what}");
                        orders[order as usize] += 1;
                        let n = blocksize - order;
                        let mut residual = vec![0; n as usize];
                        super::fixed::compute_residual(&signal, SIGNAL_PREFIX + order as usize, n, order, &mut residual);
                        let mut want = vec![0; 2 * blocksize as usize];
                        frame::precompute_partition_info_sums(&residual, &mut want, n, order, partition_order, bps);
                        assert_eq!(got[..1 << partition_order], want[..1 << partition_order], "{what}");
                    }
                }
            }
        }
        assert!(orders.iter().all(|&n| n > 0), "{orders:?}");
        // Not for these.
        for (blocksize, bps, partition_order) in [(1152, 16, 3), (4096, 26, 6), (16, 16, 0), (4608, 16, 6), (16384, 16, 6)] {
            assert_eq!(fixed(&vec![0; blocksize as usize + 5], blocksize, bps, partition_order, &mut [0.0; 5], &mut [0; PARTITIONS], None), None);
        }
    }

    /// 16-bit samples of -32768 and coefficients of -65535 together make a residual of -2^31, which isn't allowed.
    #[test]
    fn a_residual_that_does_not_fit_is_not_summed() {
        if frame::Kernels::new(12, false).later.is_none() {
            eprintln!("notice: this processor has no AVX2; its sums are not tested");
            return;
        }
        let signal = [&[0; SIGNAL_PREFIX][..], &[-32768; 64], &[0]].concat();
        for (last, fits) in [(-16383, false), (-16382, true)] {
            let mut qlp_coeff = [0; MAX_LPC_ORDER];
            qlp_coeff[..4].copy_from_slice(&[-16384, -16384, -16384, last]);
            let q = Quantized { qlp_coeff, order: 4, precision: 15, shift: 0 };
            let portable = lpc::compute_residual_from_qlp_coefficients_limit_residual(&signal, SIGNAL_PREFIX + 4, 60, &qlp_coeff, 4, 0, &mut [0; 60]);
            assert_eq!(portable, fits);
            let done = sums(&signal, 64, 16, &[q], 0, true, &mut [[0; PARTITIONS]], None);
            assert!(fits || done == 0, "{last}");
        }
    }

    /// The sums are those of the residuals the portable routine makes, and so are the residuals made afterwards; what isn't
    /// done is what doesn't fit.
    #[test]
    fn sums_and_residuals_as_the_portable_ones() {
        if frame::Kernels::new(12, false).later.is_none() {
            eprintln!("notice: this processor has no AVX2; its sums are not tested");
            return;
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bytes: Vec<u8> = (0..40_000).map(|_| random() as u8).collect();
        let (mut found, mut along) = ([0; 3], 0);
        for (blocksize, partition_order) in [(4096u32, 6u32), (4096, 4), (4096, 3), (1152, 3), (4608, 5), (16, 0), (24, 0), (32, 1), (96, 2), (1808, 1), (512, 0), (520, 0), (4096, 0), (100, 0)] {
            for bps in [4u32, 8, 12, 16, 17, 20, 24, 25, 28, 29, 32] {
                for kind in 0..6 {
                    // Noise, full scale by turns, quiet, a slow wave, extremes and what is loud but seldom.
                    let used = if kind == 2 { bps.min(5) } else { bps };
                    let (least, most) = (i32::MIN >> (32 - used), i32::MAX >> (32 - used));
                    let block: Vec<i32> = (0..blocksize as usize)
                        .map(|i| match kind {
                            0 | 2 => (random() >> 32) as i32 >> (32 - used),
                            1 => [least, most][i % 2],
                            3 => (f64::from(most) * 0.9 * (i as f64 * 0.01).sin()) as i32,
                            4 => [least, most, 0, -1, 1][random() as usize % 5],
                            _ => if random() % 50 == 0 { most } else { 0 },
                        })
                        .collect();
                    // The buffer as the encoder has it; what is beyond the block is any sample.
                    let signal = [&[0; SIGNAL_PREFIX][..], &block, &[most]].concat();
                    let tries: Vec<Quantized> = (0..10u32)
                        .map(|i| {
                            let order = if i < 3 { [1, 12, 11][i as usize] } else { random() as u32 % 12 + 1 };
                            let precision = if i % 3 == 0 { 15 } else { 12 };
                            let mut qlp_coeff = [0; MAX_LPC_ORDER];
                            let small = if i % 2 == 0 { 0 } else { 5 };
                            qlp_coeff[..order as usize].fill_with(|| (random() >> 32) as i32 >> (32 - precision + small));
                            if i == 4 {
                                qlp_coeff[..order as usize].fill(1 << (precision - 1));
                            }
                            Quantized { qlp_coeff, order, precision, shift: (random() % 16) as i32 }
                        })
                        .collect();
                    let step = blocksize >> partition_order;
                    let wrap = frame::sums_wrap(bps, step);
                    let mut got = vec![[0; PARTITIONS]; tries.len()];
                    // Now and then with a hash, of some blocks or of enough.
                    let hashed = [0, 0, 999, 38_000][random() as usize % 4];
                    let (mut md5, mut whole) = (md5::Md5::new(), md5::Md5::new());
                    whole.update(&bytes[..hashed]);
                    let mut deferred = md5.defer(&bytes[..hashed]);
                    let done = sums(&signal, blocksize, bps, &tries, partition_order, wrap, &mut got, (hashed > 0).then_some(&mut deferred));
                    if hashed > 999 && done != 0 && blocksize == 4096 && partition_order > 2 && deferred.blocks() < hashed / 64 {
                        along += 1;
                    }
                    drop(deferred);
                    assert_eq!(md5.finalize(), whole.finalize());
                    for (i, q) in tries.iter().enumerate().filter(|(_, q)| step > q.order) {
                        let what = format!("{blocksize} in {partition_order}, {bps} bits, kind {kind}, order {}, shift {}", q.order, q.shift);
                        let (n, at) = (blocksize - q.order, SIGNAL_PREFIX + q.order as usize);
                        let mut want = vec![0; n as usize];
                        let fits = lpc::compute_residual_from_qlp_coefficients_limit_residual(&signal, at, n, &q.qlp_coeff, q.order, q.shift, &mut want);
                        if done >> i & 1 == 0 {
                            found[usize::from(fits)] += 1;
                            continue;
                        }
                        found[2] += 1;
                        assert!(fits, "{what}");
                        let mut all = vec![0; 2 * blocksize as usize];
                        frame::precompute_partition_info_sums(&want, &mut all, n, q.order, partition_order, bps);
                        assert_eq!(got[i][..1 << partition_order], all[..1 << partition_order], "{what}");
                        let mut made = vec![0; blocksize as usize];
                        assert!(residual(&signal, blocksize, bps, q, &mut made, None), "{what}");
                        assert!(made[q.order as usize..] == want, "{what}");
                        let (mut md5, mut whole) = (md5::Md5::new(), md5::Md5::new());
                        whole.update(&bytes[..700]);
                        made.fill(1);
                        assert!(residual(&signal, blocksize, bps, q, &mut made, Some(&mut md5.defer(&bytes[..700]))), "{what}");
                        assert!(made[q.order as usize..] == want && md5.finalize() == whole.finalize(), "{what}");
                    }
                }
            }
        }
        assert!(found.iter().all(|&n| n > 100) && along > 10, "{found:?}, {along}");
    }
}
