// Ported from libFLAC (src/libFLAC/stream_encoder.c: process_subframes_ and everything it
// calls; src/libFLAC/format.c: the Rice partition order limits).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! Turning one block of samples into a frame: the choice of stereo decorrelation, of a
//! predictor for each channel and of the Rice partitioning of each residual.
//!
//! Every choice follows the C code step by step: the candidates are tried in the same order,
//! compared with the same strict less-than, and estimated with the same arithmetic, because the
//! output has to be the same bytes. Variable names are those of the C functions.

use super::super::bitwriter::{BitWriter, RiceKernel};
use super::super::fixed;
use super::super::lpc::{self, bitmath, MAX_LPC_ORDER};
use super::super::md5::Deferred;
use super::framing::{self, ChannelAssignment, FrameHeader};

/// Zero samples in front of every signal buffer. The scalar code never reads them; SIMD
/// residual kernels may, as libFLAC's do (see the WATCHOUT in `resize_buffers_`).
pub const SIGNAL_PREFIX: usize = 4;
/// Samples read ahead of a block so that the last block is known to be the last (`OVERREAD_`).
pub const OVERREAD: usize = 1;

const MAX_FIXED_ORDER: u32 = fixed::MAX_FIXED_ORDER as u32;
/// `FLAC__MAX_RICE_PARTITION_ORDER`
pub const MAX_RICE_PARTITION_ORDER: u32 = 15;
/// `FLAC__MAX_EXTRA_RESIDUAL_BPS`: the maximum assumed size of the average residual magnitude
/// over the sample size.
pub(super) const MAX_EXTRA_RESIDUAL_BPS: u32 = 4;

pub(super) const ENTROPY_CODING_METHOD_TYPE_LEN: u32 = 2;
pub(super) const PARTITIONED_RICE_ORDER_LEN: u32 = 4;
pub(super) const PARTITIONED_RICE_PARAMETER_LEN: u32 = 4;
const PARTITIONED_RICE_ESCAPE_PARAMETER: u32 = 15;
const PARTITIONED_RICE2_ESCAPE_PARAMETER: u32 = 31;
const SUBFRAME_ZERO_PAD_LEN: u32 = 1;
const SUBFRAME_TYPE_LEN: u32 = 6;
const SUBFRAME_WASTED_BITS_FLAG_LEN: u32 = 1;
const SUBFRAME_LPC_QLP_COEFF_PRECISION_LEN: u32 = 4;
const SUBFRAME_LPC_QLP_SHIFT_LEN: u32 = 5;

/// The encoder's settings (the fields of `FLAC__StreamEncoderProtected` that the frame code reads).
pub struct Settings {
    pub channels: u32,
    pub bits_per_sample: u32,
    pub sample_rate: u32,
    /// The block size of the frame being encoded: the configured one, except for a shorter
    /// last frame.
    pub blocksize: u32,
    pub do_mid_side_stereo: bool,
    pub loose_mid_side_stereo: bool,
    pub max_lpc_order: u32,
    pub qlp_coeff_precision: u32,
    pub max_residual_partition_order: u32,
    /// How many parts the block is divided into for the search over windows: see [`windows`].
    pub window_parts: u32,
}

impl Settings {
    /// The largest order of a linear predictor for a block of this size.
    fn lpc_order_for(&self, blocksize: u32) -> u32 {
        self.max_lpc_order.min(blocksize - 1)
    }

    /// Only streams of more than 16 bits use RICE2 partitions.
    fn rice_parameter_limit(&self) -> u32 {
        if self.bits_per_sample > 16 { PARTITIONED_RICE2_ESCAPE_PARAMETER } else { PARTITIONED_RICE_ESCAPE_PARAMETER }
    }
}

/// `(signal, at, data_len, residual_bits_per_sample)`: see [`fixed::compute_best_predictor`].
pub type FixedEstimatorFn = fn(&[i32], usize, u32, &mut [f32; 5]) -> u32;
/// `(signal, at, data_len, order, residual)`: see [`fixed::compute_residual`].
pub type FixedResidualFn = fn(&[i32], usize, u32, u32, &mut [i32]);
/// `(input, window, out, data_len)`: see [`lpc::window_data`].
pub type WindowFn = fn(&[i32], &[f32], &mut [f64], usize);
/// `(residual, abs_residual_partition_sums, residual_samples, predictor_order,
/// max_partition_order, bps)`: see [`precompute_partition_info_sums`].
pub type PartitionSumsFn = fn(&[i32], &mut [u64], u32, u32, u32, u32);
/// `(samples, shift)`: see [`sample_range`].
pub type SampleRangeFn = fn(&[i32], u32) -> (i32, i32);
/// `(frames, shift, left, right)`: see [`deinterleave_stereo`].
pub type DeinterleaveStereoFn = fn(&[i32], u32, &mut [i32], &mut [i32]) -> (i32, i32);

/// `(abs_residual_partition_sums, residual_samples, predictor_order, rice_parameter_limit,
/// partition_order, parameters, bits)`: see [`set_partitioned_rice`].
pub type PartitionedRiceFn = fn(&[u64], u32, u32, u32, u32, &mut [u32], &mut u32) -> bool;

/// As [`FixedEstimatorFn`] for samples of up to 25 bits, with their number of bits and the MD5 to
/// work on meanwhile.
pub type HashingEstimatorFn = fn(&[i32], usize, u32, &mut [f32; 5], u32, Option<&mut Deferred<'_>>) -> u32;

/// [`fixed::compute_residual`] with the MD5 to work on meanwhile.
pub type HashingResidualFn = fn(&[i32], usize, u32, u32, &mut [i32], &mut Deferred<'_>);

/// As [`lpc::compute_residual_from_qlp_coefficients`], and also [`precompute_partition_info_sums`]
/// of the result, for samples of so many bits, up to the largest partition order.
/// False if it did neither.
pub type ResidualAndSumsFn = fn(
    &[i32],
    usize,
    u32,
    &[i32; MAX_LPC_ORDER],
    u32,
    i32,
    &mut [i32],
    &mut lpc::SignalForms,
    u32,
    u32,
    &mut [u64],
) -> bool;

/// A predictor as it is written.
#[derive(Clone, Copy)]
pub struct Quantized {
    pub qlp_coeff: [i32; MAX_LPC_ORDER],
    pub order: u32,
    pub precision: u32,
    pub shift: i32,
}

/// Room for the sums of a residual: of 64 partitions, and of all lower orders after them.
pub const PARTITIONS: usize = 64;

/// `(signal, blocksize, bps, predictors, max_partition_order, wrap, sums)`: for each predictor the sums of the magnitudes of its
/// residual in the partitions of the largest order, as [`precompute_partition_info_sums`] makes them; modulo 2^32 if `wrap`. `signal` is
/// the whole buffer. Gives a bit for each predictor it has done: the others' residuals may not fit, or it can't do them. The MD5 is to work on meanwhile.
pub type SumsFn = fn(&[i32], u32, u32, &[Quantized], u32, bool, &mut [[u64; PARTITIONS]], Option<&mut Deferred<'_>>) -> u32;
/// `(signal, blocksize, bps, predictor, residual, md5)`: the residual of a predictor that [`SumsFn`] has done, each value where its sample is
/// in the block. False if it did nothing.
pub type LaterFn = fn(&[i32], u32, u32, &Quantized, &mut [i32], Option<&mut Deferred<'_>>) -> bool;

/// `(signal, blocksize, bps, max_partition_order, bits, sums, md5)`: as [`HashingEstimatorFn`] for a whole block, and the sums of the
/// residual of the order it finds, as [`SumsFn`] gives them. None if it did nothing.
pub type FixedFn = fn(&[i32], u32, u32, u32, &mut [f32; 5], &mut [u64], Option<&mut Deferred<'_>>) -> Option<u32>;

/// For choosing a predictor by the sums alone, and making only the residual that is written.
#[derive(Clone, Copy)]
pub struct Later {
    pub fixed: FixedFn,
    pub sums: SumsFn,
    /// [`merge_sums`]
    pub merge: fn(&mut [u64], usize),
    pub residual: LaterFn,
}

/// Which of the kernels to use for a frame's autocorrelations, where there is a choice.
pub struct Arrangement {
    /// Four signals at a time.
    pub four: bool,
    /// The kernel for four is also the one for two.
    pub two: bool,
    /// The MD5 between their steps.
    pub md5: bool,
}

/// The routines with processor-specific versions, chosen once when the encoder is created
/// (libFLAC's `local_*` function pointers, and a few more). Each is a free function over
/// slices, so a SIMD version can take the place of the portable one without touching the
/// callers; a replacement must give exactly the same results.
pub struct Kernels {
    pub sample_range: SampleRangeFn,
    pub deinterleave_stereo: DeinterleaveStereoFn,
    /// None for [`deinterleave`] and then `sample_range`.
    pub deinterleave: Option<DeinterleaveFn>,
    pub pack_frames: Option<PackFn>,
    pub lpc_window_data: WindowFn,
    pub lpc_compute_autocorrelation: lpc::AutocorrelationFn,
    /// Two autocorrelations at once, where that is faster than one after the other.
    pub lpc_compute_autocorrelation_pair: Option<lpc::AutocorrelationPairFn>,
    /// Four at once, where that is faster still.
    pub lpc_compute_autocorrelation_four: Option<lpc::AutocorrelationFourFn>,
    /// Asked for every frame, with the largest lag.
    pub autocorrelation_arrangement: fn(u32) -> Arrangement,
    /// The predictors of four channels at once.
    pub lpc_compute_lp_coefficients_four: Option<lpc::CoefficientsFourFn>,
    /// The pair routine gains from signals held twice ([`lpc::Windowed`]) by more than
    /// making the second copy costs.
    pub lpc_autocorrelation_pair_wants_twins: bool,
    pub fixed_compute_best_predictor: FixedEstimatorFn,
    pub fixed_compute_best_predictor_wide: FixedEstimatorFn,
    pub fixed_compute_best_predictor_limit_residual: FixedEstimatorFn,
    /// In place of the first two, if there is one.
    pub fixed_compute_best_predictor_hashing: Option<HashingEstimatorFn>,
    pub fixed_compute_residual_hashing: Option<HashingResidualFn>,
    pub lpc_compute_residual_and_sums: Option<ResidualAndSumsFn>,
    pub fixed_compute_residual: FixedResidualFn,
    pub lpc_compute_residual_from_qlp_coefficients: lpc::ResidualFn,
    pub lpc_compute_residual_from_qlp_coefficients_64bit: lpc::ResidualFn,
    pub lpc_compute_residual_from_qlp_coefficients_16bit: lpc::ResidualFn,
    pub lpc_compute_residual_from_qlp_coefficients_limit_residual: lpc::LimitResidualFn,
    pub precompute_partition_info_sums: PartitionSumsFn,
    /// None for [`set_partitioned_rice`], which is then compiled in line.
    pub set_partitioned_rice: Option<PartitionedRiceFn>,
    /// None where each predictor's residual is made when it is tried.
    pub later: Option<Later>,
    /// For the frame's bit writer: see [`RiceKernel`].
    pub write_rice: Option<RiceKernel>,
}

impl Kernels {
    /// The portable kernels. `max_lpc_order` picks the autocorrelation routine, as in C.
    pub fn scalar(max_lpc_order: u32) -> Kernels {
        let residual: lpc::ResidualFn = |signal, at, n, c, order, shift, out, _| {
            lpc::compute_residual_from_qlp_coefficients(signal, at, n, c, order, shift, out)
        };
        Kernels {
            sample_range,
            deinterleave_stereo,
            deinterleave: None,
            pack_frames: None,
            lpc_window_data: lpc::window_data,
            lpc_compute_autocorrelation: lpc::autocorrelation_kernel(max_lpc_order + 1),
            lpc_compute_autocorrelation_pair: None,
            lpc_compute_autocorrelation_four: None,
            autocorrelation_arrangement: |_| Arrangement { four: true, two: false, md5: true },
            lpc_compute_lp_coefficients_four: None,
            lpc_autocorrelation_pair_wants_twins: false,
            fixed_compute_best_predictor: fixed::compute_best_predictor,
            fixed_compute_best_predictor_wide: fixed::compute_best_predictor_wide,
            fixed_compute_best_predictor_limit_residual: fixed::compute_best_predictor_limit_residual,
            fixed_compute_best_predictor_hashing: None,
            fixed_compute_residual_hashing: None,
            lpc_compute_residual_and_sums: None,
            fixed_compute_residual: fixed::compute_residual,
            lpc_compute_residual_from_qlp_coefficients: residual,
            lpc_compute_residual_from_qlp_coefficients_64bit: |signal, at, n, c, order, shift, out, _| {
                lpc::compute_residual_from_qlp_coefficients_wide(signal, at, n, c, order, shift, out)
            },
            // libFLAC's scalar build has no separate routine for 16-bit samples either
            lpc_compute_residual_from_qlp_coefficients_16bit: residual,
            lpc_compute_residual_from_qlp_coefficients_limit_residual: |signal, at, n, c, order, shift, out, _| {
                lpc::compute_residual_from_qlp_coefficients_limit_residual(signal, at, n, c, order, shift, out)
            },
            precompute_partition_info_sums,
            set_partitioned_rice: None,
            later: None,
            write_rice: None,
        }
    }

    /// The fastest kernels this processor can run, or the portable ones if
    /// `portable_code_only` is set. The choice does not change what the encoder writes.
    pub fn new(max_lpc_order: u32, portable_code_only: bool) -> Kernels {
        #[allow(unused_mut)]
        let mut kernels = Kernels::scalar(max_lpc_order);
        #[cfg(target_arch = "x86_64")]
        if !portable_code_only {
            super::x86::install(&mut kernels, max_lpc_order);
        }
        #[cfg(target_arch = "aarch64")]
        if !portable_code_only {
            super::arm::install(&mut kernels, max_lpc_order);
        }
        let _ = portable_code_only;
        kernels
    }
}

/// The smallest and the largest of the samples as they are after a shift right by `shift`
/// (and of 0): for checking the input against the range of the configured sample size.
#[inline(always)]
pub fn sample_range(samples: &[i32], shift: u32) -> (i32, i32) {
    let (mut smallest, mut largest) = (0i32, 0i32);
    for &v in samples {
        let v = v >> shift;
        smallest = smallest.min(v);
        largest = largest.max(v);
    }
    (smallest, largest)
}

/// Interleaved stereo samples, each shifted right by `shift`, to a buffer for each channel. Gives
/// their range as well, as [`sample_range`] does: a block is as large as the processor's nearest
/// cache, so it is better gone through once.
#[inline(always)]
pub fn deinterleave_stereo(frames: &[i32], shift: u32, left: &mut [i32], right: &mut [i32]) -> (i32, i32) {
    debug_assert!(frames.len() == 2 * left.len() && left.len() == right.len());
    let (mut smallest, mut largest) = (0i32, 0i32);
    for ((l, r), f) in left.iter_mut().zip(right.iter_mut()).zip(frames.chunks_exact(2)) {
        *l = f[0] >> shift;
        *r = f[1] >> shift;
        smallest = smallest.min(*l).min(*r);
        largest = largest.max(*l).max(*r);
    }
    (smallest, largest)
}

/// [`deinterleave`] that gives the samples' range as well, as [`sample_range`] does.
pub type DeinterleaveFn = fn(frames: &[i32], shift: u32, signals: &mut [Vec<i32>], at: usize) -> (i32, i32);

/// Samples of channels as the bytes the MD5 is of: interleaved, of each its low `bytes` ones, the least significant first. `out`
/// must have room for sixteen bytes more. Gives how many frames it has done, from the first on; it may leave some at the end.
pub type PackFn = fn(planes: &[&[i32]], bytes: usize, out: &mut [u8]) -> usize;

/// Interleaved samples of `C` channels, each shifted right by `shift`, to the channels'
/// buffers from index `at` on. Frame by frame, so that the input is read once.
#[inline(always)]
fn deinterleave_channels<const C: usize>(frames: &[i32], shift: u32, signals: &mut [Vec<i32>], at: usize) {
    let n = frames.len() / C;
    let mut signals = signals.iter_mut();
    let mut channels: [&mut [i32]; C] = std::array::from_fn(|_| match signals.next() {
        Some(signal) => &mut signal[at..at + n],
        None => Default::default(),
    });
    for (i, frame) in frames.chunks_exact(C).enumerate() {
        for (channel, &v) in channels.iter_mut().zip(frame) {
            channel[i] = v >> shift;
        }
    }
}

/// Interleaved samples of any number of channels, each shifted right by `shift`, to the
/// channels' buffers from index `at` on (for three channels or more; one or two are simpler
/// done in place).
pub fn deinterleave(frames: &[i32], shift: u32, signals: &mut [Vec<i32>], at: usize) {
    match signals.len() {
        3 => deinterleave_channels::<3>(frames, shift, signals, at),
        4 => deinterleave_channels::<4>(frames, shift, signals, at),
        5 => deinterleave_channels::<5>(frames, shift, signals, at),
        6 => deinterleave_channels::<6>(frames, shift, signals, at),
        7 => deinterleave_channels::<7>(frames, shift, signals, at),
        8 => deinterleave_channels::<8>(frames, shift, signals, at),
        channels => {
            let n = frames.len() / channels.max(1);
            for (channel, signal) in signals.iter_mut().enumerate() {
                for (d, f) in signal[at..at + n].iter_mut().zip(frames.chunks_exact(channels)) {
                    *d = f[channel] >> shift;
                }
            }
        }
    }
}

/// One autocorrelation that the search over windows calls for: that of the whole block under
/// the window, or of one part of the block under the ends of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutocorrelationTask {
    /// 1 for the whole block, otherwise the number of parts the block is cut into.
    pub parts: u32,
    /// Which of the parts.
    pub part: u32,
}

/// One step of the search over windows, which tries a predictor: that of a task, or (`punchout`) of the whole
/// block without its part, whose autocorrelation is the difference of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// Index of the task.
    task: usize,
    punchout: bool,
}

/// The autocorrelations each subframe needs for a block of `blocksize`, and the steps of the search, in
/// order: the block, then its halves, then thirds and so on up to `parts` parts, each of these followed by
/// the block without it (which for halves would be almost the same as the other half). This is
/// `subdivide_tukey`, and with one part `tukey`.
pub fn windows(parts: u32, blocksize: u32) -> (Vec<AutocorrelationTask>, Vec<Step>) {
    let mut tasks = vec![AutocorrelationTask { parts: 1, part: 0 }];
    let mut steps = vec![Step { task: 0, punchout: false }];
    // As little gain is expected from linear prediction on parts of 32 samples or fewer, there are none.
    for parts in (2..=parts).filter(|parts| blocksize / parts > 32) {
        for part in 0..parts {
            steps.push(Step { task: tasks.len(), punchout: false });
            if parts > 2 {
                steps.push(Step { task: tasks.len(), punchout: true });
            }
            tasks.push(AutocorrelationTask { parts, part });
        }
    }
    (tasks, steps)
}

/// What stays fixed while a frame is encoded.
pub struct Shared {
    pub s: Settings,
    pub k: Kernels,
    /// The window, for the current block size.
    pub window: Vec<f32>,
    /// See [`windows`], for the current block size. Empty without linear prediction.
    pub autocorrelation_tasks: Vec<AutocorrelationTask>,
    pub steps: Vec<Step>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubframeType {
    Constant,
    Verbatim,
    Fixed,
    Lpc,
}

/// One candidate encoding of a channel (`FLAC__Subframe`). The residual and the Rice parameters
/// are in the [`SubframeWork`] slot with the same index.
#[derive(Clone)]
pub struct Subframe {
    pub kind: SubframeType,
    pub wasted_bits: u32,
    /// The value of a constant subframe.
    pub constant: i64,
    /// Predictor order of a fixed or LPC subframe.
    pub order: u32,
    pub warmup: [i64; MAX_LPC_ORDER],
    pub qlp_coeff_precision: u32,
    pub quantization_level: i32,
    pub qlp_coeff: [i32; MAX_LPC_ORDER],
    /// The residual uses 5-bit Rice parameters (`PARTITIONED_RICE2`).
    pub rice2: bool,
    pub partition_order: u32,
}

impl Subframe {
    fn new() -> Subframe {
        Subframe {
            kind: SubframeType::Verbatim,
            wasted_bits: 0,
            constant: 0,
            order: 0,
            warmup: [0; MAX_LPC_ORDER],
            qlp_coeff_precision: 0,
            quantization_level: 0,
            qlp_coeff: [0; MAX_LPC_ORDER],
            rice2: false,
            partition_order: 0,
        }
    }
}

/// The workspace of one channel: two candidate subframes (the best so far and the one being
/// tried) with their residuals and Rice parameters.
pub struct SubframeWork {
    pub subframe: [Subframe; 2],
    pub residual: [Vec<i32>; 2],
    pub rice_parameters: [Vec<u32>; 2],
    /// Whether `residual` is still to be made, by [`Later`].
    pub without_residual: [bool; 2],
    /// Index (0 or 1) of the best candidate.
    pub best_subframe: usize,
    /// Size in bits of the best candidate.
    pub best_bits: u32,
    /// The effective bits per sample of this channel: stream bps, less wasted bits, plus one
    /// for a side channel.
    pub bps: u32,
}

impl SubframeWork {
    pub fn new(blocksize: usize, max_residual_partition_order: u32) -> SubframeWork {
        let parameters = 1usize << max_residual_partition_order;
        SubframeWork {
            subframe: [Subframe::new(), Subframe::new()],
            residual: [vec![0; blocksize], vec![0; blocksize]],
            rice_parameters: [vec![0; parameters], vec![0; parameters]],
            without_residual: [false; 2],
            best_subframe: 0,
            best_bits: 0,
            bps: 0,
        }
    }
}

/// Buffers shared by all channels of a frame.
pub struct Scratch {
    /// the integer_signal[] * current window[], for two signals at a time
    pub windowed_signal: [lpc::Windowed; 2],
    /// The autocorrelations of the (up to four) subframes being worked on: a row for each of
    /// [`Shared::autocorrelation_tasks`].
    pub autoc: [Vec<[f64; MAX_LPC_ORDER + 1]>; 4],
    /// What [`predictors_of_four`] has found: for each of [`Shared::steps`].
    pub predictors: Vec<Option<[Predictor; 4]>>,
    /// Its workspace: kept, as clearing it for every frame takes longer than some levels gain.
    pub lpc_of_four: Box<[[[f64; 4]; MAX_LPC_ORDER]; MAX_LPC_ORDER]>,
    /// Layouts of the samples of the subframe being worked on, for the residual kernels.
    pub forms: lpc::SignalForms,
    /// workspace where the sum of abs(candidate residual) for each partition is stored
    pub abs_residual_partition_sums: Vec<u64>,
    /// Row `i` holds the float predictor coefficients of order `i + 1`.
    pub lp_coeff: Vec<[f32; MAX_LPC_ORDER]>,
    /// `partitioned_rice_contents_extra`: the Rice parameters of the best partition order so
    /// far and of the one being tried.
    pub rice_extra: [Vec<u32>; 2],
    /// The predictors to try on the subframe being worked on, and what [`Later`] has found of them.
    pub tries: Vec<Quantized>,
    pub sums: Vec<[u64; PARTITIONS]>,
    /// What [`Later`] makes at the end.
    pub residual: Vec<i32>,
}

/// The predictor of the order guessed to be the best for one channel under one window.
#[derive(Clone, Copy)]
pub struct Predictor {
    order: u32,
    error: f64,
    lp_coeff: [f32; MAX_LPC_ORDER],
}

/// All the per-frame storage (`FLAC__StreamEncoderThreadTask`).
pub struct Buffers {
    /// The input, one buffer per channel: [`SIGNAL_PREFIX`] zeros, then the block, then
    /// [`OVERREAD`] samples.
    pub integer_signal: Vec<Vec<i32>>,
    /// Mid and side of a stereo block, laid out like `integer_signal`.
    pub integer_signal_mid_side: [Vec<i32>; 2],
    /// 33-bit side for 32-bit stereo decorrelation
    pub integer_signal_33bit_side: Vec<i64>,
    pub work: Vec<SubframeWork>,
    pub work_mid_side: Vec<SubframeWork>,
    pub scratch: Scratch,
}

impl Buffers {
    pub fn new(s: &Settings) -> Buffers {
        let blocksize = s.blocksize as usize;
        let signal_len = SIGNAL_PREFIX + blocksize + OVERREAD;
        let stereo = s.do_mid_side_stereo;
        let parameters = 1usize << s.max_residual_partition_order;
        Buffers {
            integer_signal: (0..s.channels).map(|_| vec![0; signal_len]).collect(),
            integer_signal_mid_side: [
                vec![0; if stereo { signal_len } else { 0 }],
                vec![0; if stereo { signal_len } else { 0 }],
            ],
            integer_signal_33bit_side: vec![0; if stereo && s.bits_per_sample == 32 { signal_len } else { 0 }],
            work: (0..s.channels).map(|_| SubframeWork::new(blocksize, s.max_residual_partition_order)).collect(),
            work_mid_side: (0..if stereo { 2 } else { 0 })
                .map(|_| SubframeWork::new(blocksize, s.max_residual_partition_order))
                .collect(),
            scratch: Scratch {
                windowed_signal: [
                    lpc::Windowed::new(if s.max_lpc_order > 0 { blocksize } else { 0 }),
                    lpc::Windowed::new(if s.max_lpc_order > 0 { blocksize } else { 0 }),
                ],
                autoc: Default::default(),
                predictors: Vec::new(),
                lpc_of_four: Box::new([[[0.0; 4]; MAX_LPC_ORDER]; MAX_LPC_ORDER]),
                forms: lpc::SignalForms::default(),
                // the *2 is an approximation to the series 1 + 1/2 + 1/4 + ... that sums tree occupies in a flat array
                abs_residual_partition_sums: vec![0; blocksize * 2],
                lp_coeff: vec![[0.0; MAX_LPC_ORDER]; if s.max_lpc_order > 0 { MAX_LPC_ORDER } else { 0 }],
                rice_extra: [vec![0; parameters], vec![0; parameters]],
                tries: Vec::new(),
                sums: Vec::new(),
                residual: Vec::new(),
            },
        }
    }
}

/// A channel's samples: 32-bit, or 64-bit for the 33-bit side channel of 32-bit stereo. The
/// slice is the whole buffer, [`SIGNAL_PREFIX`] included.
#[derive(Clone, Copy)]
pub enum Signal<'a> {
    Narrow(&'a [i32]),
    Wide(&'a [i64]),
}

/// `FLAC__format_get_max_rice_partition_order_from_blocksize`
pub fn get_max_rice_partition_order_from_blocksize(mut blocksize: u32) -> u32 {
    let mut max_rice_partition_order = 0u32;
    while blocksize & 1 == 0 {
        max_rice_partition_order += 1;
        blocksize >>= 1;
    }
    MAX_RICE_PARTITION_ORDER.min(max_rice_partition_order)
}

/// `FLAC__format_get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order`
pub fn get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(
    limit: u32,
    blocksize: u32,
    predictor_order: u32,
) -> u32 {
    let mut max_rice_partition_order = limit;
    while max_rice_partition_order > 0 && (blocksize >> max_rice_partition_order) <= predictor_order {
        max_rice_partition_order -= 1;
    }
    max_rice_partition_order
}

/// `process_subframes_`: encodes the block in `bufs.integer_signal` into `frame` (header and
/// subframes; the caller pads and adds the CRC). False on a framing error.
///
/// The signal buffers are changed: wasted bits are shifted out in place.
///
/// `md5` is the block's audio waiting to be hashed, if the caller has left that for later:
/// the autocorrelation kernels, and on x86-64 those of the fixed predictors, hash what they can
/// of it as they go (see [`lpc::AutocorrelationPairFn`]). It has no bearing on the frame.
pub fn process_subframes(
    shared: &Shared,
    bufs: &mut Buffers,
    frame: &mut BitWriter,
    current_frame_number: u32,
    mut md5: Option<&mut Deferred<'_>>,
) -> bool {
    let s = &shared.s;
    let blocksize = s.blocksize;
    let n = blocksize as usize;
    let Buffers { integer_signal, integer_signal_mid_side, integer_signal_33bit_side, work, work_mid_side, scratch } =
        bufs;

    let max_partition_order = get_max_rice_partition_order_from_blocksize(blocksize).min(s.max_residual_partition_order);

    // Setup the frame
    let mut frame_header = FrameHeader {
        blocksize,
        sample_rate: s.sample_rate,
        channels: s.channels,
        channel_assignment: ChannelAssignment::Independent, // the default unless the encoder determines otherwise
        bits_per_sample: s.bits_per_sample,
        frame_number: current_frame_number,
    };

    // Figure out what channel assignments to try
    let (do_independent, do_mid_side);
    if s.do_mid_side_stereo {
        if s.loose_mid_side_stereo {
            let (mut sum_abs_lr, mut sum_abs_ms) = (0u64, 0u64);
            let left = &integer_signal[0][SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            let right = &integer_signal[1][SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            if s.bits_per_sample < 25 {
                for (l, r) in left.windows(2).zip(right.windows(2)) {
                    let prediction_left = l[1].wrapping_sub(l[0]);
                    let prediction_right = r[1].wrapping_sub(r[0]);
                    // The sums are C ints, converted to 64 bits when added.
                    sum_abs_lr = sum_abs_lr.wrapping_add(
                        prediction_left.wrapping_abs().wrapping_add(prediction_right.wrapping_abs()) as i64 as u64,
                    );
                    sum_abs_ms = sum_abs_ms.wrapping_add(
                        (prediction_left.wrapping_add(prediction_right) >> 1)
                            .wrapping_abs()
                            .wrapping_add(prediction_left.wrapping_sub(prediction_right).wrapping_abs())
                            as i64 as u64,
                    );
                }
            } else {
                // bps 25 or higher
                for (l, r) in left.windows(2).zip(right.windows(2)) {
                    let prediction_left = i64::from(l[1]) - i64::from(l[0]);
                    let prediction_right = i64::from(r[1]) - i64::from(r[0]);
                    sum_abs_lr = sum_abs_lr
                        .wrapping_add(prediction_left.unsigned_abs())
                        .wrapping_add(prediction_right.unsigned_abs());
                    sum_abs_ms = sum_abs_ms
                        .wrapping_add(((prediction_left + prediction_right) >> 1).unsigned_abs())
                        .wrapping_add((prediction_left - prediction_right).unsigned_abs());
                }
            }
            if sum_abs_lr < sum_abs_ms {
                do_independent = true;
                do_mid_side = false;
                frame_header.channel_assignment = ChannelAssignment::Independent;
            } else {
                do_independent = false;
                do_mid_side = true;
                frame_header.channel_assignment = ChannelAssignment::MidSide;
            }
        } else {
            do_independent = true;
            do_mid_side = true;
        }
    } else {
        do_independent = true;
        do_mid_side = false;
    }

    // Prepare mid-side signals if applicable
    if do_mid_side {
        let (mid, side) = integer_signal_mid_side.split_at_mut(1);
        let (mid, side) = (&mut mid[0], &mut side[0]);
        if s.bits_per_sample < 32 {
            let left = &integer_signal[0][SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            let right = &integer_signal[1][SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            let mid = &mut mid[SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            let side = &mut side[SIGNAL_PREFIX..SIGNAL_PREFIX + n];
            for (((m, sd), &l), &r) in mid.iter_mut().zip(side.iter_mut()).zip(left).zip(right) {
                *sd = l.wrapping_sub(r);
                *m = l.wrapping_add(r) >> 1; // NOTE: not the same as 'mid = (signal[0][j] + signal[1][j]) / 2' !
            }
        } else {
            // i <= blocksize: C includes the overread sample here, which nothing uses.
            let left = &integer_signal[0][SIGNAL_PREFIX..SIGNAL_PREFIX + n + OVERREAD];
            let right = &integer_signal[1][SIGNAL_PREFIX..SIGNAL_PREFIX + n + OVERREAD];
            let mid = &mut mid[SIGNAL_PREFIX..SIGNAL_PREFIX + n + OVERREAD];
            let side = &mut integer_signal_33bit_side[SIGNAL_PREFIX..SIGNAL_PREFIX + n + OVERREAD];
            for (((m, sd), &l), &r) in mid.iter_mut().zip(side.iter_mut()).zip(left).zip(right) {
                *sd = i64::from(l) - i64::from(r);
                *m = ((i64::from(l) + i64::from(r)) >> 1) as i32;
            }
        }
    }

    // Check for wasted bits; set effective bps for each subframe
    if do_independent {
        for channel in 0..s.channels as usize {
            let mut w = get_wasted_bits(&mut integer_signal[channel][SIGNAL_PREFIX..SIGNAL_PREFIX + n]);
            if w > s.bits_per_sample {
                w = s.bits_per_sample;
            }
            work[channel].subframe[0].wasted_bits = w;
            work[channel].subframe[1].wasted_bits = w;
            work[channel].bps = s.bits_per_sample - w;
        }
    }
    if do_mid_side {
        for channel in 0..2usize {
            let mut w = if s.bits_per_sample < 32 || channel == 0 {
                get_wasted_bits(&mut integer_signal_mid_side[channel][SIGNAL_PREFIX..SIGNAL_PREFIX + n])
            } else {
                get_wasted_bits_wide(
                    &integer_signal_33bit_side[SIGNAL_PREFIX..SIGNAL_PREFIX + n],
                    &mut integer_signal_mid_side[channel][SIGNAL_PREFIX..SIGNAL_PREFIX + n],
                )
            };
            if w > s.bits_per_sample {
                w = s.bits_per_sample;
            }
            work_mid_side[channel].subframe[0].wasted_bits = w;
            work_mid_side[channel].subframe[1].wasted_bits = w;
            work_mid_side[channel].bps = s.bits_per_sample - w + if channel == 0 { 0 } else { 1 };
        }
    }

    // First do a normal encoding pass of each independent channel
    //
    // (C does one channel after the other. Here they go two or four at a time where that changes
    // nothing, so that their autocorrelations can be computed together.)
    let together = if shared.k.lpc_compute_autocorrelation_four.is_some() { 4 } else { 2 };
    // left, right, mid and side in one go
    let all_four = together == 4 && do_independent && do_mid_side;
    if do_independent && !all_four {
        for (group, samples) in work.chunks_mut(together).zip(integer_signal.chunks(together)) {
            let mut signals = [Signal::Narrow(&samples[0]); 4];
            for (signal, samples) in signals.iter_mut().zip(samples) {
                *signal = Signal::Narrow(samples);
            }
            process_subframe_group(
                shared,
                scratch,
                max_partition_order,
                blocksize,
                &signals[..group.len()],
                &mut group.iter_mut().collect::<Vec<_>>(),
                md5.as_deref_mut(),
            );
        }
    }

    // Now do mid and side channels if requested
    if do_mid_side {
        let mid = Signal::Narrow(&integer_signal_mid_side[0]);
        let side = if work_mid_side[1].bps <= 32 {
            Signal::Narrow(&integer_signal_mid_side[1])
        } else {
            Signal::Wide(integer_signal_33bit_side)
        };
        let signals = [Signal::Narrow(&integer_signal[0]), Signal::Narrow(&integer_signal[s.channels as usize - 1]), mid, side];
        // the first two only if they haven't been done
        let done = if all_four { 0 } else { 2 };
        process_subframe_group(
            shared,
            scratch,
            max_partition_order,
            blocksize,
            &signals[done..],
            &mut work[..2 - done].iter_mut().chain(work_mid_side.iter_mut()).collect::<Vec<_>>(),
            md5.as_deref_mut(),
        );
    }

    // Compose the frame bitbuffer
    if (do_independent && do_mid_side) || s.loose_mid_side_stereo {
        if !s.loose_mid_side_stereo {
            // We have to figure out which channel assignent results in the smallest frame
            let bits = [
                work[0].best_bits.wrapping_add(work[1].best_bits),
                work[0].best_bits.wrapping_add(work_mid_side[1].best_bits),
                work[1].best_bits.wrapping_add(work_mid_side[1].best_bits),
                work_mid_side[0].best_bits.wrapping_add(work_mid_side[1].best_bits),
            ];
            let assignments = [
                ChannelAssignment::Independent,
                ChannelAssignment::LeftSide,
                ChannelAssignment::RightSide,
                ChannelAssignment::MidSide,
            ];
            let mut channel_assignment = ChannelAssignment::Independent;
            let mut min_bits = bits[0];
            for ca in 1..=3 {
                if bits[ca] < min_bits {
                    min_bits = bits[ca];
                    channel_assignment = assignments[ca];
                }
            }
            frame_header.channel_assignment = channel_assignment;
        }

        if !framing::frame_add_header(&frame_header, frame) {
            return false;
        }

        // (workspace, signal) of the two subframes
        let mid_side_signal = |channel: usize| {
            if work_mid_side[channel].bps <= 32 {
                Signal::Narrow(&integer_signal_mid_side[channel])
            } else {
                Signal::Wide(integer_signal_33bit_side)
            }
        };
        let independent = |channel: usize| (&work[channel], Signal::Narrow(&integer_signal[channel]));
        let (left, right) = match frame_header.channel_assignment {
            ChannelAssignment::Independent => (independent(0), independent(1)),
            ChannelAssignment::LeftSide => (independent(0), (&work_mid_side[1], mid_side_signal(1))),
            ChannelAssignment::RightSide => ((&work_mid_side[1], mid_side_signal(1)), independent(1)),
            ChannelAssignment::MidSide => {
                ((&work_mid_side[0], mid_side_signal(0)), (&work_mid_side[1], mid_side_signal(1)))
            }
        };

        for (w, signal) in [left, right] {
            if !add_subframe(shared, blocksize, w, signal, &mut scratch.residual, frame, md5.as_deref_mut()) {
                return false;
            }
        }
    } else {
        if !framing::frame_add_header(&frame_header, frame) {
            return false;
        }
        for channel in 0..s.channels as usize {
            if !add_subframe(shared, blocksize, &work[channel], Signal::Narrow(&integer_signal[channel]), &mut scratch.residual, frame, md5.as_deref_mut()) {
                return false;
            }
        }
    }

    true
}

/// `add_subframe_` for the best candidate of a channel. `made` is room for its residual, where that is yet to be made.
fn add_subframe(shared: &Shared, blocksize: u32, work: &SubframeWork, signal: Signal<'_>, made: &mut Vec<i32>, frame: &mut BitWriter, md5: Option<&mut Deferred<'_>>) -> bool {
    let best = work.best_subframe;
    let subframe = &work.subframe[best];
    let mut residual = &work.residual[best][..];
    if let (true, SubframeType::Fixed | SubframeType::Lpc, Signal::Narrow(signal), Some(later)) = (work.without_residual[best], subframe.kind, signal, shared.k.later) {
        let (n, order) = (blocksize - subframe.order, subframe.order as usize);
        let at = SIGNAL_PREFIX + order;
        made.resize(blocksize as usize, 0);
        if subframe.kind == SubframeType::Fixed {
            (shared.k.fixed_compute_residual)(signal, at, n, subframe.order, &mut made[order..]);
        } else {
            let q = Quantized { qlp_coeff: subframe.qlp_coeff, order: subframe.order, precision: subframe.qlp_coeff_precision, shift: subframe.quantization_level };
            if !(later.residual)(signal, blocksize, work.bps, &q, made, md5) {
                lpc::compute_residual_from_qlp_coefficients_wide(signal, at, n, &q.qlp_coeff, q.order, q.shift, &mut made[order..]);
            }
        }
        residual = &made[order..];
    }
    framing::add_subframe(
        blocksize,
        work.bps,
        subframe,
        residual,
        &work.rice_parameters[best],
        signal,
        frame,
    )
}

/// `process_subframe_` for up to four channels: finds the smallest encoding of each. The
/// result is in each channel's `work`: `best_subframe` and `best_bits`.
///
/// C goes through a channel from start to finish: verbatim, constant, the fixed predictors,
/// then linear prediction with every window. Here the steps up to the fixed predictors are
/// done for all the channels, then the autocorrelations that linear prediction will ask for are
/// computed together (see [`lpc::AutocorrelationPairFn`]), then linear prediction is
/// done for each. A channel's steps are the same and in the same order, and no step reads
/// anything of another channel, so the result is the same.
fn process_subframe_group(
    shared: &Shared,
    scratch: &mut Scratch,
    max_partition_order: u32,
    blocksize: u32,
    signals: &[Signal<'_>],
    work: &mut [&mut SubframeWork],
    mut md5: Option<&mut Deferred<'_>>,
) {
    debug_assert!(signals.len() == work.len() && work.len() <= 4);
    let s = &shared.s;
    let mut try_lpc = [false; 4];
    for ((signal, work), try_lpc) in signals.iter().zip(work.iter_mut()).zip(try_lpc.iter_mut()) {
        *try_lpc = process_subframe_fixed(
            shared,
            scratch,
            max_partition_order,
            blocksize,
            *signal,
            work,
            // With many lags the autocorrelations have room for all of it.
            if s.max_lpc_order > 8 { None } else { md5.as_deref_mut() },
        );
    }

    if try_lpc.contains(&true) {
        compute_autocorrelations(shared, scratch, blocksize, signals, &try_lpc, md5.as_deref_mut());
        scratch.predictors.clear();
        if let (Some(four), [true, true, true, true], [a, b, c, d]) =
            (shared.k.lpc_compute_lp_coefficients_four, try_lpc, &work[..])
        {
            predictors_of_four(shared, scratch, blocksize, [a.bps, b.bps, c.bps, d.bps], four);
        }
        for (i, (signal, work)) in signals.iter().zip(work.iter_mut()).enumerate() {
            if try_lpc[i] {
                process_subframe_lpc(shared, scratch, i, max_partition_order, blocksize, *signal, work, md5.as_deref_mut());
            }
        }
    }
}

/// The first part of `process_subframe_`: the verbatim, constant and fixed subframes. Leaves
/// the best so far in `work` and returns true if linear prediction is to be tried as well.
#[allow(clippy::too_many_arguments)]
fn process_subframe_fixed(
    shared: &Shared,
    scratch: &mut Scratch,
    max_partition_order: u32,
    blocksize: u32,
    signal: Signal<'_>,
    work: &mut SubframeWork,
    mut md5: Option<&mut Deferred<'_>>,
) -> bool {
    let s = &shared.s;
    let k = &shared.k;
    let subframe_bps = work.bps;
    let mut try_lpc = false;
    let mut fixed_residual_bits_per_sample = [0.0f32; 5];

    // verbatim subframe is the baseline against which we measure other compressed subframes
    let mut best_subframe = 0usize;
    let mut best_bits = evaluate_verbatim_subframe(blocksize, subframe_bps, &mut work.subframe[best_subframe]);

    if blocksize > MAX_FIXED_ORDER {
        // The next formula determines when to use a 64-bit accumulator
        // for the error of a fixed predictor, and when a 32-bit one. As
        // the error of a 4th order predictor for a given sample is the
        // sum of 17 sample values (1+4+6+4+1) and there are blocksize -
        // order error values to be summed, the maximum total error is
        // maximum_sample_value * (blocksize - order) * 17. As ilog2(x)
        // calculates floor(2log(x)), the result must be 31 or lower
        let at = SIGNAL_PREFIX + MAX_FIXED_ORDER as usize;
        let data_len = blocksize - MAX_FIXED_ORDER;
        // (With one window the MD5 has no better company than the residual's making.)
        let with_sums = match (signal, k.later) {
            (Signal::Narrow(signal), Some(later)) if shared.steps.len() > 1 => {
                let (bits, sums) = (&mut fixed_residual_bits_per_sample, &mut scratch.abs_residual_partition_sums);
                (later.fixed)(signal, blocksize, subframe_bps, max_partition_order, bits, sums, md5.as_deref_mut())
            }
            _ => None,
        };
        let guess_fixed_order = match signal {
            _ if with_sums.is_some() => with_sums.unwrap_or_default(),
            Signal::Narrow(signal) => {
                if let (Some(kernel), ..=25) = (k.fixed_compute_best_predictor_hashing, subframe_bps) {
                    kernel(signal, at, data_len, &mut fixed_residual_bits_per_sample, subframe_bps, md5.as_deref_mut())
                } else if subframe_bps < 28 {
                    if subframe_bps + bitmath::ilog2((blocksize - MAX_FIXED_ORDER) * 17) < 32 {
                        (k.fixed_compute_best_predictor)(signal, at, data_len, &mut fixed_residual_bits_per_sample)
                    } else {
                        (k.fixed_compute_best_predictor_wide)(signal, at, data_len, &mut fixed_residual_bits_per_sample)
                    }
                } else {
                    (k.fixed_compute_best_predictor_limit_residual)(
                        signal,
                        at,
                        data_len,
                        &mut fixed_residual_bits_per_sample,
                    )
                }
            }
            Signal::Wide(signal) => fixed::compute_best_predictor_limit_residual(
                signal,
                at,
                data_len,
                &mut fixed_residual_bits_per_sample,
            ),
        };

        // check for constant subframe
        let mut signal_is_constant = false;
        if f64::from(fixed_residual_bits_per_sample[1]) == 0.0 {
            // the above means it's possible all samples are the same value; now double-check it:
            signal_is_constant = match signal {
                Signal::Narrow(signal) => {
                    let block = &signal[SIGNAL_PREFIX..SIGNAL_PREFIX + blocksize as usize];
                    block.iter().all(|&v| v == block[0])
                }
                Signal::Wide(signal) => {
                    let block = &signal[SIGNAL_PREFIX..SIGNAL_PREFIX + blocksize as usize];
                    block.iter().all(|&v| v == block[0])
                }
            };
        }
        if signal_is_constant {
            let value = match signal {
                Signal::Narrow(signal) => i64::from(signal[SIGNAL_PREFIX]),
                Signal::Wide(signal) => signal[SIGNAL_PREFIX],
            };
            let candidate_bits = evaluate_constant_subframe(value, subframe_bps, &mut work.subframe[1 - best_subframe]);
            if candidate_bits < best_bits {
                best_subframe = 1 - best_subframe;
                best_bits = candidate_bits;
            }
        } else {
            // encode fixed, if there is a point in trying
            if fixed_residual_bits_per_sample[guess_fixed_order as usize] < subframe_bps as f32 {
                let candidate = 1 - best_subframe;
                work.without_residual[candidate] = with_sums.is_some();
                let candidate_bits = evaluate_fixed_subframe(
                    k,
                    scratch,
                    signal,
                    &mut work.residual[candidate],
                    blocksize,
                    subframe_bps,
                    guess_fixed_order,
                    s.rice_parameter_limit(),
                    max_partition_order,
                    &mut work.subframe[candidate],
                    &mut work.rice_parameters[candidate],
                    md5,
                    with_sums.is_some(),
                );
                if candidate_bits < best_bits {
                    best_subframe = candidate;
                    best_bits = candidate_bits;
                }
            }

            // encode lpc: in process_subframe_lpc
            try_lpc = s.max_lpc_order > 0;
        }
    }

    work.best_subframe = best_subframe;
    work.best_bits = best_bits;
    try_lpc
}

/// The second part of `process_subframe_`: linear prediction with each window in turn.
/// `slot` says which row of the scratch autocorrelations is this channel's.
#[allow(clippy::too_many_arguments)]
fn process_subframe_lpc(
    shared: &Shared,
    scratch: &mut Scratch,
    slot: usize,
    max_partition_order: u32,
    blocksize: u32,
    signal: Signal<'_>,
    work: &mut SubframeWork,
    md5: Option<&mut Deferred<'_>>,
) {
    let s = &shared.s;
    let k = &shared.k;
    let subframe_bps = work.bps;
    let mut best_subframe = work.best_subframe;
    let mut best_bits = work.best_bits;
    // the residual kernels are about to see new samples
    scratch.forms.reset();

    let mut tries = std::mem::take(&mut scratch.tries);
    tries.clear();
    for (i, &step) in shared.steps.iter().enumerate() {
        let Predictor { order, error, lp_coeff } = match scratch.predictors.get(i) {
            Some(Some(found)) => found[slot],
            _ => {
                let mut max_order = s.lpc_order_for(blocksize);
                let autoc = autocorrelation_of(step, &scratch.autoc[slot], max_order as usize);
                if autoc[0] == 0.0 {
                    continue; // the signal seems to be constant, so we can't do lp
                }
                let mut lpc_error = [0.0f64; MAX_LPC_ORDER];
                lpc::compute_lp_coefficients(&autoc, &mut max_order, &mut scratch.lp_coeff, &mut lpc_error);
                let order = lpc::compute_best_order(&lpc_error, max_order, blocksize, subframe_bps + s.qlp_coeff_precision);
                Predictor { order, error: lpc_error[order as usize - 1], lp_coeff: scratch.lp_coeff[order as usize - 1] }
            }
        };
        if lpc::compute_expected_bits_per_residual_sample(error, blocksize - order) >= f64::from(subframe_bps) {
            continue; // don't even try
        }
        // (If there was a problem quantizing the coefficients we can't do lp at this order on this subframe.)
        tries.extend(quantize(&lp_coeff, order, s.qlp_coeff_precision, subframe_bps));
    }

    // The sums of all at once, where there is a kernel for that.
    let mut done = 0u32;
    let step = blocksize >> max_partition_order;
    // (A single residual of 16 bits is quicker made at once: more than half of them are written.)
    let gains = step > lpc::MOST_ORDER as u32 && (tries.len() > 1 || subframe_bps > 17);
    if let (Some(later), Signal::Narrow(signal), true) = (k.later, signal, gains) {
        if scratch.sums.len() < tries.len() {
            scratch.sums.resize(tries.len(), [0; PARTITIONS]);
        }
        let wrap = sums_wrap(subframe_bps, step);
        done = (later.sums)(signal, blocksize, subframe_bps, &tries, max_partition_order, wrap, &mut scratch.sums, md5);
    }

    for (i, q) in tries.iter().enumerate() {
        let candidate = 1 - best_subframe;
        let have_sums = done >> i & 1 != 0;
        if let (true, Some(later)) = (have_sums, k.later) {
            let partitions = 1 << max_partition_order;
            scratch.abs_residual_partition_sums[..partitions].copy_from_slice(&scratch.sums[i][..partitions]);
            (later.merge)(&mut scratch.abs_residual_partition_sums, partitions);
        }
        work.without_residual[candidate] = have_sums;
        let candidate_bits = evaluate_lpc_subframe(
            k,
            scratch,
            signal,
            &mut work.residual[candidate],
            q,
            blocksize,
            subframe_bps,
            s.rice_parameter_limit(),
            max_partition_order,
            &mut work.subframe[candidate],
            &mut work.rice_parameters[candidate],
            have_sums,
        );
        // if == 0, a residual doesn't fit
        if candidate_bits > 0 && candidate_bits < best_bits {
            best_subframe = candidate;
            best_bits = candidate_bits;
        }
    }

    scratch.tries = tries;
    work.best_subframe = best_subframe;
    work.best_bits = best_bits;
}

/// The autocorrelation of a step, from those of the tasks: the first `max_order + 1` values count.
fn autocorrelation_of(step: Step, tasks: &[[f64; MAX_LPC_ORDER + 1]], max_order: usize) -> [f64; MAX_LPC_ORDER + 1] {
    let mut autoc = tasks[step.task];
    if step.punchout {
        // As in C, this stops one short: autoc[max_order] keeps the value of the part. That is what
        // the reference encoder does, so it is what this does.
        for (x, whole) in autoc[..max_order].iter_mut().zip(&tasks[0]) {
            *x = whole - *x;
        }
    }
    autoc
}

/// Windows the samples an autocorrelation task is about into `out` and returns how many
/// there are: `FLAC__lpc_window_data` for a whole block, `FLAC__lpc_window_data_partial` for a
/// part.
fn window_for_task(
    shared: &Shared,
    task: AutocorrelationTask,
    blocksize: u32,
    signal: Signal<'_>,
    out: &mut [f64],
) -> usize {
    let window = &shared.window[..];
    let n = blocksize as usize;
    if task.parts == 1 {
        match signal {
            Signal::Narrow(signal) => (shared.k.lpc_window_data)(&signal[SIGNAL_PREFIX..], window, out, n),
            Signal::Wide(signal) => lpc::window_data(&signal[SIGNAL_PREFIX..], window, out, n),
        }
        n
    } else {
        let part_size = (blocksize / task.parts / 2) as usize;
        let data_shift = ((task.part * blocksize) / task.parts) as usize;
        // The part always fits in the block, so the window function always writes it.
        debug_assert!(part_size + data_shift < n);
        match signal {
            Signal::Narrow(signal) => lpc::window_data_partial(
                &signal[SIGNAL_PREFIX..],
                window,
                out,
                n,
                part_size,
                data_shift,
                shared.k.lpc_window_data,
            ),
            Signal::Wide(signal) => lpc::window_data_partial(
                &signal[SIGNAL_PREFIX..],
                window,
                out,
                n,
                part_size,
                data_shift,
                lpc::window_data,
            ),
        }
        (blocksize / task.parts) as usize
    }
}

/// Computes every autocorrelation that linear prediction will ask for, for the channels of
/// `signals` marked in `wanted`, into the scratch rows of the same index. Four are computed
/// at a time where there is a kernel for that, then two where the processor gains from it: the
/// same task of two channels, or two tasks of one channel. They also hash what they can of `md5`
/// meanwhile.
fn compute_autocorrelations(
    shared: &Shared,
    scratch: &mut Scratch,
    blocksize: u32,
    signals: &[Signal<'_>],
    wanted: &[bool; 4],
    mut md5: Option<&mut Deferred<'_>>,
) {
    let s = &shared.s;
    let k = &shared.k;
    let tasks = &shared.autocorrelation_tasks[..];
    let lag = s.lpc_order_for(blocksize) + 1;
    let Scratch { windowed_signal, autoc, .. } = scratch;
    for row in autoc.iter_mut() {
        if row.len() < tasks.len() {
            row.resize(tasks.len(), [0.0; MAX_LPC_ORDER + 1]);
        }
    }
    // Signals of one length go by fours where there is a kernel for that; `done` marks them.
    let n = blocksize as usize;
    const AFTER: usize = 1;
    let mut done = [0u64; 4];
    let arrangement = (k.autocorrelation_arrangement)(lag);
    if !arrangement.md5 {
        md5 = None; // whoever holds it will hash it
    }
    if let Some(four) = k.lpc_compute_autocorrelation_four.filter(|_| arrangement.four) {
        let samples_of = |task: AutocorrelationTask| match task.parts {
            1 => n,
            parts => 2 * (blocksize / parts / 2) as usize,
        };
        // The windows left after this pass are fewer than four a length, and not worth counting.
        let mut ahead: usize = tasks.iter().map(|&task| samples_of(task)).sum();
        // What comes after can take some of the MD5.
        ahead += if k.later.is_some() { n * AFTER } else { 0 };
        let mut group = [(0usize, 0usize); 4];
        let mut from = 0;
        while from < tasks.len() {
            let like = tasks[from];
            let same = tasks[from..].iter().take_while(|t| t.parts == like.parts).count();
            let len = samples_of(like);
            let window = &shared.window[..n];
            let window = if like.parts == 1 { [window, &[]] } else { [&window[..len / 2], &window[n - len / 2..]] };
            // The first `$count` of the group, 4 or 2.
            macro_rules! compute {
                ($count:expr) => {
                    let count: usize = $count;
                    let job = lpc::Four {
                        signals: std::array::from_fn(|i| {
                            let (channel, t) = group[i % count];
                            let Signal::Narrow(signal) = signals[channel] else { unreachable!("not put in a group") };
                            let at = SIGNAL_PREFIX + (tasks[t].part * blocksize / tasks[t].parts) as usize;
                            &signal[at..at + len]
                        }),
                        two: count == 2,
                        window,
                    };
                    let mut results = [[0.0f64; MAX_LPC_ORDER + 1]; 4];
                    four(&job, &mut results, ahead, md5.as_deref_mut());
                    ahead = ahead.saturating_sub(len);
                    for (&(channel, t), result) in group[..count].iter().zip(results) {
                        autoc[channel][t] = result;
                        done[channel] |= 1 << t;
                    }
                };
            }
            let mut waiting = 0;
            for t in from..from + same {
                for (channel, signal) in signals.iter().enumerate() {
                    if !wanted[channel] || matches!(signal, Signal::Wide(_)) {
                        continue;
                    }
                    group[waiting] = (channel, t);
                    waiting += 1;
                    if waiting == 4 {
                        waiting = 0;
                        compute!(4);
                    }
                }
            }
            if arrangement.two && waiting >= 2 {
                compute!(2);
            }
            from += same;
        }
    }

    let (first, second) = windowed_signal.split_at_mut(1);
    let (first, second) = (&mut first[0], &mut second[0]);

    let twins = k.lpc_autocorrelation_pair_wants_twins;
    // (channel, task) of the windowed signal waiting in `first` for a partner
    let mut waiting: Option<(usize, usize)> = None;
    for (t, &task) in tasks.iter().enumerate() {
        for (channel, &signal) in signals.iter().enumerate() {
            if !wanted[channel] || done[channel] >> t & 1 != 0 {
                continue;
            }
            match (waiting.take(), k.lpc_compute_autocorrelation_pair) {
                (None, Some(_)) => {
                    first.fill(twins, |out| window_for_task(shared, task, blocksize, signal, out));
                    waiting = Some((channel, t));
                }
                (Some((channel0, t0)), Some(pair)) => {
                    second.fill(twins, |out| window_for_task(shared, task, blocksize, signal, out));
                    let mut autoc0 = [0.0f64; MAX_LPC_ORDER + 1];
                    let mut autoc1 = [0.0f64; MAX_LPC_ORDER + 1];
                    pair(first, second, lag, &mut autoc0, &mut autoc1, md5.as_deref_mut());
                    autoc[channel0][t0] = autoc0;
                    autoc[channel][t] = autoc1;
                }
                (_, None) => {
                    first.fill(false, |out| window_for_task(shared, task, blocksize, signal, out));
                    (k.lpc_compute_autocorrelation)(first.signal(), lag, &mut autoc[channel][t]);
                }
            }
        }
    }
    if let Some((channel, t)) = waiting {
        (k.lpc_compute_autocorrelation)(first.signal(), lag, &mut autoc[channel][t]);
    }
}

/// The predictors of all steps of the search over windows for four channels at once, into
/// `scratch.predictors`. A step for which they can't be had this way is left as None.
fn predictors_of_four(
    shared: &Shared,
    scratch: &mut Scratch,
    blocksize: u32,
    bps: [u32; 4],
    four: lpc::CoefficientsFourFn,
) {
    let s = &shared.s;
    let max_order = s.lpc_order_for(blocksize) as usize;
    let lpc = &mut scratch.lpc_of_four;
    let mut errors = [[0.0; 4]; MAX_LPC_ORDER];
    for &step in &shared.steps {
        let autoc = [0, 1, 2, 3].map(|channel| autocorrelation_of(step, &scratch.autoc[channel], max_order));
        let found = four(&autoc, max_order, lpc, &mut errors).then(|| {
            std::array::from_fn(|channel| {
                let mut error = [0.0; MAX_LPC_ORDER];
                for (error, errors) in error[..max_order].iter_mut().zip(&errors) {
                    *error = errors[channel];
                }
                let order = lpc::compute_best_order(&error, max_order as u32, blocksize, bps[channel] + s.qlp_coeff_precision);
                let row = order as usize - 1;
                let mut lp_coeff = [0.0; MAX_LPC_ORDER];
                for (coefficient, x) in lp_coeff[..=row].iter_mut().zip(&lpc[row]) {
                    *coefficient = (-x[channel]) as f32;
                }
                Predictor { order, error: error[row], lp_coeff }
            })
        });
        scratch.predictors.push(found);
    }
}

/// `evaluate_constant_subframe_`
fn evaluate_constant_subframe(signal: i64, subframe_bps: u32, subframe: &mut Subframe) -> u32 {
    subframe.kind = SubframeType::Constant;
    subframe.constant = signal;
    SUBFRAME_ZERO_PAD_LEN + SUBFRAME_TYPE_LEN + SUBFRAME_WASTED_BITS_FLAG_LEN + subframe.wasted_bits + subframe_bps
}

/// `evaluate_fixed_subframe_`: computes the residual of a fixed predictor, unless its sums are there already, and the best Rice
/// partitioning for it, and returns the estimated size of the subframe in bits.
#[allow(clippy::too_many_arguments)]
fn evaluate_fixed_subframe(
    k: &Kernels,
    scratch: &mut Scratch,
    signal: Signal<'_>,
    residual: &mut [i32],
    blocksize: u32,
    subframe_bps: u32,
    order: u32,
    rice_parameter_limit: u32,
    max_partition_order: u32,
    subframe: &mut Subframe,
    rice_parameters: &mut [u32],
    md5: Option<&mut Deferred<'_>>,
    have_sums: bool,
) -> u32 {
    let residual_samples = blocksize - order;
    let at = SIGNAL_PREFIX + order as usize;

    match signal {
        _ if have_sums => {
            if let Some(later) = k.later {
                (later.merge)(&mut scratch.abs_residual_partition_sums, 1 << max_partition_order);
            }
        }
        Signal::Narrow(signal) => {
            if let (Some(kernel), Some(md5), true) = (k.fixed_compute_residual_hashing, md5, subframe_bps + order <= 32) {
                kernel(signal, at, residual_samples, order, residual, md5);
            } else {
                (k.fixed_compute_residual)(signal, at, residual_samples, order, residual);
            }
        }
        Signal::Wide(signal) => fixed::compute_residual(signal, at, residual_samples, order, residual),
    }

    subframe.kind = SubframeType::Fixed;
    subframe.rice2 = false;

    let residual_bits = find_best_partition_order(
        k,
        scratch,
        &residual[..residual_samples as usize],
        residual_samples,
        order,
        rice_parameter_limit,
        max_partition_order,
        subframe_bps,
        subframe,
        rice_parameters,
        have_sums,
    );

    subframe.order = order;
    set_warmup(subframe, signal, order);

    let estimate = SUBFRAME_ZERO_PAD_LEN
        + SUBFRAME_TYPE_LEN
        + SUBFRAME_WASTED_BITS_FLAG_LEN
        + subframe.wasted_bits
        + (order * subframe_bps);
    estimate.saturating_add(residual_bits)
}

fn set_warmup(subframe: &mut Subframe, signal: Signal<'_>, order: u32) {
    let order = order as usize;
    match signal {
        Signal::Narrow(signal) => {
            for (w, &v) in subframe.warmup[..order].iter_mut().zip(&signal[SIGNAL_PREFIX..SIGNAL_PREFIX + order]) {
                *w = i64::from(v);
            }
        }
        Signal::Wide(signal) => {
            subframe.warmup[..order].copy_from_slice(&signal[SIGNAL_PREFIX..SIGNAL_PREFIX + order]);
        }
    }
}

/// The part of `evaluate_lpc_subframe_` that quantises a predictor of the given order. None if that can't be done.
fn quantize(lp_coeff: &[f32; MAX_LPC_ORDER], order: u32, mut precision: u32, subframe_bps: u32) -> Option<Quantized> {
    // try to keep qlp coeff precision such that only 32-bit math is required for decode of <=16bps(+1bps for side channel) streams
    if subframe_bps <= 17 {
        precision = precision.min(32 - subframe_bps - bitmath::ilog2(order));
    }
    // WATCHOUT: the size is important; some x86 intrinsic routines need more than lpc order elements
    // (C leaves the unused entries uninitialised; they are never written to the stream.)
    let mut q = Quantized { qlp_coeff: [0; MAX_LPC_ORDER], order, precision, shift: 0 };
    (lpc::quantize_coefficients(lp_coeff, order, precision, &mut q.qlp_coeff, &mut q.shift) == 0).then_some(q)
}

/// `evaluate_lpc_subframe_` for a predictor that has been quantised: computes its residual, unless its sums are there already, and the best
/// Rice partitioning, and returns the estimated size of the subframe in bits, or 0 when this predictor cannot be used.
#[allow(clippy::too_many_arguments)]
fn evaluate_lpc_subframe(
    k: &Kernels,
    scratch: &mut Scratch,
    signal: Signal<'_>,
    residual: &mut [i32],
    q: &Quantized,
    blocksize: u32,
    subframe_bps: u32,
    rice_parameter_limit: u32,
    max_partition_order: u32,
    subframe: &mut Subframe,
    rice_parameters: &mut [u32],
    mut have_sums: bool,
) -> u32 {
    let Quantized { qlp_coeff, order, precision: qlp_coeff_precision, shift: quantization } = *q;
    let residual_samples = blocksize - order;
    let at = SIGNAL_PREFIX + order as usize;

    match signal {
        _ if have_sums => {}
        Signal::Narrow(signal) => {
            let forms = &mut scratch.forms;
            if lpc::max_residual_bps(subframe_bps, &qlp_coeff, order, quantization) > 32 {
                if !(k.lpc_compute_residual_from_qlp_coefficients_limit_residual)(
                    signal,
                    at,
                    residual_samples,
                    &qlp_coeff,
                    order,
                    quantization,
                    residual,
                    forms,
                ) {
                    return 0;
                }
            } else if lpc::max_prediction_before_shift_bps(subframe_bps, &qlp_coeff, order) <= 32 {
                if let Some(kernel) = k.lpc_compute_residual_and_sums {
                    let most = get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(
                        max_partition_order,
                        blocksize,
                        order,
                    );
                    have_sums = kernel(
                        signal,
                        at,
                        residual_samples,
                        &qlp_coeff,
                        order,
                        quantization,
                        residual,
                        forms,
                        subframe_bps,
                        most,
                        &mut scratch.abs_residual_partition_sums,
                    );
                }
                if have_sums {
                    // done with them
                } else if subframe_bps <= 16 && qlp_coeff_precision <= 16 {
                    (k.lpc_compute_residual_from_qlp_coefficients_16bit)(
                        signal,
                        at,
                        residual_samples,
                        &qlp_coeff,
                        order,
                        quantization,
                        residual,
                        forms,
                    );
                } else {
                    (k.lpc_compute_residual_from_qlp_coefficients)(
                        signal,
                        at,
                        residual_samples,
                        &qlp_coeff,
                        order,
                        quantization,
                        residual,
                        forms,
                    );
                }
            } else {
                (k.lpc_compute_residual_from_qlp_coefficients_64bit)(
                    signal,
                    at,
                    residual_samples,
                    &qlp_coeff,
                    order,
                    quantization,
                    residual,
                    forms,
                );
            }
        }
        Signal::Wide(signal) => {
            // A 33-bit signal always needs the residual check: its residual estimate is
            // above 32 bits whatever the predictor.
            if !lpc::compute_residual_from_qlp_coefficients_limit_residual_33bit(
                signal,
                at,
                residual_samples,
                &qlp_coeff,
                order,
                quantization,
                residual,
            ) {
                return 0;
            }
        }
    }

    subframe.kind = SubframeType::Lpc;
    subframe.rice2 = false;

    let residual_bits = find_best_partition_order(
        k,
        scratch,
        &residual[..residual_samples as usize],
        residual_samples,
        order,
        rice_parameter_limit,
        max_partition_order,
        subframe_bps,
        subframe,
        rice_parameters,
        have_sums,
    );

    subframe.order = order;
    subframe.qlp_coeff_precision = qlp_coeff_precision;
    subframe.quantization_level = quantization;
    subframe.qlp_coeff = qlp_coeff;
    set_warmup(subframe, signal, order);

    let estimate = SUBFRAME_ZERO_PAD_LEN
        + SUBFRAME_TYPE_LEN
        + SUBFRAME_WASTED_BITS_FLAG_LEN
        + subframe.wasted_bits
        + SUBFRAME_LPC_QLP_COEFF_PRECISION_LEN
        + SUBFRAME_LPC_QLP_SHIFT_LEN
        + (order * (qlp_coeff_precision + subframe_bps));
    estimate.saturating_add(residual_bits)
}

/// `evaluate_verbatim_subframe_`
fn evaluate_verbatim_subframe(blocksize: u32, subframe_bps: u32, subframe: &mut Subframe) -> u32 {
    subframe.kind = SubframeType::Verbatim;
    SUBFRAME_ZERO_PAD_LEN
        + SUBFRAME_TYPE_LEN
        + SUBFRAME_WASTED_BITS_FLAG_LEN
        + subframe.wasted_bits
        + (blocksize * subframe_bps)
}

/// `find_best_partition_order_`: tries every Rice partition order from the largest allowed down
/// to the smallest and keeps the one with the fewest estimated bits (the first, that is the
/// larger order, on a tie). Stores the order, the parameters and the coding method in
/// `subframe` and `rice_parameters`, and returns the bits.
#[allow(clippy::too_many_arguments)]
fn find_best_partition_order(
    k: &Kernels,
    scratch: &mut Scratch,
    residual: &[i32],
    residual_samples: u32,
    predictor_order: u32,
    rice_parameter_limit: u32,
    mut max_partition_order: u32,
    bps: u32,
    subframe: &mut Subframe,
    rice_parameters: &mut [u32],
    have_sums: bool,
) -> u32 {
    let blocksize = residual_samples + predictor_order;
    let abs_residual_partition_sums = &mut scratch.abs_residual_partition_sums[..];

    max_partition_order = get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(
        max_partition_order,
        blocksize,
        predictor_order,
    );

    if !have_sums {
        (k.precompute_partition_info_sums)(
            residual,
            abs_residual_partition_sums,
            residual_samples,
            predictor_order,
            max_partition_order,
            bps,
        );
    }

    let (best_residual_bits, best_parameters_index, best_partition_order) = {
        let (sums, parameters) = (abs_residual_partition_sums, &mut scratch.rice_extra);
        let (order, limit) = (predictor_order, rice_parameter_limit);
        match k.set_partitioned_rice {
            Some(kernel) => choose_partition_order(kernel, sums, residual_samples, order, limit, max_partition_order, parameters),
            None => choose_partition_order(set_partitioned_rice, sums, residual_samples, order, limit, max_partition_order, parameters),
        }
    };

    subframe.partition_order = best_partition_order;

    {
        // save best parameters
        let count = 1usize << best_partition_order;
        let prc = &mut rice_parameters[..count];
        prc.copy_from_slice(&scratch.rice_extra[best_parameters_index][..count]);
        // Now need to check if the type should be changed to
        // FLAC__ENTROPY_CODING_METHOD_PARTITIONED_RICE2 based on the
        // size of the rice parameters.
        if prc.iter().any(|&p| p >= PARTITIONED_RICE_ESCAPE_PARAMETER) {
            subframe.rice2 = true;
        }
    }

    best_residual_bits
}

/// The loop of `find_best_partition_order_`: from the sums of [`precompute_partition_info_sums`]
/// it works out the Rice parameters and the estimated bits of every partition order from
/// `max_partition_order` down to 0. Returns the fewest bits, which of the
/// two `parameters` buffers holds the parameters that give them, and the partition order.
///
/// `set_partitioned_rice` is the portable routine or a kernel in its place.
#[allow(clippy::too_many_arguments)]
fn choose_partition_order(
    set_partitioned_rice: impl Fn(&[u64], u32, u32, u32, u32, &mut [u32], &mut u32) -> bool,
    abs_residual_partition_sums: &[u64],
    residual_samples: u32,
    predictor_order: u32,
    rice_parameter_limit: u32,
    max_partition_order: u32,
    parameters: &mut [Vec<u32>; 2],
) -> (u32, usize, u32) {
    let mut best_residual_bits = 0u32;
    let mut best_parameters_index = 0usize;
    let mut best_partition_order = 0u32;
    let mut sum = 0usize;
    for partition_order in (0..=max_partition_order).rev() {
        let mut residual_bits = 0u32;
        if !set_partitioned_rice(
            &abs_residual_partition_sums[sum..],
            residual_samples,
            predictor_order,
            rice_parameter_limit,
            partition_order,
            &mut parameters[1 - best_parameters_index],
            &mut residual_bits,
        ) {
            break;
        }
        sum += 1usize << partition_order;
        if best_residual_bits == 0 || residual_bits < best_residual_bits {
            best_residual_bits = residual_bits;
            best_parameters_index = 1 - best_parameters_index;
            best_partition_order = partition_order;
        }
    }
    (best_residual_bits, best_parameters_index, best_partition_order)
}

/// Whether the sums over partitions of so many samples are made in 32 bits.
/// WATCHOUT: "bps + FLAC__MAX_EXTRA_RESIDUAL_BPS" is the maximum assumed size of the average residual magnitude
#[inline(always)]
pub fn sums_wrap(bps: u32, partition_samples: u32) -> bool {
    bps + MAX_EXTRA_RESIDUAL_BPS < 32 - bitmath::ilog2(partition_samples)
}

/// `precompute_partition_info_sums_`: the sum of the magnitudes of the residual in every
/// partition, for each partition order from `max_partition_order` down to 0, laid out one order
/// after the other. The sums of a lower order are built from pairs of the order above.
#[inline(always)]
pub fn precompute_partition_info_sums(
    residual: &[i32],
    abs_residual_partition_sums: &mut [u64],
    residual_samples: u32,
    predictor_order: u32,
    max_partition_order: u32,
    bps: u32,
) {
    let default_partition_samples = (residual_samples + predictor_order) >> max_partition_order;
    let partitions = 1usize << max_partition_order;

    // first do max_partition_order
    {
        let mut residual_sample = 0usize;
        // end = (uint32_t)(-(int)predictor_order), then += default_partition_samples
        let mut end = (default_partition_samples - predictor_order) as usize;
        let step = default_partition_samples as usize;
        if sums_wrap(bps, default_partition_samples) {
            for sum in abs_residual_partition_sums[..partitions].iter_mut() {
                let mut abs_residual_partition_sum = 0u32;
                for &r in &residual[residual_sample..end] {
                    // abs(INT_MIN) is undefined, but if the residual is INT_MIN we have bigger problems
                    abs_residual_partition_sum = abs_residual_partition_sum.wrapping_add(r.wrapping_abs() as u32);
                }
                *sum = u64::from(abs_residual_partition_sum);
                residual_sample = end;
                end += step;
            }
        } else {
            // have to pessimistically use 64 bits for accumulator
            for sum in abs_residual_partition_sums[..partitions].iter_mut() {
                let mut abs_residual_partition_sum64 = 0u64;
                for &r in &residual[residual_sample..end] {
                    // the int from abs() is widened to 64 bits with its sign
                    abs_residual_partition_sum64 =
                        abs_residual_partition_sum64.wrapping_add(i64::from(r.wrapping_abs()) as u64);
                }
                *sum = abs_residual_partition_sum64;
                residual_sample = end;
                end += step;
            }
        }
    }

    merge_sums(abs_residual_partition_sums, partitions);
}

/// The sums of every lower partition order after those of the largest, which has `partitions`.
#[inline(always)]
pub fn merge_sums(mut sums: &mut [u64], mut partitions: usize) {
    while partitions > 1 {
        let (above, below) = sums.split_at_mut(partitions);
        partitions /= 2;
        for (sum, pair) in below[..partitions].iter_mut().zip(above.as_chunks::<2>().0) {
            *sum = pair[0].wrapping_add(pair[1]);
        }
        sums = below;
    }
}

/// `count_rice_bits_in_partition_` (the estimate, not the exact count): the size in bits of a
/// partition of `partition_samples` residuals whose magnitudes add up to
/// `abs_residual_partition_sum`, coded with `rice_parameter`.
#[inline]
fn count_rice_bits_in_partition(rice_parameter: u32, partition_samples: u32, abs_residual_partition_sum: u64) -> u32 {
    // The first two terms are added in 32 bits, the rest in 64, as the C types have it.
    let fixed_part = PARTITIONED_RICE_PARAMETER_LEN // actually could end up being FLAC__ENTROPY_CODING_METHOD_PARTITIONED_RICE2_PARAMETER_LEN but err on side of 16bps
        .wrapping_add((1 + rice_parameter).wrapping_mul(partition_samples)); // 1 for unary stop bit + rice_parameter for the binary portion
    let variable_part = if rice_parameter != 0 {
        abs_residual_partition_sum >> (rice_parameter - 1) // rice_parameter-1 because the real coder sign-folds instead of using a sign bit
    } else {
        abs_residual_partition_sum << 1 // can't shift by negative number, so reverse
    };
    // -(partition_samples>>1) to subtract out extra contributions to the abs_residual_partition_sum.
    // The actual number of bits used is closer to the sum(for all i in the partition) of  abs(residual[i])>>(rice_parameter-1)
    // By using the abs_residual_partition sum, we also add in bits in the LSBs that would normally be shifted out.
    // So the subtraction term tries to guess how many extra bits were contributed.
    // If the LSBs are randomly distributed, this should average to 0.5 extra bits per sample.
    let bits = u64::from(fixed_part).wrapping_add(variable_part).wrapping_sub(u64::from(partition_samples >> 1));
    bits.min(u64::from(u32::MAX)) as u32 // To make sure the return value doesn't overflow
}

/// `set_partitioned_rice_`: picks the Rice parameter of every partition at one partition order
/// from the partition's mean magnitude, and adds up the estimated bits. False if the first
/// partition would be empty.
pub fn set_partitioned_rice(
    abs_residual_partition_sums: &[u64],
    residual_samples: u32,
    predictor_order: u32,
    rice_parameter_limit: u32,
    partition_order: u32,
    parameters: &mut [u32],
    bits: &mut u32,
) -> bool {
    let mut best_rice_parameter = 0u32;
    let mut bits_ = ENTROPY_CODING_METHOD_TYPE_LEN + PARTITIONED_RICE_ORDER_LEN;
    let partitions = 1usize << partition_order;

    let partition_samples_base = (residual_samples + predictor_order) >> partition_order;

    // Integer division is slow. To speed up things, precalculate a fixed point
    // divisor, as all partitions except the first are the same size. 18 bits
    // are taken because maximum block size is 65535, max partition size for
    // partitions other than 0 is 32767 (15 bit), max abs residual is 2^31,
    // which leaves 18 bit
    let partition_samples_fixed_point_divisor_base = 0x40000u32 / partition_samples_base;

    for partition in 0..partitions {
        let mut partition_samples = partition_samples_base;
        let partition_samples_fixed_point_divisor;
        if partition > 0 {
            partition_samples_fixed_point_divisor = partition_samples_fixed_point_divisor_base;
        } else {
            if partition_samples <= predictor_order {
                return false;
            }
            partition_samples -= predictor_order;
            partition_samples_fixed_point_divisor = 0x40000u32 / partition_samples;
        }
        // 'mean' is not a good name for the variable, it is
        // actually the sum of magnitudes of all residual values
        // in the partition, so the actual mean is
        // mean/partition_samples
        let mean = abs_residual_partition_sums[partition];
        let scaled = mean.wrapping_sub(1).wrapping_mul(u64::from(partition_samples_fixed_point_divisor)) >> 18;
        let mut rice_parameter = if mean < 2 || scaled == 0 { 0 } else { bitmath::ilog2_wide(scaled) + 1 };

        if rice_parameter >= rice_parameter_limit {
            rice_parameter = rice_parameter_limit - 1;
        }

        let mut best_partition_bits = u32::MAX;
        let partition_bits = count_rice_bits_in_partition(rice_parameter, partition_samples, mean);
        if partition_bits < best_partition_bits {
            best_rice_parameter = rice_parameter;
            best_partition_bits = partition_bits;
        }
        parameters[partition] = best_rice_parameter;
        if best_partition_bits < u32::MAX - bits_ {
            // To make sure _bits doesn't overflow
            bits_ += best_partition_bits;
        } else {
            bits_ = u32::MAX;
        }
    }

    *bits = bits_;
    true
}

/// `get_wasted_bits_`: the number of low bits that are zero in every sample of the block. If
/// there are any, the samples are shifted right by that much, in place.
fn get_wasted_bits(signal: &mut [i32]) -> u32 {
    let mut x = 0i32;
    for &v in signal.iter() {
        if x & 1 != 0 {
            break;
        }
        x |= v;
    }

    let shift = if x == 0 { 0 } else { x.trailing_zeros() };

    if shift > 0 {
        for v in signal.iter_mut() {
            *v >>= shift;
        }
    }
    shift
}

/// `get_wasted_bits_wide_`: as [`get_wasted_bits`] for the 33-bit side channel. The shifted
/// samples go to the 32-bit buffer `signal`, where they now fit. An all-zero block counts as
/// one wasted bit, so that it too fits in 32 bits.
fn get_wasted_bits_wide(signal_wide: &[i64], signal: &mut [i32]) -> u32 {
    let mut x = 0i64;
    for &v in signal_wide.iter() {
        if x & 1 != 0 {
            break;
        }
        x |= v;
    }

    let shift = if x == 0 { 1 } else { x.trailing_zeros() };

    if shift > 0 {
        for (d, &v) in signal.iter_mut().zip(signal_wide) {
            *d = (v >> shift) as i32;
        }
    }
    shift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_helpers() {
        let samples: Vec<i32> = (0..8 * 3 * 7 * 5).map(|i| (i * 2_654_435_761u32 as i64) as i32).collect();
        for shift in [0u32, 4, 16] {
            let (smallest, largest) = sample_range(&samples, shift);
            assert_eq!(smallest, samples.iter().map(|&v| v >> shift).min().unwrap().min(0));
            assert_eq!(largest, samples.iter().map(|&v| v >> shift).max().unwrap().max(0));
            for channels in 1..=8usize {
                let frames = samples.len() / channels;
                let at = 3;
                let mut signals = vec![vec![-7i32; at + frames + 2]; channels];
                if channels == 2 {
                    let (left, right) = signals.split_at_mut(1);
                    deinterleave_stereo(&samples, shift, &mut left[0][at..at + frames], &mut right[0][at..at + frames]);
                } else {
                    deinterleave(&samples[..frames * channels], shift, &mut signals, at);
                }
                for (c, signal) in signals.iter().enumerate() {
                    for (i, &v) in signal.iter().enumerate() {
                        let want = if (at..at + frames).contains(&i) { samples[(i - at) * channels + c] >> shift } else { -7 };
                        assert_eq!(v, want, "{channels} channels, channel {c}, index {i}, shift {shift}");
                    }
                }
            }
        }
        // nothing but positive samples, nothing but negative ones, none at all
        assert_eq!(sample_range(&[5, 9], 0), (0, 9));
        assert_eq!(sample_range(&[-5, -9], 0), (-9, 0));
        assert_eq!(sample_range(&[], 3), (0, 0));
    }

    #[test]
    fn windows_in_order() {
        let task = |parts, part| AutocorrelationTask { parts, part };
        let plain = |task| Step { task, punchout: false };
        let without = |task| Step { task, punchout: true };
        assert_eq!(windows(1, 4096), (vec![task(1, 0)], vec![plain(0)]));
        let (tasks, steps) = windows(3, 4096);
        assert_eq!(tasks, [task(1, 0), task(2, 0), task(2, 1), task(3, 0), task(3, 1), task(3, 2)]);
        assert_eq!(steps, [plain(0), plain(1), plain(2), plain(3), without(3), plain(4), without(4), plain(5), without(5)]);
        // parts of 32 samples or fewer are not windowed
        assert_eq!(windows(3, 96), (vec![task(1, 0), task(2, 0), task(2, 1)], vec![plain(0), plain(1), plain(2)]));
        assert_eq!(windows(3, 64), (vec![task(1, 0)], vec![plain(0)]));
    }

    #[test]
    fn partition_order_limits() {
        assert_eq!(get_max_rice_partition_order_from_blocksize(4096), 12);
        assert_eq!(get_max_rice_partition_order_from_blocksize(1152), 7);
        assert_eq!(get_max_rice_partition_order_from_blocksize(4777), 0);
        assert_eq!(get_max_rice_partition_order_from_blocksize(65536 / 2), 15);
        // 4096 >> 8 = 16 is not more than a predictor order of 16; 4096 >> 7 = 32 is
        assert_eq!(get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(8, 4096, 16), 7);
        assert_eq!(get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(8, 4096, 8), 8);
        assert_eq!(get_max_rice_partition_order_from_blocksize_limited_max_and_predictor_order(3, 16, 15), 0);
    }

    #[test]
    fn wasted_bits() {
        let mut a = [8, -16, 24, 0, 40];
        assert_eq!(get_wasted_bits(&mut a), 3);
        assert_eq!(a, [1, -2, 3, 0, 5]);
        let mut b = [0; 5];
        assert_eq!(get_wasted_bits(&mut b), 0);
        let mut c = [2, 4, 7, 8];
        assert_eq!(get_wasted_bits(&mut c), 0);
        assert_eq!(c, [2, 4, 7, 8]);
        let mut d = [i32::MIN, 0];
        assert_eq!(get_wasted_bits(&mut d), 31);
        assert_eq!(d, [-1, 0]);

        let wide = [1i64 << 32, -(1i64 << 32), 4];
        let mut narrow = [9i32; 3];
        assert_eq!(get_wasted_bits_wide(&wide, &mut narrow), 2);
        assert_eq!(narrow, [1 << 30, -(1 << 30), 1]);
        let mut untouched = [9i32; 2];
        assert_eq!(get_wasted_bits_wide(&[3, 4], &mut untouched), 0);
        assert_eq!(untouched, [9, 9]);
        let mut zeros = [9i32; 2];
        assert_eq!(get_wasted_bits_wide(&[0, 0], &mut zeros), 1);
        assert_eq!(zeros, [0, 0]);
    }

    #[test]
    fn partition_sums() {
        // 16 samples, predictor order 2: 14 residuals, partitions of 4 at order 2 (the first has 2)
        let residual: Vec<i32> = (1..=14).map(|v| if v % 2 == 0 { -v } else { v }).collect();
        let mut sums = vec![0u64; 32];
        precompute_partition_info_sums(&residual, &mut sums, 14, 2, 2, 16);
        assert_eq!(&sums[..7], &[3, 3 + 4 + 5 + 6, 7 + 8 + 9 + 10, 11 + 12 + 13 + 14, 21, 84, 105]);
        // the 64-bit path gives the same
        let mut sums64 = vec![0u64; 32];
        precompute_partition_info_sums(&residual, &mut sums64, 14, 2, 2, 32);
        assert_eq!(sums, sums64);
    }

    #[test]
    fn rice_parameter_choice() {
        // 4096 residuals of magnitude about 100: the mean picks parameter 6 or 7
        let sums = [409_600u64];
        let mut parameters = [0u32; 1];
        let mut bits = 0u32;
        assert!(set_partitioned_rice(&sums, 4096, 0, 15, 0, &mut parameters, &mut bits));
        assert_eq!(parameters[0], 7);
        assert_eq!(bits, 6 + count_rice_bits_in_partition(7, 4096, 409_600));
        // silence
        assert!(set_partitioned_rice(&[0], 4096, 0, 15, 0, &mut parameters, &mut bits));
        assert_eq!(parameters[0], 0);
        assert_eq!(bits, 6 + 4 + 4096 - 2048);
        // the parameter is capped below the escape code
        assert!(set_partitioned_rice(&[u64::from(u32::MAX) * 4096], 4096, 0, 15, 0, &mut parameters, &mut bits));
        assert_eq!(parameters[0], 14);
        assert!(set_partitioned_rice(&[u64::from(u32::MAX) * 4096], 4096, 0, 31, 0, &mut parameters, &mut bits));
        assert_eq!(parameters[0], 30);
        // an empty first partition
        assert!(!set_partitioned_rice(&[0; 4], 12, 4, 15, 2, &mut parameters, &mut bits));
    }
}
