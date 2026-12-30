// Ported from libFLAC (read_frame_header_, read_subframe_*, read_residual_partitioned_rice_ and
// read_zero_padding_ in src/libFLAC/stream_decoder.c, and FLAC__bitreader_read_utf8_uint32/64 in
// src/libFLAC/bitreader.c).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! Parsing one frame from memory: the header, then each channel's subframe.
//!
//! Nothing here touches the decoder's state. The caller gives the bytes from a sync code on and
//! gets back either a parsed piece, a verdict that the bytes are not a frame (with the kind of
//! error libFLAC reports for it), or word that the data ended too soon.

#[cfg(target_arch = "x86_64")]
use super::super::bitreader::two::{self, Pieces};
use super::super::bitreader::{BitReader, RiceError};
#[cfg(target_arch = "x86_64")]
use super::super::cores::slow_vpmulld;
use super::super::crc::crc8;
use super::restore;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
use super::arm;
#[cfg(target_arch = "x86_64")]
use super::x86;
use super::FrameErrorKind;

/// How the channels of a frame are coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Assignment {
    Independent,
    /// Channel 0 is left, channel 1 is left minus right.
    LeftSide,
    /// Channel 0 is left minus right, channel 1 is right.
    RightSide,
    /// Channel 0 is the average, channel 1 is left minus right.
    MidSide,
}

/// A parsed frame header.
#[derive(Clone, Copy, Debug)]
pub(super) struct FrameHeader {
    /// Samples per channel in this frame, 1 to 65535.
    pub blocksize: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub assignment: Assignment,
    pub bits_per_sample: u32,
    /// Number of the frame's first sample.
    pub sample_number: u64,
    /// libFLAC's `next_fixed_block_size`: the block size to adopt for turning later frame
    /// numbers into sample numbers once this frame has proved good, or 0.
    pub next_fixed_block_size: u32,
    /// Length of the header in bytes, CRC-8 included.
    pub length: usize,
}

impl FrameHeader {
    /// Bits per sample of a channel as it is coded: the difference of two n-bit samples needs n + 1.
    #[inline]
    fn subframe_bits(&self, channel: usize) -> u32 {
        let is_side = match self.assignment {
            Assignment::Independent => false,
            Assignment::LeftSide | Assignment::MidSide => channel == 1,
            Assignment::RightSide => channel == 0,
        };
        self.bits_per_sample + u32::from(is_side)
    }
}

/// What the header parser needs to know about the stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HeaderContext {
    pub has_stream_info: bool,
    pub min_blocksize: u32,
    pub max_blocksize: u32,
    pub sample_rate: u32,
    pub bits_per_sample: u32,
    /// libFLAC's `fixed_block_size`: set once a frame of a fixed-blocksize stream has decoded.
    pub fixed_block_size: u32,
}

pub(super) enum HeaderOutcome {
    Header(FrameHeader),
    /// The data ends before the header does.
    Truncated,
    /// Not a usable header. `resume` is where libFLAC goes on looking for the next sync code,
    /// as an offset from the start of this header.
    Bad { kind: FrameErrorKind, resume: usize },
}

/// The longest frame header: sync and two bytes of codes, a 7-byte number, 2 bytes of block
/// size, 2 of sample rate and the CRC-8.
pub(super) const MAX_HEADER_LENGTH: usize = 16;

/// Parses a frame header. `data` must start with the two sync bytes.
pub(super) fn parse_header(data: &[u8], context: &HeaderContext) -> HeaderOutcome {
    let bad = |resume: usize| HeaderOutcome::Bad { kind: FrameErrorKind::BadHeader, resume };
    if data.len() < 4 {
        return HeaderOutcome::Truncated;
    }
    // A sync code cannot appear inside a header, so 0xff here means the sync was a false one.
    for (i, &byte) in data.iter().enumerate().take(4).skip(2) {
        if byte == 0xff {
            return bad(i);
        }
    }
    // Even an unparseable header is read to its CRC, as libFLAC does: the frame may come from a
    // future encoder, or the sync may be false.
    let mut unparseable = false;
    let mut blocksize = 0u32;
    let mut blocksize_hint = 0u32;
    match u32::from(data[2] >> 4) {
        0 => unparseable = true,
        1 => blocksize = 192,
        code @ 2..=5 => blocksize = 576 << (code - 2),
        code @ (6 | 7) => blocksize_hint = code,
        code => blocksize = 256 << (code - 8),
    }

    let mut sample_rate = 0u32;
    let mut sample_rate_hint = 0u32;
    match u32::from(data[2] & 0x0f) {
        0 => {
            if context.has_stream_info {
                sample_rate = context.sample_rate;
            } else {
                unparseable = true;
            }
        }
        1 => sample_rate = 88200,
        2 => sample_rate = 176400,
        3 => sample_rate = 192000,
        4 => sample_rate = 8000,
        5 => sample_rate = 16000,
        6 => sample_rate = 22050,
        7 => sample_rate = 24000,
        8 => sample_rate = 32000,
        9 => sample_rate = 44100,
        10 => sample_rate = 48000,
        11 => sample_rate = 96000,
        code @ 12..=14 => sample_rate_hint = code,
        _ => return bad(4),
    }

    let channel_code = u32::from(data[3] >> 4);
    let (channels, assignment) = if channel_code & 8 != 0 {
        let assignment = match channel_code & 7 {
            0 => Assignment::LeftSide,
            1 => Assignment::RightSide,
            2 => Assignment::MidSide,
            _ => {
                unparseable = true;
                Assignment::Independent
            }
        };
        (2, assignment)
    } else {
        (channel_code + 1, Assignment::Independent)
    };

    let mut bits_per_sample = 0u32;
    match (data[3] & 0x0e) >> 1 {
        0 => {
            if context.has_stream_info {
                bits_per_sample = context.bits_per_sample;
            } else {
                unparseable = true;
            }
        }
        1 => bits_per_sample = 8,
        2 => bits_per_sample = 12,
        3 => unparseable = true,
        4 => bits_per_sample = 16,
        5 => bits_per_sample = 20,
        6 => bits_per_sample = 24,
        _ => bits_per_sample = 32,
    }
    if data[3] & 0x01 != 0 {
        unparseable = true;
    }

    // The frame or sample number, in the extended UTF-8 coding. A sample number (variable
    // block size) may take seven bytes, a frame number six.
    let variable = data[1] & 0x01 != 0
        || (context.has_stream_info && context.min_blocksize != context.max_blocksize);
    let mut at = 4;
    let Some(&lead) = data.get(at) else { return HeaderOutcome::Truncated };
    at += 1;
    let (mut number, continuation) = match lead {
        0x00..=0x7f => (u64::from(lead), 0),
        0xc0..=0xdf => (u64::from(lead & 0x1f), 1),
        0xe0..=0xef => (u64::from(lead & 0x0f), 2),
        0xf0..=0xf7 => (u64::from(lead & 0x07), 3),
        0xf8..=0xfb => (u64::from(lead & 0x03), 4),
        0xfc..=0xfd => (u64::from(lead & 0x01), 5),
        0xfe if variable => (0, 6),
        // libFLAC backs up to the offending byte ("as much as we can").
        _ => return bad(at - 1),
    };
    for _ in 0..continuation {
        let Some(&byte) = data.get(at) else { return HeaderOutcome::Truncated };
        at += 1;
        if byte & 0xc0 != 0x80 {
            return bad(at - 1);
        }
        number = number << 6 | u64::from(byte & 0x3f);
    }

    if blocksize_hint != 0 {
        let Some(&high) = data.get(at) else { return HeaderOutcome::Truncated };
        at += 1;
        let mut value = u32::from(high);
        if blocksize_hint == 7 {
            let Some(&low) = data.get(at) else { return HeaderOutcome::Truncated };
            at += 1;
            value = value << 8 | u32::from(low);
        }
        blocksize = value + 1;
        if blocksize > 65535 {
            return bad(at - 1);
        }
    }

    if sample_rate_hint != 0 {
        let Some(&high) = data.get(at) else { return HeaderOutcome::Truncated };
        at += 1;
        let mut value = u32::from(high);
        if sample_rate_hint != 12 {
            let Some(&low) = data.get(at) else { return HeaderOutcome::Truncated };
            at += 1;
            value = value << 8 | u32::from(low);
        }
        sample_rate = match sample_rate_hint {
            12 => value * 1000,
            13 => value,
            _ => value * 10,
        };
    }

    let Some(&crc) = data.get(at) else { return HeaderOutcome::Truncated };
    if crc8(&data[..at]) != crc {
        return bad(at + 1);
    }
    at += 1;

    // Turn a frame number into a sample number.
    let mut next_fixed_block_size = 0;
    let sample_number = if variable {
        number
    } else if context.fixed_block_size != 0 {
        u64::from(context.fixed_block_size) * number
    } else if context.has_stream_info {
        if context.min_blocksize == context.max_blocksize {
            next_fixed_block_size = context.max_blocksize;
            u64::from(context.min_blocksize) * number
        } else {
            unparseable = true;
            0
        }
    } else if number == 0 {
        next_fixed_block_size = blocksize;
        0
    } else {
        // No stream info and not the first frame: assume this is not the short last frame.
        // libFLAC assumes it again for every frame, and so gives the last one, when it is
        // short, a wrong number, on which a seek near the end fails. Here the first good
        // frame settles the block size.
        next_fixed_block_size = blocksize;
        u64::from(blocksize) * number
    };

    if unparseable {
        return HeaderOutcome::Bad { kind: FrameErrorKind::Unparseable, resume: at };
    }
    HeaderOutcome::Header(FrameHeader {
        blocksize,
        sample_rate,
        channels,
        assignment,
        bits_per_sample,
        sample_number,
        next_fixed_block_size,
        length: at,
    })
}

/// Why the subframes of a frame could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    /// The data ends before the frame does.
    Truncated,
    /// The contents are not a valid frame.
    Bad(FrameErrorKind),
}

const LOST_SYNC: Fault = Fault::Bad(FrameErrorKind::LostSync);
const UNPARSEABLE: Fault = Fault::Bad(FrameErrorKind::Unparseable);

impl From<RiceError> for Fault {
    fn from(e: RiceError) -> Fault {
        match e {
            RiceError::Overrun => Fault::Truncated,
            // libFLAC: "invalid rice symbol was found".
            RiceError::Invalid => LOST_SYNC,
        }
    }
}

/// How the samples of a subframe are to be rebuilt once its bits have been read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prediction {
    /// Constant and verbatim subframes: the samples are already there.
    None,
    Fixed,
    Lpc,
}

/// What reading a subframe's bits left for the prediction pass.
#[derive(Clone, Copy)]
struct SubframePlan {
    prediction: Prediction,
    order: usize,
    /// Bits per sample of the subframe, after taking off the wasted bits.
    bits: u32,
    /// Zero bits to put back under every sample.
    wasted: u32,
    /// Samples of 33 bits, of which some don't fit in 32: the warm-up samples (or all samples) are in the wide buffer.
    in_wide: bool,
    shift: u32,
    coefficients: [i32; 32],
}

impl SubframePlan {
    const EMPTY: SubframePlan = SubframePlan {
        prediction: Prediction::None,
        order: 0,
        bits: 0,
        wasted: 0,
        in_wide: false,
        shift: 0,
        coefficients: [0; 32],
    };

    /// The predictor as a linear one. (With wrapping arithmetic a fixed one is the same that way.)
    fn as_linear(&self) -> (&[i32], u32) {
        let order = self.order.min(32);
        match self.prediction {
            Prediction::Lpc => (&self.coefficients[..order], self.shift),
            _ => (&FIXED_AS_LPC[order.min(4)][..order.min(4)], 0),
        }
    }
}

impl Undone {
    /// Takes in what [`finish_subframe`] gave. Only the frame ahead has no room in the wide buffer.
    fn add(&mut self, in_wide: Option<bool>) {
        self.wide_side |= in_wide == Some(true);
        self.ahead_lost |= in_wide.is_none();
    }
}

/// The most channels a frame can have.
const MAX_CHANNELS: usize = 8;

/// What reading the bits of a frame's subframes left: for each channel, its warm-up samples
/// and residual in the sample buffer, and here how to rebuild the samples from them.
pub(super) struct FrameBits {
    plans: [SubframePlan; MAX_CHANNELS],
    channels: usize,
    blocksize: usize,
    /// Bytes taken by the subframes and the zero padding after them.
    pub length: usize,
}

/// A frame whose bits have been read, for the second pass.
pub(super) struct ReadFrame<'a> {
    pub bits: &'a FrameBits,
    /// The channels one after another, a block size apart.
    pub samples: &'a mut [i32],
}

impl ReadFrame<'_> {
    /// Its channels, with what to do to each.
    fn channels(&mut self) -> impl Iterator<Item = (&SubframePlan, &mut [i32])> {
        self.bits.plans[..self.bits.channels].iter().zip(self.samples.chunks_exact_mut(self.bits.blocksize.max(1)))
    }
}

/// True if the copy of the code for newer processors is the one to use.
#[inline]
fn use_v3(portable: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !portable
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("movbe")
        {
            return true;
        }
    }
    let _ = portable;
    false
}

/// True if undoing the predictions of two frames in one go is quicker than one frame after
/// the other: the case when the code in use takes channels several at a time.
#[inline]
pub(super) fn two_frames_at_once_pays(portable: bool) -> bool {
    use_v3(portable)
}

/// True if reading the bits of two frames by turns ([`read_two`]) is quicker than one frame after the other: on Intel's
/// processors, which take three cycles to count zeros. AMD's take one, and have no time to fill.
#[inline]
pub(super) fn reading_two_pays(portable: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if use_v3(portable) && slow_vpmulld() {
            return true;
        }
    }
    let _ = portable;
    false
}

/// The first pass over a frame: reads the bits of every subframe. `data` starts right after
/// the frame header. For channel `c`, the warm-up samples and the residual (or the samples
/// themselves, if they are not predicted) are written to `samples[c * blocksize..][..blocksize]`,
/// except for the 33-bit samples of a side channel where one of them doesn't fit in 32, which go
/// to `wide`; without room there that is a fault. `portable` keeps to the copy of the code
/// compiled for the baseline instruction set.
pub(super) fn read_subframes(
    data: &[u8],
    header: &FrameHeader,
    samples: &mut [i32],
    wide: &mut [i64],
    portable: bool,
) -> Result<FrameBits, Fault> {
    #[cfg(target_arch = "x86_64")]
    {
        if use_v3(portable) {
            // SAFETY: `read_subframes_v3` is ordinary code compiled with the AVX2, BMI1, BMI2,
            // LZCNT and MOVBE instruction sets enabled, and `use_v3` has just checked that
            // this processor has all five.
            return unsafe { read_subframes_v3(data, header, samples, wide) };
        }
    }
    let _ = portable;
    read_subframes_baseline(data, header, samples, wide)
}

/// What the second pass made of a frame, and of the one with it.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Undone {
    /// The frame's side channel has samples that need 33 bits: it is in the wide buffer rather than in the channel's own place.
    pub wide_side: bool,
    /// The side channel of the frame ahead would need the wide buffer: nothing can be made of that frame now.
    pub ahead_lost: bool,
}

/// The second pass: rebuilds the samples of every channel in place from what
/// [`read_subframes`] left, undoing the predictions and putting back the wasted bits. Stereo
/// decorrelation is left to the caller.
///
/// A side channel of 33 bits is treated as one of 32, which it nearly always is, and only done
/// again in `wide` when that turns out to be wrong. `wide` has room for a block if there is such a
/// channel in `frame`. `ahead` is a second frame to do in the same go.
pub(super) fn undo_predictions(
    frame: ReadFrame<'_>,
    ahead: Option<ReadFrame<'_>>,
    wide: &mut [i64],
    portable: bool,
) -> Undone {
    let mut both;
    let mut one;
    let frames: &mut [ReadFrame<'_>] = match ahead {
        Some(ahead) => {
            both = [frame, ahead];
            &mut both
        }
        None => {
            one = [frame];
            &mut one
        }
    };
    #[cfg(target_arch = "x86_64")]
    {
        if use_v3(portable) {
            // SAFETY: as in `read_subframes`: the processor has what `undo_predictions_v3`
            // is compiled for.
            return unsafe { undo_predictions_v3(frames, wide) };
        }
    }
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    {
        if !portable {
            return undo_frames_neon(frames, wide);
        }
    }
    let _ = portable;
    undo_predictions_baseline(frames, wide)
}

/// Makes one copy of the subframe decoder. A frame is decoded in two passes: first the bits of
/// every channel are read (headers, warm-up samples, residuals), then the predictions are
/// undone. The hot loops are functions of their own so that each has the processor's
/// registers to itself, and reading everything first lets the second pass take the channels
/// several at a time where that is faster.
///
/// On x86-64 there are two copies. The second is compiled for processors of the last decade:
/// the compiler may use `lzcnt`, `movbe` and the three-operand shifts in the Rice decoder,
/// and the prediction pass uses the AVX2 kernels of `x86.rs`. It is chosen at run time, as
/// libFLAC chooses the BMI2 build of its Rice reader.
macro_rules! subframe_decoder {
    ($(#[$feature:meta])? $read_all:ident, $read:ident, $rice:ident, $undo:ident, $undo_frames:ident) => {
        $(#[$feature])?
        fn $read_all(
            data: &[u8],
            header: &FrameHeader,
            samples: &mut [i32],
            wide: &mut [i64],
        ) -> Result<FrameBits, Fault> {
            let blocksize = header.blocksize as usize;
            let channels = (header.channels as usize).min(MAX_CHANNELS);
            let mut reader = BitReader::new(data);
            let mut bits = FrameBits { plans: [SubframePlan::EMPTY; MAX_CHANNELS], channels: 0, blocksize, length: 0 };
            for ((channel, out), plan) in
                samples.chunks_exact_mut(blocksize).enumerate().zip(&mut bits.plans[..channels])
            {
                $read(&mut reader, out, wide, header.subframe_bits(channel), plan)?;
                if reader.overran() {
                    return Err(Fault::Truncated);
                }
                bits.channels += 1;
            }
            // The frame is padded with zero bits to a whole byte.
            let padding = reader.align_to_byte();
            if reader.overran() {
                return Err(Fault::Truncated);
            }
            if padding != 0 {
                return Err(LOST_SYNC);
            }
            bits.length = reader.bit_position() / 8;
            Ok(bits)
        }

        $(#[$feature])?
        #[inline(never)]
        fn $read(
            reader: &mut BitReader,
            out: &mut [i32],
            wide: &mut [i64],
            bits: u32,
            plan: &mut SubframePlan,
        ) -> Result<(), Fault> {
            read_subframe(reader, out, wide, bits, plan, |reader: &mut BitReader, out: &mut [i32], parameter: u32| {
                $rice(reader, out, parameter)
            })
        }

        /// The Rice codes of one partition. A function of its own: its loop wants every
        /// register there is.
        $(#[$feature])?
        #[inline(never)]
        fn $rice(reader: &mut BitReader, out: &mut [i32], parameter: u32) -> Result<(), RiceError> {
            reader.read_rice_block(out, parameter)
        }

        /// The second pass over one frame or two.
        $(#[$feature])?
        #[inline(never)]
        fn $undo(frames: &mut [ReadFrame<'_>], wide: &mut [i64]) -> Undone {
            $undo_frames(frames, wide)
        }
    };
}

subframe_decoder!(
    read_subframes_baseline,
    read_subframe_baseline,
    read_rice_baseline,
    undo_predictions_baseline,
    undo_frames_one_channel_at_a_time
);
#[cfg(target_arch = "x86_64")]
subframe_decoder!(
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
    read_subframes_v3,
    read_subframe_v3,
    read_rice_v3,
    undo_predictions_v3,
    undo_frames_avx2
);

/// The first pass over a frame that stops wherever a run of Rice codes is to be read, so that those of two frames can be read by
/// turns.
#[cfg(target_arch = "x86_64")]
struct Reading<'a> {
    reader: BitReader<'a>,
    header: &'a FrameHeader,
    samples: &'a mut [i32],
    wide: &'a mut [i64],
    bits: FrameBits,
    /// Whether the subframe `bits.channels` has been begun.
    begun: bool,
    /// What is to be read next: codes with this parameter, to these places in `samples`.
    at: usize,
    end: usize,
    parameter: u32,
    /// The partitions of the subframe after that, their length and that of their parameters.
    partitions: u32,
    partition_samples: usize,
    parameter_bits: u32,
}

#[cfg(target_arch = "x86_64")]
impl<'a> Reading<'a> {
    fn new(data: &'a [u8], header: &'a FrameHeader, samples: &'a mut [i32], wide: &'a mut [i64]) -> Reading<'a> {
        let bits = FrameBits { plans: [SubframePlan::EMPTY; MAX_CHANNELS], channels: 0, blocksize: header.blocksize as usize, length: 0 };
        let (at, end, parameter) = (0, 0, 0);
        let (partitions, partition_samples, parameter_bits) = (0, 0, 0);
        Reading { reader: BitReader::new(data), header, samples, wide, bits, begun: false, at, end, parameter, partitions, partition_samples, parameter_bits }
    }

    /// Reads on from the end of a run of codes to the next one. False if there is none, and the frame is read.
    #[inline(always)]
    fn next_run(&mut self) -> Result<bool, Fault> {
        let blocksize = self.bits.blocksize;
        loop {
            while self.partitions > 0 {
                self.partitions -= 1;
                self.at = self.end;
                self.end += self.partition_samples;
                let current = self.samples.get_mut(self.at..self.end).ok_or(LOST_SYNC)?;
                if let Some(parameter) = read_partition_head(&mut self.reader, current, self.parameter_bits)? {
                    self.parameter = parameter;
                    if self.at < self.end {
                        return Ok(true);
                    }
                }
            }
            let channel = self.bits.channels;
            if self.begun {
                self.begun = false;
                if self.reader.overran() {
                    return Err(Fault::Truncated);
                }
                self.bits.channels += 1;
                continue;
            }
            if channel == (self.header.channels as usize).min(MAX_CHANNELS) {
                // The frame is padded with zero bits to a whole byte.
                let padding = self.reader.align_to_byte();
                if self.reader.overran() {
                    return Err(Fault::Truncated);
                }
                if padding != 0 {
                    return Err(LOST_SYNC);
                }
                self.bits.length = self.reader.bit_position() / 8;
                return Ok(false);
            }
            let start = channel * blocksize;
            let out = self.samples.get_mut(start..start + blocksize).ok_or(LOST_SYNC)?;
            self.begun = true;
            let plan = &mut self.bits.plans[channel];
            if read_subframe_head(&mut self.reader, out, self.wide, self.header.subframe_bits(channel), plan)? {
                let partitions;
                (partitions, self.parameter_bits) = read_residual_head(&mut self.reader, blocksize, plan.order)?;
                self.partition_samples = blocksize >> partitions;
                self.partitions = 1 << partitions;
                // The first partition is shorter by the warm-up samples.
                self.partitions -= 1;
                (self.at, self.end) = (start + plan.order, start + self.partition_samples);
                let current = &mut self.samples[self.at..self.end];
                if let Some(parameter) = read_partition_head(&mut self.reader, current, self.parameter_bits)? {
                    self.parameter = parameter;
                    if self.at < self.end {
                        return Ok(true);
                    }
                }
            }
        }
    }

    /// Reads the next `n` codes alone.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
    #[inline]
    fn codes(&mut self, n: usize) -> Result<(), Fault> {
        read_rice_v3(&mut self.reader, &mut self.samples[self.at..self.at + n], self.parameter)?;
        self.at += n;
        Ok(())
    }

    /// Reads all from here on alone; `more` is what [`Self::next_run`] gave.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
    fn rest(mut self, mut more: bool) -> Result<FrameBits, Fault> {
        while more {
            self.codes(self.end - self.at)?;
            more = self.next_run()?;
        }
        Ok(self.bits)
    }
}

/// A frame for [`read_two`]: what [`read_subframes`] is given for one.
#[cfg(target_arch = "x86_64")]
pub(super) struct Frame<'a> {
    pub data: &'a [u8],
    pub header: &'a FrameHeader,
    pub samples: &'a mut [i32],
    pub wide: &'a mut [i64],
}

/// [`read_subframes`] for two frames, their Rice codes read by turns. Of the second frame it gives nothing if there is anything
/// wrong with either.
///
/// Only where [`use_v3`] says that the processor can.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
pub(super) fn read_two(first: Frame<'_>, second: Frame<'_>) -> (Result<FrameBits, Fault>, Option<FrameBits>) {
    let mut pieces = Pieces::new();
    let mut a = Reading::new(first.data, first.header, first.samples, first.wide);
    let mut b = Reading::new(second.data, second.header, second.samples, second.wide);
    let mut more_a = match a.next_run() {
        Ok(more) => more,
        Err(fault) => return (Err(fault), None),
    };
    let mut more_b = b.next_run();
    while let (true, Ok(true)) = (more_a, &more_b) {
        let (left_a, left_b) = (a.end - a.at, b.end - b.at);
        // Partitions that would end a little apart, as after predictors of two orders, are brought level, so that those after them
        // begin together.
        let apart = left_a.abs_diff(left_b);
        if apart > 0 && apart <= 32 {
            if left_a > left_b {
                if let Err(fault) = a.codes(apart) {
                    return (Err(fault), None);
                }
            } else if let Err(fault) = b.codes(apart) {
                more_b = Err(fault);
                break;
            }
        }
        let n = (a.end - a.at).min(b.end - b.at);
        let out = [&mut a.samples[a.at..a.at + n], &mut b.samples[b.at..b.at + n]];
        let [read_a, read_b] = two::read(&mut a.reader, &mut b.reader, out, [a.parameter, b.parameter], &mut pieces);
        a.at += n;
        b.at += n;
        if let Err(error) = read_a {
            return (Err(error.into()), None);
        }
        if let Err(error) = read_b {
            more_b = Err(error.into());
        } else if b.at == b.end {
            more_b = b.next_run();
        }
        if a.at == a.end {
            more_a = match a.next_run() {
                Ok(more) => more,
                Err(fault) => return (Err(fault), None),
            };
        }
    }
    match a.rest(more_a) {
        Ok(bits) => (Ok(bits), more_b.ok().and_then(|more| b.rest(more).ok())),
        Err(fault) => (Err(fault), None),
    }
}

/// Reads the bits of one subframe of `out.len()` samples of `bits` bits (1 to 33): the header,
/// then the samples themselves (constant, verbatim) or the warm-up samples, the predictor and
/// the residual. Warm-up samples and residual are left in `out` (warm-up samples that need 33 bits
/// in `wide`) for the second pass.
#[inline(always)]
fn read_subframe(
    reader: &mut BitReader,
    out: &mut [i32],
    wide: &mut [i64],
    bits: u32,
    plan: &mut SubframePlan,
    rice: impl Fn(&mut BitReader, &mut [i32], u32) -> Result<(), RiceError>,
) -> Result<(), Fault> {
    if read_subframe_head(reader, out, wide, bits, plan)? {
        read_residual(reader, out, plan.order, rice)?;
    }
    Ok(())
}

/// [`read_subframe`] up to the residual, if there is one: then it gives true.
#[inline(always)]
fn read_subframe_head(
    reader: &mut BitReader,
    out: &mut [i32],
    wide: &mut [i64],
    bits: u32,
    plan: &mut SubframePlan,
) -> Result<bool, Fault> {
    let blocksize = out.len();
    let lead = reader.read_bits(8);
    let has_wasted_bits = lead & 1 != 0;
    let kind = lead & 0xfe;

    let mut bits = bits;
    let mut wasted = 0;
    if has_wasted_bits {
        wasted = reader.read_unary().ok_or(Fault::Truncated)?.saturating_add(1);
        if wasted >= bits {
            return Err(LOST_SYNC);
        }
        bits -= wasted;
    }
    plan.bits = bits;
    plan.wasted = wasted;
    plan.in_wide = false;
    plan.prediction = Prediction::None;
    plan.order = 0;

    if kind & 0x80 != 0 {
        return Err(LOST_SYNC);
    } else if kind == 0 {
        // Constant.
        let value = reader.read_bits_signed_wide(bits);
        if let Ok(value) = i32::try_from(value) {
            out.fill(value);
        } else {
            wide.get_mut(..blocksize).ok_or(LOST_SYNC)?.fill(value);
            plan.in_wide = true;
        }
    } else if kind == 2 {
        // Verbatim.
        if bits <= 32 {
            for sample in out.iter_mut() {
                *sample = reader.read_bits_signed(bits);
            }
        } else {
            for sample in wide.get_mut(..blocksize).ok_or(LOST_SYNC)? {
                *sample = reader.read_bits_signed_wide(bits);
            }
            plan.in_wide = true;
        }
    } else if kind < 16 {
        return Err(UNPARSEABLE);
    } else if kind <= 24 || kind >= 64 {
        // A predictor: fixed, of order 0 to 4, or linear, of order 1 to 32.
        let is_lpc = kind >= 64;
        let order = if is_lpc { (((kind >> 1) & 31) + 1) as usize } else { ((kind >> 1) & 7) as usize };
        if blocksize <= order {
            return Err(LOST_SYNC);
        }
        if bits <= 32 {
            for sample in &mut out[..order] {
                *sample = reader.read_bits_signed(bits);
            }
        } else {
            let mut warm = [0i64; 32];
            for (sample, narrow) in warm.iter_mut().zip(&mut out[..order]) {
                *sample = reader.read_bits_signed_wide(bits);
                *narrow = *sample as i32;
                plan.in_wide |= i64::from(*narrow) != *sample;
            }
            if plan.in_wide {
                wide.get_mut(..blocksize).ok_or(LOST_SYNC)?[..order].copy_from_slice(&warm[..order]);
            }
        }
        if is_lpc {
            let precision = reader.read_bits(4);
            if precision == 15 {
                return Err(LOST_SYNC);
            }
            let shift = reader.read_bits_signed(5);
            if shift < 0 {
                return Err(LOST_SYNC);
            }
            plan.shift = shift as u32;
            for c in &mut plan.coefficients[..order] {
                *c = reader.read_bits_signed(precision + 1);
            }
        }
        plan.prediction = if is_lpc { Prediction::Lpc } else { Prediction::Fixed };
        plan.order = order;
        return Ok(true);
    } else {
        return Err(UNPARSEABLE);
    }
    Ok(false)
}

/// Undoes the prediction of one subframe in place, from what [`read_subframe`] left.
#[inline(always)]
fn undo_prediction<const VECTOR: bool>(plan: &SubframePlan, out: &mut [i32], wide: &mut [i64]) {
    let blocksize = out.len();
    let order = plan.order.min(32);
    match plan.prediction {
        Prediction::None => {}
        Prediction::Fixed if plan.in_wide => {
            // The first pass has made sure of the wide buffer and of the order.
            if let (Some(wide), Some(residual)) = (wide.get_mut(..blocksize), out.get(order..)) {
                restore::fixed_restore_33bit(residual, wide, order);
            }
        }
        Prediction::Fixed => restore::fixed_restore(out, order),
        Prediction::Lpc => {
            let coefficients = &plan.coefficients[..order];
            if plan.in_wide {
                if let (Some(wide), Some(residual)) = (wide.get_mut(..blocksize), out.get(order..)) {
                    restore::lpc_restore_33bit(residual, wide, coefficients, plan.shift);
                }
            } else if restore::lpc_fits_32bit(plan.bits, coefficients, plan.shift) {
                restore::lpc_restore(out, coefficients, plan.shift, VECTOR);
            } else {
                restore::lpc_restore_wide(out, coefficients, plan.shift, VECTOR);
            }
        }
    }
}

/// What is left to do for one subframe once its prediction is undone: puts the wasted bits back under the samples, and does
/// those of 33 bits again in `wide` if they aren't all what they are in 32. Returns true if the samples are in `wide`, `None` if
/// they should be and there is no room.
#[inline(always)]
fn finish_subframe(plan: &SubframePlan, out: &mut [i32], wide: &mut [i64]) -> Option<bool> {
    if plan.in_wide {
        return Some(true);
    }
    if plan.bits > 32 && plan.prediction != Prediction::None {
        let (coefficients, shift) = plan.as_linear();
        if !restore::was_right_in_32_bits(out, coefficients, shift) {
            let wide = wide.get_mut(..out.len())?;
            restore::residual_again(out, coefficients, shift);
            for (w, &warm) in wide.iter_mut().zip(&out[..coefficients.len()]) {
                *w = i64::from(warm);
            }
            undo_prediction::<false>(&SubframePlan { in_wide: true, ..*plan }, out, wide);
            return Some(true);
        }
    }
    if plan.wasted > 0 {
        // The bits that differ from the sign, of all samples.
        let used = if plan.bits + plan.wasted < 33 { 0 } else { out.iter().fold(0, |used, &sample| used | (sample ^ (sample >> 31))) };
        if plan.wasted < 32 && used >> (31 - plan.wasted) == 0 {
            for sample in out.iter_mut() {
                *sample = ((*sample as u32) << plan.wasted) as i32;
            }
        } else {
            for (w, &sample) in wide.get_mut(..out.len())?.iter_mut().zip(out.iter()) {
                *w = ((i64::from(sample) as u64) << (plan.wasted & 63)) as i64;
            }
            return Some(true);
        }
    }
    Some(false)
}

/// The second pass of the copy of the code for any processor: one channel at a time. The
/// wide buffer belongs to the first frame.
#[inline(always)]
fn undo_frames_one_channel_at_a_time(frames: &mut [ReadFrame<'_>], wide: &mut [i64]) -> Undone {
    let mut undone = Undone::default();
    for (index, frame) in frames.iter_mut().enumerate() {
        let wide: &mut [i64] = if index == 0 { &mut *wide } else { &mut [] };
        for (plan, out) in frame.channels() {
            undo_prediction::<false>(plan, out, wide);
            undone.add(finish_subframe(plan, out, wide));
        }
    }
    undone
}

/// The fixed predictors of order 1 to 4 written as linear predictors with a shift of 0. In
/// wrapping arithmetic they give what [`restore::fixed_restore`] gives.
const FIXED_AS_LPC: [[i32; 4]; 5] = [[0; 4], [1, 0, 0, 0], [2, -1, 0, 0], [3, -3, 1, 0], [4, -6, 4, -1]];

/// How a subframe's prediction can be undone alongside others'.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SumWidth {
    /// 32-bit sums.
    Narrow,
    /// 64-bit sums.
    Wide,
    /// A fixed predictor: its results are the same either way, as it has no shift.
    Either,
}

/// A channel whose prediction can be undone by the vector kernels, alongside others.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
struct Lane<'a> {
    data: &'a mut [i32],
    coefficients: &'a [i32],
    shift: u32,
    width: SumWidth,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm"))]
impl<'a> Lane<'a> {
    /// The channel of `plan` as the kernels take it. `Err` gives the samples back if the
    /// subframe has no prediction to undo or needs the 33-bit path.
    #[inline(always)]
    fn new(plan: &'a SubframePlan, data: &'a mut [i32]) -> Result<Lane<'a>, &'a mut [i32]> {
        if plan.in_wide || data.len() <= plan.order {
            return Err(data);
        }
        match plan.prediction {
            Prediction::Fixed if (1..=4).contains(&plan.order) => Ok(Lane {
                data,
                coefficients: &FIXED_AS_LPC[plan.order][..plan.order],
                shift: 0,
                width: SumWidth::Either,
            }),
            Prediction::Lpc if (1..=32).contains(&plan.order) => {
                let coefficients = &plan.coefficients[..plan.order];
                let width = if restore::lpc_fits_32bit(plan.bits, coefficients, plan.shift) {
                    SumWidth::Narrow
                } else {
                    SumWidth::Wide
                };
                Ok(Lane { data, coefficients, shift: plan.shift, width })
            }
            _ => Err(data),
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    fn channel(self) -> arm::Channel<'a> {
        arm::Channel { data: self.data, coefficients: self.coefficients, shift: self.shift }
    }

    #[cfg(target_arch = "x86_64")]
    fn channel(self) -> x86::Channel<'a> {
        x86::Channel { data: self.data, coefficients: self.coefficients, shift: self.shift }
    }

    /// Undoes the prediction of this channel alone, with the scalar code.
    #[inline(always)]
    fn alone(self) {
        match self.width {
            SumWidth::Either => restore::fixed_restore(self.data, self.coefficients.len()),
            SumWidth::Wide => restore::lpc_restore_wide(self.data, self.coefficients, self.shift, cfg!(target_arch = "x86_64")),
            SumWidth::Narrow => restore::lpc_restore(self.data, self.coefficients, self.shift, cfg!(target_arch = "x86_64")),
        }
    }
}

/// The most channels the second pass has before it: two frames' worth.
#[cfg(target_arch = "x86_64")]
const MAX_LANES: usize = 2 * MAX_CHANNELS;

/// Undoes the predictions of up to four channels that agree on the width of their sums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn undo_group(group: &mut [Option<Lane<'_>>; 4], width: SumWidth) {
    let order = |lane: &Option<Lane<'_>>| lane.as_ref().map_or(0, |lane| lane.coefficients.len());
    let linear = |lane: &Option<Lane<'_>>| lane.as_ref().is_some_and(|lane| lane.width != SumWidth::Either);
    let top = group.iter().map(order).max().unwrap_or(0);
    let wide = width == SumWidth::Wide;
    if let [Some(_), Some(_), Some(_), Some(_)] = group {
        if x86::four_at_once_pays(top, wide) {
            if let [Some(a), Some(b), Some(c), Some(d)] = std::mem::take(group) {
                x86::lpc_restore_four([[a.channel(), b.channel()], [c.channel(), d.channel()]], wide);
            }
            return;
        }
    }
    if wide && top > x86::WIDE_MAX_ORDER {
        for lane in group.iter_mut().filter_map(Option::take) {
            lane.alone();
        }
        return;
    }
    // Two at a time. Two fixed predictors with no linear one between them are quicker one
    // after the other: each is a few additions.
    let [first, second, third, fourth] = group;
    for (a, b) in [(first, second), (third, fourth)] {
        if a.is_some() && b.is_some() && (linear(a) || linear(b)) {
            if let (Some(a), Some(b)) = (a.take(), b.take()) {
                x86::lpc_restore_pair([a.channel(), b.channel()], wide);
            }
        } else {
            for lane in [a.take(), b.take()].into_iter().flatten() {
                lane.alone();
            }
        }
    }
}

/// The second pass with the AVX2 kernels: every channel of the frames that has a predictor is
/// put with others whose sums have the same width, four or two at a time, whatever frame or
/// channel they are. The frames must have the same block size to share; if they do not, each
/// is done on its own. The wide buffer belongs to the first frame.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn undo_frames_avx2(frames: &mut [ReadFrame<'_>], wide: &mut [i64]) -> Undone {
    if let [first, second] = frames {
        if first.bits.blocksize != second.bits.blocksize {
            let undone = undo_frames_avx2(std::slice::from_mut(first), wide);
            let ahead = undo_frames_avx2(std::slice::from_mut(second), &mut []);
            return Undone { ahead_lost: ahead.ahead_lost, ..undone };
        }
    }
    // The channels with a predictor the kernels take; the others are finished here.
    let mut lanes: [Option<Lane<'_>>; MAX_LANES] = [const { None }; MAX_LANES];
    let mut count = 0;
    for (index, frame) in frames.iter_mut().enumerate() {
        let wide: &mut [i64] = if index == 0 { &mut *wide } else { &mut [] };
        for (plan, out) in frame.channels() {
            match Lane::new(plan, out) {
                Ok(lane) if count < MAX_LANES => {
                    lanes[count] = Some(lane);
                    count += 1;
                }
                Ok(lane) => lane.alone(),
                Err(out) => undo_prediction::<true>(plan, out, wide),
            }
        }
    }
    let lanes = &mut lanes[..count];
    // A fixed predictor rides with the linear ones, of whichever width there are; with none,
    // it is left for the scalar code below.
    let has = |width: SumWidth| lanes.iter().flatten().any(|lane| lane.width == width);
    let fixed_ride_with = if has(SumWidth::Narrow) {
        Some(SumWidth::Narrow)
    } else if has(SumWidth::Wide) {
        Some(SumWidth::Wide)
    } else {
        None
    };
    for width in [SumWidth::Narrow, SumWidth::Wide] {
        let mut group: [Option<Lane<'_>>; 4] = [None, None, None, None];
        let mut filled = 0;
        for slot in lanes.iter_mut() {
            let belongs = slot.as_ref().is_some_and(|lane| {
                lane.width == width || (lane.width == SumWidth::Either && fixed_ride_with == Some(width))
            });
            if belongs {
                group[filled] = slot.take();
                filled += 1;
                if filled == 4 {
                    undo_group(&mut group, width);
                    filled = 0;
                }
            }
        }
        if filled > 0 {
            undo_group(&mut group, width);
        }
    }
    for lane in lanes.iter_mut().filter_map(Option::take) {
        lane.alone();
    }

    let mut undone = Undone::default();
    for (index, frame) in frames.iter_mut().enumerate() {
        let wide: &mut [i64] = if index == 0 { &mut *wide } else { &mut [] };
        for (plan, out) in frame.channels() {
            undone.add(finish_subframe(plan, out, wide));
        }
    }
    undone
}

/// The second pass with the NEON kernel: a frame's channels two at a time, each with the next,
/// where their sums have the same width. The wide buffer belongs to the first frame.
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
fn undo_frames_neon(frames: &mut [ReadFrame<'_>], wide: &mut [i64]) -> Undone {
    let mut undone = Undone::default();
    for (index, frame) in frames.iter_mut().enumerate() {
        let wide: &mut [i64] = if index == 0 { &mut *wide } else { &mut [] };
        let mut waiting: Option<Lane<'_>> = None;
        for (plan, out) in frame.channels() {
            let lane = match Lane::new(plan, out) {
                Ok(lane) if lane.coefficients.len() <= arm::MAX_ORDER => lane,
                Ok(lane) => {
                    lane.alone();
                    continue;
                }
                Err(out) => {
                    undo_prediction::<false>(plan, out, wide);
                    continue;
                }
            };
            let Some(before) = waiting.take() else {
                waiting = Some(lane);
                continue;
            };
            // A fixed predictor can ride with a linear one of either width. Two of them are
            // quicker one after the other: each is a few additions.
            let width = if before.width == SumWidth::Either { lane.width } else { before.width };
            let agree = [before.width, lane.width].iter().all(|&w| w == width || w == SumWidth::Either);
            if agree && width != SumWidth::Either {
                arm::lpc_restore_pair([before.channel(), lane.channel()], width == SumWidth::Wide);
            } else {
                before.alone();
                waiting = Some(lane);
            }
        }
        if let Some(lane) = waiting {
            lane.alone();
        }
        for (plan, out) in frame.channels() {
            undone.add(finish_subframe(plan, out, wide));
        }
    }
    undone
}

/// Reads the residual of a subframe into `out[order..]`: the coding method, the partition
/// order, then each partition's Rice parameter and codes (or its raw samples when escaped).
#[inline(always)]
fn read_residual(
    reader: &mut BitReader,
    out: &mut [i32],
    order: usize,
    rice: impl Fn(&mut BitReader, &mut [i32], u32) -> Result<(), RiceError>,
) -> Result<(), Fault> {
    let (partition_order, parameter_bits) = read_residual_head(reader, out.len(), order)?;
    let partition_samples = out.len() >> partition_order;
    let mut rest = &mut out[order..];
    for partition in 0..1u32 << partition_order {
        let count = if partition == 0 { partition_samples - order } else { partition_samples };
        // The checks above make the counts add up to the residual's length.
        let (current, tail) = rest.split_at_mut_checked(count).ok_or(LOST_SYNC)?;
        rest = tail;
        if let Some(parameter) = read_partition_head(reader, current, parameter_bits)? {
            rice(reader, current, parameter)?;
        }
    }
    Ok(())
}

/// The start of a residual: the order of its partitions, and how many bits their parameters have.
#[inline(always)]
fn read_residual_head(reader: &mut BitReader, blocksize: usize, order: usize) -> Result<(u32, u32), Fault> {
    let parameter_bits = match reader.read_bits(2) {
        0 => 4,
        1 => 5,
        _ => return Err(UNPARSEABLE),
    };
    let partition_order = reader.read_bits(4);
    if blocksize >> partition_order < order || blocksize % (1usize << partition_order) != 0 {
        return Err(LOST_SYNC);
    }
    Ok((partition_order, parameter_bits))
}

/// The start of a partition: its Rice parameter. If it has none but raw samples, those are read as well.
#[inline(always)]
fn read_partition_head(reader: &mut BitReader, out: &mut [i32], parameter_bits: u32) -> Result<Option<u32>, Fault> {
    let parameter = reader.read_bits(parameter_bits);
    if parameter < (1 << parameter_bits) - 1 {
        return Ok(Some(parameter));
    }
    let raw_bits = reader.read_bits(5);
    if raw_bits == 0 {
        out.fill(0);
    } else {
        for sample in out.iter_mut() {
            *sample = reader.read_bits_signed(raw_bits);
        }
        if reader.overran() {
            return Err(Fault::Truncated);
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> HeaderContext {
        HeaderContext {
            has_stream_info: true,
            min_blocksize: 4096,
            max_blocksize: 4096,
            sample_rate: 44100,
            bits_per_sample: 16,
            fixed_block_size: 0,
        }
    }

    fn with_crc(mut header: Vec<u8>) -> Vec<u8> {
        header.push(crc8(&header));
        header
    }

    fn parsed(data: &[u8], context: &HeaderContext) -> FrameHeader {
        match parse_header(data, context) {
            HeaderOutcome::Header(h) => h,
            HeaderOutcome::Truncated => panic!("truncated"),
            HeaderOutcome::Bad { kind, resume } => panic!("bad header: {kind:?} at {resume}"),
        }
    }

    /// Side channels of 33 bits, loud ones that go beyond 32 and come back among them, and such as no encoder makes: what is said to be
    /// right in 32 bits is what the exact way gives, from both copies of the code, in both of two frames.
    #[test]
    fn sides_of_33_bits_as_the_exact_way() {
        let mut x = 5u64;
        let mut next = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as i64
        };
        let (mut narrow, mut wider) = (0, 0);
        for round in 0..6000 {
            let blocksize = 40 + next() as usize % 300;
            let mut plan = SubframePlan { bits: 33, prediction: Prediction::Lpc, ..SubframePlan::EMPTY };
            if round % 3 == 0 {
                (plan.prediction, plan.order) = (Prediction::Fixed, next() as usize % 5);
            } else {
                // A fixed predictor's coefficients, scaled up, and a little of others.
                plan.order = 1 + next() as usize % 32;
                plan.shift = next() as u32 % 13;
                let of = &FIXED_AS_LPC[plan.order.min(1 + next() as usize % 4)];
                for (j, c) in plan.coefficients[..plan.order].iter_mut().enumerate() {
                    *c = (of.get(j).copied().unwrap_or(0) << plan.shift) + if round % 3 == 1 { 0 } else { (next() % 9 - 4) as i32 };
                }
            }
            let (coefficients, shift) = plan.as_linear();
            // Around what 32 bits hold, or well within it.
            let loud = [0.4, 0.97, 1.01, 1.9][next() as usize % 4] * f64::from(1u32 << 31);
            let (speed, start) = (0.0001 * (next() % 300) as f64, next() as f64);
            let mut exact: Vec<i64> = (0..blocksize).map(|i| (loud * (start + speed * i as f64).sin()) as i64 + next() % 512).collect();
            let mut side = vec![0i32; blocksize];
            for (at, residual) in side.iter_mut().enumerate().skip(plan.order) {
                let sum: i64 = coefficients.iter().zip(exact[..at].iter().rev()).map(|(&c, &sample)| i64::from(c) * sample).sum();
                *residual = (exact[at] - (sum >> shift)) as i32;
            }
            if round % 16 == 0 {
                side[plan.order..].iter_mut().for_each(|residual| *residual = next() as u32 as i32);
            }
            let mut warm = vec![0i64; blocksize];
            for (at, &sample) in exact[..plan.order].iter().enumerate() {
                (side[at], warm[at]) = (sample as i32, sample);
                plan.in_wide |= i64::from(sample as i32) != sample;
            }
            // What the residual gives, which is another thing where it didn't fit in 32 bits.
            exact.copy_from_slice(&warm);
            undo_prediction::<false>(&SubframePlan { in_wide: true, ..plan }, &mut side.clone(), &mut exact);
            let fits = exact.iter().all(|&sample| i64::from(sample as i32) == sample);

            let mut bits = FrameBits { plans: [SubframePlan::EMPTY; MAX_CHANNELS], channels: 2, blocksize, length: 0 };
            bits.plans[0] = SubframePlan { bits: 32, in_wide: false, ..plan };
            bits.plans[1] = plan;
            for portable in [true, false] {
                let mut first = [&side[..], &side[..]].concat();
                let mut second = first.clone();
                let mut wide = warm.clone();
                let frame = ReadFrame { bits: &bits, samples: &mut first };
                // A frame ahead whose warm-up samples need the wide buffer isn't read.
                let ahead = (!plan.in_wide).then_some(ReadFrame { bits: &bits, samples: &mut second });
                let two = ahead.is_some();
                let undone = undo_predictions(frame, ahead, &mut wide, portable);
                let what = format!("round {round}: order {}, shift {shift}, portable {portable}", plan.order);
                assert_eq!(undone.ahead_lost, two && undone.wide_side, "{what}");
                assert!(fits || undone.wide_side, "{what}");
                if undone.wide_side {
                    assert!(wide == exact, "{what}");
                } else {
                    for samples in [&first, &second] {
                        assert!(samples[blocksize..].iter().zip(&exact).all(|(&a, &b)| i64::from(a) == b), "{what}");
                    }
                }
                // Nothing that an encoder makes of such music is done twice for nothing.
                assert!(!fits || !undone.wide_side || round % 3 == 2 || round % 16 == 0, "{what}");
                *(if undone.wide_side { &mut wider } else { &mut narrow }) += 1;
            }
        }
        assert!(narrow > 1000 && wider > 1000, "{narrow} in 32 bits, {wider} in more");
    }

    /// Wasted bits under samples that have 33 bits with them.
    #[test]
    fn wasted_bits_under_33() {
        for wasted in 0..=32u32 {
            let bits = 33 - wasted;
            let most = ((1i64 << (bits - 1)) - 1).min(i64::from(i32::MAX)) as i32;
            for samples in [vec![0; 5], vec![most.min(1), -1, 0, 0, 0], vec![most / 2, -(most / 2) - 1, 0, 0, 0], vec![0, 0, most, 0, 0], vec![0, 0, 0, -most - 1, 0]] {
                let plan = SubframePlan { bits, wasted, ..SubframePlan::EMPTY };
                let exact: Vec<i64> = samples.iter().map(|&sample| i64::from(sample) << wasted).collect();
                // With 32 of them not even silence is looked at.
                let fits = wasted < 32 && exact.iter().all(|&sample| i64::from(sample as i32) == sample);
                let (mut out, mut wide) = (samples.clone(), vec![7i64; 5]);
                assert_eq!(finish_subframe(&plan, &mut out, &mut wide), Some(!fits), "{wasted} bits under {samples:?}");
                assert!(if fits { out.iter().zip(&exact).all(|(&a, &b)| i64::from(a) == b) } else { wide == exact }, "{wasted} bits under {samples:?}");
                assert_eq!(finish_subframe(&plan, &mut samples.clone(), &mut []), fits.then_some(false));
            }
        }
    }

    #[test]
    fn plain_fixed_blocksize_header() {
        // 4096 samples, 44.1 kHz, mid-side, 16 bits, frame 3.
        let data = with_crc(vec![0xff, 0xf8, 0xc9, 0xa8, 0x03]);
        let h = parsed(&data, &context());
        assert_eq!((h.blocksize, h.sample_rate, h.channels, h.bits_per_sample), (4096, 44100, 2, 16));
        assert_eq!(h.assignment, Assignment::MidSide);
        assert_eq!(h.sample_number, 3 * 4096);
        assert_eq!(h.next_fixed_block_size, 4096);
        assert_eq!(h.length, 6);
    }

    #[test]
    fn every_block_size_and_sample_rate_code() {
        let sizes = [0, 192, 576, 1152, 2304, 4608, 0, 0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
        for (code, &size) in sizes.iter().enumerate().skip(1) {
            let mut bytes = vec![0xff, 0xf8, (code as u8) << 4 | 0x09, 0x08, 0x00];
            let want = match code {
                6 => {
                    bytes.push(0x0f);
                    16
                }
                7 => {
                    bytes.extend_from_slice(&[0x12, 0x33]);
                    0x1234
                }
                _ => size,
            };
            assert_eq!(parsed(&with_crc(bytes), &context()).blocksize, want, "block size code {code}");
        }
        let rates = [44100, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000];
        for (code, &rate) in rates.iter().enumerate() {
            let bytes = vec![0xff, 0xf8, 0xc0 | code as u8, 0x08, 0x00];
            assert_eq!(parsed(&with_crc(bytes), &context()).sample_rate, rate, "sample rate code {code}");
        }
        let h = parsed(&with_crc(vec![0xff, 0xf8, 0xcc, 0x08, 0x00, 0x2c]), &context());
        assert_eq!(h.sample_rate, 44000);
        let h = parsed(&with_crc(vec![0xff, 0xf8, 0xcd, 0x08, 0x00, 0xac, 0x44]), &context());
        assert_eq!(h.sample_rate, 44100);
        let h = parsed(&with_crc(vec![0xff, 0xf8, 0xce, 0x08, 0x00, 0x11, 0x3a]), &context());
        assert_eq!(h.sample_rate, 44100);
        // Both extra fields at once: block size first.
        let h = parsed(&with_crc(vec![0xff, 0xf8, 0x6c, 0x08, 0x00, 0xff, 0x30]), &context());
        assert_eq!((h.blocksize, h.sample_rate, h.length), (256, 48000, 8));
    }

    #[test]
    fn sample_sizes_and_channel_codes() {
        for (code, bits) in [(0u8, 16), (1, 8), (2, 12), (4, 16), (5, 20), (6, 24), (7, 32)] {
            let bytes = vec![0xff, 0xf8, 0xc9, code << 1, 0x00];
            assert_eq!(parsed(&with_crc(bytes), &context()).bits_per_sample, bits);
        }
        for channels in 1..=8u8 {
            let bytes = vec![0xff, 0xf8, 0xc9, (channels - 1) << 4, 0x00];
            let h = parsed(&with_crc(bytes), &context());
            assert_eq!((h.channels, h.assignment), (u32::from(channels), Assignment::Independent));
        }
        for (code, assignment) in [(8u8, Assignment::LeftSide), (9, Assignment::RightSide), (10, Assignment::MidSide)] {
            let bytes = vec![0xff, 0xf8, 0xc9, code << 4, 0x00];
            let h = parsed(&with_crc(bytes), &context());
            assert_eq!((h.channels, h.assignment), (2, assignment));
        }
    }

    #[test]
    fn numbers() {
        // A 36-bit sample number in a variable-blocksize frame.
        let data = with_crc(vec![0xff, 0xf9, 0xc9, 0x08, 0xfe, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf]);
        let h = parsed(&data, &context());
        assert_eq!(h.sample_number, (1 << 36) - 1);
        assert_eq!(h.next_fixed_block_size, 0);
        // The same lead byte is not a frame number.
        let data = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0xfe, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf]);
        assert!(matches!(
            parse_header(&data, &context()),
            HeaderOutcome::Bad { kind: FrameErrorKind::BadHeader, resume: 4 }
        ));
        // The largest frame number, 31 bits.
        let data = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0xfd, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf]);
        assert_eq!(parsed(&data, &context()).sample_number, 0x7fff_ffff * 4096);
        // Two-byte number.
        let data = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0xc2, 0x80]);
        assert_eq!(parsed(&data, &context()).sample_number, 128 * 4096);
        // A stream whose stream info gives two block sizes carries sample numbers even without
        // the flag (the old way of marking variable block size).
        let old = HeaderContext { min_blocksize: 1024, ..context() };
        let data = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0xc2, 0x80]);
        assert_eq!(parsed(&data, &old).sample_number, 128);
        // Once a block size is fixed, it is the multiplier.
        let fixed = HeaderContext { fixed_block_size: 1000, ..context() };
        assert_eq!(parsed(&data, &fixed).sample_number, 128_000);
        // Without stream info the frame's own block size is used.
        let bare = HeaderContext::default();
        assert_eq!(parsed(&data, &bare).sample_number, 128 * 4096);
        // It then holds for the frames that follow, whichever number the stream starts at.
        assert_eq!(parsed(&data, &bare).next_fixed_block_size, 4096);
        let first = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0x00]);
        assert_eq!(parsed(&first, &bare).next_fixed_block_size, 4096);
    }

    fn outcome(data: &[u8], context: &HeaderContext) -> (Option<FrameErrorKind>, usize) {
        match parse_header(data, context) {
            HeaderOutcome::Header(h) => (None, h.length),
            HeaderOutcome::Truncated => (None, 0),
            HeaderOutcome::Bad { kind, resume } => (Some(kind), resume),
        }
    }

    #[test]
    fn rejected_headers() {
        let c = context();
        let bad = Some(FrameErrorKind::BadHeader);
        let unparseable = Some(FrameErrorKind::Unparseable);
        // A sync byte inside the header: resume at it.
        assert_eq!(outcome(&[0xff, 0xf8, 0xff, 0x08, 0x00, 0x00], &c), (bad, 2));
        assert_eq!(outcome(&[0xff, 0xf8, 0xc9, 0xff, 0x00, 0x00], &c), (bad, 3));
        // Sample rate code 15.
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xcf, 0x08, 0x00]), &c), (bad, 4));
        // Bad number: a continuation byte as lead, and a lead without its continuation.
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0x80]), &c), (bad, 4));
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0xc2, 0x00]), &c), (bad, 5));
        // Block size 65536.
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0x79, 0x08, 0x00, 0xff, 0xff]), &c), (bad, 6));
        // Wrong CRC: resume after it.
        let mut data = with_crc(vec![0xff, 0xf8, 0xc9, 0x08, 0x00]);
        data[5] ^= 1;
        assert_eq!(outcome(&data, &c), (bad, 6));
        // Reserved codes pass the CRC and are then unparseable: block size 0, sample size 3,
        // channel assignment 11, the reserved bit, and codes that need absent stream info.
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0x09, 0x08, 0x00]), &c), (unparseable, 6));
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0x06, 0x00]), &c), (unparseable, 6));
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0xb8, 0x00]), &c), (unparseable, 6));
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0x09, 0x00]), &c), (unparseable, 6));
        let bare = HeaderContext::default();
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc0, 0x08, 0x00]), &bare), (unparseable, 6));
        assert_eq!(outcome(&with_crc(vec![0xff, 0xf8, 0xc9, 0x00, 0x00]), &bare), (unparseable, 6));
        // Cut short anywhere: more data wanted.
        let data = with_crc(vec![0xff, 0xf9, 0x7e, 0x08, 0xfe, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 1, 2, 3, 4]);
        assert_eq!(data.len(), MAX_HEADER_LENGTH);
        assert_eq!(outcome(&data, &c), (None, 16));
        for cut in 2..data.len() {
            assert!(matches!(parse_header(&data[..cut], &c), HeaderOutcome::Truncated), "cut at {cut}");
        }
    }
}
