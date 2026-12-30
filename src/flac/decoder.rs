// Ported from libFLAC (src/libFLAC/stream_decoder.c).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! Decoding native FLAC streams.
//!
//! ```no_run
//! use crate::flac::decoder::{Decoder, Justify};
//!
//! let file = std::fs::File::open("music.flac")?;
//! let mut decoder = Decoder::new(file)?;
//! let info = decoder.stream_info().clone();
//! let mut samples = Vec::new();
//! while let Some(block) = decoder.read_interleaved(&mut samples, Justify::Left)? {
//!     // `samples` now ends with `block.samples * block.channels` new values.
//!     # let _ = (block, &info);
//!     samples.clear();
//! }
//! # Ok::<(), crate::flac::Error>(())
//! ```
//!
//! # How this follows libFLAC
//!
//! The decoder gives the same samples as libFLAC for every stream libFLAC decodes, and treats
//! damage the same way: a frame with a bad header, a bad CRC or impossible contents is dropped,
//! decoding resumes at the next frame that checks out, and when whole frames have gone missing
//! between two good ones the gap is filled with silence (up to 5 seconds or 50 blocks, as in
//! libFLAC). Each such event is recorded for [`Decoder::take_errors`].
//!
//! It differs in how it gets there. A frame is decoded from memory in two passes (see the
//! module `frame`): the first reads its bits, the second undoes the predictions, in place, in
//! the buffer the samples are handed out from. Its CRC-16 is computed over its bytes in one go.
//!
//! # Processor-specific code
//!
//! On x86-64 the hot loops exist twice, and the copy to use is chosen at run time, as libFLAC
//! chooses its Rice reader:
//!
//! - One copy is for any x86-64 processor. It is safe Rust, but for one unaligned load in the bit reader.
//! - The other is for processors with AVX2, BMI1, BMI2, LZCNT and MOVBE. Its bit reading is the
//!   same source compiled for those instructions. Its second pass is hand-written AVX2
//!   (the module `x86`), which undoes the predictions of two or four channels at once: each
//!   channel's prediction is a chain in which every sample waits for the one before, so one
//!   channel cannot go faster, but several chains can share the same instructions. A stereo
//!   frame has only two channels, so the decoder reads the bits of the next frame as well
//!   when it is already buffered, and does the second pass over both frames together; the
//!   second frame's samples wait in a buffer of their own until their turn comes (see
//!   `judge_frame`). CRC-16 is computed by carry-less multiplication where the processor has
//!   it (the module `crc`). Where the processor also has AVX-512, the 64-bit predictors of
//!   high order (24-bit audio at the higher compression levels) use it, as four channels of
//!   those need more registers than AVX2 has.
//!
//! On Intel's processors the second copy goes further. The bits of two frames are read by turns
//! (`frame::read_two`), as a Rice code, too, waits for the one before it, longer than on
//! AMD's. The next frame's header is looked for in what is buffered, and if the first frame
//! turns out not to end there, what was read of the second is dropped. And their predictions
//! have loops with other multiplications (the module `x86`).
//!
//! Both copies give the same samples and the same error reports for any input, and
//! [`Options::portable_code_only`] forces the first, which is how the tests prove it. The
//! `unsafe` code is confined to calling the second copy after the processor has been asked
//! (in the modules `frame` and `crc`), to calling the AVX-512 loop likewise, to the bit reader's
//! load, to the assembly that reads two frames' codes (`bitreader::two`) and one of the prediction loops, to the loads and stores of the vector code, and to MD5's assembly. Other architectures use the first copy's source, and 64-bit ARM
//! with it NEON's version of the second pass, for two channels at once (the module `arm`), and
//! of CRC-16 (`crc/arm`).
//!
//! Deliberate differences from libFLAC:
//!
//! - A stream must start with the `fLaC` marker (after any ID3v2 tag). libFLAC also accepts a
//!   stream that starts at a frame, or with unrelated bytes before the first frame; here that
//!   needs [`Options::allow_missing_header`], and without it such input is [`Error::NotFlac`].
//! - A frame may not take more than 256 bits per sample (plus a fixed allowance); one that
//!   does is treated as damage. libFLAC has no such limit. No encoder comes near it (it takes
//!   Rice parameters chosen absurdly small), and it bounds what damaged input can make the
//!   decoder buffer: at most twice the largest such frame, about 34 MiB for the largest header
//!   the format allows, and 0.5 MiB for stereo blocks of 4096.
//! - A seek that fails by the seek table is tried once more without it, as the table may be wrong.
//! - Seeking in a stream whose stream info gives no total: libFLAC then guesses the upper bound
//!   of its search and can fail to find samples near the end. Here the guess is replaced as
//!   soon as the search learns better, so those seeks succeed.
//! - A malformed metadata block ends metadata reading and decoding goes on from the block's
//!   contents, as in libFLAC, but the blocks before it stay available.
//! - A stream without a stream info block is decoded as libFLAC decodes it; since there is then
//!   no stream info to show, one is made up from the first frame.
//! - Smaller things: any number of ID3v2 tags, and an ID3v2.4 footer, are skipped before the
//!   marker (libFLAC skips one tag); a picture's type is kept as stored (libFLAC turns types it
//!   does not know into 0); a stream may hold at most 65536 metadata blocks; and after a seek
//!   that fails the decoder is back where it was, with no need for a flush.

mod frame;
mod input;
pub(crate) mod output;
mod restore;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::io::{Read, Seek};

use super::crc::{crc16, crc16_portable};
use super::error::{Error, Result};
use super::format::{
    MetadataBlock, SeekPoint, StreamInfo, VorbisComment, BLOCK_PADDING, SEEKPOINT_PLACEHOLDER, STREAM_MARKER,
};
use super::md5::Md5;
use super::pack;
use super::metadata_read;
use frame::{Assignment, Fault, FrameHeader, HeaderContext, HeaderOutcome, ReadFrame, MAX_HEADER_LENGTH};
use input::Input;

/// How to decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Compute the MD5 of the decoded audio and compare it with the one in the stream info at
    /// the end ([`Decoder::md5_matches`]). Off by default: it costs a large share of the
    /// decoding time. Seeking turns it off, as the audio is then not decoded in full.
    pub verify_md5: bool,
    /// Accept a stream that has no `fLaC` marker and no metadata but starts at a frame, possibly
    /// after bytes that are not FLAC (a stream joined midway). The stream info is then made up
    /// from the first frame that decodes. Off by default.
    pub allow_missing_header: bool,
    /// Use only the code compiled for the processor family's baseline instruction set, not the
    /// copy for newer processors that is otherwise chosen at run time. The samples are the
    /// same either way; this is for testing that, and for timing.
    pub portable_code_only: bool,
}

/// Where a sample sits in the `i32` it is delivered in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Justify {
    /// The sample's value as it is: a 16-bit sample is between -32768 and 32767. For tests.
    #[cfg(test)]
    Right,
    /// Shifted up to fill the `i32`: full scale is the same at every sample size.
    Left,
}

/// What a block of decoded audio is: one frame of the stream, or what is left of one after a
/// seek into its middle, or a block of silence standing in for lost frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    /// Number of the block's first sample, counted per channel from the start of the stream.
    pub first_sample: u64,
    /// Samples per channel in the block.
    pub samples: u32,
    /// Channels in the block. A stream may change this between frames, though few do.
    pub channels: u32,
    /// Bits per sample of the block.
    pub bits_per_sample: u32,
    /// Sample rate of the block in Hz.
    pub sample_rate: u32,
}

impl BlockInfo {
    /// A frame without its first `skip` samples.
    fn of(header: &FrameHeader, skip: u32) -> BlockInfo {
        BlockInfo {
            first_sample: header.sample_number.wrapping_add(u64::from(skip)),
            samples: header.blocksize - skip,
            channels: header.channels,
            bits_per_sample: header.bits_per_sample,
            sample_rate: header.sample_rate,
        }
    }
}

/// What kind of damage the decoder met. The names follow libFLAC's
/// `FLAC__StreamDecoderErrorStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameErrorKind {
    /// Bytes that are not part of a frame were skipped, or a frame's contents were impossible.
    LostSync,
    /// A frame header was corrupt (its CRC-8 did not match, or it held a forbidden value).
    BadHeader,
    /// A frame's CRC-16 did not match its contents.
    CrcMismatch,
    /// A frame used a reserved code: it may come from a later version of the format.
    Unparseable,
    /// A frame decoded to samples too large for its sample size.
    OutOfBounds,
    /// One or more whole frames were missing; silence was put in their place where possible.
    MissingFrame,
    /// A metadata block was malformed.
    BadMetadata,
}

/// A piece of damage the decoder found and went past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameError {
    pub kind: FrameErrorKind,
    /// Offset in the stream, in bytes, of the frame or the stray bytes concerned.
    pub byte_offset: u64,
    /// The decoder's position in samples when it found the damage: the end of the last good
    /// frame before it.
    pub sample: u64,
}

/// No more than this many errors are kept between calls of [`Decoder::take_errors`].
const MAX_KEPT_ERRORS: usize = 1024;

/// A stream may not have more metadata blocks than this. libFLAC has no limit; this one keeps
/// a stream of empty blocks from taking twenty times its own size in memory.
const MAX_METADATA_BLOCKS: usize = 65536;

/// libFLAC gives up on a seek after this many unparseable frames in a row.
const MAX_UNPARSEABLE_WHILE_SEEKING: u32 = 20;

/// A seek that has not found its frame after this many probes has failed. libFLAC has no such
/// limit and relies on its bounds closing in; a damaged stream should not be able to keep it
/// (or this) going.
const MAX_SEEK_PROBES: u32 = 4096;

/// How many bytes to have buffered before starting on a frame when nothing better is known.
const DEFAULT_FRAME_BYTES: usize = 16 * 1024;

/// The most bytes a frame with this header may take: 256 bits for every sample, room for the
/// subframe headers (32 warm-up samples and 32 coefficients at most), and the frame's own header
/// and CRC. The reference encoder's worst case, with verbatim subframes turned off, is a few
/// bits more than the sample size.
fn frame_byte_limit(header: &FrameHeader) -> usize {
    64 + header.channels as usize * (512 + header.blocksize as usize * BYTES_PER_SAMPLE_LIMIT)
}

const BYTES_PER_SAMPLE_LIMIT: usize = 32;

/// The largest value of [`frame_byte_limit`].
const MAX_FRAME_BYTES: usize = 64 + 8 * (512 + 65535 * BYTES_PER_SAMPLE_LIMIT);

fn shift_for(justify: Justify, bits_per_sample: u32) -> u32 {
    match justify {
        #[cfg(test)]
        Justify::Right => 0,
        Justify::Left => 32u32.saturating_sub(bits_per_sample),
    }
}

/// A frame that has been parsed into the sample buffers but not yet finished.
struct RawFrame {
    header: FrameHeader,
    wide_side: bool,
    /// Stream offset of the frame's first byte.
    offset: u64,
}

/// A finished frame waiting in the sample buffers to be handed out.
#[derive(Clone, Copy)]
struct Pending {
    header: FrameHeader,
    /// Leading samples to leave out (after a seek into the frame).
    skip: u32,
}

/// Silence to hand out before the pending frame, in place of frames that were lost.
#[derive(Clone, Copy)]
struct SilenceRun {
    next_sample: u64,
    blocksize: u32,
    remaining: u32,
    channels: u32,
    bits_per_sample: u32,
    sample_rate: u32,
}

/// A frame decoded ahead of its turn, together with the frame before it (see
/// [`judge_frame`]). Its samples wait in the decoder's second sample buffer. It stands for
/// what judging the bytes at `offset` under `context` gives, and is used only if that is
/// exactly what comes to be asked.
#[derive(Clone, Copy)]
struct Ahead {
    /// Stream offset of the frame's first byte.
    offset: u64,
    /// What the header parser was told about the stream.
    context: HeaderContext,
    header: FrameHeader,
    /// Length of the frame in bytes, CRC-16 included.
    length: usize,
}

/// What became of the bytes at a sync code.
enum Verdict {
    Frame { header: FrameHeader, wide_side: bool, length: usize },
    /// Not a frame: report `kind` if any, and go on searching `resume` bytes further.
    Reject { kind: Option<FrameErrorKind>, resume: usize, header_was_good: bool },
    /// More bytes must be buffered before this frame can be judged.
    NeedMore(usize),
    /// The stream ends inside the frame header.
    EndOfStream,
}

/// A FLAC decoder reading from `R`.
pub struct Decoder<R> {
    input: Input<R>,
    options: Options,

    stream_info: StreamInfo,
    /// False when the stream had no stream info block and `stream_info` was made up from the
    /// first frame.
    has_stream_info: bool,
    metadata: Vec<MetadataBlock>,
    /// Index in `metadata` of the seek table in use.
    seek_table: Option<usize>,
    /// Index in `metadata` of the first tag block.
    tags: Option<usize>,
    /// Stream offset of the first frame (0 if the metadata did not end properly).
    first_frame_offset: u64,
    /// See [`Self::first_sample`].
    first_sample: Option<u64>,
    /// Stream offset where the search for audio began.
    audio_start: u64,

    // The state libFLAC keeps between frames.
    fixed_block_size: u32,
    samples_decoded: u64,
    last_frame: Option<FrameHeader>,
    last_channels: u32,
    last_bits_per_sample: u32,
    error_has_been_sent: bool,
    is_seeking: bool,
    unparseable_frame_count: u32,
    seek_aborted: bool,
    finished: bool,
    frames_decoded: u64,

    /// The channels of the current frame one after another, a block size apart.
    samples: Vec<i32>,
    /// The same for a frame decoded ahead of its turn; swapped with `samples` when its turn
    /// comes.
    ahead_samples: Vec<i32>,
    ahead: Option<Ahead>,
    /// Read the bits of two frames by turns.
    by_turns: bool,
    /// A side channel whose samples need 33 bits.
    wide: Vec<i64>,
    /// Scratch space for the bytes that go into the MD5.
    packed: Vec<u8>,
    pending: Option<Pending>,
    /// Stream offset of the frame in `pending`.
    pending_offset: u64,
    silence: Option<SilenceRun>,
    /// Drop decoded samples before this one (set when a failed seek is undone).
    trim_to: Option<u64>,
    /// Bytes to have buffered before starting on a frame.
    want: usize,

    errors: Vec<FrameError>,
    md5: Option<Md5>,
    md5_matches: Option<bool>,
    stream_length: Option<u64>,
}

impl<R: Read> Decoder<R> {
    /// Opens a stream: skips any ID3v2 tags in front, checks the `fLaC` marker and reads all the
    /// metadata. The first call to [`Self::read_interleaved`] gives the first block of
    /// audio.
    pub fn new(reader: R) -> Result<Self> {
        Self::with_options(reader, Options::default())
    }

    /// [`Self::new`] with options.
    pub fn with_options(reader: R, options: Options) -> Result<Self> {
        let mut decoder = Decoder {
            input: Input::new(reader),
            options,
            stream_info: StreamInfo::default(),
            has_stream_info: false,
            metadata: Vec::new(),
            seek_table: None,
            tags: None,
            first_frame_offset: 0,
            first_sample: None,
            audio_start: 0,
            fixed_block_size: 0,
            samples_decoded: 0,
            last_frame: None,
            last_channels: 0,
            last_bits_per_sample: 0,
            error_has_been_sent: false,
            is_seeking: false,
            unparseable_frame_count: 0,
            seek_aborted: false,
            finished: false,
            frames_decoded: 0,
            samples: Vec::new(),
            ahead_samples: Vec::new(),
            ahead: None,
            by_turns: frame::reading_two_pays(options.portable_code_only),
            wide: Vec::new(),
            packed: Vec::new(),
            pending: None,
            pending_offset: 0,
            silence: None,
            trim_to: None,
            want: DEFAULT_FRAME_BYTES,
            errors: Vec::new(),
            md5: None,
            md5_matches: None,
            stream_length: None,
        };
        decoder.open()?;
        Ok(decoder)
    }

    /// The stream info block. If the stream has none (see [`Options::allow_missing_header`]),
    /// the sample rate, channels and sample size of the first frame, and zero for the rest.
    pub fn stream_info(&self) -> &StreamInfo {
        &self.stream_info
    }

    /// Every metadata block, in stream order.
    pub fn metadata(&self) -> &[MetadataBlock] {
        &self.metadata
    }

    /// The stream's tags: its first Vorbis comment block.
    pub fn tags(&self) -> Option<&VorbisComment> {
        match self.tags.and_then(|i| self.metadata.get(i)) {
            Some(MetadataBlock::VorbisComment(tags)) => Some(tags),
            _ => None,
        }
    }

    /// The speaker layout, if the tags give one in `WAVEFORMATEXTENSIBLE_CHANNEL_MASK`: bit n
    /// set means the speaker with number n of the WAVE format's list is present, and the
    /// channels are those speakers in ascending order.
    pub fn channel_mask(&self) -> Option<u32> {
        self.tags().and_then(metadata_read::channel_mask)
    }

    /// The number the stream's first sample has, by the header of its first frame: not 0 in a stream cut from
    /// a longer one. `None` when what follows the metadata is no frame header.
    pub fn first_sample(&self) -> Option<u64> {
        self.first_sample
    }

    /// The stream info's total, 0 when it gives none. Numbers count from the start of the stream this one was cut from, if it
    /// was: a total that isn't past the first of them can't be that stream's, and says nothing of the last one here.
    fn total_samples(&self) -> u64 {
        let total = if self.has_stream_info { self.stream_info.total_samples } else { 0 };
        if total > self.first_sample.unwrap_or(0) { total } else { 0 }
    }

    /// Sample number of the next block: where decoding stands in the stream.
    pub fn position(&self) -> u64 {
        if let Some(target) = self.trim_to {
            return target;
        }
        if let Some(run) = self.silence.filter(|run| run.remaining > 0) {
            return run.next_sample;
        }
        match self.pending {
            Some(pending) => pending.header.sample_number.wrapping_add(u64::from(pending.skip)),
            None => self.samples_decoded,
        }
    }

    /// The damage found and skipped since the last call (or since the stream was opened), in
    /// the order it was met. At most 1024 are kept between calls.
    pub fn take_errors(&mut self) -> Vec<FrameError> {
        std::mem::take(&mut self.errors)
    }

    /// Whether the MD5 of the decoded audio matched the stream's. `None` until the end of the
    /// stream has been reached, and also if [`Options::verify_md5`] is off, the stream carries
    /// no MD5 (all zeros), or a seek was made.
    pub fn md5_matches(&self) -> Option<bool> {
        self.md5_matches
    }

    /// Gives the reader back.
    pub fn into_inner(self) -> R {
        self.input.into_inner()
    }

    // ---------------------------------------------------------------------------------------
    // Opening: find_metadata_, skip_id3v2_tag_ and read_metadata_.
    // ---------------------------------------------------------------------------------------

    fn open(&mut self) -> Result<()> {
        // An ID3v2 tag: "ID3", version (2 bytes), flags, then the length as four 7-bit bytes.
        // An ID3v2.4 footer, if there is one, repeats the header after the tag.
        loop {
            self.input.fill(10)?;
            let data = self.input.data();
            if data.len() >= 10 && (data.starts_with(b"ID3") || data.starts_with(b"3DI")) {
                let is_footer = data[0] == b'3';
                let length = data[6..10].iter().fold(0u64, |n, &b| n << 7 | u64::from(b & 0x7f));
                self.input.consume(10);
                if !is_footer && !self.input.skip(length)? {
                    return Err(Error::NotFlac);
                }
            } else {
                break;
            }
        }

        self.input.fill(4)?;
        if !self.input.data().starts_with(&STREAM_MARKER) {
            if !self.options.allow_missing_header {
                return Err(Error::NotFlac);
            }
            // A bare stream of frames. Everything from here on is searched for frames.
            self.audio_start = self.input.position();
            return if self.prime_from_first_frame()? { Ok(()) } else { Err(Error::NotFlac) };
        }
        self.input.consume(4);
        self.read_metadata()?;

        self.audio_start = self.input.position();
        // The stream info may say how large frames get; believe it up to a point.
        if self.has_stream_info && self.stream_info.max_framesize > 0 {
            self.want = self.want.max((self.stream_info.max_framesize as usize + 16).min(256 * 1024));
        }
        if !self.has_stream_info && !self.prime_from_first_frame()? {
            return Err(Error::Metadata("no stream info block, and no frame to take its place"));
        }
        if self.pending.is_none() {
            self.input.fill(MAX_HEADER_LENGTH)?;
            let data = self.input.data();
            if let (Some(0), HeaderOutcome::Header(header)) = (find_sync(data), frame::parse_header(data, &self.header_context())) {
                self.first_sample = Some(header.sample_number);
            }
        }
        if self.options.verify_md5 && self.has_stream_info && self.stream_info.md5 != [0; 16] {
            self.md5 = Some(Md5::new());
        }
        Ok(())
    }

    fn read_metadata(&mut self) -> Result<()> {
        const TRUNCATED: Error = Error::Metadata("the stream ends inside the metadata");
        loop {
            let block_offset = self.input.position();
            self.input.fill(4)?;
            let data = self.input.data();
            if data.len() < 4 {
                return Err(TRUNCATED);
            }
            if self.metadata.len() >= MAX_METADATA_BLOCKS {
                return Err(Error::Metadata("too many metadata blocks"));
            }
            let is_last = data[0] & 0x80 != 0;
            let block_type = data[0] & 0x7f;
            let length = u32::from(data[1]) << 16 | u32::from(data[2]) << 8 | u32::from(data[3]);
            self.input.consume(4);

            if block_type == BLOCK_PADDING {
                if !self.input.skip(u64::from(length))? {
                    return Err(TRUNCATED);
                }
                self.metadata.push(MetadataBlock::Other);
            } else {
                let body = self.input.read_vec(length as usize)?;
                if body.len() < length as usize {
                    return Err(TRUNCATED);
                }
                let Some(block) = metadata_read::parse_block(block_type, &body) else {
                    // libFLAC: "We cannot know whether the length or the content was corrupt, so
                    // stop parsing metadata". It goes on to look for frames from where it stood
                    // in the block, so the block's contents are searched too.
                    self.report(FrameErrorKind::BadMetadata, block_offset);
                    self.input.unread(&body);
                    return Ok(());
                };
                let index = self.metadata.len();
                match &block {
                    // A later block of the same kind replaces an earlier one, as in libFLAC.
                    MetadataBlock::StreamInfo(info) => {
                        self.stream_info = info.clone();
                        self.has_stream_info = true;
                    }
                    // An empty seek table means no seek table.
                    MetadataBlock::SeekTable(points) => self.seek_table = (!points.is_empty()).then_some(index),
                    MetadataBlock::VorbisComment(_) => self.tags = self.tags.or(Some(index)),
                    _ => {}
                }
                self.metadata.push(block);
            }
            if is_last {
                self.first_frame_offset = self.input.position();
                return Ok(());
            }
        }
    }

    /// For a stream without stream info: decodes the first frame, keeps it for the first call
    /// that asks for audio, and makes up a stream info from it. False if there is no frame.
    fn prime_from_first_frame(&mut self) -> Result<bool> {
        loop {
            let Some(raw) = self.read_frame()? else { return Ok(false) };
            if self.finish_into_pending(raw) {
                break;
            }
        }
        if let Some(pending) = self.pending {
            self.stream_info = StreamInfo {
                sample_rate: pending.header.sample_rate,
                channels: pending.header.channels,
                bits_per_sample: pending.header.bits_per_sample,
                ..StreamInfo::default()
            };
            self.first_sample = Some(pending.header.sample_number);
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------------------------
    // Decoding: frame_sync_, read_frame_ and write_audio_frame_to_client_.
    // ---------------------------------------------------------------------------------------

    /// Records a piece of damage (libFLAC's `send_error_to_client_`).
    fn report(&mut self, kind: FrameErrorKind, byte_offset: u64) {
        if self.is_seeking {
            // Landing in the middle of a frame is expected while seeking. Only runs of
            // unparseable frames are counted, to give up on a stream from the future.
            if kind == FrameErrorKind::Unparseable {
                self.unparseable_frame_count += 1;
            }
            return;
        }
        self.error_has_been_sent = true;
        if self.errors.len() < MAX_KEPT_ERRORS {
            self.errors.push(FrameError { kind, byte_offset, sample: self.samples_decoded });
        }
    }

    fn header_context(&self) -> HeaderContext {
        HeaderContext {
            has_stream_info: self.has_stream_info,
            min_blocksize: self.stream_info.min_blocksize,
            max_blocksize: self.stream_info.max_blocksize,
            sample_rate: self.stream_info.sample_rate,
            bits_per_sample: self.stream_info.bits_per_sample,
            fixed_block_size: self.fixed_block_size,
        }
    }

    /// Finds the next frame that parses and whose CRC-16 matches, and leaves its channels in
    /// the sample buffers, not yet decorrelated. `None` at the end of the stream (or, while
    /// seeking, when the search is abandoned).
    fn read_frame(&mut self) -> Result<Option<RawFrame>> {
        // libFLAC reports lost sync once per search for a sync code.
        let mut first = true;
        // Bytes this frame turned out to need beyond the usual.
        let mut need = 0usize;
        loop {
            if self.is_seeking && self.unparseable_frame_count > MAX_UNPARSEABLE_WHILE_SEEKING {
                self.seek_aborted = true;
                return Ok(None);
            }
            // With frames taken two at a time, two should be buffered.
            let look_ahead = !self.is_seeking && frame::two_frames_at_once_pays(self.options.portable_code_only);
            let want = if look_ahead { self.want.saturating_mul(2) } else { self.want };
            self.input.fill(want.max(need))?;
            let start = self.input.position();
            let at_eof = self.input.at_eof();

            // Look for the sync code: 0xff, then 0xf8 or 0xf9.
            let data = self.input.data();
            let Some(at) = find_sync(data) else {
                // A last 0xff may be the first half of a sync code that is not buffered yet.
                let keep = usize::from(!at_eof && data.last() == Some(&0xff));
                let junk = data.len() - keep;
                // At the very end a lone 0xff is read as the start of a sync code that never
                // completes, which libFLAC does not report.
                let reportable = junk - usize::from(at_eof && data.last() == Some(&0xff));
                self.input.consume(junk);
                if reportable > 0 && first {
                    self.report(FrameErrorKind::LostSync, start);
                    first = false;
                }
                if at_eof {
                    return Ok(None);
                }
                continue;
            };
            if at > 0 {
                if first {
                    self.report(FrameErrorKind::LostSync, start);
                    first = false;
                }
                self.input.consume(at);
                continue;
            }

            let context = self.header_context();
            let portable = self.options.portable_code_only;
            // Was this frame decoded along with the one before it? What was found then holds
            // if the same bytes are being judged in the same light.
            let known = self.ahead.take().filter(|ahead| {
                ahead.offset == start && ahead.context == context && ahead.length <= self.input.available()
            });
            let (verdict, ahead) = match known {
                Some(ahead) => {
                    std::mem::swap(&mut self.samples, &mut self.ahead_samples);
                    (Verdict::Frame { header: ahead.header, wide_side: false, length: ahead.length }, None)
                }
                None => {
                    let Self { input, samples, ahead_samples, wide, by_turns, .. } = self;
                    let ahead_samples = look_ahead.then_some(ahead_samples);
                    judge_frame(input.data(), at_eof, &context, samples, wide, ahead_samples, *by_turns, portable)
                }
            };
            match verdict {
                Verdict::Frame { header, wide_side, length } => {
                    self.ahead = ahead.map(|ahead| Ahead { offset: start + length as u64, ..ahead });
                    self.input.consume(length);
                    // Be ready for frames a little larger than the largest so far.
                    self.want = self.want.max((length + length / 4 + 64).min(MAX_FRAME_BYTES + 64));
                    return Ok(Some(RawFrame { header, wide_side, offset: start }));
                }
                Verdict::Reject { kind, resume, header_was_good } => {
                    if let Some(kind) = kind {
                        self.report(kind, start);
                    }
                    if header_was_good {
                        // The end of libFLAC's read_frame_.
                        self.error_has_been_sent = false;
                    }
                    self.input.consume(resume);
                    first = true;
                    need = 0;
                }
                Verdict::NeedMore(bytes) => need = bytes,
                Verdict::EndOfStream => {
                    self.input.consume(usize::MAX);
                    return Ok(None);
                }
            }
        }
    }

    /// Drops a frame that parsed but turned out to be bad, and goes back to just after its sync
    /// code to search on, as libFLAC does.
    fn reject(&mut self, raw: &RawFrame) {
        self.report(FrameErrorKind::OutOfBounds, raw.offset);
        self.error_has_been_sent = false;
        self.input.rewind_to(raw.offset + 2);
    }

    /// The bookkeeping for a good frame (the end of libFLAC's read_frame_ and the start of
    /// write_audio_frame_to_client_).
    fn accept(&mut self, header: &FrameHeader) {
        if header.next_fixed_block_size != 0 {
            self.fixed_block_size = header.next_fixed_block_size;
        }
        self.last_channels = header.channels;
        self.last_bits_per_sample = header.bits_per_sample;
        self.samples_decoded = header.sample_number.wrapping_add(u64::from(header.blocksize));
        self.last_frame = Some(*header);
        self.frames_decoded += 1;
    }

    /// True if frames are missing between the last good frame and this one.
    fn is_after_gap(&self, header: &FrameHeader) -> bool {
        !self.is_seeking
            && self.last_frame.is_some_and(|last| {
                last.sample_number.wrapping_add(u64::from(last.blocksize)) < header.sample_number
            })
    }

    /// Finishes a parsed frame in the sample buffers (decorrelation, range check) and queues it,
    /// with silence before it if frames went missing. False if the frame had to be dropped.
    fn finish_into_pending(&mut self, raw: RawFrame) -> bool {
        let header = raw.header;
        let blocksize = header.blocksize as usize;
        let total = blocksize * header.channels as usize;
        let wide = if raw.wide_side { self.wide.get(..blocksize) } else { None };
        let Some(planes) = self.samples.get_mut(..total) else { return false };
        if !output::finish_planar(planes, blocksize, header.assignment, wide, header.bits_per_sample, self.options.portable_code_only) {
            self.reject(&raw);
            return false;
        }

        if self.is_after_gap(&header) {
            // "Send an error that we lost sync, but only in case no error has been sent yet.
            // This is the case if exactly one or more frames are missing".
            if !self.error_has_been_sent {
                self.report(FrameErrorKind::MissingFrame, raw.offset);
            }
            if let Some(last) = self.last_frame {
                // libFLAC fills the gap only between frames of the same format, and limits the
                // repair "to not unexpectedly create enormous files when one of the headers was
                // corrupt after all".
                if last.sample_rate == header.sample_rate
                    && last.channels == header.channels
                    && last.bits_per_sample == header.bits_per_sample
                    && last.blocksize >= 16
                {
                    let last_end = last.sample_number.wrapping_add(u64::from(last.blocksize));
                    let needed = header.sample_number.wrapping_sub(last_end) as u32;
                    let needed = needed.min(5 * last.sample_rate).min(50 * last.blocksize);
                    self.silence = Some(SilenceRun {
                        next_sample: last_end,
                        blocksize: last.blocksize,
                        remaining: needed,
                        channels: last.channels,
                        bits_per_sample: last.bits_per_sample,
                        sample_rate: last.sample_rate,
                    });
                }
            }
        }
        self.error_has_been_sent = false;
        self.accept(&header);

        // After a failed seek, the frame that was waiting is decoded again and cut as before.
        let mut skip = 0;
        if let Some(target) = self.trim_to.take() {
            let offset = target.wrapping_sub(header.sample_number);
            if offset < u64::from(header.blocksize) {
                skip = offset as u32;
            }
        }
        self.pending = Some(Pending { header, skip });
        self.pending_offset = raw.offset;
        true
    }

    /// Decodes the next block and appends it to `out` as interleaved samples:
    /// `samples * channels` values, the channels of each sample in order. Returns the block's
    /// description, or `None` at the end of the stream. A block is silence that is due, the frame
    /// that is waiting, or a newly decoded frame.
    ///
    /// An `Err` is an I/O error, or [`Error::Decode`] when the stream ended and not one frame
    /// of it could be decoded. Damage that could be skipped is not an error: see
    /// [`Self::take_errors`].
    pub fn read_interleaved(&mut self, out: &mut Vec<i32>, justify: Justify) -> Result<Option<BlockInfo>> {
        loop {
            // Silence standing in for lost frames comes before the frame that revealed the gap.
            if let Some(run) = self.silence.as_mut() {
                if run.remaining > 0 {
                    let samples = run.blocksize.min(run.remaining);
                    let info = BlockInfo {
                        first_sample: run.next_sample,
                        samples,
                        channels: run.channels,
                        bits_per_sample: run.bits_per_sample,
                        sample_rate: run.sample_rate,
                    };
                    run.next_sample += u64::from(samples);
                    run.remaining -= samples;
                    let count = samples as usize * info.channels as usize;
                    if let Some(md5) = self.md5.as_mut() {
                        self.packed.clear();
                        self.packed.resize(count * ((info.bits_per_sample as usize + 7) / 8), 0);
                        md5.update(&self.packed);
                    }
                    out.resize(out.len() + count, 0);
                    return Ok(Some(info));
                }
                self.silence = None;
            }

            if let Some(pending) = self.pending.take() {
                let header = pending.header;
                let stride = header.blocksize as usize;
                let skip = (pending.skip as usize).min(stride);
                let mut planes: [&[i32]; 8] = [&[]; 8];
                let channels = (header.channels as usize).min(8);
                for (plane, whole) in planes.iter_mut().zip(self.samples.chunks_exact(stride.max(1))).take(channels) {
                    *plane = &whole[skip..];
                }
                let planes = &planes[..channels];
                if let Some(md5) = self.md5.as_mut() {
                    output::pack_for_md5(&mut self.packed, planes, (header.bits_per_sample as usize + 7) / 8);
                    md5.update(&self.packed);
                }
                output::interleave(out, planes, shift_for(justify, header.bits_per_sample));
                return Ok(Some(BlockInfo::of(&header, skip as u32)));
            }

            if self.finished {
                return Ok(None);
            }
            let Some(raw) = self.read_frame()? else {
                self.finished = true;
                if let Some(md5) = self.md5.take() {
                    self.md5_matches = Some(md5.finalize() == self.stream_info.md5);
                }
                if self.frames_decoded == 0 && self.input.position() > self.audio_start {
                    return Err(Error::Decode("the stream holds no frame that can be decoded"));
                }
                return Ok(None);
            };

            // The common case for interleaved stereo: finish the frame straight into the
            // caller's vector, one pass over the two channels.
            let header = raw.header;
            if header.channels == 2 && !raw.wide_side && self.trim_to.is_none() && !self.is_after_gap(&header) {
                let blocksize = header.blocksize as usize;
                let shift = shift_for(justify, header.bits_per_sample);
                let start = out.len();
                let finished = match self.samples.get(..2 * blocksize) {
                    Some(planes) => {
                        let (first, second) = planes.split_at(blocksize);
                        output::finish_stereo_interleaved(
                            out,
                            first,
                            second,
                            header.assignment,
                            header.bits_per_sample,
                            shift,
                            self.options.portable_code_only,
                        )
                    }
                    None => false,
                };
                if !finished {
                    self.reject(&raw);
                    continue;
                }
                if let Some(md5) = self.md5.as_mut() {
                    let bytes = (header.bits_per_sample as usize + 7) / 8;
                    self.packed.clear();
                    pack::interleaved(&mut self.packed, &out[start..], bytes, shift);
                    md5.update(&self.packed);
                }
                self.error_has_been_sent = false;
                self.accept(&header);
                return Ok(Some(BlockInfo::of(&header, 0)));
            }
            // Everything else is finished in place and handed out by the code above.
            self.finish_into_pending(raw);
        }
    }
}

impl<R: Read + Seek> Decoder<R> {
    /// The number of the sample after the last whole frame, for a stream whose info gives no total. It is looked for from the
    /// end, so nothing can be read afterwards.
    pub fn end(mut self) -> Result<Option<u64>> {
        let length = self.input.stream_length()?;
        self.is_seeking = true;
        let mut back = 1u64 << 16;
        loop {
            let from = length.saturating_sub(back).max(self.first_frame_offset);
            self.input.seek_to(from)?;
            self.ahead = None;
            self.unparseable_frame_count = 0;
            let mut end = None;
            while let Some(raw) = self.read_frame()? {
                let header = raw.header;
                if self.finish_into_pending(raw) {
                    end = Some(header.sample_number.saturating_add(u64::from(header.blocksize)));
                }
            }
            if end.is_some() || from <= self.first_frame_offset {
                return Ok(end);
            }
            back = back.saturating_mul(4);
        }
    }

    /// Moves to a sample: the next block starts exactly at `sample`.
    ///
    /// The seek table is used when the stream has one; otherwise, and between seek points, the
    /// frame is found by probing the stream as libFLAC does. The frame that holds the sample is
    /// decoded and its earlier samples are dropped.
    ///
    /// Seeking at or past the end of the stream, or in a stream too damaged to find the frame,
    /// is an [`Error::Seek`]; the decoder is then where it was before the call.
    pub fn seek(&mut self, sample: u64) -> Result<()> {
        let total_samples = self.total_samples();
        if total_samples > 0 && sample >= total_samples {
            return Err(Error::Seek("the sample is past the end of the stream"));
        }
        let stream_length = match self.stream_length {
            Some(length) => length,
            None => {
                let length = self.input.stream_length()?;
                self.stream_length = Some(length);
                length
            }
        };

        // What is needed to get back here if the seek fails.
        let was_at = self.position();
        let had_block_waiting = self.pending.is_some() || self.trim_to.is_some();
        let resume_offset = if had_block_waiting { self.pending_offset } else { self.input.position() };
        let saved = (self.samples_decoded, self.last_frame, self.finished);
        let silence = self.silence.take();

        // "turn off md5 checking if a seek is attempted"
        self.md5 = None;
        self.ahead = None;
        self.trim_to = None;
        self.is_seeking = true;
        let mut outcome = self.seek_to_absolute_sample(stream_length, sample, true);
        if self.seek_table.is_some() && matches!(outcome, Ok(None)) {
            // The table may be wrong, or bytes missing between two of its points: look without it.
            self.samples_decoded = 0;
            outcome = self.seek_to_absolute_sample(stream_length, sample, false);
        }
        self.is_seeking = false;
        self.silence = None;
        self.trim_to = None;
        match outcome {
            Ok(Some(pending)) => {
                self.pending = Some(pending);
                self.finished = false;
                Ok(())
            }
            failure => {
                self.pending = None;
                self.silence = silence;
                self.input.seek_to(resume_offset)?;
                if had_block_waiting {
                    // The block that was waiting is decoded again when it is asked for.
                    self.pending_offset = resume_offset;
                    self.samples_decoded = 0;
                    self.last_frame = None;
                    self.finished = false;
                    self.trim_to = Some(was_at);
                } else {
                    (self.samples_decoded, self.last_frame, self.finished) = saved;
                }
                failure?;
                Err(Error::Seek("no frame holding the sample could be found"))
            }
        }
    }

    /// libFLAC's `seek_to_absolute_sample_`. `Ok(None)` is libFLAC's seek error. `table` says whether to go by the seek
    /// table, whose points are taken for firm bounds.
    fn seek_to_absolute_sample(&mut self, stream_length: u64, target: u64, table: bool) -> Result<Option<Pending>> {
        let first_frame_offset = self.first_frame_offset;
        let info = &self.stream_info;
        let total_samples = self.total_samples();
        let (min_blocksize, max_blocksize) = (info.min_blocksize, info.max_blocksize);
        let (min_framesize, max_framesize) = (info.min_framesize, info.max_framesize);
        // "take these from the current frame in case they've changed mid-stream"
        let channels = if self.last_channels != 0 { self.last_channels } else { info.channels };
        let bits = if self.last_bits_per_sample != 0 { self.last_bits_per_sample } else { info.bits_per_sample };

        // "we are just guessing here"
        let mut approx_bytes_per_frame: u32 = if max_framesize > 0 {
            (max_framesize.wrapping_add(min_framesize)) / 2 + 1
        } else if min_blocksize == max_blocksize && min_blocksize > 0 {
            min_blocksize.wrapping_mul(channels).wrapping_mul(bits) / 8 + 64
        } else {
            4096u32.wrapping_mul(channels).wrapping_mul(bits) / 8 + 64
        };

        // The bounds of the search, first from where the decoder stands...
        let mut lower_bound = first_frame_offset;
        let mut lower_bound_sample = self.first_sample.unwrap_or(0).min(target);
        let mut upper_bound = stream_length;
        let mut upper_bound_sample = if total_samples > 0 { total_samples } else { target };
        // Without a total the upper sample bound is a guess ("estimate it") until something
        // real replaces it. libFLAC treats the guess as a bound all the same, and so fails to
        // find some samples near the end of such streams, or crawls to them a frame at a
        // time. Here the guess is known for one: see the three places below that use this.
        let mut upper_sample_known = total_samples > 0;
        if !self.finished && self.samples_decoded != 0 {
            if target < self.samples_decoded {
                upper_bound = self.input.position();
                upper_bound_sample = self.samples_decoded;
                upper_sample_known = true;
            } else {
                lower_bound = self.input.position();
                lower_bound_sample = self.samples_decoded;
            }
        }

        // ...then from the seek table. Points with no samples or past the end are ignored, "to
        // protect against invalid seek tables".
        if let Some(MetadataBlock::SeekTable(points)) = self.seek_table.filter(|_| table).and_then(|i| self.metadata.get(i)) {
            let usable = |p: &&SeekPoint| {
                p.sample_number != SEEKPOINT_PLACEHOLDER
                    && p.frame_samples > 0
                    && (total_samples == 0 || p.sample_number < total_samples)
            };
            let mut new_lower = (lower_bound, lower_bound_sample);
            let mut new_upper = (upper_bound, upper_bound_sample);
            let mut point_above = false;
            if let Some(p) = points.iter().rev().filter(usable).find(|p| p.sample_number <= target) {
                new_lower = (first_frame_offset.wrapping_add(p.stream_offset), p.sample_number);
            }
            if let Some(p) = points.iter().filter(usable).find(|p| p.sample_number > target) {
                new_upper = (first_frame_offset.wrapping_add(p.stream_offset), p.sample_number);
                point_above = true;
            }
            // "final protection against unsorted seek tables; keep original values if bogus"
            if new_upper.0 >= new_lower.0 {
                (lower_bound, lower_bound_sample) = new_lower;
                (upper_bound, upper_bound_sample) = new_upper;
                upper_sample_known |= point_above;
            }
        }

        // The two can be equal when the total is unknown and the target is 0 or the last seek
        // point (the loop below moves the guess up), or when the stream is corrupt.
        if upper_bound_sample == lower_bound_sample && upper_sample_known {
            return Ok(None);
        }

        let mut first_seek = true;
        let mut seek_from_lower_bound = false;
        for _ in 0..MAX_SEEK_PROBES {
            // While the upper sample bound is a guess, keep it above everything known to be
            // in the stream, as libFLAC does once before its loop ("it does not hurt to move
            // upper_bound_sample up by 1").
            if !upper_sample_known && upper_bound_sample <= lower_bound_sample.max(target) {
                upper_bound_sample = lower_bound_sample.max(target).saturating_add(1);
            }
            if lower_bound_sample >= upper_bound_sample
                || lower_bound > upper_bound
                || upper_bound >= i64::MAX as u64
                || target > upper_bound_sample
            {
                return Ok(None);
            }
            // Guess the place by interpolation, and back off by a frame.
            let mut pos = if seek_from_lower_bound {
                lower_bound as i64
            } else {
                let fraction = target.wrapping_sub(lower_bound_sample) as f64
                    / (upper_bound_sample - lower_bound_sample) as f64;
                (lower_bound as i64)
                    .wrapping_add((fraction * (upper_bound - lower_bound) as f64) as i64)
                    .wrapping_sub(i64::from(approx_bytes_per_frame))
            };
            if pos >= upper_bound as i64 {
                pos = upper_bound as i64 - 1;
            }
            if pos < lower_bound as i64 {
                pos = lower_bound as i64;
            }
            self.input.seek_to(pos as u64)?;
            // FLAC__stream_decoder_flush.
            self.samples_decoded = 0;
            self.last_frame = None;
            self.finished = false;
            self.pending = None;
            self.silence = None;
            self.unparseable_frame_count = 0;
            self.seek_aborted = false;

            // Decode the next good frame from there.
            let header = loop {
                let Some(raw) = self.read_frame()? else { break None };
                let header = raw.header;
                if self.finish_into_pending(raw) {
                    break Some(header);
                }
            };
            self.pending = None;
            let Some(header) = header else {
                if !upper_sample_known
                    && !self.seek_aborted
                    && self.input.at_eof()
                    && !seek_from_lower_bound
                    && pos > lower_bound as i64
                {
                    // Nothing between the guess and the end of the stream: the probe landed
                    // inside the last frame. Step back further to find it.
                    approx_bytes_per_frame = approx_bytes_per_frame.saturating_mul(2).max(16);
                    continue;
                }
                if !self.seek_aborted && self.input.at_eof() && !seek_from_lower_bound {
                    // "decoder has hit end of stream while processing corrupt frame. To remedy
                    // this, try decoding a frame at the lower bound so the seek after that
                    // hopefully ends up somewhere else"
                    seek_from_lower_bound = true;
                    continue;
                }
                return Ok(None);
            };
            seek_from_lower_bound = false;

            let this_frame_sample = header.sample_number;
            let next_frame_sample = this_frame_sample.wrapping_add(u64::from(header.blocksize));
            if this_frame_sample <= target && target < next_frame_sample {
                return Ok(Some(Pending { header, skip: (target - this_frame_sample) as u32 }));
            }

            if next_frame_sample >= upper_bound_sample && !first_seek && upper_sample_known {
                if pos == lower_bound as i64 {
                    // "can't move back any more than the first frame, something is fatally wrong"
                    return Ok(None);
                }
                // "our last move backwards wasn't big enough, try again"
                approx_bytes_per_frame =
                    if approx_bytes_per_frame != 0 { approx_bytes_per_frame.wrapping_mul(2) } else { 16 };
                continue;
            }
            // "allow one seek over upper bound, so we can get a correct upper_bound_sample for
            // streams with unknown total_samples"
            first_seek = false;

            // "make sure we are not seeking in corrupted stream"
            if this_frame_sample < lower_bound_sample {
                return Ok(None);
            }

            // Narrow the search.
            let decode_position = self.input.position();
            if target < this_frame_sample {
                upper_bound_sample = next_frame_sample;
                upper_bound = decode_position;
                upper_sample_known = true;
            } else {
                lower_bound_sample = next_frame_sample;
                lower_bound = decode_position;
            }
            approx_bytes_per_frame =
                (2u64.wrapping_mul(decode_position.wrapping_sub(pos as u64)) / 3).wrapping_add(16) as u32;
        }
        Ok(None)
    }
}

/// Frames of fewer samples than this aren't read by turns: what goes on around their codes takes longer than those.
#[cfg(target_arch = "x86_64")]
const FEW_SAMPLES: usize = 512;

/// Position of the first sync code in `data`: 0xff followed by 0xf8 or 0xf9.
#[inline]
fn find_sync(data: &[u8]) -> Option<usize> {
    let mut from = 0;
    loop {
        let at = from + data.get(from..)?.iter().position(|&b| b == 0xff)?;
        match data.get(at + 1) {
            Some(&next) if next >> 1 == 0x7c => return Some(at),
            Some(_) => from = at + 1,
            None => return None,
        }
    }
}

/// Parses the frame at the start of `data` (which begins with a sync code) into the sample
/// buffers and checks its CRC-16.
///
/// With `ahead_samples`, the frame that follows in `data` is decoded as well, if it is all
/// there and sound, into that buffer: the predictions of the two frames are then undone
/// together, which is quicker than one after the other (see [`frame::undo_predictions`]). It
/// comes back as an [`Ahead`] with an offset counted from the start of `data`. Nothing is
/// decided about that frame here; whatever is wrong with it is found when its turn comes.
///
/// With `by_turns`, the bits of the two are read by turns as well ([`frame::read_two`]), if the next frame's header can be
/// found.
fn judge_frame(
    data: &[u8],
    at_eof: bool,
    context: &HeaderContext,
    samples: &mut Vec<i32>,
    wide: &mut Vec<i64>,
    #[allow(unused_mut)] mut ahead_samples: Option<&mut Vec<i32>>,
    by_turns: bool,
    portable: bool,
) -> (Verdict, Option<Ahead>) {
    let header = match frame::parse_header(data, context) {
        HeaderOutcome::Header(header) => header,
        // The stream ending inside a header ends decoding in libFLAC.
        HeaderOutcome::Truncated if at_eof => return (Verdict::EndOfStream, None),
        HeaderOutcome::Truncated => return (Verdict::NeedMore(MAX_HEADER_LENGTH), None),
        HeaderOutcome::Bad { kind, resume } => {
            return (Verdict::Reject { kind: Some(kind), resume, header_was_good: false }, None)
        }
    };
    // libFLAC resumes its search after a bad frame at the third byte after the sync code; the
    // byte it passes over cannot start a sync code, since the header was accepted.
    let reject = |kind: Option<FrameErrorKind>| (Verdict::Reject { kind, resume: 2, header_was_good: true }, None);

    let blocksize = header.blocksize as usize;
    let total = blocksize * header.channels as usize;
    if samples.len() < total {
        samples.resize(total, 0);
    }
    if header.bits_per_sample == 32 && header.assignment != Assignment::Independent && wide.len() < blocksize {
        wide.resize(blocksize, 0);
    }

    let limit = frame_byte_limit(&header);
    let usable = data.len().min(limit);
    // Too few bytes: wait for more, unless there are none to come or the frame has had its due.
    let too_short = |have: usize| {
        if have >= limit {
            // libFLAC would read on. Nothing valid is this long.
            reject(Some(FrameErrorKind::LostSync))
        } else if at_eof {
            // The stream ends inside the frame. libFLAC then searches what is left of it.
            reject(None)
        } else {
            (Verdict::NeedMore((have * 2).max(4096).min(limit)), None)
        }
    };

    let subframe_data = &data[header.length..usable];
    // The next frame will be parsed knowing what accepting this one teaches the decoder: the stream's fixed block size.
    let mut next_context = *context;
    if header.next_fixed_block_size != 0 {
        next_context.fixed_block_size = header.next_fixed_block_size;
    }
    // The next frame's place and header, and what was read of it, if it was read along with this one.
    #[allow(unused_mut)]
    let mut along: Option<(usize, FrameHeader, frame::FrameBits)> = None;
    // (The label has no use where there is only one way.)
    #[allow(unused_labels)]
    let read = 'read: {
        #[cfg(target_arch = "x86_64")]
        if let (true, Some(ahead_samples)) = (by_turns && blocksize >= FEW_SAMPLES, ahead_samples.as_deref_mut()) {
            // SAFETY: `by_turns` is only set where the processor has what `read_two` is compiled for, AVX2 among it.
            if let Some((at, next)) = unsafe { find_next(&data[..usable], &header, &next_context) } {
                let next_total = next.blocksize as usize * next.channels as usize;
                if ahead_samples.len() < next_total {
                    ahead_samples.resize(next_total, 0);
                }
                let first = frame::Frame { data: subframe_data, header: &header, samples: &mut samples[..total], wide: &mut *wide };
                let next_data = &data[at + next.length..];
                let next_data = &next_data[..next_data.len().min(frame_byte_limit(&next))];
                let second = frame::Frame { data: next_data, header: &next, samples: &mut ahead_samples[..next_total], wide: &mut [] };
                // SAFETY: as above.
                let (read, next_bits) = unsafe { frame::read_two(first, second) };
                along = next_bits.map(|bits| (at, next, bits));
                break 'read read;
            }
        }
        let _ = by_turns;
        frame::read_subframes(subframe_data, &header, &mut samples[..total], wide, portable)
    };
    let bits = match read {
        Ok(bits) => bits,
        Err(Fault::Truncated) => return too_short(usable),
        Err(Fault::Bad(kind)) => return reject(Some(kind)),
    };
    let length = header.length + bits.length + 2;
    match crc_matches(data, length, portable) {
        Some(true) => {}
        Some(false) => return reject(Some(FrameErrorKind::CrcMismatch)),
        None => return if at_eof { reject(None) } else { (Verdict::NeedMore(length), None) },
    }

    // The frame is good. Is the next one there to share the second pass?
    let mut ahead = None;
    if let Some(ahead_samples) = ahead_samples {
        let next = match along {
            Some((at, next, next_bits)) if at == length => check_ahead(&data[length..], &next_context, next, next_bits, portable),
            _ => read_ahead(&data[length..], &next_context, ahead_samples, portable),
        };
        if let Some((next, next_bits)) = next {
            let next_total = next.header.blocksize as usize * next.header.channels as usize;
            if let Some(next_samples) = ahead_samples.get_mut(..next_total) {
                ahead = Some((Ahead { offset: length as u64, ..next }, next_bits, next_samples));
            }
        }
    }
    let frame = ReadFrame { bits: &bits, samples: &mut samples[..total] };
    match ahead {
        Some((next, next_bits, next_samples)) => {
            let next_frame = ReadFrame { bits: &next_bits, samples: next_samples };
            let undone = frame::undo_predictions(frame, Some(next_frame), wide, portable);
            (Verdict::Frame { header, wide_side: undone.wide_side, length }, (!undone.ahead_lost).then_some(next))
        }
        None => {
            let undone = frame::undo_predictions(frame, None, wide, portable);
            (Verdict::Frame { header, wide_side: undone.wide_side, length }, None)
        }
    }
}

/// The first pass over the frame at the start of `data`, if there is a whole sound frame
/// there that can be read without the buffer for 33-bit samples: its header, its bits read into
/// `samples`, its CRC-16 checked. `None` otherwise, whatever the reason.
fn read_ahead(
    data: &[u8],
    context: &HeaderContext,
    samples: &mut Vec<i32>,
    portable: bool,
) -> Option<(Ahead, frame::FrameBits)> {
    if find_sync(data.get(..2)?) != Some(0) {
        return None;
    }
    let HeaderOutcome::Header(header) = frame::parse_header(data, context) else { return None };
    let total = header.blocksize as usize * header.channels as usize;
    if samples.len() < total {
        samples.resize(total, 0);
    }
    let usable = data.len().min(frame_byte_limit(&header));
    let subframe_data = data.get(header.length..usable)?;
    let bits = frame::read_subframes(subframe_data, &header, &mut samples[..total], &mut [], portable).ok()?;
    check_ahead(data, context, header, bits, portable)
}

/// The end of [`read_ahead`]: the frame at the start of `data`, whose bits are read, if its CRC-16 matches.
fn check_ahead(
    data: &[u8],
    context: &HeaderContext,
    header: FrameHeader,
    bits: frame::FrameBits,
    portable: bool,
) -> Option<(Ahead, frame::FrameBits)> {
    let length = header.length + bits.length + 2;
    crc_matches(data, length, portable)?.then_some((Ahead { offset: 0, context: *context, header, length }, bits))
}

/// Whether the CRC-16 at the end of a frame of `length` bytes is that of the others. `None` if they aren't all there.
fn crc_matches(data: &[u8], length: usize, portable: bool) -> Option<bool> {
    let (frame, crc) = data.get(..length)?.split_last_chunk::<2>()?;
    let sum = if portable { crc16_portable(frame) } else { crc16(frame) };
    Some(sum == u16::from_be_bytes(*crc))
}

/// The first of the places from `from` on, thirty-two at a time, where a sync code begins, or where the few places left begin.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn skip_to_sync(data: &[u8], mut from: usize) -> usize {
    use std::arch::x86_64::*;
    while let Some(bytes) = data.get(from..from + 33) {
        // SAFETY: both loads are within the thirty-three bytes.
        let (first, second) = unsafe { (_mm256_loadu_si256(bytes.as_ptr().cast()), _mm256_loadu_si256(bytes.as_ptr().add(1).cast())) };
        let first = _mm256_cmpeq_epi8(first, _mm256_set1_epi8(-1));
        let second = _mm256_cmpeq_epi8(_mm256_and_si256(second, _mm256_set1_epi8(-2)), _mm256_set1_epi8(-8));
        let found = _mm256_movemask_epi8(_mm256_and_si256(first, second)) as u32;
        if found != 0 {
            return from + found.trailing_zeros() as usize;
        }
        from += 32;
    }
    from
}

/// Where in `data` the frame after the one at its start seems to begin, and its header: the first that goes on from `header` and is
/// of the same kind. Whether it is one shows once the frame before it is read and ends there.
///
/// It looks no further than a frame reaches whose samples aren't compressed, and at no more than [`MOST_PLACES`]: data that is
/// full of headers would otherwise be gone through again for each of them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn find_next(data: &[u8], header: &FrameHeader, context: &HeaderContext) -> Option<(usize, FrameHeader)> {
    let channels = header.channels as usize;
    let longest = header.length + channels * (16 + header.blocksize as usize * (header.bits_per_sample as usize + 1) / 8);
    let data = &data[..data.len().min(longest + MAX_HEADER_LENGTH)];
    // Every channel takes a byte at least.
    let mut at = header.length + channels;
    for _ in 0..MOST_PLACES {
        at = skip_to_sync(data, at);
        at += find_sync(data.get(at..)?)?;
        if let HeaderOutcome::Header(next) = frame::parse_header(&data[at..], context) {
            if next.sample_number == header.sample_number.wrapping_add(u64::from(header.blocksize))
                && next.channels == header.channels
                && next.bits_per_sample == header.bits_per_sample
                && next.sample_rate == header.sample_rate
            {
                return Some((at, next));
            }
        }
        at += 1;
    }
    None
}

/// How many places with a sync code [`find_next`] looks at. In sound there is one by chance every 32 KiB or so.
#[cfg(target_arch = "x86_64")]
const MOST_PLACES: usize = 64;

#[cfg(test)]
mod tests {
    use super::super::encoder::{Config, Encoder};
    use super::super::format::BLOCK_SEEKTABLE;
    use super::super::made::Lcg;
    use super::*;
    use std::io::Cursor;

    /// Something like music in 16-bit stereo, encoded, with a seek point every 10,000 samples, and where its audio begins.
    fn made(frames: usize) -> (Vec<u8>, Vec<i32>, usize) {
        let mut x = 1u32;
        let samples: Vec<i32> = (0..frames * 2)
            .map(|i| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((i / 2) as f64 * 0.03).sin() * 9000.0) as i32 + (x >> (20 + i / 40_000 % 4)) as i32
            })
            .collect();
        let points = frames.div_ceil(10_000);
        let config = Config { padding: Some(points as u32 * 18), ..Config::new(44_100, 2, 16) };
        let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), config).unwrap();
        e.write_interleaved(&samples).unwrap();
        let mut file = e.finish().unwrap().into_inner();
        let audio = Decoder::new(Cursor::new(&file)).unwrap().first_frame_offset as usize;
        // The padding, which is the last block, becomes the seek table.
        let table = audio - points * 18;
        file[table - 4] = 0x80 | BLOCK_SEEKTABLE;
        let (mut at, mut frame) = (audio, 0);
        for (i, point) in file.clone()[table..audio].chunks_exact(18).enumerate() {
            assert_eq!(point, [0; 18]);
            let wanted = i * 10_000 / 4096;
            while frame < wanted {
                frame += 1;
                let number: Vec<u8> = if frame < 128 { vec![frame as u8] } else { char::from_u32(frame as u32).unwrap().to_string().into_bytes() };
                at += 1 + file[at + 1..].windows(4 + number.len()).position(|w| w[..4] == file[audio..audio + 4] && w[4..] == number[..]).unwrap();
            }
            let place = table + i * 18;
            file[place..place + 8].copy_from_slice(&(frame as u64 * 4096).to_be_bytes());
            file[place + 8..place + 16].copy_from_slice(&((at - audio) as u64).to_be_bytes());
            file[place + 16..place + 18].copy_from_slice(&4096u16.to_be_bytes());
        }
        (file, samples, audio)
    }

    /// The next frame is found behind headers of others, but not behind any number of them, nor where no frame reaches.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_next_frame_is_looked_for_nearby() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let (file, _, audio) = made(40_000);
        let start = &file[audio..audio + 4];
        let frame = |number: u8| &file[audio + file[audio..].windows(5).position(|w| w[..4] == *start && w[4] == number).unwrap()..][..6];
        let context = HeaderContext { bits_per_sample: 16, sample_rate: 44_100, ..HeaderContext::default() };
        let HeaderOutcome::Header(header) = frame::parse_header(&[frame(0), &[0; 16]].concat(), &context) else { panic!("no header") };
        assert_eq!(header.length, 6);
        for (others, zeros, found) in [(0, 2, true), (63, 2, true), (64, 2, false), (3, 16_000, true), (3, 40_000, false)] {
            let data = [frame(0), &vec![0; zeros], &frame(5).repeat(others), frame(1), &[0; 40]].concat();
            // SAFETY: there is AVX2.
            let next = unsafe { find_next(&data, &header, &context) };
            assert_eq!(next.map(|(at, _)| at), found.then_some(6 + zeros + 6 * others), "{others} others, {zeros} zeros");
        }
    }

    /// Seeks to sample `at`, and gives the samples from there to the end.
    fn from(d: &mut Decoder<Cursor<&Vec<u8>>>, at: u64) -> Result<Vec<i32>> {
        d.seek(at)?;
        let mut out = Vec::new();
        while d.read_interleaved(&mut out, Justify::Right)?.is_some() {}
        Ok(out)
    }

    /// Whole files and damaged ones, all kinds of frames in them: the same samples and faults with the portable code, with frames read
    /// one after the other, and with two by turns.
    #[test]
    fn frames_by_turns_as_one_by_one() {
        let mut rng = Lcg(7);
        let mut next = move || rng.next();
        let kinds = [(2, 16, 4096, 5), (2, 16, 4608, 8), (2, 24, 4096, 8), (6, 24, 4096, 5), (1, 8, 1152, 3), (2, 32, 4096, 5), (3, 20, 576, 8), (2, 24, 192, 6)];
        for (channels, bits, block, level) in kinds {
            let frames = 11 * block + 77;
            let mut held = vec![0f64; channels];
            let samples: Vec<i32> = (0..frames * channels)
                .map(|i| {
                    let (at, channel) = (i / channels, i % channels);
                    // Loud and soft stretches, one of silence, and steps that give long codes.
                    let loud = [0.3, 0.02, 0.0, 0.9, 0.0005][at * 5 / frames];
                    held[channel] = 0.95 * held[channel] + 0.05 * (f64::from(next()) / f64::from(1u32 << 30) - 1.0);
                    let step = if next() % 3000 == 0 { 0.9 } else { 0.0 };
                    let v = (loud * ((at as f64 * 0.02 + channel as f64).sin() * 0.7 + held[channel]) + loud * step).clamp(-0.99, 0.99);
                    (v * f64::from(1u32 << (bits - 1))) as i32
                })
                .collect();
            let config = Config { level, block_size: Some(block as u32), streamable_subset: false, ..Config::new(48_000, channels as u32, bits) };
            let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), config).unwrap();
            e.write_interleaved(&samples).unwrap();
            let file = e.finish().unwrap().into_inner();
            let audio = Decoder::new(Cursor::new(&file)).unwrap().first_frame_offset as usize;
            for damage in 0..16 {
                let mut file = file.clone();
                for _ in 0..damage % 4 {
                    let at = audio + next() as usize % (file.len() - audio - 200);
                    match damage / 4 {
                        0 => file[at] ^= 1 << (next() % 8),
                        1 => drop(file.drain(at..at + 1 + next() as usize % 150)),
                        2 => file[at..at + 100].fill(0),
                        _ => file.truncate(at),
                    }
                }
                let decode = |portable_code_only: bool, by_turns: bool| {
                    let mut d = Decoder::with_options(Cursor::new(&file), Options { portable_code_only, ..Options::default() }).unwrap();
                    // Where the processor can, whether or not it is quicker there.
                    d.by_turns = by_turns && frame::two_frames_at_once_pays(portable_code_only) && cfg!(target_arch = "x86_64");
                    let mut out = Vec::new();
                    let mut starts = Vec::new();
                    while let Some(block) = d.read_interleaved(&mut out, Justify::Right).unwrap_or(None) {
                        starts.push((block.first_sample, block.samples));
                    }
                    let errors: Vec<_> = d.take_errors().into_iter().map(|e| (e.kind, e.byte_offset, e.sample)).collect();
                    (out, starts, errors)
                };
                let want = decode(true, false);
                if damage % 4 == 0 {
                    assert!(want.0 == samples && want.2.is_empty());
                }
                for by_turns in [false, true] {
                    let got = decode(false, by_turns);
                    let what = format!("{channels} channels of {bits} bits, blocks of {block}, damage {damage}, by turns {by_turns}");
                    assert_eq!((&got.1, &got.2), (&want.1, &want.2), "{what}");
                    assert!(got.0 == want.0, "{what}");
                }
            }
        }
    }

    /// Frames with bits changed at random and their checksums made right again, so that nothing but their contents is wrong: whatever has
    /// become of predictors, shifts, wasted bits and codes, the same samples and faults from the portable code, from the processor's own,
    /// and with frames read by turns.
    #[test]
    fn frames_of_any_contents_as_the_portable_code() {
        let rounds = std::env::var("BARFOO_FLAC_ROUNDS").ok().and_then(|n| n.parse().ok()).unwrap_or(12);
        let mut x = 11u64;
        let mut next = move || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize
        };
        let (mut sound, mut faults) = (0, 0);
        for (channels, bits, block) in [(1, 16, 192), (2, 16, 576), (2, 16, 129), (3, 16, 256), (2, 24, 192), (2, 24, 1024), (5, 24, 160), (8, 24, 131), (1, 32, 192), (2, 32, 300), (4, 32, 192), (2, 8, 192)] {
            for round in 0..rounds {
                let loud = [0.9, 0.3, 0.01, 0.0001][round % 4] * f64::from(1u32 << (bits - 1));
                let samples: Vec<i32> = (0..6 * block * channels)
                    .map(|i| {
                        let tone = ((i / channels) as f64 * 0.03 * (1 + i % channels) as f64).sin();
                        // Lower bits of nothing now and then.
                        (loud * (tone * 0.9 + (next() % 1024) as f64 / 10240.0)) as i32 >> (round % 3) << (round % 3)
                    })
                    .collect();
                let config = Config { level: [8, 5, 0][round % 3], block_size: Some(block as u32), streamable_subset: false, ..Config::new(48_000, channels as u32, bits) };
                let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), config).unwrap();
                e.write_interleaved(&samples).unwrap();
                let file = e.finish().unwrap().into_inner();
                let mut at = Decoder::new(Cursor::new(&file)).unwrap().first_frame_offset as usize;
                let mut changed = file[..at].to_vec();
                let context = HeaderContext { bits_per_sample: bits, sample_rate: 48_000, ..HeaderContext::default() };
                let (mut out, mut wide) = (vec![0; block * channels], vec![0; block]);
                while at < file.len() {
                    let HeaderOutcome::Header(header) = frame::parse_header(&file[at..], &context) else { panic!("no header") };
                    let body = at + header.length;
                    let total = header.blocksize as usize * channels;
                    let length = frame::read_subframes(&file[body..], &header, &mut out[..total], &mut wide, true).ok().unwrap().length;
                    let mut frame = file[body..body + length].to_vec();
                    for _ in 0..next() % 5 {
                        // Half of them in the first channel's predictor.
                        let place = next() % if next() % 2 == 0 { length.min(40) } else { length };
                        frame[place] = if next() % 4 == 0 { next() as u8 } else { frame[place] ^ 1 << (next() % 8) };
                    }
                    frame.extend((0..300).map(|_| next() as u8));
                    let read = frame::read_subframes(&frame, &header, &mut out[..total], &mut wide, true);
                    frame.truncate(read.map_or(length, |bits| bits.length));
                    let begin = changed.len();
                    changed.extend_from_slice(&file[at..body]);
                    changed.extend(frame);
                    let sum = crc16_portable(&changed[begin..]);
                    changed.extend(sum.to_be_bytes());
                    at = body + length + 2;
                }
                let decode = |portable_code_only: bool, by_turns: bool, justify: Justify| {
                    let mut d = Decoder::with_options(Cursor::new(&changed), Options { portable_code_only, ..Options::default() }).unwrap();
                    d.by_turns = by_turns && frame::two_frames_at_once_pays(portable_code_only) && cfg!(target_arch = "x86_64");
                    let mut out = Vec::new();
                    let mut starts = Vec::new();
                    while let Some(block) = d.read_interleaved(&mut out, justify).unwrap_or(None) {
                        starts.push((block.first_sample, block.samples));
                    }
                    let errors: Vec<_> = d.take_errors().into_iter().map(|e| (e.kind, e.byte_offset, e.sample)).collect();
                    (out, starts, errors)
                };
                for justify in [Justify::Left, Justify::Right] {
                    let want = decode(true, false, justify);
                    sound += want.1.len();
                    faults += want.2.len();
                    for by_turns in [false, true] {
                        let got = decode(false, by_turns, justify);
                        let what = format!("{channels} channels of {bits} bits, blocks of {block}, round {round}, by turns {by_turns}");
                        assert_eq!((&got.1, &got.2), (&want.1, &want.2), "{what}");
                        let differs = got.0.iter().zip(&want.0).position(|(a, b)| a != b);
                        assert_eq!((got.0.len(), differs.map(|i| (i, got.0[i], want.0[i]))), (want.0.len(), None), "{what}");
                    }
                }
            }
        }
        assert!(sound > 100 * rounds && faults > rounds, "{sound} sound, {faults} faults");
    }

    #[test]
    fn a_wrong_seek_table_does_no_harm() {
        let (file, samples, audio) = made(200_000);
        let table = file.windows(4).position(|w| w == [0x83, 0, 1, 104]).expect("20 points are 360 bytes") + 4;
        let with_offsets = |change: fn(u64) -> u64| {
            let mut file = file.clone();
            for point in file[table..table + 360].chunks_exact_mut(18) {
                let offset = u64::from_be_bytes(point[8..16].try_into().unwrap());
                point[8..16].copy_from_slice(&change(offset).to_be_bytes());
            }
            file
        };
        // Right; too small; too large, some past the end; nonsense.
        for (what, file) in [("right", file.clone()), ("third", with_offsets(|o| o / 3)), ("twice", with_offsets(|o| o * 2)), ("wild", with_offsets(|o| o ^ u64::MAX / 3))] {
            let mut d = Decoder::new(Cursor::new(&file)).unwrap();
            assert!(matches!(&d.metadata()[d.seek_table.unwrap()], MetadataBlock::SeekTable(points) if points.len() == 20));
            for at in [150_000, 3, 9_999, 10_000, 60_001, 199_999, 100_000] {
                let got = from(&mut d, at).unwrap_or_else(|e| panic!("{what}, to {at}: {e}"));
                assert!(got == samples[at as usize * 2..], "{what}, to {at}");
            }
        }
        // Bytes lost in the middle, which the table knows nothing of.
        let (gap, lost) = (audio + (file.len() - audio) / 2, (file.len() - audio) / 6);
        let holed = [&file[..gap], &file[gap + lost..]].concat();
        let mut d = Decoder::new(Cursor::new(&holed)).unwrap();
        for at in [150_000u64, 60_001, 180_123, 199_999, 140_000] {
            d.seek(at).unwrap_or_else(|e| panic!("past the gap, to {at}: {e}"));
            let mut out = Vec::new();
            assert_eq!(d.read_interleaved(&mut out, Justify::Right).unwrap().unwrap().first_sample, at);
            assert!(out == samples[at as usize * 2..][..out.len()], "past the gap, to {at}");
        }
    }

    /// The end of a stream keeps its numbers. Behind it the stream info may have the whole one's length, its own, or none.
    #[test]
    fn a_stream_cut_from_a_longer_one_seeks_by_its_numbers() {
        let (file, samples, audio) = made(200_000);
        let start = &file[audio..audio + 4];
        let cut = audio + file[audio..].windows(5).position(|w| w[..4] == *start && w[4] == 30).unwrap();
        let first = 30 * 4096;
        for total in [200_000u64, 200_000 - first, 0] {
            let mut head = file[..42].to_vec();
            head[4] = 0x80;
            head[22..26].copy_from_slice(&(total as u32).to_be_bytes());
            let piece = [&head[..], &file[cut..]].concat();
            let mut d = Decoder::new(Cursor::new(&piece)).unwrap();
            assert_eq!(d.first_sample(), Some(first));
            for at in [first + 5000, first, 199_999, 150_000] {
                let got = from(&mut d, at).unwrap_or_else(|e| panic!("total {total}, to {at}: {e}"));
                assert!(got == samples[at as usize * 2..], "total {total}, to {at}");
            }
            assert!(d.seek(200_000).is_err() && d.seek(first - 1).is_err());
        }
        // A whole stream, and one whose first header is damaged.
        assert_eq!(Decoder::new(Cursor::new(&file)).unwrap().first_sample(), Some(0));
        let mut damaged = file.clone();
        damaged[audio + 4] ^= 1;
        assert_eq!(Decoder::new(Cursor::new(&damaged)).unwrap().first_sample(), None);
    }
}
