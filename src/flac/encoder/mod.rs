// Ported from libFLAC (src/libFLAC/stream_encoder.c).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! The FLAC encoder.
//!
//! ```ignore
//! // (not compiled as a test)
//! use crate::flac::encoder::{Config, Encoder};
//!
//! let file = std::fs::File::create("out.flac")?;
//! let mut config = Config::new(44100, 2, 16);
//! config.tags.push("TITLE=Example".into());
//! let mut encoder = Encoder::new_seekable(file, config)?;
//! let samples: Vec<i32> = vec![0; 2 * 44100]; // interleaved: left, right, left, right...
//! encoder.write_interleaved_left_justified(&samples)?;
//! encoder.finish()?;
//! ```
//!
//! This is a port of libFLAC's single-threaded encoder and makes the same decisions: for the
//! same samples and settings it writes the same bytes as the reference encoder built with
//! strict floating point, apart from the vendor string ([`VENDOR_STRING`]). Compression
//! levels 0 to 8 are libFLAC's.
//!
//! Not ported: multithreaded encoding, Ogg FLAC, the built-in verify decoder, and escaped
//! Rice partitions (which libFLAC itself never writes outside its fuzzing builds).
//!
//! The routines the time goes into (autocorrelation, the predictors' residuals and estimates,
//! Rice coding) are reached through a table, `frame::Kernels`, filled when the encoder is
//! created: with portable code, or on an x86-64 processor that has AVX2 with the versions in
//! `x86.rs`, found at run time, or on a 64-bit ARM processor with those in `arm.rs`. All write
//! the same bytes; [`Config::portable_code_only`] keeps to the portable ones.

mod frame;
mod framing;
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "aarch64")]
mod sve;
#[cfg(target_arch = "x86_64")]
mod sums;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::io::{self, Seek, SeekFrom, Write};

use super::bitwriter::BitWriter;
use super::error::{Error, Result};
use super::format::{
    Picture, StreamInfo, BLOCK_PADDING, BLOCK_PICTURE, BLOCK_STREAMINFO, BLOCK_VORBIS_COMMENT, MAX_BITS_PER_SAMPLE,
    MAX_BLOCK_SIZE, MAX_CHANNELS, MAX_QLP_COEFF_PRECISION, MAX_SAMPLE_RATE, MIN_BITS_PER_SAMPLE, MIN_BLOCK_SIZE,
    MIN_QLP_COEFF_PRECISION, STREAM_MARKER,
};
use super::md5::Md5;
use super::metadata_write;
use frame::{Buffers, Kernels, Settings, Shared, OVERREAD, SIGNAL_PREFIX};

/// The vendor string in the Vorbis comment block.
pub const VENDOR_STRING: &str = "barfoo (Rust port of reference libFLAC 1.5.0)";

/// What one compression level sets (`compression_levels_` in stream_encoder.c). What the levels
/// have in common is not here: the precision of the predictors' coefficients is chosen by the
/// encoder, only the order guessed to be the best is tried, and the smallest partition order is 0.
struct CompressionLevel {
    do_mid_side_stereo: bool,
    /// Choose between left-right and mid-side by a quick estimate instead of encoding both ways.
    loose_mid_side_stereo: bool,
    /// 0: only fixed predictors.
    max_lpc_order: u32,
    max_residual_partition_order: u32,
    /// 1: `tukey(0.5)`; more: `subdivide_tukey` with so many parts.
    window_parts: u32,
}

const fn level(
    do_mid_side_stereo: bool,
    loose_mid_side_stereo: bool,
    max_lpc_order: u32,
    max_residual_partition_order: u32,
    window_parts: u32,
) -> CompressionLevel {
    CompressionLevel { do_mid_side_stereo, loose_mid_side_stereo, max_lpc_order, max_residual_partition_order, window_parts }
}

const COMPRESSION_LEVELS: [CompressionLevel; 9] = [
    level(false, false, 0, 3, 1),
    level(true, true, 0, 3, 1),
    level(true, false, 0, 3, 1),
    level(false, false, 6, 4, 1),
    level(true, true, 8, 4, 1),
    level(true, false, 8, 5, 1),
    level(true, false, 8, 6, 2),
    level(true, false, 12, 6, 2),
    level(true, false, 12, 6, 3),
];

/// How to encode a stream.
///
/// `sample_rate`, `channels` and `bits_per_sample` describe the audio. `level` chooses the
/// trade between speed and size.
#[derive(Clone, Debug)]
pub struct Config {
    /// Sample rate in Hz, at most 1 048 575.
    pub sample_rate: u32,
    /// Number of channels, 1 to 8.
    pub channels: u32,
    /// Bits per sample, 4 to 32.
    pub bits_per_sample: u32,
    /// Compression level, 0 (fastest) to 8 (smallest), default 5: the same settings as
    /// libFLAC's levels. Values above 8 mean 8.
    pub level: u32,
    /// Vorbis comments, each `NAME=value`. The name is printable ASCII without `=`.
    pub tags: Vec<String>,
    /// The speaker positions of the channels as a `WAVEFORMATEXTENSIBLE` channel mask. Written
    /// as the tag `WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x....` after `tags`, as the `flac`
    /// program does.
    pub channel_mask: Option<u32>,
    /// Pictures to embed.
    pub pictures: Vec<Picture>,
    /// Bytes of padding to leave after the other metadata, for tags to be edited in place
    /// later. `None` or 0 writes no padding block.
    pub padding: Option<u32>,
    /// Block size in samples, 16 to 65535. Default: 1152 when the maximum LPC order is 0,
    /// otherwise 4096.
    pub block_size: Option<u32>,
    /// Refuse settings outside the FLAC "subset" that every decoder is expected to play
    /// (default true, as in libFLAC). Outside it are, for example, sample sizes other than 8,
    /// 12, 16, 20, 24 and 32 bits, and block sizes above 4608 at 48 kHz or less. Set to false
    /// to allow them (`flac --lax`).
    pub streamable_subset: bool,
    /// Use only the code written for the processor family's baseline instruction set, not the
    /// versions for newer processors that are otherwise chosen at run time (default false).
    /// The stream is the same bytes either way; this is for testing that, and for timing.
    pub portable_code_only: bool,
}

impl Config {
    /// Level 5 with no tags, pictures or padding.
    pub fn new(sample_rate: u32, channels: u32, bits_per_sample: u32) -> Config {
        Config {
            sample_rate,
            channels,
            bits_per_sample,
            level: 5,
            tags: Vec::new(),
            channel_mask: None,
            pictures: Vec::new(),
            padding: None,
            block_size: None,
            streamable_subset: true,
            portable_code_only: false,
        }
    }
}

impl Default for Config {
    /// 44.1 kHz, stereo, 16 bits, as libFLAC's defaults.
    fn default() -> Config {
        Config::new(44100, 2, 16)
    }
}

/// `(writer, stream_start, streaminfo, length)`: see [`update_metadata`].
type UpdateFn<W> = fn(&mut W, u64, &StreamInfo, u64) -> io::Result<()>;

/// Encodes one FLAC stream to a writer. See the [module documentation](self).
///
/// Samples go in with [`write_interleaved_left_justified`](Encoder::write_interleaved_left_justified); [`finish`](Encoder::finish)
/// must be called at the end, or the last block is lost. After any error the encoder refuses
/// further work.
pub struct Encoder<W: Write> {
    writer: W,
    /// Set for a seekable output, where the stream starts at this position: writes the stream info again at
    /// the end.
    update_metadata: Option<(u64, UpdateFn<W>)>,
    shared: Shared,
    bufs: Buffers,
    /// the current frame being worked on
    frame: BitWriter,
    /// The largest block the buffers were made for.
    input_capacity: u32,
    /// Samples of the next block already in the buffers.
    current_sample_number: u32,
    current_frame_number: u32,
    /// scratchpad for STREAMINFO as it is built
    streaminfo: StreamInfo,
    md5: Option<Md5>,
    /// The block as the bytes the MD5 is taken over.
    md5_buf: Vec<u8>,
    bytes_written: u64,
    sample_min: i32,
    sample_max: i32,
    failed: bool,
}

impl<W: Write> Encoder<W> {
    /// Starts a stream on an output that cannot be rewound (a pipe, a socket). The stream
    /// info is written once, at the start: it has no length, no frame sizes and no MD5. Players
    /// cope with all of that.
    ///
    /// The stream header and metadata are written before this returns.
    pub fn new(writer: W, config: Config) -> Result<Self> {
        Self::init(writer, config, None)
    }

    fn init(writer: W, config: Config, update_metadata: Option<(u64, UpdateFn<W>)>) -> Result<Self> {
        // FLAC__stream_encoder_set_compression_level
        let level = &COMPRESSION_LEVELS[config.level.min(8) as usize];
        let max_lpc_order = level.max_lpc_order;

        // init_stream_internal_
        let channels = config.channels;
        let bits_per_sample = config.bits_per_sample;
        let sample_rate = config.sample_rate;

        if channels == 0 || channels > MAX_CHANNELS {
            return Err(Error::Encode("invalid number of channels (must be 1 to 8)"));
        }

        if !(MIN_BITS_PER_SAMPLE..=MAX_BITS_PER_SAMPLE).contains(&bits_per_sample) {
            return Err(Error::Encode("invalid bits per sample (must be 4 to 32)"));
        }

        if sample_rate > MAX_SAMPLE_RATE {
            return Err(Error::Encode("invalid sample rate (must be at most 1048575 Hz)"));
        }

        let blocksize = config.block_size.unwrap_or(if max_lpc_order == 0 { 1152 } else { 4096 });

        if !(MIN_BLOCK_SIZE..=MAX_BLOCK_SIZE).contains(&blocksize) {
            return Err(Error::Encode("invalid block size (must be 16 to 65535)"));
        }

        let qlp_coeff_precision = if bits_per_sample < 16 {
            // @@@ need some data about how to set this here w.r.t. blocksize and sample rate
            // @@@ until then we'll make a guess
            MIN_QLP_COEFF_PRECISION.max(2 + bits_per_sample / 2)
        } else if bits_per_sample == 16 {
            match blocksize {
                0..=192 => 7,
                193..=384 => 8,
                385..=576 => 9,
                577..=1152 => 10,
                1153..=2304 => 11,
                2305..=4608 => 12,
                _ => 13,
            }
        } else {
            match blocksize {
                0..=384 => MAX_QLP_COEFF_PRECISION - 2,
                385..=1152 => MAX_QLP_COEFF_PRECISION - 1,
                _ => MAX_QLP_COEFF_PRECISION,
            }
        };

        if config.streamable_subset {
            const NOT_STREAMABLE: Error = Error::Encode(
                "the settings are outside the FLAC subset (set Config::streamable_subset to false to allow them)",
            );
            if !format_blocksize_is_subset(blocksize, sample_rate) {
                return Err(NOT_STREAMABLE);
            }
            if !format_sample_rate_is_subset(sample_rate) {
                return Err(NOT_STREAMABLE);
            }
            if !matches!(bits_per_sample, 8 | 12 | 16 | 20 | 24 | 32) {
                return Err(NOT_STREAMABLE);
            }
        }

        let mut comments = Vec::with_capacity(config.tags.len() + 1);
        for tag in config.tags {
            if !metadata_write::vorbiscomment_entry_is_legal(tag.as_bytes()) {
                return Err(Error::Encode(
                    "invalid tag: it must be NAME=value with a name of printable ASCII and no U+FFFE or U+FFFF in the value",
                ));
            }
            comments.push(tag);
        }
        if let Some(mask) = config.channel_mask {
            comments.push(format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{mask:04X}"));
        }

        // The metadata, in the order the flac program gives its blocks to libFLAC: Vorbis comment,
        // pictures, padding.
        let mut metadata = vec![(BLOCK_VORBIS_COMMENT, metadata_write::vorbis_comment(VENDOR_STRING, &comments)?)];
        for (i, picture) in config.pictures.iter().enumerate() {
            metadata_write::picture_is_legal(picture).map_err(Error::Encode)?;
            // The two kinds of file icon, of each of which there may be one.
            if matches!(picture.picture_type, 1 | 2) && config.pictures[..i].iter().any(|p| p.picture_type == picture.picture_type) {
                return Err(Error::Encode("there may be only one picture of type 1 and one of type 2 (file icons)"));
            }
            if picture.picture_type == 1
                && (!matches!(&picture.mime_type[..], "image/png" | "-->") || picture.width != 32 || picture.height != 32)
            {
                return Err(Error::Encode("a picture of type 1 must be a 32x32 pixel PNG"));
            }
            metadata.push((BLOCK_PICTURE, metadata_write::picture(picture)?));
        }
        if let Some(padding @ 1..) = config.padding {
            metadata.push((BLOCK_PADDING, vec![0; padding as usize]));
        }

        let settings = Settings {
            channels,
            bits_per_sample,
            sample_rate,
            blocksize,
            do_mid_side_stereo: channels == 2 && level.do_mid_side_stereo,
            loose_mid_side_stereo: channels == 2 && level.loose_mid_side_stereo,
            max_lpc_order,
            qlp_coeff_precision,
            max_residual_partition_order: level.max_residual_partition_order,
            window_parts: level.window_parts,
        };

        let bufs = Buffers::new(&settings);
        let shared = Shared {
            k: Kernels::new(max_lpc_order, config.portable_code_only),
            window: vec![0.0; if max_lpc_order > 0 { blocksize as usize } else { 0 }],
            autocorrelation_tasks: Vec::new(),
            steps: Vec::new(),
            s: settings,
        };

        let mut frame = BitWriter::new();
        frame.set_rice_kernel(shared.k.write_rice);

        let mut encoder = Encoder {
            writer,
            shared,
            bufs,
            frame,
            input_capacity: blocksize,
            current_sample_number: 0,
            current_frame_number: 0,
            streaminfo: StreamInfo {
                min_blocksize: blocksize, // this encoder uses the same blocksize for the whole stream
                max_blocksize: blocksize,
                min_framesize: 0, // we don't know this yet; have to fill it in later
                max_framesize: 0,
                sample_rate,
                channels,
                bits_per_sample,
                total_samples: 0,
                md5: [0; 16],
            },
            // On an output that cannot be rewound the sum could not be stored.
            md5: update_metadata.is_some().then(Md5::new),
            update_metadata,
            md5_buf: Vec::new(),
            bytes_written: 0,
            sample_min: i32::MIN >> (32 - bits_per_sample),
            sample_max: i32::MAX >> (32 - bits_per_sample),
            failed: false,
        };
        encoder.resize_buffers(blocksize);

        // write the stream header, the STREAMINFO block and the other metadata blocks
        let mut header = Vec::new();
        header.extend_from_slice(&STREAM_MARKER);
        metadata_write::add_block(&mut header, false, BLOCK_STREAMINFO, &encoder.streaminfo.to_bytes())?;
        for (i, (block_type, body)) in metadata.iter().enumerate() {
            metadata_write::add_block(&mut header, i + 1 == metadata.len(), *block_type, body)?;
        }
        encoder.writer.write_all(&header)?;
        encoder.bytes_written = header.len() as u64;

        // Now that the STREAMINFO block is written, we can init this to an
        // absurdly-high value.
        encoder.streaminfo.min_framesize = (1u32 << 24) - 1;

        Ok(encoder)
    }

    /// `resize_buffers_`, less the allocation (the buffers are made once, for the configured
    /// block size, and the only other size is that of a shorter last block): computes the
    /// window for a block size.
    fn resize_buffers(&mut self, new_blocksize: u32) {
        debug_assert!(new_blocksize > 0 && new_blocksize <= self.input_capacity);
        let Shared { s, window, autocorrelation_tasks, steps, .. } = &mut self.shared;
        if s.max_lpc_order > 0 {
            super::window::tukey(&mut window[..new_blocksize as usize], 0.5 / s.window_parts as f32);
            // (C switches to its plain autocorrelation routine for a block of 32 samples or fewer,
            // because not all of its others cope with a lag above the length. The ones here do.)
            (*autocorrelation_tasks, *steps) = frame::windows(s.window_parts, new_blocksize);
        }
    }

    /// Encodes samples given interleaved (for stereo: left, right, left, right...) and
    /// left-justified in the `i32`: a 16-bit sample is in the top 16 bits. The bits below are
    /// dropped. Any number of whole frames may be given at a time (the length must be a multiple
    /// of the channel count).
    pub fn write_interleaved_left_justified(&mut self, samples: &[i32]) -> Result<()> {
        let shift = 32 - self.shared.s.bits_per_sample;
        self.process_interleaved(samples, shift)
    }

    /// The same for right-justified samples: a 16-bit sample is a value from -32768 to 32767.
    /// One outside the range of the configured bits per sample is an error.
    #[cfg(test)]
    pub fn write_interleaved(&mut self, samples: &[i32]) -> Result<()> {
        self.process_interleaved(samples, 0)
    }

    /// `FLAC__stream_encoder_process_interleaved`
    fn process_interleaved(&mut self, samples: &[i32], shift: u32) -> Result<()> {
        if self.failed {
            return Err(Error::Encode("the encoder has failed and cannot continue"));
        }
        let channels = self.shared.s.channels as usize;
        if samples.len() % channels != 0 {
            return Err(Error::Encode("the samples are not a whole number of frames"));
        }
        let blocksize = self.shared.s.blocksize as usize;
        let (sample_min, sample_max) = (self.sample_min, self.sample_max);
        let mut rest = samples;

        while !rest.is_empty() {
            // "i <= blocksize" to overread 1 sample; see comment in OVERREAD_ decl
            let current = self.current_sample_number as usize;
            let n = (blocksize + OVERREAD - current).min(rest.len() / channels);
            let (chunk, tail) = rest.split_at(n * channels);
            rest = tail;

            // The copy into the channels' buffers, and the range of the samples. (If that is
            // wrong the encoder has failed, and what is in the buffers doesn't matter.)
            let at = SIGNAL_PREFIX + current;
            let sample_range = self.shared.k.sample_range;
            let (smallest, largest) = match &mut self.bufs.integer_signal[..] {
                [signal] => {
                    for (d, &v) in signal[at..at + n].iter_mut().zip(chunk) {
                        *d = v >> shift;
                    }
                    sample_range(chunk, shift)
                }
                [left, right] => {
                    (self.shared.k.deinterleave_stereo)(chunk, shift, &mut left[at..at + n], &mut right[at..at + n])
                }
                signals => match self.shared.k.deinterleave {
                    Some(deinterleave) => deinterleave(chunk, shift, signals, at),
                    None => {
                        frame::deinterleave(chunk, shift, signals, at);
                        sample_range(chunk, shift)
                    }
                },
            };
            if smallest < sample_min || largest > sample_max {
                self.failed = true;
                return Err(Error::Encode("a sample is outside the range of the configured bits per sample"));
            }
            self.current_sample_number += n as u32;

            // we only process if we have a full block + 1 extra sample; final block is always handled by FLAC__stream_encoder_finish()
            if self.current_sample_number as usize > blocksize {
                self.process_frame()?;
                // move unprocessed overread samples to beginnings of arrays
                for signal in self.bufs.integer_signal.iter_mut() {
                    signal[SIGNAL_PREFIX] = signal[SIGNAL_PREFIX + blocksize];
                }
                self.current_sample_number = 1;
            }
        }
        Ok(())
    }

    /// `process_frame_`: encodes the block in the buffers and writes the frame.
    fn process_frame(&mut self) -> Result<()> {
        let result = self.process_frame_inner();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn process_frame_inner(&mut self) -> Result<()> {
        const FRAMING_ERROR: Error = Error::Encode("framing error: a value does not fit the frame format");
        let blocksize = self.shared.s.blocksize;

        // Accumulate raw signal to the MD5 signature
        //
        // (C hashes the block here. This packs its bytes here, before the encoding changes
        // the buffers, and leaves the hashing to be done during the encoding where a kernel
        // can fit it in; what is left over is hashed when `hashing` is dropped.)
        let mut hashing = match &mut self.md5 {
            Some(md5) => {
                let bytes_per_sample = (self.shared.s.bits_per_sample as usize + 7) / 8;
                let kernel = self.shared.k.pack_frames;
                let len =
                    pack_for_md5(&self.bufs.integer_signal, blocksize as usize, bytes_per_sample, &mut self.md5_buf, kernel);
                Some(md5.defer(&self.md5_buf[..len]))
            }
            None => None,
        };

        // Process the frame header and subframes into the frame bitbuffer
        self.frame.clear();
        let framed = frame::process_subframes(
            &self.shared,
            &mut self.bufs,
            &mut self.frame,
            self.current_frame_number,
            hashing.as_mut(),
        );
        drop(hashing);
        if !framed {
            return Err(FRAMING_ERROR);
        }

        // Zero-pad the frame to a byte_boundary
        self.frame.zero_pad_to_byte_boundary();

        // CRC-16 the whole thing
        let crc = self.frame.get_write_crc16();
        if !self.frame.write_raw_uint32(u32::from(crc), 16) {
            return Err(FRAMING_ERROR);
        }

        // Write it
        self.write_frame()?;

        // Get ready for the next frame
        self.current_sample_number = 0;
        self.current_frame_number = self.current_frame_number.wrapping_add(1);
        self.streaminfo.total_samples += u64::from(blocksize);
        Ok(())
    }

    /// `write_bitbuffer_` and `write_frame_` for an audio frame: writes it, and keeps the frame
    /// size statistics.
    fn write_frame(&mut self) -> Result<()> {
        let bytes = self.frame.bytes().len();
        self.writer.write_all(self.frame.bytes())?;
        self.bytes_written += bytes as u64;
        self.streaminfo.min_framesize = (bytes as u64).min(u64::from(self.streaminfo.min_framesize)) as u32;
        self.streaminfo.max_framesize = (bytes as u64).max(u64::from(self.streaminfo.max_framesize)) as u32;
        Ok(())
    }

    /// Encodes the samples still waiting (the last block, which may be short), completes the
    /// metadata if the output is seekable, flushes the writer and gives it back.
    ///
    /// On a seekable output the writer is left positioned at the end of the stream.
    pub fn finish(mut self) -> Result<W> {
        if self.failed {
            return Err(Error::Encode("the encoder has failed and cannot continue"));
        }

        // FLAC__stream_encoder_finish
        if self.current_sample_number != 0 {
            self.shared.s.blocksize = self.current_sample_number;
            self.resize_buffers(self.current_sample_number);
            self.process_frame()?;
        }

        if let Some(md5) = self.md5.take() {
            self.streaminfo.md5 = md5.finalize();
        }

        if let Some((stream_start, update_metadata)) = self.update_metadata {
            update_metadata(&mut self.writer, stream_start, &self.streaminfo, self.bytes_written)?;
        }

        self.writer.flush()?;
        Ok(self.writer)
    }
}

impl<W: Write + Seek> Encoder<W> {
    /// Starts a stream on an output that can be rewound (a file). [`finish`](Encoder::finish)
    /// then goes back to complete the stream info (smallest and largest frame, total samples,
    /// MD5).
    ///
    /// The stream starts at the writer's current position. The stream header and metadata are
    /// written before this returns.
    pub fn new_seekable(mut writer: W, config: Config) -> Result<Self> {
        let stream_start = writer.stream_position()?;
        Self::init(writer, config, Some((stream_start, update_metadata::<W>)))
    }
}

/// `update_metadata_`: gets called when the encoding process has finished, to write the STREAMINFO
/// block again. The output is left at the end of the stream.
fn update_metadata<W: Write + Seek>(writer: &mut W, stream_start: u64, streaminfo: &StreamInfo, length: u64) -> io::Result<()> {
    writer.seek(SeekFrom::Start(stream_start + (STREAM_MARKER.len() + metadata_write::BLOCK_HEADER_LENGTH) as u64))?;
    writer.write_all(&streaminfo.to_bytes())?;
    writer.seek(SeekFrom::Start(stream_start + length))?;
    Ok(())
}

/// What `FLAC__MD5Accumulate` hashes for a block: the samples interleaved, each as its low
/// `bytes_per_sample` bytes, least significant first. They are put at the start of `out`,
/// which is made longer if it has to be, and their length is returned.
///
/// Where a sample is not a whole word, it is still written as one: its bytes and then some of
/// the sample after it, which that sample, written later, replaces. So `out` is a few bytes
/// longer than the samples, for the word that overhangs the end.
///
/// `kernel` does what it can of it, if there is one.
fn pack_for_md5(
    integer_signal: &[Vec<i32>],
    blocksize: usize,
    bytes_per_sample: usize,
    out: &mut Vec<u8>,
    kernel: Option<frame::PackFn>,
) -> usize {
    /// Spare bytes at the end: room for a frame of the widest kind.
    const SLACK: usize = 32;
    let channels = integer_signal.len();
    let frame = channels * bytes_per_sample;
    let len = blocksize * frame;
    if out.len() < len + SLACK {
        out.resize(len + SLACK, 0);
    }
    let planes: [&[i32]; 8] = std::array::from_fn(|channel| match integer_signal.get(channel) {
        Some(signal) => &signal[SIGNAL_PREFIX..SIGNAL_PREFIX + blocksize],
        None => &[],
    });
    let done = kernel.map_or(0, |kernel| kernel(&planes[..channels], bytes_per_sample, out));
    let out = &mut out[done * frame..];
    let block = |channel: usize| &planes[channel][done..];

    /// One channel's samples to their places in the frames (the slice starts at the channel's place in
    /// the first frame), each written as `W` bytes: those beyond its own are for a later channel to replace.
    #[inline(always)]
    fn put<const W: usize>(out: &mut [u8], frame: usize, samples: &[i32]) {
        for (o, &v) in out.chunks_exact_mut(frame).zip(samples) {
            o[..W].copy_from_slice(&v.to_le_bytes()[..W]);
        }
    }

    if channels == 2 && bytes_per_sample == 2 {
        // a frame is one word
        for ((o, &l), &r) in out.chunks_exact_mut(4).zip(block(0)).zip(block(1)) {
            o.copy_from_slice(&((l as u32 & 0xffff) | ((r as u32) << 16)).to_le_bytes());
        }
    } else {
        for channel in 0..channels {
            let place = &mut out[channel * bytes_per_sample..];
            let samples = block(channel);
            // The last channel's samples are followed by the first channel's of the next
            // frame, which are already there: no more than its own bytes. (And a frame of
            // one channel may be shorter than a word.)
            let last = channel + 1 == channels;
            match (bytes_per_sample, last) {
                (1, true) => put::<1>(place, frame, samples),
                (1, false) | (2, true) => put::<2>(place, frame, samples),
                (3, true) => put::<3>(place, frame, samples),
                // two or three bytes and a later channel in the frame, or four bytes
                _ => put::<4>(place, frame, samples),
            }
        }
    }
    len
}

/// `FLAC__format_blocksize_is_subset`
fn format_blocksize_is_subset(blocksize: u32, sample_rate: u32) -> bool {
    if blocksize > 16384 {
        false
    } else {
        !(sample_rate <= 48000 && blocksize > 4608)
    }
}

/// `FLAC__format_sample_rate_is_subset`
fn format_sample_rate_is_subset(sample_rate: u32) -> bool {
    // sample rate is not subset if
    !(sample_rate > MAX_SAMPLE_RATE // sample rate is invalid or
        || sample_rate >= ((1u32 << 16) * 10) // sample rate is larger then or equal to 655360 or
        || (sample_rate >= (1u32 << 16) && sample_rate % 10 != 0)) // sample rate is >= 65536 and not divisible by 10
}

#[cfg(test)]
mod tests {
    use super::super::made::Rng;
    use super::*;
    use std::io::Cursor;

    /// Encodes with the kernels for this processor and with the portable ones, which must
    /// agree.
    fn encode(config: Config, samples: &[i32]) -> Vec<u8> {
        let encode = |portable_code_only: bool| {
            let config = Config { portable_code_only, ..config.clone() };
            let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), config).unwrap();
            e.write_interleaved(samples).unwrap();
            e.finish().unwrap().into_inner()
        };
        let out = encode(false);
        assert!(out == encode(true), "the portable code wrote a different stream");
        out
    }

    fn stream_info(bytes: &[u8]) -> StreamInfo {
        assert_eq!(&bytes[..4], b"fLaC");
        assert_eq!(bytes[4] & 0x7f, 0);
        StreamInfo::from_bytes(bytes[8..42].try_into().unwrap())
    }

    #[test]
    fn md5_packing() {
        let mut out = Vec::new();
        for blocksize in [37usize, 5, 40] {
            for bytes_per_sample in 1..=4usize {
                for channels in 1..=8usize {
                    let signals: Vec<Vec<i32>> = (0..channels)
                        .map(|c| {
                            (0..SIGNAL_PREFIX + blocksize + OVERREAD)
                                .map(|i| ((i * 0x0123_4567 + c * 0x0fed_cba9) as u32 ^ 0x8765_4321) as i32)
                                .collect()
                        })
                        .collect();
                    let mut want = Vec::new();
                    for i in 0..blocksize {
                        for signal in &signals {
                            want.extend_from_slice(&signal[SIGNAL_PREFIX + i].to_le_bytes()[..bytes_per_sample]);
                        }
                    }
                    // the buffer is used again and again, for whatever was in it before
                    for kernel in [None, frame::Kernels::new(8, false).pack_frames] {
                        let len = pack_for_md5(&signals, blocksize, bytes_per_sample, &mut out, kernel);
                        assert_eq!(&out[..len], &want[..], "{channels} channels of {bytes_per_sample} bytes, {}", kernel.is_some());
                        out.fill(0xa5);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_settings() {
        let bad = |c: Config| Encoder::new(Vec::new(), c).is_err();
        assert!(bad(Config::new(44100, 0, 16)));
        assert!(bad(Config::new(44100, 9, 16)));
        assert!(bad(Config::new(44100, 2, 3)));
        assert!(bad(Config::new(44100, 2, 33)));
        assert!(bad(Config::new(1 << 20, 2, 16)));
        assert!(bad(Config { block_size: Some(15), ..Config::default() }));
        assert!(bad(Config { block_size: Some(65536), streamable_subset: false, ..Config::default() }));
        // outside the subset unless allowed
        assert!(bad(Config::new(44100, 2, 17)));
        assert!(bad(Config { block_size: Some(8192), ..Config::default() }));
        assert!(bad(Config::new(700_000, 2, 16)));
        assert!(!bad(Config { streamable_subset: false, ..Config::new(44100, 2, 17) }));
        assert!(!bad(Config { block_size: Some(8192), ..Config::new(96000, 2, 24) }));
        // metadata
        assert!(bad(Config { tags: vec!["NOEQUALS".into()], ..Config::default() }));
        let icon = Picture { picture_type: 1, mime_type: "image/png".into(), width: 32, height: 32, ..Picture::default() };
        assert!(!bad(Config { pictures: vec![icon.clone()], ..Config::default() }));
        assert!(bad(Config { pictures: vec![icon.clone(), icon.clone()], ..Config::default() }));
        assert!(bad(Config { pictures: vec![Picture { width: 16, ..icon }], ..Config::default() }));
        assert!(bad(Config { padding: Some(1 << 24), ..Config::default() }));
    }

    #[test]
    fn header_of_an_empty_stream() {
        let out = encode(Config::default(), &[]);
        let si = stream_info(&out);
        assert_eq!((si.min_blocksize, si.max_blocksize), (4096, 4096));
        assert_eq!((si.sample_rate, si.channels, si.bits_per_sample), (44100, 2, 16));
        assert_eq!(si.total_samples, 0);
        // as libFLAC leaves them when no frame was written
        assert_eq!((si.min_framesize, si.max_framesize), (0xff_ffff, 0));
        // MD5 of nothing
        assert_eq!(si.md5, [0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0x00, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8, 0x42, 0x7e]);
        // Vorbis comment with the vendor string and no comments
        let vendor = VENDOR_STRING.as_bytes();
        let n = vendor.len() as u8;
        assert_eq!(out[42..], [&[0x84, 0, 0, 8 + n, n, 0, 0, 0], vendor, &[0; 4]].concat());
        assert!(VENDOR_STRING.contains("port"));
    }

    #[test]
    fn stream_info_is_completed_on_a_seekable_output() {
        let samples: Vec<i32> = (0..2 * 10_000).map(|i| ((i * 37) % 2001) - 1000).collect();
        let out = encode(Config::default(), &samples);
        let si = stream_info(&out);
        assert_eq!(si.total_samples, 10_000);
        assert!(si.min_framesize > 0 && si.min_framesize <= si.max_framesize);
        assert!(si.max_framesize < 4096 * 4);
        assert_ne!(si.md5, [0; 16]);
        // three frames: 4096, 4096, 1808; each starts with the sync code and its number
        let audio = &out[4 + 38 + 4 + 8 + VENDOR_STRING.len()..];
        assert_eq!(&audio[..2], &[0xff, 0xf8]);
        assert_eq!(audio[4], 0);
    }

    #[test]
    fn unseekable_output_keeps_its_unknowns() {
        let samples: Vec<i32> = (0..2 * 5000).map(|i| (i % 100) - 50).collect();
        let mut e = Encoder::new(Vec::new(), Config::default()).unwrap();
        e.write_interleaved(&samples).unwrap();
        let plain = e.finish().unwrap();
        let si = stream_info(&plain);
        assert_eq!(si.total_samples, 0);
        assert_eq!((si.min_framesize, si.max_framesize), (0, 0));
        assert_eq!(si.md5, [0; 16]);

        // The frames are the same as on a seekable output.
        let seekable = encode(Config::default(), &samples);
        assert_eq!(plain.len(), seekable.len());
        assert_eq!(&plain[42..], &seekable[42..]);
    }

    #[test]
    fn starts_where_the_writer_is() {
        let mut cursor = Cursor::new(b"JUNKJUNK".to_vec());
        cursor.set_position(8);
        let samples: Vec<i32> = (0..2 * 3000).map(|i| (i % 64) - 32).collect();
        let mut e = Encoder::new_seekable(cursor, Config::default()).unwrap();
        e.write_interleaved(&samples).unwrap();
        let mut cursor = e.finish().unwrap();
        let end = cursor.stream_position().unwrap();
        let out = cursor.into_inner();
        assert_eq!(end as usize, out.len());
        assert_eq!(&out[..8], b"JUNKJUNK");
        assert_eq!(out[8..], encode(Config::default(), &samples)[..]);
    }

    #[test]
    fn sample_range_is_checked() {
        let mut e = Encoder::new(Vec::new(), Config::new(44100, 1, 16)).unwrap();
        assert!(e.write_interleaved(&[32767, -32768]).is_ok());
        assert!(e.write_interleaved(&[32768]).is_err());
        // and the encoder stays failed
        assert!(e.write_interleaved(&[0]).is_err());
        assert!(e.finish().is_err());

        let mut e = Encoder::new(Vec::new(), Config::new(44100, 2, 16)).unwrap();
        assert!(e.write_interleaved(&[1, 2, 3]).is_err());
        assert!(e.write_interleaved(&[1, 2]).is_ok());
    }

    #[test]
    fn left_justified_input_is_the_same_audio() {
        for bps in [8u32, 16, 20, 24, 32] {
            let right: Vec<i32> =
                (0..2 * 5000i64).map(|i| (((i * 7919) % (1i64 << bps)) - (1i64 << (bps - 1))) as i32).collect();
            let left: Vec<i32> = right.iter().map(|&v| ((v as u32) << (32 - bps)) as i32).collect();
            let a = encode(Config::new(48000, 2, bps), &right);
            let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), Config::new(48000, 2, bps)).unwrap();
            e.write_interleaved_left_justified(&left).unwrap();
            let b = e.finish().unwrap().into_inner();
            assert_eq!(a, b, "{bps} bits");
        }
    }

    #[test]
    fn chunking_of_the_input_does_not_matter() {
        let samples: Vec<i32> = (0..3 * 9000).map(|i| ((i * i) % 4001) - 2000).collect();
        let whole = encode(Config::new(32000, 3, 16), &samples);
        for chunk in [3usize, 300, 4096 * 3, 4097 * 3, 5000 * 3] {
            let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), Config::new(32000, 3, 16)).unwrap();
            for c in samples.chunks(chunk) {
                e.write_interleaved(c).unwrap();
            }
            e.write_interleaved(&[]).unwrap();
            assert_eq!(e.finish().unwrap().into_inner(), whole, "chunks of {chunk}");
        }
    }

    #[test]
    fn levels_and_block_sizes_produce_streams() {
        let samples: Vec<i32> = (0..2 * 9000)
            .map(|i| {
                let t = (i / 2) as f64;
                ((t * 0.05).sin() * 8000.0 + (t * 0.31).sin() * 900.0) as i32 + (i % 7)
            })
            .collect();
        let mut sizes = Vec::new();
        for level in 0..=8 {
            let out = encode(Config { level, ..Config::default() }, &samples);
            assert_eq!(stream_info(&out).total_samples, 9000);
            sizes.push(out.len());
        }
        // higher levels should not be much worse than level 0 on a tonal signal
        assert!(sizes[8] < sizes[0], "{sizes:?}");
        // level 9 and up mean 8
        assert_eq!(encode(Config { level: 99, ..Config::default() }, &samples).len(), sizes[8]);
        let out = encode(Config { level: 8, block_size: Some(1000), ..Config::default() }, &samples);
        let si = stream_info(&out);
        assert_eq!((si.min_blocksize, si.total_samples), (1000, 9000));
    }

    /// Any block size, sample size and number of channels, with the loudest, quietest and roughest signals there are: all kernels
    /// write the same, and it comes back. `BARFOO_FLAC_ROUNDS` runs more.
    #[test]
    fn odd_settings_come_back() {
        use super::super::decoder::{Decoder, Justify, Options};
        let rounds = std::env::var("BARFOO_FLAC_ROUNDS").ok().and_then(|n| n.parse().ok()).unwrap_or(150);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % below
        };
        for round in 0..rounds {
            let (channels, bits, level) = (random(8) + 1, random(29) as u32 + 4, random(9) as u32);
            let block_size = [16 + random(100), 16 + random(9000), 64 * (1 + random(80)), 256 << random(6), 4096][random(5)] as u32;
            let frames = [1 + random(40), random(3 * block_size as usize) + 1, 2 * block_size as usize][random(3)].min(20_000);
            let mut samples = vec![0; frames * channels];
            for channel in 0..channels {
                let (kind, used, wasted) = (random(8), [bits, random(bits as usize) as u32 + 1][random(2)], [0, 0, random(4) as u32][random(3)]);
                let (least, most) = (i32::MIN >> (32 - used), i32::MAX >> (32 - used));
                let speed = [0.001, 0.03, 0.5, 3.0][random(4)];
                for t in 0..frames {
                    let noise = random(1 << 31) as i32;
                    let x = match kind {
                        0 => (noise << 1) >> (32 - used),
                        1 => [least, most][t % 2],
                        2 => [least, most, 0, -1][noise as usize % 4],
                        3 => least,
                        // The other channel of a pair, or its opposite.
                        4 if channel > 0 => samples[t * channels + channel - 1],
                        5 if channel > 0 => (!samples[t * channels + channel - 1]).clamp(i32::MIN >> (32 - bits), i32::MAX >> (32 - bits)),
                        6 if noise % 64 != 0 => 0,
                        _ => (f64::from(most) * 0.95 * (t as f64 * speed).sin()) as i32 ^ (noise & 1),
                    };
                    samples[t * channels + channel] = x >> wasted << wasted;
                }
            }
            let config = Config { level, streamable_subset: false, block_size: Some(block_size), ..Config::new(48_000, channels as u32, bits) };
            let what = format!("round {round}: {channels} channels of {frames}, {bits} bits, level {level}, blocks of {block_size}");
            let file = encode(config, &samples);
            let mut decoder = Decoder::with_options(Cursor::new(&file), Options { verify_md5: true, ..Options::default() }).unwrap();
            let mut back = Vec::new();
            while decoder.read_interleaved(&mut back, Justify::Right).expect(&what).is_some() {}
            assert!(back == samples, "{what}");
            assert!(decoder.take_errors().is_empty() && decoder.md5_matches() == Some(true), "{what}");
        }
    }

    /// Whatever kernels the processor gets, and however the channels are grouped for them, the
    /// files are those of the portable code.
    #[test]
    fn the_processors_kernels_write_the_portable_files() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for channels in [1u32, 2, 3, 6, 8] {
            for bits in [8u32, 16, 24, 32] {
                let top = f64::from(i32::MAX >> (32 - bits));
                let samples: Vec<i32> = (0..channels as usize * 9001)
                    .map(|i| {
                        let (t, channel) = ((i / channels as usize) as f64, (i % channels as usize) as f64);
                        let noise = (rng.next() >> 40) as f64 / (1u64 << 24) as f64 - 0.5;
                        // the last block of the second channel is silent
                        let loud = if channel == 1.0 && t > 8192.0 { 0.0 } else { 0.6 };
                        (top * loud * ((t * (0.02 + 0.01 * channel)).sin() + 0.05 * noise)) as i32
                    })
                    .collect();
                for level in 0..=8 {
                    let config = Config { level, streamable_subset: false, ..Config::new(48000, channels, bits) };
                    encode(config, &samples); // compares the two
                }
            }
        }
    }
}
