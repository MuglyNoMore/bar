//! PCM block writer based on WavPack 5.9.0 pack.c and pack_utils.c.
//! Copyright (c) 1998 - 2025 David Bryant. See COPYING.WavPack.
use super::{
    finish,
    hybrid::{State, Wanted},
    search::Search,
    words::{Entropy, Writer},
    Pass, CHECKSUM, FALSE_STEREO, FIRST, INT32, JOINT, LAST, MONO,
};
use crate::flac::{Deferred, Md5};
use anyhow::{ensure, Result};
use std::fs::File;
use std::io::{BufWriter, Seek, Write};

/// The most audio that a WAV header can tell of, in bytes.
const MOST_DATA: u32 = u32::MAX - 60;

// Preserve the WAVEFORMATEXTENSIBLE wrapper used by the converter so that
// wvunpack restores the exact sample format and channel mask.
fn wav_header(channels: u16, rate: u32, bits: u8, mask: u32, frames: u64) -> Vec<u8> {
    let block = channels as u32 * (bits as u32 / 8);
    let size = (frames * block as u64).min(MOST_DATA as u64) as u32;
    let mut h = Vec::with_capacity(68);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(size + 60).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&40u32.to_le_bytes());
    h.extend_from_slice(&0xfffeu16.to_le_bytes());
    h.extend_from_slice(&channels.to_le_bytes());
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&(rate * block).to_le_bytes());
    h.extend_from_slice(&(block as u16).to_le_bytes());
    h.extend_from_slice(&(bits as u16).to_le_bytes());
    h.extend_from_slice(&22u16.to_le_bytes());
    h.extend_from_slice(&(bits as u16).to_le_bytes());
    h.extend_from_slice(&mask.to_le_bytes());
    // KSDATAFORMAT_SUBTYPE_PCM
    h.extend_from_slice(&[
        1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
    ]);
    h.extend_from_slice(b"data");
    h.extend_from_slice(&size.to_le_bytes());
    h
}

pub(super) fn field(block: &mut Vec<u8>, id: u8, data: &[u8]) {
    let words = data.len().div_ceil(2);
    let large = words > 255 || matches!(id, 10 | 11 | 12 | 14);
    block.push(id | ((data.len() as u8 & 1) << 6) | if large { 128 } else { 0 });
    block.extend_from_slice(&words.to_le_bytes()[..if large { 3 } else { 1 }]);
    block.extend_from_slice(data);
    if data.len() % 2 != 0 {
        block.push(0)
    }
}
#[inline(never)]
pub(super) fn seal(block: &mut Vec<u8>, total: u64) {
    close(block, total, false)
}
/// `seal`, in hybrid files with a checksum of 16 bits.
fn close(block: &mut Vec<u8>, total: u64, short: bool) {
    let size = (block.len() - if short { 4 } else { 2 }) as u32;
    block[4..8].copy_from_slice(&size.to_le_bytes());
    if total == 0 {
        block[12..16].fill(255);
    } else {
        block[11] = (total / u32::MAX as u64) as u8;
        block[12..16].copy_from_slice(&((total % u32::MAX as u64) as u32).to_le_bytes());
    }
    let sum = super::sum_words(u32::MAX, block);
    if short {
        field(block, 47, &((sum ^ (sum >> 16)) as u16).to_le_bytes());
    } else {
        field(block, 47, &sum.to_le_bytes());
    }
}
pub(super) fn header(index: u64, frames: usize, flags: u32, crc: u32) -> Vec<u8> {
    let mut b = b"wvpk".to_vec();
    for x in [
        0,
        0x410 | (((index >> 32) as u32) << 16),
        0,
        index as u32,
        frames as u32,
        flags | CHECKSUM,
        crc,
    ] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// How many channels go into each stream: two where they are a pair of speakers, else one.
pub(super) fn pairs(layout: &[i32]) -> Vec<usize> {
    let mut sizes = Vec::new();
    let mut rest = layout;
    while !rest.is_empty() {
        let n = if matches!(
            rest,
            [0, 1, ..] | [4, 5, ..] | [6, 7, ..] | [9, 10, ..] | [12, 14, ..] | [15, 17, ..]
        ) {
            2
        } else {
            1
        };
        sizes.push(n);
        rest = &rest[n..];
    }
    sizes
}
/// What the field for the speakers holds; None for plain mono and stereo.
pub(super) fn layout_field(channels: usize, mask: u32) -> Option<Vec<u8>> {
    let usual = match channels {
        1 => 4,
        2 => 3,
        _ => u32::MAX,
    };
    (mask != usual).then(|| {
        let mut layout = vec![channels as u8];
        layout.extend_from_slice(&mask.to_le_bytes()[..(32 - mask.leading_zeros()).div_ceil(8) as usize]);
        layout
    })
}

/// The most predictors that keep any audio's residuals small enough.
pub(super) const SAFE: usize = 5;

#[derive(Default)]
pub(super) struct Stream {
    pub(super) channels: usize,
    pub(super) passes: Vec<Pass>,
    pub(super) search: Search,
    pub(super) entropy: Entropy,
    pub(super) joint: bool,
    pub(super) shift: u32,
    pub(super) mono: bool,
    pub(super) hybrid: State,
    /// The last block's memory.
    block: Vec<u8>,
}

compiled! {
    fn look_1(frames: &[[i32; 2]], seen: &mut [u32; 4]) as look::<1>
}
compiled! {
    fn look_2(frames: &[[i32; 2]], seen: &mut [u32; 4]) as look::<2>
}
/// Which bits any sample has below its sign, which are ones in any of them and in all, and which aren't as
/// the lowest one.
#[inline(always)]
fn look<const N: usize>(frames: &[[i32; 2]], seen: &mut [u32; 4]) {
    let [mut mag, mut any, mut all, mut diff] = *seen;
    for frame in frames {
        for &x in &frame[..N] {
            mag |= (x ^ (x >> 31)) as u32;
            any |= x as u32;
            all &= x as u32;
            diff |= (x ^ -(x & 1)) as u32;
        }
    }
    *seen = [mag, any, all, diff];
}
compiled! {
    fn down(samples: &mut [i32], by: u32) as down_plain
}
#[inline(always)]
fn down_plain(samples: &mut [i32], by: u32) {
    for x in samples {
        *x >>= by;
    }
}

// Strip redundant low bits, then store any remaining precision above
// 24 bits in a separate stream, with its own checksum.
#[inline(never)]
pub(super) fn split(data: &mut [[i32; 2]], n: usize, bits: u8) -> (u32, [u8; 4], Vec<u8>) {
    let mut seen = [0, 0, !0, 0];
    for frames in data.chunks(64) {
        if n == 2 { look_2(frames, &mut seen) } else { look_1(frames, &mut seen) }
        let [_, any, all, diff] = seen;
        // Once we have both LSBs and a non-duplicated bit, no low
        // bits can be stripped. Only 32-bit PCM still needs the magnitude.
        if bits <= 24 && (any & !all & (diff >> 1) & 1) != 0 {
            return (bits as u32 - 1, [0; 4], Vec::new());
        }
    }
    let [mag, any, all, diff] = seen;
    let mut mag = 32 - mag.leading_zeros();
    let mut info = [0; 4];
    let mut ext = Vec::new();
    if mag == 0 {
        return (0, info, ext);
    }
    let shift = if any & 1 == 0 {
        info[1] = any.trailing_zeros() as u8;
        info[1]
    } else if all & 1 != 0 {
        info[2] = all.trailing_ones() as u8;
        info[2]
    } else {
        info[3] = (diff.trailing_zeros() - 1) as u8;
        info[3]
    };
    if shift == 0 && bits <= 24 {
        return (bits as u32 - 1, info, ext);
    }
    mag -= shift as u32;
    let sent = mag.saturating_sub(23);
    info[0] = sent as u8;
    if sent == 0 {
        // (Where there is one channel the other is zeros.)
        down(data.as_flattened_mut(), shift as u32);
        return (mag, info, ext);
    }
    let mut crc = u32::MAX;
    ext.extend_from_slice(&crc.to_le_bytes());
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if sent <= 14 && super::x86::avx2() {
        let split = if n == 2 { super::x86::samples::split::<2> } else { super::x86::samples::split::<1> };
        // SAFETY: the processor has what it takes.
        done = unsafe { split(data, shift as u32, sent, &mut crc, &mut ext) };
    }
    let mut writer = Writer::after(ext);
    for x in data[done..].iter_mut().flat_map(|v| &mut v[..n]) {
        crc = crc.wrapping_mul(9).wrapping_add(finish::add(*x));
        writer.put(*x as u32 >> shift, sent);
        *x >>= shift as u32 + sent;
    }
    let mut ext = writer.finish();
    ext[..4].copy_from_slice(&crc.to_le_bytes());
    (mag - sent, info, ext)
}

compiled! {
    pub(super) fn side(frames: &mut [[i32; 2]]) as side_plain
}
/// Side and mid from left and right.
#[inline(always)]
fn side_plain(frames: &mut [[i32; 2]]) {
    for v in frames {
        v[0] -= v[1];
        v[1] += v[0] >> 1;
    }
}

/// The size that residuals must stay under, for samples of `mag` bits, without their sign.
pub(super) fn limit(mag: u32) -> u32 {
    if mag >= 16 { 1 << 28 } else { 1 << 20 }
}
fn too_large(residuals: &[[i32; 2]], mag: u32) -> bool {
    // The limit is a power of two.
    bits(residuals) >= limit(mag)
}
compiled! {
    fn bits(residuals: &[[i32; 2]]) -> u32 as bits_plain
}
/// The bits that any of them has below its sign.
#[inline(always)]
fn bits_plain(residuals: &[[i32; 2]]) -> u32 {
    residuals.as_flattened().iter().fold(0, |m, v| m | (v ^ (v >> 31)) as u32)
}

/// The fields that say what the audio is.
pub(super) fn general(b: &mut Vec<u8>, flags: u32, index: u64, enc: &Format) {
    if enc.rate_code == 15 {
        field(b, 39, &enc.rate.to_le_bytes()[..3]);
    }
    if flags & FIRST != 0 {
        if let Some(layout) = layout_field(enc.channels, enc.mask) {
            field(b, 13, &layout);
        }
        if index == 0 {
            let mode = [2, 0, 8, 24, 8, 24][enc.quality];
            let mut config = vec![mode, 0, 8];
            if let Some(w) = &enc.hybrid {
                let more = w.config();
                config[0] |= more[0];
                config[1] |= more[1];
            }
            if enc.quality >= 4 {
                config[2] |= 2;
                config.push(if enc.quality == 4 { 1 } else { 4 });
            }
            field(b, 37, &config);
        }
        field(b, 42, &[]);
    }
}

impl Stream {
    /// A block's header, and in the file's first block what goes before everything else.
    pub(super) fn begin(&mut self, index: u64, frames: usize, flags: u32, enc: &Format) -> Vec<u8> {
        let mut b = std::mem::take(&mut self.block);
        b.clear();
        b.extend(header(index, frames, flags, 0));
        if index == 0 && flags & FIRST != 0 {
            field(&mut b, 40, b"wav");
            field(&mut b, 33, &wav_header(enc.channels as u16, enc.rate, enc.bits, enc.mask, 0));
        }
        b
    }
    #[inline(never)]
    fn pack(
        &mut self,
        data: &mut Vec<[i32; 2]>,
        mut flags: u32,
        enc: &Format,
        index: u64,
        md5: &mut Deferred,
    ) -> Vec<u8> {
        let mut n = self.channels;
        if n == 1 {
            flags |= MONO;
        } else if data.iter().all(|v| v[0] == v[1]) && data.iter().any(|v| v[0] != 0) {
            flags |= FALSE_STEREO;
            n = 1;
            for v in data.iter_mut() {
                v[1] = 0;
            }
        } else {
            flags |= 32;
        }
        let (mag, info, ext) = split(data, n, enc.bits);
        flags |= mag << 18;
        if info != [0; 4] {
            flags |= INT32;
        }
        let crc = match n {
            2 => super::sum_frames::<2>(u32::MAX, data),
            _ => super::sum_frames::<1>(u32::MAX, data),
        };
        let shift = info[1..].iter().sum::<u8>() as u32;
        let reset = self.passes.is_empty()
            || self.shift != shift
            || self.mono != (n == 1)
            || enc.bits == 32;
        self.shift = shift;
        self.mono = n == 1;
        let mut residual = None;
        if reset || enc.quality >= 4 {
            let (passes, samples, joint) = self.search.choose(data, n, enc.quality, mag, reset, false, md5);
            if reset || joint != self.joint || enc.quality == 5 {
                self.entropy.scan(&samples, n);
            }
            self.passes = passes;
            self.joint = joint;
            // Extra modes and 32-bit PCM train afresh on every block. Only
            // the other modes need to rerun the passes to carry state forward.
            // Where some are too large it is done again below.
            if enc.quality >= 4 || enc.bits == 32 && !(self.passes.len() > SAFE && too_large(&samples, mag)) {
                residual = Some(samples);
            }
        }
        if self.joint {
            flags |= JOINT;
        }
        let mut b = self.begin(index, data.len(), flags, enc);
        b[28..32].copy_from_slice(&crc.to_le_bytes());
        let mut metadata = Pass::metadata(&mut self.passes, n);
        if let Some(samples) = residual {
            *data = samples;
        } else {
            if self.joint {
                side(data);
            }
            let backup = (self.passes.len() > SAFE).then(|| (self.passes.clone(), data.clone()));
            Pass::forward_all(&mut self.passes, data, n, md5);
            if let Some((mut passes, mut input)) = backup {
                if too_large(data, mag) {
                    let more = passes.split_off(SAFE);
                    metadata = Pass::metadata(&mut passes, n);
                    Pass::forward_all(&mut passes, &mut input, n, md5);
                    *data = input;
                    // The others begin afresh with the next block.
                    passes.extend(more.iter().map(Pass::cleared));
                    self.passes = passes;
                }
            }
        }
        for (i, m) in metadata.iter().enumerate() {
            field(&mut b, 2 + i as u8, m);
        }
        field(&mut b, 5, &self.entropy.metadata(n));
        if flags & INT32 != 0 {
            field(&mut b, 9, &info);
        }
        general(&mut b, flags, index, enc);
        let words = self.entropy.encode(data, n);
        field(&mut b, 10, &words);
        self.entropy.done_with(words);
        if !ext.is_empty() {
            field(&mut b, 12, &ext);
        }
        b
    }
}

pub(super) struct Format {
    pub(super) channels: usize,
    mask: u32,
    pub(super) bits: u8,
    pub(super) rate: u32,
    rate_code: u32,
    pub(super) quality: usize,
    hybrid: Option<Wanted>,
}
pub struct Encoder {
    out: BufWriter<File>,
    fmt: Format,
    streams: Vec<Stream>,
    buffer: Vec<i32>,
    block: usize,
    index: u64,
    first: Vec<u8>,
    /// The correction file, and its first block.
    exact: Option<BufWriter<File>>,
    first_exact: Vec<u8>,
    /// How long hybrid blocks have been.
    average: u32,
    hash: Md5,
    /// A group's audio as it is hashed.
    raw: Vec<u8>,
    /// A stream's samples: kept, as fresh memory for every block costs time.
    data: Vec<[i32; 2]>,
}
impl Encoder {
    pub fn new(
        file: File,
        layout: &[i32],
        mask: u32,
        bits: u8,
        rate: u32,
        quality: usize,
    ) -> Result<Self> {
        let channels = layout.len();
        ensure!(
            (1..=32).contains(&channels)
                && matches!(bits, 8 | 16 | 24 | 32)
                && (1..=1_536_000).contains(&rate),
            "invalid WavPack format"
        );
        let streams = pairs(layout).into_iter().map(|channels| Stream { channels, ..Default::default() }).collect();
        let rate_code = super::RATES.iter().position(|&r| r == rate).unwrap_or(15) as u32;
        let mut divisor = if quality >= 2 { 2 } else { 4 };
        while rate % divisor != 0 {
            divisor -= 1;
        }
        let mut block = (rate / divisor) as usize;
        while block > 12000 && block * channels > 75000 {
            block /= 2;
        }
        while block * channels < 20000 {
            block *= 2;
        }
        Ok(Self {
            out: BufWriter::new(file),
            fmt: Format {
                channels,
                mask,
                bits,
                rate,
                rate_code,
                quality: quality.min(5),
                hybrid: None,
            },
            streams,
            buffer: Vec::new(),
            block,
            index: 0,
            first: Vec::new(),
            exact: None,
            first_exact: Vec::new(),
            average: block as u32,
            hash: Md5::new(),
            raw: Vec::new(),
            data: Vec::new(),
        })
    }
    /// Makes a hybrid file: lossy, at about `kbps` for all channels, and with `exact` a correction
    /// file that makes it lossless.
    pub fn hybrid(mut self, kbps: u32, exact: Option<File>) -> Self {
        self.fmt.hybrid = Some(Wanted::new(kbps, self.fmt.rate, self.fmt.channels, exact.is_some()));
        self.exact = exact.map(BufWriter::new);
        self
    }
    pub fn write(&mut self, samples: &[i32]) -> Result<()> {
        ensure!(
            samples.len() % self.fmt.channels == 0,
            "incomplete PCM frame"
        );
        self.buffer.extend_from_slice(samples);
        while self.buffer.len() >= (self.block + self.block / 2) * self.fmt.channels {
            self.group(self.block)?;
        }
        Ok(())
    }
    fn group(&mut self, frames: usize) -> Result<()> {
        let fmt = &self.fmt;
        // Hybrid blocks can come out shorter.
        let mut frames = frames;
        let mut pcm = &self.buffer[..frames * fmt.channels];
        self.raw.clear();
        if fmt.hybrid.is_none() {
            super::pcm_bytes(pcm, fmt.bits as usize / 8, &mut self.raw);
        }
        // Hashed while the predictors run, and what is left then after the streams.
        let mut md5 = self.hash.defer(&self.raw);
        let mut offset = 0;
        for stream in &mut self.streams {
            let mut flags = (fmt.bits / 8 - 1) as u32 | fmt.rate_code << 23;
            if offset == 0 {
                flags |= FIRST;
            }
            if offset + stream.channels == fmt.channels {
                flags |= LAST;
            }
            let mut data = std::mem::take(&mut self.data);
            data.clear();
            let down = 32 - fmt.bits;
            let mut some = 0;
            #[cfg(target_arch = "x86_64")]
            if super::x86::avx2() {
                let take = if stream.channels == 2 { super::x86::samples::take::<2> } else { super::x86::samples::take::<1> };
                data.reserve(frames);
                // SAFETY: the processor has what it takes, and there is room, of which that much is filled.
                unsafe {
                    some = take(pcm, offset, fmt.channels, down as u32, data.as_mut_ptr());
                    data.set_len(some);
                }
            }
            let left = &pcm[some * fmt.channels..];
            if fmt.channels == 2 && stream.channels == 2 {
                // Shorn of the indexing below, this is done eight samples at a time.
                data.extend(left.as_chunks::<2>().0.iter().map(|v| [v[0] >> down, v[1] >> down]));
            } else {
                data.extend(left.chunks_exact(fmt.channels).map(|v| {
                    let second = if stream.channels == 2 { v[offset + 1] >> down } else { 0 };
                    [v[offset] >> down, second]
                }));
            }
            let mut b = if let Some(wanted) = &fmt.hybrid {
                let (b, exact) = stream.pack_hybrid(&mut data, flags, fmt, wanted, self.index, self.average);
                if let (Some(mut b), Some(out)) = (exact, &mut self.exact) {
                    if self.index == 0 && offset == 0 {
                        self.first_exact = b.clone();
                    }
                    close(&mut b, 0, true);
                    out.write_all(&b)?;
                }
                frames = data.len();
                pcm = &pcm[..frames * fmt.channels];
                b
            } else {
                stream.pack(&mut data, flags, fmt, self.index, &mut md5)
            };
            self.data = data;
            if self.index == 0 && offset == 0 {
                self.first = b.clone();
            }
            close(&mut b, 0, fmt.hybrid.is_some());
            self.out.write_all(&b)?;
            stream.block = b;
            offset += stream.channels;
        }
        drop(md5);
        if fmt.hybrid.is_some() {
            super::pcm_bytes(pcm, fmt.bits as usize / 8, &mut self.raw);
            self.hash.update(&self.raw);
        }
        self.average = (self.average * 7 + frames as u32 + 4) >> 3;
        self.index += frames as u64;
        self.buffer.drain(..frames * self.fmt.channels);
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        while !self.buffer.is_empty() {
            let left = self.buffer.len() / self.fmt.channels;
            self.group(if left > self.block { left / 2 } else { left })?;
        }
        ensure!(
            self.index > 0 && self.index < 256 * u32::MAX as u64,
            "invalid WavPack sample count"
        );
        let mut tail = header(0, 0, 0, 0);
        field(&mut tail, 38, &self.hash.finalize());
        seal(&mut tail, 0);
        self.out.write_all(&tail)?;
        self.out.rewind()?;
        // Header, extension field and RIFF field prefix precede the wrapper.
        let start = 32 + 6 + 2;
        let fmt = &self.fmt;
        let wrapper = wav_header(
            fmt.channels as u16,
            fmt.rate,
            fmt.bits,
            fmt.mask,
            self.index,
        );
        if self.index * (fmt.channels as u64 * u64::from(fmt.bits / 8)) <= u64::from(MOST_DATA) {
            self.first[start..start + wrapper.len()].copy_from_slice(&wrapper);
        } else {
            // A WAV header can't tell the length. Id 0 is a field to pass over: wvunpack then makes a header of its own.
            self.first[start - 2] = 0;
        }
        let short = fmt.hybrid.is_some();
        close(&mut self.first, self.index, short);
        self.out.write_all(&self.first)?;
        self.out.flush()?;
        if let Some(out) = &mut self.exact {
            out.rewind()?;
            close(&mut self.first_exact, self.index, short);
            out.write_all(&self.first_exact)?;
            out.flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header that tells of less audio than there is would cut the unpacked file short.
    #[test]
    fn no_wav_header_beyond_4_gb() {
        let path = std::env::temp_dir().join(format!("barfoo-long-{}.wv", std::process::id()));
        for (frames, id) in [(1_073_741_808, 33), (1_073_741_809, 0)] {
            let mut e = Encoder::new(File::create(&path).unwrap(), &[0, 1], 3, 16, 48_000, 0).unwrap();
            e.write(&(0..2_000).map(|i| (i * 7_919 % 1_000) << 16).collect::<Vec<i32>>()).unwrap();
            e.group(1_000).unwrap();
            // As if all the others had been written.
            e.index = frames;
            e.finish().unwrap();
            assert_eq!(std::fs::read(&path).unwrap()[38], id);
            let d = super::super::Decoder::open(path.to_str().unwrap()).unwrap().unwrap();
            assert_eq!(d.frames(), Some(frames));
        }
        std::fs::remove_file(&path).unwrap();
    }
}
