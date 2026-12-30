//! Native codec for integer PCM and DSD, based on WavPack 5.9.0, open_utils.c and unpack.c.
//! Copyright (c) 1998 - 2025 David Bryant. See COPYING.WavPack.
/// Compiles a function a second time for processors with AVX2.
macro_rules! compiled {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? as $plain:ident $(::<$n:literal>)?) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if crate::wavpack::x86::avx2() {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                unsafe fn fast($($arg: $ty),*) $(-> $ret)? {
                    $plain$(::<$n>)?($($arg),*)
                }
                // SAFETY: the processor has what it is compiled for.
                return unsafe { fast($($arg),*) };
            }
            $plain$(::<$n>)?($($arg),*)
        }
    };
}

mod dsd;
mod encode;
mod finish;
mod hybrid;
mod float;
pub mod packets;
mod search;
mod shaping;
mod specs;
pub use dsd::Encoder as DsdEncoder;
pub use encode::Encoder;
mod predict;
mod wave;
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "arm")]
mod arm32;
#[cfg(target_arch = "x86_64")]
mod x86;
mod words;
use crate::{decode::PcmFormat, vfs::File};
use anyhow::{anyhow, ensure, Context, Result};
use predict::Pass;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use finish::Last;
use words::Words;

const RATES: [u32; 15] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000,
];
const MONO: u32 = 4;
const HYBRID: u32 = 8;
const JOINT: u32 = 16;
const CROSS: u32 = 32;

const FLOAT: u32 = 128;
const INT32: u32 = 256;
const FIRST: u32 = 0x800;
const LAST: u32 = 0x1000;
const CHECKSUM: u32 = 0x10000000;

const FALSE_STEREO: u32 = 0x40000000;
const DSD: u32 = 0x80000000;

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (x, rest) = src.split_at_checked(n).context("truncated WavPack data")?;
    *src = rest;
    Ok(x)
}
fn short(src: &mut &[u8]) -> Result<u16> {
    Ok(u16::from_le_bytes(take(src, 2)?.try_into()?))
}
fn le(data: &[u8]) -> u32 {
    data.iter().rev().fold(0, |v, &b| (v << 8) | b as u32)
}

/// One step of the checksum WavPack uses everywhere: three times the sum, plus a value.
fn sum3(sum: u32, values: impl Iterator<Item = u32>) -> u32 {
    values.fold(sum, |s, v| s.wrapping_mul(3).wrapping_add(v))
}
/// `sum3` over little-endian 16-bit words, eight at a time so that no step waits for the last.
fn sum_words(mut sum: u32, mut bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if bytes.len() >= 128 && x86::avx2() {
        // SAFETY: the processor has what it takes.
        let (all, done) = unsafe { x86::samples::words(sum, bytes) };
        (sum, bytes) = (all, &bytes[done..]);
    }
    let mut groups = bytes.chunks_exact(16);
    for g in &mut groups {
        let mut part = 0u32;
        for (w, power) in g.chunks_exact(2).zip([2187u32, 729, 243, 81, 27, 9, 3, 1]) {
            part = part.wrapping_add(u16::from_le_bytes([w[0], w[1]]) as u32 * power);
        }
        sum = sum.wrapping_mul(6561).wrapping_add(part);
    }
    sum3(sum, groups.remainder().chunks_exact(2).map(le))
}
/// `sum3` over the first `N` channels of whole frames, eight frames at a time.
fn sum_frames<const N: usize>(mut sum: u32, mut frames: &[[i32; 2]]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if frames.len() >= 32 && x86::avx2() {
        let (some, rest) = frames.split_at(frames.len() / 16 * 16);
        // SAFETY: the processor has what it takes.
        sum = unsafe { x86::samples::sum::<N>(some, sum) };
        frames = rest;
    }
    // What a frame adds, and what the sum is multiplied by on the way.
    let value = |v: &[i32; 2]| match N {
        1 => v[0] as u32,
        _ => (v[0] as u32).wrapping_mul(3).wrapping_add(v[1] as u32),
    };
    let (step, power) = (3u32.pow(N as u32), 3u32.wrapping_pow(8 * N as u32));
    let (groups, rest) = frames.as_chunks::<8>();
    for g in groups {
        let mut part = 0u32;
        let mut weight = 1u32;
        for v in g.iter().rev() {
            part = part.wrapping_add(value(v).wrapping_mul(weight));
            weight = weight.wrapping_mul(step);
        }
        sum = sum.wrapping_mul(power).wrapping_add(part);
    }
    rest.iter().fold(sum, |s, v| s.wrapping_mul(step).wrapping_add(value(v)))
}

#[derive(Clone)]
struct Header {
    raw: [u8; 32],
    size: usize,
    index: u64,
    frames: usize,
    flags: u32,
    crc: u32,
}
/// After so many damaged places a file is taken to be at its end.
const MOST_DAMAGED: usize = 1 << 14;

/// Where the first block mark in `file` is from `from` on, or without one before `end` how far it
/// was looked for, and whether there is one.
fn mark(file: &mut File, from: u64, end: u64) -> Result<(u64, bool)> {
    let mut at = from;
    file.seek(SeekFrom::Start(from))?;
    let mut window = Vec::with_capacity(1 << 16);
    while at < end {
        // The last three bytes stay: a mark may lie across two reads.
        let kept = window.len();
        if file.take((1 << 16) - kept as u64).read_to_end(&mut window)? == 0 {
            return Ok((at + kept as u64, false));
        }
        if let Some(i) = window.windows(4).position(|w| w == b"wvpk") {
            at += i as u64;
            return Ok((at, at < end));
        }
        let done = window.len().saturating_sub(3);
        at += done as u64;
        window.drain(..done);
    }
    Ok((at, false))
}

/// Reads as much of `to` as the file has, and returns that.
fn fill(file: &mut File, to: &mut [u8]) -> std::io::Result<usize> {
    let mut len = 0;
    while len < to.len() {
        match file.read(&mut to[len..]) {
            Ok(0) => break,
            Ok(n) => len += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(len)
}

impl Header {
    /// The header at the file's position; None at the end of the audio.
    fn read(file: &mut File) -> Result<Option<Self>> {
        let mut raw = [0; 32];
        let len = fill(file, &mut raw)?;
        Self::from(&raw, len)
    }
    /// The header of which the file has `len` bytes.
    fn from(raw: &[u8; 32], len: usize) -> Result<Option<Self>> {
        let known = |n: usize| if len < n { Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)) } else { Ok(()) };
        if len == 0 {
            return Ok(None);
        }
        known(4)?;
        if &raw[..4] == b"APET" || &raw[..3] == b"TAG" {
            return Ok(None);
        }
        known(32)?;
        Self::parse(*raw).map(Some)
    }
    fn parse(raw: [u8; 32]) -> Result<Self> {
        ensure!(&raw[..4] == b"wvpk", "missing WavPack block");
        let size = le(&raw[4..8]) as usize;
        ensure!(
            (24..=16 * 1024 * 1024).contains(&size) && size % 2 == 0,
            "invalid WavPack block length"
        );
        ensure!(
            (0x402..=0x410).contains(&le(&raw[8..10])),
            "unsupported WavPack version"
        );
        let frames = le(&raw[20..24]) as usize;
        ensure!(frames <= 1_048_576, "oversized WavPack block");
        Ok(Self {
            raw,
            size: size - 24,
            index: le(&raw[16..20]) as u64 + ((raw[10] as u64) << 32),
            frames,
            flags: le(&raw[24..28]),
            crc: le(&raw[28..]),
        })
    }
    fn total(&self) -> Option<u64> {
        let total = le(&self.raw[12..16]);
        (total != u32::MAX).then_some(total as u64 + self.raw[11] as u64 * u32::MAX as u64)
    }
    fn channels(&self) -> usize {
        if self.flags & MONO != 0 {
            1
        } else {
            2
        }
    }
}

struct Block {
    h: Header,
    /// Where it starts in the file.
    start: u64,
    data: Vec<u8>,
    /// Each field's place in `data`, by number.
    fields: [(u32, u32); 64],
    /// Its DSD, where that was decoded with other blocks' and is as the checksum says.
    dsd: Option<Vec<u8>>,
}
impl Block {
    fn read(file: &mut File, start: u64) -> Result<Option<Self>> {
        match Header::read(file)? {
            Some(h) => Self::read_rest(file, h, start),
            None => Ok(None),
        }
    }
    /// The block of the header that was just read.
    fn read_rest(file: &mut File, h: Header, start: u64) -> Result<Option<Self>> {
        // The bitstream is read eight bytes at a time.
        let mut data = vec![0; h.size + words::SLACK];
        file.read_exact(&mut data[..h.size])?;
        let fields = Self::parse(&h, &data[..h.size], true)?;
        Ok(Some(Self { h, start, data, fields, dsd: None }))
    }
    /// Source format, before playback expands 8-bit PCM or unpacks DSD.
    fn format(&self) -> Result<Option<PcmFormat>> {
        let h = &self.h;
        let mut rate = RATES
            .get(((h.flags >> 23) & 15) as usize)
            .copied()
            .unwrap_or_else(|| le(self.field(39)));
        let is_dsd = h.flags & DSD != 0;
        let mut most = 1_536_000;
        if is_dsd {
            let times = dsd::multiplier(self.field(dsd::AUDIO)).context("invalid DSD rate")?;
            rate = rate.saturating_mul(times);
            // DSD1024, of either family.
            most = 6_144_000;
        }
        ensure!(
            rate != 0 && rate <= most,
            "invalid WavPack sample rate"
        );
        let (channels, mask) = match self.field(13) {
            [] if h.flags & LAST != 0 => (h.channels(), if h.channels() == 1 { 4 } else { 3 }),
            [ch, rest @ ..] if rest.len() <= 4 => (*ch as usize, le(rest)),
            [ch, _, high, rest @ ..] if rest.len() <= 4 => {
                (1 + *ch as usize + ((*high as usize & 15) << 8), le(rest))
            }
            _ => return Ok(None),
        };
        if !(1..=32).contains(&channels) {
            return Ok(None);
        }
        // Channels beyond those the mask names have no speaker: -1, as FFmpeg's WAV reader
        // gives them.
        let chmap = crate::speakers::order(mask.into(), channels);
        // DSD is counted in bytes per channel, including for the playlist's bit depth.
        let bits = if is_dsd { 8 } else { ((h.flags & 3) + 1) as u8 * 8 };
        Ok(Some(PcmFormat { rate, channels: channels as u16, bits, chmap, spdif: None }))
    }
    fn end(&self) -> u64 {
        self.start + 32 + self.h.size as u64
    }
    /// How many channels it holds the audio of.
    fn coded(&self) -> usize {
        if self.h.flags & (MONO | FALSE_STEREO) != 0 { 1 } else { 2 }
    }
    fn field(&self, id: usize) -> &[u8] {
        let (at, len) = self.fields[id];
        &self.data[at as usize..(at + len) as usize]
    }
    /// A field that is a bitstream, with the bytes that must be readable after it.
    fn bits(&self, id: usize) -> &[u8] {
        let (at, len) = self.fields[id];
        &self.data[at as usize..(at + len) as usize + words::SLACK]
    }
    /// `whole`: the header is the one that the block was written with, which its checksum counts.
    fn parse(h: &Header, data: &[u8], whole: bool) -> Result<[(u32, u32); 64]> {
        let mut fields = [(0, 0); 64];
        let mut rest = data;
        let mut checked = false;
        while !rest.is_empty() {
            let offset = data.len() - rest.len();
            let tag = take(&mut rest, 1)?[0];
            let len = le(take(&mut rest, if tag & 128 != 0 { 3 } else { 1 })?) as usize * 2;
            let size = len
                .checked_sub(((tag >> 6) & 1) as usize)
                .context("invalid metadata length")?;
            let at = data.len() - rest.len();
            let bytes = &take(&mut rest, len)?[..size];
            let id = (tag & 63) as usize;
            ensure!(id <= 14 || id >= 32, "unknown mandatory WavPack field");
            if id == 0x2f {
                if !whole {
                    checked = true;
                    continue;
                }
                let mut sum = sum_words(sum_words(u32::MAX, &h.raw), &data[..offset]);
                if size == 2 {
                    sum = (sum ^ (sum >> 16)) & 65535;
                }
                ensure!(
                    matches!(size, 2 | 4) && sum == le(bytes) && rest.is_empty(),
                    "WavPack block checksum mismatch"
                );
                checked = true;
            }
            fields[id] = (at as u32, size as u32);
        }
        ensure!(checked || h.flags & CHECKSUM == 0, "missing WavPack checksum");
        Ok(fields)
    }
}

/// A file's blocks. Each is read together with the header of the next one, and into the memory of one that
/// is done with.
struct Blocks {
    file: File,
    /// Where `file` is, if that is known.
    place: u64,
    /// What was read of the header at `next_at`.
    next: [u8; 32],
    next_len: usize,
    next_at: u64,
    spare: Vec<Vec<u8>>,
}
impl Blocks {
    fn new(file: File) -> Self {
        Self { file, place: u64::MAX, next: [0; 32], next_len: 0, next_at: u64::MAX, spare: Vec::new() }
    }
    /// For whatever else is to be read.
    fn file(&mut self) -> &mut File {
        self.place = u64::MAX;
        &mut self.file
    }
    /// `fill` from `at` on.
    fn fill(&mut self, at: u64, to: &mut [u8]) -> Result<usize> {
        let there = std::mem::replace(&mut self.place, u64::MAX) == at;
        if !there {
            self.file.seek(SeekFrom::Start(at))?;
        }
        let len = fill(&mut self.file, to)?;
        self.place = at + len as u64;
        Ok(len)
    }
    /// The block at `start`; None at the end of the audio.
    fn read(&mut self, start: u64) -> Result<Option<Block>> {
        if self.next_at != start {
            let mut raw = [0; 32];
            self.next_len = self.fill(start, &mut raw)?;
            (self.next, self.next_at) = (raw, start);
        }
        let Some(h) = Header::from(&self.next, self.next_len)? else { return Ok(None) };
        let mut data = self.spare.pop().unwrap_or_default();
        const _: () = assert!(words::SLACK <= 32);
        data.resize(h.size + 32, 0);
        let len = self.fill(start + 32, &mut data)?;
        let Some(more) = len.checked_sub(h.size) else {
            self.spare.push(data);
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        };
        self.next[..more].copy_from_slice(&data[h.size..len]);
        (self.next_len, self.next_at) = (more, start + 32 + h.size as u64);
        match Block::parse(&h, &data[..h.size], true) {
            Ok(fields) => Ok(Some(Block { h, start, data, fields, dsd: None })),
            Err(e) => {
                self.spare.push(data);
                Err(e)
            }
        }
    }
    fn done_with(&mut self, b: &mut Block) {
        self.spare.push(std::mem::take(&mut b.data));
    }
}

// Undo the predictors over a small batch at a time, all in one loop where the processor can
// (`Pass::chain`). History carries across batches, and a batch is a multiple of 8 frames, so the
// delay ring starts each one in order.
fn unpack<const N: usize>(
    words: &mut Words<'_>,
    passes: &mut [Pass],
    h: &Header,
    last: &mut Last,
    out: &mut [i32],
    stride: usize,
) -> Result<u32> {
    let mut crc = u32::MAX;
    const BATCH: usize = 2048;
    const _: () = assert!(BATCH % 8 == 0);
    let mut buffer = [[0; 2]; BATCH];
    for start in (0..h.frames).step_by(buffer.len()) {
        let len = buffer.len().min(h.frames - start);
        let batch = &mut buffer[..len];
        words.read::<N>(batch)?;
        Pass::chain::<false>(passes, batch, N, None);
        let out = &mut out[start * stride..];
        crc = finish::store::<N>(batch, crc, N == 2 && h.flags & JOINT != 0, last, out, stride, h.flags & FALSE_STEREO != 0)?;
    }
    Ok(crc)
}

/// Decodes a block of PCM into its channels' places in `out`. A hybrid one needs `rest`, its block
/// of the correction file, to be lossless.
fn decode_block(main: &Block, rest: Option<&Block>, out: &mut [i32], stride: usize) -> Result<()> {
    let h = &main.h;
    let f = h.flags;
    let n = main.coded();
    let mut fields: [&[u8]; 64] = std::array::from_fn(|i| main.field(i));
    let mut errors = [0; 2];
    if f & HYBRID != 0 && h.raw[8..10] == [2, 4] {
        // The first version had the noise shaping's state here.
        for e in &mut errors[..n] {
            *e = words::sample(&mut fields[4])?;
        }
    }
    let mut passes = Pass::parse(n, fields[2], fields[3], fields[4])?;
    let mut words = Words::new(n, fields[5], main.bits(10))?;
    let lossy = f & HYBRID != 0 && rest.is_none();
    let mut last;
    let crc = if f & HYBRID != 0 {
        let mut rate = hybrid::Rate::read(n, f, fields[6])?;
        let rest = rest
            .map(|b| {
                fields[12] = b.field(12);
                fields[44] = b.field(44);
                anyhow::Ok(hybrid::Rest {
                    words: if b.field(11).is_empty() { None } else { Some(Words::new(0, &[], b.bits(11))?) },
                    shape: if f & hybrid::SHAPED != 0 { hybrid::Shape::read(n, b.field(7), errors)? } else { Default::default() },
                })
            })
            .transpose()?;
        last = Last::new(f, lossy, &fields)?;
        let unpack = if n == 1 { hybrid::unpack::<1> } else { hybrid::unpack::<2> };
        unpack(&mut words, &mut rate, rest, &mut passes, f, h.frames, &mut last, out, stride)?
    } else {
        last = Last::new(f, lossy, &fields)?;
        let unpack = if n == 1 { unpack::<1> } else { unpack::<2> };
        unpack(&mut words, &mut passes, h, &mut last, out, stride)?
    };
    ensure!(
        crc == rest.map_or(h.crc, |b| b.h.crc),
        "WavPack PCM checksum mismatch at sample {}",
        h.index
    );
    last.check()
}

// WavPack hashes the original little-endian samples, unsigned for 8-bit WAV.
fn pcm_bytes(pcm: &[i32], bytes: usize, raw: &mut Vec<u8>) {
    // A fixed width lets the compiler pack each sample without a variable-size copy.
    match bytes {
        1 => pack_pcm::<1>(pcm, raw),
        2 => pack_pcm::<2>(pcm, raw),
        3 => pack_pcm::<3>(pcm, raw),
        4 => pack_pcm::<4>(pcm, raw),
        _ => unreachable!(),
    }
}
fn pack_pcm<const BYTES: usize>(pcm: &[i32], raw: &mut Vec<u8>) {
    raw.resize(pcm.len() * BYTES, 0);
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if BYTES == 3 && x86::avx2() {
        // SAFETY: the processor has what it takes.
        done = unsafe { x86::samples::pack_24(pcm, raw) };
    }
    for (dest, v) in raw[done * BYTES..].chunks_exact_mut(BYTES).zip(&pcm[done..]) {
        if BYTES == 1 {
            dest[0] = (v >> 24) as u8 ^ 128;
        } else {
            dest.copy_from_slice(&v.to_le_bytes()[4 - BYTES..]);
        }
    }
}

/// Eight samples of DSD that are silence.
pub const DSD_SILENCE: u8 = 0x69;

/// Decodes a block of DSD into its channels' places in `out`.
fn decode_dsd(b: &Block, out: &mut [u8], stride: usize, plain: &mut Vec<u8>) -> Result<()> {
    let h = &b.h;
    let n = b.coded();
    let whole = n == stride;
    if b.dsd.is_none() {
        plain.clear();
        plain.resize(if whole { 0 } else { h.frames * n }, 0);
        let dest = if whole { &mut out[..h.frames * n] } else { &mut plain[..] };
        let crc = dsd::read(b.field(dsd::AUDIO), dest, n)?;
        ensure!(crc == h.crc, "WavPack DSD checksum mismatch at byte {}", h.index);
    } else if let (true, Some(done)) = (whole, &b.dsd) {
        out[..h.frames * n].copy_from_slice(done);
    }
    if !whole {
        let second = if n == 2 { 1 } else { 0 };
        let plain = b.dsd.as_ref().unwrap_or(plain);
        for (out, v) in out.chunks_mut(stride).zip(plain.chunks_exact(n)) {
            out[0] = v[0];
            if h.channels() == 2 {
                out[1] = v[second];
            }
        }
    }
    Ok(())
}

/// Where a file's correction file would be: beside it, with a `c` more to its name.
pub fn correction(path: &str) -> String {
    format!("{path}{}", if path.ends_with('V') { 'C' } else { 'c' })
}

/// The correction file beside a .wv file, where there is one.
pub fn existing_correction(path: &str) -> Option<String> {
    path.to_ascii_lowercase().ends_with(".wv").then(|| correction(path)).filter(|c| crate::vfs::exists(c))
}

/// A correction file being read, along with its .wv file.
struct Correction {
    blocks: Blocks,
    /// Where its next block should be.
    pos: u64,
    /// A block that was read, for one still to come.
    held: Option<Block>,
    /// How many damaged places were met.
    damaged: usize,
}
impl Correction {
    fn open(path: &str) -> Option<Self> {
        let file = File::open(correction(path)).ok()?;
        Some(Self { blocks: Blocks::new(file), pos: 0, held: None, damaged: 0 })
    }
    /// The block that goes with the one that has the header `h`.
    fn matching(&mut self, h: &Header) -> Option<Block> {
        // Several streams' blocks have the same number: they come in order, the first and the
        // last of them marked.
        let order = |h: &Header| (h.flags & LAST != 0) as i32 - (h.flags & FIRST != 0) as i32;
        loop {
            let b = match self.held.take() {
                Some(b) => b,
                None => {
                    match self.blocks.read(self.pos) {
                        Ok(b) => b?,
                        Err(_) => {
                            // Nothing but marks: each is looked for anew.
                            self.damaged += 1;
                            if self.damaged > MOST_DAMAGED {
                                return None;
                            }
                            let found;
                            (self.pos, found) = mark(self.blocks.file(), self.pos + 4, u64::MAX).ok()?;
                            if !found {
                                return None;
                            }
                            continue;
                        }
                    }
                }
            };
            self.pos = b.end();
            if b.h.frames == 0 || b.h.index < h.index {
                continue;
            }
            let same = b.h.index == h.index && b.h.frames == h.frames;
            if same && b.h.flags == h.flags {
                return Some(b);
            }
            if !(same && order(&b.h) < order(h)) {
                self.held = Some(b);
                return None;
            }
        }
    }
    /// Goes to somewhere before the blocks with the number `index`.
    fn seek(&mut self, index: u64) -> Result<()> {
        self.held = None;
        let file = self.blocks.file();
        let (mut low, mut high) = (0, file.seek(SeekFrom::End(0))?);
        while high - low > 1 << 18 {
            let middle = low + (high - low) / 2;
            // Its first block from there on that has any audio.
            let (mut at, mut wrong) = (middle, 0);
            let found = loop {
                let (start, true) = mark(file, at, high)? else { break None };
                file.seek(SeekFrom::Start(start))?;
                match Header::read(file) {
                    Ok(Some(h)) if h.frames != 0 => break Some((start, h.index)),
                    // Nothing but marks.
                    _ if wrong >= MOST_DAMAGED => break None,
                    _ => (at, wrong) = (start + 4, wrong + 1),
                }
            };
            match found {
                Some((start, number)) if number < index => low = start,
                _ => high = middle,
            }
        }
        self.pos = low;
        Ok(())
    }
}

/// Silence for lost audio is given in pieces of at most this many frames.
const SILENCE: u64 = 65_536;

/// Damage is passed over: what was lost is silence, so that everything after it keeps its time.
pub struct Decoder {
    blocks: Blocks,
    pub fmt: PcmFormat,
    /// For floats each word holds the IEEE 754 bits, including signed zeros.
    pub data: Vec<i32>,
    pub is_float: bool,
    /// Whether the audio is DSD. It is then in `dsd`, not `data`: bytes of eight samples, the
    /// first in the highest bit, from each channel in turn. A frame is a byte from each, and
    /// `fmt.rate` counts those.
    pub is_dsd: bool,
    pub dsd: Vec<u8>,
    /// A stream's DSD on its way to `dsd`.
    plain: Vec<u8>,
    /// The file's own number for its first frame: not 0 when it was cut from a longer one.
    first: u64,
    total: Option<u64>,
    /// The frame the next block should start with, counted from `first`.
    next: u64,
    at: u64,
    /// Where in the file the next block should be.
    pos: u64,
    pending: Option<Block>,
    /// Blocks that were read ahead, to decode them with those before them.
    ahead: VecDeque<Block>,
    /// One for each thread.
    pools: Vec<dsd::Pool>,
    /// How many threads have work the next time. It grows from one, so that sound comes soon after a seek.
    busy: usize,
    skip: usize,
    /// Frames at which something was wrong since `damage` was last called.
    damaged: Vec<u64>,
    /// The frame at which a block was lost that the file has all bytes of. When nothing comes after it, it
    /// was the last one, and there is silence up to where the audio ends.
    gap: Option<u64>,
    pub(super) storage: u32,
    /// Whether the audio is lossy, but for what the correction file gives back.
    hybrid: bool,
    correction: Option<Correction>,
}

/// Read just the first audio block, without a decoder or a hybrid correction file.
/// A cut file or an unknown length needs the demuxer's duration estimate.
pub fn probe(file: &mut File) -> Option<(PcmFormat, f64)> {
    let mut at = 0;
    while at < 1 << 20 {
        let block = Block::read(file, at).ok()??;
        at = block.end();
        if block.h.frames == 0 {
            continue;
        }
        let h = &block.h;
        let total = h.total()?;
        if h.index != 0 || h.flags & FIRST == 0 || total < h.frames as u64 {
            return None;
        }
        let fmt = block.format().ok()??;
        let duration = total as f64 / fmt.rate as f64;
        return Some((fmt, duration));
    }
    None
}

impl Decoder {
    /// None for what this decoder doesn't do (unsupported sample layouts).
    pub fn open(path: &str) -> Result<Option<Self>> {
        let mut file = File::open(path)?;
        let mut magic = [0; 4];
        if file.read_exact(&mut magic).is_err() || &magic != b"wvpk" {
            return Ok(None);
        }
        let fmt = PcmFormat {
            rate: 0,
            channels: 0,
            bits: 0,
            chmap: Vec::new(),
            spdif: None,
        };
        let mut d = Self {
            blocks: Blocks::new(file),
            fmt,
            data: Vec::new(),
            is_dsd: false,
            is_float: false,
            dsd: Vec::new(),
            plain: Vec::new(),
            first: 0,
            total: None,
            next: 0,
            at: 0,
            pos: 0,
            pending: None,
            ahead: VecDeque::new(),
            pools: vec![Default::default()],
            busy: 1,
            skip: 0,
            damaged: Vec::new(),
            gap: None,
            storage: 0,
            hybrid: false,
            correction: None,
        };
        // Whatever comes first says what the file is.
        let block = loop {
            let b = d.block()?.context("no WavPack audio")?;
            if b.h.flags & FLOAT != 0 && (b.h.flags & (DSD | INT32 | 3) != 3 || b.field(8).len() != 4) {
                return Ok(None);
            }
            if b.h.frames != 0 && b.h.flags & FIRST != 0 {
                break b;
            }
        };
        let h = &block.h;
        let Some(fmt) = block.format()? else { return Ok(None) };
        d.fmt = fmt;
        d.is_dsd = h.flags & DSD != 0;
        d.is_float = h.flags & FLOAT != 0;
        d.hybrid = h.flags & HYBRID != 0 && !d.is_dsd;
        if d.hybrid {
            // One that doesn't belong to this file is as good as none.
            d.correction = Correction::open(path).and_then(|mut c| {
                let b = c.matching(h)?;
                c.held = Some(b);
                Some(c)
            });
        }
        d.storage = (h.flags & 3) + 1;
        d.fmt.bits = if d.is_dsd { 1 } else { (d.storage.max(2) * 8) as u8 };
        d.total = h.total().filter(|_| h.index == 0);
        // A first block with a number is a cut file's, unless the blocks before it were lost.
        if d.damaged.is_empty() || h.index > d.furthest() {
            d.first = h.index;
        }
        d.pending = Some(block);
        if d.total.is_none() {
            // It doesn't say how many frames it has, or was cut from a longer one.
            d.total = d.ending().ok().flatten().and_then(|n| n.checked_sub(d.first)).filter(|n| *n > 0);
        }
        Ok(Some(d))
    }
    /// The number after the last frame's, by the file's last blocks.
    fn ending(&mut self) -> Result<Option<u64>> {
        let size = self.blocks.file().len()?;
        let mut back = 1u64 << 20;
        loop {
            let from = size.saturating_sub(back);
            let (mut at, mut end) = (from, None::<u64>);
            loop {
                match self.blocks.read(at) {
                    Ok(Some(b)) => {
                        if b.h.frames > 0 {
                            end = end.max(Some(b.h.index + b.h.frames as u64));
                        }
                        at = b.end();
                    }
                    Ok(None) => break,
                    Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() != std::io::ErrorKind::UnexpectedEof) => return Err(e),
                    Err(_) => {
                        let (next, found) = mark(self.blocks.file(), at + 1, u64::MAX)?;
                        if !found {
                            break;
                        }
                        at = next;
                    }
                }
            }
            if end.is_some() || from == 0 {
                return Ok(end);
            }
            back = back.saturating_mul(4);
        }
    }
    /// How many frames lie between the first one and the end of the last block that is in the file at `path`, which this was opened
    /// from. None where that can't be told.
    pub fn ends(&self, path: &str) -> Option<u64> {
        Self::open(path).ok()??.ending().ok()??.checked_sub(self.first).filter(|n| *n > 0)
    }
    /// Use this many threads for DSD.
    pub fn spread(&mut self, threads: usize) {
        self.pools.resize_with(threads.max(1), Default::default);
    }
    pub fn duration(&self) -> Option<f64> {
        self.total.map(|n| n as f64 / self.fmt.rate as f64)
    }
    /// Whether this is what was encoded: not for hybrid files without their correction file.
    pub fn is_lossless(&self) -> bool {
        !self.hybrid || self.correction.is_some()
    }
    /// All frames of the file, when it says.
    pub fn frames(&self) -> Option<u64> {
        self.total
    }
    pub fn at(&self) -> f64 {
        self.at as f64 / self.fmt.rate as f64
    }
    /// Where damage was passed over since the last call, in seconds.
    pub fn damage(&mut self) -> Vec<f64> {
        let mut places = std::mem::take(&mut self.damaged);
        places.dedup();
        places.into_iter().map(|n| n as f64 / self.fmt.rate as f64).collect()
    }
    /// The most frames that can be missing between two blocks, which a damaged number exceeds.
    fn furthest(&self) -> u64 {
        self.total.map_or(self.fmt.rate as u64 * 600, |t| t.saturating_sub(self.next))
    }

    /// Notes damage. A file that can't be read is not damage, but an error.
    fn lost(&mut self, e: anyhow::Error) -> Result<()> {
        match e.downcast_ref::<std::io::Error>() {
            Some(io) if io.kind() != std::io::ErrorKind::UnexpectedEof => return Err(e),
            // Cut off, or its length is wrong: what comes after it tells.
            Some(_) => {}
            None => self.gap = Some(self.next),
        }
        self.damaged.push(self.next);
        Ok(())
    }
    /// The block at `pos`, which may have been read ahead.
    fn block_here(&mut self) -> Result<Option<Block>> {
        while let Some(b) = self.ahead.pop_front() {
            if b.start == self.pos {
                return Ok(Some(b));
            }
            // After damage or a seek the next block is elsewhere.
            if b.start > self.pos {
                self.ahead.clear();
            }
        }
        self.blocks.read(self.pos)
    }
    /// Decodes a block of DSD together with some that come after it, where that is faster. Whatever
    /// is wrong with any of them comes out when it is that one's turn.
    fn unpack_ahead(&mut self, b: &mut Block) {
        /// Far more than any file's blocks are, in bytes.
        const MOST: usize = 1 << 19;
        let n = b.coded();
        let lot = dsd::together(b.field(dsd::AUDIO), n);
        let together = lot * self.busy;
        self.busy = (self.busy * 2).min(self.pools.len());
        let fits = |o: &Block| o.dsd.is_none() && o.h.frames > 0 && o.h.frames * o.coded() <= MOST && o.h.flags & DSD != 0;
        if together == 1 || !fits(b) {
            return;
        }
        // One without it is an error when it is its turn.
        let Some(&mode) = b.field(dsd::AUDIO).get(1) else { return };
        let alike = |o: &Block| fits(o) && o.coded() == n && o.field(dsd::AUDIO).get(1) == Some(&mode);
        // With several streams there are others between them.
        let most = together * self.fmt.channels as usize;
        let mut found = self.ahead.iter().filter(|o| alike(o)).count();
        let mut end = self.ahead.back().map_or(b.end(), Block::end);
        while found + 1 < together && self.ahead.len() < most {
            let Ok(Some(next)) = self.blocks.read(end) else { break };
            end = next.end();
            found += alike(&next) as usize;
            self.ahead.push_back(next);
        }
        let mut blocks: Vec<&mut Block> = std::iter::once(b).chain(self.ahead.iter_mut().filter(|o| alike(o))).take(together).collect();
        crate::spread::spread(&mut self.pools, blocks.chunks_mut(lot), |pool, blocks| {
            let fields: Vec<(&[u8], usize)> = blocks.iter().map(|b| (b.field(dsd::AUDIO), b.h.frames * n)).collect();
            let done = dsd::read_together(&fields, n, pool).unwrap_or_default();
            for (b, (data, crc)) in blocks.iter_mut().zip(done) {
                b.dsd = (crc == b.h.crc).then_some(data);
            }
        });
    }
    /// The next block that is whole, wherever it is.
    fn block(&mut self) -> Result<Option<Block>> {
        loop {
            match self.block_here() {
                Ok(b) => {
                    if let Some(b) = &b {
                        self.pos = b.end();
                    }
                    return Ok(b);
                }
                Err(e) => {
                    let noted = self.damaged.len();
                    self.lost(e)?;
                    // Hours of damage, or nothing but marks: each is looked for anew.
                    if noted >= MOST_DAMAGED || !self.resync(self.pos + 4, u64::MAX)? {
                        // After the last frame it isn't audio, but a tag of some kind or padding.
                        if self.ended() {
                            self.damaged.truncate(noted);
                        }
                        return Ok(None);
                    }
                }
            }
        }
    }
    /// Whether all the frames that the file says it has were there.
    fn ended(&self) -> bool {
        self.total.is_some_and(|t| self.next >= t)
    }
    /// Moves `pos` to the first block mark from `from` on. False when there is none before `end`.
    fn resync(&mut self, from: u64, end: u64) -> Result<bool> {
        let found;
        (self.pos, found) = mark(self.blocks.file(), from, end)?;
        Ok(found)
    }

    pub fn read(&mut self) -> Result<bool> {
        loop {
            let b = match self.pending.take() {
                Some(b) => b,
                None => match (self.block()?, self.total) {
                    (Some(b), _) => b,
                    (None, Some(total)) if self.gap == Some(self.next) && self.next + (self.skip as u64) < total => {
                        self.next += std::mem::take(&mut self.skip) as u64;
                        self.silence(total - self.next);
                        self.gap = Some(self.next);
                        return Ok(true);
                    }
                    _ => return Ok(false),
                },
            };
            if b.h.frames == 0 {
                // The file goes on after what was lost, so it wasn't cut off there.
                if self.damaged.last() == Some(&self.next) {
                    self.gap = Some(self.next);
                }
                continue;
            }
            let ahead = b.h.index.checked_sub(self.first + self.next);
            let Some(ahead) = ahead.filter(|&n| n <= self.furthest()) else {
                self.damaged.push(self.next);
                continue;
            };
            // A seek into what turned out to be damaged: the silence begins where it was to go.
            let cut = (self.skip as u64).min(ahead);
            self.next += cut;
            self.skip -= cut as usize;
            let ahead = ahead - cut;
            if ahead > 0 {
                self.silence(ahead);
                self.pending = Some(b);
                return Ok(true);
            }
            // The rest of a group that began with something lost, which is no sign that the file goes on.
            if b.h.flags & FIRST == 0 && b.h.index == self.first + self.next && self.damaged.last() == Some(&self.next) {
                continue;
            }
            let start = b.start;
            match self.group(b) {
                Ok(frames) => {
                    let skip = self.skip.min(frames);
                    self.at = self.next + skip as u64;
                    self.next += frames as u64;
                    let skip = skip * self.fmt.channels as usize;
                    if self.is_dsd {
                        self.dsd.drain(..skip);
                    } else {
                        self.data.drain(..skip);
                    }
                    self.skip = 0;
                    return Ok(true);
                }
                Err(e) => {
                    self.lost(e)?;
                    // The block after it is wherever the next mark is: its length may be wrong.
                    self.resync(start + 4, u64::MAX)?;
                }
            }
        }
    }
    /// Gives silence for `lost` frames, or for the first of them, and notes them as damage.
    fn silence(&mut self, lost: u64) {
        self.damaged.push(self.next);
        let frames = lost.min(SILENCE);
        let len = frames as usize * self.fmt.channels as usize;
        self.data.clear();
        self.dsd.clear();
        if self.is_dsd {
            self.dsd.resize(len, DSD_SILENCE);
        } else {
            self.data.resize(len, 0);
        }
        self.at = self.next;
        self.next += frames;
    }
    /// Decodes a block and those with the other channels of the same time into `data` or `dsd`.
    fn group(&mut self, mut b: Block) -> Result<usize> {
        let channels = self.fmt.channels as usize;
        let frames = b.h.frames;
        ensure!(
            frames * channels <= 16 * 1024 * 1024,
            "oversized WavPack channel group"
        );
        if self.is_dsd {
            self.dsd.resize(frames * channels, 0);
        } else {
            self.data.resize(frames * channels, 0);
        }
        let mut offset = 0;
        loop {
            let h = &b.h;
            ensure!(
                h.index == self.first + self.next
                    && h.frames == frames
                    && (h.flags & FIRST != 0) == (offset == 0),
                "misaligned WavPack block"
            );
            ensure!(
                (h.flags & FLOAT != 0) == self.is_float
                    && (h.flags & HYBRID != 0) == self.hybrid
                    && (h.flags & DSD != 0) == self.is_dsd
                    && (h.flags & 3) + 1 == self.storage,
                "WavPack format changed"
            );
            ensure!(
                offset + h.channels() <= channels
                    && h.flags & (MONO | FALSE_STEREO) != (MONO | FALSE_STEREO),
                "invalid WavPack channel count"
            );
            if self.is_dsd {
                self.unpack_ahead(&mut b);
                decode_dsd(&b, &mut self.dsd[offset..], channels, &mut self.plain)?;
                if let Some(done) = b.dsd.take() {
                    // To the one that has the fewest.
                    if let Some(pool) = self.pools.iter_mut().min_by_key(|p| p.held()) {
                        pool.put(done);
                    }
                }
            } else {
                let out = &mut self.data[offset..];
                let mut rest = self.correction.as_mut().map(|c| c.matching(&b.h));
                let exact = matches!(&rest, Some(Some(rest)) if decode_block(&b, Some(rest), out, channels).is_ok());
                if !exact {
                    // Without its corrections it is still there, if only as the .wv file has it.
                    decode_block(&b, None, out, channels)?;
                    if rest.is_some() {
                        self.damaged.push(self.next);
                    }
                }
                if let (Some(Some(rest)), Some(c)) = (&mut rest, &mut self.correction) {
                    c.blocks.done_with(rest);
                }
            }
            self.blocks.done_with(&mut b);
            offset += b.h.channels();
            if b.h.flags & LAST != 0 {
                break;
            }
            // Without the others the file was cut off, as inside a block.
            b = self.block_here()?.ok_or(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?;
            self.pos = b.end();
        }
        ensure!(offset == channels, "missing WavPack channels");
        Ok(frames)
    }

    /// The first group from `from` on that starts before `end`, by its header alone.
    fn find(&mut self, from: u64, end: u64) -> Result<Option<Header>> {
        let (mut from, mut wrong) = (from, 0);
        while self.resync(from, end)? {
            let file = self.blocks.file();
            file.seek(SeekFrom::Start(self.pos))?;
            match Header::read(file) {
                Ok(Some(h))
                    if h.frames != 0
                        && h.flags & FIRST != 0
                        && h.index >= self.first
                        && self.total.is_none_or(|t| h.index - self.first < t) =>
                {
                    return Ok(Some(h));
                }
                Ok(_) => {}
                Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() != std::io::ErrorKind::UnexpectedEof) => return Err(e),
                Err(_) if wrong >= MOST_DAMAGED => break,
                Err(_) => wrong += 1,
            }
            from = self.pos + 4;
        }
        Ok(None)
    }
    /// Halves the file down to a stretch around the target, then goes from header to header.
    /// The block that holds it is decoded from its start: predictions run on inside one only.
    pub fn seek(&mut self, seconds: f64) -> Result<()> {
        let target = (seconds.max(0.0) * self.fmt.rate as f64).round() as u64;
        let (mut low, mut high) = (0, self.blocks.file().seek(SeekFrom::End(0))?);
        self.pending = None;
        self.ahead.clear();
        self.busy = 1;
        self.data.clear();
        self.dsd.clear();
        while high - low > 1 << 18 {
            let middle = low + (high - low) / 2;
            match self.find(middle, high)? {
                Some(h) if h.index - self.first <= target => low = self.pos,
                _ => high = middle,
            }
        }
        self.skip = 0;
        // Where there is nothing at the target, reading goes on from there with what comes next.
        self.next = target;
        let mut from = low;
        loop {
            let Some(h) = self.find(from, u64::MAX)? else {
                // Whatever comes after the last block there is tells whether there should be more.
                self.pos = from;
                break;
            };
            let start = h.index - self.first;
            if start + h.frames as u64 > target {
                if start <= target {
                    self.next = start;
                    self.skip = (target - start) as usize;
                }
                break;
            }
            from = self.pos + 32 + h.size as u64;
        }
        if let Some(c) = &mut self.correction {
            c.seek(self.first + self.next)?;
        }
        Ok(())
    }
}

/// The MD5 a file holds of its samples, and how they were laid out for it.
pub struct StoredMd5 {
    pub md5: [u8; 16],
    pub order: Order,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// Little-endian PCM of this many bits.
    Pcm(u8),
    Float,
    /// DSD as `Decoder::dsd` has it, which is a DFF's.
    Dff,
    /// DSD as in a DSF: blocks of 4096 bytes for each channel, zeros after the end, and the first
    /// sample in the lowest bit unless `msb`.
    Dsf { msb: bool },
}

/// None without an MD5, for a file this decoder doesn't take, and for one that is lossy. An error where it
/// may be missing because the file is damaged.
pub fn stored_md5(path: &str) -> Result<Option<StoredMd5>> {
    let mut magic = [0; 4];
    // Discs and whatever else can't be read as one file aren't WavPack.
    let Ok(mut file) = File::open(path) else { return Ok(None) };
    if file.read_exact(&mut magic).is_err() || &magic != b"wvpk" {
        ensure!(!path.to_ascii_lowercase().ends_with(".wv"), "no WavPack block at the start");
        return Ok(None);
    }
    let Some(mut d) = Decoder::open(path)? else { return Ok(None) };
    if !d.is_lossless() {
        return Ok(None);
    }
    let mut order = if d.is_dsd { Order::Dff } else if d.is_float { Order::Float } else { Order::Pcm(d.storage as u8 * 8) };
    let id = if d.is_dsd { dsd::MD5 } else { 38 };
    // It is in a block without audio, after all the others: of those the headers will do. If it isn't found
    // that way, everything is read.
    let mut wrong = None;
    // Whether that is damage for sure. Bytes that aren't a block may be a tag after the audio.
    let mut damaged = false;
    for thorough in [false, true] {
        let mut at = 0;
        let mut frames = 0;
        loop {
            file.seek(SeekFrom::Start(at))?;
            let b = if at == 0 || thorough {
                Block::read(&mut file, at)
            } else {
                match Header::read(&mut file) {
                    Ok(Some(h)) if h.frames != 0 => {
                        at += 32 + h.size as u64;
                        continue;
                    }
                    Ok(Some(h)) => Block::read_rest(&mut file, h, at),
                    Ok(None) => Ok(None),
                    Err(e) => Err(e),
                }
            };
            let b = match b {
                Ok(Some(b)) => b,
                Ok(None) => break,
                Err(_) if !thorough => break,
                Err(e) => {
                    wrong.get_or_insert(e);
                    damaged |= mark(&mut file, at, at + 1)?.1;
                    let found;
                    (at, found) = mark(&mut file, at + 4, u64::MAX)?;
                    if found { continue } else { break }
                }
            };
            // The kind of file it was, and how that held its samples.
            if let (true, 0, &[_, how, ..]) = (d.is_dsd, at, b.field(42)) {
                if how & 0x40 != 0 {
                    order = Order::Dsf { msb: how & 0x20 != 0 };
                }
            }
            if let Ok(md5) = b.field(id).try_into() {
                return Ok(Some(StoredMd5 { md5, order }));
            }
            frames = frames.max(b.h.index + b.h.frames as u64);
            at = b.end();
        }
        if thorough && wrong.is_none() && d.total.is_some_and(|t| frames < t) {
            wrong = Some(anyhow!("the file ends early"));
            damaged = true;
        }
    }
    // The encoder's settings may say that there is an MD5 where there is none and nothing is wrong.
    let Some(e) = wrong else { return Ok(None) };
    if !damaged {
        while d.read()? {}
        if d.damaged.is_empty() && d.total.is_none_or(|t| d.next >= t) {
            return Ok(None);
        }
    }
    Err(e)
}

#[cfg(test)]
mod tests;
