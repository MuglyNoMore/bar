//! Uncompressed RIFF/RF64 WAVE and AIFF/AIFF-C. A format we can't identify completely
//! goes through the usual demuxer, including compressed audio in either container.
use crate::decode::PcmFormat;
use crate::demux::{Codec, PacketDecoder, Params, Pcm, PcmKind};
use crate::vectors::vectors;
use crate::vfs::File;
use anyhow::{bail, ensure, Result};
use std::io::{BufReader, Read, Seek, SeekFrom};

/// How far into a 16-bit WAV that begins with silence a bitstream is looked for: six seconds of a CD.
const SILENCE_SEARCHED: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sample {
    U8,
    S8,
    I16Le,
    I16Be,
    I24Le,
    I24Be,
    I32Le,
    I32Be,
    F32Le,
    F32Be,
    F64Le,
    F64Be,
}

impl Sample {
    fn codec(self) -> &'static str {
        use Sample::*;
        match self {
            U8 => "pcm_u8",
            S8 => "pcm_s8",
            I16Le => "pcm_s16le",
            I16Be => "pcm_s16be",
            I24Le => "pcm_s24le",
            I24Be => "pcm_s24be",
            I32Le => "pcm_s32le",
            I32Be => "pcm_s32be",
            F32Le => "pcm_f32le",
            F32Be => "pcm_f32be",
            F64Le => "pcm_f64le",
            F64Be => "pcm_f64be",
        }
    }

    fn bytes(self) -> u16 {
        use Sample::*;
        match self {
            U8 | S8 => 1,
            I16Le | I16Be => 2,
            I24Le | I24Be => 3,
            I32Le | I32Be | F32Le | F32Be => 4,
            F64Le | F64Be => 8,
        }
    }

    /// Adds them to `out`, left-justified.
    fn unpack(self, bytes: &[u8], out: &mut Vec<i32>) {
        match self {
            Sample::I24Le => unpack24::<0>(bytes, out),
            Sample::I24Be => unpack24::<1>(bytes, out),
            _ => unpack(self, bytes, out),
        }
    }
}

vectors! {
    // The conversion is chosen once per block.
    fn unpack(sample: Sample, bytes: &[u8], out: &mut Vec<i32>) {
        use Sample::*;
        match sample {
            U8 => out.extend(bytes.iter().map(|&v| (v as i32 - 128) << 24)),
            S8 => out.extend(bytes.iter().map(|&v| (v as i32) << 24)),
            I16Le => out.extend(bytes.as_chunks::<2>().0.iter().map(|&v| (i16::from_le_bytes(v) as i32) << 16)),
            I16Be => out.extend(bytes.as_chunks::<2>().0.iter().map(|&v| (i16::from_be_bytes(v) as i32) << 16)),
            I24Le | I24Be => unreachable!("see unpack24"),
            I32Le => out.extend(bytes.as_chunks::<4>().0.iter().map(|&v| i32::from_le_bytes(v))),
            I32Be => out.extend(bytes.as_chunks::<4>().0.iter().map(|&v| i32::from_be_bytes(v))),
            F32Le => out.extend(bytes.as_chunks::<4>().0.iter().map(|&v| (f32::from_le_bytes(v) as f64 * 2147483648.0) as i32)),
            F32Be => out.extend(bytes.as_chunks::<4>().0.iter().map(|&v| (f32::from_be_bytes(v) as f64 * 2147483648.0) as i32)),
            F64Le => out.extend(bytes.as_chunks::<8>().0.iter().map(|&v| (f64::from_le_bytes(v) * 2147483648.0) as i32)),
            F64Be => out.extend(bytes.as_chunks::<8>().0.iter().map(|&v| (f64::from_be_bytes(v) * 2147483648.0) as i32)),
        }
    }
}

/// 24 bits, little-endian (0) or big-endian (1).
fn unpack24<const BIG: usize>(bytes: &[u8], out: &mut Vec<i32>) {
    let one = |&[a, b, c]: &[u8; 3]| if BIG == 0 { i32::from_le_bytes([0, a, b, c]) } else { i32::from_be_bytes([a, b, c, 0]) };
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // Eight samples at a time, as long as the 28 bytes that are read for them are there.
        let blocks = bytes.len().saturating_sub(4) / 24;
        out.reserve(bytes.len() / 3);
        // SAFETY: the processor has AVX2, there is room for eight samples for each block, and it writes them all.
        unsafe {
            wide24::<BIG>(bytes, blocks, out.as_mut_ptr().add(out.len()));
            out.set_len(out.len() + blocks * 8);
        }
        out.extend(bytes[blocks * 24..].as_chunks::<3>().0.iter().map(one));
        return;
    }
    out.extend(bytes.as_chunks::<3>().0.iter().map(one));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wide24<const BIG: usize>(bytes: &[u8], blocks: usize, out: *mut i32) {
    use std::arch::x86_64::*;
    debug_assert!(blocks * 24 + 4 <= bytes.len().max(4));
    let order = if BIG == 0 {
        _mm256_setr_epi8(-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11)
    } else {
        _mm256_setr_epi8(-1, 2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1, 2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9)
    };
    for i in 0..blocks {
        let from = bytes.as_ptr().add(i * 24);
        let both = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(from.cast())), _mm_loadu_si128(from.add(12).cast()));
        _mm256_storeu_si256(out.add(i * 8).cast(), _mm256_shuffle_epi8(both, order));
    }
}

/// PCM from any container's packets. Whole numbers come out as from every `PacketDecoder`. Floats stay as they are, for a filter
/// to come first: 32 bits in one word of `out`, 64 in two (`words`), as they lie in memory.
pub struct Unpacker {
    fmt: PcmFormat,
    how: How,
    stride: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    Usual(Sample),
    Float { bytes: usize, big: bool },
    /// Kinds that hardly any file has.
    Other(Pcm),
}

impl Unpacker {
    pub fn new(p: &Params) -> Result<Self> {
        let Some(Codec::Pcm(pcm)) = p.codec else { bail!("no PCM") };
        let (bytes, channels) = (usize::from(pcm.bits / 8), usize::from(p.channels));
        ensure!((1..=64).contains(&channels) && (1..=1_536_000).contains(&p.rate), "PCM with {channels} channels at {} Hz", p.rate);
        let how = match (pcm.kind, pcm.bits, pcm.big) {
            (PcmKind::Unsigned, 8, _) => How::Usual(Sample::U8),
            (PcmKind::Signed, 8, _) => How::Usual(Sample::S8),
            (PcmKind::Signed, 16, big) => How::Usual(if big { Sample::I16Be } else { Sample::I16Le }),
            (PcmKind::Signed, 24, big) => How::Usual(if big { Sample::I24Be } else { Sample::I24Le }),
            (PcmKind::Signed, 32, big) => How::Usual(if big { Sample::I32Be } else { Sample::I32Le }),
            (PcmKind::Float, 32 | 64, big) => How::Float { bytes, big },
            (PcmKind::Signed, 64, _) | (PcmKind::Unsigned, 16 | 24 | 32 | 64, _) => How::Other(pcm),
            _ => bail!("PCM of {} bits", pcm.bits),
        };
        let chmap = if p.order.len() == channels { p.order.clone() } else { crate::speakers::order(p.mask, channels) };
        let fmt = PcmFormat { rate: p.rate, channels: p.channels, bits: pcm.bits.clamp(16, 32), chmap, spdif: None };
        Ok(Unpacker { fmt, how, stride: bytes * channels })
    }
}

impl PacketDecoder for Unpacker {
    fn new(p: &Params) -> Result<Self> {
        Self::new(p)
    }

    fn format(&self) -> Option<PcmFormat> {
        Some(self.fmt.clone())
    }

    fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let frames = packet.len() / self.stride;
        ensure!(frames > 0, "a packet with less than one sample");
        let bytes = &packet[..frames * self.stride];
        let word = |b: [u8; 4], big: bool| if big { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) };
        match self.how {
            How::Usual(sample) => sample.unpack(bytes, out),
            How::Float { bytes: 4, big } => out.extend(bytes.as_chunks::<4>().0.iter().map(|b| word(*b, big))),
            How::Float { big, .. } => out.extend(bytes.as_chunks::<8>().0.iter().flat_map(|b| {
                let bits = if big { u64::from_be_bytes(*b) } else { u64::from_le_bytes(*b) }.to_ne_bytes();
                [i32::from_ne_bytes(*bits.first_chunk().unwrap()), i32::from_ne_bytes(*bits.last_chunk().unwrap())]
            })),
            How::Other(Pcm { bits, kind, big }) => out.extend(bytes.chunks_exact(usize::from(bits / 8)).map(|b| {
                // The four highest bytes of a sample.
                let v = (0..4).fold(0u32, |v, i| v << 8 | u32::from(b.get(if big { i } else { b.len().wrapping_sub(1 + i) }).copied().unwrap_or(0)));
                (v ^ if kind == PcmKind::Unsigned { 1 << 31 } else { 0 }) as i32
            })),
        }
        Ok(frames)
    }

    fn reset(&mut self) {}

    fn float_bits(&self) -> Option<u8> {
        if let How::Float { bytes, .. } = self.how { Some(8 * bytes as u8) } else { None }
    }
}

struct Format {
    sample: Sample,
    channels: u16,
    rate: u32,
    /// Those that count of a sample: 20 of 24, say.
    bits: u16,
    mask: u32,
}

fn wave(b: &[u8]) -> Option<Format> {
    use Sample::*;
    b.get(..16)?;
    let word = |i| u16::from_le_bytes([b[i], b[i + 1]]);
    let (mut tag, channels, mut bits) = (word(0), word(2), word(14));
    let size = bits.div_ceil(8);
    let rate = u32::from_le_bytes(b[4..8].try_into().ok()?);
    let mut mask = 0u32;
    if tag == 0xfffe {
        if b.len() < 40
            || word(16) < 22
            || word(18) > bits
            || b[26..40] != [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]
        {
            return None;
        }
        mask = u32::from_le_bytes(b[20..24].try_into().ok()?);
        if mask.count_ones() != u32::from(channels) {
            // Speakers for other channels than there are.
            mask = 0;
        }
        tag = word(24);
        if word(18) != 0 && tag == 1 {
            bits = word(18);
        }
    } else if b.len() > 16 && (b.len() < 18 || word(16) != 0) {
        return None;
    }
    // Fewer bits than fit are the upper ones.
    let sample = match (tag, size) {
        (1, 1) => U8,
        (1, 2) => I16Le,
        (1, 3) => I24Le,
        (1, 4) => I32Le,
        (3, 4) if bits == 32 => F32Le,
        (3, 8) if bits == 64 => F64Le,
        _ => return None,
    };
    if word(12) != channels.checked_mul(size)? {
        return None;
    }
    Some(Format { sample, channels, rate, bits, mask })
}

fn aiff(b: &[u8], compressed: bool) -> Option<(Format, u64)> {
    use Sample::*;
    b.get(..18)?;
    let channels = u16::from_be_bytes([b[0], b[1]]);
    let frames = u32::from_be_bytes(b[2..6].try_into().ok()?);
    let bits = u16::from_be_bytes([b[6], b[7]]);
    // Positive 80-bit extended, with an explicit integer bit. Accept integral rates.
    let exponent = u16::from_be_bytes([b[8], b[9]]).checked_sub(16383)?;
    let fraction = u64::from_be_bytes(b[10..18].try_into().ok()?);
    if exponent > 30 || fraction >> 63 != 1 || fraction.trailing_zeros() < u32::from(63 - exponent) {
        return None;
    }
    let rate = (fraction >> (63 - exponent)) as u32;
    let code = if compressed { b.get(18..22)? } else { b"NONE" };
    let sample = match (code, bits) {
        (b"NONE" | b"twos", 1..=8) => S8,
        (b"NONE" | b"twos", 9..=16) => I16Be,
        (b"NONE" | b"twos", 17..=24) => I24Be,
        (b"NONE" | b"twos", 25..=32) => I32Be,
        (b"sowt", 16) => I16Le,
        (b"fl32" | b"FL32", 32) => F32Be,
        (b"fl64" | b"FL64", 64) => F64Be,
        _ => return None,
    };
    Some((Format { sample, channels, rate, bits, mask: 0 }, frames.into()))
}

type Tags = Vec<(String, String)>;

fn text(bytes: &[u8]) -> Option<String> {
    Some(std::str::from_utf8(bytes.split(|&b| b == 0).next()?).ok()?.to_owned())
}

fn info(mut b: &[u8], tags: &mut Tags) -> Option<()> {
    b = b.strip_prefix(b"INFO")?;
    while !b.is_empty() {
        let key = b.first_chunk()?;
        let key = match crate::demux::names::riff(key) {
            Some(name) => name,
            None => std::str::from_utf8(key).ok()?,
        };
        let len = u32::from_le_bytes(b.get(4..8)?.try_into().ok()?) as usize;
        b = &b[8..];
        tags.push((key.to_ascii_lowercase(), text(b.get(..len)?)?));
        b = b.get(len + (len & 1)..)?;
    }
    Some(())
}

pub struct Reader {
    file: File,
    pub fmt: PcmFormat,
    pub tags: Tags,
    pub bits: u8,
    sample: Sample,
    start: u64,
    stride: u64,
    frames: u64,
    /// How many there should be: more where the file was cut off.
    declared: u64,
    next: u64,
    at: f64,
    bytes: Vec<u8>,
    pub data: Vec<i32>,
}

impl Reader {
    /// Read the file through Barfoo's local/share abstraction. Probe all chunks for tags,
    /// even those after the sound. Playback can ignore metadata that needs another reader.
    /// `dts`: only a WAV whose PCM is a DTS stream, which is left alone otherwise.
    /// Many files have wrong sizes in their headers, or were cut off: they are read by what they hold.
    fn open(path: &str, probe: bool, dts: bool) -> Option<Self> {
        let ext = path.rsplit_once('.')?.1;
        if !["wav", "wave", "aif", "aiff", "aifc"].iter().any(|e| ext.eq_ignore_ascii_case(e)) && !(dts && ext.eq_ignore_ascii_case("dts")) {
            return None;
        }
        let file = File::open(path).ok()?;
        let size = file.len().ok()?;
        let mut f = BufReader::new(file);
        let mut head = [0; 12];
        f.read_exact(&mut head).ok()?;
        let wav = match (&head[..4], &head[8..]) {
            (b"RIFF" | b"RF64" | b"BW64", b"WAVE") => true,
            (b"FORM", b"AIFF" | b"AIFC") => false,
            _ => return None,
        };
        let extended = matches!(&head[..4], b"RF64" | b"BW64");
        let compressed = &head[8..] == b"AIFC";
        let mut tags = Vec::new();
        let (mut format, mut sound, mut frames, mut large) = (None, None, None, None);
        // How long the sound says it is where the file ends before that.
        let mut cut = None;
        let mut at = 12u64;
        let mut budget = 1024 * 1024u64;
        let mut b = [0; 40];
        while at + 8 <= size {
            budget = budget.checked_sub(8)?;
            f.read_exact(&mut b[..8]).ok()?;
            let id: [u8; 4] = b[..4].try_into().ok()?;
            let n = b[4..8].try_into().ok()?;
            let mut len = if wav { u32::from_le_bytes(n) } else { u32::from_be_bytes(n) } as u64;
            let start = at + 8;
            let is_sound = matches!((wav, &id), (true, b"data") | (false, b"SSND"));
            if wav && is_sound {
                // Without a length: as far as the file goes.
                len = match len {
                    0xffff_ffff => large.unwrap_or(u64::MAX),
                    0 => u64::MAX,
                    len => len,
                };
            }
            let mut end = start.saturating_add(len);
            if end > size {
                // Only the sound may be cut off. Behind it anything may follow.
                if !is_sound {
                    if sound.is_none() || format.is_none() {
                        return None;
                    }
                    break;
                }
                // Programs that write to a pipe leave such numbers there.
                if sound.is_none() && !matches!(len, 0x7fff_0000..=0x8000_ffff | 0xffff_0000..=0xffff_ffff | u64::MAX) {
                    cut = Some(len);
                }
                (end, len) = (size, size - start);
            }
            let mut taken = 0;
            match (wav, &id) {
                (true, b"ds64") if extended && len >= 28 && large.is_none() => {
                    f.read_exact(&mut b[..16]).ok()?;
                    large = Some(u64::from_le_bytes(b[8..16].try_into().ok()?));
                    taken = 16;
                }
                (true, b"fmt ") if len >= 16 && format.is_none() => {
                    taken = len.min(40);
                    f.read_exact(&mut b[..taken as usize]).ok()?;
                    format = Some(wave(&b[..taken as usize])?);
                }
                (false, b"COMM") if len >= 18 && format.is_none() => {
                    taken = len.min(22);
                    f.read_exact(&mut b[..taken as usize]).ok()?;
                    let (fmt, count) = aiff(&b[..taken as usize], compressed)?;
                    format = Some(fmt);
                    frames = Some(count);
                }
                (true, b"data") if sound.is_none() => sound = Some((start, len)),
                (false, b"SSND") if len >= 8 && sound.is_none() => {
                    f.read_exact(&mut b[..8]).ok()?;
                    taken = 8;
                    let skip = 8 + u64::from(u32::from_be_bytes(b[..4].try_into().ok()?));
                    sound = Some((start + skip, len.checked_sub(skip)?));
                }
                // Of what comes twice the first counts.
                (true, b"data") | (false, b"SSND") if sound.is_some() => {}
                (true, b"fmt ") | (false, b"COMM") if format.is_some() => {}
                (true, b"data" | b"fmt " | b"ds64") | (false, b"COMM" | b"SSND" | b"CHAN") => return None,
                (true, b"LIST") | (false, b"NAME" | b"AUTH" | b"ANNO" | b"(c) ") if probe => {
                    budget = budget.checked_sub(len)?;
                    let mut value = vec![0; len as usize];
                    f.read_exact(&mut value).ok()?;
                    taken = len;
                    if wav {
                        info(&value, &mut tags)?;
                    } else {
                        let key = match &id {
                            b"NAME" => "title",
                            b"AUTH" => "author",
                            b"ANNO" => "comment",
                            _ => "copyright",
                        };
                        tags.push((key.into(), text(&value)?));
                    }
                }
                // Unknown chunks may hold tags or artwork (e.g. ID3 or Broadcast Wave).
                (_, b"JUNK" | b"PAD " | b"FLLR") | (true, b"fact") | (false, b"FVER") => {}
                // What isn't a chunk's name is something else behind the last one.
                _ if sound.is_some() && format.is_some() && !id.iter().all(|c| (b' '..=b'~').contains(c)) => break,
                _ if probe => return None,
                _ => {}
            }
            at = end.checked_add(len & 1)?;
            if at < size {
                f.seek_relative(i64::try_from(at - start - taken).ok()?).ok()?;
            }
        }
        let (start, mut len) = sound?;
        let Format { sample, channels, rate, bits, mask } = format?;
        if !(1..=64).contains(&channels) || !(1..=1_536_000).contains(&rate) {
            return None;
        }
        let stride = u64::from(channels * sample.bytes());
        len = frames.filter(|n| *n > 0).unwrap_or(u64::MAX).min(len / stride) * stride;
        if len == 0 {
            return None;
        }
        let declared = cut.map_or(0, |all| frames.unwrap_or(all / stride)).max(len / stride);
        let chmap = crate::speakers::order(mask.into(), channels as usize);
        let fmt = PcmFormat { channels, rate, bits: (8 * sample.bytes()).clamp(16, 32) as u8, chmap, spdif: None };
        let mut file = f.into_inner();
        let check_bursts = wav && matches!(sample, Sample::I16Le);
        if dts && !(check_bursts && channels == 2) {
            return None;
        }
        if !probe || check_bursts {
            file.seek(SeekFrom::Start(start)).ok()?;
        }
        // IEC 61937 bursts and DTS (CD rips) can masquerade as ordinary WAV PCM. Leave them to the
        // bitstream demuxer. Keep the first block for playback instead of reading it twice.
        let mut bytes = Vec::new();
        if check_bursts {
            bytes.resize((len / stride).min(65536 / stride) as usize * stride as usize, 0);
            file.read_exact(&mut bytes).ok()?;
            // They may follow silence: look on until there is enough else to hold a DTS frame (16 KB at most).
            let first = bytes.len();
            let mut silent = 0;
            loop {
                silent += bytes[silent..].iter().take_while(|b| **b == 0).count();
                let more = (len - bytes.len() as u64).min(65536) as usize;
                if bytes.len() - silent >= 32768 || bytes.len() >= SILENCE_SEARCHED || more == 0 {
                    break;
                }
                let at = bytes.len();
                bytes.resize(at + more, 0);
                file.read_exact(&mut bytes[at..]).ok()?;
            }
            if bytes.windows(4).any(|v| v == [0x72, 0xf8, 0x1f, 0x4e]) {
                return None;
            }
            if if dts { crate::decode::dts_in_pcm(&bytes).is_none() } else { crate::decode::dts_sync(&bytes).is_some() } {
                return None;
            }
            if bytes.len() > first {
                bytes.truncate(first);
                file.seek(SeekFrom::Start(start + first as u64)).ok()?;
            }
        }
        Some(Self {
            file,
            fmt,
            tags,
            bits: bits as u8,
            sample,
            start,
            stride,
            frames: len / stride,
            declared,
            next: 0,
            at: 0.0,
            bytes,
            data: Vec::new(),
        })
    }

    pub fn probe(path: &str) -> Option<Self> {
        Self::open(path, true, false)
    }

    pub fn playback(path: &str) -> Option<Self> {
        Self::open(path, false, false)
    }

    /// One whose PCM is a DTS stream, and only that.
    pub fn with_dts(path: &str) -> Option<Self> {
        Self::open(path, false, true)
    }

    pub fn float_bits(&self) -> Option<u8> {
        match self.sample {
            Sample::F32Le | Sample::F32Be => Some(32),
            Sample::F64Le | Sample::F64Be => Some(64),
            _ => None,
        }
    }

    // Keep floating-point samples intact until after filtering, including
    // values above full scale. The next read replaces the whole byte buffer.
    pub fn filtered(&mut self, r: &mut crate::decode::Resampler) -> Result<Vec<i32>> {
        let big = matches!(self.sample, Sample::F32Be | Sample::F64Be);
        if big != cfg!(target_endian = "big") {
            for value in self.bytes.chunks_exact_mut(self.bits as usize / 8) {
                value.reverse();
            }
        }
        r.run_float(&self.bytes, self.bits)
    }

    pub fn unpack(&mut self) {
        self.data.clear();
        self.sample.unpack(&self.bytes, &mut self.data);
    }

    /// As `unpack`, but floats are made `gain` times as loud before they become whole numbers.
    pub fn unpack_by(&mut self, gain: f64) {
        let one = |v: f64| (v * gain * 2147483648.0) as i32;
        let (bytes, data) = (&self.bytes[..], &mut self.data);
        data.clear();
        match self.sample {
            Sample::F32Le => data.extend(bytes.as_chunks::<4>().0.iter().map(|&v| one(f32::from_le_bytes(v).into()))),
            Sample::F32Be => data.extend(bytes.as_chunks::<4>().0.iter().map(|&v| one(f32::from_be_bytes(v).into()))),
            Sample::F64Le => data.extend(bytes.as_chunks::<8>().0.iter().map(|&v| one(f64::from_le_bytes(v)))),
            Sample::F64Be => data.extend(bytes.as_chunks::<8>().0.iter().map(|&v| one(f64::from_be_bytes(v)))),
            other => other.unpack(bytes, data),
        }
    }

    pub fn codec(&self) -> &'static str {
        self.sample.codec()
    }
    pub fn duration(&self) -> f64 {
        self.frames as f64 / self.fmt.rate as f64
    }
    /// How long it should be: longer than `duration` where it was cut off.
    pub fn declared(&self) -> f64 {
        self.declared as f64 / self.fmt.rate as f64
    }
    pub fn at(&self) -> f64 {
        self.at
    }

    pub fn read(&mut self) -> Result<bool> {
        if self.next == self.frames {
            return Ok(false);
        }
        if self.next != 0 || self.bytes.is_empty() {
            let count = (self.frames - self.next).min(65536 / self.stride);
            self.bytes.resize((count * self.stride) as usize, 0);
            self.file.read_exact(&mut self.bytes)?;
        }
        self.at = self.next as f64 / self.fmt.rate as f64;
        self.next += self.bytes.len() as u64 / self.stride;
        Ok(true)
    }

    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let frame = ((secs.max(0.0) * self.fmt.rate as f64).round() as u64).min(self.frames);
        self.file.seek(SeekFrom::Start(self.start + frame * self.stride))?;
        self.bytes.clear();
        self.next = frame;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_of_24_bits_by_all_ways() {
        for n in 0..70usize {
            let bytes: Vec<u8> = (0..3 * n + n % 3).map(|i| (i * 89 >> 2) as u8).collect();
            let want = |big: bool| -> Vec<i32> {
                std::iter::once(7).chain(bytes.chunks_exact(3).map(|b| if big { i32::from_be_bytes([b[0], b[1], b[2], 0]) } else { i32::from_le_bytes([0, b[0], b[1], b[2]]) })).collect()
            };
            for (sample, big) in [(Sample::I24Le, false), (Sample::I24Be, true)] {
                let mut out = vec![7];
                sample.unpack(&bytes, &mut out);
                assert_eq!(out, want(big));
            }
        }
    }

    #[test]
    fn packets_of_all_kinds() {
        let values = [0.0f64, 0.5, -1.0, 0.25, -0.125, 0.75];
        for bits in [8u8, 16, 24, 32, 64] {
            for kind in [PcmKind::Signed, PcmKind::Unsigned, PcmKind::Float] {
                for big in [false, true] {
                    let mut packet: Vec<u8> = values.iter().flat_map(|v| {
                        let whole = ((v * 2f64.powi(63)) as i64) >> (64 - bits as u32);
                        let mut b = match kind {
                            PcmKind::Float if bits == 32 => (*v as f32).to_le_bytes().to_vec(),
                            PcmKind::Float => v.to_le_bytes().to_vec(),
                            PcmKind::Signed => whole.to_le_bytes()[..usize::from(bits / 8)].to_vec(),
                            PcmKind::Unsigned => (whole as u64 ^ 1 << (bits - 1)).to_le_bytes()[..usize::from(bits / 8)].to_vec(),
                        };
                        if big { b.reverse() }
                        b
                    }).collect();
                    // Half a sample more, which is left out.
                    packet.push(1);
                    let p = Params { codec: Some(Codec::Pcm(Pcm { bits, kind, big })), rate: 48000, channels: 3, mask: 7, ..Default::default() };
                    let Ok(mut u) = Unpacker::new(&p) else {
                        assert!(kind == PcmKind::Float && bits < 32);
                        continue;
                    };
                    let mut out = vec![9];
                    assert_eq!(u.decode(&packet, &mut out).unwrap(), 2);
                    assert_eq!(u.fmt.bits, bits.clamp(16, 32));
                    let got: Vec<f64> = match u.float_bits() {
                        Some(32) => out[1..].iter().map(|v| f32::from_bits(*v as u32).into()).collect(),
                        Some(_) => out[1..].as_chunks::<2>().0.iter().map(|[a, b]| f64::from_ne_bytes([a.to_ne_bytes(), b.to_ne_bytes()].concat().try_into().unwrap())).collect(),
                        None => out[1..].iter().map(|v| f64::from(*v) / 2147483648.0).collect(),
                    };
                    assert_eq!((out[0], &got[..]), (9, &values[..]), "{p:?}");
                    assert!(u.decode(&packet[..1], &mut out).is_err());
                }
            }
        }
    }
}
