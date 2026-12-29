//! Uncompressed RIFF/RF64 WAVE and AIFF/AIFF-C. A format we can't identify completely
//! goes through the usual demuxer, including compressed audio in either container.
use crate::decode::PcmFormat;
use crate::vfs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

/// How far into a 16-bit WAV that begins with silence a bitstream is looked for: six seconds of a CD.
const SILENCE_SEARCHED: usize = 1 << 20;

#[derive(Clone, Copy)]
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

    // Choose the conversion once per block. The decoder takes interleaved, left-justified i32.
    fn unpack(self, bytes: &[u8]) -> Vec<i32> {
        use Sample::*;
        match self {
            U8 => bytes.iter().map(|&v| (v as i32 - 128) << 24).collect(),
            S8 => bytes.iter().map(|&v| (v as i32) << 24).collect(),
            I16Le => bytes.as_chunks::<2>().0.iter().map(|&v| (i16::from_le_bytes(v) as i32) << 16).collect(),
            I16Be => bytes.as_chunks::<2>().0.iter().map(|&v| (i16::from_be_bytes(v) as i32) << 16).collect(),
            I24Le => bytes.as_chunks::<3>().0.iter().map(|&[a, b, c]| i32::from_le_bytes([0, a, b, c])).collect(),
            I24Be => bytes.as_chunks::<3>().0.iter().map(|&[a, b, c]| i32::from_be_bytes([a, b, c, 0])).collect(),
            I32Le => bytes.as_chunks::<4>().0.iter().map(|&v| i32::from_le_bytes(v)).collect(),
            I32Be => bytes.as_chunks::<4>().0.iter().map(|&v| i32::from_be_bytes(v)).collect(),
            F32Le => bytes.as_chunks::<4>().0.iter().map(|&v| (f32::from_le_bytes(v) as f64 * 2147483648.0) as i32).collect(),
            F32Be => bytes.as_chunks::<4>().0.iter().map(|&v| (f32::from_be_bytes(v) as f64 * 2147483648.0) as i32).collect(),
            F64Le => bytes.as_chunks::<8>().0.iter().map(|&v| (f64::from_le_bytes(v) * 2147483648.0) as i32).collect(),
            F64Be => bytes.as_chunks::<8>().0.iter().map(|&v| (f64::from_be_bytes(v) * 2147483648.0) as i32).collect(),
        }
    }
}

/// Both DVD readers have already expanded 20-bit samples to 24 bits.
pub(crate) fn dvd(bytes: &[u8], bits: u8) -> Vec<i32> {
    let sample = if bits == 16 { Sample::I16Be } else { Sample::I24Be };
    sample.unpack(bytes)
}

struct Format {
    sample: Sample,
    channels: u16,
    rate: u32,
    bits: u16,
    mask: u32,
}

fn wave(b: &[u8]) -> Option<Format> {
    use Sample::*;
    b.get(..16)?;
    let word = |i| u16::from_le_bytes([b[i], b[i + 1]]);
    let (mut tag, channels, bits) = (word(0), word(2), word(14));
    let rate = u32::from_le_bytes(b[4..8].try_into().ok()?);
    let mut mask = 0u32;
    if tag == 0xfffe {
        if b.len() < 40
            || word(16) != 22
            || (word(18) != 0 && word(18) != bits)
            || b[26..40] != [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]
        {
            return None;
        }
        mask = u32::from_le_bytes(b[20..24].try_into().ok()?);
        if mask != 0 && mask.count_ones() != u32::from(channels) {
            return None;
        }
        tag = word(24);
    } else if b.len() > 16 && (b.len() < 18 || word(16) != 0) {
        return None;
    }
    let sample = match (tag, bits) {
        (1, 8) => U8,
        (1, 16) => I16Le,
        (1, 24) => I24Le,
        (1, 32) => I32Le,
        (3, 32) => F32Le,
        (3, 64) => F64Le,
        _ => return None,
    };
    if word(12) != channels.checked_mul(bits / 8)? {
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
        (b"NONE" | b"twos", 8) => S8,
        (b"NONE" | b"twos", 16) => I16Be,
        (b"NONE" | b"twos", 24) => I24Be,
        (b"NONE" | b"twos", 32) => I32Be,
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
        let key = match b.get(..4)? {
            b"IART" => "artist",
            b"ICMT" => "comment",
            b"ICOP" => "copyright",
            b"ICRD" => "date",
            b"IGNR" => "genre",
            b"ILNG" => "language",
            b"INAM" => "title",
            b"IPRD" => "album",
            b"IPRT" | b"ITRK" => "track",
            b"ISFT" => "encoder",
            b"ISMP" => "timecode",
            b"ITCH" => "encoded_by",
            id => std::str::from_utf8(id).ok()?,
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
    next: u64,
    at: f64,
    bytes: Vec<u8>,
    pub data: Vec<i32>,
}

impl Reader {
    /// Read the file through Barfoo's local/share abstraction. Probe all chunks for tags,
    /// even those after the sound. Playback can ignore metadata that needs another reader.
    fn open(path: &str, probe: bool) -> Option<Self> {
        let ext = path.rsplit_once('.')?.1;
        if !["wav", "wave", "aif", "aiff", "aifc"].iter().any(|e| ext.eq_ignore_ascii_case(e)) {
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
        let length = head[4..8].try_into().ok()?;
        let declared = if wav { u32::from_le_bytes(length) } else { u32::from_be_bytes(length) };
        if !extended && u64::from(declared) + 8 != size {
            return None;
        }
        let compressed = &head[8..] == b"AIFC";
        let mut tags = Vec::new();
        let (mut format, mut sound, mut frames, mut large) = (None, None, None, None);
        let mut at = 12u64;
        let mut budget = 1024 * 1024u64;
        let mut b = [0; 40];
        while at < size {
            budget = budget.checked_sub(8)?;
            f.read_exact(&mut b[..8]).ok()?;
            let id: [u8; 4] = b[..4].try_into().ok()?;
            let n = b[4..8].try_into().ok()?;
            let mut len = if wav { u32::from_le_bytes(n) } else { u32::from_be_bytes(n) } as u64;
            if wav && &id == b"data" && len == u32::MAX as u64 {
                len = large?;
            }
            let start = at.checked_add(8)?;
            let end = start.checked_add(len)?;
            if end > size {
                return None;
            }
            let mut taken = 0;
            match (wav, &id) {
                (true, b"ds64") if extended && len >= 28 && large.is_none() => {
                    f.read_exact(&mut b[..16]).ok()?;
                    if u64::from_le_bytes(b[..8].try_into().ok()?).checked_add(8)? != size {
                        return None;
                    }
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
                _ if probe => return None,
                _ => {}
            }
            at = end.checked_add(len & 1)?;
            if at < size {
                f.seek_relative(i64::try_from(at - start - taken).ok()?).ok()?;
            }
        }
        let (start, len) = sound?;
        let Format { sample, channels, rate, bits, mask } = format?;
        if !(1..=64).contains(&channels) || !(1..=1_536_000).contains(&rate) {
            return None;
        }
        let stride = u64::from(channels * (bits / 8));
        if len == 0 || len % stride != 0 || frames.is_some_and(|n| n != len / stride) {
            return None;
        }
        let chmap = if mask == 0 { vec![-1; channels as usize] } else { (0..32).filter(|i| mask & (1 << i) != 0).collect() };
        let fmt = PcmFormat { channels, rate, bits: bits.clamp(16, 32) as u8, chmap, spdif: None };
        let mut file = f.into_inner();
        let check_bursts = wav && matches!(sample, Sample::I16Le);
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
            if bytes.windows(4).any(|v| v == [0x72, 0xf8, 0x1f, 0x4e]) || crate::decode::dts_sync(&bytes).is_some() {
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
            next: 0,
            at: 0.0,
            bytes,
            data: Vec::new(),
        })
    }

    pub fn probe(path: &str) -> Option<Self> {
        Self::open(path, true)
    }

    pub fn playback(path: &str) -> Option<Self> {
        Self::open(path, false)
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
    pub fn filtered(&mut self, r: &mut crate::decode::Resampler) -> anyhow::Result<Vec<i32>> {
        let big = matches!(self.sample, Sample::F32Be | Sample::F64Be);
        if big != cfg!(target_endian = "big") {
            for value in self.bytes.chunks_exact_mut(self.bits as usize / 8) {
                value.reverse();
            }
        }
        r.run_float(&self.bytes, self.bits)
    }

    pub fn unpack(&mut self) {
        self.data = self.sample.unpack(&self.bytes);
    }

    pub fn codec(&self) -> &'static str {
        self.sample.codec()
    }
    pub fn duration(&self) -> f64 {
        self.frames as f64 / self.fmt.rate as f64
    }
    pub fn at(&self) -> f64 {
        self.at
    }

    pub fn read(&mut self) -> anyhow::Result<bool> {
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

    pub fn seek(&mut self, secs: f64) -> anyhow::Result<()> {
        let frame = ((secs.max(0.0) * self.fmt.rate as f64).round() as u64).min(self.frames);
        self.file.seek(SeekFrom::Start(self.start + frame * self.stride))?;
        self.bytes.clear();
        self.next = frame;
        Ok(())
    }
}
