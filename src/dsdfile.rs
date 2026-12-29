//! DSF and DSDIFF input for playback and lossless conversion. Rates and positions
//! count bytes per channel (eight DSD samples), as in the conversion filters.
use crate::{dsdpcm::Layout, vfs::File};
use anyhow::{ensure, Result};
use std::io::{BufReader, Read, Seek, SeekFrom};

const BLOCK: u64 = 4096;
const FPS: u64 = crate::sacd::FRAMES_PER_SEC as u64;

pub fn candidate(path: &str) -> bool {
    path.rsplit_once('.').is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("dsf") || ext.eq_ignore_ascii_case("dff"))
}

pub struct Reader {
    file: BufReader<File>,
    pub rate: u32,
    pub chmap: Vec<i32>,
    pub layout: Layout,
    start: u64,
    length: u64,
    next: u64,
    dst: Option<Frames>,
    tags: Tags,
}

// Playback never needs to open a tag. Unknown chunks may contain metadata
// from other schemes, so let the fallback demuxer handle those probes.
enum Tags {
    None,
    Id3(u64, u64),
    Unsupported,
}

struct Frames {
    end: u64,
    index: Option<u64>,
    // Chunk header offsets discovered during sequential playback or an unindexed seek.
    offsets: Vec<u64>,
}

fn chunk(file: &mut BufReader<File>, limit: u64) -> Result<([u8; 4], u64, u64)> {
    let mut b = [0; 12];
    file.read_exact(&mut b)?;
    let start = file.stream_position()?;
    let len = u64::from_be_bytes(b[4..].try_into()?);
    ensure!(start <= limit && len <= limit - start, "DSDIFF chunk exceeds its parent");
    Ok((b[..4].try_into()?, start, len))
}

fn rate(hz: u32) -> Option<u32> {
    match hz {
        2_822_400 | 5_644_800 | 11_289_600 | 22_579_200 | 3_072_000 | 6_144_000 | 12_288_000 | 24_576_000 => Some(hz / 8),
        _ => None,
    }
}

impl Reader {
    pub fn open(path: &str) -> Option<Self> {
        if !candidate(path) {
            return None;
        }
        let file = File::open(path).ok()?;
        let size = file.len().ok()?;
        if size > i64::MAX as u64 {
            return None;
        }
        let mut file = BufReader::new(file);
        let mut head = [0; 16];
        file.read_exact(&mut head).ok()?;
        match &head[..4] {
            b"DSD " => Self::dsf(file, head, size),
            b"FRM8" if &head[12..] == b"DSD " && u64::from_be_bytes(head[4..12].try_into().ok()?) == size - 12 => {
                Self::dff(file, size)
            }
            _ => None,
        }
    }

    fn dsf(mut file: BufReader<File>, head: [u8; 16], size: u64) -> Option<Self> {
        let mut b = [0; 92];
        b[..16].copy_from_slice(&head);
        file.read_exact(&mut b[16..]).ok()?;
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let long = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if long(4) != 28
            || long(12) != size
            || &b[28..32] != b"fmt "
            || long(32) != 52
            || word(40) != 1
            || word(44) != 0
            || word(72) != BLOCK as u32
            || &b[80..84] != b"data"
        {
            return None;
        }
        let chmap = match word(48) {
            1 => vec![2],
            2 => vec![0, 1],
            3 => vec![0, 1, 2],
            4 => vec![0, 1, 4, 5],
            5 => vec![0, 1, 2, 8],
            6 => vec![0, 1, 2, 4, 5],
            7 => vec![0, 1, 2, 3, 4, 5],
            _ => return None,
        };
        let channels = chmap.len() as u64;
        let length = long(64) / 8;
        let padded = length.next_multiple_of(BLOCK) * channels;
        if word(52) as u64 != channels
            || length == 0
            || long(64) % 8 != 0
            || long(84) != 12 + padded
            || 92 + padded > size
            || !matches!(word(60), 1 | 8)
        {
            return None;
        }
        let layout = Layout { lsb: word(60) == 1, planar: true };
        Some(Self {
            file,
            rate: rate(word(56))?,
            chmap,
            layout,
            start: 92,
            length,
            next: 0,
            dst: None,
            tags: match long(20) {
                0 if 92 + padded == size => Tags::None,
                at if at == 92 + padded && at < size => Tags::Id3(at, size - at),
                _ => Tags::Unsupported,
            },
        })
    }

    fn dff(mut file: BufReader<File>, size: u64) -> Option<Self> {
        let (mut freq, mut channels, mut compressed, mut audio, mut index) = (None, None, None, None, None);
        let mut tags = Tags::None;
        let mut speakers = None;
        let mut pos = 16;
        let mut budget = 4096usize;
        while pos < size {
            budget = budget.checked_sub(1)?;
            let (id, start, len) = chunk(&mut file, size).ok()?;
            match &id {
                b"PROP" if len >= 4 => {
                    let mut word = [0; 4];
                    file.read_exact(&mut word).ok()?;
                    if &word != b"SND " { return None; }
                    // A nested ID3 chunk can hold megabytes of art. Only read
                    // the fields needed to play audio and skip the rest.
                    let end = start + len;
                    let mut at = start + 4;
                    while at < end {
                        budget = budget.checked_sub(1)?;
                        let (key, data, n) = chunk(&mut file, end).ok()?;
                        let mut short = [0; 2];
                        match &key {
                            b"FS  " if freq.is_none() && n == 4 => {
                                file.read_exact(&mut word).ok()?;
                                freq = rate(u32::from_be_bytes(word));
                            }
                            b"CHNL" if channels.is_none() && n >= 2 => {
                                file.read_exact(&mut short).ok()?;
                                let count = u16::from_be_bytes(short) as usize;
                                if !(1..=6).contains(&count) || n != 2 + count as u64 * 4 {
                                    return None;
                                }
                                channels = Some(count);
                            }
                            b"CMPR" if compressed.is_none() && n >= 4 => {
                                file.read_exact(&mut word).ok()?;
                                compressed = Some(match &word {
                                    b"DSD " => false,
                                    b"DST " => true,
                                    _ => return None,
                                })
                            }
                            b"LSCO" if n == 2 => {
                                file.read_exact(&mut short).ok()?;
                                speakers = match u16::from_be_bytes(short) {
                                    0 => Some(2),
                                    3 => Some(5),
                                    4 => Some(6),
                                    0xffff => None,
                                    _ => return None,
                                }
                            }
                            b"FS  " | b"CHNL" | b"CMPR" | b"LSCO" => return None,
                            b"ABSS" => {}
                            b"ID3 " if matches!(tags, Tags::None) => tags = Tags::Id3(data, n),
                            _ => tags = Tags::Unsupported,
                        }
                        at = data + n + (n & 1);
                        if at > end { return None; }
                        let skip = at - file.stream_position().ok()?;
                        file.seek_relative(skip as i64).ok()?;
                    }
                }
                b"DSD " | b"DST " if audio.is_none() => audio = Some((start, len, id == *b"DST ")),
                b"DSD " | b"DST " | b"PROP" => return None,
                b"DSTI" => index = Some((start, len)),
                b"FVER" | b"JUNK" => {}
                b"ID3 " if matches!(tags, Tags::None) => tags = Tags::Id3(start, len),
                _ => tags = Tags::Unsupported,
            }
            pos = start + len + (len & 1);
            if pos < size {
                file.seek(SeekFrom::Start(pos)).ok()?;
            }
        }
        let (start, len, packed) = audio?;
        let rate = freq?;
        let channels = channels?;
        if packed != compressed? || len == 0 || speakers.is_some_and(|n| n != channels) {
            return None;
        }
        // Keep the same IDs as the demuxer. DSD export maps side to back speakers.
        let chmap = match channels {
            2 => vec![0, 1],
            5 => vec![0, 1, 2, 9, 10],
            6 => vec![0, 1, 2, 3, 9, 10],
            _ => vec![-1; channels],
        };
        file.seek(SeekFrom::Start(start)).ok()?;
        let (start, length, dst) = if packed {
            let end = start + len;
            let (id, _, n) = chunk(&mut file, end).ok()?;
            if &id != b"FRTE" || n != 6 {
                return None;
            }
            let mut b = [0; 6];
            file.read_exact(&mut b).ok()?;
            let count = u32::from_be_bytes(b[..4].try_into().ok()?) as u64;
            if count == 0 || count > (len - 18) / 12 || u16::from_be_bytes([b[4], b[5]]) as u64 != FPS {
                return None;
            }
            let index = index.filter(|&(_, n)| n == count * 12).map(|(at, _)| at);
            (start + 18, count * (rate as u64 / FPS), Some(Frames { end, index, offsets: vec![start + 18] }))
        } else {
            if len % channels as u64 != 0 {
                return None;
            }
            (start, len / channels as u64, None)
        };
        Some(Self { file, rate, chmap, layout: Layout::PLAIN, start, length, next: 0, dst, tags })
    }

    /// Read only the indicated tag, bounded by the DSF trailer or DFF chunk.
    /// A bad pointer or tag must not prevent the audio itself from playing.
    pub fn probe(path: &str) -> Option<(Self, Vec<u8>)> {
        let mut reader = Self::open(path)?;
        let (at, len) = match reader.tags {
            Tags::None => return Some((reader, Vec::new())),
            Tags::Id3(at, len) => (at, len),
            Tags::Unsupported => return None,
        };
        if !(10..=64 * 1024 * 1024).contains(&len) {
            return None;
        }
        let mut head = [0; 10];
        reader.file.seek(SeekFrom::Start(at)).ok()?;
        reader.file.read_exact(&mut head).ok()?;
        if &head[..3] != b"ID3" || !(2..=4).contains(&head[3]) || head[6..].iter().any(|b| *b >= 128) {
            return None;
        }
        let body = head[6..].iter().fold(0u64, |size, &b| (size << 7) | b as u64);
        let footer = if head[3] == 4 && head[5] & 0x10 != 0 { 10 } else { 0 };
        if 10 + body + footer != len {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len as usize + 1024).ok()?;
        bytes.extend(head);
        bytes.resize(len as usize, 0);
        reader.file.read_exact(&mut bytes[10..]).ok()?;
        reader.file.seek(SeekFrom::Start(reader.start)).ok()?;
        Some((reader, bytes))
    }
    pub fn packed(&self) -> bool {
        self.dst.is_some()
    }
    pub fn codec(&self) -> &'static str {
        if self.packed() {
            "dst"
        } else if self.layout.lsb {
            "dsd_lsbf_planar"
        } else if self.layout.planar {
            "dsd_msbf_planar"
        } else {
            "dsd_msbf"
        }
    }
    pub fn duration(&self) -> f64 {
        self.length as f64 / self.rate as f64
    }
    pub fn container_duration(&self) -> f64 {
        // DSF's container duration includes the final block's padding, unlike its sound.
        if self.layout.planar {
            self.length.next_multiple_of(BLOCK) as f64 / self.rate as f64
        } else {
            self.duration()
        }
    }

    pub fn read(&mut self) -> Result<Option<Vec<u8>>> {
        if self.next >= self.length {
            return Ok(None);
        }
        let channels = self.chmap.len();
        if let Some(dst) = &mut self.dst {
            let unit = self.rate as u64 / FPS;
            let len = dst.frame(&mut self.file, (self.next / unit) as usize)?;
            let mut data = vec![0; len];
            self.file.read_exact(&mut data)?;
            if len % 2 != 0 {
                self.file.seek_relative(1)?;
            }
            self.next += unit;
            return Ok(Some(data));
        }
        // A seek can land within a channel block. Skip the same prefix in every plane.
        let skip = if self.layout.planar { self.next % BLOCK } else { 0 };
        let take = (self.length - self.next).min(BLOCK - skip) as usize;
        let mut data = vec![0; take * channels];
        if self.layout.planar && take < BLOCK as usize {
            for plane in data.chunks_exact_mut(take) {
                self.file.seek_relative(skip as i64)?;
                self.file.read_exact(plane)?;
                self.file.seek_relative((BLOCK as usize - take - skip as usize) as i64)?;
            }
        } else {
            self.file.read_exact(&mut data)?;
        }
        self.next += take as u64;
        Ok(Some(data))
    }

    /// Raw DSD seeks to a byte per channel. DST starts at the preceding frame.
    pub fn seek(&mut self, secs: f64) -> Result<f64> {
        let unit = if self.packed() { self.rate as u64 / FPS } else { 1 };
        let next = ((secs * self.rate as f64).round() as u64 / unit * unit).min(self.length);
        if next < self.length {
            if let Some(dst) = &mut self.dst {
                dst.seek(&mut self.file, (next / unit) as usize)?;
            } else {
                let start = if self.layout.planar { next - next % BLOCK } else { next };
                self.file.seek(SeekFrom::Start(self.start + start * self.chmap.len() as u64))?;
            }
        }
        self.next = next;
        Ok(next as f64 / self.rate as f64)
    }
}

impl Frames {
    fn frame(&mut self, file: &mut BufReader<File>, i: usize) -> Result<usize> {
        loop {
            let (id, start, len) = chunk(file, self.end)?;
            let next = start + len + (len & 1);
            if &id == b"DSTF" {
                ensure!(len <= 1 << 20, "oversized DST frame");
                if i + 1 == self.offsets.len() {
                    self.offsets.push(next);
                }
                return Ok(len as usize);
            }
            file.seek_relative((len + (len & 1)) as i64)?;
        }
    }

    fn seek(&mut self, file: &mut BufReader<File>, i: usize) -> Result<()> {
        // DSTI points to the body, not the header. Validate a hint before trusting it.
        if let Some(table) = self.index.filter(|_| i >= self.offsets.len()) {
            file.seek(SeekFrom::Start(table + i as u64 * 12))?;
            let mut entry = [0; 12];
            file.read_exact(&mut entry)?;
            let body = u64::from_be_bytes(entry[..8].try_into()?);
            if body >= self.offsets[0] + 12 && body < self.end {
                file.seek(SeekFrom::Start(body - 12))?;
                if let Ok((id, _, len)) = chunk(file, self.end) {
                    if &id == b"DSTF" && len == u32::from_be_bytes(entry[8..].try_into()?) as u64 {
                        file.seek_relative(-12)?;
                        return Ok(());
                    }
                }
            }
        }
        file.seek(SeekFrom::Start(self.offsets[i.min(self.offsets.len() - 1)]))?;
        while self.offsets.len() <= i {
            let len = self.frame(file, self.offsets.len() - 1)?;
            file.seek_relative((len + (len & 1)) as i64)?;
        }
        Ok(())
    }
}
