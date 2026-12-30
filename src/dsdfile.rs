//! DSF and DSDIFF input for playback and lossless conversion. Rates and positions
//! count bytes per channel (eight DSD samples), as in the conversion filters.
use crate::{dsdpcm::Layout, vfs::File};
use anyhow::{bail, ensure, Context, Result};
use std::io::{BufReader, Read, Seek, SeekFrom};

const BLOCK: u64 = 4096;
const FPS: u64 = crate::sacd::FRAMES_PER_SEC as u64;
/// How much is read at once.
const AT_ONCE: usize = 1 << 18;
/// A longer DST frame is damage: this is 37 times one of six channels unpacked.
const LONGEST_FRAME: u64 = 1 << 20;
/// A file that says it is longer than this, in seconds, isn't believed.
const LONGEST: u64 = 48 * 3600;
/// Of plain DSD; more are damage.
const MOST_CHANNELS: usize = 64;
/// How much of a DFF's own notes is read.
const NOTES: u64 = 1 << 20;

pub fn candidate(path: &str) -> bool {
    path.rsplit_once('.').is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("dsf") || ext.eq_ignore_ascii_case("dff"))
}

/// Many files say wrong things about themselves in places that don't matter. They are read by what the
/// file holds; only one that contradicts itself about the sound is refused.
pub struct Reader {
    file: BufReader<File>,
    pub rate: u32,
    pub chmap: Vec<i32>,
    pub layout: Layout,
    start: u64,
    /// Where the file has no more sound.
    end: u64,
    length: u64,
    /// How long it says it is.
    declared: u64,
    next: u64,
    /// The last blocks of a DSF without their padding: how long they are.
    bare: Option<u64>,
    dst: Option<Frames>,
    /// ID3v2 tags, and a DFF's chunks with text of its own: where they are and how long. Playing never reads them.
    tags: Vec<(u64, u64)>,
    notes: Vec<([u8; 4], u64, u64)>,
}

struct Frames {
    end: u64,
    index: Option<u64>,
    // Chunk header offsets discovered during sequential playback or an unindexed seek.
    offsets: Vec<u64>,
    /// The file was cut off, so there may be fewer than it says.
    cut: bool,
}

/// The header of the chunk that begins here: its name, where its body is and how long that says it is.
/// None where there is no room for one.
fn header(file: &mut BufReader<File>, limit: u64) -> Result<Option<([u8; 4], u64, u64)>> {
    let start = file.stream_position()? + 12;
    if start > limit {
        return Ok(None);
    }
    let mut b = [0; 12];
    file.read_exact(&mut b)?;
    Ok(Some((b[..4].try_into()?, start, u64::from_be_bytes(b[4..].try_into()?))))
}

/// As `header`, for a chunk that must be whole.
fn chunk(file: &mut BufReader<File>, limit: u64) -> Result<Option<([u8; 4], u64, u64)>> {
    Ok(header(file, limit)?.filter(|&(_, start, len)| len <= limit - start))
}

/// Those of DSD are 64 times a CD's or DAT's and their multiples, but sound can be made of any that is about as high.
fn rate(hz: u32) -> Result<u32> {
    ensure!((512_000..=98_304_000).contains(&hz), "DSD at {hz} Hz");
    Ok(hz / 8)
}

/// The speakers of a DFF's channels by their names, or by their number where those are unknown. The
/// surrounds are the side ones, as FFmpeg has them; DSD export maps them to the back ones.
fn speakers(ids: &[[u8; 4]]) -> Vec<i32> {
    let id = |name: &[u8; 4]| match name {
        b"SLFT" | b"MLFT" => 0,
        b"SRGT" | b"MRGT" => 1,
        b"C   " => 2,
        b"LFE " => 3,
        b"LS  " => 9,
        b"RS  " => 10,
        _ => -1,
    };
    let map: Vec<i32> = ids.iter().map(id).collect();
    if map.iter().enumerate().all(|(i, id)| *id >= 0 && !map[..i].contains(id)) {
        return map;
    }
    unnamed(ids.len())
}

fn unnamed(channels: usize) -> Vec<i32> {
    match channels {
        2 => vec![0, 1],
        5 => vec![0, 1, 2, 9, 10],
        6 => vec![0, 1, 2, 3, 9, 10],
        n => vec![-1; n],
    }
}

impl Reader {
    /// For playing. None: by its contents or its name it is neither a DSF nor a DFF. An error says why one can't be read.
    pub fn file(path: &str) -> Result<Option<Self>> {
        let Some(mut r) = Self::parse(path)? else { return Ok(None) };
        r.file = BufReader::with_capacity(AT_ONCE, r.file.into_inner());
        r.file.seek(SeekFrom::Start(r.start))?;
        Ok(Some(r))
    }

    /// The same for those who don't ask why.
    pub fn open(path: &str) -> Option<Self> {
        Self::file(path).ok().flatten()
    }

    fn parse(path: &str) -> Result<Option<Self>> {
        if !candidate(path) {
            return Ok(None);
        }
        let file = File::open(path)?;
        let size = file.len()?;
        ensure!(size <= i64::MAX as u64, "an endless file");
        let mut file = BufReader::new(file);
        let mut head = [0; 16];
        file.read_exact(&mut head).context("the file ends within its header")?;
        match &head[..4] {
            b"DSD " => Self::dsf(file, head, size).map(Some),
            b"FRM8" if &head[12..] == b"DSD " => Self::dff(file, size).map(Some),
            _ => Ok(None),
        }
    }

    fn dsf(mut file: BufReader<File>, head: [u8; 16], size: u64) -> Result<Self> {
        let mut b = [0; 92];
        b[..16].copy_from_slice(&head);
        file.read_exact(&mut b[16..]).context("the file ends within its header")?;
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let long = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        ensure!(&b[28..32] == b"fmt " && &b[80..84] == b"data", "a DSF whose chunks aren't where they belong");
        ensure!(word(40) == 1 && word(44) == 0, "a DSF of version {}, format {}", word(40), word(44));
        ensure!(word(72) == BLOCK as u32, "a DSF in blocks of {} bytes, not {BLOCK}", word(72));
        ensure!(matches!(word(60), 1 | 8), "a DSF with {} bits a sample", word(60));
        let said = word(52) as usize;
        // By Sony's description of the format. FFmpeg takes the fourth channel of type 5 for a back centre.
        let chmap = match word(48) {
            1 => vec![2],
            2 => vec![0, 1],
            3 => vec![0, 1, 2],
            4 => vec![0, 1, 4, 5],
            5 => vec![0, 1, 2, 3],
            6 => vec![0, 1, 2, 4, 5],
            7 => vec![0, 1, 2, 3, 4, 5],
            _ if (1..=MOST_CHANNELS).contains(&said) => unnamed(said),
            _ => bail!("a DSF with {said} channels"),
        };
        ensure!(said == chmap.len(), "a DSF that contradicts itself about its channels");
        let channels = chmap.len() as u64;
        let rate = rate(word(56))?;
        // The sizes in it can be wrong, that of the data most often: it may leave out the last blocks'
        // padding. So the sound goes from here to the tag or the end, in blocks.
        let declared = long(64) / 8;
        let padded = declared.checked_next_multiple_of(BLOCK).and_then(|n| n.checked_mul(channels)?.checked_add(92));
        let (mut end, mut tags) = (size, Vec::new());
        match long(20) {
            at if (92..size).contains(&at) => {
                let mut id = [0; 3];
                // One within the sound must be a tag to be believed.
                let real = padded.is_some_and(|p| at >= p) || {
                    file.seek(SeekFrom::Start(at))?;
                    file.read_exact(&mut id).is_ok() && &id == b"ID3"
                };
                if real {
                    end = at;
                    tags.push((at, size - at));
                }
            }
            _ => {}
        }
        let held = end - 92;
        let (groups, rest) = (held / (BLOCK * channels), held % (BLOCK * channels));
        let bare = (Some(held) == declared.checked_mul(channels) && declared % BLOCK != 0).then_some(declared % BLOCK);
        let most = if bare.is_some() { declared } else { groups * BLOCK + rest.min(BLOCK) };
        let length = if declared == 0 { most } else { declared.min(most) };
        ensure!(length > 0, "a DSF without sound");
        Ok(Self {
            file,
            rate,
            chmap,
            layout: Layout { lsb: word(60) == 1, planar: true },
            start: 92,
            end,
            length,
            declared: if declared / rate as u64 > LONGEST { length } else { declared.max(length) },
            next: 0,
            bare,
            dst: None,
            tags,
            notes: Vec::new(),
        })
    }

    fn dff(mut file: BufReader<File>, size: u64) -> Result<Self> {
        let (mut freq, mut names, mut compressed, mut audio, mut index) = (None, None, None, None, None);
        let (mut tags, mut notes) = (Vec::new(), Vec::new());
        let mut count = None;
        let mut budget = 4096usize;
        // Until the last chunk, or what isn't one any more.
        while let Ok(Some((id, start, len))) = header(&mut file, size) {
            let real = len.min(size - start);
            let whole = real == len;
            match &id {
                b"PROP" if real >= 4 => {
                    let mut word = [0; 4];
                    file.read_exact(&mut word)?;
                    ensure!(&word == b"SND ", "a DFF that doesn't hold sound");
                    // A nested ID3 chunk can hold megabytes of art. Only read
                    // the fields needed to play audio and skip the rest.
                    let end = start + real;
                    while let Ok(Some((key, data, n))) = chunk(&mut file, end) {
                        let mut short = [0; 2];
                        // Of what comes twice the first counts.
                        match &key {
                            b"FS  " if freq.is_none() && n >= 4 => {
                                file.read_exact(&mut word)?;
                                freq = Some(rate(u32::from_be_bytes(word))?);
                            }
                            b"CHNL" if names.is_none() && n >= 2 => {
                                file.read_exact(&mut short)?;
                                let count = u16::from_be_bytes(short) as usize;
                                ensure!((1..=MOST_CHANNELS).contains(&count) && n >= 2 + count as u64 * 4, "a DFF with {count} channels");
                                let mut ids = vec![[0; 4]; count];
                                for id in &mut ids {
                                    file.read_exact(id)?;
                                }
                                names = Some(ids);
                            }
                            b"CMPR" if compressed.is_none() && n >= 4 => {
                                file.read_exact(&mut word)?;
                                compressed = Some(match &word {
                                    b"DSD " => false,
                                    b"DST " => true,
                                    _ => bail!("a DFF compressed as \"{}\"", word.escape_ascii()),
                                })
                            }
                            b"LSCO" if count.is_none() && n >= 2 => {
                                file.read_exact(&mut short)?;
                                count = match u16::from_be_bytes(short) {
                                    0 => Some(2),
                                    3 => Some(5),
                                    4 => Some(6),
                                    _ => None,
                                }
                            }
                            b"ID3 " => tags.push((data, n)),
                            _ => {}
                        }
                        budget = budget.saturating_sub(1);
                        if budget == 0 || file.seek(SeekFrom::Start(data + n + (n & 1))).is_err() {
                            break;
                        }
                    }
                }
                b"DSD " | b"DST " if audio.is_none() => audio = Some((start, real, len, id == *b"DST ")),
                b"DSTI" if whole => index = Some((start, len)),
                b"ID3 " if whole => tags.push((start, len)),
                b"DIIN" | b"COMT" if whole => notes.push((id, start, len)),
                b"DSD " | b"DST " | b"PROP" | b"DSTI" => {}
                // Something behind the last one.
                _ if !whole || !id.iter().all(|b| (b' '..=b'~').contains(b)) => break,
                _ => {}
            }
            // It may have been used up within PROP.
            budget = budget.saturating_sub(1);
            if !whole || budget == 0 || file.seek(SeekFrom::Start(start + len + (len & 1))).is_err() {
                break;
            }
        }
        let (start, real, len, packed) = audio.context("a DFF without sound")?;
        let rate = freq.context("a DFF that doesn't say its rate")?;
        let names = names.or(count.map(|n| vec![[0; 4]; n])).context("a DFF that doesn't say its channels")?;
        let channels = names.len() as u64;
        ensure!(count.is_none_or(|n| n == names.len()), "a DFF that contradicts itself about its channels");
        ensure!(packed == compressed.unwrap_or(packed), "a DFF that contradicts itself about its compression");
        ensure!(!packed || channels <= 6, "DST with {channels} channels");
        ensure!(!packed || rate as u64 % FPS == 0, "DST at {} Hz", rate as u64 * 8);
        file.seek(SeekFrom::Start(start))?;
        let mut r = Self {
            file,
            rate,
            chmap: speakers(&names),
            layout: Layout::PLAIN,
            start,
            end: start + real,
            length: real / channels,
            declared: len / channels,
            next: 0,
            bare: None,
            dst: None,
            tags,
            notes,
        };
        if packed {
            let mut frames = 0;
            if let Some((_, at, n)) = chunk(&mut r.file, r.end)?.filter(|c| &c.0 == b"FRTE") {
                let mut b = [0; 6];
                if n >= 6 {
                    r.file.read_exact(&mut b)?;
                    let fps = u16::from_be_bytes([b[4], b[5]]) as u64;
                    ensure!(matches!(fps, 0 | FPS), "DST with {fps} frames a second, not {FPS}");
                }
                frames = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as u64;
                r.start = at + n + (n & 1);
            }
            if frames > len.saturating_sub(18) / 12 {
                frames = 0;
            }
            let index = index.filter(|&(_, n)| frames > 0 && n == frames * 12).map(|(at, _)| at);
            r.dst = Some(Frames { end: r.end, index, offsets: vec![r.start], cut: frames == 0 || real < len });
            r.length = frames * (rate as u64 / FPS);
            if frames == 0 {
                r.count()?;
            }
            r.declared = r.length;
        }
        if r.declared / rate as u64 > LONGEST {
            r.declared = r.length;
        }
        ensure!(r.length > 0, "a DFF without sound");
        Ok(r)
    }

    /// Counts the DST frames there are, where a file was cut off or doesn't say it.
    pub fn count(&mut self) -> Result<()> {
        let Some(dst) = &mut self.dst else { return Ok(()) };
        if !std::mem::take(&mut dst.cut) {
            return Ok(());
        }
        dst.walk(&mut self.file, usize::MAX)?;
        self.length = (dst.offsets.len() as u64 - 1) * (self.rate as u64 / FPS);
        self.seek_to(self.next)?;
        Ok(())
    }

    /// Its header and tag. That is ID3v2: the last whole one that is in the file, as editors add theirs behind, or one made of a
    /// DFF's own notes. Empty where there is none.
    pub fn probe(path: &str) -> Option<(Self, Vec<u8>)> {
        let mut reader = Self::parse(path).ok()??;
        let places = std::mem::take(&mut reader.tags);
        let tag = places.into_iter().rev().find_map(|(at, len)| reader.id3(at, len)).unwrap_or_else(|| made_tag(&reader.text()));
        Some((reader, tag))
    }

    /// The tag in the `len` bytes from `at` on.
    fn id3(&mut self, at: u64, len: u64) -> Option<Vec<u8>> {
        if !(10..=64 * 1024 * 1024).contains(&len) {
            return None;
        }
        let mut head = [0; 10];
        self.file.seek(SeekFrom::Start(at)).ok()?;
        self.file.read_exact(&mut head).ok()?;
        if &head[..3] != b"ID3" || !(2..=4).contains(&head[3]) || head[6..].iter().any(|b| *b >= 128) {
            return None;
        }
        let body = head[6..].iter().fold(0u64, |size, &b| (size << 7) | b as u64);
        let footer = if head[3] == 4 && head[5] & 0x10 != 0 { 10 } else { 0 };
        let tag = 10 + body + footer;
        if tag > len {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(tag as usize + 1024).ok()?;
        bytes.extend(head);
        bytes.resize(tag as usize, 0);
        self.file.read_exact(&mut bytes[10..]).ok()?;
        Some(bytes)
    }

    /// What a DFF's own chunks say, under FFmpeg's names. Of what comes twice the last counts.
    fn text(&mut self) -> Vec<(&'static str, String)> {
        let mut all: Vec<(&'static str, String)> = Vec::new();
        for (id, at, len) in std::mem::take(&mut self.notes) {
            let mut b = Vec::new();
            if self.file.seek(SeekFrom::Start(at)).is_err() || (&mut self.file).take(len.min(NOTES)).read_to_end(&mut b).is_err() {
                continue;
            }
            for (name, text) in notes(&id, &b) {
                let text = crate::tags::latin_or_utf8(text);
                let text = text.trim_end_matches('\0');
                if !text.trim().is_empty() {
                    all.retain(|(n, _)| *n != name);
                    all.push((name, text.to_string()));
                }
            }
        }
        all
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
    /// How long it should be: longer than `duration` where it was cut off.
    pub fn declared(&self) -> f64 {
        self.declared as f64 / self.rate as f64
    }
    /// Bytes of each channel.
    pub fn len(&self) -> u64 {
        self.length
    }
    pub fn container_duration(&self) -> f64 {
        // DSF's container duration includes the final block's padding, unlike its sound.
        if self.layout.planar {
            self.length.next_multiple_of(BLOCK) as f64 / self.rate as f64
        } else {
            self.duration()
        }
    }

    /// The next block of each channel, or DST frame: an empty one where it is damaged.
    pub fn read(&mut self) -> Result<Option<Vec<u8>>> {
        if self.next >= self.length {
            return Ok(None);
        }
        if let Some(dst) = &mut self.dst {
            let unit = self.rate as u64 / FPS;
            let Some(len) = dst.frame(&mut self.file, (self.next / unit) as usize)? else { return Ok(None) };
            self.next += unit;
            let mut data = Vec::new();
            if len <= LONGEST_FRAME {
                data.resize(len as usize, 0);
                self.file.read_exact(&mut data)?;
                self.file.seek_relative((len & 1) as i64)?;
            } else {
                self.file.seek_relative((len + (len & 1)) as i64)?;
            }
            return Ok(Some(data));
        }
        let channels = self.chmap.len();
        // A seek can land within a channel block. Skip the same prefix in every plane.
        let (skip, block) = if self.layout.planar {
            let last = self.next - self.next % BLOCK + BLOCK > self.length;
            (self.next % BLOCK, self.bare.filter(|_| last).unwrap_or(BLOCK))
        } else {
            (0, BLOCK.min(self.length - self.next))
        };
        let take = (self.length - self.next).min(block - skip) as usize;
        let mut data = vec![if self.layout.lsb { crate::wavpack::DSD_SILENCE.reverse_bits() } else { crate::wavpack::DSD_SILENCE }; block as usize * channels];
        // A file that was cut off may lack the last blocks of some channels: they stay silent.
        let at = self.start + (self.next - skip) * channels as u64;
        let held = (self.end.saturating_sub(at)).min(data.len() as u64) as usize;
        self.file.read_exact(&mut data[..held])?;
        self.next += take as u64;
        if take < block as usize {
            for c in 0..channels {
                let from = c * block as usize + skip as usize;
                data.copy_within(from..from + take, c * take);
            }
            data.truncate(take * channels);
        }
        Ok(Some(data))
    }

    /// Raw DSD seeks to a byte per channel. DST starts at the preceding frame.
    pub fn seek(&mut self, secs: f64) -> Result<f64> {
        self.seek_to((secs * self.rate as f64).round() as u64)?;
        Ok(self.next as f64 / self.rate as f64)
    }

    /// Goes to byte `next` of each channel, or to the start of the DST frame that has it.
    pub fn seek_to(&mut self, next: u64) -> Result<()> {
        let unit = if self.packed() { self.rate as u64 / FPS } else { 1 };
        let next = (next / unit * unit).min(self.length);
        if next < self.length {
            let before = self.file.stream_position()?;
            let done = if let Some(dst) = &mut self.dst {
                dst.seek(&mut self.file, (next / unit) as usize)
            } else {
                let start = if self.layout.planar { next - next % BLOCK } else { next };
                self.file.seek(SeekFrom::Start(self.start + start * self.chmap.len() as u64)).map(drop).map_err(Into::into)
            };
            if done.is_err() {
                // It goes on from where it was.
                self.file.seek(SeekFrom::Start(before))?;
                return done;
            }
        }
        self.next = next;
        Ok(())
    }
}

/// The texts in the body of a DIIN chunk, whose artist and title are chunks, or of COMT's comments.
fn notes<'a>(id: &[u8; 4], b: &'a [u8]) -> Vec<(&'static str, &'a [u8])> {
    let number = |at: usize, n: usize| Some(b.get(at..at.checked_add(n)?)?.iter().fold(0usize, |v, b| v << 8 | *b as usize));
    let mut all = Vec::new();
    // Each is a head, its length last, and that many bytes. COMT begins with their number.
    let (mut at, head, count) = if id == b"COMT" { (2, 14, number(0, 2).unwrap_or(0)) } else { (0, 12, usize::MAX) };
    for _ in 0..count {
        let (Some(len), Some(rest)) = (number(at + head - 4, 4), b.get(at + head..)) else { break };
        let body = &rest[..len.min(rest.len())];
        if id == b"COMT" {
            let (kind, of) = (number(at + 6, 2), number(at + 8, 2));
            all.push((match (kind, of) {
                (Some(0), _) => "comment",
                (Some(1), _) => "channel_comment",
                (Some(2), Some(0)) => "dsd_source_comment",
                (Some(2), Some(1)) => "analogue_source_comment",
                (Some(2), Some(2)) => "pcm_source_comment",
                (Some(2), _) => "source_comment",
                (Some(3), Some(0)) => "general_remark",
                (Some(3), Some(1)) => "operator_name",
                (Some(3), Some(2)) => "creating_machine",
                (Some(3), Some(3)) => "timezone",
                (Some(3), Some(4)) => "file_revision",
                (Some(3), _) => "file_history",
                _ => "comment",
            }, body));
        } else if let (name @ (b"DIAR" | b"DITI"), Some(text)) = (&b[at..at + 4], body.get(4..)) {
            // The text has a length of its own.
            let len = number(at + head, 4).unwrap_or(0).min(text.len());
            all.push((if name == b"DIAR" { "artist" } else { "title" }, &text[..len]));
        }
        at += head + body.len() + body.len() % 2;
    }
    all
}

/// An ID3v2.4 tag of these.
fn made_tag(text: &[(&'static str, String)]) -> Vec<u8> {
    let size = |n: usize| [21, 14, 7, 0].map(|shift| (n >> shift) as u8 & 127);
    let mut body = Vec::new();
    for (name, text) in text {
        // In UTF-8.
        let (id, before) = match *name {
            "title" => (b"TIT2", "\x03".into()),
            "artist" => (b"TPE1", "\x03".into()),
            "comment" => (b"COMM", "\x03XXX\0".into()),
            name => (b"TXXX", format!("\x03{name}\0")),
        };
        body.extend([&id[..], &size(before.len() + text.len()), &[0, 0], before.as_bytes(), text.as_bytes()].concat());
    }
    if body.is_empty() { body } else { [&b"ID3\x04\0\0"[..], &size(body.len()), &body].concat() }
}

impl Frames {
    /// The length of frame `i`, whose data comes next. None after the last whole one.
    fn frame(&mut self, file: &mut BufReader<File>, i: usize) -> Result<Option<u64>> {
        while let Some((id, start, len)) = chunk(file, self.end)? {
            if &id == b"DSTF" {
                if i + 1 == self.offsets.len() {
                    self.offsets.push(start + len + (len & 1));
                }
                return Ok(Some(len));
            }
            file.seek_relative((len + (len & 1)) as i64)?;
        }
        Ok(None)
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
                if let Some((id, _, len)) = chunk(file, self.end)? {
                    if &id == b"DSTF" && len == u32::from_be_bytes(entry[8..].try_into()?) as u64 {
                        file.seek_relative(-12)?;
                        return Ok(());
                    }
                }
            }
        }
        self.walk(file, i)
    }

    /// Goes to the header of frame `i`, or behind the last one, from one whose place is known.
    fn walk(&mut self, file: &mut BufReader<File>, i: usize) -> Result<()> {
        file.seek(SeekFrom::Start(self.offsets[i.min(self.offsets.len() - 1)]))?;
        while self.offsets.len() <= i {
            let Some(len) = self.frame(file, self.offsets.len() - 1)? else { break };
            file.seek_relative((len + (len & 1)) as i64)?;
        }
        Ok(())
    }
}

/// Files for tests.
#[cfg(test)]
pub mod made {
    use super::*;

    pub fn noise(len: usize) -> Vec<u8> {
        (0..len as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect()
    }

    /// The header of a DSF with this sound, in blocks as they are in it, of `samples` for each channel.
    pub fn dsf(kind: u32, channels: u32, samples: u64, sound: &[u8]) -> Vec<u8> {
        let mut f = b"DSD ".to_vec();
        for v in [28, 92 + sound.len() as u64, 0] {
            f.extend(v.to_le_bytes());
        }
        f.extend(b"fmt ");
        f.extend(52u64.to_le_bytes());
        for v in [1, 0, kind, channels, 2_822_400, 1] {
            f.extend(v.to_le_bytes());
        }
        f.extend(samples.to_le_bytes());
        f.extend([4096u32.to_le_bytes(), [0; 4]].concat());
        f.extend(b"data");
        f.extend((12 + sound.len() as u64).to_le_bytes());
        f.extend(sound);
        f
    }

    /// Interleaved bytes, the first sample in the highest bit, as a DSF's blocks.
    pub fn blocks(data: &[u8], channels: usize) -> Vec<u8> {
        let mut sound = Vec::new();
        for group in data.chunks(BLOCK as usize * channels) {
            for c in 0..channels {
                let mut block: Vec<u8> = group.iter().skip(c).step_by(channels).map(|b| b.reverse_bits()).collect();
                block.resize(BLOCK as usize, 0);
                sound.extend(block);
            }
        }
        sound
    }

    pub fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = [&id[..], &(body.len() as u64).to_be_bytes(), body].concat();
        c.resize(c.len().next_multiple_of(2), 0);
        c
    }

    pub fn prop(ids: &[&[u8; 4]], compression: &[u8; 4]) -> Vec<u8> {
        let names = [&(ids.len() as u16).to_be_bytes()[..], &ids.iter().map(|c| &c[..]).collect::<Vec<_>>().concat()].concat();
        let parts = [chunk(b"FS  ", &2_822_400u32.to_be_bytes()), chunk(b"CHNL", &names), chunk(b"CMPR", &[&compression[..], b"\x03DSD"].concat())];
        chunk(b"PROP", &[&b"SND "[..], &parts.concat()].concat())
    }

    pub fn dff(chunks: &[Vec<u8>]) -> Vec<u8> {
        chunk(b"FRM8", &[&b"DSD "[..], &chunk(b"FVER", &[1, 5, 0, 0]), &chunks.concat()].concat())
    }

    /// The chunk of DST frames.
    pub fn packed(count: u32, frames: &[Vec<u8>]) -> Vec<u8> {
        let first = chunk(b"FRTE", &[&count.to_be_bytes()[..], &75u16.to_be_bytes()].concat());
        chunk(b"DST ", &[first, frames.iter().flat_map(|f| chunk(b"DSTF", f)).collect()].concat())
    }

}

#[cfg(test)]
mod tests {
    use super::{made::{self, *}, *};
    use crate::testing::Temp;

    const STEREO: [&[u8; 4]; 2] = [b"SLFT", b"SRGT"];

    /// Everything from byte `from` of each channel on, interleaved, the first sample in the highest bit.
    fn read(r: &mut Reader, from: u64) -> Vec<u8> {
        r.seek_to(from).unwrap();
        let (ch, mut all) = (r.chmap.len(), Vec::new());
        while let Some(data) = r.read().unwrap() {
            if !r.layout.planar {
                all.extend(data);
                continue;
            }
            let each = data.len() / ch;
            all.extend((0..data.len()).map(|i| data[i % ch * each + i / ch].reverse_bits()));
        }
        all
    }

    /// Opens, and holds `data` up to where that ends; a seek agrees with reading on.
    fn check(name: &str, bytes: &[u8], data: &[u8]) {
        let file = Temp::new(name, bytes);
        let mut r = Reader::open(file.path()).unwrap_or_else(|| panic!("{name}: refused"));
        let (ch, all) = (r.chmap.len(), read(&mut r, 0));
        assert!(all == data, "{name}: {} of {} bytes, the first {:?} other", all.len(), data.len(), all.iter().zip(data).position(|(a, b)| a != b));
        assert_eq!(r.len() as usize * ch, data.len(), "{name}");
        for at in [1, 4096, 5000, r.len() - 1] {
            assert!(read(&mut r, at) == data[at as usize * ch..], "{name}: from {at}");
        }
    }

    #[test]
    fn dsf_with_wrong_sizes() {
        const N: usize = 3 * 4096 + 1001;
        let data = noise(N * 2);
        let sound = blocks(&data, 2);
        let good = dsf(2, 2, N as u64 * 8, &sound);
        let with = |at: usize, v: u64| {
            let mut f = good.clone();
            f[at..at + 8].copy_from_slice(&v.to_le_bytes());
            f
        };
        check("good.dsf", &good, &data);
        // The whole file's size.
        check("total.dsf", &with(12, 5), &data);
        check("total-long.dsf", &with(12, good.len() as u64 + 106_496), &data);
        // The data chunk's: without the padding, 84 bytes short, nonsense.
        for (i, size) in [12 + 2 * N as u64, 12 + sound.len() as u64 - 84, 0, u64::MAX].into_iter().enumerate() {
            check(&format!("size{i}.dsf"), &with(84, size), &data);
        }
        // Samples that aren't whole bytes.
        check("bits.dsf", &with(64, N as u64 * 8 + 3), &data);
        // One group of blocks too many.
        check("group.dsf", &[&good[..], &[0; 8192]].concat(), &data);
        // More samples than there are blocks for.
        let full = [&data[..], &sound[6 * 4096..].chunks(4096).fold(vec![0; 2 * (4096 - 1001)], |mut t, plane| {
            t.rotate_left(1);
            t.iter_mut().zip(plane[1001..].iter().flat_map(|b| [*b, 0])).for_each(|(t, b)| *t |= b.reverse_bits());
            t
        })[..]].concat();
        assert!(full[data.len()..].iter().all(|b| *b == 0));
        check("samples.dsf", &with(64, 1 << 40), &full);
        // Without the last blocks' padding.
        let bare: Vec<u8> = [&sound[..6 * 4096], &sound[6 * 4096..][..1001], &sound[7 * 4096..][..1001]].concat();
        check("bare.dsf", &dsf(2, 2, N as u64 * 8, &bare), &data);
        // Cut off within the second channel's block: that is silent from there on.
        let cut = &good[..92 + 5 * 4096 + 100];
        let mut want = data[..4 * 4096 + 2 * 4096].to_vec();
        for i in 100..4096 {
            want[4 * 4096 + 2 * i + 1] = crate::wavpack::DSD_SILENCE;
        }
        check("cut.dsf", cut, &want);
        // Other channels than it says, or none.
        for f in [with(48, 3 | 2 << 32), with(52, 3 | 2_822_400 << 32), good[..92].to_vec()] {
            let file = Temp::new("refused.dsf", &f);
            assert!(Reader::open(file.path()).is_none());
        }
    }

    #[test]
    fn dsf_with_four_channels() {
        let data = noise(4 * 5000);
        for (kind, map) in [(4, [0, 1, 4, 5]), (5, [0, 1, 2, 3])] {
            let file = Temp::new("four.dsf", &dsf(kind, 4, 5000 * 8, &blocks(&data, 4)));
            let mut r = Reader::open(file.path()).unwrap();
            assert_eq!(r.chmap, map);
            assert!(read(&mut r, 0) == data);
        }
    }

    /// What is rare but clear is read, and for the rest it is said why not.
    #[test]
    fn odd_files() {
        let data = noise(8 * 5000);
        let holds = |name: &str, bytes: &[u8], map: &[i32], rate: u32| {
            let file = Temp::new(name, bytes);
            let mut r = Reader::file(file.path()).unwrap().unwrap();
            assert_eq!((&r.chmap[..], r.rate), (map, rate), "{name}");
            assert!(read(&mut r, 0) == data[..5000 * map.len()], "{name}");
        };
        // Types that the format doesn't have, and a rate of its own.
        holds("type0.dsf", &dsf(0, 8, 5000 * 8, &blocks(&data, 8)), &[-1; 8], 352_800);
        let mut fast = dsf(2, 2, 5000 * 8, &blocks(&data[..10_000], 2));
        fast[56..60].copy_from_slice(&45_158_400u32.to_le_bytes());
        holds("fast.dsf", &fast, &[0, 1], 5_644_800);
        let sound = |n: usize| made::chunk(b"DSD ", &data[..n * 5000]);
        holds("eight.dff", &dff(&[prop(&[b"C   "; 8], b"DSD "), sound(8)]), &[-1; 8], 352_800);
        // Channels only by the arrangement of the speakers.
        let inside = [&b"SND "[..], &made::chunk(b"FS  ", &2_822_400u32.to_be_bytes()), &made::chunk(b"LSCO", &[0, 4])].concat();
        holds("lsco.dff", &dff(&[made::chunk(b"PROP", &inside), sound(6)]), &[0, 1, 2, 3, 9, 10], 352_800);
        let with = |at: usize, v: u32| {
            let mut f = dsf(2, 2, 5000 * 8, &blocks(&data[..10_000], 2));
            f[at..at + 4].copy_from_slice(&v.to_le_bytes());
            f
        };
        for (bytes, why) in [
            (with(40, 2), "a DSF of version 2, format 0"),
            (with(72, 8192), "a DSF in blocks of 8192 bytes, not 4096"),
            (with(60, 2), "a DSF with 2 bits a sample"),
            (with(56, 44_100), "DSD at 44100 Hz"),
            (with(48, 9)[..60].to_vec(), "the file ends within its header"),
            (dff(&[prop(&STEREO, b"ABC "), sound(2)]), "a DFF compressed as \"ABC \""),
            (dff(&[prop(&STEREO, b"DST "), sound(2)]), "a DFF that contradicts itself about its compression"),
            (dff(&[prop(&STEREO, b"DSD ")]), "a DFF without sound"),
            (dff(&[sound(2)]), "a DFF that doesn't say its rate"),
        ] {
            assert_eq!(Reader::file(Temp::new("refused.dsf", &bytes).path()).err().unwrap().to_string(), why);
        }
    }

    /// A DFF's artist, title and comments are a tag where it has none. Of several tags the last whole one counts.
    #[test]
    fn dff_with_notes() {
        let long = |text: &str| [&(text.len() as u32).to_be_bytes()[..], text.as_bytes()].concat();
        let comment = |kind: u16, of: u16, text: &str| {
            let mut c = [&[7, 0xde, 1, 2, 3, 4][..], &kind.to_be_bytes(), &of.to_be_bytes(), &long(text)].concat();
            c.resize(c.len().next_multiple_of(2), 0);
            c
        };
        let diin = made::chunk(b"DIIN", &[made::chunk(b"MARK", &[1; 7]), made::chunk(b"DIAR", &long("An artist")), made::chunk(b"DITI", &[&4u32.to_be_bytes()[..], b"Caf\xe9??"].concat())].concat());
        let comt = made::chunk(b"COMT", &[&5u16.to_be_bytes()[..], &comment(3, 0, "from a disc"), &comment(0, 0, "First"), &comment(3, 2, "a program"), &comment(3, 1, "me\0"), &comment(0, 0, "Second")].concat());
        let parts = [prop(&STEREO, b"DSD "), made::chunk(b"DSD ", &noise(100)), diin, comt];
        let text = |name: &str, chunks: &[Vec<u8>]| {
            let file = Temp::new(name, &dff(chunks));
            crate::tags::dsd_info(file.path(), false).unwrap().1.text
        };
        let mut all = text("notes.dff", &parts);
        all.sort();
        let want = [("artist", "An artist"), ("comment", "Second"), ("creating_machine", "a program"), ("general_remark", "from a disc"), ("operator_name", "me"), ("title", "Café")];
        assert_eq!(all, want.map(|(k, v)| (k.to_string(), v.to_string())));
        let id3 = |title: &str| made::chunk(b"ID3 ", &made_tag(&[("title", title.into())]));
        let damaged = made::chunk(b"ID3 ", b"ID3\x04\0\0\x01\0\0\0abc");
        for tags in [vec![id3("Old"), id3("New")], vec![id3("New"), damaged]] {
            assert_eq!(text("tagged.dff", &[&parts[..], &tags].concat()), [("title".to_string(), "New".to_string())]);
        }
        // Cut off or nonsense: what can be made out.
        let (_, _, diin, comt) = (0, 0, &parts[2][12..], &parts[3][12..]);
        for (id, b) in [(b"DIIN", diin), (b"COMT", comt)] {
            for n in 0..b.len() {
                notes(id, &b[..n]);
                let mut odd = b.to_vec();
                odd[n] = 0xff;
                notes(id, &odd);
            }
        }
    }

    #[test]
    fn dff_with_wrong_sizes() {
        const N: usize = 20_000;
        let data = noise(N * 2);
        let parts = [prop(&STEREO, b"DSD "), made::chunk(b"DSD ", &data)];
        let good = dff(&parts);
        check("good.dff", &good, &data);
        check("behind.dff", &[&good[..], b"something else after the end"].concat(), &data);
        let mut other = good.clone();
        other[4..12].copy_from_slice(&7u64.to_be_bytes());
        check("outer.dff", &other, &data);
        check("twice.dff", &dff(&[parts[0].clone(), prop(&[b"C   ", b"LFE ", b"LS  "], b"DSD "), parts[1].clone(), made::chunk(b"DSD ", &[1, 2])]), &data);
        // Cut off, also within a sample of both channels.
        check("cut.dff", &good[..good.len() - 10_001], &data[..2 * N - 10_002]);
        let long = [&dff(&parts[..1])[..], b"DSD ", &u64::MAX.to_be_bytes(), &data].concat();
        check("endless.dff", &long, &data);
    }

    /// Too many chunks are given up, within others too, and what came before them counts.
    #[test]
    fn dff_with_countless_chunks() {
        let tiny: Vec<u8> = made::chunk(b"ABSS", &[]).repeat(5000);
        let mut parts = prop(&STEREO, b"DSD ");
        parts.extend(&tiny);
        let len = parts.len() as u64 - 12;
        parts[4..12].copy_from_slice(&len.to_be_bytes());
        let data = noise(4000);
        for (name, chunks) in [("within", [made::chunk(b"DSD ", &data), parts.clone()]), ("behind", [[prop(&STEREO, b"DSD "), made::chunk(b"DSD ", &data)].concat(), tiny])] {
            let file = Temp::new(&format!("many-{name}.dff"), &dff(&chunks));
            assert!(read(&mut Reader::open(file.path()).unwrap(), 0) == data, "{name}");
        }
        // What comes after them isn't looked for.
        let file = Temp::new("many-before.dff", &dff(&[parts, made::chunk(b"DSD ", &data)]));
        assert!(Reader::open(file.path()).is_none());
    }

    #[test]
    fn dst_files_that_were_cut_off() {
        let frames: Vec<Vec<u8>> = (0..30).map(|i| vec![i; 300 + 7 * i as usize]).collect();
        let good = dff(&[prop(&STEREO, b"DST "), packed(30, &frames)]);
        let at: Vec<usize> = good.windows(4).enumerate().filter(|(_, w)| w == b"DSTF").map(|(i, _)| i).collect();
        let mut nameless = good.clone();
        let count = good.windows(4).position(|w| w == b"FRTE").unwrap() + 12;
        nameless[count..count + 4].fill(0);
        let mut boasting = nameless.clone();
        boasting[count..count + 4].fill(0xff);
        for (name, bytes, n) in [("whole", &good[..], 30), ("cut", &good[..at[20] + 50], 20), ("header", &good[..at[20] + 5], 20), ("nameless", &nameless, 30), ("boasting", &boasting, 30)] {
            let file = Temp::new(&format!("dst-{name}.dff"), bytes);
            let mut r = Reader::open(file.path()).unwrap_or_else(|| panic!("{name}: refused"));
            r.count().unwrap();
            assert_eq!(r.len(), n * 4704, "{name}");
            for from in [0, n - 1, 3] {
                r.seek_to(from * 4704).unwrap();
                for want in &frames[from as usize..n as usize] {
                    assert!(&r.read().unwrap().unwrap() == want, "{name}");
                }
                assert!(r.read().unwrap().is_none(), "{name}");
            }
        }
    }

    /// A seek that fails leaves the reader where it was.
    #[test]
    fn failed_seeks_change_nothing() {
        let frames: Vec<Vec<u8>> = (0..400).map(|i| vec![i as u8; 1501]).collect();
        let good = dff(&[prop(&STEREO, b"DST "), packed(400, &frames)]);
        let file = Temp::new("dst-seek.dff", &good);
        let mut r = Reader::open(file.path()).unwrap();
        r.file = BufReader::with_capacity(4096, File::open(file.path()).unwrap());
        r.seek_to(0).unwrap();
        for want in &frames[..5] {
            assert!(&r.read().unwrap().unwrap() == want);
        }
        std::fs::OpenOptions::new().write(true).open(&file.0).unwrap().set_len(100_000).unwrap();
        assert!(r.seek_to(300 * 4704).is_err());
        std::fs::write(&file.0, &good).unwrap();
        for want in &frames[5..] {
            assert!(&r.read().unwrap().unwrap() == want);
        }
    }
}
