//! Matroska files of one audio track (RFC 9559), for what the converter puts there: FLAC from its encoder, and a source's own packets
//! (`original`). The parts are in the order in which a player wants them, with the places of clusters at the end.

use crate::demux::mkv::id;
use crate::demux::samples::{self, Samples};
use crate::demux::{Codec, Packet, Params, Picture};
use anyhow::{bail, ensure, Context, Result};
use std::io::{Read, Seek, SeekFrom, Write};

/// Nanoseconds in the file's ticks. All players can do with milliseconds.
const TICK: f64 = 1e6;
/// A cluster ends before a packet with which playing can begin once it has so many ticks or bytes, and in any case where a block's
/// time, 16 bits after the cluster's, would go over.
const LONG: i64 = 5000;
const LARGE: usize = 5 << 20;
const MOST: i64 = 32_000;

const EBML_VERSION: u32 = 0x4286;
const EBML_READ: u32 = 0x42f7;
const EBML_ID_LENGTH: u32 = 0x42f2;
const EBML_SIZE_LENGTH: u32 = 0x42f3;
const DOC_VERSION: u32 = 0x4287;
const DOC_READ: u32 = 0x4285;
const WRITER: u32 = 0x5741;
const LACING: u32 = 0x9c;
const PREROLL: u32 = 0x56bb;
const FILE_UID: u32 = 0x46ae;
const CUE_TRACK: u32 = 0xf7;

/// An element. Its id has the length in it.
fn put(to: &mut Vec<u8>, id: u32, body: &[u8]) {
    to.extend(id.to_be_bytes().iter().skip_while(|b| **b == 0));
    let n = body.len() as u64;
    // All ones would be an unknown size.
    let bytes = (1..8).find(|b| n < (1 << (7 * b)) - 1).unwrap_or(8);
    to.extend_from_slice(&(n | 1 << (7 * bytes)).to_be_bytes()[8 - bytes..]);
    to.extend_from_slice(body);
}

fn uint(to: &mut Vec<u8>, id: u32, v: u64) {
    let b = v.to_be_bytes();
    put(to, id, &b[b.iter().position(|b| *b != 0).unwrap_or(7)..]);
}

fn float(to: &mut Vec<u8>, id: u32, v: f64) {
    put(to, id, &v.to_be_bytes());
}

fn list(to: &mut Vec<u8>, id: u32, fill: impl FnOnce(&mut Vec<u8>)) {
    let mut body = Vec::new();
    fill(&mut body);
    put(to, id, &body);
}

/// The track's name for its codec, and its configuration. None where the format has no place for it.
fn named(p: &Params) -> Option<(&'static str, Vec<u8>)> {
    let extra = || p.extra.clone();
    Some(match p.codec? {
        Codec::Flac => ("A_FLAC", flac_head(p.extra.get(..34)?, p.mask)),
        // Without the sizes and names that may stand before it.
        Codec::Alac => ("A_ALAC", {
            let mut b = &p.extra[..];
            while let Some(b"frma" | b"alac") = b.get(4..8) {
                b = b.get(12..)?;
            }
            b.to_vec()
        }),
        Codec::Aac if !p.extra.is_empty() => ("A_AAC", extra()),
        Codec::Opus => ("A_OPUS", extra()),
        Codec::Vorbis => ("A_VORBIS", extra()),
        Codec::WavPack => ("A_WAVPACK4", vec![0x10, 0x04]),
        Codec::Ac3 => ("A_AC3", vec![]),
        Codec::Eac3 => ("A_EAC3", vec![]),
        Codec::Dts => ("A_DTS", vec![]),
        Codec::Mlp => ("A_MLP", vec![]),
        Codec::TrueHd => ("A_TRUEHD", vec![]),
        Codec::Mp3 => ("A_MPEG/L3", vec![]),
        Codec::Mp2 => ("A_MPEG/L2", vec![]),
        Codec::Other("mp1") => ("A_MPEG/L1", vec![]),
        _ => return None,
    })
}

/// What a FLAC file begins with: the stream info, and the speakers where they aren't the usual ones for so many channels.
fn flac_head(info: &[u8], mask: u64) -> Vec<u8> {
    let mut head = b"fLaC".to_vec();
    let mut block = |kind: u8, body: &[u8]| {
        head.push(kind);
        head.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        head.extend_from_slice(body);
    };
    if mask == 0 {
        block(0x80, info);
    } else {
        block(0, info);
        let text = format!("WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x{mask:X}");
        let long = |s: &str| (s.len() as u32).to_le_bytes();
        block(0x84, &[&long("barfoo")[..], b"barfoo", &1u32.to_le_bytes(), &long(&text), text.as_bytes()].concat());
    }
    head
}

/// Where the stream info is in that.
const INFO_AT: u64 = 8;

/// What a file is begun with.
pub struct Begin<'a> {
    pub params: &'a Params,
    /// Samples before the sound, which players leave out.
    pub delay: u64,
    /// Under FFmpeg's names, as `tags::ffmpeg_pairs` gives them.
    pub tags: &'a [(String, String)],
    pub pictures: &'a [Picture],
}

pub struct Writer<W> {
    to: W,
    /// Samples a second, by which all times are.
    rate: f64,
    /// Where the segment's contents begin; the places of its size, its length and that of its cues, and of the codec's configuration.
    body: u64,
    duration_at: u64,
    cues_at: u64,
    private_at: u64,
    private_len: usize,
    /// The cluster being made, and its time.
    cluster: Vec<u8>,
    begun: Option<i64>,
    last: i64,
    /// Where the next cluster goes, and the times and places of those before.
    at: u64,
    cues: Vec<(i64, u64)>,
}

impl<W: Write + Seek> Writer<W> {
    pub fn new(mut to: W, b: &Begin) -> Result<Self> {
        let p = b.params;
        let codec = p.codec.context("a stream without a codec")?;
        let (name, private) = named(p).with_context(|| format!("Matroska has no place for {}", codec.name()))?;
        ensure!(p.rate > 0 && p.channels > 0, "a stream without a sample rate or channels");
        let nanos = |samples: u64| (samples as f64 * 1e9 / f64::from(p.rate)).round() as u64;

        let mut head = Vec::new();
        list(&mut head, id::EBML, |e| {
            for (id, v) in [(EBML_VERSION, 1), (EBML_READ, 1), (EBML_ID_LENGTH, 4), (EBML_SIZE_LENGTH, 8)] {
                uint(e, id, v);
            }
            put(e, id::DOC_TYPE, b"matroska");
            uint(e, DOC_VERSION, 4);
            uint(e, DOC_READ, 2);
        });
        head.extend(id::SEGMENT.to_be_bytes());
        // Unknown until the end.
        head.extend((u64::MAX >> 7).to_be_bytes());
        let body = head.len() as u64;

        let mut info = Vec::new();
        uint(&mut info, id::SCALE, TICK as u64);
        let title = b.tags.iter().find(|(k, v)| k.eq_ignore_ascii_case("title") && !v.is_empty());
        if let Some((_, v)) = title {
            put(&mut info, id::TITLE, v.as_bytes());
        }
        let program = concat!("barfoo ", env!("CARGO_PKG_VERSION"));
        put(&mut info, id::MUXER, program.as_bytes());
        put(&mut info, WRITER, program.as_bytes());
        float(&mut info, id::DURATION, 0.0);

        let mut track = Vec::new();
        uint(&mut track, id::NUMBER, 1);
        uint(&mut track, id::UID, 1);
        uint(&mut track, id::KIND, 2);
        uint(&mut track, LACING, 0);
        put(&mut track, id::CODEC, name.as_bytes());
        // Only where all packets are alike.
        let each = match codec {
            Codec::Mlp | Codec::TrueHd => u64::from(40 * (p.rate / 44_100)),
            Codec::Ac3 => 1536,
            _ => 0,
        };
        if each > 0 {
            uint(&mut track, id::EACH, nanos(each));
        }
        if b.delay > 0 {
            uint(&mut track, id::DELAY, nanos(b.delay));
        }
        if codec == Codec::Opus {
            uint(&mut track, PREROLL, 80_000_000);
        }
        list(&mut track, id::AUDIO, |a| {
            float(a, id::RATE, p.rate.into());
            uint(a, id::CHANNELS, p.channels.into());
            if p.bits > 0 && !matches!(codec, Codec::Ac3 | Codec::Eac3 | Codec::Aac | Codec::Mp2 | Codec::Mp3 | Codec::Opus | Codec::Vorbis) {
                uint(a, id::BITS, p.bits.into());
            }
        });
        // Last, so that its place can be told from the end.
        if !private.is_empty() {
            put(&mut track, id::PRIVATE, &private);
        }

        let mut parts = Vec::new();
        list(&mut parts, id::INFO, |i| i.extend(info));
        let duration_at = parts.len() as u64 - 8;
        let mut places = vec![(id::INFO, 0), (id::TRACKS, parts.len() as u64)];
        list(&mut parts, id::TRACKS, |t| put(t, id::TRACK, &track));
        let private_at = (parts.len() - private.len()) as u64;
        let tags: Vec<_> = b.tags.iter().filter(|(k, v)| !k.is_empty() && !v.is_empty() && !k.eq_ignore_ascii_case("title")).collect();
        if !tags.is_empty() {
            places.push((id::TAGS, parts.len() as u64));
            list(&mut parts, id::TAGS, |t| list(t, id::TAG, |t| {
                put(t, id::TARGETS, &[]);
                for (k, v) in tags {
                    let key = match k.to_ascii_lowercase().as_str() {
                        "track" => "PART_NUMBER".to_string(),
                        "performer" => "LEAD_PERFORMER".to_string(),
                        _ => k.to_uppercase().replace(' ', "_"),
                    };
                    list(t, id::SIMPLE_TAG, |s| {
                        put(s, id::TAG_NAME, key.as_bytes());
                        put(s, id::TAG_TEXT, v.as_bytes());
                    });
                }
            }));
        }
        if !b.pictures.is_empty() {
            places.push((id::ATTACHMENTS, parts.len() as u64));
            let mut cover = false;
            list(&mut parts, id::ATTACHMENTS, |a| {
                for (i, p) in b.pictures.iter().enumerate() {
                    let ext = match p.mime.as_str() { "image/png" => "png", "image/gif" => "gif", "image/webp" => "webp", "image/bmp" => "bmp", _ => "jpg" };
                    // The format's own name for the front cover.
                    let front = p.kind == 3 && !std::mem::replace(&mut cover, true);
                    list(a, id::FILE, |f| {
                        if !p.description.is_empty() {
                            put(f, id::FILE_ABOUT, p.description.as_bytes());
                        }
                        put(f, id::FILE_NAME, if front { format!("cover.{ext}") } else { format!("picture{}.{ext}", i + 1) }.as_bytes());
                        put(f, id::FILE_MIME, if p.mime.starts_with("image/") { &p.mime } else { "image/jpeg" }.as_bytes());
                        put(f, id::FILE_DATA, &p.data);
                        uint(f, FILE_UID, i as u64 + 1);
                    });
                }
            });
        }

        // The list of contents, whose length doesn't depend on the places in it.
        places.push((id::CUES, 0));
        let contents = |by: u64| {
            let mut seek = Vec::new();
            list(&mut seek, id::SEEK_HEAD, |h| for (id, at) in &places {
                list(h, id::SEEK, |s| {
                    put(s, id::SEEK_ID, &id.to_be_bytes());
                    put(s, id::SEEK_POSITION, &(at + by).to_be_bytes());
                });
            });
            seek
        };
        let seek = contents(contents(0).len() as u64);
        head.extend(&seek);
        let from = head.len() as u64;
        head.extend(parts);
        to.write_all(&head)?;
        Ok(Writer {
            to, rate: p.rate.into(), body, duration_at: from + duration_at, cues_at: from - 8, private_at: from + private_at, private_len: private.len(),
            cluster: Vec::new(), begun: None, last: 0, at: head.len() as u64, cues: Vec::new(),
        })
    }

    fn ticks(&self, samples: f64) -> i64 {
        (samples / self.rate * 1e9 / TICK).round() as i64
    }

    /// A packet that begins at `at`, counted in samples from the first one's beginning, and lasts for `frames`. `key`: playing can begin with
    /// it. `unheard`: so many samples at its end aren't to be heard.
    pub fn write(&mut self, data: &[u8], at: f64, frames: u32, key: bool, unheard: u32) -> Result<()> {
        let time = self.ticks(at).max(self.last);
        self.last = time;
        if self.begun.is_some_and(|b| time - b > MOST || key && (time - b >= LONG || self.cluster.len() >= LARGE)) {
            self.close()?;
        }
        let begun = *self.begun.get_or_insert(time);
        let mut block = Vec::with_capacity(data.len() + 4);
        block.push(0x81);
        block.extend(((time - begun) as i16).to_be_bytes());
        if unheard == 0 {
            block.push(if key { 0x80 } else { 0 });
            block.extend_from_slice(data);
            put(&mut self.cluster, id::SIMPLE, &block);
        } else {
            block.push(0);
            block.extend_from_slice(data);
            let padding = (f64::from(unheard.min(frames)) * 1e9 / self.rate).round() as i64;
            list(&mut self.cluster, id::GROUP, |g| {
                put(g, id::BLOCK, &block);
                put(g, id::PADDING, &padding.to_be_bytes());
            });
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        let Some(begun) = self.begun.take() else { return Ok(()) };
        let mut head = Vec::new();
        uint(&mut head, id::TIMESTAMP, begun as u64);
        head.append(&mut self.cluster);
        let mut whole = Vec::with_capacity(head.len() + 12);
        put(&mut whole, id::CLUSTER, &head);
        self.to.write_all(&whole)?;
        self.cues.push((begun, self.at - self.body));
        self.at += whole.len() as u64;
        // Its memory is used again.
        head.clear();
        self.cluster = head;
        Ok(())
    }

    fn over(&mut self, at: u64, with: &[u8]) -> Result<()> {
        self.to.seek(SeekFrom::Start(at))?;
        self.to.write_all(with)?;
        Ok(())
    }

    /// `samples`: how long the sound is. `info`: FLAC's stream info, now that all is known of it.
    pub fn finish(mut self, samples: f64, info: Option<&[u8; 34]>) -> Result<W> {
        self.close()?;
        ensure!(!self.cues.is_empty(), "no audio found");
        let mut cues = Vec::new();
        list(&mut cues, id::CUES, |c| for (time, at) in &self.cues {
            list(c, id::CUE, |c| {
                uint(c, id::CUE_TIME, *time as u64);
                list(c, id::CUE_PLACE, |p| {
                    uint(p, CUE_TRACK, 1);
                    uint(p, id::CUE_CLUSTER, *at);
                });
            });
        });
        self.to.write_all(&cues)?;
        let end = self.at + cues.len() as u64;
        self.over(self.body - 8, &(end - self.body | 1 << 56).to_be_bytes())?;
        self.over(self.cues_at, &(self.at - self.body).to_be_bytes())?;
        self.over(self.duration_at, &(samples / self.rate * 1e9 / TICK).to_be_bytes())?;
        if let Some(info) = info.filter(|_| self.private_len >= 42) {
            self.over(self.private_at + INFO_AT, info)?;
        }
        self.to.seek(SeekFrom::Start(end))?;
        self.to.flush()?;
        Ok(self.to)
    }
}

/// Takes a FLAC encoder's file and makes a Matroska file of it. The encoder writes its head in one piece, then each frame, and at the
/// end goes back for the stream info.
pub struct FromFlac<'a, W> {
    to: Option<W>,
    out: Option<Writer<W>>,
    tags: &'a [(String, String)],
    pictures: &'a [Picture],
    counter: Samples,
    samples: u64,
    /// Where the encoder's file is written, and how long it is.
    at: u64,
    len: u64,
    info: [u8; 34],
}

impl<'a, W: Write + Seek> FromFlac<'a, W> {
    pub fn new(to: W, tags: &'a [(String, String)], pictures: &'a [Picture]) -> Self {
        FromFlac { to: Some(to), out: None, tags, pictures, counter: Samples::new(&Params { codec: Some(Codec::Flac), ..Default::default() }), samples: 0, at: 0, len: 0, info: [0; 34] }
    }

    fn take(&mut self, data: &[u8]) -> Result<()> {
        if self.at < self.len {
            ensure!(self.at == INFO_AT && data.len() == 34, "the encoder changed what it wrote");
            self.info.copy_from_slice(data);
        } else if let Some(out) = &mut self.out {
            let frames = self.counter.of(data);
            ensure!(frames > 0, "the encoder gave no FLAC frame");
            out.write(data, self.samples as f64, frames, true, 0)?;
            self.samples += u64::from(frames);
        } else {
            let info = data.get(8..42).filter(|_| data.starts_with(b"fLaC")).context("the encoder gave no head")?;
            self.info.copy_from_slice(info);
            let (rate, channels, bits) = samples::flac_info(info).context("the encoder gave no stream info")?;
            let params = Params { codec: Some(Codec::Flac), rate, channels, bits, mask: samples::flac_mask(data), extra: info.to_vec(), ..Default::default() };
            let to = self.to.take().context("no file")?;
            self.out = Some(Writer::new(to, &Begin { params: &params, delay: 0, tags: self.tags, pictures: self.pictures })?);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<W> {
        self.out.context("no audio found")?.finish(self.samples as f64, Some(&self.info))
    }
}

impl<W: Write + Seek> Write for FromFlac<'_, W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        // An error of the disk's keeps its kind.
        self.take(data).map_err(|e| e.downcast::<std::io::Error>().unwrap_or_else(std::io::Error::other))?;
        self.at += data.len() as u64;
        self.len = self.len.max(self.at);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<W> Seek for FromFlac<'_, W> {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        self.at = match to {
            SeekFrom::Start(at) => at,
            SeekFrom::Current(by) => self.at.saturating_add_signed(by),
            SeekFrom::End(by) => self.len.saturating_add_signed(by),
        };
        Ok(self.at)
    }
}

/// The frames of a FLAC file as they are.
pub struct FlacFrames<R> {
    from: R,
    /// What was read and not given out yet.
    buf: Vec<u8>,
    at: usize,
    ended: bool,
    counter: Samples,
    pub params: Params,
}

/// More than any frame has: eight channels of 65535 samples of 33 bits, stored as they are.
const LARGEST: usize = 18 << 20;

impl<R: Read> FlacFrames<R> {
    /// `from` is at the beginning of the file.
    pub fn new(from: R) -> Result<Self> {
        let mut f = FlacFrames { from, buf: Vec::new(), at: 0, ended: false, counter: Samples::new(&Params { codec: Some(Codec::Flac), ..Default::default() }), params: Params::default() };
        // An ID3 tag may stand in front.
        f.fill(10)?;
        if f.buf.starts_with(b"ID3") {
            let long = f.buf.get(6..10).context("no FLAC file")?.iter().fold(0usize, |n, b| n << 7 | usize::from(b & 127)) + 10;
            f.fill(long)?;
            f.at = long.min(f.buf.len());
        }
        f.fill(4)?;
        ensure!(f.rest().starts_with(b"fLaC"), "no FLAC file");
        let (mut from, mut last) = (4, false);
        while !last {
            f.fill(from + 4)?;
            let h: [u8; 4] = f.rest().get(from..from + 4).and_then(|h| h.try_into().ok()).context("damaged FLAC")?;
            last = h[0] & 0x80 != 0;
            from += 4 + u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize;
            f.fill(from)?;
            ensure!(f.rest().len() >= from, "damaged FLAC");
        }
        let head = &f.rest()[..from];
        let info = head.get(8..42).filter(|_| head[4] & 127 == 0).context("FLAC without its stream info")?;
        let (rate, channels, bits) = samples::flac_info(info).context("FLAC without its stream info")?;
        f.params = Params { codec: Some(Codec::Flac), rate, channels, bits, mask: samples::flac_mask(head), extra: info.to_vec(), ..Default::default() };
        f.at += from;
        Ok(f)
    }

    fn rest(&self) -> &[u8] {
        &self.buf[self.at..]
    }

    /// Has `want` bytes ready, or all there are.
    fn fill(&mut self, want: usize) -> Result<()> {
        if self.rest().len() >= want || self.ended {
            return Ok(());
        }
        self.buf.drain(..self.at);
        self.at = 0;
        while self.buf.len() < want {
            let n = (want - self.buf.len()).max(1 << 18) as u64;
            if (&mut self.from).take(n).read_to_end(&mut self.buf)? == 0 {
                self.ended = true;
                break;
            }
        }
        Ok(())
    }

    /// The next frame into `to`. False at the end.
    pub fn read(&mut self, to: &mut Packet) -> Result<bool> {
        self.fill(1 << 16)?;
        // ID3v1 and APEv2 tags may come behind the sound.
        if self.rest().is_empty() || self.ended && header(self.rest()).is_none() {
            return Ok(false);
        }
        ensure!(header(self.rest()).is_some(), "the FLAC file is damaged");
        // A frame ends where its checksum fits and another begins, or the sound ends.
        let (mut done, mut crc, mut from) = (0, 0u16, 16);
        let len = loop {
            let rest = self.rest();
            let next = (from..rest.len()).find(|&i| rest[i] == 0xff && (i + 16 > rest.len() && !self.ended || header(&rest[i..]).is_some()));
            match next {
                Some(i) if i + 16 <= rest.len() || self.ended => {
                    crc = crate::flac::crc::crc16_update(crc, &rest[done..i]);
                    done = i;
                    if crc == 0 {
                        break i;
                    }
                    from = i + 1;
                }
                _ if self.ended => break last(rest).context("the FLAC file is damaged, or cut off")?,
                _ => {
                    from = next.unwrap_or(rest.len());
                    let have = rest.len();
                    ensure!(have < LARGEST, "the FLAC file is damaged");
                    self.fill(have + (1 << 18))?;
                }
            }
        };
        to.data.clear();
        to.data.extend_from_slice(&self.rest()[..len]);
        to.frames = self.counter.of(&to.data);
        self.at += len;
        Ok(true)
    }
}

/// The length of the last frame, which only tags can follow.
fn last(rest: &[u8]) -> Option<usize> {
    if crate::flac::crc::crc16(rest) == 0 {
        return Some(rest.len());
    }
    let ends = |mark: &[u8]| (0..rest.len()).rev().filter(|i| rest[*i..].starts_with(mark)).collect::<Vec<_>>();
    [&b"TAG"[..], b"APETAGEX"].iter().flat_map(|m| ends(m)).find(|&i| crate::flac::crc::crc16(&rest[..i]) == 0)
}

/// Does a frame's header stand here (RFC 9639, 9.1)?
fn header(b: &[u8]) -> Option<()> {
    if b.len() < 6 || b[0] != 0xff || b[1] & 0xfe != 0xf8 || b[2] >> 4 == 0 || b[2] & 15 == 15 || b[3] & 1 != 0 || b[3] >> 4 > 10 {
        return None;
    }
    let mut n = 4 + match b[4].leading_ones() { 0 => 1, n @ 2..=7 => n as usize, _ => return None };
    n += match b[2] >> 4 { 6 => 1, 7 => 2, _ => 0 };
    n += match b[2] & 15 { 12 => 1, 13 | 14 => 2, _ => 0 };
    (crate::flac::crc::crc8(b.get(..n)?) == *b.get(n)?).then_some(())
}

/// The blocks of a WavPack file, as Matroska has them: without what the container says itself.
pub fn wavpack_block(mut blocks: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(blocks.len());
    while !blocks.is_empty() {
        let head = blocks.get(..32).filter(|h| h.starts_with(b"wvpk")).context("damaged WavPack")?;
        let long = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
        let (size, flags) = (long(4) as usize + 8, long(24));
        if size < 32 || size > blocks.len() {
            bail!("damaged WavPack");
        }
        if out.is_empty() {
            out.extend_from_slice(&head[20..24]);
        }
        out.extend_from_slice(&head[24..32]);
        if flags & 0x1800 != 0x1800 {
            out.extend(((size - 32) as u32).to_le_bytes());
        }
        out.extend_from_slice(&blocks[32..size]);
        blocks = &blocks[size..];
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests;
