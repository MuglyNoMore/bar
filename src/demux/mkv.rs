//! Matroska and WebM (RFC 9559), written in EBML (RFC 8794).
//!
//! Their times are rounded, to a millisecond as a rule. So the packets' samples are counted, and a block's time only tells whether
//! the count still holds. After a seek or damage the count begins anew (`Mkv::settle`): packets can only begin at multiples of a
//! step, and one of those fits a block's time, or the times of a few packets together where the steps are short.

use super::samples::{self, Samples};
use super::{frames, inflate, other, preroll, Codec, Demux, Info, Length, Packet, Params, Pcm, PcmKind, Picture, Reader, Stream, Want};
use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::ops::Range;

/// Elements' ids, with their length marks.
pub mod id {
    pub const EBML: u32 = 0x1a45_dfa3;
    pub const DOC_TYPE: u32 = 0x4282;
    pub const VOID: u32 = 0xec;
    pub const CRC: u32 = 0xbf;
    pub const SEGMENT: u32 = 0x1853_8067;

    pub const SEEK_HEAD: u32 = 0x114d_9b74;
    pub const SEEK: u32 = 0x4dbb;
    pub const SEEK_ID: u32 = 0x53ab;
    pub const SEEK_POSITION: u32 = 0x53ac;

    pub const INFO: u32 = 0x1549_a966;
    pub const SCALE: u32 = 0x2a_d7b1;
    pub const DURATION: u32 = 0x4489;
    pub const TITLE: u32 = 0x7ba9;
    pub const MUXER: u32 = 0x4d80;

    pub const TRACKS: u32 = 0x1654_ae6b;
    pub const TRACK: u32 = 0xae;
    pub const NUMBER: u32 = 0xd7;
    pub const UID: u32 = 0x73c5;
    pub const KIND: u32 = 0x83;
    pub const DEFAULT: u32 = 0x88;
    pub const EACH: u32 = 0x23_e383;
    pub const NAME: u32 = 0x536e;
    pub const LANGUAGE: u32 = 0x22_b59c;
    pub const CODEC: u32 = 0x86;
    pub const PRIVATE: u32 = 0x63a2;
    pub const DELAY: u32 = 0x56aa;
    pub const AUDIO: u32 = 0xe1;
    pub const RATE: u32 = 0xb5;
    pub const RATE_OUT: u32 = 0x78b5;
    pub const CHANNELS: u32 = 0x9f;
    pub const BITS: u32 = 0x6264;
    pub const ENCODINGS: u32 = 0x6d80;
    pub const ENCODING: u32 = 0x6240;
    pub const ORDER: u32 = 0x5031;
    pub const SCOPE: u32 = 0x5032;
    pub const ENCODING_KIND: u32 = 0x5033;
    pub const COMPRESSION: u32 = 0x5034;
    pub const ALGORITHM: u32 = 0x4254;
    pub const SETTINGS: u32 = 0x4255;

    pub const CLUSTER: u32 = 0x1f43_b675;
    pub const TIMESTAMP: u32 = 0xe7;
    pub const POSITION: u32 = 0xa7;
    pub const BEFORE: u32 = 0xab;
    pub const SILENT: u32 = 0x5854;
    pub const SIMPLE: u32 = 0xa3;
    pub const GROUP: u32 = 0xa0;
    pub const ENCRYPTED: u32 = 0xaf;
    pub const BLOCK: u32 = 0xa1;
    pub const PADDING: u32 = 0x75a2;

    pub const CUES: u32 = 0x1c53_bb6b;
    pub const CUE: u32 = 0xbb;
    pub const CUE_TIME: u32 = 0xb3;
    pub const CUE_PLACE: u32 = 0xb7;
    pub const CUE_CLUSTER: u32 = 0xf1;

    pub const CHAPTERS: u32 = 0x1043_a770;

    pub const ATTACHMENTS: u32 = 0x1941_a469;
    pub const FILE: u32 = 0x61a7;
    pub const FILE_ABOUT: u32 = 0x467e;
    pub const FILE_NAME: u32 = 0x466e;
    pub const FILE_MIME: u32 = 0x4660;
    pub const FILE_DATA: u32 = 0x465c;

    pub const TAGS: u32 = 0x1254_c367;
    pub const TAG: u32 = 0x7373;
    pub const TARGETS: u32 = 0x63c0;
    pub const TARGET_KIND: u32 = 0x63ca;
    pub const TARGET_TRACK: u32 = 0x63c5;
    pub const TARGET_CHAPTER: u32 = 0x63c4;
    pub const TARGET_FILE: u32 = 0x63c6;
    pub const SIMPLE_TAG: u32 = 0x67c8;
    pub const TAG_NAME: u32 = 0x45a3;
    pub const TAG_LANGUAGE: u32 = 0x447a;
    pub const TAG_DEFAULT: u32 = 0x4484;
    pub const TAG_TEXT: u32 = 0x4487;

    /// Those right inside a segment.
    pub fn outer(id: u32) -> bool {
        matches!(id, SEEK_HEAD | INFO | TRACKS | CLUSTER | CUES | CHAPTERS | ATTACHMENTS | TAGS)
    }

    /// What can follow a block.
    pub fn known(id: u32) -> bool {
        outer(id) || matches!(id, VOID | CRC | TIMESTAMP | POSITION | BEFORE | SILENT | SIMPLE | GROUP | ENCRYPTED | EBML | SEGMENT)
    }
}

/// The most bytes a block may have, a list of cues or tags, what an unpacked packet may, and what stood before every packet.
const BLOCK: u64 = 16 << 20;
const LIST: u64 = 64 << 20;
const UNPACKED: usize = 4 << 20;
const PREFIX: usize = 4 << 10;
/// The most tags of a file or a track, and the most tracks.
const MOST_TAGS: usize = 1000;
/// So many are looked at, those without a text too, and names with all that they are in are no longer than this.
const TAGS_SEEN: usize = 10_000;
/// How many times over a track may be packed.
const MOST_STEPS: usize = 8;
const MOST_TRACKS: usize = 200;

/// A number of up to eight bytes, whose first says how many, and those. All its bits set mean that something isn't known: None.
fn number(b: &[u8]) -> Option<(Option<u64>, usize)> {
    let n = b.first()?.leading_zeros() as usize + 1;
    let whole = b.get(..n).filter(|_| n <= 8)?.iter().fold(0u64, |v, b| v << 8 | u64::from(*b));
    let mask = (1u64 << (7 * n)) - 1;
    Some((Some(whole & mask).filter(|v| *v < mask), n))
}

/// An element's id, its size and the bytes that say so.
fn head(b: &[u8]) -> Option<(u32, Option<u64>, usize)> {
    let n = b.first()?.leading_zeros() as usize + 1;
    let id = b.get(..n).filter(|_| n <= 4)?.iter().fold(0, |v, b| v << 8 | u32::from(*b));
    let (size, m) = number(&b[n..])?;
    Some((id, size, n + m))
}

/// The elements in `b`, up to one that isn't whole.
fn elements(mut b: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    std::iter::from_fn(move || {
        let (id, size, n) = head(b)?;
        let (data, rest) = b[n..].split_at_checked(usize::try_from(size?).ok()?)?;
        b = rest;
        Some((id, data))
    })
}

fn uint(b: &[u8]) -> u64 {
    b.iter().fold(0, |v, b| v << 8 | u64::from(*b))
}

fn sint(b: &[u8]) -> i64 {
    match b.len() {
        n @ 1..=8 => (uint(b) << (64 - 8 * n)) as i64 >> (64 - 8 * n),
        _ => 0,
    }
}

fn float(b: &[u8]) -> f64 {
    match b.len() {
        4 => f32::from_bits(uint(b) as u32).into(),
        8 => f64::from_bits(uint(b)),
        _ => 0.0,
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b.split(|b| *b == 0).next().unwrap_or_default()).into_owned()
}

/// How to get back what was packed.
#[derive(Clone, Debug)]
enum Unpack {
    /// The same bytes stood at the start of every packet.
    Prefix(Vec<u8>),
    Zlib,
}

/// A track as the file describes it.
struct Entry {
    number: u64,
    uid: u64,
    kind: u64,
    default: bool,
    /// Nanoseconds: of a packet, and of what comes before the sound.
    each: u64,
    delay: u64,
    name: String,
    language: String,
    codec: String,
    private: Vec<u8>,
    rate: f64,
    rate_out: f64,
    channels: u64,
    bits: u64,
    unpack: Vec<Unpack>,
    /// How many times over it is packed, its configuration or its packets.
    steps: usize,
    /// Why it can't be read.
    refused: Option<String>,
}

impl Entry {
    fn parse(b: &[u8]) -> Self {
        let mut e = Entry {
            number: 0, uid: 0, kind: 0, default: true, each: 0, delay: 0, name: String::new(), language: "eng".into(), codec: String::new(), private: vec![],
            rate: 8000.0, rate_out: 0.0, channels: 1, bits: 0, unpack: vec![], steps: 0, refused: None,
        };
        // An empty element stands for its default.
        for (id, b) in elements(b).filter(|e| !e.1.is_empty()) {
            match id {
                id::NUMBER => e.number = uint(b),
                id::UID => e.uid = uint(b),
                id::KIND => e.kind = uint(b),
                id::DEFAULT => e.default = uint(b) != 0,
                id::EACH => e.each = uint(b),
                id::DELAY => e.delay = uint(b),
                id::NAME => e.name = text(b),
                id::LANGUAGE => e.language = text(b),
                id::CODEC => e.codec = text(b),
                id::PRIVATE => e.private = b.to_vec(),
                id::AUDIO => {
                    for (id, b) in elements(b).filter(|e| !e.1.is_empty()) {
                        match id {
                            id::RATE => e.rate = float(b),
                            id::RATE_OUT => e.rate_out = float(b),
                            id::CHANNELS => e.channels = uint(b),
                            id::BITS => e.bits = uint(b),
                            _ => {}
                        }
                    }
                }
                id::ENCODINGS => e.encodings(b),
                _ => {}
            }
        }
        e
    }

    fn encodings(&mut self, b: &[u8]) {
        let mut all = vec![];
        for (_, b) in elements(b).filter(|e| e.0 == id::ENCODING) {
            let (mut order, mut scope, mut kind, mut algorithm, mut settings) = (0, 1, 0, 0, &[][..]);
            for (id, b) in elements(b).filter(|e| !e.1.is_empty()) {
                match id {
                    id::ORDER => order = uint(b),
                    id::SCOPE => scope = uint(b),
                    id::ENCODING_KIND => kind = uint(b),
                    id::COMPRESSION => {
                        for (id, b) in elements(b) {
                            match id {
                                id::ALGORITHM => algorithm = uint(b),
                                id::SETTINGS => settings = b,
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            all.push((order, scope, match (kind, algorithm) {
                (0, 0) => Ok(Unpack::Zlib),
                (0, 1) => Err("compressed with bzip2"),
                (0, 2) => Err("compressed with LZO"),
                (0, 3) if settings.len() <= PREFIX => Ok(Unpack::Prefix(settings.to_vec())),
                (0, _) => Err("compressed in an unknown way"),
                _ => Err("encrypted"),
            }));
        }
        self.steps += all.len();
        if self.steps > MOST_STEPS {
            return self.refused = Some("the track is packed too many times over".into());
        }
        // What was done last comes off first.
        all.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (_, scope, how) in all {
            let how = match how {
                Ok(how) => how,
                Err(why) => return self.refused = Some(format!("the track is {why}")),
            };
            if scope & 2 != 0 {
                match unpack(std::slice::from_ref(&how), &self.private) {
                    Ok(p) => self.private = p,
                    Err(e) => return self.refused = Some(format!("the codec's configuration: {e}")),
                }
            }
            if scope & 1 != 0 {
                self.unpack.push(how);
            }
        }
    }

    /// What the decoder is told, or why there is none.
    fn params(&self) -> Result<Params> {
        if let Some(why) = &self.refused {
            bail!("{why}");
        }
        let whole = |rate: f64| if (1.0..=1e8).contains(&rate) { rate.round() as u32 } else { 0 };
        let mut p = Params {
            rate: Some(whole(self.rate_out)).filter(|r| *r > 0).unwrap_or(match whole(self.rate) { 0 => 8000, r => r }),
            channels: self.channels.min(255) as u16,
            bits: self.bits.min(64) as u8,
            ..Default::default()
        };
        let pcm = |kind, big| match self.bits {
            1..=64 => Ok(Codec::Pcm(Pcm { bits: match self.bits.div_ceil(8) as u8 * 8 { n @ ..=32 => n, _ => 64 }, kind, big })),
            n => bail!("PCM of {n} bits"),
        };
        let private = &self.private;
        // Some have more after a second stroke, of which only AAC's matters.
        let short = self.codec.split('/').next().unwrap_or_default();
        p.codec = Some(match (self.codec.as_str(), short) {
            ("A_PCM/INT/LIT" | "A_PCM/INT/BIG", _) if self.bits <= 8 => pcm(PcmKind::Unsigned, false)?,
            ("A_PCM/INT/LIT", _) => pcm(PcmKind::Signed, false)?,
            ("A_PCM/INT/BIG", _) => pcm(PcmKind::Signed, true)?,
            ("A_PCM/FLOAT/IEEE", _) if matches!(self.bits, 32 | 64) => pcm(PcmKind::Float, false)?,
            ("A_MPEG/L1", _) => const { other("mp1") },
            ("A_MPEG/L2", _) => Codec::Mp2,
            ("A_MPEG/L3", _) => Codec::Mp3,
            (_, "A_AC3") => Codec::Ac3,
            (_, "A_EAC3") => Codec::Eac3,
            (_, "A_DTS") => Codec::Dts,
            (_, "A_MLP") => Codec::Mlp,
            (_, "A_TRUEHD") => Codec::TrueHd,
            (_, "A_AAC") => {
                p.extra = if private.is_empty() { aac(&self.codec, whole(self.rate), p.rate, p.channels) } else { private.clone() };
                Codec::Aac
            }
            (_, "A_FLAC") => {
                let info = if private.starts_with(b"fLaC") { private.get(8..42) } else { private.get(..34) };
                let Some(info) = info else { bail!("FLAC without its stream info") };
                p.extra = info.to_vec();
                p.mask = samples::flac_mask(private);
                Codec::Flac
            }
            (_, "A_ALAC") => {
                p.extra = private.clone();
                Codec::Alac
            }
            (_, "A_OPUS") => {
                p.extra = if private.starts_with(b"OpusHead") && private.len() >= 19 {
                    private.clone()
                } else if (1..=2).contains(&p.channels) {
                    [&b"OpusHead\x01"[..], &[p.channels as u8, 0, 0], &48_000u32.to_le_bytes(), &[0, 0, 0]].concat()
                } else {
                    bail!("Opus without its header")
                };
                Codec::Opus
            }
            (_, "A_VORBIS") => {
                p.extra = private.clone();
                Codec::Vorbis
            }
            (_, "A_TTA1") => {
                p.extra = tta(p.channels, p.bits, p.rate);
                Codec::Tta
            }
            (_, "A_WAVPACK4") => Codec::WavPack,
            // Their header is somewhere in there, and the decoders look for it.
            ("A_QUICKTIME/QDM2", _) => {
                p.extra = private.clone();
                const { other("qdm2") }
            }
            ("A_QUICKTIME/QDMC", _) => {
                p.extra = private.clone();
                const { other("qdmc") }
            }
            ("A_MS/ACM", _) => acm(private, &mut p)?,
            ("", _) => bail!("a track that doesn't name its codec"),
            (name, _) => bail!("the codec {name}, which barfoo can't play"),
        });
        // Their own headers know better than the container.
        match p.codec {
            Some(Codec::Flac) => if let Some(told) = samples::flac_info(&p.extra) {
                (p.rate, p.channels, p.bits) = told;
            },
            Some(Codec::Alac) => match samples::alac(&p.extra) {
                Some(a) if a.rate > 0 && a.channels > 0 => (p.rate, p.channels, p.bits) = (a.rate, a.channels, a.bits),
                Some(_) => {}
                None => bail!("ALAC without its configuration"),
            },
            Some(Codec::Opus) => (p.rate, p.channels) = (48_000, p.extra[9].into()),
            Some(Codec::Vorbis) => match samples::headers(&p.extra) {
                Some([id, ..]) if id.len() >= 30 => (p.rate, p.channels) = (u32::from_le_bytes([id[12], id[13], id[14], id[15]]), id[11].into()),
                _ => bail!("Vorbis without its headers"),
            },
            Some(Codec::Aac) => if let Some(a) = samples::Aac::parse(&p.extra) {
                p.rate = p.rate.max(a.rate);
                // One channel with parametric stereo comes out as two, which only the container may say.
                if a.channels > 0 && (a.channels, p.channels) != (1, 2) {
                    p.channels = a.channels;
                }
            },
            _ => {}
        }
        Ok(p)
    }
}

/// The configuration that old files put into the codec's name, as in A_AAC/MPEG4/LC/SBR. Nothing where they don't.
fn aac(name: &str, core: u32, rate: u32, channels: u16) -> Vec<u8> {
    const RATES: [u32; 13] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350];
    let at = |rate: u32| RATES.iter().position(|r| rate >= *r).unwrap_or(12) as u16;
    let mut parts = name.split('/').skip(2);
    let kind = match parts.next() { Some("MAIN") => 1, Some("LC") => 2, Some("SSR") => 3, Some("LTP") => 4, _ => return vec![] };
    let mut v = (kind << 11 | at(core) << 7 | channels.min(7) << 3).to_be_bytes().to_vec();
    if parts.next() == Some("SBR") {
        // The mark for it, SBR's number and that it is there, then the rate.
        v.extend([0x56, 0xe5, 0x80 | (at(rate.max(core)) << 3) as u8]);
    }
    v
}

/// The head of a TTA file, which Matroska leaves out. How long the file was isn't known here.
fn tta(channels: u16, bits: u8, rate: u32) -> Vec<u8> {
    let mut v = [&b"TTA1\x01\0"[..], &channels.to_le_bytes(), &u16::from(bits).to_le_bytes(), &rate.to_le_bytes(), &[0; 4]].concat();
    let mut c = flate2::Crc::new();
    c.update(&v);
    v.extend(c.sum().to_le_bytes());
    v
}

/// The codec of a WAVEFORMATEX, which Matroska takes for all it has no name for.
fn acm(b: &[u8], p: &mut Params) -> Result<Codec> {
    *p = super::riff::format(b, false)?;
    p.bits = p.bits.min(64);
    let Some(codec) = p.codec else { bail!("an audio format without a codec") };
    if matches!(codec, Codec::Mp2 | Codec::Mp3 | Codec::Ac3 | Codec::Eac3 | Codec::Dts) {
        p.extra.clear();
    }
    Ok(codec)
}

fn unpack(how: &[Unpack], data: &[u8]) -> Result<Vec<u8>> {
    let mut data = data.to_vec();
    for h in how {
        data = match h {
            Unpack::Prefix(p) => [&p[..], &data].concat(),
            Unpack::Zlib => inflate::inflate(&data, UNPACKED)?,
        };
    }
    Ok(data)
}

/// WavPack's blocks lose what the container has when they go into it. These are whole ones again, but for the place in the stream.
fn wavpack(version: u16, mut b: &[u8], to: &mut Vec<u8>) -> Option<()> {
    let take = |b: &mut &[u8]| {
        let (v, rest) = b.split_first_chunk::<4>()?;
        *b = rest;
        Some(u32::from_le_bytes(*v))
    };
    let frames = take(&mut b)?;
    while !b.is_empty() {
        let (flags, crc) = (take(&mut b)?, take(&mut b)?);
        // A block that is the only one for its samples doesn't say how long it is.
        let size = if flags & 0x1800 == 0x1800 { b.len() } else { take(&mut b)? as usize };
        let (data, rest) = b.split_at_checked(size)?;
        to.extend(b"wvpk");
        to.extend((size as u32 + 24).to_le_bytes());
        to.extend(version.to_le_bytes());
        to.extend([0; 10]);
        [frames, flags, crc].iter().for_each(|v| to.extend(v.to_le_bytes()));
        to.extend(data);
        b = rest;
    }
    Some(())
}

/// The samples in one of the file's ticks of `scale` nanoseconds, rounded up.
fn ticks(scale: u64, rate: u32) -> i64 {
    (u128::from(scale) * u128::from(rate)).div_ceil(1_000_000_000).min(1 << 40) as i64
}

/// What is needed of a track to read it.
struct Track {
    number: u64,
    uid: u64,
    unpack: Vec<Unpack>,
    /// The version of WavPack's blocks.
    version: u16,
    samples: Samples,
    /// Nanoseconds: of a packet, and of what comes before the sound.
    lasts: u64,
    delay: u64,
    /// The samples in the first packet.
    frames: u32,
    /// Packets begin at multiples of this many samples from the first one, if it isn't 0.
    step: u32,
    /// The file's time where the count begins, and the count there: below 0 by what comes before the sound.
    origin: i64,
    base: i64,
    /// Samples the file's times are apart at least, rounded up, and by how many they are later than the count on average.
    tick: i64,
    bias: f64,
    /// How many packets with a time it takes to tell where one begins.
    enough: usize,
}

impl Track {
    /// What a time of the file is in samples, as far as it can tell. Kept where samples can still be added to it.
    fn at(&self, stamp: i64, scale: u64, rate: u32) -> f64 {
        const FAR: f64 = (1u64 << 60) as f64;
        (self.base as f64 + stamp.saturating_sub(self.origin) as f64 * scale as f64 * f64::from(rate) / 1e9).clamp(-FAR, FAR)
    }
}

/// A block, found but not read.
#[derive(Clone, Copy, Debug)]
struct Block {
    /// Where its element begins, and the time of its cluster.
    pos: u64,
    cluster: i64,
    track: u64,
    /// In the file's ticks.
    stamp: i64,
    flags: u8,
    /// What follows its header.
    at: u64,
    size: usize,
    /// Nanoseconds that aren't to be heard at its end.
    padding: i64,
}

/// A packet within the block read last.
struct Lace {
    range: Range<usize>,
    stamp: Option<i64>,
    padding: i64,
}

/// When a packet was by the file, and what isn't to be heard of it.
#[derive(Clone, Copy, Debug)]
struct Raw {
    stamp: Option<i64>,
    padding: i64,
}

/// An element's place: `body` to `end` is what is in it.
#[derive(Clone, Copy, Debug)]
struct Element {
    id: u32,
    body: u64,
    end: u64,
}

pub struct Mkv {
    r: Reader,
    info: Info,
    tracks: Vec<Track>,
    chosen: usize,
    /// Nanoseconds a tick.
    scale: u64,
    /// The segment, and its first cluster.
    body: u64,
    end: Option<u64>,
    first: u64,
    /// Where the cues are, until they are read, and the clusters' times and places that are known, in their order.
    cues_at: Option<u64>,
    marks: Vec<(i64, u64)>,

    /// The next element, and the time of the cluster it is in.
    pos: u64,
    cluster: Option<i64>,
    /// How far behind that the last block was, and whether damage since could have hidden that another cluster began.
    behind: i64,
    doubt: bool,
    lump: Vec<u8>,
    laces: VecDeque<Lace>,
    /// Packets read to find out their times.
    held: VecDeque<(Packet, Raw)>,
    /// Where the next packet begins, and whether that is certain.
    at: i64,
    sure: bool,
    damage: Vec<i64>,
}

/// What the segment has besides clusters.
#[derive(Default)]
struct Parts {
    entries: Vec<Entry>,
    duration: f64,
    tags: Vec<Vec<u8>>,
    /// What the lists of contents name, and what was read.
    named: Vec<(u32, u64)>,
    done: Vec<u64>,
}

pub fn open(r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    Ok(Box::new(Mkv::open(r, want)?))
}

impl Mkv {
    fn open(r: Reader, want: Want) -> Result<Self> {
        let mut m = Mkv {
            r, info: Info::default(), tracks: vec![], chosen: 0, scale: 1_000_000, body: 0, end: None, first: 0, cues_at: None, marks: vec![],
            pos: 0, cluster: None, behind: 0, doubt: false, lump: vec![], laces: VecDeque::new(), held: VecDeque::new(), at: 0, sure: false, damage: vec![],
        };
        m.segment()?;
        let mut parts = Parts::default();
        m.contents(&mut parts, want)?;
        m.tracks(&parts)?;
        for t in &parts.tags {
            m.tags(t);
        }
        m.first_packets()?;
        m.lengths(parts.duration)?;
        m.damage.clear();
        m.select(0);
        Ok(m)
    }

    /// The element at `at`, if one can be there. One whose size isn't known has all that follows.
    fn element(&mut self, at: u64) -> Result<Option<Element>> {
        let len = self.r.len();
        // Lists can name places far behind the end, where seeking may be an error.
        if at >= len {
            return Ok(None);
        }
        self.r.seek(at)?;
        let Some((id, size, n)) = head(self.r.peek(12)?) else { return Ok(None) };
        let body = at + n as u64;
        Ok(Some(Element { id, body, end: size.map_or(len, |s| body.saturating_add(s)) }))
    }

    /// Finds the segment, whose elements everything else is.
    fn segment(&mut self) -> Result<()> {
        match self.element(0)? {
            Some(e) if e.id == id::EBML && e.end - e.body <= 4096 && e.end <= self.r.len() => {
                self.r.seek(e.body)?;
                let b = self.r.bytes(e.end - e.body)?;
                let kind = elements(&b).find(|e| e.0 == id::DOC_TYPE).map(|e| text(e.1));
                match kind {
                    Some(t) if t != "matroska" && t != "webm" => bail!("a file of the kind {t:?}, not Matroska"),
                    _ => self.body = e.end,
                }
            }
            _ => bail!("not Matroska"),
        }
        for _ in 0..16 {
            let Some(e) = self.element(self.body)? else { break };
            if e.id == id::SEGMENT {
                self.r.seek(self.body)?;
                self.end = head(self.r.peek(12)?).and_then(|h| h.1).map(|_| e.end);
                self.body = e.body;
                return Ok(());
            }
            self.body = e.end;
        }
        bail!("Matroska without a segment")
    }

    /// Reads all but the clusters, and finds the first of those.
    fn contents(&mut self, parts: &mut Parts, want: Want) -> Result<()> {
        let mut at = self.body;
        self.first = self.r.len();
        while let Some(e) = self.element(at)? {
            let len = self.r.len();
            if e.id == id::CLUSTER {
                self.first = at;
                break;
            }
            if e.end > len || !id::outer(e.id) && !matches!(e.id, id::VOID | id::CRC) {
                // Something is damaged: on with the next that is known.
                match self.search(at + 1, false)? {
                    Some(found) => at = found,
                    None => break,
                }
                continue;
            }
            self.part(e, parts, want)?;
            at = e.end;
        }
        // Their number grows if a list names another one.
        let mut i = 0;
        while let Some(&(id, at)) = parts.named.get(i).filter(|_| i < 64) {
            i += 1;
            if !parts.done.contains(&at) {
                if let Some(e) = self.element(at)?.filter(|e| e.id == id) {
                    self.part(e, parts, want)?;
                }
            }
        }
        Ok(())
    }

    /// A list that is short enough, or what there is of it in a file that is cut.
    fn list(&mut self, e: Element) -> Result<Vec<u8>> {
        self.r.seek(e.body)?;
        let n = (e.end - e.body).min(self.r.left());
        if n > LIST { Ok(vec![]) } else { self.r.bytes(n) }
    }

    fn part(&mut self, e: Element, parts: &mut Parts, want: Want) -> Result<()> {
        if matches!(e.id, id::TAGS | id::ATTACHMENTS) && want == Want::Audio {
            return Ok(());
        }
        // Lists give an element's place from its head on.
        parts.done.push(self.r.at());
        match e.id {
            id::SEEK_HEAD => {
                for (_, b) in elements(&self.list(e)?).filter(|e| e.0 == id::SEEK) {
                    let get = |id| elements(b).find(|e| e.0 == id).map(|e| uint(e.1));
                    if let (Some(id), Some(at)) = (get(id::SEEK_ID), get(id::SEEK_POSITION)) {
                        match id as u32 {
                            id::CUES => self.cues_at = self.cues_at.or(Some(self.body.saturating_add(at))),
                            id @ (id::SEEK_HEAD | id::INFO | id::TRACKS | id::TAGS | id::ATTACHMENTS) => parts.named.push((id, self.body.saturating_add(at))),
                            _ => {}
                        }
                    }
                }
            }
            id::INFO => {
                for (id, b) in elements(&self.list(e)?).filter(|e| !e.1.is_empty()) {
                    match id {
                        id::SCALE => self.scale = uint(b).clamp(1, 1 << 40),
                        id::DURATION => parts.duration = float(b),
                        id::TITLE => set(&mut self.info.tags, "title", text(b)),
                        id::MUXER => set(&mut self.info.tags, "encoder", text(b)),
                        _ => {}
                    }
                }
            }
            id::TRACKS if parts.entries.is_empty() => {
                parts.entries = elements(&self.list(e)?).filter(|e| e.0 == id::TRACK).take(MOST_TRACKS).map(|e| Entry::parse(e.1)).collect();
            }
            id::CUES => self.cues_at = Some(self.r.at()),
            id::TAGS if parts.tags.iter().map(Vec::len).sum::<usize>() < LIST as usize => parts.tags.push(self.list(e)?),
            id::ATTACHMENTS => self.attachments(e, want)?,
            _ => {}
        }
        Ok(())
    }

    /// The pictures among the attached files.
    fn attachments(&mut self, all: Element, want: Want) -> Result<()> {
        let mut at = all.body;
        while let Some(file) = self.element(at)?.filter(|e| at < all.end && e.end <= all.end && e.end <= self.r.len()) {
            at = file.end;
            if file.id != id::FILE {
                continue;
            }
            let (mut name, mut picture, mut data) = (String::new(), Picture { kind: 0, mime: String::new(), description: String::new(), data: vec![] }, None);
            let mut inside = file.body;
            while let Some(e) = self.element(inside)?.filter(|e| inside < file.end && e.end <= file.end) {
                inside = e.end;
                match e.id {
                    id::FILE_NAME => name = text(&self.list(e)?),
                    id::FILE_MIME => picture.mime = text(&self.list(e)?),
                    id::FILE_ABOUT => picture.description = text(&self.list(e)?),
                    id::FILE_DATA => data = Some(e),
                    _ => {}
                }
            }
            let Some(data) = data.filter(|d| picture.mime.starts_with("image/") && d.end > d.body) else { continue };
            self.info.picture_count += 1;
            if want == Want::Pictures {
                // The names the format itself sets: a wide one and small ones may come with the cover.
                let name = name.to_ascii_lowercase();
                picture.kind = if name.starts_with("cover.") { 3 } else { 0 };
                picture.data = self.list(data)?;
                self.info.pictures.push(picture);
            }
        }
        Ok(())
    }

    /// The tracks that can be played. It is an error if there is none.
    fn tracks(&mut self, parts: &Parts) -> Result<()> {
        let mut why = None;
        for e in parts.entries.iter().filter(|e| e.kind == 2) {
            let params = match e.params() {
                Ok(p) => p,
                Err(e) => {
                    why.get_or_insert(e);
                    continue;
                }
            };
            let mut tags = vec![];
            if e.language != "und" {
                set(&mut tags, "language", e.language.clone());
            }
            if !e.name.is_empty() {
                set(&mut tags, "title", e.name.clone());
            }
            let version = if e.private.len() >= 2 { u16::from_le_bytes([e.private[0], e.private[1]]) } else { 0x410 };
            let t = Track {
                number: e.number, uid: e.uid, unpack: e.unpack.clone(), version, samples: Samples::new(&params), lasts: e.each, delay: e.delay,
                frames: 0, step: 0, origin: 0, base: 0, tick: 1, bias: 0.0, enough: 1,
            };
            self.tracks.push(t);
            self.info.streams.push(Stream { clock: params.rate, params, length: Length::Unknown, default: e.default, tags });
            self.clock(self.tracks.len() - 1);
        }
        match why {
            _ if !self.tracks.is_empty() => Ok(()),
            Some(why) => Err(why),
            None => bail!("no audio track"),
        }
    }

    /// Sets what follows from a track's rate.
    fn clock(&mut self, i: usize) {
        let (t, s) = (&mut self.tracks[i], &mut self.info.streams[i]);
        (s.clock, t.samples) = (s.params.rate, Samples::new(&s.params));
        let samples = |ns: u64| u128::from(ns) * u128::from(s.clock);
        t.tick = ticks(self.scale, s.clock);
        if !t.samples.known() {
            // All its packets are alike, if the file is right: `begin` finds out.
            t.samples = Samples::each(((samples(t.lasts) + 500_000_000) / 1_000_000_000).min(1 << 20) as u32);
        }
        // Opus' header has it to the sample, and there is one there always.
        t.base = match s.params.codec {
            Some(Codec::Opus) => -i64::from(u16::from_le_bytes([s.params.extra[10], s.params.extra[11]])),
            _ => -(((samples(t.delay) + 500_000_000) / 1_000_000_000).min(1 << 30) as i64),
        };
    }

    /// Tags, under the names FFmpeg gives them.
    fn tags(&mut self, b: &[u8]) {
        let mut seen = 0;
        for (_, tag) in elements(b).filter(|e| e.0 == id::TAG) {
            let (mut kind, mut track, mut other) = (String::new(), 0, false);
            for (id, b) in elements(tag).filter(|e| e.0 == id::TARGETS).flat_map(|e| elements(e.1)) {
                match id {
                    id::TARGET_KIND => kind = text(b),
                    id::TARGET_TRACK => track = uint(b),
                    id::TARGET_CHAPTER | id::TARGET_FILE => other |= uint(b) != 0,
                    _ => {}
                }
            }
            if other {
                continue;
            }
            if track == 0 {
                simple(tag, &mut self.info.tags, &kind, 0, &mut seen);
            } else {
                for (_, s) in self.tracks.iter().zip(&mut self.info.streams).filter(|t| t.0.uid == track) {
                    simple(tag, &mut s.tags, "", 0, &mut seen);
                }
            }
        }
    }
}

/// The `SimpleTag`s in `b`, and those in them.
fn simple(b: &[u8], to: &mut Vec<(String, String)>, before: &str, depth: usize, seen: &mut usize) {
    // The fields with several values that were set here, and their languages.
    let mut here: Vec<(String, String)> = Vec::new();
    for (_, b) in elements(b).filter(|e| e.0 == id::SIMPLE_TAG) {
        if to.len() >= MOST_TAGS || *seen >= TAGS_SEEN {
            return;
        }
        *seen += 1;
        let (mut name, mut language, mut default, mut value) = (String::new(), "und".to_string(), false, None);
        for (id, b) in elements(b) {
            match id {
                id::TAG_NAME => name = text(b),
                id::TAG_LANGUAGE if !b.is_empty() => language = text(b),
                id::TAG_DEFAULT => default = uint(b) != 0,
                id::TAG_TEXT => value = Some(text(b)),
                _ => {}
            }
        }
        // What is in it gets its name, too.
        if name.is_empty() || name.len() + language.len() > 1000 {
            continue;
        }
        let key = if before.is_empty() { name } else { format!("{before}/{name}") };
        let more = language != "und";
        for key in [(default || !more).then(|| key.clone()), more.then(|| format!("{key}-{language}"))].into_iter().flatten() {
            if let Some(v) = &value {
                let key = match key.to_ascii_uppercase().as_str() { "LEAD_PERFORMER" => "performer", "PART_NUMBER" => "track", _ => &key };
                let field = crate::tags::field_name(key);
                let again = here.iter().any(|(f, l)| *f == field && *l == language);
                match to.iter_mut().find(|t| again && t.0.eq_ignore_ascii_case(key)) {
                    Some((_, all)) => crate::tags::join(all, v),
                    None => set(to, key, v.clone()),
                }
                if crate::tags::several(key) && !again {
                    here.retain(|(f, _)| *f != field);
                    here.push((field, language.clone()));
                }
            }
            // A tag in two languages has those in it twice.
            if depth < 5 {
                simple(b, to, &key, depth + 1, seen);
            }
        }
    }
}

/// The last of several with the same name counts, but for the values that one tag has of a field that can have several.
fn set(to: &mut Vec<(String, String)>, key: &str, value: String) {
    to.retain(|t| !t.0.eq_ignore_ascii_case(key));
    to.push((key.into(), value));
}

/// Finding blocks and packets.
impl Mkv {
    /// The next block of any track from `pos` on, and moves on to what follows it.
    fn block(&mut self) -> Result<Option<Block>> {
        let len = self.r.len();
        loop {
            let pos = self.pos;
            if pos >= len {
                // A file that was cut, unless a block before said so already.
                if self.end.is_some_and(|e| e > len) && pos == len {
                    self.note();
                    self.pos = len + 1;
                }
                return Ok(None);
            }
            self.r.seek(pos)?;
            let b = self.r.peek(20)?;
            let Some((id, size, n)) = head(b) else {
                if self.over(pos)? || !self.lost()? { return Ok(None) }
                continue;
            };
            let body = pos + n as u64;
            let end = size.map(|s| body.saturating_add(s)).filter(|e| *e <= len);
            match (id, end) {
                (id::CLUSTER, _) => (self.cluster, self.behind, self.doubt, self.pos) = (None, 0, false, body),
                (id::TIMESTAMP, Some(end)) if end - body <= 8 => {
                    let time = uint(b.get(n..n + (end - body) as usize).unwrap_or_default());
                    (self.cluster, self.doubt, self.pos) = (Some(time.min(1 << 60) as i64), false, end);
                }
                (id::SIMPLE | id::GROUP, Some(end)) if end - body <= BLOCK && end - body >= 4 => {
                    let found = if id == id::SIMPLE { self.header(pos, body, end, 0)? } else { self.group(pos, body, end)? };
                    match found {
                        Some(b) => {
                            self.pos = end;
                            return Ok(Some(b));
                        }
                        None if self.lost()? => {}
                        None => return Ok(None),
                    }
                }
                // A second file behind the first one.
                (id::EBML | id::SEGMENT, _) => {
                    self.note();
                    self.pos = len + 1;
                    return Ok(None);
                }
                (id, Some(end)) if id::known(id) => self.pos = end,
                (_, end) => {
                    // An unknown one is all right if what follows it isn't.
                    if self.over(pos)? { return Ok(None) }
                    match end {
                        Some(end) if self.follows(end)? => self.pos = end,
                        _ if self.lost()? => {}
                        _ => return Ok(None),
                    }
                }
            }
        }
    }

    /// Is the segment over at `pos`? What follows it is no damage.
    fn over(&mut self, pos: u64) -> Result<bool> {
        Ok(self.end.is_some_and(|e| pos >= e) && self.search(pos, true)?.is_none())
    }

    /// What a block says of itself, at `body`.
    fn header(&mut self, pos: u64, body: u64, end: u64, padding: i64) -> Result<Option<Block>> {
        self.r.seek(body)?;
        let b = self.r.peek(12)?;
        let Some((Some(track), n)) = number(b) else { return Ok(None) };
        let Some(&[a, c, flags]) = b.get(n..).and_then(|b| b.first_chunk()) else { return Ok(None) };
        let (at, behind) = (body + n as u64 + 3, i64::from(i16::from_be_bytes([a, c])));
        if at > end {
            return Ok(None);
        }
        // Back by half a second: this is another cluster, whose time was lost. The count goes on until the next one.
        if self.doubt && behind + (500_000_000 / self.scale) as i64 <= self.behind {
            (self.cluster, self.doubt) = (None, false);
        }
        self.behind = behind;
        let cluster = self.cluster.unwrap_or(-1);
        Ok(Some(Block { pos, cluster, track, stamp: cluster + behind, flags, at, size: (end - at) as usize, padding }))
    }

    fn group(&mut self, pos: u64, body: u64, end: u64) -> Result<Option<Block>> {
        let (mut at, mut block, mut padding) = (body, None, 0);
        while at < end {
            self.r.seek(at)?;
            let b = self.r.peek(20)?;
            let Some((id, Some(size), n)) = head(b) else { break };
            let from = at + n as u64;
            at = from.saturating_add(size);
            if at > end {
                break;
            }
            match id {
                id::BLOCK => block = block.or(Some((from, at))),
                id::PADDING if size <= 8 => padding = sint(b.get(n..n + size as usize).unwrap_or_default()),
                _ => {}
            }
        }
        match block {
            Some((from, to)) => self.header(pos, from, to, padding),
            None => Ok(None),
        }
    }

    fn note(&mut self) {
        // Often in the middle of nowhere: the place is that of the last packet that was sound.
        self.damage.push(self.at.max(0));
        self.sure = false;
    }

    /// Something is wrong at `pos`: goes on where the next block or cluster is. False: there is none.
    fn lost(&mut self) -> Result<bool> {
        self.note();
        self.doubt = true;
        let found = self.search(self.pos + 1, true)?;
        self.pos = found.unwrap_or(self.r.len() + 1);
        Ok(found.is_some())
    }

    /// Is there an element at `at`, or the end?
    fn follows(&mut self, at: u64) -> Result<bool> {
        let len = self.r.len();
        Ok(at == len || self.element(at)?.is_some_and(|e| id::known(e.id) && e.end <= len))
    }

    /// The next place from `at` on where something certainly begins. `audio`: a cluster or a block, else any part of a segment.
    fn search(&mut self, mut at: u64, audio: bool) -> Result<Option<u64>> {
        let len = self.r.len();
        // What looks like a block needs a look at what follows it, which can be far away. Not for ever.
        let mut looks = 1000;
        while at < len {
            self.r.seek(at)?;
            let b = self.r.peek(1 << 16)?;
            if b.is_empty() {
                // The file has become shorter.
                break;
            }
            // The last ones are looked at again, with what comes after them.
            let n = if at + b.len() as u64 >= len { b.len() } else { b.len().saturating_sub(64).max(1) };
            let tracks = &self.tracks;
            let sure = |b: &[u8]| b[0] == 0x1f || !audio && matches!(b[0], 0x10 | 0x11 | 0x12 | 0x15 | 0x16 | 0x19 | 0x1c);
            let found = (0..n).find_map(|i| {
                let b = &b[i..];
                if !sure(b) && !(audio && matches!(b[0], 0xa0 | 0xa3)) {
                    return None;
                }
                let (id, size, n) = head(b)?;
                let end = size.map(|s| (at + (i + n) as u64).saturating_add(s));
                if end.is_some_and(|e| e > len) && id != id::CLUSTER {
                    return None;
                }
                let inside = &b[n..];
                let block = |b: &[u8]| number(b).is_some_and(|(track, n)| tracks.iter().any(|t| Some(t.number) == track) && b.get(n + 2).is_some_and(|f| f & 0x70 == 0));
                match id {
                    // What a cluster begins with.
                    id::CLUSTER => head(inside).filter(|h| matches!(h.0, id::TIMESTAMP | id::CRC | id::VOID)).map(|_| (i, None)),
                    id::SIMPLE if (4..=BLOCK).contains(&size?) && block(inside) => Some((i, end)),
                    id::GROUP if (6..=BLOCK).contains(&size?) => head(inside).filter(|h| h.0 == id::BLOCK && h.1 < size && block(&inside[h.2..])).map(|_| (i, end)),
                    id if !audio && id::outer(id) => size.map(|_| (i, None)),
                    _ => None,
                }
            });
            match found {
                Some((i, None)) => return Ok(Some(at + i as u64)),
                Some((i, Some(end))) if looks > 0 => {
                    looks -= 1;
                    if self.follows(end)? {
                        return Ok(Some(at + i as u64));
                    }
                    at += i as u64 + 1;
                }
                Some((i, _)) => at += i as u64 + 1,
                None => at += n as u64,
            }
        }
        Ok(None)
    }

    /// Reads a block of the chosen track and finds the packets in it.
    fn load(&mut self, b: &Block) -> Result<()> {
        self.r.seek(b.at)?;
        self.lump.clear();
        self.laces.clear();
        self.r.append(&mut self.lump, b.size)?;
        if self.split(b).is_none() {
            self.laces.clear();
            self.note();
        }
        Ok(())
    }

    fn split(&mut self, b: &Block) -> Option<()> {
        let stamp = (b.cluster >= 0).then_some(b.stamp);
        let data = &self.lump[..];
        let mut add = |range| self.laces.push_back(Lace { range, stamp: None, padding: 0 });
        let kind = b.flags >> 1 & 3;
        if kind == 0 {
            add(0..data.len());
        } else {
            let more = usize::from(*data.first()?);
            let mut at = 1;
            let mut sizes = [0usize; 255];
            match kind {
                1 => for s in &mut sizes[..more] {
                    loop {
                        let b = *data.get(at)?;
                        (*s, at) = (*s + usize::from(b), at + 1);
                        if b < 255 { break }
                    }
                },
                2 => {
                    let each = (data.len() - 1) / (more + 1);
                    if each * (more + 1) != data.len() - 1 { return None }
                    sizes[..more].fill(each);
                }
                _ => {
                    // The first as it is, the others as differences, which can be below 0.
                    let mut size = 0i64;
                    for (i, s) in sizes[..more].iter_mut().enumerate() {
                        let (v, n) = number(data.get(at..)?)?;
                        size = if i == 0 { v? as i64 } else { size + v? as i64 - ((1i64 << (7 * n - 1)) - 1) };
                        (*s, at) = (usize::try_from(size).ok().filter(|s| *s <= data.len())?, at + n);
                    }
                }
            }
            for s in &sizes[..more] {
                let end = at.checked_add(*s).filter(|e| *e <= data.len())?;
                add(at..end);
                at = end;
            }
            add(at..data.len());
        }
        self.laces.front_mut()?.stamp = stamp;
        self.laces.back_mut()?.padding = b.padding;
        Some(())
    }

    /// The bytes of a packet as they were before the track was packed. False: it is damaged.
    fn whole(&self, l: &Lace, to: &mut Vec<u8>) -> bool {
        let (t, data) = (&self.tracks[self.chosen], &self.lump[l.range.clone()]);
        to.clear();
        match &t.unpack[..] {
            [] => to.extend_from_slice(data),
            [Unpack::Prefix(p)] => {
                to.extend_from_slice(p);
                to.extend_from_slice(data);
            }
            how => match unpack(how, data) {
                Ok(d) => *to = d,
                Err(_) => return false,
            },
        }
        if self.info.streams[self.chosen].params.codec == Some(Codec::WavPack) {
            let cut = std::mem::take(to);
            return wavpack(t.version, &cut, to).is_some();
        }
        true
    }

    /// The next packet of the block that was loaded, as the file times it.
    fn lace(&mut self, to: &mut Packet) -> Option<Raw> {
        while let Some(l) = self.laces.pop_front() {
            if !self.whole(&l, &mut to.data) {
                self.note();
            } else if !to.data.is_empty() {
                let t = &mut self.tracks[self.chosen];
                to.frames = t.samples.of(&to.data);
                return Some(Raw { stamp: l.stamp, padding: l.padding });
            }
        }
        None
    }

    /// The next packet of the chosen track.
    fn take(&mut self, to: &mut Packet) -> Result<Option<Raw>> {
        let number = self.tracks[self.chosen].number;
        loop {
            if let Some(raw) = self.lace(to) {
                return Ok(Some(raw));
            }
            match self.block()? {
                Some(b) if b.track == number => self.load(&b)?,
                Some(_) => {}
                None => return Ok(None),
            }
        }
    }
}

/// Is there nothing of E-AC-3's in it? `frames::params` takes whatever follows a frame of AC-3 for that, but a block may just have
/// several of them.
fn is_plain_ac3(mut b: &[u8]) -> bool {
    while let Some(h) = frames::ac3::Header::parse(b) {
        if h.enhanced {
            return false;
        }
        b = b.get(h.len..).unwrap_or_default();
    }
    true
}

/// What the first packets of a track have shown.
#[derive(Default)]
struct Look {
    packets: usize,
    /// Its stream's own headers were seen, if it has any.
    told: bool,
    /// Samples counted, and how many had come at each time of the file.
    count: u64,
    stamps: Vec<(i64, u64)>,
    /// The time of the first packet of all.
    first: Option<i64>,
    /// Samples in the first packet that says so, and whether another had a number that doesn't fit it.
    frames: u32,
    uneven: bool,
    /// The last one had. That is nothing unusual where the track ends with it.
    odd: bool,
    done: bool,
}

/// How many packets it takes where a tick is longer than a packet.
const MANY: usize = 32;

/// When what is where.
impl Mkv {
    /// The first packets tell more than the tracks' entries, and where the count begins.
    fn first_packets(&mut self) -> Result<()> {
        // For tracks that begin much later than others.
        const FAR: u64 = 64 << 20;
        let mut looks: Vec<Look> = self.tracks.iter().map(|_| Look::default()).collect();
        self.pos = self.first;
        let mut p = Packet::default();
        for _ in 0..50_000 {
            if looks.iter().all(|l| l.done) {
                break;
            }
            let Some(b) = self.block()?.filter(|b| b.pos < self.first.saturating_add(FAR)) else { break };
            let Some(i) = self.tracks.iter().zip(&looks).position(|(t, l)| t.number == b.track && !l.done) else { continue };
            self.chosen = i;
            self.load(&b)?;
            while let Some(raw) = self.lace(&mut p) {
                self.look(&mut looks[i], &mut p, raw);
            }
        }
        for (i, l) in looks.iter().enumerate() {
            self.begin(i, l);
        }
        Ok(())
    }

    fn look(&mut self, l: &mut Look, p: &mut Packet, raw: Raw) {
        // A stream that was cut can take a while to say what it is.
        const PATIENCE: usize = 300;
        let i = self.chosen;
        if !l.told {
            let s = &mut self.info.streams[i];
            // AAC's rate and channels in ADTS are those before SBR and parametric stereo, which the track's entry has.
            match s.params.codec.filter(|c| *c != Codec::Aac).and_then(|c| frames::params(c, &p.data)) {
                Some(mut q) => {
                    if q.codec == Some(Codec::Eac3) && is_plain_ac3(&p.data) {
                        q.codec = Some(Codec::Ac3);
                    }
                    let to = &mut s.params;
                    (to.codec, to.rate, to.mask, to.dts) = (q.codec, q.rate, q.mask, q.dts);
                    (to.channels, to.bits) = (if q.channels > 0 { q.channels } else { to.channels }, if q.bits > 0 { q.bits } else { to.bits });
                    self.clock(i);
                    // Only MLP is counted before it is known: all of a stream's units are alike.
                    let now = self.tracks[i].samples.of(&p.data);
                    let before = u64::from(std::mem::replace(&mut p.frames, now)).max(1);
                    let more = |n: &mut u64| *n = *n / before * u64::from(now);
                    more(&mut l.count);
                    l.stamps.iter_mut().for_each(|s| more(&mut s.1));
                    l.frames = 0;
                    l.told = true;
                }
                None => l.told = !matches!(s.params.codec, Some(Codec::Mlp | Codec::TrueHd)),
            }
        }
        let t = &self.tracks[i];
        l.packets += 1;
        l.first = l.first.or(raw.stamp);
        if p.frames > 0 {
            l.frames = if l.frames == 0 { p.frames } else { l.frames };
            l.uneven |= l.odd;
            l.odd = !p.frames.is_multiple_of(t.samples.step(l.frames).max(1));
            l.stamps.extend(raw.stamp.filter(|_| l.stamps.len() < MANY).map(|s| (s, l.count)));
            l.count += u64::from(p.frames);
        }
        // Times that were rounded to milliseconds in the file before this one stay so, however fine this one's ticks are.
        let (scale, rate) = (self.scale, self.info.streams[i].clock);
        let late = l.stamps.iter().map(|&(stamp, count)| t.at(stamp.saturating_sub(l.stamps[0].0), scale, rate) - count as f64);
        let (low, high) = late.fold((f64::MAX, f64::MIN), |(low, high), l| (low.min(l), high.max(l)));
        let milli = i64::from(rate.div_ceil(1000));
        if high - low > t.tick as f64 && high - low <= (2 * milli) as f64 {
            self.tracks[i].tick = milli.max(t.tick);
        }
        // Some packets show whether they are alike, where a header doesn't say so.
        let t = &self.tracks[i];
        let step = i64::from(t.samples.step(l.frames));
        let enough = if step > 2 * t.tick { 8 } else { MANY };
        // Whether one more comes after an odd one makes a difference.
        let settled = l.uneven || !l.odd;
        l.done = l.packets >= PATIENCE || l.told && (l.stamps.len() >= enough && settled || !t.samples.known());
    }

    /// Where a track's count begins, and how its times go with it.
    fn begin(&mut self, i: usize, l: &Look) {
        let (t, p) = (&mut self.tracks[i], &self.info.streams[i].params);
        t.step = if l.uneven || l.odd && l.done { 0 } else { t.samples.step(l.frames) };
        t.enough = if !t.samples.known() || i64::from(t.step) > 2 * t.tick { 1 } else { MANY };
        t.frames = t.samples.longest(l.frames);
        let samples = |ticks: i64| (ticks as f64 * self.scale as f64 * f64::from(p.rate) / 1e9).round() as i64;
        let Some(&(stamp, count)) = l.stamps.first() else {
            t.origin = l.first.unwrap_or(0);
            return;
        };
        if p.codec == Some(Codec::Vorbis) {
            // Nothing comes from the first packet, which is a part of the delay or all of it.
            let more = -t.base - samples(stamp - l.first.unwrap_or(stamp));
            t.base = if more > t.tick { -more } else { 0 };
        }
        // Packets without a time can come first in a damaged file.
        t.origin = stamp.saturating_sub((count as f64 * 1e9 / f64::from(p.rate) / self.scale as f64).round() as i64);
        let later: Vec<f64> = l.stamps.iter().map(|&(stamp, count)| t.at(stamp, self.scale, p.rate) - t.base as f64 - count as f64).collect();
        t.bias = later.iter().sum::<f64>() / later.len() as f64;
        if !Samples::new(p).known() && later.iter().any(|l| l.abs() > (2 * t.tick) as f64) {
            // They aren't as long as the file says.
            (t.samples, t.step, t.enough, t.bias) = (Samples::each(0), 0, 1, 0.0);
        }
    }

    /// The tracks' lengths by the file's own, which is rounded and the longest one's, or by their last packets.
    fn lengths(&mut self, duration: f64) -> Result<()> {
        if duration > 0.0 && duration.is_finite() {
            for (t, s) in self.tracks.iter().zip(&mut self.info.streams) {
                let end = duration * self.scale as f64 * f64::from(s.clock) / 1e9 + t.at(0, self.scale, s.clock);
                s.length = Length::Given(end.round().clamp(0.0, (1i64 << 60) as f64) as i64);
            }
            return Ok(());
        }
        // As a recording that wasn't finished has it.
        for back in [1 << 20, 1 << 24] {
            let from = self.r.len().saturating_sub(back).max(self.first);
            let mut last = vec![None; self.tracks.len()];
            if let Some(at) = self.search(from, true)? {
                (self.pos, self.cluster, self.doubt) = (at, None, false);
                while let Some(b) = self.block()? {
                    if let Some(i) = self.tracks.iter().position(|t| t.number == b.track && b.cluster >= 0) {
                        last[i] = Some(b);
                    }
                }
            }
            for (i, b) in last.iter().enumerate() {
                let Some(b) = b else { continue };
                (self.chosen, self.at) = (i, 0);
                self.load(b)?;
                let (mut p, mut frames) = (Packet::default(), 0);
                while self.lace(&mut p).is_some() {
                    frames += i64::from(p.frames);
                }
                let s = &mut self.info.streams[i];
                s.length = Length::Given((self.tracks[i].at(b.stamp, self.scale, s.clock).round() as i64 + frames).max(0));
            }
            if from == self.first || self.info.streams.iter().all(|s| s.length != Length::Unknown) {
                break;
            }
        }
        Ok(())
    }

    /// Does the file's time of a packet say that something is missing before it, or was doubled?
    fn strays(&self, p: &Packet, raw: Raw) -> bool {
        let (t, rate) = (&self.tracks[self.chosen], self.info.streams[self.chosen].clock);
        p.frames > 0 && raw.stamp.is_some_and(|s| (t.at(s, self.scale, rate) - t.bias - self.at as f64).abs() > (2 * t.tick + 1) as f64)
    }

    /// Finds out where the next packet begins, from as many as it takes, but not from more than some megabytes.
    fn settle(&mut self) -> Result<()> {
        let rate = self.info.streams[self.chosen].clock;
        let (mut sum, mut n, mut count, mut i) = (0.0, 0, 0i64, 0);
        let mut first = None;
        while n < self.tracks[self.chosen].enough && i < 8 * MANY {
            if i == self.held.len() {
                if self.held.iter().map(|h| h.0.data.len()).sum::<usize>() > UNPACKED {
                    break;
                }
                let mut p = Packet::default();
                let Some(raw) = self.take(&mut p)? else { break };
                self.held.push_back((p, raw));
            }
            let (t, (p, raw)) = (&self.tracks[self.chosen], &self.held[i]);
            i += 1;
            let Some(stamp) = raw.stamp.filter(|_| p.frames > 0 || !t.samples.known()) else {
                count += i64::from(p.frames);
                continue;
            };
            let begin = t.at(stamp, self.scale, rate) - count as f64;
            // Packets after a gap say nothing of those before it.
            if (begin - *first.get_or_insert(begin)).abs() > (2 * t.tick + 1) as f64 {
                break;
            }
            (sum, n, count) = (sum + begin, n + 1, count + i64::from(p.frames));
        }
        self.sure = true;
        if n > 0 {
            let t = &self.tracks[self.chosen];
            let begin = sum / n as f64 - t.bias;
            let step = f64::from(t.step.max(1));
            let near = t.base as f64 + ((begin - t.base as f64) / step).round() * step;
            self.at = if (near - begin).abs() <= (t.tick + 1) as f64 { near } else { begin.round() } as i64;
        }
        Ok(())
    }
}

/// Finding a place.
impl Mkv {
    /// Reads the cues, if there are any.
    fn cues(&mut self) -> Result<()> {
        let Some(at) = self.cues_at.take() else { return Ok(()) };
        let Some(e) = self.element(at)?.filter(|e| e.id == id::CUES) else { return Ok(()) };
        for (_, cue) in elements(&self.list(e)?).filter(|e| e.0 == id::CUE) {
            let get = |b, id| elements(b).find(|e| e.0 == id).map(|e| uint(e.1));
            let place = elements(cue).find(|e| e.0 == id::CUE_PLACE).and_then(|e| get(e.1, id::CUE_CLUSTER));
            if let (Some(time), Some(at)) = (get(cue, id::CUE_TIME), place) {
                self.marks.push((time.min(1 << 60) as i64, self.body.saturating_add(at)));
            }
        }
        self.marks.sort_unstable();
        self.marks.dedup_by_key(|m| m.1);
        Ok(())
    }

    /// The clusters from the one at `at` on, up to the last one that begins before `stamp`.
    fn clusters(&mut self, mut at: u64, stamp: i64) -> Result<Vec<(i64, u64)>> {
        let len = self.r.len();
        let mut found = vec![];
        while let Some(e) = self.element(at)? {
            if e.id == id::CLUSTER {
                let (mut inside, mut time) = (e.body, None);
                while let Some(c) = self.element(inside)?.filter(|c| matches!(c.id, id::TIMESTAMP | id::CRC | id::VOID) && c.end <= len) {
                    if c.id == id::TIMESTAMP {
                        time = (c.end - c.body <= 8).then_some(c);
                        break;
                    }
                    inside = c.end;
                }
                if let Some(c) = time {
                    self.r.seek(c.body)?;
                    let time = uint(&self.r.bytes(c.end - c.body)?).min(1 << 60) as i64;
                    if time > stamp {
                        break;
                    }
                    found.push((time, at));
                }
                // One of unknown size, or that is cut: through what is in it.
                at = if e.end < len { e.end } else { e.body };
            } else if id::known(e.id) && e.end <= len {
                at = e.end;
            } else {
                match self.search(at + 1, true)? {
                    Some(next) => at = next,
                    None => break,
                }
            }
        }
        Ok(found)
    }

    /// Can decoding begin with this block?
    fn starts(&mut self, b: &Block) -> Result<bool> {
        if !matches!(self.info.streams[self.chosen].params.codec, Some(Codec::Mlp | Codec::TrueHd)) {
            return Ok(true);
        }
        self.load(b)?;
        let (l, mut data) = (self.laces.pop_front(), vec![]);
        self.laces.clear();
        Ok(l.is_some_and(|l| self.whole(&l, &mut data)) && matches!(data.get(4..8), Some([0xf8, 0x72, 0x6f, 0xba | 0xbb])))
    }

    /// The last block of the chosen track from `from` on that begins before `stamp` for certain.
    fn walk(&mut self, from: u64, stamp: i64) -> Result<Option<Block>> {
        // Other tracks' may be behind or ahead by so much.
        let far = (5_000_000_000 / self.scale) as i64;
        let number = self.tracks[self.chosen].number;
        (self.pos, self.cluster, self.doubt) = (from, None, false);
        let mut best = None;
        while let Some(b) = self.block()? {
            if b.stamp > stamp.saturating_add(if b.track == number { 0 } else { far }) {
                break;
            }
            if b.track == number && b.cluster >= 0 && b.stamp < stamp && self.starts(&b)? {
                best = Some(b);
            }
        }
        Ok(best)
    }

    fn find(&mut self, stamp: i64) -> Result<Option<Block>> {
        self.cues()?;
        let mut from = self.marks.partition_point(|m| m.0 <= stamp).checked_sub(1).map_or(self.first, |i| self.marks[i].1);
        if from != self.first && !self.element(from)?.is_some_and(|e| e.id == id::CLUSTER) {
            // They speak of another file.
            self.marks.clear();
            from = self.first;
        }
        let mut found = self.clusters(from, stamp)?;
        self.marks.append(&mut found);
        self.marks.sort_unstable();
        self.marks.dedup_by_key(|m| m.1);
        // Backwards from the last one, in longer and longer strides.
        let (mut i, mut stride) = (self.marks.partition_point(|m| m.0 <= stamp), 1);
        while i > 0 {
            if let Some(b) = self.walk(self.marks[i - 1].1, stamp)? {
                return Ok(Some(b));
            }
            (i, stride) = (i.saturating_sub(stride), stride * 2);
        }
        Ok(None)
    }

    /// Forgets what was read, to go on elsewhere.
    fn go(&mut self, pos: u64, cluster: Option<i64>) {
        (self.pos, self.cluster, self.doubt) = (pos, cluster, false);
        self.laces.clear();
        self.held.clear();
        self.tracks[self.chosen].samples.reset();
    }

    fn start(&mut self) {
        self.go(self.first, None);
        (self.at, self.sure) = (self.tracks[self.chosen].base, true);
    }
}

impl Demux for Mkv {
    fn info(&self) -> &Info {
        &self.info
    }

    fn select(&mut self, stream: usize) {
        self.chosen = stream.min(self.tracks.len() - 1);
        self.start();
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if self.held.is_empty() {
            let Some(raw) = self.take(to)? else { return Ok(false) };
            if self.sure && !self.strays(to, raw) {
                self.time(to, raw);
                return Ok(true);
            }
            self.held.push_back((std::mem::take(to), raw));
            self.settle()?;
        } else if !self.sure || self.strays(&self.held[0].0, self.held[0].1) {
            self.settle()?;
        }
        let Some((p, raw)) = self.held.pop_front() else { return Ok(false) };
        *to = p;
        self.time(to, raw);
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let (t, p) = (&self.tracks[self.chosen], &self.info.streams[self.chosen].params);
        let want = to.saturating_sub(preroll(p, t.frames));
        if want <= t.base {
            self.start();
            return Ok(());
        }
        // Where times are rougher than their ticks, a packet may begin that much after its own.
        let rough = if t.tick > ticks(self.scale, p.rate) { t.tick } else { 0 };
        let stamp = t.origin.saturating_add(((want - t.base - rough) as f64 * 1e9 / f64::from(p.rate) / self.scale as f64) as i64);
        let noted = self.damage.len();
        let found = self.find(stamp)?;
        // What is damaged on the way there isn't missed.
        self.damage.truncate(noted);
        match found {
            Some(b) => {
                self.go(b.pos, Some(b.cluster));
                (self.at, self.sure) = (want, false);
            }
            None => self.start(),
        }
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

impl Mkv {
    /// Gives the packet its time and goes on counting.
    fn time(&mut self, p: &mut Packet, raw: Raw) {
        let s = &self.info.streams[self.chosen];
        p.time = Some(self.at);
        self.at += i64::from(p.frames);
        p.end = (raw.padding > 0 && p.frames > 0).then(|| {
            let less = (i128::from(raw.padding) * i128::from(s.clock) + 500_000_000) / 1_000_000_000;
            self.at - less.min(p.frames.into()) as i64
        });
        // Without a number of samples, only its own time says when the next one is.
        self.sure &= p.frames > 0 || self.tracks[self.chosen].samples.known();
    }
}

#[cfg(test)]
pub mod tests;
