//! ASF, which WMA files are in. Microsoft's "Advanced Systems Format (ASF) Specification" describes it.
//!
//! The sound goes in objects, whole or in parts, in data packets of one size. What an object says of its time is rounded to a
//! millisecond, and with WMA it is that of a frame which the decoder drops or has only a part of. See `Clock`.

use super::frames::{framer, params, Framer};
use super::names::{id3v2_in, Tags};
use super::riff::format;
use super::{preroll, Codec, Count, Demux, Info, Length, Packet, Params, Picture, Reader, Stream, Want};
use crate::tags;
use anyhow::{bail, Result};
use std::collections::VecDeque;

/// A GUID as it is stored, from how it is written.
const fn guid(v: u128) -> [u8; 16] {
    let b = v.to_be_bytes();
    [b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]
}

const HEADER: [u8; 16] = guid(0x75b22630_668e_11cf_a6d9_00aa0062ce6c);
const FILE: [u8; 16] = guid(0x8cabdca1_a947_11cf_8ee4_00c00c205365);
const STREAM: [u8; 16] = guid(0xb7dc0791_a9b7_11cf_8ee6_00c00c205365);
const AUDIO: [u8; 16] = guid(0xf8699e40_5b4d_11cf_a8fd_00805f5c442b);
/// The sound's pieces are spread, so that a lost packet does less harm.
const SPREAD: [u8; 16] = guid(0xbfc3cd50_618f_11cf_8bb2_00aa00b4e220);
const EXTENSION: [u8; 16] = guid(0x5fbf03b5_a92e_11cf_8ee3_00c00c205365);
const EXTENDED_STREAM: [u8; 16] = guid(0x14e6a5cb_c672_4332_8399_a96952065b5a);
const DESCRIPTION: [u8; 16] = guid(0x75b22633_668e_11cf_a6d9_00aa0062ce6c);
const EXTENDED_DESCRIPTION: [u8; 16] = guid(0xd2d0a440_e307_11d2_97f0_00a0c95ea850);
const METADATA: [u8; 16] = guid(0xc5f8cbea_5baf_4877_8467_aa8c44fa4cca);
const LIBRARY: [u8; 16] = guid(0x44231c94_9498_49d1_a141_1d134e457054);
const DATA: [u8; 16] = guid(0x75b22636_668e_11cf_a6d9_00aa0062ce6c);
const PROTECTED: [[u8; 16]; 3] =
    [guid(0x2211b3fb_bd23_11d2_b4b7_00a0c955fc6e), guid(0x298ae614_2622_4c17_b935_dae07ee9289c), guid(0x43058533_6981_49e6_9b74_ad12cb86d58c)];

/// A header with pictures in it may be large, but not without end.
const LARGE: u64 = 256 << 20;
/// More tags than this are nonsense, and each is compared with all before it.
const FIELDS: usize = 1000;

struct Track {
    number: u8,
    /// Bytes of a virtual packet, how many of them were mixed, and the bytes of the pieces.
    spread: Option<[usize; 3]>,
    /// When its first frame begins, where a framer finds it.
    first: i64,
}

/// An object of which only parts have come yet.
#[derive(Default)]
struct Object {
    number: u32,
    size: usize,
    time: u32,
    data: Vec<u8>,
    open: bool,
    place: Place,
}

/// Where an object begins: in which data packet, and the end of its number.
type Place = (u64, u8);

pub struct Asf {
    r: Reader,
    /// Where the data packets are, how large, and how many.
    from: u64,
    size: u32,
    count: u64,
    /// The next one to be read.
    next: u64,
    /// In milliseconds, taken off all times.
    preroll: u32,
    tracks: Vec<Track>,
    /// How long each is by the header, where the file was cut off.
    cut: Vec<Option<i64>>,
    chosen: usize,
    clock: Clock,
    framer: Option<Box<dyn Framer>>,
    ended: bool,
    object: Object,
    /// The number of the last whole object, and the time of the first one that began since a seek.
    last: Option<u32>,
    begun: Option<u32>,
    /// Whole objects, with their stamps in milliseconds.
    whole: VecDeque<(Packet, Place)>,
    damage: Vec<i64>,
    buf: Vec<u8>,
    info: Info,
}

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    super::names::id3v2(&mut r, Want::Audio)?;
    let head: [u8; 16] = r.array()?;
    let size = r.le64()?;
    if head != HEADER || size < 30 {
        bail!("not an ASF file");
    }
    let start = r.at() - 24;
    r.skip(6)?;
    if start.saturating_add(size) > r.len() {
        bail!("an ASF file that ends within its header");
    }
    let head = r.bytes((size - 30).min(LARGE))?;
    let mut h = Head { want, packet: 0, preroll: 0, play: 0, streams: Vec::new(), protected: false, tags: Tags::default() };
    h.objects(&head, 0);
    if h.protected {
        bail!("protected (DRM)");
    }
    // The data comes next, but for objects nobody knows.
    r.seek(start.saturating_add(size))?;
    let data = loop {
        let (id, size): ([u8; 16], u64) = (r.array()?, r.le64()?);
        let start = r.at() - 24;
        if id == DATA {
            break start.saturating_add(size);
        }
        if size < 24 {
            bail!("a damaged ASF file");
        }
        r.seek(start.saturating_add(size))?;
    };
    r.skip(16)?;
    let told = r.le64()?;
    r.skip(2)?;
    let from = r.at();
    if h.streams.is_empty() {
        bail!("no sound in it that barfoo can play");
    }
    if !(32..=1 << 20).contains(&h.packet) {
        bail!("data packets of {} bytes", h.packet);
    }
    let end = if data > from { data.min(r.len()) } else { r.len() }.max(from);
    let there = (end - from) / u64::from(h.packet);
    let count = if told > 0 { told.min(there) } else { there };
    // Silence before the sound is in it, too.
    let play = (h.play / 10_000).saturating_sub(h.preroll.into());
    let (mut streams, mut tracks, mut cut) = (Vec::new(), Vec::new(), Vec::new());
    for (number, params, spread) in h.streams {
        let ticks = (u128::from(play) * u128::from(params.rate) / 1000).min(1 << 62) as i64;
        let length = match ticks {
            0 if params.bit_rate > 0 => Length::Estimated((u128::from(end - from) * u128::from(params.rate) * 8 / u128::from(params.bit_rate)) as i64),
            0 => Length::Unknown,
            // Cut off.
            n if told.abs_diff(there) > told / 16 && told > 0 => Length::Estimated((i128::from(n) * i128::from(count) / i128::from(told)) as i64),
            n => Length::Given(n),
        };
        cut.push(Some(ticks).filter(|n| *n > 0 && count < told && matches!(length, Length::Estimated(_))));
        streams.push(Stream { clock: params.rate, length, default: true, tags: Vec::new(), params });
        tracks.push(Track { number, spread, first: 0 });
    }
    let mut a = Asf {
        r, from, count, tracks, cut,
        size: h.packet,
        next: 0,
        preroll: h.preroll,
        chosen: 0,
        clock: Clock::new(&streams[0].params),
        framer: None,
        ended: false,
        object: Object::default(),
        last: None,
        begun: None,
        whole: VecDeque::new(),
        damage: Vec::new(),
        buf: Vec::new(),
        info: Info { streams, tags: h.tags.fields, pictures: h.tags.pictures, picture_count: h.tags.picture_count },
    };
    for i in 0..a.tracks.len() {
        a.select(i);
        // Its header tells more than the file's.
        let mut p = Packet::default();
        if a.framer.is_some() && a.read(&mut p)? {
            a.tracks[i].first = p.time.unwrap_or(0);
            let s = &mut a.info.streams[i];
            if let Some(own) = params(s.params.codec.unwrap(), &p.data).filter(|own| own.rate == s.params.rate) {
                s.params = Params { tag: s.params.tag, bit_rate: if own.bit_rate > 0 { own.bit_rate } else { s.params.bit_rate }, ..own };
            }
        }
    }
    a.select(0);
    Ok(Box::new(a))
}

/// What the header says.
struct Head {
    want: Want,
    packet: u32,
    preroll: u32,
    /// In 100 ns.
    play: u64,
    streams: Vec<(u8, Params, Option<[usize; 3]>)>,
    protected: bool,
    tags: Tags,
}

fn word(b: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(*b.get(at..)?.first_chunk()?).into())
}

fn long(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*b.get(at..)?.first_chunk()?))
}

fn huge(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(*b.get(at..)?.first_chunk()?))
}

/// UTF-16 up to the first 0.
fn text(b: &[u8]) -> String {
    let s: Vec<u16> = b.as_chunks::<2>().0.iter().map(|w| u16::from_le_bytes(*w)).take_while(|w| *w != 0).collect();
    String::from_utf16_lossy(&s).trim_end().to_owned()
}

/// Takes so many bytes off the front, or as many as there are.
fn cut<'a>(b: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (head, rest) = b.split_at(n.min(b.len()));
    *b = rest;
    head
}

impl Head {
    /// Objects that follow each other. Some have others in them.
    fn objects(&mut self, mut b: &[u8], depth: u8) {
        while let (Some(id), Some(size)) = (b.first_chunk::<16>().copied(), huge(b, 16)) {
            if size < 24 {
                return;
            }
            let object = cut(&mut b, usize::try_from(size).unwrap_or(usize::MAX));
            let _ = self.object(&id, &object[24.min(object.len())..], depth);
        }
    }

    /// `None`: cut short.
    fn object(&mut self, id: &[u8; 16], b: &[u8], depth: u8) -> Option<()> {
        match *id {
            FILE => {
                self.play = huge(b, 40)?;
                self.preroll = huge(b, 56)?.min(1 << 24) as u32;
                // The least and the most, which are the same.
                self.packet = long(b, 68)?;
            }
            STREAM if b.starts_with(&AUDIO) => {
                let (len, more, flags) = (long(b, 40)? as usize, long(b, 44)? as usize, word(b, 48)?);
                let mut rest = b.get(54..)?;
                let (own, mix) = (cut(&mut rest, len), cut(&mut rest, more));
                self.protected |= flags >> 15 == 1;
                let number = (flags & 0x7f) as u8;
                // One that can't be played is left out; another may be there.
                if let Ok(params) = format(own, false) {
                    let spread = || {
                        let (span, packet, piece) = (usize::from(*mix.first()?), word(mix, 1)?, word(mix, 3)?);
                        (span > 1 && piece > 0 && packet > piece && packet % piece == 0).then_some([packet, span, piece])
                    };
                    let spread = if b[16..].starts_with(&SPREAD) { spread() } else { None };
                    if self.streams.iter().all(|s| s.0 != number) {
                        self.streams.push((number, params, spread));
                    }
                }
            }
            EXTENSION if depth < 2 => self.objects(b.get(22..)?, depth + 1),
            EXTENDED_STREAM if depth < 3 => {
                let (names, systems) = (word(b, 60)?, word(b, 62)?);
                let mut rest = b.get(64..)?;
                for _ in 0..names {
                    let len = word(rest, 2)?;
                    cut(&mut rest, 4 + len);
                }
                for _ in 0..systems {
                    let len = long(rest, 18)? as usize;
                    cut(&mut rest, len.saturating_add(22));
                }
                self.objects(rest, depth + 1);
            }
            DESCRIPTION if self.want > Want::Audio => {
                let mut rest = b.get(10..)?;
                for (i, name) in ["title", "artist", "copyright", "comment"].into_iter().enumerate() {
                    let value = text(cut(&mut rest, word(b, 2 * i)?));
                    self.field(name, value);
                }
            }
            EXTENDED_DESCRIPTION if self.want > Want::Audio => {
                let mut rest = b.get(2..)?;
                for _ in 0..word(b, 0)? {
                    let len = word(rest, 0)?;
                    cut(&mut rest, 2);
                    let name = text(cut(&mut rest, len));
                    let (kind, len) = (word(rest, 0)?, word(rest, 2)?);
                    cut(&mut rest, 4);
                    self.tag(&name, kind, cut(&mut rest, len));
                }
            }
            METADATA | LIBRARY if self.want > Want::Audio => {
                let mut rest = b.get(2..)?;
                for _ in 0..word(b, 0)? {
                    let (stream, len, kind, size) = (word(rest, 2)?, word(rest, 4)?, word(rest, 6)?, long(rest, 8)? as usize);
                    cut(&mut rest, 12);
                    let name = text(cut(&mut rest, len));
                    let value = cut(&mut rest, size);
                    // What is about one stream alone is technical.
                    if stream == 0 {
                        self.tag(&name, kind, value);
                    }
                }
            }
            id if PROTECTED.contains(&id) => self.protected = true,
            _ => {}
        }
        Some(())
    }

    fn field(&mut self, name: &str, value: String) {
        if value.is_empty() || self.tags.fields.len() >= FIELDS {
            return;
        }
        // Several values are several items of one name.
        let several = tags::several(name);
        match self.tags.fields.iter_mut().find(|(n, _)| several && tags::field_name(n) == tags::field_name(name)) {
            Some((_, all)) => tags::join(all, &value),
            None => self.tags.add(Tags { fields: vec![(name.to_owned(), value)], ..Default::default() }),
        }
    }

    fn tag(&mut self, name: &str, kind: usize, b: &[u8]) {
        let number = || b.iter().take(8).rev().fold(0u64, |v, b| v << 8 | u64::from(*b)).to_string();
        match kind {
            0 => {
                let value = text(b);
                self.field(NAMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map_or(name, |(_, v)| v), value);
            }
            1 if name == "ID3" => self.tags.add(id3v2_in(b, self.want)),
            1 if name == "WM/Picture" => {
                let _ = self.picture(b);
            }
            2 => self.field(name, if b.iter().any(|b| *b != 0) { "1" } else { "0" }.into()),
            3..=5 => self.field(NAMES.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map_or(name, |(_, v)| v), number()),
            _ => {}
        }
    }

    fn picture(&mut self, b: &[u8]) -> Option<()> {
        let (kind, len) = (*b.first()?, long(b, 1)? as usize);
        let mut rest = b.get(5..)?;
        let mut string = || {
            let end = rest.as_chunks::<2>().0.iter().position(|w| *w == [0; 2])?;
            let s = text(cut(&mut rest, 2 * end));
            cut(&mut rest, 2);
            Some(s)
        };
        let (mime, description) = (string()?, string()?);
        self.tags.picture_count += 1;
        if self.want == Want::Pictures {
            self.tags.pictures.push(Picture { kind, mime, description, data: cut(&mut rest, len).to_vec() });
        }
        Some(())
    }
}

/// Microsoft's names, and those barfoo goes by.
const NAMES: [(&str, &str); 22] = [
    ("Title", "title"), ("Author", "artist"), ("Copyright", "copyright"), ("Description", "comment"), ("WM/AlbumArtist", "album_artist"), ("WM/AlbumTitle", "album"), ("WM/Composer", "composer"),
    ("WM/EncodedBy", "encoded_by"), ("WM/EncodingSettings", "encoder"), ("WM/Genre", "genre"), ("WM/Language", "language"), ("WM/OriginalFilename", "filename"), ("WM/PartOfSet", "disc"),
    ("WM/Publisher", "publisher"), ("WM/Tool", "encoder"), ("WM/TrackNumber", "track"), ("WM/Year", "date"), ("WM/Conductor", "conductor"), ("WM/Lyrics", "lyrics"), ("WM/SetSubTitle", "disc_subtitle"),
    ("WM/MediaStationCallSign", "service_provider"), ("WM/MediaStationName", "service_name"),
];

/// Tells the time of what a decoder makes of each packet.
///
/// An object's stamp is that of a frame of the encoder, so the milliseconds can be made samples again.
struct Clock {
    rate: u32,
    /// Samples in a frame, where they are known.
    frame: i64,
    /// In WMA 1 and 2 with a `reservoir` packets say how many frames they hold, of which the first began in the packet before;
    /// else they hold one each.
    kind: Option<Codec>,
    reservoir: bool,
    /// Nothing was given yet since the start or a seek.
    fresh: bool,
    count: Count,
}

impl Clock {
    fn new(p: &Params) -> Clock {
        let version = match p.codec {
            Some(Codec::Wma1) => 1,
            Some(Codec::Wma2) => 2,
            Some(Codec::WmaPro | Codec::WmaLossless) => 3,
            _ => 0,
        };
        let bits = match p.rate {
            0..=16_000 => 9,
            16_001..=22_050 => 10,
            22_051..=32_000 if version == 1 => 10,
            0..=48_000 => 11,
            _ if version < 3 => 11,
            0..=96_000 => 12,
            _ => 13,
        };
        let flags = word(&p.extra, [0, 2, 4, 14][version]).unwrap_or(0);
        let frame = match (version, flags & 6) {
            (0, _) => 0,
            (3, 2) => 2 << bits,
            (3, 4) => 1 << (bits - 1),
            (3, 6) => 1 << (bits - 2),
            _ => 1 << bits,
        };
        let slack = if frame > 0 { frame / 2 } else { i64::from(p.rate) / 100 };
        Clock { rate: p.rate, frame, kind: p.codec, reservoir: flags & 2 != 0, fresh: true, count: Count::new(slack) }
    }

    fn reset(&mut self) {
        self.fresh = true;
        self.count.reset();
    }

    /// Milliseconds as samples, at the beginning of a frame where one is as near as rounding explains.
    fn ticks(&self, ms: i64) -> i64 {
        let n = (ms.saturating_mul(self.rate.into()).saturating_add(500)).div_euclid(1000);
        if self.frame == 0 {
            return n;
        }
        near(n, self.frame, self.rate / 500)
    }

    /// Puts time and length into a packet whose time is in milliseconds.
    fn stamp(&mut self, p: &mut Packet) {
        let fresh = std::mem::take(&mut self.fresh);
        let mut stamp = p.time.map(|ms| self.ticks(ms));
        let held = i64::from(p.data.first().copied().unwrap_or(0) & 15);
        // How many frames come of it, and how many before the stamp the first of them is: a stamp tells of the frame that begins
        // two after the one the decoder ends with this packet. After a reset it drops what it can't make.
        let (frames, late) = match self.kind {
            Some(Codec::Wma1 | Codec::Wma2) => match (self.reservoir, fresh) {
                (true, true) if stamp == Some(0) => (held - 1, 2),
                (true, true) => (held - 1, 0),
                (true, false) => (held, 1),
                (false, _) => (1, 2),
            },
            Some(Codec::WmaPro) if !fresh => {
                // The last ones have stamps of their own.
                stamp = stamp.filter(|s| s % self.frame == 0);
                (0, 2)
            }
            // WMA Lossless: the first frame that begins in the packet.
            _ => (0, 0),
        };
        p.frames = (frames.max(0) * self.frame) as u32;
        stamp = stamp.map(|s| s - late * self.frame);
        p.time = self.count.time(stamp, p.frames);
        p.end = None;
    }
}

/// The next multiple of `frame` on either side of `n`, if that is no further away than this.
fn near(n: i64, frame: i64, most: u32) -> i64 {
    if frame <= 0 {
        return n;
    }
    let off = n.rem_euclid(frame);
    let to = if off > frame / 2 { frame - off } else { -off };
    if to.unsigned_abs() <= u64::from(most) { n.saturating_add(to) } else { n }
}

/// Goes through a data packet.
struct Cursor<'a>(&'a [u8]);

impl Cursor<'_> {
    /// A number in none, one, two or four bytes, as these two bits say.
    fn int(&mut self, kind: u32) -> Option<u32> {
        let n = [0, 1, 2, 4][kind as usize & 3];
        (self.0.len() >= n).then(|| cut(&mut self.0, n).iter().rev().fold(0, |v, b| v << 8 | u32::from(*b)))
    }
}

impl Asf {
    fn restart(&mut self, at: u64) {
        (self.next, self.ended, self.last, self.begun, self.object.open) = (at, false, None, None, false);
        self.whole.clear();
        self.clock.reset();
        if let Some(f) = &mut self.framer {
            f.reset();
        }
    }

    /// Reads the next data packet. `false` at the end.
    fn data_packet(&mut self) -> Result<bool> {
        if self.next >= self.count {
            return Ok(false);
        }
        self.r.seek(self.from + self.next * u64::from(self.size))?;
        self.next += 1;
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        let got = self.r.append(&mut buf, self.size as usize)?;
        if self.payloads(&buf[..got]).is_none() {
            self.object.open = false;
        }
        self.buf = buf;
        Ok(got > 0)
    }

    /// `None`: damaged.
    fn payloads(&mut self, b: &[u8]) -> Option<()> {
        let mut c = Cursor(b);
        let mut flags = c.int(1)?;
        if flags & 0x80 != 0 {
            // For the correction of errors, which nobody does.
            if flags & 0x60 != 0 {
                return None;
            }
            c.0 = c.0.get(flags as usize & 15..)?;
            flags = c.int(1)?;
        }
        let kinds = c.int(1)?;
        let size = c.int(flags >> 5)? as usize;
        c.int(flags >> 1)?;
        let padding = c.int(flags >> 3)? as usize;
        // When to send it, and for how long.
        c.0 = c.0.get(6..)?;
        // What a packet that says how long it is lacks of the usual length is padding, too.
        let short = b.len().saturating_sub(if size > 0 { size } else { b.len() });
        let left = c.0.len().checked_sub(padding)?;
        c.0 = &c.0[..left.checked_sub(short).filter(|n| *n > 0).unwrap_or(left)];
        let (many, kind) = if flags & 1 == 1 { c.int(1).map(|n| (n & 63, n >> 6))? } else { (1, 0) };
        for _ in 0..many {
            let stream = c.int(kinds >> 6)?;
            let (number, at, more) = (c.int(kinds >> 4)?, c.int(kinds >> 2)?, c.int(kinds)? as usize);
            let more = (c.0.len() >= more).then(|| cut(&mut c.0, more))?;
            let len = if kind == 0 { c.0.len() } else { c.int(kind)? as usize };
            // The last one may be cut short with the file.
            let mut data = cut(&mut c.0, len);
            if stream & 0x7f != u32::from(self.tracks[self.chosen].number) {
                continue;
            }
            match *more {
                // Several small objects, each with its length before it, evenly apart.
                [step] => {
                    let (mut number, mut time) = (number, at);
                    while let Some(n) = data.first() {
                        cut(&mut data, 1);
                        let one = cut(&mut data, usize::from(*n));
                        self.part(number, 0, one.len(), time, one);
                        (number, time) = (number.wrapping_add(1), time.wrapping_add(step.into()));
                    }
                }
                [] if at == 0 => self.part(number, 0, data.len(), self.object.time, data),
                [] => self.part(number, at as usize, self.object.size, self.object.time, data),
                _ => self.part(number, at as usize, long(more, 0)? as usize, long(more, 4)?, data),
            }
        }
        Some(())
    }

    /// Some of the object `number`, which has `size` bytes, from `at` on.
    fn part(&mut self, number: u32, at: usize, size: usize, time: u32, data: &[u8]) {
        let o = &mut self.object;
        if at == 0 {
            o.data.clear();
            (o.number, o.size, o.time, o.open, o.place) = (number, size, time, (1..=1 << 24).contains(&size), (self.next - 1, number as u8));
            self.begun.get_or_insert(time);
        } else if o.number != number || o.data.len() != at {
            o.open = false;
        }
        if !o.open {
            return;
        }
        o.data.extend_from_slice(&data[..data.len().min(o.size - o.data.len())]);
        if o.data.len() < o.size {
            return;
        }
        o.open = false;
        let stamp = i64::from(time) - i64::from(self.preroll);
        // The numbers are cut to as few as eight bits.
        if self.last.is_some_and(|n| n.wrapping_add(1) as u8 != number as u8) {
            let at = self.clock.ticks(stamp);
            self.damage.push(at.max(0));
        }
        self.last = Some(number);
        let (mut data, place) = (std::mem::take(&mut o.data), o.place);
        if let Some(spread) = self.tracks[self.chosen].spread {
            data = gather(data, spread);
        }
        let params = &self.info.streams[self.chosen].params;
        let block = params.block as usize;
        match params.codec {
            // Several of the codec's packets. No codec has so many: only a made-up size of a few bytes would.
            Some(Codec::Wma1 | Codec::Wma2 | Codec::WmaPro | Codec::WmaLossless) if block > 0 && data.len() > block => {
                for (i, b) in data.chunks(block).take(1 << 16).enumerate() {
                    self.whole.push_back((Packet { data: b.to_vec(), time: (i == 0).then_some(stamp), ..Default::default() }, place));
                }
            }
            _ => self.whole.push_back((Packet { data, time: Some(stamp), ..Default::default() }, place)),
        }
    }

    /// The next whole object, but for its time.
    fn object(&mut self) -> Result<Option<(Packet, Place)>> {
        while self.whole.is_empty() {
            if !self.data_packet()? {
                return Ok(None);
            }
        }
        Ok(self.whole.pop_front())
    }
}

/// Puts the pieces of mixed virtual packets into their order again: first come the first pieces of all, then the second ones.
fn gather(b: Vec<u8>, [packet, span, piece]: [usize; 3]) -> Vec<u8> {
    if b.len() != packet * span {
        return b;
    }
    let mut out = Vec::with_capacity(b.len());
    for at in 0..b.len() / piece {
        let (row, column) = (at / span, at % span);
        out.extend_from_slice(&b[piece * (row + column * (packet / piece))..][..piece]);
    }
    out
}

impl Demux for Asf {
    fn info(&self) -> &Info {
        &self.info
    }

    fn cut(&self) -> Option<i64> {
        self.cut[self.chosen]
    }

    fn select(&mut self, stream: usize) {
        self.chosen = stream.min(self.tracks.len() - 1);
        let p = &self.info.streams[self.chosen].params;
        self.framer = match p.codec {
            Some(c @ (Codec::Mp2 | Codec::Mp3 | Codec::Ac3 | Codec::Eac3 | Codec::Dts)) => framer(c),
            Some(Codec::Aac) if p.extra.is_empty() => framer(Codec::Aac),
            _ => None,
        };
        self.clock = Clock::new(p);
        self.damage.clear();
        self.restart(0);
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if self.framer.is_none() {
            let Some((p, _)) = self.object()? else { return Ok(false) };
            *to = p;
            self.clock.stamp(to);
            return Ok(true);
        }
        loop {
            if self.framer.as_mut().unwrap().pop(to) {
                // A whole number of frames after the first one, if rounding to milliseconds explains the rest.
                let first = self.tracks[self.chosen].first;
                let time = to.time.map(|t| near(t.saturating_sub(first), to.frames.into(), self.clock.rate / 1000 + 1).saturating_add(first));
                to.time = self.clock.count.time(time, to.frames);
                return Ok(true);
            }
            if self.ended {
                return Ok(false);
            }
            match self.object()? {
                Some((p, _)) => {
                    let time = p.time.map(|ms| self.clock.ticks(ms));
                    self.framer.as_mut().unwrap().push(&p.data, time);
                }
                None => {
                    self.ended = true;
                    self.framer.as_mut().unwrap().end();
                }
            }
        }
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let p = &self.info.streams[self.chosen].params;
        let want = to.saturating_sub(preroll(p, if self.clock.frame > 0 { self.clock.frame as u32 } else { 2048 }));
        // Of WMA Lossless some packets say that a frame begins in them that can be decoded alone. It may be the last one there.
        let lossless = p.codec == Some(Codec::WmaLossless);
        let ms = |time: u32, preroll: u32| i64::from(time) - i64::from(preroll);
        // The last data packet in which an object begins that isn't too late.
        let (mut low, mut high) = (0, self.count);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            self.restart(middle);
            while self.begun.is_none() && self.data_packet()? {}
            match self.begun {
                Some(t) if self.clock.ticks(ms(t, self.preroll)) <= want => low = middle,
                _ => high = middle,
            }
        }
        let (mut best, mut step) = (None, 16);
        loop {
            self.restart(low);
            let mut maybe = None;
            while let Some((p, place)) = self.object()? {
                let Some(t) = p.time else { continue };
                if self.clock.ticks(t) > want {
                    break;
                }
                best = maybe.or(best);
                if !lossless {
                    best = Some(place);
                } else if p.data[0] & 8 != 0 {
                    maybe = Some(place);
                }
            }
            if best.is_some() || low == 0 {
                break;
            }
            (low, step) = (low.saturating_sub(step), step * 2);
        }
        self.restart(best.map_or(0, |b| b.0));
        if let Some(best) = best {
            while let Some((p, place)) = self.object()? {
                if place == best {
                    self.whole.push_front((p, place));
                    break;
                }
            }
        }
        self.damage.clear();
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Items of one name are values of one field, however often each comes; other fields keep the first.
    #[test]
    fn several_values() {
        let mut h = Head { want: Want::Tags, packet: 0, preroll: 0, play: 0, streams: Vec::new(), protected: false, tags: Tags::default() };
        for (name, value) in [("Author", "A"), ("WM/Genre", "Rock"), ("WM/Genre", "Pop"), ("Author", "A"), ("WM/Genre", "Rock; Jazz"), ("Title", "x"), ("Title", "y"), ("WM/SetSubTitle", "Live")] {
            let wide: Vec<u8> = value.encode_utf16().flat_map(u16::to_le_bytes).collect();
            h.tag(name, 0, &wide);
        }
        let want = [("artist", "A"), ("genre", "Rock; Pop; Jazz"), ("title", "x"), ("disc_subtitle", "Live")];
        assert_eq!(h.tags.fields, want.map(|(k, v)| (k.to_string(), v.to_string())));
    }
}
