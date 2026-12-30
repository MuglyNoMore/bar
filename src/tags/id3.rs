//! ID3v2.2 to 2.4 and ID3v1. A tag is a list of frames, each with the bytes it has in the file: an edit makes the frames of the fields it changes
//! anew, in the tag's own version, and every other one is written back as it was, whether barfoo knows it or not. A frame that can't be made out
//! only has no field. Only unsynchronisation of a whole tag (2.2 and 2.3) is undone, and an extended header or a footer left out.

use super::edit;
use super::{field_name, latin_or_utf8, with_partners, Fields, Picture, PAIRS};
use anyhow::{ensure, Context, Result};
use std::borrow::Cow;
use std::io::{BufReader, Read, Seek, SeekFrom};

/// The text frames with a field name of their own, as FFmpeg names them.
const FRAMES: &[(&str, &str)] = &[
    ("TIT2", "title"),
    ("TPE1", "artist"),
    ("TPE2", "album artist"),
    ("TALB", "album"),
    ("TDRC", "date"),
    ("TCON", "genre"),
    ("TCOM", "composer"),
    ("TPE3", "performer"),
    ("TCOP", "copyright"),
    ("TPUB", "publisher"),
    ("TENC", "encoded_by"),
    ("TLAN", "language"),
    ("TRCK", "tracknumber"),
    ("TPOS", "discnumber"),
    ("TIT1", "grouping"),
    ("TSOA", "album-sort"),
    ("TSOP", "artist-sort"),
    ("TSOT", "title-sort"),
    ("TDEN", "creation_time"),
];

/// Text frames without one: the field has the frame's id.
const PLAIN_FRAMES: &[&str] = &[
    "TBPM", "TDLY", "TEXT", "TFLT", "TIT3", "TKEY", "TMED", "TOAL", "TOFN", "TOLY", "TOPE", "TOWN", "TPE4", "TRSN", "TRSO", "TSRC", "TMOO", "TPRO", "TSST",
];

/// What the frames of ID3v2.2 are called later. TYE and TYER are read as TDRC, but keep their own name.
const SHORT: &[(&str, &str)] = &[
    ("BUF", "RBUF"), ("CNT", "PCNT"), ("COM", "COMM"), ("CRA", "AENC"), ("ETC", "ETCO"), ("GEO", "GEOB"), ("IPL", "TIPL"), ("MCI", "MCDI"), ("MLL", "MLLT"),
    ("PIC", "APIC"), ("POP", "POPM"), ("REV", "RVRB"), ("SLT", "SYLT"), ("STC", "SYTC"), ("TAL", "TALB"), ("TBP", "TBPM"), ("TCM", "TCOM"), ("TCO", "TCON"),
    ("TCP", "TCMP"), ("TCR", "TCOP"), ("TDA", "TDAT"), ("TDY", "TDLY"), ("TEN", "TENC"), ("TFT", "TFLT"), ("TIM", "TIME"), ("TKE", "TKEY"), ("TLA", "TLAN"),
    ("TLE", "TLEN"), ("TMT", "TMED"), ("TOA", "TOPE"), ("TOF", "TOFN"), ("TOL", "TOLY"), ("TOR", "TDOR"), ("TOT", "TOAL"), ("TP1", "TPE1"), ("TP2", "TPE2"),
    ("TP3", "TPE3"), ("TP4", "TPE4"), ("TPA", "TPOS"), ("TPB", "TPUB"), ("TRC", "TSRC"), ("TRK", "TRCK"), ("TS2", "TSO2"), ("TSA", "TSOA"), ("TSC", "TSOC"),
    ("TSP", "TSOP"), ("TSS", "TSSE"), ("TST", "TSOT"), ("TT1", "TIT1"), ("TT2", "TIT2"), ("TT3", "TIT3"), ("TXT", "TEXT"), ("TXX", "TXXX"), ("TYE", "TDRC"),
    ("UFI", "UFID"), ("ULT", "USLT"), ("WAF", "WOAF"), ("WAR", "WOAR"), ("WAS", "WOAS"), ("WCM", "WCOM"), ("WCP", "WCOP"), ("WPB", "WPUB"), ("WXX", "WXXX"),
    ("PCS", "PCST"), ("TCT", "TCAT"), ("TDS", "TDES"), ("TID", "TGID"), ("WFD", "WFED"), ("MVI", "MVIN"), ("MVN", "MVNM"), ("GP1", "GRP1"), ("TDR", "TDRL"),
];

/// ID3v2.4 as the version of a tag where there was none.
const NEWEST: u8 = 4;
/// Left behind the frames of a tag that had to be written with the whole file, so that the next edit fits.
const PADDING: usize = 4096;
/// More than this isn't left empty: the file is written again.
const SLACK: u64 = 64 << 10;
/// As much as a tag's compressed frames may unpack to.
const UNPACKED: usize = 64 << 20;

pub(super) struct Frame {
    /// As ID3v2.4 calls it.
    id: [u8; 4],
    /// It has a name of three letters, as in ID3v2.2.
    short: bool,
    /// Header and content.
    raw: Vec<u8>,
    body: Body,
}

enum Body {
    /// From here on in `raw`.
    At(usize),
    /// Unpacked.
    Own(Vec<u8>),
    /// Encrypted, or it doesn't unpack.
    Closed,
}

pub(super) struct Tag {
    major: u8,
    minor: u8,
    flags: u8,
    frames: Vec<Frame>,
    /// What comes after the last frame that could be told from the rest, unless it is only zeros.
    rest: Vec<u8>,
    /// The file ends within the tag.
    pub cut: bool,
}

/// The length of the tag that begins with these ten bytes, header and footer included.
pub(super) fn length(h: &[u8]) -> Option<u64> {
    let h: &[u8; 10] = h.first_chunk()?;
    (h.starts_with(b"ID3") && h[3] != 0xff && h[4] != 0xff && safe(&h[6..]).is_some())
        .then(|| u64::from(safe(&h[6..]).unwrap_or(0)) + if h[3] >= 4 && h[5] & 0x10 != 0 { 20 } else { 10 })
}

/// Four bytes of seven bits each.
fn safe(b: &[u8]) -> Option<u32> {
    b[..4].iter().all(|b| b & 0x80 == 0).then(|| b[..4].iter().fold(0, |n, &b| n << 7 | u32::from(b)))
}

fn to_safe(n: usize) -> [u8; 4] {
    [(n >> 21) as u8 & 127, (n >> 14) as u8 & 127, (n >> 7) as u8 & 127, n as u8 & 127]
}

/// Take out the zeros that unsynchronisation puts behind FF. Some programs only set the flag: data in which FF is followed by what must not follow it
/// was never treated.
fn undo(data: &[u8]) -> Cow<'_, [u8]> {
    if data.windows(2).any(|w| w[0] == 0xff && w[1] >= 0xe0) || !data.windows(2).any(|w| w == [0xff, 0]) {
        return data.into();
    }
    let mut out = Vec::with_capacity(data.len());
    let mut after = false;
    for &b in data {
        if !(after && b == 0) {
            out.push(b);
        }
        after = b == 0xff;
    }
    out.into()
}

fn letters(id: &[u8]) -> bool {
    id.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
}

/// The name of 2.4 for one of an older version.
fn later(id: [u8; 4]) -> [u8; 4] {
    let name = match &id {
        b"TYER" => "TDRC",
        b"TORY" => "TDOR",
        b"IPLS" => "TIPL",
        [a @ .., 0] => SHORT.iter().find(|(s, _)| s.as_bytes() == a).map_or("", |(_, l)| l),
        _ => "",
    };
    name.as_bytes().try_into().unwrap_or(id)
}

impl Frame {
    /// The content of a frame of this version: past the header, without what the flags add. `room`: what may still be unpacked.
    fn open(major: u8, unsynchronised: bool, raw: &[u8], room: &mut usize) -> Body {
        let mut at = if major == 2 { 6 } else { 10 };
        if major == 2 {
            return Body::At(at);
        }
        let flags = raw[9];
        let packed = flags & if major == 3 { 0x80 } else { 0x08 } != 0;
        let locked = flags & if major == 3 { 0x40 } else { 0x04 } != 0;
        let grouped = flags & if major == 3 { 0x20 } else { 0x40 } != 0;
        if locked {
            return Body::Closed;
        }
        at += usize::from(grouped);
        // A length: of 2.3 with compression, of 2.4 with a flag of its own.
        let counted = if major == 3 { packed } else { flags & 1 != 0 };
        at += if counted { 4 } else { 0 };
        if at > raw.len() {
            return Body::Closed;
        }
        let mut data = Cow::Borrowed(&raw[at..]);
        if major >= 4 && (unsynchronised || flags & 2 != 0) {
            data = undo(&raw[at..]);
        }
        if packed {
            let Ok(all) = crate::demux::inflate::inflate(&data, *room) else {
                // It has cost the time of what it unpacked to: up to 1032 times its length.
                *room -= data.len().saturating_mul(1032).min(*room);
                return Body::Closed;
            };
            *room -= all.len();
            return Body::Own(all);
        }
        match data {
            Cow::Borrowed(_) => Body::At(at),
            Cow::Owned(data) => Body::Own(data),
        }
    }

    /// A frame of a tag of this version. The name is that of 2.4, or TYER, TDAT and TIME.
    fn new(major: u8, name: &str, body: &[u8]) -> Result<Frame> {
        let mut id: [u8; 4] = name.as_bytes().try_into()?;
        let mut raw = Vec::with_capacity(10 + body.len());
        if major == 2 {
            let long = if name == "TYER" { "TDRC" } else { name };
            let short = SHORT.iter().find(|(_, l)| *l == long).with_context(|| format!("ID3v2.2 has no {name}"))?.0;
            ensure!(body.len() < 1 << 24, "too long for ID3v2.2");
            raw.extend(short.as_bytes());
            raw.extend(&(body.len() as u32).to_be_bytes()[1..]);
            id = [raw[0], raw[1], raw[2], 0];
        } else {
            ensure!(body.len() < 1 << 28, "too long for ID3v2");
            raw.extend(name.as_bytes());
            raw.extend(if major == 3 { (body.len() as u32).to_be_bytes() } else { to_safe(body.len()) });
            raw.extend([0, 0]);
        }
        let at = raw.len();
        raw.extend(body);
        Ok(Frame { id: later(id), short: major == 2, raw, body: Body::At(at) })
    }

    fn body(&self) -> Option<&[u8]> {
        match &self.body {
            Body::At(at) => self.raw.get(*at..),
            Body::Own(b) => Some(b),
            Body::Closed => None,
        }
    }

    /// Does it hold only text after the byte that says in which encoding?
    fn is_text(&self) -> bool {
        self.id[0] == b'T' && !matches!(&self.id, b"TXXX" | b"TIPL" | b"TMCL") || matches!(&self.id, b"GRP1" | b"MVNM" | b"MVIN")
    }

    /// The description and the text behind it (TXXX, COMM, USLT), as stored.
    fn described(&self) -> Option<(String, &[u8])> {
        let (&code, mut data) = self.body()?.split_first()?;
        let spoken = &self.id != b"TXXX";
        if spoken {
            data = data.get(3..)?;
        }
        match divide(code, data)? {
            (text, Some(rest)) => Some((decode(code, text)?, rest)),
            // Without the zero between them: a text alone. That of TXXX says nothing without its name.
            (_, None) => spoken.then(|| (String::new(), data)),
        }
    }

    /// The field it is shown as; empty for one that isn't text, or that can't be made out.
    fn field(&self) -> String {
        let spoken = |kind: &str| {
            let Some((description, _)) = self.described() else { return String::new() };
            let language = self.body().and_then(|b| b.get(1..4)).unwrap_or_default();
            let dash = if description.is_empty() { "" } else { "-" };
            field_name(&format!("{kind}-{description}{dash}{}", String::from_utf8_lossy(language)))
        };
        match &self.id {
            b"TXXX" => self.described().map(|(d, _)| field_name(&d)).unwrap_or_default(),
            b"COMM" => spoken("comment"),
            b"USLT" => spoken("lyrics"),
            _ if self.is_text() => {
                let id = String::from_utf8_lossy(&self.id);
                FRAMES.iter().find(|(i, _)| *i == id).map_or_else(|| id.to_lowercase(), |(_, f)| f.to_string())
            }
            _ => String::new(),
        }
    }

    /// Its text; several values are separated by zeros.
    fn text(&self) -> Option<String> {
        let (&code, all) = self.body()?.split_first()?;
        let text = if self.is_text() { decode(code, all)? } else { decode(code, self.described()?.1)? };
        Some(text.trim_end_matches('\0').to_string())
    }

    fn picture(&self) -> Option<Picture> {
        let (&code, data) = self.body()?.split_first()?;
        let (mime, data) = if self.short {
            // Three letters in 2.2, but 2.3's form in tags whose frames have old names only.
            match data {
                [a, b, c, rest @ ..] if rest.first().is_some_and(|&kind| kind < 32) && (a.is_ascii_alphabetic() || *a == b'-') => (format!("image/{}", latin_or_utf8(&[*a, *b, *c]).to_lowercase()), rest),
                _ => divide(0, data).and_then(|(m, rest)| Some((latin_or_utf8(m), rest?)))?,
            }
        } else {
            divide(0, data).and_then(|(m, rest)| Some((latin_or_utf8(m), rest?)))?
        };
        let (&kind, data) = data.split_first()?;
        let (description, data) = divide(code, data).and_then(|(d, rest)| Some((d, rest?)))?;
        // A link isn't a picture.
        (!data.is_empty() && !mime.ends_with("-->"))
            .then(|| Picture { kind, mime, description: decode(code, description).unwrap_or_default(), data: data.to_vec() })
    }
}

/// What a frame of ID3v2.4 with this picture holds.
fn picture_body(p: &Picture) -> Vec<u8> {
    let mut b = encode(4, None, &[&p.mime.replace("image/jpg", "image/jpeg")]);
    b.extend([0, p.kind]);
    b.extend(p.description.replace('\0', " ").as_bytes());
    b.push(0);
    b.extend(&p.data);
    b
}

/// Up to the zero that ends a text in this encoding, and what follows it.
fn divide(code: u8, data: &[u8]) -> Option<(&[u8], Option<&[u8]>)> {
    let (at, wide) = match code {
        0 | 3 => (data.iter().position(|&b| b == 0), 1),
        1 | 2 => (data.chunks_exact(2).position(|c| c == [0, 0]).map(|n| n * 2), 2),
        _ => return None,
    };
    Some(at.map_or((data, None), |at| (&data[..at], Some(&data[at + wide..]))))
}

/// None for an encoding that doesn't exist.
fn decode(code: u8, data: &[u8]) -> Option<String> {
    let wide = |little: bool| {
        let mut little = little;
        let mut out = Vec::with_capacity(data.len() / 2);
        let mut first = true;
        for c in data.chunks_exact(2) {
            let v = if little { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) };
            // Each value may have its own mark.
            match v {
                0xfeff if first => {}
                0xfffe if first => little = !little,
                _ => out.push(v),
            }
            first = v == 0;
        }
        String::from_utf16_lossy(&out)
    };
    Some(match code {
        0 => data.iter().map(|&b| char::from(b)).collect(),
        // Without a mark: most text has its zeros in the upper halves.
        1 => {
            let zeros = |at: usize| data.iter().skip(at).step_by(2).filter(|&&b| b == 0).count();
            wide(zeros(1) >= zeros(0))
        }
        2 => wide(false),
        3 => latin_or_utf8(data).trim_start_matches('\u{feff}').to_string(),
        _ => return None,
    })
}

/// A text with the byte for its encoding, as this version can hold it. `parts` are divided by a zero.
fn encode(major: u8, language: Option<&[u8; 3]>, parts: &[&str]) -> Vec<u8> {
    let code = if major >= 4 { 3 } else { u8::from(!parts.iter().all(|p| p.is_ascii())) };
    let mut out = vec![code];
    out.extend(language.into_iter().flatten());
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.extend(&[0, 0][..if code == 1 { 2 } else { 1 }]);
        }
        if code == 1 {
            out.extend([0xff, 0xfe]);
            out.extend(part.encode_utf16().flat_map(u16::to_le_bytes));
        } else {
            out.extend(part.as_bytes());
        }
    }
    out
}

fn digits(s: &str) -> Option<u32> {
    (s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit())).then(|| s.parse().ok()).flatten()
}

/// A date as 2.3 keeps it: the year, the day as DDMM and the time as HHMM. One that doesn't go into that stays whole in the year's place.
fn old_date(date: &str) -> (String, Option<String>, Option<String>) {
    let whole = || (date.to_string(), None, None);
    let (day, time) = match date.split_once(['T', ' ']) {
        Some((d, t)) => (d, Some(t)),
        None => (date, None),
    };
    let [y, m, d] = day.split('-').collect::<Vec<_>>()[..] else { return whole() };
    let two = |s: &str| s.len() == 2 && s.bytes().all(|b| b.is_ascii_digit());
    if digits(y).is_none() || !two(m) || !two(d) || !day_ok(&format!("{d}{m}")) {
        return whole();
    }
    let time = match time.map(|t| t.split_once(':')) {
        None => None,
        Some(Some((h, m))) if two(h) && two(m) && time_ok(&format!("{h}{m}")) => Some(format!("{h}{m}")),
        _ => return whole(),
    };
    (y.to_string(), Some(format!("{d}{m}")), time)
}

/// DDMM.
fn day_ok(s: &str) -> bool {
    digits(s).is_some_and(|n| (1..=31).contains(&(n / 100)) && (1..=12).contains(&(n % 100)))
}

/// HHMM.
fn time_ok(s: &str) -> bool {
    digits(s).is_some_and(|n| n / 100 < 24 && n % 100 < 60)
}

/// The names in a genre: "(17)", "17" or "(4)Eurodisco" as well as several with zeros between them.
fn genres(text: &str) -> String {
    let named = |g: &str| match g {
        "RX" => "Remix".to_string(),
        "CR" => "Cover".to_string(),
        _ => g.parse::<usize>().ok().filter(|_| g.len() <= 3).and_then(|n| crate::demux::names::GENRES.get(n)).map_or_else(|| g.to_string(), |g| g.to_string()),
    };
    let mut all: Vec<String> = Vec::new();
    for mut part in text.split('\0') {
        let known = |n: &str| matches!(n, "RX" | "CR") || !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
        while let Some((n, rest)) = part.strip_prefix('(').and_then(|p| p.split_once(')')).filter(|(n, _)| known(n)) {
            all.push(named(n));
            part = rest;
        }
        // Two brackets stand for one that is meant.
        all.push(named(part.strip_prefix('(').filter(|p| p.starts_with('(')).unwrap_or(part)));
    }
    all.retain(|g| !g.trim().is_empty());
    all.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    all.join("; ")
}

impl Tag {
    pub fn new(major: u8) -> Tag {
        Tag { major, minor: 0, flags: 0, frames: Vec::new(), rest: Vec::new(), cut: false }
    }

    /// The tag at the reader's place, which is behind it afterwards; None where there is none. Without `pictures` they are passed over.
    pub fn read<R: Read + Seek>(r: &mut BufReader<R>, pictures: bool) -> Result<Option<Tag>> {
        let mut head = [0; 10];
        let mut got = 0;
        while got < 10 {
            match r.read(&mut head[got..])? {
                0 => break,
                n => got += n,
            }
        }
        if got < 10 || !head.starts_with(b"ID3") {
            r.seek_relative(-(got as i64))?;
            return Ok(None);
        }
        let all = length(&head).context("damaged ID3v2 header")?;
        let [major, minor, flags] = [head[3], head[4], head[5]];
        ensure!((2..=4).contains(&major), "ID3v2.{major} is unknown");
        ensure!(major != 2 || flags & 0x40 == 0, "compressed ID3v2.2 tag");
        let size = u64::from(safe(&head[6..]).unwrap_or(0));
        let mut tag = Tag { major, minor, flags, ..Tag::new(major) };
        if major < 4 && flags & 0x80 != 0 {
            let mut data = Vec::new();
            r.by_ref().take(size).read_to_end(&mut data)?;
            tag.cut = (data.len() as u64) < size;
            let data = undo(&data);
            let n = data.len() as u64;
            tag.walk(&mut BufReader::new(std::io::Cursor::new(&data[..])), n, pictures)?;
        } else {
            tag.walk(r, size, pictures)?;
        }
        // The footer.
        r.seek_relative((all - 10 - size) as i64)?;
        Ok(Some(tag))
    }

    /// The frames in the next `left` bytes.
    fn walk<R: Read + Seek>(&mut self, r: &mut BufReader<R>, mut left: u64, pictures: bool) -> Result<()> {
        if self.major > 2 && self.flags & 0x40 != 0 && left >= 4 {
            let mut size = [0; 4];
            r.read_exact(&mut size)?;
            // 2.4 counts these four bytes, too.
            let more = if self.major == 3 { u64::from(u32::from_be_bytes(size)) } else { u64::from(safe(&size).context("damaged extended ID3v2 header")?).saturating_sub(4) };
            ensure!(more <= left - 4, "damaged extended ID3v2 header");
            r.seek_relative(more as i64)?;
            left -= 4 + more;
        }
        let long = if self.major == 2 { 6 } else { 10 };
        let mut room = UNPACKED;
        // The next ten bytes, or as many as there are, without moving on.
        let peek = |r: &mut BufReader<R>, left: u64| -> Result<Vec<u8>> {
            let mut b = Vec::with_capacity(10);
            r.by_ref().take(left.min(10)).read_to_end(&mut b)?;
            r.seek_relative(-(b.len() as i64))?;
            Ok(b)
        };
        loop {
            let head = peek(r, left)?;
            let short = self.major == 3 && head.get(3) == Some(&0) || self.major == 2;
            let name = if short { 3 } else { 4 };
            let whole = head.len() >= long && letters(&head[..name]);
            let plain = match self.major {
                _ if !whole => 0,
                2 => u64::from(u32::from_be_bytes([0, head[3], head[4], head[5]])),
                _ => u64::from(u32::from_be_bytes([head[4], head[5], head[6], head[7]])),
            };
            let size = if whole && self.major == 4 { safe(&head[4..]).map_or(plain, u64::from) } else { plain };
            if !whole || size + long as u64 > left {
                // Padding, or what can't be made out.
                r.by_ref().take(left).read_to_end(&mut self.rest)?;
                self.cut |= (self.rest.len() as u64) < left;
                let end = self.rest.iter().rposition(|&b| b != 0).map_or(0, |n| n + 1);
                self.rest.truncate(end);
                return Ok(());
            }
            let id = later([head[0], head[1], head[2], if short { 0 } else { head[3] }]);
            let skip = &id == b"APIC" && !pictures;
            let mut raw = Vec::new();
            let mut take = |r: &mut BufReader<R>, n: u64| -> Result<()> {
                if skip { r.seek_relative(n as i64)? } else { r.by_ref().take(n).read_to_end(&mut raw)?; }
                Ok(())
            };
            let mut all = size + long as u64;
            take(r, all)?;
            // Old programs write a size of 2.4 with eight bits a byte: what follows tells.
            let next = |r: &mut BufReader<R>, left: u64| -> Result<bool> {
                let next = peek(r, left)?;
                let size = next.get(4..8).map_or(0, |s| safe(s).unwrap_or_else(|| u32::from_be_bytes([s[0], s[1], s[2], s[3]])));
                Ok(next.iter().take(4).all(|&b| b == 0) || next.len() == 10 && letters(&next[..4]) && u64::from(size) + 10 <= left)
            };
            let more = plain - size;
            if more > 0 && all + more <= left && !next(r, left - all)? {
                r.seek_relative(more as i64)?;
                let fits = next(r, left - all - more)?;
                r.seek_relative(-(more as i64))?;
                if fits {
                    take(r, more)?;
                    all += more;
                }
            }
            left -= all;
            if skip {
                continue;
            }
            if (raw.len() as u64) < all {
                self.cut = true;
                self.rest = raw;
                return Ok(());
            }
            let body = Frame::open(self.major, self.flags & 0x80 != 0, &raw, &mut room);
            self.frames.push(Frame { id, short, raw, body });
        }
    }

    fn part(&self, id: &[u8; 4], ok: fn(&str) -> bool) -> Option<String> {
        self.frames.iter().filter(|f| &f.id == id).find_map(|f| f.text().filter(|t| ok(t)))
    }

    /// The day and the time that TYER leaves to frames of their own.
    fn day_and_time(&self) -> (Option<String>, Option<String>) {
        let year = self.frames.iter().any(|f| &f.id == b"TDRC" && f.text().is_some_and(|t| digits(&t).is_some()));
        let day = self.part(b"TDAT", day_ok).filter(|_| year);
        let time = self.part(b"TIME", time_ok).filter(|_| day.is_some());
        (day, time)
    }

    /// Every field with its text, several values as "a; b".
    pub fn fields(&self) -> Vec<(String, String)> {
        let (day, time) = self.day_and_time();
        let mut out = Vec::new();
        for f in &self.frames {
            let field = f.field();
            if field.is_empty() || &f.id == b"TDAT" && day.is_some() || &f.id == b"TIME" && time.is_some() {
                continue;
            }
            let Some(text) = f.text() else { continue };
            let value = match (&f.id, &day) {
                (b"TCON", _) => genres(&text),
                (b"TDRC", Some(day)) if digits(&text).is_some() => {
                    let time = time.as_ref().map(|t| format!("T{}:{}", &t[..2], &t[2..])).unwrap_or_default();
                    format!("{text}-{}-{}{time}", &day[2..], &day[..2])
                }
                _ => text.replace('\0', "; "),
            };
            out.push((field, value));
        }
        out
    }

    pub fn pictures(&self) -> impl Iterator<Item = Picture> + '_ {
        self.frames.iter().filter(|f| &f.id == b"APIC").filter_map(Frame::picture)
    }

    /// Put a field's value into the tag, or with an empty one only take the field out.
    fn set(&mut self, field: &str, value: &str) -> Result<()> {
        let (day, time) = self.day_and_time();
        let mut at = None;
        let mut named = None;
        let mut described = None;
        let mut n = 0;
        self.frames.retain(|f| {
            let of_date = field == "date" && (&f.id == b"TDAT" && day.is_some() || &f.id == b"TIME" && time.is_some());
            let gone = of_date || f.field() == field;
            if gone {
                at.get_or_insert(n);
                named = named.or(f.is_text().then_some(f.id));
                if described.is_none() && matches!(&f.id, b"TXXX" | b"COMM" | b"USLT") {
                    let language = f.body().and_then(|b| b.get(1..4)?.try_into().ok()).unwrap_or(*b"und");
                    described = f.described().map(|(d, _)| (f.id, d, language));
                }
            }
            n += usize::from(!gone);
            !gone
        });
        if value.is_empty() {
            return Ok(());
        }
        let id = FRAMES.iter().find(|(_, f)| *f == field).map(|(i, _)| i.to_string());
        let id = id.or_else(|| Some(field.to_uppercase()).filter(|f| PLAIN_FRAMES.contains(&f.as_str()) || named.is_some_and(|n| n == f.as_bytes())));
        let lyrics = field.strip_prefix("lyrics-").and_then(|l| <[u8; 3]>::try_from(l.as_bytes()).ok());
        let v = self.major;
        let mut new = Vec::new();
        match (id.as_deref(), lyrics) {
            // Another text in the language and under the description that were there.
            _ if described.as_ref().is_some_and(|(id, ..)| id != b"TXXX") => {
                let (id, description, language) = described.context("no description")?;
                new.push(Frame::new(v, std::str::from_utf8(&id)?, &encode(v, Some(&language), &[&description, value]))?);
            }
            // Without a language, as FFmpeg writes it.
            _ if field == "comment" => new.push(Frame::new(v, "COMM", &encode(v, Some(b"und"), &["", value]))?),
            (Some("TDRC"), _) if v < 4 => {
                let (year, day, time) = old_date(value);
                for (id, part) in [("TYER", Some(year)), ("TDAT", day), ("TIME", time)] {
                    if let Some(part) = part {
                        new.push(Frame::new(v, id, &encode(v, None, &[&part]))?);
                    }
                }
            }
            (Some(id), _) if v > 2 || SHORT.iter().any(|(_, l)| *l == id) => new.push(Frame::new(v, id, &encode(v, None, &[value]))?),
            (_, Some(language)) => new.push(Frame::new(v, "USLT", &encode(v, Some(&language), &["", value]))?),
            _ => new.push(Frame::new(v, "TXXX", &encode(v, None, &[described.as_ref().map_or(field, |(_, d, _)| d), value]))?),
        }
        // Where it was, else before the pictures, which take long to read.
        let at = at.or_else(|| self.frames.iter().position(|f| &f.id == b"APIC")).unwrap_or(self.frames.len());
        self.frames.splice(at..at, new);
        Ok(())
    }

    /// Everything as ID3v2.4, its text in UTF-8. False, and nothing changed, when it holds what can't be brought over.
    fn upgrade(&mut self) -> Result<bool> {
        // The flags of a group or a lock would have to go with the content.
        let closed = |f: &Frame| f.body().is_none() || self.major > 2 && f.raw[9] & if self.major == 3 { 0x20 } else { 0x40 } != 0;
        if !self.rest.is_empty() || self.frames.iter().any(|f| closed(f) || f.id[3] == 0) {
            return Ok(false);
        }
        let (day, time) = self.day_and_time();
        let mut all = Vec::with_capacity(self.frames.len());
        for f in &self.frames {
            if &f.id == b"TDAT" && day.is_some() || &f.id == b"TIME" && time.is_some() {
                continue;
            }
            let body = f.body().unwrap_or_default();
            let name = std::str::from_utf8(&f.id)?;
            let text = f.text();
            let new = match (&f.id, text) {
                (b"TDRC", Some(_)) => {
                    let date = self.fields().into_iter().find(|(k, _)| k == "date").map(|(_, v)| v).unwrap_or_default();
                    encode(4, None, &[&date])
                }
                (b"COMM" | b"USLT", Some(text)) => {
                    let language = body[1..4].try_into()?;
                    encode(4, Some(&language), &[&f.described().context("no description")?.0, &text])
                }
                (b"TXXX", Some(text)) => encode(4, None, &[&f.described().context("no description")?.0, &text]),
                (_, Some(text)) if f.is_text() => encode(4, None, &[&text]),
                (b"APIC", _) if f.short => match f.picture() {
                    Some(p) => picture_body(&p),
                    None => return Ok(false),
                },
                _ => body.to_vec(),
            };
            all.push(Frame::new(4, name, &new)?);
        }
        *self = Tag { frames: all, ..Tag::new(4) };
        Ok(true)
    }

    fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.rest.is_empty()
    }

    fn len(&self) -> u64 {
        if self.is_empty() { 0 } else { 10 + self.frames.iter().map(|f| f.raw.len() as u64).sum::<u64>() + self.rest.len() as u64 }
    }

    /// The tag with so many zeros at its end.
    fn write(&self, out: &mut Vec<u8>, padding: usize) -> Result<()> {
        let size = self.len().max(10) - 10 + padding as u64;
        ensure!(size < 1 << 28, "the tag would be larger than ID3v2 can hold");
        // Frames of 2.4 may count on the flag for all; before, unsynchronisation has been undone.
        out.extend([b'I', b'D', b'3', self.major, self.minor, self.flags & if self.major >= 4 { 0xa0 } else { 0x20 }]);
        out.extend(to_safe(size as usize));
        self.frames.iter().for_each(|f| out.extend(&f.raw));
        out.extend(&self.rest);
        out.resize(out.len() + padding, 0);
        Ok(())
    }
}

/// A new MP3's ID3v2.4 tag with `tags`, which have FFmpeg's names. The text is UTF-8; several values are written as one, joined
/// by "; ", as FFmpeg reads only the first of them.
pub(crate) fn new_id3v2(tags: &[(String, String)], pictures: &[Picture]) -> Result<Vec<u8>> {
    let mut tag = Tag::new(NEWEST);
    for (k, v) in tags {
        // No language, as with a comment.
        let field = if k == "lyrics" { "lyrics-und".into() } else { field_name(k) };
        tag.set(&field, &v.replace('\0', "; "))?;
    }
    for p in pictures {
        tag.frames.push(Frame::new(NEWEST, "APIC", &picture_body(p))?);
    }
    let mut out = Vec::new();
    if !tag.is_empty() {
        tag.write(&mut out, 1024)?;
    }
    Ok(out)
}

/// An ID3v2 tag with only iTunes' count of the silence around the sound, if the tags at the start of this file have it; else nothing.
pub(crate) fn silence(file: &[u8]) -> Vec<u8> {
    let tags = read(&mut BufReader::new(std::io::Cursor::new(file)), false).map(|(tags, _)| tags).unwrap_or_default();
    let found = tags.iter().flat_map(Tag::fields).find(|(f, _)| f.trim_start_matches("comment-").starts_with("itunsmpb"));
    let mut out = Vec::new();
    if let Some((_, value)) = found {
        let mut tag = Tag::new(3);
        let frame = Frame::new(3, "COMM", &encode(3, Some(b"eng"), &["iTunSMPB", &value]));
        tag.frames.extend(frame);
        if tag.write(&mut out, 0).is_err() {
            out.clear();
        }
    }
    out
}

/// All tags that follow each other from the start, and where they end.
pub(super) fn read<R: Read + Seek>(r: &mut BufReader<R>, pictures: bool) -> Result<(Vec<Tag>, u64)> {
    let mut tags = Vec::new();
    while let Some(tag) = Tag::read(r, pictures)? {
        tags.push(tag);
        ensure!(tags.len() < 64, "too many ID3v2 tags");
    }
    Ok((tags, r.stream_position()?))
}

/// The 128 bytes at a file's end, if they are an ID3v1 tag.
pub(super) type V1 = [u8; 128];

/// The fields of an ID3v1 tag, under the names containers use.
pub(super) fn old_fields(d: &V1) -> Vec<(&'static str, String)> {
    let text = |a: usize, b: usize| {
        let d = &d[a..b];
        let d = &d[..d.iter().position(|&b| b == 0).unwrap_or(d.len())];
        latin_or_utf8(d).trim().to_string()
    };
    let mut all = vec![("title", text(3, 33)), ("artist", text(33, 63)), ("album", text(63, 93)), ("date", text(93, 97)), ("comment", text(97, 127))];
    if d[125] == 0 && d[126] != 0 {
        all.push(("track", d[126].to_string()));
    }
    all.push(("genre", crate::demux::names::GENRES.get(d[127] as usize).map_or("", |g| g).to_string()));
    all.retain(|(_, v)| !v.is_empty());
    all
}

pub(super) fn old_tag(r: &mut (impl Read + Seek)) -> Result<Option<V1>> {
    let mut d = [0; 128];
    let len = r.seek(SeekFrom::End(0))?;
    if len < 128 {
        return Ok(None);
    }
    r.seek(SeekFrom::Start(len - 128))?;
    r.read_exact(&mut d)?;
    Ok(d.starts_with(b"TAG").then_some(d))
}

/// What to do with an MP3's tags.
pub(super) enum Task<'a> {
    Change(&'a Fields),
    /// Write everything again as ID3v2.4.
    Rewrite,
    /// This much room behind the frames, no more and no less.
    Room(usize),
    NoPictures,
}

/// Change an MP3's tags. An ID3v1 tag goes, as it would keep the old text, and what only it says moves to ID3v2; an APEv2 tag loses what
/// changes. `current`: the tags as read, for the other half of a number. Only the tag is written where it fits into the room of the old one.
pub(super) fn edit(path: &str, current: &Fields, task: Task) -> Result<()> {
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
    let _held = edit::hold(&real);
    let (mut file, writable) = edit::open(&real).with_context(|| format!("open {path}"))?;
    let (mut tags, start) = read(&mut BufReader::with_capacity(64 << 10, &file), true).with_context(|| format!("read the tags of {path}"))?;
    let len = file.metadata()?.len();
    ensure!(start <= len && !tags.iter().any(|t| t.cut), "the ID3v2 tag of {path} is cut short");
    let v1 = old_tag(&mut file)?.filter(|_| start + 128 <= len);
    let end = len - if v1.is_some() { 128 } else { 0 };
    if tags.is_empty() {
        let mut head = [0; 12];
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut head)?;
        ensure!(!matches!(&head[..4], b"RIFF" | b"OggS" | b"fLaC" | b"wvpk") && &head[4..8] != b"ftyp", "{path} isn't an MP3 file");
        tags.push(Tag::new(NEWEST));
    }
    let before = tags.iter().map(Tag::len).sum::<u64>();

    let numbered = |f: &Fields, number: &str, total: &str| match (f.get(number), f.get(total)) {
        (Some(n), Some(t)) if !n.is_empty() && !t.is_empty() => format!("{n}/{t}"),
        (n, _) => n.cloned().unwrap_or_default(),
    };
    fn set(tags: &mut [Tag], field: &str, value: &str) -> Result<()> {
        let (first, more) = tags.split_first_mut().context("no tag")?;
        first.set(field, value)?;
        more.iter_mut().try_for_each(|t| t.set(field, ""))
    }
    let of_pair = |k: &str| PAIRS.into_iter().find(|(n, t)| k == *n || k == *t);
    let merged = if let Task::Change(changes) = task { with_partners(current, changes) } else { Fields::new() };
    for (k, v) in &merged {
        match of_pair(k) {
            Some((number, total)) => {
                let value = numbered(&merged, number, total);
                set(&mut tags, number, &value)?;
                // A total without a number has a field of its own.
                set(&mut tags, total, merged.get(total).filter(|_| value.is_empty()).map_or("", |t| t))?;
            }
            None => set(&mut tags, k, v)?,
        }
    }
    // An APEv2 tag shows what ID3v2 lacks. One that can't be read stays as it is.
    let ape = super::ape::Tag::read(&mut file, true).ok();
    let told: Vec<(String, String)> = ape.iter().flat_map(|t| super::ape_text(t, true)).collect();
    let less = ape.map(|t| t.without(&merged, matches!(task, Task::NoPictures))).transpose()?.flatten().filter(|(at, _)| *at >= start);
    let in_front = less.is_none();
    let (end, behind) = less.unwrap_or((end, Vec::new()));
    // What only the ID3v1 tag holds.
    if let Some(v1) = &v1 {
        let there: std::collections::HashSet<String> = tags.iter().flat_map(|t| t.fields()).filter(|(_, v)| !v.is_empty()).map(|(k, _)| k).collect();
        for (k, v) in old_fields(v1) {
            let k = field_name(k);
            if !merged.contains_key(&k) && !there.contains(&k) {
                // ID3v1 has room for thirty letters: APEv2 may have all of them.
                let v = told.iter().find(|(n, t)| field_name(n) == k && !t.trim().is_empty()).map_or(v, |(_, t)| super::split_values(&k, t).join("; "));
                set(&mut tags, &k, &v)?;
            }
        }
    }
    let mut exact = None;
    match task {
        Task::Change(_) => {}
        Task::Rewrite => {
            for t in &mut tags {
                t.upgrade()?;
            }
        }
        Task::Room(n) => exact = Some(n),
        Task::NoPictures => tags.iter_mut().for_each(|t| t.frames.retain(|f| &f.id != b"APIC")),
    }

    let used = tags.iter().map(Tag::len).sum::<u64>();
    let room = match exact {
        Some(n) if used > 0 => used + n as u64,
        // Not where a large picture went.
        None if used > 0 && used <= start && before.saturating_sub(used) <= SLACK => start,
        _ => used + if used > 0 { PADDING as u64 } else { 0 },
    };
    let mut new = Vec::with_capacity(room as usize);
    tags.retain(|t| !t.is_empty());
    if let Some((last, first)) = tags.split_last() {
        first.iter().try_for_each(|t| t.write(&mut new, 0))?;
        last.write(&mut new, (room - used) as usize)?;
    }
    if room == start && in_front {
        writable.with_context(|| format!("open {path} for writing"))?;
        return edit::patch(&mut file, 0, &new, end).with_context(|| format!("write the tags of {path}"));
    }
    edit::replace(path, |_, to| {
        let mut out = std::fs::File::create(to)?;
        std::io::Write::write_all(&mut out, &new)?;
        edit::copy(&mut file, &mut out, start, end)?;
        std::io::Write::write_all(&mut out, &behind)?;
        // Windows won't replace a file that is still open.
        drop(file);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::super::{read as fields_of, read_with_pictures, write};
    use super::*;

    const SOUND: [u8; 600] = [0x55; 600];
    /// A picture with all that unsynchronisation has to treat.
    const COVER: &[u8] = &[0xff, 0xd8, 0xff, 0xe0, 0, 1, 0xff, 0, 0, 2, 0xff, 0xff, 0xd9];

    fn fields(v: &[(&str, &str)]) -> Fields {
        v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    fn frame(major: u8, id: &str, flags: u8, body: &[u8]) -> Vec<u8> {
        let size = (body.len() as u32).to_be_bytes();
        match major {
            2 => [id.as_bytes(), &size[1..], body].concat(),
            3 => [id.as_bytes(), &size, &[0, flags], body].concat(),
            _ => [id.as_bytes(), &to_safe(body.len()), &[0, flags], body].concat(),
        }
    }

    fn sync(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, &b) in data.iter().enumerate() {
            out.push(b);
            if b == 0xff && data.get(i + 1).is_none_or(|&n| n >= 0xe0 || n == 0) {
                out.push(0);
            }
        }
        out
    }

    /// An MP3 that begins with this tag.
    fn mp3(name: &str, major: u8, flags: u8, frames: &[Vec<u8>]) -> String {
        let mut body = frames.concat();
        if major < 4 && flags & 0x80 != 0 {
            body = sync(&body);
        }
        body.extend([0; 40]);
        let path = std::env::temp_dir().join(format!("barfoo-id3-{}-{name}.mp3", std::process::id()));
        let head = [&[b'I', b'D', b'3', major, 0, flags][..], &to_safe(body.len())].concat();
        std::fs::write(&path, [&head[..], &body, &[0xff, 0xfb, 0x90, 0x64], &SOUND].concat()).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn change(path: &str, v: &[(&str, &str)]) {
        write(path, &fields_of(path).unwrap(), &fields(v)).unwrap();
        assert!(std::fs::read(path).unwrap().ends_with(&SOUND));
    }

    fn tag(path: &str) -> Tag {
        read(&mut BufReader::new(std::fs::File::open(path).unwrap()), true).unwrap().0.remove(0)
    }

    /// A picture in a tag with unsynchronisation is the same after an edit, for barfoo and for another reader.
    #[test]
    fn unsynchronised_tags() {
        let picture = [&b"\0image/jpeg\0\x03\0"[..], COVER].concat();
        let short = [&b"\0JPG\x03\0"[..], COVER].concat();
        let counted = [&to_safe(picture.len())[..], &sync(&picture)].concat();
        for (name, major, flags, pic) in [
            ("2", 2, 0x80, frame(2, "PIC", 0, &short)),
            ("3", 3, 0x80, frame(3, "APIC", 0, &picture)),
            ("4", 4, 0x80, frame(4, "APIC", 2, &sync(&picture))),
            ("5", 4, 0, frame(4, "APIC", 3, &counted)),
            ("6", 4, 0x80, frame(4, "APIC", 3, &counted)),
        ] {
            let title = frame(major, if major == 2 { "TT2" } else { "TIT2" }, 0, b"\0Old");
            let path = mp3(&format!("sync{name}"), major, flags, &[title, pic]);
            for genre in ["Jazz", "Rock"] {
                change(&path, &[("genre", genre)]);
                let (f, pictures) = read_with_pictures(&path).unwrap();
                assert_eq!((f["title"].as_str(), f["genre"].as_str(), pictures), ("Old", genre, 1), "{name}");
                assert_eq!(tag(&path).pictures().next().unwrap().data, COVER, "{name}");
                assert_eq!(super::super::embedded_cover(&path).unwrap().unwrap().0, COVER);
                let mut head = std::fs::read(&path).unwrap();
                head.resize(head.len() + 2000, 0);
                let how = lofty::config::ParseOptions::new().read_properties(false);
                let other = <lofty::mpeg::MpegFile as lofty::file::AudioFile>::read_from(&mut std::io::Cursor::new(head), how).unwrap();
                let cover = other.id3v2().unwrap().into_iter().find_map(|f| if let lofty::id3::v2::Frame::Picture(p) = f { Some(p.picture.data().to_vec()) } else { None });
                assert_eq!(cover.as_deref(), Some(COVER), "{name}");
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    /// Frames an edit isn't about keep their bytes and their order, known or not, whole or not.
    #[test]
    fn other_frames_stay() {
        for major in [3, 4] {
            let packed = if major == 3 { 0x80 } else { 8 };
            let frames = [
                frame(major, "PRIV", 0, b"a\0one"),
                frame(major, "PRIV", 0, b"a\0two"),
                frame(major, "TIT2", 0, b"\0Old"),
                frame(major, "TXXX", 0, b"\0Key\0one"),
                frame(major, "TXXX", 0, b"\0Key\0two"),
                // UTF-16 without a mark, Latin-1 said to be UTF-8, a short comment and a short picture, a date that is none.
                frame(major, "TPE1", 0, b"\x01W\0h\0o\0"),
                frame(major, "TALB", 0, b"\x03caf\xe9"),
                frame(major, "COMM", 0, b"\0en"),
                frame(major, "APIC", 0, b"\0im"),
                frame(major, if major == 3 { "TYER" } else { "TDRC" }, 0, b"\x001999 (remaster)"),
                frame(major, "XYZ9", 0, &[1, 2, 3]),
                frame(major, "TCOM", packed, b"\0\0\0\x05no zlib"),
                frame(major, "UFID", if major == 3 { 0x40 } else { 4 }, b"locked"),
                frame(major, "GEOB", 0, &[0; 0]),
            ];
            let path = mp3(&format!("other{major}"), major, 0, &frames);
            let f = fields_of(&path).unwrap();
            assert_eq!([&f["artist"], &f["album"], &f["date"], &f["key"]], ["Who", "caf\u{e9}", "1999 (remaster)", "one"]);
            let len = std::fs::metadata(&path).unwrap().len();
            for title in ["New", "a title that takes more room than the forty bytes of padding there were"] {
                change(&path, &[("title", title)]);
                let raw: Vec<Vec<u8>> = tag(&path).frames.into_iter().map(|f| f.raw).collect();
                assert_eq!(raw.len(), frames.len());
                for (new, old) in raw.iter().zip(&frames) {
                    assert!(new == old || old == &frames[2], "{major}: {:?}", String::from_utf8_lossy(old));
                }
                assert_eq!(fields_of(&path).unwrap()["title"], title);
                assert_eq!(std::fs::metadata(&path).unwrap().len() == len, title == "New", "only the tag is written where it fits");
            }
            // All again as 2.4 isn't possible with what can't be opened: it stays.
            super::super::rewrite(&path).unwrap();
            assert_eq!(tag(&path).frames.len(), frames.len());
            std::fs::remove_file(path).unwrap();
        }
    }

    /// A comment and lyrics stay in their language and under their description when their text is another.
    #[test]
    fn spoken_texts() {
        for major in 2..=4 {
            let (comment, lyrics) = if major == 2 { ("COM", "ULT") } else { ("COMM", "USLT") };
            let frames = [frame(major, comment, 0, b"\0deu\0one"), frame(major, comment, 0, b"\0engDesc\0two"), frame(major, lyrics, 0, b"\0fra\0la")];
            let path = mp3(&format!("spoken{major}"), major, 0, &frames);
            change(&path, &[("comment", "1"), ("comment-desc-eng", "2"), ("lyrics-fra", "3")]);
            let code = if major == 4 { 3 } else { 0 };
            let text = |v: &[u8]| [&[code][..], v].concat();
            let bodies: Vec<Vec<u8>> = tag(&path).frames.iter().map(|f| f.body().unwrap().to_vec()).collect();
            assert_eq!(bodies, [text(b"deu\x001"), text(b"engDesc\x002"), text(b"fra\x003")]);
            std::fs::remove_file(path).unwrap();
        }
        // The kind of a picture's data in small letters.
        let path = mp3("small", 2, 0, &[frame(2, "PIC", 0, &[&b"\0jpg\x03\0"[..], COVER].concat())]);
        assert_eq!(tag(&path).pictures().next().unwrap().data, COVER);
        std::fs::remove_file(path).unwrap();
    }

    /// Edits of one file at the same time all arrive, whether they fit into the tag's room or not.
    #[test]
    fn edits_at_once() {
        let path = mp3("both", 3, 0, &[frame(3, "TIT2", 0, b"\0Old")]);
        std::thread::scope(|s| {
            for part in 0..3 {
                let path = &path;
                s.spawn(move || (0..12).for_each(|n| {
                    let text = "x".repeat(1 + n * 97 * (part + 1));
                    edit(path, &Fields::new(), Task::Change(&fields(&[(&format!("field {part} {n}"), &text)]))).unwrap();
                }));
            }
        });
        let f = fields_of(&path).unwrap();
        assert_eq!((f.len(), f["title"].as_str()), (37, "Old"));
        assert!(std::fs::read(&path).unwrap().ends_with(&[&[0xff, 0xfb, 0x90, 0x64][..], &SOUND].concat()));
        std::fs::remove_file(path).unwrap();
    }

    /// Whatever is typed as a date can be read again and changed again, in tags of every version.
    #[test]
    fn dates_and_totals() {
        for major in 2..=4 {
            let id = if major == 2 { "TT2" } else { "TIT2" };
            let path = mp3(&format!("dates{major}"), major, 0, &[frame(major, id, 0, b"\0Song")]);
            for date in ["May 1999", "1999/05/02", "02/05/1999", "1999;2003", "c.1999", "199?", "1999-05-02", "1999-05-02T10:20", "1999-13-40", "1999"] {
                change(&path, &[("date", date)]);
                assert_eq!(fields_of(&path).unwrap()["date"], date, "{major}");
            }
            // A total without its number isn't lost, and joins it later.
            change(&path, &[("totaltracks", "12")]);
            let f = fields_of(&path).unwrap();
            assert_eq!((f["totaltracks"].as_str(), f.get("tracknumber")), ("12", None));
            change(&path, &[("tracknumber", "3")]);
            let f = fields_of(&path).unwrap();
            assert_eq!((f["totaltracks"].as_str(), f["tracknumber"].as_str()), ("12", "3"));
            change(&path, &[("tracknumber", ""), ("totaltracks", ""), ("title", "S\u{f8}ng \u{4e00}"), ("mixed case", "x")]);
            super::super::rewrite(&path).unwrap();
            let f = fields_of(&path).unwrap();
            assert_eq!((f["title"].as_str(), f["date"].as_str(), f.len()), ("S\u{f8}ng \u{4e00}", "1999", 3));
            assert_eq!(tag(&path).major, 4);
            std::fs::remove_file(path).unwrap();
        }
    }

    /// Damage gives an error and leaves the file, and no input is too odd to be read.
    #[test]
    fn damaged_tags() {
        let path = mp3("bad", 3, 0, &[frame(3, "TIT2", 0, b"\0Old"), frame(3, "APIC", 0, COVER)]);
        let good = std::fs::read(&path).unwrap();
        for len in 0..87 {
            std::fs::write(&path, &good[..len]).unwrap();
            assert!(edit(&path, &Fields::new(), Task::Change(&fields(&[("title", "New")]))).is_err(), "{len}");
            assert!(std::fs::read(&path).unwrap() == good[..len]);
        }
        std::fs::remove_file(path).unwrap();
        let mut seed = 1u32;
        for _ in 0..3000 {
            let mut d = good.clone();
            for _ in 0..4 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = (seed >> 8) as usize % 90;
                d[at] = seed as u8;
            }
            d[3] = 2 + (seed >> 24) as u8 % 3;
            if let Ok((tags, _)) = read(&mut BufReader::new(std::io::Cursor::new(&d)), true) {
                tags.iter().for_each(|t| drop((t.fields(), t.pictures().count())));
            }
        }
    }
}
