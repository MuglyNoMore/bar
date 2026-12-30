//! Tags that several containers share, under the names FFmpeg gives them, which the rest of barfoo goes by. After ID3's own
//! descriptions (id3v2.2.0, 2.3.0, 2.4.0, ID3v1.1) and that of APEv2.

use super::inflate::inflate;
use super::io::cut_off;
use super::{sniff, Picture, Reader, Want};
use crate::tags::field_name;
use anyhow::Result;

/// More fields than this no file has, and each is compared with all before it.
pub const MOST: usize = 1000;
/// So many genres are kept, and tags at one end of a file looked at: hundreds of them are damage.
const MANY: usize = 100;

#[derive(Clone, Debug, Default)]
pub struct Tags {
    pub fields: Vec<(String, String)>,
    pub pictures: Vec<Picture>,
    pub picture_count: usize,
}

impl Tags {
    /// The first of a name counts.
    fn put(&mut self, name: &str, value: String) {
        if !name.is_empty() && !value.is_empty() && self.fields.len() < MOST && !self.fields.iter().any(|(n, _)| n.eq_ignore_ascii_case(name)) {
            self.fields.push((name.into(), value));
        }
    }

    /// What `other` has beyond these.
    pub fn add(&mut self, mut other: Tags) {
        other.fields.truncate(MOST.saturating_sub(self.fields.len()));
        let have: Vec<_> = self.fields.iter().map(|(n, _)| field_name(n)).collect();
        self.fields.extend(other.fields.into_iter().filter(|(n, _)| !have.contains(&field_name(n))));
        if self.picture_count == 0 {
            (self.pictures, self.picture_count) = (other.pictures, other.picture_count);
        }
    }
}

/// How long an APEv2 tag is of whose header these are the first bytes. Mostly they stand at a file's end.
pub fn ape_in_front(b: &[u8]) -> Option<u64> {
    let b: &[u8; 32] = b.first_chunk()?;
    let long = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    // Its size is without the header.
    (b.starts_with(b"APETAGEX") && long(20) >> 29 & 1 == 1).then(|| 32 + u64::from(long(12)))
}

/// All ID3v2 tags that follow each other from here on, and APEv2 tags among them; the reader is behind them afterwards.
pub fn id3v2(r: &mut Reader, want: Want) -> Result<Tags> {
    let mut tags = Tags::default();
    for i in 0.. {
        let ape = ape_in_front(r.peek(32)?).filter(|n| *n <= r.left());
        let Some(n) = ape.or(sniff::tag(r.peek(10)?)) else { break };
        let next = r.at() + n;
        if want > Want::Audio && i < MANY && ape.is_some() {
            r.skip(32)?;
            tags.add(items(r, next, want)?);
        } else if want > Want::Audio && i < MANY {
            tags.add(whole(r, want)?);
        }
        r.seek(next)?;
    }
    Ok(tags)
}

/// The same in memory, as ASF, WAV and AIFF have it in a chunk.
pub fn id3v2_in(data: &[u8], want: Want) -> Tags {
    Reader::new(std::io::Cursor::new(data.to_vec())).and_then(|mut r| id3v2(&mut r, want)).unwrap_or_default()
}

/// Bytes whose highest bit is always 0.
fn safe(b: &[u8]) -> u64 {
    b.iter().fold(0, |n, v| n << 7 | u64::from(v & 0x7f))
}

/// Undoes "unsynchronisation": a 0 was put behind every 0xff, so that nothing looks like a frame.
fn joined(d: &[u8]) -> Vec<u8> {
    let mut last = 0;
    d.iter().copied().filter(|&b| std::mem::replace(&mut last, b) != 0xff || b != 0).collect()
}

/// One tag. Damage ends it, and what came before counts.
fn whole(r: &mut Reader, want: Want) -> Result<Tags> {
    let mut found = Found { want, tags: Tags::default(), room: UNPACKED, dates: Default::default() };
    let head: [u8; 10] = r.array()?;
    let (version, flags) = (head[3], head[5]);
    let end = (r.at() + safe(&head[6..])).min(r.len());
    // Before version 4 the sizes within the tag are those from before the zeros were put in.
    let read = if version < 4 && flags & 0x80 != 0 {
        let plain = joined(&r.bytes(end - r.at())?);
        let end = plain.len() as u64;
        found.frames(&mut Reader::new(std::io::Cursor::new(plain))?, end, version, flags)
    } else {
        found.frames(r, end, version, flags)
    };
    match read {
        Err(e) if !cut_off(&e) => Err(e),
        _ => Ok(found.done()),
    }
}

/// The names of version 2, which have three letters, in the later ones.
const SHORT: [(&[u8; 3], &[u8; 4]); 45] = [
    (b"COM", b"COMM"), (b"PIC", b"APIC"), (b"ULT", b"USLT"), (b"TAL", b"TALB"), (b"TBP", b"TBPM"), (b"TCM", b"TCOM"), (b"TCO", b"TCON"),
    (b"TCP", b"TCMP"), (b"TCR", b"TCOP"), (b"TDA", b"TDAT"), (b"TDY", b"TDLY"), (b"TEN", b"TENC"), (b"TFT", b"TFLT"), (b"TIM", b"TIME"),
    (b"TKE", b"TKEY"), (b"TLA", b"TLAN"), (b"TLE", b"TLEN"), (b"TMT", b"TMED"), (b"TOA", b"TOPE"), (b"TOF", b"TOFN"), (b"TOL", b"TOLY"),
    (b"TOR", b"TORY"), (b"TOT", b"TOAL"), (b"TP1", b"TPE1"), (b"TP2", b"TPE2"), (b"TP3", b"TPE3"), (b"TP4", b"TPE4"), (b"TPA", b"TPOS"),
    (b"TPB", b"TPUB"), (b"TRC", b"TSRC"), (b"TRD", b"TRDA"), (b"TRK", b"TRCK"), (b"TS2", b"TSO2"), (b"TSA", b"TSOA"), (b"TSC", b"TSOC"),
    (b"TSI", b"TSIZ"), (b"TSP", b"TSOP"), (b"TSS", b"TSSE"), (b"TST", b"TSOT"), (b"TT1", b"TIT1"), (b"TT2", b"TIT2"), (b"TT3", b"TIT3"),
    (b"TXT", b"TEXT"), (b"TXX", b"TXXX"), (b"TYE", b"TYER"),
];

/// FFmpeg's names of text frames. The others keep their own.
const NAMED: [(&str, &str); 21] = [
    ("TALB", "album"), ("TCMP", "compilation"), ("TCOM", "composer"), ("TCON", "genre"), ("TCOP", "copyright"), ("TDEN", "creation_time"), ("TENC", "encoded_by"),
    ("TIT1", "grouping"), ("TIT2", "title"), ("TLAN", "language"), ("TPE1", "artist"), ("TPE2", "album_artist"), ("TPE3", "performer"), ("TPOS", "disc"),
    ("TPUB", "publisher"), ("TRCK", "track"), ("TSOA", "album-sort"), ("TSOP", "artist-sort"), ("TSOT", "title-sort"), ("TSSE", "encoder"), ("TSST", "disc_subtitle"),
];

/// Text longer than this isn't read.
const TEXT: u64 = 4 << 20;

/// As much as a tag's compressed frames may unpack to.
const UNPACKED: usize = 64 << 20;

struct Found {
    want: Want,
    tags: Tags,
    /// What is left of `UNPACKED`.
    room: usize,
    /// Those of the frames in `DATES`.
    dates: [String; 5],
}

/// When it was recorded, since version 4; until version 3 its year, day and time; when it was published.
const DATES: [&[u8; 4]; 5] = [b"TDRC", b"TYER", b"TDAT", b"TIME", b"TDRL"];

/// Is this a frame's name? Some programs wrote version 2's into later tags, with a 0 or a space behind it.
fn is_name(b: &[u8]) -> bool {
    let (last, first) = b.split_last().unwrap();
    first.iter().enumerate().all(|(i, c)| c.is_ascii_uppercase() || i > 0 && c.is_ascii_digit()) && (last.is_ascii_uppercase() || last.is_ascii_digit() || b.len() == 4 && matches!(last, 0 | b' '))
}

impl Found {
    fn frames(&mut self, r: &mut Reader, end: u64, version: u8, flags: u8) -> Result<()> {
        // In version 2 the bit means a compression that was never defined.
        if !(2..=4).contains(&version) || version == 2 && flags & 0x40 != 0 {
            return Ok(());
        }
        if flags & 0x40 != 0 {
            let size: [u8; 4] = r.array()?;
            r.skip(if version == 4 { safe(&size).saturating_sub(4) } else { u32::from_be_bytes(size).into() })?;
        }
        let head = if version == 2 { 6 } else { 10 };
        while r.at() + head < end {
            let (mut name, size, bits) = if version == 2 {
                let b: [u8; 6] = r.array()?;
                ([b[0], b[1], b[2], 0], u32::from_be_bytes([0, b[3], b[4], b[5]]).into(), 0)
            } else {
                let b: [u8; 10] = r.array()?;
                let size = [b[4], b[5], b[6], b[7]];
                let plain = u64::from(u32::from_be_bytes(size));
                let size = if version == 4 && self.is_safe(r, end, size)? { safe(&size) } else { plain };
                ([b[0], b[1], b[2], b[3]], size, u16::from_be_bytes([b[8], b[9]]))
            };
            let next = r.at() + size;
            if !is_name(&name[..if version == 2 { 3 } else { 4 }]) || next > end {
                // Padding, or damage.
                break;
            }
            if matches!(name[3], 0 | b' ') {
                match SHORT.iter().find(|(s, _)| name.starts_with(&s[..])) {
                    Some((_, long)) => name = **long,
                    None => name = *b"----",
                }
            }
            let picture = &name == b"APIC";
            if picture && self.want < Want::Pictures {
                self.tags.picture_count += 1;
            } else if picture || size <= TEXT && (name[0] == b'T' || matches!(&name, b"COMM" | b"USLT")) {
                let most = if picture { usize::MAX } else { TEXT as usize };
                if let Some(d) = undone(r.bytes(size)?, version, flags, bits, most, &mut self.room) {
                    self.frame(&name, &d, version);
                }
            }
            r.seek(next)?;
        }
        Ok(())
    }

    /// Is a size in version 4 stored as it should be, seven bits to a byte? Some programs wrote it as in version 3: then the next
    /// frame shows it.
    fn is_safe(&self, r: &mut Reader, end: u64, size: [u8; 4]) -> Result<bool> {
        if size.iter().any(|b| b & 0x80 != 0) {
            return Ok(false);
        }
        let from = r.at();
        let mut follows = |n: u64| -> Result<bool> {
            if from + n + 10 >= end {
                return Ok(from + n <= end);
            }
            r.seek(from + n)?;
            let b = r.peek(4)?;
            Ok(b.len() == 4 && (b == [0; 4] || is_name(b)))
        };
        let plain = u32::from_be_bytes(size).into();
        let good = plain < 0x80 || follows(safe(&size))? || !follows(plain)?;
        r.seek(from)?;
        Ok(good)
    }

    fn frame(&mut self, name: &[u8; 4], d: &[u8], version: u8) {
        let Some((&code, d)) = d.split_first() else { return };
        match name {
            b"APIC" => {
                let (mime, d) = if version == 2 {
                    let Some((form, d)) = d.split_first_chunk::<3>() else { return };
                    (form.iter().map(|b| *b as char).collect(), d)
                } else {
                    first(0, d)
                };
                let Some((&kind, d)) = d.split_first() else { return };
                let (description, d) = first(code, d);
                // Only an address.
                if mime != "-->" && !d.is_empty() {
                    self.tags.picture_count += 1;
                    self.tags.pictures.push(Picture { kind: if kind > 20 { 0 } else { kind }, mime: mime_of(&mime, d), description: description.trim_end().into(), data: d.to_vec() });
                }
            }
            b"COMM" | b"USLT" => {
                let Some((language, d)) = d.split_first_chunk::<3>() else { return };
                let language = if language.iter().all(u8::is_ascii_alphabetic) { String::from_utf8_lossy(language).to_lowercase() } else { String::new() };
                let (description, d) = first(code, d);
                let mut name = if name == b"COMM" { "comment" } else { "lyrics" }.to_string();
                for part in [&description[..], if matches!(&language[..], "und" | "xxx") { "" } else { &language }] {
                    if !part.is_empty() {
                        name += "-";
                        name += part;
                    }
                }
                self.tags.put(&name, first(code, d).0);
            }
            b"TXXX" => {
                let (name, d) = first(code, d);
                // FFmpeg writes some frames' names here.
                let name = NAMED.iter().find(|(id, _)| name.eq_ignore_ascii_case(id)).map_or(&name[..], |(_, n)| n);
                self.tags.put(name, all(code, d).join("; "));
            }
            _ => {
                let values = all(code, d);
                if let Some(i) = DATES.iter().position(|n| *n == name) {
                    if self.dates[i].is_empty() {
                        self.dates[i] = values.into_iter().next().unwrap_or_default();
                    }
                    return;
                }
                let values = if name == b"TCON" { genres(&values) } else { values };
                let name = std::str::from_utf8(name).unwrap_or_default();
                self.tags.put(NAMED.iter().find(|(id, _)| *id == name).map_or(name, |(_, n)| n), values.join("; "));
            }
        }
    }

    fn done(self) -> Tags {
        let mut tags = self.tags;
        let four = |s: &str| s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit());
        let [recorded, mut date, day, time, published] = self.dates;
        // Day and month, hours and minutes.
        if four(&date) && four(&day) {
            date += &format!("-{}-{}", &day[2..], &day[..2]);
            if four(&time) {
                date += &format!(" {}:{}", &time[..2], &time[2..]);
            }
        }
        for d in [recorded, date, published] {
            tags.put("date", d);
        }
        tags
    }
}

/// A frame's contents as they were before they were compressed and the like. None: encrypted, damaged, or longer than `most` or the `room` there is.
fn undone(mut d: Vec<u8>, version: u8, flags: u8, bits: u16, most: usize, room: &mut usize) -> Option<Vec<u8>> {
    let (packed, locked, group, pushed, sized) = match version {
        3 => (bits & 0x80 != 0, bits & 0x40 != 0, bits & 0x20 != 0, false, bits & 0x80 != 0),
        4 => (bits & 8 != 0, bits & 4 != 0, bits & 0x40 != 0, bits & 2 != 0 || flags & 0x80 != 0, bits & 1 != 0),
        _ => (false, false, false, false, false),
    };
    if locked {
        return None;
    }
    let mut size = None;
    let mut from = 0;
    if version == 4 && group {
        from += 1;
    }
    if sized {
        let b = d.get(from..from + 4)?;
        size = Some(if version == 4 { safe(b) } else { u32::from_be_bytes(b.try_into().ok()?).into() });
        from += 4;
    }
    if version == 3 && group {
        from += 1;
    }
    d.drain(..from.min(d.len()));
    // Where the length is that from before already, nothing was put in, whatever the tag's own flag says.
    if pushed && (packed || size != Some(d.len() as u64)) {
        d = joined(&d);
    }
    if packed {
        let allowed = size.map_or(1 << 24, |s| s.min(UNPACKED as u64) as usize).min(most).min(*room);
        let all = inflate(&d, allowed).ok();
        // What fails has cost the time, too.
        *room -= all.as_ref().map_or(allowed, |a| a.len());
        let all = all?;
        return Some(all);
    }
    Some(d)
}

/// The text up to the first zero, and what is behind that.
fn first(code: u8, d: &[u8]) -> (String, &[u8]) {
    if !matches!(code, 1 | 2) {
        let end = d.iter().position(|b| *b == 0).unwrap_or(d.len());
        let text = if code == 3 { crate::tags::latin_or_utf8(&d[..end]) } else { latin(&d[..end]) };
        return (text, d.get(end + 1..).unwrap_or_default());
    }
    let words = d.as_chunks::<2>().0;
    let end = words.iter().position(|w| *w == [0, 0]).unwrap_or(words.len());
    // The order of the bytes stands in front. Where it is missing: most text has its zeros in the upper halves.
    let zeros = |i: usize| words[..end].iter().filter(|w| w[i] == 0).count();
    let (big, words) = match words[..end].split_first() {
        Some(([0xfe, 0xff], w)) => (true, w),
        Some(([0xff, 0xfe], w)) => (false, w),
        _ => (code == 2 || zeros(0) > zeros(1), &words[..end]),
    };
    let text = char::decode_utf16(words.iter().map(|w| if big { u16::from_be_bytes(*w) } else { u16::from_le_bytes(*w) }));
    (text.map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect(), d.get(2 * end + 2..).unwrap_or_default())
}

/// All texts in it: version 4 allows several.
fn all(code: u8, mut d: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    while !d.is_empty() {
        let (text, rest) = first(code, d);
        if !text.trim().is_empty() {
            out.push(text);
        }
        d = rest;
    }
    out
}

fn latin(d: &[u8]) -> String {
    d.iter().map(|b| *b as char).collect()
}

/// Genres can be numbers: `17`, or until version 3 `(17)(4)Eurodisco`, with a more exact name behind them.
fn genres(values: &[String]) -> Vec<String> {
    let named = |n: &str| match n {
        "RX" => Some("Remix"),
        "CR" => Some("Cover"),
        n => n.parse().ok().and_then(genre),
    };
    let mut out = Vec::new();
    let mut put = |g: &str| {
        if out.len() < MANY && !g.is_empty() && !out.iter().any(|o| o == g) {
            out.push(g.to_string());
        }
    };
    for v in values {
        let mut v = v.trim();
        while let Some((n, rest)) = v.strip_prefix('(').and_then(|v| v.split_once(')')) {
            let Some(g) = named(n) else { break };
            put(g);
            v = rest;
        }
        // A bracket that belongs to the name is doubled.
        let v = v.strip_prefix('(').filter(|v| v.starts_with('(')).unwrap_or(v);
        put(named(v).unwrap_or(v));
    }
    out
}

/// A picture's type by its first bytes, else as given.
pub(crate) fn mime_of(given: &str, d: &[u8]) -> String {
    match d {
        [0xff, 0xd8, 0xff, ..] => "image/jpeg".into(),
        [0x89, b'P', b'N', b'G', ..] => "image/png".into(),
        [b'G', b'I', b'F', b'8', ..] => "image/gif".into(),
        [b'B', b'M', ..] => "image/bmp".into(),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => "image/webp".into(),
        _ if given.contains('/') => given.to_lowercase(),
        _ => format!("image/{}", given.to_lowercase()),
    }
}

/// ID3v1.
fn old(b: &[u8]) -> Option<Tags> {
    let b: &[u8; 128] = b.first_chunk()?;
    if !b.starts_with(b"TAG") {
        return None;
    }
    let mut tags = Tags::default();
    for (name, from, to) in [("title", 3, 33), ("artist", 33, 63), ("album", 63, 93), ("date", 93, 97), ("comment", 97, 127)] {
        tags.put(name, super::riff::text(&b[from..to]));
    }
    if b[125] == 0 && b[126] != 0 {
        tags.put("track", b[126].to_string());
    }
    tags.put("genre", genre(b[127]).unwrap_or_default().into());
    Some(tags)
}

/// What stands behind the audio.
#[derive(Default)]
pub struct Behind {
    /// Where the audio ends.
    pub end: u64,
    pub ape: Option<Tags>,
    pub id3v1: Option<Tags>,
}

/// Goes back from the file's end over the tags there, in any order, but not before `from`.
pub fn behind(r: &mut Reader, from: u64, want: Want) -> Result<Behind> {
    let mut b = Behind { end: r.len(), ..Default::default() };
    // `n` bytes before the end.
    fn before(r: &mut Reader, from: u64, end: u64, n: u64) -> Result<&[u8]> {
        if end.saturating_sub(from) < n {
            return Ok(&[]);
        }
        r.seek(end - n)?;
        r.peek(n as usize)
    }
    // Most tags are short: one look has them all.
    r.seek(b.end.saturating_sub(4096).max(from))?;
    r.peek(4096)?;
    for _ in 0..MANY {
        let last = b.end;
        if let Some(t) = old(before(r, from, b.end, 128)?) {
            b.id3v1 = b.id3v1.or(Some(t));
            b.end -= 128;
            if before(r, from, b.end, 227)?.starts_with(b"TAG+") {
                b.end -= 227;
            }
        }
        if let Some(&[b'A', b'P', b'E', b'T', b'A', b'G', b'E', b'X', _, _, _, _, s0, s1, s2, s3, .., f0, f1, f2, f3, _, _, _, _, _, _, _, _]) = before(r, from, b.end, 32)?.first_chunk::<32>() {
            // The size counts the footer, but not the header.
            let (size, flags) = (u64::from(u32::from_le_bytes([s0, s1, s2, s3])), u32::from_le_bytes([f0, f1, f2, f3]));
            let head = if flags >> 31 == 1 { 32 } else { 0 };
            if size >= 32 && size + head <= b.end - from && flags >> 29 & 1 == 0 {
                if want > Want::Audio && b.ape.is_none() {
                    r.seek(b.end - size)?;
                    b.ape = Some(items(r, b.end - 32, want)?);
                }
                b.end -= size + head;
            }
        }
        if let Some((size, b"LYRICS200")) = before(r, from, b.end, 15)?.split_at_checked(6) {
            if let Some(n) = std::str::from_utf8(size).ok().and_then(|s| s.parse::<u64>().ok()).filter(|n| n + 15 <= b.end - from) {
                b.end -= n + 15;
            }
        }
        // Version 4's tag with a footer may stand at the end.
        if let Some(h) = before(r, from, b.end, 10)?.first_chunk::<10>().filter(|h| h.starts_with(b"3DI")) {
            b.end -= Some(safe(&h[6..]) + 20).filter(|n| *n <= b.end - from).unwrap_or(0);
        }
        if b.end == last {
            break;
        }
    }
    Ok(b)
}

/// APEv2's items from here to `end`, under their own names.
fn items(r: &mut Reader, end: u64, want: Want) -> Result<Tags> {
    let mut tags = Tags::default();
    while r.at() + 11 <= end {
        let (size, flags) = (u64::from(r.le32()?), r.le32()?);
        let b = r.peek(256)?;
        let Some(n) = b.iter().position(|b| *b == 0).filter(|&n| n > 0 && b[..n].iter().all(|b| (0x20..0x7f).contains(b))) else { break };
        let name = latin(&b[..n]);
        r.skip(n as u64 + 1)?;
        let next = r.at() + size;
        if next > end {
            break;
        }
        let cover = name.to_lowercase().strip_prefix("cover art (").map(|k| match k { "front)" => 3, "back)" => 4, _ => 0 });
        match (flags >> 1 & 3, cover) {
            (0, _) if size <= TEXT => {
                let d = r.bytes(size)?;
                let text = String::from_utf8(d).unwrap_or_else(|e| latin(e.as_bytes()));
                tags.put(&name, text.split('\0').filter(|t| !t.trim().is_empty()).collect::<Vec<_>>().join("; "));
            }
            (1, Some(kind)) => {
                tags.picture_count += 1;
                if want == Want::Pictures {
                    // Its file's name stands in front.
                    let d = r.bytes(size)?;
                    let (file, data) = first(3, &d);
                    let form = file.rsplit_once('.').map_or("", |(_, e)| e);
                    tags.pictures.push(Picture { kind, mime: mime_of(if form.eq_ignore_ascii_case("jpg") { "jpeg" } else { form }, data), description: String::new(), data: data.to_vec() });
                }
            }
            _ => {}
        }
        r.seek(next)?;
    }
    Ok(tags)
}

/// ID3v1's genres and Winamp's, as MP3s show them.
pub(crate) const GENRES: [&str; 192] = [
    "Blues", "Classic rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop", "Jazz", "Metal", "New Age", "Oldies", "Other", "Pop", "R&B",
    "Rap", "Reggae", "Rock", "Techno", "Industrial", "Alternative", "Ska", "Death metal", "Pranks", "Soundtrack", "Euro-Techno", "Ambient",
    "Trip-Hop", "Vocal", "Jazz & Funk", "Fusion", "Trance", "Classical", "Instrumental", "Acid", "House", "Game", "Sound clip", "Gospel", "Noise",
    "Alternative Rock", "Bass", "Soul", "Punk", "Space", "Meditative", "Instrumental Pop", "Instrumental Rock", "Ethnic", "Gothic", "Darkwave",
    "Techno-Industrial", "Electronic", "Pop-Folk", "Eurodance", "Dream", "Southern Rock", "Comedy", "Cult", "Gangsta", "Top 40", "Christian Rap",
    "Pop/Funk", "Jungle", "Native US", "Cabaret", "New Wave", "Psychedelic", "Rave", "Show tunes", "Trailer", "Lo-Fi", "Tribal", "Acid Punk",
    "Acid Jazz", "Polka", "Retro", "Musical", "Rock ’n’ Roll", "Hard Rock", "Folk", "Folk-Rock", "National Folk", "Swing", "Fast Fusion", "Bebop",
    "Latin", "Revival", "Celtic", "Bluegrass", "Avantgarde", "Gothic Rock", "Progressive Rock", "Psychedelic Rock", "Symphonic Rock", "Slow rock",
    "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour", "Speech", "Chanson", "Opera", "Chamber music", "Sonata", "Symphony", "Booty bass",
    "Primus", "Porn groove", "Satire", "Slow jam", "Club", "Tango", "Samba", "Folklore", "Ballad", "Power Ballad", "Rhythmic Soul", "Freestyle",
    "Duet", "Punk Rock", "Drum Solo", "A cappella", "Euro-House", "Dance Hall", "Goa music", "Drum & Bass", "Club-House", "Hardcore Techno", "Terror",
    "Indie", "BritPop", "Negerpunk", "Polsk Punk", "Beat", "Christian Gangsta Rap", "Heavy Metal", "Black Metal", "Crossover",
    "Contemporary Christian", "Christian rock", "Merengue", "Salsa", "Thrash Metal", "Anime", "Jpop", "Synthpop", "Abstract", "Art Rock", "Baroque",
    "Bhangra", "Big beat", "Breakbeat", "Chillout", "Downtempo", "Dub", "EBM", "Eclectic", "Electro", "Electroclash", "Emo", "Experimental", "Garage",
    "Global", "IDM", "Illbient", "Industro-Goth", "Jam Band", "Krautrock", "Leftfield", "Lounge", "Math Rock", "New Romantic", "Nu-Breakz",
    "Post-Punk", "Post-Rock", "Psytrance", "Shoegaze", "Space Rock", "Trop Rock", "World Music", "Neoclassical", "Audiobook", "Audio theatre",
    "Neue Deutsche Welle", "Podcast", "Indie-Rock", "G-Funk", "Dubstep", "Garage Rock", "Psybient",
];

/// The same, as FFmpeg spells them.
pub fn genre(n: u8) -> Option<&'static str> {
    Some(match n {
        1 => "Classic Rock",
        22 => "Death Metal",
        29 => "Jazz+Funk",
        37 => "Sound Clip",
        40 => "AlternRock",
        64 => "Native American",
        69 => "Showtunes",
        78 => "Rock & Roll",
        95 => "Slow Rock",
        104 => "Chamber Music",
        107 => "Booty Bass",
        109 => "Porn Groove",
        111 => "Slow Jam",
        123 => "A Cappella",
        126 => "Goa",
        141 => "Christian Rock",
        152 => "Big Beat",
        184 => "Audio Theatre",
        187 => "Indie Rock",
        _ => return GENRES.get(usize::from(n)).copied(),
    })
}

/// RIFF's INFO names; `None` stays as it is.
pub fn riff(key: &[u8; 4]) -> Option<&'static str> {
    Some(match key {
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
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
