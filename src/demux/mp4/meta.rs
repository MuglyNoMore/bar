//! Tags and pictures: iTunes' (`ilst`), QuickTime's strings in `udta` and its named keys (`mdta`). They get the names FFmpeg gives
//! them, which libraries, playlists and the converter are full of.

use super::super::{names, Picture};
use super::{atoms, Atom, Reader, Want};
use anyhow::Result;

/// Longer ones aren't text, and larger ones no covers.
const LONGEST: u64 = 16 << 20;
const LARGEST: u64 = 64 << 20;

#[derive(Default)]
pub struct Meta {
    /// The file's, and the stream's own.
    pub tags: Tags,
    pub pictures: Vec<Picture>,
    pub picture_count: usize,
    /// iTunes' count of samples: silence in front, silence behind, sound.
    pub smpb: Option<[i64; 3]>,
}

/// Names are the same whatever their case. A new value for one goes to the end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tags(pub Vec<(String, String)>);

impl Tags {
    fn take(&mut self, key: &str) -> Option<String> {
        // The last one takes its place.
        self.0.iter().position(|(k, _)| k.eq_ignore_ascii_case(key)).map(|i| self.0.swap_remove(i).1)
    }

    fn set(&mut self, key: &str, value: String) {
        self.take(key);
        self.put(key, value);
    }

    fn put(&mut self, key: &str, value: String) {
        if self.0.len() < names::MOST {
            self.0.push((key.into(), value));
        }
    }

    fn add(&mut self, key: &str, value: String) {
        // Longer by what is new, not made anew: there may be very many.
        let all = match self.take(key) {
            Some(before) => before + ";" + &value,
            None if self.0.len() >= names::MOST => return,
            None => value,
        };
        self.put(key, all);
    }
}

/// What a value is, where it isn't text.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Text,
    /// Bytes without a length and a language in front, in QuickTime's strings.
    Bare,
    /// "n/total".
    Pair,
    /// A number in the first byte, or the fourth.
    Byte,
    Fourth,
    Genre,
}

fn name(kind: &[u8; 4]) -> Option<(&'static str, Kind)> {
    use Kind::*;
    Some(match kind {
        b"@PRM" => ("premiere_version", Bare),
        b"@PRQ" => ("quicktime_version", Bare),
        b"FIRM" => ("firmware", Bare),
        b"aART" => ("album_artist", Text),
        b"akID" => ("account_type", Byte),
        b"apID" => ("account_id", Text),
        b"catg" => ("category", Text),
        b"cpil" => ("compilation", Byte),
        b"cprt" => ("copyright", Text),
        b"desc" => ("description", Text),
        b"disk" => ("disc", Pair),
        b"egid" => ("episode_uid", Byte),
        b"gnre" => ("genre", Genre),
        b"hdvd" => ("hd_video", Byte),
        b"keyw" => ("keywords", Text),
        b"ldes" => ("synopsis", Text),
        b"manu" => ("make", Text),
        b"modl" => ("model", Text),
        b"name" => ("name", Text),
        b"pcst" => ("podcast", Byte),
        b"pgap" => ("gapless_playback", Byte),
        b"purd" => ("purchase_date", Text),
        b"rtng" => ("rating", Byte),
        b"soaa" => ("sort_album_artist", Text),
        b"soal" => ("sort_album", Text),
        b"soar" => ("sort_artist", Text),
        b"soco" => ("sort_composer", Text),
        b"sonm" => ("sort_name", Text),
        b"sosn" => ("sort_show", Text),
        b"stik" => ("media_type", Byte),
        b"trkn" => ("track", Pair),
        b"tven" => ("episode_id", Text),
        b"tves" => ("episode_sort", Fourth),
        b"tvnn" => ("network", Text),
        b"tvsh" => ("show", Text),
        b"tvsn" => ("season_number", Fourth),
        [0xa9, rest @ ..] => (
            match rest {
                b"ART" | b"aut" => "artist",
                b"PRD" | b"prd" => "producer",
                b"alb" => "album",
                b"chp" => "chapter",
                b"cmt" | b"inf" => "comment",
                b"com" | b"wrt" => "composer",
                b"cpy" => "copyright",
                b"day" => "date",
                b"dir" => "director",
                b"dis" => "disclaimer",
                b"ed1" => "edit_date",
                b"enc" | b"swr" | b"too" => "encoder",
                b"fmt" => "original_format",
                b"gen" => "genre",
                b"grp" => "grouping",
                b"hst" => "host_computer",
                b"lyr" => "lyrics",
                b"mak" => "make",
                b"mod" => "model",
                b"nam" => "title",
                b"ope" => "original_artist",
                b"prf" => "performers",
                b"req" => "playback_requirements",
                b"src" => "original_source",
                b"st3" => "subtitle",
                b"trk" => "track",
                b"url" => "URL",
                b"wrn" => "warning",
                b"xyz" => "location",
                _ => return None,
            },
            Text,
        ),
        _ => return None,
    })
}

/// Text up to its first 0.
fn text(d: &[u8]) -> String {
    crate::tags::latin_or_utf8(d.split(|b| *b == 0).next().unwrap_or_default())
}

/// In the Macintosh's old character set.
fn mac(d: &[u8]) -> String {
    const HIGH: &str = "ÄÅÇÉÑÖÜáàâäãåçéèêëíìîïñóòôöõúùûü†°¢£§•¶ß®©™´¨≠ÆØ∞±≤≥¥µ∂∑∏π∫ªºΩæø¿¡¬√ƒ≈∆«»…\u{a0}ÀÃÕŒœ–—“”‘’÷◊ÿŸ⁄€‹›ﬁﬂ‡·‚„‰ÂÊÁËÈÍÎÏÌÓÔ\u{f8ff}ÒÚÛÙıˆ˜¯˘˙˚¸˝˛ˇ";
    let d = d.split(|b| *b == 0).next().unwrap_or_default();
    d.iter().map(|b| if *b < 0x80 { char::from(*b) } else { HIGH.chars().nth(usize::from(*b) - 0x80).unwrap_or('?') }).collect()
}

/// The three letters in fifteen bits. None for the Macintosh's old numbers, and where it isn't known.
pub fn language(code: u16) -> Option<String> {
    let letters: String = [10, 5, 0].map(|s| char::from(0x60 + (code >> s & 31) as u8)).iter().collect();
    ((0x400..0x7fff).contains(&code) && letters != "und" && letters.bytes().all(|b| b.is_ascii_lowercase())).then_some(letters)
}

impl Meta {
    /// `udta`: QuickTime's strings, and iTunes' `meta`. `track`: the tags of the track that it is in.
    pub fn udta(&mut self, r: &mut Reader, a: Atom, want: Want, mut track: Option<&mut Tags>) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            if &b.kind == b"meta" {
                self.meta(r, b, want, track.as_deref_mut())?;
            } else if let Some((key, kind)) = name(&b.kind).filter(|_| want >= Want::Tags && b.end - b.at <= LONGEST) {
                r.seek(b.at)?;
                let d = r.bytes(b.end - b.at)?;
                let (len, code) = match d[..] {
                    [a, b, c, d, ..] => (usize::from(a) << 8 | usize::from(b), u16::from(c) << 8 | u16::from(d)),
                    _ => continue,
                };
                let bare = kind == Kind::Bare || len > d.len();
                let value = if bare { &d[..] } else { d.get(4..4 + len).unwrap_or(&d[4..]) };
                let file = &mut self.tags;
                if !matches!(kind, Kind::Text | Kind::Bare) {
                    number(file, key, kind, value);
                    continue;
                }
                let old = !bare && !(0x400..0x7fff).contains(&code);
                let to = track.as_deref_mut().unwrap_or(file);
                to.set(key, if old { mac(value) } else { text(value) });
            }
        }
        Ok(())
    }

    /// `meta`, with a version and flags in front or without.
    pub fn meta(&mut self, r: &mut Reader, a: Atom, want: Want, mut track: Option<&mut Tags>) -> Result<()> {
        r.seek(a.at)?;
        let head = r.peek(64.min(a.end - a.at) as usize)?;
        let Some(first) = head.chunks_exact(4).position(|w| w == b"hdlr").and_then(|n| n.checked_sub(1)) else { return Ok(()) };
        let (mut at, mut named, mut keys) = (a.at + first as u64 * 4, false, Vec::new());
        while let Some(b) = atoms(r, &mut at, a.end)? {
            r.seek(b.at)?;
            match &b.kind {
                b"hdlr" => named = r.peek(12)?.get(8..) == Some(b"mdta"),
                b"keys" if named && want >= Want::Tags && b.end - b.at <= LONGEST => keys = self::keys(&r.bytes(b.end - b.at)?),
                b"ilst" => self.ilst(r, b, want, &keys, track.as_deref_mut())?,
                _ => {}
            }
        }
        Ok(())
    }

    fn ilst(&mut self, r: &mut Reader, a: Atom, want: Want, keys: &[Option<String>], mut track: Option<&mut Tags>) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            let key = u32::from_be_bytes(b.kind).checked_sub(1).and_then(|n| keys.get(n as usize)?.as_deref());
            if &b.kind == b"covr" || key == Some("com.apple.quicktime.artwork") {
                if want >= Want::Tags {
                    self.covr(r, b, want)?;
                }
            } else if &b.kind == b"----" {
                // iTunes' count of samples is short, and all that matters when it is only about the sound.
                if b.end - b.at <= if want >= Want::Tags { LONGEST } else { 1024 } {
                    r.seek(b.at)?;
                    let d = r.bytes(b.end - b.at)?;
                    self.own(&d);
                }
            } else if want >= Want::Tags && b.end - b.at <= LONGEST {
                let Some((key, kind)) = name(&b.kind).or(key.map(|k| (k, Kind::Text))) else { continue };
                r.seek(b.at)?;
                let d = r.bytes(b.end - b.at)?;
                let mut left = &d[..];
                while let Some((kind_of, value, rest)) = data(left) {
                    left = rest;
                    if matches!(kind, Kind::Text | Kind::Bare) {
                        let Some(value) = typed(kind_of, value) else { break };
                        track.as_deref_mut().unwrap_or(&mut self.tags).add(key, value);
                    } else {
                        number(&mut self.tags, key, kind, value);
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// A tag with a name of its own: `mean` says whose, `name` which, `data` has the value.
    fn own(&mut self, d: &[u8]) {
        let (mut mean, mut key, mut value, mut left) = (None, None, None, d);
        while let Some((len, kind)) = left.first_chunk::<8>().map(|h| (u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as usize, [h[4], h[5], h[6], h[7]])) {
            if len < 12 || len > left.len() {
                break;
            }
            let part = &left[12..len];
            let to = match &kind {
                b"mean" => &mut mean,
                b"name" => &mut key,
                b"data" if part.len() >= 4 => &mut value,
                _ => break,
            };
            // Of several values the first is the one that counts.
            if to.is_some() {
                break;
            }
            *to = Some(if &kind == b"data" { &part[4..] } else { part });
            left = &left[len..];
        }
        let (Some(mean), Some(key), Some(value)) = (mean, key, value) else { return };
        let (key, value) = (text(key), text(value));
        if key == "iTunSMPB" {
            self.smpb = smpb(&value).or(self.smpb);
        }
        if key == "DISCSUBTITLE" && mean == b"com.apple.iTunes" {
            self.tags.set("disc_subtitle", value);
        } else if key != "cdec" {
            self.tags.set(&key, value);
        }
    }

    fn covr(&mut self, r: &mut Reader, a: Atom, want: Want) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            if &b.kind != b"data" || !(9..=LARGEST).contains(&(b.end - b.at)) {
                continue;
            }
            r.seek(b.at)?;
            let kind = r.be32()?;
            r.skip(4)?;
            // What it is counts, not what the file calls it: some say nothing of a JPEG.
            let mime = match (r.peek(8)?, kind) {
                ([0xff, 0xd8, 0xff, ..], _) => "image/jpeg",
                ([0x89, b'P', b'N', b'G', ..], _) => "image/png",
                ([b'B', b'M', ..], 0 | 27) => "image/bmp",
                (_, 13) => "image/jpeg",
                (_, 14) => "image/png",
                (_, 27) => "image/bmp",
                _ => continue,
            };
            self.picture_count += 1;
            if want >= Want::Pictures {
                // The format doesn't say what they show, but the first is the cover.
                let kind = if self.pictures.is_empty() { 3 } else { 0 };
                self.pictures.push(Picture { kind, mime: mime.into(), description: String::new(), data: r.bytes(b.end - b.at - 8)? });
            }
        }
        Ok(())
    }
}

/// The names in `keys`, numbered from 1. Those of another kind than QuickTime's have none.
fn keys(d: &[u8]) -> Vec<Option<String>> {
    let (mut left, mut all) = (d.get(8..).unwrap_or_default(), Vec::new());
    while let Some(len) = left.first_chunk().map(|b| u32::from_be_bytes(*b) as usize).filter(|l| (8..=left.len()).contains(l)) {
        all.push((&left[4..8] == b"mdta").then(|| text(&left[8..len])));
        left = &left[len..];
    }
    all
}

/// A `data` atom in front: its type, its contents, and what follows.
fn data(d: &[u8]) -> Option<(u32, &[u8], &[u8])> {
    let word = |n: usize| d.get(n * 4..)?.first_chunk().map(|b| u32::from_be_bytes(*b));
    let len = word(0)? as usize;
    (d.get(4..8) == Some(b"data") && (16..=d.len()).contains(&len)).then(|| (word(2).unwrap_or(0), &d[16..len], &d[len..]))
}

/// A value as text, by its type. None for what is something else.
fn typed(kind: u32, d: &[u8]) -> Option<String> {
    let number = |signed: bool| {
        let (n, bits) = (d.iter().take(4).fold(0i64, |v, b| v << 8 | i64::from(*b)), 8 * d.len() as u32);
        match bits {
            8 | 16 | 24 | 32 if signed && n >> (bits - 1) & 1 == 1 => n - (1 << bits),
            8 | 16 | 24 | 32 => n,
            _ => 0,
        }
    };
    Some(match kind {
        // iTunes says 0 for numbers in bytes, and some programs for text.
        0 => mac(d),
        1 | 4 => text(d),
        3 => mac(d),
        21 => number(true).to_string(),
        22 => number(false).to_string(),
        23 => format!("{:.6}", f32::from_be_bytes(*d.first_chunk()?)),
        _ => return None,
    })
}

fn number(tags: &mut Tags, key: &str, kind: Kind, d: &[u8]) {
    let short = |n: usize| d.get(n * 2..)?.first_chunk().map(|b| i16::from_be_bytes(*b));
    let value = match kind {
        Kind::Pair => short(1).map(|n| match short(2) {
            Some(total) if total != 0 => format!("{n}/{total}"),
            _ => n.to_string(),
        }),
        Kind::Byte => d.first().map(u8::to_string),
        Kind::Fourth => d.get(3).map(u8::to_string),
        Kind::Genre => d.get(1).and_then(|n| names::genre(n.checked_sub(1)?)).map(str::to_string),
        Kind::Text | Kind::Bare => None,
    };
    if let Some(v) = value {
        tags.set(key, v);
    }
}

/// Hexadecimal numbers: one that says nothing, the silence in front, the one behind, the samples.
fn smpb(s: &str) -> Option<[i64; 3]> {
    let mut words = s.split_ascii_whitespace().map(|w| i64::from_str_radix(w, 16).ok().filter(|n| (0..1 << 48).contains(n) && w.len() <= 16));
    words.next()??;
    Some([words.next()??, words.next()??, words.next()??])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!((typed(21, &[0xff]), typed(21, &[1, 0]), typed(22, &[0xff, 0xff, 0xff, 0xff]), typed(21, &[0xff, 0xff, 0xfe])), (Some("-1".into()), Some("256".into()), Some("4294967295".into()), Some("-2".into())));
        assert_eq!((typed(23, &1.5f32.to_be_bytes()), typed(13, b"xx"), typed(1, "ä\0b".as_bytes())), (Some("1.500000".into()), None, Some("ä".into())));
        assert_eq!(mac(b"\x80\x8a\xca\xff\xf0x"), "Ää\u{a0}ˇ\u{f8ff}x");
        assert_eq!(smpb(" 00000000 00000840 000000FC 0000000000ACA6C4 00000000"), Some([0x840, 0xfc, 0xaca6c4]));
        assert_eq!((smpb(" 00000000 00000840 000000FC"), smpb("0 -1 2 3"), smpb("0 1 2 ffffffffffffffff")), (None, None, None));
        assert_eq!((language(0x15c7), language(0x55c4), language(0), language(0x7fff)), (Some("eng".into()), None, None, None));
    }

    #[test]
    fn made_up_numbers_of_names_end() {
        let mut t = Tags::default();
        for i in 0..1500 {
            t.add(&format!("a{i}"), "x".into());
            t.set(&format!("b{i}"), "x".into());
        }
        assert_eq!(t.0.len(), names::MOST);
        t.set("a0", "y".into());
        assert_eq!(t.0.last(), Some(&("a0".to_string(), "y".to_string())));
    }

    #[test]
    fn names_go_by_any_case() {
        let mut t = Tags::default();
        t.add("title", "a".into());
        t.add("artist", "b".into());
        t.add("date", "c".into());
        t.add("Title", "d".into());
        assert_eq!(t.0, [("date", "c"), ("artist", "b"), ("Title", "a;d")].map(|(k, v)| (k.to_string(), v.to_string())));
        t.set("ARTIST", "e".into());
        assert_eq!(t.0.last(), Some(&("ARTIST".into(), "e".into())));
    }
}
