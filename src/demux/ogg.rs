//! Ogg (RFC 3533) with Vorbis, Opus (RFC 7845), Speex and FLAC (RFC 9639, 10.1).
//!
//! A page's granule is the time at the end of the last packet that ends on it: counting back from there gives the times of the
//! page's packets. A file can hold several streams side by side, and several files one after the other (links): those go on as
//! one track where their format is the same.

use super::samples::{self, Samples};
use super::{preroll, sniff, Codec, Demux, Info, Length, Packet, Params, Picture, Reader, Stream, Want};
use crate::crc::crc32;
use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::ops::Range;

const CONTINUED: u8 = 1;
const FIRST: u8 = 2;
const LAST: u8 = 4;

#[derive(Default)]
struct Page {
    /// Where it begins, and where the next one should.
    at: u64,
    end: u64,
    flags: u8,
    /// None: no packet ends here.
    granule: Option<i64>,
    serial: u32,
    number: u32,
    lacing: Vec<u8>,
    body: Vec<u8>,
}

/// Puts a stream's packets together.
#[derive(Default)]
struct Cut {
    data: Vec<u8>,
    /// Where in `data` a packet begins that goes on over the page's end.
    from: usize,
    open: bool,
    number: Option<u32>,
    whole: VecDeque<Range<usize>>,
}

/// More than any packet has: comments with pictures are the longest.
const PACKET: usize = 128 << 20;

impl Cut {
    /// Takes in the stream's next page; the packets of the one before are gone. Is there a hole before it?
    fn add(&mut self, p: &Page) -> bool {
        self.whole.clear();
        self.data.drain(..self.from);
        self.from = 0;
        let hole = self.number.replace(p.number).is_some_and(|n| p.number != n.wrapping_add(1));
        let goes_on = p.flags & CONTINUED != 0;
        let lost = self.open && (hole || !goes_on);
        if !self.open || lost || self.data.len() > PACKET {
            self.data.clear();
            self.open = false;
        }
        // The rest of a packet whose beginning isn't there.
        let mut skip = goes_on && !self.open;
        let mut at = self.data.len();
        self.data.extend_from_slice(&p.body);
        for &n in &p.lacing {
            at += usize::from(n);
            self.open = n == 255;
            if !self.open {
                if !std::mem::take(&mut skip) && at > self.from {
                    self.whole.push_back(self.from..at);
                }
                self.from = at;
            }
        }
        if skip {
            (self.from, self.open) = (at, false);
        }
        hole || lost
    }
}

/// What a stream's header packets say.
struct Head {
    serial: u32,
    params: Params,
    packets: Vec<Vec<u8>>,
    /// All of them are there.
    done: bool,
    /// The page on which the audio begins, and how many header packets are on it, too.
    first: u64,
    skip: usize,
}

impl Head {
    /// By the stream's first packet. None: nothing barfoo plays.
    fn new(serial: u32, b: &[u8]) -> Option<Head> {
        let long = |i: usize| b.get(i..i + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let mut p = Params::default();
        if b.starts_with(b"\x01vorbis") && b.len() >= 30 {
            (p.codec, p.rate, p.channels) = (Some(Codec::Vorbis), long(12), b[11].into());
        } else if b.starts_with(b"OpusHead") && b.len() >= 19 {
            // Another major version could be anything.
            (p.codec, p.rate, p.channels) = (Some(Codec::Opus).filter(|_| b[8] & 0xf0 == 0), 48_000, b[9].into());
            p.extra = b.to_vec();
        } else if let Some(s) = samples::speex(b) {
            (p.codec, p.rate, p.channels, p.extra) = (Some(Codec::Speex), s.rate, s.channels, b[..80].to_vec());
        } else if b.starts_with(b"\x7fFLAC\x01") && b.len() >= 51 && &b[9..13] == b"fLaC" {
            (p.codec, p.extra) = (Some(Codec::Flac), b[17..51].to_vec());
            (p.rate, p.channels, p.bits) = samples::flac_info(&p.extra)?;
        }
        (p.codec.is_some() && p.rate > 0 && p.channels > 0).then(|| Head { serial, params: p, packets: vec![b.to_vec()], done: false, first: 0, skip: 0 })
    }

    /// A further packet. False: it is audio already.
    fn add(&mut self, b: &[u8]) -> bool {
        let n = self.packets.len();
        match self.params.codec {
            Some(Codec::Vorbis) => {
                if !b.starts_with(if n == 1 { b"\x03vorbis" } else { b"\x05vorbis" }) {
                    return false;
                }
                self.done = n == 2;
            }
            Some(Codec::Opus) => {
                if !b.starts_with(b"OpusTags") {
                    return false;
                }
                self.done = true;
            }
            Some(Codec::Speex) => self.done = n > samples::speex(&self.packets[0]).map_or(0, |s| s.more.min(8) as usize),
            _ => {
                if b.starts_with(&[0xff]) {
                    return false;
                }
                self.done = b[0] & 0x80 != 0;
            }
        }
        self.packets.push(b.to_vec());
        true
    }

    /// Tags and pictures.
    fn told(&self, want: Want, s: &mut Stream, pictures: &mut Vec<Picture>, count: &mut usize) {
        let mut comments = &[][..];
        for (i, b) in self.packets.iter().enumerate().skip(1) {
            match self.params.codec {
                Some(Codec::Flac) => match (b[0] & 127, b.get(4..)) {
                    (4, Some(b)) => comments = b,
                    (6, Some(b)) => {
                        *count += 1;
                        pictures.extend(picture(b).filter(|_| want == Want::Pictures));
                    }
                    _ => {}
                },
                Some(Codec::Vorbis) if i == 1 => comments = &b[7..],
                Some(Codec::Opus) if i == 1 => comments = &b[8..],
                Some(Codec::Speex) if i == 1 => comments = b,
                _ => {}
            }
        }
        let mut all = vec![];
        for f in fields_of(comments) {
            let f = crate::tags::latin_or_utf8(f);
            let Some((key, value)) = f.split_once('=') else { continue };
            let (whole, bare) = (key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE"), key.eq_ignore_ascii_case("COVERART"));
            if whole || bare {
                *count += 1;
                if want == Want::Pictures {
                    let data = data_encoding::BASE64.decode(value.trim().as_bytes()).unwrap_or_default();
                    let cover = |data: Vec<u8>| Picture { kind: 0, mime: String::new(), description: String::new(), data };
                    pictures.extend(if whole { picture(&data) } else { Some(cover(data)).filter(|p| !p.data.is_empty()) });
                }
            } else if !key.eq_ignore_ascii_case("COVERARTMIME") {
                all.push(f);
            }
        }
        // Each is compared with those before it.
        all.truncate(10 * super::names::MOST);
        s.tags = crate::flacsrc::named(&all);
    }
}

/// The comments behind the program's name, up to the first that isn't there as a whole.
fn fields_of(mut b: &[u8]) -> Vec<&[u8]> {
    fn take<'a>(b: &mut &'a [u8]) -> Option<&'a [u8]> {
        let (size, rest) = b.split_first_chunk::<4>()?;
        let (one, rest) = rest.split_at_checked(u32::from_le_bytes(*size) as usize)?;
        *b = rest;
        Some(one)
    }
    if take(&mut b).is_none() {
        return Vec::new();
    }
    let Some((count, mut rest)) = b.split_first_chunk::<4>() else { return Vec::new() };
    (0..u32::from_le_bytes(*count).min(1 << 16)).map_while(|_| take(&mut rest)).collect()
}

/// The body of FLAC's picture block (RFC 9639, 8.8).
pub(crate) fn picture(b: &[u8]) -> Option<Picture> {
    let mut at = 0usize;
    let mut take = |n: usize| {
        let part = b.get(at..at.checked_add(n)?)?;
        at += n;
        Some(part)
    };
    let mut long = |skip: usize| Some(take(skip.checked_add(4)?)?.iter().skip(skip).fold(0u32, |v, b| v << 8 | u32::from(*b)));
    let (kind, n) = (long(0)?, long(0)? as usize);
    let mime = b.get(8..8usize.checked_add(n)?)?;
    let n2 = long(n)? as usize;
    // Behind the description: width, height, depth, colours and the data's length.
    let size = long(n2.checked_add(16)?)? as usize;
    let description = &b[12 + n..12 + n + n2];
    let data = take(size)?.to_vec();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    Some(Picture { kind: kind.min(255) as u8, mime: text(mime), description: text(description), data })
}

/// A stream of one of the files that stand one after the other.
struct Link {
    serial: u32,
    /// Its first and last pages with audio, and header packets on the first.
    first: u64,
    skip: usize,
    last: u64,
    samples: Samples,
    /// What a decoder has to see where the stream isn't the file's first.
    headers: Vec<Vec<u8>>,
    /// The granule of the first sample that is heard, and where that falls in the track.
    origin: i64,
    begin: i64,
    /// Where the first packet falls, and the end.
    from: i64,
    to: i64,
    /// Its last page says that nothing after it is heard.
    ends: bool,
}

#[derive(Default)]
struct Track {
    links: Vec<Link>,
    /// Another file follows that this one can't go on with.
    broken: bool,
    /// Samples in a packet.
    frames: u32,
}

pub struct Ogg {
    r: Reader,
    info: Info,
    tracks: Vec<Track>,
    chosen: usize,
    link: usize,

    pos: u64,
    page: Page,
    cut: Cut,
    /// Header packets to give first, and header packets to leave out.
    headers: VecDeque<Vec<u8>>,
    skip: usize,
    /// The packets of `cut` that are still to come: how many samples each has.
    frames: VecDeque<u32>,
    /// Where the next packet begins, and whether that is certain.
    at: i64,
    sure: bool,
    /// Where the sound ends on this page.
    until: Option<i64>,
    done: bool,
    damage: Vec<i64>,
}

pub fn open(r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    Ok(Box::new(Ogg::open(r, want)?))
}

/// Reading pages.
impl Ogg {
    /// The next sound page from `pos` on into `page`. False: there is none.
    fn page(&mut self) -> Result<bool> {
        loop {
            self.r.seek(self.pos)?;
            let b = self.r.peek(27)?;
            if b.len() < 27 {
                return Ok(false);
            }
            if b.starts_with(b"OggS\0") {
                let n = 27 + usize::from(b[26]);
                let size = n + self.r.peek(n)?.iter().skip(27).map(|n| usize::from(*n)).sum::<usize>();
                let b = self.r.peek(size)?;
                if b.len() == size && crc32(crc32(crc32(0, &b[..22]), &[0; 4]), &b[26..]) == u32::from_le_bytes([b[22], b[23], b[24], b[25]]) {
                    let long = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
                    let granule = i64::from(long(6)) | i64::from(long(10)) << 32;
                    let p = &mut self.page;
                    (p.at, p.end, p.flags, p.serial, p.number) = (self.pos, self.pos + size as u64, b[5], long(14), long(18));
                    // Many of these can be added up.
                    p.granule = (0..1 << 52).contains(&granule).then_some(granule);
                    p.lacing.clear();
                    p.lacing.extend_from_slice(&b[27..n]);
                    p.body.clear();
                    p.body.extend_from_slice(&b[n..]);
                    self.pos = p.end;
                    return Ok(true);
                }
            }
            // On to the next that looks like one.
            self.pos += 1;
            loop {
                self.r.seek(self.pos)?;
                let b = self.r.peek(1 << 16)?;
                if let Some(i) = b.windows(4).position(|b| b == b"OggS") {
                    self.pos += i as u64;
                    break;
                }
                if b.len() < 1 << 16 {
                    self.pos = self.r.len();
                    return Ok(false);
                }
                self.pos += b.len() as u64 - 3;
            }
        }
    }

    /// The headers of the file that begins at `pos`: what can be played, and the numbers of all streams.
    fn heads(&mut self) -> Result<(Vec<Head>, Vec<u32>)> {
        let (mut heads, mut serials, mut cuts) = (Vec::<Head>::new(), vec![], Vec::<Cut>::new());
        let mut total = 0;
        while self.page()? {
            let p = &self.page;
            total += p.body.len();
            if total > PACKET {
                break;
            }
            if p.flags & FIRST != 0 && !serials.contains(&p.serial) {
                // All streams' first pages stand before any other.
                if heads.iter().any(|h| h.packets.len() > 1) || serials.len() == 100 {
                    break;
                }
                serials.push(p.serial);
                let mut cut = Cut::default();
                cut.add(p);
                if let Some(h) = cut.whole.pop_front().and_then(|r| Head::new(p.serial, &cut.data[r])) {
                    heads.push(h);
                    cuts.push(cut);
                }
                continue;
            }
            let Some(i) = heads.iter().position(|h| h.serial == p.serial && !h.done) else {
                if heads.iter().all(|h| h.done) { break }
                continue;
            };
            let (h, cut) = (&mut heads[i], &mut cuts[i]);
            // The end of a packet that began on an earlier page isn't seen by who begins with this one.
            let open = cut.open;
            let joined = !cut.add(p) && open;
            let (mut n, mut sound) = (0, true);
            for r in &cut.whole {
                sound = h.add(&cut.data[r.clone()]);
                n += 1;
                if !sound || h.done {
                    break;
                }
            }
            if !sound && h.params.codec == Some(Codec::Flac) {
                // No block was marked as the last one. The first header has all that is needed.
                (h.done, n) = (true, n - 1);
            } else if !sound {
                // Headers are missing, and with them what is needed to decode it.
                heads.remove(i);
                cuts.remove(i);
                continue;
            }
            if h.done {
                // As a rule audio begins on a page of its own.
                let more = p.lacing.iter().filter(|n| **n < 255).count() > n || cut.open;
                (h.first, h.skip) = if more { (p.at, n - usize::from(joined && n > 0)) } else { (p.end, 0) };
            }
            if heads.iter().all(|h| h.done) {
                break;
            }
        }
        heads.retain(|h| h.done);
        for h in heads.iter_mut().filter(|h| h.params.codec == Some(Codec::Vorbis)) {
            h.params.extra = samples::laced([&h.packets[0], &h.packets[1], &h.packets[2]]);
        }
        for h in heads.iter_mut().filter(|h| h.params.codec == Some(Codec::Flac)) {
            h.params.mask = samples::flac_mask(&[&h.packets[0][9..], &h.packets[1..].concat()].concat());
        }
        Ok((heads, serials))
    }

    /// Between `from` and `to`, where another file begins that has none of these streams. Its first page is somewhere there.
    fn border(&mut self, serials: &[u32], mut from: u64, mut to: u64) -> Result<Option<u64>> {
        while to.saturating_sub(from) > 1 << 16 {
            self.pos = from + (to - from) / 2;
            let half = self.pos;
            if self.page()? && self.page.at < to && serials.contains(&self.page.serial) {
                from = self.page.end;
            } else {
                to = half;
            }
        }
        self.pos = from;
        while self.page()? {
            if !serials.contains(&self.page.serial) {
                return Ok(Some(self.page.at));
            }
        }
        Ok(None)
    }

    /// The last page of each of these streams before `to` that has a time, and whether one says that the stream ends.
    fn lasts(&mut self, heads: &[Head], from: u64, to: u64) -> Result<Vec<Option<(u64, i64, bool)>>> {
        let mut back = 1 << 16;
        loop {
            let start = to.saturating_sub(back).max(from);
            let mut found = vec![None; heads.len()];
            self.pos = start;
            while self.page()? && self.page.at < to {
                let p = &self.page;
                if let Some(i) = heads.iter().position(|h| h.serial == p.serial) {
                    if let Some(g) = p.granule.filter(|_| p.at >= heads[i].first) {
                        // Some files have 0 on pages with sound: then the end is somewhere after the time before.
                        let before = found[i].map_or(0, |f: (u64, i64, bool)| f.1);
                        found[i] = Some((p.at, g.max(before), p.flags & LAST != 0 && g > 0));
                    }
                }
            }
            if start == from || found.iter().all(|f| f.is_some()) {
                return Ok(found);
            }
            back *= 4;
        }
    }

    /// Where a stream's count begins, by its first pages: the time of its first packet, and what of it is heard.
    fn link(&mut self, h: &mut Head, (last, end, ends): (u64, i64, bool), begin: Option<i64>) -> Result<Link> {
        let mut samples = Samples::new(&h.params);
        let (mut cut, mut skip, mut count, mut start) = (Cut::default(), h.skip, 0i64, 0);
        self.pos = h.first;
        while samples.known() && self.page()? && self.page.at <= last {
            let p = &self.page;
            if p.serial != h.serial {
                continue;
            }
            cut.add(p);
            for r in cut.whole.drain(..) {
                if skip > 0 {
                    skip -= 1;
                } else {
                    count += i64::from(samples.of(&cut.data[r]));
                }
            }
            // On the only page the end is cut, not the beginning.
            if let Some(g) = p.granule.filter(|g| count > 0 && *g > 0) {
                start = if p.at == last || p.flags & LAST != 0 { 0 } else { g - count };
                break;
            }
        }
        samples.reset();
        // Less than nothing before the first page's end: so much isn't heard. FLAC and Opus don't know that.
        let lead = match h.params.codec {
            Some(Codec::Opus) => i64::from(u16::from_le_bytes([h.params.extra[10], h.params.extra[11]])),
            Some(Codec::Flac) => 0,
            _ => (-start).max(0),
        };
        start = if start > 0 { start } else { 0 };
        let origin = match h.params.codec { Some(Codec::Opus) => start + lead, _ => start };
        // Where a file goes on from another, what the decoder makes at first is heard: it follows without a gap. Not so with
        // Opus, whose packets then begin before the other's end.
        let (origin, from) = if begin.is_some() && h.params.codec != Some(Codec::Opus) { (origin - lead, 0) } else { (origin, -lead) };
        let headers = if h.params.codec == Some(Codec::Vorbis) { std::mem::take(&mut h.packets) } else { vec![] };
        let begin = begin.unwrap_or(0);
        Ok(Link { serial: h.serial, first: h.first, skip: h.skip, last, samples, headers, origin, begin, from: begin + from, to: begin + (end - origin).max(0), ends })
    }

    fn open(r: Reader, want: Want) -> Result<Self> {
        let mut o = Ogg {
            r, info: Info::default(), tracks: vec![], chosen: 0, link: 0, pos: 0, page: Page::default(), cut: Cut::default(), headers: VecDeque::new(), skip: 0,
            frames: VecDeque::new(), at: 0, sure: false, until: None, done: false, damage: vec![],
        };
        while let Some(n) = sniff::tag(o.r.peek(10)?) {
            o.r.skip(n)?;
        }
        o.pos = o.r.at();
        let len = o.r.len();
        // Which other streams there are is all the same.
        let mut end = len;
        for n in 0..256 {
            let at = o.pos;
            let (mut heads, serials) = o.heads()?;
            if n == 0 && heads.is_empty() {
                bail!("Ogg without Vorbis, Opus, Speex or FLAC");
            }
            let from = heads.iter().map(|h| h.first).min().unwrap_or(o.pos);
            // The last page of all says whether another file follows.
            let mut follows = None;
            if serials.is_empty() || !o.ends_with(&serials, from, len)? {
                follows = o.border(&serials, from, len)?.filter(|f| *f > at);
            }
            end = follows.unwrap_or(end);
            let lasts = o.lasts(&heads, from, end)?;
            if n == 0 {
                for h in &heads {
                    let mut s = Stream { clock: h.params.rate, params: h.params.clone(), default: true, ..Default::default() };
                    if want > Want::Audio {
                        h.told(want, &mut s, &mut o.info.pictures, &mut o.info.picture_count);
                    }
                    o.info.streams.push(s);
                    o.tracks.push(Track::default());
                }
            }
            for i in 0..o.tracks.len() {
                let p = &o.info.streams[i].params;
                let same = |h: &Head| (h.params.codec, h.params.rate, h.params.channels) == (p.codec, p.rate, p.channels);
                // FLAC's frames have numbers, which begin anew.
                let j = if n == 0 || heads.get(i).is_some_and(same) { Some(i) } else { heads.iter().position(same) }.filter(|_| n == 0 || p.codec != Some(Codec::Flac));
                if o.tracks[i].broken {
                    continue;
                }
                match j.and_then(|j| Some((j, lasts[j]?))) {
                    Some((j, last)) => {
                        let begin = o.tracks[i].links.last().map(|l| l.to);
                        let l = o.link(&mut heads[j], last, begin)?;
                        o.tracks[i].links.push(l);
                    }
                    None => o.tracks[i].broken = n > 0,
                }
            }
            match follows {
                Some(f) => (o.pos, end) = (f, len),
                None => break,
            }
        }
        // Streams without any sound.
        let kept: Vec<bool> = o.tracks.iter().map(|t| !t.links.is_empty()).collect();
        let (mut a, mut b) = (kept.iter(), kept.iter());
        o.tracks.retain(|_| *a.next().unwrap());
        o.info.streams.retain(|_| *b.next().unwrap());
        for (t, s) in o.tracks.iter_mut().zip(&mut o.info.streams) {
            let l = t.links.last().unwrap();
            s.length = if l.to <= 0 { Length::Unknown } else if l.ends { Length::Exact(l.to) } else { Length::Given(l.to) };
            t.frames = t.links[0].samples.longest(samples::usual(&s.params));
            // Only a decoder that gets another file's packets has to see the headers again.
            if t.links.len() == 1 {
                t.links[0].headers.clear();
            }
        }
        if o.tracks.is_empty() {
            bail!("Ogg without any sound");
        }
        o.select(0);
        Ok(o)
    }

    fn ends_with(&mut self, serials: &[u32], from: u64, len: u64) -> Result<bool> {
        let mut back = 1 << 16;
        loop {
            self.pos = len.saturating_sub(back).max(from);
            let start = self.pos;
            let mut last = None;
            while self.page()? {
                last = Some(self.page.serial);
            }
            if last.is_some() || start == from {
                return Ok(last.is_none_or(|l| serials.contains(&l)));
            }
            back *= 4;
        }
    }
}

/// Reading packets.
impl Ogg {
    fn note(&mut self) {
        self.damage.push(self.at.max(0));
    }

    /// To the page at `pos` in this link.
    fn go(&mut self, link: usize, pos: u64) {
        let l = &mut self.tracks[self.chosen].links[link];
        l.samples.reset();
        self.headers = l.headers.iter().cloned().collect();
        (self.link, self.pos, self.skip, self.cut) = (link, pos, 0, Cut::default());
        (self.sure, self.until, self.done) = (false, None, false);
        self.frames.clear();
    }

    fn enter(&mut self, link: usize) {
        let l = &self.tracks[self.chosen].links[link];
        let (first, skip, from) = (l.first, l.skip, l.from);
        self.go(link, first);
        (self.skip, self.at, self.sure) = (skip, from, true);
    }

    /// The packets that end on the next page. False: there are no more.
    fn more(&mut self) -> Result<bool> {
        while !self.done {
            let got = self.page()?;
            let t = &mut self.tracks[self.chosen];
            let links = t.links.len();
            let l = &mut t.links[self.link];
            if !got || self.page.at > l.last {
                if self.link + 1 < links {
                    self.enter(self.link + 1);
                    return Ok(true);
                }
                self.done = true;
                if t.broken {
                    self.note();
                }
                break;
            }
            let p = &self.page;
            if p.serial != l.serial {
                continue;
            }
            let hole = self.cut.add(p);
            while self.skip > 0 && self.cut.whole.pop_front().is_some() {
                self.skip -= 1;
            }
            let mut sum = 0;
            for r in &self.cut.whole {
                let n = l.samples.of(&self.cut.data[r.clone()]);
                self.frames.push_back(n);
                sum += i64::from(n);
            }
            let ends = p.at == l.last || p.flags & LAST != 0;
            if let Some(end) = p.granule.filter(|g| !self.frames.is_empty() && (*g > 0 || sum == 0)).map(|g| l.begin + g - l.origin) {
                // Two packets' length may be a mistake of the encoder's.
                let off = end - (self.at + sum);
                if hole || !self.sure || !ends && off.abs() > 2 * i64::from(t.frames) {
                    // A last page's time is less than its packets' where the end is cut.
                    self.at = if ends { (end - sum).max(self.at) } else { end - sum };
                    self.sure = true;
                }
                self.until = Some(end).filter(|_| ends && l.ends);
            }
            if hole {
                self.note();
            }
            if !self.frames.is_empty() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The last page of this link that ends at or before a granule.
    fn find(&mut self, link: usize, granule: i64) -> Result<Option<u64>> {
        let l = &self.tracks[self.chosen].links[link];
        let (serial, first, mut to) = (l.serial, l.first, l.last);
        let (mut from, mut best) = (first, None);
        loop {
            // Close enough, page by page.
            let near = to.saturating_sub(from) <= 1 << 16;
            self.pos = if near { from } else { from + (to - from) / 2 };
            let half = self.pos;
            let mut found = false;
            while self.page()? && self.page.at < to {
                let p = &self.page;
                let Some(g) = p.granule.filter(|g| p.serial == serial && *g > 0) else { continue };
                if g > granule {
                    break;
                }
                (best, from, found) = (Some(p.at), p.end, true);
                if !near {
                    break;
                }
            }
            if near {
                return Ok(best.filter(|at| *at > first));
            }
            if !found {
                to = half;
            }
        }
    }
}

impl Demux for Ogg {
    fn info(&self) -> &Info {
        &self.info
    }

    fn select(&mut self, stream: usize) {
        self.chosen = stream.min(self.tracks.len() - 1);
        self.enter(0);
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        // The headers need a time, too, which may only come with the packets.
        while self.frames.is_empty() && (self.headers.is_empty() || !self.sure) {
            if !self.more()? {
                return Ok(false);
            }
        }
        to.data.clear();
        (to.time, to.end, to.frames) = (Some(self.at), None, 0);
        if let Some(h) = self.headers.pop_front() {
            to.data = h;
            return Ok(true);
        }
        let (Some(n), Some(r)) = (self.frames.pop_front(), self.cut.whole.pop_front()) else { return Ok(false) };
        to.data.extend_from_slice(&self.cut.data[r]);
        to.frames = n;
        self.at += i64::from(n);
        // After headers in the middle libavcodec makes something of a first packet, which is only half of what it should be.
        let nothing = n == 0 && self.tracks[self.chosen].links[self.link].samples.known();
        to.end = if nothing { to.time } else { self.until.filter(|u| *u < self.at) };
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let t = &self.tracks[self.chosen];
        let want = to.saturating_sub(preroll(&self.info.streams[self.chosen].params, t.frames));
        let link = t.links.iter().rposition(|l| l.begin <= want).unwrap_or(0);
        let l = &t.links[link];
        // The last page's packets may be cut at the end, which only counting from the page before tells.
        let found = if want > l.from { self.find(link, (want - l.begin + l.origin).min(l.to - l.begin + l.origin - 1))? } else { None };
        match found {
            Some(pos) => {
                self.go(link, pos);
                self.at = want;
            }
            None => self.enter(link),
        }
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

#[cfg(test)]
pub mod tests;
