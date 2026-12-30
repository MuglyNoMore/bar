//! MP4 and QuickTime (ISO 14496-12 and 14496-14, Apple's QuickTime File Format). A file is a tree of atoms: `moov` describes the
//! tracks and says where in the file each of their samples is, which for most codecs is a packet.
//!
//! What isn't heard at the start and the end comes from the edit list, else from iTunes' tag. Several edits are played
//! one after the other, in fragmented files only the first with sound. Not read: encrypted sound, sound in other files, sound in `mdat` with no `moov` for it.

mod entry;
mod first;
mod fragment;
mod meta;
mod table;

use super::frames::{ac3, framer, mpeg, Framer};
use super::{preroll, Codec, Demux, Info, Length, Packet, Reader, Stream, Want};
use anyhow::{bail, Result};
pub(crate) use entry::{chan, set};
use entry::Entry;
use fragment::Common;
use meta::{Meta, Tags};
use table::{Piece, Table};

/// No table needs more, and no packet.
const LONGEST: u64 = 256 << 20;
const PACKET: u32 = 16 << 20;
/// Atoms within atoms.
const DEEPEST: u32 = 16;
/// Descriptions of a track's sound that are looked at.
const ENTRIES: usize = 256;
/// Access units of TrueHD between two that a decoder can begin with, at most.
const UNITS: u32 = 128;

/// An atom: it begins at `start`, and its contents go from `at` to `end`.
#[derive(Clone, Copy, Debug)]
struct Atom {
    kind: [u8; 4],
    start: u64,
    at: u64,
    end: u64,
}

/// The atom at `at`, which is behind it afterwards. None at the end, and where there is no sense in what comes.
fn atoms(r: &mut Reader, at: &mut u64, end: u64) -> Result<Option<Atom>> {
    let (start, end) = (*at, end.min(r.len()));
    if end.saturating_sub(start) < 8 {
        return Ok(None);
    }
    r.seek(start)?;
    let (size, kind) = (r.be32()?, r.array()?);
    let (head, size) = match size {
        0 => (8, end - start),
        1 if end - start >= 16 => (16, r.be64()?),
        n => (8, n.into()),
    };
    if size < head {
        return Ok(None);
    }
    *at = start.saturating_add(size).min(end);
    Ok(Some(Atom { kind, start, at: start + head, end: *at }))
}

/// A part of the media that is played: its length in the movie's time, and where it begins in the track's. Below 0: silence.
#[derive(Clone, Copy, Debug)]
struct Edit {
    length: u64,
    media: i64,
}

#[derive(Default)]
struct Track {
    id: u32,
    enabled: bool,
    clock: u32,
    length: u64,
    language: u16,
    /// Of the handler, if one was seen.
    sound: Option<bool>,
    stsd: Vec<u8>,
    table: Table,
    edits: Vec<Edit>,
    tags: Tags,
    /// Where time 0 is in the track's, and where the sound ends, from there.
    from: i64,
    end: Option<i64>,
    /// Where more than one part is played: where each begins in the track's time, and ends in what is heard. And the one that is on.
    parts: Vec<(i64, i64)>,
    part: usize,
    /// After a part's end: what comes before this belongs to neither.
    begin: Option<i64>,
    codec: Option<Codec>,
    rate: u32,
}

/// So many tracks that may have sound are looked at. A made-up index may name millions.
const MOST_TRACKS: usize = 1000;
/// What a compressed index may unpack to.
const UNPACKED: usize = 64 << 20;

#[derive(Default)]
struct Movie {
    clock: u32,
    tracks: Vec<Track>,
    common: Vec<Common>,
    meta: Meta,
    /// `cmov` was seen.
    packed: bool,
}

fn contents(r: &mut Reader, a: Atom) -> Result<Vec<u8>> {
    if a.end - a.at > LONGEST {
        bail!("damaged: an index of {} bytes", a.end - a.at);
    }
    r.seek(a.at)?;
    r.bytes(a.end - a.at)
}

/// Numbers of a table atom whose version decides whether times have 32 bits or 64.
struct Fields<'a>(&'a [u8], bool);

impl Fields<'_> {
    fn new(d: &[u8]) -> Fields<'_> {
        Fields(d.get(4..).unwrap_or_default(), d.first() == Some(&1))
    }

    fn word(&mut self) -> u32 {
        let Some((w, rest)) = self.0.split_first_chunk() else {
            self.0 = &[];
            return 0;
        };
        self.0 = rest;
        u32::from_be_bytes(*w)
    }

    fn long(&mut self) -> u64 {
        let high = if self.1 { u64::from(self.word()) << 32 } else { 0 };
        high | u64::from(self.word())
    }
}

impl Movie {
    fn read(&mut self, r: &mut Reader, a: Atom, want: Want) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            match &b.kind {
                b"mvhd" => {
                    let d = contents(r, b)?;
                    let mut f = Fields::new(&d);
                    (f.long(), f.long());
                    self.clock = f.word();
                }
                b"trak" => {
                    let mut t = Track::default();
                    self.track(r, b, want, &mut t, 0)?;
                    if t.sound != Some(false) && !t.stsd.is_empty() && self.tracks.len() < MOST_TRACKS {
                        self.tracks.push(t);
                    }
                }
                b"mvex" => {
                    let mut at = b.at;
                    while let Some(c) = atoms(r, &mut at, b.end)? {
                        if &c.kind == b"trex" && self.common.len() < MOST_TRACKS {
                            self.common.extend(Common::parse(&contents(r, c)?));
                        }
                    }
                }
                b"udta" => self.meta.udta(r, b, want, None)?,
                b"meta" => self.meta.meta(r, b, want, None)?,
                b"cmov" if !std::mem::replace(&mut self.packed, true) => self.unpacked(r, b, want)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn track(&mut self, r: &mut Reader, a: Atom, want: Want, t: &mut Track, deep: u32) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            match &b.kind {
                b"edts" | b"mdia" | b"minf" | b"stbl" if deep < DEEPEST => {
                    // The tables of a film's picture can be long.
                    if t.sound != Some(false) {
                        self.track(r, b, want, t, deep + 1)?;
                    }
                }
                b"tkhd" => {
                    let d = contents(r, b)?;
                    let mut f = Fields::new(&d);
                    (f.long(), f.long());
                    (t.id, t.enabled) = (f.word(), d.get(3).is_some_and(|b| b & 1 == 1));
                }
                b"mdhd" => {
                    let d = contents(r, b)?;
                    let mut f = Fields::new(&d);
                    (f.long(), f.long());
                    t.clock = f.word();
                    t.length = f.long();
                    if t.length == if f.1 { u64::MAX } else { u32::MAX.into() } {
                        t.length = 0;
                    }
                    t.language = (f.word() >> 16) as u16;
                }
                // `minf` has one of its own in QuickTime.
                b"hdlr" if &a.kind == b"mdia" => {
                    r.seek(b.at)?;
                    t.sound = r.peek(12)?.get(8..).map(|k| k == b"soun");
                }
                b"elst" => {
                    let d = contents(r, b)?;
                    let mut f = Fields::new(&d);
                    for _ in 0..f.word() {
                        if f.0.is_empty() {
                            break;
                        }
                        let length = f.long();
                        let media = if f.1 { f.long() as i64 } else { i64::from(f.long() as i32) };
                        f.word();
                        t.edits.push(Edit { length, media });
                    }
                }
                b"stsd" => t.stsd = contents(r, b)?,
                b"udta" => self.meta.udta(r, b, want, Some(&mut t.tags))?,
                b"meta" => self.meta.meta(r, b, want, Some(&mut t.tags))?,
                kind @ (b"stts" | b"stsc" | b"stsz" | b"stz2" | b"stco" | b"co64" | b"stss") => {
                    let d = contents(r, b)?;
                    t.table.atom(kind, &d);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// `cmov`: another `moov` compressed as a whole, as old QuickTime files have it.
    fn unpacked(&mut self, r: &mut Reader, a: Atom, want: Want) -> Result<()> {
        let mut at = a.at;
        while let Some(b) = atoms(r, &mut at, a.end)? {
            if &b.kind == b"cmvd" {
                let d = contents(r, b)?;
                let d = super::inflate::inflate(d.get(4..).unwrap_or_default(), UNPACKED)?;
                let mut r = Reader::new(std::io::Cursor::new(d))?;
                if let Some(a) = atoms(&mut r, &mut 0, u64::MAX)?.filter(|a| &a.kind == b"moov") {
                    return self.read(&mut r, a, want);
                }
            }
        }
        Ok(())
    }
}

impl Track {
    /// Which sound it is, and how much of it is heard.
    fn stream(&mut self, r: &mut Reader, movie: u32, smpb: Option<[i64; 3]>) -> Result<Stream> {
        if !(1..1 << 31).contains(&self.clock) {
            self.clock = 1;
        }
        let fragments = !self.table.runs.is_empty();
        if self.table.is_empty() {
            bail!("a sound track without any sound");
        }
        let mut entries = Vec::new();
        let mut d = self.stsd.get(8..).unwrap_or_default();
        while let Some((len, kind)) = d.first_chunk::<8>().map(|h| (u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as usize, [h[4], h[5], h[6], h[7]])) {
            if len < 8 || entries.len() == ENTRIES {
                break;
            }
            let (one, rest) = d.split_at(len.min(d.len()));
            entries.push((kind, &one[8..]));
            d = rest;
        }
        // The one that the first chunk has counts, with those that say the same. What has another codec is left out.
        let read = |(kind, body): (_, _)| entry::entry(kind, body, self.stsd[0] == 1, self.clock);
        let id = self.table.begin().max(1) as usize - 1;
        let Some(first) = entries.get(id).or(entries.first()) else { bail!("a sound track that isn't described") };
        let first = read(*first)?;
        if entries.len() > 1 {
            let like: Vec<_> = entries.iter().map(|e| read(*e).is_ok_and(|e| e.like(&first))).collect();
            self.table.join(|id| like.get((id as usize).wrapping_sub(1)) == Some(&true));
        }
        let Entry { mut params, unit, skip, hides } = first;
        // Tables that count single samples say how long these are, not packets. Where they name the size of each, it is 1 or
        // that of one channel.
        if let Some(u) = unit {
            if self.table.counts_samples() || fragments && matches!(params.codec, Some(Codec::Pcm(_))) {
                self.table.unit = Some(u);
            } else if u.samples == 1 && (1..u.bytes).contains(&self.table.same_size()) {
                self.table.set_same_size(u.bytes);
            }
        }
        self.table.begin();
        first::learn(&mut params, self.clock, hides, |to| {
            loop {
                match self.table.next() {
                    None => return Ok(false),
                    Some(p) if fetch(r, p, to)? => return Ok(true),
                    _ => self.table.next_chunk(),
                }
            }
        })?;
        if params.rate == 0 {
            params.rate = self.clock;
        }
        let total = self.table.total();
        let all = match self.length {
            // Fragments aren't in the header's count.
            0 => total,
            l if !fragments => total.min(l.min(i64::MAX as u64) as i64),
            _ => total,
        };
        params.bit_rate = (self.table.bytes() as f64 * 8.0 * f64::from(self.clock) / total.max(1) as f64).min(u32::MAX.into()) as u32;
        let lossless = matches!(params.codec, Some(Codec::Pcm(_) | Codec::Alac | Codec::Flac | Codec::TrueHd | Codec::Mlp));
        // Only there does it count: in a lossless file it is a leftover of the one that it was made from.
        let smpb = smpb.filter(|_| params.codec == Some(Codec::Aac));
        let length = self.trim(movie.max(1), all, lossless, smpb, i64::from(skip) * i64::from(self.clock) / 48_000);
        (self.codec, self.rate) = (params.codec, params.rate);
        let mut tags = std::mem::take(&mut self.tags).0;
        if let Some(l) = meta::language(self.language) {
            tags.push(("language".into(), l));
        }
        Ok(Stream { params, clock: self.clock, length, default: self.enabled, tags })
    }

    /// Finds where the sound begins and ends within `all` ticks of it.
    fn trim(&mut self, movie: u32, all: i64, lossless: bool, smpb: Option<[i64; 3]>, skip: i64) -> Length {
        let clock = self.clock;
        let ticks = |n: u64| (u128::from(n) * u128::from(clock) * 2 / u128::from(movie)).min(i64::MAX as u128 / 2) as i64;
        if self.table.runs.is_empty() {
            let (mut parts, mut heard) = (Vec::new(), 0i64);
            for e in self.edits.iter().filter(|e| (0..all).contains(&e.media)) {
                let length = ((ticks(e.length) + 1) / 2).min(all - e.media);
                if length > 0 {
                    heard = heard.saturating_add(length);
                    parts.push((e.media, heard));
                }
            }
            if parts.len() > 1 {
                (self.from, self.end) = (parts[0].0, Some(parts[0].1));
                self.parts = parts;
                return Length::Exact(heard);
            }
        }
        // Silence in front was never played.
        let smpb = smpb.filter(|s| (1..16_384).contains(&s[0]) && s[0].saturating_add(s[1]) < all);
        let edit = self.edits.iter().find(|e| e.media >= 0).filter(|e| e.media < all);
        if let Some(e) = edit.filter(|e| e.media > 0 || smpb.is_none()) {
            self.from = e.media;
            let rest = all - e.media;
            // No length: to the end, which fragments don't know yet.
            if e.length == 0 {
                return Length::Given(rest);
            }
            let length = (ticks(e.length) + 1) / 2;
            // The movie's clock is often too coarse to name the end.
            if length >= rest || lossless && ticks(e.length.saturating_add(1)) / 2 >= rest {
                return self.exact(rest);
            }
            return if length > 0 { self.exact(length) } else { Length::Given(rest) };
        }
        if let Some([lead, padding, _]) = smpb {
            self.from = lead;
            return self.exact(all - lead - padding);
        }
        if skip > 0 && skip < all {
            self.from = skip;
            return Length::Given(all - skip);
        }
        Length::Given(all)
    }

    /// To part `n`, if there is one.
    fn to_part(&mut self, n: usize) -> bool {
        let Some(&(media, end)) = self.parts.get(n) else { return false };
        let before = n.checked_sub(1).map_or(0, |n| self.parts[n].1);
        (self.part, self.from, self.end, self.begin) = (n, media - before, Some(end), None);
        true
    }

    /// At a part's end: on with the next one.
    fn next_part(&mut self) -> bool {
        let before = self.end;
        if !self.to_part(self.part + 1) {
            return false;
        }
        self.begin = before;
        self.table.seek(self.parts[self.part].0);
        true
    }

    fn exact(&mut self, end: i64) -> Length {
        self.end = Some(end);
        Length::Exact(end)
    }

    /// To where a decoder begins for what is heard from `to` on.
    fn seek(&mut self, to: i64) {
        self.table.seek(to);
        if !self.table.to_sync() && matches!(self.codec, Some(Codec::TrueHd | Codec::Mlp)) {
            self.table.back(UNITS);
        }
    }
}

/// A sample's bytes. False: they aren't in the file.
fn fetch(r: &mut Reader, p: Piece, to: &mut Vec<u8>) -> Result<bool> {
    to.clear();
    if p.size > PACKET || p.at.checked_add(p.size.into()).is_none_or(|end| end > r.len()) {
        return Ok(false);
    }
    r.seek(p.at)?;
    let n = p.size as usize;
    Ok(r.append(to, n)? == n)
}

struct Mp4 {
    r: Reader,
    info: Info,
    tracks: Vec<Track>,
    now: usize,
    /// A sample with several frames, what of it is over, and when that began.
    sample: Vec<u8>,
    over: usize,
    time: i64,
    /// For samples that frames don't keep to.
    framer: Option<Box<dyn Framer>>,
    damage: Vec<i64>,
    /// The place before was damaged, too.
    bad: bool,
}

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let mut movie = Movie::default();
    let (mut at, mut found, mut fragments) = (0, false, Vec::new());
    while let Some(a) = atoms(&mut r, &mut at, u64::MAX)? {
        match &a.kind {
            b"moov" if !found => {
                found = true;
                movie.read(&mut r, a, want)?;
                if movie.common.is_empty() {
                    break;
                }
            }
            b"moof" => fragments.push(a),
            _ => {}
        }
        if !found {
            continue;
        }
        // Right away, while it is still in the reader's buffer.
        let Movie { tracks, common, .. } = &mut movie;
        for a in fragments.drain(..) {
            fragment::moof(&mut r, a, common, |id, time, mut run| {
                if let Some(t) = tracks.iter_mut().find(|t| t.id == id) {
                    run.time = time.unwrap_or_else(|| t.table.total());
                    t.table.runs.push(run);
                }
            })?;
        }
    }
    if !found {
        bail!("the file has no index (moov): it is incomplete");
    }
    let Movie { clock, tracks, meta, .. } = movie;
    let mut info = Info { tags: meta.tags.0, pictures: meta.pictures, picture_count: meta.picture_count, ..Default::default() };
    let (mut sound, mut trouble) = (Vec::new(), None);
    for mut t in tracks {
        match t.stream(&mut r, clock, meta.smpb) {
            Ok(s) => {
                info.streams.push(s);
                sound.push(t);
            }
            // The disk's or the server's trouble, not the file's.
            Err(e) if e.chain().any(|c| c.is::<std::io::Error>()) && !super::io::cut_off(&e) => return Err(e),
            Err(e) => trouble = trouble.or(Some(e)),
        }
    }
    if sound.is_empty() {
        return Err(trouble.unwrap_or_else(|| anyhow::anyhow!("no sound in the file")));
    }
    let mut d = Mp4 { r, info, tracks: sound, now: 0, sample: Vec::new(), over: 0, time: 0, framer: None, damage: Vec::new(), bad: false };
    d.select(0);
    Ok(Box::new(d))
}

impl Mp4 {
    fn go(&mut self, to: i64) {
        (self.over, self.bad) = (0, false);
        self.sample.clear();
        if let Some(f) = &mut self.framer {
            f.reset();
        }
        let t = &mut self.tracks[self.now];
        t.to_part(t.parts.partition_point(|p| p.1 <= to).min(t.parts.len().saturating_sub(1)));
        t.seek(to.saturating_add(t.from));
        t.table.passed = None;
    }

    /// The next sample that can be read, in `to`. Damage in between is noted.
    fn sample(&mut self, to: &mut Vec<u8>) -> Result<Option<Piece>> {
        let t = &mut self.tracks[self.now];
        loop {
            let next = t.table.next();
            if let Some(at) = t.table.passed.take() {
                self.damage.push((at - t.from).max(0));
            }
            let next = next.map(|p| Piece { time: p.time - t.from, ..p }).filter(|p| t.end.is_none_or(|end| p.time < end));
            let Some(p) = next else {
                if t.next_part() {
                    continue;
                }
                return Ok(None);
            };
            if t.begin.is_some_and(|b| p.time < b) {
                continue;
            }
            if fetch(&mut self.r, p, to)? {
                self.bad = false;
                return Ok(Some(p));
            }
            if !std::mem::replace(&mut self.bad, true) {
                self.damage.push(p.time.max(0));
            }
            // What is too large may be the only wrong size; what isn't there ends the chunk.
            if p.at.saturating_add(p.size.into()) > self.r.len() {
                t.table.next_chunk();
            }
        }
    }

    /// The first frame in `d` with what belongs to it, for codecs that may have several in a sample: its length and samples.
    fn frame(&self, d: &[u8]) -> Option<(usize, u32)> {
        match self.tracks[self.now].codec {
            Some(Codec::Mp2 | Codec::Mp3) => mpeg::Header::parse(d).map(|h| (h.len, h.samples)),
            Some(Codec::Ac3 | Codec::Eac3) => {
                let first = ac3::Header::parse(d)?;
                let mut len = first.len;
                while let Some(h) = d.get(len..).and_then(ac3::Header::parse).filter(|h| h.dependent) {
                    len += h.len;
                }
                Some((len, first.samples))
            }
            _ => None,
        }
    }

    /// Samples of the rate in so many ticks, and the other way round.
    fn frames(&self, ticks: u32) -> u32 {
        let t = &self.tracks[self.now];
        (u64::from(ticks) * u64::from(t.rate) / u64::from(t.clock)).min(u32::MAX.into()) as u32
    }

    fn ticks(&self, frames: i64) -> i64 {
        let t = &self.tracks[self.now];
        (i128::from(frames) * i128::from(t.clock) / i128::from(t.rate.max(1))) as i64
    }
}

impl Demux for Mp4 {
    fn info(&self) -> &Info {
        &self.info
    }

    fn select(&mut self, stream: usize) {
        self.now = stream.min(self.tracks.len() - 1);
        self.framer = None;
        // Samples are taken apart into frames only if they begin with one.
        let t = &mut self.tracks[self.now];
        if let Some(codec) = t.codec.filter(|c| matches!(c, Codec::Mp2 | Codec::Mp3 | Codec::Ac3 | Codec::Eac3)) {
            t.table.begin();
            let mut d = Vec::new();
            let whole = t.table.unit.is_none() && t.table.next().is_some_and(|p| fetch(&mut self.r, p, &mut d).unwrap_or(false)) && {
                let mut left = &d[..];
                while let Some((len, _)) = self.frame(left).filter(|f| f.0 <= left.len()) {
                    left = &left[len..];
                }
                left.len() < d.len() && left.len() < 8
            };
            if !whole {
                self.framer = framer(codec);
            }
        }
        // As far ahead of the first sound as any codec needs.
        self.go(-i64::from(self.tracks[self.now].clock));
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if let Some(mut f) = self.framer.take() {
            let mut data = std::mem::take(&mut self.sample);
            let got = loop {
                if f.pop(to) {
                    break Ok(true);
                }
                match self.sample(&mut data) {
                    Ok(Some(p)) => f.push(&data, Some(p.time)),
                    Ok(None) => {
                        f.end();
                        break Ok(f.pop(to));
                    }
                    Err(e) => break Err(e),
                }
            };
            (self.framer, self.sample) = (Some(f), data);
            return got;
        }
        if self.over >= self.sample.len() {
            let Some(p) = self.sample(&mut to.data)? else { return Ok(false) };
            to.time = Some(p.time);
            to.frames = self.frames(p.ticks);
            // The last part's end is the track's.
            let t = &self.tracks[self.now];
            to.end = t.end.filter(|e| t.part + 1 < t.parts.len() && p.time.saturating_add(p.ticks.into()) > *e);
            if let Some((len, samples)) = self.frame(&to.data) {
                to.frames = samples;
                if to.data.len() > len && self.frame(&to.data[len..]).is_some() {
                    // More frames: these come from here from now on.
                    self.sample.clear();
                    self.sample.extend_from_slice(&to.data);
                    (self.over, self.time) = (len, p.time.saturating_add(self.ticks(samples.into())));
                    to.data.truncate(len);
                }
            }
            return Ok(true);
        }
        let left = &self.sample[self.over..];
        // Nothing that is a frame: the rest goes to the decoder as it is.
        let (len, samples) = self.frame(left).filter(|f| f.0 <= left.len()).unwrap_or((left.len(), 0));
        to.data.extend_from_slice(&left[..len]);
        (to.time, to.frames) = (Some(self.time), samples);
        self.over += len;
        self.time = self.time.saturating_add(self.ticks(samples.into()));
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let frame = self.tracks[self.now].table.usual();
        let before = preroll(&self.info.streams[self.now].params, self.frames(frame));
        self.go(to.saturating_sub(self.ticks(before)));
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

#[cfg(test)]
mod tests;
