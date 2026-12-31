//! DVD-Video ISO reader: the titles, chapters and audio streams in the IFO files of VIDEO_TS,
//! and extraction of one audio stream (AC-3, DTS, LPCM or MPEG) from the VOB program stream.
//! Copy-protected (CSS) discs are recognised and refused; nothing is decrypted.
//!
//! Songs are chapters. Their subtrack numbers are 1000000 + title·1000 + stream·100 + chapter,
//! clear of DVD-Audio's (at most 999999): title as the disc numbers it, stream from 0, chapter
//! from 1. Saved tags depend on these numbers: don't change them.

use crate::dvd::{be16, be32, extents, kind, packets, place, pts, songs, Entry as File, Kind, Lately, Lpcm as Unpacker, Sectors, SECTOR};
use crate::demux::{self, frames::{framer, Framer}, Codec};
use anyhow::{anyhow, bail, Result};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Titles shorter than this are menus, logos and trailers.
const MIN_TITLE_SECS: f64 = 60.0;
/// The first subtrack number of DVD-Video songs.
const BASE: u32 = 1_000_000;
/// How far ahead of a wanted time reading starts, for the decoder to settle and for sound
/// stored a little apart from its picture.
const LEAD_SECS: f64 = 1.0;
/// How far before the place to begin at reading may begin, which is sooner done than looking for one that is nearer.
const NEAR: f64 = 1.5;
const CLOCK: f64 = 90000.0;
/// Sectors read without a packet of the audio stream before it is taken to be missing: 64 MB, most of a
/// minute at a DVD's highest rate.
const MISSING: u32 = 32768;

pub fn subtrack(title: u32, stream: usize, chapter: usize) -> u32 {
    BASE + title * 1000 + stream as u32 * 100 + chapter as u32
}

/// (title, stream, chapter) of a subtrack; None for one that isn't of a DVD-Video disc.
pub fn locate(subtrack: u32) -> Option<(u32, usize, usize)> {
    let n = subtrack.checked_sub(BASE).filter(|n| *n < 100_000)?;
    Some((n / 1000, (n / 100 % 10) as usize, (n % 100) as usize))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coding {
    Ac3,
    Mpeg,
    Lpcm,
    Dts,
}

impl Coding {
    /// For a compressed stream; None for LPCM, which `Reader::pcm` gives as samples.
    pub fn codec(self) -> Option<Codec> {
        match self {
            Coding::Ac3 => Some(Codec::Ac3),
            Coding::Mpeg => Some(Codec::Mp2),
            Coding::Lpcm => None,
            Coding::Dts => Some(Codec::Dts),
        }
    }
    /// As the playlist shows it, and as ISO Track Loading names it.
    pub fn names(self) -> (&'static str, &'static str) {
        match self {
            Coding::Ac3 => ("ac3", "AC-3"),
            Coding::Mpeg => ("mp2", "MPEG"),
            Coding::Lpcm => ("pcm", "PCM"),
            Coding::Dts => ("dts", "DTS"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Audio {
    pub coding: Coding,
    /// Two letters ("en"), where the disc says.
    pub lang: String,
    /// The stream's number in the title's program chain; None when the title doesn't have it.
    number: Option<u8>,
}

/// A stretch of the title set's VOBs played in one go.
#[derive(Clone, Copy, Debug)]
struct Cell {
    first: u32,
    last: u32,
    /// Where its last video unit starts, which holds the time it ends.
    last_unit: u32,
    /// The VOB it is part of: units of other VOBs (camera angles) lie between its own.
    vob: u16,
    /// On the title's timeline (seconds), and the timestamp it starts at.
    start: f64,
    len: f64,
    ptm: u32,
    /// Carries on from the cell before without a break in the timestamps.
    joined: bool,
}

#[derive(Clone, Debug)]
pub struct Title {
    pub number: u32,
    pub audio: Vec<Audio>,
    /// (start on the title's timeline, length), seconds.
    pub chapters: Vec<(f64, f64)>,
    cells: Vec<Cell>,
    set: u8,
    /// The title set's VOB files as (absolute start sector, sector count).
    extents: Vec<(u64, u32)>,
}

impl Title {
    pub fn duration(&self) -> f64 {
        self.cells.iter().map(|c| c.len).sum()
    }

    /// Its songs, as `dvd::songs` makes them of the chapters.
    pub fn songs(&self) -> Vec<(f64, f64)> {
        songs(&self.chapters, self.duration())
    }
}

/// Bytes of an IFO, read safely: damaged discs point anywhere.
struct Ifo(Vec<u8>);

impl Ifo {
    fn u8(&self, o: usize) -> Result<usize> {
        self.0.get(o).map(|b| *b as usize).ok_or_else(|| anyhow!("damaged IFO file"))
    }
    fn u16(&self, o: usize) -> Result<usize> {
        self.0.get(o..o + 2).map(|d| be16(d, 0)).ok_or_else(|| anyhow!("damaged IFO file"))
    }
    fn u32(&self, o: usize) -> Result<u32> {
        self.0.get(o..o + 4).map(|d| be32(d, 0)).ok_or_else(|| anyhow!("damaged IFO file"))
    }
    /// The byte offset of a table whose start sector is kept at `o`.
    fn table(&self, o: usize) -> Result<usize> {
        Ok(self.u32(o)? as usize * SECTOR)
    }
    /// A playing time in binary-coded decimal, as seconds.
    fn time(&self, o: usize) -> Result<f64> {
        let bcd = |v: usize| (v >> 4) * 10 + (v & 15);
        let (h, m, s, f) = (bcd(self.u8(o)?), bcd(self.u8(o + 1)?), bcd(self.u8(o + 2)?), self.u8(o + 3)?);
        let whole = (h * 3600 + m * 60 + s) as f64;
        let frames = bcd(f & 0x3f) as f64;
        Ok(if f >> 6 == 3 { (whole + frames / 30.0) * 1.001 } else { whole + frames / 25.0 })
    }
}

/// What the disc's own IFO begins with, and that of a title set.
const VMG: &[u8] = b"DVDVIDEO-VMG";
const VTS: &[u8] = b"DVDVIDEO-VTS";

fn read_ifo(src: &mut Sectors, files: &[File], name: &str, start: &[u8]) -> Result<Ifo> {
    src.table(files, name, start, 4096)?.map(Ifo).ok_or_else(|| anyhow!("no {name}.IFO"))
}

/// An image, opened, and the files of its VIDEO_TS.
fn video_ts(path: &str) -> Result<(Sectors, Vec<File>)> {
    let mut src = Sectors::open(path)?;
    let root = src.root(path)?;
    let files = src.files(&root, "VIDEO_TS")?.ok_or_else(|| anyhow!("{path}: not a DVD image (no AUDIO_TS or VIDEO_TS)"))?;
    Ok((src, files))
}

/// The contents of VIDEO_TS/VIDEO_TS.IFO: identifies the disc for its metabase file.
pub fn video_ts_ifo(path: &str) -> Result<Vec<u8>> {
    let (mut src, files) = video_ts(path)?;
    Ok(read_ifo(&mut src, &files, "VIDEO_TS", VMG)?.0)
}

/// Does the image's sound come from its DVD-Video part? Not when it has DVD-Audio titles.
pub fn is_dvd_video(path: &str) -> bool {
    kind(path).is_ok_and(|k| k == Kind::Video)
}

/// Title sets' IFO files already read, by number.
type Sets = HashMap<u8, Option<(Ifo, Vec<(u64, u32)>)>>;

/// Navigation packs already read, by title set and sector: many titles play the same cells.
type Navs = HashMap<(u8, u32), Option<Nav>>;

/// No title has as many cells.
const MOST_CELLS: usize = 10_000;

/// A title (its number, title set and number in that) as its IFO describes it: the cells' times
/// are the IFO's own, rounded to a frame, until `timed` reads the real ones.
fn read_title(src: &mut Sectors, files: &[File], sets: &mut Sets, (number, set, inner): (u32, u8, usize)) -> Result<Title> {
    if let Entry::Vacant(place) = sets.entry(set) {
        let ifo = match read_ifo(src, files, &format!("VTS_{set:02}_0"), VTS) {
            // It is there but can't be read, now at least.
            Err(e) if e.is::<std::io::Error>() => return Err(e),
            ifo => ifo.ok().filter(|d| d.0.starts_with(VTS)),
        };
        place.insert(ifo.map(|d| (d, extents(files, &format!("VTS_{set:02}_"), "VOB"))));
    }
    let (d, extents) = sets[&set].as_ref().ok_or_else(|| anyhow!("title set {set} is missing or damaged"))?;
    // The title's chapters, each a program of a program chain.
    let ptt = d.table(0xc8)?;
    if inner == 0 || inner > d.u16(ptt)? {
        bail!("title {number} is damaged");
    }
    let from = d.u32(ptt + 8 + 4 * (inner - 1))? as usize;
    let to = if inner < d.u16(ptt)? { d.u32(ptt + 8 + 4 * inner)? } else { d.u32(ptt + 4)?.saturating_add(1) } as usize;
    let marks: Vec<(usize, usize)> = (from..to.min(from + 999 * 4)).step_by(4).map(|o| Ok((d.u16(ptt + o)?, d.u16(ptt + o + 2)?))).collect::<Result<_>>()?;
    let chains = d.table(0xcc)?;
    let mut cells: Vec<Cell> = Vec::new();
    let mut firsts: Vec<usize> = Vec::new();
    let mut control: Option<usize> = None;
    for (i, &(chain, program)) in marks.iter().enumerate() {
        if chain == 0 || program == 0 || chain > d.u16(chains)? {
            continue;
        }
        let pgc = chains + d.u32(chains + 8 * chain + 4)? as usize;
        control.get_or_insert(pgc);
        let (programs, count) = (d.u8(pgc + 2)?, d.u8(pgc + 3)?);
        if program > programs {
            continue;
        }
        let (map, play, position) = (pgc + d.u16(pgc + 0xe6)?, pgc + d.u16(pgc + 0xe8)?, pgc + d.u16(pgc + 0xea)?);
        // Up to the next chapter's first cell, or the end of the chain.
        let begin = d.u8(map + program - 1)?.max(1);
        let end = match marks.get(i + 1) {
            Some(&(c, p)) if c == chain && p > program && p <= programs => d.u8(map + p - 1)?,
            _ => count + 1,
        };
        firsts.push(cells.len());
        if cells.len() > MOST_CELLS {
            bail!("title {number} is damaged");
        }
        for c in begin..end {
            let (e, p) = (play + 24 * (c - 1), position + 4 * (c - 1));
            let kind = d.u8(e)?;
            // Of a block of camera angles only the first.
            if kind >> 4 & 3 == 1 && kind >> 6 > 1 {
                continue;
            }
            cells.push(Cell {
                first: d.u32(e + 8)?,
                last_unit: d.u32(e + 16)?,
                last: d.u32(e + 20)?,
                vob: d.u16(p)? as u16,
                start: 0.0,
                len: d.time(e + 4)?,
                ptm: 0,
                joined: false,
            });
        }
    }
    let control = control.filter(|_| !cells.is_empty()).ok_or_else(|| anyhow!("title {number} has nothing to play"))?;
    let mut audio = Vec::new();
    for i in 0..d.u16(0x202)?.min(8) {
        let a = 0x204 + 8 * i;
        let coding = match d.u8(a)? >> 5 {
            0 => Coding::Ac3,
            2 | 3 => Coding::Mpeg,
            4 => Coding::Lpcm,
            6 => Coding::Dts,
            _ => continue,
        };
        let lang: String = [d.u8(a + 2)?, d.u8(a + 3)?].iter().map(|b| *b as u8 as char).filter(char::is_ascii_lowercase).collect();
        let c = d.u8(control + 0x0c + 2 * i)?;
        // `i` stays the stream's number for barfoo: keep the places of kinds left out.
        while audio.len() < i {
            audio.push(Audio { coding, lang: String::new(), number: None });
        }
        audio.push(Audio { coding, lang: if lang.len() == 2 { lang } else { String::new() }, number: (c & 0x80 != 0).then_some(c as u8 & 7) });
    }
    let chapters = firsts.iter().map(|&i| (i as f64, 0.0)).collect();
    Ok(Title { number, audio, chapters, cells, set, extents: extents.clone() })
}

impl Title {
    /// Put the cells one after another on the timeline. Take their real times from their first and last video units, and turn the chapters
    /// from cell numbers into times. Where the image ends within the title what follows keeps the times it is told to have, and
    /// that is said beside it.
    fn timed(mut self, src: &mut Sectors, navs: &mut Navs) -> Result<(Title, Option<anyhow::Error>)> {
        let mut end: Option<u32> = None;
        let (set, mut cut) = (self.set, None);
        for (i, c) in self.cells.iter_mut().enumerate() {
            let mut nav = |rel| -> Result<Option<Nav>> {
                if let Some(known) = navs.get(&(set, rel)) {
                    return Ok(*known);
                }
                let nav = match sector(src, &self.extents, rel, 1) {
                    Ok(s) => nav_of(s),
                    // Something of it can be played.
                    Err(e) if (i > 0 || rel != c.first) && e.is::<Cut>() => {
                        cut = Some(e);
                        return Ok(None);
                    }
                    Err(e) => return Err(e),
                };
                navs.insert((set, rel), nav);
                Ok(nav)
            };
            let (first, last) = (nav(c.first)?, nav(c.last_unit)?);
            c.ptm = first.as_ref().map_or(0, |n| n.start);
            if let (Some(a), Some(b)) = (&first, &last) {
                if b.end > a.start && ((b.end - a.start) as f64 / CLOCK - c.len).abs() < 2.0 {
                    c.len = (b.end - a.start) as f64 / CLOCK;
                }
            }
            c.joined = end.is_some_and(|e| e.abs_diff(c.ptm) < 900);
            end = last.map(|n| n.end);
        }
        // Whole clock ticks, so that chapters that meet share the instant.
        let mut ticks = 0.0;
        for c in &mut self.cells {
            c.start = ticks / CLOCK;
            ticks += (c.len * CLOCK).round();
        }
        let total = ticks / CLOCK;
        let starts: Vec<f64> = self.chapters.iter().map(|c| self.cells.get(c.0 as usize).map_or(total, |c| c.start)).collect();
        self.chapters = starts.iter().enumerate().map(|(i, s)| (*s, starts.get(i + 1).copied().unwrap_or(total) - s)).collect();
        Ok((self, cut))
    }

    /// The part of the title set's VOBs it plays.
    fn covers(&self) -> Vec<(u32, u32)> {
        self.cells.iter().map(|c| (c.first, c.last)).collect()
    }
}

struct Listing {
    src: Sectors,
    files: Vec<File>,
    sets: Sets,
    /// Each title's number, title set and number in that.
    titles: Vec<(u32, u8, usize)>,
}

fn listing(path: &str) -> Result<Listing> {
    let (mut src, files) = video_ts(path)?;
    let vmg = read_ifo(&mut src, &files, "VIDEO_TS", VMG)?;
    let read = || -> Result<Vec<(u32, u8, usize)>> {
        let t = vmg.table(0xc4)?;
        (0..vmg.u16(t)?.min(99)).map(|i| Ok((i as u32 + 1, vmg.u8(t + 8 + 12 * i + 6)? as u8, vmg.u8(t + 8 + 12 * i + 7)?))).collect()
    };
    if !vmg.0.starts_with(VMG) {
        bail!("{path}: VIDEO_TS.IFO is damaged");
    }
    let titles = read().map_err(|_| anyhow!("{path}: VIDEO_TS.IFO is damaged"))?;
    Ok(Listing { src, files, sets: Sets::new(), titles })
}

#[derive(Debug)]
pub struct Disc {
    pub titles: Vec<Title>,
    /// What there is besides but can't be read, and why.
    pub left_out: Vec<String>,
}

/// The titles worth listing, in the disc's order: at least a minute long, with sound, and
/// playing something no longer title (or as long, with more chapters) already plays.
pub fn open_disc(path: &str) -> Result<Arc<Disc>> {
    static DISCS: Lately<Arc<Disc>> = Lately::new();
    DISCS.get(path, path, || {
        let disc = read_disc(path)?;
        let whole = disc.left_out.is_empty();
        Ok((Arc::new(disc), whole))
    })
}

fn read_disc(path: &str) -> Result<Disc> {
    let mut l = listing(path)?;
    let mut navs = Navs::new();
    let mut all = Vec::new();
    let mut left_out = Vec::new();
    for at in l.titles.clone() {
        let mut lost = |e: anyhow::Error| left_out.push(format!("title {} can't be read: {e:#}", at.0));
        let t = match read_title(&mut l.src, &l.files, &mut l.sets, at) {
            Ok(t) => t,
            Err(e) => {
                // Titles that make no sense aren't missed: many discs have some.
                if e.is::<std::io::Error>() {
                    lost(e);
                }
                continue;
            }
        };
        if t.duration() < MIN_TITLE_SECS - 1.0 || t.audio.iter().all(|a| a.number.is_none()) {
            continue;
        }
        match t.timed(&mut l.src, &mut navs) {
            Ok((t, cut)) if t.duration() >= MIN_TITLE_SECS => {
                all.push(t);
                left_out.extend(cut.map(|e| format!("part of title {} can't be read: {e:#}", at.0)));
            }
            Ok(_) => {}
            Err(e) => lost(e),
        }
    }
    all.sort_by(|a, b| {
        (b.duration().round() as u64)
            .cmp(&(a.duration().round() as u64))
            .then(b.songs().len().cmp(&a.songs().len()))
            .then(a.number.cmp(&b.number))
    });
    let mut seen: Vec<(u8, u32, u32)> = Vec::new();
    all.retain(|t| {
        let fresh = t.covers().into_iter().any(|c| !covered(&seen, t.set, c));
        if fresh {
            seen.extend(t.covers().into_iter().filter(|(a, b)| a <= b).map(|(a, b)| (t.set, a, b)));
            // Sorted, and those that touch or overlap made one: `covered` finds its place at once.
            seen.sort_unstable();
            seen.dedup_by(|next, s| {
                let joined = next.0 == s.0 && next.1 <= s.2.saturating_add(1);
                if joined {
                    s.2 = s.2.max(next.2);
                }
                joined
            });
        }
        fresh
    });
    all.sort_by_key(|t| t.number);
    if all.is_empty() {
        bail!("{path}: {}", left_out.first().map_or("no DVD-Video title with sound longer than a minute", |s| s));
    }
    Ok(Disc { titles: all, left_out })
}

/// Are the sectors from `a` to `b` of a title set all among those seen, which are sorted and don't overlap?
fn covered(seen: &[(u8, u32, u32)], set: u8, (mut a, b): (u32, u32)) -> bool {
    while let Some(s) = seen[..seen.partition_point(|s| (s.0, s.1) <= (set, a))].last().filter(|s| s.0 == set && s.2 >= a) {
        if s.2 >= b {
            return true;
        }
        a = s.2 + 1;
    }
    false
}

/// One title, by its number.
pub fn open_title(path: &str, number: u32) -> Result<Arc<Title>> {
    static TITLES: Lately<Arc<Title>> = Lately::new();
    TITLES.get(&format!("{number} {path}"), path, || {
        let mut l = listing(path)?;
        let at = *l.titles.iter().find(|t| t.0 == number).ok_or_else(|| anyhow!("title {number} missing"))?;
        let t = read_title(&mut l.src, &l.files, &mut l.sets, at)?;
        let (t, cut) = t.timed(&mut l.src, &mut Navs::new())?;
        Ok((Arc::new(t), cut.is_none()))
    })
}

/// What the navigation pack at the start of each video unit says: its VOB, and the timestamps
/// its picture starts and ends at.
#[derive(Clone, Copy)]
struct Nav {
    vob: u16,
    start: u32,
    end: u32,
}

fn nav_of(s: &[u8]) -> Option<Nav> {
    let mut times = None;
    for (_, p) in packets(s).filter(|p| p.0 == 0xbf) {
        match p.get(6) {
            Some(0) if p.len() >= 27 => times = Some((be32(p, 7 + 12), be32(p, 7 + 16))),
            Some(1) if p.len() >= 33 => {
                let (start, end) = times?;
                return Some(Nav { vob: be16(p, 7 + 24) as u16, start, end });
            }
            _ => {}
        }
    }
    None
}

/// A sector that isn't there.
#[derive(Debug)]
struct Cut;

impl std::fmt::Display for Cut {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("the disc image ends early")
    }
}

impl std::error::Error for Cut {}

/// A sector of a title set's VOBs, counted from their start; up to `ahead` may be read from there on.
fn sector<'a>(src: &'a mut Sectors, extents: &[(u64, u32)], rel: u32, ahead: u32) -> Result<&'a [u8; SECTOR]> {
    let (lsn, left) = place(extents, rel).ok_or(Cut)?;
    src.get(lsn, left.min(ahead as u64)).map_err(|e| {
        let short = e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::UnexpectedEof);
        if short { Cut.into() } else { e }
    })
}

/// How a DVD's uncompressed sound is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lpcm {
    pub bits: u8,
    pub rate: u32,
    pub channels: u16,
}

impl Lpcm {
    fn from(b: u8) -> Self {
        Lpcm { bits: [16, 20, 24, 24][b as usize >> 6], rate: [48000, 96000, 44100, 32000][b as usize >> 4 & 3], channels: (b as u16 & 7) + 1 }
    }

    /// Bytes that belong together: a sample of every channel, or for 20 and 24 bits two of them.
    fn unpacker(self) -> Unpacker {
        Unpacker::new(self.bits, if self.bits == 16 { 1 } else { 2 }, self.channels as usize, 0)
    }
}

/// How many bytes into `raw` a group starts, judged by the sound: read out of step, samples
/// jump about wildly.
fn find_group(unpacker: &Unpacker, form: Lpcm, raw: &[u8]) -> usize {
    let (g, ch) = (unpacker.unit, form.channels as usize);
    // Too little to compare.
    if raw.len() < 2 * g {
        return 0;
    }
    let mut v = Vec::new();
    let mut roughness = |skip: usize| -> i64 {
        v.clear();
        unpacker.unpack(&raw[skip..], &mut v);
        let n = (raw.len() - g) / g * if form.bits == 16 { ch } else { 2 * ch };
        let v = &v[..n.min(v.len())];
        v.iter().zip(&v[ch.min(v.len())..]).map(|(a, b)| ((b >> 16) as i64 - (a >> 16) as i64).abs()).sum()
    };
    (0..g).min_by_key(|&k| (roughness(k), k)).unwrap_or(0)
}

/// Is reading in step with the groups of samples in an LPCM stream?
enum Step {
    /// No. `at_start`: reading begins where the VOB does, so the first pack can be trusted.
    Out { at_start: bool },
    /// Holding the first packs back to see whether groups are split between packs. They
    /// shouldn't be, but FFmpeg's muxer writes such discs, with pointers that mean nothing.
    Looking { packs: usize, split: bool, at_start: bool, pts: Option<i64> },
    In,
}

const LOOK_PACKS: usize = 12;

/// Uncompressed sound on its way from the packs to samples.
struct Pcm {
    form: Option<(Lpcm, Unpacker)>,
    /// What was read but not given out yet (part of a group, usually).
    raw: Vec<u8>,
    step: Step,
    samples: Vec<i32>,
    /// Where in `samples` those begin that have a time of their own, and that.
    marks: VecDeque<(usize, i64)>,
}

impl Pcm {
    fn restart(&mut self, at_start: bool) {
        self.raw.clear();
        self.samples.clear();
        self.marks.clear();
        self.step = Step::Out { at_start };
    }

    /// Take what a packet holds. Three bytes describe the samples. The pointer names the frame the timestamp is of, counted
    /// from its own last byte: 4 is straight after those three.
    fn take(&mut self, data: &[u8], pointer: usize, pts: Option<i64>) -> Result<()> {
        if data.len() < 4 {
            return Ok(());
        }
        let form = Lpcm::from(data[1]);
        let (_, unpacker) = match &self.form {
            Some(known) if known.0 != form => bail!("the format of the sound changes within the title"),
            Some(known) => known,
            None => self.form.insert((form, form.unpacker())),
        };
        if let Step::In = self.step {
            // Begun in the pack before, maybe: its place follows from what came ahead.
            unpacker.go_on(&mut self.raw, &data[3..], &mut self.samples);
            return Ok(());
        }
        let from = pointer.saturating_sub(1);
        if let Step::Out { at_start } = self.step {
            if from < 3 || from >= data.len() {
                return Ok(());
            }
            self.step = Step::Looking { packs: 0, split: false, at_start, pts };
        }
        let Step::Looking { packs, split, at_start, pts } = &mut self.step else { return Ok(()) };
        self.raw.extend_from_slice(&data[if *packs == 0 { from } else { 3 }..]);
        *packs += 1;
        *split |= (data.len() - 3) % unpacker.unit != 0;
        if *packs >= LOOK_PACKS {
            let (search, pts) = (*split && !*at_start, *pts);
            self.settle(search, pts);
        }
        Ok(())
    }

    /// The first packs are in: find where a group starts (`search`), and go on from there.
    fn settle(&mut self, search: bool, pts: Option<i64>) {
        let Some((form, unpacker)) = &self.form else { return };
        // Silence looks the same wherever a group starts: look again further on.
        let silent = self.raw.iter().all(|b| *b == 0);
        if search && !silent {
            let skip = find_group(unpacker, *form, &self.raw);
            self.raw.drain(..skip);
        }
        let begin = self.samples.len();
        let used = unpacker.unpack(&self.raw, &mut self.samples);
        self.raw.drain(..used);
        if let Some(pts) = pts.filter(|_| used > 0) {
            self.marks.push_back((begin, pts));
        }
        self.step = if search && silent { Step::Looking { packs: 1, split: true, at_start: false, pts: None } } else { Step::In };
    }

    /// Nothing follows on from what was read.
    fn end(&mut self) {
        if let Step::Looking { split, at_start, pts, .. } = &self.step {
            let (search, pts) = (*split && !*at_start, *pts);
            self.settle(search, pts);
        }
        self.raw.clear();
    }
}

/// Frames of LPCM given out at a time, or a few more.
const AT_ONCE: usize = 1024;

/// Yields decoder packets of one audio stream, or the samples of an uncompressed one, from a time on to the end of
/// the title.
pub struct Reader {
    src: Sectors,
    title: Title,
    coding: Coding,
    /// The id of its packs: 0x80 AC-3, 0x88 DTS, 0xa0 LPCM (in private stream 1), 0xc0 MPEG.
    id: u8,
    /// Cuts the stream into frames; none until one begins where the disc says.
    framer: Option<Box<dyn Framer>>,
    /// Nothing more comes for it.
    ended: bool,
    cell: usize,
    next: u32,
    /// Within a unit of the cell's own VOB (not another angle's).
    ours: bool,
    pcm: Pcm,
    /// What went wrong after `pcm.samples`.
    failed: Option<anyhow::Error>,
    /// Where the song ends (1/90000 s): nothing from there on is given out, but for what follows on in so much more.
    end: i64,
    more: i64,
    /// Where what was given out last ends.
    due: Option<i64>,
    done: bool,
    found: bool,
    /// Sectors read since the last jump.
    read: u32,
}

impl Reader {
    pub fn new(path: &str, title: &Title, stream: usize) -> Result<Self> {
        let a = title.audio.get(stream).ok_or_else(|| anyhow!("audio stream {stream} missing"))?;
        let n = a.number.ok_or_else(|| anyhow!("the audio stream isn't on the disc"))?;
        let base = match a.coding {
            Coding::Ac3 => 0x80,
            Coding::Dts => 0x88,
            Coding::Lpcm => 0xa0,
            Coding::Mpeg => 0xc0,
        };
        Ok(Reader {
            src: Sectors::open(path)?,
            title: title.clone(),
            coding: a.coding,
            id: base + n,
            framer: None,
            ended: false,
            cell: 0,
            next: title.cells[0].first,
            ours: true,
            pcm: Pcm { form: None, raw: Vec::new(), step: Step::Out { at_start: true }, samples: Vec::new(), marks: VecDeque::new() },
            failed: None,
            end: i64::MAX,
            more: 0,
            due: None,
            done: false,
            found: false,
            read: 0,
        })
    }

    /// Read no further than `secs`, or `more` where the sound goes on there.
    pub fn until(&mut self, secs: f64, more: f64) {
        (self.end, self.more) = ((secs * CLOCK).round() as i64, (more * CLOCK) as i64);
    }

    /// Is it over with what has this time? Where the song's own sound ends early, the next one's doesn't follow it.
    fn is_over(&self, time: Option<i64>) -> bool {
        time.is_some_and(|t| t >= self.end.saturating_add(self.more) || t >= self.end && self.due.is_none_or(|d| d.abs_diff(t) > 900))
    }

    /// So many samples were given out.
    fn gave(&mut self, time: Option<i64>, frames: usize, rate: u32) {
        self.due = time.or(self.due).map(|t| t + (frames as i64) * 90_000 / i64::from(rate));
    }

    /// The form of the uncompressed sound, once some was read; None for other kinds.
    pub fn lpcm(&mut self) -> Result<Option<Lpcm>> {
        while self.coding == Coding::Lpcm && self.pcm.form.is_none() && !self.done {
            self.fill()?;
        }
        Ok(self.pcm.form.as_ref().map(|f| f.0))
    }

    /// Read from a little before `secs` on the title's timeline.
    pub fn jump(&mut self, secs: f64) -> Result<()> {
        self.framer = None;
        self.failed = None;
        self.due = None;
        self.done = false;
        self.read = 0;
        let cells = &self.title.cells;
        let mut i = cells.iter().rposition(|c| c.start <= secs + 0.0001).unwrap_or(0);
        let want = (secs - LEAD_SECS).max(0.0);
        // Into the cells before, but not over a break: the sound of one side isn't the other's.
        while i > 0 && cells[i].joined && cells[i].start > want {
            i -= 1;
        }
        let c = cells[i];
        // The last video unit that starts by then, to within a couple of megabytes, where the times of others let it be expected.
        let (mut lo, mut hi) = (c.first, c.last);
        let (mut from, mut to) = (c.start, c.start + c.len);
        let time = |n: Nav| c.start + (n.start as f64 - c.ptm as f64) / CLOCK;
        let mut halve = false;
        while want - from > NEAR && hi.saturating_sub(lo) > 1024 {
            let all = hi - lo;
            // Somewhat before it: a unit after it is of no use.
            let share = if halve { 0.5 } else { ((want - from - NEAR / 2.0) / (to - from)).clamp(0.0, 1.0) };
            let mid = lo + (all as f64 * share) as u32;
            let mut at = mid;
            let unit = loop {
                if at >= hi {
                    break None;
                }
                match sector(&mut self.src, &self.title.extents, at, hi - at) {
                    Ok(s) => match nav_of(s) {
                        Some(n) if n.vob == c.vob => break Some(n),
                        _ => at += 1,
                    },
                    // What is wanted may lie before the end of an image that is cut short.
                    Err(e) if e.is::<Cut>() => break None,
                    Err(e) => return Err(e),
                }
            };
            match unit {
                Some(n) if time(n) <= want => (lo, from) = (at, time(n)),
                Some(n) => (hi, to) = (mid, time(n)),
                None => hi = mid,
            }
            halve = hi.saturating_sub(lo) > all / 2;
        }
        self.pcm.restart(lo == c.first && !c.joined);
        (self.cell, self.next, self.ours) = (i, lo, true);
        Ok(())
    }

    /// What follows doesn't go on from the frames before.
    fn end_frames(&mut self) {
        if let Some(framer) = &mut self.framer {
            framer.end();
            self.ended = true;
        }
    }

    /// Read one more sector.
    fn fill(&mut self) -> Result<()> {
        if !self.found && self.read >= MISSING {
            self.done = true;
            bail!("the audio stream isn't on the disc");
        }
        let Some(c) = self.title.cells.get(self.cell).copied() else {
            self.end_frames();
            self.pcm.end();
            self.done = true;
            if !self.found {
                bail!("the audio stream isn't on the disc");
            }
            return Ok(());
        };
        if self.next > c.last {
            self.cell += 1;
            if let Some(n) = self.title.cells.get(self.cell).copied() {
                if !n.joined {
                    // What was begun before the break ends there.
                    self.end_frames();
                    self.pcm.end();
                    self.pcm.step = Step::Out { at_start: true };
                }
                (self.next, self.ours) = (n.first, true);
            }
            return Ok(());
        }
        let s = sector(&mut self.src, &self.title.extents, self.next, (c.last - self.next).saturating_add(1))?;
        self.next += 1;
        self.read = self.read.saturating_add(1);
        if let Some(n) = nav_of(s) {
            self.ours = n.vob == c.vob;
            return Ok(());
        }
        if !self.ours {
            return Ok(());
        }
        let private = self.coding != Coding::Mpeg;
        for (id, p) in packets(s) {
            if id != if private { 0xbd } else { self.id } || p.len() < 9 {
                continue;
            }
            // Scrambled packs keep their headers readable but not the stream's id.
            if p[6] >> 4 & 3 != 0 {
                bail!("the disc is copy-protected (CSS), and barfoo doesn't decrypt DVDs");
            }
            let mut o = 9 + p[8] as usize;
            let pts = pts(p).map(|t| (c.start * CLOCK).round() as i64 + t - c.ptm as i64);
            let mut pointer = 0;
            if private {
                if p.get(o) != Some(&self.id) || p.len() < o + 4 {
                    continue;
                }
                pointer = be16(p, o + 2);
                o += 4;
            }
            let Some(data) = p.get(o..).filter(|d| !d.is_empty()) else { continue };
            self.found = true;
            if self.coding == Coding::Lpcm {
                self.pcm.take(data, pointer, pts)?;
                continue;
            }
            if let Some(framer) = &mut self.framer {
                framer.push(data, pts);
                continue;
            }
            // Start on a frame: the first to begin here is the one the timestamp is of. MPEG's packs don't say where that is.
            let from = if private { pointer.checked_sub(1) } else { Some(0) };
            let Some(from) = from.filter(|f| *f < data.len() && pts.is_some()) else { continue };
            let Some(mut framer) = self.coding.codec().and_then(framer) else { bail!("no frames in {}", self.coding.names().1) };
            framer.push(&data[from..], pts);
            (self.framer, self.ended) = (Some(framer), false);
        }
        Ok(())
    }

    /// The next samples, interleaved and left-justified, and the time of the first where it is known. None at the end.
    pub fn pcm(&mut self, out: &mut Vec<i32>) -> Result<Option<Option<i64>>> {
        out.clear();
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        let enough = AT_ONCE * self.pcm.form.as_ref().map_or(1, |f| f.0.channels as usize);
        // Those with a time of their own begin a new lot.
        while self.pcm.samples.len() < enough && self.pcm.marks.back().is_none_or(|m| m.0 == 0) && !self.done {
            match self.fill() {
                Ok(()) => {}
                Err(e) if self.pcm.samples.is_empty() => return Err(e),
                Err(e) => {
                    self.failed = Some(e);
                    break;
                }
            }
        }
        let pts = self.pcm.marks.pop_front_if(|m| m.0 == 0).map(|m| m.1);
        let over = self.is_over(pts);
        let Pcm { samples, marks, .. } = &mut self.pcm;
        if samples.is_empty() || over {
            samples.clear();
            marks.clear();
            self.done = true;
            return Ok(None);
        }
        match marks.front().map(|m| m.0) {
            Some(n) => {
                out.extend(samples.drain(..n));
                marks.iter_mut().for_each(|m| m.0 -= n);
            }
            None => {
                std::mem::swap(out, samples);
                samples.reserve(enough + SECTOR);
            }
        }
        if let Some(form) = self.pcm.form.as_ref().map(|f| f.0) {
            self.gave(pts, out.len() / usize::from(form.channels), form.rate);
        }
        Ok(Some(pts))
    }

    /// The next packet of a compressed stream into `to`, whose memory is used again; its time is its place on the title's
    /// timeline in 1/90000 s, where it has one. False at the end.
    pub fn read(&mut self, to: &mut demux::Packet) -> Result<bool> {
        loop {
            if self.framer.as_mut().is_some_and(|f| f.pop(to)) {
                if self.is_over(to.time) {
                    self.framer = None;
                    self.done = true;
                    return Ok(false);
                }
                // Compressed sound always has this rate there.
                self.gave(to.time, to.frames as usize, 48_000);
                return Ok(true);
            }
            if std::mem::take(&mut self.ended) {
                self.framer = None;
            }
            if self.done {
                return Ok(false);
            }
            self.fill()?;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(subtrack(1, 2, 1), 1001201);
        assert_eq!(locate(1001201), Some((1, 2, 1)));
        assert_eq!(locate(subtrack(99, 7, 99)), Some((99, 7, 99)));
        // DVD-Audio's, and nonsense.
        assert_eq!((locate(10101), locate(990999), locate(4_000_000)), (None, None, None));
    }

    #[test]
    fn times() {
        // 1:02:03 and 15 frames, at 25 and at 29.97 frames a second.
        let d = Ifo(vec![0x01, 0x02, 0x03, 0x55, 0x01, 0x02, 0x03, 0xd5]);
        assert!((d.time(0).unwrap() - 3723.6).abs() < 1e-9);
        assert!((d.time(4).unwrap() - 3723.5 * 1.001).abs() < 1e-9);
        assert!(d.time(6).is_err());
    }

    #[test]
    fn unpacks_samples() {
        let raw = [0x11, 0x12, 0x21, 0x22, 0x31, 0x32, 0x41, 0x42, 0x13, 0x23, 0x33, 0x43];
        let f = Lpcm::from(0x81);
        let unpack = |f: Lpcm, raw: &[u8]| {
            let mut out = Vec::new();
            f.unpacker().unpack(raw, &mut out);
            out
        };
        assert_eq!((f.bits, f.rate, f.channels, f.unpacker().unit), (24, 48000, 2, 12));
        assert_eq!(unpack(f, &raw), [0x1112_1300, 0x2122_2300, 0x3132_3300, 0x4142_4300]);
        let f = Lpcm::from(0x51);
        assert_eq!((f.bits, f.rate, f.unpacker().unit), (20, 96000, 10));
        assert_eq!(unpack(f, &raw[..10]), [0x1112_1000, 0x2122_3000, 0x3132_2000, 0x4142_3000]);
        let f = Lpcm::from(0x20 | 2);
        assert_eq!((f.bits, f.rate, f.channels, f.unpacker().unit), (16, 44100, 3, 6));
        assert_eq!(unpack(f, &raw[..7]), [0x1112_0000, 0x2122_0000, 0x3132_0000]);
    }

    #[test]
    fn finds_where_samples_start() {
        // A 24-bit stereo tone, read from the middle of a group.
        let f = Lpcm::from(0x81);
        let mut raw = Vec::new();
        for i in 0..500 {
            let s: Vec<[u8; 4]> = [(2 * i, 0.05), (2 * i, 0.03), (2 * i + 1, 0.05), (2 * i + 1, 0.03)]
                .iter()
                .map(|(n, w)| (((*n as f64 * w).sin() * 1e9) as i32).to_be_bytes())
                .collect();
            s.iter().for_each(|b| raw.extend_from_slice(&b[..2]));
            s.iter().for_each(|b| raw.push(b[2]));
        }
        for cut in 0..12 {
            assert_eq!(find_group(&f.unpacker(), f, &raw[cut..]), (12 - cut) % 12, "{cut}");
        }
    }

    /// Too little to tell where a group begins, down to nothing at all.
    #[test]
    fn little_to_search() {
        let raw: Vec<u8> = (0..200).map(|i| (i * 37) as u8).collect();
        for form in [0x01, 0x41, 0x81, 0x87, 0x47, 0x07, 0x00].map(Lpcm::from) {
            let unpacker = form.unpacker();
            for len in 0..=3 * unpacker.unit {
                assert!(find_group(&unpacker, form, &raw[..len]) < unpacker.unit);
            }
        }
        // As the end of the sound comes right after the place that was sought.
        for left in 1..30 {
            let mut p = Pcm { form: None, raw: Vec::new(), step: Step::Out { at_start: false }, samples: Vec::new(), marks: VecDeque::new() };
            let mut data = vec![1, 0x81, 0];
            data.extend_from_slice(&raw[..100]);
            p.take(&data, data.len() + 1 - left, Some(0)).unwrap();
            p.end();
            assert_eq!(p.samples.len(), left / 12 * 4);
        }
    }

    #[test]
    fn covered_sectors() {
        let seen = [(1, 0, 99), (1, 100, 199), (1, 300, 399)];
        assert!(covered(&seen, 1, (50, 150)));
        assert!(!covered(&seen, 1, (150, 250)) && !covered(&seen, 2, (50, 150)));
    }

    #[test]
    fn stub_chapter_is_folded_in() {
        let t = Title { number: 1, audio: vec![], chapters: vec![(0.0, 60.0), (60.0, 0.5), (60.5, 30.0), (90.5, 1.0)], cells: vec![], set: 1, extents: vec![] };
        assert_eq!(t.songs(), vec![(0.0, 60.0), (60.0, 0.5), (60.5, 31.0)]);
    }

    /// A pack of 16-bit stereo LPCM at 48 kHz: 500 samples, the `n`th of its cell.
    fn lpcm_pack(n: u32) -> Vec<u8> {
        let mut s = vec![0u8; SECTOR];
        let pts = n * 1875 / 2;
        s[..4].copy_from_slice(&[0, 0, 1, 0xba]);
        s[14..18].copy_from_slice(&[0, 0, 1, 0xbd]);
        s[18..20].copy_from_slice(&(3 + 5 + 4 + 3 + 2000u16).to_be_bytes());
        s[20..23].copy_from_slice(&[0x81, 0x80, 5]);
        s[23..28].copy_from_slice(&[0x21, (pts >> 22) as u8, 1 | (pts >> 14) as u8 & 0xfe, (pts >> 7) as u8, 1 | (pts << 1) as u8]);
        s[28..35].copy_from_slice(&[0xa0, 1, 0, 4, 0, 0x01, 0]);
        for (i, frame) in s[35..2035].chunks_exact_mut(4).enumerate() {
            let x = (n * 500 + i as u32) as i16;
            frame[..2].copy_from_slice(&x.to_be_bytes());
            frame[2..].copy_from_slice(&(!x).to_be_bytes());
        }
        s
    }

    /// A disc of one title set. Each title: its chapters' length in seconds (0: 0.52, as the sound in 50 sectors), and their cells' sectors. All
    /// name an LPCM stream and an AC-3 one, which isn't there. `vob`: how many sectors there are.
    pub(crate) fn disc(tag: &str, titles: &[(u8, &[(u32, u32)])], vob: u32) -> crate::testing::Temp {
        disc_with(tag, titles, vob, &[])
    }

    /// The same with more files after them.
    fn disc_with(tag: &str, titles: &[(u8, &[(u32, u32)])], vob: u32, more: &[(&str, u32, Vec<u8>)]) -> crate::testing::Temp {
        let put = |d: &mut Vec<u8>, o: usize, b: &[u8]| {
            d.resize(d.len().max(o + b.len()), 0);
            d[o..o + b.len()].copy_from_slice(b);
        };
        let (mut vmg, mut vts) = (b"DVDVIDEO-VMG".to_vec(), b"DVDVIDEO-VTS".to_vec());
        put(&mut vmg, 0xc4, &1u32.to_be_bytes());
        put(&mut vmg, SECTOR, &(titles.len() as u16).to_be_bytes());
        put(&mut vts, 0xc8, &[0, 0, 0, 1, 0, 0, 0, 2]);
        put(&mut vts, 0x202, &[0, 2, 4 << 5, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (ptt, chains) = (SECTOR, 2 * SECTOR);
        put(&mut vts, ptt, &(titles.len() as u16).to_be_bytes());
        put(&mut vts, chains, &(titles.len() as u16).to_be_bytes());
        let mut mark = 8 + 4 * titles.len();
        for (i, (secs, cells)) in titles.iter().enumerate() {
            put(&mut vmg, SECTOR + 8 + 12 * i + 6, &[1, i as u8 + 1]);
            put(&mut vts, ptt + 8 + 4 * i, &(mark as u32).to_be_bytes());
            let pgc = 1024 * (i + 1);
            put(&mut vts, chains + 8 * (i + 1) + 4, &(pgc as u32).to_be_bytes());
            let pgc = chains + pgc;
            put(&mut vts, pgc + 2, &[cells.len() as u8; 2]);
            put(&mut vts, pgc + 0x0c, &[0x80, 0, 0x81, 0]);
            put(&mut vts, pgc + 0xe6, &[1, 0, 1, 32, 3, 0]);
            for (j, (first, last)) in cells.iter().enumerate() {
                put(&mut vts, ptt + mark, &[0, i as u8 + 1, 0, j as u8 + 1]);
                mark += 4;
                put(&mut vts, pgc + 0x100 + j, &[j as u8 + 1]);
                let e = pgc + 0x120 + 24 * j;
                put(&mut vts, e + 4, &[0, 0, secs / 10 << 4 | secs % 10, if *secs == 0 { 0x53 } else { 0x40 }]);
                put(&mut vts, e + 8, &first.to_be_bytes());
                put(&mut vts, e + 16, &first.to_be_bytes());
                put(&mut vts, e + 20, &last.to_be_bytes());
                put(&mut vts, pgc + 0x300 + 4 * j, &[0, 1, 0, j as u8 + 1]);
            }
        }
        put(&mut vts, ptt + 4, &(mark as u32 - 1).to_be_bytes());
        let sound: Vec<u8> = (0..1000).flat_map(|n| lpcm_pack(n % 50)).collect();
        let mut files = vec![("VIDEO_TS.IFO", vmg.len() as u32, vmg), ("VTS_01_0.IFO", vts.len() as u32, vts), ("VTS_01_1.VOB", vob * SECTOR as u32, sound)];
        files.extend_from_slice(more);
        let d = crate::dvda::tests::iso(tag, &crate::dvda::tests::image_with("VIDEO_TS", &files));
        // What comes after the sound is empty, and takes no room on the disk.
        let f = std::fs::File::options().write(true).open(d.path()).unwrap();
        f.set_len(f.metadata().unwrap().len() + (vob as u64).saturating_sub(1000) * SECTOR as u64).unwrap();
        d
    }

    /// Frames of a coding by their headers, with noise in them: how many ticks each lasts, and one of number `n`.
    fn frame(coding: Coding, n: u32) -> (i64, Vec<u8>) {
        let (ticks, len, head) = match coding {
            Coding::Ac3 => (2880, 1792, vec![0x0b, 0x77, 0, 0, 30, 8 << 3, 7 << 5]),
            Coding::Mpeg => (2160, 576, vec![0xff, 0xfd, 0xa4, 0]),
            Coding::Dts => {
                // A usual frame, no checksum, 16 blocks, its length, two channels, 48 kHz.
                let bits = 1u64 << 37 | 31 << 32 | 15 << 24 | 1007 << 10 | 2 << 4 | 13;
                (960, 1008, [&[0x7f, 0xfe, 0x80, 0x01][..], &(bits << 26).to_be_bytes()].concat())
            }
            Coding::Lpcm => unreachable!(),
        };
        let mut data = head;
        let mut x = n + 1;
        while data.len() < len {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            // (No sync word.)
            data.push((x >> 24) as u8 & 0x3f);
        }
        (ticks, data)
    }

    /// Whole frames come out in order, each pack's first with its time, from every cell and after a jump.
    #[test]
    fn frames_from_packs() {
        for (coding, id, len) in [(Coding::Ac3, 0x81, 2008), (Coding::Ac3, 0x81, 700), (Coding::Dts, 0x89, 2008), (Coding::Mpeg, 0xc1, 2012)] {
            let all: Vec<Vec<u8>> = (0..200).map(|n| frame(coding, n).1).collect();
            let ticks = frame(coding, 0).0;
            // It begins and ends within a frame.
            let stream = &all.concat()[100..100 + 50 * len];
            let starts: Vec<usize> = (1..all.len()).map(|n| n * all[0].len() - 100).collect();
            let d = disc("dvdv-frames", &[(20, &cells(0, 5))], 1000);
            let mut image = std::fs::read(d.path()).unwrap();
            let first = image.chunks(SECTOR).position(|s| s[..4] == [0, 0, 1, 0xba]).unwrap();
            let mut timed = vec![];
            for (n, data) in stream.chunks(len).enumerate() {
                let begins = starts.iter().position(|s| (n * len..(n + 1) * len).contains(s));
                let mut p = vec![0, 0, 1, if coding == Coding::Mpeg { id } else { 0xbd }, 0, 0, 0x81, 0, 0];
                if let Some(i) = begins {
                    let t = i as i64 * ticks;
                    timed.push(i);
                    (p[7], p[8]) = (0x80, 5);
                    p.extend([0x21, (t >> 22) as u8, 1 | (t >> 14) as u8 & 0xfe, (t >> 7) as u8, 1 | (t << 1) as u8]);
                }
                if coding != Coding::Mpeg {
                    p.extend([id, 1]);
                    p.extend((begins.map_or(0, |i| starts[i] - n * len + 1) as u16).to_be_bytes());
                }
                p.extend(data);
                let size = p.len() as u16 - 6;
                p[4..6].copy_from_slice(&size.to_be_bytes());
                for cell in 0..5 {
                    let s = &mut image[(first + 50 * cell + n) * SECTOR..][..SECTOR];
                    s[14..].fill(0);
                    s[14..14 + p.len()].copy_from_slice(&p);
                }
            }
            std::fs::write(d.path(), image).unwrap();
            let mut title = Title::clone(&open_disc(&d.path()).unwrap().titles[0]);
            title.audio[1].coding = coding;
            let whole = starts.iter().filter(|s| *s + all[0].len() <= stream.len()).count();
            let mut r = Reader::new(&d.path(), &title, 1).unwrap();
            let mut p = demux::Packet::default();
            let check = |r: &mut Reader, cells: std::ops::Range<i64>| {
                let mut p = demux::Packet::default();
                for cell in cells {
                    for i in 0..whole {
                        assert!(r.read(&mut p).unwrap(), "{coding:?}: cell {cell}, frame {i}");
                        assert!(p.data == all[i + 1], "{coding:?}: cell {cell}, frame {i}");
                        assert_eq!(p.time, timed.contains(&i).then_some(cell * 1_800_000 + i as i64 * ticks), "{coding:?}: frame {i}");
                    }
                }
                assert!(!r.read(&mut p).unwrap() && !r.read(&mut p).unwrap());
            };
            check(&mut r, 0..5);
            r.jump(40.0).unwrap();
            check(&mut r, 2..5);
            r.until(60.0, 0.0);
            r.jump(20.5).unwrap();
            check(&mut r, 1..3);
            if coding == Coding::Ac3 {
                // The converter's copy of a chapter has its frames and no others.
                let out = crate::testing::Folder::new("dvdv-copy").join("a.mka");
                std::fs::create_dir_all(out.parent().unwrap()).unwrap();
                let t = crate::track::Track { path: d.path().into(), subtrack: subtrack(1, 1, 2), ..Default::default() };
                let said = crate::original::copy(&t, &out, &[], &[], &std::sync::atomic::AtomicBool::new(false), &|_| {}).unwrap();
                assert_eq!(said, "original AC-3");
                let mut input = demux::open(out.to_str().unwrap(), demux::Want::Audio).unwrap();
                for i in 0..whole {
                    assert!(input.read(&mut p).unwrap() && p.data == all[i + 1], "copied frame {i}");
                }
                assert!(!input.read(&mut p).unwrap());
                drop(input);
                std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
            }
        }
    }

    fn cells(from: u32, n: u32) -> Vec<(u32, u32)> {
        (0..n).map(|i| (from + 50 * i, from + 50 * i + 49)).collect()
    }

    #[test]
    fn lpcm_seeks_to_the_sample() {
        let d = disc("dvd-v-pcm", &[(20, &cells(0, 5))], 1000);
        let mut decoder = crate::decode::Decoder::open(&d.path(), subtrack(1, 0, 1)).unwrap();
        assert_eq!((decoder.fmt.rate, decoder.fmt.bits, &decoder.fmt.chmap[..]), (48000, 16, &[0, 1][..]));
        for at in [0, 7001, 321, 24999] {
            decoder.seek(at as f64 / 48000.0).unwrap();
            assert_eq!(&decoder.next().unwrap().unwrap().data[..2], &[at << 16, !at << 16]);
        }
    }

    /// A break between two cells of a chapter, where the first's sound ends early: the chapter ends by the times that come after it,
    /// and nothing of the next one is heard.
    #[test]
    fn a_chapter_ends_by_its_times() {
        let d = disc("dvdv-break", &[(0, &[(0, 39), (50, 99), (100, 149), (150, 199)])], 200);
        let mut image = std::fs::read(d.path()).unwrap();
        let vts = image.windows(12).position(|w| w == b"DVDVIDEO-VTS").unwrap();
        // The second cell belongs to the first chapter.
        image[vts + 2 * SECTOR + 1024 + 0x100..][..4].copy_from_slice(&[1, 3, 4, 5]);
        std::fs::write(d.path(), image).unwrap();
        let mut decoder = crate::decode::Decoder::open(&d.path(), subtrack(1, 0, 1)).unwrap();
        let mut got = Vec::new();
        while let Some(c) = decoder.next().unwrap() {
            got.extend(c.data.iter().step_by(2).map(|v| v >> 16));
        }
        assert!(got == (0..20_000).chain(0..24_960).collect::<Vec<i32>>(), "{}", got.len());
    }

    /// AC-3 that is stereo in the first chapter and 5.1 from the second on: each chapter has its own channels, though the second is read
    /// from a second before it.
    #[test]
    fn chapters_have_their_own_channels() {
        const FRAMES: u32 = 49;
        crate::decode::init();
        let made = |channels: &str| {
            let input = ["-f", "lavfi", "-i", "sine=440:r=48000:d=2", "-ac", channels];
            let file = crate::testing::Temp::new(&format!("dvdv-{channels}.ac3"), b"");
            crate::testing::ffmpeg(&[&input[..], &["-c:a", "ac3", "-b:a", "320k", "-f", "ac3", file.path()]].concat());
            std::fs::read(file.path()).unwrap()
        };
        let sound = [made("2"), made("6")];
        let d = disc("dvdv-channels", &[(2, &cells(0, 3))], 150);
        let mut image = std::fs::read(d.path()).unwrap();
        let first = image.chunks(SECTOR).position(|s| s[..4] == [0, 0, 1, 0xba]).unwrap();
        for n in 0..150u32 {
            let (cell, frame) = (n / 50, (n % 50) as usize);
            let s = &mut image[(first + n as usize) * SECTOR..][..SECTOR];
            s[14..].fill(0);
            if frame == 0 {
                // The cell's times.
                s[14..21].copy_from_slice(&[0, 0, 1, 0xbf, 3, 0xd4, 0]);
                s[14 + 19..][..4].copy_from_slice(&(cell * FRAMES * 2880).to_be_bytes());
                s[14 + 23..][..4].copy_from_slice(&((cell + 1) * FRAMES * 2880).to_be_bytes());
                s[1000..1007].copy_from_slice(&[0, 0, 1, 0xbf, 3, 0xfa, 1]);
                s[1032] = 1;
                continue;
            }
            let t = (cell * FRAMES + frame as u32 - 1) * 2880;
            s[14..23].copy_from_slice(&[0, 0, 1, 0xbd, 5, 12, 0x81, 0x80, 5]);
            s[23..28].copy_from_slice(&[0x21, (t >> 22) as u8, 1 | (t >> 14) as u8 & 0xfe, (t >> 7) as u8, 1 | (t << 1) as u8]);
            s[28..32].copy_from_slice(&[0x81, 1, 0, 1]);
            s[32..32 + 1280].copy_from_slice(&sound[cell.min(1) as usize][frame * 1280..][..1280]);
        }
        std::fs::write(d.path(), image).unwrap();
        for (chapter, channels) in [(1, 2), (2, 6)] {
            let decoder = crate::decode::Decoder::open(&d.path(), subtrack(1, 1, chapter)).unwrap();
            assert_eq!(decoder.fmt.channels, channels, "chapter {chapter}");
        }
    }

    /// Songs are called and numbered the same whether all titles are listed or only some.
    #[test]
    fn songs_keep_their_names() {
        crate::decode::init();
        let d = disc("dvdv-names", &[(13, &cells(0, 5)), (20, &cells(250, 10))], 1000);
        let all = crate::isoformat::every(|| crate::decode::probe_disc(&d.path())).unwrap();
        let some = crate::decode::probe_disc(&d.path()).unwrap();
        assert_eq!((all.len(), some.len()), (15, 10));
        for t in &some {
            let same = all.iter().find(|a| a.subtrack == t.subtrack).unwrap();
            assert_eq!((&t.title, &t.track_no), (&same.title, &same.track_no));
        }
        assert_eq!((some[0].track_no.as_str(), some[9].track_no.as_str()), ("1", "10"));
    }

    /// A title that lies outside the disc's files doesn't keep the others from being listed.
    #[test]
    fn a_bad_title_is_left_out() {
        let bad = [(5000, 5100)];
        let good = cells(0, 5);
        let d = disc("dvdv-bad", &[(99 - 9, &bad), (20, &good)], 1000);
        let titles = &open_disc(&d.path()).unwrap().titles;
        assert_eq!(titles.iter().map(|t| t.number).collect::<Vec<_>>(), [2]);
        let d = disc("dvdv-worse", &[(90, &bad)], 1000);
        assert!(open_disc(&d.path()).unwrap_err().to_string().contains("ends early"));
    }

    /// An image that ends within a title: what there is of it can be played, and that it is cut short is said.
    #[test]
    fn a_title_that_is_cut_short() {
        let d = disc("dvdv-end", &[(20, &cells(0, 5)), (30, &cells(500, 4))], 1000);
        let mut image = std::fs::read(d.path()).unwrap();
        image.truncate(image.len() - (1000 - 620) * SECTOR);
        std::fs::write(d.path(), &image).unwrap();
        let disc = open_disc(&d.path()).unwrap();
        assert_eq!(disc.titles.iter().map(|t| (t.number, t.duration(), t.songs().len())).collect::<Vec<_>>(), [(1, 100.0, 5), (2, 120.0, 4)]);
        assert!(disc.left_out.len() == 1 && disc.left_out[0].contains("title 2") && disc.left_out[0].contains("ends early"), "{:?}", disc.left_out);
        let mut r = Reader::new(&d.path(), &disc.titles[1], 0).unwrap();
        let (mut part, mut all) = (Vec::new(), 0);
        let e = (0..2000)
            .find_map(|_| {
                let e = r.pcm(&mut part).err();
                all += part.len();
                e
            })
            .unwrap();
        assert!(e.is::<Cut>() && all == 120 * 500 * 2, "{e}, {all}");
        // Nothing of the title is there.
        image.truncate(image.len() - 130 * SECTOR);
        std::fs::write(d.path(), &image).unwrap();
        let disc = read_disc(&d.path()).unwrap();
        assert_eq!((disc.titles.len(), disc.left_out.len()), (1, 1));
    }

    /// A long cell whose rate changes: the unit before each time is found, in few steps, also where the image ends within it.
    #[test]
    fn places_by_their_times() {
        const UNITS: u32 = 200;
        let d = disc("dvdv-places", &[(90, &[(0, 100 * UNITS - 1)])], 100 * UNITS);
        let time = |unit: u32| (90.0 * CLOCK * (0.3 * unit as f64 / UNITS as f64 + 0.7 * (unit as f64 / UNITS as f64).powi(3))) as u32;
        let mut image = std::fs::File::options().read(true).write(true).open(d.path()).unwrap();
        let first = image.metadata().unwrap().len() - 100 * UNITS as u64 * SECTOR as u64;
        for unit in 0..UNITS {
            use std::io::{Seek, SeekFrom, Write};
            let mut s = vec![0u8; SECTOR];
            s[..4].copy_from_slice(&[0, 0, 1, 0xba]);
            s[14..21].copy_from_slice(&[0, 0, 1, 0xbf, 3, 0xd4, 0]);
            s[14 + 19..][..4].copy_from_slice(&time(unit).to_be_bytes());
            s[14 + 23..][..4].copy_from_slice(&time(unit + 1).to_be_bytes());
            s[1000..1007].copy_from_slice(&[0, 0, 1, 0xbf, 3, 0xfa, 1]);
            s[1032] = 1;
            image.seek(SeekFrom::Start(first + 100 * unit as u64 * SECTOR as u64)).unwrap();
            image.write_all(&s).unwrap();
        }
        // (The cell's last unit is where the disc says: the maker names its first.)
        let title = open_disc(&d.path()).unwrap().titles[0].clone();
        for (there, reads) in [(UNITS, 12), (120, 24)] {
            image.set_len(first + 100 * there as u64 * SECTOR as u64).unwrap();
            let mut r = Reader::new(&d.path(), &title, 0).unwrap();
            let mut most = 0;
            for secs in (0..900).step_by(7).map(|t| t as f64 / 10.0).filter(|s| *s < time(there - 1) as f64 / CLOCK) {
                let before = r.src.reads;
                r.jump(secs).unwrap();
                most = most.max(r.src.reads - before);
                let (at, want) = (time(r.next / 100) as f64 / CLOCK, (secs - LEAD_SECS).max(0.0));
                assert!(r.next % 100 == 0 && at <= want, "{secs}: {} is at {at}", r.next);
                assert!(want - at <= NEAR || time((r.next / 100 + 12).min(UNITS)) as f64 / CLOCK > want, "{secs}: {} is at {at}", r.next);
            }
            assert!(most <= reads, "{there}: {most} reads");
        }
    }

    /// A title set that can't be read is told of, one that makes no sense isn't.
    #[test]
    fn an_unreadable_title_set_is_told_of() {
        crate::decode::init();
        // The second title is in a set whose file lies past the end of the image, or holds something else.
        for (tag, data, told) in [("dvdv-cut", vec![], 1), ("dvdv-odd", vec![7; SECTOR], 0)] {
            let d = disc_with(tag, &[(20, &cells(0, 5)), (20, &cells(250, 5))], 1000, &[("VTS_02_0.IFO", 2 * SECTOR as u32, data)]);
            let mut image = std::fs::read(d.path()).unwrap();
            let vmg = image.windows(12).position(|w| w == b"DVDVIDEO-VMG").unwrap();
            image[vmg + SECTOR + 8 + 12 + 6] = 2;
            image.resize(image.len() + if told == 0 { 2 * SECTOR } else { 0 }, 0);
            std::fs::write(d.path(), image).unwrap();
            let disc = open_disc(&d.path()).unwrap();
            assert_eq!((disc.titles.len(), disc.left_out.len()), (1, told), "{:?}", disc.left_out);
            let before = crate::errlog::reported_here();
            assert_eq!(crate::decode::probe_disc(&d.path()).unwrap().len(), 5);
            assert_eq!(crate::errlog::reported_here() - before, told);
        }
    }

    /// The tables' copies are used where the tables are damaged.
    #[test]
    fn copies_of_the_tables() {
        let d = disc("dvdv-tables", &[(20, &cells(0, 5))], 1000);
        let image = std::fs::read(d.path()).unwrap();
        let at = |start: &[u8]| image.windows(12).position(|w| w == start).unwrap();
        let (vmg, vts) = (at(VMG), at(VTS));
        let more = [("VIDEO_TS.BUP", (vts - vmg) as u32, image[vmg..vts].to_vec()), ("VTS_01_0.BUP", 4 * SECTOR as u32, image[vts..vts + 4 * SECTOR].to_vec())];
        let d = disc_with("dvdv-copies", &[(20, &cells(0, 5))], 1000, &more);
        let whole = std::fs::read(d.path()).unwrap();
        for start in [VMG, VTS] {
            let mut image = whole.clone();
            let at = image.windows(12).position(|w| w == start).unwrap();
            image[at..at + SECTOR].fill(0);
            let d = crate::dvda::tests::iso("dvdv-damaged", &image);
            let disc = open_disc(&d.path()).unwrap();
            assert_eq!((disc.titles.len(), disc.left_out.len(), disc.titles[0].duration()), (1, 0, 100.0));
            assert!(more[0].2.starts_with(&video_ts_ifo(&d.path()).unwrap()));
        }
    }

    /// A stream that isn't there is given up long before the end of a large title.
    #[test]
    fn a_missing_stream_is_given_up() {
        let mut c = cells(0, 4);
        c.push((200, 399_999));
        let d = disc("dvdv-missing", &[(20, &c)], 400_000);
        let title = open_disc(&d.path()).unwrap().titles[0].clone();
        let mut r = Reader::new(&d.path(), &title, 1).unwrap();
        let e = (0..500_000).find_map(|_| r.fill().err()).unwrap();
        assert!(e.to_string().contains("isn't on the disc"));
        assert!(r.next < 100_000, "read up to sector {}", r.next);
        assert!(Reader::new(&d.path(), &title, 0).unwrap().lpcm().unwrap().is_some());
    }
}
