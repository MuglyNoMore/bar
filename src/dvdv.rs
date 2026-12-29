//! DVD-Video ISO reader: the titles, chapters and audio streams in the IFO files of VIDEO_TS,
//! and extraction of one audio stream (AC-3, DTS, LPCM or MPEG) from the VOB program stream.
//! Copy-protected (CSS) discs are recognised and refused; nothing is decrypted.
//!
//! Songs are chapters. Their subtrack numbers are 1000000 + title·1000 + stream·100 + chapter,
//! clear of DVD-Audio's (at most 999999): title as the disc numbers it, stream from 0, chapter
//! from 1. Saved tags depend on these numbers: don't change them.

use crate::dvda::{be16, be32, le32, list_dir, read_at, volume};
use crate::vfs::File;
use anyhow::{anyhow, bail, Result};
use ffmpeg_next as ff;
use std::collections::VecDeque;

const SECTOR: usize = 2048;
/// Titles shorter than this are menus, logos and trailers.
const MIN_TITLE_SECS: f64 = 60.0;
/// The first subtrack number of DVD-Video songs.
const BASE: u32 = 1_000_000;
/// How far ahead of a wanted time reading starts, for the decoder to settle and for sound
/// stored a little apart from its picture.
const LEAD_SECS: f64 = 1.0;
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
    /// The FFmpeg decoder for a compressed stream.
    pub fn decoder(self) -> ff::codec::Id {
        match self {
            Coding::Ac3 => ff::codec::Id::AC3,
            Coding::Mpeg => ff::codec::Id::MP2,
            Coding::Lpcm => unreachable!("LPCM has no compressed packets"),
            Coding::Dts => ff::codec::Id::DTS,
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
#[derive(Clone, Debug)]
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

    /// Songs: the chapters, with a stub of under two seconds at the end folded into the one
    /// before, and at most 99 (as for Blu-ray).
    pub fn songs(&self) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = self.chapters.iter().copied().filter(|c| c.1 > 0.0).collect();
        if out.is_empty() {
            return vec![(0.0, self.duration())];
        }
        if out.len() > 1 && out.last().is_some_and(|c| c.1 < 2.0) {
            let last = out.pop().unwrap();
            out.last_mut().unwrap().1 += last.1;
        }
        if out.len() > 99 {
            let tail: f64 = out[98..].iter().map(|c| c.1).sum();
            out.truncate(99);
            out[98].1 = tail;
        }
        out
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

/// The files of VIDEO_TS: (name, start sector, size).
fn video_ts(f: &mut File, path: &str) -> Result<Option<Vec<(String, u32, u32)>>> {
    let pvd = volume(f, path)?;
    let root = list_dir(f, le32(&pvd, 158), le32(&pvd, 166))?;
    let Some(dir) = root.iter().find(|e| e.0 == "VIDEO_TS" && e.3) else { return Ok(None) };
    Ok(Some(list_dir(f, dir.1, dir.2)?.into_iter().map(|e| (e.0, e.1, e.2)).collect()))
}

fn read_ifo(f: &mut File, files: &[(String, u32, u32)], name: &str) -> Result<Ifo> {
    let e = files.iter().find(|e| e.0 == name).ok_or_else(|| anyhow!("no {name}"))?;
    let mut d = read_at(f, e.1 as u64, (e.2 as usize).div_ceil(SECTOR).clamp(1, 4096))?;
    d.truncate(e.2 as usize);
    Ok(Ifo(d))
}

/// The contents of VIDEO_TS/VIDEO_TS.IFO: identifies the disc for its metabase file.
pub fn video_ts_ifo(path: &str) -> Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let files = video_ts(&mut f, path)?.ok_or_else(|| anyhow!("{path}: not a DVD image (no AUDIO_TS or VIDEO_TS)"))?;
    Ok(read_ifo(&mut f, &files, "VIDEO_TS.IFO")?.0)
}

/// Does the image's sound come from its DVD-Video part? Not when it has DVD-Audio titles.
pub fn is_dvd_video(path: &str) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    matches!(video_ts(&mut f, path), Ok(Some(_))) && crate::dvda::open_disc(path).is_err()
}

/// Title sets' IFO files already read, by number.
type Sets = std::collections::HashMap<u8, Option<(Ifo, Vec<(u64, u32)>)>>;

/// A title (its number, title set and number in that) as its IFO describes it: the cells' times
/// are the IFO's own, rounded to a frame, until `timed` reads the real ones.
fn read_title(f: &mut File, files: &[(String, u32, u32)], sets: &mut Sets, (number, set, inner): (u32, u8, usize)) -> Result<Title> {
    let entry = sets.entry(set).or_insert_with(|| {
        let extents: Vec<(u64, u32)> = (1..=9)
            .map_while(|n| files.iter().find(|e| e.0 == format!("VTS_{set:02}_{n}.VOB")))
            .map(|e| (e.1 as u64, e.2.div_ceil(SECTOR as u32)))
            .collect();
        read_ifo(f, files, &format!("VTS_{set:02}_0.IFO")).ok().filter(|d| d.0.starts_with(b"DVDVIDEO-VTS")).map(|d| (d, extents))
    });
    let (d, extents) = entry.as_ref().ok_or_else(|| anyhow!("title set {set} can't be read"))?;
    // The title's chapters, each a program of a program chain.
    let ptt = d.table(0xc8)?;
    if inner == 0 || inner > d.u16(ptt)? {
        bail!("title {number} is damaged");
    }
    let from = d.u32(ptt + 8 + 4 * (inner - 1))? as usize;
    let to = if inner < d.u16(ptt)? { d.u32(ptt + 8 + 4 * inner)? } else { d.u32(ptt + 4)? + 1 } as usize;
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
    let mut t = Title { number, audio, chapters: Vec::new(), cells, set, extents: extents.clone() };
    t.chapters = firsts.iter().map(|&i| (i as f64, 0.0)).collect();
    t.lay_out();
    Ok(t)
}

impl Title {
    /// Put the cells one after another on the timeline, and the chapters with them.
    fn lay_out(&mut self) {
        let mut at = 0.0;
        for c in &mut self.cells {
            c.start = at;
            at += c.len;
        }
    }

    /// Take the cells' real times from their first and last video units, and turn the chapters
    /// from cell numbers into times.
    fn timed(mut self, src: &mut Vobs) -> Result<Title> {
        let mut end: Option<u32> = None;
        for c in &mut self.cells {
            let (first, last) = (src.nav(c.first)?, src.nav(c.last_unit)?);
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
        Ok(self)
    }

    /// The part of the title set's VOBs it plays.
    fn covers(&self) -> Vec<(u32, u32)> {
        self.cells.iter().map(|c| (c.first, c.last)).collect()
    }
}

struct Listing {
    file: File,
    files: Vec<(String, u32, u32)>,
    sets: Sets,
    /// Each title's number, title set and number in that.
    titles: Vec<(u32, u8, usize)>,
}

fn listing(path: &str) -> Result<Listing> {
    let mut file = File::open(path)?;
    let files = video_ts(&mut file, path)?.ok_or_else(|| anyhow!("{path}: not a DVD image (no AUDIO_TS or VIDEO_TS)"))?;
    let vmg = read_ifo(&mut file, &files, "VIDEO_TS.IFO")?;
    let read = || -> Result<Vec<(u32, u8, usize)>> {
        let t = vmg.table(0xc4)?;
        (0..vmg.u16(t)?.min(99)).map(|i| Ok((i as u32 + 1, vmg.u8(t + 8 + 12 * i + 6)? as u8, vmg.u8(t + 8 + 12 * i + 7)?))).collect()
    };
    if !vmg.0.starts_with(b"DVDVIDEO-VMG") {
        bail!("{path}: VIDEO_TS.IFO is damaged");
    }
    let titles = read().map_err(|_| anyhow!("{path}: VIDEO_TS.IFO is damaged"))?;
    Ok(Listing { file, files, sets: Sets::new(), titles })
}

/// The titles worth listing, in the disc's order: at least a minute long, with sound, and
/// playing something no longer title (or as long, with more chapters) already plays.
pub fn open_disc(path: &str) -> Result<Vec<Title>> {
    let mut l = listing(path)?;
    let mut all = Vec::new();
    let mut failed = None;
    for at in l.titles.clone() {
        let Ok(t) = read_title(&mut l.file, &l.files, &mut l.sets, at) else { continue };
        if t.duration() < MIN_TITLE_SECS - 1.0 || t.audio.iter().all(|a| a.number.is_none()) {
            continue;
        }
        let mut src = Vobs::new(File::open(path)?, &t);
        let t = match t.timed(&mut src) {
            Ok(t) => t,
            Err(e) => {
                failed.get_or_insert(e);
                continue;
            }
        };
        if t.duration() >= MIN_TITLE_SECS {
            all.push(t);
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
            seen.extend(t.covers().into_iter().map(|(a, b)| (t.set, a, b)));
        }
        fresh
    });
    all.sort_by_key(|t| t.number);
    if let (true, Some(e)) = (all.is_empty(), failed) {
        return Err(e);
    }
    if all.is_empty() {
        bail!("{path}: no DVD-Video title with sound longer than a minute");
    }
    Ok(all)
}

/// Are the sectors from `a` to `b` of a title set all among those seen?
fn covered(seen: &[(u8, u32, u32)], set: u8, (mut a, b): (u32, u32)) -> bool {
    while let Some(s) = seen.iter().find(|s| s.0 == set && (s.1..=s.2).contains(&a)) {
        if s.2 >= b {
            return true;
        }
        a = s.2 + 1;
    }
    false
}

/// One title, by its number.
pub fn open_title(path: &str, number: u32) -> Result<Title> {
    let mut l = listing(path)?;
    let at = *l.titles.iter().find(|t| t.0 == number).ok_or_else(|| anyhow!("title {number} missing"))?;
    let t = read_title(&mut l.file, &l.files, &mut l.sets, at)?;
    let mut src = Vobs::new(l.file, &t);
    t.timed(&mut src)
}

/// What the navigation pack at the start of each video unit says: its VOB, and the timestamps
/// its picture starts and ends at.
struct Nav {
    vob: u16,
    start: u32,
    end: u32,
}

/// The packets (start code's last byte, whole packet) of one 2048-byte pack.
fn packets(s: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let ok = s.len() >= SECTOR && s[..4] == [0, 0, 1, 0xba];
    let mut i = if ok { 14 + (s[13] & 7) as usize } else { SECTOR };
    std::iter::from_fn(move || {
        if i + 9 >= SECTOR || s[i..i + 3] != [0, 0, 1] {
            return None;
        }
        let at = i;
        i = (i + 6 + be16(s, i + 4)).min(SECTOR);
        Some((s[at + 3], &s[at..i]))
    })
}

fn nav_of(s: &[u8]) -> Option<Nav> {
    let mut times = None;
    for (id, p) in packets(s).filter(|p| p.0 == 0xbf) {
        debug_assert_eq!(id, 0xbf);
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

/// A title set's VOBs, read by sector from their start, some sectors at a time.
struct Vobs {
    file: File,
    extents: Vec<(u64, u32)>,
    held: Vec<u8>,
    held_at: u32,
}

const READ: u32 = 32;

impl Vobs {
    fn new(file: File, t: &Title) -> Self {
        Vobs { file, extents: t.extents.clone(), held: Vec::new(), held_at: 0 }
    }

    fn sector(&mut self, rel: u32, ahead: u32) -> Result<&[u8]> {
        let n = self.held.len() as u32 / SECTOR as u32;
        if !(self.held_at..self.held_at + n).contains(&rel) {
            let mut at = rel;
            let (lsn, left) = self
                .extents
                .iter()
                .find_map(|&(start, count)| {
                    if at < count {
                        return Some((start + at as u64, count - at));
                    }
                    at -= count;
                    None
                })
                .ok_or_else(|| anyhow!("the disc image ends early"))?;
            self.held.clear();
            let want = ahead.clamp(1, left) as usize;
            self.held = match read_at(&mut self.file, lsn, want) {
                // The image may end within what was read ahead.
                Err(_) if want > 1 => read_at(&mut self.file, lsn, 1),
                r => r,
            }
            .map_err(|_| anyhow!("the disc image ends early"))?;
            self.held_at = rel;
        }
        let o = (rel - self.held_at) as usize * SECTOR;
        Ok(&self.held[o..o + SECTOR])
    }

    fn nav(&mut self, rel: u32) -> Result<Option<Nav>> {
        Ok(nav_of(self.sector(rel, 1)?))
    }
}

/// Where the first MPEG audio (layer II) frame in `data` starts: a header, with another one
/// straight after the frame where `data` reaches that far.
fn mpeg_frame(data: &[u8]) -> Option<usize> {
    const KBPS: [usize; 16] = [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0];
    let length = |h: &[u8]| -> Option<usize> {
        let ok = h[0] == 0xff && h[1] & 0xfe == 0xfc;
        let (kbps, rate) = (KBPS[h[2] as usize >> 4], [44100, 48000, 32000, 0][h[2] as usize >> 2 & 3]);
        (ok && kbps > 0 && rate > 0).then(|| 144_000 * kbps / rate + (h[2] as usize >> 1 & 1))
    };
    (0..data.len().saturating_sub(3)).find(|&i| {
        length(&data[i..i + 4]).is_some_and(|n| match data.get(i + n..i + n + 4) {
            Some(next) => length(next).is_some(),
            None => true,
        })
    })
}

/// Cuts a stream into the frames its decoder takes, with FFmpeg's parser.
struct Parser {
    p: *mut ff::ffi::AVCodecParserContext,
    ctx: *mut ff::ffi::AVCodecContext,
}
unsafe impl Send for Parser {}

impl Parser {
    fn new(id: ff::codec::Id) -> Result<Self> {
        unsafe {
            let raw: ff::ffi::AVCodecID = id.into();
            let p = ff::ffi::av_parser_init(raw as _);
            if p.is_null() {
                bail!("FFmpeg lacks a parser for {}", id.name());
            }
            Ok(Parser { p, ctx: ff::ffi::avcodec_alloc_context3(std::ptr::null()) }).map(|s| {
                (*s.ctx).codec_id = raw;
                s
            })
        }
    }

    /// Feed `data`, whose first frame to start in it is at `pts`; whole frames go to `out`.
    /// Empty data flushes the last one.
    fn feed(&mut self, data: &[u8], mut pts: Option<i64>, out: &mut VecDeque<Packet>) {
        // The parser may read past the end of what it is given.
        let mut padded = data.to_vec();
        padded.resize(data.len() + ff::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize, 0);
        let mut at = 0;
        loop {
            let (mut frame, mut size) = (std::ptr::null_mut(), 0);
            let used = unsafe {
                let none = ff::ffi::AV_NOPTS_VALUE;
                ff::ffi::av_parser_parse2(self.p, self.ctx, &mut frame, &mut size, padded.as_ptr().add(at), (data.len() - at) as i32, pts.take().unwrap_or(none), none, 0)
            };
            if used < 0 {
                return;
            }
            at += used as usize;
            if size > 0 {
                let (data, pts) = unsafe { (std::slice::from_raw_parts(frame, size as usize).to_vec(), (*self.p).pts) };
                out.push_back(Packet { data, pts: (pts != ff::ffi::AV_NOPTS_VALUE).then_some(pts) });
            }
            if at >= data.len() || (used == 0 && size == 0) {
                return;
            }
        }
    }
}

impl Drop for Parser {
    fn drop(&mut self) {
        unsafe {
            ff::ffi::av_parser_close(self.p);
            ff::ffi::avcodec_free_context(&mut self.ctx);
        }
    }
}

/// A frame for the decoder, and its place on the title's timeline in 1/90000 s.
pub struct Packet {
    pub data: Vec<u8>,
    pub pts: Option<i64>,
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
    fn group(self) -> usize {
        let ch = self.channels as usize;
        match self.bits {
            16 => 2 * ch,
            20 => 5 * ch,
            _ => 6 * ch,
        }
    }

    /// How many bytes into `raw` a group starts, judged by the sound: read out of step, samples
    /// jump about wildly.
    fn find_group(self, raw: &[u8]) -> usize {
        let (g, ch) = (self.group(), self.channels as usize);
        let width = if self.bits == 16 { 2 } else { 3 };
        let roughness = |skip: usize| -> i64 {
            let pcm = self.unpack(&raw[skip..skip + (raw.len() - skip) / g * g]);
            let v: Vec<i64> = pcm.chunks_exact(width).map(|s| i16::from_be_bytes([s[0], s[1]]) as i64).collect();
            let n = (raw.len() - g) / g * g / g * if self.bits == 16 { ch } else { 2 * ch };
            (ch..n.min(v.len())).map(|i| (v[i] - v[i - ch]).abs()).sum()
        };
        (0..g).min_by_key(|&k| (roughness(k), k)).unwrap_or(0)
    }

    /// Whole groups as plain big-endian samples of 16 bits, or 24 for 20 and 24. Those are
    /// stored as the upper 16 bits of two samples of every channel, then all their lower bits.
    fn unpack(self, raw: &[u8]) -> Vec<u8> {
        if self.bits == 16 {
            return raw.to_vec();
        }
        let n = 2 * self.channels as usize;
        let mut out = Vec::with_capacity(raw.len() * 6 / 5);
        for g in raw.chunks_exact(self.group()) {
            let (high, low) = g.split_at(2 * n);
            for k in 0..n {
                let l = if self.bits == 24 { low[k] } else if k % 2 == 0 { low[k / 2] & 0xf0 } else { low[k / 2] << 4 };
                out.extend_from_slice(&[high[2 * k], high[2 * k + 1], l]);
            }
        }
        out
    }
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

/// Yields decoder packets of one audio stream, from a time on to the end of the title.
pub struct Reader {
    src: Vobs,
    title: Title,
    coding: Coding,
    /// The id of its packs: 0x80 AC-3, 0x88 DTS, 0xa0 LPCM (in private stream 1), 0xc0 MPEG.
    id: u8,
    parser: Option<Parser>,
    cell: usize,
    next: u32,
    /// Within a unit of the cell's own VOB (not another angle's).
    ours: bool,
    out: VecDeque<Packet>,
    /// LPCM: its form, and what was read but not given out yet (part of a group, usually).
    lpcm: Option<Lpcm>,
    pcm: Vec<u8>,
    step: Step,
    /// Where the song ends (1/90000 s): nothing from there on is given out.
    end: i64,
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
            src: Vobs::new(File::open(path)?, title),
            title: title.clone(),
            coding: a.coding,
            id: base + n,
            parser: None,
            cell: 0,
            next: title.cells[0].first,
            ours: true,
            out: VecDeque::new(),
            lpcm: None,
            pcm: Vec::new(),
            step: Step::Out { at_start: true },
            end: i64::MAX,
            done: false,
            found: false,
            read: 0,
        })
    }

    /// Read no further than `secs`.
    pub fn until(&mut self, secs: f64) {
        self.end = (secs * CLOCK).round() as i64;
    }

    /// The form of the uncompressed sound, once some was read; None for other kinds.
    pub fn lpcm(&mut self) -> Result<Option<Lpcm>> {
        while self.coding == Coding::Lpcm && self.lpcm.is_none() && !self.done {
            self.fill()?;
        }
        Ok(self.lpcm)
    }

    /// Read from a little before `secs` on the title's timeline.
    pub fn jump(&mut self, secs: f64) -> Result<()> {
        self.out.clear();
        self.parser = None;
        self.pcm.clear();
        self.done = false;
        self.read = 0;
        let cells = &self.title.cells;
        let mut i = cells.iter().rposition(|c| c.start <= secs + 0.0001).unwrap_or(0);
        let want = (secs - LEAD_SECS).max(0.0);
        // Into the cells before, but not over a break: the sound of one side isn't the other's.
        while i > 0 && cells[i].joined && cells[i].start > want {
            i -= 1;
        }
        let c = cells[i].clone();
        // The last video unit that starts by then, to within a couple of megabytes.
        let (mut lo, mut hi) = (c.first, c.last);
        while want > c.start && hi - lo > 1024 {
            let mid = lo + (hi - lo) / 2;
            let mut at = mid;
            let unit = loop {
                if at >= hi {
                    break None;
                }
                match nav_of(self.src.sector(at, READ)?) {
                    Some(n) if n.vob == c.vob => break Some(n),
                    _ => at += 1,
                }
            };
            match unit {
                Some(n) if c.start + (n.start as f64 - c.ptm as f64) / CLOCK <= want => lo = at,
                _ => hi = mid,
            }
        }
        self.step = Step::Out { at_start: lo == c.first && !c.joined };
        (self.cell, self.next, self.ours) = (i, lo, true);
        Ok(())
    }

    /// Read one more sector.
    fn fill(&mut self) -> Result<()> {
        if !self.found && self.read >= MISSING {
            self.done = true;
            bail!("the audio stream isn't on the disc");
        }
        let Some(c) = self.title.cells.get(self.cell).cloned() else {
            if let Some(mut p) = self.parser.take() {
                p.feed(&[], None, &mut self.out);
            }
            self.end_pcm();
            self.done = true;
            if !self.found {
                bail!("the audio stream isn't on the disc");
            }
            return Ok(());
        };
        if self.next > c.last {
            self.cell += 1;
            let mut flush = false;
            if let Some(n) = self.title.cells.get(self.cell) {
                if !n.joined {
                    // What was begun before the break ends there.
                    if let Some(mut p) = self.parser.take() {
                        p.feed(&[], None, &mut self.out);
                    }
                    flush = true;
                }
                (self.next, self.ours) = (n.first, true);
            }
            if flush {
                self.end_pcm();
                self.step = Step::Out { at_start: true };
            }
            return Ok(());
        }
        let s = &self.src.sector(self.next, READ.min(c.last - self.next + 1))?.to_vec()[..];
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
            let stamp = (p[7] & 0x80 != 0 && p.len() >= 14).then(|| {
                let b = &p[9..14];
                ((b[0] as i64 >> 1) & 7) << 30 | (b[1] as i64) << 22 | (b[2] as i64 >> 1) << 15 | (b[3] as i64) << 7 | b[4] as i64 >> 1
            });
            let pts = stamp.map(|t| (c.start * CLOCK).round() as i64 + t - c.ptm as i64);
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
                // Three bytes describe the samples. The pointer names the frame the timestamp
                // is of, counted from its own last byte: 4 is straight after those three.
                if data.len() < 4 {
                    continue;
                }
                let form = Lpcm::from(data[1]);
                if self.lpcm != Some(form) {
                    self.end_pcm();
                    self.lpcm = Some(form);
                    self.step = Step::Out { at_start: matches!(self.step, Step::Out { at_start: true }) };
                }
                if let Step::In = self.step {
                    // Begun in the pack before, maybe: its place follows from what came ahead.
                    self.pcm.extend_from_slice(&data[3..]);
                    self.give_pcm(form, None);
                    continue;
                }
                let from = pointer.saturating_sub(1);
                if let Step::Out { at_start } = self.step {
                    if from < 3 || from >= data.len() {
                        continue;
                    }
                    self.step = Step::Looking { packs: 0, split: false, at_start, pts };
                }
                let Step::Looking { packs, split, at_start, pts } = &mut self.step else { continue };
                self.pcm.extend_from_slice(&data[if *packs == 0 { from } else { 3 }..]);
                *packs += 1;
                *split |= (data.len() - 3) % form.group() != 0;
                if *packs >= LOOK_PACKS {
                    let (search, pts) = (*split && !*at_start, *pts);
                    self.settle(form, search, pts);
                }
                continue;
            }
            if self.parser.is_none() {
                // Start on a frame: the first to begin here is the one the timestamp is of.
                let from = if private { pointer.checked_sub(1) } else { mpeg_frame(data) };
                let Some(from) = from.filter(|f| *f < data.len() && pts.is_some()) else { continue };
                let mut parser = Parser::new(self.coding.decoder())?;
                parser.feed(&data[from..], pts, &mut self.out);
                self.parser = Some(parser);
            } else if let Some(parser) = &mut self.parser {
                parser.feed(data, pts, &mut self.out);
            }
        }
        Ok(())
    }

    /// Give out the whole groups read so far.
    fn give_pcm(&mut self, form: Lpcm, pts: Option<i64>) {
        let whole = self.pcm.len() / form.group() * form.group();
        if whole > 0 {
            self.out.push_back(Packet { data: form.unpack(&self.pcm[..whole]), pts });
            self.pcm.drain(..whole);
        }
    }

    /// The first packs are in: find where a group starts (`search`), and go on from there.
    fn settle(&mut self, form: Lpcm, search: bool, pts: Option<i64>) {
        // Silence looks the same wherever a group starts: look again further on.
        let silent = self.pcm.iter().all(|b| *b == 0);
        if search && !silent {
            let skip = form.find_group(&self.pcm);
            self.pcm.drain(..skip);
        }
        self.give_pcm(form, pts);
        self.step = if search && silent { Step::Looking { packs: 1, split: true, at_start: false, pts: None } } else { Step::In };
    }

    /// No more LPCM follows on from what was read.
    fn end_pcm(&mut self) {
        if let (Some(form), Step::Looking { split, at_start, pts, .. }) = (self.lpcm, &self.step) {
            let (search, pts) = (*split && !*at_start, *pts);
            self.settle(form, search, pts);
        }
        self.pcm.clear();
    }

    pub fn next(&mut self) -> Result<Option<Packet>> {
        loop {
            if let Some(p) = self.out.pop_front() {
                if p.pts.is_some_and(|t| t >= self.end) {
                    self.out.clear();
                    self.done = true;
                    return Ok(None);
                }
                return Ok(Some(p));
            }
            if self.done {
                return Ok(None);
            }
            self.fill()?;
        }
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!((f.bits, f.rate, f.channels, f.group()), (24, 48000, 2, 12));
        assert_eq!(f.unpack(&raw), [0x11, 0x12, 0x13, 0x21, 0x22, 0x23, 0x31, 0x32, 0x33, 0x41, 0x42, 0x43]);
        let f = Lpcm::from(0x51);
        assert_eq!((f.bits, f.rate, f.group()), (20, 96000, 10));
        assert_eq!(f.unpack(&raw[..10]), [0x11, 0x12, 0x10, 0x21, 0x22, 0x30, 0x31, 0x32, 0x20, 0x41, 0x42, 0x30]);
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
            assert_eq!(f.find_group(&raw[cut..]), (12 - cut) % 12, "{cut}");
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

    /// A disc of one title set. Each title: its chapters' length in seconds, and their cells' sectors. All
    /// name an LPCM stream and an AC-3 one, which isn't there. `vob`: how many sectors there are.
    fn disc(tag: &str, titles: &[(u8, &[(u32, u32)])], vob: u32) -> crate::dvda::tests::Temp {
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
                put(&mut vts, e + 4, &[0, 0, secs / 10 << 4 | secs % 10, 0x40]);
                put(&mut vts, e + 8, &first.to_be_bytes());
                put(&mut vts, e + 16, &first.to_be_bytes());
                put(&mut vts, e + 20, &last.to_be_bytes());
                put(&mut vts, pgc + 0x300 + 4 * j, &[0, 1, 0, j as u8 + 1]);
            }
        }
        put(&mut vts, ptt + 4, &(mark as u32 - 1).to_be_bytes());
        let sound: Vec<u8> = (0..1000).flat_map(|n| lpcm_pack(n % 50)).collect();
        let files = [("VIDEO_TS.IFO", vmg.len() as u32, vmg), ("VTS_01_0.IFO", vts.len() as u32, vts), ("VTS_01_1.VOB", vob * SECTOR as u32, sound)];
        let d = crate::dvda::tests::Temp::new(tag, &crate::dvda::tests::image_with("VIDEO_TS", &files));
        // What comes after the sound is empty, and takes no room on the disk.
        let f = std::fs::File::options().write(true).open(d.path()).unwrap();
        f.set_len(f.metadata().unwrap().len() + (vob as u64).saturating_sub(1000) * SECTOR as u64).unwrap();
        d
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
        let titles = open_disc(&d.path()).unwrap();
        assert_eq!(titles.iter().map(|t| t.number).collect::<Vec<_>>(), [2]);
        let d = disc("dvdv-worse", &[(90, &bad)], 1000);
        assert!(open_disc(&d.path()).unwrap_err().to_string().contains("ends early"));
    }

    /// A stream that isn't there is given up long before the end of a large title.
    #[test]
    fn a_missing_stream_is_given_up() {
        let mut c = cells(0, 4);
        c.push((200, 399_999));
        let d = disc("dvdv-missing", &[(20, &c)], 400_000);
        let title = open_disc(&d.path()).unwrap().remove(0);
        let mut r = Reader::new(&d.path(), &title, 1).unwrap();
        let e = (0..500_000).find_map(|_| r.fill().err()).unwrap();
        assert!(e.to_string().contains("isn't on the disc"));
        assert!(r.next < 100_000, "read up to sector {}", r.next);
        assert!(Reader::new(&d.path(), &title, 0).unwrap().lpcm().unwrap().is_some());
    }
}
