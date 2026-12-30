//! What discs have in common. DVD-Audio and DVD-Video: sectors read ahead, the ISO 9660 folders, packs and uncompressed
//! sound; Blu-ray too: timestamps and songs. And which kind of disc an image is.

use crate::vfs::File;
use anyhow::{anyhow, bail, Result};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::sync::Mutex;

pub(crate) const SECTOR: usize = 2048;

pub(crate) fn be16(d: &[u8], o: usize) -> usize {
    u16::from_be_bytes([d[o], d[o + 1]]) as usize
}
pub(crate) fn be32(d: &[u8], o: usize) -> u32 {
    u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn le32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

/// Sectors read at a time: few after going to another place, then twice as many each time. From a share 1 MB at a
/// time comes four times as fast as 64 KB.
const FEW: usize = 32;
const MOST: usize = 512;

/// An image's sectors, read ahead into one buffer and lent from there.
pub(crate) struct Sectors {
    file: File,
    buf: Vec<u8>,
    /// The first sector `buf` holds, and how many.
    at: u64,
    held: usize,
    step: usize,
    /// How often it was read from.
    #[cfg(test)]
    pub reads: usize,
}

impl Sectors {
    pub fn open(path: &str) -> Result<Self> {
        Ok(Sectors {
            file: File::open(path)?,
            buf: Vec::new(),
            at: 0,
            held: 0,
            step: 0,
            #[cfg(test)]
            reads: 0,
        })
    }

    /// Sector `lsn`, of which up to `most` may be read from there on.
    pub fn get(&mut self, lsn: u64, most: u64) -> Result<&[u8; SECTOR]> {
        if lsn.wrapping_sub(self.at) >= self.held as u64 {
            let on = self.held > 0 && lsn == self.at + self.held as u64;
            self.step = if on { (2 * self.step).min(MOST) } else { FEW };
            self.load(lsn, most.clamp(1, self.step as u64) as usize)?;
        }
        Ok(&self.buf.as_chunks().0[(lsn - self.at) as usize])
    }

    /// Hold sector `lsn` and as many of those after it as are wanted, if they can be read.
    pub fn prepare(&mut self, lsn: u64, count: usize) {
        if lsn < self.at || lsn + count as u64 > self.at + self.held as u64 {
            self.step = count;
            let _ = self.load(lsn, count);
        }
    }

    fn load(&mut self, lsn: u64, count: usize) -> Result<()> {
        let want = count * SECTOR;
        if self.buf.len() < want {
            self.buf.resize(want, 0);
        }
        (self.at, self.held) = (lsn, 0);
        #[cfg(test)]
        {
            self.reads += 1;
        }
        let from = SeekFrom::Start(lsn.saturating_mul(SECTOR as u64));
        self.file.seek(from)?;
        self.held = crate::vfs::read_most(&mut self.file, &mut self.buf[..want]) / SECTOR;
        if self.held == 0 {
            // An error may belong to a later sector (a bad spot, the end of the image): only a sector that can't be
            // read alone fails.
            self.step = 1;
            self.file.seek(from)?;
            self.file.read_exact(&mut self.buf[..SECTOR])?;
            self.held = 1;
        }
        Ok(())
    }

    pub fn read(&mut self, lsn: u64, sectors: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(sectors * SECTOR);
        for i in 0..sectors as u64 {
            out.extend_from_slice(self.get(lsn + i, sectors as u64 - i)?);
        }
        Ok(out)
    }

    /// The root folder of an ISO 9660 image.
    pub fn root(&mut self, path: &str) -> Result<Vec<Entry>> {
        let size = self.file.len()?;
        if size >= 17 * SECTOR as u64 {
            let pvd = self.read(16, 1)?;
            if &pvd[1..6] == b"CD001" {
                return self.folder(le32(&pvd, 158) as u64, le32(&pvd, 166) as usize);
            }
        }
        if self.blank(size)? {
            bail!("{path}: the file is empty{}", if size > 0 { " (it holds only zeros, as after a download or copy that failed)" } else { "" });
        }
        bail!("{path}: no ISO 9660 filesystem")
    }

    /// Are there only zeros in a file, by samples from all over it?
    fn blank(&mut self, size: u64) -> Result<bool> {
        const SAMPLES: u64 = 64;
        let mut buf = Vec::new();
        for i in 0..SAMPLES {
            self.file.seek(SeekFrom::Start((size as u128 * i as u128 / SAMPLES as u128) as u64))?;
            buf.clear();
            (&mut self.file).take(SECTOR as u64).read_to_end(&mut buf)?;
            if buf.iter().any(|&b| b != 0) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// What a folder holds. A file may be in several parts, each with a record of its own: images made of files of
    /// 1 GB have the last sector of each apart.
    fn folder(&mut self, first: u64, size: usize) -> Result<Vec<Entry>> {
        // The folders of a disc lie together.
        self.prepare(first, FEW);
        let d = self.read(first, size.div_ceil(SECTOR).clamp(1, 64))?;
        let (mut o, mut out) = (0, Vec::<Entry>::new());
        let mut more = false;
        while o + 34 <= d.len() {
            let len = d[o] as usize;
            if len == 0 {
                o = (o / SECTOR + 1) * SECTOR;
                continue;
            }
            let nlen = d[o + 32] as usize;
            if o + 33 + nlen > d.len() {
                break;
            }
            let name: String = d[o + 33..o + 33 + nlen].iter().map(|b| *b as char).collect();
            let name = name.split(';').next().unwrap_or("").trim_end_matches('.').to_ascii_uppercase();
            let (first, size, flags) = (le32(&d, o + 2) as u64, le32(&d, o + 10), d[o + 25]);
            let part = (first, size.div_ceil(SECTOR as u32));
            match out.last_mut().filter(|e| more && e.name == name) {
                Some(e) => {
                    e.size += size as u64;
                    join(&mut e.parts, part);
                }
                None if nlen > 1 || d[o + 33] > 1 => out.push(Entry { name, folder: flags & 2 != 0, size: size as u64, parts: vec![part] }),
                None => {}
            }
            more = flags & 0x80 != 0;
            o += len;
        }
        Ok(out)
    }

    /// The files of one of the root's folders. None: it isn't there.
    pub fn files(&mut self, root: &[Entry], name: &str) -> Result<Option<Vec<Entry>>> {
        let Some(e) = root.iter().find(|e| e.folder && e.name == name) else { return Ok(None) };
        self.folder(e.parts[0].0, e.size as usize).map(Some)
    }

    /// What another folder holds.
    pub fn inside(&mut self, folder: &Entry) -> Result<Vec<Entry>> {
        self.folder(folder.parts[0].0, folder.size as usize)
    }

    /// A file with tables, `<name>.IFO`, or its copy `<name>.BUP` where that can't be read or doesn't begin with `start`. At most `most`
    /// sectors of it: damaged discs may name any size. None: there is neither.
    pub fn table(&mut self, files: &[Entry], name: &str, start: &[u8], most: usize) -> Result<Option<Vec<u8>>> {
        let mut first = None;
        for kind in [".IFO", ".BUP"] {
            let Some(e) = files.iter().find(|e| e.name.strip_suffix(kind) == Some(name)) else { continue };
            let mut read = self.read(e.parts[0].0, (e.size.min(1 << 30) as usize).div_ceil(SECTOR).clamp(1, most));
            if let Ok(d) = &mut read {
                d.truncate(e.size as usize);
                if d.starts_with(start) {
                    return read.map(Some);
                }
            }
            first = first.or(Some(read));
        }
        first.transpose()
    }
}

/// A file or folder of an ISO 9660 image, its name in capitals.
pub(crate) struct Entry {
    pub name: String,
    pub folder: bool,
    pub size: u64,
    /// Where it lies: first sectors, and how many from each on.
    pub parts: Vec<(u64, u32)>,
}

/// Add sectors to a list of them: those that follow on make one stretch.
fn join(parts: &mut Vec<(u64, u32)>, (first, count): (u64, u32)) {
    match parts.last_mut() {
        Some(p) if p.0 + p.1 as u64 == first && p.1.checked_add(count).is_some() => p.1 += count,
        _ => parts.push((first, count)),
    }
}

/// Where the sound files `<name>1` to `<name>9` lie, up to the first that is missing: what comes after it can't be placed.
pub(crate) fn extents(files: &[Entry], name: &str, ext: &str) -> Vec<(u64, u32)> {
    let mut out = Vec::new();
    for e in (1..=9).map_while(|n| files.iter().find(|e| e.name == format!("{name}{n}.{ext}"))) {
        e.parts.iter().for_each(|p| join(&mut out, *p));
    }
    out
}

/// The place on the disc of sector `rel` of some extents, and how many follow it there, itself included.
pub(crate) fn place(extents: &[(u64, u32)], mut rel: u32) -> Option<(u64, u64)> {
    for &(first, count) in extents {
        if rel < count {
            return Some((first + rel as u64, (count - rel) as u64));
        }
        rel -= count;
    }
    None
}

/// The packets of a pack: the kind of stream, and the whole packet.
pub(crate) fn packets(s: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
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

/// The time in a PES packet's header, in 1/90000 s, where it has one.
pub(crate) fn pts(p: &[u8]) -> Option<i64> {
    let b = p.get(9..14).filter(|_| p[7] & 0x80 != 0)?;
    Some((b[0] as i64 >> 1 & 7) << 30 | (b[1] as i64) << 22 | (b[2] as i64 >> 1) << 15 | (b[3] as i64) << 7 | b[4] as i64 >> 1)
}

/// Songs of a title that is `duration` seconds long: its chapters (start and length), with a stub of under two seconds at the
/// end folded into the one before. A title without chapters is one song. At most 99, as there are numbers for.
pub(crate) fn songs(chapters: &[(f64, f64)], duration: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = chapters.iter().copied().filter(|c| c.1 > 0.0).collect();
    if out.is_empty() {
        return vec![(0.0, duration)];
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

type Stamp = (u64, Option<std::time::SystemTime>);

/// What was read of some files lately, good while a file's size and date stay the same.
pub(crate) struct Lately<T>(Mutex<VecDeque<(String, Stamp, T)>>);

impl<T: Clone> Lately<T> {
    const MOST: usize = 64;

    pub const fn new() -> Self {
        Lately(Mutex::new(VecDeque::new()))
    }

    /// What is held for `key`, else what `read` makes, which is held if that says so.
    pub fn get(&self, key: &str, path: &str, read: impl FnOnce() -> Result<(T, bool)>) -> Result<T> {
        let stamp = crate::vfs::stamp(path);
        if let Some((_, _, v)) = self.0.lock().unwrap().iter().find(|(k, s, _)| k == key && Some(*s) == stamp) {
            return Ok(v.clone());
        }
        let (v, keep) = read()?;
        if let Some(stamp) = stamp.filter(|_| keep) {
            let mut all = self.0.lock().unwrap();
            all.retain(|(k, ..)| k != key);
            if all.len() >= Self::MOST {
                all.pop_front();
            }
            all.push_back((key.to_string(), stamp, v.clone()));
        }
        Ok(v)
    }

    pub fn forget(&self, key: &str) {
        self.0.lock().unwrap().retain(|(k, ..)| k != key);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Sacd,
    Bluray,
    /// DVD-Audio with titles that can be played. Such a disc may have a DVD-Video part too, which isn't used.
    Audio,
    Video,
}

/// Which kind of disc an ISO image is. An error where it is none of them or can't be read.
pub fn kind(path: &str) -> Result<Kind> {
    static KINDS: Lately<Kind> = Lately::new();
    KINDS.get(path, path, || Ok((find_kind(path)?, true)))
}

fn find_kind(path: &str) -> Result<Kind> {
    let mut src = Sectors::open(path)?;
    // An SACD's master TOC and its copies.
    src.prepare(510, 26);
    let is_toc = |at: u64| src.get(at / SECTOR as u64, 4).is_ok_and(|s| s[at as usize % SECTOR..].starts_with(b"SACDMTOC"));
    if crate::sacd::find_toc(is_toc).is_some() {
        return Ok(Kind::Sacd);
    }
    let root = src.root(path);
    let has = |name: &str| root.iter().flatten().any(|e| e.folder && e.name == name);
    let (audio, video) = (has("AUDIO_TS"), has("VIDEO_TS"));
    if (has("BDMV") || !audio && !video) && crate::bluray::is_bluray(path) {
        return Ok(Kind::Bluray);
    }
    let root = root?;
    if audio {
        match crate::dvda::disc_of(path, &mut src, &root) {
            Ok(disc) if !disc.titles.is_empty() => return Ok(Kind::Audio),
            // It has some, but they can't be read (now): the DVD-Video part isn't meant.
            Ok(disc) => {
                if let Some(why) = disc.left_out.first() {
                    bail!("{path}: {why}");
                }
            }
            // The folder lies past the end of the image: there is nothing of it.
            Err(e) if video && e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == ErrorKind::UnexpectedEof) => {}
            Err(e) => return Err(e),
        }
    }
    if video { Ok(Kind::Video) } else { Err(anyhow!("{path}: not a DVD image (no AUDIO_TS or VIDEO_TS)")) }
}

/// Uncompressed sound as DVDs store it, turned into interleaved, left-justified samples.
///
/// 20 and 24 bits come in units of two frames: the upper 16 bits of all their samples, then the lower 8, or 4 with two in a
/// byte. DVD-Audio also does so with 16 bits, and may have its channels in two groups: a unit then
/// holds the second group's part and after it the first's. Blu-rays have whole samples one after the other.
pub(crate) struct Lpcm {
    /// Bytes and samples of a unit.
    pub unit: usize,
    samples: usize,
    /// Where each sample's bytes lie in a unit.
    places: Vec<Place>,
    #[cfg(target_arch = "x86_64")]
    fast: Option<x86::Plan>,
}

/// The upper byte (the middle one follows it) and the lowest, which is moved up by `shift` and masked.
#[derive(Clone, Copy, Default)]
struct Place {
    high: u8,
    low: u8,
    shift: u8,
    mask: u8,
}

impl Lpcm {
    /// So many frames to a unit, with their channels in the first group and the second.
    pub fn new(bits: u8, frames: usize, first: usize, second: usize) -> Self {
        let channels = first + second;
        let mut places = vec![Place::default(); frames * channels];
        let mut at = 0;
        for (n, base) in [(second, first), (first, 0)] {
            let lows = at + 2 * frames * n;
            for k in 0..frames * n {
                let place = &mut places[k / n * channels + base + k % n];
                place.high = (at + 2 * k) as u8;
                (place.low, place.shift, place.mask) = match bits {
                    16 => (0, 0, 0),
                    20 => ((lows + k / 2) as u8, if k % 2 == 0 { 0 } else { 4 }, 0xf0),
                    _ => ((lows + k) as u8, 0, 0xff),
                };
            }
            at = lows
                + match bits {
                    16 => 0,
                    20 => frames * n / 2,
                    _ => frames * n,
                };
        }
        Self::made(places, at)
    }

    /// A Blu-ray's: a unit is a frame of `stored` samples, of which `order` says which channel's each is. What it doesn't name isn't heard.
    pub fn whole(bits: u16, stored: usize, order: &[usize]) -> Self {
        let width = if bits == 16 { 2 } else { 3 };
        let mut places = vec![Place::default(); order.len()];
        for (i, &channel) in order.iter().enumerate() {
            let high = (i * width) as u8;
            places[channel] = if width == 2 { Place { high, ..Place::default() } } else { Place { high, low: high + 2, shift: 0, mask: 0xff } };
        }
        Self::made(places, stored * width)
    }

    fn made(places: Vec<Place>, unit: usize) -> Self {
        Lpcm {
            unit,
            samples: places.len(),
            #[cfg(target_arch = "x86_64")]
            fast: is_x86_feature_detected!("avx2").then(|| x86::Plan::new(&places, unit)),
            places,
        }
    }

    /// Add the whole units in `raw` to `out`, and say how many bytes they take.
    pub fn unpack(&self, raw: &[u8], out: &mut Vec<i32>) -> usize {
        let units = raw.len() / self.unit;
        let raw = &raw[..units * self.unit];
        let begin = out.len();
        out.resize(begin + units * self.samples, 0);
        let out = &mut out[begin..];
        #[cfg(target_arch = "x86_64")]
        let done = self.fast.as_ref().map_or(0, |f| f.run(raw, out));
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        self.plain(&raw[done * self.unit..], &mut out[done * self.samples..]);
        raw.len()
    }

    /// The same for sound that comes in pieces: what `data` completes. The beginning of a unit that is left is `held` for the next.
    pub fn go_on(&self, held: &mut Vec<u8>, data: &[u8], out: &mut Vec<i32>) {
        let mut data = data;
        if !held.is_empty() {
            let (end, next) = data.split_at(data.len().min(self.unit.saturating_sub(held.len())));
            held.extend_from_slice(end);
            let used = self.unpack(held, out);
            held.drain(..used);
            data = next;
        }
        let used = self.unpack(data, out);
        held.extend_from_slice(&data[used..]);
    }

    fn plain(&self, raw: &[u8], out: &mut [i32]) {
        for (unit, out) in raw.chunks_exact(self.unit).zip(out.chunks_exact_mut(self.samples)) {
            for (out, p) in out.iter_mut().zip(&self.places) {
                let high = p.high as usize;
                *out = i32::from_be_bytes([unit[high], unit[high + 1], unit[p.low as usize] << p.shift & p.mask, 0]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Place;
    use std::arch::x86_64::*;

    /// Bytes picked out of the 16 from `at` on, for four samples.
    #[derive(Clone, Copy)]
    struct Pick {
        at: usize,
        bytes: [i8; 16],
    }

    const NOTHING: Pick = Pick { at: 0, bytes: [-1; 16] };

    /// How a step, the units that fill whole vectors, is put together: each four samples from up to four
    /// places. Two steps are done at once.
    pub(super) struct Plan {
        /// Units and bytes of a step.
        units: usize,
        step: usize,
        picks: Vec<[Pick; 4]>,
        /// Which bits of each four samples stay where they are, and which come from 4 below: 20 bits.
        nibbles: Vec<[[i32; 4]; 2]>,
        run: unsafe fn(&Plan, &[u8], &mut [i32], usize),
    }

    impl Plan {
        pub fn new(places: &[Place], unit: usize) -> Self {
            let units = match places.len() % 4 {
                0 => 1,
                2 => 2,
                _ => 4,
            };
            let all: Vec<(usize, Place)> = (0..units).flat_map(|u| places.iter().map(move |p| (u * unit, *p))).collect();
            let step = units * unit;
            let (mut picks, mut nibbles, mut most) = (Vec::new(), Vec::new(), 0);
            for four in all.as_chunks::<4>().0 {
                // From where in the step to where in the vector.
                let mut moves: Vec<(usize, usize)> = Vec::new();
                for (i, (base, p)) in four.iter().enumerate() {
                    moves.extend([(base + p.high as usize, 4 * i + 3), (base + p.high as usize + 1, 4 * i + 2)]);
                    if p.mask != 0 {
                        moves.push((base + p.low as usize, 4 * i + 1));
                    }
                }
                moves.sort();
                let mut from = [NOTHING; 4];
                let mut n = 0;
                while let Some(&(first, _)) = moves.first() {
                    from[n].at = first;
                    moves.retain(|&(at, to)| {
                        let here = at - first < 16;
                        if here {
                            from[n].bytes[to] = (at - first) as i8;
                        }
                        !here
                    });
                    n += 1;
                }
                most = most.max(n);
                picks.push(from);
                nibbles.push([four.map(|(_, p)| if p.shift == 0 { !0xfff } else { !0xffff }), four.map(|(_, p)| if p.shift == 0 { 0 } else { 0xf000 })]);
            }
            macro_rules! choose {
                ($($n:literal)*) => {
                    match (picks.len(), most, places[0].mask) {
                        $(($n, _, 0xf0) => run::<$n, 4, true>,
                        ($n, 1, _) => run::<$n, 1, false>,
                        ($n, 2, _) => run::<$n, 2, false>,
                        ($n, 3, _) => run::<$n, 3, false>,
                        ($n, _, _) => run::<$n, 4, false>,)*
                        _ => unreachable!("up to 8 channels"),
                    }
                };
            }
            Plan { units, step, run: choose!(1 2 3 4 5 7), picks, nibbles }
        }

        /// How many units were done: all but some of the last.
        pub fn run(&self, raw: &[u8], out: &mut [i32]) -> usize {
            // A pick may reach past its step by less than 16 bytes.
            let pairs = raw.len().saturating_sub(16) / (2 * self.step);
            assert!(out.len() >= pairs * 2 * 4 * self.picks.len());
            // SAFETY: made only where there is AVX2; there is room for what is read and written.
            unsafe { (self.run)(self, raw, out, pairs) };
            pairs * 2 * self.units
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn run<const FOURS: usize, const PICKS: usize, const NIBBLES: bool>(plan: &Plan, raw: &[u8], out: &mut [i32], pairs: usize) {
        let mut picks = [[(0, _mm256_setzero_si256()); PICKS]; FOURS];
        let mut keep = [[_mm256_setzero_si256(); 2]; FOURS];
        for i in 0..FOURS {
            for (to, from) in picks[i].iter_mut().zip(&plan.picks[i]) {
                *to = (from.at, _mm256_broadcastsi128_si256(_mm_loadu_si128(from.bytes.as_ptr().cast())));
            }
            for (to, from) in keep[i].iter_mut().zip(&plan.nibbles[i]) {
                *to = _mm256_broadcastsi128_si256(_mm_loadu_si128(from.as_ptr().cast()));
            }
        }
        let (mut from, mut to) = (raw.as_ptr(), out.as_mut_ptr());
        for _ in 0..pairs {
            for i in 0..FOURS {
                let mut v = _mm256_setzero_si256();
                for (at, bytes) in &picks[i] {
                    let two = _mm256_loadu2_m128i(from.add(plan.step + at).cast(), from.add(*at).cast());
                    v = _mm256_or_si256(v, _mm256_shuffle_epi8(two, *bytes));
                }
                if NIBBLES {
                    v = _mm256_or_si256(_mm256_and_si256(v, keep[i][0]), _mm256_and_si256(_mm256_slli_epi32::<4>(v), keep[i][1]));
                }
                if FOURS == 1 {
                    _mm256_storeu_si256(to.cast(), v);
                } else {
                    _mm256_storeu2_m128i(to.add(4 * (FOURS + i)).cast(), to.add(4 * i).cast(), v);
                }
            }
            from = from.add(2 * plan.step);
            to = to.add(8 * FOURS);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One sample at a time, as the formats are described.
    fn slowly(bits: u8, frames: usize, first: usize, second: usize, unit: &[u8]) -> Vec<i32> {
        let channels = first + second;
        let mut out = vec![0; frames * channels];
        let mut at = 0;
        for (n, base) in [(second, first), (first, 0)] {
            for frame in 0..frames {
                for c in 0..n {
                    out[frame * channels + base + c] = i32::from(unit[at]) << 24 | i32::from(unit[at + 1]) << 16;
                    at += 2;
                }
            }
            let mut half = false;
            for frame in 0..frames {
                for c in 0..n {
                    let out = &mut out[frame * channels + base + c];
                    match bits {
                        16 => {}
                        20 => {
                            *out |= i32::from(if half { unit[at] & 15 } else { unit[at] >> 4 }) << 12;
                            at += half as usize;
                            half = !half;
                        }
                        _ => {
                            *out |= i32::from(unit[at]) << 8;
                            at += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(at, unit.len());
        out
    }

    #[test]
    fn sound_by_all_ways() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let raw: Vec<u8> = (0..5000).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 32) as u8 }).collect();
        for bits in [16, 20, 24] {
            for (first, second) in (1..=8).map(|n| (n, 0)).chain([(1, 0), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2)]) {
                for frames in if bits == 16 { 1..=2 } else { 2..=2 } {
                    let f = Lpcm::new(bits, frames, first, second);
                    assert_eq!(f.unit, frames * (first + second) * bits as usize / 8);
                    for len in (0..200).chain([1999, 2010, 4999]) {
                        let expected: Vec<i32> = raw[1..1 + len].chunks_exact(f.unit).flat_map(|u| slowly(bits, frames, first, second, u)).collect();
                        let mut got = vec![7];
                        assert_eq!(f.unpack(&raw[1..1 + len], &mut got), len / f.unit * f.unit);
                        assert!(got[0] == 7 && got[1..] == expected, "{bits} bits, {first}+{second} channels, {len} bytes");
                        got.fill(0);
                        f.plain(&raw[1..1 + len], &mut got[1..]);
                        assert!(got[1..] == expected, "{bits} bits, {first}+{second} channels, {len} bytes, plain");
                    }
                }
            }
        }
    }

    /// `cargo test lpcm_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn lpcm_speed() {
        let raw = vec![0x5a; 2010];
        for (name, f) in [("24-bit 2.0", Lpcm::new(24, 2, 2, 0)), ("24-bit 4.0", Lpcm::new(24, 2, 2, 2)), ("24-bit 5.1", Lpcm::new(24, 2, 4, 2)), ("20-bit 2.0", Lpcm::new(20, 2, 2, 0)), ("16-bit 2.0", Lpcm::new(16, 2, 2, 0))] {
            let mut out = Vec::new();
            let mut best = [f64::MAX; 2];
            for _ in 0..200 {
                for (way, best) in best.iter_mut().enumerate() {
                    let t = std::time::Instant::now();
                    for _ in 0..200 {
                        out.clear();
                        if way == 0 {
                            f.unpack(&raw, &mut out);
                        } else {
                            out.resize(raw.len() / f.unit * f.samples, 0);
                            f.plain(&raw, &mut out);
                        }
                        std::hint::black_box(&out);
                    }
                    *best = best.min(t.elapsed().as_secs_f64() / 200.0 / out.len() as f64 * 1e9);
                }
            }
            println!("{name}: {:.3} ns a sample, plain {:.3}", best[0], best[1]);
        }
    }

    #[test]
    fn stretches_of_sectors() {
        let mut parts = Vec::new();
        [(100, 10), (110, 5), (200, 1), (201, 2)].into_iter().for_each(|p| join(&mut parts, p));
        assert_eq!(parts, [(100, 15), (200, 3)]);
        assert_eq!((place(&parts, 14), place(&parts, 15), place(&parts, 17), place(&parts, 18)), (Some((114, 1)), Some((200, 3)), Some((202, 1)), None));
    }

    /// Whatever the order they are asked for in, and however many are read ahead, sectors are the file's own.
    #[test]
    fn sectors_as_the_file_has_them() {
        let count = 3000u64;
        let image: Vec<u8> = (0..count).flat_map(|n| [n as u8, (n >> 8) as u8].repeat(SECTOR / 2)).collect();
        let f = crate::dvda::tests::iso("sectors", &image[..image.len() - 100]);
        let mut s = Sectors::open(&f.path()).unwrap();
        let mut check = |n: u64, most: u64| {
            let got = s.get(n, most).map(|s| u16::from_le_bytes([s[0], s[1]]) as u64);
            assert_eq!(got.ok(), (n < count - 1).then_some(n));
            s.held
        };
        assert_eq!([0, 1, 31, 32, 95, 96, 224].map(|n| check(n, 10_000)), [32, 32, 32, 64, 64, 128, 256]);
        assert_eq!([480, 992, 1504].map(|n| check(n, 10_000)), [512; 3]);
        assert_eq!([100, 5, 6, 5].map(|n| check(n, 10_000)), [32; 4]);
        assert_eq!([2000, 2001, 2004].map(|n| check(n, 1)), [1; 3]);
        assert_eq!([2990, 2998, 2999, 2998, 3500].map(|n| check(n, 10_000)), [9, 9, 0, 1, 0]);
        s.prepare(1000, 80);
        assert_eq!((s.at, s.held), (1000, 80));
        s.prepare(1040, 20);
        assert_eq!((s.at, s.held), (1000, 80));
        assert_eq!(s.read(1070, 20).unwrap()[19 * SECTOR..][..2], [65, 4]);
    }
}
