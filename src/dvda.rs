//! DVD-Audio ISO reader: the ATS title tables in AUDIO_TS, and extraction of MLP access units / LPCM
//! from the AOB program stream.

use crate::dvd::{be16, be32, extents, packets, place, pts, Entry, Lately, Lpcm, Sectors, SECTOR};
use anyhow::{anyhow, bail, Result};
use std::ops::Range;
use std::sync::Arc;

const MLP_SYNC: [u8; 4] = [0xf8, 0x72, 0x6f, 0xbb];

/// What a track's sound is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Format {
    pub mlp: bool,
    pub rate: u32,
    pub bits: u8,
    pub assignment: u8,
}

impl Format {
    pub fn channels(&self) -> u16 {
        channel_order(self.assignment).len() as u16
    }

    /// As a packet of the track says it. None where this one doesn't, or it is of a kind that isn't handled.
    fn of(p: &Packet) -> Option<Self> {
        let (bits, rate, assignment) = if p.mlp {
            let sync = p.data.windows(4).position(|w| w == MLP_SYNC)?;
            let i = p.data.get(sync + 4..sync + 8)?;
            (i[0], i[1], i[3])
        } else {
            let h = p.header.get(..7)?;
            // Group 2 at a different depth or rate than group 1 is not handled.
            let same = |v: u8| v & 0x0f == 0x0f || v & 0x0f == v >> 4;
            if group1_channels(h[6] & 0x1f) < channel_order(h[6] & 0x1f).len() && !(same(h[3]) && same(h[4])) {
                return None;
            }
            (h[3], h[4], h[6])
        };
        let f = Format { mlp: p.mlp, rate: rate_of(rate >> 4), bits: 16 + 4 * (bits >> 4).min(2), assignment: assignment & 0x1f };
        (f.rate != 0).then_some(f)
    }

    fn lpcm(&self) -> Lpcm {
        let (channels, first) = (channel_order(self.assignment).len(), group1_channels(self.assignment));
        Lpcm::new(self.bits, 2, first, channels - first)
    }
}

#[derive(Clone, Debug)]
pub struct DvdaTrack {
    pub first_pts: u32,
    pub pts_len: u32,
    /// Sector range relative to the start of the title set's AOB data.
    pub first_sector: u32,
    pub last_sector: u32,
    pub format: Format,
    /// The number its format has on the disc.
    number: u8,
}

#[derive(Clone, Debug)]
pub struct Title {
    pub titleset: u32,
    pub title: u32,
    pub tracks: Vec<DvdaTrack>,
    /// The first track's format. Others may have another, as with a stereo track after those in 5.1.
    pub sound: Format,
    /// The title set's AOB files as (absolute start sector, sector count).
    extents: Vec<(u64, u32)>,
}

#[derive(Debug)]
pub struct Disc {
    pub titles: Vec<Title>,
    /// What there is besides but can't be read, and why.
    pub left_out: Vec<String>,
}

/// Stream channel order per DVD-Audio channel assignment, as FFmpeg AVChannel ids
/// (FL=0 FR=1 FC=2 LFE=3 BL=4 BR=5 BC=8).
pub fn channel_order(assignment: u8) -> &'static [i32] {
    match assignment {
        0 => &[2],
        1 => &[0, 1],
        2 => &[0, 1, 8],
        3 => &[0, 1, 4, 5],
        4 => &[0, 1, 3],
        5 => &[0, 1, 3, 8],
        6 => &[0, 1, 3, 4, 5],
        7 => &[0, 1, 2],
        8 => &[0, 1, 2, 8],
        9 => &[0, 1, 2, 4, 5],
        10 => &[0, 1, 2, 3],
        11 => &[0, 1, 2, 3, 8],
        12 => &[0, 1, 2, 3, 4, 5],
        13 => &[0, 1, 2, 8],
        14 => &[0, 1, 2, 4, 5],
        15 => &[0, 1, 2, 3],
        16 => &[0, 1, 2, 3, 8],
        17 => &[0, 1, 2, 3, 4, 5],
        18 => &[0, 1, 4, 5, 3],
        19 => &[0, 1, 4, 5, 2],
        _ => &[0, 1, 4, 5, 2, 3],
    }
}

/// Channels in the first channel group of an assignment (the rest form group 2).
fn group1_channels(assignment: u8) -> usize {
    match assignment {
        0 => 1,
        1..=12 => 2,
        13..=17 => 3,
        _ => 4,
    }
}

fn rate_of(code: u8) -> u32 {
    match code {
        0 => 48000,
        1 => 96000,
        2 => 192000,
        8 => 44100,
        9 => 88200,
        10 => 176400,
        _ => 0,
    }
}

impl Title {
    pub fn duration(&self) -> f64 {
        self.tracks.iter().map(|t| t.pts_len as f64).sum::<f64>() / 90000.0
    }

    /// The title's format, for ISO Track Loading.
    pub fn format(&self) -> crate::isoformat::Format {
        let order = channel_order(self.sound.assignment);
        let lfe = order.iter().filter(|c| **c == 3).count() as u8;
        crate::isoformat::Format {
            codec: if self.sound.mlp { "MLP" } else { "PCM" }.to_string(),
            bits: self.sound.bits,
            rate: self.sound.rate,
            main: order.len() as u8 - lfe,
            lfe,
        }
    }

    /// Learn the tracks' formats from the first packet of sound. Tracks whose format has the same number have the
    /// same one, so only one of them is read. Says whether any has a format that is known, and what couldn't be read.
    fn listen(&mut self, src: &mut Sectors) -> (bool, Option<anyhow::Error>) {
        let mut known = [None; 8];
        let mut failed = None;
        for t in &self.tracks {
            let known = &mut known[t.number as usize];
            if known.is_none() {
                match format_at(src, &self.extents, t) {
                    Ok(f) => *known = f,
                    Err(e) => failed = failed.or(Some(e)),
                }
            }
        }
        let Some(own) = self.tracks.iter().find_map(|t| known[t.number as usize]) else { return (false, failed) };
        self.sound = own;
        for t in &mut self.tracks {
            t.format = known[t.number as usize].unwrap_or(own);
        }
        (true, failed)
    }
}

/// The format of the first packet of sound near a track's start that tells it.
fn format_at(src: &mut Sectors, extents: &[(u64, u32)], t: &DvdaTrack) -> Result<Option<Format>> {
    for rel in t.first_sector..=t.last_sector.min(t.first_sector.saturating_add(63)) {
        let Some((lsn, left)) = place(extents, rel) else { break };
        let Some(p) = parse_pack(src.get(lsn, left)?) else { continue };
        p.is_clear()?;
        if let Some(f) = Format::of(&p) {
            return Ok(Some(f));
        }
    }
    Ok(None)
}

/// One private-stream-1 audio packet from a 2048-byte pack.
struct Packet<'a> {
    mlp: bool,
    scrambled: bool,
    pts: Option<i64>,
    /// Sub-header bytes (after the length byte) and the audio payload.
    header: &'a [u8],
    data: &'a [u8],
}

impl Packet<'_> {
    /// An error where the sound is encrypted. A pack's first 128 bytes, with all its headers, never are.
    fn is_clear(&self) -> Result<()> {
        if self.scrambled {
            bail!("the disc is copy-protected (CPPM), and barfoo doesn't decrypt DVDs");
        }
        Ok(())
    }
}

fn parse_pack(s: &[u8]) -> Option<Packet<'_>> {
    packets(s).filter(|p| p.0 == 0xbd).find_map(|(_, p)| {
        let at = 9 + *p.get(8)? as usize;
        let head = p.get(at..at + 4).filter(|h| h[0] == 0xa0 || h[0] == 0xa1)?;
        let (header, data) = p[at + 4..].split_at_checked(head[3] as usize)?;
        Some(Packet { mlp: head[0] == 0xa1, scrambled: p[6] >> 4 & 3 != 0, pts: pts(p), header, data })
    })
}

/// Most sectors of AUDIO_TS.IFO read (1 MiB): far more than a real one holds, so a real one
/// is read whole and the disc's identity stays the same, while a damaged directory entry
/// can't ask for gigabytes.
const AUDIO_TS_IFO_SECTORS: usize = 512;

fn audio_ts(path: &str, src: &mut Sectors, root: &[Entry]) -> Result<Vec<Entry>> {
    src.files(root, "AUDIO_TS")?.ok_or_else(|| anyhow!("{path}: not a DVD-Audio image (no AUDIO_TS)"))
}

/// The contents of AUDIO_TS/AUDIO_TS.IFO: identifies the disc for its metabase file.
pub fn audio_ts_ifo(path: &str) -> Result<Vec<u8>> {
    let mut src = Sectors::open(path)?;
    let root = src.root(path)?;
    let files = audio_ts(path, &mut src, &root)?;
    src.table(&files, "AUDIO_TS", b"DVDAUDIO-AMG", AUDIO_TS_IFO_SECTORS)?.ok_or_else(|| anyhow!("{path}: no AUDIO_TS.IFO"))
}

static DISCS: Lately<Arc<Disc>> = Lately::new();

/// The disc's titles that have audio in AOB files: an error where there are none.
pub fn open_disc(path: &str) -> Result<Arc<Disc>> {
    let disc = DISCS.get(path, path, || {
        let mut src = Sectors::open(path)?;
        let root = src.root(path)?;
        read_disc(path, &mut src, &root)
    })?;
    if disc.titles.is_empty() {
        bail!("{path}: {}", disc.left_out.first().map_or("no playable DVD-Audio titles", |s| s));
    }
    Ok(disc)
}

/// The same for an image that is open already, and also where there are none.
pub(crate) fn disc_of(path: &str, src: &mut Sectors, root: &[Entry]) -> Result<Arc<Disc>> {
    DISCS.get(path, path, || read_disc(path, src, root))
}

/// The disc, and whether that is all of it.
fn read_disc(path: &str, src: &mut Sectors, root: &[Entry]) -> Result<(Arc<Disc>, bool)> {
    let files = audio_ts(path, src, root)?;
    let mut disc = Disc { titles: Vec::new(), left_out: Vec::new() };
    for set in 1..=99u32 {
        let extents = extents(&files, &format!("ATS_{set:02}_"), "AOB");
        if extents.is_empty() {
            continue; // none, or a title set that points into VIDEO_TS
        }
        let d = match src.table(&files, &format!("ATS_{set:02}_0"), ATS, 64) {
            Ok(Some(d)) => d,
            Ok(None) => continue,
            Err(e) => {
                disc.left_out.push(format!("title set {set} can't be read: {e:#}"));
                continue;
            }
        };
        for mut title in titles_of(set, &d, &extents) {
            let (known, failed) = title.listen(src);
            if let Some(e) = failed {
                let what = if known { "part of title" } else { "title" };
                disc.left_out.push(format!("{what} {set}.{} can't be read: {e:#}", title.title));
            }
            if known {
                disc.titles.push(title);
            }
        }
    }
    let whole = disc.left_out.is_empty();
    Ok((Arc::new(disc), whole))
}

/// What a title set's IFO begins with.
const ATS: &[u8] = b"DVDAUDIO-ATS";

/// The titles in a title set's IFO file, their formats not known yet.
fn titles_of(titleset: u32, ifo: &[u8], extents: &[(u64, u32)]) -> Vec<Title> {
    let mut titles = Vec::new();
    if !ifo.starts_with(ATS) || ifo.len() < SECTOR + 16 {
        return titles;
    }
    let sound = Format { mlp: false, rate: 0, bits: 0, assignment: 0 };
    let t = &ifo[SECTOR..];
    // The title count is trusted only as far as its search pointers fit in what was read. A set has up to 99 titles, and a title 99 tracks.
    for n in 0..be16(t, 0).min((t.len() - 8) / 8).min(99) {
        let off = be32(t, 8 + 8 * n + 4) as usize;
        if off > t.len() - 16 {
            continue;
        }
        let r = &t[off..];
        let (ntracks, nidx, so) = (r[2] as usize, r[3] as usize, be16(r, 12));
        if ntracks == 0 || ntracks > 99 || 16 + 20 * ntracks > r.len() || so + 12 * nidx > r.len() {
            continue;
        }
        let idx = |i: usize| (be32(r, so + 12 * i + 4), be32(r, so + 12 * i + 8));
        let first_idx: Vec<usize> = (0..ntracks).map(|j| (r[16 + 20 * j + 4] as usize).max(1) - 1).collect();
        let mut tracks = Vec::new();
        for j in 0..ntracks {
            let last = if j + 1 < ntracks { first_idx[j + 1].max(1) - 1 } else { nidx.max(1) - 1 };
            if first_idx[j] >= nidx || last >= nidx {
                continue;
            }
            let e = 16 + 20 * j;
            tracks.push(DvdaTrack {
                first_pts: be32(r, e + 6),
                pts_len: be32(r, e + 10),
                first_sector: idx(first_idx[j]).0,
                last_sector: idx(last).1,
                format: sound,
                number: r[e] >> 3 & 7,
            });
        }
        if !tracks.is_empty() {
            titles.push(Title { titleset, title: n as u32 + 1, tracks, sound, extents: extents.to_vec() });
        }
    }
    titles
}

/// Offset in a packet's payload of the first MLP access unit that starts there.
fn first_unit(p: &Packet) -> Option<usize> {
    if p.header.len() < 2 {
        return None;
    }
    let off = (be16(p.header, 0) + 1).checked_sub(p.header.len())?;
    (off < p.data.len()).then_some(off)
}

/// MLP start-up state: a track may begin between sync points, so decoding starts at an
/// earlier sync and the units before the track are flagged for the caller to discard.
enum Lead {
    None,
    /// Reading units that begin before sector `target`: where in `buf` the last sync point is, and how many units there are from
    /// there on. `left` counts bytes still belonging to them, once that is known.
    Pre { target: u32, sync: Option<usize>, count: usize, left: Option<usize> },
}

/// Yields what is in one track: MLP access units, or the samples of LPCM.
pub struct Reader {
    src: Sectors,
    extents: Vec<(u64, u32)>,
    first: u32,
    last: u32,
    next: u32,
    pub format: Format,
    /// What unpacks LPCM, and what its packets say of their format.
    lpcm: Option<(Lpcm, [u8; 3])>,
    /// MLP: what was read of the stream, given out up to `at`. LPCM: the beginning of a group of samples.
    buf: Vec<u8>,
    at: usize,
    synced: bool,
    lead: Lead,
    /// The next access unit's place in `buf`, or the next samples, when they were read already.
    ready: Option<Range<usize>>,
    samples: Vec<i32>,
    /// What went wrong after `samples`.
    failed: Option<anyhow::Error>,
    done: bool,
    /// Leading MLP units that precede the track; their decoded audio must be dropped.
    pub pre_units: usize,
    /// PTS of the packet where reading (re)started.
    pub start_pts: Option<i64>,
    /// LPCM: how much sound comes before what that PTS is of, the first audio frame to begin in the packet, in 1/90000 s.
    before: f64,
    /// The PTS the track starts at, and how many of its seconds a second of the PTS is; found out
    /// at the first seek.
    clock: Option<(f64, f64)>,
}

/// Sectors before a track in which a sync point is looked for. At the highest rate, 9.6 Mbit/s, 128 units of a 1200th of a second
/// take 64, and more where large ones were sent ahead.
const LEAD_SECTORS: u32 = 128;

/// More sectors than an access unit of MLP takes, which has 8190 bytes at most.
const LONGEST: u32 = 8;

/// Frames of LPCM given out at a time, or a few more.
const AT_ONCE: usize = 1024;

/// The PTS a track of `length` seconds starts at, and how many of its seconds a second of the PTS
/// is (0 where the times hardly move and mean nothing), from the PTS `told` for its start, that of its first packet and that
/// at a `share` of its sectors.
fn clock_of(told: f64, from: f64, to: f64, share: f64, length: f64) -> (f64, f64) {
    let start = if (from - told).abs() < 9000.0 { told } else { from };
    let (passed, long) = ((to - from) / 90000.0, length * share);
    if passed < 0.1 * long {
        return (start, 0.0);
    }
    // The rate of the data varies, so the share of the sectors tells the time only roughly.
    if (2.0 * passed - long).abs() < 1.0 + 0.1 * long && (passed - long).abs() > 1.0 + 0.1 * long {
        return (start, 2.0);
    }
    (told, 1.0)
}

impl Reader {
    pub fn new(path: &str, title: &Title, track: usize) -> Result<Self> {
        let t = title.tracks.get(track).ok_or_else(|| anyhow!("track missing"))?;
        let total = title.extents.iter().fold(0u32, |n, e| n.saturating_add(e.1));
        let last = t.last_sector.min(total.saturating_sub(1));
        // A track that starts past the AOB sectors there are (an AOB file missing from the rip)
        // or past its own last sector (a damaged sector pointer) has no audio to read.
        if t.first_sector > last {
            bail!("{path}: the audio of title set {} title {} track {} is missing", title.titleset, title.title, track + 1);
        }
        let mut r = Reader {
            src: Sectors::open(path)?,
            extents: title.extents.clone(),
            first: t.first_sector,
            last,
            next: t.first_sector,
            format: t.format,
            lpcm: None,
            buf: Vec::new(),
            at: 0,
            synced: false,
            lead: Lead::None,
            ready: None,
            samples: Vec::new(),
            failed: None,
            done: false,
            pre_units: 0,
            start_pts: None,
            before: 0.0,
            clock: None,
        };
        r.jump(0.0)?;
        if !t.format.mlp {
            // The track's own packets have the last word on its format.
            r.prime()?;
        }
        Ok(r)
    }

    /// Restart reading at a fraction (0..1) of the track's sectors.
    pub fn jump(&mut self, fraction: f64) -> Result<()> {
        let span = (self.last - self.first) as f64;
        self.next = self.first + (span * fraction.clamp(0.0, 1.0)) as u32;
        self.restart();
        self.ready = None;
        self.samples.clear();
        self.failed = None;
        self.done = false;
        (self.start_pts, self.before) = (None, 0.0);
        self.pre_units = 0;
        if self.format.mlp && self.next == self.first && self.first > 0 {
            // Does the track open on a sync point? If not, lead in from an earlier one.
            let from = self.first.saturating_sub(LEAD_SECTORS);
            if let Some((lsn, left)) = place(&self.extents, from) {
                self.src.prepare(lsn, left.min(2 * LEAD_SECTORS as u64) as usize);
            }
            let Some((lsn, left)) = place(&self.extents, self.first) else { return Ok(()) };
            let on_sync = parse_pack(self.src.get(lsn, left)?)
                .is_some_and(|p| first_unit(&p).is_some_and(|o| p.data.get(o + 4..o + 8) == Some(&MLP_SYNC[..])));
            if !on_sync {
                self.next = from;
                self.lead = Lead::Pre { target: self.first, sync: None, count: 0, left: None };
            }
        }
        Ok(())
    }

    /// Begin the stream anew with the next packet.
    fn restart(&mut self) {
        self.buf.clear();
        self.at = 0;
        self.synced = false;
        self.lead = Lead::None;
    }

    /// The next whole access unit of what was read.
    fn cut(&mut self) -> Option<Range<usize>> {
        loop {
            if let Lead::Pre { sync, count, left: Some(0), .. } = self.lead {
                self.pre_units = count;
                self.at = sync.unwrap_or(self.at);
                self.lead = Lead::None;
            }
            let rest = &self.buf[self.at..];
            let len = (((*rest.first()? & 0x0f) as usize) << 8 | *rest.get(1)? as usize) * 2;
            if rest.len() < 4 {
                return None;
            }
            if len < 4 || matches!(self.lead, Lead::Pre { left: Some(l), .. } if len > l) {
                // Lost the unit chain: start again from the track's own first sector.
                if let Lead::Pre { target, .. } = self.lead {
                    self.next = target;
                    self.start_pts = None;
                }
                self.restart();
                return None;
            }
            if rest.len() < len {
                return None;
            }
            let on_sync = rest[..len].get(4..8) == Some(&MLP_SYNC[..]);
            let unit = self.at..self.at + len;
            self.at += len;
            match &mut self.lead {
                Lead::Pre { sync, count, left, .. } => {
                    if on_sync {
                        (*sync, *count) = (Some(unit.start), 0);
                    }
                    *count += sync.is_some() as usize;
                    if let Some(l) = left {
                        *l -= len;
                    }
                }
                Lead::None => return Some(unit),
            }
        }
    }

    /// Read one more sector (or mark the track finished).
    fn fill(&mut self) -> Result<()> {
        // Past the track: finish the access unit that began inside it, then stop.
        let tail = self.next > self.last;
        let begun = self.format.mlp && self.synced && self.at < self.buf.len() && matches!(self.lead, Lead::None);
        let found = if tail && !(begun && self.next - self.last < 64) { None } else { place(&self.extents, self.next) };
        let Some((lsn, left)) = found else {
            self.done = true;
            return Ok(());
        };
        let sector = self.next;
        self.next += 1;
        let s = match self.src.get(lsn, left.min(self.last.saturating_sub(sector) as u64 + LONGEST as u64)) {
            Ok(s) => s,
            Err(e) => match self.lead {
                // Of the track before: this one can do without.
                Lead::Pre { target, .. } if sector < target => {
                    self.restart();
                    self.next = target;
                    return Ok(());
                }
                _ => return Err(e),
            },
        };
        let Some(p) = parse_pack(s).filter(|p| p.mlp == self.format.mlp) else { return Ok(()) };
        p.is_clear()?;
        if !p.mlp {
            let Some(told) = p.header.get(3..7).map(|h| [h[0], h[1], h[3]]) else { return Ok(()) };
            if self.lpcm.as_ref().is_none_or(|l| l.1 != told) {
                match Format::of(&p) {
                    Some(f) if self.lpcm.is_none() || f == self.format => (self.format, self.lpcm) = (f, Some((f.lpcm(), told))),
                    Some(_) => bail!("the format of the sound changes within the track"),
                    None => bail!("uncompressed sound of a kind that barfoo doesn't know"),
                }
            }
            let Some((lpcm, _)) = &self.lpcm else { return Ok(()) };
            if self.start_pts.is_none() {
                self.start_pts = p.pts;
                let frame = f64::from(self.format.channels()) * f64::from(self.format.bits) / 8.0;
                self.before = first_unit(&p).map_or(0.0, |at| (at as f64 / frame).round() * 90_000.0 / f64::from(self.format.rate));
            }
            // Packets hold whole groups of samples on all discs known, but that isn't relied on.
            lpcm.go_on(&mut self.buf, p.data, &mut self.samples);
            return Ok(());
        }
        let first = first_unit(&p);
        let mut anew = false;
        if let Lead::Pre { target, left, .. } = &mut self.lead {
            if sector >= *target && left.is_none() {
                match first {
                    Some(o) if self.synced => *left = Some(self.buf.len() - self.at + o),
                    // The last unit before the track goes on through all of this sector.
                    None if self.synced && sector - *target < LONGEST => {}
                    _ => anew = true,
                }
                self.start_pts = self.start_pts.or(p.pts);
            }
        } else {
            self.start_pts = self.start_pts.or(p.pts);
            if self.at == self.buf.len() || self.at > 1 << 15 {
                self.buf.drain(..self.at);
                self.at = 0;
            }
        }
        if anew {
            self.buf.clear();
            (self.at, self.synced, self.lead) = (0, false, Lead::None);
        }
        if self.synced {
            self.buf.extend_from_slice(p.data);
        } else if let Some(off) = first.filter(|_| !tail) {
            self.buf.extend_from_slice(&p.data[off..]);
            self.synced = true;
        }
        Ok(())
    }

    /// How the packets' times run. On some home-made discs it is at half the speed, over all of the
    /// disc, so that they lie before the time told for the track's start.
    fn clock(&mut self, first_pts: u32, length: f64) -> (f64, f64) {
        if let Some(clock) = self.clock {
            return clock;
        }
        let mlp = self.format.mlp;
        let near_end = 1.0 - 64.0 / ((self.last - self.first) as f64).max(128.0);
        let mut time_at = |fraction: f64| -> Option<f64> {
            self.jump(fraction).and_then(|()| self.prime()).ok()?;
            self.start_pts.map(|p| p as f64 - self.before)
        };
        let told = first_pts as f64;
        let clock = match (time_at(0.0), time_at(near_end)) {
            // LPCM is given out from the first packet's beginning on, which may lie a little before the time told.
            (Some(from), Some(to)) if !mlp && (from - told).abs() < 9000.0 => clock_of(from, from, to, near_end, length),
            (Some(from), Some(to)) => clock_of(told, from, to, near_end, length),
            // Nothing to learn from what can't be read.
            _ => (told, 1.0),
        };
        self.clock = Some(clock);
        clock
    }

    /// Go near `secs` of a track that is `length` seconds long and starts at `first_pts`. Says
    /// where it landed. MLP's rate varies, and a quiet beginning takes hardly any sectors: begin with
    /// the share of the sectors, and close in from both sides by the times of the packets there.
    pub fn seek(&mut self, secs: f64, first_pts: u32, length: f64) -> Result<f64> {
        let length = length.max(0.001);
        let secs = secs.clamp(0.0, length);
        let (first, speed) = self.clock(first_pts, length);
        let (mut fraction, mut at) = (secs / length, secs);
        if speed == 0.0 {
            self.jump(fraction)?;
            self.prime()?;
            return Ok(at);
        }
        // Places before and after `secs`, as shares of the sectors, and their times.
        const ENDS: f64 = 1e-12;
        let sector = 1.0 / f64::from((self.last - self.first).max(1));
        let (mut low, mut high, mut twice) = ((-ENDS, 0.0), (1.0 + ENDS, length), None);
        loop {
            self.jump(fraction)?;
            self.prime()?;
            let Some(pts) = self.start_pts else { break };
            at = ((pts as f64 - self.before - first) / 90000.0 * speed).clamp(0.0, length);
            if (secs - at).abs() < 0.3 || fraction <= 0.0 {
                break;
            }
            let early = at < secs;
            *if early { &mut low } else { &mut high } = (fraction, at);
            if high.0 - low.0 < sector {
                if !early {
                    self.jump(low.0)?;
                    self.prime()?;
                    at = low.1;
                }
                break;
            }
            // The place on the line between the two, but the middle where that comes near from one side only.
            let share = if twice == Some(early) { 0.5 } else { (secs - low.1) / (high.1 - low.1) };
            twice = (twice != Some(early)).then_some(early);
            fraction = (low.0 + (high.0 - low.0) * share).clamp(low.0.max(0.0) + sector / 2.0, high.0.min(1.0));
        }
        if (secs - at).abs() > 5.0 && (low.0 < 0.0 || high.0 > 1.0) {
            // Times that mean nothing: by the share of the sectors alone.
            self.jump(secs / length)?;
            at = secs;
        }
        Ok(at)
    }

    /// Read ahead until there is something to give out, so `start_pts` is known.
    pub fn prime(&mut self) -> Result<()> {
        while self.ready.is_none() && self.samples.is_empty() && !self.done {
            if self.format.mlp {
                self.ready = self.cut();
                if self.ready.is_some() {
                    // Past the track there is only this one.
                    self.done = self.next > self.last + 1;
                    break;
                }
            }
            self.fill()?;
        }
        Ok(())
    }

    /// The next access unit of a track in MLP.
    pub fn next(&mut self) -> Result<Option<&[u8]>> {
        self.prime()?;
        Ok(self.ready.take().map(|unit| &self.buf[unit]))
    }

    /// The next samples of a track in LPCM, interleaved and left-justified. False at its end.
    pub fn pcm(&mut self, out: &mut Vec<i32>) -> Result<bool> {
        out.clear();
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        let enough = AT_ONCE * self.format.channels() as usize;
        while self.samples.len() < enough && !self.done {
            match self.fill() {
                Ok(()) => {}
                Err(e) if self.samples.is_empty() => return Err(e),
                Err(e) => {
                    self.failed = Some(e);
                    break;
                }
            }
        }
        std::mem::swap(out, &mut self.samples);
        self.samples.reserve(enough + SECTOR);
        Ok(!out.is_empty())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testing::Temp;

    pub(crate) fn iso(name: &str, data: &[u8]) -> Temp {
        Temp::new(&format!("{name}.iso"), data)
    }

    /// An ISO 9660 directory record; `more`: another part of the same file follows.
    fn record(name: &str, extent: u32, size: u32, dir: bool, more: bool) -> Vec<u8> {
        let mut r = vec![0u8; 33];
        r.extend(name.as_bytes());
        if r.len() % 2 == 1 {
            r.push(0);
        }
        r[0] = r.len() as u8;
        r[2..6].copy_from_slice(&extent.to_le_bytes());
        r[6..10].copy_from_slice(&extent.to_be_bytes());
        r[10..14].copy_from_slice(&size.to_le_bytes());
        r[14..18].copy_from_slice(&size.to_be_bytes());
        r[25] = if dir { 2 } else { 0 } | if more { 0x80 } else { 0 };
        r[32] = name.len() as u8;
        r
    }

    /// An ISO image whose AUDIO_TS holds the files given as (name, size its directory entry
    /// claims, contents), each from a sector of its own after the directories. Neighbours of the same name are parts of one file.
    pub(crate) fn image(files: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        image_with("AUDIO_TS", files)
    }

    /// The same with another folder.
    pub(crate) fn image_with(folder: &str, files: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let (pvd, root, audio_ts) = (16 * SECTOR, 18u32, 19u32);
        let mut img = vec![0u8; 20 * SECTOR];
        img[pvd] = 1;
        img[pvd + 1..pvd + 6].copy_from_slice(b"CD001");
        img[pvd + 158..pvd + 162].copy_from_slice(&root.to_le_bytes());
        img[pvd + 166..pvd + 170].copy_from_slice(&(SECTOR as u32).to_le_bytes());
        let r = record(folder, audio_ts, SECTOR as u32, true, false);
        img[root as usize * SECTOR..][..r.len()].copy_from_slice(&r);
        let mut dir = Vec::new();
        for (i, (name, size, data)) in files.iter().enumerate() {
            dir.extend(record(name, (img.len() / SECTOR) as u32, *size, false, files.get(i + 1).is_some_and(|f| f.0 == *name)));
            img.extend(data);
            img.resize(img.len().div_ceil(SECTOR) * SECTOR, 0);
        }
        img[audio_ts as usize * SECTOR..][..dir.len()].copy_from_slice(&dir);
        img
    }

    #[test]
    fn a_set_has_no_more_than_99_titles() {
        let one = [(0u32, 1u32)];
        let titles = vec![(1700usize, &one[..]); 150];
        assert_eq!(titles_of(1, &ats_ifo(150, &titles), &[]).len(), 99);
    }

    #[test]
    fn blank_images_are_told() {
        let error = |tag: &str, data: &[u8]| open_disc(&iso(tag, data).path()).err().unwrap().to_string();
        assert!(error("zeros", &vec![0; 100 * SECTOR]).contains("only zeros"));
        assert!(error("nothing", &[]).ends_with("the file is empty"));
        let mut other = vec![0; 100 * SECTOR];
        other[50 * SECTOR..].fill(1);
        assert!(error("other", &other).ends_with("no ISO 9660 filesystem"));
        assert!(error("short", &[1; 100]).ends_with("no ISO 9660 filesystem"));
    }

    /// A pack holding one LPCM packet with a PTS: 16-bit stereo at 48 kHz.
    pub(crate) fn lpcm_pack(pts: u64) -> Vec<u8> {
        let mut s = vec![0u8; SECTOR];
        s[..4].copy_from_slice(&[0, 0, 1, 0xba]);
        let i = 14;
        s[i..i + 4].copy_from_slice(&[0, 0, 1, 0xbd]);
        s[i + 4..i + 6].copy_from_slice(&((SECTOR - i - 6) as u16).to_be_bytes());
        s[i + 6] = 0x81;
        s[i + 7] = 0x80;
        s[i + 8] = 5;
        s[i + 9..i + 14].copy_from_slice(&[
            0x21 | ((pts >> 29) & 0x0e) as u8,
            (pts >> 22) as u8,
            0x01 | ((pts >> 14) & 0xfe) as u8,
            (pts >> 7) as u8,
            0x01 | ((pts << 1) & 0xfe) as u8,
        ]);
        let p = i + 14;
        s[p] = 0xa0;
        s[p + 3] = 8;
        // Sub-header: 16-bit and 48 kHz for channel group 1, no group 2, channel assignment 1.
        s[p + 7] = 0x0f;
        s[p + 8] = 0x0f;
        s[p + 10] = 1;
        s
    }

    /// ATS_01_0.IFO of two sectors: the title count, then the titles as (offset in the title
    /// table, their tracks as sector ranges of one index each).
    pub(crate) fn ats_ifo(count: u16, titles: &[(usize, &[(u32, u32)])]) -> Vec<u8> {
        let mut d = vec![0u8; 2 * SECTOR];
        d[..12].copy_from_slice(b"DVDAUDIO-ATS");
        let t = &mut d[SECTOR..];
        t[..2].copy_from_slice(&count.to_be_bytes());
        for (n, (off, tracks)) in titles.iter().enumerate() {
            t[12 + 8 * n..16 + 8 * n].copy_from_slice(&(*off as u32).to_be_bytes());
            let r = &mut t[*off..];
            let so = 16 + 20 * tracks.len();
            r[2] = tracks.len() as u8;
            r[3] = tracks.len() as u8;
            r[12..14].copy_from_slice(&(so as u16).to_be_bytes());
            for (j, (first, last)) in tracks.iter().enumerate() {
                let e = 16 + 20 * j;
                r[e + 4] = j as u8 + 1;
                r[e + 10..e + 14].copy_from_slice(&90_000u32.to_be_bytes());
                let x = so + 12 * j;
                r[x + 4..x + 8].copy_from_slice(&first.to_be_bytes());
                r[x + 8..x + 12].copy_from_slice(&last.to_be_bytes());
            }
        }
        d
    }

    /// A disc of one title set: its IFO and an AOB of `packs` LPCM packs.
    fn disc(tag: &str, ifo: Vec<u8>, packs: u64) -> Temp {
        disc_with(tag, ifo, (0..packs).flat_map(|n| lpcm_pack(90_000 * n)).collect())
    }

    /// The same with an AOB of any packs.
    fn disc_with(tag: &str, ifo: Vec<u8>, aob: Vec<u8>) -> Temp {
        iso(tag, &image(&[("ATS_01_0.IFO", ifo.len() as u32, ifo), ("ATS_01_1.AOB", aob.len() as u32, aob)]))
    }

    /// Tell where the first title's tracks start and how long they are, in 1/90000 s.
    fn set_times(ifo: &mut [u8], tracks: &[(u32, u32)]) {
        for (j, (start, len)) in tracks.iter().enumerate() {
            let e = SECTOR + 256 + 16 + 20 * j;
            ifo[e + 6..e + 10].copy_from_slice(&start.to_be_bytes());
            ifo[e + 10..e + 14].copy_from_slice(&len.to_be_bytes());
        }
    }

    /// All samples from where it is.
    fn rest(d: &mut crate::decode::Decoder) -> Vec<i32> {
        let mut out = Vec::new();
        while let Some(c) = d.next().unwrap() {
            out.extend(c.data);
        }
        out
    }

    #[test]
    fn lpcm_depths_and_channel_groups() {
        for (code, low, shift) in [(0x00, &[][..], 16), (0x11, &[0xab, 0xcd][..], 12), (0x22, &[0xab, 0xcd, 0xef, 0x12][..], 8)] {
            let ifo = ats_ifo(1, &[(256, &[(0, 1)])]);
            let mut pack = lpcm_pack(0);
            pack[35] = code;
            pack[36] = 0;
            pack[38] = 3; // rear stereo pair stored before the front pair
            let mut data = Vec::new();
            for high in [[0x80, 0, 0xff, 0xff, 0, 3, 0, 4], [0x7f, 0xff, 0, 1, 0, 5, 0, 6]] {
                data.extend(high);
                data.extend(low);
            }
            pack[40..40 + data.len()].copy_from_slice(&data);
            let disc = disc_with("dvd-a-pcm", ifo, pack.repeat(2));
            let mut d = crate::decode::Decoder::open(&disc.path(), 10101).unwrap();
            assert_eq!((d.fmt.bits, &d.fmt.chmap[..]), (if shift == 16 { 16 } else { 24 }, &[0, 1, 4, 5][..]));
            let lows = match shift {
                16 => [0; 4],
                12 => [10, 11, 12, 13],
                _ => [0xab, 0xcd, 0xef, 0x12],
            };
            let high = [32767, 1, -32768, -1, 5, 6, 3, 4];
            let expected = std::array::from_fn::<_, 8, _>(|i| (high[i] << 16) | (lows[i % 2 + i / 4 * 2] << shift));
            assert_eq!(&d.next().unwrap().unwrap().data[..8], &expected);
        }
    }

    /// LPCM whose packets begin within an audio frame, of 40 samples there: the PTS is that of the next frame, and a seek is to
    /// the sample all the same.
    #[test]
    fn lpcm_seeks_exactly() {
        const EACH: usize = 2008 / 4;
        let pack = |n: usize| {
            let rest = (n * EACH).next_multiple_of(40) - n * EACH;
            let mut s = lpcm_pack(((n * EACH + rest) * 15 / 8) as u64);
            s[32..34].copy_from_slice(&(rest as u16 * 4 + 7).to_be_bytes());
            for (i, sample) in s[40..].chunks_exact_mut(2).enumerate() {
                sample.copy_from_slice(&((n * EACH + i / 2) as u16).to_be_bytes());
            }
            s
        };
        let mut ifo = ats_ifo(1, &[(256, &[(1, 199)])]);
        set_times(&mut ifo, &[(520 * 15 / 8, (199 * EACH * 15 / 8) as u32)]);
        let d = disc_with("lpcm-seek", ifo, (0..200).flat_map(pack).collect());
        let mut d = crate::decode::Decoder::open(&d.path(), 10101).unwrap();
        for at in [48_000, 0, 1, 20_011, 70_000] {
            d.seek(at as f64 / 48_000.0).unwrap();
            let c = d.next().unwrap().unwrap();
            assert_eq!(c.data[0], i32::from((EACH + at) as u16 as i16) << 16, "{at}");
            assert!((c.pos - at as f64 / 48_000.0).abs() < 1e-6, "{at}: {}", c.pos);
        }
    }

    /// Times at half the speed over the whole disc, and times that never move: a seek lands where
    /// the time or, without one, the share of the sectors says, not at the track's end.
    #[test]
    fn seeks_where_times_run_wrong() {
        for (tag, step, near) in [("right", 90_000, 1.0), ("half", 45_000, 1.0), ("still", 0, 1.0)] {
            let mut ifo = ats_ifo(1, &[(256, &[(0, 99), (100, 399)])]);
            set_times(&mut ifo, &[(0, 90_000 * 100), (90_000 * 100, 90_000 * 300)]);
            let d = disc_with(tag, ifo, (0..400).flat_map(|n| lpcm_pack(step * n)).collect());
            let title = open_disc(&d.path()).unwrap().titles[0].clone();
            for (track, len) in [(0, 100.0), (1, 300.0)] {
                let mut r = Reader::new(&d.path(), &title, track).unwrap();
                let (first_pts, first) = (title.tracks[track].first_pts, title.tracks[track].first_sector);
                for secs in [len * 0.8, 0.0, 10.0, len / 2.0] {
                    let at = r.seek(secs, first_pts, len).unwrap();
                    assert!((at - secs).abs() <= near, "{tag}, track {track}: {at} for {secs}");
                    let sector = (r.next - 1 - first) as f64;
                    assert!((sector - secs).abs() <= 2.5, "{tag}, track {track}: sector {sector} for {secs}");
                }
            }
        }
    }

    /// A track that begins quietly, in few sectors, and becomes loud: a seek lands just before the time asked for, whatever the rate.
    #[test]
    fn seeks_where_the_rate_varies() {
        // How long each sector lasts, in milliseconds: 20 s in 40 sectors, then 60 s in 6000, a second of nothing, 100 s in 1000.
        let lasts: Vec<u64> = [vec![500; 40], vec![10; 5999], vec![1010], vec![100; 1000]].concat();
        let times: Vec<u64> = lasts.iter().scan(0, |t, l| Some(std::mem::replace(t, *t + l))).collect();
        let long: u64 = lasts.iter().sum();
        let mut ifo = ats_ifo(1, &[(256, &[(0, lasts.len() as u32 - 1)])]);
        ifo[SECTOR + 256 + 26..SECTOR + 256 + 30].copy_from_slice(&(90 * long as u32).to_be_bytes());
        let aob: Vec<u8> = times.iter().flat_map(|t| lpcm_pack(90 * t)).collect();
        let d = iso("rates", &image(&[("ATS_01_0.IFO", ifo.len() as u32, ifo), ("ATS_01_1.AOB", aob.len() as u32, aob)]));
        let title = open_disc(&d.path()).unwrap().titles[0].clone();
        let mut r = Reader::new(&d.path(), &title, 0).unwrap();
        let length = long as f64 / 1000.0;
        for tenths in 0..long / 100 {
            let secs = tenths as f64 / 10.0;
            let at = r.seek(secs, 0, length).unwrap();
            // A sector there lasts so long, or there is none.
            let coarse = if secs < 20.0 { 0.5 } else if (79.9..81.5).contains(&secs) { 1.1 } else { 0.3 };
            assert!((-0.3..=coarse).contains(&(secs - at)), "{at} for {secs}");
            r.prime().unwrap();
            assert_eq!(r.start_pts, Some((at * 90_000.0).round() as i64), "{secs}");
        }
    }

    /// Asking which versions to add reads the disc itself: what `metabase` keeps of it doesn't tell them,
    /// and without them every version would be added.
    #[test]
    fn versions_are_told_of_a_disc_read_before() {
        let d = disc("versions", ats_ifo(1, &[(256, &[(0, 1), (2, 3)])]), 4);
        let kept = crate::isoformat::every(|| crate::decode::probe(&d.path())).unwrap();
        let (tracks, versions) = crate::decode::probe_versions(&d.path()).unwrap();
        assert_eq!((kept.len(), tracks.len(), versions.len()), (2, 2, 1));
        assert!(versions[0].picked && tracks.iter().all(|t| versions[0].has(t.subtrack)));
    }

    /// A pack whose first sample is its number, of `bits` at `rate` (as the packets write them), and those that follow
    /// count on in the bytes.
    fn numbered(n: u32, bits: u8, rate: u8) -> Vec<u8> {
        let mut s = lpcm_pack(n as u64);
        s[35..37].copy_from_slice(&[bits, rate]);
        for (i, b) in s[40..].iter_mut().enumerate() {
            *b = (n as usize + i / 7) as u8;
        }
        s[40..42].copy_from_slice(&(n as u16).to_be_bytes());
        s
    }

    /// The numbers of the packs a track is made of, 48 kHz 16-bit stereo.
    fn packs_of(path: &str, title: &Title, track: usize) -> Result<Vec<i32>> {
        let mut r = Reader::new(path, title, track)?;
        let (mut all, mut some) = (Vec::new(), Vec::new());
        while r.pcm(&mut some)? {
            all.append(&mut some);
        }
        assert_eq!(all.len() % (2008 / 2), 0);
        Ok(all.chunks(2008 / 2).map(|p| p[0] >> 16).collect())
    }

    /// Images made of files of 1 GB have each AOB's last sector in a part of its own: it belongs to the file, and
    /// what comes after it isn't moved up.
    #[test]
    fn files_in_parts() {
        let ifo = || ats_ifo(1, &[(256, &[(0, 3), (4, 7), (8, 11)])]);
        let aob = |from: u32, to: u32| -> (u32, Vec<u8>) { ((to - from) * SECTOR as u32, (from..to).flat_map(|n| numbered(n, 0x0f, 0x0f)).collect()) };
        let image = |parts: &[(&str, u32, u32)]| {
            let mut files = vec![("ATS_01_0.IFO", 2 * SECTOR as u32, ifo())];
            files.extend(parts.iter().map(|&(name, from, to)| (name, aob(from, to).0, aob(from, to).1)));
            image(&files)
        };
        for (tag, parts) in [
            ("whole", &[("ATS_01_1.AOB", 0, 12)][..]),
            ("parts", &[("ATS_01_1.AOB", 0, 5), ("ATS_01_1.AOB", 5, 6), ("ATS_01_2.AOB", 6, 9), ("ATS_01_2.AOB", 9, 12)]),
            ("three", &[("ATS_01_1.AOB", 0, 4), ("ATS_01_2.AOB", 4, 8), ("ATS_01_3.AOB", 8, 12)]),
            ("apart", &[("ATS_01_2.AOB", 6, 12), ("ATS_01_1.AOB", 0, 5), ("ATS_01_1.AOB", 5, 6)]),
        ] {
            let d = iso(&format!("parts-{tag}"), &image(parts));
            let disc = open_disc(&d.path()).unwrap();
            for (track, first) in [(0, 0), (1, 4), (2, 8)] {
                assert_eq!(packs_of(&d.path(), &disc.titles[0], track).unwrap(), (first..first + 4).collect::<Vec<_>>(), "{tag}, track {track}");
            }
        }
        // A file missing in the middle: what lies in it or after it isn't there, instead of others' sound.
        let d = iso("parts-gap", &image(&[("ATS_01_1.AOB", 0, 4), ("ATS_01_3.AOB", 8, 12)]));
        let disc = open_disc(&d.path()).unwrap();
        assert_eq!(packs_of(&d.path(), &disc.titles[0], 0).unwrap(), [0, 1, 2, 3]);
        for track in [1, 2] {
            assert!(packs_of(&d.path(), &disc.titles[0], track).unwrap_err().to_string().contains("missing"));
        }
    }

    /// A stereo track of 16 bits at 44.1 kHz after one of 24 bits at 96 kHz, in one title: each is listed and played as what it
    /// is. A change within a track is an error.
    #[test]
    fn tracks_of_several_formats() {
        let mut ifo = ats_ifo(1, &[(256, &[(0, 3), (4, 8), (9, 12)])]);
        for (j, number) in [2, 1, 2].into_iter().enumerate() {
            ifo[SECTOR + 256 + 16 + 20 * j] = 0xc0 | number << 3;
        }
        let pack = |n: u32| if (4..9).contains(&n) { numbered(n, 0x0f, 0x8f) } else { numbered(n, 0x2f, 0x1f) };
        let d = disc_with("formats", ifo, (0..11).chain(4..6).flat_map(pack).collect());
        let listed = crate::isoformat::every(|| crate::decode::probe_disc(&d.path())).unwrap();
        assert_eq!(listed.iter().map(|t| (t.rate, t.bits, t.channels)).collect::<Vec<_>>(), [(96_000, 24, 2), (44_100, 16, 2), (96_000, 24, 2)]);
        let play = |track: u32| {
            let mut decoder = crate::decode::Decoder::open(&d.path(), 10100 + track).unwrap();
            let mut n = 0;
            let ended = loop {
                match decoder.next() {
                    Ok(Some(c)) => n += c.data.len() / 2,
                    Ok(None) => break true,
                    Err(e) => break !e.to_string().contains("changes"),
                }
            };
            (decoder.fmt.rate, decoder.fmt.bits, n, ended)
        };
        assert_eq!(play(1), (96_000, 24, 4 * 2008 / 6, true));
        assert_eq!(play(2), (44_100, 16, 5 * 2008 / 4, true));
        assert_eq!(play(3), (96_000, 24, 2 * 2008 / 12 * 2, false));
    }

    /// What can't be read of a disc is left out and told of; the rest is there. Its DVD-Video part doesn't take its place.
    #[test]
    fn cut_images_keep_what_there_is() {
        let ifo = || ats_ifo(2, &[(256, &[(0, 3)]), (512, &[(4, 7)])]);
        let aob = || -> Vec<u8> { (0..8).flat_map(|n| numbered(n, 0x0f, 0x0f)).collect() };
        let whole = image(&[("ATS_01_0.IFO", 2 * SECTOR as u32, ifo()), ("ATS_01_1.AOB", 8 * SECTOR as u32, aob())]);
        // The same with a VIDEO_TS folder beside it, which is empty.
        let mut hybrid = whole.clone();
        let r = record("VIDEO_TS", 17, SECTOR as u32, true, false);
        let after = hybrid[18 * SECTOR] as usize;
        hybrid[18 * SECTOR + after..][..r.len()].copy_from_slice(&r);
        let read = |tag: &str, img: &[u8]| {
            let d = iso(tag, img);
            let disc = open_disc(&d.path());
            let kind = crate::dvd::kind(&d.path()).ok();
            (disc.map(|d| (d.titles.iter().map(|t| t.title).collect::<Vec<_>>(), d.left_out.len())).ok(), kind)
        };
        use crate::dvd::Kind;
        let end = whole.len();
        assert_eq!(read("cut-0", &whole), (Some((vec![1, 2], 0)), Some(Kind::Audio)));
        assert_eq!(read("cut-1", &whole[..end - 4 * SECTOR]), (Some((vec![1], 1)), Some(Kind::Audio)));
        assert_eq!(read("cut-2", &hybrid[..end - 4 * SECTOR]), (Some((vec![1], 1)), Some(Kind::Audio)));
        assert_eq!(read("cut-3", &hybrid[..end - 8 * SECTOR]), (None, None));
        // An AUDIO_TS that lies nowhere, on a disc whose DVD-Video part does.
        let mut nowhere = hybrid.clone();
        nowhere[18 * SECTOR + 2..][..4].copy_from_slice(&100_000u32.to_le_bytes());
        assert_eq!(read("cut-7", &nowhere), (None, Some(Kind::Video)));
        // Titles that point into VIDEO_TS: no AOB.
        let mut lead = image(&[("ATS_01_0.IFO", 2 * SECTOR as u32, ifo())]);
        assert_eq!(read("cut-4", &lead), (None, None));
        lead[18 * SECTOR + after..][..r.len()].copy_from_slice(&r);
        assert_eq!(read("cut-5", &lead), (None, Some(Kind::Video)));
        // A listing with something left out is reported, so that it isn't kept.
        let d = iso("cut-6", &whole[..end - 4 * SECTOR]);
        let before = crate::errlog::reported_here();
        assert_eq!(crate::decode::probe_disc(&d.path()).unwrap().len(), 1);
        assert_eq!(crate::errlog::reported_here(), before + 1);
    }

    /// A damaged pointer near 4 GB, where a sum in 32 bits runs over.
    #[test]
    fn title_pointers_past_the_table() {
        let mut ifo = ats_ifo(4, &[(256, &[(0, 1)])]);
        for (n, to) in [0xffff_fff8u32, SECTOR as u32 - 15, u32::MAX].into_iter().enumerate() {
            ifo[SECTOR + 20 + 8 * n..][..4].copy_from_slice(&to.to_be_bytes());
        }
        let d = disc("pointers", ifo, 2);
        assert_eq!(open_disc(&d.path()).unwrap().titles.iter().map(|t| t.title).collect::<Vec<_>>(), [1]);
    }

    /// How long the reader takes for a unit of a real disc: the first title's first track of the image that `BARFOO_DVDA_SPEED` names.
    #[test]
    #[ignore = "times a real image"]
    fn reader_speed() {
        let path = std::env::var("BARFOO_DVDA_SPEED").unwrap();
        let title = open_disc(&path).unwrap().titles[0].clone();
        let mut best = [f64::MAX; 2];
        let (mut units, mut sum) = (0u64, 0usize);
        for _ in 0..12 {
            let mut r = Reader::new(&path, &title, 0).unwrap();
            let t = std::time::Instant::now();
            units = 0;
            if title.tracks[0].format.mlp {
                while let Some(u) = r.next().unwrap() {
                    (units, sum) = (units + 1, sum + u.len());
                }
            } else {
                let mut out = Vec::new();
                while r.pcm(&mut out).unwrap() {
                    units += 1;
                }
            }
            best[0] = best[0].min(t.elapsed().as_nanos() as f64 / units as f64);
            // Only the file.
            let (mut src, t) = (Sectors::open(&path).unwrap(), std::time::Instant::now());
            for rel in title.tracks[0].first_sector..=title.tracks[0].last_sector {
                if let Some((lsn, left)) = place(&title.extents, rel) {
                    sum += src.get(lsn, left).unwrap()[0] as usize;
                }
            }
            best[1] = best[1].min(t.elapsed().as_nanos() as f64 / units as f64);
        }
        println!("{units} units: {:.0} ns each, of which {:.0} for the file ({sum})", best[0], best[1]);
    }

    /// A title count larger than the table's one sector holds: the search pointers stop at
    /// the end of the sector, and the title that is there is still found.
    #[test]
    fn title_count_past_the_table() {
        let d = disc("count", ats_ifo(0xffff, &[(1900, &[(0, 1)])]), 2);
        let titles = &open_disc(&d.path()).unwrap().titles;
        assert_eq!(titles.len(), 1);
        assert_eq!((titles[0].title, titles[0].tracks.len(), titles[0].sound.rate), (1, 1, 48_000));
    }

    /// A first sector at the top of the u32 range: the search for the title's stream
    /// parameters finds no sectors there, and the title is left out.
    #[test]
    fn first_sector_at_the_top_of_the_range() {
        let d = disc("top", ats_ifo(2, &[(256, &[(0, 1)]), (512, &[(0xffff_fff0, 0xffff_ffff)])]), 2);
        let titles = &open_disc(&d.path()).unwrap().titles;
        assert_eq!(titles.iter().map(|t| t.title).collect::<Vec<_>>(), [1]);
    }

    /// A track that starts past the AOB sectors there are (an AOB missing from the rip): no
    /// reader, and an error saying its audio is missing. The track before it plays.
    #[test]
    fn track_past_the_aob_sectors() {
        let d = disc("missing", ats_ifo(1, &[(256, &[(0, 1), (5, 9)])]), 2);
        let titles = &open_disc(&d.path()).unwrap().titles;
        assert_eq!(titles[0].tracks.len(), 2);
        let mut r = Reader::new(&d.path(), &titles[0], 0).unwrap();
        assert!(r.pcm(&mut Vec::new()).unwrap());
        let e = Reader::new(&d.path(), &titles[0], 1).err().expect("a reader for a track with no audio");
        assert!(e.to_string().contains("missing"), "{e}");
    }

    /// Packs whose sound is encrypted: the disc is refused, and the reason told.
    #[test]
    fn encrypted_discs_are_refused() {
        let mut pack = lpcm_pack(0);
        pack[20] |= 0x10;
        let d = disc_with("cppm", ats_ifo(1, &[(256, &[(0, 1)])]), pack.repeat(2));
        assert!(open_disc(&d.path()).unwrap_err().to_string().contains("CPPM"));
        // Only from the second pack on: its noise isn't given out.
        let d = disc_with("cppm-later", ats_ifo(1, &[(256, &[(0, 1)])]), [lpcm_pack(0), pack].concat());
        let title = open_disc(&d.path()).unwrap().titles[0].clone();
        let (mut r, mut out) = (Reader::new(&d.path(), &title, 0).unwrap(), Vec::new());
        assert!(r.pcm(&mut out).unwrap() && out.len() == 2008 / 2);
        assert!(r.pcm(&mut out).unwrap_err().to_string().contains("CPPM"));
    }

    /// A track whose first sector comes after its last (a damaged sector pointer): no reader.
    #[test]
    fn track_ending_before_it_starts() {
        let d = disc("backwards", ats_ifo(1, &[(256, &[(0, 1), (1, 0)])]), 2);
        let titles = &open_disc(&d.path()).unwrap().titles;
        assert_eq!(titles[0].tracks.len(), 2);
        assert!(Reader::new(&d.path(), &titles[0], 1).is_err());
    }

    /// AUDIO_TS.IFO whose directory entry claims 4 GiB: only the first 1 MiB is read. One of
    /// a real size is read whole.
    #[test]
    fn audio_ts_ifo_read_is_capped() {
        let big: Vec<u8> = (0..AUDIO_TS_IFO_SECTORS * SECTOR).map(|n| (n % 251) as u8).collect();
        let d = iso("amg-big", &image(&[("AUDIO_TS.IFO", u32::MAX, big.clone())]));
        let got = audio_ts_ifo(&d.path()).unwrap();
        assert!(got == big, "read {} bytes", got.len());
        let small: Vec<u8> = (0..5000).map(|n| (n % 251) as u8).collect();
        let d = iso("amg-small", &image(&[("AUDIO_TS.IFO", small.len() as u32, small.clone())]));
        assert_eq!(audio_ts_ifo(&d.path()).unwrap(), small);
    }

    /// A PES header at the end of a pack, with the PTS flag set but no room for the PTS: the
    /// packet is read without one. An ordinary packet's PTS is still read.
    #[test]
    fn pts_past_the_end_of_the_pack() {
        assert_eq!(parse_pack(&lpcm_pack(123_456_789)).and_then(|p| p.pts), Some(123_456_789));
        let mut s = vec![0u8; SECTOR];
        s[..4].copy_from_slice(&[0, 0, 1, 0xba]);
        // A padding packet up to 2035, then private stream 1 to the end of the sector: no
        // header data, and an LPCM sub-header of length 0 at 2044.
        let i = 2035;
        s[14..18].copy_from_slice(&[0, 0, 1, 0xbe]);
        s[18..20].copy_from_slice(&((i - 20) as u16).to_be_bytes());
        s[i..i + 4].copy_from_slice(&[0, 0, 1, 0xbd]);
        s[i + 4..i + 6].copy_from_slice(&((SECTOR - i - 6) as u16).to_be_bytes());
        s[i + 7] = 0x80;
        s[i + 9] = 0xa0;
        let p = parse_pack(&s).expect("the packet");
        assert_eq!((p.pts, p.header.len(), p.data.len()), (None, 0, 0));
    }

    /// A pack holding a piece of an MLP stream, in which a unit begins at `first`.
    fn mlp_pack(pts: u64, data: &[u8], first: usize) -> Vec<u8> {
        let mut s = lpcm_pack(pts);
        // The PES packet and its header take 28 bytes, the MLP header 4 with its length and 5 more.
        s[28] = 0xa1;
        s[31] = 5;
        s[32..34].copy_from_slice(&((first + 4) as u16).to_be_bytes());
        s[34..37].fill(0);
        s[37..37 + data.len()].copy_from_slice(data);
        s[18..20].copy_from_slice(&((37 + data.len() - 20) as u16).to_be_bytes());
        s
    }

    /// Bytes of an MLP stream in each pack.
    const PIECE: usize = SECTOR - 37;

    /// A disc of an MLP stream in two tracks, and the first unit of the second: the first to begin in the pack that `split`
    /// chooses, told the first to begin in each and where each unit starts.
    fn mlp_disc(tag: &str, units: &[Vec<u8>], split: impl Fn(&[usize], &[usize]) -> usize) -> (Temp, usize) {
        let (mut starts, mut stream) = (Vec::new(), Vec::new());
        for u in units {
            starts.push(stream.len());
            stream.extend_from_slice(u);
        }
        let firsts: Vec<usize> = (0..stream.len().div_ceil(PIECE)).map(|n| starts.partition_point(|s| *s < n * PIECE)).collect();
        let aob = stream.chunks(PIECE).enumerate().flat_map(|(n, c)| {
            let unit = firsts[n].min(units.len() - 1);
            mlp_pack(75 * unit as u64, c, starts[unit].max(n * PIECE) - n * PIECE)
        }).collect();
        let split = split(&firsts, &starts);
        let middle = firsts[split];
        let mut ifo = ats_ifo(1, &[(256, &[(0, split as u32 - 1), (split as u32, firsts.len() as u32 - 1)])]);
        set_times(&mut ifo, &[(0, 75 * middle as u32), (75 * middle as u32, 75 * (units.len() - middle) as u32)]);
        (disc_with(tag, ifo, aob), middle)
    }

    /// Two tracks of one MLP stream, the second starting between sync points: played one after
    /// the other they give every sample once, and seeks in both land on the sample.
    #[test]
    fn mlp_tracks_meet_and_seek_exactly() {
        use crate::mlp;
        let mut rng = mlp::made::Rng(0x3141_5926_5358_9793);
        let units = mlp::made::random_stream(&mut rng, mlp::made::Plan { rate_code: 0, assignment: 20, units: 4800, spare: 0, loud: false, kind: mlp::made::MLP });
        let mut samples = Vec::new();
        let mut decoder = mlp::Decoder::new();
        for u in &units {
            decoder.decode(u, &mut samples).unwrap();
        }
        let (d, middle) = mlp_disc("mlp", &units, |firsts, starts| {
            assert!(firsts.iter().enumerate().all(|(n, f)| starts[*f] < (n + 1) * PIECE));
            (firsts.len() / 3..firsts.len()).find(|n| units[firsts[*n]].get(4..8) != Some(&MLP_SYNC[..])).unwrap()
        });
        let (first, second) = samples.split_at(middle * 40 * 6);
        for (track, samples) in [(10101, first), (10102, second)] {
            let mut d = crate::decode::Decoder::open(&d.path(), track).unwrap();
            assert_eq!((d.codec.as_str(), d.fmt.rate, d.fmt.bits, d.fmt.chmap.as_slice()), ("mlp", 48000, 24, &[0, 1, 2, 3, 4, 5][..]));
            assert!(rest(&mut d) == samples, "track {track}");
            let frames = samples.len() / 6;
            for at in [frames / 2 + 7, 0, 1, 25_000, frames - 11] {
                d.seek(at as f64 / 48000.0).unwrap();
                assert!(rest(&mut d) == samples[at * 6..], "track {track} from {at}");
            }
        }
    }

    /// Tracks of one stream in different formats, the second's first sector beginning with the first's last units: each track
    /// is in its own.
    #[test]
    fn mlp_tracks_in_other_formats() {
        use crate::mlp::{self, made::{random_stream, Kind, Plan, Rng}};
        const MLP: Kind = mlp::made::MLP;
        // The rate's code, the channels' assignment.
        for (first, second) in [((0, 20), (0, 1)), ((0, 1), (0, 20)), ((0, 1), (1, 1)), ((0, 20), (0, 20))] {
            let made = |seed, (rate_code, assignment): (u8, u8)| {
                let units = random_stream(&mut Rng(seed), Plan { rate_code, assignment, units: 1200, spare: 0, loud: false, kind: MLP });
                let (mut decoder, mut samples) = (mlp::Decoder::new(), Vec::new());
                units.iter().for_each(|u| assert!(decoder.decode(u, &mut samples).is_ok()));
                (units, samples, decoder.format().unwrap())
            };
            let ((mut units, _, _), (more, samples, format)) = (made(5, first), made(6, second));
            // The first's last units, in the sector where the second begins, have no sync.
            loop {
                let len: usize = units.iter().map(Vec::len).sum();
                let (mut at, mut last) = (len, units.len());
                while at - units[last - 1].len() >= len / PIECE * PIECE {
                    last -= 1;
                    at -= units[last].len();
                }
                if last < units.len() && !units[last..].iter().any(|u| mlp::has_sync(u)) {
                    break;
                }
                units.pop();
            }
            let begin = units.len();
            units.extend(more);
            // The sector in which the second stream begins.
            let tag = format!("mlp-{}-{}", first.1 + 100 * first.0, second.1 + 100 * second.0);
            let (d, middle) = mlp_disc(&tag, &units, |_, starts| starts[begin] / PIECE);
            assert!(middle < begin, "none of the first's units begins there");
            let mut d = crate::decode::Decoder::open(&d.path(), 10102).unwrap();
            assert_eq!((d.fmt.rate, d.fmt.channels as usize), (format.rate, format.channels()), "{first:?} {second:?}");
            let all = rest(&mut d);
            assert!(all.len() >= samples.len() && all[all.len() - samples.len()..] == samples, "{first:?} {second:?}");
        }
    }
}
