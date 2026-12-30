//! One audio stream of a playlist, unit by unit through all its clips, each with its place on the playlist's timeline.
//!
//! Each clip is a file of its own, with times of its own, and may have been encoded by itself. It is read directly, not by way of
//! `bd_read`, which throws away a unit that is stamped a little before its clip, and says that the disc is at its end where a
//! sector can't be read.

use super::clipinfo::Entries;
use super::units::{has_sync, Cut, Units, CLOCK, TRUEHD};
use super::Title;
use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::sync::Arc;

/// Times on discs are whole numbers of 1/90000 s. What differs by more than three of those is another time.
pub const TICKS: f64 = 3.5 / CLOCK;

/// What a playlist's clips are read from.
pub trait Clips: Send + Sync {
    fn file(&self, id: &str) -> Option<Box<dyn ClipFile>>;
    /// The clip's `.clpi`.
    fn info(&self, id: &str) -> Option<Vec<u8>>;
}

pub trait ClipFile: Send {
    fn size(&self) -> u64;
    /// As much as can be read from `at` on, which is a multiple of `UNIT` as is the room in `to`: 0 where nothing can.
    fn read(&mut self, at: u64, to: &mut [u8]) -> usize;
}

/// What discs are encrypted in: 32 packets of 192 bytes.
pub const UNIT: usize = 6144;
const PACKET: usize = 192;
/// How much is read at once.
const AT_ONCE: usize = 170 * UNIT;
/// How many units in a row may be unreadable before it is given up.
const UNREADABLE: u32 = 4096;
/// A stream of which nothing has come in as many bytes isn't there.
const DRY: u64 = 128 << 20;
/// So many packets at the start without a single right one aren't a transport stream.
const NO_PACKETS: u32 = 10_000;
/// So many encrypted units in a row aren't damage.
const ENCRYPTED: u32 = 32;

/// A clip's file, read in large pieces.
struct Packets {
    file: Box<dyn ClipFile>,
    size: u64,
    buf: Vec<u8>,
    /// How much of `buf` is used, and where in the file it begins.
    from: usize,
    at: u64,
    unreadable: u32,
}

impl Packets {
    fn new(file: Box<dyn ClipFile>) -> Self {
        Packets { size: file.size(), file, buf: Vec::new(), from: 0, at: 0, unreadable: 0 }
    }

    /// The place of the next packet.
    fn next(&self) -> u64 {
        (self.at + self.from as u64) / PACKET as u64
    }

    fn go(&mut self, packet: u64) {
        let to = packet * PACKET as u64;
        if (self.at..self.at + self.buf.len() as u64).contains(&to) {
            self.from = (to - self.at) as usize;
        } else {
            self.at = to / UNIT as u64 * UNIT as u64;
            self.from = (to - self.at) as usize;
            self.buf.clear();
        }
    }

    /// Has packets ready, up to the one at `end`. None at the end, and false where some can't be read.
    fn fill(&mut self, end: u64) -> Result<Option<bool>> {
        if self.next() >= end.min(self.size / PACKET as u64) {
            return Ok(None);
        }
        if self.from + PACKET <= self.buf.len() {
            return Ok(Some(true));
        }
        // At a new place there is nothing yet, but the first packets may not be wanted.
        let skip = if self.buf.is_empty() { self.from } else { 0 };
        self.at += self.buf.len() as u64;
        let room = (self.size - self.at).min(AT_ONCE as u64) as usize;
        self.buf.resize(room.next_multiple_of(UNIT), 0);
        let got = self.file.read(self.at, &mut self.buf).min(room);
        // The next piece must begin where a unit does.
        self.buf.truncate(if got == room { got / PACKET * PACKET } else { got / UNIT * UNIT });
        self.from = skip;
        if skip + PACKET <= self.buf.len() {
            self.unreadable = 0;
            return Ok(Some(true));
        }
        // Not this unit, but perhaps the next.
        self.unreadable += 1;
        if self.unreadable > UNREADABLE {
            bail!("the disc can't be read here");
        }
        self.buf.clear();
        (self.at, self.from) = (self.at + UNIT as u64, 0);
        Ok(Some(false))
    }

    fn ready(&self) -> &[[u8; PACKET]] {
        self.buf[self.from..].as_chunks().0
    }
}

/// A clip that is being read.
struct Reading {
    packets: Packets,
    units: Units,
    cuts: VecDeque<Cut>,
    /// The part of the file that goes by the clip's clock.
    first: u64,
    end: u64,
    /// The stamp that the next unit has, by those before.
    due: Option<f64>,
    /// How many packets were wrong before the first that is right, and how many of the disc's units in a row encrypted.
    wrong: Option<u32>,
    encrypted: u32,
    /// Where the last unit ended.
    last: u64,
    /// Something in the file can't be read.
    lost: bool,
}

impl Reading {
    fn new(file: Box<dyn ClipFile>, pid: u16, coding: u8, entries: &Entries) -> Self {
        let packets = Packets::new(file);
        let end = entries.end.unwrap_or(u64::MAX).min(packets.size / PACKET as u64);
        let first = if entries.first < end { entries.first } else { 0 };
        Reading { packets, units: Units::new(pid, coding), cuts: VecDeque::new(), first, end, due: None, wrong: Some(0), encrypted: 0, last: first, lost: false }
    }

    fn go(&mut self, packet: u64) {
        self.packets.go(packet);
        self.units = Units::new(self.units.pid, self.units.coding);
        self.cuts.clear();
        (self.due, self.last, self.lost) = (None, packet, false);
    }

    /// The next unit, with its time in 1/90000 s. Nothing after `most` packets without one.
    fn next(&mut self, most: u64) -> Result<Option<(Cut, f64)>> {
        loop {
            while let Some(cut) = self.cuts.pop_front() {
                self.last = self.packets.next();
                // Without a time to begin with it can't be placed.
                let Some(time) = cut.stamp.map(|s| s as f64).or(self.due) else { continue };
                self.due = cut.lasts.map(|l| time + l);
                return Ok(Some((cut, time)));
            }
            if self.packets.next() - self.last > most {
                return Ok(None);
            }
            match self.packets.fill(self.end)? {
                Some(true) => {}
                Some(false) => {
                    self.units.cut_off(&mut self.cuts);
                    self.lost = true;
                    continue;
                }
                None => {
                    self.units.finish(&mut self.cuts);
                    if self.cuts.is_empty() {
                        return Ok(None);
                    }
                    continue;
                }
            }
            let mut used = 0;
            let (first, ready) = (self.packets.next(), self.packets.ready());
            for (i, packet) in ready.iter().enumerate() {
                used += PACKET;
                if (first + i as u64) % (UNIT / PACKET) as u64 == 0 {
                    // Of an encrypted unit the first 16 bytes are plain.
                    let hidden = packet[0] & 0xc0 != 0 && packet[4] == 0x47 && ready[i..].iter().skip(1).take(3).all(|p| p[4] != 0x47);
                    self.encrypted = if hidden { self.encrypted + 1 } else { 0 };
                    if self.encrypted > ENCRYPTED {
                        bail!("it is encrypted");
                    }
                }
                if packet[4] == 0x47 {
                    self.wrong = None;
                    self.units.push(packet, &mut self.cuts);
                } else {
                    self.wrong = self.wrong.map(|n| n + 1);
                    if self.wrong.is_some_and(|n| n > NO_PACKETS) {
                        bail!("it isn't a transport stream");
                    }
                    self.units.cut_off(&mut self.cuts);
                }
                if !self.cuts.is_empty() {
                    break;
                }
            }
            self.packets.from += used;
        }
    }

    /// The first stamp from a place on, if one comes soon.
    fn stamp_at(&mut self, packet: u64) -> Result<Option<f64>> {
        self.go(packet);
        Ok(self.next((16 << 20) / PACKET as u64)?.map(|u| u.1))
    }

    /// Goes to where the sound is that is stamped `to`, or somewhat before that, as far as the file has any.
    fn place(&mut self, to: f64, entries: &Entries) -> Result<()> {
        let all = entries.all();
        let mut i = all.partition_point(|e| e.0 as f64 <= to);
        let mut step = 1;
        // Sound may come later in the file than the picture that it belongs to: then from an entry point before.
        let (mut low, mut found) = loop {
            let low = if i == 0 { self.first } else { all[i - 1].1 };
            let found = self.stamp_at(low)?;
            if i == 0 || found.is_some_and(|s| s <= to) {
                break (low, found.unwrap_or(to));
            }
            i = i.saturating_sub(step);
            step *= 2;
        };
        // Where the picture is a still there may be one entry point only.
        let mut high = all.get(i).map_or(self.end, |e| e.1).min(self.end);
        while high.saturating_sub(low) > (2 << 20) / PACKET as u64 && to - found > CLOCK {
            let half = low + (high - low) / 2;
            match self.stamp_at(half)? {
                Some(s) if s >= found && s <= to => (low, found) = (half, s),
                _ => high = half,
            }
        }
        self.go(low);
        Ok(())
    }
}

/// What a decoder or a receiver takes at a time.
#[derive(Clone, Debug, Default)]
pub struct Unit {
    pub data: Vec<u8>,
    /// Where it lies on the playlist's timeline, and how long it is where its header says, in seconds.
    pub time: f64,
    pub lasts: Option<f64>,
    pub clip: usize,
    /// One of libbluray's coding types, by what it holds where that tells.
    pub coding: u8,
    /// It doesn't go on from the one before: that was another clip, encoded by itself, or something is missing.
    pub fresh: bool,
}

/// A place somewhat before what is wanted, in seconds, from which a decoder of this coding is to begin.
pub type Lead = fn(u8) -> f64;

pub struct Stream {
    clips: Arc<dyn Clips>,
    pub title: Arc<Title>,
    /// Which of the title's streams.
    si: usize,
    lead: Lead,
    clip: usize,
    reading: Option<Reading>,
    /// Units read ahead.
    ready: VecDeque<Unit>,
    /// The last unit given, whose memory is used again for the next.
    last: Option<Unit>,
    /// TrueHD's format, by the last major sync.
    format: [u8; 4],
    /// How often the times jumped in the clip though nothing was lost.
    jumps: u32,
    damage: Vec<f64>,
}

/// So many jumps in a clip mean that its times aren't to be relied on.
const JUMPS: u32 = 50;

impl Stream {
    /// `seek` comes first.
    pub fn new(clips: Arc<dyn Clips>, title: Arc<Title>, si: usize, lead: Lead) -> Self {
        Stream { clips, title, si, lead, clip: 0, reading: None, ready: VecDeque::new(), last: None, format: [0; 4], jumps: 0, damage: Vec::new() }
    }

    /// Where something is missing on the disc, since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.damage)
    }

    fn unit(&self, (cut, time): (Cut, f64), coding: u8) -> Unit {
        let c = &self.title.clips[self.clip];
        Unit { data: cut.data, time: c.start + time / CLOCK - c.in_time, lasts: cut.lasts.map(|l| l / CLOCK), clip: self.clip, coding, fresh: false }
    }

    /// The next unit of the clip.
    fn read(&mut self) -> Result<Option<Unit>> {
        let Some(r) = &mut self.reading else { return Ok(None) };
        let got = r.next(DRY / PACKET as u64)?;
        let (lost, coding) = (std::mem::take(&mut r.lost) | std::mem::take(&mut r.units.lost), r.units.coding);
        let unit = got.map(|u| self.unit(u, coding));
        if lost {
            let last = self.ready.back().or(self.last.as_ref().filter(|l| l.clip == self.clip));
            let at = last.map_or(self.title.clips[self.clip].start, |u| u.time + u.lasts.unwrap_or(0.0));
            if at < self.title.end_of(self.clip) - TICKS {
                self.damage.push(at);
            }
        }
        Ok(unit)
    }

    /// Does this unit begin where the last one ended, but for `by` seconds?
    fn goes_on(last: &Unit, unit: &Unit, by: f64) -> bool {
        match last.lasts {
            Some(l) => (unit.time - last.time - l).abs() <= by,
            None => (0.0..0.1).contains(&(unit.time - last.time - TICKS)),
        }
    }

    pub fn next(&mut self) -> Result<Option<Unit>> {
        loop {
            let unit = match self.ready.pop_front() {
                Some(u) => Some(u),
                None => self.read()?,
            };
            let Some(mut unit) = unit.filter(|u| u.time < self.title.end_of(self.clip) - TICKS) else {
                if !self.next_clip()? {
                    return Ok(None);
                }
                continue;
            };
            // Within a clip only what is missing counts: its times may be somewhat off.
            if let Some(last) = self.last.as_ref().filter(|l| l.clip == unit.clip) {
                let by = last.lasts.unwrap_or(0.0) / 2.0;
                if unit.time > last.time && !Self::goes_on(last, &unit, by.max(TICKS)) && self.jumps < JUMPS {
                    unit.fresh = true;
                    self.jumps += 1;
                }
            }
            // Another rate, or a clip in another format, is a stream of its own.
            if unit.coding == TRUEHD && has_sync(&unit.data) {
                let format: [u8; 4] = unit.data.get(8..12).and_then(|f| f.try_into().ok()).unwrap_or_default();
                let joined = self.last.is_none();
                unit.fresh |= format[0] >> 4 != self.format[0] >> 4 || joined && format != self.format;
                self.format = format;
            }
            let mut data = self.last.take().map(|l| l.data).unwrap_or_default();
            data.clear();
            data.extend_from_slice(&unit.data);
            self.last = Some(Unit { data, ..unit });
            return Ok(Some(unit));
        }
    }

    /// Goes to the next clip. False after the last one.
    fn next_clip(&mut self) -> Result<bool> {
        let next = self.clip + 1;
        if next >= self.title.clips.len() {
            self.reading = None;
            return Ok(false);
        }
        // Does its sound go on where that of the one before ended?
        if let Some(last) = self.last.take().filter(|_| self.title.same_times(self.clip, next)) {
            self.enter(next, last.time)?;
            // Its file may begin with what the other one ended with.
            if let Some(i) = self.ready.iter().position(|u| (u.time - last.time).abs() <= TICKS && u.data == last.data) {
                self.ready.drain(..=i);
                if self.ready.is_empty() {
                    let unit = self.read()?;
                    self.ready.extend(unit);
                }
            }
            if self.ready.front().is_some_and(|u| u.coding == last.coding && Self::goes_on(&last, u, TICKS)) {
                return Ok(true);
            }
        }
        self.enter(next, self.title.clips[next].start - self.lead_in(next))?;
        if let Some(u) = self.ready.front_mut() {
            u.fresh = true;
        }
        Ok(true)
    }

    fn lead_in(&self, clip: usize) -> f64 {
        self.title.stream_in(clip, self.si).map_or(0.0, |a| (self.lead)(a.coding))
    }

    /// Goes into a clip, with the unit at `from`, a place on the timeline, as the next one, or the first after that if there is none.
    fn enter(&mut self, clip: usize, from: f64) -> Result<()> {
        (self.clip, self.reading, self.jumps) = (clip, None, 0);
        self.ready.clear();
        let damage = self.damage.len();
        let title = self.title.clone();
        let (c, Some(audio)) = (&title.clips[clip], title.stream_in(clip, self.si)) else { return Ok(()) };
        let Some(file) = self.clips.file(&c.id) else {
            self.damage.push(c.start);
            return Ok(());
        };
        let entries = self.clips.info(&c.id).and_then(|d| Entries::read(&d, (c.in_time * CLOCK).round() as u64)).unwrap_or_default();
        let mut reading = Reading::new(file, audio.pid, audio.coding, &entries);
        let to = ((from - c.start + c.in_time) * CLOCK).round();
        reading.place(to, &entries)?;
        self.reading = Some(reading);
        while let Some(unit) = self.read()? {
            let time = unit.time;
            if time <= from + TICKS {
                self.ready.clear();
                // What was lost before that doesn't matter.
                self.damage.truncate(damage);
            }
            self.ready.push_back(unit);
            if time > from {
                break;
            }
        }
        Ok(())
    }

    /// Goes to a place on the timeline. What comes begins earlier, as far as `lead` says, or later where there is no sound. Where that
    /// can't be done it goes on from where it was.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let was = (self.clip, self.reading.take(), std::mem::take(&mut self.ready), self.last.take(), self.jumps, std::mem::take(&mut self.damage));
        let done = self.go(secs);
        if done.is_err() {
            (self.clip, self.reading, self.ready, self.last, self.jumps, self.damage) = was;
        }
        done
    }

    fn go(&mut self, secs: f64) -> Result<()> {
        let clip = self.title.clip_at(secs);
        let from = secs - self.lead_in(clip);
        self.enter(clip, from)?;
        // A clip that goes on in this one has what lies before.
        if self.ready.front().is_some_and(|u| u.time > from + TICKS) && clip > 0 && self.title.same_times(clip - 1, clip) && from < self.title.clips[clip].start {
            let coding = |c| self.title.stream_in(c, self.si).map(|a| a.coding);
            if coding(clip - 1) == coding(clip) {
                self.enter(clip - 1, from)?;
            }
        }
        if let Some(u) = self.ready.front_mut() {
            u.fresh = true;
        }
        Ok(())
    }
}

/// What a `Run` began with: the clip, and where the unit lies and how long it is, as in `Unit`.
#[derive(Clone, Copy, Debug, Default)]
pub struct First {
    pub clip: usize,
    pub time: f64,
    pub lasts: Option<f64>,
}

/// A stream's units as far as they go on from each other: what one decoder gets.
#[derive(Default)]
pub struct Run {
    /// None only for one that nothing is to be had from.
    stream: Option<Stream>,
    held: VecDeque<Unit>,
    /// Something of it was given already.
    begun: bool,
    first: First,
    /// The last unit's clip.
    clip: usize,
    /// Why nothing more comes after `held`, for the next call.
    error: Option<anyhow::Error>,
    /// The disc couldn't be read.
    pub failed: bool,
}

impl Run {
    pub fn new(stream: Stream) -> Self {
        Run { stream: Some(stream), ..Default::default() }
    }

    pub fn title(&self) -> Option<&Arc<Title>> {
        self.stream.as_ref().map(|s| &s.title)
    }

    pub fn first(&self) -> First {
        self.first
    }

    /// The clip that the last unit was from.
    pub fn clip(&self) -> usize {
        self.clip
    }

    /// Has the next unit ready, if there is one.
    pub fn peek(&mut self) -> Result<Option<&Unit>> {
        if self.held.is_empty() {
            if let Some(e) = self.error.take() {
                return Err(e);
            }
            let Some(stream) = &mut self.stream else { return Ok(None) };
            let unit = stream.next().inspect_err(|_| self.failed = true)?;
            self.held.extend(unit);
        }
        Ok(self.held.front())
    }

    /// Does the next unit go on from the last?
    pub fn goes_on(&mut self) -> bool {
        match self.peek() {
            Ok(u) => u.is_some_and(|u| !u.fresh),
            Err(e) => {
                self.fail(e);
                false
            }
        }
    }

    /// To be said again, once what was read before it is taken.
    pub fn fail(&mut self, error: anyhow::Error) {
        self.error = Some(error);
    }

    /// None where it ends, or the stream does.
    pub fn next(&mut self) -> Result<Option<Unit>> {
        let begun = self.begun;
        if self.peek()?.is_none_or(|u| u.fresh && begun) {
            return Ok(None);
        }
        let unit = self.held.pop_front();
        if let Some(u) = &unit {
            if !begun {
                self.first = First { clip: u.clip, time: u.time, lasts: u.lasts };
            }
            (self.begun, self.clip) = (true, u.clip);
        }
        Ok(unit)
    }

    /// Goes on with the next one, whose first unit is returned as it will come. None at the end of the stream.
    pub fn follow(&mut self) -> Result<Option<&Unit>> {
        self.begun = false;
        self.peek()
    }

    /// Units that were taken come again.
    pub fn back(&mut self, units: impl DoubleEndedIterator<Item = Unit>) {
        units.rev().for_each(|u| self.held.push_front(u));
        self.begun = false;
    }

    /// Where something is missing on the disc, since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        self.stream.as_mut().map(|s| s.damage()).unwrap_or_default()
    }

    /// As `Stream::seek`: nothing changes where that can't be done.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        self.stream.as_mut().map_or(Ok(()), |s| s.seek(secs))?;
        self.held.clear();
        (self.begun, self.failed, self.error) = (false, false, None);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::{clipinfo, lpcm, units, Audio, Clip};
    use super::*;
    use std::ops::Range;

    /// A made-up clip.
    #[derive(Clone, Default)]
    pub struct Made {
        /// The stamp it begins with and its length, in seconds, and the coding that the tables say.
        pub in_time: f64,
        pub length: f64,
        pub coding: u8,
        /// What its file has, with stamps in seconds.
        pub units: Vec<(f64, Vec<u8>)>,
        /// The pieces of 6 KB that can't be read.
        pub bad: Range<u64>,
        /// How much later in the file than its sound a picture lies, in seconds.
        pub late: f64,
        /// It is encrypted.
        pub hidden: bool,
    }

    struct Files(Vec<(Arc<Vec<u8>>, Range<u64>, Vec<u8>)>);
    struct File(Arc<Vec<u8>>, Range<u64>);

    impl Clips for Files {
        fn file(&self, id: &str) -> Option<Box<dyn ClipFile>> {
            let f = self.0.get(id.parse::<usize>().ok()?)?;
            Some(Box::new(File(f.0.clone(), f.1.clone())))
        }
        fn info(&self, id: &str) -> Option<Vec<u8>> {
            self.0.get(id.parse::<usize>().ok()?).map(|f| f.2.clone())
        }
    }

    impl ClipFile for File {
        fn size(&self) -> u64 {
            self.0.len() as u64
        }
        /// As much as there is before what can't be read.
        fn read(&mut self, at: u64, to: &mut [u8]) -> usize {
            let piece = at / UNIT as u64;
            let good = if self.1.contains(&piece) { 0 } else if piece < self.1.start { self.1.start * UNIT as u64 - at } else { u64::MAX };
            let n = (self.size() - at).min(to.len() as u64).min(good) as usize;
            to[..n].copy_from_slice(&self.0[at as usize..][..n]);
            n
        }
    }

    /// A disc whose playlist has these clips, each of which is a song. Nothing was sought yet.
    pub fn disc(clips: &[Made], lead: Lead) -> Run {
        let (mut files, mut all, mut chapters, mut start) = (Vec::new(), Vec::new(), Vec::new(), 0.0);
        for (i, m) in clips.iter().enumerate() {
            let (mut ts, mut counter, mut places) = (Vec::new(), 0, Vec::new());
            for (stamp, data) in &m.units {
                let ticks = (stamp * CLOCK).round() as i64;
                places.push((ticks as u64, (ts.len() / PACKET) as u32));
                ts.extend(units::tests::packed(0x1100, m.coding, &mut counter, ticks, data));
            }
            // Packets with nothing up to a whole piece.
            while ts.len() % UNIT > 0 {
                ts.extend([0, 0, 0, 0, 0x47, 0x1f, 0xff, 0x10]);
                ts.extend([0xff; 184]);
            }
            if m.hidden {
                for unit in ts.chunks_mut(UNIT) {
                    unit[0] |= 0xc0;
                    unit[16..].iter_mut().for_each(|b| *b ^= 0xa5);
                }
            }
            let late = (m.late * CLOCK) as u64;
            let mut entries: Vec<(u64, u32)> = Vec::new();
            for (time, _) in &places {
                if entries.last().is_none_or(|e| *time >= e.0 + 45_000) {
                    let place = places.iter().find(|p| p.0 >= time + late).unwrap_or(&places[places.len() - 1]).1;
                    entries.push((*time, place));
                }
            }
            let info = clipinfo::tests::made(&[(0, (m.in_time * 45_000.0) as u32 - 45_000, ((m.in_time + m.length) * 45_000.0) as u32 + 45_000)], &entries);
            files.push((Arc::new(ts), m.bad.clone(), info));
            let audio = vec![Audio { pid: 0x1100, coding: m.coding, format: 3, rate: 1, lang: String::new() }];
            all.push(Clip { start, in_time: m.in_time, id: i.to_string(), audio });
            chapters.push((start, m.length));
            start += m.length;
        }
        let title = Title { playlist: 0, duration: start, audio: all[0].audio.clone(), chapters, clips: all, parts: false };
        Run::new(Stream::new(Arc::new(Files(files)), Arc::new(title), 0, lead))
    }

    /// Made-up PCM in two channels tells which clip's and which sample it is.
    pub fn sample(clip: usize, frame: usize, channel: usize) -> i32 {
        (clip as i32 + 1) << 28 | ((2 * frame + channel) as i32) << 8
    }

    /// Packets of 5 ms with that, stamped from `at` on. `code`: 1 for 48 kHz, 4 for 96.
    pub fn pcm(clip: usize, code: u8, at: f64, packets: usize) -> Vec<(f64, Vec<u8>)> {
        let frames = if code == 1 { 240 } else { 480 };
        (0..packets).map(|p| (at + p as f64 * 0.005, lpcm::tests::packet(3, code, 3, 2, frames, |f, c| sample(clip, p * frames + f, c)))).collect()
    }

    pub fn clip(in_time: f64, length: f64, coding: u8, units: Vec<(f64, Vec<u8>)>) -> Made {
        Made { in_time, length, coding, units, ..Default::default() }
    }

    /// All units from where it was sought on, run by run: the time and which clip and sample they begin with.
    fn all(run: &mut Run) -> Vec<Vec<(f64, usize, i32)>> {
        let mut runs = Vec::new();
        while run.follow().unwrap().is_some() {
            let mut units = Vec::new();
            while let Some(u) = run.next().unwrap() {
                units.push((u.time, u.clip, i32::from_be_bytes([u.data[4], u.data[5], u.data[6], 0])));
            }
            runs.push(units);
        }
        runs
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Wherever a clip's times begin, its sound lies where the playlist has the clip, and none of what its file has before or
    /// after that is given.
    #[test]
    fn clips_with_times_of_their_own() {
        for (first, second) in [(600.0, 600.0), (600.0, 4200.0), (4200.0, 600.0), (600.0, 700.0)] {
            for late in [0.0, 0.4] {
                // Each file has 50 ms more on both sides.
                let made = |n, at: f64| Made { late, ..clip(at, 2.0, units::PCM, pcm(n, 1, at - 0.05, 420)) };
                let mut run = disc(&[made(0, first), made(1, second)], |_| 0.0);
                run.seek(0.0).unwrap();
                let runs = all(&mut run);
                assert_eq!(runs.iter().map(|r| r.len()).collect::<Vec<_>>(), [400, 400], "{first} {second}");
                for (clip, units) in runs.iter().enumerate() {
                    for (i, u) in units.iter().enumerate() {
                        assert!(near(u.0, 2.0 * clip as f64 + 0.005 * i as f64) && (u.1, u.2) == (clip, sample(clip, 240 * (i + 10), 0)), "{first} {second}: {i} {u:?}");
                    }
                }
                assert!(run.damage().is_empty());
                // From anywhere, and never by way of the clip before.
                for (from, clip) in [(0.7, 0), (1.996, 0), (2.0, 1), (2.004, 1), (3.31, 1)] {
                    run.seek(from).unwrap();
                    let runs = all(&mut run);
                    let u = runs[0][0];
                    assert!(runs.len() == 2 - clip && u.1 == clip && u.0 < from + 1e-9 && u.0 > from - 0.005 - 1e-9, "{first} {second}, {late}, from {from}: {u:?}");
                }
            }
        }
    }

    /// Where a stream was only cut into clips it goes on from one to the next as one, even if a file begins with what the one before
    /// ended with.
    #[test]
    fn clips_cut_from_one_stream() {
        let whole = pcm(0, 1, 600.0, 900);
        for again in [0, 3] {
            let made = [clip(600.0, 2.0, units::PCM, whole[..400].to_vec()), clip(602.0, 2.5, units::PCM, whole[400 - again..].to_vec())];
            let mut run = disc(&made, |_| 0.0);
            run.seek(0.0).unwrap();
            let runs = all(&mut run);
            assert_eq!(runs.iter().map(|r| r.len()).collect::<Vec<_>>(), [900], "{again}");
            assert!(runs[0].iter().enumerate().all(|(i, u)| near(u.0, 0.005 * i as f64) && u.2 == sample(0, 240 * i, 0)), "{again}");
        }
        // A decoder that begins earlier gets what is before, from the other clip.
        let made = [clip(600.0, 2.0, units::PCM, whole[..400].to_vec()), clip(602.0, 2.5, units::PCM, whole[400..].to_vec())];
        let mut run = disc(&made, |_| 0.1);
        run.seek(2.0).unwrap();
        let first = run.next().unwrap().unwrap();
        assert!(near(first.time, 1.9) && first.clip == 0, "{}", first.time);
        // Not where the clip is another recording.
        let made = [made[0].clone(), clip(600.0, 2.5, units::PCM, pcm(1, 1, 600.0, 500))];
        let mut run = disc(&made, |_| 0.1);
        run.seek(2.0).unwrap();
        let first = run.next().unwrap().unwrap();
        assert!(near(first.time, 2.0) && first.clip == 1, "{}", first.time);
    }

    /// A clip whose sound ends early, and one whose sound begins 2 s after it: each keeps its place. Then a unit a little
    /// before its clip's time, which `bd_read` throws away.
    #[test]
    fn gaps_and_early_units() {
        let made = [clip(600.0, 3.0, units::PCM, pcm(0, 1, 600.0, 551)), clip(600.0, 3.0, units::PCM, pcm(1, 1, 602.0, 200)), clip(602.0, 1.0, units::PCM, pcm(2, 1, 602.0 - 30.0 / CLOCK, 201))];
        let mut run = disc(&made, |_| 0.0);
        run.seek(0.0).unwrap();
        let runs = all(&mut run);
        let ends: Vec<_> = runs.iter().map(|r| (r[0].0, r[0].2, r[r.len() - 1].0)).collect();
        let want = [(0.0, sample(0, 0, 0), 2.75), (5.0, sample(1, 0, 0), 5.995), (6.0 - 30.0 / CLOCK, sample(2, 0, 0), 7.0 - 30.0 / CLOCK)];
        assert!(ends.len() == 3 && ends.iter().zip(want).all(|(a, b)| near(a.0, b.0) && a.1 == b.1 && near(a.2, b.2)), "{ends:?}");
        run.seek(3.0).unwrap();
        assert!(near(run.next().unwrap().unwrap().time, 5.0));
    }

    /// Pieces that can't be read are passed over, and what comes after them is there: they aren't the end.
    #[test]
    fn unreadable_pieces() {
        let units = pcm(0, 1, 600.0, 1600);
        for (from, n) in [(3, 1), (3, 11), (100, 40), (170, 1), (169, 3)] {
            let made = Made { bad: from..from + n, ..clip(600.0, 8.0, units::PCM, units.clone()) };
            let mut run = disc(&[made], |_| 0.0);
            run.seek(0.0).unwrap();
            let got: Vec<_> = all(&mut run).concat();
            // Each packet of sound takes eight with one of the picture's before each, 3 KB: two and a part are lost with each piece.
            let lost = 1600 - got.len();
            assert!(lost >= 2 * n as usize && lost <= 2 * n as usize + 2, "{from} {n}: {lost}");
            assert!(got.iter().all(|u| u.2 == sample(0, 240 * (u.0 * 200.0).round() as usize, 0)));
            assert!(near(got[got.len() - 1].0, 7.995));
            assert_eq!(run.damage().len(), 1, "{from} {n}");
        }
        // Nothing at all is an error, and soon.
        struct Dead;
        impl ClipFile for Dead {
            fn size(&self) -> u64 {
                40 << 30
            }
            fn read(&mut self, _: u64, _: &mut [u8]) -> usize {
                0
            }
        }
        let mut reading = Reading::new(Box::new(Dead), 0x1100, units::PCM, &Entries::default());
        assert!(reading.next(u64::MAX).is_err());
    }

    /// It is told soon, not after the whole of a long file.
    #[test]
    fn encrypted_files() {
        let mut run = disc(&[Made { hidden: true, ..clip(600.0, 8.0, units::PCM, pcm(0, 1, 600.0, 1600)) }], |_| 0.0);
        assert!(run.seek(0.0).is_err_and(|e| e.to_string().contains("encrypted")));
        // A mark alone is nothing.
        let mut ts = Vec::new();
        for i in 0..64u8 {
            ts.extend(units::tests::packed(0x1100, units::PCM, &mut (i * 8 & 15), 450 * i64::from(i), &pcm(0, 1, 0.0, 1)[0].1));
        }
        ts.chunks_mut(UNIT).for_each(|u| u[0] |= 0xc0);
        let mut reading = Reading::new(Box::new(File(Arc::new(ts), 0..0)), 0x1100, units::PCM, &Entries::default());
        assert_eq!(std::iter::from_fn(|| reading.next(u64::MAX).unwrap()).count(), 64);
    }

    /// A file that ends within a packet is read up to there.
    #[test]
    fn files_cut_short() {
        let mut ts = Vec::new();
        let mut counter = 0;
        for (stamp, data) in pcm(0, 1, 600.0, 100) {
            ts.extend(units::tests::packed(0x1100, units::PCM, &mut counter, (stamp * CLOCK).round() as i64, &data));
        }
        for cut in [0, 1, 191, 192, 1000, 6144, 6200, 100_000] {
            let len = ts.len() - cut;
            let mut reading = Reading::new(Box::new(File(Arc::new(ts[..len].to_vec()), 0..0)), 0x1100, units::PCM, &Entries::default());
            let mut n = 0;
            while let Some((unit, time)) = reading.next(u64::MAX).unwrap() {
                assert_eq!((time, unit.data.len()), (54_000_000.0 + 450.0 * n as f64, 1444), "{cut}");
                n += 1;
            }
            assert_eq!(n, len / (ts.len() / 100), "{cut}");
        }
    }

    /// Under the same number a clip may have something else than the tables of the first say.
    #[test]
    fn a_clip_tells_what_it_holds() {
        let dts = |at: f64| crate::dts::made::for_a_file(1, 60).into_iter().enumerate().map(|(i, p)| (at + i as f64 * 512.0 / 48_000.0, p)).collect::<Vec<_>>();
        let made = [clip(600.0, 0.6, units::TRUEHD, dts(600.0)), clip(600.0, 0.5, units::TRUEHD, pcm(1, 1, 600.0, 100)), clip(600.0, 0.6, units::PCM, dts(600.0))];
        let mut run = disc(&made, |_| 0.0);
        run.seek(0.0).unwrap();
        let mut codings = Vec::new();
        while let Some(u) = run.follow().unwrap() {
            codings.push(u.coding);
            while run.next().unwrap().is_some() {}
        }
        assert_eq!(codings, [units::DTS_MA, units::PCM, units::DTS_MA]);
    }
}
