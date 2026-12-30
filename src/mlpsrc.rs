//! MLP and TrueHD for the decoder: the access units of a DVD-Audio track, a Blu-ray playlist or a
//! file, decoded by barfoo's own decoder (`mlp`). Dolby Atmos is rendered here for the speakers
//! the settings name (`atmos`).

use crate::atmos;
use crate::decode::PcmFormat;
use crate::bluray::stream::Run;
use crate::demux;
use crate::dvda;
use crate::fit::{Fit, Kind};
use crate::mlp;
use anyhow::{bail, Result};
use std::borrow::Cow;
use std::collections::VecDeque;

/// Where the access units come from.
enum Units {
    Disc { reader: dvda::Reader, first_pts: u32, length: f64 },
    /// Of a Blu-ray, as far as they go on from each other. The clip that the last one was from.
    Run { run: Box<Run>, clip: Option<usize> },
    /// A file's. `packet` may hold several units, of which the next begins at `next`. Nothing after `end` is heard, a time in seconds.
    File { input: Box<demux::Input>, packet: demux::Packet, next: usize, end: Option<f64> },
}

/// An access unit, its time when it has one, whether it begins another clip, and where the sound ends if that is known.
#[derive(Default)]
struct Unit<'a> {
    data: Cow<'a, [u8]>,
    time: Option<f64>,
    joined: bool,
    end: Option<f64>,
}

pub struct Mlp {
    units: Units,
    decoder: mlp::Decoder,
    /// The first major sync's, which everything is delivered in.
    format: Option<mlp::Format>,
    pub fmt: PcmFormat,
    /// Another format the stream has changed to, and what brings it to `fmt`.
    changed: Option<(mlp::Format, Kind)>,
    fit: Fit,
    /// Units still to come that lie before the track: decoded for what follows, not heard.
    lead: usize,
    /// Units read ahead to learn where a seek has led; the first has the time found out.
    ahead: VecDeque<Unit<'static>>,
    /// Audio came since the start or the last seek. Until then units that can't be decoded are
    /// passed over, as decoding only begins at a sync point; after that they are silence.
    settled: bool,
    /// How many units were passed over so, and since the stream was opened, not sought in, where: what
    /// is wrong there isn't due to where it was entered.
    passed: usize,
    opening: Option<Vec<f64>>,
    /// Samples per channel handed out or passed over since `base`, a time in seconds. A file's
    /// packets give their own time until audio comes.
    base: f64,
    count: u64,
    /// The units last read, interleaved and left-justified, and where it starts.
    pub data: Vec<i32>,
    at: f64,
    damage: Vec<f64>,
    /// What went wrong after `data`, for the next `read`.
    failed: Option<anyhow::Error>,
    /// What Atmos is to be rendered for, and how, once it has come; then `data` is at a quarter of its
    /// level until the limiter has seen it.
    wanted: String,
    renderer: Option<Box<atmos::Renderer>>,
    limiter: atmos::Limiter,
}

/// The length of the first access unit in a packet, which may hold several.
pub(crate) fn first_unit(packet: &[u8]) -> usize {
    let len = packet.first_chunk().map_or(0, |[a, b]: &[u8; 2]| 2 * ((*a as usize & 15) << 8 | *b as usize));
    if len >= 4 { len.min(packet.len()) } else { packet.len() }
}

/// The places of damage that a decoder found, in seconds, with those that the container before it passed over: each once, in their order.
pub(crate) fn with_passed(mut found: Vec<f64>, passed: Vec<f64>) -> Vec<f64> {
    // What is missing in the container is found again by the decoder, up to some packets later.
    const NEAR: f64 = 0.1;
    if !passed.is_empty() {
        let own = found.len();
        for at in passed {
            if !found[..own].iter().any(|f| (f - at).abs() < NEAR) {
                found.push(at);
            }
        }
        found.sort_by(f64::total_cmp);
    }
    found
}

/// Where the sound of a file's stream ends, in seconds, if that is known to the sample.
pub(crate) fn end_of(input: &demux::Input) -> Option<f64> {
    let s = input.stream();
    if let demux::Length::Exact(l) = s.length { Some(s.seconds(l)) } else { None }
}

/// Takes off what of the samples from `start` on, which begin at `at`, lies before 0 or after `end`: neither is heard. Says where what is
/// left begins.
pub(crate) fn trim(data: &mut Vec<i32>, start: usize, at: f64, end: Option<f64>, fmt: &PcmFormat) -> f64 {
    let (ch, rate) = (usize::from(fmt.channels.max(1)), f64::from(fmt.rate.max(1)));
    if let Some(end) = end {
        let frames = (data.len() - start) / ch;
        // Below 0 is 0 here.
        data.truncate(start + (((end - at) * rate).round() as usize).min(frames) * ch);
    }
    let early = ((-at * rate).round() as usize).min((data.len() - start) / ch);
    if early == 0 {
        return at;
    }
    data.drain(start..start + early * ch);
    if data.len() > start { 0.0 } else { at + early as f64 / rate }
}

/// Bring the samples from `start` on, of so many channels, to others by `weights`, `[output][input]`.
pub(crate) fn remix(data: &mut Vec<i32>, start: usize, channels: usize, weights: &[Vec<f64>]) {
    let plain = data.split_off(start);
    for frame in plain.chunks_exact(channels) {
        // Exact for channels that are only moved.
        data.extend(weights.iter().map(|row| row.iter().zip(frame).map(|(w, &v)| w * v as f64).sum::<f64>().round() as i32));
    }
}

/// Samples per channel read at a time, or a little more: a unit has as few as 40, and everything
/// after this costs something for each piece.
const AT_ONCE: usize = 1024;
/// And the most that one more adds.
const LARGEST: usize = 160;

/// From one major sync to the next there are at most so many units.
const TO_SYNC: usize = 128;
/// How many units are looked through for one that can be decoded: a minute of a file, 5 s of a disc's
/// clip, which may have something else in a stream listed as this.
const SEARCH: usize = 72_000;
const SEARCH_RUN: usize = 6000;

impl Mlp {
    pub fn disc(path: &str, title: &dvda::Title, track: usize) -> Result<Self> {
        let reader = dvda::Reader::new(path, title, track)?;
        let info = &title.tracks[track];
        Ok(Self::new(Units::Disc { reader, first_pts: info.first_pts, length: info.pts_len as f64 / 90000.0 }, crate::config::atmos()))
    }

    /// The MLP or TrueHD stream that `input` was opened for.
    pub fn file(input: demux::Input) -> Result<Self> {
        let end = end_of(&input);
        Ok(Self::new(Units::File { input: Box::new(input), packet: Default::default(), next: 0, end }, crate::config::atmos()))
    }

    /// What goes on from one unit to the next on a Blu-ray. `wanted`: what Atmos is rendered for.
    pub fn run(run: Run, wanted: String) -> Self {
        Self::new(Units::Run { run: Box::new(run), clip: None }, wanted)
    }

    /// The Blu-ray's stream, which is taken from here for what comes after.
    pub fn blu_ray(&mut self) -> &mut Run {
        if !matches!(self.units, Units::Run { .. }) {
            self.units = Units::Run { run: Box::default(), clip: None };
        }
        let Units::Run { run, .. } = &mut self.units else { unreachable!() };
        run
    }

    fn new(units: Units, wanted: String) -> Self {
        Mlp {
            units,
            decoder: if wanted.is_empty() { mlp::Decoder::new() } else { mlp::Decoder::with_objects() },
            wanted,
            renderer: None,
            limiter: Default::default(),
            format: None,
            fmt: PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None },
            changed: None,
            fit: Fit::default(),
            lead: 0,
            ahead: VecDeque::new(),
            settled: false,
            passed: 0,
            opening: Some(vec![]),
            base: 0.0,
            count: 0,
            data: Vec::new(),
            at: 0.0,
            damage: Vec::new(),
            failed: None,
        }
    }

    /// The next access unit.
    fn unit<'a>(units: &'a mut Units, ahead: &mut VecDeque<Unit<'static>>, lead: &mut usize) -> Result<Option<Unit<'a>>> {
        if let Some(unit) = ahead.pop_front() {
            return Ok(Some(unit));
        }
        match units {
            Units::Disc { reader, .. } => {
                reader.prime()?;
                // Known as soon as there is a unit.
                *lead += std::mem::take(&mut reader.pre_units);
                Ok(reader.next()?.map(|data| Unit { data: data.into(), ..Default::default() }))
            }
            Units::Run { run, clip } => Ok(run.next()?.map(|u| {
                let joined = clip.replace(u.clip).is_some_and(|c| c != u.clip);
                Unit { data: u.data.into(), time: Some(u.time), joined, end: None }
            })),
            Units::File { input, packet, next, end } => {
                let mut time = None;
                while *next >= packet.data.len() {
                    *next = 0;
                    let got = input.read(packet);
                    if !matches!(got, Ok(true)) {
                        // Half a packet isn't one.
                        packet.data.clear();
                    }
                    if !got? {
                        return Ok(None);
                    }
                    time = packet.time.map(|t| input.stream().seconds(t));
                }
                let from = *next;
                *next += first_unit(&packet.data[from..]);
                let end = packet.end.map(|e| input.stream().seconds(e)).into_iter().chain(*end).reduce(f64::min);
                Ok(Some(Unit { data: packet.data[from..*next].into(), time, joined: false, end }))
            }
        }
    }

    /// Decode the next access units into `data`, whose memory is mostly given away each time. False at the end.
    pub fn read(&mut self) -> Result<bool> {
        self.data.clear();
        if let Some(e) = self.failed.take() {
            return Err(e);
        }
        if self.format.is_none() {
            self.look_for_format()?;
        }
        let mut last = false;
        // The first unit tells how many channels there are.
        self.data.reserve((AT_ONCE + LARGEST) * self.fmt.channels.max(1) as usize);
        while self.data.len() < AT_ONCE * self.fmt.channels.max(1) as usize {
            match self.read_unit() {
                Ok(true) => {}
                Ok(false) => {
                    last = true;
                    break;
                }
                Err(e) if self.data.is_empty() && self.renderer.is_none() => return Err(e),
                Err(e) => {
                    self.failed = Some(e);
                    last = true;
                    break;
                }
            }
        }
        if self.renderer.is_some() {
            self.at = self.limiter.run(&mut self.data, self.at, self.fmt.channels as usize, self.fmt.rate, last);
            if let Some(e) = self.failed.take_if(|_| self.data.is_empty()) {
                return Err(e);
            }
        }
        Ok(!self.data.is_empty())
    }

    /// A disc's track may begin between two syncs, and the units before it that are decoded for it be in another
    /// format. The track's own is that of the first sync in it.
    fn look_for_format(&mut self) -> Result<()> {
        if !matches!(self.units, Units::Disc { .. }) || !self.ahead.is_empty() {
            return Ok(());
        }
        let (mut units, mut format) = (VecDeque::new(), None);
        while units.len() < self.lead + TO_SYNC {
            let Some(unit) = Self::unit(&mut self.units, &mut self.ahead, &mut self.lead)? else { break };
            let sync = mlp::has_sync(&unit.data) && units.len() >= self.lead;
            if sync {
                let mut alone = mlp::Decoder::new();
                let _ = alone.decode(&unit.data, &mut Vec::new());
                format = alone.format();
            }
            units.push_back(Unit { data: unit.data.into_owned().into(), ..unit });
            if sync {
                break;
            }
        }
        self.ahead = units;
        if let Some(f) = format {
            self.deliver_in(f);
        }
        Ok(())
    }

    /// Everything is delivered as this format is.
    fn deliver_in(&mut self, now: mlp::Format) {
        self.renderer = now.objects.and_then(|_| atmos::Renderer::new(&self.wanted, now.rate)).map(Box::new);
        let bits = if now.bits == 16 && self.renderer.is_none() { 16 } else { 24 };
        let chmap = self.renderer.as_ref().map_or_else(|| now.chmap(), |r| r.chmap());
        let channels = if self.renderer.is_some() { chmap.len() } else { now.channels() };
        self.fmt = PcmFormat { rate: now.rate, channels: channels as u16, bits, chmap, spdif: None };
        self.format = Some(now);
        if self.renderer.is_none() {
            // Objects that begin later would come in the middle of a track.
            self.decoder.without_objects();
        }
    }

    /// Add silence to `data`, after what a resampler still holds.
    fn silence(&mut self, samples: usize) -> Result<()> {
        self.fit.finish(&mut self.data, &self.fmt)?;
        self.data.resize(self.data.len() + samples * self.fmt.channels as usize, 0);
        if let Some(r) = &mut self.renderer {
            r.pass(samples);
        }
        Ok(())
    }

    /// Bring what the last unit has added to `data`, from `start` on, to `fmt`.
    fn convert(&mut self, start: usize, now: mlp::Format, at: f64) -> Result<()> {
        // The renderer takes all there is.
        if self.renderer.is_some() && self.format.is_some_and(|f| f.rate == now.rate) || self.format == Some(now) && !self.fit.busy() {
            return Ok(());
        }
        // Discs may have a stereo track after those in 5.1, in one stream. It is delivered as before: the
        // channels go where they belong, unchanged, and the others are silent.
        // Only made when it changes: this is asked for every unit, over a thousand times a second.
        if self.changed.as_ref().is_none_or(|(to, _)| *to != now) {
            let kind = Kind { rate: now.rate, bits: u16::from(now.bits), chmap: now.chmap() };
            if self.renderer.is_some() || kind.chmap.is_empty() || self.fmt.chmap.is_empty() {
                self.data.truncate(start);
                bail!("the stream's format changes at {at:.1} s")
            }
            self.changed = Some((now, kind));
        }
        let Some((_, kind)) = &self.changed else { return Ok(()) };
        self.fit.run(&mut self.data, start, kind, &self.fmt)
    }

    /// Add an access unit that has something to hear to `data`. False at the end.
    fn read_unit(&mut self) -> Result<bool> {
        let before = self.data.len();
        let (file, whole) = if let Units::File { end, .. } = &self.units { (true, *end) } else { (false, None) };
        loop {
            let Some(unit) = Self::unit(&mut self.units, &mut self.ahead, &mut self.lead)? else {
                let mut at = self.base + self.count as f64 / self.fmt.rate.max(1) as f64;
                self.fit.finish(&mut self.data, &self.fmt)?;
                self.added(before);
                if file {
                    at = trim(&mut self.data, before, at, whole, &self.fmt);
                }
                if before == 0 {
                    self.at = at;
                }
                return Ok(self.data.len() > before);
            };
            if let Some(t) = unit.time.filter(|_| !self.settled) {
                (self.base, self.count) = (t, 0);
            }
            let (at, joined, end) = (self.base + self.count as f64 / self.fmt.rate.max(1) as f64, unit.joined, unit.end);
            if whole.is_some_and(|e| at >= e) {
                return Ok(false);
            }
            if joined {
                self.decoder.joined();
            }
            let got = self.decoder.decode(&unit.data, &mut self.data);
            let (missing, wrong) = (self.decoder.missing(), self.decoder.mismatched());
            let format = self.decoder.format();
            if let (None, Some(now)) = (self.format, format) {
                self.deliver_in(now);
            }
            if self.lead > 0 {
                self.lead -= 1;
                self.settled |= got.is_ok();
                self.data.truncate(before);
                continue;
            }
            // What was given before can't be wrong by a check over the end of another clip.
            if wrong && !joined && self.settled {
                self.damage.push(at);
            }
            if missing > 0 {
                // In the rate that is delivered.
                let missing = format.map_or(missing, |f| (missing as u64 * u64::from(self.fmt.rate) / u64::from(f.rate)) as usize);
                // Units that were passed over: silence, so that what follows keeps its time.
                if self.settled {
                    let new = self.data.split_off(before);
                    self.silence(missing)?;
                    self.damage.push(at);
                    self.added(before);
                    let start = self.data.len();
                    self.data.extend(new);
                    self.take(start, got, format, at + missing as f64 / self.fmt.rate.max(1) as f64)?;
                    if self.heard(before, at, end, file) {
                        return Ok(true);
                    }
                    continue;
                }
                self.count += missing as u64;
            }
            if self.take(before, got, format, at)? && self.heard(before, at, end, file) {
                return Ok(true);
            }
        }
    }

    /// Whether something of what `data` has from `before` on, which begins at `at`, lies inside the file.
    fn heard(&mut self, before: usize, at: f64, end: Option<f64>, file: bool) -> bool {
        let at = if file { trim(&mut self.data, before, at, end, &self.fmt) } else { at };
        let some = self.data.len() > before;
        if some && before == 0 {
            self.at = at;
        }
        some
    }

    /// Counts what was added to `data` from `start` on.
    fn added(&mut self, start: usize) {
        self.count += ((self.data.len() - start) / self.fmt.channels.max(1) as usize) as u64;
    }

    /// What became of a unit, whose samples begin at `start` in `data`, and which lies at `at`. False if there is nothing to hear.
    fn take(&mut self, start: usize, got: std::result::Result<usize, mlp::Error>, format: Option<mlp::Format>, at: f64) -> Result<bool> {
        let whole = self.format.map_or(0, |f| f.unit());
        if let (Some(r), Some(now), Ok(samples)) = (&mut self.renderer, format, &got) {
            match (now.objects, self.decoder.objects()) {
                (Some(bed), Some(o)) if *samples > 0 => r.render(&o.samples[..now.channels()], bed, &o.metadata, whole, *samples, &mut self.data),
                (None, _) => r.channels(&now.chmap(), &mut self.data, start),
                _ => {}
            }
        }
        match got {
            Ok(samples) => {
                self.settled |= samples > 0;
                if let Some(now) = format {
                    self.convert(start, now, at)?;
                }
                if let Some(early) = self.opening.take() {
                    self.damage.extend(early);
                }
            }
            Err(e @ mlp::Error::Unsupported(_)) => return Err(e.into()),
            // Silence for its length, so that what follows keeps its time.
            Err(_) if self.settled => {
                self.damage.push(at);
                self.silence(whole)?;
            }
            Err(e) => {
                // Between two syncs there is nothing wrong with a unit that waits for the next.
                if let Some(early) = self.opening.as_mut().filter(|early| !early.is_empty() || matches!(e, mlp::Error::Damaged(_))) {
                    early.push(at);
                }
                self.count += whole as u64;
                self.passed += 1;
                if self.passed > if matches!(self.units, Units::Run { .. }) { SEARCH_RUN } else { SEARCH } {
                    bail!("nothing in it can be decoded: {e}");
                }
                return Ok(false);
            }
        }
        self.added(start);
        Ok(self.data.len() > start)
    }

    /// Where `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.at
    }

    /// Where damage was passed over since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        let found = std::mem::take(&mut self.damage);
        if let Units::File { input, .. } = &mut self.units { with_passed(found, input.damage()) } else { found }
    }

    /// The codec's name, as FFmpeg has it.
    pub fn codec(&self) -> &'static str {
        if self.format.is_some_and(|f| f.truehd) { "truehd" } else { "mlp" }
    }

    /// Is what comes rendered from Atmos's objects?
    pub fn is_rendered(&self) -> bool {
        self.renderer.is_some()
    }

    pub fn duration(&self) -> Option<f64> {
        match &self.units {
            Units::Disc { length, .. } => Some(*length),
            Units::File { input, .. } => input.sure_length(),
            Units::Run { .. } => None,
        }
    }

    /// Go to a place near `secs`, as a rule before it: `at` tells where, after the next `read`. Not on
    /// Blu-rays, whose streams are sought before they come here.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        // Objects are silent until it is told where they are, a few times a second.
        let secs = if self.renderer.is_some() { (secs - 0.25).max(0.0) } else { secs };
        self.base = match &mut self.units {
            // Early enough for a sync point before the target: `Reader::seek` lands within 0.3 s,
            // and there is one every 0.1 s or so.
            Units::Disc { reader, first_pts, length } => reader.seek((secs - 0.4).max(0.0), *first_pts, *length)?,
            Units::Run { .. } => bail!("only its stream can be sought in"),
            Units::File { input, packet, next, .. } => {
                input.seek(secs)?;
                packet.data.clear();
                *next = 0;
                secs
            }
        };
        self.ahead.clear();
        self.count = 0;
        self.lead = 0;
        (self.settled, self.passed, self.opening) = (false, 0, None);
        self.failed = None;
        self.fit.reset();
        self.decoder.reset();
        self.limiter.reset();
        if let Some(r) = &mut self.renderer {
            r.reset();
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::demux::{open_reader, Codec, Demux, Info, Input, Length, Packet, Params, Reader, Stream, Want};
    use crate::mlp::made::{random_stream, Kind as Made, Plan, Rng, MLP};

    /// A container in memory, whose packets have whatever times and ends a test gives them.
    struct Held {
        info: Info,
        packets: Vec<Packet>,
        at: usize,
        /// Can decoding begin with this packet?
        starts: fn(&[u8]) -> bool,
        /// Before which packets something was passed over.
        lost: Vec<usize>,
        damage: Vec<i64>,
    }

    impl Demux for Held {
        fn info(&self) -> &Info {
            &self.info
        }
        fn read(&mut self, to: &mut Packet) -> Result<bool> {
            let Some(p) = self.packets.get(self.at) else { return Ok(false) };
            to.clone_from(p);
            if self.lost.contains(&self.at) {
                self.damage.extend(p.time);
            }
            self.at += 1;
            Ok(true)
        }
        fn seek(&mut self, to: i64) -> Result<()> {
            let to = to - demux::preroll(&self.info.streams[0].params, self.packets[0].frames);
            self.at = self.packets.iter().rposition(|p| p.time.is_some_and(|t| t <= to) && (self.starts)(&p.data)).unwrap_or(0);
            Ok(())
        }
        fn damage(&mut self) -> Vec<i64> {
            std::mem::take(&mut self.damage)
        }
    }

    /// These packets of `each` samples as a file has them whose first one lies at `begin`, all in the stream's own samples.
    pub fn held(params: Params, packets: Vec<Vec<u8>>, each: u32, begin: i64, length: Length, starts: fn(&[u8]) -> bool) -> Input {
        held_with(params, packets, each, begin, length, starts, None, vec![])
    }

    /// `end`: where the sound ends in the last packet. `lost`: packets before which something was passed over.
    #[allow(clippy::too_many_arguments)]
    pub fn held_with(params: Params, packets: Vec<Vec<u8>>, each: u32, begin: i64, length: Length, starts: fn(&[u8]) -> bool, end: Option<i64>, lost: Vec<usize>) -> Input {
        let mut packets: Vec<Packet> = packets.into_iter().enumerate().map(|(i, data)| Packet { data, time: Some(begin + i as i64 * i64::from(each)), frames: each, end: None }).collect();
        packets.last_mut().unwrap().end = end;
        let info = Info { streams: vec![Stream { clock: params.rate, length, params, ..Default::default() }], ..Default::default() };
        Input::new(Box::new(Held { info, packets, at: 0, starts, lost, damage: vec![] }), 0)
    }

    /// The same by a clock that isn't the rate: each packet lasts `ticks`.
    pub fn held_by(clock: u32, ticks: u32, params: Params, packets: Vec<Vec<u8>>, each: u32) -> Input {
        let packets = packets.into_iter().enumerate().map(|(i, data)| Packet { data, time: Some(i as i64 * i64::from(ticks)), frames: each, end: None }).collect();
        let info = Info { streams: vec![Stream { clock, params, ..Default::default() }], ..Default::default() };
        Input::new(Box::new(Held { info, packets, at: 0, starts: |_| true, lost: vec![], damage: vec![] }), 0)
    }

    /// The bytes of a file, in memory.
    pub fn in_memory(file: Vec<u8>, ext: &str) -> Input {
        Input::new(open_reader(Reader::new(std::io::Cursor::new(file)).unwrap(), ext, Want::Audio).unwrap(), 0)
    }

    /// The same packets in a container that the `ffmpeg` program makes. None when it isn't there.
    pub fn in_container(file: &[u8], ext: &str, container: &str) -> Option<Vec<u8>> {
        let [a, b] = [ext, container].map(|ext| crate::testing::path(&format!("source.{ext}")));
        std::fs::write(&a, file).unwrap();
        let made = crate::config::tool("ffmpeg").args(["-v", "error", "-y", "-i"]).arg(&a).args(["-c", "copy", "-strict", "-2"]).arg(&b).status();
        let out = made.is_ok_and(|s| s.success()).then(|| std::fs::read(&b).unwrap());
        let _ = (std::fs::remove_file(a), std::fs::remove_file(b));
        out
    }

    fn rest(m: &mut Mlp) -> (f64, Vec<i32>) {
        let (mut first, mut all) = (None, Vec::new());
        while m.read().unwrap() {
            let from = *first.get_or_insert(m.at());
            assert!((m.at() - from - (all.len() / m.fmt.channels as usize) as f64 / f64::from(m.fmt.rate)).abs() < 1e-6, "{} after {from}", m.at());
            all.extend_from_slice(&m.data);
        }
        (first.unwrap_or(-1.0), all)
    }

    /// A stream, its samples, and what it is.
    fn made(seed: u64, rate_code: u8, kind: Made, units: usize) -> (Vec<Vec<u8>>, Vec<i32>, mlp::Format) {
        let units = random_stream(&mut Rng(seed), Plan { rate_code, assignment: 12, units, spare: 0, loud: false, kind });
        let (mut decoder, mut samples) = (mlp::Decoder::new(), Vec::new());
        units.iter().for_each(|u| assert!(decoder.decode(u, &mut samples).is_ok()));
        (units, samples, decoder.format().unwrap())
    }

    /// The same samples come out of a bare file, Matroska and a transport stream, whole and from anywhere in them.
    #[test]
    fn files_come_out_whole() {
        let truehd = |substreams| Made { truehd: true, six: 0xf, eight: 0x4f, substreams, ..MLP };
        for (n, (rate_code, kind)) in [(8, MLP), (1, MLP), (0, truehd(3)), (1, truehd(4))].into_iter().enumerate() {
            let (units, samples, f) = made(40 + n as u64, rate_code, kind, 3000);
            let (rate, ch) = (f64::from(f.rate), f.channels());
            let ext = if kind.truehd { "thd" } else { "mlp" };
            let bare = units.concat();
            let mut files = vec![(ext, bare.clone())];
            for container in ["mka", "m2ts"].into_iter().filter(|c| kind.truehd || *c == "mka") {
                files.extend(in_container(&bare, ext, container).map(|f| (container, f)));
            }
            for (name, file) in files {
                let mut m = Mlp::file(in_memory(file, name)).unwrap();
                assert!(rest(&mut m) == (0.0, samples.clone()), "{name} {n}");
                assert_eq!((m.fmt.rate, usize::from(m.fmt.channels), m.codec()), (f.rate, ch, if kind.truehd { "truehd" } else { "mlp" }));
                // By itself it doesn't say how long it is.
                let length = (samples.len() / ch) as f64 / rate;
                assert!(m.duration().map_or(name == ext, |l| (l - length).abs() < 0.003), "{name} {n}: {:?} for {length}", m.duration());
                for secs in [length / 2.0, 0.001, length - 0.01, 0.3, 0.0] {
                    m.seek(secs).unwrap();
                    let (at, got) = rest(&mut m);
                    assert!(at <= secs + 1e-9 && at > secs - 0.35, "{name} {n}: {at} for {secs}");
                    let from = (at * rate).round() as usize * ch;
                    assert!(got == samples[from..], "{name} {n} from {secs}");
                }
            }
        }
    }

    /// Units before 0 and after the end aren't heard, nor what a packet's own end leaves out, also with several units in a packet and wherever
    /// it is begun.
    #[test]
    fn only_what_lies_inside_is_heard() {
        let (units, samples, f) = made(9, 0, Made { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP }, 1200);
        let ch = f.channels();
        let params = Params { codec: Some(Codec::TrueHd), rate: f.rate, channels: ch as u16, ..Default::default() };
        let starts: fn(&[u8]) -> bool = mlp::has_sync;
        let whole = (samples.len() / ch) as i64;
        for several in [1, 3] {
            let packets: Vec<Vec<u8>> = units.chunks(several).map(|u| u.concat()).collect();
            for (before, length, end) in [(0, whole, None), (1000, whole - 1000 - 777, None), (0, 40_000, None), (0, whole, Some(whole - 13)), (90, whole, Some(whole - 90 - 31))] {
                let to = end.unwrap_or(length).min(length);
                let want = &samples[before as usize * ch..(before + to) as usize * ch];
                let input = held_with(params.clone(), packets.clone(), 40 * several as u32, -before, if end.is_some() { Length::Given(length) } else { Length::Exact(length) }, starts, end, vec![]);
                let mut m = Mlp::file(input).unwrap();
                assert!(rest(&mut m) == (0.0, want.to_vec()), "{several}, {before} before, {length}, {end:?}");
                for secs in [0.4, 0.0, 0.8] {
                    m.seek(secs).unwrap();
                    let (at, got) = rest(&mut m);
                    assert!(at <= secs && got == want[(at * 48_000.0).round() as usize * ch..], "{several}, {before} before, from {secs}");
                }
            }
        }
    }

    /// What a container passed over is silence as long as it was, and one place of damage, whoever finds it.
    #[test]
    fn what_a_container_passed_over() {
        let (mut units, samples, f) = made(10, 0, Made { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP }, 1200);
        let ch = f.channels();
        units.drain(500..510);
        let params = Params { codec: Some(Codec::TrueHd), rate: f.rate, channels: ch as u16, ..Default::default() };
        let mut m = Mlp::file(held_with(params, units, 40, 0, Length::Unknown, mlp::has_sync, None, vec![500])).unwrap();
        let (at, got) = rest(&mut m);
        assert!(at == 0.0 && got.len() == samples.len(), "{} for {}", got.len(), samples.len());
        assert!(got[..500 * 40 * ch] == samples[..500 * 40 * ch] && got[700 * 40 * ch..] == samples[700 * 40 * ch..]);
        // These streams' own checks are wrong in many places.
        assert!(m.damage().iter().any(|d| (d - 500.0 / 1200.0).abs() < 0.001));
        assert_eq!(with_passed(vec![1.0, 9.0], vec![0.95, 5.0]), [1.0, 5.0, 9.0]);
        assert_eq!(with_passed(vec![], vec![2.0]), [2.0]);
    }
}
