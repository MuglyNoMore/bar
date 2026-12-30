//! A Blu-ray's stream for the decoder: what its clips hold, one after the other, as one piece of sound that lies where the playlist
//! says, in the format that the song begins in. A clip may have been encoded by itself, in another codec, rate or layout, begin
//! with sound from before it and end with some from after. TrueHD and DTS-HD Master Audio are decoded by barfoo, and unpacked PCM;
//! lossy sound and other kinds of DTS by FFmpeg (`avcodec`).

use crate::bluray::stream::{Run, TICKS};
use crate::avcodec::{self, Got};
use crate::bluray::{lpcm, units, Title};
use crate::decode::PcmFormat;
use crate::demux::{Codec, Params};
use crate::dtssrc::{self, Dts};
use crate::fit::{Fit, Kind};
use crate::mlpsrc::Mlp;
use anyhow::{anyhow, bail, Result};
use std::sync::Arc;

/// Samples per channel given at a time, about.
const AT_ONCE: usize = 1024;
/// Seconds that are passed over where nothing can be decoded, before it is tried again.
const PASSED: f64 = 5.0;
/// How often that is done to find out what a stream is.
const TRIES: u32 = 4;

/// Seconds that a decoder is to begin before what is wanted. TrueHD has a major sync at least every 107 ms.
fn lead(coding: u8) -> f64 {
    match coding {
        units::TRUEHD => 0.15,
        units::DTS | units::DTS_HRA | units::DTS_MA => dtssrc::PREROLL,
        units::PCM => 0.0,
        _ => 0.1,
    }
}

/// With Atmos's objects, which are silent until it is told where they are, a few times a second.
fn lead_atmos(coding: u8) -> f64 {
    if coding == units::TRUEHD { 0.4 } else { lead(coding) }
}

/// PCM, which only has to be unpacked, and what FFmpeg decodes.
struct Other {
    run: Run,
    /// None for PCM.
    dec: Option<(avcodec::Decoder, Codec)>,
    pcm: lpcm::Unpacker,
    /// How many times as loud what FFmpeg decodes is made.
    gain: f64,
    /// Of the first unit that was decoded. 0 for PCM, and for DTS that has a lossless part, whose rate changes.
    bit_rate: usize,
    kind: Kind,
    data: Vec<i32>,
    at: f64,
    /// Where what comes next lies, once something was decoded.
    next: Option<f64>,
    /// How much was passed over before that, in seconds.
    passed: f64,
    damage: Vec<f64>,
}

impl Other {
    fn new(run: Run, coding: u8, gain: f64) -> Result<Self> {
        let codec = match coding {
            units::PCM => None,
            units::AC3 => Some(Codec::Ac3),
            units::EAC3 => Some(Codec::Eac3),
            _ => Some(Codec::Dts),
        };
        // Units go in without their times, which are kept here.
        let open = |codec| -> Result<_> { Ok((avcodec::Decoder::open(&Params { codec: Some(codec), ..Default::default() }, units::CLOCK as u32, None)?, codec)) };
        let dec = codec.map(open).transpose()?;
        Ok(Other { run, dec, pcm: lpcm::Unpacker::default(), gain, bit_rate: 0, kind: Kind::default(), data: Vec::new(), at: 0.0, next: None, passed: 0.0, damage: Vec::new() })
    }

    /// Add a unit's samples to `data`. Says whether there are any.
    fn decode(&mut self, unit: &[u8]) -> bool {
        let start = self.data.len();
        let Some((dec, _)) = &mut self.dec else {
            let Some(kind) = self.pcm.unpack(unit, &mut self.data) else { return false };
            self.kind = kind;
            return self.data.len() > start;
        };
        if !dec.send_data(unit, None) {
            return false;
        }
        while let Got::Frame(frame) = dec.receive() {
            if self.data.len() == start {
                self.kind = frame.kind();
            }
            frame.interleave_by(&mut self.data, frame.channels, self.gain);
        }
        self.data.len() > start
    }

    fn read(&mut self) -> Result<bool> {
        self.data.clear();
        while let Some(unit) = self.run.next()? {
            let at = self.next.unwrap_or(unit.time);
            self.at = at;
            if self.decode(&unit.data) {
                if let Some(lasts) = unit.lasts.filter(|l| self.bit_rate == 0 && *l > 0.0 && self.dec.is_some() && unit.coding != units::DTS_MA) {
                    self.bit_rate = (unit.data.len() as f64 * 8.0 / lasts).round() as usize;
                }
                // Packets of PCM are short.
                while self.dec.is_none() && self.data.len() < AT_ONCE * self.kind.chmap.len() && self.run.goes_on() {
                    match self.run.peek()? {
                        Some(u) if u.data.get(2..4) == unit.data.get(2..4) => {}
                        _ => break,
                    }
                    let Some(more) = self.run.next()? else { break };
                    self.decode(&more.data);
                }
                self.next = Some(at + (self.data.len() / self.kind.chmap.len().max(1)) as f64 / f64::from(self.kind.rate.max(1)));
                return Ok(true);
            }
            let lasts = unit.lasts.unwrap_or(0.0);
            self.damage.push(at);
            if self.next.is_some() {
                // Silence for its length, so that what follows keeps its time.
                self.data.resize((lasts * f64::from(self.kind.rate)).round() as usize * self.kind.chmap.len(), 0);
                self.next = Some(at + lasts);
                if !self.data.is_empty() {
                    return Ok(true);
                }
            }
            self.passed += lasts.max(0.001);
            if self.passed > PASSED {
                bail!("nothing in it can be decoded");
            }
        }
        Ok(false)
    }
}

/// What decodes the units that go on from each other.
enum Voice {
    /// Not begun yet.
    None(Run),
    Mlp(Box<Mlp>),
    Dts(Box<Dts>),
    Other(Box<Other>),
}

impl Voice {
    fn new(run: Run, coding: u8, wanted: String, gain: f64) -> Result<Voice> {
        let run = match coding {
            units::TRUEHD => return Ok(Voice::Mlp(Box::new(Mlp::run(run, wanted)))),
            units::DTS | units::DTS_HRA | units::DTS_MA => match Dts::run(run)? {
                Ok(dts) => return Ok(Voice::Dts(Box::new(dts))),
                Err(run) => run,
            },
            _ => run,
        };
        Ok(Voice::Other(Box::new(Other::new(run, coding, gain)?)))
    }

    fn read(&mut self) -> Result<bool> {
        match self {
            Voice::None(_) => Ok(false),
            Voice::Mlp(m) => m.read(),
            Voice::Dts(d) => d.read(),
            Voice::Other(o) => o.read(),
        }
    }

    /// Whether FFmpeg decodes it, as lossy sound.
    fn lossy(&self) -> bool {
        matches!(self, Voice::Other(o) if o.dec.is_some())
    }

    /// What was read, where it begins in seconds, and what it is.
    fn block(&mut self) -> (Vec<i32>, f64, Kind) {
        match self {
            Voice::None(_) => Default::default(),
            Voice::Mlp(m) => (std::mem::take(&mut m.data), m.at(), Kind::of(&m.fmt)),
            Voice::Dts(d) => (std::mem::take(&mut d.data), d.at(), Kind::of(&d.fmt)),
            Voice::Other(o) => (std::mem::take(&mut o.data), o.at, o.kind.clone()),
        }
    }

    fn run(&mut self) -> &mut Run {
        match self {
            Voice::None(r) => r,
            Voice::Mlp(m) => m.blu_ray(),
            Voice::Dts(d) => d.blu_ray(),
            Voice::Other(o) => &mut o.run,
        }
    }

    fn damage(&mut self) -> Vec<f64> {
        let mut all = match self {
            Voice::None(_) => vec![],
            Voice::Mlp(m) => m.damage(),
            Voice::Dts(d) => d.damage(),
            Voice::Other(o) => std::mem::take(&mut o.damage),
        };
        all.extend(self.run().damage());
        all
    }

    fn codec(&self) -> &'static str {
        match self {
            Voice::Mlp(m) => m.codec(),
            Voice::Dts(_) => "dts",
            Voice::Other(o) => o.dec.as_ref().map_or("pcm_bluray", |d| d.1.name()),
            Voice::None(_) => "",
        }
    }
}

pub struct Disc {
    voice: Voice,
    title: Arc<Title>,
    fit: Fit,
    /// What the song begins in, and everything is delivered in. No rate until that is known.
    pub fmt: PcmFormat,
    pub codec: String,
    /// The bit rate, for lossy sound.
    bit_rate: usize,
    /// How many times as loud everything is made. Always 1 for a song that doesn't begin with lossy sound.
    pub gain: f64,
    /// What Atmos is rendered for. Nothing if the song doesn't begin with it.
    wanted: String,
    /// Where it was sought, in seconds.
    sought: f64,
    /// Samples per channel are counted from the playlist's start: the next one to give, where what is decoded next goes, and from
    /// where on that is heard. A clip may have sound from before its beginning.
    next: i64,
    place: Option<i64>,
    from: i64,
    /// Silence up to there comes first, then what was decoded.
    silent_to: Option<i64>,
    held: Vec<i32>,
    /// Something was given since it was sought.
    given: bool,
    ended: bool,
    failures: u32,
    /// What was last read, interleaved and left-justified, and where it starts.
    pub data: Vec<i32>,
    at: i64,
    damage: Vec<f64>,
}

/// What a listing says of a stream.
pub struct Details {
    pub codec: String,
    pub rate: u32,
    pub channels: u16,
    pub bits: u8,
    pub lfe: bool,
    /// 0 where it isn't told.
    pub bit_rate: usize,
}

/// The song that `subtrack` is, from its beginning on, and where on the playlist it begins and how long it is. Lossy sound is made
/// `gain` times as loud while there is room above full scale.
pub fn open(path: &str, subtrack: u32, gain: f64) -> Result<(Disc, (f64, f64))> {
    let (playlist, si, chapter) = crate::bluray::locate(subtrack);
    let run = crate::bluray::open_stream(path, playlist, si, if crate::config::atmos().is_empty() { lead } else { lead_atmos })?;
    let songs = run.title().map(|t| t.songs()).unwrap_or_default();
    let song = *songs.get(chapter.wrapping_sub(1)).ok_or_else(|| anyhow!("chapter {chapter} missing"))?;
    Ok((Disc::with_gain(run, song.0, gain)?, song))
}

/// What a stream is, by the first sound in it. The disc's, not what is made of it.
pub fn details(path: &str, playlist: u32, si: usize) -> Result<Details> {
    let d = crate::config::with_atmos("", || Disc::new(crate::bluray::open_stream(path, playlist, si, lead)?, 0.0))?;
    let (rate, channels, lfe) = (d.fmt.rate, d.fmt.channels, d.fmt.chmap.contains(&3));
    // FFmpeg's lossy decoders give 32 bits, of which nothing is to be said.
    let bits = if d.fmt.bits == 32 { 0 } else { d.fmt.bits };
    Ok(Details { rate, channels, bits, lfe, bit_rate: d.bit_rate, codec: d.codec })
}

impl Disc {
    pub fn new(run: Run, from: f64) -> Result<Self> {
        Self::with_gain(run, from, 1.0)
    }

    fn with_gain(run: Run, from: f64, gain: f64) -> Result<Self> {
        let title = run.title().cloned().ok_or_else(|| anyhow!("no title"))?;
        let mut d = Disc {
            voice: Voice::None(run),
            title,
            fit: Fit::default(),
            fmt: PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None },
            codec: String::new(),
            bit_rate: 0,
            gain,
            wanted: crate::config::atmos(),
            sought: 0.0,
            next: 0,
            place: None,
            from: 0,
            silent_to: None,
            held: Vec::new(),
            given: false,
            ended: false,
            failures: 0,
            data: Vec::new(),
            at: 0,
            damage: Vec::new(),
        };
        d.seek(from)?;
        while d.fmt.rate == 0 && d.step()? {}
        // Where nothing can be decoded from there on, the beginning tells.
        if d.fmt.rate == 0 && from > 0.0 {
            d.seek(0.0)?;
            while d.fmt.rate == 0 && d.step()? {}
            d.seek(from)?;
        }
        if d.fmt.rate == 0 {
            bail!("no sound that can be decoded");
        }
        Ok(d)
    }

    /// The sample at a time.
    fn sample(&self, secs: f64) -> i64 {
        (secs * f64::from(self.fmt.rate)).round() as i64
    }

    /// Go to a place on the playlist. What is read next begins exactly there. Where that can't be done it goes on from where it was.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let was = self.next as f64 / f64::from(self.fmt.rate.max(1));
        self.go(secs).inspect_err(|_| {
            // Where that fails too, the units go on from where they were, or tell why they can't.
            let _ = self.go(was);
        })
    }

    fn go(&mut self, secs: f64) -> Result<()> {
        let run = std::mem::take(self.voice.run());
        self.voice = Voice::None(run);
        self.voice.run().seek(secs)?;
        self.fit.reset();
        (self.sought, self.next) = (secs, self.sample(secs));
        (self.place, self.silent_to) = (None, None);
        (self.given, self.ended, self.failures) = (false, false, 0);
        self.held.clear();
        self.damage.clear();
        Ok(())
    }

    /// Decode some more, which goes to `held`. False at the end of the playlist.
    fn step(&mut self) -> Result<bool> {
        let got = self.voice.read();
        // What isn't heard isn't damage.
        let begun = self.title.clips.get(self.voice.run().first().clip).map_or(0.0, |c| c.start).max(self.sought) - TICKS;
        self.damage.extend(self.voice.damage().into_iter().filter(|t| *t >= begun));
        match got {
            Ok(true) => {
                let (mut data, at, kind) = self.voice.block();
                if self.fmt.rate == 0 {
                    // What was only decoded for what comes after it doesn't tell what that is.
                    let lasts = (data.len() / kind.chmap.len().max(1)) as f64 / f64::from(kind.rate.max(1));
                    if at + lasts <= self.sought - TICKS {
                        return Ok(true);
                    }
                    self.deliver_in(&kind);
                }
                if self.gain != 1.0 && !self.voice.lossy() {
                    // A clip without loss after a lossy one.
                    data.iter_mut().for_each(|v| *v = (f64::from(*v) * self.gain) as i32);
                }
                let place = match self.place {
                    Some(p) => p,
                    None => self.place_run(at),
                };
                self.fit.run(&mut data, 0, &kind, &self.fmt)?;
                let end = place + (data.len() / self.fmt.channels as usize) as i64;
                // The last unit may reach past the clip's end, where only more of the same goes on.
                let border = self.border();
                let limit = if end > border && !self.voice.run().goes_on() { border } else { i64::MAX };
                self.add(place, data, limit);
                Ok(true)
            }
            Ok(false) => {
                if let Some(place) = self.place.take() {
                    let mut data = Vec::new();
                    self.fit.finish(&mut data, &self.fmt)?;
                    let border = self.border();
                    self.add(place, data, border);
                    self.place = None;
                }
                self.next_run()
            }
            Err(e) if self.voice.run().failed => Err(e),
            Err(e) => {
                self.failures += 1;
                if self.fmt.rate == 0 && self.failures >= TRIES {
                    return Err(e);
                }
                // The end of what was converted before would come before what is decoded next.
                self.fit.reset();
                self.pass_over()?;
                self.next_run()
            }
        }
    }

    /// Where the clip that was read last ends.
    fn border(&mut self) -> i64 {
        let clip = self.voice.run().clip();
        self.sample(self.title.end_of(clip))
    }

    fn deliver_in(&mut self, kind: &Kind) {
        self.fmt = kind.format();
        self.codec = self.voice.codec().to_string();
        if !self.voice.lossy() {
            self.gain = 1.0;
        }
        match &self.voice {
            Voice::Mlp(m) if m.is_rendered() => {}
            // Objects that begin later would come in the middle of a song.
            _ => self.wanted.clear(),
        }
        if let Voice::Other(o) = &self.voice {
            self.bit_rate = o.bit_rate;
        }
        self.next = self.sample(self.sought);
    }

    /// Where what goes on from here on lies, whose first sound is stamped `at`.
    fn place_run(&mut self, at: f64) -> i64 {
        let first = self.voice.run().first();
        let start = self.title.clips.get(first.clip).map_or(0.0, |c| c.start);
        self.from = self.sample(start);
        // Times are rounded. What lies whole units after the clip's beginning but for that lies exactly there: so music goes on
        // without a gap from clip to clip, and a sample has the same place after every seek.
        let off = first.lasts.map_or(0.0, |l| first.time - start - ((first.time - start) / l).round() * l);
        self.sample(if off.abs() <= TICKS { at - off } else { at })
    }

    /// What was decoded for `place`, up to `limit`.
    fn add(&mut self, place: i64, mut data: Vec<i32>, limit: i64) {
        let ch = self.fmt.channels.max(1) as usize;
        let n = (data.len() / ch) as i64;
        self.place = Some(place + n);
        let to = limit.saturating_sub(place).clamp(0, n);
        let from = (self.next.max(self.from) - place).clamp(0, to);
        if from == to {
            return;
        }
        data.truncate(to as usize * ch);
        data.drain(..from as usize * ch);
        self.silent_to = Some(place + from).filter(|p| *p > self.next);
        self.held = data;
    }

    /// Goes on with what doesn't go on from what was read last. False at the end of the playlist.
    fn next_run(&mut self) -> Result<bool> {
        self.place = None;
        let mut run = std::mem::take(self.voice.run());
        let coding = run.follow().map(|u| u.map(|u| u.coding));
        match coding {
            Ok(Some(coding)) => self.voice = Voice::new(run, coding, self.wanted.clone(), self.gain)?,
            Ok(None) => {
                self.voice = Voice::None(run);
                self.ended = true;
            }
            Err(e) => {
                // It can still be read elsewhere.
                self.voice = Voice::None(run);
                return Err(e);
            }
        }
        Ok(!self.ended)
    }

    /// Nothing can be decoded here: silence up to the next place where it is tried.
    fn pass_over(&mut self) -> Result<()> {
        let run = self.voice.run();
        let Some(first) = run.follow()?.map(|u| u.time) else { return Ok(()) };
        let mut to = first;
        while let Some(unit) = run.next()? {
            to = unit.time + unit.lasts.unwrap_or(0.0);
            if to > first + PASSED {
                break;
            }
        }
        if first.max(self.sought) < to {
            self.damage.push(first.max(self.sought));
        }
        if self.fmt.rate > 0 {
            self.silent_to = Some(self.sample(to)).filter(|p| *p > self.next);
        }
        Ok(())
    }

    /// Read some more into `data`. False at the end of the playlist.
    pub fn read(&mut self) -> Result<bool> {
        self.data.clear();
        let ch = self.fmt.channels.max(1) as usize;
        loop {
            if let Some(to) = self.silent_to.take().filter(|to| *to > self.next) {
                let n = (to - self.next).min(4 * AT_ONCE as i64);
                self.data.resize(n as usize * ch, 0);
                self.silent_to = Some(to);
            } else if !self.held.is_empty() {
                std::mem::swap(&mut self.data, &mut self.held);
            } else if !self.ended {
                self.step()?;
                continue;
            } else if self.given || self.next >= self.sample(self.title.duration) {
                return Ok(false);
            } else {
                // A song without any sound.
                self.silent_to = Some(self.sample(self.title.duration));
                continue;
            }
            self.at = self.next;
            self.next += (self.data.len() / ch) as i64;
            self.given = true;
            return Ok(true);
        }
    }

    /// Where `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.at as f64 / f64::from(self.fmt.rate.max(1))
    }

    /// Where damage was passed over since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.damage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bluray::stream::tests::{clip, disc, pcm, Made};
    use crate::mlp::made::{random_stream, Kind as Speakers, Plan, Rng, MLP};

    /// Made-up sound: its units, stamped from `at` on, what they are decoded to, and its rate and channels.
    struct Sound {
        units: Vec<(f64, Vec<u8>)>,
        samples: Vec<i32>,
        rate: u32,
        channels: usize,
    }

    impl Sound {
        /// The samples from one place to another, in seconds from its beginning.
        fn part(&self, from: f64, to: f64) -> &[i32] {
            let at = |secs: f64| ((secs * f64::from(self.rate)).round() as usize * self.channels).min(self.samples.len());
            &self.samples[at(from)..at(to)]
        }
    }

    fn truehd(seed: u64, rate_code: u8, six: u16, at: f64, units: usize) -> Sound {
        let kind = Speakers { truehd: true, six, eight: six, substreams: if six == 1 { 1 } else { 2 }, ..MLP };
        let units = random_stream(&mut Rng(seed), Plan { rate_code, assignment: 0, units, spare: 0, loud: false, kind });
        let (mut decoder, mut samples) = (crate::mlp::Decoder::new(), Vec::new());
        units.iter().for_each(|u| assert!(decoder.decode(u, &mut samples).is_ok()));
        let f = decoder.format().unwrap();
        Sound { samples, rate: f.rate, channels: f.channels(), units: units.into_iter().enumerate().map(|(i, u)| (at + i as f64 / 1200.0, u)).collect() }
    }

    fn dts(seed: u64, at: f64, packets: usize) -> Sound {
        let packets = crate::dts::made::for_a_file(seed, packets);
        let (mut decoder, mut samples) = (crate::dts::Decoder::new(), Vec::new());
        packets.iter().for_each(|p| assert!(decoder.decode(p, &mut samples).is_ok()));
        let f = decoder.format().unwrap();
        let lasts = samples.len() as f64 / f.channels() as f64 / f64::from(f.rate) / packets.len() as f64;
        Sound { samples, rate: f.rate, channels: f.channels(), units: packets.into_iter().enumerate().map(|(i, u)| (at + i as f64 * lasts, u)).collect() }
    }

    fn stereo(n: usize, code: u8, at: f64, packets: usize) -> Sound {
        let units = pcm(n, code, at, packets);
        let (mut unpacker, mut samples) = (lpcm::Unpacker::default(), Vec::new());
        units.iter().for_each(|(_, u)| assert!(unpacker.unpack(u, &mut samples).is_some()));
        Sound { units, samples, rate: if code == 1 { 48_000 } else { 96_000 }, channels: 2 }
    }

    /// Everything from `from` on, whose parts must follow each other.
    fn play(d: &mut Disc) -> (f64, Vec<i32>) {
        let (mut first, mut all) = (None, Vec::new());
        while d.read().unwrap() {
            let from = *first.get_or_insert(d.at());
            assert!((d.at() - from - (all.len() / d.fmt.channels as usize) as f64 / f64::from(d.fmt.rate)).abs() < 1e-9);
            all.extend_from_slice(&d.data);
        }
        (first.unwrap_or(-1.0), all)
    }

    /// Where two sounds differ first.
    fn differ(a: &[i32], b: &[i32]) -> Option<usize> {
        a.iter().zip(b).position(|(a, b)| a != b).or((a.len() != b.len()).then_some(a.len().min(b.len())))
    }

    fn open(clips: &[Made], from: f64) -> Disc {
        crate::config::with_atmos("", || Disc::new(disc(clips, lead), from)).unwrap()
    }

    /// What was wrong for songs that begin with a clip of their own: the clip before ends 0.24 s early and the new one's sound
    /// begins 2 s late. Each song has its own sound where it lies, silence where there is none, and nothing of the other's.
    #[test]
    fn songs_begin_and_end_where_they_should() {
        type Make = fn(u64, f64, f64) -> Sound;
        let kinds: [(&str, u8, Make); 3] = [
            ("truehd", units::TRUEHD, |n, at, secs| truehd(n + 1, 0, 0xf, at, (secs * 1200.0).round() as usize)),
            ("dts", units::DTS_MA, |n, at, secs| dts(6 * n + 1, at, (secs * 93.75).round() as usize)),
            ("pcm_bluray", units::PCM, |n, at, secs| stereo(n as usize, 1, at, (secs * 200.0).round() as usize)),
        ];
        for (name, coding, make) in kinds {
            // Whole units of all three.
            let (first, second) = (make(0, 600.0, 2.72), make(1, 602.08, 0.96));
            let made = [clip(600.0, 3.0, coding, first.units.clone()), clip(600.0, 3.2, coding, second.units.clone())];
            let (rate, ch) = (first.rate, first.channels);
            let mut want = first.samples.clone();
            assert_eq!(want.len(), (2.72 * f64::from(rate)).round() as usize * ch, "{name}");
            want.resize((5.08 * f64::from(rate)).round() as usize * ch, 0);
            want.extend(&second.samples);
            for from in [0.0, 3.0, 1.0, 2.71, 2.9, 4.0, 5.0799, 5.08, 5.5] {
                let mut d = open(&made, from);
                assert_eq!((d.codec.as_str(), d.fmt.rate, d.fmt.channels as usize), (name, rate, ch), "from {from}");
                for again in 0..2 {
                    let at = (from * f64::from(rate)).round() as usize;
                    let (start, got) = play(&mut d);
                    assert!((start - from).abs() < 0.6 / f64::from(rate), "{name} from {from}: {start}");
                    assert_eq!(differ(&got, &want[at * ch..]), None, "{name} from {from}, {again}");
                    d.seek(from).unwrap();
                }
            }
            if coding != units::TRUEHD {
                // These checks are right in made-up streams.
                let mut d = open(&made, 0.0);
                play(&mut d);
                assert!(d.damage().is_empty(), "{name}");
            }
        }
    }

    /// AC-3, E-AC-3 and DTS without a lossless part, against what the `ffmpeg` program makes of them: from the beginning, and from
    /// anywhere, where AC-3's noise for what it leaves out is another.
    #[test]
    fn lossy_sound() {
        let p = std::env::temp_dir().join(format!("barfoo-bd-lossy-{}", std::process::id()));
        let ffmpeg = |args: &[&str]| crate::config::tool("ffmpeg").args(["-v", "error", "-y"]).args(args).status().is_ok_and(|s| s.success());
        for (coding, name, encoder, kbps, samples) in [(units::AC3, "ac3", "ac3", 448, 1536), (units::EAC3, "eac3", "eac3", 768, 1536), (units::DTS, "dts", "dca", 1536, 512)] {
            let (file, raw) = (p.with_extension(name), p.with_extension(format!("{name}.raw")));
            let (f, r, rate) = (file.to_str().unwrap(), raw.to_str().unwrap(), format!("{kbps}k"));
            let made = ffmpeg(&["-f", "lavfi", "-i", "aevalsrc=0.3*sin(440*2*PI*t)|0.2*sin(777*2*PI*t)|0.1*sin(300*t*t)|0.1*sin(50*2*PI*t)|0.2*sin(1000*2*PI*t)|0.1*random(0):s=48000:c=5.1:d=4", "-c:a", encoder, "-b:a", &rate, "-strict", "-2", f])
                && ffmpeg(&["-i", f, "-f", "s32le", r]);
            if !made {
                eprintln!("no ffmpeg that makes {name} here: not tested");
                continue;
            }
            let mut input = crate::demux::Input::new(crate::demux::open_reader(crate::demux::Reader::new(std::io::Cursor::new(std::fs::read(&file).unwrap())).unwrap(), name, crate::demux::Want::Audio).unwrap(), 0);
            let want: Vec<i32> = std::fs::read(&raw).unwrap().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let _ = (std::fs::remove_file(&file), std::fs::remove_file(&raw));
            let (mut packet, mut units) = (Default::default(), Vec::new());
            while input.read(&mut packet).unwrap() {
                units.push((600.0 + units.len() as f64 * samples as f64 / 48_000.0, packet.data.clone()));
            }
            let frames = units.len() * samples;
            let made = [clip(600.0, frames as f64 / 48_000.0, coding, units)];
            for from in [0.0, 1.0, 2.345] {
                let mut d = open(&made, from);
                assert_eq!((d.codec.as_str(), d.fmt.rate, d.fmt.channels), (name, 48_000, 6));
                assert!((d.bit_rate as f64 / 1000.0 - f64::from(kbps)).abs() < f64::from(kbps) * 0.02, "{name}: {}", d.bit_rate);
                let (start, got) = play(&mut d);
                let at = (start * 48_000.0).round() as usize;
                assert!((start - from).abs() < 1e-4 && got.len() == (frames - at) * 6, "{name} from {from}: {start}, {} for {frames}", got.len() / 6);
                assert!(d.damage().is_empty(), "{name}");
                let off = got.iter().zip(&want[at * 6..]).map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs() / 2f64.powi(31)).fold(0.0, f64::max);
                assert!(off < if from == 0.0 { 1e-5 } else { 0.01 }, "{name} from {from}: {off}");
            }
        }
    }

    /// Sound that a clip's file has from before its beginning and from after its end isn't heard. The first unit is stamped a
    /// little before the clip, and has the only sync for a while.
    #[test]
    fn a_clip_begins_with_its_first_unit() {
        let early = 30.0 / units::CLOCK;
        let (a, b) = (truehd(3, 0, 0xf, 602.0 - early, 1300), truehd(4, 0, 0xf, 602.0 - early, 1300));
        let made = [clip(602.0, 1.0, units::TRUEHD, a.units.clone()), clip(602.0, 1.0, units::TRUEHD, b.units.clone())];
        for (song, sound) in [(0.0, &a), (1.0, &b)] {
            let mut d = open(&made, song);
            let got = play(&mut d).1;
            // 30 ticks are 16 samples.
            assert_eq!(differ(&got[..48_000 * 6], &sound.samples[16 * 6..48_016 * 6]), None, "{song}");
            assert_eq!(got.len(), 6 * 48_000 * if song == 0.0 { 2 } else { 1 });
        }
    }

    /// Stamps that are a tick or three off move nothing, wherever it is begun: not a sample is missing, put in or heard twice.
    #[test]
    fn rounded_times() {
        for ticks in [-3.0, -1.0, 1.0, 2.0, 3.0] {
            let at = 600.0 + ticks / units::CLOCK;
            for (coding, a, b) in [
                (units::TRUEHD, truehd(5, 0, 0xf, at, 1200), truehd(8, 0, 0xf, at, 1200)),
                (units::DTS_MA, dts(1, at, 96), dts(3, at, 96)),
                (units::PCM, stereo(0, 1, at, 200), stereo(1, 1, at, 200)),
            ] {
                let length = a.units.len() as f64 * (a.units[1].0 - a.units[0].0);
                let made = [clip(600.0, length, coding, a.units), clip(600.0, length, coding, b.units)];
                let whole = [a.samples, b.samples].concat();
                for from in [0.0, 0.3, 0.75, length, length + 0.3] {
                    let got = play(&mut open(&made, from)).1;
                    let at = (from * f64::from(a.rate)).round() as usize * a.channels;
                    assert_eq!(differ(&got, &whole[at..]), None, "{ticks}, {coding:x} from {from}");
                }
            }
        }
    }

    /// Something is missing in the middle of a clip, and it is begun right after that, where a decoder starts before it.
    #[test]
    fn after_a_gap() {
        for (coding, s) in [(units::TRUEHD, truehd(5, 0, 0xf, 600.0, 3600)), (units::DTS_MA, dts(3, 600.0, 282)), (units::PCM, stereo(0, 1, 600.0, 600))] {
            let gap = 601.0 - 1e-6..601.92 - 1e-6;
            let units: Vec<_> = s.units.iter().filter(|u| !gap.contains(&u.0)).cloned().collect();
            let mut want = s.samples.clone();
            let place = |secs: f64| (secs * f64::from(s.rate)).round() as usize * s.channels;
            // Up to the first unit that a decoder can begin with.
            let kept = |u: &(f64, Vec<u8>)| u.0 >= gap.end && (coding != units::TRUEHD || crate::mlp::has_sync(&u.1));
            let first = s.units.iter().find(|u| kept(u)).unwrap().0 - 600.0;
            let last = s.units.iter().rfind(|u| u.0 < gap.start).unwrap();
            want[place(last.0 - 600.0 + s.units[1].0 - s.units[0].0)..place(first)].fill(0);
            let made = [clip(600.0, 3.0, coding, units)];
            // DTS is only right again after some packets.
            want.truncate(place(3.0));
            let settled = if coding == units::DTS_MA { place(first)..place(first + 0.15) } else { 0..0 };
            want[settled.clone()].fill(0);
            for from in [0.0, 1.5, 1.95, first, first + 0.01] {
                let mut got = play(&mut open(&made, from)).1;
                let at = place(from);
                got.iter_mut().enumerate().filter(|(i, _)| settled.contains(&(i + at))).for_each(|(_, v)| *v = 0);
                assert_eq!(differ(&got, &want[at..]), None, "{coding:x} from {from}");
            }
        }
    }

    /// What can't be read ends in an error, and elsewhere there is sound all the same.
    #[test]
    fn back_from_what_cannot_be_read() {
        for (coding, s) in [(units::DTS_MA, dts(1, 600.0, 96)), (units::TRUEHD, truehd(1, 0, 0xf, 600.0, 1200))] {
            let whole = clip(600.0, 1.0, coding, s.units.clone());
            let mut d = open(&[whole.clone(), Made { hidden: true, ..whole.clone() }], 0.0);
            for _ in 0..2 {
                let mut got = Vec::new();
                let ended = loop {
                    match d.read() {
                        Ok(true) => got.extend_from_slice(&d.data),
                        ended => break ended,
                    }
                };
                assert!(ended.is_err_and(|e| e.to_string().contains("encrypted")));
                assert_eq!(differ(&got, s.part(0.0, 1.0)), None, "{coding:x}");
                d.seek(0.0).unwrap();
            }
        }
    }

    /// A place that can't be read isn't gone to, and nothing is missing where it was.
    #[test]
    fn a_failed_seek_plays_on() {
        for (coding, s) in [(units::DTS_MA, dts(1, 600.0, 96)), (units::TRUEHD, truehd(1, 0, 0xf, 600.0, 1200)), (units::PCM, stereo(0, 1, 600.0, 200))] {
            let whole = clip(600.0, 1.0, coding, s.units.clone());
            let mut d = open(&[whole.clone(), Made { hidden: true, ..whole.clone() }], 0.0);
            let (mut got, mut sought) = (Vec::new(), 0);
            while d.read().unwrap_or(false) {
                got.extend_from_slice(&d.data);
                if got.len() > (sought + 1) * s.samples.len() / 4 {
                    assert!(d.seek(1.5).is_err());
                    sought += 1;
                }
            }
            assert!(sought >= 2);
            assert_eq!(differ(&got, s.part(0.0, 1.0)), None, "{coding:x}");
        }
    }

    /// Clips in other codecs, rates and layouts: a song is what the clip is that it begins in, and plays on to the end.
    #[test]
    fn each_clip_in_a_format_of_its_own() {
        let sounds = [truehd(1, 0, 0xf, 600.0, 1440), stereo(1, 4, 4200.0, 240), dts(1, 600.0, 120), truehd(2, 1, 1, 600.0, 1440), stereo(4, 1, 4000.0, 240)];
        let codings = [units::TRUEHD, units::PCM, units::DTS_MA, units::TRUEHD, units::PCM];
        // The tables may still say what the first clip has.
        for told in [false, true] {
            let made: Vec<Made> = sounds.iter().zip(codings).map(|(s, c)| {
                let length = s.units.len() as f64 * (s.units[1].0 - s.units[0].0);
                clip(s.units[0].0, length, if told { units::TRUEHD } else { c }, s.units.clone())
            }).collect();
            let mut start = 0.0;
            let total: f64 = made.iter().map(|m| m.length).sum();
            for (i, (s, m)) in sounds.iter().zip(&made).enumerate() {
                let mut d = open(&made, start);
                assert_eq!((d.fmt.rate, d.fmt.channels as usize), (s.rate, s.channels), "{told} {i}");
                assert_eq!(d.codec, ["truehd", "pcm_bluray", "dts", "truehd", "pcm_bluray"][i]);
                let (at, got) = play(&mut d);
                assert!((at - start).abs() < 1e-5);
                assert!(got[..s.samples.len()] == s.samples, "{told} {i}: a song in its own format");
                assert_eq!(got.len(), ((total - start) * f64::from(s.rate)).round() as usize * s.channels, "{told} {i}");
                if i > 0 && sounds[i - 1].channels == 2 {
                    // Heard in the other's format all the same.
                    let mut d = open(&made, start - 0.1);
                    let got = play(&mut d).1;
                    assert!(got[d.fmt.rate as usize / 5 * 2..].iter().any(|v| *v != 0));
                }
                start += m.length;
            }
        }
    }

    /// The end of a song goes on into the next clip where both are one recording, sample for sample.
    #[test]
    fn a_recording_cut_into_clips() {
        for (coding, s, cut) in [(units::TRUEHD, truehd(5, 0, 0xf, 600.0, 3600), 1100), (units::DTS_MA, dts(3, 600.0, 280), 90), (units::PCM, stereo(0, 1, 600.0, 600), 210)] {
            let length = s.units[1].0 - s.units[0].0;
            let border = cut as f64 * length;
            let whole = s.units.len() as f64 * length;
            let made = [clip(600.0, border, coding, s.units[..cut].to_vec()), clip(600.0 + border, whole - border, coding, s.units[cut..].to_vec())];
            for from in [0.0, border, border - 0.01, border + 0.02] {
                let got = play(&mut open(&made, from)).1;
                assert_eq!(differ(&got, s.part(from, whole)), None, "{coding:x} from {from}");
            }
        }
    }

    /// A clip that nothing can be decoded in is silence of its length, and found to be so soon.
    #[test]
    fn a_clip_that_cannot_be_decoded() {
        let sound = truehd(6, 0, 0xf, 600.0, 1200);
        let units: Vec<_> = truehd(7, 0, 0xf, 600.0, 14_400).units.into_iter().filter(|u| !crate::mlp::has_sync(&u.1)).collect();
        let last = stereo(2, 1, 600.0, 200);
        let made = [clip(600.0, 1.0, units::TRUEHD, sound.units.clone()), clip(600.0, 12.0, units::TRUEHD, units), clip(600.0, 1.0, units::PCM, last.units)];
        let mut d = open(&made, 0.0);
        let got = play(&mut d).1;
        assert!(got.len() == 14 * 48_000 * 6 && got[..48_000 * 6] == sound.samples);
        assert!(got[48_000 * 6..13 * 48_000 * 6].iter().all(|v| *v == 0));
        assert!(got[13 * 48_000 * 6..].chunks_exact(6).zip(last.samples.chunks_exact(2)).all(|(a, b)| a[..2] == *b));
        // With nothing after it either the beginning tells the format.
        assert_eq!(open(&made, 2.0).fmt.channels, 2);
        let mut d = open(&made[..2], 2.0);
        assert_eq!((d.fmt.rate, d.fmt.channels), (48_000, 6));
        let got = play(&mut d).1;
        assert!(!got.is_empty() && got.len() <= 11 * 48_000 * 6 && got.iter().all(|v| *v == 0));
        // With nothing else on the disc it is refused.
        assert!(Disc::new(disc(&made[1..2], lead), 0.0).is_err());
    }

    /// Objects are told where they are a few times a second, so that decoding begins earlier; but not in another clip.
    #[test]
    fn atmos_songs_begin_with_their_clip() {
        let sound = |seed: u64| -> Vec<(f64, Vec<u8>)> {
            let plan = Plan { rate_code: 0, assignment: 0, units: 2400, spare: 0, loud: false, kind: Speakers::atmos(&mut Rng(8)) };
            random_stream(&mut Rng(seed), plan).into_iter().enumerate().map(|(i, u)| (600.0 + i as f64 / 1200.0, u)).collect()
        };
        let made = [clip(600.0, 2.0, units::TRUEHD, sound(1)), clip(600.0, 2.0, units::TRUEHD, sound(2))];
        crate::config::with_atmos("7.1.4", || {
            let mut both = Disc::new(disc(&made, lead_atmos), 2.0).unwrap();
            let mut alone = Disc::new(disc(&made[1..], lead_atmos), 0.0).unwrap();
            assert_eq!((both.fmt.channels, alone.fmt.channels), (12, 12));
            let (a, b) = (play(&mut both), play(&mut alone));
            assert!(a.0 == 2.0 && b.0 == 0.0 && a.1 == b.1 && a.1.len() == 96_000 * 12);
        });
    }
}
