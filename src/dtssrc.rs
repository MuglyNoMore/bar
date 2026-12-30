//! DTS-HD Master Audio for the decoder: the packets of a Blu-ray's clip or a file, decoded by
//! barfoo's own decoder (`dts`). Streams without the lossless part, and those of a kind barfoo doesn't
//! decode, are for FFmpeg's.

use crate::bluray::stream::Run;
use crate::decode::PcmFormat;
use crate::demux::{self, Input};
use crate::dts;
use crate::fit::{Fit, Kind};
use crate::mlpsrc::{end_of, trim, with_passed};
use crate::bluray::units::DTS;
use anyhow::{bail, Result};
use std::collections::VecDeque;

#[derive(Default)]
struct Packet {
    data: Vec<u8>,
    /// Where it lies in seconds, when that is known.
    time: Option<f64>,
    /// It is a disc's next clip's first.
    joined: bool,
    /// Where the sound ends in it, if it does.
    end: Option<f64>,
}

/// Where the packets come from.
enum Packets {
    /// A file's. Nothing after `end` is heard, a time in seconds. `packet` is only for its memory.
    File { input: Box<Input>, packet: demux::Packet, end: Option<f64> },
    /// A Blu-ray's, as far as they go on from each other. The clip that the last one was from.
    Run { run: Box<Run>, clip: Option<usize> },
}

pub struct Dts {
    packets: Packets,
    decoder: dts::Decoder,
    pub fmt: PcmFormat,
    /// Packets read ahead, with their times.
    ahead: VecDeque<Packet>,
    /// The last one's memory, for the next.
    packet: Packet,
    /// Lossless audio came since the start or the last seek. Until then packets that can't be
    /// decoded are passed over, and what is lossy isn't damage.
    settled: bool,
    /// Something was given since then, if only the core's sound.
    given: bool,
    /// Samples per channel since `base`, a time in seconds. The packets give their own time until
    /// it is settled.
    base: f64,
    count: u64,
    /// Where the next packet lies: a resampler gives its samples later than it gets them.
    next: f64,
    /// How long the last packet that could be decoded is, in seconds.
    unit: f64,
    /// What the last packet was decoded to, and what brings it to `fmt`.
    kind: Option<Kind>,
    fit: Fit,
    /// The last packet's time.
    stamp: Option<f64>,
    /// How much that can't be decoded was passed over since the last `go`, in seconds.
    passed: f64,
    /// The packet last read, interleaved and left-justified, and where it starts.
    pub data: Vec<i32>,
    at: f64,
    damage: Vec<f64>,
}

/// How many packets may come before the first lossless one, which has the format.
const SEARCH: usize = 64;
/// What the parts beside the core begin with.
const EXTENSION: [u8; 4] = [0x64, 0x58, 0x20, 0x25];
/// Seconds decoded before the place sought. The core's bands are predicted from their past, which
/// is right again after a few packets.
pub const PREROLL: f64 = 0.5;

impl Dts {
    /// The DTS that `input` was opened for. It comes back, at its beginning, when it has no lossless part that can be decoded: it is
    /// one for libavcodec then.
    pub fn file(input: Input) -> Result<std::result::Result<Self, Input>> {
        let p = &input.stream().params;
        if p.codec != Some(demux::Codec::Dts) || p.dts != demux::Dts::Lossless {
            return Ok(Err(input));
        }
        let end = end_of(&input);
        let mut s = Self::new(Packets::File { input: Box::new(input), packet: Default::default(), end });
        // The packets before the first lossless one are to come in its format too.
        while s.kind.is_none() && s.ahead.len() < SEARCH {
            let mut packet = Packet::default();
            if !s.take(&mut packet)? {
                break;
            }
            let got = s.decode(&packet.data);
            s.ahead.push_back(packet);
            if matches!(got, Err(dts::Error::Unsupported(_))) {
                s.kind = None;
                break;
            }
        }
        if s.kind.is_none() {
            let Packets::File { mut input, .. } = s.packets else { unreachable!() };
            input.seek(0.0)?;
            // It is found again.
            input.damage();
            return Ok(Err(*input));
        }
        s.decoder.reset();
        s.ready().map(Ok).ok_or_else(|| anyhow::anyhow!("no lossless DTS"))
    }

    /// What goes on from one packet to the next on a Blu-ray. It comes back, as it was, when it is for FFmpeg.
    pub fn run(mut run: Run) -> Result<std::result::Result<Self, Run>> {
        let mut units = Vec::new();
        let mut trial = Self::new(Packets::Run { run: Box::default(), clip: None });
        while trial.kind.is_none() && units.len() < SEARCH {
            let unit = match run.next() {
                Ok(Some(unit)) => unit,
                Ok(None) => break,
                Err(e) => {
                    // After the units before it.
                    run.fail(e);
                    break;
                }
            };
            // Of these there may be none with the lossless part at all.
            let plain = unit.coding == DTS && !unit.data.windows(4).any(|w| w == EXTENSION);
            let got = trial.decode(&unit.data);
            units.push(unit);
            if plain || matches!(got, Err(dts::Error::Unsupported(_))) {
                break;
            }
            trial.data.clear();
        }
        run.back(units.into_iter());
        trial.decoder.reset();
        Ok(match trial.ready() {
            Some(s) => Ok(Dts { packets: Packets::Run { run: Box::new(run), clip: None }, ..s }),
            None => Err(run),
        })
    }

    /// The Blu-ray's stream, which is taken from here for what comes after.
    pub fn blu_ray(&mut self) -> &mut Run {
        if !matches!(self.packets, Packets::Run { .. }) {
            self.packets = Packets::Run { run: Box::default(), clip: None };
        }
        let Packets::Run { run, .. } = &mut self.packets else { unreachable!() };
        run
    }

    fn new(packets: Packets) -> Self {
        Dts {
            packets,
            decoder: dts::Decoder::new(),
            fmt: PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None },
            ahead: VecDeque::new(),
            packet: Packet::default(),
            settled: false,
            given: false,
            base: 0.0,
            count: 0,
            next: 0.0,
            unit: 0.0,
            kind: None,
            fit: Fit::default(),
            stamp: None,
            passed: 0.0,
            data: Vec::new(),
            at: 0.0,
            damage: Vec::new(),
        }
    }

    /// Everything is delivered in the format that was found, if one was.
    fn ready(mut self) -> Option<Self> {
        self.fmt = self.kind.as_ref()?.format();
        Some(self)
    }

    /// The next packet into `to`, whose memory is used again, and its time when it has one. False at the end.
    fn take(&mut self, to: &mut Packet) -> Result<bool> {
        match &mut self.packets {
            Packets::File { input, packet, .. } => {
                if !input.read(packet)? {
                    return Ok(false);
                }
                std::mem::swap(&mut to.data, &mut packet.data);
                let secs = |t: i64| input.stream().seconds(t);
                to.time = packet.time.map(secs);
                (to.joined, to.end) = (false, packet.end.map(secs));
                Ok(true)
            }
            Packets::Run { run, clip } => {
                let Some(u) = run.next()? else { return Ok(false) };
                let joined = clip.replace(u.clip).is_some_and(|c| c != u.clip);
                *to = Packet { data: u.data, time: Some(u.time), joined, end: None };
                Ok(true)
            }
        }
    }

    /// Decode a packet and add its samples to `data`. Says whether all of it is right.
    fn decode(&mut self, packet: &[u8]) -> std::result::Result<bool, dts::Error> {
        let start = self.data.len();
        let mut got = self.decoder.decode(packet, &mut self.data);
        if matches!(got, Err(dts::Error::Changed)) {
            // A clip encoded by itself, in another format.
            self.data.truncate(start);
            self.decoder = dts::Decoder::new();
            got = self.decoder.decode(packet, &mut self.data);
        }
        let got = got?;
        self.kind = self.decoder.format().map(|f| Kind { rate: f.rate, bits: f.bits, chmap: f.chmap() });
        if let Some(k) = &self.kind {
            self.unit = got.samples as f64 / k.rate as f64;
        }
        Ok(got.sound)
    }

    /// Decode the next packet into `data`. False at the end.
    pub fn read(&mut self) -> Result<bool> {
        self.data.clear();
        let (file, whole) = if let Packets::File { end, .. } = &self.packets { (true, *end) } else { (false, None) };
        loop {
            let mut packet = std::mem::take(&mut self.packet);
            let there = match self.ahead.pop_front() {
                Some(p) => {
                    packet = p;
                    true
                }
                None => self.take(&mut packet)?,
            };
            let rate = self.fmt.rate.max(1) as f64;
            if !there {
                self.fit.finish(&mut self.data, &self.fmt)?;
                (self.at, self.count) = (self.base + self.count as f64 / rate, 0);
                if file {
                    self.at = trim(&mut self.data, 0, self.at, whole, &self.fmt);
                }
                return Ok(!self.data.is_empty());
            }
            let Packet { time, joined, end, .. } = packet;
            if let Some(t) = time.filter(|_| !self.settled) {
                self.place(t);
            }
            let since = time.zip(self.stamp).map(|(t, last)| t - last);
            self.stamp = time.or(self.stamp);
            let mut unit = None;
            let (mut heard, lies) = (self.base + self.count as f64 / rate, self.next);
            if whole.is_some_and(|e| heard >= e) {
                return Ok(false);
            }
            let got = self.decode(&packet.data);
            self.packet = packet;
            match got {
                Ok(sound) => {
                    // Of a disc's next clip the first packet has nothing before it.
                    if self.settled && !sound && !joined {
                        self.damage.push(lies);
                    }
                    self.settled |= sound;
                    if let Some(kind) = &self.kind {
                        self.fit.run(&mut self.data, 0, kind, &self.fmt)?;
                    }
                }
                // Once something was decoded that is damage, as the header has no check.
                Err(e @ dts::Error::Unsupported(_)) if self.kind.is_none() => return Err(e.into()),
                Err(_) => {
                    self.data.clear();
                    // Packets that come faster aren't DTS.
                    let long = since.filter(|s| *s > 0.0 && *s < 0.9 * self.unit).unwrap_or(self.unit);
                    unit = Some(long);
                    let mut samples = (long * rate).round() as usize;
                    // Nothing for longer than a seek passes over: that is how it is here.
                    if !self.given {
                        self.passed += long;
                    }
                    if !self.settled && self.passed > 2.0 * PREROLL {
                        // What was passed over is silence, too.
                        self.settled = true;
                        samples = (self.passed * rate).round() as usize;
                        heard -= self.passed - long;
                        self.place(heard);
                        self.next = lies;
                    }
                    if self.settled || self.given {
                        // Silence for its length, so that what follows keeps its time.
                        self.damage.push(lies);
                        self.fit.finish(&mut self.data, &self.fmt)?;
                        self.data.resize(self.data.len() + samples * self.fmt.channels as usize, 0);
                    } else {
                        // Not heard, but what follows is that much later.
                        self.count += samples as u64;
                    }
                }
            }
            self.next += unit.unwrap_or(self.unit);
            self.count += (self.data.len() / self.fmt.channels as usize) as u64;
            if file {
                heard = trim(&mut self.data, 0, heard, end.into_iter().chain(whole).reduce(f64::min), &self.fmt);
            }
            self.at = heard;
            if !self.data.is_empty() {
                self.given = true;
                return Ok(true);
            }
        }
    }

    /// The next packet lies at `secs`.
    fn place(&mut self, secs: f64) {
        (self.base, self.count, self.next) = (secs, 0, secs);
    }

    /// Where `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.at
    }

    /// Where damage was passed over since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        let found = std::mem::take(&mut self.damage);
        if let Packets::File { input, .. } = &mut self.packets { with_passed(found, input.damage()) } else { found }
    }

    pub fn duration(&self) -> Option<f64> {
        match &self.packets {
            Packets::File { input, .. } => input.sure_length(),
            Packets::Run { .. } => None,
        }
    }

    /// Go to a place somewhat before `secs`: `at` tells where, after the next `read`. Not on Blu-rays,
    /// whose streams are sought before they come here.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        match &mut self.packets {
            // It begins early enough by itself (`demux::preroll`).
            Packets::File { input, .. } => input.seek(secs)?,
            Packets::Run { .. } => bail!("only its stream can be sought in"),
        }
        self.ahead.clear();
        self.place(secs);
        self.fit.reset();
        self.stamp = None;
        (self.settled, self.given, self.passed) = (false, false, 0.0);
        self.decoder.reset();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::{Codec, Length, Params};
    use crate::mlpsrc::tests::{held_with, in_container, in_memory};

    fn rest(d: &mut Dts) -> (f64, Vec<i32>) {
        let (mut first, mut all) = (None, Vec::new());
        while d.read().unwrap() {
            let from = *first.get_or_insert(d.at());
            assert!((d.at() - from - (all.len() / d.fmt.channels as usize) as f64 / f64::from(d.fmt.rate)).abs() < 1e-6, "{} after {from}", d.at());
            all.extend_from_slice(&d.data);
        }
        (first.unwrap_or(-1.0), all)
    }

    fn decoded(packets: &[Vec<u8>]) -> (Vec<i32>, dts::Format) {
        let (mut decoder, mut samples) = (dts::Decoder::new(), Vec::new());
        packets.iter().for_each(|p| assert!(decoder.decode(p, &mut samples).is_ok()));
        (samples, decoder.format().unwrap().clone())
    }

    /// The same samples come out of a bare file, Matroska and a transport stream, whole and from anywhere in them.
    #[test]
    fn files_come_out_whole() {
        for seed in 1..=4 {
            let packets = crate::dts::made::for_a_file(seed, 300);
            let (samples, f) = decoded(&packets);
            let (rate, ch) = (f64::from(f.rate), f.channels());
            let bare = packets.concat();
            let mut files = vec![("dts", bare.clone())];
            for container in ["mka", "m2ts"] {
                files.extend(in_container(&bare, "dts", container).map(|f| (container, f)));
            }
            for (name, file) in files {
                let mut d = Dts::file(in_memory(file, name)).unwrap().ok().unwrap();
                assert_eq!((d.fmt.rate, &d.fmt.chmap), (f.rate, &f.chmap()));
                assert!(rest(&mut d) == (0.0, samples.clone()), "{name} {seed}");
                assert!(d.damage().is_empty());
                // By itself it doesn't say how long it is.
                let length = (samples.len() / ch) as f64 / rate;
                assert!(d.duration().map_or(name == "dts", |l| (l - length).abs() < 0.003), "{name} {seed}: {:?} for {length}", d.duration());
                for secs in [length / 2.0, 0.001, length - 0.01, 0.7, 0.0] {
                    d.seek(secs).unwrap();
                    let (at, got) = rest(&mut d);
                    // (A transport stream this small is read from anywhere.) What comes before the place wanted is only right once the core's bands have found their feet.
                    let (from, to) = ((at * rate).round() as usize * ch, (secs * rate).round() as usize * ch);
                    assert!(at <= secs + 1e-9 && (at > secs - 0.6 || name == "m2ts") && got.len() == samples.len() - from, "{name} {seed}: {at} for {secs}");
                    assert!(got[to - from..] == samples[to..], "{name} {seed} from {secs}");
                }
            }
        }
    }

    /// Packets before 0 and after the end aren't heard, nor what the last packet's own end leaves out.
    #[test]
    fn only_what_lies_inside_is_heard() {
        let packets = crate::dts::made::for_a_file(1, 200);
        let (samples, f) = decoded(&packets);
        let ch = f.channels();
        let params = Params { codec: Some(Codec::Dts), rate: f.rate, channels: ch as u16, dts: demux::Dts::Lossless, ..Default::default() };
        let whole = (samples.len() / ch) as i64;
        for (before, length, end) in [(0, whole, None), (700, whole - 700 - 333, None), (0, 40_000, None), (0, whole, Some(whole - 13)), (90, whole, Some(whole - 90 - 41))] {
            let to = end.unwrap_or(length).min(length);
            let want = &samples[before as usize * ch..(before + to) as usize * ch];
            let input = held_with(params.clone(), packets.clone(), 512, -before, if end.is_some() { Length::Given(length) } else { Length::Exact(length) }, |_| true, end, vec![]);
            let mut d = Dts::file(input).unwrap().ok().unwrap();
            assert!(rest(&mut d) == (0.0, want.to_vec()), "{before} before, {length}, {end:?}");
            d.seek(0.8).unwrap();
            let (at, got) = rest(&mut d);
            let from = (0.8 * 48_000.0f64 - (at * 48_000.0).round()) as usize * ch;
            assert!(at <= 0.8 && got[from..] == want[38_400 * ch..], "{before} before, {at}");
        }
    }

    /// What isn't for barfoo's decoder comes back as it was given, with its first packet still to come.
    #[test]
    fn what_comes_back_is_at_its_beginning() {
        // Something was passed over before the first packet, which is told once.
        let lossless = |p: &[Vec<u8>]| held_with(Params { codec: Some(Codec::Dts), rate: 48_000, channels: 8, dts: demux::Dts::Lossless, ..Default::default() }, p.to_vec(), 512, 0, Length::Unknown, |_| true, None, vec![0]);
        // Something that barfoo's decoder doesn't know, a core that is said to have more, and one that isn't.
        let other = crate::dts::made::for_a_file(5, 50);
        let core: Vec<Vec<u8>> = crate::dts::made::for_a_file(1, 90).into_iter().map(|p| {
            let size = (usize::from(p[5] & 3) << 12 | usize::from(p[6]) << 4 | usize::from(p[7]) >> 4) + 1;
            p[..size].to_vec()
        }).collect();
        for (packets, input) in [(&other, lossless(&other)), (&core, lossless(&core)), (&core, in_memory(core.concat(), "dts"))] {
            let Err(mut back) = Dts::file(input).unwrap() else { panic!("taken") };
            let (mut p, mut n) = (demux::Packet::default(), 0);
            assert!(back.damage().is_empty());
            while back.read(&mut p).unwrap() {
                assert!(p.data == packets[n] && p.time == Some(512 * n as i64), "{n}");
                n += 1;
            }
            assert_eq!(n, packets.len());
        }
    }

    /// Packets that can't be decoded where a seek begins to read aren't heard, but have their time.
    #[test]
    fn what_a_seek_passes_over_has_its_time() {
        for seed in 1..=4 {
            let packets = crate::dts::made::for_a_file(seed, 20);
            let mut d = Dts::file(in_memory(packets.concat(), "dts")).unwrap().ok().unwrap();
            for bad in 0..3 {
                d.seek(0.0).unwrap();
                // Only the first has a time.
                d.ahead = packets[bad..].iter().map(|p| Packet { data: p.clone(), ..Default::default() }).collect();
                d.ahead[0].time = Some(1.0);
                d.ahead.iter_mut().take(bad).for_each(|p| p.data.truncate(6));
                assert!(d.read().unwrap());
                let late = (d.at() - 1.0) * d.fmt.rate as f64;
                assert_eq!(late.round() as usize, bad * (d.unit * d.fmt.rate as f64).round() as usize, "{seed}, {bad} passed over");
            }
        }
    }

    /// A core's header has no check: a wrong bit in it is damage in one packet, not the end of the track.
    #[test]
    fn a_wrong_bit_in_a_header() {
        for seed in [1, 2, 4] {
            let packets = crate::dts::made::for_a_file(seed, 40);
            let mut d = Dts::file(in_memory(packets.concat(), "dts")).unwrap().ok().unwrap();
            let mut play = |packets: &[Vec<u8>]| {
                d.seek(0.0).unwrap();
                while d.take(&mut Packet::default()).unwrap() {}
                d.ahead = packets.iter().map(|p| Packet { data: p.clone(), ..Default::default() }).collect();
                d.ahead[0].time = Some(0.0);
                d.damage();
                let mut all = Vec::new();
                while d.read().unwrap() {
                    all.extend_from_slice(&d.data);
                }
                (all, d.damage())
            };
            let (whole, damage) = play(&packets);
            assert!(damage.is_empty() && !whole.is_empty());
            let unit = whole.len() / 40;
            for (byte, bit) in [(4, 0x40), (4, 0x04), (5, 0x04), (5, 0x10), (8, 0x08)] {
                let mut bad = packets.clone();
                bad[20][byte] ^= bit;
                let (got, damage) = play(&bad);
                assert_eq!(got.len(), whole.len(), "{seed}, byte {byte}, {bit:x}");
                assert!(got[..19 * unit] == whole[..19 * unit] && got[30 * unit..] == whole[30 * unit..], "{seed}, byte {byte}, {bit:x}");
                assert!(!damage.is_empty(), "{seed}, byte {byte}, {bit:x}");
            }
        }
    }

    /// A damaged packet between those that only have a core, before the first lossless one, is silence for its length.
    #[test]
    fn damage_before_anything_lossless() {
        let packets = crate::dts::made::for_a_file(1, 30);
        let mut d = Dts::file(in_memory(packets.concat(), "dts")).unwrap().ok().unwrap();
        let unit = 512 * usize::from(d.fmt.channels);
        let mut play = |bad: Option<usize>| {
            d.seek(0.0).unwrap();
            while d.take(&mut Packet::default()).unwrap() {}
            d.ahead = packets.iter().enumerate().map(|(i, p)| Packet { data: p.clone(), time: Some(i as f64 * 512.0 / 48_000.0), ..Default::default() }).collect();
            for p in d.ahead.iter_mut().take(4) {
                let size = (usize::from(p.data[5] & 3) << 12 | usize::from(p.data[6]) << 4 | usize::from(p.data[7]) >> 4) + 1;
                p.data.truncate(size);
            }
            if let Some(bad) = bad {
                d.ahead[bad].data.truncate(6);
            }
            d.damage();
            (rest(&mut d).1, d.damage().len())
        };
        let whole = play(None);
        assert_eq!((whole.0.len(), whole.1), (30 * unit, 0));
        for bad in 1..4 {
            let got = play(Some(bad));
            assert_eq!((got.0.len(), got.1), (30 * unit, 1), "{bad}");
            assert!(got.0[..bad * unit] == whole.0[..bad * unit] && got.0[bad * unit..][..unit].iter().all(|v| *v == 0), "{bad}");
            assert!(got.0[20 * unit..] == whole.0[20 * unit..], "{bad}");
        }
    }

    /// A clip at another rate is heard at the track's, as long as it is.
    #[test]
    fn a_clip_at_another_rate() {
        for (first, second) in [(1, 2), (2, 1)] {
            let (a, b) = (crate::dts::made::for_a_file(first, 20), crate::dts::made::for_a_file(second, 20));
            let mut d = Dts::file(in_memory(a.concat(), "dts")).unwrap().ok().unwrap();
            let mut alone = Vec::new();
            while d.read().unwrap() {
                alone.extend_from_slice(&d.data);
            }
            let fmt = d.fmt.clone();
            d.seek(0.0).unwrap();
            d.ahead = a.iter().chain(&b).chain(&a).map(|p| Packet { data: p.clone(), ..Default::default() }).collect();
            d.ahead[0].time = Some(0.0);
            // The file's own packets aren't to follow.
            while d.take(&mut Packet::default()).unwrap() {}
            let mut all = Vec::new();
            while d.read().unwrap() {
                all.extend_from_slice(&d.data);
            }
            assert_eq!((d.fmt.rate, d.fmt.channels, d.fmt.bits), (fmt.rate, fmt.channels, fmt.bits));
            assert!(all[..alone.len()] == alone[..], "{first}: what was before the change");
            // Both streams have packets of the same length, and the first comes again: nothing of the other's end is lost.
            assert_eq!(all.len(), 3 * alone.len(), "{first}");
            let (other, again) = all[alone.len()..].split_at(alone.len());
            assert!(again == alone, "{first}: what was after it");
            assert!(other.iter().any(|v| *v != 0) && all.iter().all(|v| v & 0xff == 0));
        }
    }
}
