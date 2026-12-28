//! DTS-HD Master Audio for the decoder: the packets of a Blu-ray playlist or a file, decoded by
//! barfoo's own decoder (`dts`). FFmpeg only takes the packets out. Streams without the lossless
//! part, and those of a kind barfoo doesn't decode, stay with FFmpeg's decoder.

use crate::decode::{PcmFormat, Resampler};
use crate::dts;
use crate::mlpsrc::{first_time, remix};
use anyhow::{bail, Result};
use ffmpeg_next as ff;
use std::collections::VecDeque;

struct Packet {
    data: Vec<u8>,
    /// Where it lies, when that is known.
    time: Option<f64>,
    /// The time it came with, in seconds.
    stamp: Option<f64>,
}

/// Where another clip of a disc begins that was encoded by itself.
#[derive(Clone, Copy)]
struct Join {
    /// Which clip it is.
    clip: usize,
    /// What its times are ahead of the playlist's.
    start: f64,
    /// Where its first packet lies, and from where on it is heard.
    at: f64,
    from: f64,
}

/// What a packet was decoded to.
#[derive(Clone, Debug, PartialEq)]
struct Kind {
    rate: u32,
    bits: u16,
    chmap: Vec<i32>,
}

/// Brings what a disc's clip in another format has to the one the track began in.
struct Converter {
    from: Kind,
    weights: Option<Vec<Vec<f64>>>,
    resampler: Option<Resampler>,
}

pub struct Dts {
    ictx: ff::format::context::Input,
    stream: usize,
    tb: f64,
    /// Of the file, or of the disc's clip being read.
    start: f64,
    length: Option<f64>,
    /// For a Blu-ray playlist, which is sought by libbluray's entry points.
    bd: Option<Box<crate::bluray::Seeker>>,
    decoder: dts::Decoder,
    pub fmt: PcmFormat,
    /// Packets read ahead, with their times.
    ahead: VecDeque<Packet>,
    /// Lossless audio came since the start or the last seek. Until then packets that can't be
    /// decoded are passed over, and what is lossy isn't damage.
    settled: bool,
    /// Samples per channel since `base`, a time in seconds. The packets give their own time until
    /// it is settled.
    base: f64,
    count: u64,
    /// Where the next packet lies: a resampler gives its samples later than it gets them.
    next: f64,
    /// How long the last packet that could be decoded is, in seconds.
    unit: f64,
    /// The same for the last DTS packet alone.
    dts_unit: f64,
    /// What the last packet was decoded to.
    kind: Option<Kind>,
    /// A disc: its clips may have PCM where the playlist says DTS.
    pcm: bool,
    /// Which of the disc's clips is read, and the last time that came in it.
    clip: usize,
    stamp: Option<f64>,
    /// How much that can't be decoded was passed over since the last `go`, in seconds.
    passed: f64,
    join: Option<Join>,
    /// What is before this isn't heard: a clip may have sound from before its beginning.
    from: f64,
    converter: Option<Converter>,
    /// The packet last read, interleaved and left-justified, and where it starts.
    pub data: Vec<i32>,
    at: f64,
    damage: Vec<f64>,
}

/// How many packets may come before the first lossless one, which has the format.
const SEARCH: usize = 64;
/// How many packets are read after a seek to learn its time.
const AHEAD: usize = 32;
/// Seconds decoded before the place sought. The core's bands are predicted from their past, which
/// is right again after a few packets.
const PREROLL: f64 = 0.5;

/// Times on discs are whole numbers of 1/90000 s. What differs by more is another time.
const TICKS: f64 = 3.0 / 90_000.0;
/// How far from a junction the clips' sound may end and begin, in seconds.
const NEAR: f64 = 0.25;

/// A Blu-ray's PCM packet: what it holds, and its samples, a frame's channels in the order they are
/// stored in. With an odd number of channels a silent one follows. None if it isn't one.
fn lpcm(packet: &[u8]) -> Option<(Kind, &'static [usize], &[u8])> {
    let (head, samples) = packet.split_at_checked(4)?;
    if u16::from_be_bytes([head[0], head[1]]) as usize != samples.len() || samples.is_empty() {
        return None;
    }
    // FFmpeg's ids in the output's order, and which of them each stored channel is.
    let (chmap, order): (&[i32], &'static [usize]) = match head[2] >> 4 {
        1 => (&[2], &[0]),
        3 => (&[0, 1], &[0, 1]),
        4 => (&[0, 1, 2], &[0, 1, 2]),
        5 => (&[0, 1, 8], &[0, 1, 2]),
        6 => (&[0, 1, 2, 8], &[0, 1, 2, 3]),
        7 => (&[0, 1, 9, 10], &[0, 1, 2, 3]),
        8 => (&[0, 1, 2, 9, 10], &[0, 1, 2, 3, 4]),
        9 => (&[0, 1, 2, 3, 9, 10], &[0, 1, 2, 4, 5, 3]),
        10 => (&[0, 1, 2, 4, 5, 9, 10], &[0, 1, 2, 5, 3, 4, 6]),
        11 => (&[0, 1, 2, 3, 4, 5, 9, 10], &[0, 1, 2, 6, 4, 5, 7, 3]),
        _ => return None,
    };
    let rate = match head[2] & 15 {
        1 => 48_000,
        4 => 96_000,
        5 => 192_000,
        _ => return None,
    };
    let bits = match head[3] >> 6 {
        1 => 16,
        2 => 20,
        3 => 24,
        _ => return None,
    };
    let frame = chmap.len().next_multiple_of(2) * if bits == 16 { 2 } else { 3 };
    (samples.len() % frame == 0).then(|| (Kind { rate, bits, chmap: chmap.to_vec() }, order, samples))
}

/// Is a Blu-ray's packet PCM, whatever its playlist says?
pub fn is_lpcm(packet: &[u8]) -> bool {
    lpcm(packet).is_some()
}

/// Add such a packet's samples to `out`, left-justified. Says how many there are of each channel.
fn unpack(kind: &Kind, order: &[usize], samples: &[u8], out: &mut Vec<i32>) -> usize {
    let (ch, width) = (kind.chmap.len(), if kind.bits == 16 { 2 } else { 3 });
    let frames = samples.chunks_exact(ch.next_multiple_of(2) * width);
    let (count, start) = (frames.len(), out.len());
    out.resize(start + count * ch, 0);
    for (to, from) in out[start..].chunks_exact_mut(ch).zip(frames) {
        for (&c, v) in order.iter().zip(from.chunks_exact(width)) {
            to[c] = i32::from_be_bytes([v[0], v[1], if width == 3 { v[2] } else { 0 }, 0]);
        }
    }
    count
}

/// Where the packet after one that ends at `end` begins another of the `clips` than `clip`, encoded by
/// itself. Its `stamp` tells: it doesn't go on where the clip with `start` is, or that is over.
fn join(clips: &[crate::bluray::Clip], clip: usize, start: f64, end: f64, stamp: f64) -> Option<Join> {
    let goes_on = (stamp - start - end).abs() <= TICKS;
    clips.iter().enumerate().skip(clip + 1).filter(|(_, c)| (c.start - end).abs() < NEAR).find_map(|(clip, c)| {
        let its = c.in_time - c.start;
        let at = stamp - its;
        let same = (its - start).abs() <= TICKS;
        // Of the clip that is read, the last packets, or some after a gap.
        let not_yet = goes_on && end < c.start - TICKS || same && at > end && at < c.start - TICKS;
        let new = !not_yet && !(goes_on && same);
        (new && (at - end).abs() < NEAR).then_some(Join { clip, start: its, at, from: c.start.max(at) })
    })
}

/// Is the stream DTS with the lossless part?
pub fn is_lossless(ictx: &ff::format::context::Input, stream: usize) -> bool {
    use ff::ffi::{AV_PROFILE_DTS_HD_MA, AV_PROFILE_DTS_HD_MA_X, AV_PROFILE_DTS_HD_MA_X_IMAX};
    ictx.stream(stream).is_some_and(|s| {
        let p = s.parameters();
        let profile = unsafe { (*p.as_ptr()).profile } as i64;
        p.id() == ff::codec::Id::DTS && [AV_PROFILE_DTS_HD_MA as i64, AV_PROFILE_DTS_HD_MA_X as i64, AV_PROFILE_DTS_HD_MA_X_IMAX as i64].contains(&profile)
    })
}

impl Dts {
    /// The `stream` of a file FFmpeg opened; `length` in seconds when it is known. None when it
    /// is one for FFmpeg.
    pub fn contained(ictx: ff::format::context::Input, stream: usize, length: Option<f64>) -> Result<Option<Self>> {
        let Some(st) = ictx.stream(stream) else { bail!("no such stream") };
        let tb = f64::from(st.time_base());
        let start = crate::decode::start_of(&st);
        Self::new(ictx, stream, tb, start, length, None, 0.0)
    }

    /// The `stream` of a Blu-ray playlist, opened at its beginning. It is delivered in the format it
    /// has at `from` seconds, as a playlist's clips may differ.
    pub fn bluray(ictx: ff::format::context::Input, stream: usize, seeker: Box<crate::bluray::Seeker>, from: f64) -> Result<Option<Self>> {
        let Some(st) = ictx.stream(stream) else { bail!("no such stream") };
        let (tb, start) = (f64::from(st.time_base()), seeker.title.offset_at(0.0));
        Self::new(ictx, stream, tb, start, None, Some(seeker), from)
    }

    fn new(ictx: ff::format::context::Input, stream: usize, tb: f64, start: f64, length: Option<f64>, bd: Option<Box<crate::bluray::Seeker>>, from: f64) -> Result<Option<Self>> {
        let pcm = bd.is_some();
        let mut s = Dts {
            ictx,
            stream,
            tb,
            start,
            length,
            bd,
            decoder: dts::Decoder::new(),
            fmt: PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None },
            ahead: VecDeque::new(),
            settled: false,
            base: 0.0,
            count: 0,
            next: 0.0,
            unit: 0.0,
            dts_unit: 0.0,
            kind: None,
            pcm,
            clip: 0,
            stamp: None,
            passed: 0.0,
            join: None,
            from: 0.0,
            converter: None,
            data: Vec::new(),
            at: 0.0,
            damage: Vec::new(),
        };
        // The packets before the first lossless one are to come in its format too. Where nothing can be
        // decoded at `from`, the beginning tells.
        let sought = from > 0.0;
        for from in [sought.then_some(from), None] {
            match from {
                Some(from) => s.go(from)?,
                None if sought => s.go(0.0)?,
                None => {}
            }
            while s.kind.is_none() && s.ahead.len() < SEARCH {
                let Some(packet) = s.take()? else { break };
                let got = s.decode(&packet.data);
                s.ahead.push_back(packet);
                if matches!(got, Err(dts::Error::Unsupported(_))) {
                    return Ok(None);
                }
            }
            if s.kind.is_some() {
                break;
            }
        }
        let Some(k) = s.kind.clone() else { return Ok(None) };
        s.fmt = PcmFormat { rate: k.rate, channels: k.chmap.len() as u16, bits: k.bits as u8, chmap: k.chmap, spdif: None };
        s.decoder.reset();
        Ok(Some(s))
    }

    /// The next packet from the file, and its time when it has one.
    fn take(&mut self) -> Result<Option<Packet>> {
        let mut pkt = ff::Packet::empty();
        loop {
            match pkt.read(&mut self.ictx) {
                Ok(()) if pkt.stream() == self.stream => {
                    let stamp = pkt.pts().map(|t| t as f64 * self.tb);
                    return Ok(Some(Packet { data: pkt.data().unwrap_or_default().to_vec(), time: stamp.map(|t| t - self.start), stamp }));
                }
                Ok(()) => {}
                Err(ff::Error::Eof) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Decode a packet and add its samples to `data`. Says whether all of it is right.
    fn decode(&mut self, packet: &[u8]) -> std::result::Result<bool, dts::Error> {
        if let Some((kind, order, samples)) = lpcm(packet).filter(|_| self.pcm) {
            let frames = unpack(&kind, order, samples, &mut self.data);
            self.unit = frames as f64 / kind.rate as f64;
            self.kind = Some(kind);
            return Ok(true);
        }
        let mut got = self.decoder.decode(packet, &mut self.data);
        if matches!(got, Err(dts::Error::Changed)) {
            // A clip encoded by itself, in another format.
            self.data.clear();
            self.decoder = dts::Decoder::new();
            got = self.decoder.decode(packet, &mut self.data);
        }
        let got = got?;
        self.kind = self.decoder.format().map(|f| Kind { rate: f.rate, bits: f.bits, chmap: f.chmap() });
        if let Some(k) = &self.kind {
            self.unit = got.samples as f64 / k.rate as f64;
            self.dts_unit = self.unit;
        }
        Ok(got.sound)
    }

    /// Decode the next packet into `data`. False at the end.
    pub fn read(&mut self) -> Result<bool> {
        self.data.clear();
        loop {
            let packet = match self.ahead.pop_front() {
                Some(p) => Some(p),
                None => self.take()?,
            };
            let rate = self.fmt.rate.max(1) as f64;
            let Some(Packet { data: packet, time, stamp }) = packet else {
                self.finish_conversion();
                (self.at, self.count) = (self.base + self.count as f64 / rate, 0);
                return Ok(!self.data.is_empty());
            };
            let joined = self.join.is_some();
            if let Some(join) = self.join.take() {
                (self.start, self.clip) = (join.start, join.clip);
                self.place(join.at);
                self.from = join.from;
                self.decoder.reset();
            } else if let Some(t) = time.filter(|_| !self.settled) {
                let t = self.after_nothing(stamp).unwrap_or(t);
                self.place(t.max(0.0));
            }
            let since = stamp.zip(self.stamp).map(|(t, last)| t - last);
            self.stamp = stamp.or(self.stamp);
            let mut unit = None;
            let (mut heard, lies) = (self.base + self.count as f64 / rate, self.next);
            match self.decode(&packet) {
                Ok(sound) => {
                    // A clip's first packet has nothing before it.
                    if self.settled && !sound && !joined {
                        self.damage.push(lies);
                    }
                    self.settled |= sound;
                    self.convert()?;
                }
                Err(e @ dts::Error::Unsupported(_)) => return Err(e.into()),
                Err(_) => {
                    self.data.clear();
                    // Packets that come faster aren't DTS.
                    let long = since.filter(|s| *s > 0.0 && *s < 0.9 * self.unit).unwrap_or(self.unit);
                    unit = Some(long);
                    let mut samples = (long * rate).round() as usize;
                    // Nothing for longer than a seek passes over: that is how it is here.
                    self.passed += long;
                    if !self.settled && self.passed > 2.0 * PREROLL {
                        // What was passed over is silence, too.
                        self.settled = true;
                        samples = (self.passed * rate).round() as usize;
                        heard -= self.passed - long;
                        self.place(heard);
                        self.next = lies;
                    }
                    if self.settled {
                        // Silence for its length, so that what follows keeps its time.
                        self.damage.push(lies);
                        self.data.resize(samples * self.fmt.channels as usize, 0);
                    } else {
                        // Not heard, but what follows is that much later.
                        self.count += samples as u64;
                    }
                }
            }
            self.next += unit.unwrap_or(self.unit);
            self.count += (self.data.len() / self.fmt.channels as usize) as u64;
            self.at = heard;
            let early = ((self.from - heard) * rate).round().max(0.0) as usize * self.fmt.channels as usize;
            if early > 0 {
                self.data.drain(..early.min(self.data.len()));
                self.at = self.from;
            }
            self.look_for_join()?;
            if !self.data.is_empty() {
                return Ok(true);
            }
        }
    }

    /// The next packet lies at `secs`.
    fn place(&mut self, secs: f64) {
        (self.base, self.count, self.next) = (secs, 0, secs);
    }

    /// Where a packet lies that begins another clip after one that nothing could be decoded of: its
    /// time is before the last.
    fn after_nothing(&mut self, stamp: Option<f64>) -> Option<f64> {
        let (clips, stamp) = (&self.bd.as_ref()?.title.clips, stamp?);
        if stamp > self.stamp? - NEAR {
            return None;
        }
        let (i, c) = clips.iter().enumerate().skip(self.clip + 1).find(|(_, c)| (stamp - c.in_time).abs() < NEAR)?;
        (self.clip, self.start) = (i, c.in_time - c.start);
        Some(stamp - self.start)
    }

    fn joins(&self, end: f64, stamp: Option<f64>) -> Option<Join> {
        join(&self.bd.as_ref()?.title.clips, self.clip, self.start, end, stamp?)
    }

    /// When the next packet begins another clip, only what is before that is heard of `data`.
    fn look_for_join(&mut self) -> Result<()> {
        let end = self.next;
        if !self.bd.as_ref().is_some_and(|bd| bd.title.clips.iter().skip(self.clip + 1).any(|c| (c.start - end).abs() < NEAR)) {
            return Ok(());
        }
        if self.ahead.is_empty() {
            let Some(p) = self.take()? else { return Ok(()) };
            self.ahead.push_back(p);
        }
        self.join = self.joins(end, self.ahead[0].stamp);
        if let Some(join) = self.join {
            self.finish_conversion();
            let keep = ((join.from - self.at) * self.fmt.rate as f64).round().max(0.0) as usize;
            self.data.truncate(keep * self.fmt.channels as usize);
        }
        Ok(())
    }

    /// Bring `data` from the format it was decoded in to `fmt`.
    fn convert(&mut self) -> Result<()> {
        let Some(f) = &self.kind else { return Ok(()) };
        let chmap = &f.chmap;
        if f.rate == self.fmt.rate && f.bits <= self.fmt.bits as u16 && *chmap == self.fmt.chmap {
            self.converter = None;
            return Ok(());
        }
        let channels = self.fmt.channels;
        if self.converter.as_ref().is_none_or(|c| c.from != *f) {
            let resampler = if f.rate == self.fmt.rate {
                None
            } else {
                let like = crate::flacsrc::frame(&[], channels, f.rate);
                Some(unsafe { Resampler::new(like.as_ptr(), self.fmt.rate, 1.0, false)? })
            };
            let weights = (*chmap != self.fmt.chmap).then(|| crate::convert::matrix(chmap, &self.fmt.chmap));
            self.converter = Some(Converter { from: f.clone(), weights, resampler });
        }
        let Some(c) = &mut self.converter else { return Ok(()) };
        if let Some(weights) = &c.weights {
            remix(&mut self.data, 0, chmap.len(), weights);
        }
        if let Some(r) = &mut c.resampler {
            self.data = unsafe { r.run(crate::flacsrc::frame(&self.data, channels, f.rate).as_ptr()) };
        }
        self.whole_bits(0);
        Ok(())
    }

    /// `data` from `start` on is to have no more bits than `fmt`.
    fn whole_bits(&mut self, start: usize) {
        let mask = -1i32 << (32 - self.fmt.bits.clamp(1, 32) as u32);
        self.data[start..].iter_mut().for_each(|v| *v &= mask);
    }

    /// Add what the resampler still holds to `data`.
    fn finish_conversion(&mut self) {
        let Some(mut r) = self.converter.take().and_then(|c| c.resampler) else { return };
        let start = self.data.len();
        self.data.extend(unsafe { r.run(std::ptr::null()) });
        self.whole_bits(start);
    }

    /// Where `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.at
    }

    /// Where damage was passed over since the last call.
    pub fn damage(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.damage)
    }

    pub fn duration(&self) -> Option<f64> {
        self.length
    }

    /// Read some packets ahead and give the first its true time, which is returned.
    fn look_ahead(&mut self) -> Result<Option<f64>> {
        let mut unit = self.unit;
        let mut times: Vec<Option<f64>> = Vec::new();
        while self.ahead.len() < AHEAD {
            let Some(Packet { data, time, stamp }) = self.take()? else { break };
            if self.pcm && times.is_empty() {
                // The packets read before may have been of the other kind.
                unit = match lpcm(&data) {
                    Some((k, _, samples)) => (samples.len() / k.chmap.len().next_multiple_of(2) / if k.bits == 16 { 2 } else { 3 }) as f64 / k.rate as f64,
                    None if self.dts_unit > 0.0 => self.dts_unit,
                    None => unit,
                };
            }
            // A disc's next clip has times of its own. The first packet's isn't to be relied on.
            let other = matches!((times.first(), time), (Some(Some(a)), Some(b)) if (b - a - times.len() as f64 * unit).abs() > 0.25)
                || times.len() > 1 && times.last().copied().flatten().is_some_and(|t| self.joins(t + unit, stamp).is_some());
            self.ahead.push_back(Packet { data, time: None, stamp });
            if other {
                break;
            }
            times.push(time);
        }
        let mut first = first_time(&times, unit);
        if self.bd.is_none() {
            // The file's times are rounded, to a millisecond in Matroska. Where they are a whole
            // number of packets from its start but for that, that's what they are.
            first = first.map(|t| {
                let whole = (t / unit).round() * unit;
                if (t - whole).abs() < 1.5 * self.tb { whole } else { t }
            });
        }
        if let (Some(bd), Some(t)) = (&self.bd, first) {
            self.clip = bd.title.clips.iter().rposition(|c| c.start <= t + TICKS).unwrap_or(0);
        }
        if let Some(p) = self.ahead.front_mut() {
            p.time = first;
        }
        Ok(first)
    }

    /// Go to a place somewhat before `secs`: `at` tells where, after the next `read`.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        // Not from a disc's clip before, which was encoded by itself.
        let from = self.bd.as_ref().map_or(0.0, |bd| bd.title.encoded_from(secs));
        let to = (secs - PREROLL).max(from);
        self.go(to)?;
        // What was found may lie later.
        if self.look_ahead()?.is_some_and(|t| t > (secs - PREROLL / 2.0).max(1e-6)) && to > from {
            self.go((to - 2.0 * PREROLL).max(from))?;
            self.look_ahead()?;
        }
        Ok(())
    }

    fn go(&mut self, secs: f64) -> Result<()> {
        self.ahead.clear();
        if let Some(bd) = &mut self.bd {
            self.start = bd.seek(&mut self.ictx, secs)?;
        } else {
            let ts = ((secs + self.start) * ff::ffi::AV_TIME_BASE as f64) as i64;
            self.ictx.seek(ts, ..ts + 1)?;
        }
        self.place(secs);
        (self.join, self.converter, self.stamp) = (None, None, None);
        // Until `look_ahead` finds it.
        (self.clip, self.from) = (0, 0.0);
        (self.settled, self.passed) = (false, 0.0);
        self.decoder.reset();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packets that can't be decoded where a seek begins to read aren't heard, but have their time.
    #[test]
    fn what_a_seek_passes_over_has_its_time() {
        ff::init().unwrap();
        for seed in 1..=4 {
            let packets = crate::dts::tests::for_a_file(seed, 20);
            let p = std::env::temp_dir().join(format!("barfoo-dts-passed-{seed}-{}.dts", std::process::id()));
            std::fs::write(&p, packets.concat()).unwrap();
            let mut d = Dts::contained(ff::format::input(&p).unwrap(), 0, None).unwrap().unwrap();
            let _ = std::fs::remove_file(&p);
            for bad in 0..3 {
                d.go(0.0).unwrap();
                // As `look_ahead` leaves them: only the first has a time.
                d.ahead = packets[bad..].iter().map(|p| Packet { data: p.clone(), time: None, stamp: None }).collect();
                d.ahead[0].time = Some(1.0);
                d.ahead.iter_mut().take(bad).for_each(|p| p.data.truncate(6));
                assert!(d.read().unwrap());
                let late = (d.at() - 1.0) * d.fmt.rate as f64;
                assert_eq!(late.round() as usize, bad * (d.unit * d.fmt.rate as f64).round() as usize, "{seed}, {bad} passed over");
            }
        }
    }

    /// Another clip of a disc begins where its first packet's time says, though the last packet of the
    /// one before reaches past that. One that goes on in the same stream isn't cut.
    #[test]
    fn where_clips_join() {
        let clip = |start, in_time| crate::bluray::Clip { start, in_time, id: String::new() };
        let clips = [clip(0.0, 600.0), clip(100.0, 600.0), clip(200.0, 700.0)];
        let found = |clip, start, end, stamp| join(&clips, clip, start, end, stamp).map(|j| (j.clip, j.start, j.at, j.from));
        // Times that begin anew, and times that go on but for the packet that reaches over.
        assert_eq!(found(0, 600.0, 100.008, 600.0), Some((1, 500.0, 100.0, 100.0)));
        assert_eq!(found(1, 500.0, 200.008, 700.0), Some((2, 500.0, 200.0, 200.0)));
        // Its first packet is somewhat before the clip: what is before isn't heard.
        assert_eq!(found(1, 500.0, 200.0, 699.995), Some((2, 500.0, 199.995, 200.0)));
        // A clock that differs little: the last packets before the junction are still the first clip's.
        let near = [clip(0.0, 600.0), clip(2.002, 602.0)];
        assert!(join(&near, 0, 600.0, 1.76, 601.76).is_none() && join(&near, 0, 600.0, 1.997, 601.997).is_none());
        assert!(join(&near, 0, 600.0, 2.0073, 602.0).is_some_and(|j| j.from == 2.002));
        // A gap before the junction.
        assert_eq!(found(1, 500.0, 199.9, 699.95), None);
        // The same stream.
        assert_eq!(found(1, 500.0, 200.008, 700.008), None);
        assert_eq!(found(1, 500.0, 150.0, 650.0), None);
        // Already there, or far from any junction.
        assert_eq!(found(2, 500.0, 200.008, 700.0), None);
        assert_eq!(found(0, 600.0, 99.0, 600.0), None);
    }

    /// A clip at another rate is heard at the track's, as long as it is.
    #[test]
    fn a_clip_at_another_rate() {
        ff::init().unwrap();
        for (first, second) in [(1, 2), (2, 1)] {
            let (a, b) = (crate::dts::tests::for_a_file(first, 20), crate::dts::tests::for_a_file(second, 20));
            let p = std::env::temp_dir().join(format!("barfoo-dts-rates-{first}-{}.dts", std::process::id()));
            std::fs::write(&p, a.concat()).unwrap();
            let mut d = Dts::contained(ff::format::input(&p).unwrap(), 0, None).unwrap().unwrap();
            let mut alone = Vec::new();
            while d.read().unwrap() {
                alone.extend_from_slice(&d.data);
            }
            let _ = std::fs::remove_file(&p);
            let fmt = d.fmt.clone();
            d.go(0.0).unwrap();
            d.ahead = a.iter().chain(&b).map(|p| Packet { data: p.clone(), time: None, stamp: None }).collect();
            d.ahead[0].time = Some(0.0);
            // The file's own packets aren't to follow.
            while d.take().unwrap().is_some() {}
            let mut all = Vec::new();
            while d.read().unwrap() {
                all.extend_from_slice(&d.data);
            }
            assert_eq!((d.fmt.rate, d.fmt.channels, d.fmt.bits), (fmt.rate, fmt.channels, fmt.bits));
            assert!(all[..alone.len()] == alone[..], "{first}: what was before the change");
            let frames = |v: usize| v as f64 / fmt.channels as f64 / fmt.rate as f64;
            let (one, other) = (frames(alone.len()), frames(all.len() - alone.len()));
            // Both streams have packets of the same length.
            assert!((one - other).abs() < 0.001, "{first}: {one} s, then {other} s");
            assert!(all[alone.len()..].iter().any(|v| *v != 0) && all.iter().all(|v| v & 0xff == 0));
        }
    }

    /// Blu-ray PCM packets of `frames` frames; `at` says what is stored, by frame and place in it.
    fn pcm_packet(assignment: u8, rate: u8, bits: u8, places: usize, frames: usize, at: impl Fn(usize, usize) -> i32) -> Vec<u8> {
        let width = if bits == 1 { 2 } else { 3 };
        let mut p = ((frames * places * width) as u16).to_be_bytes().to_vec();
        p.extend([assignment << 4 | rate, bits << 6]);
        for f in 0..frames {
            (0..places).for_each(|c| p.extend(&at(f, c).to_be_bytes()[..width]));
        }
        p
    }

    #[test]
    fn pcm_channels_go_where_they_belong() {
        let value = |f: usize, c: usize| ((f as i32 + 1) << 20) + ((c as i32 + 1) << 16);
        // How many places a frame has, and the place each channel comes from.
        let layouts: [(u8, usize, &[usize]); 5] =
            [(1, 2, &[0]), (3, 2, &[0, 1]), (8, 6, &[0, 1, 2, 3, 4]), (9, 6, &[0, 1, 2, 5, 3, 4]), (11, 8, &[0, 1, 2, 7, 4, 5, 3, 6])];
        for (assignment, places, from) in layouts {
            for bits in [1, 3] {
                let p = pcm_packet(assignment, 4, bits, places, 5, value);
                let (kind, order, samples) = lpcm(&p).unwrap();
                assert_eq!((kind.rate, kind.bits, kind.chmap.len()), (96_000, if bits == 1 { 16 } else { 24 }, from.len()));
                let mut out = Vec::new();
                assert_eq!(unpack(&kind, order, samples, &mut out), 5);
                let want: Vec<i32> = (0..5).flat_map(|f| from.iter().map(move |c| value(f, *c))).collect();
                assert_eq!(out, want, "{assignment}");
                assert!(lpcm(&p[..p.len() - 1]).is_none());
            }
        }
        assert!(crate::dts::tests::for_a_file(1, 3).iter().all(|p| lpcm(p).is_none()));
        assert!(lpcm(&[]).is_none() && lpcm(&[0, 0, 0x34, 0xc0]).is_none());
    }

    /// A disc's clip in PCM after one in DTS is heard, bit for bit in the channels it has, and one in
    /// DTS after that again.
    #[test]
    fn a_clip_in_pcm() {
        ff::init().unwrap();
        let dts = crate::dts::tests::for_a_file(1, 20);
        let p = std::env::temp_dir().join(format!("barfoo-dts-pcm-{}.dts", std::process::id()));
        std::fs::write(&p, dts.concat()).unwrap();
        let mut d = Dts::contained(ff::format::input(&p).unwrap(), 0, None).unwrap().unwrap();
        let _ = std::fs::remove_file(&p);
        let value = |f: usize, c: usize| ((f as i32 * 7919 + c as i32 * 104_729) << 8) ^ 0x1234_5600;
        let pcm: Vec<Vec<u8>> = (0..30).map(|n| pcm_packet(3, 1, 3, 2, 240, |f, c| value(n * 240 + f, c))).collect();
        d.pcm = true;
        d.go(0.0).unwrap();
        while d.take().unwrap().is_some() {}
        d.ahead = dts.iter().chain(&pcm).chain(&dts).map(|p| Packet { data: p.clone(), time: None, stamp: None }).collect();
        d.ahead[0].time = Some(0.0);
        let mut all = Vec::new();
        while d.read().unwrap() {
            all.extend_from_slice(&d.data);
        }
        assert!(d.damage.is_empty());
        let (ch, one) = (d.fmt.channels as usize, 20 * 512);
        assert_eq!(all.len(), (2 * one + 30 * 240) * ch);
        for (f, frame) in all[one * ch..(one + 30 * 240) * ch].chunks_exact(ch).enumerate() {
            assert_eq!(frame[..2], [value(f, 0), value(f, 1)], "{f}");
            assert!(frame[2..].iter().all(|v| *v == 0));
        }
        assert!(all[(one + 30 * 240) * ch..].iter().any(|v| *v != 0));
    }
}
