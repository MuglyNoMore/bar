//! FLAC for the decoder: files read by barfoo's own FLAC decoder (`flac`, a port of libFLAC),
//! here or on a share. FLAC inside another container (Ogg, Matroska, MP4) goes through the same
//! decoder: `demux` takes the container apart, and its packets, which are FLAC frames, are put
//! back together as a plain FLAC stream.

use crate::decode::PcmFormat;
use crate::demux;
use crate::flac::decoder::{BlockInfo, Decoder, FrameError, FrameErrorKind, Justify, Options};
use crate::flac::{Error, MetadataBlock, Picture, StreamInfo};
use crate::vfs::File;
use anyhow::{anyhow, Context, Result};
use std::collections::VecDeque;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, MutexGuard};

/// Is this a FLAC file by its name?
pub fn is_flac(path: &str) -> bool {
    path.len() >= 5 && path.as_bytes()[path.len() - 5..].eq_ignore_ascii_case(b".flac")
}

/// A container's FLAC stream as a plain one: the marker and stream info, then every frame.
struct Demuxed {
    input: demux::Input,
    /// The marker and the stream info block, which a decoder has to see first.
    head: Vec<u8>,
    /// What is being handed out, and how much of it has been.
    packet: demux::Packet,
    at: usize,
    /// The first packet was read, and one since the last seek.
    begun: bool,
    going: bool,
    told: Arc<Mutex<Told>>,
}

/// What the container says beside the frames, for whom the decoder stands between. Times are the container's.
#[derive(Default)]
struct Told {
    /// Where the stream's first packet lies: before 0 what is in it isn't heard.
    begin: i64,
    /// Where the first packet since the beginning or the last seek lies, until that is asked for.
    from: Option<i64>,
    /// Packets in which the sound ends: where they begin, where it ends, and where they do.
    ends: VecDeque<[i64; 3]>,
    damage: Vec<f64>,
}

impl Demuxed {
    /// Go back to handing out the head, for a new decoder.
    fn restart(&mut self) {
        self.packet.data.clone_from(&self.head);
        (self.at, self.going) = (0, false);
    }

    /// Notes what is to be known of a packet that was just read.
    fn note(&mut self) {
        let (damage, p) = (self.input.damage(), &self.packet);
        let (begun, going) = (std::mem::replace(&mut self.begun, true), std::mem::replace(&mut self.going, true));
        if !going || p.end.is_some() || !damage.is_empty() {
            let mut told = locked(&self.told);
            told.damage.extend(damage);
            if !begun {
                told.begin = p.time.unwrap_or(0);
            }
            if !going {
                told.from = p.time;
            }
            if let (Some(time), Some(end)) = (p.time, p.end) {
                told.ends.push_back([time, end, time.saturating_add(p.frames.max(1).into())]);
            }
        }
    }
}

fn locked(told: &Mutex<Told>) -> MutexGuard<'_, Told> {
    told.lock().unwrap_or_else(|e| e.into_inner())
}

impl Read for Demuxed {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at == self.packet.data.len() {
            self.at = 0;
            let got = self.input.read(&mut self.packet);
            if !matches!(got, Ok(true)) {
                // Half a packet isn't one.
                self.packet.data.clear();
            }
            if !got.map_err(std::io::Error::other)? {
                return Ok(0);
            }
            self.note();
        }
        let n = out.len().min(self.packet.data.len() - self.at);
        out[..n].copy_from_slice(&self.packet.data[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// How the container's times and the frames' own numbers go together.
struct Times {
    told: Arc<Mutex<Told>>,
    clock: u32,
    /// Nothing after this is heard, if it is known to the sample.
    end: Option<i64>,
    /// What the numbers are short of the samples since the stream's beginning. An album in one file may be several streams joined, each of
    /// which counts from 0.
    short: i64,
    /// The number that comes next. None after a seek.
    next: Option<i64>,
}

impl Times {
    /// Ticks as samples.
    fn samples(&self, ticks: i64, rate: u32) -> i64 {
        // Times beyond this are no times. (Sums of some still fit.)
        const FAR: i128 = 1 << 60;
        let clock = i128::from(self.clock);
        (i128::from(ticks) * i128::from(rate) * 2 + clock).div_euclid(clock * 2).clamp(-FAR, FAR) as i64
    }

    /// A block has come whose first sample is `number`, counted from the stream's first.
    fn follow(&mut self, number: i64, samples: i64, rate: u32) {
        match self.next {
            Some(next) => self.short += (next - number).max(0),
            None => {
                let mut told = locked(&self.told);
                let (from, begin) = (told.from.take(), told.begin);
                drop(told);
                // A little: frames that can't be decoded lie before it, and the numbers are right.
                self.short = from.map_or(0, |t| self.samples(t, rate) - self.samples(begin, rate) - number);
                if self.short.unsigned_abs() <= u64::from(rate) {
                    self.short = 0;
                }
            }
        }
        self.next = Some(number + samples);
    }
}

impl Flac {
    /// The FLAC stream that `input` was opened for. The frames' own numbers count: the container only says where the sound begins and ends.
    pub fn demuxed(input: demux::Input) -> Result<Self> {
        let (s, length, told) = (input.stream(), input.sure_length(), Arc::<Mutex<Told>>::default());
        let end = if let demux::Length::Exact(l) = s.length { Some(l) } else { None };
        let times = Times { told: told.clone(), clock: s.clock.max(1), end, short: 0, next: None };
        let (mask, info) = (u32::try_from(s.params.mask).ok().filter(|m| *m != 0), s.params.extra.get(..34).context("the container holds no FLAC stream info")?);
        let head = [&b"fLaC\x80\x00\x00\x22"[..], info].concat();
        let mut from = Demuxed { input, head, packet: demux::Packet::default(), at: 0, begun: false, going: false, told };
        from.restart();
        let d = Decoder::new(from)?;
        let info = d.stream_info().clone();
        let new = Self::new(Stream::Demuxed(Some(Box::new(d))), info.sample_rate, info.channels, info.bits_per_sample, 0, mask);
        Ok(Flac { length, times: Some(times), ..new })
    }

    fn seek_demuxed(&mut self, secs: f64) -> Result<()> {
        if self.first.is_none() {
            // Which number the first sample has is only known from the first block.
            self.block()?;
            self.data.clear();
        }
        // A stream that begins after 0 is counted from its beginning.
        let later = self.times.as_ref().map_or(0.0, |t| locked(&t.told).begin.max(0) as f64 / f64::from(t.clock));
        let Stream::Demuxed(slot) = &mut self.stream else { return Ok(()) };
        let mut from = slot.take().context("the stream was lost in a seek")?.into_inner();
        let sought = from.input.seek(secs.max(0.0) + later);
        locked(&from.told).ends.clear();
        from.restart();
        if let Some(t) = &mut self.times {
            t.next = None;
        }
        *slot = Some(Box::new(Decoder::new(from)?));
        sought
    }

    /// Takes off what the container says isn't heard of the block in `data`. Is anything left?
    fn trim(&mut self) -> bool {
        let Some(t) = &self.times else { return true };
        let samples = |ticks: i64| t.samples(ticks, self.fmt.rate);
        let mut told = locked(&t.told);
        let (begin, ch) = (samples(told.begin), usize::from(self.fmt.channels.max(1)));
        let at = self.number(self.at) + t.short + begin;
        let len = (self.data.len() / ch) as i64;
        let mut end = t.end.map_or(i64::MAX, samples);
        self.ended = at + len >= end;
        while let Some(&[from, to, until]) = told.ends.front() {
            if samples(until) > at {
                if samples(from) < at + len {
                    end = end.min(samples(to));
                }
                break;
            }
            told.ends.pop_front();
        }
        self.data.truncate(end.saturating_sub(at).clamp(0, len) as usize * ch);
        let early = (-at).clamp(0, (self.data.len() / ch) as i64);
        self.data.drain(..early as usize * ch);
        self.at += early as u64;
        !self.data.is_empty()
    }
}

enum Stream {
    File(Box<Decoder<File>>),
    /// None only when a seek failed half way.
    Demuxed(Option<Box<Decoder<Demuxed>>>),
}

pub struct Flac {
    stream: Stream,
    /// The format everything is delivered in: the first block's, once that is read (the stream
    /// info can be wrong).
    pub fmt: PcmFormat,
    mask: Option<u32>,
    /// Samples per channel by the stream info; 0 when it doesn't say, or in a container, where
    /// it may be the length of a longer stream this one was cut from.
    total: u64,
    /// The first block has been read, and `fmt` is certain.
    begun: bool,
    /// A container's own length, in seconds, and its times.
    length: Option<f64>,
    times: Option<Times>,
    /// The number the stream's first sample has: not 0 in a stream cut from a longer one.
    first: Option<u64>,
    /// The block last read, interleaved and left-justified, and where it starts.
    pub data: Vec<i32>,
    at: u64,
    /// A seek went to the end or past it: there is nothing more to read.
    ended: bool,
    damage: Vec<FrameError>,
}

/// FFmpeg's channel ids for FLAC's channels, from the channel mask when it fits them, else the
/// order the format lays down for that many.
fn channel_order(channels: u32, mask: Option<u32>) -> Vec<i32> {
    if let Some(m) = mask.filter(|m| m.count_ones() == channels && m >> 18 == 0) {
        return crate::speakers::order(m.into(), channels as usize);
    }
    let order: &[i32] = match channels {
        1 => &[2],
        2 => &[0, 1],
        3 => &[0, 1, 2],
        4 => &[0, 1, 4, 5],
        5 => &[0, 1, 2, 9, 10],
        6 => &[0, 1, 2, 3, 9, 10],
        7 => &[0, 1, 2, 3, 8, 9, 10],
        _ => &[0, 1, 2, 3, 4, 5, 9, 10],
    };
    order.to_vec()
}

fn format(rate: u32, channels: u32, bits: u32, mask: Option<u32>) -> PcmFormat {
    let bits = match bits {
        0..=16 => 16,
        17..=24 => 24,
        _ => 32,
    };
    PcmFormat { rate, channels: channels as u16, bits, chmap: channel_order(channels, mask), spdif: None }
}

impl Flac {
    /// Open a FLAC file. None when it isn't one, whatever its name says.
    pub fn open(path: &str) -> Result<Option<Self>> {
        let file = File::open(path).with_context(|| format!("open {path}"))?;
        match Decoder::new(file) {
            Ok(d) => Ok(Some(Self::file(d, path))),
            Err(Error::NotFlac) => Ok(None),
            Err(e) => Err(e).with_context(|| format!("open {path}")),
        }
    }

    /// Open a file that holds plain FLAC, though it may lack the marker and stream info
    /// at its start (cut from a longer one, or with other data before it).
    pub fn open_bare(path: &str) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {path}"))?;
        let options = Options { allow_missing_header: true, ..Options::default() };
        Ok(Self::file(Decoder::with_options(file, options).with_context(|| format!("open {path}"))?, path))
    }

    fn file(d: Decoder<File>, path: &str) -> Self {
        let (info, mask, (first, total)) = (d.stream_info().clone(), d.channel_mask(), extent(&d, path));
        let new = Self::new(Stream::File(Box::new(d)), info.sample_rate, info.channels, info.bits_per_sample, total, mask);
        Flac { first, ..new }
    }

    fn new(stream: Stream, rate: u32, channels: u32, bits: u32, total: u64, mask: Option<u32>) -> Self {
        Flac { stream, fmt: format(rate, channels, bits, mask), mask, total, begun: false, length: None, times: None, first: None, data: Vec::new(), at: 0, ended: false, damage: Vec::new() }
    }

    /// Not one in a container.
    pub fn is_file(&self) -> bool {
        matches!(self.stream, Stream::File(_))
    }

    /// How many samples lie between the first one and the end of the last frame that is in the file at `path`, which this was opened
    /// from. None where that can't be told.
    pub fn ends(&self, path: &str) -> Option<u64> {
        ending(path)?.checked_sub(self.first.unwrap_or(0)).filter(|n| *n > 0)
    }

    /// Length in seconds, when the file says.
    pub fn duration(&self) -> Option<f64> {
        self.length.or((self.total > 0 && self.fmt.rate > 0).then(|| self.total as f64 / self.fmt.rate as f64))
    }

    /// A sample's number, counted from the stream's first.
    fn number(&self, sample: u64) -> i64 {
        sample as i64 - self.first.unwrap_or(0) as i64
    }

    fn seconds(&self, sample: u64) -> f64 {
        let secs = |n: i64| n.max(0) as f64 / self.fmt.rate.max(1) as f64;
        // What lies before 0 isn't heard.
        self.times.as_ref().map_or(secs(self.number(sample)), |t| (secs(self.number(sample) + t.short) + locked(&t.told).begin.min(0) as f64 / f64::from(t.clock)).max(0.0))
    }

    /// Where the block in `data` starts, in seconds.
    pub fn at(&self) -> f64 {
        self.seconds(self.at)
    }

    /// Read the next block into `data`. False at the end of the stream.
    pub fn read(&mut self) -> Result<bool> {
        while self.block()? {
            if self.trim() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn block(&mut self) -> Result<bool> {
        self.data.clear();
        if self.ended {
            return Ok(false);
        }
        let (got, mut errors) = match &mut self.stream {
            Stream::File(d) => (d.read_interleaved(&mut self.data, Justify::Left), d.take_errors()),
            Stream::Demuxed(Some(d)) => (d.read_interleaved(&mut self.data, Justify::Left), d.take_errors()),
            Stream::Demuxed(None) => return Err(anyhow!("the stream was lost in a seek")),
        };
        // Bytes after the last frame, such as an ID3v1 tag, are no damage to the audio.
        let (end, last) = (self.first.unwrap_or(0) + self.total, matches!(got, Ok(None)));
        errors.retain(|e| e.kind != FrameErrorKind::BadMetadata && !(e.kind == FrameErrorKind::LostSync && if self.total > 0 { e.sample >= end } else { last }));
        self.damage.append(&mut errors);
        let Some(block) = got? else { return Ok(false) };
        let fmt = format(block.sample_rate, block.channels, block.bits_per_sample, self.mask);
        if !self.begun {
            self.begun = true;
            self.first.get_or_insert(block.first_sample);
            self.fmt = fmt;
        } else if fmt.rate != self.fmt.rate || fmt.bits > self.fmt.bits {
            // It would go on at the wrong speed, or without its lowest bits.
            self.data.clear();
            self.ended = true;
            return Err(anyhow!("the stream changes from {} Hz with {} bits to {} Hz with {}", self.fmt.rate, self.fmt.bits, fmt.rate, fmt.bits));
        }
        self.at = block.first_sample;
        let number = self.number(self.at);
        if let Some(t) = &mut self.times {
            t.follow(number, block.samples.into(), self.fmt.rate);
        }
        self.fit(block);
        Ok(true)
    }

    /// A stream may change its number of channels on the way; what is delivered may not.
    fn fit(&mut self, block: BlockInfo) {
        let (from, to) = (block.channels as usize, self.fmt.channels as usize);
        if from != to && from > 0 {
            let mut out = vec![0i32; self.data.len() / from * to];
            for (o, i) in out.chunks_exact_mut(to).zip(self.data.chunks_exact(from)) {
                let n = from.min(to);
                o[..n].copy_from_slice(&i[..n]);
            }
            self.data = out;
        }
    }

    /// Where damage was passed over since the last call, in seconds: one place for each, however
    /// many things were wrong there.
    pub fn damage(&mut self) -> Vec<f64> {
        let mut places: Vec<u64> = std::mem::take(&mut self.damage).iter().map(|e| e.sample).collect();
        places.dedup();
        let found = places.into_iter().map(|s| self.seconds(s)).collect();
        match &self.times {
            Some(t) => crate::mlpsrc::with_passed(found, std::mem::take(&mut locked(&t.told).damage)),
            None => found,
        }
    }

    /// Go to `secs`: a file's next block starts exactly there, a container's holds it.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let sample = (secs.max(0.0) * self.fmt.rate as f64).round() as u64;
        self.data.clear();
        self.ended = self.total > 0 && sample >= self.total;
        if self.ended {
            return Ok(());
        }
        match &mut self.stream {
            Stream::File(d) => d.seek(sample + self.first.unwrap_or(0))?,
            Stream::Demuxed(_) => self.seek_demuxed(secs)?,
        }
        Ok(())
    }
}

/// The number of a file's first sample, where that is certain before it is decoded, and how many samples it has; 0 when that
/// can't be told. One cut from a longer stream keeps that one's numbers, and often its length.
fn extent(d: &Decoder<File>, path: &str) -> (Option<u64>, u64) {
    let total = d.stream_info().total_samples;
    match d.first_sample() {
        Some(first) if first < total => (Some(first), total - first),
        // (Without a sound header there, what is missing is thought to be damage.)
        None if total > 0 => (Some(0), total),
        first if total == 0 => (first, ending(path).map_or(0, |end| end.saturating_sub(first.unwrap_or(0)))),
        first => (first, total),
    }
}

/// The number of the sample after a file's last one, by its last frame: one that was written to a pipe doesn't say how many it has.
fn ending(path: &str) -> Option<u64> {
    let options = Options { allow_missing_header: true, ..Options::default() };
    Decoder::with_options(File::open(path).ok()?, options).ok()?.end().ok()?
}

/// What a FLAC file says about itself ahead of its audio.
pub struct Info {
    pub rate: u32,
    pub channels: u16,
    pub bits: u8,
    /// Seconds; 0 when the file doesn't say.
    pub duration: f64,
    /// Its tags, by the names FFmpeg gives those of other formats (`track`, `album_artist`...).
    pub tags: Vec<(String, String)>,
    pub pictures: Vec<Picture>,
}

/// Read a FLAC file's details and tags, and its pictures where `pictures` asks for them. None when it isn't plain FLAC, whatever its
/// name says.
pub fn info(path: &str, pictures: bool) -> Result<Option<Info>> {
    if !pictures {
        let file = File::open(path).with_context(|| format!("open {path}"))?;
        if let Some(info) = without_pictures(BufReader::with_capacity(16 << 10, file)) {
            return Ok(Some(info));
        }
    }
    let file = File::open(path).with_context(|| format!("open {path}"))?;
    let d = match Decoder::new(file) {
        Ok(d) => d,
        Err(Error::NotFlac) => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("open {path}")),
    };
    let tags = d.tags().map(|t| named(&t.comments)).unwrap_or_default();
    let pictures = if pictures { d.metadata().iter().filter_map(|b| if let MetadataBlock::Picture(p) = b { Some(p.clone()) } else { None }).collect() } else { Vec::new() };
    Ok(Some(told(d.stream_info(), extent(&d, path).1, tags, pictures)))
}

fn told(s: &StreamInfo, frames: u64, tags: Vec<(String, String)>, pictures: Vec<Picture>) -> Info {
    let duration = if s.sample_rate > 0 { frames as f64 / s.sample_rate as f64 } else { 0.0 };
    Info { rate: s.sample_rate, channels: s.channels as u16, bits: s.bits_per_sample as u8, duration, tags, pictures }
}

/// `info` from the first two kinds of blocks alone, all others stepped over: pictures take megabytes. None for a file that is in any way unusual,
/// which is the decoder's to judge.
fn without_pictures<R: Read + Seek>(mut r: BufReader<R>) -> Option<Info> {
    use crate::flac::metadata_read::parse_block;
    let mut head = [0; 4];
    r.read_exact(&mut head).ok()?;
    if &head != b"fLaC" {
        return None;
    }
    let (mut stream, mut tags) = (None, None);
    loop {
        r.read_exact(&mut head).ok()?;
        let (last, kind) = (head[0] & 0x80 != 0, head[0] & 0x7f);
        let len = u32::from_be_bytes([0, head[1], head[2], head[3]]);
        if stream.is_none() != (kind == 0) || kind == 127 || kind == 4 && tags.is_some() {
            return None;
        }
        if matches!(kind, 0 | 4) {
            let mut body = Vec::new();
            r.by_ref().take(len.into()).read_to_end(&mut body).ok()?;
            if body.len() != len as usize {
                return None;
            }
            match parse_block(kind, &body)? {
                MetadataBlock::StreamInfo(s) => stream = Some(s),
                MetadataBlock::VorbisComment(c) => tags = Some(named(&c.comments)),
                _ => return None,
            }
        } else {
            r.seek_relative(len.into()).ok()?;
        }
        if last {
            // The audio begins here with its first frame, or the file is cut short.
            let (mut frame, stream) = ([0; 5], stream?);
            r.read_exact(&mut frame).ok()?;
            return (stream.total_samples > 0 && frame[0] == 0xff && frame[1] & 0xfe == 0xf8 && frame[4] == 0).then(|| told(&stream, stream.total_samples, tags.unwrap_or_default(), Vec::new()));
        }
    }
}

/// The MD5 a FLAC file has for its audio (all zeros: none) and its bits per sample. None when it isn't plain FLAC.
pub fn stored_md5(path: &str) -> Option<([u8; 16], u8)> {
    let (mut file, mut head, mut at) = (File::open(path).ok()?, [0u8; 42], 0);
    loop {
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut head).ok()?;
        // Past ID3v2 tags and their footers, as the decoder goes.
        at += match &head[..3] {
            b"ID3" => 10 + head[6..10].iter().fold(0, |n, b| n << 7 | u64::from(b & 0x7f)),
            b"3DI" => 10,
            _ => break,
        };
    }
    if &head[..4] != b"fLaC" || head[4] & 0x7f != 0 {
        return None;
    }
    let bits = (((head[20] & 1) << 4) | (head[21] >> 4)) + 1;
    Some((head[26..42].try_into().ok()?, bits))
}

/// Vorbis comments as barfoo reads tags from FFmpeg for other formats, so that a file says the
/// same here as it would there: repeated ones joined with ';', empty ones and chapter marks left
/// out, and FFmpeg's names for the fields that have one.
pub(crate) fn named(comments: &[impl AsRef<str>]) -> Vec<(String, String)> {
    let mut joined: Vec<(String, String)> = Vec::new();
    for c in comments {
        let Some((k, v)) = c.as_ref().split_once('=') else { continue };
        let k = k.to_lowercase();
        let chapter = k.strip_prefix("chapter").is_some_and(|r| r.len() >= 3 && r.as_bytes()[..3].iter().all(u8::is_ascii_digit) && matches!(&r[3..], "" | "name"));
        if k.is_empty() || v.is_empty() || chapter {
            continue;
        }
        // Each new one is compared with all before it.
        let full = joined.len() >= 1000;
        match joined.iter_mut().find(|(j, _)| *j == k) {
            Some((_, all)) => {
                all.push(';');
                all.push_str(v);
            }
            None if full => {}
            None => joined.push((k, v.to_string())),
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    for (k, v) in joined {
        let k = match k.as_str() {
            "albumartist" => "album_artist".to_string(),
            "tracknumber" => "track".to_string(),
            "discnumber" => "disc".to_string(),
            "description" => "comment".to_string(),
            _ => k,
        };
        // Two spellings of one field: the later one counts.
        match out.iter_mut().find(|(o, _)| *o == k) {
            Some(o) => o.1 = v,
            None => out.push((k, v)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::Flac;
    use crate::flac::encoder::{Config, Encoder};
    use crate::testing::Temp;
    use std::io::Cursor;

    /// Something like music, left-justified, and its file: 34 bytes of stream info behind 8 of headers, tags, then the audio
    /// from the offset that comes last.
    fn made(rate: u32, bits: u32, frames: usize) -> (Vec<i32>, Vec<u8>, usize) {
        let samples = crate::bench::music(frames, 2, bits, rate);
        let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), Config::new(rate, 2, bits)).unwrap();
        e.write_interleaved_left_justified(&samples).unwrap();
        let file = e.finish().unwrap().into_inner();
        let audio = crate::flac::metadata_edit::Metadata::read(&mut Cursor::new(&file)).unwrap().audio_offset() as usize;
        (samples, file, audio)
    }

    fn opened(file: &Temp) -> Flac {
        Flac::open(file.path()).unwrap().unwrap()
    }

    /// What is left to read, and the error that ended it.
    fn rest(f: &mut Flac) -> (Vec<i32>, Option<String>) {
        let mut out = Vec::new();
        loop {
            match f.read() {
                Ok(true) => out.extend_from_slice(&f.data),
                Ok(false) => return (out, None),
                Err(e) => return (out, Some(format!("{e:#}"))),
            }
        }
    }

    /// How many rows `in_packets` puts in each.
    const BLOCK: usize = 4096;

    /// Forty packets as containers have them, their samples and what the container tells.
    fn in_packets() -> (Vec<i32>, Vec<Vec<u8>>, crate::demux::Params) {
        let (samples, file, audio) = made(44_100, 16, 40 * BLOCK);
        let begins = |n: usize| audio + file[audio..].windows(5).position(|w| w[..4] == file[audio..audio + 4] && usize::from(w[4]) == n).unwrap();
        let at: Vec<usize> = (0..40).map(begins).chain([file.len()]).collect();
        let packets = at.windows(2).map(|w| file[w[0]..w[1]].to_vec()).collect();
        let params = crate::demux::Params { codec: Some(crate::demux::Codec::Flac), rate: 44_100, channels: 2, bits: 16, extra: file[8..42].to_vec(), ..Default::default() };
        (samples, packets, params)
    }

    /// Out of a container: frames before 0 and after the end aren't heard, nor what the last packet's own end leaves out, whatever numbers the
    /// frames have.
    #[test]
    fn only_what_lies_inside_is_heard() {
        use crate::demux::Length;
        use crate::mlpsrc::tests::held_with;
        let (samples, packets, params) = in_packets();
        // The first packets may be missing.
        for cut in [0, 7] {
            let (samples, whole) = (&samples[cut * BLOCK * 2..], ((40 - cut) * BLOCK) as i64);
            for (before, length, end) in [(0, whole, None), (5000, whole - 5000 - 333, None), (0, 60_000, None), (0, whole, Some(whole - 13)), (90, whole, Some(whole - 90 - 41))] {
                let to = end.unwrap_or(length).min(length);
                let want = &samples[before as usize * 2..(before + to) as usize * 2];
                let length = if end.is_some() { Length::Given(length) } else { Length::Exact(length) };
                let mut f = Flac::demuxed(held_with(params.clone(), packets[cut..].to_vec(), BLOCK as u32, -before, length, |_| true, end, vec![])).unwrap();
                assert!(rest(&mut f) == (want.to_vec(), None) && f.damage().is_empty(), "{cut}, {before} before, {length:?}, {end:?}");
                // The last lies behind the end.
                for secs in [1.0, 0.0, 0.3, 1.2, 4.0] {
                    f.seek(secs).unwrap();
                    let more = f.read().unwrap();
                    let (at, mut got) = (f.at(), f.data.clone());
                    got.extend(rest(&mut f).0);
                    assert!(if more { at <= secs && (at > secs - 0.1 || secs == 4.0) && got == want[(at * 44_100.0).round() as usize * 2..] } else { secs == 4.0 && got.is_empty() }, "{cut}, {before} before, {at} for {secs}");
                }
            }
        }
        // A lost frame is silence, and one place of damage.
        let mut f = Flac::demuxed(held_with(params, [&packets[..20], &packets[21..]].concat(), BLOCK as u32, 0, Length::Unknown, |_| true, None, vec![20])).unwrap();
        let mut want = samples.clone();
        want[20 * BLOCK * 2..21 * BLOCK * 2].fill(0);
        assert!(rest(&mut f) == (want, None));
        assert_eq!(f.damage().len(), 1);
    }

    /// Songs that were joined to one track, each with numbers from 0, or from anywhere: they go on from each other, and are sought in by the
    /// container's times.
    #[test]
    fn songs_that_were_joined() {
        use crate::demux::Length;
        use crate::mlpsrc::tests::held;
        let (samples, packets, params) = in_packets();
        for (a, b) in [(0..40, 0..40), (0..40, 3..30), (10..40, 0..20)] {
            let joined = [&packets[a.clone()], &packets[b.clone()], &packets[..15]].concat();
            let want = [&samples[a.start * BLOCK * 2..a.end * BLOCK * 2], &samples[b.start * BLOCK * 2..b.end * BLOCK * 2], &samples[..15 * BLOCK * 2]].concat();
            let length = (want.len() / 2) as f64 / 44_100.0;
            let mut f = Flac::demuxed(held(params.clone(), joined, BLOCK as u32, 0, Length::Exact(want.len() as i64 / 2), |_| true)).unwrap();
            let mut n = 0;
            while f.read().unwrap() {
                assert!((f.at() - (n / 2) as f64 / 44_100.0).abs() < 1e-6 && f.data == want[n..n + f.data.len()], "{a:?}, {b:?}: {} at {n}", f.at());
                n += f.data.len();
            }
            assert!(n == want.len() && f.damage().is_empty());
            for secs in [length - 0.5, 1.0, length / 2.0, 0.0, length - 2.0] {
                f.seek(secs).unwrap();
                assert!(f.read().unwrap());
                let (at, mut got) = (f.at(), f.data.clone());
                while f.read().unwrap() {
                    got.extend(&f.data);
                }
                assert!(at <= secs && at > secs - 0.1 && got == want[(at * 44_100.0).round() as usize * 2..], "{a:?}, {b:?}: {at} for {secs}");
            }
        }
    }

    /// FFmpeg cuts a stream so that its header still gives the length of the whole.
    #[test]
    fn a_cut_file_with_its_old_length_starts_at_nought() {
        let (samples, file, audio) = made(44_100, 16, 100_000);
        let start = &file[audio..audio + 4];
        let cut = audio + file[audio..].windows(5).position(|w| w[..4] == *start && w[4] == 5).unwrap();
        let (left, n) = (&samples[5 * 4096 * 2..], 100_000 - 5 * 4096);
        let mut head = file[..42].to_vec();
        head[4] = 0x80;
        // Bytes after the audio are no damage, nor are they part of it.
        let t = Temp::new("cut", &[&head[..], &file[cut..], &[b'T'; 128]].concat());
        for pictures in [false, true] {
            assert_eq!(super::info(&t.0, pictures).unwrap().unwrap().duration, n as f64 / 44_100.0);
        }
        let mut f = opened(&t);
        assert!(f.read().unwrap());
        assert_eq!((f.at(), f.duration()), (0.0, Some(n as f64 / 44_100.0)));
        assert!(f.data == left[..f.data.len()]);
        for to in [n - 1, 0, n / 2, 3, 4096] {
            f.seek(to as f64 / 44_100.0).unwrap();
            assert!(rest(&mut f) == (left[to * 2..].to_vec(), None), "from {to}");
            assert!(f.damage().is_empty());
        }
        f.seek(n as f64 / 44_100.0).unwrap();
        assert!(!f.read().unwrap());

        // With its start damaged a whole file keeps its times.
        for at in [4, 100] {
            let mut damaged = file.clone();
            damaged[audio + at] ^= 1;
            let t = Temp::new("damaged", &damaged);
            let mut f = opened(&t);
            assert!(f.read().unwrap());
            assert_eq!((f.at(), f.duration()), (4096.0 / 44_100.0, Some(100_000.0 / 44_100.0)));
            assert_eq!(f.damage(), [0.0]);
        }
    }

    /// One that was written to a pipe says nothing of its length: it is found by the last frame.
    #[test]
    fn a_file_that_does_not_tell_its_length() {
        let (samples, mut file, audio) = made(44_100, 16, 100_000);
        file[21] &= 0xf0;
        file[22..26].fill(0);
        let fifth = audio + file[audio..].windows(5).position(|w| w[..4] == file[audio..audio + 4] && w[4] == 5).unwrap();
        // Whole, with bytes behind it, and without its first frames.
        for (bytes, first) in [(file.clone(), 0), ([&file[..], &[b'T'; 128]].concat(), 0), ([&file[..audio], &file[fifth..]].concat(), 5 * 4096)] {
            let (t, n) = (Temp::new("untold", &bytes), 100_000 - first);
            for pictures in [false, true] {
                assert_eq!(super::info(&t.0, pictures).unwrap().unwrap().duration, n as f64 / 44_100.0);
            }
            let mut f = opened(&t);
            assert_eq!(f.duration(), Some(n as f64 / 44_100.0));
            for to in [n - 1, 0, n / 2] {
                f.seek(to as f64 / 44_100.0).unwrap();
                assert!(rest(&mut f) == (samples[(first + to) * 2..].to_vec(), None), "{first}, from {to}");
            }
            f.seek(n as f64 / 44_100.0).unwrap();
            assert!(!f.read().unwrap());
        }
    }

    /// At the first rate the rest would be heard at the wrong speed, and with fewer bits it would lose some.
    #[test]
    fn a_file_that_changes_its_format_stops_there() {
        let (samples, file, _) = made(44_100, 16, 50_000);
        for (rate, bits, says) in [(48_000, 16, Some("48000")), (44_100, 24, Some("24")), (44_100, 16, None)] {
            let (more, second, audio) = made(rate, bits, 30_000);
            let t = Temp::new("changes", &[&file[..], &second[audio..]].concat());
            let mut f = opened(&t);
            let (got, end) = rest(&mut f);
            match says {
                Some(says) => {
                    assert!(got == samples, "{} samples of {}", got.len(), samples.len());
                    assert!(end.as_ref().is_some_and(|e| e.contains(says)), "{end:?}");
                    assert!(!f.read().unwrap());
                    f.seek(0.0).unwrap();
                    assert!(rest(&mut f) == (samples.clone(), end));
                }
                None => assert!(got == [&samples[..], &more].concat() && end.is_none()),
            }
        }
    }

    #[test]
    fn the_stored_md5_is_found_behind_id3_tags() {
        let (_, file, _) = made(44_100, 24, 5000);
        let want = (file[26..42].try_into().unwrap(), 24);
        assert_ne!(want.0, [0; 16]);
        let tag = |footer: bool, len: usize| {
            let head = [4, 0, if footer { 0x10 } else { 0 }, 0, 0, (len >> 7) as u8, (len & 127) as u8];
            [&b"ID3"[..], &head, &vec![1; len], &if footer { [&b"3DI"[..], &head].concat() } else { vec![] }].concat()
        };
        for (name, before) in [("none", vec![]), ("one", tag(false, 20)), ("two", [tag(false, 300), tag(false, 0)].concat()), ("footer", tag(true, 200))] {
            let t = Temp::new(name, &[&before[..], &file].concat());
            assert_eq!(super::stored_md5(&t.0), Some(want), "{name}");
            assert_eq!(rest(&mut opened(&t)).0.len(), 10_000, "{name}");
        }
        for (name, bytes) in [("short", &file[..41]), ("other", &file[1..])] {
            assert_eq!(super::stored_md5(&Temp::new(name, bytes).0), None);
        }
    }

    /// Stepping over the pictures gives the same details and tags; what is unusual is left to the decoder.
    #[test]
    fn details_without_pictures() {
        let block = |kind: u8, body: &[u8]| [&[kind][..], &(body.len() as u32).to_be_bytes()[1..], body].concat();
        let mut stream = vec![0x10, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0x0a, 0xc4, 0x42, 0xf0, 0, 0x01, 0x58, 0x88];
        stream.resize(34, 0);
        let text = |c: &[u8]| [&1u32.to_le_bytes()[..], b"x", &1u32.to_le_bytes(), &(c.len() as u32).to_le_bytes(), c].concat();
        let part = |b: &[u8]| [&(b.len() as u32).to_be_bytes()[..], b].concat();
        let picture = [&3u32.to_be_bytes()[..], &part(b"image/png"), &part(b""), &[0; 16], &part(&[7; 90_000])].concat();
        let whole = |last: &[u8]| [b"fLaC", &block(0, &stream)[..], &block(6, &picture), &block(4, &text(b"TITLE=Song")), &block(0x81, &[0; 70]), last].concat();
        let read = |b: &[u8]| super::without_pictures(std::io::BufReader::new(std::io::Cursor::new(b.to_vec())));
        let i = read(&whole(&[0xff, 0xf8, 0xc9, 0x18, 0])).unwrap();
        assert_eq!((i.rate, i.channels, i.bits, i.duration, i.pictures.len()), (44_100, 2, 16, 2.0, 0));
        assert_eq!(i.tags, [("title".to_string(), "Song".to_string())]);
        for odd in [&b"ID3"[..], &whole(&[]), &whole(b"junk"), &whole(&[0xff, 0xf8, 0xc9, 0x18]), &whole(&[0xff, 0xf8, 0xc9, 0x18, 5]), &whole(&[0xff, 0xf8])[..50_000], &whole(&[0xff, 0xf8])[..60]] {
            assert!(read(odd).is_none());
        }
    }

    #[test]
    fn comments_read_as_ffmpeg_names_them() {
        let c = |v: &[&str]| super::named(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let own = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        assert_eq!(
            c(&["ARTIST=A", "artist=B", "ALBUMARTIST=C", "TrackNumber=3", "DISCNUMBER=1", "TITLE=", "no sign", "=x", "NOTE=a=b"]),
            own(&[("artist", "A;B"), ("album_artist", "C"), ("track", "3"), ("disc", "1"), ("note", "a=b")])
        );
        // Chapter marks are no tags; of two spellings of one field the later one counts.
        assert_eq!(c(&["CHAPTER001=00:00:00.000", "CHAPTER001NAME=One", "CHAPTERS=2"]), own(&[("chapters", "2")]));
        assert_eq!(c(&["COMMENT=a", "DESCRIPTION=b"]), own(&[("comment", "b")]));
    }
}
