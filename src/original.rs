//! The converter's "original track": the compressed audio as it is in the source, copied packet by
//! packet into a Matroska file. Dolby Atmos and DTS:X stay whole, as nothing is decoded for it.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::bluray::units;
use crate::demux::{self, frames, Codec, Dts, Input, Packet, Params, Picture, Want};
use crate::mlp::{self, has_sync};
use crate::mlpsrc::first_unit;
use crate::mux::mka::{self, Begin, Writer};
use crate::track::Track;
use crate::{bluray, dvda, dvdv};
use anyhow::{bail, ensure, Context, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// Where a song ends and the next begins, a unit may be this much off.
const NEAR: f64 = 0.002;

/// Cuts MLP or TrueHD at major syncs, where alone a decoder can begin. A song starts at the last one
/// before its time and ends where the next song starts, so together they have everything once.
pub struct Cutter {
    from: f64,
    /// None: to the end.
    to: Option<f64>,
    /// The units from the last sync on.
    held: Vec<Vec<u8>>,
    pub done: bool,
}

impl Cutter {
    pub fn new(from: f64, to: Option<f64>) -> Self {
        Cutter { from, to, held: Vec::new(), done: false }
    }

    /// Take the unit that starts at `at`; gives those that are certain to be the song's.
    /// `again`: its sound is that of the unit before once more, where two clips were joined.
    pub fn take(&mut self, unit: Vec<u8>, at: f64, again: bool) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        if has_sync(&unit) {
            if again {
                // The one before goes: what follows needs this one.
                self.held.pop();
            }
            let held = std::mem::take(&mut self.held);
            // The units held begin the next song when this sync is past the end.
            if self.to.is_some_and(|to| at > to + NEAR) {
                self.done = true;
                return out;
            }
            if at > self.from + NEAR {
                out = held;
            }
        } else if self.held.is_empty() {
            return out;
        }
        self.held.push(unit);
        out
    }

    /// The source is at its end.
    pub fn rest(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.held)
    }
}

/// What a copy reports to and is stopped by.
struct Job<'a> {
    out: &'a Path,
    tags: &'a [(String, String)],
    pictures: &'a [Picture],
    cancel: &'a AtomicBool,
    /// Gets the seconds done.
    progress: &'a dyn Fn(f64),
}

/// A packet of a source, and where it begins in seconds, where that is known.
struct Piece {
    data: Vec<u8>,
    at: Option<f64>,
    /// In seconds, or 0.
    lasts: f64,
    /// It is from another clip than the one before.
    joined: bool,
}

type Pieces<'a> = &'a mut dyn FnMut() -> Result<Option<Piece>>;

impl Job<'_> {
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        Ok(())
    }

    fn begin(&self, params: &Params, delay: u64) -> Result<Writer<BufWriter<File>>> {
        let file = File::create(self.out).with_context(|| format!("create {}", self.out.display()))?;
        Writer::new(BufWriter::with_capacity(1 << 20, file), &Begin { params, delay, tags: self.tags, pictures: self.pictures })
    }

    /// Packets one by one from `next`, those of them from `from` to `to`. The packets around a border belong to the song that has more
    /// of them. `codec` is what the source calls it.
    fn frames(&self, codec: Codec, from: f64, to: f64, next: Pieces) -> Result<Params> {
        let mut out: Option<(Writer<_>, Params, f64)> = None;
        // Where the last packet ends.
        let mut end = from;
        while let Some(p) = next()? {
            self.check()?;
            let at = p.at.unwrap_or(end);
            let middle = at + p.lasts / 2.0;
            if middle < from {
                end = at + p.lasts;
                continue;
            }
            if middle >= to {
                break;
            }
            let (writer, params, first) = match &mut out {
                Some(o) => o,
                None => {
                    // One that is damaged doesn't tell what the stream is.
                    let Some(params) = frames::params(codec, &p.data) else { continue };
                    let writer = self.begin(&params, 0)?;
                    out.insert((writer, params, at))
                }
            };
            let rate = f64::from(params.rate);
            writer.write(&p.data, (at - *first) * rate, (p.lasts * rate).round() as u32, true, 0)?;
            end = at + p.lasts;
            (self.progress)(at - *first);
        }
        let (writer, params, first) = out.context("no audio found")?;
        writer.finish((end - first) * f64::from(params.rate), None)?;
        Ok(params)
    }

    /// MLP and TrueHD, unit by unit.
    fn units(&self, from: f64, to: Option<f64>, next: Pieces) -> Result<String> {
        // Nothing lies before the first song: what comes first is its.
        let mut cutter = Cutter::new(if from > 0.0 { from } else { f64::NEG_INFINITY }, to);
        // Only this tells a unit whose sound is that of the one before once more, as there may be where clips were joined.
        let (mut decoder, mut sound) = (mlp::Decoder::new(), Vec::new());
        let mut out: Option<(Writer<_>, Params, u32)> = None;
        let (mut written, mut atmos) = (0u64, false);
        let (mut now, mut waits) = (0.0, false);
        let mut put = |units: Vec<Vec<u8>>, atmos: &mut bool| -> Result<()> {
            for u in units {
                let (writer, params, each) = match &mut out {
                    Some(o) => o,
                    None => {
                        let params = frames::params(Codec::TrueHd, &u).context("no audio found")?;
                        let each = 40 * (params.rate / 44_100);
                        out.insert((self.begin(&params, 0)?, params, each))
                    }
                };
                let sync = has_sync(&u);
                if sync {
                    *atmos |= mlp::has_atmos(&u) == Some(true);
                    ensure!(frames::params(Codec::TrueHd, &u).is_none_or(|p| p.rate == params.rate && p.codec == params.codec), "its format changes in the middle: choose MKA (FLAC in Matroska)");
                }
                let samples = written * u64::from(*each);
                writer.write(&u, samples as f64, *each, sync, 0)?;
                written += 1;
                if written % 256 == 0 {
                    (self.progress)(samples as f64 / f64::from(params.rate));
                }
            }
            Ok(())
        };
        while let Some(p) = next()? {
            self.check()?;
            now = p.at.unwrap_or(now);
            if p.joined {
                decoder.joined();
                waits = true;
            }
            sound.clear();
            let again = matches!(decoder.decode(&p.data, &mut sound), Ok(0)) && decoder.format().is_some();
            // What doesn't go on from the units before can only be entered at a sync.
            waits &= !has_sync(&p.data);
            if !waits {
                put(cutter.take(p.data, now, again), &mut atmos)?;
            }
            if cutter.done {
                break;
            }
            // A file's units don't say when they are.
            let lasts = decoder.format().map_or(0.0, |f| f.unit() as f64 / f64::from(f.rate));
            now += if again { 0.0 } else { lasts };
        }
        put(cutter.rest(), &mut atmos)?;
        let (writer, params, each) = out.context("no audio found")?;
        writer.finish((written * u64::from(each)) as f64, None)?;
        Ok(match (params.codec, atmos) {
            (Some(Codec::TrueHd), true) => "original TrueHD with Dolby Atmos",
            (Some(Codec::TrueHd), false) => "original TrueHD",
            _ => "original MLP",
        }
        .into())
    }

    /// A file's packets, all of them.
    fn file(&self, mut input: Input) -> Result<String> {
        let s = input.stream().clone();
        let mut params = s.params.clone();
        let codec = params.codec.context("no codec")?;
        let end = if let demux::Length::Exact(l) = s.length { l } else { i64::MAX };
        // AAC's frames in ADTS have headers, which Matroska keeps apart.
        let bare = codec == Codec::Aac && params.extra.is_empty();
        let mut out: Option<(Writer<_>, i64)> = None;
        let (mut p, mut next) = (Packet::default(), 0i64);
        while input.read(&mut p)? {
            self.check()?;
            let at = p.time.unwrap_or(next);
            let mut data = &p.data[..];
            if bare {
                let (config, len) = adts(data).context("damaged AAC")?;
                (params.extra, data) = (config, &data[len..]);
            }
            let (writer, first) = match &mut out {
                Some(o) => o,
                None => out.insert((self.begin(&params, (-at).max(0) as u64)?, at)),
            };
            next = at + i64::from(p.frames);
            let heard = p.end.unwrap_or(end).min(end);
            writer.write(data, (at - *first) as f64, p.frames, true, (next - heard).clamp(0, p.frames.into()) as u32)?;
            (self.progress)(s.seconds(at));
        }
        let (writer, first) = out.context("no audio found")?;
        let last = match s.length {
            demux::Length::Exact(l) => next.min(l),
            // The packets of some codecs don't tell how long they are.
            l if p.frames == 0 => next.max(l.ticks().unwrap_or(0)),
            _ => next,
        };
        writer.finish((last - first) as f64, None)?;
        Ok(format!("original {}", name(&params)))
    }

    /// A FLAC file's frames.
    fn flac(&self, path: &str) -> Result<String> {
        let mut from = mka::FlacFrames::new(crate::vfs::File::open(path).with_context(|| format!("open {path}"))?)?;
        let rate = f64::from(from.params.rate);
        let mut out = self.begin(&from.params, 0)?;
        let (mut p, mut at) = (Packet::default(), 0u64);
        while from.read(&mut p)? {
            self.check()?;
            out.write(&p.data, at as f64, p.frames, true, 0)?;
            at += u64::from(p.frames);
            (self.progress)(at as f64 / rate);
        }
        out.finish(at as f64, None)?;
        Ok("original FLAC".into())
    }
}

impl Job<'_> {
    /// A WavPack file's blocks. Those of all channels for a stretch of time make a packet.
    fn wavpack(&self, path: &str) -> Result<String> {
        use std::io::Read;
        let track = crate::decode::probe_file(path)?.into_iter().next().context("no audio found")?;
        let params = Params { codec: Some(Codec::WavPack), rate: track.rate, channels: track.channels, bits: track.bits as u8, ..Default::default() };
        let mut from = std::io::BufReader::with_capacity(1 << 18, crate::vfs::File::open(path).with_context(|| format!("open {path}"))?);
        let mut out = self.begin(&params, 0)?;
        let (mut packet, mut frames, mut at, mut head) = (Vec::new(), 0u32, 0u64, [0u8; 32]);
        loop {
            self.check()?;
            // Tags may stand at the end.
            if from.by_ref().take(32).read_exact(&mut head).is_err() || !head.starts_with(b"wvpk") {
                break;
            }
            let long = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
            let (size, samples, flags) = (long(4), long(20), long(24));
            ensure!((24..1 << 24).contains(&size), "the WavPack file is damaged");
            if flags & 1 << 31 != 0 {
                bail!("DSD can't go into Matroska: choose WavPack, which keeps it as DSD");
            }
            let start = packet.len();
            packet.extend_from_slice(&head);
            ensure!(from.by_ref().take(u64::from(size) - 24).read_to_end(&mut packet)? as u32 == size - 24, "the WavPack file is cut off");
            if samples == 0 {
                // It tells something of the file.
                packet.truncate(start);
                continue;
            }
            frames = frames.max(samples);
            if flags & 0x1000 != 0 {
                out.write(&mka::wavpack_block(&packet)?, at as f64, frames, true, 0)?;
                at += u64::from(frames);
                (packet, frames) = (Vec::new(), 0);
                (self.progress)(at as f64 / f64::from(params.rate));
            }
        }
        out.finish(at as f64, None)?;
        Ok("original WavPack".into())
    }
}

/// The configuration in the header of an ADTS frame, and how long the header is.
fn adts(b: &[u8]) -> Option<(Vec<u8>, usize)> {
    if b.len() < 7 || b[0] != 0xff || b[1] & 0xf6 != 0xf0 {
        return None;
    }
    let (kind, rate, channels) = (b[2] >> 6, b[2] >> 2 & 15, (b[2] & 1) << 2 | b[3] >> 6);
    // Without channels the stream says itself which there are.
    let config = [(kind + 1) << 3 | rate >> 1, (rate & 1) << 7 | channels << 3];
    (channels > 0 && b[6] & 3 == 0).then(|| (config.to_vec(), if b[1] & 1 == 1 { 7 } else { 9 }))
}

/// What a stream is called.
fn name(p: &Params) -> String {
    match p.codec {
        Some(Codec::Dts) => match p.dts {
            Dts::Lossless => "DTS-HD Master Audio",
            Dts::HighRes => "DTS-HD High Resolution",
            Dts::Express => "DTS Express",
            Dts::Core => "DTS",
        }
        .into(),
        Some(Codec::Ac3) => "AC-3".into(),
        Some(Codec::Eac3) => "E-AC-3".into(),
        Some(c) => c.name().to_uppercase(),
        None => String::new(),
    }
}

const PCM: &str = "this is uncompressed PCM, so there is no original track to copy: choose MKA (FLAC in Matroska), which is lossless too";

/// Copy a track's audio to the file `out`, and say what it is. `tags` have FFmpeg's names.
pub fn copy(t: &Track, out: &Path, tags: &[(String, String)], pictures: &[Picture], cancel: &AtomicBool, progress: &dyn Fn(f64)) -> Result<String> {
    let job = Job { out, tags, pictures, cancel, progress };
    job.check()?;
    let path = t.path.as_str();
    let disc = path.to_ascii_lowercase().ends_with(".iso") || bluray::is_folder_disc(path);
    if disc && crate::sacd::Image::open(path).is_ok() || crate::dsdfile::Reader::open(path).is_some() {
        bail!("DSD can't go into Matroska: choose WavPack, which keeps it as DSD");
    }
    if let Some((number, si, chapter)) = dvdv::locate(t.subtrack).filter(|_| disc && dvdv::is_dvd_video(path)) {
        let title = dvdv::open_title(path, number)?;
        let coding = title.audio.get(si).context("the audio stream is missing")?.coding;
        let Some(codec) = coding.codec() else { bail!(PCM) };
        let songs = title.songs();
        let (from, len) = *songs.get(chapter.wrapping_sub(1)).context("the chapter is missing")?;
        let mut reader = dvdv::Reader::new(path, &title, si)?;
        // Past the end, for the packet that lies across it.
        reader.until(from + len, 0.1);
        reader.jump(from)?;
        // Compressed sound always has 48 kHz there.
        let params = job.frames(codec, from, from + len, &mut || {
            let mut p = Packet::default();
            Ok(reader.read(&mut p)?.then(|| Piece { at: p.time.map(|t| t as f64 / 90_000.0), lasts: f64::from(p.frames) / 48_000.0, joined: false, data: p.data }))
        })?;
        return Ok(format!("original {}", name(&params)));
    }
    if bluray::is_bluray(path) {
        return from_bluray(t, &job);
    }
    if disc {
        let disc = dvda::open_disc(path)?;
        let (ts, tn, track) = (t.subtrack / 10000, t.subtrack / 100 % 100, (t.subtrack % 100) as usize);
        let title = disc.titles.iter().find(|t| t.titleset == ts && t.title == tn).context("the title is missing")?;
        let track = track.wrapping_sub(1);
        if !title.tracks.get(track).context("the track is missing")?.format.mlp {
            bail!(PCM);
        }
        let mut reader = dvda::Reader::new(path, title, track)?;
        return job.units(0.0, None, &mut || Ok(reader.next()?.map(|u| piece(u.to_vec()))));
    }
    if t.end > t.start || t.subtrack != 0 {
        bail!("a cue sheet's track can't be cut out exactly without converting: choose MKA (FLAC in Matroska)");
    }
    match demux::kind(path) {
        Some(demux::sniff::Kind::Flac) => return job.flac(path),
        Some(demux::sniff::Kind::WavPack) => return job.wavpack(path),
        _ => {}
    }
    let mut input = demux::open(path, Want::Audio)?;
    match input.stream().params.codec {
        Some(Codec::Pcm(_) | Codec::BlurayPcm) => bail!(PCM),
        Some(Codec::Mlp | Codec::TrueHd) => {
            // A packet may hold several.
            let mut ready: VecDeque<Vec<u8>> = VecDeque::new();
            let mut packet = Packet::default();
            job.units(0.0, None, &mut || {
                while ready.is_empty() {
                    if !input.read(&mut packet)? {
                        return Ok(None);
                    }
                    let mut rest = &packet.data[..];
                    while !rest.is_empty() {
                        let (unit, more) = rest.split_at(first_unit(rest));
                        ready.push_back(unit.to_vec());
                        rest = more;
                    }
                }
                Ok(ready.pop_front().map(piece))
            })
        }
        Some(Codec::Ape | Codec::Tak | Codec::Tta | Codec::WmaLossless) => bail!("Matroska files can't hold this kind of track: choose MKA (FLAC in Matroska), which is lossless too"),
        _ => job.file(input),
    }
}

fn piece(data: Vec<u8>) -> Piece {
    Piece { data, at: None, lasts: 0.0, joined: false }
}

fn from_bluray(t: &Track, job: &Job) -> Result<String> {
    let (playlist, si, chapter) = bluray::locate(t.subtrack);
    // Nothing is decoded, so each clip is read from its beginning.
    from_run(bluray::open_stream(&t.path, playlist, si, |_| 0.0)?, si, chapter, job)
}

fn from_run(mut run: bluray::stream::Run, si: usize, chapter: usize, job: &Job) -> Result<String> {
    let title = run.title().cloned().context("no title")?;
    let coding = title.audio.get(si).context("the audio stream is missing")?.coding;
    let songs = title.songs();
    let (from, len) = *songs.get(chapter.wrapping_sub(1)).context("the chapter is missing")?;
    let to = (chapter < songs.len()).then_some(from + len);
    let kind = |coding| match coding {
        units::TRUEHD => Some(Codec::TrueHd),
        units::AC3 | units::EAC3 => Some(Codec::Eac3),
        units::DTS | units::DTS_HRA | units::DTS_MA => Some(Codec::Dts),
        _ => None,
    };
    // Early enough for the major sync before.
    run.seek(if coding == units::TRUEHD { (from - 0.3).max(0.0) } else { from })?;
    // What the stream really holds has the last word.
    let Some(codec) = kind(run.follow()?.map_or(coding, |u| u.coding)) else { bail!(PCM) };
    let next = &mut || -> Result<Option<Piece>> {
        let unit = match run.next()? {
            Some(u) => Some(u),
            // One stretch ends; the next may follow.
            None if run.follow()?.is_some() => run.next()?,
            None => None,
        };
        let Some(u) = unit else { return Ok(None) };
        ensure!(kind(u.coding) == Some(codec), "its format changes in the middle: choose MKA (FLAC in Matroska)");
        Ok(Some(Piece { joined: u.fresh, at: Some(u.time), lasts: u.lasts.unwrap_or(0.0), data: u.data }))
    };
    if codec == Codec::TrueHd {
        return job.units(from, to, next);
    }
    let params = job.frames(codec, from, from + len, next)?;
    Ok(format!("original {}", name(&params)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{ffmpeg, Folder};

    /// Whatever the songs' times, together they have every unit once, and each begins with a sync.
    #[test]
    fn songs_have_everything_once() {
        let step = 1.0 / 1200.0;
        let units: Vec<Vec<u8>> = (0..5000u32)
            .map(|i| {
                let mut u = vec![0; 12];
                u[4..7].copy_from_slice(if i % 128 == 0 { &[0xf8, 0x72, 0x6f] } else { &[0; 3] });
                u[8..].copy_from_slice(&i.to_be_bytes());
                u
            })
            .collect();
        for shift in 0..300 {
            let at = |k: f64| (k * 640.0 + shift as f64) * step;
            let ends = [0.0, at(1.0), at(2.0), at(3.5)];
            let mut all = Vec::new();
            for (i, from) in ends.iter().enumerate() {
                let mut c = Cutter::new(*from, ends.get(i + 1).copied());
                // As after a seek: from somewhere before.
                let begin = ((from / step) as usize).saturating_sub(300);
                let mut song = Vec::new();
                for (k, u) in units.iter().enumerate().skip(begin) {
                    song.extend(c.take(u.clone(), k as f64 * step, false));
                    if c.done {
                        break;
                    }
                }
                song.extend(c.rest());
                assert!(has_sync(&song[0]), "song {i}, {shift}");
                let start = u32::from_be_bytes(song[0][8..].try_into().unwrap()) as f64 * step;
                assert!(start <= from + NEAR && start > from - 129.0 * step, "song {i} from {from} begins at {start}");
                all.extend(song);
            }
            assert!(all == units, "{shift}");
        }
        // Clips joined with a unit twice: the first of the two goes.
        let mut c = Cutter::new(0.0, None);
        let mut got = Vec::new();
        for (k, u) in units[..200].iter().enumerate() {
            got.extend(c.take(u.clone(), k as f64 * step, k == 128));
        }
        got.extend(c.rest());
        assert_eq!((got.len(), &got[126], &got[127]), (199, &units[126], &units[128]));
    }

    fn copied(t: &Track, out: &Path) -> Result<String> {
        copy(t, out, &[("title".into(), "b".into())], &[], &AtomicBool::new(false), &|_| {})
    }

    /// A file's packets and what the stream says of itself.
    fn packets(p: &Path) -> (Vec<Packet>, demux::Stream) {
        let mut input = demux::open(p.to_str().unwrap(), Want::Audio).unwrap();
        let (mut all, mut p) = (Vec::new(), Packet::default());
        while input.read(&mut p).unwrap() {
            all.push(p.clone());
        }
        (all, input.stream().clone())
    }

    /// From the first major sync on.
    fn begun(units: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        units.into_iter().skip_while(|u| !has_sync(u)).collect()
    }

    fn joined(p: &[Packet]) -> Vec<u8> {
        p.iter().flat_map(|p| p.data.clone()).collect()
    }

    fn sound(p: &Path) -> (u32, Vec<i32>, Vec<i32>) {
        let mut d = crate::decode::Decoder::open(p.to_str().unwrap(), 0).unwrap();
        let mut got = Vec::new();
        while let Some(c) = d.next().unwrap() {
            got.extend(c.data);
        }
        (d.fmt.rate, d.fmt.chmap.clone(), got)
    }

    #[test]
    fn made_up_atmos_is_copied() {
        use crate::mlp::made::*;
        let dir = Folder::new("made-atmos");
        let mut rng = Rng(0x1234_5678_9abc);
        for i in 0..40 {
            let kind = Kind::atmos(&mut rng);
            let units = begun(random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 600, spare: 0, loud: false, kind }));
            let (file, out) = (dir.join("a.thd"), dir.join("a.mka"));
            std::fs::write(&file, units.concat()).unwrap();
            let t = Track { path: file.to_string_lossy().into_owned(), ..Default::default() };
            let said = copied(&t, &out).unwrap();
            assert!(said.contains("Atmos"), "{i}: {said}");
            let got = packets(&out).0;
            let first = got.iter().zip(&units).position(|(a, b)| a.data != *b);
            assert!(joined(&got) == units.concat(), "{i}: {} of {} units, other from {first:?} on", got.len(), units.len());
        }
    }

    /// A Blu-ray's songs, each cut out by itself, have every unit of the clips once and as it is on the disc: where a clip goes on in the
    /// next one, and where that has a clock of its own.
    #[test]
    fn songs_of_a_blu_ray() {
        use crate::bluray::stream::tests::{clip, disc};
        use crate::mlp::made::*;
        let dir = Folder::new("blu-ray-songs");
        let mut rng = Rng(77);
        let mut truehd = |units| {
            let kind = Kind::atmos(&mut rng);
            // Nothing can be made of what comes before the first sync.
            begun(random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: units + 128, spare: 0, loud: false, kind })).into_iter().take(units).collect::<Vec<_>>()
        };
        let stamped = |units: &[Vec<u8>], from: f64, each: f64| -> Vec<(f64, Vec<u8>)> { units.iter().enumerate().map(|(i, u)| (from + i as f64 * each, u.clone())).collect() };
        let song = |clips: &[_], chapter: usize| {
            let out = dir.join(format!("{chapter}.mka"));
            let job = Job { out: &out, tags: &[], pictures: &[], cancel: &AtomicBool::new(false), progress: &|_| {} };
            let said = from_run(disc(clips, |_| 0.0), 0, chapter, &job).unwrap();
            let (p, s) = packets(&out);
            (said, joined(&p), p.len(), s)
        };
        // One stream through both clips, of whose files each has all of it.
        let whole = truehd(4800);
        let all = stamped(&whole, 600.0, 1.0 / 1200.0);
        let clips = [clip(600.0, 1.9, units::TRUEHD, all.clone()), clip(601.9, 2.1, units::TRUEHD, all)];
        let (a, b) = (song(&clips, 1), song(&clips, 2));
        assert!(a.0.contains("Atmos") && b.0.contains("Atmos"));
        assert!([a.1, b.1].concat() == whole.concat(), "{} and {} units", a.2, b.2);
        assert!(a.2.abs_diff(2280) < 130, "{}", a.2);
        // Clips made by themselves.
        let (one, two) = (truehd(2400), truehd(2640));
        let clips = [clip(600.0, 2.0, units::TRUEHD, stamped(&one, 600.0, 1.0 / 1200.0)), clip(4200.0, 2.2, units::TRUEHD, stamped(&two, 4200.0, 1.0 / 1200.0))];
        let (a, b) = (song(&clips, 1), song(&clips, 2));
        assert!(a.1 == one.concat(), "{} units", a.2);
        assert!(b.1 == two.concat(), "{} units", b.2);
        // AC-3 and DTS go by frames: one that lies across the border is only in one song.
        for (codec, ext, coding) in [("ac3", "ac3", units::AC3), ("dca", "dts", units::DTS)] {
            let file = dir.join(format!("a.{ext}"));
            ffmpeg(&["-f", "lavfi", "-i", "anoisesrc=d=4:r=48000:a=0.3:seed=5", "-ac", "2", "-c:a", codec, "-strict", "-2", file.to_str().unwrap()]);
            let (p, _) = packets(&file);
            let each = f64::from(p[0].frames) / 48_000.0;
            let frames: Vec<Vec<u8>> = p.into_iter().map(|p| p.data).collect();
            let length = frames.len() as f64 * each;
            let all = stamped(&frames, 600.0, each);
            let clips = [clip(600.0, 1.7, coding, all.clone()), clip(601.7, length - 1.7, coding, all)];
            let (a, b) = (song(&clips, 1), song(&clips, 2));
            assert!([a.1, b.1].concat() == frames.concat(), "{codec}: {} and {} of {}", a.2, b.2, frames.len());
            assert!((a.3.length.ticks().unwrap() as f64 / 48_000.0 - 1.7).abs() < each, "{codec}");
        }
    }

    /// A file's own packets come out as they were, sound the same and are as long.
    #[test]
    fn files_are_copied_as_they_are() {
        let dir = Folder::new("original");
        for (codec, ext) in [("truehd", "thd"), ("mlp", "mlp"), ("dca", "dts"), ("ac3", "ac3"), ("eac3", "eac3"), ("mp2", "mp2"), ("libmp3lame", "mp3"), ("aac", "m4a"), ("aac", "aac"),
            ("libopus", "opus"), ("vorbis", "ogg"), ("alac", "m4a"), ("flac", "flac"), ("wavpack", "wv"), ("flac", "oga"), ("flac", "mka"), ("libopus", "mka")] {
            for channels in ["2", "6"] {
                if channels == "6" && matches!(codec, "mp2" | "libmp3lame" | "mlp" | "vorbis") {
                    continue;
                }
                let (file, out) = (dir.join(format!("a.{ext}")), dir.join("b.mka"));
                let what = format!("{codec} in {ext}, {channels}");
                ffmpeg(&["-f", "lavfi", "-i", "anoisesrc=d=2.345:r=48000:a=0.3:seed=61", "-ac", channels, "-c:a", codec, "-strict", "-2", file.to_str().unwrap()]);
                let t = Track { path: file.to_string_lossy().into_owned(), ..Default::default() };
                let said = copied(&t, &out).unwrap();
                assert!(said.starts_with("original"), "{what}: {said}");
                if !matches!(ext, "flac" | "wv") {
                    let ((a, _), (b, s)) = (packets(&file), packets(&out));
                    // Their headers aren't in Matroska.
                    let head = if ext == "aac" { 7 } else { 0 };
                    if !matches!(codec, "truehd" | "mlp") {
                        assert_eq!(a.len(), b.len(), "{what}");
                        assert!(a.iter().zip(&b).all(|(a, b)| a.data[head..] == b.data && a.time.unwrap().abs_diff(b.time.unwrap()) < 2), "{what}");
                    }
                    assert!(head > 0 || joined(&a) == joined(&b), "{what}: {} for {} bytes, {} for {} packets", joined(&b).len(), joined(&a).len(), b.len(), a.len());
                    assert!(s.length.ticks().is_some(), "{what}");
                }
                let (a, b) = (sound(&file), sound(&out));
                assert_eq!((a.0, &a.1, a.2.len()), (b.0, &b.1, b.2.len()), "{what}");
                // AC-3's dither is random.
                assert!(a.2 == b.2 || matches!(codec, "ac3" | "eac3"), "{what}");
                assert_eq!(crate::tags::read(out.to_str().unwrap()).unwrap()["title"], "b");
                let length = crate::decode::probe_file(out.to_str().unwrap()).unwrap()[0].duration;
                assert!((length - a.2.len() as f64 / a.1.len() as f64 / 48_000.0).abs() < 0.03, "{what}: {length} s");
                // FFmpeg takes the same packets out, and finds nothing wrong.
                ffmpeg(&["-xerror", "-i", out.to_str().unwrap(), "-c", "copy", "-f", "null", "-"]);
            }
        }
    }

    /// What can't be copied says so, and what to choose instead.
    #[test]
    fn others_are_refused() {
        let dir = Folder::new("not-original");
        for (args, ext) in [(&["-c:a", "pcm_s16le"][..], "wav"), (&["-c:a", "tta"], "tta")] {
            let file = dir.join(format!("a.{ext}"));
            ffmpeg(&[&["-f", "lavfi", "-i", "anoisesrc=d=0.5"][..], args, &[file.to_str().unwrap()]].concat());
            let e = copied(&Track { path: file.to_string_lossy().into_owned(), ..Default::default() }, &dir.join("b.mka")).unwrap_err();
            assert!(format!("{e:#}").contains("choose MKA"), "{ext}: {e:#}");
        }
    }
}
