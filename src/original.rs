//! The converter's "original track": the compressed audio as it is in the source, copied packet by
//! packet into a Matroska file. Dolby Atmos and DTS:X stay whole, as nothing is decoded for it.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::tags::Mka;
use crate::track::Track;
use crate::{bluray, dvda, dvdv, mlp, mlpsrc};
use anyhow::{anyhow, bail, Context, Result};
use ffmpeg_next as ff;
use ff::codec::Id;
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

/// Has a unit a major sync?
pub fn has_sync(unit: &[u8]) -> bool {
    unit.get(4..7) == Some(&[0xf8, 0x72, 0x6f])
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

/// Times of packets that follow each other: by their stamps, but where one can't be right.
#[derive(Default)]
struct Clock {
    now: Option<f64>,
    step: f64,
}

impl Clock {
    /// The time of the next packet, which has this stamp and is this long, as far as they are known.
    fn at(&mut self, stamp: Option<f64>, length: f64) -> f64 {
        if self.step <= 0.0 {
            self.step = length;
        }
        let at = match self.now {
            None => stamp.unwrap_or(0.0),
            Some(now) => match stamp.map(|s| s - now) {
                Some(gap) if gap > 0.0 && gap < 0.25 => {
                    // Not the gap that may be where two clips are joined.
                    if self.step <= 0.0 || gap < 1.5 * self.step {
                        self.step = gap;
                    }
                    now + gap
                }
                _ => now + self.step,
            },
        };
        self.now = Some(at);
        at
    }
}

/// What a copy reports to and is stopped by.
struct Job<'a> {
    out: &'a Path,
    tags: &'a [(String, String)],
    cancel: &'a AtomicBool,
    /// Gets the seconds done.
    progress: &'a dyn Fn(f64),
}

impl Job<'_> {
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        Ok(())
    }

    /// Packets one by one from `next` (data, stamp, length), those of them from `from` to `to`. The packets
    /// around a border belong to the song that has more of them.
    fn frames(&self, mut out: Mka, from: f64, to: Option<f64>, next: &mut dyn FnMut() -> Result<Option<(Vec<u8>, Option<f64>, f64)>>) -> Result<()> {
        let (mut clock, mut first) = (Clock::default(), None);
        while let Some((data, stamp, length)) = next()? {
            self.check()?;
            let at = clock.at(stamp, length);
            let middle = at + clock.step / 2.0;
            if middle < from {
                continue;
            }
            if to.is_some_and(|to| middle >= to) {
                break;
            }
            let at = at - *first.get_or_insert(at);
            out.write(&data, at, clock.step, true)?;
            (self.progress)(at);
        }
        first.context("no audio found")?;
        out.finish()
    }

    /// MLP and TrueHD. `open` opens the source at its beginning.
    fn units(&self, from: f64, to: Option<f64>, open: &dyn Fn() -> Result<mlpsrc::Mlp>) -> Result<String> {
        let mut source = open()?;
        // Its format comes with the first unit.
        if !source.read()? {
            bail!("no audio found");
        }
        let format = source.format().context("no audio found")?;
        if from > 0.0 {
            // Early enough for the sync before.
            source.seek((from - 0.3).max(0.0))?;
        } else {
            source = open()?;
        }
        let id = if format.truehd { Id::TRUEHD } else { Id::MLP };
        let mut out = Mka::create(self.out, self.tags, id, format.rate, &format.chmap())?;
        let (mut cutter, mut written) = (Cutter::new(from, to), 0u64);
        let unit = format.unit() as f64 / format.rate as f64;
        let mut put = |units: Vec<Vec<u8>>| -> Result<()> {
            for u in units {
                let at = written as f64 * unit;
                out.write(&u, at, unit, has_sync(&u))?;
                written += 1;
                if written % 256 == 0 {
                    (self.progress)(at);
                }
            }
            Ok(())
        };
        let mut atmos = false;
        while let Some((data, at, again)) = source.original()? {
            self.check()?;
            atmos |= mlp::has_atmos(&data) == Some(true);
            put(cutter.take(data, at, again))?;
            if cutter.done {
                break;
            }
        }
        put(cutter.rest())?;
        if written == 0 {
            bail!("no audio found");
        }
        out.finish()?;
        Ok(match (format.truehd, atmos) {
            (true, true) => "original TrueHD with Dolby Atmos",
            (true, false) => "original TrueHD",
            _ => "original MLP",
        }
        .into())
    }
}

const PCM: &str = "this is uncompressed PCM, so there is no original track to copy: choose MKA (FLAC in Matroska), which is lossless too";

/// Copy a track's audio to the file `out`, and say what it is. `tags` have FFmpeg's names.
pub fn copy(t: &Track, out: &Path, tags: &[(String, String)], cancel: &AtomicBool, progress: &dyn Fn(f64)) -> Result<String> {
    let job = Job { out, tags, cancel, progress };
    let path = t.path.as_str();
    let disc = path.to_ascii_lowercase().ends_with(".iso") || bluray::is_folder_disc(path);
    if disc && crate::sacd::Image::open(path).is_ok() || crate::dsdfile::Reader::open(path).is_some() {
        bail!("DSD can't go into Matroska: choose WavPack, which keeps it as DSD");
    }
    if let Some((number, si, chapter)) = dvdv::locate(t.subtrack).filter(|_| disc && dvdv::is_dvd_video(path)) {
        let title = dvdv::open_title(path, number)?;
        let coding = title.audio.get(si).context("the audio stream is missing")?.coding;
        if coding == dvdv::Coding::Lpcm {
            bail!(PCM);
        }
        let songs = title.songs();
        let (from, len) = *songs.get(chapter.wrapping_sub(1)).context("the chapter is missing")?;
        let mut reader = dvdv::Reader::new(path, &title, si)?;
        // Past the end, for the packet that lies across it.
        reader.until(from + len + 0.1);
        reader.jump(from)?;
        let file = Mka::create(out, tags, coding.decoder(), t.rate, &usual(t.channels))?;
        job.frames(file, from, Some(from + len), &mut || Ok(reader.next()?.map(|p| (p.data, p.pts.map(|t| t as f64 / 90000.0), 0.0))))?;
        return Ok(format!("original {}", coding.names().0));
    }
    if bluray::is_bluray(path) {
        return from_bluray(t, &job);
    }
    if disc {
        let titles = dvda::open_disc(path)?;
        let (ts, tn, track) = (t.subtrack / 10000, t.subtrack / 100 % 100, (t.subtrack % 100) as usize);
        let title = titles.iter().find(|t| t.titleset == ts && t.title == tn).context("the title is missing")?;
        if !title.mlp {
            bail!(PCM);
        }
        return job.units(0.0, None, &|| mlpsrc::Mlp::disc(path, title, track.wrapping_sub(1)));
    }
    if t.end > t.start || t.subtrack != 0 {
        bail!("a cue sheet's track can't be cut out exactly without converting: choose MKA (FLAC in Matroska)");
    }
    let (input, stream) = crate::decode::open_input(path)?;
    let id = input.stream(stream).unwrap().parameters().id();
    if matches!(id, Id::MLP | Id::TRUEHD) {
        drop(input);
        return job.units(0.0, None, &|| {
            let (input, stream) = crate::decode::open_input(path)?;
            let length = crate::decode::length_of(&input);
            mlpsrc::Mlp::contained(input, stream, length)
        });
    }
    if id.name().starts_with("pcm") {
        bail!(PCM);
    }
    job.check()?;
    drop(input);
    crate::tags::audio_to_mka(Path::new(path), out, tags)?;
    Ok(format!("original {}", id.name()))
}

fn from_bluray(t: &Track, job: &Job) -> Result<String> {
    let path = t.path.as_str();
    let (playlist, si, chapter) = bluray::locate(t.subtrack);
    let mut seeker = bluray::Seeker::new(path, playlist)?;
    let pid = seeker.title.audio.get(si).context("the audio stream is missing")?.pid;
    let songs = seeker.title.songs();
    let (from, len) = *songs.get(chapter.wrapping_sub(1)).context("the chapter is missing")?;
    let to = (chapter < songs.len()).then_some(from + len);
    let (mut input, stream) = bluray::open_input(path, playlist, pid)?;
    let st = input.stream(stream).unwrap();
    let (par, tb) = (st.parameters(), f64::from(st.time_base()));
    let id = par.id();
    if id == Id::TRUEHD {
        drop(input);
        return job.units(from, to, &|| {
            let (input, stream) = bluray::open_input(path, playlist, pid)?;
            mlpsrc::Mlp::bluray(input, stream, Box::new(bluray::Seeker::new(path, playlist)?))
        });
    }
    if id.name().starts_with("pcm") {
        bail!(PCM);
    }
    let what = if crate::dtssrc::is_lossless(&input, stream) { "DTS-HD Master Audio".to_string() } else { id.name().to_uppercase() };
    let title = seeker.title.clone();
    // Where the last packet was, and the offset of its clip.
    let place = std::cell::Cell::new((0.0f64, 0.0f64));
    let read = |input: &mut ff::format::context::Input| -> Result<Option<(Vec<u8>, Option<f64>, f64)>> {
        let mut pkt = ff::Packet::empty();
        loop {
            match pkt.read(input) {
                Ok(()) if pkt.stream() == stream => {
                    let data = pkt.data().unwrap_or_default().to_vec();
                    if id == Id::DTS && crate::dtssrc::is_lpcm(&data) {
                        bail!(PCM);
                    }
                    let time = pkt.pts().map(|t| {
                        let (now, offset) = place.get();
                        let stamp = t as f64 * tb;
                        // A disc's next clip may have a clock of its own.
                        let offset = Some(offset).filter(|o| (stamp - o - now).abs() < 0.25).or_else(|| title.joined(now, offset, stamp)).unwrap_or(offset);
                        place.set((stamp - offset, offset));
                        stamp - offset
                    });
                    return Ok(Some((data, time, pkt.duration() as f64 * tb)));
                }
                Ok(()) => {}
                Err(ff::Error::Eof) => return Ok(None),
                Err(e) => return Err(anyhow!("read {path}: {e}")),
            }
        }
    };
    place.set((0.0, title.offset_at(0.0)));
    let mut first = None;
    if from > 0.0 {
        place.set((from, seeker.seek(&mut input, from)?));
        first = read(&mut input)?;
        // What comes first may lie after the place asked for.
        if first.as_ref().is_none_or(|f| f.1.is_none_or(|t| t > from + NEAR)) {
            let earlier = (from - 0.5).max(0.0);
            place.set((earlier, seeker.seek(&mut input, earlier)?));
            first = None;
        }
    }
    let out = Mka::with(job.out, job.tags, par)?;
    job.frames(out, from, to, &mut || match first.take() {
        Some(f) => Ok(Some(f)),
        None => read(&mut input),
    })?;
    Ok(format!("original {what}"))
}

/// The usual speakers for so many channels.
fn usual(channels: u16) -> Vec<i32> {
    crate::convert::LAYOUTS.iter().find(|l| l.1.len() == channels as usize).map_or_else(|| vec![-1; channels as usize], |l| l.1.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn times_go_on_over_a_join() {
        let mut c = Clock::default();
        let got: Vec<f64> = [Some(5.0), Some(5.01), None, Some(5.03), Some(600.0), Some(600.01), Some(2.0)].map(|s| c.at(s, 0.01)).to_vec();
        for (i, t) in got.iter().enumerate() {
            assert!((t - 5.0 - i as f64 * 0.01).abs() < 1e-9, "{got:?}");
        }
    }

    #[test]
    fn made_up_atmos_is_copied() {
        use crate::mlp::made::*;
        crate::decode::init();
        let dir = std::env::temp_dir().join(format!("barfoo-made-atmos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut rng = Rng(0x1234_5678_9abc);
        let mut copied = 0;
        for i in 0..150 {
            let kind = Kind::atmos(&mut rng);
            let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 600, spare: 0, loud: false, kind });
            let file = dir.join("a.thd");
            std::fs::write(&file, units.concat()).unwrap();
            let out = dir.join("a.mka");
            let t = Track { path: file.to_string_lossy().into_owned(), ..Default::default() };
            match copy(&t, &out, &[], &AtomicBool::new(false), &|_| {}) {
                Ok(s) => { copied += 1; assert!(s.contains("Atmos"), "{s}"); }
                Err(e) => println!("{i}: {e:#}"),
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        println!("{copied} copied");
    }

    /// A disc's songs, put together again, are the stream that went onto it.
    /// `BARFOO_COPY=<disc>` with the streams beside it as a.thd, a.dts, a.ac3; the copies go to `BARFOO_COPIES`.
    #[test]
    #[ignore]
    fn discs_are_copied_whole() {
        crate::decode::init();
        let disc = std::env::var("BARFOO_COPY").unwrap();
        let to = std::path::PathBuf::from(std::env::var("BARFOO_COPIES").unwrap());
        std::fs::create_dir_all(&to).unwrap();
        let tracks = crate::isoformat::every(|| crate::decode::probe_disc(&disc)).unwrap();
        let mut whole: std::collections::BTreeMap<String, (Vec<u8>, f64)> = Default::default();
        for t in &tracks {
            let out = to.join(format!("{}-{}.mka", t.codec.replace(['/', ' '], "_"), t.subtrack));
            let said = copy(t, &out, &[], &AtomicBool::new(false), &|_| {});
            let length = crate::decode::probe_file(&out.to_string_lossy()).map(|p| p[0].duration);
            println!("{} {} {:.3} s: {said:?}, {length:?}", t.subtrack, t.codec, t.duration);
            said.unwrap();
            assert!((length.unwrap() - t.duration).abs() < 0.2);
            let (mut input, stream) = crate::decode::open_input(&out.to_string_lossy()).unwrap();
            let all = whole.entry(t.codec.clone()).or_default();
            for (st, pkt) in input.packets() {
                if st.index() == stream {
                    all.0.extend_from_slice(pkt.data().unwrap());
                }
            }
        }
        for (codec, (got, _)) in whole {
            let source = ["thd", "dts", "ac3"].map(|e| std::fs::read(to.with_file_name(format!("a.{e}"))).unwrap_or_default());
            let near = source.iter().min_by_key(|s| s.iter().zip(&got).position(|(a, b)| a != b).map_or(0, |p| usize::MAX - p)).unwrap();
            let first = near.iter().zip(&got).position(|(a, b)| a != b);
            println!("{codec}: {} bytes of {}, first difference {first:?}", got.len(), near.len());
        }
    }

    /// A file's own packets come out as they were, and play the same.
    #[test]
    fn files_are_copied_as_they_are() {
        crate::decode::init();
        let dir = std::env::temp_dir().join(format!("barfoo-original-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let packets = |p: &Path| {
            let (mut input, stream) = crate::decode::open_input(&p.to_string_lossy()).unwrap();
            let mut all = Vec::new();
            for (st, pkt) in input.packets() {
                if st.index() == stream {
                    all.extend_from_slice(pkt.data().unwrap());
                }
            }
            all
        };
        let sound = |p: &Path| {
            let mut d = crate::decode::Decoder::open(&p.to_string_lossy(), 0).unwrap();
            let mut got = Vec::new();
            while let Some(c) = d.next().unwrap() {
                got.extend(c.data);
            }
            (d.fmt.rate, d.fmt.chmap.clone(), got)
        };
        for (codec, ext) in [("truehd", "thd"), ("mlp", "mlp"), ("dca", "dts"), ("ac3", "ac3"), ("eac3", "eac3"), ("libmp3lame", "mp3"), ("flac", "flac")] {
            let file = dir.join(format!("a.{ext}"));
            let made = crate::config::tool("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", "anoisesrc=duration=2:sample_rate=48000:seed=61:amplitude=0.3", "-ac", "2", "-c:a", codec, "-strict", "-2", "-y"])
                .arg(&file)
                .status();
            if !made.is_ok_and(|s| s.success()) {
                eprintln!("no {codec} here: not tested");
                continue;
            }
            let out = dir.join("a.mka");
            let t = Track { path: file.to_string_lossy().into_owned(), ..Default::default() };
            let said = copy(&t, &out, &[("title".into(), "b".into())], &AtomicBool::new(false), &|_| {}).unwrap();
            assert!(said.starts_with("original"), "{said}");
            assert!(packets(&file) == packets(&out), "{codec}");
            if codec != "libmp3lame" {
                assert!(sound(&file) == sound(&out), "{codec}");
            }
            assert_eq!(crate::tags::read(&out.to_string_lossy()).unwrap()["title"], "b");
            let length = crate::decode::probe_file(&out.to_string_lossy()).unwrap()[0].duration;
            assert!((length - 2.0).abs() < 0.08, "{codec}: {length} s");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
