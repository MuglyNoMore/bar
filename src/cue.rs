//! Cue sheets: an album stored as one audio file plus a .cue becomes one playlist entry per
//! track, each a time range within that file.

use crate::track::Track;
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct CueTrack {
    number: u32,
    title: String,
    performer: String,
    /// INDEX 01 in seconds; None until that line has come.
    start: Option<f64>,
}

struct CueFile {
    /// As the sheet names it, and the audio file that is meant (empty: not found).
    name: String,
    path: PathBuf,
    tracks: Vec<CueTrack>,
}

#[derive(Default)]
struct Sheet {
    title: String,
    performer: String,
    date: String,
    files: Vec<CueFile>,
    /// The last file with tracks so far.
    last: Option<usize>,
}

/// The argument of a cue command: quoted text, or the rest of the line.
fn arg(rest: &str) -> String {
    let rest = rest.trim();
    match rest.strip_prefix('"') {
        Some(q) => q.split('"').next().unwrap_or("").to_string(),
        None => rest.to_string(),
    }
}

/// A sheet's text: UTF-16 (which a mark or the zeros in it tell), UTF-8, or else Latin-1.
fn text(raw: &[u8]) -> String {
    let wide = |raw: &[u8], word: fn([u8; 2]) -> u16| -> String {
        char::decode_utf16(raw.as_chunks::<2>().0.iter().map(|b| word(*b))).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
    };
    match raw {
        [0xff, 0xfe, rest @ ..] => wide(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => wide(rest, u16::from_be_bytes),
        [a, 0, ..] if *a != 0 => wide(raw, u16::from_le_bytes),
        [0, b, ..] if *b != 0 => wide(raw, u16::from_be_bytes),
        _ => {
            let raw = raw.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(raw);
            std::str::from_utf8(raw).map_or_else(|_| raw.iter().map(|b| *b as char).collect(), str::to_string)
        }
    }
}

/// A time as `mm:ss:ff`, with 75 frames a second.
fn time(s: &str) -> Option<f64> {
    let mut parts = s.split(':').map(|p| p.parse::<u32>().ok());
    let (m, s, f) = (parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then(|| m as f64 * 60.0 + s as f64 + f as f64 / 75.0)
}

/// The track that a line belongs to. Where a track's gap is at the end of the file before ("gaps appended"), its
/// TRACK line comes before the FILE line of its own file, and only INDEX 01 after that.
fn current(sheet: &mut Sheet) -> Option<&mut CueTrack> {
    let at = sheet.last?;
    let last = at + 1 == sheet.files.len();
    sheet.files[at].tracks.last_mut().filter(|t| last || t.start.is_none())
}

/// What a sheet says, its files not looked for yet.
fn parse(text: &str) -> Sheet {
    let mut sheet = Sheet::default();
    // Has a track been named?
    let mut begun = false;
    for line in text.split(['\r', '\n']) {
        let line = line.trim();
        let (cmd, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let full = sheet.files.len() >= 1000;
        let track = current(&mut sheet);
        match (cmd.to_ascii_uppercase().as_str(), track) {
            // No sheet has so many: each line looks through them all.
            ("FILE", _) if full => break,
            // A file that cannot be found still opens a section, so its tracks are skipped.
            ("FILE", _) => sheet.files.push(CueFile { name: arg(rest), path: PathBuf::new(), tracks: Vec::new() }),
            ("TRACK", _) => {
                let number = rest.split_whitespace().next().and_then(|n| n.parse().ok()).unwrap_or(0);
                if let Some(f) = sheet.files.last_mut() {
                    begun = true;
                    f.tracks.push(CueTrack { number, title: String::new(), performer: String::new(), start: None });
                    sheet.last = Some(sheet.files.len() - 1);
                }
            }
            ("TITLE", Some(t)) => t.title = arg(rest),
            ("TITLE", None) if !begun => sheet.title = arg(rest),
            ("PERFORMER", Some(t)) => t.performer = arg(rest),
            ("PERFORMER", None) if !begun => sheet.performer = arg(rest),
            ("REM", None) if !begun => {
                if let Some(d) = rest.trim().strip_prefix("DATE") {
                    sheet.date = arg(d);
                }
            }
            ("INDEX", Some(t)) => {
                let mut it = rest.split_whitespace();
                if it.next().and_then(|n| n.parse::<u32>().ok()) == Some(1) {
                    if let Some(start) = it.next().and_then(time) {
                        t.start = Some(start);
                        sheet.settle();
                    }
                }
            }
            _ => {}
        }
    }
    for f in &mut sheet.files {
        // A file's first track is taken to begin with it; others without a beginning can't be played.
        if let Some(t) = f.tracks.first_mut() {
            t.start.get_or_insert(0.0);
        }
        f.tracks.retain(|t| t.start.is_some());
    }
    sheet
}

impl Sheet {
    /// A track that has just got its beginning lies in the last file named, wherever its TRACK line was.
    fn settle(&mut self) {
        let (Some(at), end) = (self.last, self.files.len() - 1) else { return };
        if at < end {
            let track = self.files[at].tracks.pop();
            self.files[end].tracks.extend(track);
            self.last = Some(end);
        }
    }

    /// Find the audio files. A folder is listed once, and only where something isn't there as it is named.
    fn resolve(&mut self, dir: &Path) {
        let mut listed = None;
        for f in &mut self.files {
            // A sheet made on Windows has `\` between folders, which other systems don't take.
            let other = f.name.replace('\\', "/");
            let direct = [&f.name, &other].map(|n| dir.join(n)).into_iter().find(|p| is_file(p));
            f.path = direct.or_else(|| stand_in(dir, &other, listed.get_or_insert_with(|| names(dir)))).unwrap_or_default();
        }
    }
}

/// The files of a folder.
fn names(dir: &Path) -> Vec<String> {
    let dir = dir.to_string_lossy();
    let dir = if dir.is_empty() { "." } else { &dir };
    crate::vfs::list(dir).unwrap_or_default().into_iter().filter(|(_, is_dir)| !is_dir).map(|(name, _)| name).collect()
}

/// For an audio file that is missing, one beside the sheet with the same stem (a cue made for a .wav often sits
/// beside a .flac or .dts): of several the one whose kind comes first in `AUDIO_EXTS`, and one with the
/// same capitals before others.
fn stand_in(dir: &Path, name: &str, names: &[String]) -> Option<PathBuf> {
    let stem = Path::new(name).file_stem()?.to_string_lossy().into_owned();
    let small = stem.to_lowercase();
    let rank = |found: &String| {
        let (own, ext) = found.rsplit_once('.')?;
        let kind = crate::config::AUDIO_EXTS.iter().filter(|e| **e != "cue" && **e != "iso").position(|e| ext.eq_ignore_ascii_case(e))?;
        (own.to_lowercase() == small).then_some((own != stem, kind))
    };
    names.iter().filter_map(|n| Some((rank(n)?, n))).min().map(|(_, n)| dir.join(n))
}

fn is_file(p: &Path) -> bool {
    crate::vfs::is_file(&p.to_string_lossy())
}

/// Sheets read lately, with their size and date: adding a folder asks for each several times.
static LATELY: Mutex<Option<HashMap<String, Held>>> = Mutex::new(None);

struct Held {
    stamp: (u64, Option<std::time::SystemTime>),
    read: Instant,
    sheet: Arc<Sheet>,
}

/// How long a sheet is held at most, as other files may have come beside it, and how many.
const HOLD: Duration = Duration::from_secs(300);
const MOST: usize = 4096;

/// A sheet with its files found.
fn sheet(path: &str) -> Result<Arc<Sheet>> {
    let stamp = crate::vfs::stamp(path);
    let held = LATELY.lock().unwrap().as_ref().and_then(|l| l.get(path)).filter(|h| Some(h.stamp) == stamp && h.read.elapsed() < HOLD).map(|h| h.sheet.clone());
    // An audio file may have gone since, with another in its place, as after a conversion.
    if let Some(sheet) = held.filter(|s| s.files.iter().all(|f| is_file(&f.path))) {
        return Ok(sheet);
    }
    let mut sheet = parse(&text(&crate::vfs::read_small(path)?));
    sheet.resolve(Path::new(path).parent().unwrap_or(Path::new(".")));
    let sheet = Arc::new(sheet);
    // One whose files aren't all there is looked at again: they may be on their way.
    if let Some(stamp) = stamp.filter(|_| sheet.files.iter().all(|f| !f.path.as_os_str().is_empty())) {
        let mut lately = LATELY.lock().unwrap();
        let held = lately.get_or_insert_default();
        if held.len() >= MOST {
            held.retain(|_, h| h.read.elapsed() < HOLD);
        }
        if held.len() < MOST {
            held.insert(path.to_string(), Held { stamp, read: Instant::now(), sheet: sheet.clone() });
        }
    }
    Ok(sheet)
}

/// Audio files a cue sheet covers (so a folder scan does not also add them whole).
pub fn referenced_files(path: &str) -> Vec<PathBuf> {
    sheet(path).map(|s| s.files.iter().map(|f| &f.path).filter(|p| !p.as_os_str().is_empty()).cloned().collect()).unwrap_or_default()
}

pub fn tracks(path: &str) -> Result<Vec<Track>> {
    let sheet = sheet(path)?;
    let mut out = Vec::new();
    let mut failed = None;
    for file in &sheet.files {
        if file.tracks.is_empty() || file.path.as_os_str().is_empty() {
            continue;
        }
        let audio = file.path.to_string_lossy().into_owned();
        // One file that can't be read doesn't take the other files' tracks with it.
        let base = match crate::decode::probe_file(&audio) {
            Ok(found) => found.into_iter().next(),
            Err(e) => {
                crate::errlog::report(&audio, &format!("left out of the cue sheet: {e:#}"));
                failed = Some(e);
                None
            }
        };
        let Some(base) = base else { continue };
        let first = out.len();
        // The last track ends where the file does, not where it was estimated to.
        let whole = crate::decode::counted(&audio, u64::MAX).unwrap_or(base.duration);
        for (i, t) in file.tracks.iter().enumerate() {
            let start = t.start.unwrap_or(0.0);
            let end = file.tracks.get(i + 1).and_then(|n| n.start).unwrap_or(whole);
            if end <= start {
                if whole <= 0.0 && i + 1 == file.tracks.len() {
                    crate::errlog::report(&audio, "the last track of the cue sheet is left out: how long the file is can't be told");
                }
                continue;
            }
            out.push(Track {
                subtrack: t.number.max(1),
                title: if t.title.is_empty() { format!("Track {}", t.number) } else { t.title.clone() },
                artist: [&t.performer, &sheet.performer, &base.artist].into_iter().find(|s| !s.is_empty()).cloned().unwrap_or_default(),
                album: if sheet.title.is_empty() { base.album.clone() } else { sheet.title.clone() },
                track_no: t.number.to_string(),
                year: if sheet.date.is_empty() { base.year.clone() } else { sheet.date.clone() },
                duration: end - start,
                start,
                end,
                size: if whole > 0.0 { (base.size as f64 * (end - start) / whole) as u64 } else { 0 },
                ..base.clone()
            });
        }
        // Tags edited in barfoo for these tracks (folder's barfoo.xml, by track number).
        if crate::metabase::sidecar(&audio) {
            crate::metabase::overlay(&audio, &mut out[first..]);
        }
    }
    if let Some(e) = failed.filter(|_| out.is_empty()) {
        return Err(e);
    }
    if out.is_empty() {
        bail!("{path}: no playable tracks (is the audio file beside the cue sheet?)");
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Folder(crate::testing::Folder);

    impl Folder {
        pub(crate) fn new(tag: &str) -> Self {
            Folder(crate::testing::Folder::new(tag))
        }

        pub(crate) fn put(&self, name: &str, data: impl AsRef<[u8]>) -> String {
            let p = self.0.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, data).unwrap();
            p.to_string_lossy().into_owned()
        }

        /// A mono WAV at 8 kHz, in which every sample says which second it is in, from 1 on.
        pub(crate) fn wav(&self, name: &str, secs: u32) -> String {
            let mut w = b"RIFF".to_vec();
            w.extend((36 + secs * 16000).to_le_bytes());
            w.extend(b"WAVEfmt ");
            for v in [16u32, 1 | 1 << 16, 8000, 16000, 2 | 16 << 16] {
                w.extend(v.to_le_bytes());
            }
            w.extend(b"data");
            w.extend((secs * 16000).to_le_bytes());
            w.extend((0..secs * 8000).flat_map(|i| (1 + (i / 8000) as i16).to_le_bytes()));
            self.put(name, w)
        }
    }

    /// The tracks of a sheet: title, file and its second from and to.
    fn listed(sheet: &str) -> Vec<(String, String, f64, f64)> {
        let name = |p: &str| Path::new(p).file_name().unwrap().to_string_lossy().into_owned();
        tracks(sheet).unwrap().iter().map(|t| (t.title.clone(), name(&t.path), t.start, t.end)).collect()
    }

    fn are(sheet: &str, wanted: &[(&str, &str, f64, f64)]) {
        let wanted: Vec<_> = wanted.iter().map(|(t, f, a, b)| (t.to_string(), f.to_string(), *a, *b)).collect();
        assert_eq!(listed(sheet), wanted);
    }

    /// Folders as Windows writes them, and a sheet of nothing but files, which takes no longer than any other of its length.
    #[test]
    fn odd_sheets() {
        let d = Folder::new("odd");
        d.wav("CD1/a.wav", 2);
        d.wav("b.wav", 3);
        let sheet = |name: &str| format!("FILE \"{name}\" WAVE\n  TRACK 01 AUDIO\n    TITLE One\n    INDEX 01 00:00:00\n");
        are(&d.put("a.cue", sheet("CD1\\a.wav")), &[("One", "a.wav", 0.0, 2.0)]);
        are(&d.put("b.cue", sheet("gone\\b.ape")), &[("One", "b.wav", 0.0, 3.0)]);
    }

    #[test]
    fn made_up_numbers_of_files_end() {
        assert_eq!(parse(&"FILE a\n".repeat(1500)).files.len(), 1000);
    }

    /// "Gaps appended": a track's TRACK line and its gap are in the section of the file before.
    #[test]
    fn gaps_at_the_end_of_the_file_before() {
        let d = Folder::new("gaps");
        for (name, secs) in [("a.wav", 2), ("b.wav", 3), ("c.wav", 4)] {
            d.wav(name, secs);
        }
        let head = "TITLE Album\nPERFORMER Band\n";
        let one = "FILE \"a.wav\" WAVE\n  TRACK 01 AUDIO\n    TITLE One\n    INDEX 01 00:00:00\n  TRACK 02 AUDIO\n    TITLE Two\n    INDEX 00 00:01:00\n";
        let two = "FILE \"b.wav\" WAVE\n    INDEX 01 00:00:00\n  TRACK 03 AUDIO\n    TITLE Three\n    PERFORMER Guest\n    INDEX 00 00:02:00\n";
        let all = d.put("all.cue", format!("{head}{one}{two}FILE \"c.wav\" WAVE\n    INDEX 01 00:00:00\n"));
        are(&all, &[("One", "a.wav", 0.0, 2.0), ("Two", "b.wav", 0.0, 3.0), ("Three", "c.wav", 0.0, 4.0)]);
        assert_eq!(tracks(&all).unwrap().iter().map(|t| (t.subtrack, t.artist.as_str())).collect::<Vec<_>>(), [(1, "Band"), (2, "Band"), (3, "Guest")]);
        // What stands between the FILE line and the INDEX is the track's, not the sheet's.
        let late = d.put("late.cue", format!("{head}{}FILE \"b.wav\" WAVE\n    TITLE Zwei\n    PERFORMER Other\n    INDEX 01 00:00:37\n", one));
        are(&late, &[("One", "a.wav", 0.0, 2.0), ("Zwei", "b.wav", 37.0 / 75.0, 3.0)]);
        assert_eq!(tracks(&late).unwrap()[1].album, "Album");
        // Only some tracks are like this; the last two share a file.
        let some = d.put("some.cue", format!("{head}{one}{two}    INDEX 01 00:02:15\nFILE \"c.wav\" WAVE\n  TRACK 04 AUDIO\n    TITLE Four\n    INDEX 01 00:00:00\n"));
        are(&some, &[("One", "a.wav", 0.0, 2.0), ("Two", "b.wav", 0.0, 2.2), ("Three", "b.wav", 2.2, 3.0), ("Four", "c.wav", 0.0, 4.0)]);
        // A file that isn't there takes only its own track with it.
        let gone = d.put("gone.cue", format!("{head}{one}{}FILE \"c.wav\" WAVE\n    INDEX 01 00:00:00\n", two.replace("b.wav", "x.wav")));
        are(&gone, &[("One", "a.wav", 0.0, 2.0), ("Three", "c.wav", 0.0, 4.0)]);
        // A track that never begins is left out and ends nothing; a file's first begins with it.
        let never = d.put("never.cue", "FILE c.wav WAVE\nTRACK 01 AUDIO\nTITLE One\nTRACK 02 AUDIO\nTITLE Two\nINDEX 00 00:01:00\nTRACK 03 AUDIO\nTITLE Three\nINDEX 01 00:03:00\n");
        are(&never, &[("One", "c.wav", 0.0, 3.0), ("Three", "c.wav", 3.0, 4.0)]);
    }

    /// Where an MP3 doesn't say how long it is, that is estimated from some parts of it.
    #[test]
    fn the_last_track_ends_with_the_file() {
        let d = Folder::new("length");
        let mp3 = d.put("a.mp3", "");
        crate::testing::ffmpeg(&["-f", "lavfi", "-i", "aevalsrc=random(0)*lt(t\\,100)|random(1)*lt(t\\,100):s=44100:d=200", "-q:a", "2", "-write_xing", "0", "-id3v2_version", "0", &mp3]);
        let estimated = crate::decode::probe_file(&mp3).unwrap()[0].duration;
        assert!((estimated - 200.0).abs() > 1.0, "{estimated}");
        let sheet = d.put("a.cue", "FILE a.mp3 MP3\nTRACK 01 AUDIO\nINDEX 01 00:00:00\nTRACK 02 AUDIO\nINDEX 01 03:15:00\n");
        let all = tracks(&sheet).unwrap();
        assert!(all.len() == 2 && all[0].end == 195.0 && (all[1].end - 200.0).abs() < 0.1, "{estimated}, {:?}", all.last().map(|t| t.end));
    }

    #[test]
    fn encodings_and_line_ends() {
        let d = Folder::new("text");
        let audio = d.wav("Björk.wav", 5);
        let sheet = "TITLE \"Hyperballad é\"\nREM DATE 1995\nFILE \"Björk.wav\" WAVE\nTRACK 01 AUDIO\nTITLE \"Jóga 宇\"\nINDEX 01 00:00:00\nTRACK 02 AUDIO\nTITLE Two\nINDEX 01 00:02:00\n";
        let wide = |s: &str, order: fn(u16) -> [u8; 2]| s.encode_utf16().flat_map(order).collect::<Vec<u8>>();
        let marked = format!("\u{feff}{sheet}");
        let mut odd = wide(&marked, u16::to_le_bytes);
        odd.push(b'x');
        let forms = [
            sheet.as_bytes().to_vec(),
            marked.clone().into_bytes(),
            wide(&marked, u16::to_le_bytes),
            wide(&marked, u16::to_be_bytes),
            wide(sheet, u16::to_le_bytes),
            wide(sheet, u16::to_be_bytes),
            odd,
            sheet.replace('\n', "\r").into_bytes(),
            sheet.replace('\n', "\r\n").into_bytes(),
            wide(&marked.replace('\n', "\r"), u16::to_le_bytes),
        ];
        for (i, form) in forms.iter().enumerate() {
            let cue = d.put(&format!("{i}.cue"), form);
            are(&cue, &[("Jóga 宇", "Björk.wav", 0.0, 2.0), ("Two", "Björk.wav", 2.0, 5.0)]);
            let first = tracks(&cue).unwrap().remove(0);
            assert_eq!((first.album.as_str(), first.year.as_str()), ("Hyperballad é", "1995"), "{i}");
            assert_eq!(referenced_files(&cue), [PathBuf::from(&audio)], "{i}");
        }
        let latin: Vec<u8> = sheet.replace('宇', "").chars().map(|c| c as u8).collect();
        assert_eq!(tracks(&d.put("latin.cue", latin)).unwrap()[0].album, "Hyperballad é");
    }

    /// A time that isn't one leaves its track without a beginning.
    #[test]
    fn times_that_are_none() {
        assert_eq!([time("01:02:15"), time("0:0:0"), time("100:00:00")], [Some(62.2), Some(0.0), Some(6000.0)]);
        let d = Folder::new("times");
        d.wav("a.wav", 9);
        for bad in ["nan:0:0", "inf:0:0", "-1:0:0", "0:-3:0", "1:2", "1:2:3:4", "", "99999999999:0:0", "0:0:1e3"] {
            assert_eq!(time(bad), None, "{bad}");
            let cue = d.put("bad.cue", format!("FILE a.wav WAVE\nTRACK 01 AUDIO\nTITLE One\nINDEX 01 0:1:0\nTRACK 02 AUDIO\nTITLE Two\nINDEX 01 {bad}\nTRACK 03 AUDIO\nTITLE Three\nINDEX 01 0:5:0\n"));
            are(&cue, &[("One", "a.wav", 1.0, 5.0), ("Three", "a.wav", 5.0, 9.0)]);
        }
        let first = d.put("first.cue", "FILE a.wav WAVE\nTRACK 01 AUDIO\nTITLE One\nINDEX 01 nan:0:0\n");
        are(&first, &[("One", "a.wav", 0.0, 9.0)]);
    }

    /// A file that isn't there as it is named: another of the same stem beside the sheet.
    #[test]
    fn files_that_stand_in() {
        let d = Folder::new("stand-in");
        let names: Vec<String> = ["Album.txt", "Album.ape", "Album.FLAC", "Albums.flac", "album.cue", "ALBUM.flac"].map(String::from).into();
        let found = |name: &str, names: &[String]| stand_in(Path::new("m"), name, names).map(|p| p.strip_prefix("m").unwrap().to_string_lossy().into_owned());
        assert_eq!(found("Album.wav", &names).as_deref(), Some("Album.FLAC"));
        assert_eq!(found("rips/Album.wav", &names[..2]).as_deref(), Some("Album.ape"));
        assert_eq!(found("album.wav", &names[..3]).as_deref(), Some("Album.FLAC"));
        assert_eq!((found("Other.wav", &names), found("..", &names)), (None, None));
        // The sheet is held, but not when a file is missing, or once it has changed.
        let cue = d.put("x.cue", "FILE \"x.flac\" WAVE\nTRACK 01 AUDIO\nTITLE One\nINDEX 01 00:00:00\n");
        assert!(tracks(&cue).unwrap_err().to_string().contains("no playable tracks") && referenced_files(&cue).is_empty());
        let wav = d.wav("X.WAV", 3);
        are(&cue, &[("One", "X.WAV", 0.0, 3.0)]);
        assert_eq!(referenced_files(&cue), [PathBuf::from(&wav)]);
        d.put("x.cue", "FILE \"x.flac\" WAVE\nTRACK 01 AUDIO\nTITLE Another\nINDEX 01 00:00:00\n");
        are(&cue, &[("Another", "X.WAV", 0.0, 3.0)]);
        // Nor when a file it was held with has gone.
        std::fs::rename(&wav, d.put("x.ape", "")).unwrap();
        assert_eq!(referenced_files(&cue), [Path::new(&cue).with_extension("ape")]);
    }

    /// A seek to before a track's start goes to its start, not into the track before.
    #[test]
    fn seeks_stay_in_the_track() {
        let d = Folder::new("seek");
        d.wav("a.wav", 9);
        let cue = d.put("a.cue", "FILE a.wav WAVE\nTRACK 01 AUDIO\nINDEX 01 0:0:0\nTRACK 02 AUDIO\nINDEX 01 0:5:0\n");
        let t = tracks(&cue).unwrap().remove(1);
        let mut decoder = crate::decode::Decoder::open(&t.path, 0).unwrap();
        decoder.set_range(t.start, t.end).unwrap();
        for (at, second) in [(0.0, 6), (-3.0, 6), (-30.0, 6), (2.0, 8), (-0.001, 6)] {
            decoder.seek(at).unwrap();
            let c = decoder.next().unwrap().unwrap();
            assert_eq!((c.data[0], c.pos), (second << 16, at.max(0.0)), "{at}");
            let mut n = c.data.len();
            while let Some(c) = decoder.next().unwrap() {
                n += c.data.len();
            }
            assert_eq!(n, ((4.0 - at.max(0.0)) * 8000.0) as usize, "{at}");
        }
    }
}
