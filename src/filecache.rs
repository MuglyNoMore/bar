//! What barfoo read from each file, remembered between runs, so music added again isn't read
//! again. Only adding uses it (`scan`); a refresh and everything that follows a tag edit read the
//! file itself.
//!
//! An entry holds good while every file it came from is as it was: the file, and the tag XML
//! or audio files that go with it (`parts`). Each is known by its size, its date and, where the file
//! system keeps one, the time of its last change of any kind: that moves even when a tag editor puts
//! the old date back. Nothing that failed, or that was reported as a problem, is remembered.
//!
//! It is a database of its own (`filecache.db`), not `barfoo.db`: the playlists can be emptied
//! without it, and it can be deleted at any time.

use crate::isoformat::{Format, Version};
use crate::track::Track;
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Raise this whenever reading a file gives something new or different (`decode::probe`, `cue`,
/// `Track`): what older versions remembered is then dropped.
const VERSION: i64 = 1;

/// Entries not used for this many days are dropped.
const KEEP_DAYS: i64 = 365;

/// Files changed this recently aren't remembered: some file systems keep times to 2 seconds, so
/// another change right after could look the same.
const SETTLED: Duration = Duration::from_secs(4);

pub struct Read {
    pub tracks: Vec<Track>,
    pub versions: Vec<Version>,
}

struct Entry {
    path: String,
    mode: String,
    parts: String,
    data: String,
}

pub struct Cache {
    conn: Mutex<Option<Connection>>,
    pending: Mutex<Vec<Entry>>,
}

static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();

fn cache() -> &'static Cache {
    CACHE.get_or_init(|| Cache::open(&crate::config::data_dir().join("filecache.db")))
}

/// `probe` (or, with `asking`, `probe_versions`) for adding to a playlist: from memory when the file
/// hasn't changed. Also says whether it had to be read.
pub fn probe(path: &str, asking: bool) -> (anyhow::Result<Read>, bool) {
    cache().probe(path, asking, read)
}

fn read(path: &str, versions: bool) -> anyhow::Result<Read> {
    if versions {
        crate::decode::probe_versions(path).map(|(tracks, versions)| Read { tracks, versions })
    } else {
        crate::decode::probe(path).map(|tracks| Read { tracks, versions: Vec::new() })
    }
}

/// Write what was read since the last call.
pub fn flush() {
    cache().flush();
}

/// Barfoo changed this file, or is told to read it again.
pub fn forget(path: &str) {
    cache().forget(path);
}

/// How many files are remembered.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn count() -> usize {
    cache().count()
}

/// Forget everything.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn clear() -> bool {
    cache().clear()
}

fn is_cue(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".cue")
}

fn is_disc(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".iso") || crate::bluray::is_folder_disc(path)
}

/// Size, date and time of the last change of any kind (0 where there is none), and the newer of the
/// two times.
fn stamp(p: &Path) -> Option<(u64, i128, i128)> {
    let m = std::fs::metadata(p).ok()?;
    let since = |t: SystemTime| t.duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as i128).unwrap_or(0);
    Some((m.len(), since(m.modified().ok()?), changed(p, &m)))
}

#[cfg(unix)]
fn changed(_: &Path, m: &std::fs::Metadata) -> i128 {
    use std::os::unix::fs::MetadataExt;
    m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128
}

/// NTFS keeps it, but only an open file tells.
#[cfg(windows)]
fn changed(p: &Path, _: &std::fs::Metadata) -> i128 {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Storage::FileSystem::{FileBasicInfo, GetFileInformationByHandleEx, FILE_BASIC_INFO};
    const FILE_READ_ATTRIBUTES: u32 = 0x80;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    let Ok(f) = std::fs::OpenOptions::new().access_mode(FILE_READ_ATTRIBUTES).custom_flags(FILE_FLAG_BACKUP_SEMANTICS).open(p) else { return 0 };
    let mut info = FILE_BASIC_INFO::default();
    let size = std::mem::size_of::<FILE_BASIC_INFO>() as u32;
    let ok = unsafe { GetFileInformationByHandleEx(HANDLE(f.as_raw_handle()), FileBasicInfo, &mut info as *mut _ as *mut _, size) };
    // 100 ns steps since 1601.
    match ok {
        Ok(()) if info.ChangeTime > 0 => (info.ChangeTime as i128 - 116_444_736_000_000_000) * 100,
        _ => 0,
    }
}

/// The files `path` is read from, each with its stamp ("-": not there), as text to compare. None: not to
/// be remembered (gone, on a share only Android reads, or changed just now).
fn parts(path: &str) -> Option<String> {
    if crate::vfs::is_remote(path) {
        return None;
    }
    let mut files = vec![PathBuf::from(path)];
    if is_cue(path) {
        for f in crate::cue::referenced_files(path) {
            let name = f.to_string_lossy();
            if crate::metabase::sidecar(&name) {
                files.push(crate::metabase::xml_path(&name));
            }
            files.push(f);
        }
    } else if is_disc(path) || crate::metabase::sidecar(path) {
        files.push(crate::metabase::xml_path(path));
    }
    if crate::bluray::is_folder_disc(path) {
        // The disc's playlists and streams, and its name.
        let bdmv = Path::new(path).parent()?;
        for dir in ["PLAYLIST", "CLIPINF", "STREAM", "META/DL"] {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(bdmv.join(dir)).into_iter().flatten().flatten().map(|e| e.path()).collect();
            inside.sort();
            files.extend(inside);
        }
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_nanos() as i128;
    let mut out = String::new();
    for (i, f) in files.iter().enumerate() {
        let at = match stamp(f) {
            Some((size, date, change)) => {
                let newest = date.max(change);
                // (A date in the future says nothing about when it was changed.)
                if newest <= now && now - newest < SETTLED.as_nanos() as i128 {
                    return None;
                }
                format!("{size} {date} {change}")
            }
            None if i == 0 => return None,
            None => "-".to_string(),
        };
        out.push_str(&format!("{}\t{at}\n", f.to_string_lossy()));
    }
    Some(out)
}

/// What else the answer depends on: for a disc, whether all versions were asked for and what ISO
/// Track Loading would pick.
fn mode(path: &str, asking: bool) -> String {
    if !is_disc(path) {
        return String::new();
    }
    let p = crate::isoformat::prefs();
    format!("{asking} {} {} {}\n{}\n\n{}", p.all, p.lossy, p.both, p.multi.join("\n"), p.stereo.join("\n"))
}

fn today() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| (d.as_secs() / 86400) as i64).unwrap_or(0)
}

impl Cache {
    pub fn open(file: &Path) -> Cache {
        let open = || -> rusqlite::Result<Connection> {
            let c = Connection::open(file)?;
            c.busy_timeout(Duration::from_secs(2))?;
            c.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
            let version: i64 = c.query_row("PRAGMA user_version", [], |r| r.get(0))?;
            if version != VERSION {
                c.execute_batch(&format!(
                    "DROP TABLE IF EXISTS files;
                     CREATE TABLE files(path TEXT NOT NULL, mode TEXT NOT NULL, cue INTEGER NOT NULL, parts TEXT NOT NULL,
                         data TEXT NOT NULL, used INTEGER NOT NULL, PRIMARY KEY(path, mode)) WITHOUT ROWID;
                     CREATE INDEX files_cue ON files(path) WHERE cue=1;
                     PRAGMA user_version={VERSION};"
                ))?;
            }
            c.execute("DELETE FROM files WHERE used < ?1", [today() - KEEP_DAYS])?;
            Ok(c)
        };
        let conn = open().or_else(|e| {
            use rusqlite::ErrorCode::{DatabaseCorrupt, NotADatabase};
            // Damaged: start again, as it only saves time.
            if matches!(e.sqlite_error_code(), Some(DatabaseCorrupt | NotADatabase)) {
                for end in ["", "-wal", "-shm"] {
                    let _ = std::fs::remove_file(format!("{}{end}", file.display()));
                }
                return open();
            }
            Err(e)
        });
        if let Err(e) = &conn {
            eprintln!("barfoo: files won't be remembered: {e}");
        }
        Cache { conn: Mutex::new(conn.ok()), pending: Mutex::default() }
    }

    fn probe(&self, path: &str, asking: bool, read: impl Fn(&str, bool) -> anyhow::Result<Read>) -> (anyhow::Result<Read>, bool) {
        let asking = asking && is_disc(path);
        // Looked at before the file is read: if it changes meanwhile, the entry doesn't fit it.
        let (mode, parts) = (mode(path, asking), parts(path));
        if let Some(parts) = &parts {
            if let Some((r, formats)) = self.get(path, &mode, parts) {
                if !formats.is_empty() {
                    crate::isoformat::note(&formats);
                }
                return (Ok(r), false);
            }
        }
        crate::isoformat::take_noted();
        let before = crate::errlog::reported_here();
        let r = read(path, asking);
        let formats = crate::isoformat::take_noted();
        if let (Some(parts), Ok(r)) = (parts, &r) {
            let clean = crate::errlog::reported_here() == before && !r.tracks.is_empty() && r.tracks.iter().all(|t| t.rate > 0);
            if clean {
                self.pending.lock().unwrap().push(Entry { path: path.into(), mode, parts, data: encode(r, &formats) });
            }
        }
        (r, true)
    }

    fn get(&self, path: &str, mode: &str, parts: &str) -> Option<(Read, Vec<Format>)> {
        let conn = self.conn.lock().unwrap();
        let c = conn.as_ref()?;
        let (was, data, used): (String, String, i64) = c
            .prepare_cached("SELECT parts, data, used FROM files WHERE path=?1 AND mode=?2")
            .ok()?
            .query_row(params![path, mode], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .ok()?;
        if was != parts {
            return None;
        }
        // Once a month is often enough to know that it is still used.
        if today() - used > 30 {
            let _ = c.execute("UPDATE files SET used=?3 WHERE path=?1 AND mode=?2", params![path, mode, today()]);
        }
        drop(conn);
        decode(&data)
    }

    pub fn flush(&self) {
        let list = std::mem::take(&mut *self.pending.lock().unwrap());
        if list.is_empty() {
            return;
        }
        let mut conn = self.conn.lock().unwrap();
        let Some(c) = conn.as_mut() else { return };
        let save = |c: &mut Connection| -> rusqlite::Result<()> {
            let tx = c.transaction()?;
            {
                let mut st = tx.prepare_cached("INSERT OR REPLACE INTO files(path, mode, cue, parts, data, used) VALUES(?1, ?2, ?3, ?4, ?5, ?6)")?;
                for e in &list {
                    st.execute(params![e.path, e.mode, is_cue(&e.path), e.parts, e.data, today()])?;
                }
            }
            tx.commit()
        };
        if let Err(e) = save(c) {
            eprintln!("barfoo: not remembered: {e}");
        }
    }

    pub fn forget(&self, path: &str) {
        self.pending.lock().unwrap().retain(|e| e.path != path && !(is_cue(&e.path) && e.parts.contains(path)));
        let conn = self.conn.lock().unwrap();
        let Some(c) = conn.as_ref() else { return };
        // Cue sheets show their audio file's details too.
        for sql in ["DELETE FROM files WHERE path=?1", "DELETE FROM files WHERE cue=1 AND instr(parts, ?1) > 0"] {
            if let Ok(mut st) = c.prepare_cached(sql) {
                let _ = st.execute([path]);
            }
        }
    }

    pub fn count(&self) -> usize {
        let conn = self.conn.lock().unwrap();
        conn.as_ref().and_then(|c| c.query_row("SELECT COUNT(DISTINCT path) FROM files", [], |r| r.get::<_, i64>(0)).ok()).unwrap_or(0) as usize
    }

    pub fn clear(&self) -> bool {
        self.pending.lock().unwrap().clear();
        let conn = self.conn.lock().unwrap();
        // The names go from the disk too, not only from the list.
        conn.as_ref().is_none_or(|c| c.execute_batch("DELETE FROM files; VACUUM; PRAGMA wal_checkpoint(TRUNCATE);").is_ok())
    }
}

/// Times keep every bit (JSON's decimals could be off in the last one).
fn encode(r: &Read, formats: &[Format]) -> String {
    let format = |f: &Format| json!([f.codec, f.bits, f.rate, f.main, f.lfe]);
    let tracks: Vec<Value> = r
        .tracks
        .iter()
        .map(|t| {
            json!([
                t.path, t.subtrack, t.title, t.artist, t.album, t.track_no, t.year, t.album_artist, t.disc, t.duration.to_bits(), t.codec,
                t.rate, t.bits, t.channels, t.start.to_bits(), t.end.to_bits(), t.genre, t.composer, t.comment, t.bitrate, t.size,
                t.track_gain, t.track_peak, t.album_gain, t.album_peak
            ])
        })
        .collect();
    let versions: Vec<Value> =
        r.versions.iter().map(|v| json!([v.first, v.count, v.seconds.to_bits(), format(&v.format), v.lang, v.programme, v.picked])).collect();
    json!([tracks, versions, formats.iter().map(format).collect::<Vec<_>>()]).to_string()
}

fn decode(data: &str) -> Option<(Read, Vec<Format>)> {
    fn text(v: &Value) -> Option<String> {
        v.as_str().map(str::to_string)
    }
    fn num<T: TryFrom<u64>>(v: &Value) -> Option<T> {
        T::try_from(v.as_u64()?).ok()
    }
    fn secs(v: &Value) -> Option<f64> {
        v.as_u64().map(f64::from_bits)
    }
    fn format(v: &Value) -> Option<Format> {
        Some(Format { codec: text(&v[0])?, bits: num(&v[1])?, rate: num(&v[2])?, main: num(&v[3])?, lfe: num(&v[4])? })
    }
    let v: Value = serde_json::from_str(data).ok()?;
    let track = |t: &Value| {
        Some(Track {
            id: 0,
            path: text(&t[0])?,
            subtrack: num(&t[1])?,
            title: text(&t[2])?,
            artist: text(&t[3])?,
            album: text(&t[4])?,
            track_no: text(&t[5])?,
            year: text(&t[6])?,
            album_artist: text(&t[7])?,
            disc: text(&t[8])?,
            duration: secs(&t[9])?,
            codec: text(&t[10])?,
            rate: num(&t[11])?,
            bits: num(&t[12])?,
            channels: num(&t[13])?,
            start: secs(&t[14])?,
            end: secs(&t[15])?,
            genre: text(&t[16])?,
            composer: text(&t[17])?,
            comment: text(&t[18])?,
            bitrate: num(&t[19])?,
            size: num(&t[20])?,
            track_gain: text(&t[21])?,
            track_peak: text(&t[22])?,
            album_gain: text(&t[23])?,
            album_peak: text(&t[24])?,
        })
    };
    let version = |v: &Value| {
        Some(Version {
            first: num(&v[0])?,
            count: num(&v[1])?,
            seconds: secs(&v[2])?,
            format: format(&v[3])?,
            lang: text(&v[4])?,
            programme: num(&v[5])?,
            picked: v[6].as_bool()?,
        })
    };
    let tracks = v[0].as_array()?.iter().map(track).collect::<Option<Vec<_>>>()?;
    let versions = v[1].as_array()?.iter().map(version).collect::<Option<Vec<_>>>()?;
    let formats = v[2].as_array()?.iter().map(format).collect::<Option<Vec<_>>>()?;
    Some((Read { tracks, versions }, formats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn old(p: &Path, secs_ago: u64) {
        let f = std::fs::File::options().write(true).open(p).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(secs_ago)).unwrap();
    }

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("barfoo-filecache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Longer than SETTLED: these files really are new, whatever date they are given.
    fn settle() {
        std::thread::sleep(SETTLED + Duration::from_millis(300));
    }

    fn sample(path: &str) -> Track {
        Track { path: path.into(), title: "Ünï \"q\"\n\t".into(), duration: 0.1 + 0.2, start: 1.0 / 3.0, end: f64::MAX, rate: 2_822_400, size: u64::MAX, bits: 24, channels: 6, subtrack: 10101, ..Default::default() }
    }

    #[test]
    fn everything_comes_back() {
        let v = Version { first: 101, count: 12, seconds: 2400.7, format: Format { codec: "MLP".into(), bits: 24, rate: 96000, main: 5, lfe: 1 }, lang: "eng".into(), programme: 2, picked: true };
        let r = Read { tracks: vec![sample("/a"), Track { rate: 1, ..Default::default() }], versions: vec![v.clone()] };
        let (back, formats) = decode(&encode(&r, std::slice::from_ref(&v.format))).unwrap();
        assert_eq!(format!("{:?}", back.tracks), format!("{:?}", r.tracks));
        assert_eq!((back.versions, formats), (vec![v.clone()], vec![v.format]));
        assert!(decode("[[[1]],[],[]]").is_none() && decode("").is_none());
    }

    #[test]
    fn read_again_only_when_changed() {
        let dir = folder("change");
        let (song, wav, xml) = (dir.join("a.flac"), dir.join("b.wav"), dir.join("barfoo.xml"));
        for f in [&song, &wav] {
            std::fs::write(f, b"12345678").unwrap();
        }
        let (song_p, wav_p) = (song.to_string_lossy().into_owned(), wav.to_string_lossy().into_owned());
        let reads = Cell::new(0);
        let read = |p: &str, _: bool| {
            reads.set(reads.get() + 1);
            Ok(Read { tracks: vec![sample(p)], versions: Vec::new() })
        };
        let c = Cache::open(&dir.join("cache.db"));
        let get = |c: &Cache, p: &str| {
            let r = c.probe(p, false, read);
            c.flush();
            r.1
        };
        // Just written: not remembered yet.
        assert!(get(&c, &song_p) && get(&c, &song_p));
        settle();
        assert!(get(&c, &song_p) && get(&c, &wav_p));
        let before = reads.get();
        assert!(!get(&c, &song_p) && !get(&c, &wav_p));
        // Another run of the program.
        let c = Cache::open(&dir.join("cache.db"));
        assert!(!get(&c, &song_p));
        assert_eq!((reads.get(), c.count()), (before, 2));
        // The same size and the same date as before, but written to.
        let date = std::fs::metadata(&song).unwrap().modified().unwrap();
        std::fs::write(&song, b"87654321").unwrap();
        std::fs::File::options().write(true).open(&song).unwrap().set_modified(date).unwrap();
        settle();
        assert!(get(&c, &song_p), "a change that kept the date");
        assert!(!get(&c, &song_p));
        // Tags beside a file that can't hold them.
        std::fs::write(&xml, b"<root/>").unwrap();
        settle();
        assert!(get(&c, &wav_p) && !get(&c, &wav_p) && !get(&c, &song_p));
        std::fs::remove_file(&xml).unwrap();
        assert!(get(&c, &wav_p));
        c.forget(&song_p);
        assert!(get(&c, &song_p) && !get(&c, &song_p));
        assert!(c.clear());
        assert_eq!(c.count(), 0);
        assert!(get(&c, &song_p));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failures_and_problems_are_not_remembered() {
        let dir = folder("fail");
        let f = dir.join("a.flac");
        std::fs::write(&f, b"x").unwrap();
        old(&f, 100);
        settle();
        let p = f.to_string_lossy().into_owned();
        let c = Cache::open(&dir.join("cache.db"));
        assert!(c.probe(&p, false, |_, _| anyhow::bail!("no")).0.is_err());
        let _ = c.probe(&p, false, |p, _| {
            crate::errlog::report("filecache test", "expected");
            Ok(Read { tracks: vec![sample(p)], versions: vec![] })
        });
        let _ = c.probe(&p, false, |p, _| Ok(Read { tracks: vec![Track { path: p.into(), ..Default::default() }], versions: vec![] }));
        c.flush();
        assert_eq!(c.count(), 0);
        // A damaged database is replaced.
        std::fs::write(dir.join("bad.db"), [b'z'; 5000]).unwrap();
        let c = Cache::open(&dir.join("bad.db"));
        let _ = c.probe(&p, false, |p, _| Ok(Read { tracks: vec![sample(p)], versions: vec![] }));
        c.flush();
        assert_eq!(c.count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cue_sheets_follow_their_audio() {
        let dir = folder("cue");
        let (cue, audio) = (dir.join("a.cue"), dir.join("a.flac"));
        std::fs::write(&audio, b"x").unwrap();
        std::fs::write(&cue, "FILE \"a.flac\" WAVE\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n").unwrap();
        settle();
        let p = cue.to_string_lossy().into_owned();
        let c = Cache::open(&dir.join("cache.db"));
        let get = || {
            let r = c.probe(&p, false, |p, _| Ok(Read { tracks: vec![sample(p)], versions: vec![] }));
            c.flush();
            r.1
        };
        assert!(get() && !get());
        c.forget(&audio.to_string_lossy());
        assert!(get() && !get());
        std::fs::write(&audio, b"yy").unwrap();
        settle();
        assert!(get() && !get());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
