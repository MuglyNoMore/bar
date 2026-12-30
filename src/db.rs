//! Playlists persisted in SQLite (WAL, one transaction per batch).
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::track::Track;
use anyhow::{Context, Result};
use rusqlite::{params, Connection};

const EMPTY_ON_CLOSE: &str = "ui.empty_on_close";
/// A track's columns but for its id and its place, in the order they are read and written.
const COLUMNS: &str = "path, title, artist, album, track_no, year, duration, codec, rate, bits, channels, subtrack, start_s, end_s, disc,
    album_artist, genre, composer, comment, bitrate, size, track_gain, track_peak, album_gain, album_peak";

/// "1" while a window is open.
const WINDOW_OPEN: &str = "ui.window_open";

/// The highest id of a track.
const LAST: &str = "SELECT ifnull(max(id), 0) FROM tracks";

pub struct Db {
    conn: Connection,
    /// The highest id of a playlist deleted since the start. SQLite would give it to the next one
    /// made, and tracks still being added to the old one would land there.
    deleted: std::cell::Cell<i64>,
    /// The highest id a track has had since the start, for the same reason: one that was deleted may still be playing, and what
    /// plays is known by its id.
    last: i64,
}

fn has_playlist(conn: &Connection, id: i64) -> rusqlite::Result<bool> {
    conn.prepare("SELECT 1 FROM playlists WHERE id=?1")?.exists([id])
}

impl Db {
    pub fn open() -> Result<Self> {
        Self::open_at(&crate::config::data_dir().join("barfoo.db"))
    }

    fn open_at(file: &std::path::Path) -> Result<Self> {
        let conn = Connection::open(file)?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             -- 32 MB at most: with the usual 2 a large playlist's rows and paths are read and written over and over.
             PRAGMA cache_size=-32768;
             CREATE TABLE IF NOT EXISTS playlists(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS tracks(
                 id INTEGER PRIMARY KEY,
                 playlist_id INTEGER NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
                 path TEXT NOT NULL, title TEXT, artist TEXT, album TEXT, track_no TEXT, year TEXT,
                 duration REAL, codec TEXT, rate INTEGER, bits INTEGER, channels INTEGER);
             CREATE INDEX IF NOT EXISTS tracks_playlist ON tracks(playlist_id, id);
             CREATE INDEX IF NOT EXISTS tracks_path ON tracks(path);
             CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS art(path TEXT PRIMARY KEY, mtime INTEGER NOT NULL, data BLOB NOT NULL);",
        )?;
        // Columns the CREATE above doesn't have: adding one fails harmlessly when it exists.
        for column in [
            "subtrack INTEGER NOT NULL DEFAULT 0",
            "start_s REAL NOT NULL DEFAULT 0",
            "end_s REAL NOT NULL DEFAULT 0",
            "disc TEXT NOT NULL DEFAULT ''",
            "album_artist TEXT NOT NULL DEFAULT ''",
            "genre TEXT NOT NULL DEFAULT ''",
            "composer TEXT NOT NULL DEFAULT ''",
            "comment TEXT NOT NULL DEFAULT ''",
            "bitrate INTEGER NOT NULL DEFAULT 0",
            "size INTEGER NOT NULL DEFAULT 0",
            "track_gain TEXT NOT NULL DEFAULT ''",
            "track_peak TEXT NOT NULL DEFAULT ''",
            "album_gain TEXT NOT NULL DEFAULT ''",
            "album_peak TEXT NOT NULL DEFAULT ''",
        ] {
            let _ = conn.execute(&format!("ALTER TABLE tracks ADD COLUMN {column}"), []);
        }
        let _ = conn.execute("ALTER TABLE playlists ADD COLUMN clear_on_close INTEGER NOT NULL DEFAULT 0", []);
        // Row order within a playlist (sorting); rows added later go after, by id.
        if conn.execute("ALTER TABLE tracks ADD COLUMN pos INTEGER", []).is_ok() {
            conn.execute("UPDATE tracks SET pos=id", [])?;
        }
        let last = conn.query_row(LAST, [], |r| r.get(0)).unwrap_or(0);
        Ok(Db { conn, deleted: Default::default(), last })
    }

    pub fn playlists(&self) -> Result<Vec<(i64, String)>> {
        let mut st = self.conn.prepare("SELECT id, name FROM playlists ORDER BY id")?;
        let rows = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn create_playlist(&self, name: &str) -> Result<i64> {
        let next = "INSERT INTO playlists(id, name) SELECT max(ifnull(max(id), 0), ?2) + 1, ?1 FROM playlists";
        self.conn.execute(next, params![name, self.deleted.get()])?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_playlist(&self, id: i64, name: &str) -> Result<()> {
        self.conn.execute("UPDATE playlists SET name=?2 WHERE id=?1", params![id, name])?;
        Ok(())
    }

    pub fn delete_playlist(&self, id: i64) -> Result<()> {
        self.conn.execute("DELETE FROM tracks WHERE playlist_id=?1", [id])?;
        self.conn.execute("DELETE FROM playlists WHERE id=?1", [id])?;
        self.deleted.set(self.deleted.get().max(id));
        Ok(())
    }

    pub fn tracks(&self, playlist: i64) -> Result<Vec<Track>> {
        let mut tracks = Vec::new();
        self.read_tracks(playlist, |t| {
            tracks.push(t);
            Ok(())
        })?;
        Ok(tracks)
    }

    /// Stream in saved order so the window can start filling before the last row is read.
    #[cfg(feature = "gui")]
    pub fn track_batches(&self, ids: &[i64], mut send: impl FnMut(i64, Vec<std::sync::Arc<Track>>) -> Result<()>) -> Result<()> {
        use std::sync::Arc;
        for &id in ids {
            let mut batch = Vec::new();
            self.read_tracks(id, |track| {
                batch.push(Arc::new(track));
                if batch.len() == 2048 {
                    send(id, std::mem::take(&mut batch))?;
                }
                Ok(())
            })?;
            if !batch.is_empty() {
                send(id, batch)?;
            }
        }
        Ok(())
    }

    fn read_tracks(&self, playlist: i64, mut visit: impl FnMut(Track) -> Result<()>) -> Result<()> {
        let mut st = self.conn.prepare(&format!("SELECT id, {COLUMNS} FROM tracks WHERE playlist_id=?1 ORDER BY pos, id"))?;
        // One text that isn't UTF-8 must not take the playlist with it.
        let text = |r: &rusqlite::Row, i: usize| -> rusqlite::Result<String> {
            Ok(match r.get_ref(i)? {
                rusqlite::types::ValueRef::Text(b) => crate::tags::latin_or_utf8(b),
                rusqlite::types::ValueRef::Null => String::new(),
                _ => r.get(i)?,
            })
        };
        let rows = st.query_map([playlist], |r| {
            Ok(Track {
                id: r.get(0)?,
                path: text(r, 1)?,
                title: text(r, 2)?,
                artist: text(r, 3)?,
                album: text(r, 4)?,
                track_no: text(r, 5)?,
                year: text(r, 6)?,
                duration: r.get(7)?,
                codec: text(r, 8)?,
                rate: r.get(9)?,
                bits: r.get(10)?,
                channels: r.get(11)?,
                subtrack: r.get(12)?,
                start: r.get(13)?,
                end: r.get(14)?,
                disc: text(r, 15)?,
                album_artist: text(r, 16)?,
                genre: text(r, 17)?,
                composer: text(r, 18)?,
                comment: text(r, 19)?,
                bitrate: r.get(20)?,
                size: r.get::<_, i64>(21)? as u64,
                track_gain: text(r, 22)?,
                track_peak: text(r, 23)?,
                album_gain: text(r, 24)?,
                album_peak: text(r, 25)?,
            })
        })?;
        for row in rows {
            visit(row?)?;
        }
        Ok(())
    }

    /// Append tracks, filling in their ids.
    pub fn add_tracks(&mut self, playlist: i64, tracks: &mut [Track]) -> Result<()> {
        // The right to write from the start: got only after the reading below, it would be refused at once if
        // another connection (`OrderSaver`) wrote in between, however long the time to wait.
        let tx = self.conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if !has_playlist(&tx, playlist)? {
            anyhow::bail!("the playlist is gone");
        }
        let mut last;
        {
            // Each is the track's place, too.
            last = tx.query_row(LAST, [], |r| r.get::<_, i64>(0))?.max(self.last);
            let mut st = tx.prepare(&format!(
                "INSERT INTO tracks(playlist_id, {COLUMNS}, id, pos)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?27)"
            ))?;
            for t in tracks.iter_mut() {
                last = last.checked_add(1).context("no ids left")?;
                st.execute(params![
                    playlist, t.path, t.title, t.artist, t.album, t.track_no, t.year, t.duration, t.codec, t.rate,
                    t.bits, t.channels, t.subtrack, t.start, t.end, t.disc, t.album_artist,
                    t.genre, t.composer, t.comment, t.bitrate, t.size as i64, t.track_gain, t.track_peak, t.album_gain, t.album_peak, last
                ])?;
                t.id = last;
            }
        }
        tx.commit()?;
        self.last = last;
        Ok(())
    }

    /// `add_tracks`, tried once more when it fails. What can't be added then is reported, unless its playlist is gone.
    pub fn add_or_report(&mut self, playlist: i64, tracks: &mut [Track]) -> bool {
        if self.add_tracks(playlist, tracks).is_ok() {
            return true;
        }
        if !has_playlist(&self.conn, playlist).unwrap_or(true) {
            return false;
        }
        let Err(e) = self.add_tracks(playlist, tracks) else { return true };
        if let (Some(first), more) = (tracks.first(), tracks.len().saturating_sub(1)) {
            let more = if more > 0 { format!(" (and {more} more after it)") } else { String::new() };
            crate::errlog::report(&first.path, &format!("not added to the playlist{more}: {e:#}"));
        }
        false
    }

    pub fn remove_tracks(&mut self, ids: &[i64]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare("DELETE FROM tracks WHERE id=?1")?;
            // In the order in which they lie in the file.
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            for id in ids {
                st.execute([id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn clear_playlist(&self, playlist: i64) -> Result<()> {
        self.conn.execute("DELETE FROM tracks WHERE playlist_id=?1", [playlist])?;
        Ok(())
    }

    /// A file moved: every playlist entry for it follows.
    pub fn move_path(&self, from: &str, to: &str) -> Result<()> {
        self.conn.execute("UPDATE tracks SET path=?2 WHERE path=?1", params![from, to])?;
        Ok(())
    }

    /// Files were read again: refresh the cached columns of their entries, in one transaction.
    pub fn update_meta_many(&mut self, tracks: &[Track]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare(
                "UPDATE tracks SET title=?2, artist=?3, album=?4, track_no=?5, year=?6, disc=?8, album_artist=?9,
                 genre=?10, composer=?11, comment=?12, track_gain=?13, track_peak=?14, album_gain=?15, album_peak=?16,
                 bitrate=?17, size=?18, duration=?19, codec=?20, rate=?21, bits=?22, channels=?23
                 WHERE path=?1 AND subtrack=?7",
            )?;
            for t in tracks {
                st.execute(params![t.path, t.title, t.artist, t.album, t.track_no, t.year, t.subtrack, t.disc, t.album_artist,
                    t.genre, t.composer, t.comment, t.track_gain, t.track_peak, t.album_gain, t.album_peak,
                    t.bitrate, t.size as i64, t.duration, t.codec, t.rate, t.bits, t.channels])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// The file that a playlist's entry plays.
    pub fn path_of(&self, id: i64) -> Option<String> {
        self.conn.query_row("SELECT path FROM tracks WHERE id=?1", [id], |r| r.get(0)).ok()
    }

    /// Remembered dialog choices.
    pub fn setting(&self, key: &str) -> Option<String> {
        self.conn.query_row("SELECT value FROM settings WHERE key=?1", [key], |r| r.get(0)).ok()
    }

    pub fn set_setting(&self, key: &str, value: &str) {
        let _ = self.conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES(?1, ?2)", params![key, value]);
    }

    /// Tidy up (when barfoo closes): drop cached pictures and picture choices of folders no
    /// playlist uses any more, let SQLite refresh its query statistics, fold the write-ahead
    /// log back in, and rewrite the file when over a fifth of it is free space. Returns what
    /// was done, for the log.
    pub fn housekeeping(&self) -> Result<String> {
        use std::collections::HashSet;
        use std::path::Path;
        let parent = |p: &str| Path::new(p).parent().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
        // The folders whose picture a playlist row shows (a Blu-ray folder's sits beside BDMV/).
        let mut dirs: HashSet<String> = HashSet::new();
        let mut st = self.conn.prepare("SELECT DISTINCT path FROM tracks")?;
        for path in st.query_map([], |r| r.get::<_, String>(0))?.flatten() {
            let dir = if crate::bluray::is_folder_disc(&path) {
                crate::bluray::root(&path)
            } else {
                parent(&path)
            };
            dirs.insert(dir);
        }
        let art: Vec<String> = self.conn.prepare("SELECT path FROM art")?.query_map([], |r| r.get(0))?.flatten().collect();
        let stale_art: Vec<&String> = art.iter().filter(|p| !dirs.contains(&parent(p))).collect();
        let picks: Vec<String> = self.conn.prepare("SELECT key FROM settings WHERE key LIKE 'art.%'")?.query_map([], |r| r.get(0))?.flatten().collect();
        let stale_picks: Vec<&String> = picks.iter().filter(|k| !dirs.contains(&k[4..])).collect();
        if !stale_art.is_empty() || !stale_picks.is_empty() {
            let tx = self.conn.unchecked_transaction()?;
            for p in &stale_art {
                tx.execute("DELETE FROM art WHERE path=?1", [p])?;
            }
            for k in &stale_picks {
                tx.execute("DELETE FROM settings WHERE key=?1", [k])?;
            }
            tx.commit()?;
        }
        let mut done = vec![format!("{} unused pictures and {} picture choices removed", stale_art.len(), stale_picks.len())];
        self.conn.execute_batch("PRAGMA optimize;")?;
        let pages: i64 = self.conn.query_row("PRAGMA page_count", [], |r| r.get(0))?;
        let free: i64 = self.conn.query_row("PRAGMA freelist_count", [], |r| r.get(0))?;
        if pages > 0 && free * 5 > pages {
            // Another connection busy reading (the picture loader) just means next time.
            match self.conn.execute_batch("VACUUM;") {
                Ok(()) => done.push(format!("rewritten, {} MB freed", free * 4096 / 1_048_576)),
                Err(e) => done.push(format!("rewrite skipped: {e}")),
            }
        }
        let _ = self.conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        Ok(done.join("; "))
    }

    /// A file was deleted: drop its entries from every playlist.
    pub fn delete_path(&self, path: &str) -> Result<()> {
        self.conn.execute("DELETE FROM tracks WHERE path=?1", [path])?;
        Ok(())
    }

    /// Are all playlists emptied when the window closes, ticked or not? Chosen in Settings; until then
    /// yes on Windows (unless there is a file named keep-playlist beside the program) and no elsewhere.
    pub fn empties_on_close(&self) -> bool {
        match self.setting(EMPTY_ON_CLOSE).as_deref() {
            Some(v) => v == "1",
            None => cfg!(windows) && !std::env::current_exe().is_ok_and(|p| p.with_file_name("keep-playlist").exists()),
        }
    }

    pub fn set_empties_on_close(&self, on: bool) {
        self.set_setting(EMPTY_ON_CLOSE, if on { "1" } else { "0" });
    }

    /// Is this playlist cleared when the window closes? Ticked in its tab's menu.
    pub fn clears_on_close(&self, playlist: i64) -> bool {
        self.conn.query_row("SELECT clear_on_close FROM playlists WHERE id=?1", [playlist], |r| r.get(0)).unwrap_or(false)
    }

    pub fn set_clears_on_close(&self, playlist: i64, on: bool) -> Result<()> {
        self.conn.execute("UPDATE playlists SET clear_on_close=?2 WHERE id=?1", params![playlist, on])?;
        Ok(())
    }

    /// Take every track out of the playlists that are cleared on close (all, if Settings says so), and forget how far down they were
    /// scrolled, and what was playing if it was in one: track ids are used again, so another track
    /// would answer to it.
    fn clear_ticked(&self) -> Result<()> {
        // Undone if it fails: left open, it would keep everything after it from being saved.
        let tx = self.conn.unchecked_transaction()?;
        let which = if self.empties_on_close() { "1" } else { "clear_on_close" };
        tx.execute_batch(&format!(
            "DELETE FROM tracks WHERE playlist_id IN (SELECT id FROM playlists WHERE {which});
             DELETE FROM settings WHERE key IN (SELECT 'ui.scroll.' || id FROM playlists WHERE {which})
                 OR (key='ui.resume' AND EXISTS (SELECT 1 FROM playlists WHERE {which} AND value LIKE id || ':%'));",
        ))?;
        tx.commit()?;
        let _ = self.conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()));
        Ok(())
    }

    /// The window opens. If the last one never got to close (a crash, the computer shutting down), the
    /// clearing it owes is done now.
    pub fn window_opens(&self) {
        if self.setting(WINDOW_OPEN).as_deref() == Some("1") {
            if let Err(e) = self.clear_ticked() {
                eprintln!("barfoo: the playlists weren't cleared: {e:#}");
            }
        }
        self.set_setting(WINDOW_OPEN, "1");
    }

    /// The window closes, after `housekeeping` (which keeps the pictures of what is in the playlists).
    pub fn window_closes(&self) {
        if let Err(e) = self.clear_ticked() {
            // Still marked as open: next time, then.
            eprintln!("barfoo: the playlists weren't cleared: {e:#}");
            return;
        }
        self.set_setting(WINDOW_OPEN, "0");
    }

    /// Save a playlist's row order (track ids, top to bottom).
    pub fn set_order(&mut self, ids: &[i64]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut st = tx.prepare("UPDATE tracks SET pos=?1 WHERE id=?2 AND pos IS NOT ?1")?;
            // In the order in which they lie in the file.
            let mut places: Vec<(i64, usize)> = ids.iter().copied().zip(0..).collect();
            places.sort_unstable();
            for (id, i) in places {
                st.execute(params![i as i64, id])?;
            }
        }
        tx.commit()?;
        Ok(())
    }
}

/// Saves playlists' row orders (`Db::set_order`) on a thread of its own, one after another, so sorting
/// a long playlist doesn't hold up the window.
pub struct OrderSaver {
    shared: std::sync::Arc<Shared>,
    thread: std::cell::RefCell<Option<std::thread::JoinHandle<()>>>,
}

#[derive(Default)]
struct Shared {
    /// Orders waiting, one per playlist (a newer one replaces it), and whether barfoo is closing.
    waiting: std::sync::Mutex<(Vec<(i64, Vec<i64>)>, bool)>,
    news: std::sync::Condvar,
}

impl OrderSaver {
    pub fn new() -> Self {
        Self::with(Db::open)
    }

    fn with(open: impl Fn() -> Result<Db> + Send + 'static) -> Self {
        let shared = std::sync::Arc::new(Shared::default());
        let s = shared.clone();
        let work = move || {
            let mut db: Option<Db> = None;
            loop {
                let (playlist, ids) = {
                    let mut w = s.waiting.lock().unwrap();
                    loop {
                        if !w.0.is_empty() {
                            break w.0.remove(0);
                        }
                        if w.1 {
                            return;
                        }
                        w = s.news.wait(w).unwrap();
                    }
                };
                let r = match &mut db {
                    Some(d) => d.set_order(&ids),
                    None => open().and_then(|d| db.insert(d).set_order(&ids)),
                };
                if let Err(e) = r {
                    eprintln!("barfoo: the order of playlist {playlist} wasn't saved: {e:#}");
                }
            }
        };
        let thread = std::thread::Builder::new().name("save order".into()).spawn(work).ok();
        OrderSaver { shared, thread: std::cell::RefCell::new(thread) }
    }

    pub fn save(&self, playlist: i64, ids: Vec<i64>) {
        let mut w = self.shared.waiting.lock().unwrap();
        w.0.retain(|(p, _)| *p != playlist);
        w.0.push((playlist, ids));
        self.shared.news.notify_one();
    }

    /// Wait until everything is saved (barfoo is closing).
    pub fn finish(&self) {
        self.shared.waiting.lock().unwrap().1 = true;
        self.shared.news.notify_one();
        if let Some(t) = self.thread.borrow_mut().take() {
            let _ = t.join();
        }
    }
}

/// What a row becomes once its file was read again. `batch` has, by path, what each file that could be opened holds now; a row whose file isn't
/// there stays as it is, to be read another time.
pub fn renewed(t: &Track, batch: &std::collections::HashMap<String, Vec<Track>>) -> Option<Track> {
    let found = batch.get(&t.path)?;
    // A bitrate of at least 1 marks a row as done, so that it isn't read again at every start.
    Some(match found.iter().find(|n| n.subtrack == t.subtrack) {
        Some(new) => Track {
            id: t.id,
            start: t.start,
            end: t.end,
            duration: if new.duration > 0.0 { new.duration } else { t.duration },
            bitrate: new.bitrate.max(1),
            path: t.path.clone(),
            ..new.clone()
        },
        // A cue sheet's track (its audio file read alone is one track): the file's details, its share of the size, and its own titles and times.
        None => match found.iter().find(|n| n.subtrack == 0) {
            Some(file) => Track {
                album_artist: if t.album_artist.is_empty() { file.album_artist.clone() } else { t.album_artist.clone() },
                genre: file.genre.clone(),
                composer: file.composer.clone(),
                comment: file.comment.clone(),
                album_gain: file.album_gain.clone(),
                album_peak: file.album_peak.clone(),
                codec: file.codec.clone(),
                rate: file.rate,
                bits: file.bits,
                channels: file.channels,
                bitrate: file.bitrate.max(1),
                size: if file.duration > 0.0 { (file.size as f64 * t.duration / file.duration) as u64 } else { 0 },
                ..t.clone()
            },
            // It holds nothing that can be played.
            None => Track { bitrate: t.bitrate.max(1), ..t.clone() },
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The place of a database, which is removed when this is dropped, with what SQLite puts beside it.
    struct Temp(std::path::PathBuf);

    impl Temp {
        fn new(name: &str) -> Self {
            let file = Temp(std::env::temp_dir().join(format!("barfoo-{name}-{}.db", std::process::id())));
            file.remove();
            file
        }

        fn remove(&self) {
            for end in ["", "-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{end}", self.0.display()));
            }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            self.remove();
        }
    }

    /// A file that was replaced by another one: its rows take over the new one's length and format. A text that isn't UTF-8 leaves the
    /// other rows readable.
    #[test]
    fn rows_follow_their_files() {
        let mut db = Db::open_at(std::path::Path::new(":memory:")).unwrap();
        let p = db.create_playlist("x").unwrap();
        let old = Track { path: "a.flac".into(), duration: 100.0, codec: "flac".into(), rate: 44_100, bits: 16, channels: 2, ..Default::default() };
        db.add_tracks(p, &mut [old.clone(), Track { path: "b.mp3".into(), ..old.clone() }]).unwrap();
        let new = Track { duration: 250.5, rate: 96_000, bits: 24, channels: 6, codec: "wavpack".into(), size: 1000, ..old.clone() };
        let batch = std::collections::HashMap::from([(new.path.clone(), vec![new.clone()]), ("empty.flac".to_string(), Vec::new())]);
        // A cue sheet's track of it keeps its times; one whose file was out of reach stays unread, one without music is done.
        let cue = Track { subtrack: 3, start: 50.0, end: 75.05, duration: 25.05, title: "Third".into(), id: 9, ..old.clone() };
        let cue = renewed(&cue, &batch).unwrap();
        assert_eq!((cue.id, cue.start, cue.end, cue.duration, cue.rate, cue.bits, cue.channels, cue.size), (9, 50.0, 75.05, 25.05, 96_000, 24, 6, 100));
        assert_eq!((cue.title.as_str(), cue.codec.as_str()), ("Third", "wavpack"));
        assert!(renewed(&Track { path: "away.flac".into(), ..old.clone() }, &batch).is_none());
        assert_eq!(renewed(&Track { path: "empty.flac".into(), ..old.clone() }, &batch).unwrap().bitrate, 1);
        let new = renewed(&old, &batch).unwrap();
        db.update_meta_many(std::slice::from_ref(&new)).unwrap();
        let details = |t: &Track| (t.duration, t.codec.clone(), t.rate, t.bits, t.channels);
        let rows = db.tracks(p).unwrap();
        assert_eq!(details(&rows[0]), details(&new));
        assert_eq!(rows[1].duration, 100.0);
        db.conn.execute("UPDATE tracks SET artist=CAST(x'636166e9' AS TEXT) WHERE path='b.mp3'", []).unwrap();
        let rows = db.tracks(p).unwrap();
        assert_eq!((rows.len(), rows[1].artist.as_str()), (2, "caf\u{e9}"));
        // The id of a row that was deleted isn't given to another, also when it was the highest.
        let was = rows[1].id;
        db.clear_playlist(p).unwrap();
        let mut next = [old.clone(), old.clone()];
        db.add_tracks(p, &mut next).unwrap();
        db.remove_tracks(&[next[1].id]).unwrap();
        db.add_tracks(p, &mut next[..1]).unwrap();
        assert_eq!(next.map(|t| t.id - was), [3, 2]);
        // Into a playlist that is gone nothing is added, and nothing is said.
        let before = crate::errlog::reported_here();
        assert!(!db.add_or_report(p + 7, &mut [Track::default()]));
        assert_eq!(crate::errlog::reported_here(), before);
        db.conn.execute_batch("DROP TABLE tracks").unwrap();
        assert!(!db.add_or_report(p, &mut [Track::default()]));
        assert_eq!(crate::errlog::reported_here(), before + 1);
    }

    #[test]
    fn ticked_playlists_are_cleared_when_the_window_closes() {
        let file = Temp::new("clear");
        let mut db = Db::open_at(&file.0).unwrap();
        let [kept, ticked] = ["x", "y"].map(|n| db.create_playlist(n).unwrap());
        assert!(!db.clears_on_close(kept) && !db.clears_on_close(ticked));
        assert_eq!(db.empties_on_close(), cfg!(windows));
        db.set_empties_on_close(false);
        db.set_clears_on_close(ticked, true).unwrap();
        // It is kept with the playlist.
        drop(db);
        db = Db::open_at(&file.0).unwrap();
        assert!(!db.clears_on_close(kept) && db.clears_on_close(ticked));

        let add = |db: &mut Db, p: i64| {
            db.add_tracks(p, &mut [Track { path: "a".into(), ..Default::default() }]).unwrap();
            db.set_setting(&format!("ui.scroll.{p}"), "90");
            db.set_setting("ui.resume", &format!("{p}:0:1:5.0:0"));
        };
        let left = |db: &Db| [kept, ticked].map(|p| (db.tracks(p).unwrap().len(), db.setting(&format!("ui.scroll.{p}")).is_some()));
        db.window_opens();
        add(&mut db, kept);
        add(&mut db, ticked);
        db.window_closes();
        assert_eq!((left(&db), db.playlists().unwrap().len()), ([(1, true), (0, false)], 2));
        assert_eq!(db.setting("ui.resume"), None);
        // What came in without a window (the daemon) stays when one opens.
        add(&mut db, ticked);
        add(&mut db, kept);
        db.window_opens();
        assert_eq!(left(&db), [(2, true), (1, true)]);
        // That window never closed. What was playing is in the playlist that stays.
        db.window_opens();
        assert_eq!((left(&db), db.setting("ui.resume").is_some()), ([(2, true), (0, false)], true));
        // The tick taken off again.
        db.set_clears_on_close(ticked, false).unwrap();
        add(&mut db, ticked);
        db.window_closes();
        assert_eq!((left(&db), db.setting("ui.resume").is_some()), ([(2, true), (1, true)], true));
        // All of them, with no tick at all.
        db.set_empties_on_close(true);
        db.window_closes();
        assert_eq!((left(&db), db.setting("ui.resume"), db.playlists().unwrap().len()), ([(0, false), (0, false)], None, 2));
    }

    /// Another program is writing just then: the clearing fails, and what comes after it is still saved.
    #[test]
    fn a_failed_clearing_leaves_nothing_open() {
        let file = Temp::new("clear-busy");
        let mut db = Db::open_at(&file.0).unwrap();
        let p = db.create_playlist("x").unwrap();
        db.set_clears_on_close(p, true).unwrap();
        db.conn.busy_timeout(std::time::Duration::from_millis(1)).unwrap();
        let other = Connection::open(&file.0).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert!(db.clear_ticked().is_err());
        assert!(db.conn.is_autocommit());
        other.execute_batch("COMMIT").unwrap();
        db.add_tracks(p, &mut [Track { path: "a".into(), ..Default::default() }]).unwrap();
        assert_eq!(db.tracks(p).unwrap().len(), 1);
    }

    /// Tracks added while another connection writes wait for it.
    #[test]
    fn adding_waits_for_another_writer() {
        let file = Temp::new("add-busy");
        let mut db = Db::open_at(&file.0).unwrap();
        let p = db.create_playlist("x").unwrap();
        let other = Db::open_at(&file.0).unwrap();
        other.conn.execute_batch("BEGIN IMMEDIATE; INSERT INTO settings(key, value) VALUES('k', '1');").unwrap();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            other.conn.execute_batch("COMMIT").unwrap();
        });
        let added = db.add_tracks(p, &mut [Track { path: "a".into(), ..Default::default() }]);
        writer.join().unwrap();
        added.unwrap();
        assert_eq!(db.tracks(p).unwrap().len(), 1);
    }

    #[cfg(feature = "gui")]
    #[test]
    fn startup_streams_in_tab_and_row_order_and_stops_on_close() {
        let mut db = Db::open_at(std::path::Path::new(":memory:")).unwrap();
        let [a, empty, b] = ["a", "empty", "b"].map(|name| db.create_playlist(name).unwrap());
        let mut tracks = vec![Track::default(); 5001];
        db.add_tracks(a, &mut tracks).unwrap();
        let ids: Vec<_> = tracks.iter().rev().map(|t| t.id).collect();
        db.set_order(&ids).unwrap();
        let mut first = [Track::default()];
        db.add_tracks(b, &mut first).unwrap();
        let mut received = Vec::new();
        db.track_batches(&[b, empty, a], |id, batch| {
            assert!(!batch.is_empty() && batch.len() <= 2048);
            received.extend(batch.iter().map(|t| (id, t.id)));
            Ok(())
        }).unwrap();
        assert_eq!(received[0], (b, first[0].id));
        assert!(received[1..].iter().copied().eq(ids.into_iter().map(|id| (a, id))));

        let mut calls = 0;
        let result = db.track_batches(&[a, b], |_, _| {
            calls += 1;
            anyhow::bail!("window closed")
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn orders_are_saved_behind() {
        let file = Temp::new("order");
        let mut db = Db::open_at(&file.0).unwrap();
        let p = db.create_playlist("x").unwrap();
        let q = db.create_playlist("y").unwrap();
        let mut a: Vec<Track> = (0..3000).map(|i| Track { path: i.to_string(), ..Default::default() }).collect();
        let mut b = a.clone();
        db.add_tracks(p, &mut a).unwrap();
        db.add_tracks(q, &mut b).unwrap();
        let f = file.0.clone();
        let saver = OrderSaver::with(move || Db::open_at(&f));
        let mut ids: Vec<i64> = a.iter().map(|t| t.id).collect();
        for turn in 0..7 {
            ids.rotate_left(turn * 100 + 1);
            saver.save(p, ids.clone());
            // The window goes on using the database meanwhile.
            db.set_setting("k", &turn.to_string());
        }
        let back: Vec<i64> = b.iter().rev().map(|t| t.id).collect();
        saver.save(q, back.clone());
        // Rows added after a sort go to the end.
        let mut late = vec![Track { path: "late".into(), ..Default::default() }];
        db.add_tracks(p, &mut late).unwrap();
        ids.push(late[0].id);
        saver.finish();
        let order = |p| db.tracks(p).unwrap().iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!((order(p), order(q)), (ids, back));
    }
}
