//! Blu-ray discs (ISO images, or a folder holding BDMV/), read with libbluray: which playlists
//! hold the music, their chapters (the songs) and audio streams. The sound is read from the clips'
//! own files (`stream`), of which libbluray only gives the decrypted bytes. It reads images through
//! barfoo (`image`), from shares too.
//!
//! A barfoo track is one chapter of one audio stream of one playlist; its subtrack number is
//! `playlist·4000 + stream·100 + chapter` (stream counted from 0 in the playlist's audio
//! list, chapter from 1).

mod clipinfo;
mod files;
mod image;
pub mod lpcm;
pub mod stream;
pub mod units;

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use stream::{Lead, Run, Stream, TICKS, UNIT};

#[repr(C)]
struct StreamInfo {
    coding_type: u8,
    format: u8,
    rate: u8,
    char_code: u8,
    lang: [u8; 4],
    pid: u16,
    aspect: u8,
    subpath_id: u8,
    dynamic_range_type: u8,
    color_space: u8,
    cr_flag: u8,
    hdr_plus_flag: u8,
}

#[repr(C)]
struct ClipInfo {
    pkt_count: u32,
    still_mode: u8,
    still_time: u16,
    video_stream_count: u8,
    audio_stream_count: u8,
    pg_stream_count: u8,
    ig_stream_count: u8,
    sec_audio_stream_count: u8,
    sec_video_stream_count: u8,
    dv_stream_count: u8,
    video_streams: *const StreamInfo,
    audio_streams: *const StreamInfo,
    pg_streams: *const StreamInfo,
    ig_streams: *const StreamInfo,
    sec_audio_streams: *const StreamInfo,
    sec_video_streams: *const StreamInfo,
    dv_streams: *const StreamInfo,
    start_time: u64,
    in_time: u64,
    out_time: u64,
    clip_id: [c_char; 6],
}

#[repr(C)]
struct ChapterInfo {
    idx: u32,
    start: u64,
    duration: u64,
    offset: u64,
    clip_ref: u32,
    chapter_name: *const c_char,
}

#[repr(C)]
struct TitleInfo {
    idx: u32,
    playlist: u32,
    duration: u64,
    clip_count: u32,
    angle_count: u8,
    chapter_count: u32,
    mark_count: u32,
    clips: *const ClipInfo,
    chapters: *const ChapterInfo,
    marks: *const c_void,
    mvc_base_view_r_flag: u8,
    sdr_conversion_notification_flag: u8,
}

#[repr(C)]
struct MetaDl {
    language_code: [c_char; 4],
    filename: *const c_char,
    di_name: *const c_char,
    di_alternative: *const c_char,
    di_num_sets: u8,
    di_set_number: u8,
    toc_count: u32,
    toc_entries: *const c_void,
    thumb_count: u8,
    thumbnails: *const c_void,
}

#[repr(C)]
struct DiscInfo {
    bluray_detected: u8,
    disc_name: *const c_char,
    udf_volume_id: *const c_char,
    disc_id: [u8; 20],
    no_menu_support: u8,
    first_play_supported: u8,
    top_menu_supported: u8,
    num_titles: u32,
    titles: *const c_void,
    first_play: *const c_void,
    top_menu: *const c_void,
    num_hdmv_titles: u32,
    num_bdj_titles: u32,
    num_unsupported_titles: u32,
    bdj_detected: u8,
    bdj_supported: u8,
    libjvm_detected: u8,
    bdj_handled: u8,
    bdj_org_id: [c_char; 9],
    bdj_disc_id: [c_char; 33],
    video_format: u8,
    frame_rate: u8,
    content_exist_3d: u8,
    initial_output_mode_preference: u8,
    provider_data: [u8; 32],
    aacs_detected: u8,
    libaacs_detected: u8,
    aacs_handled: u8,
    aacs_error_code: c_int,
    aacs_mkbv: c_int,
    bdplus_detected: u8,
    libbdplus_detected: u8,
    bdplus_handled: u8,
}

/// libbluray's open file (`struct bd_file_s` in filesystem.h).
#[repr(C)]
struct BdFile {
    internal: *mut c_void,
    close: unsafe extern "C" fn(*mut BdFile),
    seek: unsafe extern "C" fn(*mut BdFile, i64, i32) -> i64,
    tell: unsafe extern "C" fn(*mut BdFile) -> i64,
    eof: Option<unsafe extern "C" fn(*mut BdFile) -> c_int>,
    read: unsafe extern "C" fn(*mut BdFile, *mut u8, i64) -> i64,
    write: Option<unsafe extern "C" fn(*mut BdFile, *const u8, i64) -> i64>,
}

#[repr(C)]
struct Bluray {
    _private: [u8; 0],
}

#[link(name = "bluray")]
extern "C" {
    fn bd_open(device_path: *const c_char, keyfile_path: *const c_char) -> *mut Bluray;
    fn bd_close(bd: *mut Bluray);
    fn bd_get_version(major: *mut c_int, minor: *mut c_int, micro: *mut c_int);
    fn bd_get_titles(bd: *mut Bluray, flags: u8, min_title_length: u32) -> u32;
    fn bd_get_title_info(bd: *mut Bluray, title_idx: u32, angle: u32) -> *mut TitleInfo;
    fn bd_get_playlist_info(bd: *mut Bluray, playlist: u32, angle: u32) -> *mut TitleInfo;
    fn bd_free_title_info(info: *mut TitleInfo);
    fn bd_select_playlist(bd: *mut Bluray, playlist: u32) -> c_int;
    fn bd_get_disc_info(bd: *mut Bluray) -> *const DiscInfo;
    fn bd_get_meta(bd: *mut Bluray) -> *const MetaDl;
    fn bd_set_debug_mask(mask: u32);
    fn bd_open_file_dec(bd: *mut Bluray, path: *const c_char) -> *mut BdFile;
    fn bd_init() -> *mut Bluray;
    fn bd_open_files(
        bd: *mut Bluray,
        handle: *mut c_void,
        open_dir: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut files::BdDir,
        open_file: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut BdFile,
    ) -> c_int;
    fn bd_open_stream(bd: *mut Bluray, handle: *mut c_void, read_blocks: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int) -> c_int) -> c_int;
}

/// An image as libbluray's reader has it.
type Image = Mutex<image::Image<crate::vfs::File>>;

/// What libbluray reads a disc through.
enum Source {
    /// Itself, a folder.
    Folder,
    Image(Box<Image>),
    /// An image without UDF.
    Files(Box<files::Files>),
}

/// An open disc; closed when dropped. libbluray holds a pointer to what is in the second field, which
/// is dropped after the disc is closed.
struct Handle(*mut Bluray, Source);
unsafe impl Send for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { bd_close(self.0) }
    }
}

impl Handle {
    fn open(path: &str) -> Result<Self> {
        // Before the lock: a share that takes long to answer holds up nobody else.
        let folder = is_folder_disc(path) || !crate::vfs::is_remote(path) && crate::vfs::is_dir(path);
        let file = if folder { None } else { Some(crate::vfs::File::open(path)?) };
        // One at a time: as libbluray opens a disc it reads its names with libxml2 and then shuts that down, locks and
        // all (`xmlCleanupParser`), which ends the program when another thread is reading names just then. libudfread
        // sets up a lock at its first use, and another thread may take it before it is ready.
        static OPENING: Mutex<()> = Mutex::new(());
        let _alone = OPENING.lock().unwrap_or_else(|e| e.into_inner());
        // libbluray reports on stderr what it can't read (menus, missing timestamps); barfoo
        // doesn't need any of it.
        static QUIET: std::sync::Once = std::sync::Once::new();
        QUIET.call_once(|| unsafe { bd_set_debug_mask(0) });
        let (mut major, mut minor, mut micro) = (0, 0, 0);
        unsafe { bd_get_version(&mut major, &mut minor, &mut micro) };
        // Its structures were smaller before.
        if (major, minor) < (1, 5) {
            bail!("Blu-rays need libbluray 1.5 or later, this is {major}.{minor}.{micro}");
        }
        let Some(file) = file else {
            if crate::vfs::is_remote(path) {
                bail!("{path}: Blu-ray folders on a share can't be read yet (ISO images can)");
            }
            let root = CString::new(root(path))?;
            let bd = unsafe { bd_open(root.as_ptr(), std::ptr::null()) };
            if bd.is_null() {
                bail!("{path} is not a Blu-ray disc");
            }
            return Ok(Handle(bd, Source::Folder));
        };
        let image: Box<Image> = Box::new(Mutex::new(image::Image::new(file)));
        // The handle owns both, and closes the disc before the file goes.
        let handle = Handle(Self::begin()?, Source::Image(image));
        let Source::Image(image) = &handle.1 else { unreachable!() };
        if unsafe { bd_open_stream(handle.0, &**image as *const Image as *mut c_void, image::read_blocks) } != 0 {
            return Ok(handle);
        }
        let Some(files) = files::Files::open(path) else { bail!("{path} is not a Blu-ray disc") };
        let handle = Handle(Self::begin()?, Source::Files(Box::new(files)));
        let Source::Files(files) = &handle.1 else { unreachable!() };
        if unsafe { bd_open_files(handle.0, &**files as *const files::Files as *mut c_void, files::open_dir, files::open_file) } == 0 {
            bail!("{path} is not a Blu-ray disc");
        }
        Ok(handle)
    }

    fn begin() -> Result<*mut Bluray> {
        let bd = unsafe { bd_init() };
        if bd.is_null() {
            bail!("out of memory");
        }
        Ok(bd)
    }

    /// Is the disc encrypted, and does libbluray decrypt it?
    fn decrypts(&self) -> bool {
        unsafe { bd_get_disc_info(self.0).as_ref() }.is_some_and(|i| i.aacs_handled != 0 || i.bdplus_handled != 0)
    }

    fn title(&self, info: *mut TitleInfo) -> Option<Title> {
        if info.is_null() {
            return None;
        }
        let t = unsafe { &*info };
        let secs = |ticks: u64| ticks as f64 / 90000.0;
        let streams = |c: &ClipInfo| -> Vec<Audio> {
            (0..c.audio_stream_count as usize)
                .map(|i| unsafe { &*c.audio_streams.add(i) })
                .map(|s| Audio {
                    pid: s.pid,
                    coding: s.coding_type,
                    format: s.format,
                    rate: s.rate,
                    lang: String::from_utf8_lossy(&s.lang).trim_end_matches('\0').to_string(),
                })
                .collect()
        };
        let clips: Vec<Clip> = (0..t.clip_count as usize)
            .map(|i| unsafe { &*t.clips.add(i) })
            .map(|c| Clip {
                start: secs(c.start_time),
                in_time: secs(c.in_time),
                id: unsafe { CStr::from_ptr(c.clip_id.as_ptr()) }.to_string_lossy().chars().take(5).collect(),
                audio: streams(c),
            })
            .collect();
        let chapters = (0..t.chapter_count as usize)
            .map(|i| unsafe { &*t.chapters.add(i) })
            .map(|c| (secs(c.start), secs(c.duration)))
            .collect();
        let title = Title::new(t.playlist, secs(t.duration), clips, chapters);
        unsafe { bd_free_title_info(info) };
        Some(title)
    }

    fn name(&self) -> String {
        let meta = unsafe { bd_get_meta(self.0) };
        if meta.is_null() {
            return String::new();
        }
        let p = unsafe { (*meta).di_name };
        if p.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().trim().to_string()
    }

    /// A (small) file of the disc. Read into barfoo's own memory: `bd_read_file` hands over
    /// memory to be released with the C library's `free`, which on Windows ends the program
    /// at once when barfoo and libbluray's DLL use different C libraries.
    fn read_file(&self, name: &str) -> Option<Vec<u8>> {
        let name = CString::new(name).ok()?;
        let f = unsafe { bd_open_file_dec(self.0, name.as_ptr()) };
        if f.is_null() {
            return None;
        }
        let mut out = Vec::new();
        let mut buf = [0u8; 16384];
        let ok = loop {
            match unsafe { ((*f).read)(f, buf.as_mut_ptr(), buf.len() as i64) } {
                0 => break true,
                n if n < 0 => break false,
                n => out.extend_from_slice(&buf[..(n as usize).min(buf.len())]),
            }
        };
        unsafe { ((*f).close)(f) };
        (ok && !out.is_empty()).then_some(out)
    }
}

#[derive(Clone, Debug)]
pub struct Clip {
    /// Where the clip starts on the playlist's timeline, and the timestamp it starts at.
    pub start: f64,
    pub in_time: f64,
    pub id: String,
    /// The streams it has, which may be others than those of the clip before.
    pub audio: Vec<Audio>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub pid: u16,
    /// libbluray's coding type (`units`), and its codes for the layout and the rate.
    pub coding: u8,
    pub format: u8,
    pub rate: u8,
    pub lang: String,
}

impl Audio {
    pub fn lossless(&self) -> bool {
        matches!(self.coding, units::PCM | units::TRUEHD | units::DTS_MA)
    }
}

#[derive(Clone, Debug)]
pub struct Title {
    pub playlist: u32,
    pub duration: f64,
    pub clips: Vec<Clip>,
    /// (start on the playlist's timeline, length), seconds.
    pub chapters: Vec<(f64, f64)>,
    /// The streams that are listed: those of the first clip that has any.
    pub audio: Vec<Audio>,
    /// It is listed for parts of clips that longer playlists leave out. A disc's identity doesn't count it.
    pub parts: bool,
}

impl Title {
    /// Its sound is that of the first clip that has any: the very first may be a picture without.
    fn new(playlist: u32, duration: f64, clips: Vec<Clip>, chapters: Vec<(f64, f64)>) -> Self {
        let audio = clips.iter().map(|c| &c.audio).find(|a| !a.is_empty()).cloned().unwrap_or_default();
        Title { playlist, duration, clips, chapters, audio, parts: false }
    }

    /// The clip that is played at `secs`.
    pub fn clip_at(&self, secs: f64) -> usize {
        self.clips.iter().rposition(|c| c.start <= secs + TICKS).unwrap_or(0)
    }

    /// Where a clip ends on the timeline.
    pub fn end_of(&self, clip: usize) -> f64 {
        self.clips.get(clip + 1).map_or(self.duration, |c| c.start)
    }

    /// The parts of clips it plays, in seconds by their own clocks.
    fn plays(&self) -> impl Iterator<Item = (&str, f64, f64)> {
        self.clips.iter().enumerate().map(|(i, c)| (c.id.as_str(), c.in_time, c.in_time + self.end_of(i) - c.start))
    }

    /// Do two clips have the same clock? Then one may have been cut from the other, and nothing be missing between them.
    pub fn same_times(&self, a: usize, b: usize) -> bool {
        let ahead = |c: usize| self.clips.get(c).map(|c| c.in_time - c.start);
        ahead(a).zip(ahead(b)).is_some_and(|(a, b)| (a - b).abs() <= TICKS)
    }

    /// Which of a clip's streams the listed stream `si` is there. Clips made by themselves may number theirs in another way, or
    /// have the sound in another coding. None if a clip has no sound.
    pub fn stream_in(&self, clip: usize, si: usize) -> Option<&Audio> {
        let (want, has) = (self.audio.get(si)?, &self.clips.get(clip)?.audio);
        let at = |i: &usize| i.abs_diff(si);
        let like = |f: &dyn Fn(&Audio) -> bool| (0..has.len()).filter(|i| f(&has[*i])).min_by_key(at);
        let same = |a: &Audio| (a.coding, a.format, a.rate) == (want.coding, want.format, want.rate);
        let found = like(&|a| a.pid == want.pid && same(a))
            .or_else(|| like(&same))
            .or_else(|| like(&|a| a.pid == want.pid && a.coding == want.coding))
            .or_else(|| like(&|a| a.pid == want.pid))
            .or_else(|| (si < has.len()).then_some(si))
            .or_else(|| like(&|a| a.coding == want.coding))
            .unwrap_or(0);
        has.get(found)
    }

    /// Its songs, as `dvd::songs` makes them of the chapters.
    pub fn songs(&self) -> Vec<(f64, f64)> {
        crate::dvd::songs(&self.chapters, self.duration)
    }
}

pub struct Disc {
    pub name: String,
    /// The playlists worth listing, longest first.
    pub titles: Vec<Title>,
}

/// Where libbluray opens the disc: the ISO itself, or the folder holding BDMV/.
pub fn root(path: &str) -> String {
    if is_folder_disc(path) {
        Path::new(path).parent().and_then(Path::parent).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
    } else {
        path.to_string()
    }
}

/// A Blu-ray folder is added by its BDMV/index.bdmv.
pub fn is_folder_disc(path: &str) -> bool {
    let p = Path::new(path);
    p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("index.bdmv"))
        && p.parent().and_then(Path::file_name).is_some_and(|n| n.eq_ignore_ascii_case("BDMV"))
}

static KNOWN: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);

/// Is this ISO (or BDMV folder) a Blu-ray disc? Remembered per path.
pub fn is_bluray(path: &str) -> bool {
    if is_folder_disc(path) {
        return true;
    }
    if !path.to_lowercase().ends_with(".iso") {
        return false;
    }
    if let Some(&known) = KNOWN.lock().unwrap().get_or_insert_with(HashMap::new).get(path) {
        return known;
    }
    let yes = Lease::take(path).is_ok();
    // An image that can't be reached now (its share isn't mounted, say) may be one after all.
    if !yes && crate::vfs::File::open(path).is_err() {
        return false;
    }
    KNOWN.lock().unwrap().get_or_insert_with(HashMap::new).insert(path.to_string(), yes);
    yes
}

/// Playlists shorter than this are menus, loops and trailers.
const MIN_TITLE_SECS: u32 = 60;

pub fn open_disc(path: &str) -> Result<Disc> {
    let mut lease = Lease::take(path)?;
    let bd = lease.handle();
    // Every playlist: libbluray's own filter drops a copy of a playlist that has the chapter
    // marks (music discs often mark songs only in a second playlist of the same clip).
    let n = unsafe { bd_get_titles(bd.0, 0, MIN_TITLE_SECS) };
    let mut all: Vec<Title> = (0..n).filter_map(|i| bd.title(unsafe { bd_get_title_info(bd.0, i, 0) })).collect();
    // No audio, or a clip played over and over (a menu's background loop): not music.
    all.retain(|t| {
        let mut ids: Vec<&str> = t.clips.iter().map(|c| c.id.as_str()).collect();
        ids.sort();
        ids.dedup();
        !t.audio.is_empty() && ids.len() == t.clips.len()
    });
    // Longest first; of playlists as long, the one with the most chapters.
    all.sort_by(|a, b| {
        (b.duration.round() as u64)
            .cmp(&(a.duration.round() as u64))
            .then(b.chapters.len().cmp(&a.chapters.len()))
            .then(a.playlist.cmp(&b.playlist))
    });
    let name = bd.name();
    lease.bad = n == 0;
    Ok(Disc { name, titles: worth_listing(all) })
}

/// Of playlists in their order the first, then any other that plays clips not already covered (a second album, a bonus concert)
/// or other parts of them (a clip that holds several); a song-by-song playlist of the same clips adds nothing.
fn worth_listing(all: Vec<Title>) -> Vec<Title> {
    let mut seen: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
    let mut titles = Vec::new();
    for mut t in all {
        let parts = t.plays().all(|p| seen.contains_key(p.0));
        t.parts = parts;
        if t.parts && t.plays().map(|(id, from, to)| uncovered(&seen[id], from, to)).sum::<f64>() < f64::from(MIN_TITLE_SECS) {
            continue;
        }
        for (id, from, to) in t.plays() {
            let parts = seen.entry(id.to_string()).or_default();
            parts.push((from, to));
            parts.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        titles.push(t);
    }
    titles
}

/// How much from one time to another isn't in `parts`, which are in order.
fn uncovered(parts: &[(f64, f64)], mut from: f64, to: f64) -> f64 {
    let mut out = 0.0;
    for &(a, b) in parts {
        out += (a.min(to) - from).max(0.0);
        from = from.max(b);
    }
    out + (to - from).max(0.0)
}

/// Why an encrypted disc can't be played. libbluray uses libaacs by itself when it is
/// installed (barfoo doesn't come with it) and says how that went.
pub fn encryption(path: &str) -> String {
    let info = Lease::take(path).ok().and_then(|bd| unsafe { bd_get_disc_info(bd.handle().0).as_ref() }.map(|i| {
        let aacs = (i.libaacs_detected != 0, i.aacs_handled != 0, i.aacs_error_code);
        (aacs, i.bdplus_detected != 0 && i.bdplus_handled == 0)
    }));
    let why = match info {
        Some((aacs, bdplus)) => encryption_reason(aacs, bdplus),
        None => "it couldn't be decrypted",
    };
    format!("the disc is encrypted (AACS copy protection): {why}")
}

/// `aacs`: whether libaacs was found, whether it opened the disc, and its error code
/// (BD_AACS_* in bluray.h). `bdplus`: the disc has BD+ protection that nothing handles.
fn encryption_reason((found, handled, code): (bool, bool, c_int), bdplus: bool) -> &'static str {
    match code {
        _ if !found => "reading it needs libaacs, which isn't installed",
        _ if handled && bdplus => "it also has BD+ protection, which needs libbdplus",
        _ if handled => "libaacs opened it, but its music still couldn't be read",
        -1 => "libaacs found its key files missing or damaged",
        -2 => "libaacs is installed but has no key file (KEYDB.cfg)",
        -3 => "libaacs is installed but has no key for this disc",
        -4 | -5 => "libaacs is installed but has no valid certificate",
        -6 => "libaacs couldn't get what it needs from the disc drive",
        _ => "libaacs is installed but couldn't decrypt it",
    }
}

/// Files from the disc (relative to its root, e.g. "BDMV/PLAYLIST/00000.mpls").
pub fn read_files(path: &str, names: &[String]) -> Result<Vec<Vec<u8>>> {
    let bd = Lease::take(path)?;
    names.iter().map(|n| bd.handle().read_file(n).ok_or_else(|| anyhow!("{n} missing on {path}"))).collect()
}

pub fn subtrack(playlist: u32, stream: usize, chapter: usize) -> u32 {
    playlist * 4000 + stream as u32 * 100 + chapter as u32
}

/// (playlist, stream, chapter) of a subtrack.
pub fn locate(subtrack: u32) -> (u32, usize, usize) {
    (subtrack / 4000, (subtrack % 4000 / 100) as usize, (subtrack % 100) as usize)
}

/// Which disc it is: its path, size and time.
type Key = (String, Option<(u64, Option<std::time::SystemTime>)>);

/// Discs that nobody reads now. Opening one takes up to two seconds on a share, and the next song is on the same one.
struct Idle {
    discs: Vec<(Key, Instant, Handle)>,
    /// `close_idle` runs.
    watched: bool,
}
static IDLE: Mutex<Idle> = Mutex::new(Idle { discs: Vec::new(), watched: false });
/// How long they stay open, and how many.
const STAYS: Duration = Duration::from_secs(20);
const IDLERS: usize = 4;

/// An open disc, for one reader at a time.
struct Lease {
    key: Key,
    handle: Option<Handle>,
    /// Something couldn't be read: the share may be gone, and the image is to be opened again.
    bad: bool,
}

impl Lease {
    fn take(path: &str) -> Result<Self> {
        let key = (path.to_string(), crate::vfs::stamp(path));
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let found = idle.discs.iter().rposition(|i| i.0 == key).map(|i| idle.discs.remove(i).2);
        drop(idle);
        let handle = match found {
            Some(h) => h,
            None => Handle::open(path)?,
        };
        Ok(Lease { key, handle: Some(handle), bad: false })
    }

    fn handle(&self) -> &Handle {
        self.handle.as_ref().expect("there until it is dropped")
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take().filter(|_| !self.bad) else { return };
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle.discs.push((self.key.clone(), Instant::now(), handle));
        let old = (idle.discs.len() > IDLERS).then(|| idle.discs.remove(0));
        if !idle.watched {
            // Without a thread they stay until another comes.
            idle.watched = std::thread::Builder::new().name("discs".into()).spawn(close_idle).is_ok();
        }
        drop(idle);
        drop(old);
    }
}

/// Closes discs that weren't asked for again, until none is left.
fn close_idle() {
    loop {
        std::thread::sleep(STAYS / 4);
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let (stay, go) = std::mem::take(&mut idle.discs).into_iter().partition(|i| i.1.elapsed() < STAYS);
        idle.discs = stay;
        let done = idle.discs.is_empty();
        idle.watched = !done;
        drop(idle);
        drop::<Vec<_>>(go);
        if done {
            return;
        }
    }
}

/// A disc whose clips are read.
struct Reading {
    disc: Lease,
    /// libbluray decrypts it, 32 packets at a time.
    units: bool,
}
/// Files are opened one after the other.
struct Shared(Mutex<Reading>);

struct ClipFile {
    file: *mut BdFile,
    size: u64,
    units: bool,
    /// Closed after the file.
    disc: Arc<Shared>,
}
// SAFETY: a file has one owner, and an image that several read from has a lock.
unsafe impl Send for ClipFile {}

impl Drop for ClipFile {
    fn drop(&mut self) {
        unsafe { ((*self.file).close)(self.file) }
    }
}

impl stream::ClipFile for ClipFile {
    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, at: u64, to: &mut [u8]) -> usize {
        let f = self.file;
        if unsafe { ((*f).tell)(f) } != at as i64 && unsafe { ((*f).seek)(f, at as i64, libc::SEEK_SET) } < 0 {
            return 0;
        }
        let (mut got, most) = (0, if self.units { UNIT } else { to.len() });
        while got < to.len() {
            let part = &mut to[got..];
            let n = unsafe { ((*f).read)(f, part.as_mut_ptr(), part.len().min(most) as i64) };
            if n <= 0 {
                break;
            }
            got += n as usize;
        }
        if got < to.len() && at + (got as u64) < self.size {
            if let Ok(mut reading) = self.disc.0.lock() {
                reading.disc.bad = true;
            }
        }
        got.min(to.len())
    }
}

/// What the clips of a disc are read from.
struct Clips(Arc<Shared>);

impl stream::Clips for Clips {
    fn file(&self, id: &str) -> Option<Box<dyn stream::ClipFile>> {
        // libbluray only knows it as one to decrypt with its own separators.
        let sep = std::path::MAIN_SEPARATOR;
        let name = CString::new(format!("BDMV{sep}STREAM{sep}{id}.m2ts")).ok()?;
        let reading = self.0 .0.lock().ok()?;
        let file = unsafe { bd_open_file_dec(reading.disc.handle().0, name.as_ptr()) };
        if file.is_null() {
            return None;
        }
        let mut f = ClipFile { file, size: 0, units: reading.units, disc: self.0.clone() };
        f.size = unsafe { ((*file).seek)(file, 0, libc::SEEK_END).max(((*file).tell)(file)) }.max(0) as u64;
        Some(Box::new(f))
    }

    fn info(&self, id: &str) -> Option<Vec<u8>> {
        let reading = self.0 .0.lock().ok()?;
        // Or its copy.
        let mut read = ["BDMV", "BDMV/BACKUP"].into_iter().filter_map(|at| reading.disc.handle().read_file(&format!("{at}/CLIPINF/{id}.clpi")));
        read.find(|d| d.starts_with(b"HDMV"))
    }
}

/// One audio stream of a playlist. `lead`: how much earlier than what is wanted it begins.
pub fn open_stream(path: &str, playlist: u32, si: usize, lead: Lead) -> Result<Run> {
    let mut disc = Lease::take(path)?;
    let bd = disc.handle();
    let Some(title) = bd.title(unsafe { bd_get_playlist_info(bd.0, playlist, 0) }) else {
        disc.bad = true;
        bail!("playlist {playlist:05} missing");
    };
    if title.audio.get(si).is_none() {
        bail!("audio stream {si} missing");
    }
    let units = bd.decrypts();
    if units && unsafe { bd_select_playlist(bd.0, playlist) } == 0 {
        bail!("playlist {playlist:05} can't be selected");
    }
    let clips = Clips(Arc::new(Shared(Mutex::new(Reading { disc, units }))));
    Ok(Run::new(Stream::new(Arc::new(clips), Arc::new(title), si, lead)))
}

#[cfg(test)]
mod opening;

#[cfg(test)]
mod tests {
    use super::*;

    /// A clip with streams (PID, coding, layout, rate).
    fn clip(start: f64, in_time: f64, audio: &[(u16, u8, u8, u8)]) -> Clip {
        let audio = audio.iter().map(|a| Audio { pid: a.0, coding: a.1, format: a.2, rate: a.3, lang: String::new() }).collect();
        Clip { start, in_time, id: String::new(), audio }
    }

    fn title(clips: Vec<Clip>, duration: f64) -> Title {
        Title::new(0, duration, clips, vec![])
    }

    /// What a playlist adds to those before it: another clip, or another part of one.
    #[test]
    fn playlists_that_add_something() {
        let made = |playlist, parts: &[(&str, f64, f64)]| {
            let (mut start, mut clips) = (0.0, Vec::new());
            for (id, from, to) in parts {
                clips.push(Clip { id: id.to_string(), ..clip(start, *from, &[]) });
                start += to - from;
            }
            Title { playlist, ..title(clips, start) }
        };
        let all = vec![
            made(1, &[("a", 600.0, 2400.0), ("b", 0.0, 100.0)]),
            // Its second half, a song of the first, one that is there but for 50 s, and the rest of it.
            made(2, &[("a", 2400.0, 4000.0)]),
            made(3, &[("a", 700.0, 900.0)]),
            made(4, &[("a", 3900.0, 4050.0)]),
            made(5, &[("a", 500.0, 640.0), ("a", 3990.0, 4200.0)]),
            // A clip that nothing else has, though it is short.
            made(6, &[("a", 600.0, 700.0), ("c", 0.0, 1.0)]),
        ];
        assert_eq!(worth_listing(all).iter().map(|t| (t.playlist, t.parts)).collect::<Vec<_>>(), [(1, false), (2, true), (5, true), (6, false)]);
        let parts = [(10.0, 20.0), (15.0, 18.0), (30.0, 40.0)];
        for (from, to, left) in [(0.0, 50.0, 30.0), (12.0, 17.0, 0.0), (19.0, 31.0, 10.0), (0.0, 5.0, 5.0), (45.0, 50.0, 5.0), (35.0, 45.0, 5.0)] {
            assert_eq!(uncovered(&parts, from, to), left, "{from} {to}");
        }
    }

    #[test]
    fn clips_with_one_clock() {
        // The third goes on where the second ends, the others begin anew.
        let t = title(vec![clip(0.0, 600.0, &[]), clip(100.0, 600.0, &[]), clip(150.0, 650.0, &[]), clip(300.0, 600.0, &[])], 400.0);
        assert_eq!([(0, 1), (1, 2), (2, 3), (0, 3)].map(|(a, b)| t.same_times(a, b)), [false, true, false, false]);
        for (secs, clip) in [(0.0, 0), (99.9, 0), (99.99999, 1), (100.0, 1), (299.0, 2), (300.0, 3), (900.0, 3)] {
            assert_eq!(t.clip_at(secs), clip, "{secs}");
        }
        assert_eq!([0, 1, 2, 3].map(|c| t.end_of(c)), [100.0, 150.0, 300.0, 400.0]);
    }

    /// Each clip has streams of its own: by PID alone some songs would be silent or in another version.
    #[test]
    fn a_clips_own_streams() {
        let pids = |t: &Title, clip: usize| -> Vec<Option<(u16, u8)>> { (0..t.audio.len()).map(|si| t.stream_in(clip, si).map(|a| (a.pid, a.coding))).collect() };
        // The second clip has only what is the second stream in the first.
        let t = title(vec![clip(0.0, 600.0, &[(0x1100, 0x86, 6, 4), (0x1101, 0x80, 3, 4)]), clip(9.0, 600.0, &[(0x1100, 0x80, 3, 4)])], 18.0);
        assert_eq!(pids(&t, 1), [Some((0x1100, 0x80)), Some((0x1100, 0x80))]);
        // The same PID with stereo PCM instead of TrueHD.
        let t = title(vec![
            clip(0.0, 600.0, &[(0x1100, 0x83, 6, 4), (0x1101, 0x86, 6, 4), (0x1102, 0x80, 3, 4)]),
            clip(9.0, 600.0, &[(0x1100, 0x80, 3, 1)]),
        ], 18.0);
        assert_eq!(pids(&t, 0), [Some((0x1100, 0x83)), Some((0x1101, 0x86)), Some((0x1102, 0x80))]);
        assert_eq!(pids(&t, 1), [Some((0x1100, 0x80)); 3]);
        // In another order: what it is counts before its number.
        let t = title(vec![
            clip(0.0, 600.0, &[(0x1100, 0x83, 12, 4), (0x1101, 0x80, 3, 4), (0x1102, 0x81, 6, 1)]),
            clip(9.0, 600.0, &[(0x1100, 0x80, 3, 4), (0x1101, 0x81, 6, 1), (0x1102, 0x83, 12, 4)]),
        ], 18.0);
        assert_eq!(pids(&t, 1), [Some((0x1102, 0x83)), Some((0x1100, 0x80)), Some((0x1101, 0x81))]);
        // The same stream in another layout is still that one. A picture before the music, and a clip without sound, list nothing.
        let t = title(vec![clip(0.0, 600.0, &[]), clip(9.0, 600.0, &[(0x1100, 0x86, 6, 4), (0x1101, 0x86, 3, 4)]), clip(18.0, 600.0, &[(0x1100, 0x86, 3, 1), (0x1101, 0x86, 3, 1)])], 27.0);
        assert_eq!((pids(&t, 0), pids(&t, 2)), (vec![None, None], vec![Some((0x1100, 0x86)), Some((0x1101, 0x86))]));
    }

    /// The next song finds the disc open, unless it couldn't be read any more.
    #[test]
    fn discs_stay_open() {
        // libbluray takes no disc for one that is closed.
        let lease = |bad| Lease { key: ("a disc that isn't there.iso".into(), None), handle: Some(Handle(std::ptr::null_mut(), Source::Folder)), bad };
        drop(lease(false));
        let again = Lease::take("a disc that isn't there.iso").unwrap();
        assert!(Lease::take("a disc that isn't there.iso").is_err(), "it has a reader");
        drop(again);
        let mut again = Lease::take("a disc that isn't there.iso").unwrap();
        again.bad = true;
        drop(again);
        assert!(Lease::take("a disc that isn't there.iso").is_err());
    }

    #[test]
    fn encryption_reasons() {
        // Without libaacs nothing else libbluray reports means anything.
        assert!(encryption_reason((false, false, 0), true).contains("isn't installed"));
        assert!(encryption_reason((true, false, -2), false).contains("KEYDB.cfg"));
        assert!(encryption_reason((true, false, -3), false).contains("no key for this disc"));
        assert!(encryption_reason((true, true, 0), true).contains("libbdplus"));
        assert!(encryption_reason((true, true, 0), false).contains("still couldn't be read"));
    }
}
