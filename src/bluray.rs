//! Blu-ray discs (ISO images, or a folder holding BDMV/), read with libbluray: which playlists
//! hold the music, their chapters (the songs) and audio streams. The audio itself is demuxed
//! by FFmpeg, which gets the playlist's stream from barfoo (`Playlist`): its own `bluray:` protocol
//! can't go to every place. An ISO on an SMB or NFS share (Android) is read block by block through
//! `bd_open_stream`.
//!
//! A barfoo track is one chapter of one audio stream of one playlist; its subtrack number is
//! `playlist·4000 + stream·100 + chapter` (stream counted from 0 in the playlist's audio
//! list, chapter from 1).

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;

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
    fn bd_get_titles(bd: *mut Bluray, flags: u8, min_title_length: u32) -> u32;
    fn bd_get_title_info(bd: *mut Bluray, title_idx: u32, angle: u32) -> *mut TitleInfo;
    fn bd_get_playlist_info(bd: *mut Bluray, playlist: u32, angle: u32) -> *mut TitleInfo;
    fn bd_free_title_info(info: *mut TitleInfo);
    fn bd_select_playlist(bd: *mut Bluray, playlist: u32) -> c_int;
    fn bd_seek_time(bd: *mut Bluray, tick: u64) -> i64;
    fn bd_tell_time(bd: *mut Bluray) -> u64;
    fn bd_get_disc_info(bd: *mut Bluray) -> *const DiscInfo;
    fn bd_get_meta(bd: *mut Bluray) -> *const MetaDl;
    fn bd_set_debug_mask(mask: u32);
    fn bd_open_file_dec(bd: *mut Bluray, path: *const c_char) -> *mut BdFile;
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    fn bd_init() -> *mut Bluray;
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    fn bd_open_stream(bd: *mut Bluray, handle: *mut c_void, read_blocks: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int) -> c_int) -> c_int;
    fn bd_read(bd: *mut Bluray, buf: *mut u8, len: c_int) -> c_int;
    fn bd_seek(bd: *mut Bluray, pos: u64) -> i64;
    fn bd_tell(bd: *mut Bluray) -> u64;
    fn bd_get_title_size(bd: *mut Bluray) -> u64;
}

/// An open disc; closed when dropped. An image on a share is read through the second field,
/// which libbluray holds a pointer to: it is dropped after the disc is closed.
struct Handle(*mut Bluray, #[allow(dead_code)] Option<Box<dyn std::any::Any + Send>>);
unsafe impl Send for Handle {}

/// libbluray's reader for an image on a share: `n` 2048-byte blocks from block `lba`.
/// Returns the whole blocks read.
#[cfg(target_os = "android")]
unsafe extern "C" fn read_blocks(handle: *mut c_void, buf: *mut c_void, lba: c_int, n: c_int) -> c_int {
    use std::io::{Read, Seek, SeekFrom};
    let f = unsafe { &mut *(handle as *mut crate::vfs::File) };
    let want = n.max(0) as usize * 2048;
    let out = unsafe { std::slice::from_raw_parts_mut(buf as *mut u8, want) };
    if f.seek(SeekFrom::Start(lba.max(0) as u64 * 2048)).is_err() {
        return 0;
    }
    let mut got = 0;
    while got < want {
        match f.read(&mut out[got..]) {
            Ok(0) | Err(_) => break,
            Ok(k) => got += k,
        }
    }
    (got / 2048) as c_int
}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { bd_close(self.0) }
    }
}

impl Handle {
    fn open(path: &str) -> Result<Self> {
        // libbluray reports on stderr what it can't read (menus, missing timestamps); barfoo
        // doesn't need any of it.
        static QUIET: std::sync::Once = std::sync::Once::new();
        QUIET.call_once(|| unsafe { bd_set_debug_mask(0) });
        if crate::vfs::is_remote(path) {
            return Self::open_remote(path);
        }
        let root = CString::new(root(path))?;
        let bd = unsafe { bd_open(root.as_ptr(), std::ptr::null()) };
        if bd.is_null() {
            bail!("{path} is not a Blu-ray disc");
        }
        Ok(Handle(bd, None))
    }

    /// An ISO image on a share, read block by block. Blu-ray folders on shares aren't read.
    fn open_remote(path: &str) -> Result<Self> {
        if is_folder_disc(path) {
            bail!("{path}: Blu-ray folders on a share can't be read yet (ISO images can)");
        }
        #[cfg(target_os = "android")]
        {
            let mut file = Box::new(crate::vfs::File::open(path)?);
            let image: *mut crate::vfs::File = &mut *file;
            let bd = unsafe { bd_init() };
            if bd.is_null() {
                bail!("out of memory");
            }
            // From here on the handle owns both, and closes the disc before the file goes.
            let handle = Handle(bd, Some(file));
            if unsafe { bd_open_stream(bd, image.cast(), read_blocks) } == 0 {
                bail!("{path} is not a Blu-ray disc");
            }
            Ok(handle)
        }
        #[cfg(not(target_os = "android"))]
        bail!("{path} is on a share barfoo can't read here")
    }

    fn title(&self, info: *mut TitleInfo) -> Option<Title> {
        if info.is_null() {
            return None;
        }
        let t = unsafe { &*info };
        let secs = |ticks: u64| ticks as f64 / 90000.0;
        let clips: Vec<Clip> = (0..t.clip_count as usize)
            .map(|i| unsafe { &*t.clips.add(i) })
            .map(|c| Clip {
                start: secs(c.start_time),
                in_time: secs(c.in_time),
                id: unsafe { CStr::from_ptr(c.clip_id.as_ptr()) }.to_string_lossy().chars().take(5).collect(),
            })
            .collect();
        let audio = (t.clip_count > 0)
            .then(|| unsafe { &*t.clips })
            .map(|c| {
                (0..c.audio_stream_count as usize)
                    .map(|i| unsafe { &*c.audio_streams.add(i) })
                    .map(|s| Audio {
                        pid: s.pid,
                        coding: s.coding_type,
                        lang: String::from_utf8_lossy(&s.lang).trim_end_matches('\0').to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let chapters = (0..t.chapter_count as usize)
            .map(|i| unsafe { &*t.chapters.add(i) })
            .map(|c| (secs(c.start), secs(c.duration)))
            .collect();
        let title = Title { playlist: t.playlist, duration: secs(t.duration), clips, chapters, audio };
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
}

#[derive(Clone, Debug)]
pub struct Audio {
    pub pid: u16,
    /// libbluray's coding type: 0x80 LPCM, 0x81 AC-3, 0x82 DTS, 0x83 TrueHD, 0x84 E-AC-3,
    /// 0x85 DTS-HD HRA, 0x86 DTS-HD MA.
    pub coding: u8,
    pub lang: String,
}

impl Audio {
    pub fn lossless(&self) -> bool {
        matches!(self.coding, 0x80 | 0x83 | 0x86)
    }
}

#[derive(Clone, Debug)]
pub struct Title {
    pub playlist: u32,
    pub duration: f64,
    pub clips: Vec<Clip>,
    /// (start on the playlist's timeline, length), seconds.
    pub chapters: Vec<(f64, f64)>,
    pub audio: Vec<Audio>,
}

impl Title {
    /// Timestamp offset where the playlist is at `secs`: a packet's time minus this is its
    /// place on the playlist's timeline.
    pub fn offset_at(&self, secs: f64) -> f64 {
        let clip = self.clips.iter().rev().find(|c| c.start <= secs + 0.001).or(self.clips.first());
        clip.map(|c| c.in_time - c.start).unwrap_or(0.0)
    }

    /// From where on the sound at `secs` was encoded in one go: the start of its clip, or of an
    /// earlier one whose timestamps go on in it. A clip encoded by itself owes nothing to the one
    /// before, whose last packet may reach past the junction.
    pub fn encoded_from(&self, secs: f64) -> f64 {
        let offset = self.offset_at(secs);
        let before = self.clips.iter().rev().skip_while(|c| c.start > secs + 0.001);
        before.take_while(|c| (c.in_time - c.start - offset).abs() < 0.001).last().map_or(0.0, |c| c.start)
    }

    /// A packet around `now` has a stamp (in seconds) that doesn't go on where the last one was: the offset of
    /// the clip that begins there with it.
    pub fn joined(&self, now: f64, offset: f64, stamp: f64) -> Option<f64> {
        self.clips.iter().filter(|c| (c.start - now).abs() < 1.0).map(|c| (c.start, c.in_time - c.start)).find(|(start, o)| (o - offset).abs() > 0.001 && (stamp - o - start).abs() < 1.0).map(|c| c.1)
    }

    /// Songs: the chapters, with a stub of under two seconds at the end folded into the one
    /// before. A playlist without chapters is one song. At most 99 (the subtrack numbering).
    pub fn songs(&self) -> Vec<(f64, f64)> {
        let mut out: Vec<(f64, f64)> = self.chapters.iter().copied().filter(|c| c.1 > 0.0).collect();
        if out.is_empty() {
            return vec![(0.0, self.duration)];
        }
        if out.len() > 1 && out.last().is_some_and(|c| c.1 < 2.0) {
            let last = out.pop().unwrap();
            out.last_mut().unwrap().1 += last.1;
        }
        if out.len() > 99 {
            let tail: f64 = out[98..].iter().map(|c| c.1).sum();
            out.truncate(99);
            out[98].1 = tail;
        }
        out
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
    let yes = Handle::open(path).is_ok();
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
    let bd = Handle::open(path)?;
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
    // The longest playlist, then any other that plays clips not already covered (a second
    // album, a bonus concert); a song-by-song playlist of the same clips adds nothing.
    let mut seen = std::collections::HashSet::new();
    let mut titles = Vec::new();
    for t in all {
        if t.clips.iter().any(|c| !seen.contains(&c.id)) {
            seen.extend(t.clips.iter().map(|c| c.id.clone()));
            titles.push(t);
        }
    }
    Ok(Disc { name: bd.name(), titles })
}

/// Why an encrypted disc can't be played. libbluray uses libaacs by itself when it is
/// installed (barfoo doesn't come with it) and says how that went.
pub fn encryption(path: &str) -> String {
    let info = Handle::open(path).ok().and_then(|bd| unsafe { bd_get_disc_info(bd.0).as_ref() }.map(|i| {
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
    let bd = Handle::open(path)?;
    names.iter().map(|n| bd.read_file(n).ok_or_else(|| anyhow!("{n} missing on {path}"))).collect()
}

pub fn subtrack(playlist: u32, stream: usize, chapter: usize) -> u32 {
    playlist * 4000 + stream as u32 * 100 + chapter as u32
}

/// (playlist, stream, chapter) of a subtrack.
pub fn locate(subtrack: u32) -> (u32, usize, usize) {
    (subtrack / 4000, (subtrack % 4000 / 100) as usize, (subtrack % 100) as usize)
}

/// A gap between an entry point and the place asked for that is read through, bytes.
const NEAR: u64 = 16 << 20;
/// What discs are encrypted in, and what libbluray reads at once: 32 packets of 192 bytes.
const UNIT: usize = 6144;

/// A clip's open file, decrypted, and where in the playlist's stream its first byte would be: a clip
/// may begin some packets into it.
struct ClipFile(*mut BdFile, i64);
unsafe impl Send for ClipFile {}

impl Drop for ClipFile {
    fn drop(&mut self) {
        unsafe { ((*self.0).close)(self.0) }
    }
}

impl ClipFile {
    fn open(bd: &Handle, id: &str) -> Option<Self> {
        let name = CString::new(format!("BDMV/STREAM/{id}.m2ts")).ok()?;
        let f = unsafe { bd_open_file_dec(bd.0, name.as_ptr()) };
        // Only made for a file that is open: dropping it closes the file.
        (!f.is_null()).then(|| ClipFile(f, 0))
    }

    fn seek(&mut self, to: u64) -> bool {
        unsafe { ((*self.0).seek)(self.0, to as i64, libc::SEEK_SET) >= 0 && ((*self.0).tell)(self.0) == to as i64 }
    }

    fn read(&mut self, unit: &mut [u8; UNIT]) -> bool {
        unsafe { ((*self.0).read)(self.0, unit.as_mut_ptr(), UNIT as i64) == UNIT as i64 }
    }
}

/// One playlist of a disc: its transport stream, byte for byte, for FFmpeg and `Seeker`.
///
/// libbluray only goes to the entry points for the picture. Where that is a still, a clip may have
/// one at its start and no other: what is far behind an entry point is read from the clip's file.
struct Playlist {
    /// The clip whose file was opened last; none if it can't be used. Before `bd`, as it is to be closed first.
    file: Option<(usize, Option<ClipFile>)>,
    bd: Handle,
    /// Where each clip begins in the stream and where it ends, and its name.
    clips: Vec<(u64, u64, String)>,
    /// The place of the next byte, if it comes from that file, and what was read already.
    direct: Option<u64>,
    unit: Box<[u8; UNIT]>,
    left: usize,
}

impl Playlist {
    fn open(path: &str, playlist: u32) -> Result<Self> {
        let bd = Handle::open(path)?;
        // libbluray wants the title list read before a playlist is picked.
        unsafe { bd_get_titles(bd.0, 0, 0) };
        if unsafe { bd_select_playlist(bd.0, playlist) } == 0 {
            bail!("playlist {playlist:05} can't be selected");
        }
        let mut clips = Vec::new();
        let info = unsafe { bd_get_playlist_info(bd.0, playlist, 0) };
        if !info.is_null() {
            let mut at = 0;
            for i in 0..unsafe { (*info).clip_count } as usize {
                let c = unsafe { &*(*info).clips.add(i) };
                let end = at + c.pkt_count as u64 * 192;
                clips.push((at, end, unsafe { CStr::from_ptr(c.clip_id.as_ptr()) }.to_string_lossy().chars().take(5).collect()));
                at = end;
            }
            unsafe { bd_free_title_info(info) };
        }
        Ok(Playlist { bd, clips, file: None, direct: None, unit: Box::new([0; UNIT]), left: 0 })
    }

    fn at(&self) -> u64 {
        self.direct.unwrap_or_else(|| unsafe { bd_tell(self.bd.0) })
    }

    /// To `pos`, or an entry point (a unit) somewhat before it: says where. Below 0: failed.
    fn go(&mut self, pos: u64) -> i64 {
        self.direct = None;
        self.left = 0;
        let entry = unsafe { bd_seek(self.bd.0, pos) };
        if entry < 0 || pos <= entry as u64 + NEAR {
            return entry;
        }
        let Some(i) = self.clips.iter().position(|c| (c.0..c.1).contains(&pos)) else { return entry };
        if self.file.as_ref().is_none_or(|f| f.0 != i) {
            self.file = Some((i, self.clip_file(i)));
            // The comparison moved it.
            if unsafe { bd_seek(self.bd.0, pos) } != entry {
                return -1;
            }
        }
        let Some((_, Some(f))) = &mut self.file else { return entry };
        let to = (pos as i64 - f.1) / UNIT as i64 * UNIT as i64;
        if !f.seek(to as u64) {
            return entry;
        }
        self.direct = Some((f.1 + to) as u64);
        f.1 + to
    }

    /// The file of a clip, if it can be told which place in it is which in the playlist's stream.
    fn clip_file(&self, clip: usize) -> Option<ClipFile> {
        let (first, _, id) = &self.clips[clip];
        let mut f = ClipFile::open(&self.bd, id)?;
        let (mut a, mut b) = ([0; UNIT], [0; UNIT]);
        let bd = self.bd.0;
        let same = f.read(&mut a) && unsafe { bd_seek(bd, *first) == *first as i64 && bd_read(bd, b.as_mut_ptr(), UNIT as c_int) == UNIT as c_int };
        // libbluray goes back over the tables and the clock before a clip's first packet, so this is the file's beginning.
        f.1 = unsafe { bd_tell(bd) } as i64 - UNIT as i64;
        (same && a == b).then_some(f)
    }

    fn take(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let failed = || std::io::Error::other("Blu-ray read failed");
        if let (Some(at), Some((clip, Some(f)))) = (self.direct, &mut self.file) {
            let end = self.clips[*clip].1;
            if at < end {
                if self.left == 0 {
                    if !f.read(&mut self.unit) {
                        return Err(failed());
                    }
                    self.left = UNIT;
                }
                let n = buf.len().min(self.left).min((end - at) as usize);
                let from = UNIT - self.left;
                buf[..n].copy_from_slice(&self.unit[from..from + n]);
                self.left -= n;
                self.direct = Some(at + n as u64);
                return Ok(n);
            }
            if *clip + 1 == self.clips.len() {
                return Ok(0);
            }
            // The next clip, from its beginning.
            self.direct = None;
            self.left = 0;
            if unsafe { bd_seek(self.bd.0, end) } != end as i64 {
                return Err(failed());
            }
        }
        let n = unsafe { bd_read(self.bd.0, buf.as_mut_ptr(), buf.len().min(c_int::MAX as usize) as c_int) };
        if n < 0 { Err(failed()) } else { Ok(n as usize) }
    }

    /// The next clock reference, in seconds, if there is one in the next 2 MB.
    fn clock(&mut self) -> Option<f64> {
        let mut unit = [0; UNIT];
        for _ in 0..(2 << 20) / UNIT {
            let mut got = 0;
            while got < UNIT {
                match self.take(&mut unit[got..]) {
                    Ok(n) if n > 0 => got += n,
                    _ => return None,
                }
            }
            if let Some(t) = unit.as_chunks::<192>().0.iter().find_map(clock_of) {
                return Some(t);
            }
        }
        None
    }
}

/// The clock reference (PCR) in a packet of a disc's stream, in seconds.
fn clock_of(packet: &[u8; 192]) -> Option<f64> {
    let ts = &packet[4..];
    let has = ts[0] == 0x47 && ts[3] & 0x20 != 0 && ts[4] >= 7 && ts[5] & 0x10 != 0;
    has.then(|| (u64::from(u32::from_be_bytes([ts[6], ts[7], ts[8], ts[9]])) << 1 | u64::from(ts[10] >> 7)) as f64 / 90000.0)
}

impl std::io::Read for Playlist {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.take(buf)
    }
}

impl std::io::Seek for Playlist {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        let pos = match to {
            std::io::SeekFrom::Start(p) => p as i64,
            std::io::SeekFrom::Current(0) => return Ok(self.at()),
            std::io::SeekFrom::Current(d) => self.at() as i64 + d,
            std::io::SeekFrom::End(d) => unsafe { bd_get_title_size(self.bd.0) as i64 + d },
        };
        if pos < 0 {
            return Err(std::io::Error::other("seek before the start"));
        }
        u64::try_from(self.go(pos as u64)).map_err(|_| std::io::Error::other("Blu-ray seek failed"))
    }
}

/// Byte positions for times on a playlist, for seeking FFmpeg's demuxer, which reads the same
/// playlist: from libbluray's entry points, or by the stream's clock where those are far apart.
pub struct Seeker {
    list: Playlist,
    pub title: Title,
}

impl Seeker {
    pub fn new(path: &str, playlist: u32) -> Result<Self> {
        let list = Playlist::open(path, playlist)?;
        let title = list.bd.title(unsafe { bd_get_playlist_info(list.bd.0, playlist, 0) }).ok_or_else(|| anyhow!("playlist {playlist:05} missing"))?;
        Ok(Seeker { list, title })
    }

    /// The byte position to read from for `secs` (at or before it), and the timestamp offset there.
    pub fn locate(&mut self, secs: f64) -> Result<(i64, f64)> {
        let secs = secs.max(0.0);
        self.list.direct = None;
        let pos = unsafe { bd_seek_time(self.list.bd.0, (secs * 90000.0).round() as u64) };
        if pos < 0 {
            bail!("seek failed");
        }
        let at = unsafe { bd_tell_time(self.list.bd.0) } as f64 / 90000.0;
        let offset = self.title.offset_at(at);
        // Sound comes up to a second before its time.
        let near = if secs - at > 5.0 { self.closer(pos as u64, at, secs - 1.0, offset) } else { None };
        Ok((near.unwrap_or(pos as u64) as i64, offset))
    }

    /// The last place found, after the entry point at `pos` (time `at`), where the stream's clock isn't past `secs` yet.
    fn closer(&mut self, pos: u64, at: f64, secs: f64, offset: f64) -> Option<u64> {
        let i = self.list.clips.iter().position(|c| (c.0..c.1).contains(&pos))?;
        let end = self.title.clips.get(i + 1).map_or(self.title.duration, |c| c.start);
        let (mut low, mut high) = ((pos, at), (self.list.clips[i].1, end));
        for step in 0..32 {
            if secs - low.1 < 1.0 || high.0 - low.0 < 1 << 20 {
                break;
            }
            // By the time that is left, or halfway where that doesn't come close.
            let part = if step % 3 < 2 { ((secs - 0.3 - low.1) / (high.1 - low.1)).clamp(0.001, 0.999) } else { 0.5 };
            let to = low.0 + ((high.0 - low.0) as f64 * part) as u64;
            let found = u64::try_from(self.list.go(to)).ok()?;
            if found + (UNIT as u64) <= to {
                // Near the entry point, or the clip's file can't be used.
                break;
            }
            let t = self.list.clock()? - offset;
            // A clock that jumps can't be searched by.
            if t < low.1 - 1.0 || t > high.1 + 1.0 {
                return None;
            }
            if t <= secs { low = (found, t) } else { high = (found, t) }
        }
        Some(low.0)
    }

    /// Move an FFmpeg input (opened on this playlist) to `secs`; returns the timestamp offset.
    pub fn seek(&mut self, ictx: &mut ffmpeg_next::format::context::Input, secs: f64) -> Result<f64> {
        let (pos, offset) = self.locate(secs)?;
        unsafe {
            let ctx = ictx.as_mut_ptr();
            if ffmpeg_next::ffi::avio_seek((*ctx).pb, pos, libc::SEEK_SET) < 0 {
                bail!("seek failed");
            }
            ffmpeg_next::ffi::avformat_flush(ctx);
        }
        Ok(offset)
    }
}

fn options() -> ffmpeg_next::Dictionary<'static> {
    let mut opts = ffmpeg_next::Dictionary::new();
    // A clip whose times are lower than the first one's isn't one whose clock has run over.
    opts.set("correct_ts_overflow", "0");
    opts
}

/// FFmpeg input on one playlist of a disc (all its streams).
pub fn ffmpeg_input(path: &str, playlist: u32) -> Result<ffmpeg_next::format::context::Input> {
    let io = ffmpeg_next::format::context::StreamIo::from_read_seek(Playlist::open(path, playlist)?).map_err(|e| anyhow!("open {path}: {e}"))?;
    ffmpeg_next::format::input_from_stream(io, None, Some(options())).map_err(|e| anyhow!("open {path}: {e}"))
}

/// FFmpeg input on one playlist, and the stream carrying one of its audio streams (by PID;
/// a TrueHD stream's AC-3 core shares the PID and is passed over). Other streams are skipped.
pub fn open_input(path: &str, playlist: u32, pid: u16) -> Result<(ffmpeg_next::format::context::Input, usize)> {
    let mut ictx = ffmpeg_input(path, playlist)?;
    let idx = ictx
        .streams()
        .filter(|s| s.id() == pid as i32 && s.parameters().medium() == ffmpeg_next::media::Type::Audio)
        .max_by_key(|s| s.parameters().id() != ffmpeg_next::codec::Id::AC3)
        .map(|s| s.index())
        .ok_or_else(|| anyhow!("audio stream {pid:#x} missing on {path}"))?;
    for i in 0..ictx.nb_streams() as usize {
        if i != idx {
            unsafe { (**(*ictx.as_mut_ptr()).streams.add(i)).discard = ffmpeg_next::ffi::AVDiscard::AVDISCARD_ALL };
        }
    }
    Ok((ictx, idx))
}

#[cfg(test)]
mod tests {
    use super::{encryption_reason, Clip, Title};

    #[test]
    fn clips_encoded_by_themselves() {
        let clip = |start, in_time| Clip { start, in_time, id: String::new() };
        // The third goes on where the second ends, the others begin anew.
        let clips = vec![clip(0.0, 600.0), clip(100.0, 600.0), clip(150.0, 650.0), clip(300.0, 600.0)];
        let t = Title { playlist: 0, duration: 400.0, clips, chapters: vec![], audio: vec![] };
        let from = [(0.0, 0.0), (99.0, 0.0), (100.0, 100.0), (149.0, 100.0), (150.0, 100.0), (299.0, 100.0), (300.0, 300.0), (399.0, 300.0)];
        for (secs, start) in from {
            assert_eq!(t.encoded_from(secs), start, "{secs}");
        }
    }

    #[test]
    fn clocks_in_packets() {
        let mut p = [0; 192];
        p[4] = 0x47;
        (p[7], p[8], p[9]) = (0x30, 7, 0x10);
        // 33 bits in units of 1/90000 s.
        let t = 0x1_2345_6789u64;
        p[10..14].copy_from_slice(&((t >> 1) as u32).to_be_bytes());
        p[14] = (t as u8) << 7;
        assert_eq!(super::clock_of(&p), Some(t as f64 / 90000.0));
        p[9] = 0;
        assert_eq!(super::clock_of(&p), None);
        (p[7], p[9]) = (0x10, 0x10);
        assert_eq!(super::clock_of(&p), None);
    }

    /// What is read from a clip's file is what libbluray gives, across the junction to the next clip too.
    /// `BARFOO_BD=<disc>:<playlist>`, one whose clips have few entry points.
    #[test]
    #[ignore]
    fn clip_files_as_libbluray() {
        let disc = std::env::var("BARFOO_BD").unwrap();
        let (path, playlist) = disc.rsplit_once(':').unwrap();
        let playlist = playlist.parse().unwrap();
        let (mut a, mut b) = (super::Playlist::open(path, playlist).unwrap(), super::Playlist::open(path, playlist).unwrap());
        let mut tried = 0;
        for (first, end, id) in a.clips.clone() {
            if end - first > 700 << 20 {
                continue;
            }
            let from = a.go(end - (2 << 20)) as u64;
            if a.direct.is_none() {
                continue;
            }
            assert_eq!(b.go(first), first as i64);
            let (mut x, mut y) = (vec![0; 1 << 20], vec![0; 1 << 20]);
            let fill = |l: &mut super::Playlist, v: &mut Vec<u8>, most: u64| {
                let (mut got, most) = (0, most.min(1 << 20) as usize);
                while got < most {
                    match l.take(&mut v[got..most]).unwrap() {
                        0 => break,
                        n => got += n,
                    }
                }
                got as u64
            };
            // Its position isn't exact before the first byte is read.
            fill(&mut b, &mut y, 1 << 20);
            while b.at() < from {
                let most = from - b.at();
                fill(&mut b, &mut y, most);
            }
            // To the end of the clip.
            for part in 0..3 {
                let most = end - a.at();
                let (n, m) = (fill(&mut a, &mut x, most), fill(&mut b, &mut y, most));
                assert_eq!((n, a.at()), (m, b.at()), "{id}, {part}");
                assert!(x[..n as usize] == y[..m as usize], "{id}, {part}");
            }
            assert_eq!(a.at(), end, "{id}");
            // Into the next, before whose first packet some tables may come.
            let (n, m) = (fill(&mut a, &mut x, 1 << 20), fill(&mut b, &mut y, 1 << 20));
            assert_eq!(n, m, "{id}");
            if n > 0 {
                let lead = (end + n - a.at()) as usize;
                assert!(lead < super::UNIT && x[lead..n as usize] == y[..n as usize - lead], "{id}, the next, {lead}");
            }
            tried += 1;
        }
        assert!(tried > 0);
        println!("{tried} clips");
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
