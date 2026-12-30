//! Tags and ReplayGain for SACD and DVD-Audio disc images, kept in an XML file beside the
//! image ("Album.iso" → "Album.xml"). The format is the "SACD metabase" of the foobar2000 SACD
//! plugin (foo_input_sacd), so files it wrote are read and kept, and files written here open
//! there:
//!
//! ```text
//! <?xml version="1.0" encoding="utf-8"?><!--SACD metabase file--><root>
//!   <store id="<MD5 of master TOC sectors 510-519, upper-case hex>" type="SACD" version="1.2">
//!     <track id="2"><meta name="TITLE" value="…"/><replaygain name="replaygain_track_gain" value="+1.15 dB"/></track>
//! ```
//!
//! SACD track ids number the stereo area's tracks first, then the multichannel area's. Several
//! values in one field are separated by ';'. Other elements in the file (album art, unknown ones)
//! are kept as they are.
//!
//! DVD-Audio has no such reference format: barfoo uses the same layout with type "DVDA", the
//! MD5 of AUDIO_TS.IFO as the store id and its own track numbering (titleset·10000 +
//! title·100 + track) as track ids.
//!
//! Blu-ray discs (an ISO, or a folder holding BDMV/ with the XML beside BDMV/ named after the
//! folder) use type "BD", the MD5 of the listed playlists' .mpls files as the store id, and
//! barfoo's subtrack numbers as track ids. Tags typed for one audio stream's track show on the
//! same chapter of the disc's other streams and mixes too.
//!
//! DVD-Video discs use type "DVDV", the MD5 of VIDEO_TS.IFO as the store id and barfoo's subtrack
//! numbers as track ids. Tags are shared between a title's audio streams.
//!
//! Audio files barfoo can't write tags into (DTS, WAV, AC3, TrueHD...) use the same layout too,
//! in one "barfoo.xml" per folder: a store of type "FILE" per audio file, its id the file's
//! name, so an album of one file per track has one XML, not one per track. Track id 0 is the
//! file played whole; a cue sheet's tracks use their track numbers. Once a track has an entry
//! it holds all of that track's tags (the first edit copies in what the file or cue sheet
//! said), so a field cleared in barfoo stays cleared.

use crate::titlefmt::Fields;
use crate::track::Track;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Sacd,
    Dvda,
    Dvdv,
    Bluray,
    File,
}

impl Kind {
    fn type_name(self) -> &'static str {
        match self {
            Kind::Sacd => "SACD",
            Kind::Dvda => "DVDA",
            Kind::Dvdv => "DVDV",
            Kind::Bluray => "BD",
            Kind::File => "FILE",
        }
    }
    fn comment(self) -> &'static str {
        match self {
            Kind::Sacd => "SACD metabase file",
            Kind::Dvda => "DVD-Audio metabase file",
            Kind::Dvdv => "DVD-Video metabase file",
            Kind::Bluray => "Blu-ray metabase file",
            Kind::File => "barfoo tag file",
        }
    }
}

#[derive(Clone, Debug)]
struct Entry {
    /// "meta" or "replaygain".
    tag: String,
    name: String,
    value: String,
}

#[derive(Clone, Debug)]
enum Item {
    Track { id: String, entries: Vec<Entry>, extra: Vec<String> },
    /// Any other element (album art...), as it was in the file.
    Raw(String),
}

/// What a store holds.
fn items(store: roxmltree::Node, text: &str) -> Vec<Item> {
    let mut items = Vec::new();
    for node in store.children().filter(|n| n.is_element()) {
        if node.has_tag_name("track") {
            let mut entries = Vec::new();
            let mut extra = Vec::new();
            for e in node.children().filter(|n| n.is_element()) {
                match (e.attribute("name"), e.attribute("value")) {
                    (Some(n), Some(v)) if e.has_tag_name("meta") || e.has_tag_name("replaygain") => entries.push(Entry {
                        tag: e.tag_name().name().to_string(),
                        name: n.to_string(),
                        value: v.to_string(),
                    }),
                    _ => extra.push(text[e.range()].to_string()),
                }
            }
            items.push(Item::Track { id: node.attribute("id").unwrap_or("").to_string(), entries, extra });
        } else {
            items.push(Item::Raw(text[node.range()].to_string()));
        }
    }
    items
}

/// The files' stores in the XMLs of some folders, by their ids.
type Stores = std::collections::HashMap<String, Vec<Item>>;
static STORES: crate::dvd::Lately<Arc<Stores>> = crate::dvd::Lately::new();

/// The metabase of one disc image or file, loaded.
pub struct Metabase {
    path: PathBuf,
    kind: Kind,
    store_id: String,
    version: String,
    items: Vec<Item>,
    /// Everything else in the XML (other files' stores in a folder file), before and after
    /// this store, kept as it was.
    before: Vec<String>,
    after: Vec<String>,
    /// SACD: tracks in the stereo and multichannel areas (0 when the area is missing).
    areas: (u32, u32),
    /// Blu-ray: for each listed playlist, its streams' track-id bases (subtrack less chapter),
    /// grouped with the playlists holding the same songs. DVD-Video: the same for each title.
    bd_links: Vec<Vec<u32>>,
}

/// What the disc itself says about which XML and track ids are its own.
struct Identity {
    kind: Kind,
    store_id: String,
    /// See `Metabase::areas` and `Metabase::bd_links`.
    areas: (u32, u32),
    bd_links: Vec<Vec<u32>>,
}

/// A disc read before. Reading one is slow (every playlist of a Blu-ray is opened), and
/// converting, tagging or playing an album asks once or more per track. The XML isn't kept: it
/// is read each time, as foobar2000 may change it too.
struct Disc {
    stamp: (u64, Option<SystemTime>),
    read: Instant,
    /// Held while the disc is read, so that several threads asking read it once.
    identity: Mutex<Option<Arc<Identity>>>,
    tracks: Mutex<Option<Arc<Vec<Track>>>>,
}

/// Discs kept, the latest asked for last, and for how long: a share gives no time of change,
/// and a Blu-ray folder can change without its index.bdmv changing.
static DISCS: Mutex<Vec<(String, Arc<Disc>)>> = Mutex::new(Vec::new());
const DISCS_KEPT: usize = 16;
const DISC_FOR: Duration = Duration::from_secs(600);

impl Disc {
    fn of(path: &str) -> Result<Arc<Disc>> {
        let stamp = crate::vfs::stamp(path).with_context(|| format!("can't read {path}"))?;
        let mut discs = DISCS.lock().unwrap();
        let known = discs.iter().position(|(p, _)| p == path).map(|i| discs.remove(i).1);
        let disc = known.filter(|d| d.stamp == stamp && d.read.elapsed() < DISC_FOR).unwrap_or_else(|| {
            Arc::new(Disc { stamp, read: Instant::now(), identity: Mutex::default(), tracks: Mutex::default() })
        });
        discs.push((path.to_string(), disc.clone()));
        if discs.len() > DISCS_KEPT {
            discs.remove(0);
        }
        Ok(disc)
    }

    /// What `slot` holds, read first when it holds nothing. A failure isn't kept.
    fn get<T>(slot: &Mutex<Option<Arc<T>>>, read: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        // A panic while reading leaves the slot empty, so it is as good as before.
        let mut slot = slot.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(v) = slot.as_ref() {
            return Ok(v.clone());
        }
        let v = Arc::new(read()?);
        *slot = Some(v.clone());
        Ok(v)
    }

    fn identity(path: &str) -> Result<Arc<Identity>> {
        Self::get(&Self::of(path)?.identity, || identity(path))
    }

    /// Every track of every version on the disc, as the disc itself describes them.
    fn tracks(path: &str) -> Result<Arc<Vec<Track>>> {
        Self::get(&Self::of(path)?.tracks, || crate::isoformat::every(|| crate::decode::probe_disc(path)))
    }
}

/// Read what kind of disc `path` is and its identity. Fails when it is none barfoo knows.
fn identity(path: &str) -> Result<Identity> {
    let kind = if crate::bluray::is_folder_disc(path) { crate::dvd::Kind::Bluray } else { crate::dvd::kind(path)? };
    if kind == crate::dvd::Kind::Sacd {
        let mut img = crate::sacd::Image::open(path)?;
        let toc = img.master_toc()?;
        let disc = img.disc()?;
        let count = |a: &Option<crate::sacd::Area>| a.as_ref().map(|a| a.tracks.len() as u32).unwrap_or(0);
        return Ok(Identity { kind: Kind::Sacd, store_id: hex_md5(&toc), areas: (count(&disc.stereo), count(&disc.multi)), bd_links: Vec::new() });
    }
    if kind == crate::dvd::Kind::Bluray {
        let (store_id, bd_links) = bluray_identity(path)?;
        return Ok(Identity { kind: Kind::Bluray, store_id, areas: (0, 0), bd_links });
    }
    if kind == crate::dvd::Kind::Video {
        let store_id = hex_md5(&crate::dvdv::video_ts_ifo(path)?);
        let bd_links = crate::dvdv::open_disc(path)?.titles.iter().map(|t| (0..t.audio.len()).map(|si| crate::dvdv::subtrack(t.number, si, 0)).collect()).collect();
        return Ok(Identity { kind: Kind::Dvdv, store_id, areas: (0, 0), bd_links });
    }
    Ok(Identity { kind: Kind::Dvda, store_id: hex_md5(&crate::dvda::audio_ts_ifo(path)?), areas: (0, 0), bd_links: Vec::new() })
}

/// A disc: an ISO image, or a Blu-ray folder (added by its BDMV/index.bdmv).
pub fn is_iso(path: &str) -> bool {
    path.to_lowercase().ends_with(".iso") || crate::bluray::is_folder_disc(path)
}

/// Is this a track whose tags live in a metabase (a disc-image track, or a track of a file
/// barfoo can't tag inside)?
pub fn handles(t: &Track) -> bool {
    if is_iso(&t.path) { t.subtrack != 0 } else { sidecar(&t.path) }
}

/// Audio files whose tags barfoo keeps in the folder's barfoo.xml.
pub fn sidecar(path: &str) -> bool {
    let ext = crate::tags::ext(path);
    !crate::tags::writes_into(path) && ext != "iso" && ext != "cue" && crate::config::AUDIO_EXTS.contains(&ext.as_str())
}

pub fn xml_path(path: &str) -> PathBuf {
    if crate::bluray::is_folder_disc(path) {
        let root = PathBuf::from(crate::bluray::root(path));
        let name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "disc".into());
        root.join(format!("{name}.xml"))
    } else if is_iso(path) {
        Path::new(path).with_extension("xml")
    } else {
        Path::new(path).parent().unwrap_or(Path::new(".")).join("barfoo.xml")
    }
}

fn file_name(path: &str) -> String {
    Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn hex_md5(data: &[u8]) -> String {
    use md5::{Digest, Md5};
    Md5::digest(data).iter().map(|b| format!("{b:02X}")).collect()
}

/// A character XML 1.0 allows: nothing below U+0020 other than tab, LF and CR, and not
/// U+FFFE or U+FFFF. Not even a character reference may stand for the others.
pub fn xml_char(c: char) -> bool {
    !matches!(c, '\0'..='\x08' | '\x0B' | '\x0C' | '\x0E'..='\x1F' | '\u{FFFE}' | '\u{FFFF}')
}

/// An attribute value. Characters XML doesn't allow are left out: one of them (from a
/// damaged tag, say) would make the whole file unreadable, and with it the tags of every file
/// in the folder.
fn escape(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\r' => out.push_str("&#13;"),
            '\n' => out.push_str("&#10;"),
            '\t' => out.push_str("&#9;"),
            c if !xml_char(c) => {}
            c => out.push(c),
        }
    }
    out
}

impl Metabase {
    /// Load (or start) the metabase of an image or file. Fails when an image is not an SACD,
    /// a DVD-Audio or a Blu-ray disc, or when the XML beside it belongs to another disc.
    pub fn open(path: &str) -> Result<Self> {
        let (kind, store_id, areas, bd_links) = if is_iso(path) {
            let id = Disc::identity(path)?;
            (id.kind, id.store_id.clone(), id.areas, id.bd_links.clone())
        } else {
            // The file's name as the XML holds it, without the characters `escape` leaves out,
            // so that its store is found again.
            (Kind::File, file_name(path).chars().filter(|c| xml_char(*c)).collect(), (0, 0), Vec::new())
        };
        let xml = xml_path(path);
        let mut mb = Metabase {
            path: xml.clone(),
            kind,
            store_id,
            version: "1.2".into(),
            items: Vec::new(),
            before: Vec::new(),
            after: Vec::new(),
            areas,
            bd_links,
        };
        // One that is there and can't be read, or looked for, is not to be written over.
        if crate::vfs::missing(&xml.to_string_lossy()).with_context(|| format!("look for {}", xml.display()))? {
            return Ok(mb);
        }
        let text = crate::vfs::read_to_string(&xml.to_string_lossy()).with_context(|| format!("read {}", xml.display()))?;
        let doc = roxmltree::Document::parse(&text).with_context(|| format!("read {}", xml.display()))?;
        if !doc.root_element().has_tag_name("root") {
            bail!("{} is another program's file", xml.display());
        }
        let mut found = false;
        for node in doc.root_element().children().filter(|n| n.is_element()) {
            let (id, ty) = (node.attribute("id").unwrap_or(""), node.attribute("type").unwrap_or(""));
            let ours = !found
                && node.has_tag_name("store")
                && match kind {
                    // A folder file: the store of this file.
                    Kind::File => ty == "FILE" && id == mb.store_id,
                    // An image's XML: its (only) store, which must be this disc's.
                    _ => true,
                };
            if !ours {
                let raw = text[node.range()].to_string();
                if found { mb.after.push(raw) } else { mb.before.push(raw) }
                continue;
            }
            if kind != Kind::File && (!id.eq_ignore_ascii_case(&mb.store_id) || ty != kind.type_name()) {
                bail!("{} belongs to another disc (store id {id}, this disc is {})", xml.display(), mb.store_id);
            }
            found = true;
            if let Some(v) = node.attribute("version") {
                mb.version = v.to_string();
            }
            mb.items = items(node, &text);
        }
        Ok(mb)
    }

    /// The XML track id of a barfoo disc track.
    fn track_id(&self, subtrack: u32) -> u32 {
        match self.kind {
            Kind::Sacd if subtrack > 1000 => (subtrack - 1000) + self.areas.0,
            _ => subtrack,
        }
    }

    /// The same track in the other area, when both areas hold the same tracks (the plugin's
    /// "linked tags": titles typed for the stereo track show on the multichannel one too).
    /// For a Blu-ray, the same chapter of the other streams and playlists holding the same songs.
    fn linked_ids(&self, id: u32) -> Vec<u32> {
        if matches!(self.kind, Kind::Bluray | Kind::Dvdv) {
            let (base, chapter) = (id - id % 100, id % 100);
            return self.bd_links.iter().find(|g| g.contains(&base)).into_iter().flatten().filter(|b| **b != base).map(|b| b + chapter).collect();
        }
        let (st, mc) = self.areas;
        (self.kind == Kind::Sacd && st > 0 && st == mc).then(|| if id <= st { id + st } else { id - st }).into_iter().collect()
    }

    fn entries(&self, id: u32) -> Option<&Vec<Entry>> {
        let id = id.to_string();
        self.items.iter().find_map(|i| match i {
            Item::Track { id: tid, entries, .. } if *tid == id => Some(entries),
            _ => None,
        })
    }

    fn entries_mut(&mut self, id: u32) -> &mut Vec<Entry> {
        let key = id.to_string();
        let at = self.items.iter().position(|i| matches!(i, Item::Track { id, .. } if *id == key));
        let at = at.unwrap_or_else(|| {
            self.items.push(Item::Track { id: key.clone(), entries: Vec::new(), extra: Vec::new() });
            self.items.len() - 1
        });
        match &mut self.items[at] {
            Item::Track { entries, .. } => entries,
            Item::Raw(_) => unreachable!(),
        }
    }

    /// A track's fields, with foobar2000 names ("album artist", "replaygain_track_gain"...).
    pub fn fields(&self, subtrack: u32) -> Fields {
        let mut f = Fields::new();
        for e in self.entries(self.track_id(subtrack)).into_iter().flatten() {
            let name = field_name(&e.name);
            let value = if e.tag == "meta" {
                e.value.split(';').map(str::trim).filter(|v| !v.is_empty()).collect::<Vec<_>>().join("; ")
            } else {
                e.value.trim().to_string()
            };
            if !value.is_empty() {
                f.insert(name, value);
            }
        }
        f
    }

    /// Apply changes (an empty value removes the field) to a track.
    pub fn set(&mut self, subtrack: u32, changes: &Fields) {
        let id = self.track_id(subtrack);
        let linked = self.linked_ids(id);
        for (field, value) in changes {
            let rg = field.starts_with("replaygain_");
            let targets: Vec<u32> = if rg { vec![id] } else { std::iter::once(id).chain(linked.iter().copied()).collect() };
            for target in targets {
                let entries = self.entries_mut(target);
                // Keep the spelling already in the file ("performer"), else upper case.
                let existing = entries.iter().find(|e| field_name(&e.name) == *field).map(|e| e.name.clone());
                entries.retain(|e| field_name(&e.name) != *field);
                if value.trim().is_empty() {
                    continue;
                }
                let (tag, name, value) = if rg {
                    ("replaygain", field.clone(), value.trim().to_string())
                } else {
                    let joined = value.split(';').map(str::trim).filter(|v| !v.is_empty()).collect::<Vec<_>>().join(";");
                    ("meta", existing.unwrap_or_else(|| meta_name(field)), joined)
                };
                entries.push(Entry { tag: tag.into(), name, value });
            }
        }
        // A track left with nothing goes, as in the plugin.
        self.items.retain(|i| !matches!(i, Item::Track { entries, extra, .. } if entries.is_empty() && extra.is_empty()));
    }

    pub fn save(&self) -> Result<()> {
        let mut x = format!("<?xml version=\"1.0\" encoding=\"utf-8\"?><!--{}--><root>", self.kind.comment());
        for raw in &self.before {
            x.push_str(raw);
        }
        // A file's store with nothing left in it goes (the folder file keeps the others').
        if self.kind != Kind::File || !self.items.is_empty() {
            x.push_str(&format!(
                "<store id=\"{}\" type=\"{}\" version=\"{}\">",
                escape(&self.store_id),
                self.kind.type_name(),
                escape(&self.version)
            ));
            for item in &self.items {
                match item {
                    Item::Raw(raw) => x.push_str(raw),
                    Item::Track { id, entries, extra } => {
                        x.push_str(&format!("<track id=\"{}\">", escape(id)));
                        // Tags first, then ReplayGain, as the plugin writes them.
                        for e in entries.iter().filter(|e| e.tag == "meta").chain(entries.iter().filter(|e| e.tag != "meta")) {
                            x.push_str(&format!("<{} name=\"{}\" value=\"{}\"/>", e.tag, escape(&e.name), escape(&e.value)));
                        }
                        for raw in extra {
                            x.push_str(raw);
                        }
                        x.push_str("</track>");
                    }
                }
            }
            x.push_str("</store>");
        }
        for raw in &self.after {
            x.push_str(raw);
        }
        x.push_str("</root>");
        if self.kind == Kind::File && self.items.is_empty() && self.before.is_empty() && self.after.is_empty() {
            // Nothing left for any file in the folder.
            return match std::fs::remove_file(&self.path) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e).with_context(|| format!("remove {}", self.path.display())),
                _ => Ok(()),
            };
        }
        // Written beside the original and swapped in once it is on the disk, so a failed write can't lose it.
        let tmp = self.path.with_extension(format!("xml.{}.barfoo-tmp", std::process::id()));
        let put = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            std::io::Write::write_all(&mut f, x.as_bytes())?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp, &self.path)
        };
        let done = put();
        STORES.forget(&self.path.to_string_lossy());
        done.inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("replace {}", self.path.display()))
    }

    /// Does the XML hold anything for this track?
    pub fn has(&self, subtrack: u32) -> bool {
        self.entries(self.track_id(subtrack)).is_some()
    }

    /// Put what the XML says over a track's playlist details.
    pub fn apply(&self, t: &mut Track) {
        // A file track's entry is complete: a field it lacks is empty.
        let complete = self.kind == Kind::File;
        if complete && !self.has(t.subtrack) {
            return;
        }
        let f = self.fields(t.subtrack);
        let get = |k: &str| f.get(k).cloned().or_else(|| complete.then(String::new));
        if let Some(v) = get("title") {
            t.title = v;
        }
        let artist = if complete { get("artist") } else { f.get("artist").or_else(|| f.get("album artist")).cloned() };
        if let Some(v) = artist {
            t.artist = v;
        }
        for (field, slot) in [
            ("album", &mut t.album),
            ("tracknumber", &mut t.track_no),
            ("date", &mut t.year),
            ("discnumber", &mut t.disc),
            ("album artist", &mut t.album_artist),
            ("genre", &mut t.genre),
            ("composer", &mut t.composer),
            ("comment", &mut t.comment),
            ("replaygain_track_gain", &mut t.track_gain),
            ("replaygain_track_peak", &mut t.track_peak),
            ("replaygain_album_gain", &mut t.album_gain),
            ("replaygain_album_peak", &mut t.album_peak),
        ] {
            if let Some(v) = get(field) {
                *slot = v;
            }
        }
    }
}

/// What kind of disc an image (or Blu-ray folder) is - "SACD", "DVDA", "DVDV" or "BD" - and, for an SACD,
/// how many tracks its stereo area has. None for anything else. Reads no XML.
#[cfg(feature = "gui")]
pub fn disc_kind(path: &str) -> Option<(&'static str, u32)> {
    if !is_iso(path) {
        return None;
    }
    let kind = if crate::bluray::is_folder_disc(path) { crate::dvd::Kind::Bluray } else { crate::dvd::kind(path).ok()? };
    Some(match kind {
        crate::dvd::Kind::Bluray => ("BD", 0),
        crate::dvd::Kind::Sacd => {
            let disc = crate::sacd::Image::open(path).and_then(|mut i| i.disc()).ok()?;
            ("SACD", disc.stereo.map_or(0, |a| a.tracks.len() as u32))
        }
        crate::dvd::Kind::Video => ("DVDV", 0),
        crate::dvd::Kind::Audio => ("DVDA", 0),
    })
}

/// The number a metabase XML uses for a disc track (as `Metabase::track_id` does).
#[cfg(feature = "gui")]
pub fn disc_track_id(kind: (&str, u32), subtrack: u32) -> u32 {
    if kind.0 == "SACD" && subtrack > 1000 { (subtrack - 1000) + kind.1 } else { subtrack }
}

/// A Blu-ray disc's store id (MD5 of its listed playlists' .mpls files, in order) and its
/// linked track-id bases: per group of playlists holding the same songs (as many, as long
/// within 2%), every listed stream of each.
fn bluray_identity(path: &str) -> Result<(String, Vec<Vec<u32>>)> {
    let disc = crate::bluray::open_disc(path)?;
    // Those of the longest playlists: files written before others were listed keep their disc.
    let mut playlists: Vec<u32> = disc.titles.iter().filter(|t| !t.parts).map(|t| t.playlist).collect();
    playlists.sort();
    let names: Vec<String> = playlists.iter().map(|p| format!("BDMV/PLAYLIST/{p:05}.mpls")).collect();
    let data = crate::bluray::read_files(path, &names)?;
    let id = hex_md5(&data.concat());
    let mut groups: Vec<(usize, f64, Vec<u32>)> = Vec::new();
    for t in &disc.titles {
        let bases = t
            .audio
            .iter()
            .enumerate()
            .filter(|(si, _)| *si <= 39)
            .map(|(si, _)| crate::bluray::subtrack(t.playlist, si, 0));
        // One that is listed for other parts of the clips has other songs than any before.
        let (songs, len) = (if t.parts { usize::MAX } else { t.songs().len() }, t.duration);
        match groups.iter_mut().find(|g| !t.parts && g.0 == songs && (g.1 - len).abs() <= g.1 * 0.02) {
            Some(g) => g.2.extend(bases),
            None => groups.push((songs, len, bases.collect())),
        }
    }
    Ok((id, groups.into_iter().map(|g| g.2).collect()))
}

/// foobar2000 field name of a metabase tag name.
pub fn field_name(name: &str) -> String {
    let n = name.to_lowercase();
    match n.as_str() {
        "albumartist" | "album_artist" => "album artist".into(),
        "year" => "date".into(),
        "tracktotal" => "totaltracks".into(),
        "disctotal" => "totaldiscs".into(),
        _ => n,
    }
}

/// The name a field is written under (foobar2000 writes tag names in upper case).
fn meta_name(field: &str) -> String {
    field.to_uppercase()
}

/// Every track of every version on a disc, as the disc itself describes them (see `Disc`).
pub fn disc_tracks(path: &str) -> Result<Vec<Track>> {
    Ok(Disc::tracks(path)?.to_vec())
}

/// What the disc itself says about a track (its text, track number and count): where a
/// track's tags start before anything is edited.
fn disc_fields(t: &Track) -> Fields {
    let mut f = Fields::new();
    let Ok(tracks) = Disc::tracks(&t.path) else { return f };
    // Tracks in this track's part of the disc (SACD area, DVD-Audio title, Blu-ray stream).
    let total = tracks.iter().filter(|d| crate::sort::disc_part(d) == crate::sort::disc_part(t)).count();
    let Some(d) = tracks.iter().find(|d| d.subtrack == t.subtrack) else { return f };
    // "Track 3" / "Title 1.2 Track 3" are barfoo's stand-ins for a disc without text, not titles.
    let placeholder = d.title == format!("Track {}", d.track_no) || (d.title.starts_with("Title ") && d.title.contains(" Track "));
    for (k, v) in [("title", &d.title), ("artist", &d.artist), ("album", &d.album), ("date", &d.year), ("tracknumber", &d.track_no)] {
        if k == "title" && placeholder {
            continue;
        }
        if !v.is_empty() {
            f.insert(k.into(), v.clone());
        }
    }
    if !d.artist.is_empty() && Disc::identity(&t.path).is_ok_and(|i| i.kind == Kind::Sacd) {
        f.insert("performer".into(), d.artist.clone());
    }
    f.insert("totaltracks".into(), total.to_string());
    f
}

/// What a file track's playlist entry says (from the file's tags or its cue sheet): where its
/// tags start before anything is edited.
fn track_fields(t: &Track) -> Fields {
    let mut f = Fields::new();
    // "Track 3" is barfoo's stand-in for a cue track without a title.
    let placeholder = t.subtrack > 0 && t.title == format!("Track {}", t.subtrack);
    for (k, v) in [
        ("title", &t.title),
        ("artist", &t.artist),
        ("album", &t.album),
        ("tracknumber", &t.track_no),
        ("date", &t.year),
        ("discnumber", &t.disc),
        ("album artist", &t.album_artist),
        ("genre", &t.genre),
        ("composer", &t.composer),
        ("comment", &t.comment),
        ("replaygain_track_gain", &t.track_gain),
        ("replaygain_track_peak", &t.track_peak),
        ("replaygain_album_gain", &t.album_gain),
        ("replaygain_album_peak", &t.album_peak),
    ] {
        if !v.is_empty() && !(k == "title" && placeholder) {
            f.insert(k.into(), v.clone());
        }
    }
    f
}

/// Where a track's tags start before the XML has anything for it.
fn base_fields(t: &Track) -> Fields {
    if is_iso(&t.path) { return disc_fields(t); }
    let mut fields = track_fields(t);
    // The playlist omits totals and custom ID3 fields. Keep those in Properties,
    // conversions and the first XML edit, without replacing cue-sheet tags.
    if t.subtrack == 0 {
        if let Ok(tags) = crate::tags::read(&t.path) {
            fields.extend(tags);
        }
    }
    fields
}

/// A track's fields: the disc's or file's own values, with the XML's on top (a file track's
/// entry, once it has one, on its own).
pub fn read(t: &Track) -> Result<Fields> {
    let mb = Metabase::open(&t.path)?;
    if mb.kind == Kind::File && mb.has(t.subtrack) {
        return Ok(mb.fields(t.subtrack));
    }
    let mut f = base_fields(t);
    f.extend(mb.fields(t.subtrack));
    Ok(f)
}

/// Held from reading an XML until it is written: a folder's file has the tags of all its music, and two edits at once would each
/// put back what the other changed.
static EDITING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn editing() -> std::sync::MutexGuard<'static, ()> {
    EDITING.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn write(t: &Track, changes: &Fields) -> Result<()> {
    if changes.is_empty() {
        return Ok(());
    }
    let _held = editing();
    let mut mb = Metabase::open(&t.path)?;
    // A track's first edit stores everything the disc or file says too, so the XML is
    // complete (as foobar2000's plugin writes it); later edits change only what was edited.
    let mut all = if mb.has(t.subtrack) { Fields::new() } else { base_fields(t) };
    all.extend(changes.iter().map(|(k, v)| (k.clone(), v.clone())));
    mb.set(t.subtrack, &all);
    mb.save()
}

/// Is this XML the one of the disc at `path`?
pub fn belongs(xml: &Path, path: &str) -> bool {
    let Ok(text) = crate::vfs::read_to_string(&xml.to_string_lossy()) else { return false };
    let Ok(doc) = roxmltree::Document::parse(&text) else { return false };
    let id = store_id(path);
    doc.root_element().children().find(|n| n.has_tag_name("store")).is_some_and(|n| id.is_some_and(|id| n.attribute("id").is_some_and(|a| a.eq_ignore_ascii_case(&id))))
}

/// The id a disc's XML carries. None when the image can't be read.
pub fn store_id(path: &str) -> Option<String> {
    is_iso(path).then(|| Disc::identity(path).ok()).flatten().map(|id| id.store_id.clone())
}

/// A file whose tags are kept in barfoo.xml was moved, renamed or (`copied`) copied from `from`
/// to `to`: its store goes along, under its new name in its new folder's barfoo.xml, and
/// unless it was copied leaves the old one.
pub fn follow(from: &str, to: &str, copied: bool) -> Result<()> {
    if !sidecar(from) || !sidecar(to) {
        return Ok(());
    }
    let _held = editing();
    let old = Metabase::open(from)?;
    if old.items.is_empty() {
        return Ok(());
    }
    let mut new = Metabase::open(to)?;
    // The same file under another spelling of its folder: its tags are where they belong.
    if old.store_id == new.store_id && old.path.canonicalize().is_ok_and(|a| new.path.canonicalize().is_ok_and(|b| a == b)) {
        return Ok(());
    }
    new.version = old.version;
    new.items = old.items;
    new.save()?;
    if !copied {
        // Read again: within one folder the file now holds the new store as well.
        let mut old = Metabase::open(from)?;
        old.items.clear();
        old.save()?;
    }
    Ok(())
}

/// Remove what barfoo.xml holds for a file that another has replaced.
pub fn forget(path: &str) -> Result<()> {
    if !sidecar(path) || !xml_path(path).exists() {
        return Ok(());
    }
    let mut mb = Metabase::open(path)?;
    if !mb.items.is_empty() {
        mb.items.clear();
        mb.save()?;
    }
    Ok(())
}

/// The metabase of an image or file, when there is an XML for it.
pub fn load(path: &str) -> Option<Metabase> {
    if !crate::vfs::exists(&xml_path(path).to_string_lossy()) {
        return None;
    }
    Metabase::open(path).ok()
}

/// Put what the XML says over what the disc or file says, for the playlist columns.
pub fn overlay(path: &str, tracks: &mut [Track]) {
    if let Some(mb) = beside(path).or_else(|| load(path)) {
        tracks.iter_mut().for_each(|t| mb.apply(t));
    }
}

/// As `load`, but only to be looked at, as the other files' stores are missing: a folder's XML is read once for all of its files. None for
/// discs, and where nothing tells whether the XML is still the same.
fn beside(path: &str) -> Option<Metabase> {
    let xml = xml_path(path);
    let name = xml.to_string_lossy();
    if !sidecar(path) || crate::vfs::stamp(&name)?.1.is_none() {
        return None;
    }
    let read = || -> Result<(Arc<Stores>, bool)> {
        let text = crate::vfs::read_to_string(&name)?;
        let doc = roxmltree::Document::parse(&text)?;
        if !doc.root_element().has_tag_name("root") {
            bail!("another program's file");
        }
        let mut stores = Stores::new();
        for node in doc.root_element().children().filter(|n| n.has_tag_name("store") && n.attribute("type") == Some("FILE")) {
            stores.entry(node.attribute("id").unwrap_or("").to_string()).or_insert_with(|| items(node, &text));
        }
        Ok((Arc::new(stores), true))
    };
    let stores = STORES.get(&name, &name, read).ok()?;
    let store_id: String = file_name(path).chars().filter(|c| xml_char(*c)).collect();
    let items = stores.get(&store_id).cloned().unwrap_or_default();
    let (before, after, bd_links) = (Vec::new(), Vec::new(), Vec::new());
    Some(Metabase { path: xml.clone(), kind: Kind::File, store_id, version: "1.2".into(), items, before, after, areas: (0, 0), bd_links })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disc_is_read_once_until_it_changes() {
        let p = std::env::temp_dir().join(format!("barfoo-disc-{}.iso", std::process::id()));
        let path = p.to_string_lossy().into_owned();
        std::fs::write(&p, b"one").unwrap();
        let reads = std::cell::Cell::new(0);
        let read = |ok: bool| {
            Disc::get(&Disc::of(&path).unwrap().tracks, || {
                reads.set(reads.get() + 1);
                if ok { Ok(Vec::new()) } else { bail!("not now") }
            })
        };
        assert!(read(false).is_err());
        assert!(read(true).is_ok(), "a failure isn't kept");
        assert!(read(true).is_ok());
        assert_eq!(reads.get(), 2);
        std::fs::write(&p, b"another").unwrap();
        assert!(read(true).is_ok());
        assert_eq!(reads.get(), 3);
        std::fs::remove_file(&p).unwrap();
        assert!(Disc::of(&path).is_err());
    }

    /// A folder's barfoo.xml is read once for all of its files, until barfoo writes it or its size or date is another.
    #[test]
    fn a_folder_is_read_once_until_it_changes() {
        let dir = crate::testing::Folder::new("metabase-once");
        let track = |name: &str| Track { path: dir.join(name).to_string_lossy().into_owned(), ..Default::default() };
        let title = |t: &str| Fields::from([("title".to_string(), t.to_string())]);
        let shown = |name: &str| {
            let mut t = [track(name)];
            overlay(&track(name).path, &mut t);
            t[0].title.clone()
        };
        write(&track("a.dts"), &title("One")).unwrap();
        write(&track("b.dts"), &title("Two")).unwrap();
        assert_eq!([shown("a.dts"), shown("b.dts"), shown("c.dts")], ["One", "Two", ""]);
        let xml = dir.join("barfoo.xml");
        let (text, when) = (std::fs::read_to_string(&xml).unwrap(), std::fs::metadata(&xml).unwrap().modified().unwrap());
        std::fs::write(&xml, text.replace("One", "Six")).unwrap();
        std::fs::File::options().write(true).open(&xml).unwrap().set_modified(when).unwrap();
        assert_eq!(shown("a.dts"), "One");
        write(&track("b.dts"), &title("Ten")).unwrap();
        assert_eq!([shown("a.dts"), shown("b.dts")], ["Six", "Ten"]);
    }

    /// Edits of files in one folder at the same time all arrive in its barfoo.xml.
    #[test]
    fn edits_at_once() {
        let dir = crate::testing::Folder::new("metabase-both");
        let track = |n: usize| Track { path: dir.join(format!("{n}.dts")).to_string_lossy().into_owned(), ..Default::default() };
        std::thread::scope(|s| {
            for part in 0..2 {
                s.spawn(move || (0..60).for_each(|n| write(&track(part * 60 + n), &Fields::from([("title".to_string(), format!("Song {n}"))])).unwrap()));
            }
        });
        for n in 0..120 {
            assert_eq!(read(&track(n)).unwrap()["title"], format!("Song {}", n % 60));
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "nothing left behind");
    }

    /// An XML that can't be read for the moment isn't taken for one that isn't there.
    #[test]
    fn an_xml_out_of_reach_is_not_replaced() {
        let dir = crate::testing::Folder::new("metabase-reach");
        // A folder in its place can't be read as a file.
        std::fs::create_dir_all(dir.join("barfoo.xml")).unwrap();
        let track = Track { path: dir.join("a.dts").to_string_lossy().into_owned(), ..Default::default() };
        let title = Fields::from([("title".to_string(), "x".to_string())]);
        assert!(write(&track, &title).is_err());
        assert!(dir.join("barfoo.xml").is_dir());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "nothing left behind");
        // Where not even the folder is found, nothing can be said of the file.
        let gone = dir.join("no").join("such").join("barfoo.xml");
        assert_eq!(crate::vfs::missing(&gone.to_string_lossy()).is_err(), cfg!(windows));
        assert_eq!(Metabase::open(&gone.with_file_name("a.dts").to_string_lossy()).is_err(), cfg!(windows));
        assert!(crate::vfs::missing(&dir.join("b.xml").to_string_lossy()).unwrap());
    }

    /// Totals and fields of a file's own that the playlist doesn't have are there before and after the first edit.
    #[test]
    fn a_files_own_tags_stay_with_the_first_edit() {
        crate::avcodec::init();
        let dir = crate::testing::Folder::new("metabase-own");
        for name in ["a.aiff", "a.tta", "a.mka"] {
            let path = dir.join(name);
            let made = crate::config::tool("ffmpeg")
                .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=duration=0.2", "-write_id3v2", "1"])
                .args(["-metadata", "title=Song", "-metadata", "track=3/12", "-metadata", "MOOD=calm"])
                .args(if name == "a.mka" { &["-c:a", "flac"][..] } else { &[] })
                .arg(&path).status();
            if !made.is_ok_and(|s| s.success()) {
                eprintln!("{name} can't be made here: not tested");
                continue;
            }
            let track = crate::decode::probe_file(&path.to_string_lossy()).unwrap().remove(0);
            for genre in [None, Some("Jazz")] {
                if let Some(g) = genre {
                    write(&track, &Fields::from([("genre".to_string(), g.to_string())])).unwrap();
                }
                let f = read(&track).unwrap();
                let get = |k: &str| f.get(k).map(String::as_str);
                assert_eq!([get("title"), get("tracknumber"), get("totaltracks"), get("mood"), get("genre")], [Some("Song"), Some("3"), Some("12"), Some("calm"), genre], "{name}");
            }
        }
    }

    #[test]
    fn control_characters_left_out() {
        let dir = crate::testing::Folder::new("metabase-controls");
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let track = |name: &str, title: &str| Track { path: path(name), title: title.into(), ..Default::default() };
        let genre = |g: &str| Fields::from([("genre".to_string(), g.to_string())]);
        let tags = |name: &str| {
            let f = load(&path(name)).expect("barfoo.xml reads").fields(0);
            (f.get("title").cloned(), f.get("genre").cloned())
        };
        let want = |title: &str, genre: &str| (Some(title.to_string()), Some(genre.to_string()));
        // Another file's tags in the folder's barfoo.xml.
        write(&track("one.dts", "One"), &genre("Jazz")).unwrap();
        // A damaged title, copied in on the first edit, and a damaged value typed in.
        write(&track("two.dts", "T\x01wo\u{FFFF}"), &genre("Ro\x1Fck")).unwrap();
        // A file whose name holds a control character, edited twice.
        write(&track("th\x02ree.dts", "Three"), &genre("Pop")).unwrap();
        write(&track("th\x02ree.dts", "Three"), &genre("Folk")).unwrap();
        assert_eq!(tags("one.dts"), want("One", "Jazz"));
        assert_eq!(tags("two.dts"), want("Two", "Rock"));
        assert_eq!(tags("th\x02ree.dts"), want("Three", "Folk"));
        let xml = std::fs::read_to_string(dir.join("barfoo.xml")).unwrap();
        assert_eq!(xml.matches("<store ").count(), 3, "one store for each file: {xml}");
    }
}
