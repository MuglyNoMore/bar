//! Reading and writing tags, with foobar2000's field names (`artist`, `album artist`,
//! `tracknumber`, `totaltracks`, ...) as the common vocabulary. barfoo changes all kinds itself: FLAC's blocks
//! (`flac::metadata_edit`), ID3v2 (`id3`), WavPack's APEv2 (`ape`), comments in Ogg (`ogg`) and MP4's atoms (`mp4`). What an
//! edit isn't about stays byte for byte, understood or not.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::demux::{self, Picture, Want};
use crate::flac::format::BLOCK_PICTURE;
use crate::flac::metadata_edit::{fits_in_place, write_copy, write_in_place, Metadata, Padding};
use crate::titlefmt::Fields;
use crate::track::Track;
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

mod ape;
mod edit;
mod id3;
mod mp4;
mod ogg;
pub(crate) use edit::{beside, hold, replace};
pub(crate) use id3::{new_id3v2, silence};
pub(crate) use mp4::new_ilst;

/// Shown in the Properties dialog in this order, even when empty (as foobar2000 does).
pub const STANDARD: &[(&str, &str)] = &[
    ("Artist Name", "artist"),
    ("Track Title", "title"),
    ("Album Title", "album"),
    ("Date", "date"),
    ("Genre", "genre"),
    ("Composer", "composer"),
    ("Performer", "performer"),
    ("Album Artist", "album artist"),
    ("Track Number", "tracknumber"),
    ("Total Tracks", "totaltracks"),
    ("Disc Number", "discnumber"),
    ("Total Discs", "totaldiscs"),
    ("Comment", "comment"),
];

/// Container bookkeeping that FFmpeg reports as tags but nobody edits.
const NOT_TAGS: &[&str] = &[
    "encoder", "major_brand", "minor_version", "compatible_brands", "handler_name", "vendor_id", "creation_time",
    "duration", "vendor", "itunsmpb", "itunnorm", "itunes_cddb_1", "waveformatextensible_channel_mask", "language",
    "tlen",
];

/// Number and total, which most formats keep in one tag.
const PAIRS: [(&str, &str); 2] = [("tracknumber", "totaltracks"), ("discnumber", "totaldiscs")];

/// Text that should be UTF-8; if it isn't, it is taken for Latin-1.
pub(crate) fn latin_or_utf8(b: &[u8]) -> String {
    std::str::from_utf8(b).map_or_else(|_| b.iter().map(|&b| char::from(b)).collect(), str::to_string)
}

/// The foobar2000 field name for a tag key as FFmpeg reports it.
pub fn field_name(key: &str) -> String {
    let k = key.to_lowercase();
    match k.as_str() {
        "album_artist" | "albumartist" | "album artist" => "album artist",
        "year" => "date",
        "track" => "tracknumber",
        "tracktotal" | "totaltracks" => "totaltracks",
        "disc" => "discnumber",
        "disctotal" | "totaldiscs" => "totaldiscs",
        // FFmpeg's name for it. In files it is DISCSUBTITLE.
        "disc_subtitle" => "discsubtitle",
        // An ID3v2 comment without a description, with its language.
        _ if k.strip_prefix("comment-").is_some_and(|l| l.len() == 3 && !l.contains('-')) => "comment",
        _ => return k,
    }
    .to_string()
}

/// Can this track's tags be edited? Files of the formats below, and the tracks whose tags go
/// into a metabase XML (disc-image tracks, and files barfoo can't write tags into).
pub fn taggable(t: &Track) -> bool {
    writable(t) || crate::metabase::handles(t)
}

/// A track's tags: from the file, or for a metabase track from its XML.
pub fn read_t(t: &Track) -> Result<Fields> {
    if crate::metabase::handles(t) {
        crate::metabase::read(t)
    } else {
        read(&t.path)
    }
}

/// Write tag changes for a track (file or metabase).
pub fn write_t(t: &Track, current: &Fields, changes: &Fields) -> Result<()> {
    if crate::metabase::handles(t) {
        crate::metabase::write(t, changes)
    } else {
        write(&t.path, current, changes)
    }
}

/// Can barfoo change this file itself (tags in the file, optimising, pictures)?
pub fn writable(t: &Track) -> bool {
    t.subtrack == 0 && writes_into(&t.path)
}

/// Formats whose files barfoo writes tags into.
pub fn writes_into(path: &str) -> bool {
    matches!(ext(path).as_str(), "flac" | "mp3" | "m4a" | "mp4" | "wv" | "ogg" | "oga" | "opus")
}

pub fn ext(path: &str) -> String {
    Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// All tags of a file, by field name. "3/12" track and disc numbers are split into
/// number and total.
pub fn read(path: &str) -> Result<Fields> {
    read_fields(path, false).map(|(f, _)| f)
}

/// A FLAC file's details and tags, read by barfoo itself; None for any other file.
fn flac_info(path: &str, pictures: bool) -> Result<Option<crate::flacsrc::Info>> {
    if crate::flacsrc::is_flac(path) { crate::flacsrc::info(path, pictures) } else { Ok(None) }
}

/// A file's tags and how many pictures are embedded in it, from one opening of the file.
pub fn read_with_pictures(path: &str) -> Result<(Fields, usize)> {
    read_fields(path, true)
}

fn read_fields(path: &str, count_pictures: bool) -> Result<(Fields, usize)> {
    let (pairs, pictures) = if let Some(i) = flac_info(path, count_pictures)? {
        (i.tags, i.pictures.len())
    } else if let Some(t) = wavpack_tag(path, count_pictures) {
        (ape_text(&t, true), t.items.iter().filter(|i| i.as_picture().is_some()).count())
    } else if let Some(p) = crate::pcm::Reader::probe(path) {
        (p.tags, 0)
    } else if let Some(d) = native_tags(path, count_pictures) {
        (d.text, d.pictures.len())
    } else {
        let file = demux::open(path, Want::Tags).with_context(|| format!("read the tags of {path}"))?;
        // Those of the file come before those of the stream.
        (file.info().tags.iter().chain(&file.stream().tags).cloned().collect(), file.info().picture_count)
    };
    Ok((named(&pairs), pictures))
}

/// The fields of what a file says, in its order: the first that isn't empty counts.
fn named(pairs: &[(String, String)]) -> Fields {
    let mut f = Fields::new();
    for (k, v) in pairs {
        let name = field_name(k);
        // An ID3v2 comment holds iTunes' count of silence.
        let counts = name.strip_prefix("comment-").is_some_and(|n| n.starts_with("itunsmpb"));
        if counts || NOT_TAGS.contains(&name.as_str()) || v.trim().is_empty() {
            continue;
        }
        let v = v.trim().to_string();
        match name.as_str() {
            "tracknumber" | "discnumber" => {
                let (n, total) = v.split_once('/').map(|(a, b)| (a.trim(), b.trim())).unwrap_or((&v, ""));
                f.entry(name.clone()).or_insert_with(|| n.to_string());
                if !total.is_empty() {
                    let key = if name == "tracknumber" { "totaltracks" } else { "totaldiscs" };
                    f.entry(key.into()).or_insert_with(|| total.to_string());
                }
            }
            _ => {
                // FFmpeg joins repeated Vorbis comments with ';'; show them as foobar2000 does.
                let v = if MULTI.contains(&name.as_str()) {
                    v.split(';').map(str::trim).filter(|x| !x.is_empty()).collect::<Vec<_>>().join("; ")
                } else {
                    v
                };
                f.entry(name).or_insert(v);
            }
        }
    }
    f
}

/// Tags for naming and for a converted file: the file's own tags when it has them, else
/// what the playlist knows (disc-image and cue-sheet tracks), plus technical fields.
pub fn fields(t: &Track) -> Fields {
    let mut f = if crate::metabase::handles(t) {
        crate::metabase::read(t).unwrap_or_default()
    } else if t.subtrack == 0 && !t.path.to_lowercase().ends_with(".cue") {
        read(&t.path).unwrap_or_default()
    } else {
        // One of a cue sheet: what its file says of the whole album.
        let album = [("replaygain_album_gain", &t.album_gain), ("replaygain_album_peak", &t.album_peak)];
        let whole = [("album artist", &t.album_artist), ("discnumber", &t.disc), ("genre", &t.genre), ("composer", &t.composer)];
        whole.into_iter().chain(album).filter(|(_, v)| !v.is_empty()).map(|(k, v)| (k.to_string(), v.clone())).collect()
    };
    for (k, v) in [("title", &t.title), ("artist", &t.artist), ("album", &t.album), ("tracknumber", &t.track_no), ("date", &t.year)] {
        if !v.is_empty() {
            f.entry(k.into()).or_insert_with(|| v.clone());
        }
    }
    let p = Path::new(&t.path);
    f.insert("filename".into(), p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    f.insert("filename_ext".into(), p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    f.insert("codec".into(), t.codec.to_uppercase());
    f.insert("samplerate".into(), t.rate.to_string());
    f.insert("bitspersample".into(), t.bits.to_string());
    f.insert("channels".into(), t.channels.to_string());
    if t.subtrack > 0 {
        f.insert("subsong".into(), t.subtrack.to_string());
    }
    f
}

/// Technical fields added by `fields`, which are not tags and are never written.
pub const TECHNICAL: &[&str] = &["filename", "filename_ext", "codec", "samplerate", "bitspersample", "channels", "subsong"];

/// The tags of `f` worth writing to another file.
pub fn writable_fields(f: &Fields) -> impl Iterator<Item = (&String, &String)> {
    f.iter().filter(|(k, v)| !TECHNICAL.contains(&k.as_str()) && !v.is_empty())
}

/// Vorbis comment name for a field (FLAC, Ogg).
pub fn vorbis_key(field: &str) -> String {
    match field {
        "album artist" => "ALBUMARTIST".into(),
        _ => field.to_uppercase().replace(' ', "_"),
    }
}

/// Whether a Vorbis comment can hold a field: its name is ASCII there.
pub fn fits_vorbis(field: &str, value: &str) -> bool {
    !field.contains('=') && crate::flac::tag_is_legal(&format!("{}={value}", vorbis_key(field)))
}

/// Whether an APEv2 tag can: some names are forbidden there, as those of a single letter.
pub fn fits_ape(field: &str) -> bool {
    ape::Item::text(&ape_key(field), "").is_ok()
}

/// APEv2 item name for a field (WavPack).
pub fn ape_key(field: &str) -> String {
    match field {
        "date" => "Year".into(),
        "tracknumber" => "Track".into(),
        "discnumber" => "Disc".into(),
        "album artist" => "Album Artist".into(),
        _ => {
            let mut c = field.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
        }
    }
}

/// FFmpeg's generic metadata keys for `f`, with track and disc totals folded in as "n/total".
pub fn ffmpeg_pairs(f: &Fields) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (k, v) in f {
        if TECHNICAL.contains(&k.as_str()) {
            continue;
        }
        let key = match k.as_str() {
            "totaltracks" | "totaldiscs" => continue,
            "album artist" => "album_artist".to_string(),
            "tracknumber" => "track".to_string(),
            "discnumber" => "disc".to_string(),
            _ => k.clone(),
        };
        let total = match k.as_str() {
            "tracknumber" => f.get("totaltracks"),
            "discnumber" => f.get("totaldiscs"),
            _ => None,
        };
        let value = match total.filter(|t| !t.is_empty() && !v.is_empty()) {
            Some(t) => format!("{v}/{t}"),
            None => v.clone(),
        };
        out.push((key, value));
    }
    // A total without its number has a name of its own.
    for (number, total) in PAIRS {
        if let Some(t) = f.get(total).filter(|t| !t.is_empty() && f.get(number).is_none_or(String::is_empty)) {
            out.push((total.into(), t.clone()));
        }
    }
    out
}

/// Write `changes` (field → new value; empty removes the field) to a file. `current` is the
/// file's tags as read, needed to keep track/disc numbers and totals together.
pub fn write(path: &str, current: &Fields, changes: &Fields) -> Result<()> {
    if changes.is_empty() {
        return Ok(());
    }
    edit::check(changes)?;
    match ext(path).as_str() {
        "flac" => write_flac(path, changes),
        "wv" => write_wavpack(path, current, changes),
        "mp3" => id3::edit(path, current, id3::Task::Change(changes)),
        "m4a" | "mp4" => mp4::edit(path, current, mp4::Task::Change(changes)),
        "ogg" | "oga" | "opus" => ogg::edit(path, Some(changes), true),
        e => bail!("cannot write tags to .{e} files"),
    }
}

/// What `changes` means for these Vorbis comments: the names of those to remove, then the comments to add. Every spelling of a field goes, and the
/// new comment has the name that the field had.
fn comment_changes(there: &[Vec<u8>], changes: &Fields) -> (Vec<String>, Vec<(String, String)>) {
    let there: Vec<(String, String, String)> = there.iter().filter_map(|c| {
        let at = c.iter().position(|&b| b == b'=')?;
        let name = latin_or_utf8(&c[..at]);
        // FFmpeg writes a comment as DESCRIPTION, and either is read back as the comment.
        let field = if name.eq_ignore_ascii_case("description") { "comment".into() } else { field_name(&name) };
        Some((field, name, latin_or_utf8(&c[at + 1..])))
    }).collect();
    let mut changes = changes.clone();
    for (number, total) in PAIRS {
        if !changes.contains_key(number) && !changes.contains_key(total) {
            continue;
        }
        // "3/12" becomes two comments, and the half that isn't changed stays.
        let halves = there.iter().filter(|(f, ..)| f == number).find_map(|(.., v)| v.split_once('/'));
        if let Some((n, t)) = halves {
            let own = there.iter().find(|(f, ..)| f == total || f == number).filter(|(f, ..)| f == total);
            changes.entry(number.into()).or_insert_with(|| n.trim().into());
            changes.entry(total.into()).or_insert_with(|| own.map_or(t, |(.., v)| v).trim().into());
        }
    }
    let (mut remove, mut add) = (Vec::new(), Vec::new());
    for (field, value) in &changes {
        let names: Vec<&String> = there.iter().filter(|(f, ..)| f == field).map(|(_, n, _)| n).collect();
        let usual = vorbis_key(field);
        let name = names.iter().find(|n| n.eq_ignore_ascii_case(&usual)).or(names.first()).map_or(&usual, |n| *n).clone();
        add.extend(split_values(field, value).into_iter().map(|v| (name.clone(), v.to_string())));
        remove.extend(names.into_iter().cloned());
    }
    (remove, add)
}

/// Vorbis comments after an edit. All that it isn't about keep their bytes and their order, also those that aren't what they should be.
fn change_comments(mut all: Vec<Vec<u8>>, changes: &Fields) -> Result<Vec<Vec<u8>>> {
    let (remove, add) = comment_changes(&all, changes);
    all.retain(|c| {
        let name = c.iter().position(|&b| b == b'=').map(|n| latin_or_utf8(&c[..n]));
        !name.is_some_and(|n| remove.contains(&n))
    });
    for (name, value) in add {
        ensure!(name.bytes().all(|b| (0x20..0x7e).contains(&b) && b != b'='), "a comment can't be called {name}");
        all.push(format!("{name}={value}").into());
    }
    Ok(all)
}

fn write_flac(path: &str, changes: &Fields) -> Result<()> {
    edit_flac(path, Padding::Use, |m| {
        let (remove, add) = comment_changes(&m.comments()?, changes);
        let remove: Vec<&str> = remove.iter().map(String::as_str).collect();
        let add: Vec<(&str, &str)> = add.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        Ok(m.replace_tags(&remove, &add)?)
    })
}

/// Change a FLAC file's metadata, keeping its time of change. The audio stays where it is when
/// the padding can take up the difference in size; otherwise a new copy replaces the file.
fn edit_flac(path: &str, padding: Padding, edit: impl FnOnce(&mut Metadata) -> Result<()>) -> Result<()> {
    // The file itself: replacing a link would leave the music behind it as it was.
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
    let _held = hold(&real);
    // The file's date is kept, so what is remembered of it could look current.
    crate::filecache::forget(path);
    let mut file = std::fs::OpenOptions::new().read(true).write(true).open(&real).with_context(|| format!("open {path} for writing"))?;
    let before = file.metadata()?;
    let keep_time = |f: &std::fs::File| {
        if let Ok(t) = before.modified() {
            let _ = f.set_modified(t);
        }
    };
    let mut meta = Metadata::read(&mut file).with_context(|| format!("read the metadata of {path}"))?;
    edit(&mut meta)?;
    if fits_in_place(&meta, padding) {
        write_in_place(&mut file, &meta, padding, |f| f.sync_all()).with_context(|| format!("write the metadata of {path}"))?;
        keep_time(&file);
        return Ok(());
    }
    let tmp = beside(&real, "tmp");
    let copy = || -> Result<()> {
        let mut out = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        write_copy(&mut file, &meta, padding, &mut out)?;
        let out = out.into_inner().map_err(|e| e.into_error())?;
        let _ = out.set_permissions(before.permissions());
        keep_time(&out);
        // On the disk before it takes the original's place.
        out.sync_all()?;
        drop(out);
        // Windows won't replace a file that is still open.
        drop(file);
        Ok(std::fs::rename(&tmp, &real)?)
    };
    copy().inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("replace {path}"))
}

/// Fields that hold several values, typed as "a; b" (foobar2000's default list).
const MULTI: &[&str] = &["artist", "album artist", "producer", "composer", "performer", "genre", "style"];

/// Whether the field that a tag of this name is can have several values.
pub(crate) fn several(key: &str) -> bool {
    MULTI.contains(&field_name(key).as_str())
}

/// Puts further values behind a field's, "a; b", each only once.
pub(crate) fn join(all: &mut String, more: &str) {
    for v in more.split(';').map(str::trim).filter(|v| !v.is_empty()) {
        if all.len() < 8192 && !all.split(';').any(|a| a.trim() == v) {
            if !all.is_empty() {
                all.push_str("; ");
            }
            all.push_str(v);
        }
    }
}

/// Each value by itself; none for an empty text.
pub(crate) fn split_values<'a>(field: &str, value: &'a str) -> Vec<&'a str> {
    if value.is_empty() {
        return vec![];
    }
    if MULTI.contains(&field) {
        value.split(';').map(str::trim).filter(|v| !v.is_empty()).collect()
    } else {
        vec![value]
    }
}

/// Track/disc number and total are one tag in most formats: add the unchanged half.
fn with_partners(current: &Fields, changes: &Fields) -> Fields {
    let mut merged = Fields::new();
    for (k, v) in changes {
        merged.insert(k.clone(), v.clone());
        let partner = match k.as_str() {
            "tracknumber" => "totaltracks",
            "totaltracks" => "tracknumber",
            "discnumber" => "totaldiscs",
            "totaldiscs" => "discnumber",
            _ => continue,
        };
        if !changes.contains_key(partner) {
            if let Some(v) = current.get(partner) {
                merged.insert(partner.into(), v.clone());
            }
        }
    }
    merged
}

/// Text under the names that containers use, for the playlist's probe and `read`.
pub(crate) struct TagInfo {
    pub text: Vec<(String, String)>,
    pictures: Vec<Picture>,
}

pub(crate) struct WavPackInfo {
    pub fmt: crate::decode::PcmFormat,
    pub duration: f64,
    tag: ape::Tag,
}

impl WavPackInfo {
    /// The playlist shows the first value. Properties and editing keep the full list.
    pub fn text(&self, all: bool) -> Vec<(String, String)> {
        ape_text(&self.tag, all)
    }
}

/// An APEv2 tag's text, and what only the ID3v1 tag behind it says.
fn ape_text(tag: &ape::Tag, all: bool) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = tag.items.iter().filter_map(|item| {
        let text = item.as_text()?;
        let key = item.key().to_lowercase();
        let field = field_name(&key);
        let value = if all && MULTI.contains(&field.as_str()) { text.replace('\0', ";") } else { text.split('\0').next()?.to_owned() };
        Some((container_name(field, key), value))
    }).collect();
    out.extend(tag.more().into_iter().map(|(k, v)| (k.to_string(), v)));
    out
}

/// The playlist's probe expects the containers' names for track, disc and album artist.
fn container_name(field: String, key: String) -> String {
    match field.as_str() {
        "tracknumber" => "track".into(),
        "discnumber" => "disc".into(),
        "album artist" => "album_artist".into(),
        _ => key,
    }
}

pub(crate) fn dsd_info(path: &str, pictures: bool) -> Option<(crate::dsdfile::Reader, TagInfo)> {
    let (reader, bytes) = crate::dsdfile::Reader::probe(path)?;
    // A damaged tag says less, or nothing: the sound is there all the same.
    let tags = id3::read(&mut std::io::BufReader::new(std::io::Cursor::new(&bytes)), pictures).map(|(tags, _)| tags).unwrap_or_default();
    Some((reader, id3_info(&tags)))
}

fn native_tags(path: &str, pictures: bool) -> Option<TagInfo> {
    match ext(path).as_str() {
        "ogg" | "oga" | "opus" | "spx" => ogg::info(path, pictures).ok(),
        "mp3" => mp3_info(path, pictures),
        _ => dsd_info(path, pictures).map(|(_, tags)| tags),
    }
}

fn mp3_info(path: &str, pictures: bool) -> Option<TagInfo> {
    use std::io::BufRead;
    let mut file = std::io::BufReader::with_capacity(64 << 10, crate::vfs::File::open(path).ok()?);
    let head = file.fill_buf().ok()?;
    if !head.starts_with(b"ID3") && !crate::mp3fix::starts_with_frame(head) {
        return None;
    }
    let (tags, _) = id3::read(&mut file, pictures).ok()?;
    let mut info = id3_info(&tags);
    // The first non-empty value wins in read_fields, so ID3v2 takes precedence, and ID3v1 comes last.
    let ape = ape::Tag::look(&mut file, pictures).ok()?;
    info.text.extend(ape_text(&ape, true));
    if info.pictures.is_empty() {
        info.pictures.extend(ape_pictures(&ape));
    }
    Some(info)
}

fn id3_info(tags: &[id3::Tag]) -> TagInfo {
    let text = tags.iter().flat_map(id3::Tag::fields).map(|(field, value)| (container_name(field.clone(), field), value)).collect();
    TagInfo { text, pictures: tags.iter().flat_map(id3::Tag::pictures).collect() }
}

/// Use the same file for the audio header and the tags behind the audio. Playlist scans skip artwork.
pub(crate) fn wavpack_info(path: &str) -> Option<WavPackInfo> {
    if ext(path) != "wv" {
        return None;
    }
    let mut file = crate::vfs::File::open(path).ok()?;
    let (fmt, duration) = crate::wavpack::probe(&mut file)?;
    Some(WavPackInfo { fmt, duration, tag: ape::Tag::look(&mut file, false).ok()? })
}

fn wavpack_tag(path: &str, pictures: bool) -> Option<ape::Tag> {
    if ext(path) != "wv" {
        return None;
    }
    ape::Tag::look(&mut crate::vfs::File::open(path).ok()?, pictures).ok()
}

/// A WavPack file's text tags under containers' names.
pub fn wavpack_items(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let tag = ape::Tag::look(&mut crate::vfs::File::open(path)?, false).with_context(|| format!("read the tags of {path}"))?;
    Ok(ape_text(&tag, true).into_iter().collect())
}

/// WavPack keeps an APEv2 tag at the end of the file: only that is written, the audio before it stays where it is.
pub(crate) fn write_wavpack(path: &str, current: &Fields, changes: &Fields) -> Result<()> {
    let merged = with_partners(current, changes);
    let get = |k: &str| merged.get(k).filter(|v| !v.is_empty());
    ape::edit(path, |tag| {
        tag.outdate(merged.keys())?;
        for (field, value) in &merged {
            let value = match PAIRS.iter().find(|(n, t)| n == field || t == field) {
                Some((number, total)) if number == field => match (get(number), get(total)) {
                    (Some(n), Some(t)) => format!("{n}/{t}"),
                    _ => value.clone(),
                },
                // Part of the number; without one it has an item of its own.
                Some((number, _)) if get(number).is_some() => String::new(),
                _ => value.clone(),
            };
            // APEv2 separates several values with NUL.
            let values = split_values(field, &value).join("\0");
            let key = tag.name_of(field).filter(|_| !STANDARD.iter().any(|(_, f)| f == field)).unwrap_or_else(|| ape_key(field));
            tag.set(field, if values.is_empty() { None } else { Some(ape::Item::text(&key, &values)?) });
        }
        Ok(())
    })
}

/// Utilities > Optimize file layout: tags ahead of the audio with modest padding (FLAC and MP3, 4 KiB),
/// or with `minimize` no padding at all. MP4 gets its index moved to the front (faststart).
/// Ogg and WavPack have their tags written again either way.
pub fn optimize(path: &str, minimize: bool) -> Result<()> {
    match ext(path).as_str() {
        "flac" => {
            edit_flac(path, Padding::Exact(if minimize { 0 } else { 4096 }), |_| Ok(()))
        }
        "m4a" | "mp4" => mp4::edit(path, &Fields::new(), mp4::Task::Front),
        "mp3" => id3::edit(path, &Fields::new(), id3::Task::Room(if minimize { 0 } else { 4096 })),
        // The APEv2 tag sits after the audio and has no padding: saving it again tidies it.
        "wv" | "ogg" | "oga" | "opus" => rewrite(path),
        e => bail!("can't optimise .{e} files"),
    }
}

/// Utilities > Rewrite file tags: write the file's tags back out (FLAC Vorbis comments
/// re-serialised; MP3 as ID3v2.4 without ID3v1).
pub fn rewrite(path: &str) -> Result<()> {
    match ext(path).as_str() {
        // Every comment as stored, in its order: `read` leaves some out (the channel mask,
        // ENCODER...) and joins repeated ones.
        "flac" => edit_flac(path, Padding::Use, |m| {
            let comments = m.comments()?;
            Ok(m.set_comments(&comments)?)
        }),
        "m4a" | "mp4" => mp4::edit(path, &Fields::new(), mp4::Task::Change(&Fields::new())),
        "wv" => ape::edit(path, |_| Ok(())),
        "mp3" => id3::edit(path, &Fields::new(), id3::Task::Rewrite),
        "ogg" | "oga" | "opus" => ogg::edit(path, Some(&Fields::new()), true),
        e => bail!("can't rewrite tags of .{e} files"),
    }
}

/// Utilities > Remove tags: every tag and embedded picture goes; the audio stays as it is.
pub fn remove_all(path: &str) -> Result<()> {
    match ext(path).as_str() {
        "flac" => edit_flac(path, Padding::Use, |m| {
            m.remove_type(BLOCK_PICTURE);
            Ok(m.clear_comments()?)
        }),
        "wv" => ape::edit(path, |tag| {
            tag.clear();
            Ok(())
        }),
        "mp3" => crate::mp3fix::remove_tags(path),
        "ogg" | "oga" | "opus" => ogg::edit(path, None, false),
        "m4a" | "mp4" => mp4::edit(path, &Fields::new(), mp4::Task::RemoveAll),
        e => bail!("can't remove tags from .{e} files"),
    }
}

/// Does the file carry an embedded picture?
pub fn has_picture(path: &str) -> bool {
    if let Ok(Some(i)) = flac_info(path, true) {
        return !i.pictures.is_empty();
    }
    if let Some(t) = wavpack_tag(path, true) {
        return t.items.iter().any(|i| i.as_picture().is_some());
    }
    if let Some(d) = native_tags(path, true) {
        return !d.pictures.is_empty();
    }
    matches!(demuxed(path, Want::Tags), Ok(Some(f)) if f.info().picture_count > 0)
}

/// A file that none of the readers above is for. None for plain PCM, which has no pictures.
fn demuxed(path: &str, want: Want) -> Result<Option<demux::Input>> {
    if crate::pcm::Reader::probe(path).is_some() { return Ok(None); }
    demux::open(path, want).map(Some)
}

/// Drop embedded pictures.
pub fn clear_pictures(path: &str) -> Result<()> {
    if !has_picture(path) {
        return Ok(());
    }
    match ext(path).as_str() {
        "flac" => edit_flac(path, Padding::Use, |m| {
            m.remove_type(BLOCK_PICTURE);
            Ok(())
        }),
        "wv" => ape::edit(path, |tag| {
            tag.items.retain(|i| i.as_picture().is_none());
            Ok(())
        }),
        "m4a" | "mp4" => mp4::edit(path, &Fields::new(), mp4::Task::NoPictures),
        "mp3" => id3::edit(path, &Fields::new(), id3::Task::NoPictures),
        "ogg" | "oga" | "opus" => ogg::edit(path, Some(&Fields::new()), false),
        e => bail!("can't remove pictures from .{e} files"),
    }
}

/// What to write for a field of the Properties window that showed `was` at first (None where the files differ) and now has `now` in it. None
/// leaves the field as it is; where the files differ an empty one only counts when it was `cleared`.
#[cfg_attr(not(feature = "gui"), allow(dead_code))]
pub fn typed(was: Option<&str>, now: &str, cleared: bool) -> Option<String> {
    let changed = if was.is_none() && now.trim().is_empty() { cleared } else { was != Some(now) };
    changed.then(|| now.trim().to_string())
}

/// Save the file's front cover (or, without one, its first embedded picture) beside it as folder.jpg, folder.png or folder.bmp
/// (named for what the picture is), unless the folder already has a picture of its own
/// (folder, cover or front, in any of those formats). Returns the file written, if any.
pub fn extract_cover(path: &str) -> Result<Option<std::path::PathBuf>> {
    let Some(dir) = Path::new(path).parent() else { return Ok(None) };
    // One at a time: the files of an album would all find the folder without a picture.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if crate::art::default_image(&crate::art::images(&dir.to_string_lossy()).with_context(|| format!("look for pictures in {}", dir.display()))?).is_some() {
        return Ok(None);
    }
    let Some((data, ext)) = embedded_cover(path)? else { return Ok(None) };
    save_cover(dir, &data, ext).map(Some)
}

/// A picture for a folder without one, as folder.jpg or what else its ending is. It is there once it is whole and on the disk, and never in the
/// place of another.
pub fn save_cover(dir: &Path, data: &[u8], ext: &str) -> Result<std::path::PathBuf> {
    let dest = dir.join(format!("folder.{ext}"));
    let tmp = beside(&dest, "tmp");
    let put = || -> std::io::Result<()> {
        let mut out = std::fs::File::create_new(&tmp)?;
        std::io::Write::write_all(&mut out, data)?;
        out.sync_all()?;
        drop(out);
        if dest.exists() {
            return Err(std::io::ErrorKind::AlreadyExists.into());
        }
        std::fs::rename(&tmp, &dest)
    };
    put().inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("write {}", dest.display()))?;
    Ok(dest)
}

/// All pictures in the file.
pub(crate) fn pictures(path: &str) -> Result<Vec<Picture>> {
    if let Some(i) = flac_info(path, true)? {
        return Ok(i.pictures.into_iter().map(|p| Picture { kind: p.picture_type.min(255) as u8, mime: p.mime_type, description: p.description, data: p.data }).collect());
    }
    if let Some(t) = wavpack_tag(path, true) {
        return Ok(ape_pictures(&t).collect());
    }
    if let Some(d) = native_tags(path, true) {
        return Ok(d.pictures);
    }
    // An error, not a file without pictures: whoever moves them out would take them for saved.
    let file = demuxed(path, Want::Pictures).with_context(|| format!("read the pictures of {path}"))?;
    Ok(file.map(|f| f.info().pictures.clone()).unwrap_or_default())
}

fn ape_pictures(tag: &ape::Tag) -> impl Iterator<Item = Picture> + '_ {
    let art = tag.items.iter().filter_map(ape::Item::as_picture);
    art.map(|(kind, data)| Picture { kind, mime: String::new(), description: String::new(), data: data.to_vec() })
}

/// Puts pictures into a WavPack file's tag, which holds one of each kind. How many found no place.
pub(crate) fn add_wavpack_pictures(path: &str, pictures: &[Picture]) -> Result<usize> {
    let mut left = 0;
    ape::edit(path, |tag| {
        for p in pictures {
            let new = ape::Item::picture(p);
            if tag.items.iter().any(|i| i.key() == new.key()) { left += 1 } else { tag.items.push(new) }
        }
        Ok(())
    })?;
    Ok(left)
}

/// The front cover in the file (or, without one, its first picture), and the ending that a file of it would have.
pub fn embedded_cover(path: &str) -> Result<Option<(Vec<u8>, &'static str)>> {
    let Some(Picture { data, mime: called, .. }) = pictures(path)?.into_iter().min_by_key(|p| p.kind != 3) else { return Ok(None) };
    // Named for what it is, which isn't always what the file calls it.
    let ext = match data.as_slice() {
        [0xff, 0xd8, 0xff, ..] => "jpg",
        [0x89, b'P', b'N', b'G', ..] => "png",
        [b'B', b'M', ..] => "bmp",
        _ => bail!("the embedded picture is {}, which barfoo doesn't use as album art", if called.is_empty() { "of an unknown kind" } else { &called }),
    };
    Ok(Some((data, ext)))
}

/// Utilities > Sanitize tags.
#[derive(Clone, Debug)]
pub struct Sanitize {
    pub retain: Vec<String>,
    pub keep_replaygain: bool,
    pub year_only: bool,
    pub drop_single_disc: bool,
    pub pictures: Pictures,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pictures {
    Keep,
    Clear,
    /// Save the front cover beside the file (unless the folder has a picture), then clear.
    MoveToFolder,
}

pub const SANITIZE_RETAIN: &str = "title,artist,album,album artist,tracknumber,discnumber,totaltracks,totaldiscs,genre,date";

/// The tag changes sanitising would make to a file with these tags.
pub fn sanitize_changes(current: &Fields, s: &Sanitize) -> Fields {
    let mut changes = Fields::new();
    for k in current.keys() {
        let keep = s.retain.iter().any(|r| r == k) || (s.keep_replaygain && (k.starts_with("replaygain_") || k == "itunnorm"));
        if !keep {
            changes.insert(k.clone(), String::new());
        }
    }
    if s.year_only {
        if let Some(d) = current.get("date") {
            let y: String = d.chars().take(4).collect();
            if y != *d && y.chars().all(|c| c.is_ascii_digit()) && s.retain.iter().any(|r| r == "date") {
                changes.insert("date".into(), y);
            }
        }
    }
    if s.drop_single_disc && current.get("totaldiscs").map(String::as_str) == Some("1") {
        changes.insert("discnumber".into(), String::new());
        changes.insert("totaldiscs".into(), String::new());
    }
    changes
}

/// Returns the folder's picture, if this file's cover became it.
pub fn sanitize(path: &str, s: &Sanitize) -> Result<Option<std::path::PathBuf>> {
    let current = read(path)?;
    write(path, &current, &sanitize_changes(&current, s))?;
    match s.pictures {
        Pictures::Keep => Ok(None),
        Pictures::Clear => clear_pictures(path).map(|_| None),
        Pictures::MoveToFolder => {
            let saved = extract_cover(path)?;
            clear_pictures(path)?;
            Ok(saved)
        }
    }
}

#[cfg(test)]
mod tests {
    /// What the ffmpeg program finds in a file, in its order, `[STREAM]` and `[CHAPTER]` among it where those begin.
    pub(super) fn metadata(path: &str) -> Vec<(String, String)> {
        let text = String::from_utf8(crate::testing::told(path, &["-map", "0:a", "-c", "copy", "-f", "ffmetadata"])).unwrap();
        let (mut all, mut key, mut now) = (Vec::new(), None, String::new());
        let mut letters = text.split_once('\n').unwrap().1.chars();
        while let Some(c) = letters.next() {
            match c {
                '\\' => now.extend(letters.next()),
                '=' if key.is_none() => key = Some(std::mem::take(&mut now)),
                '\n' => {
                    let now = std::mem::take(&mut now);
                    all.push(match key.take() {
                        Some(key) => (key, now),
                        None => (now, String::new()),
                    });
                }
                c => now.push(c),
            }
        }
        all
    }

    /// Of each kind of file that the ffmpeg program writes and barfoo has no tag reader of its own for.
    #[test]
    fn fields_as_ffmpeg_finds_them() {
        let dir = crate::testing::Folder::new("fields");
        let cover = dir.join("cover.png");
        std::fs::write(&cover, [&b"\x89PNG\r\n\x1a\n"[..], &[7; 300]].concat()).unwrap();
        let picture = ["-attach", cover.to_str().unwrap(), "-metadata:s:t", "mimetype=image/png", "-metadata:s:t", "filename=cover.png"];
        let tags = [
            "title=Näste ; x=y", "artist=A; B", "album=D", "album_artist=C", "track=3/12", "disc=1/2", "date=1999-01-02", "genre=Jazz", "composer=E", "comment=F\nG", "copyright=H", "MOOD=calm", "replaygain_track_gain=-7.10 dB", "lyrics=la la",
            "publisher=P", "encoded_by=me", "grouping=gr", "compilation=1",
        ];
        let kinds: [(&str, &[&str]); 22] = [
            ("a.m4a", &["-c:a", "aac", "-metadata", "description=des"]), ("b.m4a", &["-c:a", "alac"]), ("a.mp4", &["-c:a", "ac3"]), ("c.m4a", &["-c:a", "alac", "-f", "mov"]), ("d.m4a", &["-c:a", "aac", "-movflags", "use_metadata_tags"]),
            ("e.m4a", &["-c:a", "aac", "-movflags", "frag_keyframe+empty_moov"]), ("f.m4a", &["-c:a", "aac", "-f", "3gp"]), ("a.mka", &["-c:a", "flac", "-metadata", "description=des"]), ("b.mka", &["-c:a", "ac3"]), ("a.wma", &["-c:a", "wmav2"]),
            ("a.wav", &["-c:a", "pcm_mulaw"]), ("b.wav", &["-c:a", "ac3"]), ("a.w64", &["-c:a", "pcm_mulaw"]), ("a.aifc", &["-c:a", "pcm_mulaw", "-write_id3v2", "1"]), ("a.aac", &["-c:a", "aac", "-write_id3v2", "1"]),
            ("b.aac", &["-c:a", "aac", "-write_apetag", "1"]), ("a.mp2", &["-c:a", "mp2"]), ("a.ac3", &[]), ("a.eac3", &[]), ("a.dts", &["-strict", "-2"]), ("a.tta", &[]),
            ("c.mka", &picture),
        ];
        let tags: Vec<&str> = tags.iter().flat_map(|t| ["-metadata", t]).chain(["-metadata:s:a", "language=deu", "-metadata:s:a", "title=Of the stream", "-metadata:s:a", "source=vinyl"]).collect();
        for (name, how) in kinds {
            let path = dir.join(name);
            let made = crate::config::tool("ffmpeg").args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=0.3:r=48000,aformat=channel_layouts=stereo"]).args(&tags).args(how).arg(&path).status();
            if !made.is_ok_and(|s| s.success()) {
                eprintln!("{name} can't be made here: not tested");
                continue;
            }
            let path = path.to_str().unwrap();
            let (own, pictures) = super::read_with_pictures(path).unwrap();
            assert_eq!(own, super::named(&metadata(path)), "{name}");
            let picture = name == "c.mka";
            assert_eq!((pictures, super::has_picture(path)), (usize::from(picture), picture), "{name}");
            assert_eq!(super::embedded_cover(path).unwrap(), picture.then(|| (std::fs::read(&cover).unwrap(), "png")), "{name}");
        }
    }

    /// iTunes' count of silence isn't a field, and stays when tags go. What only an APEv2 tag says is shown, and goes when it changes.
    #[test]
    fn rare_tags_of_mp3s() {
        let dir = crate::testing::Folder::new("rare-mp3");
        let path = dir.join("a.mp3");
        let path = path.to_str().unwrap();
        let sound = [&b"\xff\xfb\x90\0"[..], &[0x55; 413]].concat().repeat(20);
        let frame = |id: &str, body: &[u8]| [id.as_bytes(), &(body.len() as u32).to_be_bytes(), &[0; 2], body].concat();
        let count = b"\0engiTunSMPB\0 00000000 00000210 00000A00 0000000000005000";
        let body = [frame("TIT2", b"\0Old"), frame("COMM", count), frame("COMM", b"\0eng\0first"), frame("COMM", b"\0deu\0zweiter")].concat();
        let tag = [&b"ID3\x03\0\0\0\0"[..], &[(body.len() >> 7) as u8, body.len() as u8 & 127], &body].concat();
        let item = |k: &str, v: &str| [&(v.len() as u32).to_le_bytes()[..], &[0; 4], k.as_bytes(), &[0], v.as_bytes()].concat();
        let items = [item("Title", "Long"), item("Genre", "Jazz"), item("Mood", "calm")].concat();
        let foot = [&b"APETAGEX"[..], &2000u32.to_le_bytes(), &(items.len() as u32 + 32).to_le_bytes(), &3u32.to_le_bytes(), &[0; 12]].concat();
        let old = [&b"TAGCut"[..], &[0; 122]].concat();
        std::fs::write(path, [&tag[..], &sound, &items, &foot, &old].concat()).unwrap();
        let fields = |v: &[(&str, &str)]| -> super::Fields { v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect() };
        let was = super::read(path).unwrap();
        assert_eq!(was, fields(&[("title", "Old"), ("genre", "Jazz"), ("mood", "calm"), ("comment", "first")]));
        assert!((0..8).all(|_| crate::decode::probe_file(path).unwrap()[0].comment == "first"));
        super::write(path, &was, &fields(&[("title", "New"), ("genre", "")])).unwrap();
        assert_eq!(super::read(path).unwrap(), fields(&[("title", "New"), ("mood", "calm"), ("comment", "first")]));
        super::sanitize(path, &super::Sanitize { retain: vec![], keep_replaygain: false, year_only: false, drop_single_disc: false, pictures: super::Pictures::Keep }).unwrap();
        for _ in 0..3 {
            let d = std::fs::read(path).unwrap();
            assert!(super::read(path).unwrap().is_empty() && d.ends_with(&sound) && d.windows(count.len()).any(|w| w == count));
            super::remove_all(path).unwrap();
        }
    }

    /// The sound of a DSF is there whatever its tag is like. A file that can't be read isn't one without pictures.
    #[test]
    fn damaged_files() {
        let dir = crate::testing::Folder::new("damaged");
        let (dsf, other) = (dir.join("a.dsf"), dir.join("a.mka"));
        // An extended header that is longer than the tag.
        let tag = [&b"ID3\x03\0\x40\0\0\0\x0a"[..], &[0x7f; 10]].concat();
        let sound = [0x69; 8192];
        let long = |v: usize| (v as u64).to_le_bytes();
        let form = [1u32, 0, 2, 2, 2_822_400, 1].map(u32::to_le_bytes).concat();
        let head = [&b"DSD "[..], &long(28), &long(92 + sound.len() + tag.len()), &long(92 + sound.len()), b"fmt ", &long(52), &form, &long(4096 * 8), &4096u32.to_le_bytes(), &[0; 4], b"data", &long(12 + sound.len())].concat();
        std::fs::write(&dsf, [&head[..], &sound, &tag].concat()).unwrap();
        let path = dsf.to_str().unwrap();
        assert_eq!(super::dsd_info(path, false).unwrap().0.rate, 352_800);
        assert!(super::read(path).unwrap().is_empty());
        std::fs::write(&other, b"\x1a\x45\xdf\xa3 and no more").unwrap();
        let path = other.to_str().unwrap();
        assert!(super::embedded_cover(path).is_err() && super::read(path).is_err() && !super::has_picture(path));
    }

    #[test]
    fn typed_fields() {
        use super::typed;
        // Looked at, typed in and put back: no change.
        for was in [None, Some(""), Some("Blue"), Some(" Blue ")] {
            assert_eq!(typed(was, was.unwrap_or(""), false), None);
        }
        assert_eq!(typed(None, "", true).as_deref(), Some(""));
        assert_eq!(typed(None, " Red ", false).as_deref(), Some("Red"));
        assert_eq!(typed(None, "Red", true).as_deref(), Some("Red"));
        assert_eq!(typed(Some("Blue"), "", false).as_deref(), Some(""));
        assert_eq!(typed(Some("Blue"), "Red", false).as_deref(), Some("Red"));
    }

    /// A FLAC file with these comments and no audio (STREAMINFO: 44.1 kHz, stereo, 16 bit).
    fn flac_with(comments: &[&str]) -> Vec<u8> {
        let mut info = vec![0x10, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0, 0x0a, 0xc4, 0x42, 0xf0];
        info.resize(34, 0);
        let vendor = "reference libFLAC";
        let mut vc = (vendor.len() as u32).to_le_bytes().to_vec();
        vc.extend(vendor.as_bytes());
        vc.extend((comments.len() as u32).to_le_bytes());
        for c in comments {
            vc.extend((c.len() as u32).to_le_bytes());
            vc.extend(c.as_bytes());
        }
        let mut f = b"fLaC".to_vec();
        f.push(0);
        f.extend(&(info.len() as u32).to_be_bytes()[1..]);
        f.extend(info);
        f.push(0x84);
        f.extend(&(vc.len() as u32).to_be_bytes()[1..]);
        f.extend(vc);
        f
    }

    /// Comments that FFmpeg's view of the file (`read`) leaves out or changes: ones it doesn't
    /// report, repeated ones, a value over several lines, spaces at a value's ends.
    const KEEP: &[&str] = &[
        "TITLE=Song",
        "WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x0033",
        "MUSICBRAINZ_ARTISTID=aaa",
        "MUSICBRAINZ_ARTISTID=bbb",
        "ENCODER=dBpoweramp",
        "LYRICS=line one\nline two",
        "Album Artist=  spaced  ",
    ];

    fn stored(p: &std::path::Path) -> Vec<String> {
        let m = super::Metadata::read(&mut std::fs::File::open(p).unwrap()).unwrap();
        m.comments().unwrap().into_iter().map(|c| String::from_utf8(c).unwrap()).collect()
    }

    /// Every spelling of a field goes with an edit, its own name stays, and a number with its total in one comment is taken apart.
    #[test]
    fn spellings_and_halves() {
        // In the order of the alphabet, as only what is there counts here.
        let test = |there: &[&str], changes: &[(&str, &str)], want: &[&str]| {
            let changes = changes.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
            let all = super::change_comments(there.iter().map(|c| c.as_bytes().to_vec()).collect(), &changes).unwrap();
            let mut all: Vec<String> = all.into_iter().map(|c| String::from_utf8(c).unwrap()).collect();
            let mut want = want.to_vec();
            all.sort();
            want.sort();
            assert_eq!(all, want, "{there:?}, {changes:?}");
        };
        test(&["TRACKNUMBER=3/12", "A=b"], &[("tracknumber", "5")], &["A=b", "TRACKNUMBER=5", "TOTALTRACKS=12"]);
        test(&["TRACKNUMBER=3/12"], &[("totaltracks", "20")], &["TRACKNUMBER=3", "TOTALTRACKS=20"]);
        test(&["TRACKNUMBER=3/12"], &[("totaltracks", "")], &["TRACKNUMBER=3"]);
        test(&["DISCNUMBER=1/2"], &[("discnumber", "2")], &["DISCNUMBER=2", "TOTALDISCS=2"]);
        test(&["DISCNUMBER=1/2"], &[("totaldiscs", "3")], &["DISCNUMBER=1", "TOTALDISCS=3"]);
        test(&["DISCNUMBER=1/2"], &[("discnumber", ""), ("totaldiscs", "")], &[]);
        // Of two totals the one that comes first is shown.
        test(&["TOTALTRACKS=9", "TRACKNUMBER=3/12"], &[("tracknumber", "5")], &["TRACKNUMBER=5", "TOTALTRACKS=9"]);
        test(&["track=1", "TRACKNUMBER=2", "Disc=1"], &[("tracknumber", "5"), ("discnumber", "2")], &["Disc=2", "TRACKNUMBER=5"]);
        test(&["Album Artist=X", "MUSICBRAINZ ALBUM ID=1", "Odd Name=1"], &[("album artist", "Y"), ("odd name", "2")], &["MUSICBRAINZ ALBUM ID=1", "Album Artist=Y", "Odd Name=2"]);
        test(&["MUSICBRAINZ ALBUM ID=1", "DESCRIPTION=x"], &[("musicbrainz album id", ""), ("comment", "y")], &["DESCRIPTION=y"]);
        test(&["ARTIST=A", "artist=B", "no sign"], &[("artist", "C; D"), ("some field", "1")], &["no sign", "ARTIST=C", "ARTIST=D", "SOME_FIELD=1"]);
    }

    /// The operations on FLAC files, each on a file with real audio: the audio's bytes and the
    /// comments nobody touched stay, and the time of change too.
    #[test]
    fn flac_edits_keep_the_rest() {
        use crate::flac::encoder::{Config, Encoder};
        let dir = crate::testing::Folder::new("tags");
        let p = dir.join("a.flac");
        let path = p.to_string_lossy().into_owned();
        // With room for the edits in the padding, and without.
        for padding in [None, Some(8192)] {
            let mut config = Config::new(44_100, 2, 16);
            config.tags = KEEP.iter().map(|s| s.to_string()).collect();
            config.pictures = vec![crate::flac::Picture { picture_type: 3, mime_type: "image/png".into(), data: vec![7; 5000], ..Default::default() }];
            config.padding = padding;
            let mut e = Encoder::new_seekable(std::fs::File::create(&p).unwrap(), config).unwrap();
            e.write_interleaved(&(0..20_000).map(|i| i % 777).collect::<Vec<i32>>()).unwrap();
            e.finish().unwrap();
            let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
            std::fs::File::options().write(true).open(&p).unwrap().set_modified(time).unwrap();
            let audio = |p: &std::path::Path| {
                let d = std::fs::read(p).unwrap();
                let at = super::Metadata::read(&mut std::io::Cursor::new(&d)).unwrap().audio_offset();
                (d[8..42].to_vec(), d[at as usize..].to_vec())
            };
            let before = audio(&p);
            let size = std::fs::metadata(&p).unwrap().len();
            let check = |what: &str| {
                assert!(audio(&p) == before, "{what}: the audio or stream info changed");
                assert_eq!(std::fs::metadata(&p).unwrap().modified().unwrap(), time, "{what}");
                assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "{what}: nothing left behind");
            };

            super::rewrite(&path).unwrap();
            assert_eq!(stored(&p), KEEP);
            check("rewrite");

            let f = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<super::Fields>();
            super::write(&path, &super::read(&path).unwrap(), &f(&[("title", "Næste"), ("artist", "A; B"), ("album artist", "")])).unwrap();
            let kept: Vec<&str> = KEEP.iter().copied().filter(|c| !c.starts_with("TITLE") && !c.starts_with("Album Artist")).collect();
            assert_eq!(stored(&p), [kept, vec!["ARTIST=A", "ARTIST=B", "TITLE=Næste"]].concat());
            assert_eq!(super::read(&path).unwrap().get("artist").map(String::as_str), Some("A; B"));
            assert!(super::has_picture(&path));
            check("tag edit");
            if padding.is_some() {
                assert_eq!(std::fs::metadata(&p).unwrap().len(), size, "it fits the padding");
            }

            super::clear_pictures(&path).unwrap();
            assert!(!super::has_picture(&path));
            check("remove pictures");
            for (minimize, left) in [(false, 4096), (true, 0)] {
                super::optimize(&path, minimize).unwrap();
                assert_eq!(super::Metadata::read(&mut std::fs::File::open(&p).unwrap()).unwrap().padding(), left);
                check("optimize");
            }
            super::remove_all(&path).unwrap();
            assert!(stored(&p).is_empty());
            check("remove tags");
        }
    }

    /// Of an album's files the one whose cover became the folder's picture says so, and no other.
    #[test]
    fn one_file_saves_the_cover() {
        use crate::flac::encoder::{Config, Encoder};
        let dir = crate::testing::Folder::new("one-cover");
        let clean = super::Sanitize { retain: Vec::new(), keep_replaygain: true, year_only: false, drop_single_disc: false, pictures: super::Pictures::MoveToFolder };
        let mut saved = Vec::new();
        for name in ["a.flac", "b.flac"] {
            let p = dir.join(name);
            let mut config = Config::new(44_100, 2, 16);
            config.pictures = vec![crate::flac::Picture { picture_type: 3, mime_type: "image/png".into(), data: b"\x89PNG and so on".to_vec(), ..Default::default() }];
            let mut e = Encoder::new_seekable(std::fs::File::create(&p).unwrap(), config).unwrap();
            e.write_interleaved(&[0i32; 2000]).unwrap();
            e.finish().unwrap();
            let path = p.to_string_lossy().into_owned();
            saved.push(super::sanitize(&path, &clean).unwrap());
            assert!(!super::has_picture(&path));
        }
        assert_eq!(saved, [Some(dir.join("folder.png")), None]);
    }

    /// A file whose metadata doesn't read is refused and stays as it was.
    #[test]
    fn a_damaged_flac_is_left_alone() {
        let dir = crate::testing::Folder::new("tags-damaged");
        let p = dir.join("a.flac");
        let whole = flac_with(KEEP);
        std::fs::write(&p, &whole).unwrap();
        assert_eq!(stored(&p), KEEP);
        for bad in [&whole[..whole.len() - 5], &b"OggS and so on"[..]] {
            std::fs::write(&p, bad).unwrap();
            let path = p.to_string_lossy();
            for r in [super::rewrite(&path), super::remove_all(&path), super::optimize(&path, false), super::write_flac(&path, &[("title".to_string(), "x".to_string())].into())] {
                assert!(r.is_err());
            }
            assert_eq!(std::fs::read(&p).unwrap(), bad);
        }
    }

    /// Editing through a link changes the file it points to, and leaves the link a link.
    #[cfg(unix)]
    #[test]
    fn a_linked_flac_is_edited_where_it_is() {
        let dir = crate::testing::Folder::new("tags-link");
        let (p, link) = (dir.join("a.flac"), dir.join("b.flac"));
        std::fs::write(&p, flac_with(KEEP)).unwrap();
        std::os::unix::fs::symlink(&p, &link).unwrap();
        super::remove_all(&link.to_string_lossy()).unwrap();
        assert!(stored(&p).is_empty());
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    }
}

#[cfg(test)]
mod live {
    use super::Fields;
    use lofty::config::ParseOptions;
    use lofty::file::AudioFile;

    /// All tags and pictures as another program, lofty, finds them, without the title.
    fn elsewhere(path: &str) -> Vec<String> {
        let mut f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let how = ParseOptions::new().read_properties(false);
        let comments = |c: Option<&lofty::ogg::tag::VorbisComments>| c.map_or(Vec::new(), |c| {
            c.items().filter(|(k, _)| !k.eq_ignore_ascii_case("title")).map(|(k, v)| format!("{k}={v}")).chain(c.pictures().iter().map(|p| format!("{p:?}"))).collect()
        });
        use lofty::ogg::OggPictureStorage;
        match super::ext(path).as_str() {
            "mp3" => {
                let all = lofty::mpeg::MpegFile::read_from(&mut f, how).unwrap().remove_id3v2().unwrap_or_default();
                all.into_iter().filter(|f| f.id_str() != "TIT2").map(|f| format!("{f:?}")).collect()
            }
            "wv" => {
                let all = lofty::wavpack::WavPackFile::read_from(&mut f, how).unwrap();
                let items: Vec<String> = all.ape().into_iter().flatten().map(|i| format!("{i:?}")).collect();
                items.into_iter().filter(|i| !i.contains("\"Title\"") && !i.contains("\"TITLE\"")).collect()
            }
            "m4a" | "mp4" => {
                let title = lofty::mp4::AtomIdent::Fourcc(*b"\xa9nam");
                let all = lofty::mp4::Mp4File::read_from(&mut f, how).unwrap();
                all.ilst().into_iter().flatten().filter(|a| *a.ident() != title).map(|a| format!("{a:?}")).collect()
            }
            "ogg" => comments(Some(lofty::ogg::VorbisFile::read_from(&mut f, how).unwrap().vorbis_comments())),
            "flac" => comments(lofty::flac::FlacFile::read_from(&mut f, how).unwrap().vorbis_comments()),
            _ => Vec::new(),
        }
    }

    /// The packets of the sound as the ffmpeg program finds them.
    fn packets(path: &str) -> String {
        let all = String::from_utf8(crate::testing::told(path, &["-map", "0:a", "-c", "copy", "-f", "framemd5"])).unwrap();
        // Without what comes beside the packets: the first one of an Ogg stream has the tags there. Times count from the first one's: ffmpeg
        // moves them all by a microsecond where an MP3 has no picture any more.
        let mut first = None;
        let packet = |l: &str| {
            let mut parts: Vec<String> = l.split(',').take(6).map(|p| p.trim().to_string()).collect();
            for time in &mut parts[1..3] {
                let t: i64 = time.parse().unwrap();
                *time = (t - *first.get_or_insert(t)).to_string();
            }
            parts.join(" ")
        };
        all.lines().filter(|l| !l.starts_with('#')).map(packet).collect::<Vec<_>>().join("\n")
    }

    /// Changes the tags of every file in a folder of copies, and in the end takes all out:
    /// BARFOO_TAG_FILES=<folder> cargo test edits_of_real_files -- --ignored --nocapture
    #[test]
    #[ignore]
    fn edits_of_real_files() {
        crate::avcodec::init();
        for f in std::fs::read_dir(std::env::var("BARFOO_TAG_FILES").unwrap()).unwrap() {
            let path = f.unwrap().path().to_string_lossy().into_owned();
            let ((before, pictures), others, sound) = (super::read_with_pictures(&path).unwrap(), elsewhere(&path), packets(&path));
            let size = || std::fs::metadata(&path).unwrap().len();
            let first = size();
            let set = |k: &str, v: &str| super::write(&path, &super::read(&path).unwrap(), &Fields::from([(k.to_string(), v.to_string())])).unwrap();
            set("title", &"A long title. ".repeat(20));
            let grown = size();
            set("title", "Edited \u{2713}");
            assert_eq!(size() == grown, !path.ends_with("wv") && !path.ends_with("ogg"), "{path}: later edits fit");
            let now = super::read(&path).unwrap();
            assert_eq!(now["title"], "Edited \u{2713}");
            let same = |a: &Fields, b: &Fields| a.iter().filter(|(k, _)| *k != "title").eq(b.iter().filter(|(k, _)| *k != "title"));
            assert!(same(&now, &before), "{path}: {now:?}, before {before:?}");
            assert!(elsewhere(&path) == others, "{path}: {:?}, before {others:?}", elsewhere(&path));
            assert!(packets(&path) == sound, "{path}");
            set("title", before.get("title").map_or("", |t| t));
            assert_eq!(super::read(&path).unwrap(), before, "{path}");
            for minimize in [false, true] {
                super::optimize(&path, minimize).unwrap();
                super::rewrite(&path).unwrap();
                assert_eq!(super::read_with_pictures(&path).unwrap(), (before.clone(), pictures), "{path}");
                assert!(packets(&path) == sound, "{path}");
            }
            super::clear_pictures(&path).unwrap();
            assert_eq!(super::read_with_pictures(&path).unwrap(), (before.clone(), 0), "{path}");
            super::remove_all(&path).unwrap();
            assert!(super::read(&path).unwrap().is_empty(), "{path}");
            assert!(packets(&path) == sound, "{path}");
            println!("{path}: {} fields, {} entries, {pictures} pictures; {first} bytes, {grown} after an edit, {} without tags", before.len(), others.len(), size());
        }
    }
}
