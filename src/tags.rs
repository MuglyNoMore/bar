//! Reading and writing tags, with foobar2000's field names (`artist`, `album artist`,
//! `tracknumber`, `totaltracks`, ...) as the common vocabulary. FLAC is edited by barfoo itself
//! (`flac::metadata_edit`), and WavPack's APEv2 tag, MP3, MP4/M4A and Ogg/Opus with lofty (`edit`).
//! Ogg FLAC uses the native FLAC editor. MP4 index moves and tag stripping have a
//! remux fallback for layouts the native atom editor cannot safely change.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::flac::format::BLOCK_PICTURE;
use crate::flac::metadata_edit::{fits_in_place, write_copy, write_in_place, Metadata, Padding};
use crate::titlefmt::Fields;
use crate::track::Track;
use anyhow::{bail, Context, Result};
use std::path::Path;

mod edit;
mod remux;
mod ogg;
mod mp4;
use remux::{remux, Edit};
pub(crate) use edit::replace;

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
fn flac_info(path: &str) -> Result<Option<crate::flacsrc::Info>> {
    if crate::flacsrc::is_flac(path) { crate::flacsrc::info(path) } else { Ok(None) }
}

/// A file's tags and how many pictures are embedded in it, from one opening of the file.
pub fn read_with_pictures(path: &str) -> Result<(Fields, usize)> {
    read_fields(path, true)
}

fn read_fields(path: &str, count_pictures: bool) -> Result<(Fields, usize)> {
    let mut fallback_wv = false;
    let mut fallback_mp3 = false;
    let (pairs, pictures) = if let Some(i) = flac_info(path)? {
        (i.tags, i.pictures.len())
    } else if let Some(w) = wavpack_info(path, count_pictures) {
        (w.text(true), w.pictures().count())
    } else if let Some(p) = crate::pcm::Reader::probe(path) {
        (p.tags, 0)
    } else if let Some(d) = native_tags(path, count_pictures) {
        (d.text, d.pictures.len())
    } else {
        fallback_wv = ext(path) == "wv";
        fallback_mp3 = ext(path) == "mp3";
        let (ictx, idx) = crate::decode::open_input(path)?;
        let pictures = ictx.streams().filter(|s| s.disposition().contains(ffmpeg_next::format::stream::Disposition::ATTACHED_PIC)).count();
        let st = ictx.stream(idx).unwrap();
        (ictx.metadata().iter().chain(st.metadata().iter()).map(|(k, v)| (k.to_string(), v.to_string())).collect::<Vec<_>>(), pictures)
    };
    let mut f = Fields::new();
    for (k, v) in &pairs {
        let name = field_name(k);
        if NOT_TAGS.contains(&name.as_str()) || v.trim().is_empty() {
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
    if fallback_wv {
        // FFmpeg shows only the first of several APEv2 values; lofty gives them all.
        if let Ok(ape) = read_wavpack_ape(path) {
            for field in MULTI {
                if let Some(vals) = ape.get(&ape_key(field)).and_then(|i| i.text_values()) {
                    let joined = vals.map(str::trim).filter(|v| !v.is_empty()).collect::<Vec<_>>().join("; ");
                    if !joined.is_empty() {
                        f.insert(field.to_string(), joined);
                    }
                }
            }
        }
    }
    if fallback_mp3 {
        f.extend(edit::mp3_lists(path).unwrap_or_default());
    }
    Ok((f, pictures))
}

/// Tags for naming and for a converted file: the file's own tags when it has them, else
/// what the playlist knows (disc-image and cue-sheet tracks), plus technical fields.
pub fn fields(t: &Track) -> Fields {
    let mut f = if crate::metabase::handles(t) {
        crate::metabase::read(t).unwrap_or_default()
    } else if t.subtrack == 0 && !t.path.to_lowercase().ends_with(".cue") {
        read(&t.path).unwrap_or_default()
    } else {
        Fields::new()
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
    // A total without its number still has to change something.
    for (total, num, key) in [("totaltracks", "tracknumber", "track"), ("totaldiscs", "discnumber", "disc")] {
        if f.contains_key(total) && !f.contains_key(num) {
            out.push((key.into(), String::new()));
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
        "mp3" => edit::mp3(path, current, changes, true),
        "m4a" | "mp4" => edit::mp4(path, current, changes, true),
        "ogg" | "oga" | "opus" => edit::ogg(path, Some(changes), true),
        e => bail!("cannot write tags to .{e} files"),
    }
}

/// What `changes` means for Vorbis comments: the names to remove, then the comments to add.
fn vorbis_changes(changes: &Fields) -> (Vec<String>, Vec<(String, &str)>) {
    let (mut remove, mut add) = (Vec::new(), Vec::new());
    for (field, value) in changes {
        let key = vorbis_key(field);
        // Other spellings of the same field that would otherwise survive the edit.
        let aliases: &[&str] = match field.as_str() {
            "album artist" => &["ALBUM ARTIST", "ALBUM_ARTIST"],
            "totaltracks" => &["TRACKTOTAL"],
            "totaldiscs" => &["DISCTOTAL"],
            "date" => &["YEAR"],
            // FFmpeg writes a comment as DESCRIPTION, and either is read back as the comment.
            "comment" => &["DESCRIPTION"],
            _ => &[],
        };
        remove.extend(aliases.iter().map(|a| a.to_string()));
        add.extend(split_values(field, value).into_iter().map(|v| (key.clone(), v)));
        remove.push(key);
    }
    (remove, add)
}

fn write_flac(path: &str, changes: &Fields) -> Result<()> {
    let (remove, add) = vorbis_changes(changes);
    let remove: Vec<&str> = remove.iter().map(String::as_str).collect();
    let add: Vec<(&str, &str)> = add.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    edit_flac(path, Padding::Use, |m| Ok(m.replace_tags(&remove, &add)?))
}

/// Change a FLAC file's metadata, keeping its time of change. The audio stays where it is when
/// the padding can take up the difference in size; otherwise a new copy replaces the file.
fn edit_flac(path: &str, padding: Padding, edit: impl FnOnce(&mut Metadata) -> Result<()>) -> Result<()> {
    // The file itself: replacing a link would leave the music behind it as it was.
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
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
        write_in_place(&mut file, &meta, padding).with_context(|| format!("write the metadata of {path}"))?;
        keep_time(&file);
        return Ok(());
    }
    let name = real.file_name().unwrap_or_default().to_string_lossy();
    let tmp = real.with_file_name(format!(".{name}.barfoo-tmp"));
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

fn split_values<'a>(field: &str, value: &'a str) -> Vec<&'a str> {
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

pub(crate) struct WavPackInfo {
    pub fmt: crate::decode::PcmFormat,
    pub duration: f64,
    ape: lofty::ape::ApeTag,
}

impl WavPackInfo {
    /// The playlist shows the first value. Properties and editing keep the full list.
    pub fn text(&self, all: bool) -> Vec<(String, String)> {
        (&self.ape).into_iter().filter_map(|item| {
            let text = item.value().text()?;
            let key = item.key().to_lowercase();
            let value = if all && MULTI.contains(&field_name(&key).as_str()) {
                text.replace('\0', ";")
            } else {
                text.split('\0').next()?.to_owned()
            };
            Some((key, value))
        }).collect()
    }

    // A binary cover item starts with a NUL-terminated file name.
    fn pictures(&self) -> impl Iterator<Item = (bool, &[u8])> {
        (&self.ape).into_iter().filter_map(|item| {
            let key = item.key();
            if !lofty::picture::APE_PICTURE_TYPES.iter().any(|k| k.eq_ignore_ascii_case(key)) {
                return None;
            }
            let bytes = item.value().binary()?;
            let start = bytes.iter().position(|&v| v == 0)? + 1;
            (start < bytes.len()).then_some((key.eq_ignore_ascii_case("Cover Art (Front)"), &bytes[start..]))
        })
    }
}

pub(crate) struct TagInfo {
    pub text: Vec<(String, String)>,
    pictures: Vec<lofty::picture::Picture>,
}

pub(crate) fn dsd_info(path: &str, pictures: bool) -> Option<(crate::dsdfile::Reader, TagInfo)> {
    let (reader, bytes) = crate::dsdfile::Reader::probe(path)?;
    Some((reader, id3_fields(edit::parse_id3(bytes, pictures).ok()?)))
}

fn native_tags(path: &str, pictures: bool) -> Option<TagInfo> {
    match ext(path).as_str() {
        "ogg" | "oga" | "opus" | "spx" => ogg::info(path, pictures).ok(),
        "mp3" => mp3_info(path, pictures),
        _ => dsd_info(path, pictures).map(|(_, tags)| tags),
    }
}

fn mp3_info(path: &str, pictures: bool) -> Option<TagInfo> {
    use lofty::tag::Accessor;
    let mut file = edit::read_mp3(path, pictures).ok()?;
    // Mixed APE/ID3 metadata still uses the demuxer's precedence rules.
    if file.ape().is_some() {
        return None;
    }
    let mut info = id3_fields(file.remove_id3v2().unwrap_or_default());
    if let Some(old) = file.remove_id3v1() {
        // The first non-empty value wins in read_fields, so ID3v2 takes precedence.
        let genre = old.genre().map(|s| s.into_owned());
        for (key, value) in [
            ("title", old.title), ("artist", old.artist), ("album", old.album), ("comment", old.comment),
            ("date", old.year.map(|v| v.to_string())), ("track", old.track_number.map(|v| v.to_string())), ("genre", genre),
        ] {
            if let Some(value) = value {
                info.text.push((key.into(), value));
            }
        }
    }
    Some(info)
}

/// Use the editor's frame names. The playlist probe expects the container
/// names for track, disc and album artist.
fn id3_fields(tag: lofty::id3::v2::Id3v2Tag) -> TagInfo {
    use lofty::id3::v2::Frame;
    let mut info = TagInfo { text: Vec::new(), pictures: Vec::new() };
    if let Some(genres) = tag.genres() {
        info.text.push(("genre".into(), genres.collect::<Vec<_>>().join("; ")));
    }
    for frame in tag {
        let key = edit::field_of(&frame);
        let value = match frame {
            Frame::Picture(p) => {
                info.pictures.push(p.picture.into_owned());
                continue;
            }
            Frame::Text(t) if key != "genre" => t.value.into_owned(),
            Frame::UserText(t) => t.content.into_owned(),
            Frame::Timestamp(t) => t.timestamp.to_string(),
            Frame::Comment(c) => c.content.into_owned(),
            Frame::UnsynchronizedText(t) => t.content.into_owned(),
            _ => continue,
        };
        let name = match key.as_str() {
            "tracknumber" => "track".into(),
            "discnumber" => "disc".into(),
            "album artist" => "album_artist".into(),
            _ => key,
        };
        info.text.push((name, value.trim_end_matches('\0').replace('\0', "; ")));
    }
    info
}

/// Use the same file for the audio header and trailing APEv2 tag. Playlist scans skip artwork.
pub(crate) fn wavpack_info(path: &str, pictures: bool) -> Option<WavPackInfo> {
    use lofty::{config::ParseOptions, file::AudioFile};
    use std::io::{BufReader, Seek};
    if !path.rsplit_once('.').is_some_and(|(_, e)| e.eq_ignore_ascii_case("wv")) {
        return None;
    }
    let mut file = crate::vfs::File::open(path).ok()?;
    let (fmt, duration) = crate::wavpack::probe(&mut file)?;
    file.rewind().ok()?;
    let opts = ParseOptions::new().read_properties(false).read_cover_art(pictures);
    let mut wv = lofty::wavpack::WavPackFile::read_from(&mut BufReader::new(file), opts).ok()?;
    if wv.id3v1().is_some() {
        return None;
    }
    Some(WavPackInfo { fmt, duration, ape: wv.remove_ape().unwrap_or_default() })
}

fn read_wavpack_ape(path: &str) -> Result<lofty::ape::ApeTag> {
    use lofty::config::ParseOptions;
    use lofty::file::AudioFile;
    let mut wv = lofty::wavpack::WavPackFile::read_from(&mut crate::vfs::File::open(path)?, ParseOptions::new()).context("read WavPack tags")?;
    Ok(wv.remove_ape().unwrap_or_default())
}

/// A WavPack file's text tags under their own names in lower case.
pub fn wavpack_items(path: &str) -> Result<std::collections::HashMap<String, String>> {
    let ape = read_wavpack_ape(path)?;
    let text = |i: &lofty::ape::ApeItem| match i.value() {
        lofty::tag::ItemValue::Text(t) => Some((i.key().to_lowercase(), t.replace('\0', ";"))),
        _ => None,
    };
    Ok((&ape).into_iter().filter_map(text).collect())
}

fn save_ape(path: &str, ape: &lofty::ape::ApeTag) -> Result<()> {
    use lofty::tag::TagExt;
    ape.save_to_path(path, lofty::config::WriteOptions::default()).context("write WavPack tags")
}

/// WavPack keeps an APEv2 tag at the end of the file, edited in place with lofty (FFmpeg
/// can't write WavPack files that carry cover art).
pub(crate) fn write_wavpack(path: &str, current: &Fields, changes: &Fields) -> Result<()> {
    use lofty::ape::ApeItem;
    use lofty::tag::ItemValue;
    let mut ape = read_wavpack_ape(path)?;
    let merged = with_partners(current, changes);
    for (field, value) in &merged {
        let aliases: &[&str] = match field.as_str() {
            "date" => &["Date"],
            "album artist" => &["AlbumArtist", "Album_Artist"],
            "totaltracks" => &["TotalTracks", "TrackTotal"],
            "totaldiscs" => &["TotalDiscs", "DiscTotal"],
            _ => &[],
        };
        for a in aliases {
            ape.remove(a);
        }
        let (key, value) = match field.as_str() {
            // Part of the number.
            "totaltracks" | "totaldiscs" => continue,
            "tracknumber" | "discnumber" => {
                let total = merged.get(if field == "tracknumber" { "totaltracks" } else { "totaldiscs" }).filter(|t| !t.is_empty());
                (ape_key(field), match total {
                    Some(t) if !value.is_empty() => format!("{value}/{t}"),
                    _ => value.clone(),
                })
            }
            _ => (ape_key(field), value.clone()),
        };
        ape.remove(&key);
        let values = split_values(field, &value);
        if !values.is_empty() {
            // APEv2 separates several values with NUL.
            let item = ApeItem::new(key.clone(), ItemValue::Text(values.join("\0"))).map_err(|e| anyhow::anyhow!("{key}: {e}"))?;
            ape.insert(item);
        }
    }
    save_ape(path, &ape)
}

/// The ID3v2 version barfoo writes MP3 tags as: 2.4, with UTF-8 text. Several values are written as
/// one, joined by "; ", as FFmpeg reads only the first of them.
pub const MP3_ID3V2: &str = "4";

/// Utilities > Optimize file layout: tags ahead of the audio with modest padding (FLAC 4 KiB),
/// or with `minimize` no padding at all. MP4 gets its index moved to the front (faststart).
/// MP3, Ogg and WavPack have their tags written again either way.
pub fn optimize(path: &str, minimize: bool) -> Result<()> {
    match ext(path).as_str() {
        "flac" => {
            edit_flac(path, Padding::Exact(if minimize { 0 } else { 4096 }), |_| Ok(()))
        }
        "m4a" | "mp4" => remux(path, Edit::FastStart),
        // The APEv2 tag sits after the audio and has no padding: saving it again tidies it.
        "wv" => save_ape(path, &read_wavpack_ape(path)?),
        "mp3" | "ogg" | "oga" | "opus" => rewrite(path),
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
        "m4a" | "mp4" => edit::mp4(path, &Fields::new(), &Fields::new(), true),
        "wv" => save_ape(path, &read_wavpack_ape(path)?),
        "mp3" => edit::mp3(path, &read(path)?, &Fields::new(), true),
        "ogg" | "oga" | "opus" => edit::ogg(path, Some(&Fields::new()), true),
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
        "wv" => {
            use lofty::tag::TagExt;
            lofty::ape::ApeTag::new().remove_from_path(path, lofty::config::WriteOptions::default()).context("remove WavPack tags")?;
            Ok(())
        }
        "mp3" => crate::mp3fix::remove_tags(path),
        "ogg" | "oga" | "opus" => edit::ogg(path, None, false),
        "m4a" | "mp4" => remux(path, Edit::RemoveAll),
        e => bail!("can't remove tags from .{e} files"),
    }
}

/// Does the file carry an embedded picture?
pub fn has_picture(path: &str) -> bool {
    if let Ok(Some(i)) = flac_info(path) {
        return !i.pictures.is_empty();
    }
    if let Some(w) = wavpack_info(path, true) {
        return w.pictures().next().is_some();
    }
    if let Some(d) = native_tags(path, true) {
        return !d.pictures.is_empty();
    }
    ff_input(path).is_some_and(|ictx| ictx.streams().any(|s| s.disposition().contains(ffmpeg_next::format::stream::Disposition::ATTACHED_PIC)))
}

fn ff_input(path: &str) -> Option<ffmpeg_next::format::context::Input> {
    if crate::pcm::Reader::probe(path).is_some() { return None; }
    ffmpeg_next::format::input(&path).ok()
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
        "wv" => {
            let mut ape = read_wavpack_ape(path)?;
            for k in lofty::picture::APE_PICTURE_TYPES {
                ape.remove(k);
            }
            save_ape(path, &ape)
        }
        "m4a" | "mp4" => edit::mp4(path, &Fields::new(), &Fields::new(), false),
        "mp3" => edit::mp3(path, &read(path)?, &Fields::new(), false),
        "ogg" | "oga" | "opus" => edit::ogg(path, Some(&Fields::new()), false),
        e => bail!("can't remove pictures from .{e} files"),
    }
}

/// Save the file's front cover (or, without one, its first embedded picture) beside it as folder.jpg, folder.png or folder.bmp
/// (named for what the picture is), unless the folder already has a picture of its own
/// (folder, cover or front, in any of those formats). Returns the file written, if any.
pub fn extract_cover(path: &str) -> Result<Option<std::path::PathBuf>> {
    let Some(dir) = Path::new(path).parent() else { return Ok(None) };
    if crate::art::default_image(&crate::art::images(&dir.to_string_lossy())).is_some() {
        return Ok(None);
    }
    let Some((data, ext)) = embedded_cover(path)? else { return Ok(None) };
    let dest = dir.join(format!("folder.{ext}"));
    use std::io::Write;
    let mut out = std::fs::File::create_new(&dest).with_context(|| format!("create {}", dest.display()))?;
    if let Err(e) = out.write_all(&data) {
        let _ = std::fs::remove_file(&dest);
        return Err(e).with_context(|| format!("write {}", dest.display()));
    }
    Ok(Some(dest))
}

/// The front cover in the file (or, without one, its first picture), and the ending that a file of it would have.
pub fn embedded_cover(path: &str) -> Result<Option<(Vec<u8>, &'static str)>> {
    let (data, called) = if let Some(i) = flac_info(path)? {
        let front = i.pictures.iter().position(|p| p.picture_type == 3).unwrap_or(0);
        let Some(pic) = i.pictures.into_iter().nth(front) else { return Ok(None) };
        (pic.data, pic.mime_type)
    } else if let Some(w) = wavpack_info(path, true) {
        let Some((_, bytes)) = w.pictures().min_by_key(|(front, _)| !front) else { return Ok(None) };
        (bytes.to_vec(), String::new())
    } else if let Some(d) = native_tags(path, true) {
        let Some(pic) = d.pictures.into_iter().min_by_key(|p| p.pic_type() != lofty::picture::PictureType::CoverFront) else { return Ok(None) };
        let mime = pic.mime_type().map_or("", |m| m.as_str()).to_string();
        (pic.into_data(), mime)
    } else {
        let Some(ictx) = ff_input(path) else { return Ok(None) };
        let pictures: Vec<_> = ictx.streams().filter(|s| s.disposition().contains(ffmpeg_next::format::stream::Disposition::ATTACHED_PIC)).collect();
        // FFmpeg gives the picture's type as the stream's comment.
        let front = pictures.iter().find(|s| s.metadata().get("comment") == Some("Cover (front)"));
        let Some(pic) = front.or(pictures.first()) else { return Ok(None) };
        // SAFETY: the packet belongs to the stream, which is there as long as `ictx`.
        let data = unsafe {
            let packet = &(*pic.as_ptr()).attached_pic;
            if packet.data.is_null() { Vec::new() } else { std::slice::from_raw_parts(packet.data, packet.size.max(0) as usize).to_vec() }
        };
        (data, format!("{:?}", pic.parameters().id()))
    };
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

pub fn sanitize(path: &str, s: &Sanitize) -> Result<()> {
    let current = read(path)?;
    write(path, &current, &sanitize_changes(&current, s))?;
    match s.pictures {
        Pictures::Keep => Ok(()),
        Pictures::Clear => clear_pictures(path),
        Pictures::MoveToFolder => {
            extract_cover(path)?;
            clear_pictures(path)
        }
    }
}

#[cfg(test)]
mod tests {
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

    /// The operations on FLAC files, each on a file with real audio: the audio's bytes and the
    /// comments nobody touched stay, and the time of change too.
    #[test]
    fn flac_edits_keep_the_rest() {
        use crate::flac::encoder::{Config, Encoder};
        let dir = std::env::temp_dir().join(format!("barfoo-tags-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A file whose metadata doesn't read is refused and stays as it was.
    #[test]
    fn a_damaged_flac_is_left_alone() {
        let dir = std::env::temp_dir().join(format!("barfoo-tags-damaged-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Editing through a link changes the file it points to, and leaves the link a link.
    #[cfg(unix)]
    #[test]
    fn a_linked_flac_is_edited_where_it_is() {
        let dir = std::env::temp_dir().join(format!("barfoo-tags-link-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p, link) = (dir.join("a.flac"), dir.join("b.flac"));
        std::fs::write(&p, flac_with(KEEP)).unwrap();
        std::os::unix::fs::symlink(&p, &link).unwrap();
        super::remove_all(&link.to_string_lossy()).unwrap();
        assert!(stored(&p).is_empty());
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod rewrite_live {
    /// Runs each MP3 operation on a copy and checks the audio bytes are the original's:
    /// BARFOO_REWRITE_FILE=<copy> cargo test rewrite_live -- --ignored --nocapture
    #[test]
    #[ignore]
    fn mp3_operations_keep_audio() {
        let p = std::env::var("BARFOO_REWRITE_FILE").unwrap();
        let orig = std::fs::read(&p).unwrap();
        let (s, e) = crate::mp3fix::audio_region(&orig);
        let audio = orig[s..e].to_vec();
        let tags0 = super::read(&p).unwrap();
        let check = |label: &str| {
            let d = std::fs::read(&p).unwrap();
            let (s, e) = crate::mp3fix::audio_region(&d);
            let v = if d[..3] == *b"ID3" { format!("v2.{}", d[3]) } else { "no ID3v2".into() };
            let pics = super::read_with_pictures(&p).map(|(_, n)| n).unwrap_or(0);
            println!("{label:<16} audio {}  {v}  pictures {pics}", if d[s..e] == audio[..] { "SAME" } else { "CHANGED" });
        };
        super::rewrite(&p).unwrap();
        check("rewrite");
        let mut ch = crate::titlefmt::Fields::new();
        ch.insert("title".into(), "Edited ✓".into());
        ch.insert("artist".into(), "A; B".into());
        super::write(&p, &super::read(&p).unwrap(), &ch).unwrap();
        check("tag edit");
        let back = super::read(&p).unwrap();
        println!("  title {:?} artist {:?}; other tags kept: {}", back.get("title"), back.get("artist"),
            tags0.iter().filter(|(k, _)| *k != "title" && *k != "artist").all(|(k, v)| back.get(k) == Some(v)));
        super::optimize(&p, true).unwrap();
        check("optimize");
        super::clear_pictures(&p).unwrap();
        check("remove pictures");
        super::remove_all(&p).unwrap();
        check("remove tags");
    }
}
