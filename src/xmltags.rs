//! An existing metabase XML file as a tagging source: the tags (and ReplayGain) of a disc's
//! tracks, read from a file such as the one foobar2000's SACD plugin writes for a DVD-Audio
//! disc ("Album.xml"), wherever it is and whatever it is called.
//!
//! ```text
//! <root><store id="…" type="DVDA" version="1.2">
//!   <track id="1.3.2"><meta name="TITLE" value="…"/><meta name="dvda_title" value="3"/>…
//! ```
//!
//! The tracks are matched to disc tracks by their ids, not by title or length: the XML's own
//! numbering (DVD-Audio "titleset.title.track", SACD and Blu-ray numbers) is turned into
//! barfoo's. The disc's own XML (Album.xml beside the image) is what the tags are written to.

use crate::metabase;
use crate::musicbrainz::{MbTrack, Mapping, Medium, Release};
use crate::titlefmt::Fields;
use crate::track::Track;
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};

/// The number at the start of a text ("3", "3/12").
fn num(text: &str) -> Option<u32> {
    let digits: String = text.trim().chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn most_common(values: impl Iterator<Item = String>) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for v in values.filter(|v| !v.is_empty()) {
        match counts.iter_mut().find(|(c, _)| *c == v) {
            Some((_, n)) => *n += 1,
            None => counts.push((v, 1)),
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).map(|(v, _)| v).unwrap_or_default()
}

/// A track's tags, the way the metabase code names them (foobar2000 names, lower case, several
/// values joined with "; "). The disc structure (`dvda_title`...) isn't tags.
fn fields_of(track: roxmltree::Node) -> Fields {
    let mut f = Fields::new();
    for e in track.children().filter(|n| n.is_element()) {
        if !(e.has_tag_name("meta") || e.has_tag_name("replaygain")) {
            continue;
        }
        let (Some(name), Some(value)) = (e.attribute("name"), e.attribute("value")) else { continue };
        if name.to_lowercase().starts_with("dvda_") {
            continue;
        }
        let value = if e.has_tag_name("meta") {
            value.split(';').map(str::trim).filter(|v| !v.is_empty()).collect::<Vec<_>>().join("; ")
        } else {
            value.trim().to_string()
        };
        if !value.is_empty() {
            f.insert(metabase::field_name(name), value);
        }
    }
    f
}

/// barfoo's number for an XML track: DVD-Audio's titleset·10000 + title·100 + track (from the
/// `dvda_` entries, else from an id such as "1.3.2"); for SACD and Blu-ray the id itself.
fn key_of(kind: &str, track: roxmltree::Node) -> Option<u32> {
    if kind != "DVDA" {
        return num(track.attribute("id")?);
    }
    let meta = |name: &str| {
        track
            .children()
            .filter(|n| n.has_tag_name("meta"))
            .find(|n| n.attribute("name").is_some_and(|a| a.eq_ignore_ascii_case(name)))
            .and_then(|n| n.attribute("value"))
            .and_then(num)
    };
    let (ts, title, tr) = match (meta("dvda_titleset"), meta("dvda_title"), meta("dvda_track")) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => {
            let parts: Vec<u32> = track.attribute("id")?.split('.').filter_map(|p| p.trim().parse().ok()).collect();
            match parts[..] {
                [a, b, c] => (a, b, c),
                _ => return None,
            }
        }
    };
    Some(ts * 10000 + title * 100 + tr)
}

/// Read the XML file at `path` as a release.
pub fn read(path: &str) -> Result<Release> {
    let text = crate::vfs::read_to_string(path).with_context(|| format!("could not read {path}"))?;
    let doc = roxmltree::Document::parse(&text).with_context(|| format!("{path} is not a valid XML file"))?;
    let stores: Vec<_> = doc.root_element().children().filter(|n| n.has_tag_name("store")).collect();
    if stores.is_empty() {
        bail!("That XML file has no <store>: it isn't a disc metabase file.");
    }
    let Some(store) = stores.iter().find(|s| s.attribute("type").is_some_and(|t| t != "FILE")) else {
        bail!("That XML file holds tags for single files (barfoo.xml), not for a disc's tracks.");
    };
    let kind = store.attribute("type").unwrap_or("").to_string();
    let format = match kind.as_str() {
        "DVDA" => "DVD-Audio",
        "DVDV" => "DVD-Video",
        "SACD" => "SACD",
        "BD" => "Blu-ray",
        _ => "",
    };
    let mut rows: Vec<(Fields, Option<u32>)> =
        store.children().filter(|n| n.has_tag_name("track")).map(|t| (fields_of(t), key_of(&kind, t))).collect();
    rows.retain(|(f, _)| !f.is_empty());
    if rows.is_empty() {
        bail!("That XML file has no tags for any track.");
    }
    // Discs in order, each with its tracks in order.
    let mut media: Vec<Medium> = Vec::new();
    for (i, (f, key)) in rows.into_iter().enumerate() {
        let disc = f.get("discnumber").and_then(|d| num(d)).unwrap_or(1);
        let position = f.get("tracknumber").and_then(|n| num(n)).unwrap_or(i as u32 + 1);
        let at = match media.iter().position(|m| m.position == disc) {
            Some(at) => at,
            None => {
                media.push(Medium { position: disc, format: format.into(), ..Default::default() });
                media.len() - 1
            }
        };
        media[at].tracks.push(MbTrack {
            position,
            title: f.get("title").cloned().unwrap_or_default(),
            artist: f.get("artist").cloned().unwrap_or_default(),
            key,
            raw: Some(f),
            ..Default::default()
        });
    }
    media.sort_by_key(|m| m.position);
    for m in &mut media {
        m.tracks.sort_by_key(|t| t.position);
    }
    let all = || media.iter().flat_map(|m| &m.tracks).filter_map(|t| t.raw.as_ref());
    let same = |name: &str| {
        let v: Vec<String> = all().map(|f| f.get(name).cloned().unwrap_or_default()).collect();
        if !v.is_empty() && v.iter().all(|x| *x == v[0]) { v[0].clone() } else { String::new() }
    };
    let artist = [same("album artist"), same("artist")].into_iter().find(|a| !a.is_empty()).unwrap_or_default();
    let title = most_common(all().map(|f| f.get("album").cloned().unwrap_or_default()));
    let date = most_common(all().map(|f| f.get("date").cloned().unwrap_or_default()));
    Ok(Release { id: path.to_string(), title, artist, date, media, xml: kind, ..Default::default() })
}

/// Which XML track goes with which of the selected tracks, by id. Each selected track is given
/// as its disc's kind ("DVDA", "SACD", "BD") and the number the XML would use for it, or None
/// when it isn't a disc track. None when no track matches (the caller falls back to matching by
/// position, title and length).
fn map_keys(keys: &[Option<(String, u32)>], r: &Release) -> Option<Mapping> {
    let mut pairs = vec![None; keys.len()];
    let mut used = HashSet::new();
    for (p, k) in pairs.iter_mut().zip(keys) {
        let Some((kind, id)) = k else { continue };
        if *kind != r.xml {
            continue;
        }
        let found = r.media.iter().enumerate().find_map(|(m, med)| med.tracks.iter().position(|t| t.key == Some(*id)).map(|t| (m, t)));
        if let Some(mt) = found {
            if used.insert(mt) {
                *p = Some(mt);
            }
        }
    }
    let matched = pairs.iter().flatten().count();
    (matched > 0).then(|| Mapping { pairs, score: matched as f64 / keys.len().max(1) as f64 })
}

/// Match the selected tracks to the release's by their disc track ids.
pub fn map(tracks: &[Track], r: &Release) -> Option<Mapping> {
    let mut kinds: HashMap<&str, Option<(&'static str, u32)>> = HashMap::new();
    let keys: Vec<Option<(String, u32)>> = tracks
        .iter()
        .map(|t| {
            if t.subtrack == 0 {
                return None;
            }
            let kind = *kinds.entry(t.path.as_str()).or_insert_with(|| metabase::disc_kind(&t.path));
            kind.map(|k| (k.0.to_string(), metabase::disc_track_id(k, t.subtrack)))
        })
        .collect();
    map_keys(&keys, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version="1.0" encoding="utf-8"?><!--DVD-Audio metabase file--><root><store id="5D60D7063668F56458BA8D3B18DE45BD" type="DVDA" version="1.2"><track id="1.1.1"><meta name="TITLE" value="ELS Surround Intro"/><meta name="TRACKNUMBER" value="1"/><meta name="dvda_title" value="1"/><meta name="dvda_titleset" value="1"/><meta name="dvda_track" value="1"/></track><track id="1.3.2"><meta name="ARTIST" value="Doobie Brothers"/><meta name="TITLE" value="China Grove DVD Audio "/><meta name="TRACKNUMBER" value="5"/><meta name="dvda_title" value="3"/><meta name="dvda_titleset" value="1"/><meta name="dvda_track" value="2"/></track><track id="1.3.3"><meta name="ARTIST" value="Foo Fighters"/><meta name="TITLE" value="Over &amp; Out DVD Audio"/><meta name="TRACKNUMBER" value="6"/><meta name="dvda_title" value="3"/><meta name="dvda_titleset" value="1"/><meta name="dvda_track" value="3"/></track></store></root>"#;

    fn sample() -> Release {
        let p = std::env::temp_dir().join(format!("barfoo-xml-test-{}-{:?}.xml", std::process::id(), std::thread::current().id()));
        std::fs::write(&p, SAMPLE).unwrap();
        let r = read(&p.to_string_lossy());
        let _ = std::fs::remove_file(&p);
        r.unwrap()
    }

    #[test]
    fn reads_a_dvd_audio_file() {
        let r = sample();
        assert_eq!((r.xml.as_str(), r.media.len(), r.track_count()), ("DVDA", 1, 3));
        assert_eq!(r.media[0].format, "DVD-Audio");
        let t = &r.media[0].tracks;
        // titleset·10000 + title·100 + track
        assert_eq!((t[0].key, t[1].key, t[2].key), (Some(10101), Some(10302), Some(10303)));
        assert_eq!((t[1].position, t[1].title.as_str()), (5, "China Grove DVD Audio"));
        let raw = t[2].raw.as_ref().unwrap();
        assert_eq!(raw.get("title").map(String::as_str), Some("Over & Out DVD Audio"));
        assert_eq!(raw.get("artist").map(String::as_str), Some("Foo Fighters"));
        // The disc structure isn't tags.
        assert!(raw.keys().all(|k| !k.starts_with("dvda_")));
        assert!(crate::musicbrainz::tags(&r, 0, 2).contains_key("tracknumber"));
    }

    #[test]
    fn matches_by_disc_track_number() {
        let r = sample();
        let dvda = |n: u32| Some(("DVDA".to_string(), n));
        let keys = vec![dvda(10303), None, dvda(10101), dvda(99999), Some(("SACD".to_string(), 10101))];
        let m = map_keys(&keys, &r).unwrap();
        assert_eq!(m.pairs, vec![Some((0, 2)), None, Some((0, 0)), None, None]);
        assert!((m.score - 0.4).abs() < 1e-9);
        // Nothing in common: the caller matches another way.
        assert!(map_keys(&[dvda(7)], &r).is_none());
    }

    #[test]
    fn dotted_ids_without_dvda_entries() {
        let doc = roxmltree::Document::parse(r#"<track id="2.4.7"><meta name="TITLE" value="x"/></track>"#).unwrap();
        assert_eq!(key_of("DVDA", doc.root_element()), Some(20407));
        assert_eq!(key_of("SACD", roxmltree::Document::parse(r#"<track id="12"/>"#).unwrap().root_element()), Some(12));
    }
}
