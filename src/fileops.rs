//! Moving, copying and renaming files by a title-formatting pattern, after foobar2000's
//! File Operations: plan first (shown as a preview), then carry out file by file.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::titlefmt;
use crate::track::Track;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Op {
    Move,
    Copy,
    Rename,
}

pub const OPS: [(Op, &str); 3] = [(Op::Move, "Move"), (Op::Copy, "Copy"), (Op::Rename, "Rename")];

pub const DEFAULT_MOVE: &str = "%album artist%/[%date% - ]%album%/[%discnumber%.]%tracknumber%. %title%";
pub const DEFAULT_RENAME: &str = "[%discnumber%.]%tracknumber%. %title%";

/// What Look up tags names a disc image.
pub const DEFAULT_DISC: &str = "[%album artist% - ]%album%";

/// One file and where it would go, or why it is left alone.
#[derive(Clone, Debug)]
pub struct Step {
    pub src: String,
    pub dst: Result<PathBuf, String>,
}

/// Work out the destinations. Disc images and cue-sheet tracks are left alone: their file
/// holds several tracks, so a per-track name means nothing.
/// `items` carries each track's fields (`tags::fields`), read once by the caller so the
/// preview can be redone on every keystroke.
pub fn plan(items: &[(Track, titlefmt::Fields)], op: Op, folder: Option<&Path>, pattern: &str) -> Vec<Step> {
    let mut seen = std::collections::HashSet::new();
    let mut steps = Vec::new();
    for (t, fields) in items {
        if !seen.insert(t.path.clone()) {
            continue;
        }
        if t.subtrack != 0 || t.path.to_lowercase().ends_with(".cue") {
            steps.push(Step { src: t.path.clone(), dst: Err("disc image or cue sheet: left alone".into()) });
            continue;
        }
        let src = Path::new(&t.path);
        let name = titlefmt::sanitize(&titlefmt::format(pattern, fields));
        let ext = src.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        let base = match (op, folder) {
            (Op::Rename, _) | (_, None) => src.parent().map(Path::to_path_buf).unwrap_or_default(),
            (_, Some(f)) => f.to_path_buf(),
        };
        let dst = base.join(format!("{name}{ext}"));
        let dst = if dst == src {
            Err("nothing to do: already named that".into())
        } else if dst.exists() {
            Err(format!("{} already exists", dst.display()))
        } else {
            Ok(dst)
        };
        steps.push(Step { src: t.path.clone(), dst });
    }
    // Two files formatting to the same name would overwrite each other.
    let mut taken = std::collections::HashSet::new();
    for s in steps.iter_mut() {
        if let Ok(d) = &s.dst {
            if !taken.insert(d.clone()) {
                s.dst = Err(format!("another selected file is also going to {}", d.display()));
            }
        }
    }
    steps
}

/// Carry out one step. Moves across file systems copy and then delete.
pub fn run(step: &Step, op: Op) -> Result<PathBuf, String> {
    let dst = step.dst.clone()?;
    if dst.exists() {
        return Err(format!("{} already exists", dst.display()));
    }
    if let Some(dir) = dst.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    let src = Path::new(&step.src);
    let copy = || -> Result<(), String> {
        std::fs::copy(src, &dst).map_err(|e| {
            let _ = std::fs::remove_file(&dst);
            format!("copy to {}: {e}", dst.display())
        })?;
        if let Ok(m) = std::fs::metadata(src).and_then(|m| m.modified()) {
            let _ = std::fs::File::options().write(true).open(&dst).and_then(|f| f.set_modified(m));
        }
        Ok(())
    };
    match op {
        Op::Copy => copy()?,
        Op::Move | Op::Rename => {
            if std::fs::rename(src, &dst).is_err() {
                copy()?;
                std::fs::remove_file(src).map_err(|e| format!("copied, but could not remove the original: {e}"))?;
            }
        }
    }
    Ok(dst)
}

/// Is this a track of a disc image (whose one file holds them all)?
pub fn on_image(t: &Track) -> bool {
    t.subtrack != 0 && t.path.to_lowercase().ends_with(".iso")
}

/// Can Look up tags name this track's file: an audio file by itself, or a disc image?
pub fn nameable(t: &Track) -> bool {
    !crate::vfs::is_remote(&t.path) && (on_image(t) || (t.subtrack == 0 && !t.path.to_lowercase().ends_with(".cue")))
}

/// The tags that are the same on every song that has them: what names a whole disc.
pub fn shared(songs: &[titlefmt::Fields]) -> titlefmt::Fields {
    let mut all = titlefmt::Fields::new();
    let mut differ = std::collections::HashSet::new();
    for (k, v) in songs.iter().flatten() {
        if all.entry(k.clone()).or_insert_with(|| v.clone()) != v {
            differ.insert(k);
        }
    }
    all.retain(|k, _| !differ.contains(k));
    all
}

/// New names in the same folder from tags: an audio file's own, or for a disc image's tracks the
/// disc's (`shared`). A file whose tags lack something the pattern needs
/// keeps its name.
pub fn plan_names(items: &[(Track, titlefmt::Fields)], pattern: &str, disc_pattern: &str) -> Vec<Step> {
    let (mut seen, mut taken) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    items
        .iter()
        .filter(|(t, _)| nameable(t) && seen.insert(t.path.as_str()))
        .map(|(t, fields)| {
            let src = Path::new(&t.path);
            let ext = src.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
            let dst = match titlefmt::complete(if on_image(t) { disc_pattern } else { pattern }, fields) {
                None => Err("the XML has no tag for part of the name".into()),
                Some(name) => {
                    let dst = src.with_file_name(format!("{}{ext}", titlefmt::sanitize(&name.replace('/', "-"))));
                    if dst == src {
                        Err("already named that".into())
                    } else if dst.exists() && !same_but_case(src, &dst) {
                        Err(format!("{} already exists", dst.file_name().unwrap_or_default().to_string_lossy()))
                    } else if !taken.insert(dst.to_string_lossy().to_lowercase()) {
                        Err("another selected file gets the same name".into())
                    } else {
                        Ok(dst)
                    }
                }
            };
            Step { src: t.path.clone(), dst }
        })
        .collect()
}

/// Windows finds a file by any spelling of its name, so a new one can seem to be there already.
fn same_but_case(a: &Path, b: &Path) -> bool {
    cfg!(windows) && a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
}

/// Rename a file within its folder, and with it the XML that holds its tags. Never copies.
pub fn rename_tagged(step: &Step) -> Result<PathBuf, String> {
    let dst = step.dst.clone()?;
    let src = Path::new(&step.src);
    let name = |p: &Path| p.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let same = same_but_case(src, &dst);
    if dst.exists() && !same {
        return Err(format!("{} already exists", name(&dst)));
    }
    let rename = |a: &Path, b: &Path| {
        std::fs::rename(a, b).map_err(|e| match e.raw_os_error() {
            Some(32) if cfg!(windows) => format!("{} is in use: stop playing it, then try again", name(a)),
            _ => format!("{}: {e}", name(a)),
        })
    };
    let undo = |e: String| {
        let _ = std::fs::rename(&dst, src);
        e
    };
    if step.src.to_lowercase().ends_with(".iso") {
        let (from, to) = (src.with_extension("xml"), dst.with_extension("xml"));
        // An XML with the new name is fine only as this disc's one and only.
        if to.exists() && !same && (from.exists() || !crate::metabase::belongs(&to, &step.src)) {
            return Err(format!("{} already exists", name(&to)));
        }
        rename(src, &dst)?;
        if from.exists() {
            rename(&from, &to).map_err(undo)?;
        }
    } else {
        rename(src, &dst)?;
        crate::metabase::file_renamed(&step.src, &dst.to_string_lossy()).map_err(|e| undo(format!("{e:#}")))?;
    }
    Ok(dst)
}

/// Remove the folder a file was moved out of, and its parents, while they are empty. Stops
/// at the library folders and at three levels.
pub fn remove_empty_folders(moved_from: &Path) {
    let roots: Vec<PathBuf> = crate::config::library().iter().filter_map(|r| r.canonicalize().ok()).collect();
    let mut dir = moved_from.parent().map(Path::to_path_buf);
    for _ in 0..3 {
        let Some(d) = dir else { break };
        if d.canonicalize().map(|c| roots.contains(&c)).unwrap_or(true) || std::fs::remove_dir(&d).is_err() {
            break;
        }
        dir = d.parent().map(Path::to_path_buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_from_tags() {
        let dir = std::env::temp_dir().join(format!("barfoo-names-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let item = |file: &str, subtrack: u32, tags: &[(&str, &str)]| {
            std::fs::write(dir.join(file), file).unwrap();
            let t = Track { path: dir.join(file).to_string_lossy().into_owned(), subtrack, ..Default::default() };
            (t, tags.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<titlefmt::Fields>())
        };
        let song = |artist: &str| [("album", "Mix"), ("artist", artist)].map(|(k, v)| (k.to_string(), v.to_string())).into_iter().collect::<titlefmt::Fields>();
        let mix = shared(&[song("One"), song("Two"), song("One")]);
        let items = vec![
            item("a.dts", 0, &[("title", "AC/DC"), ("tracknumber", "1")]),
            item("b.dts", 0, &[("tracknumber", "2")]),
            item("c.dts", 0, &[("title", "AC/DC"), ("tracknumber", "1")]),
            (item("d.iso", 1, &[]).0, mix.clone()),
            (item("d.iso", 2, &[]).0, mix.clone()),
            item("e.iso", 1, &[("album", "Solo"), ("artist", "One")]),
            item("f.cue", 1, &[("title", "x"), ("tracknumber", "1")]),
        ];
        std::fs::write(dir.join("d.xml"), "disc tags").unwrap();
        std::fs::write(dir.join("One - Solo.xml"), "<root><store id=\"other\"/></root>").unwrap();
        let store = |id: &str, v: &str| format!("<store id=\"{id}\" type=\"FILE\"><track id=\"0\"><meta name=\"COMMENT\" value=\"{v}\"/></track></store>");
        std::fs::write(dir.join("barfoo.xml"), format!("<root>{}{}{}</root>", store("01. AC-DC.dts", "stale"), store("a.dts", "mine"), store("c.dts", "c"))).unwrap();
        let steps = plan_names(&items, DEFAULT_RENAME, DEFAULT_DISC);
        assert_eq!(steps.len(), 5, "one per file, none for a cue sheet");
        assert_eq!(steps[0].dst.as_ref().unwrap(), &dir.join("01. AC-DC.dts"));
        assert!(steps[1].dst.is_err() && steps[2].dst.is_err());
        assert_eq!(steps[3].dst.as_ref().unwrap(), &dir.join("Mix.iso"), "its songs have different artists");
        assert_eq!(steps[4].dst.as_ref().unwrap(), &dir.join("One - Solo.iso"));
        rename_tagged(&steps[0]).unwrap();
        assert!(dir.join("01. AC-DC.dts").exists() && !dir.join("a.dts").exists());
        let xml = std::fs::read_to_string(dir.join("barfoo.xml")).unwrap();
        assert!(xml.contains("mine") && !xml.contains("stale") && !xml.contains("a.dts") && xml.contains("c.dts"), "{xml}");
        rename_tagged(&steps[3]).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("Mix.xml")).unwrap(), "disc tags");
        assert!(dir.join("Mix.iso").exists() && !dir.join("d.iso").exists() && !dir.join("d.xml").exists());
        assert!(rename_tagged(&steps[4]).unwrap_err().contains("already exists"), "another disc's XML has that name");
        assert!(dir.join("e.iso").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn move_and_rename() {
        let root = std::env::temp_dir().join(format!("barfoo-fileops-{}", std::process::id()));
        let src_dir = root.join("in");
        std::fs::create_dir_all(&src_dir).unwrap();
        let mk = |name: &str, title: &str, n: &str| {
            let p = src_dir.join(name);
            std::fs::write(&p, title).unwrap();
            let t = Track { path: p.to_string_lossy().into_owned(), ..Default::default() };
            let mut f = titlefmt::Fields::new();
            for (k, v) in [("artist", "Band"), ("album", "Record"), ("title", title), ("tracknumber", n)] {
                f.insert(k.into(), v.into());
            }
            (t, f)
        };
        let items = vec![mk("a.flac", "One", "1"), mk("b.flac", "Two", "2"), mk("c.flac", "One", "1")];
        let dest = root.join("out");
        let steps = super::plan(&items, Op::Move, Some(&dest), DEFAULT_MOVE);
        assert_eq!(steps[0].dst.as_ref().unwrap(), &dest.join("Band/Record/01. One.flac"));
        assert!(steps[2].dst.is_err(), "a clash is refused");
        for s in steps.iter().filter(|s| s.dst.is_ok()) {
            run(s, Op::Move).unwrap();
            remove_empty_folders(Path::new(&s.src));
        }
        assert_eq!(std::fs::read_to_string(dest.join("Band/Record/02. Two.flac")).unwrap(), "Two");
        assert!(src_dir.join("c.flac").exists() && !src_dir.join("a.flac").exists());
        // Rename in place.
        let moved = vec![(Track { path: dest.join("Band/Record/02. Two.flac").to_string_lossy().into_owned(), ..Default::default() }, items[1].1.clone())];
        let steps = super::plan(&moved, Op::Rename, None, "%title% - %artist%");
        run(&steps[0], Op::Rename).unwrap();
        assert!(dest.join("Band/Record/Two - Band.flac").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}

