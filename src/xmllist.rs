//! Opening a tag XML (the file barfoo keeps beside a disc image) as if it were a playlist: it
//! stands for the disc, or for the audio files, whose tags it holds.

use std::path::{Path, PathBuf};

pub fn is_xml(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".xml")
}

/// The disc or files an XML belongs to:
/// - the ISO beside it with the same name, or the Blu-ray folder it is in;
/// - for a folder's barfoo.xml, the files it has tags for;
/// - else the ISO beside it that it was written for, whatever its name.
pub fn music(xml: &str) -> anyhow::Result<Vec<PathBuf>> {
    let path = Path::new(xml);
    let dir = path.parent().unwrap_or(Path::new(""));
    if crate::vfs::is_remote(xml) {
        let iso = path.with_extension("iso");
        anyhow::ensure!(crate::vfs::is_file(&iso.to_string_lossy()), "no ISO with the same name beside it");
        return Ok(vec![iso]);
    }
    // Added by a bare name, the folder is the current one.
    let here = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let mut isos: Vec<PathBuf> = std::fs::read_dir(here)?
        .flatten()
        .map(|e| dir.join(e.file_name()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("iso")) && p.is_file())
        .collect();
    isos.sort();
    let stem = |p: &Path| p.file_stem().map(|s| s.to_string_lossy().to_lowercase());
    if let Some(iso) = isos.iter().find(|p| stem(p) == stem(path)) {
        return Ok(vec![iso.clone()]);
    }
    let index = dir.join("BDMV").join("index.bdmv");
    if index.is_file() {
        return Ok(vec![index]);
    }
    let text = crate::vfs::read_to_string(xml)?;
    let doc = roxmltree::Document::parse(&text)?;
    let stores: Vec<(&str, &str)> = doc
        .root_element()
        .children()
        .filter(|n| n.has_tag_name("store"))
        .map(|n| (n.attribute("type").unwrap_or(""), n.attribute("id").unwrap_or("")))
        .collect();
    anyhow::ensure!(!stores.is_empty(), "not a tag file of a disc or a folder");
    // Names only: a file is looked for beside the XML and nowhere else.
    let files: Vec<PathBuf> = stores
        .iter()
        .filter(|(kind, name)| *kind == "FILE" && Path::new(name).file_name().is_some_and(|n| n == *name))
        .map(|(_, name)| dir.join(name))
        .filter(|p| p.is_file())
        .collect();
    if !files.is_empty() {
        return Ok(files);
    }
    let ours = |iso: &PathBuf| crate::metabase::store_id(&iso.to_string_lossy()).is_some_and(|id| stores.iter().any(|s| s.1.eq_ignore_ascii_case(&id)));
    match isos.into_iter().find(ours) {
        Some(iso) => {
            crate::errlog::report(xml, "its disc was added without these tags: give the XML file the same name as the ISO to use them");
            Ok(vec![iso])
        }
        None => anyhow::bail!("the ISO it belongs to isn't beside it"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_music() {
        let dir = std::env::temp_dir().join(format!("barfoo-xml-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("Movie/BDMV")).unwrap();
        for f in ["Album.ISO", "Other.iso", "a.dts", "Movie/BDMV/index.bdmv", "Album.xml", "Movie/Movie.xml"] {
            std::fs::write(dir.join(f), b"").unwrap();
        }
        let store = |id: &str| format!("<store id=\"{id}\" type=\"FILE\"/>");
        std::fs::write(dir.join("barfoo.xml"), format!("<root>{}{}{}</root>", store("a.dts"), store("gone.dts"), store("../a.dts"))).unwrap();
        std::fs::write(dir.join("lost.xml"), "<root><store id=\"AB\" type=\"BD\"/></root>").unwrap();
        std::fs::write(dir.join("page.xml"), "<html/>").unwrap();
        let of = |f: &str| music(&dir.join(f).to_string_lossy()).map_err(|e| e.to_string());
        assert_eq!(of("Album.xml"), Ok(vec![dir.join("Album.ISO")]));
        assert_eq!(of("Movie/Movie.xml"), Ok(vec![dir.join("Movie").join("BDMV").join("index.bdmv")]));
        assert_eq!(of("barfoo.xml"), Ok(vec![dir.join("a.dts")]));
        assert!(of("lost.xml").unwrap_err().contains("isn't beside it"));
        assert!(of("page.xml").unwrap_err().contains("not a tag file"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
