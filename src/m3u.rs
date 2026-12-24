//! M3U playlist files (.m3u, .m3u8): a text file naming one music file per line. Opening one
//! adds the files it names, in its order; tags are read from the files, not from the playlist.

use std::path::PathBuf;

/// What a playlist file names.
#[derive(Debug, Default)]
pub struct List {
    /// The files (and folders) that are there, in order. One named twice is in here twice.
    pub found: Vec<PathBuf>,
    /// Lines whose file isn't there.
    pub missing: Vec<String>,
    /// Internet addresses, which barfoo doesn't play.
    pub streams: usize,
}

impl List {
    /// What had to be left out, for the problem log; None when nothing was.
    pub fn problem(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(first) = self.missing.first() {
            let total = self.found.len() + self.missing.len();
            parts.push(format!("{} of {total} files not found, the first: {first}", self.missing.len()));
        }
        if self.streams > 0 {
            parts.push(format!("{} internet stream(s) left out: barfoo plays files only", self.streams));
        }
        if parts.is_empty() && self.found.is_empty() {
            parts.push("the playlist file names no music".into());
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

pub fn is_m3u(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    p.ends_with(".m3u") || p.ends_with(".m3u8")
}

/// The text of a playlist file. UTF-8 or UTF-16 when it is that, else Windows-1252: what most
/// Windows programs write into a plain .m3u.
fn text(raw: &[u8]) -> String {
    let utf16 = |b: &[u8], unit: fn([u8; 2]) -> u16| {
        String::from_utf16_lossy(&b.chunks_exact(2).map(|c| unit([c[0], c[1]])).collect::<Vec<_>>())
    };
    match raw {
        [0xff, 0xfe, rest @ ..] => return utf16(rest, u16::from_le_bytes),
        [0xfe, 0xff, rest @ ..] => return utf16(rest, u16::from_be_bytes),
        _ => {}
    }
    let raw = raw.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(raw);
    match std::str::from_utf8(raw) {
        Ok(s) => s.to_string(),
        Err(_) => raw.iter().map(|b| windows_1252(*b)).collect(),
    }
}

/// Latin-1, but for 0x80 to 0x9f: curly quotes, dashes, the euro sign and so on.
fn windows_1252(b: u8) -> char {
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}',
        '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
    ];
    match b {
        0x80..=0x9f => HIGH[(b - 0x80) as usize],
        _ => b as char,
    }
}

/// The path in a `file:` address: `file:///C:/Music/a%20b.mp3`, `file:///home/me/a.mp3`,
/// `file://server/share/a.mp3`.
fn file_url(rest: &str) -> String {
    let rest = unescape(rest);
    let Some(after) = rest.strip_prefix("//") else { return rest };
    let after = after.strip_prefix("localhost/").map_or_else(|| after.to_string(), |p| format!("/{p}"));
    match after.strip_prefix('/') {
        // /C:/Music: the drive starts the path.
        Some(p) if p.as_bytes().get(1) == Some(&b':') => p.to_string(),
        Some(_) => after,
        None => format!("//{after}"),
    }
}

/// `%20` and the like, as in web addresses.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let digit = |i: usize| b.get(i).and_then(|c| (*c as char).to_digit(16));
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        match (b[i], digit(i + 1), digit(i + 2)) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
            }
            (c, _, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

/// The file a line names, if it is there: as written, or beside the playlist file. A playlist
/// made on Windows has `\` between folders, which other systems don't take.
fn locate(dir: &str, name: &str) -> Option<PathBuf> {
    let at = |name: &str| {
        let p = if crate::vfs::is_remote(name) { name.to_string() } else { crate::vfs::join(dir, name) };
        let p = crate::vfs::exists(&p).then(|| PathBuf::from(p))?;
        // Windows: `C:\Lists\../Music/a.mp3` as `C:\Music\a.mp3`, the name the file has when it is
        // added by itself.
        Some(if cfg!(windows) { std::path::absolute(&p).unwrap_or(p) } else { p })
    };
    at(name).or_else(|| (!cfg!(windows) && name.contains('\\')).then(|| at(&name.replace('\\', "/"))).flatten())
}

/// Read a playlist file.
pub fn read(path: &str) -> anyhow::Result<List> {
    let raw = crate::vfs::read(path)?;
    let dir = match path.rfind(|c| c == '/' || (cfg!(windows) && c == '\\')) {
        Some(i) => &path[..=i],
        None => "",
    };
    let mut list = List::default();
    for line in text(&raw).lines() {
        let line = line.trim().trim_matches('"');
        // #EXTM3U, #EXTINF and other remarks.
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let name = match line.split_once(':') {
            Some((scheme, rest)) if scheme.eq_ignore_ascii_case("file") => file_url(rest),
            Some((_, rest)) if rest.starts_with("//") && !crate::vfs::is_remote(line) => {
                list.streams += 1;
                continue;
            }
            _ => line.to_string(),
        };
        match locate(dir, &name) {
            Some(p) => list.found.push(p),
            None => list.missing.push(name),
        }
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for a test, with these (empty) files in it.
    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("barfoo-m3u-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for f in files {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
        dir
    }

    fn names(l: &List) -> Vec<String> {
        l.found.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn names_are_recognised() {
        assert!(is_m3u("a.m3u") && is_m3u("C:\\x\\A.M3U8"));
        assert!(!is_m3u("a.mp3") && !is_m3u("m3u"));
    }

    #[test]
    fn order_remarks_and_missing_files() {
        let dir = folder("order", &["b.mp3", "sub/a.flac", "c.mp3"]);
        let list = dir.join("list.m3u");
        let whole = dir.join("c.mp3");
        std::fs::write(&list, format!("\u{feff}#EXTM3U\r\n#EXTINF:12,X - Y\r\nsub/a.flac\r\n\r\nb.mp3\r\ngone.mp3\r\n{}\r\nb.mp3\r\nhttp://radio.example/live\r\n", whole.display())).unwrap();
        let l = read(&list.to_string_lossy()).unwrap();
        assert_eq!(names(&l), ["a.flac", "b.mp3", "c.mp3", "b.mp3"]);
        assert_eq!((l.missing.as_slice(), l.streams), (["gone.mp3".to_string()].as_slice(), 1));
        assert!(l.problem().unwrap().starts_with("1 of 5 files not found, the first: gone.mp3; 1 internet"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn backslashes() {
        let dir = folder("slash", &["sub/a.flac"]);
        let list = dir.join("list.m3u");
        std::fs::write(&list, "sub\\a.flac\n.\\sub\\a.flac\n").unwrap();
        assert_eq!(names(&read(&list.to_string_lossy()).unwrap()), ["a.flac", "a.flac"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn encodings() {
        assert_eq!(text("Bj\u{f6}rk.mp3".as_bytes()), "Björk.mp3");
        assert_eq!(text(b"Bj\xf6rk \x96 It\x92s.mp3"), "Björk – It’s.mp3");
        assert_eq!(text(b"\xff\xfeB\0\xf6\0"), "Bö");
        assert_eq!(text(b"\xfe\xff\0B\0\xf6"), "Bö");
    }

    #[test]
    fn file_addresses() {
        assert_eq!(file_url("///C:/My%20Music/100%25.mp3"), "C:/My Music/100%.mp3");
        assert_eq!(file_url("///home/me/a.mp3"), "/home/me/a.mp3");
        assert_eq!(file_url("//localhost/home/a.mp3"), "/home/a.mp3");
        assert_eq!(file_url("//nas/music/a.mp3"), "//nas/music/a.mp3");
    }

    #[test]
    fn empty() {
        assert_eq!(List::default().problem().unwrap(), "the playlist file names no music");
    }
}
