/// One playlist entry with its cached metadata.
#[derive(Clone, Debug, Default)]
pub struct Track {
    pub id: i64,
    pub path: String,
    /// Track within a disc image or a cue sheet (0 for ordinary files). SACD: 1000 + n for the multichannel area.
    pub subtrack: u32,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub track_no: String,
    pub year: String,
    /// Album artist from the tags (empty when there is none; `artist` then stands in).
    pub album_artist: String,
    /// Disc number ("1", "2"...; empty when the tags don't say).
    pub disc: String,
    pub duration: f64,
    pub codec: String,
    pub rate: u32,
    pub bits: u8,
    pub channels: u16,
    /// Time range within the file, for cue-sheet tracks (`end` 0.0 = whole file).
    pub start: f64,
    pub end: f64,
    pub genre: String,
    pub composer: String,
    pub comment: String,
    /// Average bitrate in kbit/s (0 when unknown).
    pub bitrate: u32,
    /// Size in bytes (for disc-image and cue tracks, this track's share).
    pub size: u64,
    /// ReplayGain as tagged ("-6.54 dB", "0.987654"; empty when absent).
    pub track_gain: String,
    pub track_peak: String,
    pub album_gain: String,
    pub album_peak: String,
}

impl Track {
    /// DSD in a WavPack file: listed as 8-bit samples at the rate of the DSD's bytes, which no
    /// PCM is.
    pub fn is_dsd_wavpack(&self) -> bool {
        self.codec == "wavpack" && self.bits == 8 && self.rate >= 352_800
    }

    pub fn display_title(&self) -> String {
        if !self.title.is_empty() {
            return self.title.clone();
        }
        match file_name(&self.path) {
            name if name.is_empty() => self.path.clone(),
            name => name,
        }
    }
}

/// The number that a text begins with ("3", "3/12": 3).
pub fn leading_number(text: &str) -> Option<u32> {
    let text = text.trim();
    text[..text.bytes().take_while(u8::is_ascii_digit).count()].parse().ok()
}

/// The last part of a path ("" where there is none).
pub fn file_name(path: impl AsRef<std::path::Path>) -> String {
    path.as_ref().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub fn fmt_time(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// What a search looks through, in the order `Query` lays it out.
const SEARCHED: [&[&str]; 6] = [&["artist"], &["title"], &["album"], &["year", "date"], &["codec"], &["path", "file"]];

/// A search made ready for many tracks. Each word must appear somewhere in the track (artist, title, album, year, codec or file path), ignoring
/// case; `field:value` limits a word to one field and a leading '-' excludes it. Shared by the search window and the companion app.
pub struct Query {
    words: Vec<Word>,
    /// The track being looked at in lower case, and where each part of `SEARCHED` begins.
    text: String,
    parts: [usize; 7],
}

struct Word {
    exclude: bool,
    text: String,
    /// Only in this part of `SEARCHED`.
    part: Option<usize>,
}

impl Query {
    pub fn new(query: &str) -> Self {
        let word = |word: &str| {
            let (exclude, word) = match word.strip_prefix('-') {
                Some(rest) if !rest.is_empty() => (true, rest),
                _ => (false, word),
            };
            let mut text = word.to_lowercase();
            let field = text.split_once(':').filter(|(_, value)| !value.is_empty()).and_then(|(field, _)| SEARCHED.iter().position(|names| names.contains(&field)));
            if field.is_some() {
                text.drain(..=text.find(':').unwrap());
            }
            Word { exclude, text, part: field }
        };
        Query { words: query.split_whitespace().map(word).collect(), text: String::new(), parts: [0; 7] }
    }

    /// Does the track match every word?
    pub fn fits(&mut self, t: &Track) -> bool {
        let named;
        let title = if t.title.is_empty() {
            named = t.display_title();
            &named
        } else {
            &t.title
        };
        self.text.clear();
        for (part, at) in [&t.artist, title, &t.album, &t.year, &t.codec, &t.path].into_iter().zip(&mut self.parts[1..]) {
            push_lower(part, &mut self.text);
            // No word has a space in it: none is found across two parts.
            self.text.push(' ');
            *at = self.text.len();
        }
        self.words.iter().all(|w| {
            let text = w.part.map_or(&self.text[..], |p| &self.text[self.parts[p]..self.parts[p + 1]]);
            text.contains(&w.text) != w.exclude
        })
    }
}

/// `to_lowercase` onto `out`, a stretch of plain letters at a time.
fn push_lower(s: &str, out: &mut String) {
    // What this one becomes depends on where it is in the word.
    if s.contains('Σ') {
        return out.push_str(&s.to_lowercase());
    }
    let mut rest = s;
    while !rest.is_empty() {
        let plain = rest.bytes().take_while(u8::is_ascii).count();
        let (now, after) = rest.split_at(plain);
        let from = out.len();
        out.push_str(now);
        out[from..].make_ascii_lowercase();
        let mut chars = after.chars();
        out.extend(chars.next().into_iter().flat_map(char::to_lowercase));
        rest = chars.as_str();
    }
}

/// `Query` for one track.
#[cfg(test)]
pub fn matches(t: &Track, query: &str) -> bool {
    Query::new(query).fits(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query() {
        let t = Track { artist: "Pink Floyd".into(), title: "Time".into(), album: "The Dark Side of the Moon".into(), year: "1973".into(), codec: "flac".into(), path: "/m/pf/04 Time.flac".into(), ..Default::default() };
        assert!(matches(&t, "pink time"));
        assert!(matches(&t, "FLOYD 1973"));
        assert!(matches(&t, "album:dark"));
        assert!(!matches(&t, "artist:dark"));
        assert!(!matches(&t, "floyd -moon"));
        assert!(matches(&t, "floyd -wall"));
        assert!(!matches(&t, "zeppelin"));
        // A field that isn't one, or has nothing after it, is text like any other.
        assert!(matches(&t, "date:1973 file:04 file:m/pf -path:0x title:TIME"));
        assert!(!matches(&t, "comment:x") && !matches(&t, "artist:") && matches(&t, "-comment:x -artist:"));
        // One after the other, with other letters, and without a title.
        let mut q = Query::new("ÉMILE -title:b");
        assert!(q.fits(&Track { artist: "émile".into(), title: "A".into(), ..Default::default() }));
        assert!(!q.fits(&Track { artist: "Emile".into(), title: "A".into(), ..Default::default() }));
        assert!(!q.fits(&Track { path: "/x/Émile B.flac".into(), ..Default::default() }));
        assert!(Query::new("").fits(&t));
        for s in ["", "abC", "É", "ÉA", "aÉB", "İx", "ΟΔΟΣ Α", "ΣΑ", "ẞß日本 X", "ǅ"] {
            let mut lower = "X".to_string();
            push_lower(s, &mut lower);
            assert_eq!(lower[1..], s.to_lowercase());
        }
    }
}
