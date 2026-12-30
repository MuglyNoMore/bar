//! APEv2, the tag at the end of a WavPack file, and an ID3v1 tag behind it. An edit writes only that end again: the audio is never touched. Items
//! that aren't changed keep their bytes and their order.

use super::edit::{self, InPlace};
use super::id3::{old_fields, V1};
use super::{field_name, latin_or_utf8};
use anyhow::{ensure, Context, Result};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

pub(super) struct Item {
    /// As stored.
    name: Vec<u8>,
    flags: u32,
    value: Vec<u8>,
}

/// What a file has at its end.
#[derive(Default)]
pub(super) struct Tag {
    pub items: Vec<Item>,
    /// Where the audio ends.
    start: u64,
    /// The file has an APEv2 tag.
    there: bool,
    v1: Option<V1>,
}

/// The names of items that hold a picture, by ID3v2's number of its kind.
const PICTURES: [&str; 21] = [
    "Other", "Png Icon", "Icon", "Front", "Back", "Leaflet", "Media", "Lead Artist", "Artist", "Conductor", "Band", "Composer", "Lyricist", "Recording Location",
    "During Recording", "During Performance", "Video Capture", "Fish", "Illustration", "Band Logotype", "Publisher Logotype",
];

fn picture_kind(key: &str) -> Option<u8> {
    let key = key.to_ascii_lowercase();
    let kind = key.strip_prefix("cover art (")?.strip_suffix(')')?;
    PICTURES.iter().position(|p| p.eq_ignore_ascii_case(kind)).map(|n| n as u8)
}

impl Item {
    pub fn text(key: &str, value: &str) -> Result<Item> {
        let ok = (2..=255).contains(&key.len()) && key.bytes().all(|b| (0x20..0x7f).contains(&b)) && !["ID3", "TAG", "OggS", "MP+"].iter().any(|k| k.eq_ignore_ascii_case(key));
        ensure!(ok, "APEv2 tags can't have a field called {key}");
        Ok(Item { name: key.into(), flags: 0, value: value.as_bytes().to_vec() })
    }

    pub fn picture(p: &crate::demux::Picture) -> Item {
        let kind = PICTURES.get(usize::from(p.kind)).unwrap_or(&PICTURES[0]);
        // Before the bytes comes the name of a file, whose ending says what it is.
        let ending = match p.mime.strip_prefix("image/").unwrap_or("") {
            "jpeg" | "" => "jpg",
            other => other,
        };
        let value = [format!("{kind}.{ending}\0").as_bytes(), &p.data].concat();
        Item { name: format!("Cover Art ({kind})").into(), flags: 1 << 1, value }
    }

    pub fn key(&self) -> String {
        latin_or_utf8(&self.name)
    }

    /// Several values are separated by zeros.
    pub fn as_text(&self) -> Option<String> {
        (self.flags >> 1 & 3 == 0 && picture_kind(&self.key()).is_none()).then(|| latin_or_utf8(&self.value))
    }

    /// Its kind and its bytes, behind a file name that ends with a zero.
    pub fn as_picture(&self) -> Option<(u8, &[u8])> {
        let kind = picture_kind(&self.key())?;
        let start = self.value.iter().position(|&v| v == 0)? + 1;
        (start < self.value.len()).then_some((kind, &self.value[start..]))
    }
}

fn le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

impl Tag {
    /// Without `pictures` they are passed over: such a tag can't be written.
    pub fn read(r: &mut (impl Read + Seek), pictures: bool) -> Result<Tag> {
        let mut tag = Tag::default();
        tag.load(r, pictures)?;
        Ok(tag)
    }

    /// For showing it: of a damaged tag what comes before the damage. Only a file that can't be read is an error.
    pub fn look(r: &mut (impl Read + Seek), pictures: bool) -> Result<Tag> {
        let mut tag = Tag::default();
        match tag.load(r, pictures) {
            Err(e) if e.is::<std::io::Error>() && !crate::demux::io::cut_off(&e) => Err(e),
            _ => Ok(tag),
        }
    }

    fn load(&mut self, r: &mut (impl Read + Seek), pictures: bool) -> Result<()> {
        let len = r.seek(SeekFrom::End(0))?;
        // Both tags' ends in one read.
        let n = len.min(160);
        let mut tail = vec![0; n as usize];
        r.seek(SeekFrom::Start(len - n))?;
        r.read_exact(&mut tail)?;
        let v1: Option<V1> = tail.last_chunk().filter(|d: &&V1| d.starts_with(b"TAG")).copied();
        let end = len - if v1.is_some() { 128 } else { 0 };
        (self.v1, self.start) = (v1, end);
        let foot = &tail[..(n - (len - end)) as usize];
        let Some(foot) = foot.last_chunk::<32>().filter(|f| f.starts_with(b"APETAGEX")) else { return Ok(()) };
        let version = le(&foot[8..]);
        let size = u64::from(le(&foot[12..]));
        let flags = le(&foot[20..]);
        // The size counts the footer, but not the header.
        ensure!(flags & 1 << 29 == 0 && (32..=end).contains(&size) && size <= 256 << 20, "damaged APEv2 tag");
        let first = end - size;
        let mut left = size - 32;
        let mut r = BufReader::with_capacity(64 << 10, r);
        r.seek(SeekFrom::Start(first))?;
        while left > 0 {
            let mut head = [0; 8];
            ensure!(left >= 8, "damaged APEv2 tag");
            r.read_exact(&mut head)?;
            let mut name = Vec::new();
            r.by_ref().take((left - 8).min(256)).read_until(0, &mut name)?;
            ensure!(name.len() > 1 && name.pop() == Some(0), "damaged item in an APEv2 tag");
            left -= 9 + name.len() as u64;
            let n = u64::from(le(&head));
            ensure!(n <= left, "an APEv2 item is longer than its tag");
            left -= n;
            if !pictures && picture_kind(&latin_or_utf8(&name)).is_some() {
                r.seek_relative(n as i64)?;
                continue;
            }
            let mut value = Vec::with_capacity(n as usize);
            r.by_ref().take(n).read_to_end(&mut value)?;
            ensure!(value.len() as u64 == n, "APEv2 tag cut short");
            if version < 2000 {
                // APEv1 has no encoding of its own.
                value = latin_or_utf8(&value).into_bytes();
            }
            self.items.push(Item { name, flags: le(&head[4..]), value });
        }
        // Not every program sets the flag for a header.
        self.start = first;
        if first >= 32 {
            let mut head = [0; 32];
            r.seek(SeekFrom::Start(first - 32))?;
            r.read_exact(&mut head)?;
            if head.starts_with(b"APETAGEX") && le(&head[20..]) & 1 << 29 != 0 {
                self.start = first - 32;
            }
        }
        self.there = true;
        Ok(())
    }

    /// What the ID3v1 tag says of a field that has no item.
    pub fn more(&self) -> Vec<(&'static str, String)> {
        let Some(v1) = &self.v1 else { return Vec::new() };
        let has = |k: &str| self.items.iter().any(|i| field_name(&i.key()) == field_name(k) && !i.value.is_empty());
        old_fields(v1).into_iter().filter(|(k, _)| !has(k)).collect()
    }

    /// What the item of this field is called.
    pub fn name_of(&self, field: &str) -> Option<String> {
        self.items.iter().map(Item::key).find(|k| field_name(k) == field)
    }

    /// Put the items there in place of all of a field; `at` is where they went.
    pub fn set(&mut self, field: &str, new: Option<Item>) {
        let at = self.items.iter().position(|i| field_name(&i.key()) == field).unwrap_or(self.items.len());
        self.items.retain(|i| field_name(&i.key()) != field);
        self.items.splice(at..at, new);
    }

    /// Take over what only the ID3v1 tag says.
    fn fill(&mut self) -> Result<()> {
        for (k, v) in self.more() {
            self.items.push(Item::text(&super::ape_key(&field_name(k)), &v)?);
        }
        Ok(())
    }

    /// These fields change: an ID3v1 tag that has room for one of them would keep the old text, so it goes.
    pub fn outdate<'a>(&mut self, mut fields: impl Iterator<Item = &'a String>) -> Result<()> {
        if self.v1.is_some() && fields.any(|f| ["title", "artist", "album", "date", "comment", "tracknumber", "genre"].contains(&f.as_str())) {
            self.fill()?;
            self.v1 = None;
        }
        Ok(())
    }

    /// For an MP3, whose ID3v2 tag counts first: takes these fields out, with `art` the pictures, and the ID3v1 tag. Where the tag begins and what is
    /// left of it; None where it has nothing of that.
    pub fn without(mut self, fields: &super::Fields, art: bool) -> Result<Option<(u64, Vec<u8>)>> {
        let before = self.items.len();
        self.items.retain(|i| !fields.contains_key(&field_name(&i.key())) && !(art && i.as_picture().is_some()));
        if self.items.len() == before {
            return Ok(None);
        }
        self.v1 = None;
        Ok(Some((self.start, self.bytes()?)))
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.v1 = None;
    }

    fn bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if !self.items.is_empty() {
            let size = 32 + self.items.iter().map(|i| 9 + i.name.len() + i.value.len()).sum::<usize>();
            let size = u32::try_from(size).context("the tag is too large")?;
            let end = |out: &mut Vec<u8>, flags: u32| {
                out.extend(b"APETAGEX");
                [2000, size, self.items.len() as u32, flags, 0, 0].iter().for_each(|n| out.extend(n.to_le_bytes()));
            };
            // There is a header, and this is it.
            end(&mut out, 0xa000_0000);
            for i in &self.items {
                out.extend((i.value.len() as u32).to_le_bytes());
                out.extend(i.flags.to_le_bytes());
                out.extend(&i.name);
                out.push(0);
                out.extend(&i.value);
            }
            end(&mut out, 0x8000_0000);
        }
        out.extend(self.v1.iter().flatten());
        Ok(out)
    }

    /// Write the tag where the old one was.
    pub fn write(&self, file: &mut impl InPlace) -> Result<()> {
        let new = self.bytes()?;
        edit::patch(file, self.start, &new, self.start + new.len() as u64)
    }
}

/// Change the tags at the end of a file.
pub(super) fn edit(path: &str, change: impl FnOnce(&mut Tag) -> Result<()>) -> Result<()> {
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
    let _held = edit::hold(&real);
    let mut file = std::fs::File::options().read(true).write(true).open(&real).with_context(|| format!("open {path} for writing"))?;
    let mut head = Vec::new();
    file.by_ref().take(64 << 10).read_to_end(&mut head)?;
    ensure!(head.windows(4).any(|w| w == b"wvpk"), "{path} isn't a WavPack file");
    let mut tag = Tag::read(&mut file, true).with_context(|| format!("read the tags of {path}"))?;
    if !tag.there {
        // Players that know APEv2 look at ID3v1 only without it.
        tag.fill()?;
    }
    change(&mut tag)?;
    tag.write(&mut file).with_context(|| format!("write the tags of {path}"))
}

#[cfg(test)]
mod tests {
    use super::super::{read, remove_all, rewrite, write, Fields};
    use super::*;

    fn fields(v: &[(&str, &str)]) -> Fields {
        v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    fn item(name: &[u8], flags: u32, value: &[u8]) -> Item {
        Item { name: name.to_vec(), flags, value: value.to_vec() }
    }

    fn old() -> V1 {
        let mut d = [0; 128];
        d[..8].copy_from_slice(b"TAGTitle");
        d[33..36].copy_from_slice(b"Who");
        d[126] = 7;
        d[127] = 17;
        d
    }

    /// A file with these ends, and what stands before them.
    fn file(name: &str, items: Vec<Item>, v1: Option<V1>) -> (String, Vec<u8>) {
        let path = std::env::temp_dir().join(format!("barfoo-ape-{}-{name}.wv", std::process::id()));
        let audio = [&b"wvpk"[..], &[7; 5000]].concat();
        std::fs::write(&path, [audio.clone(), Tag { items, v1, ..Tag::default() }.bytes().unwrap()].concat()).unwrap();
        (path.to_string_lossy().into_owned(), audio)
    }

    fn change(path: &str, v: &[(&str, &str)]) {
        write(path, &read(path).unwrap(), &fields(v)).unwrap();
    }

    fn items(path: &str) -> Vec<(Vec<u8>, u32, Vec<u8>)> {
        Tag::read(&mut std::fs::File::open(path).unwrap(), true).unwrap().items.into_iter().map(|i| (i.name, i.flags, i.value)).collect()
    }

    /// Only the end of the file changes, and there only what was asked for; other programs' names of a field don't stay beside barfoo's.
    #[test]
    fn edits_change_the_end_alone() {
        let cover = item(b"Cover Art (Front)", 2, b"a.png\0\x89PNG");
        let odd = [item(b"CUESHEET", 0, b"FILE\n"), cover, item(b"BINARY", 2, &[0, 255, 0]), item(b"Bad", 0, b"caf\xe9")];
        let raw = |v: &[Item]| v.iter().map(|i| (i.name.clone(), i.flags, i.value.clone())).collect::<Vec<_>>();
        let kept = raw(&odd);
        let mut all: Vec<Item> = odd.into_iter().collect();
        all.insert(1, item(b"TRACKNUMBER", 0, b"3/12"));
        all.insert(2, item(b"Title", 0, b"Old"));
        all.push(item(b"DISCNUMBER", 0, b"1"));
        let (path, audio) = file("a", all, None);
        assert_eq!(read(&path).unwrap()["bad"], "caf\u{e9}");
        change(&path, &[("title", "New"), ("tracknumber", "5"), ("artist", "A; B")]);
        let f = read(&path).unwrap();
        for (k, v) in [("title", "New"), ("tracknumber", "5"), ("totaltracks", "12"), ("discnumber", "1"), ("artist", "A; B")] {
            assert_eq!(f[k], v, "{k}");
        }
        change(&path, &[("tracknumber", ""), ("totaltracks", ""), ("discnumber", "")]);
        let f = read(&path).unwrap();
        assert!(["tracknumber", "totaltracks", "discnumber"].iter().all(|k| !f.contains_key(*k)));
        // A total without a number is kept.
        change(&path, &[("totaltracks", "9")]);
        assert_eq!(read(&path).unwrap()["totaltracks"], "9");
        assert!(!read(&path).unwrap().contains_key("tracknumber"));
        change(&path, &[("tracknumber", "2")]);
        assert_eq!((read(&path).unwrap()["tracknumber"].as_str(), read(&path).unwrap()["totaltracks"].as_str()), ("2", "9"));
        change(&path, &[("tracknumber", ""), ("totaltracks", ""), ("title", ""), ("artist", "")]);
        assert_eq!(items(&path), kept);
        assert!(std::fs::read(&path).unwrap().starts_with(&audio));
        assert!(super::super::has_picture(&path));
        super::super::clear_pictures(&path).unwrap();
        assert!(!super::super::has_picture(&path));
        assert_eq!(items(&path).len(), 3);
        remove_all(&path).unwrap();
        assert!(std::fs::read(&path).unwrap() == audio);
        std::fs::remove_file(path).unwrap();
    }

    /// What only an ID3v1 tag says is shown, isn't lost with an edit, and goes with all tags.
    #[test]
    fn old_tags_behind() {
        let (path, audio) = file("b", Vec::new(), Some(old()));
        let f = read(&path).unwrap();
        assert_eq!([&f["title"], &f["artist"], &f["tracknumber"], &f["genre"]], ["Title", "Who", "7", "Rock"]);
        change(&path, &[("title", "New")]);
        let f = read(&path).unwrap();
        assert_eq!([&f["title"], &f["artist"], &f["tracknumber"], &f["genre"]], ["New", "Who", "7", "Rock"]);
        remove_all(&path).unwrap();
        assert!(read(&path).unwrap().is_empty());
        assert!(std::fs::read(&path).unwrap() == audio);
        // Behind an APEv2 tag it only fills gaps, and stays where no field of its own changes.
        let (path, _) = file("b", vec![item(b"Title", 0, b"Newer")], Some(old()));
        assert_eq!((read(&path).unwrap()["title"].as_str(), read(&path).unwrap()["artist"].as_str()), ("Newer", "Who"));
        change(&path, &[("mood", "calm")]);
        assert!(std::fs::read(&path).unwrap().ends_with(&old()));
        rewrite(&path).unwrap();
        change(&path, &[("artist", "")]);
        assert!(!read(&path).unwrap().contains_key("artist"));
        assert_eq!(read(&path).unwrap()["title"], "Newer");
        std::fs::remove_file(path).unwrap();
    }

    /// Of a damaged tag what comes before the damage is shown.
    #[test]
    fn damaged_but_shown() {
        let (path, _) = file("d", vec![item(b"Title", 0, b"Old"), item(b"Artist", 0, b"Who")], None);
        let mut d = std::fs::read(&path).unwrap();
        let at = d.len() - 32 - 3 - 7 - 8;
        assert_eq!(d[at], 3);
        d[at] = 200;
        std::fs::write(&path, &d).unwrap();
        assert_eq!(read(&path).unwrap(), fields(&[("title", "Old")]));
        assert!(rewrite(&path).is_err() && std::fs::read(&path).unwrap() == d);
        std::fs::remove_file(path).unwrap();
    }

    /// What isn't understood isn't touched.
    #[test]
    fn damaged_or_no_wavpack() {
        let (path, _) = file("c", vec![item(b"Title", 0, b"Old")], None);
        let good = std::fs::read(&path).unwrap();
        let foot = good.len() - 32;
        for (at, value) in [(foot + 12, 200u8), (foot + 13, 255), (foot - 14, 200), (0, 0)] {
            let mut bad = good.clone();
            bad[at] = value;
            std::fs::write(&path, &bad).unwrap();
            assert!(write(&path, &Fields::new(), &fields(&[("title", "New")])).is_err(), "{at}");
            assert!(std::fs::read(&path).unwrap() == bad);
        }
        assert!(write(&path, &Fields::new(), &fields(&[("h\u{e4}h", "x")])).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
