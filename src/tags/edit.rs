//! Putting changed tags into files: as a finished copy, or over the old ones, which come back when that fails.

use super::{ext, Fields};
use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

/// A file that is being changed, till this is dropped. Two edits at once would each put back what the other changed.
pub(crate) struct Held(PathBuf);

static HELD: (Mutex<Option<HashSet<PathBuf>>>, Condvar) = (Mutex::new(None), Condvar::new());

/// Wait till nobody else in this program changes the file. `real`: its canonical path.
pub(crate) fn hold(real: &Path) -> Held {
    let mut all = HELD.0.lock().unwrap_or_else(|e| e.into_inner());
    while !all.get_or_insert_default().insert(real.into()) {
        all = HELD.1.wait(all).unwrap_or_else(|e| e.into_inner());
    }
    Held(real.into())
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(all) = HELD.0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            all.remove(&self.0);
        }
        HELD.1.notify_all();
    }
}

/// The file for reading, and for writing where that is allowed: what is written then goes into the file that was read, even if another program
/// has put a new one in its place.
pub(super) fn open(real: &Path) -> std::io::Result<(std::fs::File, std::io::Result<()>)> {
    match std::fs::File::options().read(true).write(true).open(real) {
        Ok(f) => Ok((f, Ok(()))),
        Err(e) => Ok((std::fs::File::open(real)?, Err(e))),
    }
}

/// A new file beside this one, for its replacement. No two are called the same.
pub(crate) fn beside(real: &Path, ending: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    real.with_file_name(format!(".barfoo-{}-{n}.{ending}", std::process::id()))
}

/// Replace a file by what `make` writes at the second path it is given, from the file at the first.
/// Keeps the permissions, and a link stays a link. When anything fails the file is left as it was.
pub fn replace(path: &str, make: impl FnOnce(&Path, &Path) -> Result<()>) -> Result<()> {
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
    let tmp = beside(&real, &format!("tmp.{}", ext(path)));
    let all = || -> Result<()> {
        make(&real, &tmp)?;
        let made = std::fs::File::options().write(true).open(&tmp)?;
        // On the disk before it takes the original's place.
        made.sync_all()?;
        drop(made);
        std::fs::set_permissions(&tmp, std::fs::metadata(&real)?.permissions())?;
        Ok(std::fs::rename(&tmp, &real)?)
    };
    all().inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("replace {path}"))
}

/// A file that is changed where it is.
pub(super) trait InPlace: Read + Write + Seek {
    fn end_at(&mut self, len: u64) -> std::io::Result<()>;
    /// Everything on the disk.
    fn settle(&mut self) -> std::io::Result<()>;
}

impl InPlace for std::fs::File {
    fn end_at(&mut self, len: u64) -> std::io::Result<()> {
        self.set_len(len)
    }

    fn settle(&mut self) -> std::io::Result<()> {
        self.sync_all()
    }
}

/// Write `new` at `at` and have the file end at `end`. When that fails, what was there is put back.
pub(super) fn patch(file: &mut impl InPlace, at: u64, new: &[u8], end: u64) -> Result<()> {
    let len = file.seek(SeekFrom::End(0))?;
    let mut keep = |from: u64, to: u64| -> std::io::Result<Vec<u8>> {
        let mut old = vec![0; to.min(len).saturating_sub(from) as usize];
        file.seek(SeekFrom::Start(from))?;
        file.read_exact(&mut old)?;
        Ok(old)
    };
    let old = keep(at, at + new.len() as u64)?;
    let tail = keep(end.min(len), len)?;
    if old == new && end == len {
        return Ok(());
    }
    let mut put = |parts: &[(u64, &[u8])], end: u64| -> std::io::Result<()> {
        for (at, data) in parts {
            file.seek(SeekFrom::Start(*at))?;
            file.write_all(data)?;
        }
        file.end_at(end)?;
        file.settle()
    };
    put(&[(at, new)], end).or_else(|e| match put(&[(at, &old), (end.min(len), &tail)], len) {
        Ok(()) => Err(e).context("the file is as it was"),
        Err(back) => Err(e).context(format!("what was there couldn't be put back, either: {back}")),
    })
}

/// Copy these bytes from one file to the end of the other.
pub(super) fn copy(from: &mut (impl Read + Seek), to: &mut impl Write, start: u64, end: u64) -> Result<()> {
    from.seek(SeekFrom::Start(start))?;
    let mut buf = vec![0; (end - start).min(1 << 20) as usize];
    let mut left = end - start;
    while left > 0 {
        let n = left.min(buf.len() as u64) as usize;
        from.read_exact(&mut buf[..n]).context("the file ended while it was copied")?;
        to.write_all(&buf[..n])?;
        left -= n as u64;
    }
    Ok(())
}

/// Refuse a value a tag can't hold.
pub fn check(changes: &Fields) -> Result<()> {
    match changes.iter().find(|(_, v)| v.contains('\0')) {
        Some((k, _)) => bail!("{k} holds a NUL character"),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::metadata;
    use super::super::{id3, mp4};
    use super::*;
    use lofty::config::{ParseOptions, WriteOptions};
    use lofty::file::AudioFile;
    use lofty::id3::v2::{CommentFrame, ExtendedTextFrame, Frame, FrameId, Id3v2Tag, TextInformationFrame};
    use lofty::mp4::{Atom, AtomData, AtomIdent, Ilst, Mp4File};
    use lofty::ogg::tag::VorbisComments;
    use lofty::tag::TagExt;
    use lofty::TextEncoding;

    /// The tags as another program, lofty, reads them.
    fn id3v2(d: &[u8]) -> Id3v2Tag {
        let mut head = d[..crate::mp3fix::audio_region(d).0].to_vec();
        head.resize(head.len() + 1024, 0);
        lofty::mpeg::MpegFile::read_from(&mut std::io::Cursor::new(head), ParseOptions::new().read_properties(false)).unwrap().remove_id3v2().unwrap_or_default()
    }

    fn ogg_comments(path: &str) -> VorbisComments {
        use lofty::ogg::{OpusFile, SpeexFile, VorbisFile};
        let mut f = std::fs::File::open(path).unwrap();
        let how = ParseOptions::new().read_properties(false);
        let head = std::fs::read(path).unwrap();
        match head[28] {
            1 => VorbisFile::read_from(&mut f, how).unwrap().vorbis_comments().clone(),
            b'O' => OpusFile::read_from(&mut f, how).unwrap().vorbis_comments().clone(),
            _ => SpeexFile::read_from(&mut f, how).unwrap().vorbis_comments().clone(),
        }
    }

    fn ilst(path: &str) -> Ilst {
        Mp4File::read_from(&mut std::fs::File::open(path).unwrap(), ParseOptions::new().read_properties(false)).unwrap().ilst().cloned().unwrap_or_default()
    }

    /// A new tag is byte for byte what lofty makes of it.
    #[test]
    fn new_tags_as_lofty_writes_them() {
        let pairs = [
            ("title", "Näste"), ("artist", "A; B"), ("album_artist", "C"), ("track", "A1/12"), ("disc", "1/2"), ("date", "1999-01-02"), ("genre", "Jazz"), ("comment", "F\nG"), ("lyrics", "la"), ("lyrics-eng", "lo"),
            ("compilation", "1"), ("replaygain_track_gain", "-7.10 dB"), ("mood", "blue"),
        ].map(|(k, v)| (k.to_string(), v.to_string()));
        let ours = id3::new_id3v2(&pairs, &[]).unwrap();
        let mut file = std::io::Cursor::new([&ours[..], &[0; 1024]].concat());
        let tag = lofty::mpeg::MpegFile::read_from(&mut file, ParseOptions::new().read_properties(false)).unwrap().remove_id3v2().unwrap();
        let mut theirs = Vec::new();
        tag.dump_to(&mut theirs, WriteOptions::default()).unwrap();
        assert_eq!(ours.escape_ascii().to_string(), theirs.escape_ascii().to_string());
    }

    /// A file in memory whose writes begin to fail after so many bytes.
    struct Failing(std::io::Cursor<Vec<u8>>, Option<usize>);

    impl Read for Failing {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(b)
        }
    }

    impl Seek for Failing {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }

    impl Write for Failing {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            match &mut self.1 {
                Some(0) => {
                    // The disk has room again for what was there before.
                    self.1 = None;
                    Err(std::io::Error::other("no room"))
                }
                Some(left) => {
                    let n = b.len().min(*left);
                    *left -= n;
                    self.0.write(&b[..n])
                }
                None => self.0.write(b),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl InPlace for Failing {
        fn end_at(&mut self, len: u64) -> std::io::Result<()> {
            self.0.get_mut().resize(len as usize, 0);
            Ok(())
        }

        fn settle(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Writing over the end of a file, longer or shorter, either works or leaves it as it was.
    #[test]
    fn what_was_there_comes_back() {
        let old: Vec<u8> = (0..200).collect();
        for (at, len, end) in [(150, 20, 170), (150, 50, 200), (150, 90, 240), (0, 60, 200), (200, 5, 205), (20, 0, 20)] {
            let new = vec![255; len];
            for fails in 0..=len {
                let mut f = Failing(std::io::Cursor::new(old.clone()), Some(fails));
                let r = patch(&mut f, at, &new, end);
                let mut want = old.clone();
                if fails == len {
                    r.unwrap();
                    want.resize(end as usize, 0);
                    want[at as usize..at as usize + len].copy_from_slice(&new);
                } else {
                    assert!(r.is_err());
                }
                assert!(f.0.into_inner() == want, "{at} {len} {end}, {fails} written");
            }
        }
    }

    /// The same for a FLAC file's metadata, whose blocks are written one by one.
    #[test]
    fn a_flac_comes_back() {
        use crate::flac::metadata_edit::{write_in_place, Metadata, Padding};
        let dir = crate::testing::Folder::new("flac-comes-back");
        let path = dir.join("a.flac").to_string_lossy().into_owned();
        crate::testing::flac(&path, &[1 << 20; 9000], 44_100, 2, 16);
        super::super::optimize(&path, false).unwrap();
        super::super::write(&path, &Fields::new(), &fields(&[("title", "Old"), ("artist", "A")])).unwrap();
        let old = std::fs::read(&path).unwrap();
        for fails in 0.. {
            let mut f = Failing(std::io::Cursor::new(old.clone()), Some(fails));
            let mut meta = Metadata::read(&mut f).unwrap();
            meta.replace_tags(&["TITLE"], &[("TITLE", "Another")]).unwrap();
            match write_in_place(&mut f, &meta, Padding::Use, |f| f.settle()) {
                Err(e) => assert!(!e.file_modified && f.0.into_inner() == old, "{fails} written"),
                Ok(()) => {
                    assert!(fails > 40 && f.0.into_inner().len() == old.len());
                    break;
                }
            }
        }
    }

    fn fields(v: &[(&str, &str)]) -> Fields {
        v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    /// The sound of a file, decoded by barfoo.
    fn sound(path: &str) -> Vec<i32> {
        let mut d = crate::decode::Decoder::open(path, 0).unwrap();
        let mut all = Vec::new();
        while let Some(c) = d.next().unwrap() {
            all.extend(c.data);
        }
        all
    }

    /// Two seconds of noise in this kind of file; None without the ffmpeg program.
    fn made(dir: &Path, name: &str, args: &[&str]) -> Option<String> {
        crate::avcodec::init();
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        let noise = "anoisesrc=d=2:a=0.1:seed=7,aformat=sample_rates=48000:channel_layouts=stereo";
        let out = crate::config::tool("ffmpeg").args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", noise]).args(args).arg(&path).output().ok()?;
        out.status.success().then(|| path.to_string_lossy().into_owned())
    }

    fn flac_in_ogg(dir: &Path, name: &str, picture: &str) -> String {
        use crate::flac::encoder::{Config, Encoder};
        use std::{cell::RefCell, rc::Rc};
        struct Shared(Rc<RefCell<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.borrow_mut().write(b)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let all = Rc::new(RefCell::new(Vec::new()));
        let mut config = Config::new(48000, 2, 16);
        config.tags = ["TITLE=Old", "TOTALTRACKS=12", "TRACKNUMBER=3", "ALBUM ARTIST=X", picture].map(String::from).into();
        config.block_size = Some(4096);
        let mut e = Encoder::new(Shared(all.clone()), config).unwrap();
        let mut frames = vec![all.borrow().len()];
        for n in 0..24 {
            e.write_interleaved(&(0..8192).map(|i: i32| (i * (i + n)) % 9999).collect::<Vec<i32>>()).unwrap();
            frames.push(all.borrow().len());
        }
        e.finish().unwrap();
        frames.dedup();
        frames.retain(|f| *f < all.borrow().len());
        assert_eq!(frames.len(), 24);
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, super::super::ogg::from_flac(&all.borrow(), &frames)).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// Exercise the installed utility paths without needing an external fixture generator.
    #[test]
    fn strip_and_faststart_without_external_tools() {
        use crate::lossy::{Encoder, Spec};
        crate::avcodec::init();
        let dir = crate::testing::Folder::new("strip");
        for (name, spec) in [("a.mp3", Spec::Mp3Vbr(4)), ("a.m4a", Spec::Aac(128))] {
            let file = dir.join(name);
            let path = file.to_str().unwrap();
            let mut enc = Encoder::to_file(spec, 2, 3, 44100, &[("title".into(), "Old".into())], &[], &file).unwrap();
            let samples: Vec<i32> = (0..44100).map(|i: i32| i.wrapping_mul(1234567)).collect();
            enc.write(&samples).unwrap();
            enc.finish().unwrap();
            let before = sound(path);
            if name.ends_with(".m4a") {
                mp4::edit(path, &Fields::new(), mp4::Task::Front).unwrap();
                let bytes = std::fs::read(path).unwrap();
                let at = |id: &[u8]| bytes.windows(4).position(|w| w == id).unwrap();
                assert!(at(b"moov") < at(b"mdat"));
                assert_eq!(super::super::read(path).unwrap()["title"], "Old");
            }
            super::super::remove_all(path).unwrap();
            assert!(super::super::read(path).unwrap().is_empty());
            assert!(sound(path) == before);
            let bad = b"ID3\x04\x00\x00\x00\x00\x01\x00truncated";
            std::fs::write(path, bad).unwrap();
            assert!(super::super::remove_all(path).is_err());
            assert_eq!(std::fs::read(path).unwrap(), bad);
        }
    }

    /// Each operation on a file that holds tags barfoo doesn't show: they stay, and so does the sound.
    #[test]
    fn edits_keep_the_rest() {
        let dir = crate::testing::Folder::new("edit");
        let get = |path: &str, k: &str| super::super::read(path).unwrap().get(k).cloned().unwrap_or_default();
        let write = |path: &str, c: &[(&str, &str)]| super::super::write(path, &super::super::read(path).unwrap(), &fields(c)).unwrap();
        let picture = |t| {
            let data = crate::testing::DOT.to_vec();
            lofty::picture::Picture::unchecked(data).pic_type(t).mime_type(lofty::picture::MimeType::Png).build()
        };

        if let Some(path) = made(&dir, "a.mp3", &["-metadata", "title=Old", "-metadata", "comment=c", "-write_id3v1", "1"]) {
            let mut d = std::fs::read(&path).unwrap();
            let mut tag = id3v2(&d);
            let text = |id: &'static str, v: &str| Frame::Text(TextInformationFrame::new(FrameId::Valid(id.into()), TextEncoding::UTF8, v.to_string()));
            tag.insert(text("TPE1", "A\0B"));
            tag.insert(text("TRCK", "3/12"));
            tag.insert(Frame::UserText(ExtendedTextFrame::new(TextEncoding::UTF8, "TOTALTRACKS", "12")));
            tag.retain(|f| !matches!(f, Frame::Comment(_)));
            tag.insert(Frame::Comment(CommentFrame::new(TextEncoding::UTF8, *b"eng", "", "spoken")));
            let back = lofty::picture::Picture::unchecked(vec![0xff, 0xd8, 0xff, 0xd9])
                .pic_type(lofty::picture::PictureType::CoverBack).mime_type(lofty::picture::MimeType::Jpeg).build();
            tag.insert(Frame::Picture(lofty::id3::v2::AttachedPictureFrame::new(TextEncoding::UTF8, back)));
            tag.insert(Frame::Picture(lofty::id3::v2::AttachedPictureFrame::new(TextEncoding::UTF8, picture(lofty::picture::PictureType::CoverFront))));
            tag.insert(Frame::UniqueFileIdentifier(lofty::id3::v2::UniqueFileIdentifierFrame::new("http://musicbrainz.org", vec![1, 2, 3])));
            tag.insert(Frame::Popularimeter(lofty::id3::v2::PopularimeterFrame::new("a@b", 196, 5)));
            let mut all = Vec::new();
            tag.dump_to(&mut all, WriteOptions::default()).unwrap();
            let start = crate::mp3fix::audio_region(&d).0;
            all.extend(d.split_off(start));
            std::fs::write(&path, &all).unwrap();
            let audio = |p: &str| {
                let d = std::fs::read(p).unwrap();
                let (s, e) = crate::mp3fix::audio_region(&d);
                d[s..e].to_vec()
            };
            let before = audio(&path);
            assert!(super::super::mp3_info(&path, false).unwrap().pictures.is_empty());
            assert_eq!(super::super::mp3_info(&path, true).unwrap().pictures.len(), 2);
            assert_eq!(super::super::read_with_pictures(&path).unwrap().1, 2);
            assert_eq!(super::super::embedded_cover(&path).unwrap().unwrap().1, "png");
            let hidden = |p: &str| id3v2(&std::fs::read(p).unwrap()).into_iter().filter(|f| matches!(f.id_str(), "UFID" | "POPM")).count();
            assert_eq!((get(&path, "artist").as_str(), get(&path, "comment").as_str()), ("A; B", "spoken"));
            write(&path, &[("title", "Næste"), ("totaltracks", "20"), ("comment", "new"), ("lyrics-eng", "la")]);
            for (k, v) in [("title", "Næste"), ("artist", "A; B"), ("tracknumber", "3"), ("totaltracks", "20"), ("comment", "new"), ("lyrics-eng", "la")] {
                assert_eq!(get(&path, k), v, "{k}");
            }
            assert_eq!(hidden(&path), 2);
            assert!(super::super::has_picture(&path));
            let d = std::fs::read(&path).unwrap();
            assert!(d[..4] == *b"ID3\x04" && &d[d.len() - 128..d.len() - 125] != b"TAG");
            // The next edits fit into the room behind the tag.
            let len = d.len();
            super::super::rewrite(&path).unwrap();
            write(&path, &[("genre", "Jazz")]);
            super::super::clear_pictures(&path).unwrap();
            assert_eq!(std::fs::metadata(&path).unwrap().len(), len as u64);
            assert!(!super::super::has_picture(&path));
            write(&path, &[("comment", ""), ("artist", "")]);
            assert_eq!((get(&path, "artist"), get(&path, "comment")), (String::new(), String::new()));
            assert_eq!(hidden(&path), 2);
            assert!(audio(&path) == before);
            super::super::optimize(&path, true).unwrap();
            let tight = std::fs::metadata(&path).unwrap().len();
            super::super::optimize(&path, false).unwrap();
            assert_eq!(std::fs::metadata(&path).unwrap().len(), tight + 4096);
            assert!(audio(&path) == before);
            id3::edit(&path, &Fields::new(), id3::Task::NoPictures).unwrap();
            assert_eq!(get(&path, "genre"), "Jazz");
            super::super::remove_all(&path).unwrap();
            assert!(super::super::read(&path).unwrap().is_empty());
            assert!(std::fs::read(&path).unwrap() == before);
        }
        // Only an ID3v1 tag: what it says moves to the new one.
        if let Some(path) = made(&dir, "b.mp3", &["-id3v2_version", "0"]) {
            let mut d = std::fs::read(&path).unwrap();
            let mut old = [0; 128];
            old[..6].copy_from_slice(b"TAGOld");
            old[33..36].copy_from_slice(b"Who");
            d.extend(old);
            std::fs::write(&path, d).unwrap();
            assert!(super::super::mp3_info(&path, false).is_some());
            assert_eq!(get(&path, "title"), "Old");
            write(&path, &[("title", "New")]);
            assert_eq!((get(&path, "title").as_str(), get(&path, "artist").as_str()), ("New", "Who"));
        }

        for (name, codec) in [("a.ogg", "vorbis"), ("a.opus", "libopus"), ("b.ogg", "flac"), ("speech.oga", "libspeex")] {
            let cover = picture(lofty::picture::PictureType::CoverFront);
            let encoded = String::from_utf8(cover.as_flac_bytes(Default::default(), true)).unwrap();
            let comment = format!("METADATA_BLOCK_PICTURE={encoded}");
            let mut options = vec!["-c:a", codec, "-metadata", "title=Old", "-metadata", "TOTALTRACKS=12", "-metadata", "track=3", "-metadata", "ALBUM ARTIST=X"];
            if codec == "libspeex" {
                options.extend(["-ar", "32000", "-ac", "1"]);
            }
            if codec == "vorbis" {
                options.extend(["-strict", "-2"]);
            }
            // Not every ffmpeg can write Ogg.
            let path = if codec == "flac" { flac_in_ogg(&dir, name, &comment) } else {
                let Some(path) = made(&dir, name, &options) else { continue };
                path
            };
            let before = sound(&path);
            if codec == "flac" {
                let large = "x".repeat(90_000);
                write(&path, &[("title", &large)]);
                assert_eq!(get(&path, "title").len(), large.len());
                assert!(sound(&path) == before);
            }
            if codec != "flac" {
                let mut tag = ogg_comments(&path);
                tag.push("ARTIST".into(), "A".into());
                tag.push("ARTIST".into(), "B".into());
                lofty::ogg::OggPictureStorage::insert_picture(&mut tag, picture(lofty::picture::PictureType::CoverFront), Some(Default::default())).unwrap();
                tag.save_to_path(&path, WriteOptions::default()).unwrap();
            }
            let native = super::super::ogg::info(&path, true).unwrap();
            assert_eq!(native.pictures.len(), 1, "{name}");
            assert!(super::super::ogg::info(&path, false).unwrap().pictures.is_empty());
            // As the ffmpeg program finds them.
            for (key, value) in metadata(&path).iter().filter(|(k, _)| !k.starts_with('[') && !k.eq_ignore_ascii_case("encoder")) {
                let own = native.text.iter().find(|(k, _)| k.eq_ignore_ascii_case(key));
                assert_eq!(own.map(|(_, v)| v), Some(value), "{name}: {key}");
            }
            write(&path, &[("title", "New"), ("totaltracks", "20"), ("album artist", "Y")]);
            assert_eq!(super::super::embedded_cover(&path).unwrap().unwrap().0, cover.data());
            assert_eq!((get(&path, "title").as_str(), get(&path, "totaltracks").as_str()), ("New", "20"), "{name}");
            if codec != "flac" {
                assert_eq!((get(&path, "artist").as_str(), get(&path, "album artist").as_str()), ("A; B", "Y"), "{name}");
                let tag = ogg_comments(&path);
                assert_eq!(tag.get_all("ARTIST").count(), 2, "{name}");
                assert_eq!(lofty::ogg::OggPictureStorage::pictures(&tag).len(), 1, "{name}");
            }
            super::super::clear_pictures(&path).unwrap();
            assert!(!super::super::has_picture(&path));
            super::super::rewrite(&path).unwrap();
            assert!(sound(&path) == before, "{name}");
            super::super::remove_all(&path).unwrap();
            assert!(super::super::read(&path).unwrap().is_empty(), "{name}");
            assert!(sound(&path) == before, "{name} after removing tags");
        }

        let chapters = dir.join("chapters.txt");
        std::fs::write(&chapters, ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=First\n").unwrap();
        if let Some(path) = made(&dir, "a.m4a", &["-i", chapters.to_str().unwrap(), "-map_chapters", "1", "-c:a", "aac", "-metadata", "title=Old", "-metadata", "track=3/12", "-metadata", "genre=Rock"]) {
            let own = |name: &str, v: &str| Atom::new(AtomIdent::Freeform { mean: "com.apple.iTunes".into(), name: name.to_string().into() }, AtomData::UTF8(v.into()));
            let mut tag = ilst(&path);
            tag.insert(own("iTunSMPB", " 00000000 00000400 0000020C 0000000000017700"));
            tag.insert(own("MusicBrainz Album Id", "xyz"));
            tag.insert_picture(picture(lofty::picture::PictureType::CoverFront));
            tag.save_to_path(&path, WriteOptions::default()).unwrap();
            let before = sound(&path);
            write(&path, &[("title", "New"), ("totaltracks", "20"), ("replaygain_track_gain", "-3.00 dB")]);
            super::super::optimize(&path, false).unwrap();
            let chapters = || metadata(&path).iter().filter(|(k, _)| k == "[CHAPTER]").count();
            assert_eq!(chapters(), 1);
            super::super::rewrite(&path).unwrap();
            for (k, v) in [("title", "New"), ("genre", "Rock"), ("tracknumber", "3"), ("totaltracks", "20"), ("musicbrainz album id", "xyz"), ("replaygain_track_gain", "-3.00 dB")] {
                assert_eq!(get(&path, k), v, "{k}");
            }
            assert!(super::super::has_picture(&path));
            super::super::clear_pictures(&path).unwrap();
            assert!(!super::super::has_picture(&path));
            super::super::remove_all(&path).unwrap();
            assert!(super::super::read(&path).unwrap().is_empty());
            assert_eq!(chapters(), 0);
            assert!(ilst(&path).into_iter().all(|a| matches!(a.ident(), AtomIdent::Freeform { name, .. } if name == "iTunSMPB")));
            assert_eq!(ilst(&path).into_iter().count(), 1);
            assert!(sound(&path) == before);
            // Refused, and as it was.
            let whole = std::fs::read(&path).unwrap();
            assert!(super::super::write(&path, &Fields::new(), &fields(&[("tracknumber", "A1")])).is_err());
            assert!(std::fs::read(&path).unwrap() == whole);
        }
        // In pieces that say where in the file they are: a title that needs more room moves them.
        if let Some(path) = made(&dir, "b.m4a", &["-c:a", "aac", "-metadata", "title=Old", "-movflags", "frag_keyframe+empty_moov", "-frag_duration", "500000"]) {
            let before = sound(&path);
            for title in ["x".repeat(9000), "New".to_string()] {
                write(&path, &[("title", &title)]);
                assert_eq!(get(&path, "title"), title);
                assert!(sound(&path) == before, "{} letters", title.len());
            }
            let has = |kind: &[u8]| std::fs::read(&path).unwrap().windows(4).any(|w| w == kind);
            assert!(has(b"moof") && has(b"tfhd"));
        }
        assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with('.')), "nothing left behind");
    }
}
