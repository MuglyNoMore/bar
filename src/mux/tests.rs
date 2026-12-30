use crate::lossy::{Encoder, Spec};
use crate::testing::{ffmpeg, Folder};
use std::path::{Path, PathBuf};

/// Tones and some noise, another one in each channel, and both ends of the scale.
fn sound(rate: u32, channels: usize, frames: usize) -> Vec<i32> {
    let mut x = 1u32;
    (0..frames * channels).map(|i| {
        if i / channels == 60 {
            return if i % 2 == 0 { i32::MIN } else { i32::MAX };
        }
        let (t, c) = ((i / channels) as f64 / f64::from(rate), i % channels);
        (x ^= x << 13, x ^= x >> 17, x ^= x << 5);
        ((t * (300.0 + 170.0 * c as f64) * std::f64::consts::TAU).sin() * 0.3 * 2147483648.0) as i32 + (x as i32 >> 6)
    }).collect()
}

fn write(spec: Spec, channels: usize, rate: u32, tags: &[(String, String)], samples: &[i32], path: &Path) {
    let mut e = Encoder::to_file(spec, channels, 0, rate, tags, &[], path).unwrap();
    for part in samples.chunks(channels * 1777) {
        e.write(part).unwrap();
    }
    e.finish().unwrap();
}

fn decoded(path: &str) -> Vec<u8> {
    let out = format!("{path}.raw");
    ffmpeg(&["-i", path, "-f", "f32le", &out]);
    std::fs::read(out).unwrap()
}

/// What barfoo writes sounds like what FFmpeg's program makes of the same samples with its own muxers, and is as long as what
/// went in.
#[test]
fn files_as_ffmpegs() {
    crate::avcodec::init();
    let dir = Folder::new("same");
    let text = |p: PathBuf| p.to_string_lossy().into_owned();
    let mp3 = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000].iter().enumerate();
    let mut all: Vec<_> = mp3.flat_map(|(n, r)| [(Spec::Mp3Cbr([64, 128, 320][n % 3]), 1 + n % 2, *r), (Spec::Mp3Vbr(n as u32), 2 - n % 2, *r)]).collect();
    all.extend([7350, 8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000].iter().enumerate().map(|(n, r)| (Spec::Aac(96 * (1 + n as u32 % 8).div_ceil(2)), 1 + n % 8, *r)));
    for (n, (spec, channels, rate)) in all.into_iter().enumerate() {
        let ext = if matches!(spec, Spec::Aac(_)) { "m4a" } else { "mp3" };
        let frames = [rate as usize / 2, 1152 * 9, 100][n % 3];
        let samples = sound(rate, channels, frames);
        let (raw, ours, theirs) = (text(dir.join("a.raw")), text(dir.join(format!("a.{ext}"))), text(dir.join(format!("b.{ext}"))));
        std::fs::write(&raw, samples.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        write(spec, channels, rate, &[], &samples, Path::new(&ours));
        let how = match spec {
            Spec::Mp3Cbr(k) => ["-c:a", "libmp3lame", "-b:a", &format!("{k}k")].map(String::from),
            Spec::Mp3Vbr(q) => ["-c:a", "libmp3lame", "-q:a", &q.to_string()].map(String::from),
            Spec::Aac(k) => ["-c:a", "aac", "-b:a", &format!("{k}k")].map(String::from),
        };
        ffmpeg(&[&["-f", "s32le", "-ar", &rate.to_string(), "-ac", &channels.to_string(), "-i", &raw][..], &how.each_ref().map(String::as_str), &[&theirs]].concat());
        let (a, b) = (decoded(&ours), decoded(&theirs));
        let what = format!("{spec:?}, {channels} channels, {rate} Hz, {frames} frames");
        assert_eq!(a.len(), 4 * samples.len(), "{what}: FFmpeg's has {}", b.len());
        // FFmpeg's own MP3 files with frames of 576 samples name only a part of the encoder's delay: they begin with 529 samples of
        // nothing.
        let late = if ext == "mp3" && rate <= 24_000 { 529 } else { 0 };
        let b = &b[4 * late * channels..];
        let apart = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).enumerate().filter(|(_, (a, b))| a != b).map(|(n, (a, b))| (n, f32::from_le_bytes(*a), f32::from_le_bytes(*b)));
        let apart: Vec<_> = apart.collect();
        assert!(apart.is_empty() && a.len() == b.len(), "{what}: {} apart, first {:?}", apart.len(), &apart[..apart.len().min(3)]);
        // 6.1 comes back with its last three channels in another order, and an LFE without these tones.
        let lfe = match channels { 3 => 2, 6.. => 3, _ => 9 };
        let sums = a.as_chunks::<4>().0.iter().enumerate().fold((0.0, 0.0), |s, (n, a)| {
            let c = n % channels;
            let from = if channels == 7 { [0, 1, 2, 3, 5, 6, 4][c] } else { c };
            let (a, b) = (f64::from(f32::from_le_bytes(*a)), f64::from(samples[n - c + from]) / 2147483648.0);
            if c == lfe { s } else { (s.0 + (a - b).powi(2), s.1 + b * b) }
        });
        // A hundred samples end too suddenly for that.
        assert!(sums.0 < 0.05 * sums.1 || frames < 1000, "{what}: not in time, {sums:?}");
        let file = std::fs::read(&ours).unwrap();
        if ext == "mp3" {
            let (_, found) = crate::mp3fix::rebuild(&file).unwrap();
            assert!(!found.changed, "{what}: {found:?}");
        } else {
            use crate::demux::{self, Codec, Length, Want};
            let mut d = demux::open(&ours, Want::Pictures).unwrap();
            let s = d.stream().clone();
            assert_eq!((s.params.codec, s.params.rate, usize::from(s.params.channels), s.clock, s.length), (Some(Codec::Aac), rate, channels, rate, Length::Exact(frames as i64)), "{what}");
            let mut p = demux::Packet::default();
            assert!(d.read(&mut p).unwrap());
            assert_eq!((p.time, p.frames), (Some(-1024), 1024), "{what}");
            use lofty::file::AudioFile;
            let read = lofty::mp4::Mp4File::read_from(&mut std::io::Cursor::new(&file), lofty::config::ParseOptions::new()).unwrap();
            assert_eq!(read.properties().sample_rate(), Some(rate), "{what}");
        }
    }
}

#[test]
fn tags_come_back() {
    crate::avcodec::init();
    let dir = Folder::new("tags");
    let samples = sound(44_100, 2, 5000);
    let given = [
        ("title", "Näste"), ("artist", "A; B"), ("album_artist", "C"), ("album", "D"), ("track", "3/12"), ("disc", "1/2"), ("date", "1999-01-02"), ("genre", "Jazz"), ("composer", "E"), ("comment", "F"),
        ("copyright", "G"), ("replaygain_track_gain", "-7.10 dB"), ("replaygain_track_peak", "0.988553"), ("replaygain_album_gain", "-6.5 dB"), ("mood", "blue"), ("empty", ""),
    ].map(|(k, v)| (k.to_string(), v.to_string()));
    let shown = [
        ("title", "Näste"), ("artist", "A; B"), ("album artist", "C"), ("album", "D"), ("tracknumber", "3"), ("totaltracks", "12"), ("discnumber", "1"), ("totaldiscs", "2"), ("date", "1999-01-02"), ("genre", "Jazz"),
        ("composer", "E"), ("comment", "F"), ("copyright", "G"), ("replaygain_track_gain", "-7.10 dB"), ("replaygain_track_peak", "0.988553"), ("replaygain_album_gain", "-6.5 dB"), ("mood", "blue"),
    ];
    for (name, spec) in [("a.mp3", Spec::Mp3Vbr(4)), ("a.m4a", Spec::Aac(128))] {
        let path = dir.join(name);
        write(spec, 2, 44_100, &given, &samples, &path);
        let path = path.to_str().unwrap();
        let read = crate::tags::read(path).unwrap();
        assert_eq!(read.iter().map(|(k, v)| (&k[..], &v[..])).collect::<std::collections::BTreeMap<_, _>>(), shown.into_iter().collect(), "{name}");
        if name == "a.m4a" {
            let own = crate::demux::open(path, crate::demux::Want::Tags).unwrap();
            let value = |k: &str| own.info().tags.iter().find(|t| t.0 == k).map(|t| &t.1[..]);
            assert_eq!((value("title"), value("track"), value("replaygain_track_gain"), value("MOOD")), (Some("Näste"), Some("3/12"), Some("-7.10 dB"), Some("blue")));
            assert!(value("encoder").unwrap().starts_with("Lavc") && value("iTunSMPB").is_some());
        }
        // A side of a record isn't a number: MP4 has no place for it but one with a name of its own.
        write(spec, 2, 44_100, &[("track", "A1"), ("compilation", "1"), ("lyrics-eng", "la"), ("totaltracks", "12"), ("rating", "5")].map(|(k, v)| (k.to_string(), v.to_string())), &samples, Path::new(path));
        let read = crate::tags::read(path).unwrap();
        let value = |k: &str| read.get(k).map(String::as_str);
        assert_eq!((value("tracknumber"), value("totaltracks"), value("compilation"), value("rating")), (Some("A1"), Some("12"), Some("1"), Some("5")), "{name}");
        assert!(!std::fs::read(path).unwrap().windows(4).any(|w| w == b"rtng"), "a listener's rating isn't iTunes' advice");
        assert_eq!(value(if name == "a.m4a" { "lyrics" } else { "lyrics-eng" }), Some("la"), "{name}: {read:?}");
    }
}

/// A track of no length is a file all the same.
#[test]
fn nothing_at_all() {
    use lofty::{file::AudioFile, tag::Accessor};
    crate::avcodec::init();
    let dir = Folder::new("nothing");
    for (name, spec) in [("a.mp3", Spec::Mp3Cbr(128)), ("a.m4a", Spec::Aac(128))] {
        let path = dir.join(name);
        write(spec, 2, 44_100, &[("title".into(), "x".into())], &[], &path);
        let mut file = std::fs::File::open(&path).unwrap();
        let title = if name == "a.mp3" {
            crate::tags::read(path.to_str().unwrap()).unwrap().get("title").cloned()
        } else {
            // Barfoo's reader wants sound in a file.
            lofty::mp4::Mp4File::read_from(&mut file, lofty::config::ParseOptions::new()).unwrap().ilst().unwrap().title().map(String::from)
        };
        assert_eq!(title.as_deref(), Some("x"), "{name}");
    }
}

/// More than 4 GB: nothing is written but the ends of it.
#[test]
fn large_files() {
    use super::{mp4, Begin};
    use std::io::{Result, Seek, SeekFrom, Write};
    /// Keeps the first kilobyte, and what is behind `from`.
    struct Hole { at: u64, first: Vec<u8>, from: u64, last: Vec<u8> }
    impl Write for Hole {
        fn write(&mut self, d: &[u8]) -> Result<usize> {
            let at = self.at as usize;
            if at + d.len() <= 1024 { self.first[at..at + d.len()].copy_from_slice(d) }
            if self.at >= self.from { self.last.extend(d) }
            self.at += d.len() as u64;
            Ok(d.len())
        }
        fn flush(&mut self) -> Result<()> { Ok(()) }
    }
    impl Seek for Hole {
        fn seek(&mut self, to: SeekFrom) -> Result<u64> {
            match to { SeekFrom::Start(n) => self.at = n, SeekFrom::Current(n) => self.at = self.at.wrapping_add_signed(n), SeekFrom::End(_) => unreachable!() }
            Ok(self.at)
        }
    }
    let frame = vec![0; 1 << 20];
    let count = 4200u64;
    let head = 44;
    let hole = Hole { at: 0, first: vec![0; 1024], from: head + (count << 20), last: Vec::new() };
    let mut w = mp4::Writer::new(hole, &Begin { rate: 44_100, channels: 2, frame: 1024, priming: 1024, vbr: false, config: &[0x12, 0x10], encoder: "x", tags: &[], pictures: &[] }).unwrap();
    for _ in 0..count { w.write(&frame).unwrap(); }
    let done = w.finish(count * 1024 - 1500).unwrap();
    // `mdat` with 64 bits, over what was kept free.
    let at = head as usize - 16;
    assert_eq!((&done.first[at..at + 8], u64::from_be_bytes(done.first[at + 8..at + 16].try_into().unwrap())), (&[0, 0, 0, 1, b'm', b'd', b'a', b't'][..], 16 + (count << 20)));
    let table = done.last.windows(4).position(|w| w == b"co64").unwrap();
    let chunks = u32::from_be_bytes(done.last[table + 8..table + 12].try_into().unwrap());
    assert_eq!((&done.last[4..8], chunks), (&b"moov"[..], 200));
    let last = &done.last[table + 12 + 199 * 8..][..8];
    assert_eq!(u64::from_be_bytes(last.try_into().unwrap()), head + (199 * 21 << 20));
}
