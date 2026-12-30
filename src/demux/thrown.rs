//! Thousands of damaged files of every kind, thrown at all that opens, reads, seeks and edits: each comes to an end soon and takes
//! little memory, and an edit of its tags leaves the sound as it was.

use super::*;
use crate::made::Rng;
use crate::testing::{ffmpeg, Folder, DOT};
use crate::titlefmt::Fields;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Counts what each thread takes from the heap, in all tests.
struct Counted;

thread_local! {
    /// What this thread has now, and the most it had since that was last asked.
    static HAS: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

fn count(more: isize) {
    let _ = HAS.try_with(|h| {
        let now = h.get().0 + more;
        h.set((now, h.get().1.max(now)));
    });
}

// SAFETY: all is the system's, which is asked in the same way.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(l.size() as isize);
        System.alloc(l)
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count(l.size() as isize);
        System.alloc_zeroed(l)
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        count(size as isize - l.size() as isize);
        System.realloc(p, l, size)
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count(-(l.size() as isize));
        System.dealloc(p, l);
    }
}

#[global_allocator]
static ALL: Counted = Counted;

/// How many bytes more than now this thread had at most while it ran.
fn most(run: impl FnOnce()) -> usize {
    let now = HAS.get().0;
    HAS.set((now, now));
    run();
    (HAS.get().1 - now) as usize
}

/// Files of all kinds that are so many seconds long, with tags, and this picture where they can have one.
fn made(seconds: &str, cover: &[u8]) -> Vec<(String, Vec<u8>)> {
    let dir = Folder::new(&format!("thrown-{seconds}"));
    std::fs::write(dir.join("cover.png"), cover).unwrap();
    let plain = [
        ("a.wav", "-c:a pcm_s24le"), ("b.wav", "-c:a adpcm_ms"), ("c.wav", "-c:a libmp3lame -rf64 always"), ("d.w64", "-c:a pcm_s16le"), ("e.aiff", "-c:a pcm_s16be -write_id3v2 1"), ("f.aifc", "-c:a adpcm_ima_qt"),
        ("g.flac", ""), ("h.mp2", "-c:a mp2"), ("i.aac", "-c:a aac -write_id3v2 1 -write_apetag 1"), ("j.ac3", "-c:a ac3"), ("k.eac3", "-c:a eac3"), ("l.dts", "-c:a dca -strict -2"), ("m.thd", "-c:a truehd -strict -2"),
        ("n.mka", "-c:a libopus"), ("o.mka", "-c:a flac"), ("p.mka", "-c:a wavpack"), ("q.mp4", "-c:a eac3 -movflags +frag_keyframe+delay_moov"), ("r.m4a", "-c:a alac"), ("s.mov", "-c:a pcm_s16be -movflags +faststart"),
        ("t.wma", "-c:a wmav2"), ("u.tta", "-c:a tta"), ("v.ts", "-c:a ac3"), ("w.m2ts", "-c:a ac3 -mpegts_m2ts_mode 1"), ("x.wv", "-c:a wavpack"),
    ];
    // FFmpeg's program for the tests can't read pictures: they are put in afterwards.
    let pictured = [("aa.mp3", "-c:a libmp3lame -id3v2_version 3 -write_id3v1 1"), ("ab.mp3", "-c:a libmp3lame -id3v2_version 4"), ("ac.m4a", "-c:a aac -movflags +faststart"), ("ad.m4a", "-c:a alac")];
    let of = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let sound = format!("aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=48000:d={seconds}");
    let tags = ["-metadata", "title=Näste", "-metadata", "artist=A; B", "-metadata", "track=3/12", "-metadata", "comment=what is said of it", "-metadata", "replaygain_track_gain=-7.10 dB"];
    let mut args = vec!["-f".to_string(), "lavfi".into(), "-i".into(), sound];
    for (name, how) in plain.iter().chain(&pictured) {
        args.extend(tags.map(String::from));
        args.extend(how.split_whitespace().map(String::from));
        if name.ends_with("mka") {
            args.extend(["-attach".into(), of("cover.png"), "-metadata:s:t".into(), "mimetype=image/png".into()]);
        }
        args.push(of(name));
    }
    ffmpeg(&args.iter().map(String::as_str).collect::<Vec<_>>());
    for (name, _) in pictured {
        use lofty::{config::WriteOptions, file::TaggedFileExt, picture::{MimeType, Picture, PictureType}, tag::TagExt};
        let mut file = lofty::read_from_path(dir.join(name)).unwrap();
        let tag = file.primary_tag_mut().unwrap();
        tag.push_picture(Picture::unchecked(cover.to_vec()).pic_type(PictureType::CoverFront).mime_type(MimeType::Png).build());
        tag.save_to_path(dir.join(name), WriteOptions::default().use_id3v23(name == "aa.mp3")).unwrap();
    }
    plain.iter().chain(&pictured).map(|(name, _)| (name.to_string(), std::fs::read(dir.join(name)).unwrap())).collect()
}

/// Small ones, and those that FFmpeg's program can't write.
fn files() -> Vec<(String, Vec<u8>)> {
    let mut all = made("0.4", &DOT);
    all.extend([riff::tests::made_up(), ogg::tests::made_up(), mkv::tests::made_up()].concat().into_iter().map(|(name, d)| (name.to_string(), d)));
    all
}

/// One kind of damage, or two.
fn damaged(good: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut b = good.to_vec();
    for _ in 0..rng.from(1, 2) {
        let len = b.len();
        if len < 16 {
            break;
        }
        // Mostly where the lists and tables are: near the start or the end.
        let at = |rng: &mut Rng| match rng.from(0, 3) {
            0 => rng.from(0, len - 1),
            1 => len - 1 - rng.from(0, len.min(600) - 1),
            _ => rng.from(0, len.min(3000) - 1),
        };
        match rng.from(0, 8) {
            0 => b.truncate(at(rng)),
            1 => (0..rng.from(1, 6)).for_each(|_| b[at(rng)] = rng.next() as u8),
            // A number becomes another one that is as wrong as can be.
            2 | 3 => {
                let wide = rng.of(&[1, 2, 4, 4, 4, 8]);
                let n = len as u64;
                let v = rng.of(&[0, 1, 2, u64::MAX, u64::MAX >> 1, 1 << 63, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xffff_fff0, 0x0fff_ffff, 0x1000_0000, 0x7f7f_7f7f, n, n - 1, n * 2, n / 2, 0x8000, 0xffff]);
                let v = if rng.one_in(2) { v.to_be_bytes()[8 - wide..].to_vec() } else { v.to_le_bytes()[..wide].to_vec() };
                let at = at(rng).min(len - wide);
                b[at..at + wide].copy_from_slice(&v);
            }
            // Doubled, missing, empty or elsewhere.
            way @ 4..=7 => {
                let from = at(rng);
                let to = (from + rng.of(&[1, 4, 8, 30, 200, 2000])).min(len);
                let part = b[from..to].to_vec();
                match way {
                    4 => drop(b.splice(from..from, part)),
                    5 => drop(b.drain(from..to)),
                    6 => b[from..to].fill(rng.of(&[0, 0xff])),
                    _ => {
                        let to = at(rng);
                        b.splice(to..to, part);
                    }
                }
            }
            // The whole file twice, the second one cut.
            _ => {
                let more = b[..rng.from(1, len)].to_vec();
                b.extend(more);
            }
        }
    }
    if b.starts_with(b"OggS") && rng.one_in(2) {
        ogg::tests::mend(&mut b);
    }
    b
}

/// Opens, reads all and seeks. Gives the packets of the first time through, as long as they are few.
fn read(b: &[u8], ext: &str, what: &str) -> Option<Vec<Vec<u8>>> {
    let mut d = Reader::new(Cursor::new(b.to_vec())).and_then(|r| open_reader(r, ext, Want::Pictures)).ok()?;
    let (mut p, mut first, mut bytes) = (Packet::default(), Vec::new(), 0);
    assert!(!d.info().streams.is_empty(), "{what}: no streams");
    for s in 0..d.info().streams.len().min(2) {
        d.select(s);
        for to in [None, Some(5000), Some(i64::MAX), Some(17_000), Some(i64::MIN), Some(0)] {
            if let Some(to) = to {
                let _ = d.seek(to);
            }
            let mut count = 0;
            while count < 20_000 && d.read(&mut p).unwrap_or(false) {
                (count, bytes) = (count + 1, bytes + p.data.len());
                // Headers in the middle, where one Ogg file follows another, have tags in them.
                if s == 0 && to.is_none() && !p.data.starts_with(b"\x03vorbis") {
                    first.push(p.data.clone());
                }
            }
            assert!(count < 20_000, "{what}: no end");
        }
        d.damage();
    }
    // A few times through all, and packets that overlap.
    assert!(bytes < 200 * b.len() + (1 << 20), "{what}: {bytes} bytes of {}", b.len());
    Some(first)
}

/// `BARFOO_THROWN` is how many rounds there are; without it there is one.
#[test]
fn damaged_files_of_all_kinds() {
    let rounds = std::env::var("BARFOO_THROWN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let files = files();
    const EACH: usize = 500;
    let (next, opened, begin) = (AtomicUsize::new(0), AtomicUsize::new(0), Instant::now());
    let all = files.len() * EACH * rounds;
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                if n >= all {
                    break;
                }
                let (name, good) = &files[n % files.len()];
                let what = format!("{name}, {n}");
                let b = damaged(good, &mut Rng((n as u64 + 1) << 20));
                let at = Instant::now();
                let took = most(|| {
                    if read(&b, name.rsplit('.').next().unwrap(), &what).is_some() {
                        opened.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(took < 24 * b.len() + (6 << 20), "{what}: {took} bytes of memory for {}", b.len());
                assert!(at.elapsed().as_secs() < 3, "{what}: {:?}", at.elapsed());
            });
        }
    });
    println!("{} of {all} opened, {:?}", opened.into_inner(), begin.elapsed());
}

/// Tags of damaged files: read, changed and taken out. What was heard before is heard afterwards, packet by packet, and where an edit fails the file
/// is as it was.
#[test]
fn damaged_tags_of_all_kinds() {
    use crate::tags;
    let rounds = std::env::var("BARFOO_THROWN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let files: Vec<_> = files().into_iter().filter(|(name, _)| tags::writes_into(name)).collect();
    const EACH: usize = 100;
    let (next, done, begin) = (AtomicUsize::new(0), AtomicUsize::new(0), Instant::now());
    let all = files.len() * EACH * rounds;
    let dir = Folder::new("thrown-tags");
    std::thread::scope(|s| {
        for worker in 0..6 {
            let (dir, files, next, done) = (&dir, &files, &next, &done);
            s.spawn(move || loop {
                let n = next.fetch_add(1, Ordering::Relaxed);
                if n >= all {
                    break;
                }
                let (name, good) = &files[n % files.len()];
                let ext = name.rsplit('.').next().unwrap();
                let what = format!("{name}, {n}");
                let mut rng = Rng((n as u64 + 77) << 20);
                let b = damaged(good, &mut rng);
                let path = dir.join(format!("{worker}.{ext}")).to_str().unwrap().to_string();
                std::fs::write(&path, &b).unwrap();
                let at = Instant::now();
                let took = most(|| {
                    let current = tags::read_with_pictures(&path).map(|f| f.0).unwrap_or_default();
                    let before = read(&b, ext, &what);
                    let _ = tags::embedded_cover(&path);
                    let change: Fields = [("title", rng.of(&["New", ""])), ("mood", rng.of(&["a longer text than any before it", "x"])), ("totaltracks", "9")].map(|(k, v)| (k.to_string(), v.to_string())).into();
                    let way = rng.from(0, 5);
                    let edited = match way {
                        0..=2 => tags::write(&path, &current, &change),
                        3 => tags::remove_all(&path),
                        4 => tags::clear_pictures(&path),
                        _ => tags::optimize(&path, rng.one_in(2)),
                    };
                    let now = std::fs::read(&path).unwrap();
                    if edited.is_err() {
                        assert!(now == b, "{what}: {way} failed, and the file is another one: {:?}", edited.err());
                        return;
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                    // What can't be opened may still be edited.
                    if let Some(there) = tags::read(&path).ok().filter(|_| way < 3) {
                        for (k, v) in &change {
                            assert_eq!(there.get(k).map_or("", String::as_str), v, "{what}: {k}");
                        }
                    }
                    let after = read(&now, ext, &what);
                    assert!(before == after, "{what}: {way} changed the sound: {:?} and {:?} packets", before.map(|p| p.len()), after.map(|p| p.len()));
                });
                assert!(took < 40 * b.len() + (8 << 20), "{what}: {took} bytes of memory for {}", b.len());
                assert!(at.elapsed().as_secs() < 5, "{what}: {:?}", at.elapsed());
            });
        }
    });
    println!("{} of {all} edited, {:?}", done.into_inner(), begin.elapsed());
}

/// A file that counts how often and how much is read of it.
struct Watched(Cursor<Vec<u8>>, std::sync::Arc<(AtomicUsize, AtomicUsize)>);

impl std::io::Read for Watched {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let n = self.0.read(to)?;
        self.1 .0.fetch_add(1, Ordering::Relaxed);
        self.1 .1.fetch_add(n, Ordering::Relaxed);
        Ok(n)
    }
}

impl std::io::Seek for Watched {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.0.seek(to)
    }
}

/// Adding a folder on a server to the playlist takes as long as the reads of all its files: there are few, and what isn't needed, as pictures and sound, isn't
/// among them.
#[test]
fn a_look_at_the_tags_reads_little() {
    let cover = [&DOT[..], &vec![7; 400_000]].concat();
    let mut long = made("20", &cover);
    long.push(("a.tak".into(), riff::tests::long_tak(400)));
    for (name, data) in long {
        let size = data.len();
        let seen = std::sync::Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
        let r = Reader::new(Watched(Cursor::new(data), seen.clone())).unwrap();
        let ext = name.rsplit('.').next().unwrap();
        let d = open_reader(r, ext, Want::Tags);
        let (reads, bytes) = (seen.0.load(Ordering::Relaxed), seen.1.load(Ordering::Relaxed));
        println!("{name}: {reads} reads, {} KB of {}{}", bytes >> 10, size >> 10, if d.is_err() { ", not opened" } else { "" });
        // Bare frames are looked at in several places, and in short files all, as nothing says how long the sound is.
        let bare = matches!(ext, "mp2" | "aac" | "ac3" | "eac3" | "dts" | "thd" | "ts" | "m2ts") || name == "c.wav";
        let (most, room) = if bare { (24, 1800 << 10) } else { (5, 200 << 10) };
        assert!(reads <= most && bytes <= room, "{name}: {reads} reads, {bytes} bytes");
    }
}

/// A file of many GB that isn't anywhere: some parts at their places, and between them bytes that tell where they are.
struct Huge {
    parts: Vec<(u64, Vec<u8>)>,
    len: u64,
    at: u64,
}

fn there(at: u64) -> u8 {
    (at.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

impl std::io::Read for Huge {
    fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
        let n = to.len().min(self.len.saturating_sub(self.at) as usize);
        for (i, b) in to[..n].iter_mut().enumerate() {
            let at = self.at + i as u64;
            *b = self.parts.iter().find_map(|(from, d)| d.get(at.checked_sub(*from)? as usize).copied()).unwrap_or(there(at));
        }
        self.at += n as u64;
        Ok(n)
    }
}

impl std::io::Seek for Huge {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.at = match to {
            std::io::SeekFrom::Start(n) => n,
            std::io::SeekFrom::End(n) => self.len.wrapping_add_signed(n),
            std::io::SeekFrom::Current(n) => self.at.wrapping_add_signed(n),
        };
        Ok(self.at)
    }
}

/// An index whose places are `by` further on, in 64 bits.
fn further(d: &[u8], by: u64) -> Vec<u8> {
    let (mut out, mut at) = (Vec::new(), 0);
    while at < d.len() {
        let n = u32::from_be_bytes(d[at..at + 4].try_into().unwrap()) as usize;
        let (kind, body) = (&d[at + 4..at + 8], &d[at + 8..at + n]);
        let (kind, body) = match kind {
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => (kind, further(body, by)),
            b"stco" => (&b"co64"[..], [body[..8].to_vec(), body[8..].as_chunks::<4>().0.iter().flat_map(|p| (u64::from(u32::from_be_bytes(*p)) + by).to_be_bytes()).collect()].concat()),
            _ => (kind, body.to_vec()),
        };
        out.extend([&(body.len() as u32 + 8).to_be_bytes()[..], kind, &body].concat());
        at += n;
    }
    out
}

/// Sound beyond 4 GB is found, played to its end and sought to the sample.
#[test]
fn files_of_more_than_4_gb() {
    const FAR: u64 = 5 << 30;
    let open = |parts: Vec<(u64, Vec<u8>)>, len: u64, ext: &str| open_reader(Reader::new(Huge { parts, len, at: 0 }).unwrap(), ext, Want::Tags).unwrap();
    // PCM of 24 bits.
    let fmt = [&1u16.to_le_bytes()[..], &2u16.to_le_bytes(), &96_000u32.to_le_bytes(), &576_000u32.to_le_bytes(), &6u16.to_le_bytes(), &24u16.to_le_bytes()].concat();
    let frames = FAR / 6;
    let size = frames * 6;
    let rf64 = [&b"RF64\xff\xff\xff\xffWAVEds64\x1c\0\0\0"[..], &(size + 72).to_le_bytes(), &size.to_le_bytes(), &frames.to_le_bytes(), &[0; 4], b"fmt \x10\0\0\0", &fmt, b"data\xff\xff\xff\xff"].concat();
    let own = [0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
    let w64 = [&b"riff\x2e\x91\xcf\x11\xa5\xd6\x28\xdb\x04\xc1\0\0"[..], &(size + 104).to_le_bytes(), b"wave", &own, b"fmt ", &own, &40u64.to_le_bytes(), &fmt, b"data", &own, &(size + 24).to_le_bytes()].concat();
    for (head, ext) in [(rf64, "wav"), (w64, "w64")] {
        let from = head.len() as u64;
        let mut d = open(vec![(0, head)], from + size, ext);
        assert_eq!(d.info().streams[0].length, Length::Exact(frames as i64), "{ext}");
        let mut p = Packet::default();
        for to in [0, (1 << 32) / 6, (1 << 32) / 6 + 1, frames - 4097, frames - 3] {
            d.seek(to as i64).unwrap();
            assert!(d.read(&mut p).unwrap());
            assert_eq!((p.time, u64::from(p.frames)), (Some(to as i64), (frames - to).min(4096)), "{ext}");
            assert!(p.data.iter().enumerate().all(|(i, b)| *b == there(from + to * 6 + i as u64)), "{ext}: {to}");
        }
        assert!(!d.read(&mut p).unwrap());
    }
    // The same as in a small file, with a hole before the sound.
    let files = made("0.4", &DOT);
    let of = |name: &str| &files.iter().find(|f| f.0 == name).unwrap().1;
    let small = of("r.m4a");
    let index = small.windows(4).rposition(|w| w == b"moov").unwrap() - 4;
    let start = usize::from(small[3]);
    let head = [&small[..start], &[0, 0, 0, 1], b"mdat", &(FAR + (index - start) as u64).to_be_bytes()].concat();
    let moov = further(&small[index..], FAR);
    let mp4 = (vec![(0, head), (FAR, small[..index].to_vec()), (FAR + index as u64, moov.clone())], FAR + (index + moov.len()) as u64);
    let small = of("n.mka");
    // Matroska without places: the segment's size and, up to the first cluster, everything but what names places goes, and nothing is there for a while.
    let number = |at: usize| {
        let n = small[at].leading_zeros() as usize + 1;
        (n, small[at + 1..at + n].iter().fold(u64::from(small[at]) & ((1 << (8 - n)) - 1), |v, b| v << 8 | u64::from(*b)) as usize)
    };
    let segment = small.windows(4).position(|w| w == [0x18, 0x53, 0x80, 0x67]).unwrap();
    let mut head = [&small[..segment + 4], &[1, 255, 255, 255, 255, 255, 255, 255]].concat();
    let mut at = segment + 4 + number(segment + 4).0;
    let mut clusters = Vec::<u8>::new();
    while at < small.len() {
        let id = small[at].leading_zeros() as usize + 1;
        let (n, size) = number(at + id);
        let all = &small[at..at + id + n + size];
        match &small[at..at + id] {
            [0x1f, 0x43, 0xb6, 0x75] => clusters.extend(all),
            // The list of places, the index and what is empty.
            [0x11, 0x4d, 0x9b, 0x74] | [0x1c, 0x53, 0xbb, 0x6b] | [0xec] => {}
            _ => head.extend(all),
        }
        at += all.len();
    }
    let hole = FAR - head.len() as u64 - 9;
    head.extend([0xec]);
    head.extend((1 << 56 | hole).to_be_bytes());
    let end = FAR + clusters.len() as u64;
    let mka = (vec![(0, head), (FAR, clusters)], end);
    for (name, (parts, len)) in [("r.m4a", mp4), ("n.mka", mka)] {
        let ext = &name[2..];
        let (mut a, mut b) = (open_reader(Reader::new(Cursor::new(of(name).clone())).unwrap(), ext, Want::Tags).unwrap(), open(parts, len, ext));
        for to in [None, Some(9000), Some(0)] {
            let [a, b] = [&mut a, &mut b].map(|d| {
                if let Some(to) = to {
                    d.seek(to).unwrap();
                }
                let (mut p, mut all) = (Packet::default(), Vec::new());
                while d.read(&mut p).unwrap() {
                    all.push((p.time, p.frames, p.data.clone()));
                }
                assert!(!all.is_empty() && d.damage().is_empty(), "{name}");
                all
            });
            // Without an index a seek may go farther back.
            assert!(a == b || to.is_some_and(|to| b[0].0 <= Some(to) && (a.ends_with(&b) || b.ends_with(&a))), "{name}, {to:?}: {} and {} packets", a.len(), b.len());
        }
    }
}

/// How fast packets come out of each kind of file, without any decoding, and how long opening one takes.
#[test]
#[ignore = "times"]
fn packets_come_fast() {
    let mut all = made("20", &DOT);
    all.push(("a.tak".into(), riff::tests::long_tak(400)));
    for (name, data) in all {
        let ext = name.rsplit('.').next().unwrap();
        let open = || open_reader(Reader::new(Cursor::new(data.clone())).unwrap(), ext, Want::Tags);
        let Ok(mut d) = open() else { continue };
        let (mut p, mut best) = (Packet::default(), f64::MAX);
        let (mut count, mut bytes) = (0, 0);
        for _ in 0..15 {
            d.seek(0).unwrap();
            (count, bytes) = (0, 0);
            let at = Instant::now();
            while d.read(&mut p).unwrap() {
                (count, bytes) = (count + 1, bytes + p.data.len());
            }
            best = best.min(at.elapsed().as_secs_f64());
        }
        let opened = (0..15).map(|_| {
            let r = Reader::new(Cursor::new(data.clone())).unwrap();
            let at = Instant::now();
            drop(open_reader(r, ext, Want::Tags));
            at.elapsed().as_micros()
        }).min().unwrap();
        println!("{name}: {count} packets, {:.0} ns each, {:.0} MB/s, opened in {opened} us", best * 1e9 / count.max(1) as f64, bytes as f64 / best / 1e6);
    }
}

/// How long the files listed in `BARFOO_REAL` take to look at, each once.
#[test]
#[ignore = "real files"]
fn a_look_at_real_files() {
    let list = std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap();
    let begin = Instant::now();
    let (mut count, mut bad) = (0, 0);
    for path in list.lines() {
        count += 1;
        bad += u32::from(crate::decode::probe_file(path).is_err());
    }
    println!("{count} files, {bad} of them not opened, {:.2} ms each", begin.elapsed().as_secs_f64() * 1e3 / f64::from(count));
}
