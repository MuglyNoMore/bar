use super::*;
use crate::demux::mkv::tests::{all, as_ffmpeg, decoded, made, sought_as_whole};
use crate::testing::{floats, path, told};
use crate::demux::{open, open_reader, Input};
use std::io::Cursor;

/// How a test's stream is written.
#[derive(Clone, Copy)]
struct How {
    serial: u32,
    /// Audio packets on a page.
    per: usize,
    /// Samples the first granule is ahead of what was counted, and those cut off at the end.
    start: i64,
    trim: i64,
    /// Is the last page marked?
    ends: bool,
}

const USUAL: How = How { serial: 7, per: 4, start: 0, trim: 0, ends: true };

fn lace(d: &[u8]) -> Vec<u8> {
    let mut l = vec![255; d.len() / 255];
    l.push((d.len() % 255) as u8);
    l
}

/// The pages of a stream. `frames` of each packet of audio.
fn pages(headers: &[Vec<u8>], audio: &[Packet], h: How) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![];
    let mut page = |flags: u8, granule: i64, lacing: &[u8], body: &[u8]| {
        let n = out.len() as u32;
        let mut p = [&b"OggS\0"[..], &[flags], &granule.to_le_bytes(), &h.serial.to_le_bytes(), &n.to_le_bytes(), &[0; 4], &[lacing.len() as u8], lacing, body].concat();
        let sum = crc32(0, &p).to_le_bytes();
        p[22..26].copy_from_slice(&sum);
        out.push(p);
    };
    // Packets on pages of up to 255 pieces, the rest of a long one on the next.
    let mut put = |first: bool, packets: &[&[u8]], granules: &[i64], last: bool| {
        let (lacing, body): (Vec<u8>, Vec<u8>) = (packets.iter().flat_map(|p| lace(p)).collect(), packets.concat());
        let (mut at, mut open, mut whole, n) = (0, false, 0, lacing.len().div_ceil(255));
        for (i, l) in lacing.chunks(255).enumerate() {
            let size: usize = l.iter().map(|n| usize::from(*n)).sum();
            let flags = if open { CONTINUED } else { 0 } | if first { FIRST } else { 0 } | if last && i + 1 == n { LAST } else { 0 };
            let ending = l.iter().filter(|n| **n < 255).count();
            whole += ending;
            page(flags, if ending == 0 { -1 } else { granules[whole - 1] }, l, &body[at..at + size]);
            (at, open) = (at + size, l.last() == Some(&255));
        }
    };
    put(true, &[&headers[0]], &[0], false);
    if headers.len() > 1 {
        put(false, &headers[1..].iter().map(|h| &h[..]).collect::<Vec<_>>(), &[0; 9], false);
    }
    let mut granule = h.start;
    let n = audio.len().div_ceil(h.per);
    for (i, lot) in audio.chunks(h.per).enumerate() {
        let mut granules: Vec<i64> = lot.iter().map(|p| { granule += i64::from(p.frames); granule }).collect();
        let last = i + 1 == n;
        *granules.last_mut().unwrap() -= if last { h.trim } else { 0 };
        put(false, &lot.iter().map(|p| &p.data[..]).collect::<Vec<_>>(), &granules, last && h.ends);
    }
    out
}

fn comments(tags: &[&str]) -> Vec<u8> {
    let mut b = [&4u32.to_le_bytes()[..], b"test", &(tags.len() as u32).to_le_bytes()].concat();
    for t in tags {
        b.extend((t.len() as u32).to_le_bytes());
        b.extend(t.as_bytes());
    }
    b
}

/// Header packets and audio of a stream that `ffmpeg` encodes.
fn source(name: &str, codec: &str, args: &[&str], tags: &[&str]) -> (Params, Vec<Vec<u8>>, Vec<Packet>) {
    let path = made(&format!("ogg-{name}.mka"), &[&["-c:a", codec, "-strict", "-2"], args].concat());
    let mut i = open(&path, Want::Audio).unwrap();
    let (p, audio) = (i.stream().params.clone(), all(&mut i));
    std::fs::remove_file(path).unwrap();
    let c = comments(tags);
    let headers = match p.codec {
        Some(Codec::Vorbis) => {
            let h = samples::headers(&p.extra).unwrap();
            vec![h[0].to_vec(), [b"\x03vorbis", &c[..], &[1]].concat(), h[2].to_vec()]
        }
        Some(Codec::Opus) => vec![p.extra.clone(), [b"OpusTags", &c[..]].concat()],
        _ => vec![[b"\x7fFLAC\x01\0\0\x01fLaC\0\0\0\x22", &p.extra[..]].concat(), [&[0x84, 0, 0, c.len() as u8], &c[..]].concat()],
    };
    (p, headers, audio)
}

fn input(file: Vec<u8>) -> Input {
    Input::new(open_reader(Reader::new(Cursor::new(file)).unwrap(), "", Want::Pictures).unwrap(), 0)
}

/// What stands before the damage is shown.
#[test]
fn comments_up_to_the_damage() {
    let mut b = comments(&["TITLE=One", "ARTIST=Two"]);
    let both = [&b"TITLE=One"[..], b"ARTIST=Two"];
    assert_eq!(fields_of(&b), both);
    // One more is counted than there are, then the last one is cut short.
    b[8] = 3;
    assert_eq!(fields_of(&b), both);
    b.pop();
    assert_eq!(fields_of(&b), both[..1]);
    assert!(fields_of(&[9, 0, 0, 0]).is_empty());
}

/// Packets, times and sound of whole streams, with an end that is cut and one that isn't marked.
#[test]
fn streams_as_ffmpeg() {
    for (name, codec, args) in [("a", "vorbis", &["-b:a", "128k"][..]), ("b", "libopus", &["-b:a", "96k"]), ("c", "flac", &[]), ("d", "flac", &["-ac", "6", "-ar", "96000", "-sample_fmt", "s32"])] {
        let (p, headers, audio) = source(name, codec, args, &["TITLE=A title", "ARTIST=One", "artist=Two"]);
        let count: i64 = audio.iter().map(|p| i64::from(p.frames)).sum();
        for (n, h) in [USUAL, How { trim: 300, per: 9, ..USUAL }, How { ends: false, per: 1, ..USUAL }, How { trim: 100, ends: false, ..USUAL }].into_iter().enumerate() {
            let path = path(&format!("{name}{n}.ogg"));
            std::fs::write(&path, pages(&headers, &audio, h).concat()).unwrap();
            let mut i = open(&path, Want::Tags).unwrap();
            let s = i.stream().clone();
            assert_eq!((s.params.codec, s.params.rate, s.params.channels, s.params.bits), (p.codec, p.rate, p.channels, if codec == "flac" { p.bits } else { 0 }));
            assert_eq!(s.tags, [("title".into(), "A title".into()), ("artist".into(), "One;Two".to_string())]);
            let skip = if codec == "libopus" { i64::from(p.extra[10]) | i64::from(p.extra[11]) << 8 } else { 0 };
            let length = count - h.trim - skip;
            assert_eq!(s.length, if h.ends { Length::Exact(length) } else { Length::Given(length) }, "{path}");
            let got = all(&mut i);
            assert_eq!(got[0].time, Some(-skip));
            let end = got.last().unwrap();
            assert_eq!((end.time.unwrap() + i64::from(end.frames), end.end), (count - skip, (h.ends && h.trim > 0).then_some(length)));
            // Without a mark FFmpeg makes other times of the last page.
            if h.ends || h.trim == 0 {
                as_ffmpeg(&path, &got, s.clock);
            }
            if codec != "flac" {
                let (at, ours) = decoded(&mut { i.seek(0.0).unwrap(); i }, 2);
                let want = floats(&path, 0);
                assert!(at == 0 && ours.len() == want.len(), "{path}: {} from {at} for {}", ours.len() / 2, want.len() / 2);
                assert!(ours == want, "{path}");
                sought_as_whole(&mut open(&path, Want::Audio).unwrap(), &ours, 2);
            }
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// FLAC out of either container, through barfoo's decoder: FFmpeg's samples, also after seeks and where the frames' numbers don't begin at 0.
#[test]
fn flac_comes_out_whole() {
    use crate::flacsrc::Flac;
    let rest = |f: &mut Flac| {
        let (mut out, mut at) = (vec![], None);
        while f.read().unwrap() {
            at = at.or(Some(f.at()));
            out.append(&mut f.data);
        }
        (at, out)
    };
    for (name, args, n) in [("o", &[][..], 2usize), ("p", &["-ac", "6", "-ar", "96000", "-sample_fmt", "s32"], 6)] {
        let mka = made(&format!("{name}.mka"), &[&["-c:a", "flac"], args].concat());
        let (_, h, a) = source(name, "flac", args, &[]);
        let (ogg, cut) = (path(&format!("{name}.ogg")), path(&format!("{name}-cut.ogg")));
        std::fs::write(&ogg, pages(&h, &a, USUAL).concat()).unwrap();
        // Without its first ten frames.
        std::fs::write(&cut, pages(&h, &a[10..], USUAL).concat()).unwrap();
        for path in [&mka, &ogg, &cut] {
            let want: Vec<i32> = told(path, &["-f", "s32le"]).as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
            let mut f = Flac::demuxed(open(path, Want::Audio).unwrap()).unwrap();
            // Before anything was read, too.
            for to in [0.9, 0.0, 2.0, 1.234] {
                f.seek(to).unwrap();
                let (at, got) = rest(&mut f);
                let at = at.unwrap();
                let from = (at * f64::from(f.fmt.rate)).round() as usize * n;
                assert!(at <= to && at > to - 0.7, "{path}: {at} for {to}");
                assert!(got == want[from..], "{path} from {to}");
            }
            let mut f = Flac::demuxed(open(path, Want::Audio).unwrap()).unwrap();
            assert!((f.duration().unwrap() - (want.len() / n) as f64 / f64::from(f.fmt.rate)).abs() < 0.002, "{path}: {:?}", f.duration());
            assert!(rest(&mut f) == (Some(0.0), want) && f.damage().is_empty() && usize::from(f.fmt.channels) == n);
        }
        for path in [mka, ogg, cut] {
            std::fs::remove_file(path).unwrap();
        }
    }
}

/// Files one after the other are one track, and each of them sounds as it does alone.
#[test]
fn chained_files_go_on() {
    let (_, h1, a1) = source("e", "vorbis", &["-b:a", "160k", "-t", "1.3"], &["TITLE=First"]);
    let (_, h2, a2) = source("f", "vorbis", &["-b:a", "64k", "-t", "2"], &["TITLE=Second"]);
    let (one, two) = (pages(&h1, &a1, How { trim: 200, ..USUAL }).concat(), pages(&h2, &a2, How { serial: 8, trim: 77, ..USUAL }).concat());
    let alone = |f: &[u8]| decoded(&mut input(f.to_vec()), 2).1;
    let want = [alone(&one), alone(&two), alone(&one)].concat();
    // The third has the first one's number again, but not next to it.
    let mut i = input([&one[..], &two, &pages(&h1, &a1, How { serial: 9, trim: 200, ..USUAL }).concat()].concat());
    assert_eq!(i.stream().length, Length::Exact(want.len() as i64 / 2));
    let (at, got) = decoded(&mut i, 2);
    assert!(at == 0 && got == want, "{} for {}", got.len(), want.len());
    sought_as_whole(&mut i, &want, 2);
    // One with another rate can't follow.
    let (_, h3, a3) = source("g", "vorbis", &["-ar", "44100", "-t", "1"], &[]);
    let mut i = input([&one[..], &pages(&h3, &a3, How { serial: 3, ..USUAL }).concat()].concat());
    assert_eq!(decoded(&mut i, 2).1, alone(&one));
    assert_eq!(i.damage().len(), 1);
}

/// What stands before the sound of the second file isn't heard.
#[test]
fn chained_opus_as_ffmpeg() {
    let (_, h1, a1) = source("t", "libopus", &["-b:a", "96k", "-t", "1.3"], &["TITLE=First"]);
    let (_, h2, a2) = source("u", "libopus", &["-b:a", "64k", "-t", "2"], &["TITLE=Second"]);
    let file = [pages(&h1, &a1, How { trim: 200, ..USUAL }), pages(&h2, &a2, How { serial: 8, trim: 77, ..USUAL })].concat().concat();
    let path = path("chain.ogg");
    std::fs::write(&path, &file).unwrap();
    let want = floats(&path, 0);
    std::fs::remove_file(path).unwrap();
    let mut i = input(file);
    assert_eq!(i.stream().length, Length::Exact(want.len() as i64 / 2));
    let (at, got) = decoded(&mut i, 2);
    assert!(at == 0 && got.len() == want.len(), "{} for {}", got.len() / 2, want.len() / 2);
    let far = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(far == 0, "apart {far}");
    sought_as_whole(&mut i, &want, 2);
}

/// Streams side by side, one of them of a kind that isn't played.
#[test]
fn multiplexed_streams_come_apart() {
    let (_, h1, a1) = source("h", "vorbis", &["-b:a", "128k"], &["TITLE=First"]);
    let (_, h2, a2) = source("i", "libopus", &["-b:a", "64k", "-ac", "1"], &["TITLE=Second"]);
    let other = pages(&[b"\x80theora\x03\x02\x01".to_vec(), vec![5; 700]], &a2, How { serial: 99, per: 3, ..USUAL });
    let (one, two) = (pages(&h1, &a1, USUAL), pages(&h2, &a2, How { serial: 8, ..USUAL }));
    let mut file = [&other[0][..], &one[0], &two[0]].concat();
    for k in 1..other.len().max(one.len()).max(two.len()) {
        for s in [&two, &other, &one] {
            file.extend(s.get(k).into_iter().flatten());
        }
    }
    let d = open_reader(Reader::new(Cursor::new(file)).unwrap(), "", Want::Tags).unwrap();
    assert_eq!(d.info().streams.iter().map(|s| (s.params.codec, s.tags[0].1.as_str())).collect::<Vec<_>>(), [(Some(Codec::Vorbis), "First"), (Some(Codec::Opus), "Second")]);
    let mut i = Input::new(d, 1);
    let got = all(&mut i);
    assert!(got.iter().map(|p| &p.data).eq(a2.iter().map(|p| &p.data)));
    for to in [1.0, 2.5, 0.0] {
        i.seek(to).unwrap();
        let again = all(&mut i);
        let k = got.len() - again.len();
        assert!(again[0].time == got[k].time && again[0].data == got[k].data && again[0].time.unwrap() <= (to * 48_000.0) as i64);
    }
    assert!(i.damage().is_empty());
}

/// A stream cut from a longer one begins at 0. One whose first page has a smaller time than it has samples isn't heard before 0.
#[test]
fn streams_begin_where_their_times_say() {
    let (_, h, a) = source("j", "vorbis", &["-b:a", "128k"], &[]);
    let whole = decoded(&mut input(pages(&h, &a, USUAL).concat()), 2).1;
    let mut later = input(pages(&h, &a, How { start: 1_000_000, ..USUAL }).concat());
    assert_eq!(later.stream().length, Length::Exact(whole.len() as i64 / 2));
    assert!(decoded(&mut later, 2) == (0, whole.clone()));
    sought_as_whole(&mut later, &whole, 2);
    let mut cut = input(pages(&h, &a, How { start: -500, ..USUAL }).concat());
    assert!(decoded(&mut cut, 2) == (0, whole[1000..].to_vec()));
    sought_as_whole(&mut cut, &whole[1000..], 2);
}

/// Audio on the page where a header packet ends that began on the page before, and FLAC's blocks without a mark on the last one.
#[test]
fn headers_that_share_pages() {
    let (_, h, a) = source("q", "vorbis", &["-b:a", "128k", "-t", "1"], &[]);
    let good = all(&mut input(pages(&h, &a, USUAL).concat()));
    let long = [&h[1..], &[a[0].data.clone(), a[1].data.clone(), a[2].data.clone()]].concat().concat();
    let lacing: Vec<u8> = h[1..].iter().chain(a[..3].iter().map(|p| &p.data)).flat_map(|d| lace(d)).collect();
    let cut = (h[1].len() / 255 + 1) + h[2].len() / 510;
    let size = |l: &[u8]| l.iter().map(|n| usize::from(*n)).sum::<usize>();
    let page = |flags: u8, granule: i64, n: u32, lacing: &[u8], body: &[u8]| {
        let mut p = [&b"OggS\0"[..], &[flags], &granule.to_le_bytes(), &7u32.to_le_bytes(), &n.to_le_bytes(), &[0; 4], &[lacing.len() as u8], lacing, body].concat();
        let sum = crc32(0, &p).to_le_bytes();
        p[22..26].copy_from_slice(&sum);
        p
    };
    let first = size(&lacing[..cut]);
    let heard = |n: usize| a[..n].iter().map(|p| i64::from(p.frames)).sum::<i64>();
    let mut file = [pages(&h, &a, USUAL)[0].clone(), page(0, 0, 1, &lacing[..cut], &long[..first]), page(CONTINUED, heard(3), 2, &lacing[cut..], &long[first..])].concat();
    for (i, p) in a[3..].iter().enumerate() {
        let l = lace(&p.data);
        file.extend(page(if i + 4 == a.len() { LAST } else { 0 }, heard(4 + i), 3 + i as u32, &l, &p.data));
    }
    let got = all(&mut input(file));
    assert!(got.len() == good.len() && got.iter().zip(&good).all(|(a, b)| (&a.data, a.time) == (&b.data, b.time)), "{} for {}", got.len(), good.len());

    let (_, mut h, a) = source("r", "flac", &["-t", "1"], &["TITLE=x"]);
    h[1][0] &= 0x7f;
    let mut i = input(pages(&h, &a, USUAL).concat());
    assert_eq!((i.stream().tags.len(), all(&mut i).len()), (1, a.len()));
}

/// Speex counts by its header; there is no encoder for it here.
#[test]
fn speex_is_counted_by_its_header() {
    let mut head = vec![0; 80];
    head[..8].copy_from_slice(b"Speex   ");
    for (at, v) in [(28, 1u32), (32, 80), (36, 16_000), (40, 1), (44, 4), (48, 1), (56, 320), (64, 2)] {
        head[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    let audio: Vec<Packet> = (0..200u32).map(|i| Packet { data: vec![i as u8; 60 + i as usize], frames: 640, ..Default::default() }).collect();
    let mut i = input(pages(&[head, comments(&["TITLE=Talk"])], &audio, How { start: -143, ..USUAL }).concat());
    let s = i.stream().clone();
    assert_eq!((s.params.codec, s.params.rate, s.params.channels, s.length, s.tags[0].1.as_str()), (Some(Codec::Speex), 16_000, 1, Length::Exact(200 * 640 - 143), "Talk"));
    let got = all(&mut i);
    assert!(got.iter().zip(&audio).enumerate().all(|(n, (a, b))| a.data == b.data && a.time == Some(n as i64 * 640 - 143)) && got.len() == 200);
    i.seek(4.0).unwrap();
    let mut p = Packet::default();
    assert!(i.read(&mut p).unwrap() && p.time.unwrap() <= 64_000 - 1280 && p.time.unwrap() > 64_000 - 640 * 12 && audio[((p.time.unwrap() + 143) / 640) as usize].data == p.data);
}

/// Pages with sound whose time is 0, the last one's too: nothing is lost, and seeks aren't led astray.
#[test]
fn pages_without_a_time() {
    let (_, h, a) = source("s", "vorbis", &["-b:a", "128k"], &[]);
    let mut file = pages(&h, &a, How { per: 1, ..USUAL });
    let whole = decoded(&mut input(file.concat()), 2).1;
    let n = file.len();
    for (_, p) in file.iter_mut().enumerate().filter(|(i, _)| *i > 9 && (i % 3 > 0 || i + 1 == n)) {
        p[6..14].fill(0);
        p[22..26].fill(0);
        let sum = crc32(0, p).to_le_bytes();
        p[22..26].copy_from_slice(&sum);
    }
    let mut i = input(file.concat());
    assert!((i.stream().length.ticks().unwrap() - whole.len() as i64 / 2).abs() <= 4096, "{:?}", i.stream().length);
    assert!(decoded(&mut i, 2) == (0, whole.clone()));
    sought_as_whole(&mut i, &whole, 2);
}

#[test]
fn a_page_that_fails_is_passed_over() {
    let (_, h, a) = source("k", "vorbis", &["-b:a", "128k"], &[]);
    let mut all_pages = pages(&h, &a, USUAL);
    let good = all(&mut input(all_pages.concat()));
    let n = all_pages.len() / 2;
    let middle = all_pages[n].len() / 2;
    all_pages[n][middle] ^= 4;
    let mut i = input(all_pages.concat());
    let got = all(&mut i);
    let damage = i.damage();
    println!("{} of {} packets, damage at {damage:?}", got.len(), good.len());
    assert!(damage.len() == 1 && got.len() + 4 == good.len());
    // The first one after the hole joins on to another than it did.
    assert_eq!(got.iter().rev().take(60).map(|p| p.time).collect::<Vec<_>>(), good.iter().rev().take(60).map(|p| p.time).collect::<Vec<_>>());
}

#[test]
fn pictures_of_all_kinds() {
    let data: Vec<u8> = (0..900u32).map(|i| (i * 7) as u8).collect();
    let long = |n: usize| (n as u32).to_be_bytes();
    let block = [&long(3)[..], &long(9), b"image/png", &long(4), b"text", &[0; 16], &long(data.len()), &data].concat();
    let whole = format!("METADATA_BLOCK_PICTURE={}", data_encoding::BASE64.encode(&block));
    let bare = format!("COVERART={}", data_encoding::BASE64.encode(&data));
    let (_, h, a) = source("l", "libopus", &["-t", "0.5"], &["TITLE=x", &whole, &bare, "COVERARTMIME=image/png"]);
    let i = input(pages(&h, &a, USUAL).concat());
    let info = i.info();
    assert_eq!((info.picture_count, i.stream().tags.len()), (2, 1));
    assert_eq!(info.pictures[0], Picture { kind: 3, mime: "image/png".into(), description: "text".into(), data: data.clone() });
    assert_eq!(info.pictures[1].data, data);
    assert!((0..block.len()).all(|n| picture(&block[..n]).is_none()));
}

/// Vorbis, twice in a row, Opus and FLAC, with tags and a picture.
pub fn made_up() -> Vec<(&'static str, Vec<u8>)> {
    let cover = [&3u32.to_be_bytes()[..], &9u32.to_be_bytes(), b"image/png", &[0; 20], &(crate::testing::DOT.len() as u32).to_be_bytes(), &crate::testing::DOT].concat();
    let cover = format!("METADATA_BLOCK_PICTURE={}", data_encoding::BASE64.encode(&cover));
    let tags = ["TITLE=x", "ARTIST=A", "ARTIST=B", &cover, "COMMENT=what is said of it"];
    let (_, h, a) = source("m", "vorbis", &["-b:a", "64k", "-t", "0.8"], &tags);
    let (_, h2, a2) = source("n", "flac", &["-ac", "1", "-ar", "8000", "-t", "0.8"], &["TITLE=x"]);
    let (_, h3, a3) = source("o", "libopus", &["-b:a", "64k", "-ar", "48000", "-t", "0.8"], &tags);
    let one = pages(&h, &a, USUAL).concat();
    let two = [&one[..], &pages(&h, &a, How { serial: 4, trim: 9, ..USUAL }).concat()].concat();
    vec![("a.ogg", one), ("b.ogg", two), ("c.oga", pages(&h2, &a2, USUAL).concat()), ("d.opus", pages(&h3, &a3, USUAL).concat())]
}

/// Puts the right checksum on every page that is whole: damage gets further with it.
pub fn mend(f: &mut [u8]) {
    let mut at = 0;
    while let Some(i) = f[at..].windows(5).position(|w| w == b"OggS\0") {
        at += i;
        let Some(n) = f.get(at + 26).map(|n| usize::from(*n)) else { break };
        let Some(size) = f.get(at + 27..at + 27 + n).map(|l| l.iter().map(|n| usize::from(*n)).sum::<usize>()) else { break };
        let Some(p) = f.get_mut(at..at + 27 + n + size) else { break };
        p[22..26].fill(0);
        let sum = crc32(0, p).to_le_bytes();
        p[22..26].copy_from_slice(&sum);
        at += 27;
    }
}

/// Files listed in `BARFOO_REAL`, which are only read: packets and sound against FFmpeg's.
#[test]
#[ignore]
fn real_files() {
    for path in std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap().lines() {
        let begin = std::time::Instant::now();
        let mut i = open(path, Want::Tags).unwrap();
        let s = i.stream().clone();
        println!("{path}\n  opened in {:?}: {:?} {} Hz, {} channels, {:?}, tags {:?}", begin.elapsed(), s.params.codec, s.params.rate, s.params.channels, s.length, s.tags);
        let (at, ours) = decoded(&mut i, s.params.channels.into());
        // FFmpeg writes what it makes beside its input, which is read only: it gets a copy.
        let copy = crate::testing::path("real.ogg");
        std::fs::write(&copy, std::fs::read(path).unwrap()).unwrap();
        let want = floats(&copy, 0);
        let n = usize::from(s.params.channels);
        println!("  {} samples from {at} on for {}, the same: {}, damage {:?}", ours.len() / n, want.len() / n, ours == want, i.damage());
        sought_as_whole(&mut i, &ours, n);
        std::fs::remove_file(copy).unwrap();
    }
}
