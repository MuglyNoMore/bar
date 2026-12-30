use super::*;
use std::io::{Cursor, Write};

const JPEG: [u8; 9] = [0xff, 0xd8, 0xff, 0x00, 0x00, 0xff, 0xe0, 0xff, 0x00];

fn spread(n: usize) -> [u8; 4] {
    [21, 14, 7, 0].map(|s| (n >> s & 0x7f) as u8)
}

fn frame(version: u8, name: &str, bits: u16, d: &[u8]) -> Vec<u8> {
    let mut f = name.as_bytes().to_vec();
    match version {
        2 => f.extend(&(d.len() as u32).to_be_bytes()[1..]),
        3 => f.extend((d.len() as u32).to_be_bytes()),
        _ => f.extend(spread(d.len())),
    }
    if version > 2 {
        f.extend(bits.to_be_bytes());
    }
    f.extend(d);
    f
}

fn tag(version: u8, flags: u8, body: &[u8]) -> Vec<u8> {
    let mut t = vec![b'I', b'D', b'3', version, 0, flags];
    t.extend(spread(body.len()));
    t.extend(body);
    t
}

/// What unsynchronisation makes of it.
fn pushed(d: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, b) in d.iter().enumerate() {
        out.push(*b);
        if *b == 0xff && d.get(i + 1).is_none_or(|n| *n == 0 || *n >= 0xe0) {
            out.push(0);
        }
    }
    out
}

fn text(s: &str) -> Vec<u8> {
    [&[3], s.as_bytes()].concat()
}

/// UTF-16 with its mark, and a zero behind.
fn wide(s: &str, big: bool) -> Vec<u8> {
    let turn = |w: u16| if big { w.to_be_bytes() } else { w.to_le_bytes() };
    std::iter::once(0xfeff).chain(s.encode_utf16()).chain([0]).flat_map(turn).collect()
}

fn picture() -> Vec<u8> {
    [&[0][..], b"image/jpg\0\x03front  \0", &JPEG].concat()
}

fn packed(d: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(d).unwrap();
    e.finish().unwrap()
}

fn has(t: &Tags, want: &[(&str, &str)]) {
    let got: Vec<_> = t.fields.iter().map(|(k, v)| (&k[..], &v[..])).collect();
    assert_eq!(got, want);
}

#[test]
fn id3v2_of_every_version() {
    let two = [
        frame(2, "TT2", 0, b"\0Caf\xe9\0"), frame(2, "TP1", 0, &[&[1][..], &wide("Žižek", false)].concat()), frame(2, "TCM", 0, b"\0C"), frame(2, "TCO", 0, b"\0(17)"), frame(2, "TYE", 0, b"\x001999"),
        frame(2, "TDA", 0, b"\x003112"), frame(2, "TRK", 0, b"\x003/12"), frame(2, "COM", 0, b"\0eng\0Hi"), frame(2, "COM", 0, b"\0engiTunNORM\0 0001"),
        frame(2, "PIC", 0, &[&b"\0JPG\x03\0"[..], &JPEG].concat()), frame(2, "XYZ", 0, b"abc"), frame(2, "TXX", 0, b"\0Mood\0blue"), vec![0; 50],
    ].concat();
    let want = [("title", "Café"), ("artist", "Žižek"), ("composer", "C"), ("genre", "Rock"), ("track", "3/12"), ("comment-eng", "Hi"), ("comment-iTunNORM-eng", " 0001"), ("Mood", "blue"), ("date", "1999-12-31")];
    for t in [tag(2, 0, &two), tag(2, 0x80, &pushed(&two))] {
        let t = id3v2_in(&t, Want::Pictures);
        has(&t, &want);
        assert_eq!((&t.pictures[0].mime[..], t.pictures[0].kind, &t.pictures[0].data[..], t.picture_count), ("image/jpeg", 3, &JPEG[..], 1));
    }

    let title = text("Packed");
    let small = packed(&title);
    let three = [
        frame(3, "TPE1", 0, &[&[1][..], &wide("One", false), &wide("Twö", true)].concat()), frame(3, "TIT2", 0x80, &[&(title.len() as u32).to_be_bytes()[..], &small].concat()),
        frame(3, "TALB", 0x20, &[&[7][..], &text("In a group")].concat()), frame(3, "TPE2", 0x40, b"\x01secret"), frame(3, "TCON", 0, b"\0(4)(RX)Eurodisco"), frame(3, "TYER", 0, b"\x002001"),
        frame(3, "TDAT", 0, b"\x000102"), frame(3, "TIME", 0, b"\x001314"), frame(3, "APIC", 0, &picture()), frame(3, "TRK\0", 0, b"\x007"), frame(3, "USLT", 0, b"\0und\0la\nla"), frame(3, "TBPM", 0, b"\0120"),
    ].concat();
    let want = [("artist", "One; Twö"), ("title", "Packed"), ("album", "In a group"), ("genre", "Disco; Remix; Eurodisco"), ("track", "7"), ("lyrics", "la\nla"), ("TBPM", "120"), ("date", "2001-02-01 13:14")];
    let extended = [&[0, 0, 0, 6, 0, 0, 0, 0, 0, 0][..], &three].concat();
    for t in [tag(3, 0, &three), tag(3, 0x40, &extended), tag(3, 0x80, &pushed(&three)), tag(3, 0xc0, &pushed(&extended))] {
        let t = id3v2_in(&t, Want::Pictures);
        has(&t, &want);
        assert_eq!((&t.pictures[0].description[..], &t.pictures[0].data[..]), ("front", &JPEG[..]));
    }

    let long = "x".repeat(300);
    let sized = |d: &[u8], n: usize| [&spread(n)[..], d].concat();
    let four = |tail: &[u8]| [
        frame(4, "TIT2", 0, &text(&long)), frame(4, "TPE1", 0, &text("One\0Two\0")), frame(4, "TCON", 0, &text("17\0CR\0Own")), frame(4, "TDRC", 0, &text("2004-05-06")), frame(4, "TDRL", 0, &text("2010")),
        frame(4, "APIC", 0x3, &sized(&pushed(&picture()), picture().len())), frame(4, "TALB", 0x9, &sized(&small, title.len())), frame(4, "TXXX", 0, &text("REPLAYGAIN_TRACK_GAIN\0-1 dB")),
    ].concat().into_iter().chain(tail.iter().copied()).collect::<Vec<_>>();
    let want = [("title", &long[..]), ("artist", "One; Two"), ("genre", "Rock; Cover; Own"), ("album", "Packed"), ("REPLAYGAIN_TRACK_GAIN", "-1 dB"), ("date", "2004-05-06")];
    // The second has its sizes as in version 3, with nothing or zeros behind the last; the fourth is all in ASCII and marked as if zeros had been put in.
    let mut plain = four(&[0; 30]);
    plain[4..8].copy_from_slice(&301u32.to_be_bytes());
    for t in [tag(4, 0, &four(&[])), tag(4, 0, &plain), tag(4, 0x40, &[&[0, 0, 0, 6, 1, 0][..], &four(&[])].concat()), [tag(4, 0x90, &four(&[])), b"3DI\x04\0\x90".to_vec(), spread(four(&[]).len()).to_vec()].concat()] {
        let mut r = Reader::new(Cursor::new([&t[..], b"behind"].concat())).unwrap();
        let t = id3v2(&mut r, Want::Pictures).unwrap();
        has(&t, &want);
        assert_eq!(&t.pictures[0].data[..], &JPEG[..]);
        assert_eq!(r.peek(6).unwrap(), b"behind");
    }
    let counted = id3v2_in(&tag(4, 0, &four(&[])), Want::Tags);
    assert_eq!((counted.pictures.len(), counted.picture_count), (0, 1));
    // Two behind each other: the second adds what the first lacks.
    let both = id3v2_in(&[tag(4, 0, &frame(4, "TIT2", 0, &text("A"))), tag(3, 0, &[frame(3, "TIT2", 0, b"\0B"), frame(3, "TALB", 0, b"\0C")].concat())].concat(), Want::Tags);
    has(&both, &[("title", "A"), ("album", "C")]);
}

/// Text that isn't what it says it is: Latin-1 for UTF-8, UTF-16 without its mark, UTF-8 in an ID3v1 tag.
#[test]
fn careless_text() {
    assert_eq!(first(3, b"Bj\xf6rk\0x").0, "Bj\u{f6}rk");
    assert_eq!(first(1, b"\0A\0B").0, "AB");
    assert_eq!(first(1, b"A\0B\0").0, "AB");
    let mut t = short();
    t[33..37].copy_from_slice(b"N\xc3\xa4h");
    has(&old(&t).unwrap(), &[("title", "T\u{ef}t"), ("artist", "N\u{e4}h"), ("date", "1987"), ("comment", "note"), ("track", "9"), ("genre", "Rock")]);
}

fn ape(items: &[(&str, u32, &[u8])], header: bool) -> Vec<u8> {
    let body: Vec<u8> = items.iter().flat_map(|(k, f, v)| [&(v.len() as u32).to_le_bytes()[..], &f.to_le_bytes(), k.as_bytes(), &[0], v].concat()).collect();
    let end = |flags: u32| [&b"APETAGEX"[..], &2000u32.to_le_bytes(), &(body.len() as u32 + 32).to_le_bytes(), &(items.len() as u32).to_le_bytes(), &flags.to_le_bytes(), &[0; 8]].concat();
    if header { [end(5 << 29), body.clone(), end(4 << 29)].concat() } else { [body.clone(), end(0)].concat() }
}

fn short() -> Vec<u8> {
    let mut t = vec![0; 128];
    t[..3].copy_from_slice(b"TAG");
    for (at, s) in [(3, &b"T\xeft"[..]), (33, b"A   "), (93, b"1987"), (97, b"note")] {
        t[at..at + s.len()].copy_from_slice(s);
    }
    (t[126], t[127]) = (9, 17);
    t
}

#[test]
fn tags_behind_the_sound() {
    let cover = [&b"cover.jpg\0"[..], &JPEG].concat();
    let items = [("Title", 0, &b"Caf\xc3\xa9"[..]), ("Artist", 0, b"One\0Two"), ("Cover Art (Front)", 2, &cover), ("replaygain_track_gain", 0, b"-2 dB")];
    let old = [("title", "Tït"), ("artist", "A"), ("date", "1987"), ("comment", "note"), ("track", "9"), ("genre", "Rock")];
    let lyrics = [&b"LYRICSBEGININD00002"[..], b"10000021LYRICS200"].concat();
    for tail in [vec![ape(&items, true), short()], vec![ape(&items, false), lyrics.clone(), short()], vec![lyrics, ape(&items, true)], vec![ape(&items, false)], vec![short()]] {
        let mut r = Reader::new(Cursor::new([&[1; 500][..], &tail.concat()].concat())).unwrap();
        let b = behind(&mut r, 0, Want::Pictures).unwrap();
        assert_eq!(b.end, 500);
        assert_eq!(behind(&mut r, 0, Want::Audio).unwrap().end, 500);
        assert_eq!(b.ape.is_some(), tail != [short()]);
        if let Some(t) = b.ape {
            has(&t, &[("Title", "Café"), ("Artist", "One; Two"), ("replaygain_track_gain", "-2 dB")]);
            assert_eq!((t.pictures[0].kind, &t.pictures[0].mime[..], &t.pictures[0].data[..]), (3, "image/jpeg", &JPEG[..]));
        }
        assert_eq!(b.id3v1.is_some(), tail.last() == Some(&short()));
        if let Some(t) = b.id3v1 {
            has(&t, &old);
        }
        // What is said to begin before the sound does isn't taken for a tag.
        assert!(behind(&mut r, 510, Want::Tags).unwrap().end >= 510);
    }
}

/// Some programs put APEv2 before the sound, alone or beside ID3v2.
#[test]
fn ape_before_the_sound() {
    let (ape, id3) = (ape(&[("Title", 0, b"Its"), ("Year", 0, b"1999")], true), tag(3, 0, &frame(3, "TPE1", 0, b"\0Who")));
    let sound = [0xff, 0xfb, 0x90, 0x64].iter().copied().chain([0; 413]).collect::<Vec<u8>>().repeat(6);
    for front in [ape.clone(), [&ape[..], &id3].concat(), [&id3[..], &ape].concat()] {
        let mut r = Reader::new(Cursor::new([&front[..], &sound].concat())).unwrap();
        let t = id3v2(&mut r, Want::Tags).unwrap();
        assert_eq!(r.at(), front.len() as u64);
        let mut want = vec![("Title", "Its"), ("Year", "1999")];
        if front.len() > ape.len() {
            want.insert(if front.starts_with(b"ID3") { 0 } else { 2 }, ("artist", "Who"));
        }
        has(&t, &want);
        assert_eq!(sniff::sniff(&mut r, "").unwrap(), Some(sniff::Kind::Mp3));
    }
    // One that says it is longer than the file isn't one.
    let mut r = Reader::new(Cursor::new([&ape[..40], &sound].concat())).unwrap();
    r.seek(0).unwrap();
    assert!(id3v2(&mut r, Want::Tags).is_ok());
}

/// Hundreds of thousands of fields, or of tags, are damage and take no time.
#[test]
fn a_flood_of_fields() {
    let start = std::time::Instant::now();
    let items: Vec<(String, u32, Vec<u8>)> = (0..200_000).map(|i| (format!("K{i}"), 0, b"v".to_vec())).collect();
    let items: Vec<(&str, u32, &[u8])> = items.iter().map(|(k, f, v)| (&k[..], *f, &v[..])).collect();
    let mut r = Reader::new(Cursor::new(ape(&items, true))).unwrap();
    assert_eq!(behind(&mut r, 0, Want::Tags).unwrap().ape.unwrap().fields.len(), MOST);
    let frames: Vec<u8> = (0..200_000).flat_map(|i| frame(3, "TXXX", 0, format!("\0N{i}\0v").as_bytes())).collect();
    assert!(id3v2_in(&tag(3, 0, &frames), Want::Tags).fields.len() <= MOST);
    let many = tag(3, 0, &frame(3, "TIT2", 0, b"\0T")).repeat(200_000);
    has(&id3v2_in(&many, Want::Tags), &[("title", "T")]);
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
}

#[test]
fn names_are_ffmpegs() {
    assert_eq!((genre(0), genre(126), genre(191), genre(192)), (Some("Blues"), Some("Goa"), Some("Psybient"), None));
    assert_eq!((riff(b"INAM"), riff(b"IPRT"), riff(b"IXYZ")), (Some("title"), Some("track"), None));
}

/// Frames may not unpack to more than there is room for, each and together.
#[test]
fn packed_frames_have_an_end() {
    let frame = [&5000u32.to_be_bytes()[..], &packed(&[7; 5000])].concat();
    assert!(undone(frame.clone(), 3, 0, 0x80, 4999, &mut 8000).is_none());
    let mut room = 8000;
    assert_eq!(undone(frame.clone(), 3, 0, 0x80, usize::MAX, &mut room).unwrap(), [7; 5000]);
    assert_eq!(room, 3000);
    assert!(undone(frame, 3, 0, 0x80, usize::MAX, &mut room).is_none());
}

#[test]
fn damaged_tags() {
    let mut x = 1u32;
    let mut random = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
    let good = [
        tag(4, 0x80, &[frame(4, "TIT2", 0, &text("A")), frame(4, "APIC", 3, &[&spread(picture().len())[..], &pushed(&picture())].concat()), frame(4, "TCON", 9, &[&spread(3)[..], &packed(b"\x0317")].concat())].concat()),
        tag(3, 0xc0, &[&[0, 0, 0, 6, 0, 0, 0, 0, 0, 0][..], &frame(3, "COMM", 0, b"\x01eng\xff\xfea\0\0\0\xff\xfeb\0"), &frame(3, "TXXX", 0, b"\0a\0b")].concat()),
        ape(&[("Title", 0, b"T"), ("Cover Art (Front)", 2, b"a.png\0\x89PNG")], true), short(),
    ].concat();
    let read = |d: Vec<u8>| {
        let mut r = Reader::new(Cursor::new(d)).unwrap();
        let _ = id3v2(&mut r, Want::Pictures);
        let from = r.at();
        let _ = behind(&mut r, from, Want::Pictures);
    };
    for at in 0..good.len() {
        for v in [0, 0xff, good[at] ^ 0x80, good[at] ^ 1, random() as u8] {
            let mut bad = good.clone();
            bad[at] = v;
            read(bad);
        }
        read(good[..at].to_vec());
        read(good[at..].to_vec());
    }
}

#[test]
fn made_up_numbers_of_names_end() {
    let (mut a, mut b) = (Tags::default(), Tags::default());
    for i in 0..1500 {
        a.put(&format!("a{i}"), "x".into());
        b.put(&format!("b{i}"), "x".into());
    }
    assert_eq!(a.fields.len(), MOST);
    a.fields.truncate(600);
    a.add(b);
    assert_eq!(a.fields.len(), MOST);
    let many: Vec<String> = (1000..1500).map(|i| format!("g{i}")).collect();
    assert_eq!(genres(&many).len(), MANY);
    // A compressed frame that can't be unpacked takes from the room, too.
    let mut room = 1000;
    assert!(undone(vec![1; 50], 4, 0, 8, 600, &mut room).is_none());
    assert_eq!(room, 400);
}
