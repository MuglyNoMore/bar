use super::Handle;

/// As little as libbluray needs for a disc with a name: `index.bdmv` and `bdmt_eng.xml`.
fn disc() -> (Vec<u8>, &'static [u8]) {
    let mut index = b"INDX0200".to_vec();
    index.extend(78u32.to_be_bytes());
    index.resize(40, 0);
    index.extend(34u32.to_be_bytes());
    index.resize(78, 0);
    // First play and the top menu, each an HDMV object, and no titles.
    index.extend(26u32.to_be_bytes());
    for _ in 0..2 {
        index.extend(0x4000_0000u32.to_be_bytes());
        index.extend([0; 8]);
    }
    index.extend([0; 2]);
    let names = r#"<?xml version="1.0" encoding="utf-8"?><disclib xmlns="urn:BDA:bdmv;disclib"><di:discinfo xmlns:di="urn:BDA:bdmv;discinfo"><di:title><di:name>A name</di:name></di:title></di:discinfo></disclib>"#;
    (index, names.as_bytes())
}

/// An image with only an ISO 9660 filesystem, whose files are in parts of at most `most` sectors.
fn plain_image(files: &[(&str, &[u8])], most: usize) -> Vec<u8> {
    const SECTOR: usize = 2048;
    let mut folders = vec![String::new()];
    for (path, _) in files {
        for (i, _) in path.match_indices('/') {
            if !folders.iter().any(|f| *f == path[..i]) {
                folders.push(path[..i].to_string());
            }
        }
    }
    let record = |name: &str, first: usize, size: usize, flags: u8| {
        let mut r = vec![0u8; 33 + name.len() + (name.len() + 1) % 2];
        (r[0], r[25], r[32]) = (r.len() as u8, flags, name.len() as u8);
        r[2..6].copy_from_slice(&(first as u32).to_le_bytes());
        r[10..14].copy_from_slice(&(size as u32).to_le_bytes());
        r[33..33 + name.len()].copy_from_slice(name.to_uppercase().as_bytes());
        r
    };
    const FIRST: usize = 20;
    let mut out = vec![0u8; (FIRST + folders.len()) * SECTOR];
    out[16 * SECTOR + 1..][..5].copy_from_slice(b"CD001");
    out[16 * SECTOR + 156..][..34].copy_from_slice(&record("\0", FIRST, SECTOR, 2));
    let mut held = vec![Vec::new(); folders.len()];
    let split = |path: &str| path.rsplit_once('/').map_or((String::new(), path.to_string()), |(a, b)| (a.to_string(), b.to_string()));
    for (i, f) in folders.iter().enumerate().skip(1) {
        let (within, name) = split(f);
        held[folders.iter().position(|f| *f == within).unwrap()].extend(record(&name, FIRST + i, SECTOR, 2));
    }
    for (path, data) in files {
        let (within, name) = split(path);
        let to = folders.iter().position(|f| *f == within).unwrap();
        let mut parts = data.chunks(most * SECTOR).peekable();
        while let Some(part) = parts.next() {
            // A sector of something else between the parts.
            out.resize(out.len() + SECTOR, 0xee);
            held[to].extend(record(&format!("{name};1"), out.len() / SECTOR, part.len(), if parts.peek().is_some() { 0x80 } else { 0 }));
            out.extend(part);
            out.resize(out.len().next_multiple_of(SECTOR), 0);
        }
    }
    for (i, h) in held.iter().enumerate() {
        out[(FIRST + i) * SECTOR..][..h.len()].copy_from_slice(h);
    }
    out
}

/// An image without UDF, its files in one part and in several, and one that isn't a Blu-ray's.
#[test]
fn images_without_udf() {
    let (index, names) = disc();
    let clip: Vec<u8> = (0..700_001u32).map(|i| (i * 7919 >> 8) as u8).collect();
    for most in [100_000, 90] {
        let files = [("BDMV/index.bdmv", &index[..]), ("BDMV/META/DL/bdmt_eng.xml", names), ("BDMV/STREAM/00001.m2ts", &clip), ("BDMV/STREAM/00002.m2ts", b"")];
        let image = plain_image(&files, most);
        let held = crate::testing::Folder::new("plain");
        let path = held.join("plain.iso").to_string_lossy().into_owned();
        std::fs::write(&path, &image).unwrap();
        let disc = Handle::open(&path).unwrap();
        assert_eq!(disc.name(), "A name");
        assert!(disc.read_file("BDMV/STREAM/00001.m2ts").unwrap() == clip, "{most}");
        assert!(disc.read_file("BDMV/STREAM/00002.m2ts").is_none() && disc.read_file("BDMV/STREAM").is_none() && disc.read_file("BDMV/index.bdmv/x").is_none());
        assert!(crate::bluray::is_bluray(&path) && crate::dvd::kind(&path).unwrap() == crate::dvd::Kind::Bluray);
        // Cut short within the clip: what there is of the others can still be read.
        std::fs::write(&path, &image[..image.len() - 300_000]).unwrap();
        let disc = Handle::open(&path).unwrap();
        assert!(disc.name() == "A name" && disc.read_file("BDMV/STREAM/00001.m2ts").is_none());
    }
    let held = crate::testing::Folder::new("not one");
    let path = held.join("other.iso").to_string_lossy().into_owned();
    std::fs::write(&path, plain_image(&[("VIDEO_TS/VIDEO_TS.IFO", b"nothing")], 100)).unwrap();
    assert!(Handle::open(&path).is_err());
}

/// Threads that read discs at the same time, as a scan of the library does, don't end the program.
#[test]
fn discs_are_opened_by_several_threads() {
    let dir = crate::testing::Folder::new("opening");
    let (index, names) = disc();
    std::fs::create_dir_all(dir.join("BDMV/META/DL")).unwrap();
    std::fs::write(dir.join("BDMV/index.bdmv"), index).unwrap();
    std::fs::write(dir.join("BDMV/META/DL/bdmt_eng.xml"), names).unwrap();
    let index = dir.join("BDMV").join("index.bdmv").to_string_lossy().into_owned();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| (0..200).for_each(|_| assert_eq!(Handle::open(&index).unwrap().name(), "A name")));
        }
    });
}
