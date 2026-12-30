use super::super::{open, Input};
use super::*;
use crate::avcodec::{Decoder, Got};
use crate::testing::{ffmpeg, floats, path, sum, told, Temp};

/// So many seconds of sound in a file made with `args`.
fn made(name: &str, secs: &str, args: &str) -> Temp {
    let f = Temp(path(name));
    let sound = format!("aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=48000:d={secs}");
    let mut a = vec!["-f", "lavfi", "-i", &sound, "-strict", "-2"];
    a.extend(args.split_whitespace());
    a.push(&f.0);
    ffmpeg(&a);
    f
}

/// FFmpeg's packets: seconds, bytes and their sum.
fn packets(path: &str) -> Vec<(f64, usize, u32)> {
    let text = String::from_utf8(told(path, &["-map", "0:a:0", "-c", "copy", "-f", "framecrc"])).unwrap();
    let base = text.lines().find_map(|l| l.strip_prefix("#tb 0: 1/")).unwrap().parse::<f64>().unwrap();
    text.lines().filter(|l| !l.starts_with('#')).map(|l| {
        let f: Vec<_> = l.split(',').map(str::trim).collect();
        (f[2].parse::<f64>().unwrap() / base, f[4].parse().unwrap(), u32::from_str_radix(&f[5][2..], 16).unwrap())
    }).collect()
}

fn all(input: &mut Input) -> Vec<Packet> {
    let (mut out, mut p) = (Vec::new(), Packet::default());
    while input.read(&mut p).unwrap() {
        out.push(p.clone());
    }
    out
}

fn decoded(input: &mut Input) -> Vec<i32> {
    let mut d = Decoder::new(input.stream()).unwrap();
    let channels = usize::from(input.stream().params.channels);
    let (mut out, mut p) = (Vec::new(), Packet::default());
    loop {
        match d.receive() {
            Got::Frame(a) => a.interleave(&mut out, channels),
            Got::More => if input.read(&mut p).unwrap() { d.send(&p); } else { d.finish() },
            Got::End => return out,
            Got::Failed(e) => panic!("{e}"),
        }
    }
}

/// The first packet that isn't FFmpeg's, or not at the same distance from the first.
fn apart(s: &Stream, got: &[Packet], want: &[(f64, usize, u32)]) -> Option<usize> {
    got.iter().zip(want).enumerate().position(|(n, (a, b))| {
        let off = s.seconds(a.time.unwrap() - got[0].time.unwrap()) - (b.0 - want[0].0);
        // It rounds each packet's length down to 1/90000 s and adds them up.
        (a.data.len(), sum(&a.data)) != (b.1, b.2) || off.abs() > (n + 2) as f64 * 1.2e-5
    })
}

/// Its packets are FFmpeg's, at the same distances.
fn same_packets(name: &str, path: &str, input: &mut Input) -> Vec<Packet> {
    let (got, want) = (all(input), packets(path));
    let s = input.stream();
    let apart = apart(s, &got, &want);
    assert!(got.len() == want.len() && apart.is_none(), "{name}: {} packets for {}, first apart {:?}", got.len(), want.len(), apart.map(|n| (n, got[n].data.len(), got[n].time, want[n])));
    got
}

/// From every place on come the packets that came from the start.
fn seeks(name: &str, input: &mut Input, whole: &[Packet]) {
    let (first, last) = (whole[0].time.unwrap(), whole.last().unwrap().time.unwrap());
    seeks_to(name, input, whole, &[0, 1, last / 3, last / 2 + 1, last - 1, last, last * 2, first, -1_000_000]);
}

fn seeks_to(name: &str, input: &mut Input, whole: &[Packet], places: &[i64]) {
    let codec = input.stream().params.codec.unwrap();
    for &to in places {
        input.demux.seek(to).unwrap();
        let mut p = Packet::default();
        assert!(input.read(&mut p).unwrap(), "{name}: nothing at {to}");
        let n = whole.iter().position(|w| w.time == p.time).unwrap_or_else(|| panic!("{name}: {:?} for {to}", p.time));
        assert!(whole[n].data == p.data && begins(codec, &p.data) && (p.time.unwrap() <= to || n == 0), "{name}: packet {n} for {to}");
        // As late as it can be.
        let lead = preroll(&input.stream().params, p.frames);
        let late = whole.iter().rposition(|w| w.time.unwrap() <= to.saturating_sub(lead) && begins(codec, &w.data)).unwrap_or(0);
        assert_eq!(n, late, "{name}, {to}");
        let rest = all(input);
        assert!(rest.iter().map(|p| (p.time, &p.data)).eq(whole[n + 1..].iter().map(|p| (p.time, &p.data))), "{name}: what follows {to}");
    }
}

/// All that FFmpeg can write as bare frames: its packets, and for lossy codecs all samples.
#[test]
fn as_ffmpeg() {
    use Codec::*;
    for (name, args, codec, rate, channels, exact) in [
        ("a.mp3", "-b:a 192k", Mp3, 48_000, 2, true), ("b.mp3", "-q:a 4 -id3v2_version 3 -write_id3v1 1 -metadata title=x", Mp3, 48_000, 2, true), ("c.mp3", "-b:a 32k -ar 22050 -ac 1", Mp3, 22_050, 1, true),
        ("d.mp3", "-b:a 16k -ar 8000 -ac 1", Mp3, 8_000, 1, true), ("e.mp3", "-b:a 128k -ar 44100 -write_xing 0", Mp3, 44_100, 2, false), ("f.mp3", "-b:a 160k -id3v2_version 0 -ar 32000", Mp3, 32_000, 2, true),
        ("g.mp2", "-b:a 192k", Mp2, 48_000, 2, false), ("h.mp2", "-b:a 64k -ar 24000 -ac 1", Mp2, 24_000, 1, false), ("i.aac", "-b:a 128k", Aac, 48_000, 2, false), ("j.aac", "-ar 22050 -ac 1", Aac, 22_050, 1, false),
        ("k.aac", "-ac 6 -b:a 300k -write_id3v2 1 -metadata title=x", Aac, 48_000, 6, false), ("l.ac3", "-b:a 192k", Ac3, 48_000, 2, false), ("m.ac3", "-ac 6 -b:a 448k -ar 44100", Ac3, 44_100, 6, false),
        ("n.eac3", "-ac 6", Eac3, 48_000, 6, false), ("o.eac3", "-ar 32000", Eac3, 32_000, 2, false), ("p.dts", "-ac 6 -b:a 1400k", Codec::Dts, 48_000, 6, false), ("q.dts", "-b:a 1411200 -ar 44100", Codec::Dts, 44_100, 2, false),
        ("r.mlp", "-c:a mlp -sample_fmt s32p", Mlp, 48_000, 2, false), ("s.thd", "-ac 6 -ar 96000", TrueHd, 96_000, 6, false), ("t.mlp", "-c:a mlp -ar 192000", Mlp, 192_000, 2, false),
    ] {
        let f = made(name, "2.5", args);
        let mut input = open(&f.0, Want::Tags).unwrap();
        let s = input.stream().clone();
        assert_eq!((s.params.codec, s.params.rate, s.params.channels), (Some(codec), rate, channels), "{name}");
        assert_eq!(input.info().tags.iter().any(|t| t.0 == "title" && t.1 == "x"), args.contains("title=x"), "{name}: {:?}", input.info().tags);
        let whole = same_packets(name, &f.0, &mut input);
        let end = whole.last().map(|p| p.time.unwrap() + i64::from(p.frames)).unwrap();
        assert!(matches!(s.length, Length::Exact(l) if exact && l <= end) || !exact && s.length == Length::Given(end) || matches!(s.length, Length::Estimated(l) if name == "t.mlp" && l.abs_diff(end) < 5000), "{name}: {:?} for {end}", s.length);
        // What LAME puts in front of the sound, at high and low rates.
        assert_eq!(whole[0].time, Some(if !exact { 0 } else if rate < 32_000 { -576 } else { -1105 }), "{name}");
        assert!(input.damage().is_empty());
        if !matches!(codec, Mlp | TrueHd) {
            input.seek(-1.0).unwrap();
            let (ours, theirs) = (decoded(&mut input), floats(&f.0, 0));
            // Layer II and DTS have decoders of their own in FFmpeg's program, with other kinds of samples.
            let near = if matches!(codec, Mp2 | Codec::Dts) { 1 << 17 } else { 0 };
            let apart = ours.iter().zip(&theirs).position(|(a, b)| a.abs_diff(*b) > near);
            assert!(ours.len() == theirs.len() && apart.is_none(), "{name}: {} samples for {}, first apart {apart:?}", ours.len(), theirs.len());
        }
        seeks(name, &mut input, &whole);
    }
}

/// A long file's length is told by parts of it, to a few packets where all are alike.
#[test]
fn lengths_are_estimated() {
    for (name, args, off) in [("la.ac3", "-b:a 640k", 0.05), ("lb.mp3", "-b:a 320k -write_xing 0 -id3v2_version 0", 0.1), ("lc.dts", "-b:a 1411200", 0.05), ("ld.thd", "", 1.0)] {
        let f = made(name, "40", args);
        let mut input = open(&f.0, Want::Tags).unwrap();
        let Length::Estimated(l) = input.stream().length else { panic!("{name}: {:?}", input.stream().length) };
        let end = all(&mut input).last().map(|p| p.time.unwrap() + i64::from(p.frames)).unwrap();
        assert!(input.stream().seconds(l - end).abs() < off, "{name}: {l} for {end}");
    }
}

#[test]
fn odd_files() {
    // AC-3 with its bytes in pairs the wrong way round.
    let f = made("oa.ac3", "1", "-b:a 192k");
    let d = std::fs::read(&f.0).unwrap();
    let mut t = d.clone();
    ac3::turn(&mut t);
    let t = Temp::new("ob.ac3", &[&[1, 2, 3][..], &t].concat());
    let (a, mut b) = (all(&mut open(&f.0, Want::Audio).unwrap()), open(&t.0, Want::Audio).unwrap());
    let whole = all(&mut b);
    assert!(a.iter().map(|p| &p.data).eq(whole.iter().map(|p| &p.data)));
    seeks("turned", &mut b, &whole);

    // Two files joined: the first one's count is only its own. The second one's tag is no damage, but other bytes are.
    let f = made("oc.mp3", "1", "-b:a 128k");
    let d = std::fs::read(&f.0).unwrap();
    let one = all(&mut open(&f.0, Want::Audio).unwrap());
    let two = Temp::new("od.mp3", &d.repeat(2));
    let mut input = open(&two.0, Want::Audio).unwrap();
    assert!(!matches!(input.stream().length, Length::Exact(_)), "{:?}", input.stream().length);
    let whole = all(&mut input);
    // The second one's own frame about its length is sound here.
    assert_eq!((whole.len(), whole[0].time), (2 * one.len() + 1, Some(-1105)));
    assert!(input.damage().is_empty());
    seeks("joined", &mut input, &whole);
    let mut bad = d.clone();
    let at = d.len() / 2;
    bad.splice(at..at, (0..5000u32).map(|i| (i * 7 % 251) as u8));
    let bad = Temp::new("oe.mp3", &bad);
    let mut input = open(&bad.0, Want::Audio).unwrap();
    assert!((one.len() - 1..=one.len()).contains(&all(&mut input).len()));
    assert_eq!(input.damage().len(), 1);

    // iTunes' numbers in place of LAME's.
    let f = made("of.mp3", "1", "-b:a 128k -write_xing 0 -id3v2_version 0");
    let d = std::fs::read(&f.0).unwrap();
    let n = all(&mut open(&f.0, Want::Audio).unwrap()).len() as i64 * 1152;
    let text = format!("\0engiTunSMPB\0 00000000 00000451 {:08X} {:016X} 0", n - 1105 - 48_000, 48_000);
    let tag = [&b"ID3\x03\0\0\0\0\0"[..], &[text.len() as u8 + 10], b"COMM", &(text.len() as u32).to_be_bytes(), &[0, 0], text.as_bytes()].concat();
    let with = Temp::new("og.mp3", &[tag, d].concat());
    let mut input = open(&with.0, Want::Audio).unwrap();
    assert_eq!((input.stream().length, all(&mut input)[0].time), (Length::Exact(48_000), Some(-1105)));
    assert!(input.info().tags.is_empty());
    input.seek(0.0).unwrap();
    assert!(decoded(&mut input) == floats(&with.0, 0));
}

#[test]
fn dts_hd_files() {
    let f = made("ha.dts", "1", "-ac 6 -b:a 1400k");
    let d = std::fs::read(&f.0).unwrap();
    let chunk = |name: &[u8; 8], d: &[u8]| [&name[..], &(d.len() as u64).to_be_bytes(), d].concat();
    let about = [&[0, 0, 0][..], &48_000u32.to_be_bytes()[1..], &94u32.to_be_bytes(), &512u16.to_be_bytes(), &[0, 0, 0, 0xb9, 0x80], &[0, 0x0f], &[2, 0], &[0; 6]].concat();
    let f = Temp::new("hb.dtshd", &[chunk(b"DTSHDHDR", &[0; 20]), chunk(b"AUPR-HDR", &about), chunk(b"STRMDATA", &d), chunk(b"BUILDVER", b"1.0.0.0")].concat());
    let mut input = open(&f.0, Want::Tags).unwrap();
    assert_eq!((input.stream().length, input.stream().params.rate, input.stream().params.channels), (Length::Exact(47_488), 48_000, 6));
    let whole = same_packets("dtshd", &f.0, &mut input);
    assert_eq!(whole[0].time, Some(-512));
    seeks("dtshd", &mut input, &whole);
    input.seek(0.0).unwrap();
    assert_eq!(decoded(&mut input).len(), floats(&f.0, 0).len());
}

fn whatever(kind: usize, d: Vec<u8>) {
    use super::super::{dtshd, mp3};
    let r = Reader::new(std::io::Cursor::new(d)).unwrap();
    let input = match kind {
        0 => mp3::open(r, Want::Pictures),
        1 => dtshd::open(r, Want::Pictures),
        _ => super::open(r, [Codec::Aac, Codec::Ac3, Codec::Dts, Codec::Mlp][kind - 2], Want::Pictures),
    };
    let Ok(mut input) = input else { return };
    let mut p = Packet::default();
    for to in [None, Some(5000), Some(i64::MAX), Some(i64::MIN)] {
        if let Some(to) = to {
            input.seek(to).unwrap();
        }
        while input.read(&mut p).unwrap() {}
    }
}

/// No panic and no endless loop, whatever is wrong.
#[test]
fn damage() {
    let mut x = 1u32;
    let mut random = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
    let dts = std::fs::read(&made("da.dts", "0.05", "-ac 6 -b:a 1400k").0).unwrap();
    let hd = [&b"DTSHDHDR\0\0\0\0\0\0\0\x040000AUPR-HDR\0\0\0\0\0\0\0\x15"[..], &[0, 0, 0, 0, 0xbb, 0x80, 0, 0, 0, 4, 2, 0, 0, 0, 0, 8, 0, 0, 0x0f, 0, 9], b"STRMDATA", &(dts.len() as u64).to_be_bytes(), &dts].concat();
    let file = |name, args| std::fs::read(&made(name, "0.1", args).0).unwrap();
    let good = [file("db.mp3", "-b:a 64k -write_id3v1 1 -metadata title=x"), hd, file("dc.aac", "-b:a 64k"), file("dd.eac3", "-b:a 64k"), dts, file("de.thd", "")];
    for (kind, good) in good.iter().enumerate() {
        whatever(kind, good.clone());
        for at in 0..good.len().min(400) {
            let mut bad = good.clone();
            bad[at] = match at % 3 { 0 => 0xff, 1 => bad[at] ^ 0x80, _ => random() as u8 };
            whatever(kind, bad);
        }
        for _ in 0..40 {
            let mut bad = good.clone();
            let at = random() as usize % good.len();
            bad[at] = random() as u8;
            bad.truncate(random() as usize % good.len());
            whatever(kind, bad);
        }
    }
}

/// The files listed in `BARFOO_REAL`, which are only read: packets, lengths and tags against FFmpeg's, and samples of lossy ones.
#[test]
#[ignore]
fn real_files() {
    for path in std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap().lines() {
        let begun = std::time::Instant::now();
        let mut input = match open(path, Want::Tags) {
            Ok(i) => i,
            Err(e) => { println!("{path}: {e:#}"); continue }
        };
        let opening = begun.elapsed();
        let s = input.stream().clone();
        let (got, want) = (all(&mut input), packets(path));
        let apart = apart(&s, &got, &want);
        let end = got.last().map(|p| p.time.unwrap() + i64::from(p.frames)).unwrap();
        println!("{}: {:?}", path.rsplit(['/', '\\']).next().unwrap(), Params { extra: vec![], ..s.params.clone() });
        println!("  opened in {opening:.0?}, {:?}, ends at {end}, begins at {:?}, damage {:?}, {} pictures", s.length, got[0].time, input.damage(), input.info().picture_count);
        println!("  {} packets for {}, first apart {:?}", got.len(), want.len(), apart.map(|n| (n, got[n].data.len(), got[n].time, want[n])));
        if !matches!(s.params.codec, Some(Codec::Mlp | Codec::TrueHd)) && s.params.dts != Dts::Lossless {
            input.seek(0.0).unwrap();
            let (ours, theirs) = (decoded(&mut input), floats(path, 0));
            println!("  {} samples for {}, first apart {:?}", ours.len(), theirs.len(), ours.iter().zip(&theirs).position(|(a, b)| a != b));
        }
        seeks_to(path, &mut input, &got, &[end / 2 + 1, end]);
        let (fields, pictures) = crate::tags::read_with_pictures(path).unwrap_or_default();
        let mut ours = crate::titlefmt::Fields::new();
        for (k, v) in &input.info().tags {
            ours.entry(crate::tags::field_name(k)).or_insert(v.trim().to_string());
        }
        let missing: Vec<_> = fields.iter().filter(|(k, v)| ours.get(*k) != Some(*v)).map(|(k, v)| (k, v, ours.get(k))).collect();
        println!("  tags {:?}\n  not as today's: {missing:?}, {pictures} pictures", ours.keys().collect::<Vec<_>>());
    }
}
