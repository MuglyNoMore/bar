use super::super::{preroll, Input, Params};
use super::*;
use crate::avcodec::{Decoder, Got};
use std::io::Cursor;
use crate::testing::{self, ffmpeg, floats, sum, told, Temp};

/// `secs` of sound in a file made with `args`, from the generator `sound` where that isn't the usual one.
fn made(name: &str, args: &[&str]) -> Temp {
    let path = testing::path(name);
    let mut a = vec!["-f", "lavfi", "-i", "aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=48000:d=2.5"];
    a.extend(args);
    a.push(&path);
    ffmpeg(&a);
    Temp(path)
}

/// FFmpeg's packets of a stream: time, bytes and their sum. And what it says of the stream.
fn packets(path: &str, stream: usize) -> (Vec<(i64, usize, u32)>, String) {
    let text = String::from_utf8(told(path, &["-map", &format!("0:a:{stream}"), "-c", "copy", "-f", "framecrc"])).unwrap();
    let all = text.lines().filter(|l| !l.starts_with('#')).map(|l| {
        let f: Vec<_> = l.split(',').map(str::trim).collect();
        (f[2].parse().unwrap(), f[4].parse().unwrap(), u32::from_str_radix(f[5].trim_start_matches("0x"), 16).unwrap())
    });
    (all.collect(), text)
}

fn all(d: &mut dyn Demux) -> Vec<Packet> {
    let mut out = Vec::new();
    let mut p = Packet::default();
    loop {
        p.data.clear();
        (p.time, p.frames, p.end) = (None, 0, None);
        if !d.read(&mut p).unwrap() {
            return out;
        }
        out.push(p.clone());
    }
}

/// Whole, or from a place on: everything that is heard.
fn decoded(input: &mut Input) -> Vec<i32> {
    let mut d = Decoder::new(input.stream()).unwrap();
    let channels = usize::from(input.stream().params.channels);
    let (mut out, mut p) = (Vec::new(), Packet::default());
    loop {
        match d.receive() {
            Got::Frame(a) => {
                assert_eq!((a.channels, a.rate), (channels, input.stream().params.rate));
                a.interleave(&mut out, channels);
            }
            Got::More => if input.read(&mut p).unwrap() { assert!(d.send(&p)) } else { d.finish() },
            Got::End => return out,
            Got::Failed(e) => panic!("{e}"),
        }
    }
}

fn opened(path: &str) -> Input {
    let d = open(Reader::open(path).unwrap(), Want::Pictures).unwrap();
    Input::new(d, 0)
}

/// All that FFmpeg can put into MP4 and QuickTime: the packets, what is said of the stream, and for lossy codecs all samples.
#[test]
fn as_ffmpeg() {
    let lossless = ["-strict", "-2"];
    for (name, args) in [
        ("a.m4a", "-c:a aac"), ("b.mp4", "-c:a aac -ar 22050 -ac 1"), ("c.mov", "-c:a aac -ac 6"), ("d.m4a", "-c:a aac -movflags faststart -ac 8"),
        ("e.mp4", "-c:a ac3"), ("f.mp4", "-c:a eac3 -ac 6"), ("g.mov", "-c:a eac3 -ar 44100"), ("h.mp4", "-c:a mp3"), ("i.mov", "-c:a mp3 -ar 22050"), ("j.mp4", "-c:a mp2"),
        ("k.mp4", "-c:a libopus"), ("l.mp4", "-c:a vorbis"), ("m.mp4", "-c:a dca -ac 6 -b:a 1400k"),
        ("n.mov", "-c:a pcm_mulaw"), ("o.mov", "-c:a pcm_alaw -ar 8000 -ac 1"), ("p.mov", "-c:a adpcm_ima_qt"), ("q.mov", "-c:a adpcm_ms"), ("r.mov", "-c:a adpcm_ima_wav"),
        ("s.mp4", "-c:a aac -movflags frag_keyframe+empty_moov"), ("t.mp4", "-c:a aac -frag_duration 300000 -movflags default_base_moof"), ("u.mp4", "-c:a aac -movflags dash -frag_duration 700000"),
        ("v.mp4", "-c:a eac3 -frag_duration 500000 -movflags delay_moov+omit_tfhd_offset"), ("w.mp4", "-c:a aac -movie_timescale 44100"),
        ("A.m4a", "-c:a alac"), ("B.mov", "-c:a alac -sample_fmt s32p -ac 6"), ("C.mp4", "-c:a flac"), ("D.mp4", "-c:a flac -sample_fmt s32 -ac 6"), ("E.mp4", "-c:a truehd -ac 6"),
        ("F.mov", "-c:a pcm_s16le"), ("G.mov", "-c:a pcm_s16be"), ("H.mov", "-c:a pcm_s24le -ac 6"), ("I.mov", "-c:a pcm_s24be"), ("J.mov", "-c:a pcm_s32le"), ("K.mov", "-c:a pcm_s32be -ar 96000"),
        ("L.mov", "-c:a pcm_f32le"), ("M.mov", "-c:a pcm_f64be"), ("N.mov", "-c:a pcm_u8"), ("O.mov", "-c:a pcm_s8"), ("P.mp4", "-c:a pcm_s16le"), ("Q.mp4", "-c:a pcm_s24be -ac 6"), ("R.mp4", "-c:a pcm_f32le"),
        ("S.mp4", "-c:a alac -frag_duration 400000"), ("T.mp4", "-c:a pcm_s16le -frag_duration 400000"),
    ] {
        let f = made(name, &[&args.split(' ').collect::<Vec<_>>()[..], &lossless].concat());
        let (mut want, said) = packets(&f.0, 0);
        // Its edit list says that the sound begins 256 samples into the first packet. With fragments FFmpeg plays those, too.
        let early = if name == "v.mp4" { 256 } else { 0 };
        want.iter_mut().for_each(|p| p.0 -= early);
        let mut input = opened(&f.0);
        let Params { codec, rate, channels, mask, .. } = input.stream().params.clone();
        let codec = codec.unwrap();
        // FFmpeg takes all MPEG audio for layer III, and its decoder then finds the right one.
        let called = if codec == Codec::Mp2 { "mp3" } else { codec.name() };
        for line in [format!("#codec_id 0: {called}"), format!("#sample_rate 0: {rate}"), format!("#tb 0: 1/{}", input.stream().clock)] {
            assert!(said.lines().any(|l| l == line), "{name}: {line} isn't in\n{}", &said[..said.len().min(400)]);
        }
        let layout = match mask { 0x4 => "mono", 0x3 => "stereo", 0x3f => "5.1", 0x60f => "5.1(side)", 0x63f => "7.1", 0xff => "7.1(wide)", 0 => &format!("{channels} channels"), m => &format!("{m:#x}") };
        assert!(said.contains(&format!("#channel_layout_name 0: {layout}\n")), "{name}: {layout} isn't in\n{}", &said[..said.len().min(400)]);
        let got = all(&mut *input.demux);
        if matches!(codec, Codec::Pcm(_) | Codec::Other(_)) {
            // How much is in a packet is up to the reader: only the bytes and the first time have to be the same.
            let whole = told(&f.0, &["-map", "0:a", "-c", "copy", "-f", "data"]);
            assert!(got.iter().flat_map(|p| &p.data).copied().eq(whole), "{name}");
            let mut at = Some(0);
            for p in &got {
                assert_eq!(p.time, at, "{name}");
                at = Some(at.unwrap() + i64::from(p.frames));
            }
            // The last block of ADPCM can hold more than there is.
            let over = at.unwrap() - input.stream().length.ticks().unwrap();
            assert!(if matches!(codec, Codec::Pcm(_)) { over == 0 } else { (0..2048).contains(&over) }, "{name}: {over} too many");
        } else {
            let got: Vec<_> = got.iter().map(|p| (p.time.unwrap(), p.data.len(), sum(&p.data))).collect();
            let apart = got.iter().zip(&want).position(|(a, b)| a != b);
            assert!(got == want, "{name}: {} packets for {}, first apart {:?}", got.len(), want.len(), apart.map(|n| (n, got[n], want[n])));
        }
        let decodes = matches!(codec, Codec::Aac | Codec::Ac3 | Codec::Eac3 | Codec::Mp2 | Codec::Mp3 | Codec::Opus | Codec::Vorbis | Codec::Dts | Codec::Other(_));
        if decodes {
            input.seek(0.0).unwrap();
            let (ours, theirs) = (decoded(&mut input), floats(&f.0, 0).split_off(early as usize * usize::from(channels)));
            // Layer II has a decoder of its own, with sixteen bits.
            let near = if codec == Codec::Mp2 { 1 << 17 } else { 0 };
            let apart = ours.iter().zip(&theirs).position(|(a, b)| a.abs_diff(*b) > near);
            // FFmpeg plays the last block of ADPCM to its end, whatever the edit list says.
            let over = theirs.len() as i64 - ours.len() as i64;
            assert!(apart.is_none() && (over == 0 || matches!(codec, Codec::Other(_)) && (0..4096).contains(&over)), "{name}: {} samples for {}, first apart {apart:?}", ours.len(), theirs.len());
        }
    }
}

/// From every place on the sound is the same as when played through.
#[test]
fn seeks_come_to_the_sample() {
    for (name, args) in [("a.m4a", "-c:a aac"), ("b.mp4", "-c:a mp3"), ("c.mp4", "-c:a aac -frag_duration 300000"), ("d.mov", "-c:a pcm_mulaw"), ("e.mp4", "-c:a eac3 -ac 6")] {
        let f = made(&format!("seek-{name}"), &args.split(' ').collect::<Vec<_>>());
        let mut input = opened(&f.0);
        let whole = decoded(&mut input);
        for to in [0, 1, 1023, 1024, 1025, 40_000, 77_777, 119_000, 119_999, 300_000] {
            input.demux.seek(to).unwrap();
            let mut p = Packet::default();
            assert!(input.read(&mut p).unwrap());
            let first = p.time.unwrap();
            let last = whole.len() as i64 / i64::from(input.stream().params.channels) - i64::from(p.frames);
            let lead = preroll(&input.stream().params, p.frames) + 2 * i64::from(p.frames).max(1024);
            assert!(first <= to && first >= to.min(last) - lead, "{name}: {first} for {to}");
            input.demux.seek(to).unwrap();
            let part = decoded(&mut input);
            let from = (to as usize * usize::from(input.stream().params.channels)).min(whole.len());
            // E-AC-3's dither is random: as long as it should be has to do.
            assert!(part.len() >= whole.len() - from && (name == "e.mp4" || whole.ends_with(&part[part.len() - (whole.len() - from)..])), "{name}, from {to}");
        }
    }
}

/// Cut out of a file without coding it anew: the edit list says where in a packet the sound begins.
#[test]
fn edits() {
    let from = made("whole.m4a", &["-c:a", "aac"]);
    let cut = Temp(format!("{}.cut.m4a", from.0));
    ffmpeg(&["-ss", "0.7345", "-i", &from.0, "-t", "1", "-c", "copy", &cut.0]);
    let mut input = opened(&cut.0);
    let got: Vec<_> = all(&mut *input.demux).iter().map(|p| (p.time.unwrap(), p.data.len(), sum(&p.data))).collect();
    assert_eq!(got, packets(&cut.0, 0).0);
    input.seek(0.0).unwrap();
    assert!(decoded(&mut input) == floats(&cut.0, 0));

    // Two tracks, the second marked as the one to play.
    let two = Temp(format!("{}.two.mp4", from.0));
    ffmpeg(&["-i", &from.0, "-i", &cut.0, "-map", "0", "-map", "1", "-c", "copy", "-disposition:a:0", "0", "-disposition:a:1", "default", &two.0]);
    let mut input = opened(&two.0);
    assert_eq!(input.info().streams.iter().map(|s| s.default).collect::<Vec<_>>(), [false, true]);
    for n in [1, 0] {
        input.demux.select(n);
        let got: Vec<_> = all(&mut *input.demux).iter().map(|p| (p.time.unwrap(), p.data.len(), sum(&p.data))).collect();
        assert_eq!(got, packets(&two.0, n).0, "track {n}");
    }
}

#[test]
fn tags_and_pictures() {
    let dot = testing::DOT;
    let given = [
        ("title", "Näste; één"), ("artist", "A"), ("album_artist", "B"), ("album", "C"), ("track", "3/12"), ("disc", "1/2"), ("date", "1999-01-02"), ("genre", "Jazz"), ("composer", "D"), ("comment", "E"),
        ("lyrics", "la\nla"), ("compilation", "1"), ("copyright", "F"), ("grouping", "G"), ("description", "H"), ("synopsis", "I"), ("show", "J"), ("sort_name", "K"), ("episode_sort", "7"), ("season_number", "2"),
    ];
    for (name, more) in [("a.m4a", &[][..]), ("b.mp4", &["-movflags", "use_metadata_tags", "-metadata", "mood=blue"]), ("c.mov", &[])] {
        let pairs: Vec<_> = given.iter().map(|(k, v)| format!("{k}={v}")).collect();
        let mut args = vec!["-c:a", "aac", "-t", "0.2"];
        args.extend(pairs.iter().flat_map(|p| ["-metadata", &p[..]]));
        args.extend(more);
        let f = made(&format!("tags-{name}"), &args);
        if name == "a.m4a" {
            use lofty::{config::*, file::AudioFile, mp4::Mp4File, picture::Picture, tag::TagExt};
            let mut tag = Mp4File::read_from(&mut std::fs::File::open(&f.0).unwrap(), ParseOptions::new()).unwrap().ilst().unwrap().clone();
            tag.insert_picture(Picture::unchecked(dot.to_vec()).mime_type(lofty::picture::MimeType::Png).build());
            tag.save_to_path(&f.0, WriteOptions::default()).unwrap();
        }
        // Its text file escapes some characters, and leaves out what it says of the file.
        let text = String::from_utf8(told(&f.0, &["-map_metadata", "0", "-f", "ffmetadata"])).unwrap();
        let input = opened(&f.0);
        let mut seen = 0;
        for (k, v) in &input.info().tags {
            let v = v.replace('\\', "\\\\").replace('=', "\\=").replace(';', "\\;").replace('#', "\\#").replace('\n', "\\\n");
            // The program puts its own name there.
            if k != "encoder" {
                assert!(text.contains(&format!("\n{k}={v}\n")), "{name}: {k}={v} isn't in\n{text}");
                seen += 1;
            }
        }
        let has = |k: &str| input.info().tags.iter().any(|t| t.0 == k);
        assert!(["title", "artist", "album", "date", "comment"].iter().all(|k| has(k)), "{name}: {:?}", input.info().tags);
        assert!(seen >= if name == "c.mov" { 6 } else { given.len() - 2 }, "{name}: {:?}\n{text}", input.info().tags);
        assert_eq!(has("mood"), name == "b.mp4");
        let pictures = &input.info().pictures;
        assert_eq!((pictures.len(), input.info().picture_count), if name == "a.m4a" { (1, 1) } else { (0, 0) });
        if name == "a.m4a" {
            assert_eq!((pictures[0].kind, &pictures[0].mime[..], &pictures[0].data[..]), (3, "image/png", &dot[..]));
            assert!(open(Reader::open(&f.0).unwrap(), Want::Audio).unwrap().info().tags.is_empty());
            let tags = open(Reader::open(&f.0).unwrap(), Want::Tags).unwrap();
            assert_eq!((tags.info().pictures.len(), tags.info().picture_count), (0, 1));
        }
    }
}

/// iTunes' count of samples in a lossless file came with the tags of another one: nothing of the sound is left out.
#[test]
fn lossless_files_are_heard_whole() {
    use lofty::{config::*, file::AudioFile, mp4::*, tag::TagExt};
    for (codec, exact) in [("alac", 120_000), ("aac", 120_000 + 1024 - 2112 - 0x12c)] {
        // FFmpeg's edit list for AAC would count more: it goes.
        let f = made(&format!("smpb-{codec}.m4a"), &["-c:a", codec, "-use_editlist", if codec == "aac" { "0" } else { "1" }]);
        let mut tag = Mp4File::read_from(&mut std::fs::File::open(&f.0).unwrap(), ParseOptions::new()).unwrap().ilst().unwrap().clone();
        let ident = AtomIdent::Freeform { mean: "com.apple.iTunes".into(), name: "iTunSMPB".into() };
        tag.insert(Atom::new(ident, AtomData::UTF8(" 00000000 00000840 0000012C 000000000001CCD4 00000000".into())));
        tag.save_to_path(&f.0, WriteOptions::default()).unwrap();
        let mut input = opened(&f.0);
        let first = all(&mut *input.demux)[0].time;
        assert_eq!((input.stream().length, first), (Length::Exact(exact), Some(if codec == "aac" { -2112 } else { 0 })), "{codec}");
    }
}

/// An index compressed as a whole.
#[test]
fn packed_index() {
    use std::io::Write;
    let f = made("packed.mov", &["-c:a", "aac", "-t", "0.5", "-metadata", "title=x"]);
    let want = all(&mut *opened(&f.0).demux);
    let good = std::fs::read(&f.0).unwrap();
    let mut r = Reader::new(Cursor::new(good.clone())).unwrap();
    let mut at = 0;
    let moov = loop {
        let a = atoms(&mut r, &mut at, u64::MAX).unwrap().unwrap();
        if &a.kind == b"moov" { break a }
    };
    assert_eq!(moov.end, good.len() as u64);
    let atom = |kind: &[u8; 4], d: &[u8]| [&(d.len() as u32 + 8).to_be_bytes()[..], kind, d].concat();
    // Twice: the inner one isn't looked at.
    let mut index = good[moov.start as usize..].to_vec();
    for deep in 0..2 {
        let mut e = flate2::write::ZlibEncoder::new((index.len() as u32).to_be_bytes().to_vec(), flate2::Compression::default());
        e.write_all(&index).unwrap();
        index = atom(b"moov", &atom(b"cmov", &[atom(b"dcom", b"zlib"), atom(b"cmvd", &e.finish().unwrap())].concat()));
        let d = [&good[..moov.start as usize], &index].concat();
        let d = open(Reader::new(Cursor::new(d)).unwrap(), Want::Tags);
        if deep == 1 {
            assert!(d.is_err());
            continue;
        }
        let mut d = d.unwrap();
        assert!(d.info().tags.contains(&("title".into(), "x".into())));
        let got = all(&mut *d);
        assert!(got.iter().map(|p| (p.time, &p.data)).eq(want.iter().map(|p| (p.time, &p.data))));
    }
}

/// `d` with the contents of the atom at `path` as `edit` makes them.
fn changed(d: &[u8], path: &[&[u8; 4]], edit: &dyn Fn(&[u8]) -> Vec<u8>) -> Vec<u8> {
    let (mut out, mut left) = (Vec::new(), d);
    while let Some(len) = left.first_chunk().map(|b| u32::from_be_bytes(*b) as usize) {
        let (one, rest) = left.split_at(len);
        if one[4..8] == *path[0] {
            let new = if path.len() > 1 { changed(&one[8..], &path[1..], edit) } else { edit(&one[8..]) };
            out.extend((new.len() as u32 + 8).to_be_bytes());
            out.extend(&one[4..8]);
            out.extend(new);
        } else {
            out.extend(one);
        }
        left = rest;
    }
    out
}

/// Several edits: their parts are heard one after the other, whatever their order in the file.
#[test]
fn several_edits() {
    let from = made("parts.m4a", &["-c:a", "alac"]);
    let whole = all(&mut *opened(&from.0).demux);
    // Both clocks count samples here. The parts begin where packets do: one that begins before its part isn't heard, as in FFmpeg.
    let parts: [(u32, i32); 3] = [(24_000, 0), (33_600, 73_728), (14_400, 24_576)];
    let list = |_: &[u8]| {
        let mut b = vec![0, 0, 0, 0, 0, 0, 0, 3];
        for (length, media) in parts {
            b.extend(length.to_be_bytes());
            b.extend(media.to_be_bytes());
            b.extend(0x1_0000u32.to_be_bytes());
        }
        b
    };
    let d = std::fs::read(&from.0).unwrap();
    let cut = Temp(format!("{}.edits.m4a", from.0));
    std::fs::write(&cut.0, changed(&d, &[b"moov", b"trak", b"edts", b"elst"], &list)).unwrap();
    let (mut want, mut before) = (Vec::new(), 0);
    for (n, &(length, media)) in parts.iter().enumerate() {
        let (from, to) = (i64::from(media), i64::from(media) + i64::from(length));
        for p in whole.iter().filter(|p| (from..to).contains(&p.time.unwrap())) {
            let time = p.time.unwrap();
            let end = (n < 2 && time + 4096 > to).then_some(before + i64::from(length));
            want.push((time - from + before, end, p.data.clone()));
        }
        before += i64::from(length);
    }
    let mut input = opened(&cut.0);
    assert!(matches!(input.stream().length, Length::Exact(72_000)), "{:?}", input.stream().length);
    let got = all(&mut *input.demux).into_iter().map(|p| (p.time.unwrap(), p.end, p.data)).collect::<Vec<_>>();
    assert!(got == want);
    for secs in [0.0, 0.3, 0.49, 0.5, 0.8, 1.199, 1.2, 1.4] {
        input.seek(secs).unwrap();
        let got = all(&mut *input.demux).into_iter().map(|p| (p.time.unwrap(), p.end, p.data)).collect::<Vec<_>>();
        // From the packet that has it on.
        assert!(want.ends_with(&got) && (0..4096).contains(&((secs * 48_000.0) as i64 - got[0].0)), "{secs}: from {}", got[0].0);
    }
}

/// Files that were joined describe the sound twice. What is said differently is left out, and that is told.
#[test]
fn several_descriptions() {
    // Barfoo's writer makes chunks of half a second, the last one shorter.
    let f = Temp(testing::path("joined.m4a"));
    let mut e = crate::lossy::Encoder::to_file(crate::lossy::Spec::Aac(128), 2, 3, 48_000, &[], &[], f.0.as_ref()).unwrap();
    e.write(&(0..240_000).map(|n| (n % 200 - 100) << 22).collect::<Vec<i32>>()).unwrap();
    e.finish().unwrap();
    let good = std::fs::read(&f.0).unwrap();
    let want = all(&mut *opened(&f.0).demux);
    let table = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];
    let path = |last: &'static [u8; 4]| [&table[..], &[last]].concat();
    for same in [true, false] {
        let d = changed(&good, &path(b"stsd"), &|d| {
            let mut other = d[8..].to_vec();
            // Another rate in AudioSpecificConfig, which begins with 0x11 0x90 for 48 kHz.
            let at = other.windows(2).position(|w| w == [0x11, 0x90]).unwrap();
            if !same { other[at + 1] = 0x10 }
            [&[0, 0, 0, 0, 0, 0, 0, 2], &d[8..], &other].concat()
        });
        let d = changed(&d, &path(b"stsc"), &|d| {
            // The second one holds from the second group of chunks on.
            let groups = d[8..].as_chunks::<12>().0;
            assert!(groups.len() > 1);
            let new = groups.iter().enumerate().flat_map(|(n, g)| [&g[..8], &[0, 0, 0, if n > 0 { 2 } else { 1 }]].concat());
            [&d[..8], &new.collect::<Vec<_>>()].concat()
        });
        let mut d = open(Reader::new(Cursor::new(d)).unwrap(), Want::Audio).unwrap();
        let got = all(&mut *d);
        assert!(got.iter().zip(&want).all(|(a, b)| (a.time, &a.data) == (b.time, &b.data)));
        assert_eq!((got.len() == want.len(), d.damage().len()), if same { (true, 0) } else { (false, 1) });
    }
}

fn whatever(d: Vec<u8>) {
    let Ok(mut d) = Reader::new(Cursor::new(d)).and_then(|r| open(r, Want::Pictures)) else { return };
    let mut p = Packet::default();
    for n in 0..d.info().streams.len().min(2) {
        d.select(n);
        for to in [None, Some(5000), Some(i64::MAX), Some(-1)] {
            if let Some(to) = to {
                d.seek(to).unwrap();
            }
            for _ in 0..200 {
                p.data.clear();
                if !d.read(&mut p).unwrap() {
                    break;
                }
            }
        }
    }
    d.damage();
}

/// No panic, no endless loop and no huge allocation, whatever is wrong.
#[test]
fn damage() {
    for (name, args) in [("a.m4a", "-c:a aac -movflags faststart -metadata title=x"), ("b.mp4", "-c:a eac3 -frag_duration 50000"), ("c.mov", "-c:a pcm_s16be -movflags faststart"), ("d.mov", "-c:a adpcm_ima_qt -movflags faststart")] {
        let f = made(&format!("damage-{name}"), &[&["-t", "0.2"][..], &args.split(' ').collect::<Vec<_>>()].concat());
        let good = std::fs::read(&f.0).unwrap();
        whatever(good.clone());
        let mut x = 1u32;
        let mut random = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
        for at in 0..good.len().min(2500) {
            let mut bad = good.clone();
            bad[at] = match at % 4 { 0 => 0xff, 1 => bad[at] ^ 0x80, 2 => 0, _ => bad[at] ^ random() as u8 };
            whatever(bad);
        }
        for n in 0..60 {
            let mut bad = good.clone();
            bad.truncate(random() as usize % good.len());
            if n % 2 == 1 {
                // A number somewhere is another one, too.
                let at = random() as usize % good.len().min(2500);
                if let Some(to) = bad.get_mut(at..at + 4) { to.copy_from_slice(&random().to_be_bytes()) }
            }
            whatever(bad);
        }
    }
}

/// The files listed in `BARFOO_REAL`, which are only read: packets, times and tags against FFmpeg's.
#[test]
#[ignore]
fn real_files() {
    for path in std::fs::read_to_string(std::env::var("BARFOO_REAL").unwrap()).unwrap().lines() {
        let out = Temp(testing::path("real.out"));
        ffmpeg(&["-i", path, "-map", "0:a:0", "-c", "copy", "-f", "framecrc", &out.0]);
        let text = std::fs::read_to_string(&out.0).unwrap();
        let begun = std::time::Instant::now();
        let mut input = opened(path);
        let opening = begun.elapsed();
        let s = input.stream().clone();
        let mut lines = text.lines().filter(|l| !l.starts_with('#'));
        let (mut n, mut p, mut apart) = (0, Packet::default(), None);
        while input.read(&mut p).unwrap() {
            let f: Vec<_> = lines.next().unwrap_or("0,0,0,0,0,0x0").split(',').map(str::trim).collect();
            if (p.time.unwrap(), p.data.len(), sum(&p.data)) != (f[2].parse().unwrap(), f[4].parse().unwrap(), u32::from_str_radix(&f[5][2..], 16).unwrap()) {
                apart = apart.or(Some((n, p.time, p.data.len(), f.join(","))));
            }
            n += 1;
        }
        if s.params.codec == Some(Codec::Aac) && std::fs::metadata(path).unwrap().len() < 5 << 20 {
            let theirs = floats(path, 0);
            input.seek(0.0).unwrap();
            let ours = decoded(&mut input);
            println!("{} samples decoded, {} by FFmpeg, first apart {:?}", ours.len(), theirs.len(), ours.iter().zip(&theirs).position(|(a, b)| a != b));
        }
        let (fields, pictures) = crate::tags::read_with_pictures(path).unwrap();
        let mut ours = crate::titlefmt::Fields::new();
        for (k, v) in input.info().tags.iter().chain(&s.tags) {
            ours.entry(crate::tags::field_name(k)).or_insert(v.trim().to_string());
        }
        // Totals are fields of their own there.
        let missing: Vec<_> = fields.iter().filter(|(k, v)| !k.starts_with("total") && ours.get(*k).map(|o| o.split('/').next().unwrap().trim()) != Some(v.split('/').next().unwrap().trim())).collect();
        println!("{} | {} {} {:#x} {} bits | {:?} | {n} packets, {} left, apart {apart:?} | tags apart {missing:?}, {} pictures for {pictures} | opened in {opening:.0?}",
            path.rsplit(['/', '\\']).next().unwrap(), s.params.codec.unwrap().name(), s.params.rate, s.params.mask, s.params.bits, s.length, lines.count(), input.info().picture_count);
    }
}
