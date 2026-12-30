//! WAV, W64, AIFF, ASF, TTA, Monkey's Audio, TAK and Musepack against ffmpeg.exe, and damaged.

use crate::avcodec::{Decoder, Got};
use crate::demux::*;
use crate::testing::{self, ffmpeg, path, Temp};

/// Four seconds of sound.
fn made(name: &str, args: &str) -> Temp {
    let f = Temp(path(name));
    let mut a = vec!["-f", "lavfi", "-i", "aevalsrc=0.4*sin(440*2*PI*t*(1+t))|0.3*sin(777*2*PI*t)+0.05*random(0):s=44100:d=4", "-strict", "-2"];
    a.extend(args.split_whitespace());
    a.push(&f.0);
    ffmpeg(&a);
    f
}

/// What FFmpeg's program writes of a file's first stream.
fn told(path: &str, after: &[&str]) -> Vec<u8> {
    testing::told(path, &[&["-map", "0:a:0"], after].concat())
}

/// The sizes of FFmpeg's packets.
fn sizes(path: &str) -> Vec<usize> {
    let t = String::from_utf8(told(path, &["-c", "copy", "-f", "framecrc"])).unwrap();
    t.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(',').nth(4).unwrap().trim().parse().unwrap()).collect()
}

fn all(d: &mut Input) -> Vec<Packet> {
    let (mut out, mut p) = (Vec::new(), Packet::default());
    while d.read(&mut p).unwrap() {
        out.push(p.clone());
    }
    out
}

/// What is heard from here on, and when it begins. Holes in it are filled with silence.
fn heard(d: &mut Input, most: usize) -> (i64, Vec<i32>) {
    let channels = usize::from(d.stream().params.channels);
    // What barfoo decodes by itself: libavcodec may have no decoder for it.
    if let Ok(mut c) = decoder(&d.stream().params) {
        let (mut out, mut p, mut first) = (Vec::new(), Packet::default(), None);
        while out.len() < most.saturating_mul(channels) && d.read(&mut p).unwrap() {
            let begin = *first.get_or_insert(p.time.unwrap());
            let mut some = Vec::new();
            c.decode(&p.data, &mut some).unwrap();
            if c.float_bits() == Some(64) {
                some = some.as_chunks::<2>().0.iter().map(|w| {
                    let [a, b] = w.map(i32::to_ne_bytes);
                    (f64::from_ne_bytes([a, b].concat().try_into().unwrap()) * 2147483648.0) as i32
                }).collect();
            }
            out.resize(out.len().max((p.time.unwrap_or(begin + (out.len() / channels) as i64) - begin) as usize * channels), 0);
            out.extend(some);
        }
        if let Length::Exact(end) = d.stream().length {
            out.truncate((end - first.unwrap()) as usize * channels);
        }
        return (first.unwrap(), out);
    }
    let mut c = Decoder::new(d.stream()).unwrap();
    let (mut out, mut p, mut first, mut ended) = (Vec::new(), Packet::default(), None, false);
    while out.len() < most * channels {
        match c.receive() {
            Got::Frame(a) => {
                let at = a.at.unwrap();
                let begin = *first.get_or_insert(at);
                out.resize(out.len().max((at - begin) as usize * channels), 0);
                a.interleave(&mut out, channels);
            }
            Got::More if ended => break,
            Got::More => if d.read(&mut p).unwrap() { assert!(c.send(&p)); } else { c.finish(); ended = true },
            Got::End => break,
            Got::Failed(e) => panic!("{e}"),
        }
    }
    (first.unwrap(), out)
}

/// Sought, it goes on as it does when it is played from the start.
fn sought(path: &str) {
    // FFmpeg's decoder of MP2 carries what it rounds off from sample to sample, and G.723.1's never forgets all that was before.
    // QuickTime's ADPCM has only nine bits of the value that a block begins with. AC-3 has noise that is made up.
    let near = [("mp2", 1 << 16), ("g723", 1 << 24), ("ima.aiff", 1 << 23), ("ac3", u32::MAX)].iter().find(|n| path.contains(n.0)).map_or(0, |n| n.1);
    let mut d = open(path, Want::Audio).unwrap();
    let channels = usize::from(d.stream().params.channels);
    let framed = matches!(d.stream().params.codec, Some(Codec::Mp2 | Codec::Mp3 | Codec::Ac3 | Codec::Eac3 | Codec::Dts));
    let packets = if framed { all(&mut d) } else { Vec::new() };
    d.demux.seek(0).unwrap();
    let (first, whole) = heard(&mut d, usize::MAX);
    let end = first + (whole.len() / channels) as i64;
    for to in [end / 3, 0, end * 4 / 5, end / 2 + 77, 1] {
        if framed {
            d.demux.seek(to).unwrap();
            let ours = all(&mut d);
            let from = packets.len() - ours.len();
            assert!(ours.iter().map(|p| (p.time, &p.data)).eq(packets[from..].iter().map(|p| (p.time, &p.data))), "{path}: packets from {to}");
        }
        d.demux.seek(to).unwrap();
        let (at, part) = heard(&mut d, to as usize + 30_000);
        let from = to.max(first);
        // Yamaha's ADPCM has to be decoded from its beginning.
        let lead = if path.contains("yamaha") { i64::MAX } else { preroll(&d.stream().params, 4096) + if path.contains("tta") { 2 * 46_080 } else { 4 * 8192 } };
        assert!(at <= from && from - at <= lead, "{path}: {at} for {to}");
        let (a, b) = (&part[(from - at) as usize * channels..], &whole[(from - first) as usize * channels..]);
        let n = a.len().min(b.len());
        assert!(n > 0 && a[..n].iter().zip(&b[..n]).all(|(a, b)| a.abs_diff(*b) <= near), "{path} at {to}, which began at {at}");
    }
}

/// Files of all kinds ffmpeg.exe writes. With `=` its packets are the same, else only their bytes, one after another.
const KINDS: [&str; 36] = [
    "=u8.wav -c:a pcm_u8", "=24.wav -c:a pcm_s24le", "=32.wav -c:a pcm_s32le", "=f32.wav -c:a pcm_f32le", "=f64.wav -c:a pcm_f64le", "=alaw.wav -c:a pcm_alaw", "=mulaw.wav -c:a pcm_mulaw",
    "ms.wav -c:a adpcm_ms", "ima.wav -c:a adpcm_ima_wav", "=yamaha.wav -c:a adpcm_yamaha", "g722.wav -c:a g722 -ar 16000 -ac 1", "g726.wav -c:a g726 -ar 8000 -ac 1 -b:a 24k",
    "=g723.wav -c:a g723_1 -ar 8000 -ac 1 -b:a 6.3k", "=mp2.wav -c:a mp2", "=mp3.wav -c:a libmp3lame", "=ac3.wav -c:a ac3", "=eac3.wav -c:a eac3", "=dts.wav -c:a dca -ar 48000 -b:a 768k",
    "=rf64.wav -rf64 always -c:a pcm_s24le", "=16.w64 -c:a pcm_s16le", "=24.w64 -c:a pcm_s24le", "ms.w64 -c:a adpcm_ms", "8.aiff -c:a pcm_s8", "16.aiff -c:a pcm_s16be", "24.aiff -c:a pcm_s24be",
    "swapped.aiff -c:a pcm_s16le", "f32.aiff -c:a pcm_f32be", "f64.aiff -c:a pcm_f64be", "alaw.aiff -c:a pcm_alaw", "ima.aiff -c:a adpcm_ima_qt", "=1.wma -c:a wmav1", "=2.wma -c:a wmav2",
    "=mp3.wma -c:a libmp3lame", "=ac3.wma -c:a ac3", "=16.tta -c:a tta", "=24.tta -c:a tta -sample_fmt s32",
];

#[test]
fn packets_as_ffmpegs() {
    for k in KINDS {
        let (name, args) = k.split_once(' ').unwrap();
        let f = made(name.trim_start_matches('='), args);
        let mut d = open(&f.0, Want::Audio).unwrap();
        let ours = all(&mut d);
        let bytes: Vec<u8> = ours.iter().flat_map(|p| p.data.iter().copied()).collect();
        assert!(bytes == told(&f.0, &["-c", "copy", "-f", "data"]), "{k}: {} bytes", bytes.len());
        if name.starts_with('=') {
            assert_eq!(ours.iter().map(|p| p.data.len()).collect::<Vec<_>>(), sizes(&f.0), "{k}");
        }
        // Four seconds, but for what the encoder adds.
        let (s, end) = (d.stream(), ours.iter().filter_map(|p| Some(p.time? + i64::from(p.frames))).max().unwrap());
        let (rate, len) = (i64::from(s.params.rate), s.length.ticks().unwrap());
        assert!((-10..rate / 7).contains(&(len - 4 * rate)), "{k}: {:?}", s.length);
        assert!((end - 4 * rate).abs() < rate / 7, "{k}: {end}");
        assert!(ours.windows(2).all(|w| w[0].frames == 0 || w[1].time == Some(w[0].time.unwrap() + i64::from(w[0].frames))), "{k}");
        if ["pcm_s", "pcm_u", " tta"].iter().any(|c| args.contains(c) || k.contains(c)) {
            assert!(heard(&mut open(&f.0, Want::Audio).unwrap(), usize::MAX) == (0, integers(&f.0)), "{k}: other samples");
        }
        sought(&f.0);
    }
}

/// The samples that FFmpeg's program makes of a file without loss, left-justified.
fn integers(path: &str) -> Vec<i32> {
    told(path, &["-f", "s32le"]).as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect()
}

/// WAV files are cut to what they say they have.
#[test]
fn counts_are_kept() {
    let f = made("fact.wav", "-c:a adpcm_ima_wav");
    let mut d = open(&f.0, Want::Audio).unwrap();
    assert_eq!(d.stream().length, Length::Exact(4 * 44_100));
    let (_, ours) = heard(&mut d, usize::MAX);
    let theirs = told(&f.0, &["-f", "s16le"]);
    assert_eq!(ours.len(), 8 * 44_100);
    assert!(ours.iter().zip(theirs.as_chunks::<2>().0).all(|(a, b)| a >> 16 == i32::from(i16::from_le_bytes(*b))));
}

fn wav(tag: u16, channels: u16, rate: u32, bits: u16, block: u16, extra: &[u8], data: &[u8]) -> Vec<u8> {
    let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    b.extend((18 + extra.len() as u32).to_le_bytes());
    for v in [tag, channels] { b.extend(v.to_le_bytes()); }
    b.extend(rate.to_le_bytes());
    b.extend((rate * u32::from(block)).to_le_bytes());
    for v in [block, bits, extra.len() as u16] { b.extend(v.to_le_bytes()); }
    b.extend(extra);
    b.extend(b"data");
    b.extend((data.len() as u32).to_le_bytes());
    b.extend(data);
    let n = b.len() as u32 - 8;
    b[4..8].copy_from_slice(&n.to_le_bytes());
    b
}

fn format(s: &Stream) -> (Option<Codec>, u32, u16, u8, u64) {
    (s.params.codec, s.params.rate, s.params.channels, s.params.bits, s.params.mask)
}

#[test]
fn headers_are_understood() {
    let extensible = |valid: u16, mask: u32, tag: u16| [&valid.to_le_bytes()[..], &mask.to_le_bytes(), &tag.to_le_bytes(), &[0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]].concat();
    let pcm = |bits| Some(Codec::Pcm(Pcm { bits, kind: PcmKind::Signed, big: false }));
    let f = Temp::new("ext.wav", &wav(0xfffe, 6, 48_000, 32, 24, &extensible(20, 0x60f, 1), &[1; 2400]));
    let d = open(&f.0, Want::Audio).unwrap();
    assert_eq!((format(d.stream()), d.stream().length), ((pcm(32), 48_000, 6, 20, 0x60f), Length::Exact(100)));
    // A mask for other channels than there are.
    let f = Temp::new("mask.wav", &wav(0xfffe, 2, 48_000, 24, 6, &extensible(24, 0x3f, 1), &[1; 600]));
    assert_eq!(format(open(&f.0, Want::Audio).unwrap().stream()), (pcm(24), 48_000, 2, 24, 0));
    // 20 bits in three bytes; and sizes that are wrong.
    let mut b = wav(1, 2, 44_100, 20, 6, &[], &[1; 603]);
    b[4..8].fill(0xff);
    let at = b.windows(4).position(|w| w == b"data").unwrap() + 4;
    for size in [0, u32::MAX, 100_000] {
        b[at..at + 4].copy_from_slice(&u32::to_le_bytes(size));
        let f = Temp::new("size.wav", &b);
        let mut d = open(&f.0, Want::Audio).unwrap();
        assert_eq!((format(d.stream()), d.stream().length), ((pcm(24), 44_100, 2, 20, 0), Length::Exact(100)));
        assert_eq!(all(&mut d).iter().map(|p| p.data.len()).sum::<usize>(), 600);
    }
    // The high byte first.
    let mut b = b"RIFX\0\0\0\0WAVEfmt \0\0\0\x10\0\x01\0\x02\0\0\xac\x44\0\x02\xb1\x10\0\x04\0\x10data\0\0\0\x08".to_vec();
    b.extend([0, 1, 0, 2, 0, 3, 0, 4]);
    let f = Temp::new("big.wav", &b);
    let mut d = open(&f.0, Want::Audio).unwrap();
    assert_eq!(d.stream().params.codec, Some(Codec::Pcm(Pcm { bits: 16, kind: PcmKind::Signed, big: true })));
    assert_eq!(heard(&mut d, 9).1, [1 << 16, 2 << 16, 3 << 16, 4 << 16]);
    // One of the rare numbers for mu-law.
    let f = Temp::new("rare.wav", &wav(0x6c75, 2, 8_000, 8, 2, &[], &[1; 600]));
    assert_eq!(format(open(&f.0, Want::Audio).unwrap().stream()), (Some(Codec::Other("pcm_mulaw")), 8_000, 2, 8, 0));
    // Nothing barfoo can play has a name in the error.
    let f = Temp::new("odd.wav", &wav(0x1234, 2, 44_100, 16, 4, &[], &[1; 600]));
    assert!(format!("{:#}", open(&f.0, Want::Audio).err().unwrap()).contains("0x1234"));
}

#[test]
fn tags_are_read() {
    let given = "-metadata title=Töne -metadata artist=Me -metadata album=Them -metadata date=1999 -metadata track=3 -metadata comment=Hi";
    for (name, args) in [("t.wav", "-c:a pcm_s24le"), ("i.wav", "-c:a pcm_s16le"), ("t.aiff", "-c:a pcm_s16be -write_id3v2 1"), ("t.wma", "-c:a wmav2"), ("n.aiff", "-c:a pcm_s16be")] {
        let f = made(name, &format!("{args} {given}"));
        let d = open(&f.0, Want::Pictures).unwrap();
        let tag = |k: &str| d.info().tags.iter().find(|t| crate::tags::field_name(&t.0) == k).map(|t| t.1.as_str());
        assert_eq!((tag("title"), tag("comment")), (Some("Töne"), Some("Hi")), "{name}");
        if name != "n.aiff" {
            assert_eq!([tag("artist"), tag("album"), tag("date"), tag("tracknumber")], [Some("Me"), Some("Them"), Some("1999"), Some("3")], "{name}");
        }
        assert!(open(&f.0, Want::Audio).unwrap().info().tags.is_empty());
    }
    // The names that FFmpeg gives them.
    let umid = format!("0x{}", "0123456789ABCDEF".repeat(4));
    let f = made("b.wav", &format!("-c:a pcm_s24le -write_bext 1 -metadata description=What -metadata originator=Who -metadata originator_reference=Ref -metadata origination_date=2001-02-03 -metadata origination_time=04:05:06 -metadata time_reference=77 -metadata umid={umid} -metadata coding_history=A=PCM"));
    let d = open(&f.0, Want::Tags).unwrap();
    for t in [("comment", "What"), ("encoded_by", "Who"), ("originator_reference", "Ref"), ("date", "2001-02-03"), ("creation_time", "04:05:06"), ("time_reference", "77"), ("umid", &umid), ("coding_history", "A=PCM")] {
        assert!(d.info().tags.contains(&(t.0.into(), t.1.into())), "{t:?}: {:?}", d.info().tags);
    }
}

fn turned(b: &[u8]) -> Vec<u8> {
    b.chunks(2).flat_map(|w| [w.get(1).copied().unwrap_or(0), w[0]]).collect()
}

/// 16-bit stereo at 44.1 kHz.
fn aiff(kind: &[u8; 4], sound: &[u8]) -> Vec<u8> {
    let count = sound.len() as u32 / 4;
    let format = [&2u16.to_be_bytes()[..], &count.to_be_bytes(), &16u16.to_be_bytes(), &[0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0], kind, &[0, 0]].concat();
    let data = [&[0; 8], sound].concat();
    let body = [&b"AIFCCOMM"[..], &(format.len() as u32).to_be_bytes(), &format, b"SSND", &(data.len() as u32).to_be_bytes(), &data].concat();
    [&b"FORM"[..], &(body.len() as u32).to_be_bytes(), &body].concat()
}

/// AIFF names the speakers in a chunk of Core Audio's, before the sound or after it.
#[test]
fn speakers_of_an_aiff() {
    let format = [&6u16.to_be_bytes()[..], &100u32.to_be_bytes(), &16u16.to_be_bytes(), &[0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]].concat();
    let chunk = |name: &[u8; 4], d: &[u8]| [&name[..], &(d.len() as u32).to_be_bytes(), d].concat();
    let sound = chunk(b"SSND", &[0; 8 + 1200]);
    // By a number for the whole layout, and by a set of WAV's speakers; then one that is for fewer channels, and one with the centre second.
    let none = [-1; 6];
    for (says, mask, order) in [([0x79_0006u32, 0, 0], 0x3f, [0, 1, 2, 3, 4, 5]), ([0x1_0000, 0x60f, 0], 0x60f, [0, 1, 2, 3, 9, 10]), ([0x65_0002, 0, 0], 0, none), ([0x7b_0006, 0, 0], 0, [0, 2, 1, 9, 10, 3])] {
        let speakers = chunk(b"CHAN", &says.map(u32::to_be_bytes).concat());
        for rest in [[&speakers, &sound], [&sound, &speakers]] {
            let body = [&b"AIFF"[..], &chunk(b"COMM", &format), rest[0], rest[1]].concat();
            let f = Temp::new("six.aiff", &chunk(b"FORM", &body));
            let d = open(&f.0, Want::Audio).unwrap();
            let p = &d.stream().params;
            assert_eq!((p.channels, p.mask, d.stream().length), (6, mask, Length::Exact(100)), "{says:x?}");
            assert_eq!(crate::demux::decoder::decoder(p).unwrap().format().unwrap().chmap, order, "{says:x?}");
        }
    }
}

/// QDesign's codec has a chunk that says how long its blocks are.
#[test]
fn qdesign_in_an_aiff() {
    let mut header = [0u8; 48];
    header[36..40].copy_from_slice(&2048u32.to_be_bytes());
    header[44..].copy_from_slice(&100u32.to_be_bytes());
    let plain = aiff(b"QDM2", &[1; 800]);
    let mut d = opened(&[&plain[..12], b"wave\0\0\0\x30", &header, &plain[12..]].concat(), "aifc");
    let p = &d.stream().params;
    assert_eq!((p.codec, p.block, &p.extra[..], d.stream().length), (Some(Codec::Other("qdm2")), 100, &header[..], Length::Given(200 * 2048)));
    assert_eq!(all(&mut d).iter().map(|p| p.data.len()).collect::<Vec<_>>(), [100; 8]);
}

/// As on a CD: the distance of the frames tells their time, whatever they say of their length.
#[test]
fn dts_as_pcm() {
    let f = made("d.dts", "-c:a dca -b:a 1411.2k");
    let data = std::fs::read(&f.0).unwrap();
    assert!(data.len() > 100 * 2048 && data.chunks(2048).all(|c| c.starts_with(&[0x7f, 0xfe, 0x80, 1])));
    let whole = heard(&mut open(&f.0, Want::Audio).unwrap(), usize::MAX).1;
    for (says, before) in [(2048, 0), (2049, 0), (2048, 1000), (2048, 60_000)] {
        let mut frames = data.clone();
        for f in frames.chunks_mut(2048).filter(|f| f.len() == 2048) {
            let n = says - 1;
            (f[5], f[6], f[7]) = (f[5] & 0xfc | (n >> 12) as u8, (n >> 4) as u8, f[7] & 15 | (n << 4) as u8);
        }
        // Silence before the first, of 777 samples after the fiftieth, and less than a frame at the end.
        let sound = [vec![0; 4 * before], turned(&frames[..50 * 2048]), vec![0; 4 * 777], turned(&frames[50 * 2048..100 * 2048]), vec![0; 100]].concat();
        let f = Temp::new("cd.wav", &wav(1, 2, 44_100, 16, 4, &[], &sound));
        let mut d = open(&f.0, Want::Audio).unwrap();
        assert_eq!((d.stream().params.codec, d.stream().length), (Some(Codec::Dts), Length::Exact(sound.len() as i64 / 4)));
        let ours = all(&mut d);
        assert_eq!(ours.len(), 100);
        for (i, p) in ours.iter().enumerate() {
            assert!(p.data == turned(&frames[i * 2048..][..2048]), "{i}: {} bytes", p.data.len());
            assert_eq!((p.time, p.frames), (Some((before + 512 * i + if i < 50 { 0 } else { 777 }) as i64), 512));
        }
        assert!(d.damage().is_empty());
        d.demux.seek(0).unwrap();
        let (at, ours) = heard(&mut d, usize::MAX);
        assert_eq!(at, before as i64);
        // Two channels, and the first half before the hole.
        assert!(ours[..2 * 49 * 512] == whole[..2 * 49 * 512]);
        sought(&f.0);
        // The same in AIFF, whose PCM has either byte first.
        for kind in [b"NONE", b"sowt"] {
            let sound = if kind == b"NONE" { turned(&sound) } else { sound.clone() };
            let f = Temp::new("cd.aiff", &aiff(kind, &sound));
            let mut d = open(&f.0, Want::Audio).unwrap();
            assert_eq!((d.stream().params.codec, d.stream().length), (Some(Codec::Dts), Length::Exact(sound.len() as i64 / 4)));
            assert!(all(&mut d).iter().enumerate().all(|(i, p)| p.time == Some((before + 512 * i + if i < 50 { 0 } else { 777 }) as i64)));
            assert!(heard(&mut { d.demux.seek(0).unwrap(); d }, usize::MAX).1 == ours);
        }
    }
}

#[test]
fn bursts_in_pcm() {
    // What is in a burst by its third word, whether its length is in bytes, and for how many samples it stands.
    for (name, args, codec, kind, bytes, ticks) in [
        ("a.ac3", "-c:a ac3", Codec::Ac3, 1u16, false, 1536), ("a.eac3", "-c:a eac3", Codec::Eac3, 0x15, true, 6144), ("a.dts", "-c:a dca -b:a 768k", Codec::Dts, 11, false, 512),
        ("b.dts", "-c:a dca -b:a 768k", Codec::Dts, 0x211, true, 2048), ("a.mp2", "-c:a mp2", Codec::Mp2, 5, false, 1152),
    ] {
        let f = made(name, args);
        let ours = all(&mut open(&f.0, Want::Audio).unwrap());
        let mut sound = vec![0; 4000];
        for p in &ours {
            let mut d = p.data.clone();
            if kind == 0x211 {
                d = [&[1, 0, 0, 0, 0, 0, 0, 0, 0xfe, 0xfe][..], &(d.len() as u16).to_be_bytes(), &d, &[0; 6]].concat();
            }
            for v in [0xf872, 0x4e1f, kind, if bytes { d.len() } else { 8 * d.len() } as u16] { sound.extend(v.to_le_bytes()); }
            let end = sound.len() - 8 + 4 * ticks;
            sound.extend(turned(&d));
            sound.resize(end, 0);
        }
        let g = Temp::new("burst.wav", &wav(1, 2, 44_100, 16, 4, &[], &sound));
        let mut d = open(&g.0, Want::Audio).unwrap();
        assert_eq!((d.stream().params.codec, d.stream().params.channels, d.stream().length), (Some(codec), 2, Length::Exact(sound.len() as i64 / 4)), "{name}");
        let theirs = all(&mut d);
        assert!(theirs.len() == ours.len() && theirs.iter().zip(&ours).all(|(a, b)| a.data == b.data), "{name}");
        assert!(theirs.iter().enumerate().all(|(i, p)| (p.time, p.frames) == (Some((1000 + ticks * i) as i64), ticks as u32)), "{name}");
        // The sound has its own rate; the PCM that carries it may go faster.
        let own = ours[0].frames as usize;
        assert_eq!(d.stream().clock as usize, d.stream().params.rate as usize * ticks / own, "{name}");
    }
}

/// PCM that is only PCM.
#[test]
fn pcm_is_left_alone() {
    let mut rng = 1u32;
    let noise: Vec<u8> = (0..200_000).map(|_| { rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (rng >> 24) as u8 }).collect();
    for data in [vec![0; 100_000], noise] {
        let f = Temp::new("noise.wav", &wav(1, 2, 44_100, 16, 4, &[], &data));
        let mut d = open(&f.0, Want::Audio).unwrap();
        assert_eq!(d.stream().params.codec, Some(Codec::Pcm(Pcm { bits: 16, kind: PcmKind::Signed, big: false })));
        assert!(all(&mut d).into_iter().flat_map(|p| p.data).eq(data));
    }
}

/// Files that Windows' own encoder made. Their packets have parts of frames, which ffmpeg.exe's encoder doesn't make.
#[test]
fn windows_wma() {
    for (name, data) in [("w2.wma", &include_bytes!("testdata/wma2.wma")[..]), ("wpro.wma", &include_bytes!("testdata/wmapro.wma")[..])] {
        let f = Temp::new(name, data);
        let mut d = open(&f.0, Want::Tags).unwrap();
        assert!(all(&mut d).into_iter().flat_map(|p| p.data).eq(told(&f.0, &["-c", "copy", "-f", "data"])), "{name}");
        d.demux.seek(0).unwrap();
        let (at, ours) = heard(&mut d, usize::MAX);
        let theirs: Vec<i32> = testing::floats(&f.0, 0);
        assert_eq!((at, ours.len()), (0, theirs.len()), "{name}");
        assert!(ours == theirs, "{name}");
        sought(&f.0);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (self.0 >> 33) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// The packets of `d` and those of ffmpeg.exe are the same.
fn alike(f: &Temp) -> Vec<Packet> {
    let ours = all(&mut open(&f.0, Want::Audio).unwrap());
    assert_eq!(ours.iter().map(|p| p.data.len()).collect::<Vec<_>>(), sizes(&f.0), "{}", f.0);
    assert!(ours.iter().flat_map(|p| p.data.iter().copied()).eq(told(&f.0, &["-c", "copy", "-f", "data"])), "{}", f.0);
    ours
}

/// A file of version 7 with nonsense in its frames.
fn musepack7(rng: &mut Rng, count: u32) -> Vec<u8> {
    let mut bits: Vec<bool> = (0..8).map(|i| 0x73 >> (7 - i) & 1 == 1).collect();
    for _ in 0..count {
        let len = 40 + rng.next() % 3000;
        bits.extend((0..20).rev().map(|i| len >> i & 1 == 1));
        bits.extend((0..len).map(|_| rng.next() & 1 == 1));
    }
    bits.resize(bits.len().next_multiple_of(32) + 32, false);
    let mut b = b"MP+\x07".to_vec();
    b.extend(count.to_le_bytes());
    // 48 kHz; the last frame has 300 samples.
    b.extend([0, 0, 1, 0x5c, 0, 0, 0, 0, 0, 0, 0, 0]);
    b.extend((1u32 << 31 | 300 << 20).to_le_bytes());
    b.extend(bits.chunks(32).flat_map(|w| w.iter().fold(0u32, |v, b| v << 1 | u32::from(*b)).to_le_bytes()));
    b
}

fn musepack8(rng: &mut Rng, count: usize) -> Vec<u8> {
    fn number(n: usize) -> Vec<u8> {
        let k = (1..9).find(|k| n >> (7 * k) == 0).unwrap();
        (0..k).rev().map(|i| (n >> (7 * i)) as u8 & 0x7f | if i > 0 { 0x80 } else { 0 }).collect()
    }
    let chunk = |name: &[u8; 2], data: &[u8]| {
        let len = if data.len() + 3 < 128 { data.len() + 3 } else { data.len() + 4 };
        [&name[..], &number(len), data].concat()
    };
    let mut b = b"MPCK".to_vec();
    // Of four frames each.
    b.extend(chunk(b"SH", &[&[1, 2, 3, 4, 8][..], &number(count * 4 * 1152 - 500), &number(77), &[0x1b, 0x19]].concat()));
    b.extend(chunk(b"RG", &[1, 0, 0, 0, 0, 0, 0, 0, 0]));
    for _ in 0..count {
        let n = 30 + rng.next() % 2000;
        b.extend(chunk(b"AP", &rng.bytes(n)));
    }
    b.extend(chunk(b"SE", &[]));
    b
}

#[test]
fn musepack_as_ffmpegs() {
    let mut rng = Rng(5);
    let f = Temp::new("7.mpc", &musepack7(&mut rng, 90));
    let d = open(&f.0, Want::Audio).unwrap();
    assert_eq!((format(d.stream()), d.stream().length), ((Some(Codec::Musepack7), 48_000, 2, 16, 0), Length::Exact(89 * 1152 + 300)));
    let p = alike(&f);
    assert!(p.len() == 90 && p.iter().enumerate().all(|(i, p)| (p.time, p.frames) == (Some(1152 * i as i64 - 481), 1152)));
    // As much is heard after a seek to the start as at first.
    let mut dec = Decoder::new(d.stream()).unwrap();
    let mut heard = || {
        let mut samples = 0;
        for p in &p[..40] {
            dec.send(p);
            while let Got::Frame(a) = dec.receive() {
                samples += a.len;
            }
        }
        dec.reset();
        samples
    };
    assert_eq!(heard(), heard());
    let f = Temp::new("8.mpc", &musepack8(&mut rng, 40));
    let d = open(&f.0, Want::Audio).unwrap();
    assert_eq!((format(d.stream()), d.stream().length), ((Some(Codec::Musepack8), 44_100, 2, 16, 0), Length::Exact(160 * 1152 - 577)));
    let p = alike(&f);
    assert!(p.len() == 40 && p.iter().enumerate().all(|(i, p)| (p.time, p.frames) == (Some(4608 * i as i64 - 558), 4608)));
    // Lazily found places, forwards and back.
    let mut d = open(&f.0, Want::Audio).unwrap();
    for (to, want) in [(140_000, 22), (0, 0), (100_000, 13), (i64::MAX, 39)] {
        d.demux.seek(to).unwrap();
        let mut q = Packet::default();
        assert!(d.read(&mut q).unwrap() && q.data == p[want].data && q.time == p[want].time, "{to}: {:?}", q.time);
    }
}

/// Frames of nonsense, which begin anywhere within a word.
fn monkeys(rng: &mut Rng, version: u16) -> Vec<u8> {
    let (count, last) = (7u32, 1000u32);
    let mut frames: Vec<Vec<u8>> = (0..count).map(|_| { let n = 200 + rng.next() % 900; rng.bytes(n) }).collect();
    // They end with a word.
    let n = frames.iter().map(Vec::len).sum::<usize>();
    frames[6].extend(vec![0; n.next_multiple_of(4) - n]);
    let mut b = b"MAC ".to_vec();
    b.extend(version.to_le_bytes());
    let wav = [7; 44];
    if version >= 3980 {
        b.extend([0, 0]);
        for v in [52, 24, 4 * count, 44, 0, 0, 0] { b.extend(v.to_le_bytes()); }
        b.extend([0; 16]);
        for v in [2000u16, 0] { b.extend(v.to_le_bytes()); }
        for v in [73_728, last, count] { b.extend(v.to_le_bytes()); }
        for v in [16u16, 2] { b.extend(v.to_le_bytes()); }
        b.extend(44_100u32.to_le_bytes());
    } else {
        // A peak, a number of entries, and the header of the WAV file.
        for v in [2000u16, 4 | 16, 2] { b.extend(v.to_le_bytes()); }
        for v in [44_100, 44, 0, count, last, 99, count] { b.extend(v.to_le_bytes()); }
        b.extend(wav);
    }
    let first = b.len() as u32 + 4 * count + if version >= 3980 { 44 } else { 0 } + if version < 3810 { count } else { 0 };
    let mut at = first;
    for f in &frames {
        b.extend(at.to_le_bytes());
        at += f.len() as u32;
    }
    if version >= 3980 { b.extend(wav); }
    if version < 3810 { b.extend((0..count).map(|i| if i == 0 { 0 } else { 8 * (i as u8 % 3) })); }
    b.extend(frames.concat());
    b.resize(b.len() + 40, 0);
    b
}

#[test]
fn monkeys_audio_as_ffmpegs() {
    for version in [3800, 3870, 3930, 3970, 3990] {
        let f = Temp::new("m.ape", &monkeys(&mut Rng(version.into()), version));
        let p = alike(&f);
        let frame = [(3800, 9216), (3870, 9216), (3930, 73_728), (3970, 294_912), (3990, 73_728)].iter().find(|v| v.0 == version).unwrap().1;
        assert_eq!(p.iter().map(|p| p.time.unwrap()).collect::<Vec<_>>(), (0..7).map(|i| i * frame).collect::<Vec<_>>());
        let d = open(&f.0, Want::Audio).unwrap();
        assert_eq!((format(d.stream()), d.stream().length), ((Some(Codec::Ape), 44_100, 2, 16, 0), Length::Exact(6 * frame + 1000)), "{version}");
    }
}

/// A TAK file whose frames have real headers and nonsense behind them.
fn tak(rng: &mut Rng, count: u32) -> Vec<u8> {
    fn put(b: &mut Vec<bool>, n: usize, v: u64) {
        b.extend((0..n).map(|i| v >> i & 1 == 1));
    }
    let bytes = |b: &[bool]| b.chunks(8).map(|b| b.iter().rev().fold(0u8, |v, b| v << 1 | u8::from(*b))).collect::<Vec<u8>>();
    let summed = |mut b: Vec<u8>| { let c = crate::tak::crc::crc24(&b); b.extend(&c.to_le_bytes()[..3]); b };
    let info = |b: &mut Vec<bool>| for (n, v) in [(6, 2), (4, 2), (4, 1), (35, u64::from(count - 1) * 5512 + 100), (3, 0), (18, 44_100 - 6000), (5, 8), (4, 1), (1, 0)] { put(b, n, v) };
    let mut one = Vec::new();
    info(&mut one);
    let one = summed(bytes(&one));
    let mut out = [&b"tBaK\x01"[..], &(one.len() as u32).to_le_bytes()[..3], &one, &[0; 4]].concat();
    for i in 0..count {
        let last = i + 1 == count;
        let mut b = Vec::new();
        put(&mut b, 16, 0xa0ff);
        put(&mut b, 3, if last { 1 } else { 0 } | if i % 4 == 0 { 2 } else { 0 });
        put(&mut b, 21, i.into());
        if last { put(&mut b, 16, 99); }
        if i % 4 == 0 {
            info(&mut b);
            put(&mut b, 6, 0);
        }
        out.extend(summed(bytes(&b)));
        let n = 100 + rng.next() % 3000;
        out.extend(rng.bytes(n));
        // What looks like a header, but isn't one.
        out.extend([0xff, 0xa0, 3, 0, 0, 0]);
    }
    out
}

#[test]
fn tak_as_ffmpegs() {
    let f = Temp::new("t.tak", &tak(&mut Rng(3), 600));
    let p = alike(&f);
    assert!(p.len() == 600 && p.iter().enumerate().all(|(i, p)| p.time == Some(5512 * i as i64) && p.frames == if i == 599 { 100 } else { 5512 }));
    let mut d = open(&f.0, Want::Audio).unwrap();
    assert_eq!((format(d.stream()), d.stream().length), ((Some(Codec::Tak), 44_100, 2, 16, 0), Length::Exact(599 * 5512 + 100)));
    for (to, want) in [(5512 * 300 + 9, 300), (5512 * 300 - 1, 299), (0, 0), (5512 * 599, 599), (i64::MAX, 599)] {
        d.demux.seek(to).unwrap();
        let mut q = Packet::default();
        assert!(d.read(&mut q).unwrap() && q.time == p[want].time && q.data == p[want].data, "{to}: {:?}", q.time);
    }
}

/// A TAK file of so many frames.
pub fn long_tak(count: u32) -> Vec<u8> {
    tak(&mut Rng(3), count)
}

/// Files that FFmpeg's program can't write.
pub fn made_up() -> Vec<(&'static str, Vec<u8>)> {
    let mut rng = Rng(7);
    vec![
        ("7.mpc", musepack7(&mut rng, 20)), ("8.mpc", musepack8(&mut rng, 9)), ("a.ape", monkeys(&mut rng, 3990)), ("b.ape", monkeys(&mut rng, 3800)), ("a.tak", tak(&mut rng, 9)),
        ("a.wma", include_bytes!("testdata/wma2.wma").to_vec()), ("b.wma", include_bytes!("testdata/wmapro.wma").to_vec()),
    ]
}

fn opened(b: &[u8], ext: &str) -> Input {
    Input::new(open_reader(Reader::new(std::io::Cursor::new(b.to_vec())).unwrap(), ext, Want::Tags).unwrap(), 0)
}

/// A wrong entry in the table of Monkey's Audio costs the frame it is about, and not those behind it.
#[test]
fn damaged_tables() {
    let good = monkeys(&mut Rng(9), 3990);
    let packets = all(&mut opened(&good, "ape"));
    for wrong in [0, 0x8000_0000, u32::MAX, good.len() as u32 - 50] {
        let mut b = good.clone();
        b[76 + 4 * 3..][..4].copy_from_slice(&wrong.to_le_bytes());
        let ours = all(&mut opened(&b, "ape"));
        assert_eq!(ours.len(), 7, "{wrong}");
        for i in [0, 1, 4, 5, 6] {
            assert!(ours[i].data == packets[i].data && ours[i].time == packets[i].time, "{wrong}: {i}");
        }
        assert!(ours[2].data.starts_with(&packets[2].data[..packets[2].data.len() - 4]), "{wrong}");
    }
}

/// What stands behind the sound does it no harm, and a last frame that is whole counts whole.
#[test]
fn odds_and_ends() {
    let name: [&[u8]; 2] = [&[0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a], &[0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 4, 0xc1, 0, 0]];
    let sound = [5; 48];
    let w64 = [&b"riff"[..], name[1], &[0; 8], b"wave", name[0], b"fmt ", name[0], &40u64.to_le_bytes(), &wav(1, 2, 44_100, 16, 4, &[], &[])[20..36], b"data", name[0], &72u64.to_le_bytes(), &sound, &[0; 400]].concat();
    let mut plain = wav(1, 2, 44_100, 16, 4, &[], &sound);
    plain.resize(plain.len() + 100_000, 0);
    for (ext, b) in [("w64", w64), ("wav", plain)] {
        assert!(all(&mut opened(&b, ext)).into_iter().flat_map(|p| p.data).eq(sound), "{ext}");
    }
    let mut b = musepack7(&mut Rng(1), 5);
    b[20..24].copy_from_slice(&(1u32 << 31).to_le_bytes());
    assert_eq!(opened(&b, "mpc").stream().length, Length::Exact(5 * 1152));
}

#[test]
fn takes_numbers_go_round() {
    for about in [0u64, 5, 1 << 20, (1 << 21) - 3, 1 << 21, (1 << 21) + 3, 5 << 20, (3 << 21) - 1] {
        for n in [about.saturating_sub(9), about.saturating_sub(1), about, about + 1, about + 4, about + (1 << 20) - 1] {
            assert_eq!(tak::Tak::whole(n & ((1 << 21) - 1), about), n, "{n} near {about}");
        }
    }
    // A file cut from a longer one may lack more than half a turn at its start.
    assert_eq!(tak::Tak::whole(0x1f_0000, 7), 0x1f_0000);
}

/// A share that stops answering is an error, and never the end of a track.
#[test]
fn failures_are_no_ends() {
    struct Failing(std::io::Cursor<Vec<u8>>, u64);
    impl std::io::Read for Failing {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            let n = match self.0.position() {
                at if at < self.1 => to.len().min((self.1 - at) as usize),
                at if at < self.1 + 65_536 => return Err(std::io::Error::other("no answer")),
                _ => to.len(),
            };
            self.0.read(&mut to[..n])
        }
    }
    impl std::io::Seek for Failing {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }
    let mut rng = Rng(11);
    let sound = rng.bytes(400_000);
    for (ext, b) in [
        ("mpc", musepack7(&mut rng, 2000)), ("mpc", musepack8(&mut rng, 400)), ("tak", tak(&mut rng, 2000)), ("wav", wav(1, 2, 44_100, 16, 4, &[], &sound)),
        ("wav", wav(2, 2, 44_100, 4, 1024, &[], &sound)),
    ] {
        let at = b.len() as u64 / 2;
        let mut d = open_reader(Reader::new(Failing(std::io::Cursor::new(b), at)).unwrap(), ext, Want::Audio).unwrap();
        let mut p = Packet::default();
        let e = loop {
            match d.read(&mut p) {
                Ok(more) => assert!(more, "{ext}: an end"),
                Err(e) => break e,
            }
        };
        assert!(!io::cut_off(&e), "{ext}: {e}");
    }
}
