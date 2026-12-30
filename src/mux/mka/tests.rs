use super::*;
use crate::demux::{open, Want};
use crate::flac::encoder::{Config, Encoder};
use crate::testing::{ffmpeg, told, Temp, DOT};
use std::io::Cursor;

fn noise(n: usize, bits: u32) -> Vec<i32> {
    let mut x = 1u32;
    (0..n).map(|_| {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((x as i32) >> 6) >> (32 - bits) << (32 - bits)
    }).collect()
}

fn made(tags: &[(String, String)], pictures: &[Picture], frames: usize) -> Vec<u8> {
    let mut to = FromFlac::new(Cursor::new(Vec::new()), tags, pictures);
    let mut e = Encoder::new_seekable(&mut to, Config::new(48_000, 2, 16)).unwrap();
    e.write_interleaved_left_justified(&noise(2 * frames, 16)).unwrap();
    e.finish().unwrap();
    to.finish().unwrap().into_inner()
}

/// The whole head, tags and pictures come back, and FFmpeg finds the same in the file.
#[test]
fn files_have_all_they_were_given() {
    let tags = [("title", "a <title>"), ("artist", "x"), ("album_artist", "\u{e9}"), ("track", "2/9"), ("disc", "1"), ("performer", "p"), ("catalognumber", "c-1"), ("comment", "")].map(|(k, v)| (k.to_string(), v.to_string()));
    let picture = |kind, description: &str| Picture { kind, mime: "image/png".into(), description: description.into(), data: DOT.to_vec() };
    let file = Temp::new("all.mka", &made(&tags, &[picture(4, "back"), picture(3, "")], 700_000));
    let input = open(file.path(), Want::Pictures).unwrap();
    let info = input.info();
    for (k, v) in tags.iter().filter(|t| !t.1.is_empty()) {
        assert_eq!(info.tags.iter().find(|t| t.0.eq_ignore_ascii_case(k)).map(|t| &t.1), Some(v), "{k}");
    }
    assert_eq!(info.pictures.iter().map(|p| (p.kind, p.data == DOT, p.description.as_str())).collect::<Vec<_>>(), [(0, true, "back"), (3, true, "")]);
    assert_eq!(input.stream().length.ticks(), Some(700_000));
    let theirs = String::from_utf8(told(file.path(), &["-map_metadata", "0", "-map", "0:a", "-c", "copy", "-f", "ffmetadata"])).unwrap();
    for want in ["title=a <title>", "track=2/9", "performer=p", "CATALOGNUMBER=c-1"] {
        assert!(theirs.lines().any(|l| l.eq_ignore_ascii_case(want)), "{want} in {theirs}");
    }
    // Every sample, by its decoder.
    let pcm = told(file.path(), &["-map", "0:a", "-f", "s16le"]);
    let samples: Vec<i32> = pcm.as_chunks::<2>().0.iter().map(|b| i32::from(i16::from_le_bytes(*b)) << 16).collect();
    assert!(samples == noise(1_400_000, 16));
    ffmpeg(&["-xerror", "-ss", "9", "-i", file.path(), "-f", "null", "-"]);
}

/// A FLAC file's frames, whatever stands before or behind them, are those that the encoder made.
#[test]
fn frames_of_a_flac_file() {
    for (rate, channels, bits, level, frames) in [(44_100, 2, 16, 5, 100_001), (96_000, 6, 24, 8, 30_000), (48_000, 1, 16, 0, 17), (192_000, 2, 24, 3, 50_000)] {
        let mut c = Config::new(rate, channels, bits);
        c.level = level;
        let mut e = Encoder::new_seekable(Cursor::new(Vec::new()), c).unwrap();
        e.write_interleaved_left_justified(&noise(channels as usize * frames, bits)).unwrap();
        let file = e.finish().unwrap().into_inner();
        for (front, back) in [(&b""[..], vec![]), (b"ID3\x04\0\0\0\0\0\x05abcde", [&b"TAG"[..], &[32; 125]].concat()), (b"", [&b"APETAGEX"[..], &[0; 24]].concat())] {
            let data = [front, &file, &back].concat();
            let mut f = FlacFrames::new(Cursor::new(data)).unwrap();
            assert_eq!((f.params.rate, u32::from(f.params.channels), u32::from(f.params.bits)), (rate, channels, bits));
            let (mut p, mut n, mut bytes) = (Packet::default(), 0, Vec::new());
            while f.read(&mut p).unwrap() {
                n += p.frames as usize;
                bytes.extend_from_slice(&p.data);
            }
            assert_eq!(n, frames);
            assert!(file.ends_with(&bytes));
        }
        let mut f = FlacFrames::new(Cursor::new(file[..file.len() - 9].to_vec())).unwrap();
        let mut p = Packet::default();
        assert!(loop { match f.read(&mut p) { Ok(true) => {} Ok(false) => break false, Err(_) => break true } }, "cut off");
    }
}
