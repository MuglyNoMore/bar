// Ported from libFLAC (src/libFLAC/stream_encoder_framing.c: FLAC__add_metadata_block;
// src/libFLAC/format.c: the Vorbis comment and picture checks).
//
// Copyright (C) 2000-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! Writing metadata blocks, and the checks the encoder needs for them.

use super::error::{Error, Result};
use super::format::{Picture, MAX_BLOCK_LENGTH};

/// Length in bytes of a metadata block's header.
pub const BLOCK_HEADER_LENGTH: usize = 4;

/// `FLAC__add_metadata_block`: appends one metadata block, header and body, to `out`.
pub fn add_block(out: &mut Vec<u8>, is_last: bool, block_type: u8, body: &[u8]) -> Result<()> {
    if body.len() > MAX_BLOCK_LENGTH {
        return Err(Error::Encode("a metadata block is larger than the format allows (16 MiB)"));
    }
    out.push(u8::from(is_last) << 7 | block_type);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(body);
    Ok(())
}

fn length_u32(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| Error::Encode("a metadata field is longer than 4 GiB"))
}

/// The body of a Vorbis comment block.
pub fn vorbis_comment(vendor: &str, comments: &[String]) -> Result<Vec<u8>> {
    // The lengths in a Vorbis comment are little-endian, unlike the rest of FLAC.
    let mut out = length_u32(vendor.len())?.to_le_bytes().to_vec();
    out.extend_from_slice(vendor.as_bytes());
    out.extend_from_slice(&length_u32(comments.len())?.to_le_bytes());
    for c in comments {
        out.extend_from_slice(&length_u32(c.len())?.to_le_bytes());
        out.extend_from_slice(c.as_bytes());
    }
    Ok(out)
}

/// The body of a picture block.
pub fn picture(p: &Picture) -> Result<Vec<u8>> {
    let mut out = p.picture_type.to_be_bytes().to_vec();
    for text in [&p.mime_type, &p.description] {
        out.extend_from_slice(&length_u32(text.len())?.to_be_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    for x in [p.width, p.height, p.depth, p.colors, length_u32(p.data.len())?] {
        out.extend_from_slice(&x.to_be_bytes());
    }
    out.extend_from_slice(&p.data);
    Ok(out)
}

/// `utf8len_`: the length in bytes of the UTF-8 sequence at the start of `utf8`, or 0 if there
/// is no well-formed one. Overlong forms, surrogates and U+FFFE and U+FFFF are refused; the
/// obsolete 5 and 6-byte forms are accepted, as in C.
fn utf8len(utf8: &[u8]) -> usize {
    let b = |i: usize| utf8.get(i).copied().unwrap_or(0);
    let cont = |i: usize| b(i) & 0xC0 == 0x80;
    if b(0) & 0x80 == 0 {
        1
    } else if b(0) & 0xE0 == 0xC0 && cont(1) {
        if b(0) & 0xFE == 0xC0 {
            // overlong sequence check
            return 0;
        }
        2
    } else if b(0) & 0xF0 == 0xE0 && cont(1) && cont(2) {
        if b(0) == 0xE0 && b(1) & 0xE0 == 0x80 {
            // overlong sequence check
            return 0;
        }
        // illegal surrogates check (U+D800...U+DFFF and U+FFFE...U+FFFF)
        if b(0) == 0xED && b(1) & 0xE0 == 0xA0 {
            // D800-DFFF
            return 0;
        }
        if b(0) == 0xEF && b(1) == 0xBF && b(2) & 0xFE == 0xBE {
            // FFFE-FFFF
            return 0;
        }
        3
    } else if b(0) & 0xF8 == 0xF0 && cont(1) && cont(2) && cont(3) {
        if b(0) == 0xF0 && b(1) & 0xF0 == 0x80 {
            // overlong sequence check
            return 0;
        }
        4
    } else if b(0) & 0xFC == 0xF8 && cont(1) && cont(2) && cont(3) && cont(4) {
        if b(0) == 0xF8 && b(1) & 0xF8 == 0x80 {
            // overlong sequence check
            return 0;
        }
        5
    } else if b(0) & 0xFE == 0xFC && cont(1) && cont(2) && cont(3) && cont(4) && cont(5) {
        if b(0) == 0xFC && b(1) & 0xFC == 0x80 {
            // overlong sequence check
            return 0;
        }
        6
    } else {
        0
    }
}

/// True if `s` is made of sequences that [`utf8len`] accepts.
fn utf8_is_legal(mut s: &[u8]) -> bool {
    while !s.is_empty() {
        let n = utf8len(s);
        if n == 0 || n > s.len() {
            return false;
        }
        s = &s[n..];
    }
    true
}

/// `FLAC__format_vorbiscomment_entry_is_legal`: `NAME=value` with a name of printable ASCII
/// (0x20 to 0x7D, no `=`) and a value in UTF-8.
pub fn vorbiscomment_entry_is_legal(entry: &[u8]) -> bool {
    let mut s = 0;
    while s < entry.len() && entry[s] != b'=' {
        if entry[s] < 0x20 || entry[s] > 0x7D {
            return false;
        }
        s += 1;
    }
    if s == entry.len() {
        return false;
    }
    s += 1; // skip '='
    utf8_is_legal(&entry[s..])
}

/// `FLAC__format_picture_is_legal`: the MIME type is printable ASCII and the description is
/// UTF-8. On failure, says which.
pub fn picture_is_legal(picture: &Picture) -> std::result::Result<(), &'static str> {
    for &c in picture.mime_type.as_bytes() {
        if !(0x20..=0x7e).contains(&c) {
            return Err("MIME type string must contain only printable ASCII characters (0x20-0x7e)");
        }
    }
    if !utf8_is_legal(picture.description.as_bytes()) {
        return Err("description string must be valid UTF-8");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks() {
        let body = vorbis_comment("ab", &["T=1".into(), "ARTIST=é".into()]).unwrap();
        let want: Vec<u8> =
            [&[2, 0, 0, 0][..], b"ab", &[2, 0, 0, 0], &[3, 0, 0, 0], b"T=1", &[9, 0, 0, 0], "ARTIST=é".as_bytes()].concat();
        assert_eq!(body, want);
        let mut out = Vec::new();
        add_block(&mut out, true, 4, &body).unwrap();
        assert_eq!(out[..4], [0x84, 0, 0, 4 + 2 + 4 + 4 + 3 + 4 + 9]);
        assert_eq!(out[4..], want);

        let pic = Picture {
            picture_type: 3,
            mime_type: "image/png".into(),
            description: "d".into(),
            width: 1,
            height: 2,
            depth: 24,
            colors: 0,
            data: vec![9, 8, 7],
        };
        let want: Vec<u8> = [
            &[0, 0, 0, 3, 0, 0, 0, 9][..],
            b"image/png",
            &[0, 0, 0, 1, b'd'],
            &[0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 24, 0, 0, 0, 0],
            &[0, 0, 0, 3, 9, 8, 7],
        ]
        .concat();
        assert_eq!(picture(&pic).unwrap(), want);

        out.clear();
        add_block(&mut out, false, 6, &[7]).unwrap();
        assert_eq!(out, [6, 0, 0, 1, 7]);
        assert!(add_block(&mut out, true, 1, &vec![0; 1 << 24]).is_err());
        assert!(add_block(&mut out, true, 1, &vec![0; (1 << 24) - 1]).is_ok());
    }

    #[test]
    fn tag_and_picture_checks() {
        assert!(vorbiscomment_entry_is_legal(b"TITLE=x"));
        assert!(vorbiscomment_entry_is_legal(b"a b=")); // lower case and spaces are allowed, and an empty value
        assert!(vorbiscomment_entry_is_legal("X=é€😀".as_bytes()));
        assert!(!vorbiscomment_entry_is_legal(b"TITLE"));
        assert!(!vorbiscomment_entry_is_legal(b"TI~LE=x"));
        assert!(!vorbiscomment_entry_is_legal("É=x".as_bytes()));
        assert!(!vorbiscomment_entry_is_legal(b"T=\xff"));
        assert!(!vorbiscomment_entry_is_legal(b"T=\xc0\x80")); // overlong
        assert!(!vorbiscomment_entry_is_legal(b"T=\xed\xa0\x80")); // surrogate
        assert!(!vorbiscomment_entry_is_legal("T=\u{ffff}".as_bytes()));
        assert!(!vorbiscomment_entry_is_legal(b"T=\xe2\x82")); // cut short
        assert!(vorbiscomment_entry_is_legal(b"=x")); // an empty name passes, as in C

        let mut pic = Picture { mime_type: "image/jpeg".into(), description: "Ünï".into(), ..Picture::default() };
        assert!(picture_is_legal(&pic).is_ok());
        pic.mime_type = "image/\u{7f}".into();
        assert!(picture_is_legal(&pic).is_err());
        pic.mime_type = "-->".into();
        pic.description = "\u{fffe}".into();
        assert!(picture_is_legal(&pic).is_err());
    }
}
