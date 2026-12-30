//! Which format a file has, by its contents. Names are often wrong, so they only decide where the contents don't.

use super::frames::{ac3, framer};
use super::{ts, Codec, Packet, Reader};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Flac, WavPack, Dsf, Dff,
    Mp3, Adts, Ac3, Dts, Mlp, DtsHd,
    Mp4, Matroska, Ogg, Ts, Asf, Riff, W64, Aiff,
    Mpc, Ape, Tta, Tak,
}

const HEAD: usize = 64 << 10;

/// Reads from the start and leaves the reader anywhere.
pub fn sniff(r: &mut Reader, ext: &str) -> Result<Option<Kind>> {
    r.seek(0)?;
    // ID3v2 tags stand before nearly anything, and now and then APEv2's.
    while let Some(n) = tag(r.peek(10)?).or(super::names::ape_in_front(r.peek(32)?).filter(|n| *n <= r.left())) {
        r.skip(n)?;
    }
    if let Some(k) = magic(r.peek(HEAD)?) {
        return Ok(Some(k));
    }
    let ext = ext.to_ascii_lowercase();
    // Nearly always the reader's buffer is enough, and `seek(0)` then stays in it.
    if let Some(k) = bare(r.peek(HEAD)?, &ext) {
        return Ok(Some(k));
    }
    // Lossless DTS has packets of 40 KB, and TrueHD's major syncs may be farther apart than that.
    let mut b = Vec::new();
    r.append(&mut b, 8 * HEAD)?;
    let head = &b[..b.len().min(HEAD)];
    Ok(bare(&b, &ext).or(named(&ext)).or_else(|| atoms(head).then_some(Kind::Mp4)).or_else(|| ts::begins(head).then_some(Kind::Ts)))
}

/// Is one of the first atoms QuickTime's? Others may stand before it.
fn atoms(b: &[u8]) -> bool {
    const KNOWN: [&[u8]; 13] = [b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot", b"udta", b"uuid", b"junk", b"pict", b"prfl", b"ediw"];
    let mut at = 0usize;
    while let Some(h) = b.get(at..).and_then(|b| b.first_chunk::<8>()) {
        if KNOWN.contains(&&h[4..]) {
            return true;
        }
        let size = match u32::from_be_bytes([h[0], h[1], h[2], h[3]]) {
            1 => b.get(at + 8..).and_then(|b| b.first_chunk()).map_or(0, |n| u64::from_be_bytes(*n)),
            n => n.into(),
        };
        if size < 8 {
            return false;
        }
        at = at.saturating_add(usize::try_from(size).unwrap_or(usize::MAX));
    }
    false
}

/// The length of the ID3v2 tag at the start of `b`.
pub fn tag(b: &[u8]) -> Option<u64> {
    let b: &[u8; 10] = b.first_chunk()?;
    if !b.starts_with(b"ID3") || b[3] == 0xff || b[4] == 0xff || b[6..].iter().any(|v| v & 0x80 != 0) {
        return None;
    }
    let size = b[6..].iter().fold(0, |n, v| n << 7 | u64::from(*v));
    Some(size + if b[5] & 0x10 != 0 { 20 } else { 10 })
}

fn magic(b: &[u8]) -> Option<Kind> {
    let has = |at: usize, what: &[u8]| b.get(at..).is_some_and(|b| b.starts_with(what));
    const ASF: [u8; 16] = [0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0, 0xaa, 0, 0x62, 0xce, 0x6c];
    const W64: [u8; 16] = [b'r', b'i', b'f', b'f', 0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 4, 0xc1, 0, 0];
    Some(match b {
        _ if has(0, b"fLaC") => Kind::Flac,
        _ if has(0, b"wvpk") => Kind::WavPack,
        _ if has(0, b"DSD ") => Kind::Dsf,
        _ if has(0, b"FRM8") => Kind::Dff,
        _ if has(0, b"DTSHDHDR") => Kind::DtsHd,
        _ if has(0, b"OggS") => Kind::Ogg,
        _ if has(0, &[0x1a, 0x45, 0xdf, 0xa3]) => Kind::Matroska,
        _ if has(0, &ASF) => Kind::Asf,
        _ if has(0, &W64) => Kind::W64,
        _ if (has(0, b"RIFF") || has(0, b"RF64") || has(0, b"BW64") || has(0, b"RIFX")) && has(8, b"WAVE") => Kind::Riff,
        _ if has(0, b"FORM") && (has(8, b"AIFF") || has(8, b"AIFC")) => Kind::Aiff,
        _ if has(0, b"MPCK") || has(0, b"MP+") => Kind::Mpc,
        _ if has(0, b"MAC ") => Kind::Ape,
        _ if has(0, b"TTA1") || has(0, b"TTA2") => Kind::Tta,
        _ if has(0, b"tBaK") => Kind::Tak,
        _ if [&b"ftyp"[..], b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"].iter().any(|t| has(4, t)) => Kind::Mp4,
        // Eight packets on.
        _ if [(188, 0), (192, 4), (204, 0)].iter().any(|(size, at)| (0..8).all(|i| b.get(i * size + at) == Some(&0x47))) => Kind::Ts,
        _ => return None,
    })
}

/// What a stream without a container is by its name. It counts where nothing else does: too short, or damaged.
fn named(ext: &str) -> Option<Kind> {
    Some(match ext {
        "mp3" | "mp2" => Kind::Mp3,
        "aac" => Kind::Adts,
        "ac3" | "eac3" | "ec3" => Kind::Ac3,
        "dts" => Kind::Dts,
        "thd" | "truehd" | "mlp" => Kind::Mlp,
        _ => return None,
    })
}

/// A stream with no container: the one it is named after, or else the one that gives most frames in what was read, wherever it begins.
fn bare(b: &[u8], ext: &str) -> Option<Kind> {
    let count = |codec, b: &[u8]| {
        let (mut f, mut p, mut n) = (framer(codec)?, Packet::default(), 0u32);
        f.push(b, None);
        f.end();
        let mut bytes = 0;
        while f.pop(&mut p) {
            n += 1;
            bytes += p.data.len();
        }
        // Mostly junk is a chance find.
        (n >= 3 && bytes > b.len() / 2).then_some(n)
    };
    let frames = |(codec, kind)| {
        // AC-3 with the low byte of each word first.
        let turned = (codec == Codec::Ac3).then(|| ac3::turned(b)).flatten().and_then(|at| {
            let mut b = b[at..].to_vec();
            ac3::turn(&mut b);
            count(codec, &b)
        });
        Some((count(codec, b).max(turned)?, kind))
    };
    let all = [(Codec::Mp3, Kind::Mp3), (Codec::Aac, Kind::Adts), (Codec::Ac3, Kind::Ac3), (Codec::Dts, Kind::Dts), (Codec::Mlp, Kind::Mlp)];
    let (own, others): (Vec<_>, Vec<_>) = all.into_iter().partition(|(_, k)| Some(*k) == named(ext));
    own.into_iter().find_map(frames).or_else(|| others.into_iter().filter_map(frames).max_by_key(|(n, _)| *n)).map(|(_, k)| k)
}
