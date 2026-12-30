//! Sony's Wave64: WAV with GUIDs in place of names and sizes of 64 bits.

use super::names::{riff, Tags, MOST};
use super::riff::{format, open_sound, tagged, ODD};
use super::{Codec, Demux, Reader, Want};
use anyhow::{bail, Result};

/// What most GUIDs have behind the four letters of the RIFF name.
const TAIL: [u8; 12] = [0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
/// And that of `riff` and `list`.
const OUTER: [u8; 10] = [0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 4, 0xc1, 0, 0];
/// The list of tags in UTF-16.
const SUMMARY: [u8; 16] = [0xbc, 0x94, 0x5f, 0x92, 0x5a, 0x52, 0xd2, 0x11, 0x86, 0xdc, 0, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];

/// A chunk with tags that is larger is passed over.
const LARGE: u64 = 64 << 20;

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let head: [u8; 40] = r.array()?;
    if !head.starts_with(b"riff") || !head[24..].starts_with(b"wave") {
        bail!("not a W64 file");
    }
    let mut tags = Tags::default();
    let (mut params, mut sound, mut count, mut cut) = (None, None, None, None);
    let mut chunks = 0;
    while r.left() >= 24 && chunks < ODD {
        chunks += 1;
        let name: [u8; 16] = r.array()?;
        let size = r.le64()?;
        let at = r.at();
        // The size counts these 24 bytes.
        let end = match size {
            0..24 if name.starts_with(b"data") => r.len(),
            // No chunk: what comes from here on is of no use, but the sound before it is.
            0..24 => break,
            n => at.saturating_add(n - 24).min(r.len()),
        };
        let len = end - at;
        let own = name[4..] == TAIL;
        match name.first_chunk::<4>().unwrap() {
            b"fmt " if own && params.is_none() => params = Some(format(&r.bytes(len.min(1 << 16))?, false)?),
            b"fact" if own && len >= 8 => count = Some(r.le64()?).filter(|n| *n > 0),
            b"data" if own && sound.is_none() => {
                sound = Some((at, end));
                // More than any file has is said by programs that don't know it yet.
                cut = Some(size.saturating_sub(24)).filter(|n| *n > len && *n < 1 << 48);
            }
            b"bext" if own && want > Want::Audio && len <= LARGE => tagged(b"bext", &r.bytes(len)?, want, &mut tags),
            b"list" if name[6..] == OUTER && want > Want::Audio && len <= LARGE => tagged(b"LIST", &r.bytes(len)?, want, &mut tags),
            _ if name == SUMMARY && want > Want::Audio && len <= LARGE => summary(&r.bytes(len)?, &mut tags),
            _ => {}
        }
        if want == Want::Audio && sound.is_some() && params.is_some() {
            break;
        }
        // Chunks begin at multiples of 8.
        r.seek(end.next_multiple_of(8))?;
    }
    let (Some(params), Some((from, to))) = (params, sound) else { bail!("a W64 file without sound") };
    // The samples of a file that was cut off.
    let cut = cut.filter(|_| matches!(params.codec, Some(Codec::Pcm(_))) && params.block > 0).map(|n| n / u64::from(params.block));
    open_sound(r, params, from, to, count.or(cut), want, tags)
}

/// How many there are, then for each its RIFF name and its text's length and text.
fn summary(b: &[u8], to: &mut Tags) {
    let mut b = b.get(4..).unwrap_or_default();
    while let (Some((head, rest)), true) = (b.split_first_chunk::<8>(), to.fields.len() < MOST) {
        let (key, len) = (head.first_chunk::<4>().unwrap(), u32::from_le_bytes(*head.last_chunk().unwrap()) as usize);
        let value = &rest[..len.min(rest.len())];
        let value = String::from_utf16_lossy(&value.as_chunks::<2>().0.iter().map(|w| u16::from_le_bytes(*w)).take_while(|w| *w != 0).collect::<Vec<_>>());
        if !value.is_empty() {
            to.fields.push((riff(key).map_or_else(|| String::from_utf8_lossy(key).into_owned(), str::to_owned), value));
        }
        b = &rest[len.min(rest.len())..];
    }
}
