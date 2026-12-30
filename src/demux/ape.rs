/*
 * Monkey's Audio APE demuxer
 * Copyright (c) 2007 Benjamin Zores <ben@geexbox.org>
 *  based upon libdemac from Dave Chapman.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */
// Written for barfoo; how a file's headers and packets are laid out is known from FFmpeg's demuxer, whose licence this file
// therefore has. See COPYING.DTS for the LGPL text.

//! Monkey's Audio, versions 3.80 to 3.99.

use super::names;
use super::tta::{List, Listed, Place, MOST};
use super::{riff, Codec, Demux, Packet, Params, Reader, Want};
use anyhow::{bail, Result};

/// Bits of the format's flags.
const EIGHT: u16 = 1;
const PEAK: u16 = 4;
const TWENTY_FOUR: u16 = 8;
const SEEKS: u16 = 16;
const NO_WAV_HEADER: u16 = 32;

/// What decoders get as configuration are the version, the compression level and the flags. A packet of theirs begins with the
/// number of samples and with how much of the first bytes (before version 3.81: bits) belongs to the frame before.
pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let tags = names::id3v2(&mut r, want)?;
    let start = r.at();
    if &r.array::<4>()? != b"MAC " {
        bail!("not a Monkey's Audio file");
    }
    let version = r.le16()?;
    let (level, flags, channels, rate, bits, blocks, last, count, seeks, wav, tail);
    let (table, mut first);
    let (mut mask, mut sound) = (0, 0);
    if version >= 3980 {
        r.skip(2)?;
        let [descriptor, header, seek, head, low, high, end] = longs(&mut r)?;
        r.seek(start + u64::from(descriptor.max(52)))?;
        (level, flags) = (r.le16()?, r.le16()?);
        (blocks, last, count) = (r.le32()?, r.le32()?, r.le32()?);
        (bits, channels, rate) = (r.le16()?, r.le16()?, r.le32()?);
        (seeks, wav, tail) = (seek / 4, head, end);
        few(count)?;
        r.seek(start + u64::from(descriptor.max(52)) + u64::from(header.max(24)))?;
        first = r.at() + u64::from(seek) + u64::from(wav);
        sound = u64::from(high) << 32 | u64::from(low);
        table = r.bytes(4 * u64::from(seeks.min(count)))?;
        if channels > 2 {
            // The WAV file's header knows the speakers.
            r.seek(first - u64::from(wav))?;
            let b = r.bytes(u64::from(wav).min(1 << 16)).unwrap_or_default();
            let format = b.windows(4).position(|w| w == b"fmt ").and_then(|i| riff::format(b.get(i + 8..)?, false).ok());
            mask = format.filter(|f| f.channels == channels).map_or(0, |f| f.mask);
        }
    } else {
        if version < 3800 {
            bail!("Monkey's Audio {}.{:02} is too old", version / 1000, version / 10 % 100);
        }
        (level, flags) = (r.le16()?, r.le16()?);
        (channels, rate) = (r.le16()?, r.le32()?);
        [wav, tail, count, last] = longs(&mut r)?;
        if flags & PEAK != 0 {
            r.skip(4)?;
        }
        few(count)?;
        seeks = if flags & SEEKS != 0 { r.le32()? } else { count };
        if flags & NO_WAV_HEADER == 0 {
            r.skip(wav.into())?;
        }
        bits = if flags & EIGHT != 0 { 8 } else if flags & TWENTY_FOUR != 0 { 24 } else { 16 };
        blocks = match version {
            3950.. => 4 * 73_728,
            3900.. => 73_728,
            _ if level >= 4000 => 73_728,
            _ => 9216,
        };
        table = r.bytes(4 * u64::from(seeks.min(count)))?;
        first = r.at() + 4 * u64::from(seeks.saturating_sub(count));
    }
    if channels == 0 || channels > 64 || rate == 0 || rate > 1_536_000 || !matches!(bits, 8 | 16 | 24 | 32) || blocks == 0 || blocks > 1 << 24 {
        bail!("{channels} channels of {bits} bits at {rate} Hz");
    }
    if last > blocks || seeks < count {
        bail!("a damaged Monkey's Audio header");
    }
    // How many bits of a byte are the frame's before's, until version 3.80.
    let old = version < 3810;
    let mut odd = Vec::new();
    if old {
        r.seek(first)?;
        odd = r.bytes(count.into())?;
        first += u64::from(count);
    }
    let b = names::behind(&mut r, first, want)?;
    // The rest of the WAV file is behind it. Its length may be damaged, or that of the sound.
    let end = b.end.saturating_sub(tail.into()).max(Some(first.saturating_add(sound)).filter(|e| *e <= b.end).unwrap_or(first));
    // Its numbers have 32 bits, and larger files go round.
    let (mut starts, mut over) = (Vec::with_capacity(count as usize + 1), 0u64);
    for n in table.as_chunks::<4>().0 {
        let mut at = start + u64::from(u32::from_le_bytes(*n)) + over;
        if starts.last().is_some_and(|p| at + (1 << 31) < *p) && at + (1 << 32) <= end {
            over += 1 << 32;
            at += 1 << 32;
        }
        starts.push(at);
    }
    // The first one is known anyway.
    starts[0] = first;
    // In a damaged table some go back, or beyond the next one or the end. The frame before gets what is in doubt, as its decoder
    // knows itself where it ends.
    for i in 1..starts.len() {
        let (from, next) = (starts[i - 1], starts.get(i + 1).copied().unwrap_or(end));
        let fits = |at: u64| (from..=end).contains(&at);
        if !fits(starts[i]) || fits(next) && next < starts[i] {
            starts[i] = if fits(next) { next } else { from };
        }
    }
    starts.push(end);
    // Bytes of a sample. In a damaged table a packet may have the whole file, but a click after silence is very long in the Rice codes that
    // came before the range coder.
    let room = if version < 3900 { 1024 } else { 12 };
    let most = (u64::from(blocks) * u64::from(channels) * room + (1 << 16)).min(1 << 31) as u32;
    let places = (0..count as usize).map(|i| {
        let samples = if i + 1 == count as usize { last } else { blocks };
        // Words of 32 bits, counted from the first frame's start.
        let skip = ((starts[i] - first) & 3) as u32;
        let at = starts[i] - u64::from(skip);
        let len = starts[i + 1].saturating_sub(at);
        // The last one can't have more than there is.
        let len = if i + 1 == count as usize { len & !3 } else { len.next_multiple_of(4) };
        let mut len = len.min(u64::from(u32::MAX & !3)) as u32;
        let mut before = skip;
        if old {
            // This one ends in the word where the next one begins.
            if i + 1 < count as usize && odd[i + 1] != 0 {
                len = len.saturating_add(4);
            }
            before = 8 * skip + u32::from(odd[i]);
        }
        Place { at, len: len.min(most), head: [samples.to_le_bytes(), before.to_le_bytes()].concat() }
    });
    let places = places.collect();
    let mut own = b.ape.unwrap_or_default();
    own.add(tags);
    own.add(b.id3v1.unwrap_or_default());
    let extra = [version.to_le_bytes(), level.to_le_bytes(), flags.to_le_bytes()].concat();
    let params = Params { codec: Some(Codec::Ape), rate, channels, mask, bits: bits as u8, extra, ..Default::default() };
    let total = u64::from(count - 1) * u64::from(blocks) + u64::from(last);
    let mut file = Listed::open(r, params, List { places, frame: blocks, total, end }, want, own)?;
    if want == Want::Audio && (version > 3990 || channels > 2) {
        // Nothing but the checksums tells whether these are as the decoder takes them to be.
        let mut decoder = super::decoder(&file.info().streams[0].params)?;
        let (mut p, mut out, mut good) = (Packet::default(), Vec::new(), false);
        for _ in 0..3 {
            out.clear();
            good = good || file.read(&mut p)? && decoder.decode(&p.data, &mut out).is_ok();
        }
        if !good {
            bail!("Monkey's Audio {}.{:02} with {channels} channels: damaged, or of a kind that barfoo doesn't know", version / 1000, version / 10 % 100);
        }
        file.seek(0)?;
        file.damage();
    }
    Ok(Box::new(file))
}

/// Before anything is read by this number of frames.
fn few(count: u32) -> Result<()> {
    if count == 0 || count > MOST {
        bail!("a damaged Monkey's Audio header");
    }
    Ok(())
}

fn longs<const N: usize>(r: &mut Reader) -> Result<[u32; N]> {
    let mut v = [0; N];
    for v in &mut v {
        *v = r.le32()?;
    }
    Ok(v)
}
