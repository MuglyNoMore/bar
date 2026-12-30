//! Native DSD for the DLNA renderer, packaged as DSF on the fly. Nothing is converted to PCM.
//!
//! `Dsd51` presents a 3.0, 4.0 or 5.0 DSD64 file (DSF or DFF) as 5.1 by inserting silent
//! channels, because the renderer plays native multichannel DSD only as 5.1.
//! `DsfStream` does the same packaging for sources that come as SACD-style frames: SACD ISO
//! tracks and DST-compressed DFF files, with DST unpacked back to the original DSD bits, and for
//! DSD in WavPack, cut into frames of that size.

use crate::dsdbytes;
use crate::dsdfile::Reader;
use crate::sacd::At;
use anyhow::{bail, Result};
use std::io::Write;
use std::ops::Range;

const BLOCK: usize = 4096;
/// DSD idle pattern: equal ones and zeros, i.e. digital silence.
const SILENCE: u8 = 0x69;
const HEADER: usize = 92;

/// Where a source's channels go in a 5.1 DSF (FL FR C LFE LS RS), by their speakers; the other places
/// are filled with silence. None when one of them has no place there.
fn slots(chmap: &[i32]) -> Option<Vec<usize>> {
    let mut slots = Vec::new();
    for &id in chmap {
        let slot = match id {
            0..=3 => id as usize,
            4 | 9 => 4,
            5 | 10 => 5,
            _ => return None,
        };
        if slots.contains(&slot) {
            return None;
        }
        slots.push(slot);
    }
    Some(slots)
}

pub struct Dsd51 {
    reader: Reader,
    slots: Vec<usize>,
    /// The group that comes next without a seek.
    next: Option<u64>,
    header: Vec<u8>,
}

impl Dsd51 {
    /// Some only for uncompressed DSD64 with 3, 4 or 5 channels.
    pub fn open(path: &str) -> Result<Option<Self>> {
        let Some(reader) = Reader::open(path) else {
            // Tell a file that can't be read from one of another kind.
            crate::vfs::File::open(path)?;
            return Ok(None);
        };
        if reader.packed() || reader.rate as usize != FRAME * 75 || !(3..=5).contains(&reader.chmap.len()) {
            return Ok(None);
        }
        let Some(slots) = slots(&reader.chmap) else { return Ok(None) };
        let header = dsf_header(6, reader.len() * 8, reader.len().div_ceil(BLOCK as u64) * 6 * BLOCK as u64);
        Ok(Some(Dsd51 { reader, slots, next: None, header }))
    }

    pub fn len(&self) -> u64 {
        HEADER as u64 + self.reader.len().div_ceil(BLOCK as u64) * 6 * BLOCK as u64
    }

    /// One output group: six 4096-byte blocks in 5.1 order (FL FR C LFE LS RS).
    fn group(&mut self, index: u64, out: &mut [u8]) -> Result<()> {
        // Positions the source does not have stay silent, and so does what a short last group lacks.
        out.fill(SILENCE);
        if self.next.take() != Some(index) {
            self.reader.seek_to(index * BLOCK as u64)?;
        }
        let Some(data) = self.reader.read()? else { return Ok(()) };
        self.next = Some(index + 1);
        let layout = self.reader.layout;
        if layout.planar {
            for (plane, slot) in data.chunks_exact(data.len() / self.slots.len()).zip(&self.slots) {
                let block = &mut out[slot * BLOCK..][..plane.len()];
                block.copy_from_slice(plane);
                if !layout.lsb {
                    dsdbytes::reverse(block);
                }
            }
        } else {
            split(&data, &self.slots, out, 0);
        }
        Ok(())
    }

    /// Write bytes [start, end) of the synthesized 5.1 DSF.
    pub fn write_range(&mut self, start: u64, end: u64, out: &mut impl Write) -> Result<()> {
        let header = std::mem::take(&mut self.header);
        let done = write_dsf(&header, 6 * BLOCK, start, end, out, |g, buf| self.group(g, buf));
        self.header = header;
        done
    }
}

/// Puts interleaved bytes, the first sample in the highest bit, into the blocks of a DSF from byte `at` of
/// each on: a channel's into the one of its slot.
fn split(data: &[u8], slots: &[usize], out: &mut [u8], at: usize) {
    let ch = slots.len();
    for (c, slot) in slots.iter().enumerate() {
        dsdbytes::channel(data, ch, c, &mut out[slot * BLOCK + at..][..data.len() / ch]);
    }
}

/// Bytes per channel in one 1/75 s frame of DSD64.
const FRAME: usize = 4704;

/// Write bytes [start, end) of a DSF: its header, then groups of `size` bytes that `group` makes.
fn write_dsf(header: &[u8], size: usize, start: u64, end: u64, out: &mut impl Write, mut group: impl FnMut(u64, &mut [u8]) -> Result<()>) -> Result<()> {
    let mut pos = start;
    if pos < HEADER as u64 {
        let stop = end.min(HEADER as u64);
        out.write_all(&header[pos as usize..stop as usize])?;
        pos = stop;
    }
    let mut buf = vec![0u8; size];
    while pos < end {
        let rel = pos - HEADER as u64;
        group(rel / size as u64, &mut buf)?;
        let from = (rel % size as u64) as usize;
        let take = ((size - from) as u64).min(end - pos) as usize;
        out.write_all(&buf[from..from + take])?;
        pos += take as u64;
    }
    Ok(())
}

fn dsf_header(channels: u32, samples: u64, data_len: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER);
    h.extend_from_slice(b"DSD ");
    h.extend_from_slice(&28u64.to_le_bytes());
    h.extend_from_slice(&(HEADER as u64 + data_len).to_le_bytes());
    h.extend_from_slice(&0u64.to_le_bytes());
    h.extend_from_slice(b"fmt ");
    h.extend_from_slice(&52u64.to_le_bytes());
    // version, format (raw DSD), channel type (2 = stereo, 7 = 5.1), channels, rate, bits
    for v in [1u32, 0, if channels == 2 { 2 } else { 7 }, channels, 2_822_400, 1] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    h.extend_from_slice(&samples.to_le_bytes());
    h.extend_from_slice(&(BLOCK as u32).to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    h.extend_from_slice(b"data");
    h.extend_from_slice(&(12 + data_len).to_le_bytes());
    h
}

/// Where the frames come from.
enum Frames {
    Sacd { frames: crate::sacd::TrackFrames, dst: Option<crate::dst::DstFrames> },
    /// DST-compressed DFF. `next`: the frame that comes next without a seek.
    DffDst { reader: Reader, next: Option<u64>, dst: crate::dst::DstFrames },
    /// `held`: what is decoded from byte `at` of each channel on.
    WavPack { file: Box<crate::wavpack::Decoder>, held: Vec<u8>, at: u64 },
}

/// A frame as the source has it.
enum Stored {
    /// Whether some of it is damaged, and silent.
    Dsd(Vec<u8>, bool),
    Dst(Vec<u8>),
    /// Not one that can be read.
    Missing,
    /// The source has ended.
    End,
}

impl Frames {
    fn read(&mut self, index: u64) -> Result<Stored> {
        Ok(match self {
            Frames::Sacd { frames, dst } => match frames.frame_at(index as u32)? {
                At::Frame { data, .. } if dst.is_some() => Stored::Dst(data),
                At::Frame { data, cut } => Stored::Dsd(data, cut),
                At::Missing => Stored::Missing,
                At::End => Stored::End,
            },
            Frames::DffDst { reader, next, .. } => {
                if next.take() != Some(index) {
                    reader.seek_to(index * FRAME as u64)?;
                }
                let data = reader.read()?;
                *next = Some(index + 1);
                data.map_or(Stored::End, Stored::Dst)
            }
            Frames::WavPack { file, held, at } => {
                let ch = file.fmt.channels as usize;
                let (from, need) = (index * FRAME as u64, FRAME * ch);
                let have = *at + (held.len() / ch) as u64;
                if from < *at || from > have {
                    file.seek(from as f64 / file.fmt.rate as f64)?;
                    held.clear();
                } else {
                    held.drain(..(from - *at) as usize * ch);
                }
                *at = from;
                while held.len() < need && file.read()? {
                    held.extend_from_slice(&file.dsd);
                }
                // Each damaged part counts once, though its silence may be several frames, or begin in the next.
                Stored::Dsd(held[..need.min(held.len())].to_vec(), !file.damage().is_empty())
            }
        })
    }

    fn dst(&mut self) -> Option<&mut crate::dst::DstFrames> {
        match self {
            Frames::Sacd { dst, .. } => dst.as_mut(),
            Frames::DffDst { dst, .. } => Some(dst),
            Frames::WavPack { .. } => None,
        }
    }
}

/// Bytes per channel (on the area's timeline) a DSF of tracks `first`..=`last` covers: cut on
/// whole 4096-byte blocks, so it needs no padding and the next track's DSF starts where this
/// one ends. The area's last track is rounded up rather than down.
fn sacd_span(area: &crate::sacd::Area, first: &crate::sacd::SacdTrack, last: &crate::sacd::SacdTrack) -> (u64, u64) {
    let (start, end) = (first.start as u64 * FRAME as u64, (last.start + last.frames) as u64 * FRAME as u64);
    let final_track = area.tracks.iter().all(|t| t.start <= last.start);
    let from = start / BLOCK as u64 * BLOCK as u64;
    let to = if final_track { end.div_ceil(BLOCK as u64) } else { end / BLOCK as u64 } * BLOCK as u64;
    (from, to.max(from))
}

/// Where each SACD track from `first` to `last` starts in the DSF `open_span` makes of them,
/// in seconds.
pub fn span_offsets(path: &str, first: u32, last: u32) -> Result<Vec<(u32, f64)>> {
    let disc = crate::sacd::open_disc(path)?;
    let (area, track) = disc.locate(first)?;
    let (origin, _) = sacd_span(area, track, track);
    let mut out = Vec::new();
    for sub in first..=last {
        let (_, t) = disc.locate(sub)?;
        let (from, _) = sacd_span(area, t, t);
        // A damaged TOC can put a later track before the first: it has no place in the DSF.
        let Some(at) = from.checked_sub(origin) else { bail!("SACD track {sub} starts before track {first}") };
        out.push((sub, at as f64 * 8.0 / area.dsd_rate as f64));
    }
    Ok(out)
}

pub struct DsfStream {
    src: Frames,
    /// Channels in the source, and in the DSF we emit (3 to 5 become 6, the missing ones silent).
    in_ch: usize,
    out_ch: usize,
    /// Where this DSF's audio starts on the source's timeline, and how long it is, in bytes
    /// per channel. SACD tracks are cut on whole 4096-byte blocks of the area's timeline, so
    /// the DSF needs no padding and consecutive tracks join without a gap. A track's edges move
    /// by under one block (11.6 ms at DSD64); the area's last track is rounded up, not down.
    first: u64,
    total: u64,
    /// Where each of the source's channels goes.
    slots: Vec<usize>,
    header: Vec<u8>,
    /// The most recently fetched source frame: DSD bytes interleaved by channel, MSB first.
    cached: Option<(u64, Vec<u8>)>,
    /// Those after it that were unpacked along with it, the next first, and whether they are bad.
    ahead: std::collections::VecDeque<(Vec<u8>, bool)>,
    /// The source frames that belong to the tracks: the edges can lie a little outside.
    frames: Range<u64>,
    /// For the decode-problem log: the track's name there, and the source frames that could
    /// not be read or unpacked (sent as silence).
    label: String,
    bad: std::collections::BTreeSet<u64>,
}

impl Drop for DsfStream {
    fn drop(&mut self) {
        if let Some(first) = self.bad.first() {
            let n = self.bad.len();
            // Source frames are 1/75 s; where the first fell within this track.
            let at = (*first as f64 - (self.first / FRAME as u64) as f64).max(0.0) / 75.0;
            crate::errlog::report(
                &self.label,
                &format!(
                    "{n} DSD frame{} couldn't be read or unpacked and went to the amp as silence, the first at {}",
                    if n == 1 { "" } else { "s" },
                    crate::track::fmt_time(at)
                ),
            );
        }
    }
}

impl DsfStream {
    /// Some when the track can be sent as native DSD: an SACD ISO track, a DST-compressed
    /// DFF or DSD in WavPack, at DSD64, in stereo or with 3 to 6 channels.
    pub fn open(path: &str, subtrack: u32) -> Result<Option<Self>> {
        Self::open_span(path, subtrack, subtrack)
    }

    /// Like `open`, but one DSF running from SACD track `subtrack` through track `last` of the
    /// same area, for renderers that pause between DSD files.
    pub fn open_span(path: &str, subtrack: u32, last: u32) -> Result<Option<Self>> {
        let lower = path.to_ascii_lowercase();
        let mut frames = None;
        let (src, chmap, first, total) = if lower.ends_with(".iso") {
            let Ok(disc) = crate::sacd::open_disc(path) else { return Ok(None) };
            let (area, track) = disc.locate(subtrack)?;
            if area.dsd_rate != 2_822_400 {
                return Ok(None);
            }
            let ch = area.channels as usize;
            let dst = area.dst.then(|| crate::dst::DstFrames::new(ch, FRAME));
            let last = disc.locate(last).map(|l| l.1).unwrap_or(track);
            let (from, to) = sacd_span(area, track, last);
            frames = Some(track.start as u64..(last.start + last.frames) as u64);
            let Some(order) = crate::sacd::speakers(area.channels) else { return Ok(None) };
            (Frames::Sacd { frames: crate::sacd::TrackFrames::new(path, area, track)?, dst }, order.to_vec(), from, to.saturating_sub(from))
        } else if lower.ends_with(".dff") {
            let Some(mut reader) = Reader::open(path) else {
                crate::vfs::File::open(path)?;
                return Ok(None);
            };
            if !reader.packed() || reader.rate as usize != FRAME * 75 {
                return Ok(None);
            }
            // As many as there are: the DSF's length can't change later.
            reader.count()?;
            let (dst, chmap, total) = (crate::dst::DstFrames::new(reader.chmap.len(), FRAME), reader.chmap.clone(), reader.len());
            (Frames::DffDst { reader, next: None, dst }, chmap, 0, total)
        } else if lower.ends_with(".wv") {
            let Some(file) = crate::wavpack::Decoder::open(path)?.filter(|w| w.is_dsd && w.fmt.rate * 8 == 2_822_400) else { return Ok(None) };
            let (Some(total), chmap) = (file.frames(), file.fmt.chmap.clone()) else { return Ok(None) };
            (Frames::WavPack { file: Box::new(file), held: Vec::new(), at: 0 }, chmap, 0, total)
        } else {
            return Ok(None);
        };
        let in_ch = chmap.len();
        // Channels that are what the DSF would say they are.
        let Some(slots) = slots(&chmap) else { return Ok(None) };
        let out_ch = match in_ch {
            2 if slots == [0, 1] => 2,
            3..=6 => 6,
            _ => return Ok(None),
        };
        if total == 0 {
            return Ok(None);
        }
        let groups = total.div_ceil(BLOCK as u64);
        let header = dsf_header(out_ch as u32, total * 8, groups * (out_ch * BLOCK) as u64);
        let frames = frames.unwrap_or(0..total.div_ceil(FRAME as u64));
        Ok(Some(DsfStream { src, in_ch, out_ch, first, total, slots, header, cached: None, ahead: Default::default(), frames, label: crate::errlog::source(path, subtrack), bad: Default::default() }))
    }

    /// Use this many threads for unpacking.
    pub fn spread(&mut self, threads: usize) {
        match &mut self.src {
            Frames::WavPack { file, .. } => file.spread(threads),
            src => {
                if let Some(dst) = src.dst() {
                    dst.spread(threads);
                }
            }
        }
    }

    /// Channels in the source, and in the DSF (3 to 5 become 5.1, the missing ones silent).
    pub fn channels(&self) -> (usize, usize) {
        (self.in_ch, self.out_ch)
    }

    pub fn len(&self) -> u64 {
        HEADER as u64 + self.total.div_ceil(BLOCK as u64) * (self.out_ch * BLOCK) as u64
    }

    /// Source frame `index` as plain DSD (an SACD area's timecode, or another file's frame number);
    /// silence for one that is damaged. An error reading the source ends the stream.
    fn fetch(&mut self, index: u64) -> Result<()> {
        if self.cached.as_ref().is_some_and(|c| c.0 == index) {
            return Ok(());
        }
        let silence = |ch: usize| vec![SILENCE; FRAME * ch];
        // The last group goes on past the end of an area's last track.
        if index >= self.frames.end {
            self.cached = Some((index, silence(self.in_ch)));
            return Ok(());
        }
        let follows = self.cached.as_ref().is_some_and(|c| c.0 + 1 == index);
        if !follows {
            self.ahead.clear();
        }
        if self.ahead.is_empty() {
            // Several at once is faster, but only when they are all going to be wanted.
            let last = (self.first + self.total).div_ceil(FRAME as u64).min(self.frames.end);
            let count = if follows { self.src.dst().map_or(1, |d| d.at_once() as u64) } else { 1 };
            let mut stored = vec![self.src.read(index)?];
            for next in index + 1..(index + count).min(last) {
                let Ok(frame) = self.src.read(next) else { break };
                stored.push(frame);
            }
            let packed: Vec<&[u8]> = stored.iter().filter_map(|s| if let Stored::Dst(data) = s { Some(&data[..]) } else { None }).collect();
            let mut unpacked = self.src.dst().map(|d| d.decode(&packed)).unwrap_or_default().into_iter();
            for (at, frame) in (index..).zip(stored) {
                self.ahead.push_back(match frame {
                    Stored::Dst(_) => match unpacked.next() {
                        Some(Ok(dsd)) => (dsd, false),
                        _ => (silence(self.in_ch), true),
                    },
                    Stored::Dsd(mut dsd, bad) => {
                        dsd.resize(FRAME * self.in_ch, SILENCE);
                        (dsd, bad)
                    }
                    Stored::Missing => (silence(self.in_ch), true),
                    // Some discs count one frame more than they have.
                    Stored::End => (silence(self.in_ch), at + 1 < self.frames.end),
                });
            }
        }
        let Some((dsd, bad)) = self.ahead.pop_front() else { bail!("no DSD") };
        if bad && self.frames.contains(&index) {
            self.bad.insert(index);
        }
        self.cached = Some((index, dsd));
        Ok(())
    }

    /// One output group: `out_ch` blocks of 4096 bytes, LSB first.
    fn group(&mut self, g: u64, out: &mut [u8]) -> Result<()> {
        out.fill(SILENCE);
        let total = self.total;
        let in_ch = self.in_ch;
        let mut pos = g * BLOCK as u64;
        let end = (pos + BLOCK as u64).min(total);
        while pos < end {
            let src = self.first + pos;
            let (frame, off) = (src / FRAME as u64, (src % FRAME as u64) as usize);
            self.fetch(frame)?;
            let dsd = &self.cached.as_ref().unwrap().1;
            let n = (FRAME - off).min((end - pos) as usize);
            let at = (pos - g * BLOCK as u64) as usize;
            split(&dsd[off * in_ch..(off + n) * in_ch], &self.slots, out, at);
            pos += n as u64;
        }
        Ok(())
    }

    /// Write bytes [start, end) of the synthesized DSF.
    pub fn write_range(&mut self, start: u64, end: u64, out: &mut impl Write) -> Result<()> {
        let header = std::mem::take(&mut self.header);
        let done = write_dsf(&header, self.out_ch * BLOCK, start, end, out, |g, buf| self.group(g, buf));
        self.header = header;
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Temp;

    /// A chunk size that takes `12 + size` round to 0.
    const WRAPS: u64 = u64::MAX - 11;

    fn le64(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
    }

    /// A DFF chunk with `size` in its size field, whatever the length of `body`.
    fn sized(id: &[u8; 4], size: u64, body: &[u8]) -> Vec<u8> {
        [&id[..], &size.to_be_bytes(), body].concat()
    }

    /// A DFF chunk, padded to an even length.
    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = sized(id, body.len() as u64, body);
        if body.len() % 2 == 1 {
            c.push(0);
        }
        c
    }

    /// The names of so many channels' speakers.
    fn speakers(channels: usize) -> Vec<[u8; 4]> {
        match channels {
            2 => vec![*b"SLFT", *b"SRGT"],
            3 => vec![*b"MLFT", *b"MRGT", *b"C   "],
            n => vec![*b"C   "; n],
        }
    }

    /// The body of a DSD64 PROP chunk with `channels` and compression `cmpr`, then `extra`.
    fn prop_body(channels: u16, cmpr: &[u8; 4], extra: &[u8]) -> Vec<u8> {
        let ids: Vec<u8> = speakers(channels as usize).concat();
        [
            &b"SND "[..],
            &chunk(b"FS  ", &2_822_400u32.to_be_bytes()),
            &chunk(b"CHNL", &[&channels.to_be_bytes()[..], &ids].concat()),
            &chunk(b"CMPR", &[&cmpr[..], b"\x0bunspecified"].concat()),
            extra,
        ]
        .concat()
    }

    fn prop(channels: u16, cmpr: &[u8; 4]) -> Vec<u8> {
        chunk(b"PROP", &prop_body(channels, cmpr, &[]))
    }

    /// A DFF holding FVER and then `chunks`.
    fn dff(chunks: &[Vec<u8>]) -> Vec<u8> {
        let body = [b"DSD ".to_vec(), chunk(b"FVER", &[1, 5, 0, 0]), chunks.concat()].concat();
        sized(b"FRM8", body.len() as u64, &body)
    }

    /// The byte channel `c` of the test audio is made of.
    fn byte(c: usize) -> u8 {
        0x11 * (c as u8 + 1)
    }

    /// `frames` bytes of each of `channels`, interleaved as in a DFF.
    fn interleaved(channels: usize, frames: usize) -> Vec<u8> {
        (0..frames * channels).map(|i| byte(i % channels)).collect()
    }

    /// The body of a stereo DST chunk: one frame, stored as plain DSD, then `extra`.
    fn dst_body(extra: &[u8]) -> Vec<u8> {
        let frame = [&[0u8][..], &interleaved(2, FRAME)].concat();
        [chunk(b"FRTE", &[0, 0, 0, 1, 0, 75]), chunk(b"DSTF", &frame), extra.to_vec()].concat()
    }

    /// The audio of a stereo DSF made of one frame whose bytes in channel `c` are `b(c)`.
    fn stereo_dsf(b: impl Fn(usize) -> u8) -> Vec<u8> {
        let mut want = Vec::new();
        for n in [BLOCK, FRAME - BLOCK] {
            for c in 0..2 {
                want.extend(vec![b(c).reverse_bits(); n]);
                want.extend(vec![SILENCE; BLOCK - n]);
            }
        }
        want
    }

    /// The stereo DST DFF at `path` goes out as a DSF of its one frame.
    fn check_stereo(path: &str) {
        let mut s = DsfStream::open(path, 0).unwrap().expect("sent as DSD");
        assert_eq!((s.channels(), s.len()), ((2, 2), HEADER as u64 + 4 * BLOCK as u64));
        let mut out = Vec::new();
        s.write_range(0, s.len(), &mut out).unwrap();
        assert!(out[HEADER..] == stereo_dsf(byte)[..], "the frame's audio");
    }

    #[test]
    fn dsd_in_wavpack_goes_out_as_it_is() {
        for (layout, len) in [(&[0, 1][..], 100_001), (&[0, 1, 2, 4, 5], 60_000)] {
            let ch = layout.len();
            let data: Vec<u8> = (0..len * ch as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
            let file = Temp::new(&format!("dsd-{ch}.wv"), b"");
            let mask = layout.iter().fold(0, |m, i| m | 1 << i);
            let mut e = crate::wavpack::DsdEncoder::new(std::fs::File::create(&file.0).unwrap(), layout, mask, 352_800, false).unwrap();
            e.write(&data).unwrap();
            e.finish().unwrap();
            let mut s = DsfStream::open(&file.path(), 0).unwrap().expect("sent as DSD");
            let out_ch = if ch == 2 { 2 } else { 6 };
            assert_eq!(s.channels(), (ch, out_ch));
            let mut want = s.header.clone();
            let slot: &[usize] = if ch == 2 { &[0, 1] } else { &[0, 1, 2, 4, 5] };
            for group in data.chunks(BLOCK * ch) {
                let mut blocks = vec![SILENCE; BLOCK * out_ch];
                for (i, b) in group.iter().enumerate() {
                    blocks[slot[i % ch] * BLOCK + i / ch] = b.reverse_bits();
                }
                want.extend(blocks);
            }
            assert_eq!(s.len(), want.len() as u64);
            // All of it, then parts, back and forth.
            for (from, to) in [(0, want.len()), (150_000, 160_000), (5_000, 50_001), (50, 200), (want.len() - 9_000, want.len())] {
                let mut out = Vec::new();
                s.write_range(from as u64, to as u64, &mut out).unwrap();
                assert!(out == want[from..to], "{ch} channels, {from}..{to}");
            }
        }
    }

    #[test]
    fn dsd51_dff_chunk_running_past_the_end_ends_the_walk() {
        let f = Temp::new("chunk.dff", &dff(&[prop(3, b"DSD "), sized(b"COMT", WRAPS, &[]), chunk(b"DSD ", &interleaved(3, 100))]));
        assert!(matches!(Dsd51::open(&f.path()), Ok(None)));
    }

    #[test]
    fn dsd51_dff_property_running_past_the_end_ends_the_walk() {
        let props = chunk(b"PROP", &prop_body(3, b"DSD ", &sized(b"ABSS", WRAPS, &[])));
        let f = Temp::new("property.dff", &dff(&[props, chunk(b"DSD ", &interleaved(3, 100))]));
        let d = Dsd51::open(&f.path()).unwrap().expect("3.0 DSD");
        assert_eq!((d.reader.len(), d.len()), (100, HEADER as u64 + 6 * BLOCK as u64));
    }

    #[test]
    fn dsd51_dff_prop_running_past_the_end() {
        let props = sized(b"PROP", WRAPS, &prop_body(3, b"DSD ", &[]));
        let f = Temp::new("prop.dff", &dff(&[props, chunk(b"DSD ", &interleaved(3, 100))]));
        assert!(matches!(Dsd51::open(&f.path()), Ok(None)));
    }

    /// A DSD chunk longer than the file: the audio is what the file holds.
    #[test]
    fn dsd51_dff_audio_is_what_the_file_holds() {
        let f = Temp::new("long.dff", &dff(&[prop(3, b"DSD "), sized(b"DSD ", u64::MAX, &interleaved(3, 100))]));
        let mut d = Dsd51::open(&f.path()).unwrap().expect("3.0 DSD");
        assert_eq!(d.len(), HEADER as u64 + 6 * BLOCK as u64);
        let mut out = Vec::new();
        d.write_range(0, d.len(), &mut out).unwrap();
        assert_eq!(le64(&out, 64), 800, "samples");
        let mut want = Vec::new();
        for slot in 0..6 {
            let n = if slot < 3 { 100 } else { 0 };
            want.extend(vec![byte(slot).reverse_bits(); n]);
            want.extend(vec![SILENCE; BLOCK - n]);
        }
        assert!(out[HEADER..] == want[..], "the audio, then silence");
    }

    /// A DSF data chunk longer than the file: the audio is what the file holds.
    #[test]
    fn dsd51_dsf_audio_is_what_the_file_holds() {
        let data: Vec<u8> = (0..3).flat_map(|c| vec![byte(c); BLOCK]).collect();
        let mut dsf = b"DSD ".to_vec();
        for v in [28, 92 + data.len() as u64, 0] {
            dsf.extend(v.to_le_bytes());
        }
        dsf.extend(b"fmt ");
        dsf.extend(52u64.to_le_bytes());
        for v in [1u32, 0, 3, 3, 2_822_400, 1] {
            dsf.extend(v.to_le_bytes());
        }
        dsf.extend(u64::MAX.to_le_bytes()); // samples
        dsf.extend((BLOCK as u32).to_le_bytes());
        dsf.extend(0u32.to_le_bytes());
        dsf.extend(b"data");
        dsf.extend(u64::MAX.to_le_bytes());
        dsf.extend(&data);
        let f = Temp::new("long.dsf", &dsf);
        let mut d = Dsd51::open(&f.path()).unwrap().expect("3.0 DSD");
        assert_eq!(d.len(), HEADER as u64 + 6 * BLOCK as u64);
        let mut out = Vec::new();
        d.write_range(0, d.len(), &mut out).unwrap();
        assert_eq!(le64(&out, 64), 8 * BLOCK as u64, "samples");
        let want: Vec<u8> = [byte(0), byte(1), byte(2), SILENCE, SILENCE, SILENCE].iter().flat_map(|b| vec![*b; BLOCK]).collect();
        assert!(out[HEADER..] == want[..], "the three channels, then silence");
    }

    #[test]
    fn dst_dff_chunk_running_past_the_end_ends_the_walk() {
        let f = Temp::new("comt.dff", &dff(&[prop(2, b"DST "), chunk(b"DST ", &dst_body(&[])), sized(b"COMT", WRAPS, &[])]));
        check_stereo(&f.path());
    }

    #[test]
    fn dst_dff_property_running_past_the_end_ends_the_walk() {
        let props = chunk(b"PROP", &prop_body(2, b"DST ", &sized(b"ABSS", WRAPS, &[])));
        let f = Temp::new("dstprop.dff", &dff(&[props, chunk(b"DST ", &dst_body(&[]))]));
        check_stereo(&f.path());
    }

    #[test]
    fn dst_dff_frame_running_past_the_end_ends_the_walk() {
        let f = Temp::new("frame.dff", &dff(&[prop(2, b"DST "), chunk(b"DST ", &dst_body(&sized(b"DSTF", WRAPS, &[])))]));
        check_stereo(&f.path());
    }

    #[test]
    fn dst_dff_chunk_longer_than_the_file() {
        let f = Temp::new("dstlong.dff", &dff(&[prop(2, b"DST "), sized(b"DST ", u64::MAX, &dst_body(&[]))]));
        check_stereo(&f.path());
    }

    /// An index chunk longer than the file is left unread: the frames are walked instead.
    #[test]
    fn dst_dff_index_running_past_the_end_is_not_read() {
        let f = Temp::new("dsti.dff", &dff(&[prop(2, b"DST "), chunk(b"DST ", &dst_body(&[])), sized(b"DSTI", 1 << 40, &[])]));
        check_stereo(&f.path());
    }

    #[test]
    fn dst_dff_frame_too_long_to_read_goes_out_as_silence() {
        let body = [chunk(b"FRTE", &[0, 0, 0, 1, 0, 75]), chunk(b"DSTF", &vec![0; (1 << 20) + 2])].concat();
        let f = Temp::new("dstlength.dff", &dff(&[prop(2, b"DST "), chunk(b"DST ", &body)]));
        let mut s = DsfStream::open(&f.path(), 0).unwrap().expect("sent as DSD");
        let mut out = Vec::new();
        s.write_range(0, s.len(), &mut out).unwrap();
        // Taken, so that dropping the stream doesn't report it.
        let bad = std::mem::take(&mut s.bad);
        assert_eq!(bad.into_iter().collect::<Vec<_>>(), [0]);
        assert!(out[HEADER..] == stereo_dsf(|_| SILENCE)[..], "silence");
    }

    /// An index that is wrong plays as one that is right, and as none.
    #[test]
    fn dst_dff_with_a_wrong_index() {
        const COUNT: usize = 40;
        let packed: Vec<Vec<u8>> = crate::dst::made::frames(2, COUNT);
        let body = [chunk(b"FRTE", &[0, 0, 0, COUNT as u8, 0, 75]), packed.iter().flat_map(|f| chunk(b"DSTF", f)).collect()].concat();
        let parts = [prop(2, b"DST "), chunk(b"DST ", &body)];
        let plain = dff(&parts);
        let right: Vec<u64> = plain.windows(4).enumerate().filter(|(_, w)| w == b"DSTF").map(|(i, _)| i as u64 + 12).collect();
        assert_eq!(right.len(), COUNT);
        let index = |at: &dyn Fn(usize) -> u64, n: usize| {
            let table: Vec<u8> = (0..n).flat_map(|i| [&at(i).to_be_bytes()[..], &(packed[i].len() as u32).to_be_bytes()].concat()).collect();
            dff(&[parts[0].clone(), parts[1].clone(), chunk(b"DSTI", &table)])
        };
        let read = |name: &str, bytes: &[u8]| {
            let f = Temp::new(name, bytes);
            // From the start, and beginning in the middle, where the index is used.
            let mut all = Vec::new();
            for from in [0, HEADER as u64 + 200_000] {
                let mut s = DsfStream::open(&f.path(), 0).unwrap().expect("sent as DSD");
                let mut out = Vec::new();
                s.write_range(from, s.len(), &mut out).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(std::mem::take(&mut s.bad).len(), 1, "{name}");
                all.push(out);
            }
            assert!(all[0][HEADER + 200_000..] == all[1], "{name}");
            all.swap_remove(0)
        };
        let want = read("index-none.dff", &plain);
        assert_eq!(want.len() as u64, HEADER as u64 + (COUNT * FRAME).div_ceil(BLOCK) as u64 * 2 * BLOCK as u64);
        for (name, bytes) in [
            ("right", index(&|i| right[i], COUNT)),
            ("start", index(&|_| 100, COUNT)),
            ("late", index(&|i| right[i] + 4, COUNT)),
            ("huge", index(&|_| u64::MAX, COUNT)),
            ("one", index(&|i| if i == 24 { 1 << 40 } else { right[i] }, COUNT)),
            ("half", index(&|i| right[i], COUNT / 2)),
        ] {
            assert!(read(&format!("index-{name}.dff"), &bytes) == want, "{name}");
        }
    }

    /// Four channels go where the file says they belong.
    #[test]
    fn dsd51_puts_four_channels_in_their_places() {
        let data = interleaved(4, 5000);
        let mut files = Vec::new();
        for (kind, slots) in [(4, [0, 1, 4, 5]), (5, [0, 1, 2, 3])] {
            files.push((slots, "dsf", crate::dsdfile::made::dsf(kind, 4, 5000 * 8, &crate::dsdfile::made::blocks(&data, 4))));
        }
        for (ids, slots) in [([b"MLFT", b"MRGT", b"LS  ", b"RS  "], [0, 1, 4, 5]), ([b"MLFT", b"MRGT", b"C   ", b"LFE "], [0, 1, 2, 3]), ([b"C   ", b"MLFT", b"MRGT", b"RS  "], [2, 0, 1, 5])] {
            files.push((slots, "dff", crate::dsdfile::made::dff(&[crate::dsdfile::made::prop(&ids, b"DSD "), chunk(b"DSD ", &data)])));
        }
        for (slots, ext, bytes) in files {
            let f = Temp::new(&format!("quad.{ext}"), &bytes);
            let mut d = Dsd51::open(&f.path()).unwrap().expect("4.0 DSD");
            let mut out = Vec::new();
            d.write_range(HEADER as u64, d.len(), &mut out).unwrap();
            for (i, block) in out.chunks(BLOCK).enumerate() {
                let n = [BLOCK, 5000 - BLOCK][i / 6];
                let want = slots.iter().position(|s| *s == i % 6).map_or(SILENCE, |c| byte(c).reverse_bits());
                assert!(block[..n].iter().all(|b| *b == want) && block[n..].iter().all(|b| *b == SILENCE), "{ext} {slots:?}: block {i}");
            }
        }
        // Two channels for one place.
        let f = Temp::new("twice.dff", &crate::dsdfile::made::dff(&[crate::dsdfile::made::prop(&[b"MLFT", b"MRGT", b"C   ", b"XXXX"], b"DSD "), chunk(b"DSD ", &data)]));
        assert!(Dsd51::open(&f.path()).unwrap().is_none());
    }

    /// The last track's DSF goes on to a whole block after the disc's last frame. That isn't damage.
    #[test]
    fn sacd_ends_without_damage() {
        use crate::sacd::made::{noise, stereo, wipe, EACH};
        let frames: Vec<_> = (0..750).map(|t| (t, noise(t))).collect();
        let sound: Vec<u8> = frames.iter().flat_map(|f| f.1.clone()).collect();
        for lost in [None, Some(400)] {
            let mut img = stereo(&[(0, 750)], &frames);
            let mut sound = sound.clone();
            if let Some(i) = lost {
                wipe(&mut img, i, 0..EACH);
                sound[i * 2 * FRAME..(i + 1) * 2 * FRAME].fill(SILENCE);
            }
            sound.resize((750 * FRAME).next_multiple_of(BLOCK) * 2, SILENCE);
            let f = Temp::new("end.iso", &img);
            let mut s = DsfStream::open(&f.path(), 1).unwrap().expect("sent as DSD");
            let mut out = Vec::new();
            s.write_range(HEADER as u64, s.len(), &mut out).unwrap();
            assert_eq!(std::mem::take(&mut s.bad).into_iter().collect::<Vec<_>>(), lost.map(|i| i as u64).into_iter().collect::<Vec<_>>());
            assert_eq!(out.len(), sound.len());
            let same = out.chunks(2 * BLOCK).zip(sound.chunks(2 * BLOCK)).all(|(o, s)| (0..2 * BLOCK).all(|i| o[i % 2 * BLOCK + i / 2] == s[i].reverse_bits()));
            assert!(same, "{lost:?}");
        }
    }

    /// A damaged block of WavPack is silence of its length, and nothing after it moves.
    #[test]
    fn damaged_wavpack_keeps_its_time() {
        const N: usize = 200_000;
        let data = crate::dsdfile::made::noise(2 * N);
        let file = Temp::new("damaged.wv", b"");
        let mut e = crate::wavpack::DsdEncoder::new(std::fs::File::create(&file.0).unwrap(), &[0, 1], 3, 352_800, false).unwrap();
        e.write(&data).unwrap();
        e.finish().unwrap();
        let mut bytes = std::fs::read(&file.0).unwrap();
        // Where the third block is, and what it covers.
        let (mut at, mut from) = (0, 0);
        let len = |b: &[u8], at: usize| u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize + 8;
        let samples = |b: &[u8], at: usize| u32::from_le_bytes(b[at + 20..at + 24].try_into().unwrap()) as usize;
        for _ in 0..2 {
            from += samples(&bytes, at);
            at += len(&bytes, at);
        }
        let to = from + samples(&bytes, at);
        assert!(from > 0 && to < N);
        let middle = at + len(&bytes, at) / 2;
        bytes[middle] ^= 0x10;
        std::fs::write(&file.0, &bytes).unwrap();
        for start in [0, from as u64 / BLOCK as u64 + 1, to as u64 / BLOCK as u64 + 2] {
            let mut s = DsfStream::open(&file.path(), 0).unwrap().expect("sent as DSD");
            let mut out = Vec::new();
            s.write_range(HEADER as u64 + start * 2 * BLOCK as u64, s.len(), &mut out).unwrap();
            let bad = std::mem::take(&mut s.bad);
            assert_eq!(bad.len(), (start as usize * BLOCK < to) as usize, "from group {start}: {bad:?}");
            for (g, group) in out.chunks(2 * BLOCK).enumerate() {
                for i in 0..2 * BLOCK {
                    let n = (g + start as usize) * BLOCK + i / 2;
                    let want = match n {
                        n if n >= N => SILENCE,
                        n if (from..to).contains(&n) => SILENCE.reverse_bits(),
                        n => data[2 * n + i % 2].reverse_bits(),
                    };
                    assert_eq!(group[i % 2 * BLOCK + i / 2], want, "from group {start}: byte {n}");
                }
            }
        }
    }

    /// Frames are unpacked several at a time when they are read in order. What goes out is each
    /// frame as it unpacks by itself, wherever the reading starts and stops.
    #[test]
    fn dst_dff_read_in_order_and_out_of_it() {
        const COUNT: usize = 30;
        let packed = crate::dst::made::frames(2, COUNT);
        let body = [chunk(b"FRTE", &[0; 6]), packed.iter().flat_map(|f| chunk(b"DSTF", f)).collect()].concat();
        let f = Temp::new("order.dff", &dff(&[prop(2, b"DST "), chunk(b"DST ", &body)]));
        let mut one = crate::dst::DstDecoder::new(2, FRAME);
        let mut bad = Vec::new();
        let dsd: Vec<u8> = packed.iter().enumerate().flat_map(|(nr, frame)| {
            let mut dsd = vec![SILENCE; one.frame_bytes()];
            if one.decode(frame, &mut dsd).is_err() {
                dsd.fill(SILENCE);
                bad.push(nr as u64);
            }
            dsd
        }).collect();
        assert_eq!(bad, [COUNT as u64 / 2]);
        let mut want = Vec::new();
        for block in dsd.chunks(2 * BLOCK) {
            for c in 0..2 {
                want.extend(block.iter().skip(c).step_by(2).map(|b| b.reverse_bits()));
                want.extend(vec![SILENCE; BLOCK - block.len() / 2]);
            }
        }
        let open = |threads: usize| {
            let mut s = DsfStream::open(&f.path(), 0).unwrap().expect("sent as DSD");
            s.spread(threads);
            s
        };
        for threads in [1, 4] {
            let mut s = open(threads);
            let mut out = Vec::new();
            s.write_range(0, s.len(), &mut out).unwrap();
            assert!(out[HEADER..] == want[..], "in order");
            assert_eq!(std::mem::take(&mut s.bad).into_iter().collect::<Vec<_>>(), bad);
            // One stream asked for pieces from all over.
            let mut s = open(threads);
            for (start, len) in [(100_000, 50_000), (150_000, 60_000), (20_000, 90_000), (250_000, 40_000), (0, 200_000)] {
                let (start, end) = (start as u64, (start + len).min(want.len()) as u64);
                let mut out = Vec::new();
                s.write_range(HEADER as u64 + start, HEADER as u64 + end, &mut out).unwrap();
                assert!(out == want[start as usize..end as usize], "from {start}");
            }
            s.bad.clear();
        }
    }

    #[test]
    fn dst_dff_with_seven_channels_is_not_sent_as_dsd() {
        let f = Temp::new("seven.dff", &dff(&[prop(7, b"DST "), chunk(b"DST ", &dst_body(&[]))]));
        assert!(matches!(DsfStream::open(&f.path(), 0), Ok(None)));
    }

    /// An SACD image with a stereo area of DSD64 whose tracks start at `starts` (minutes,
    /// seconds, frames) and last 10 s.
    fn sacd_iso(starts: &[[u8; 3]]) -> Vec<u8> {
        const LSN: usize = 2048;
        let mut iso = vec![0u8; 523 * LSN];
        let toc = &mut iso[510 * LSN..];
        toc[..8].copy_from_slice(b"SACDMTOC");
        // The stereo area's TOC: 3 sectors from 520.
        toc[64..68].copy_from_slice(&520u32.to_be_bytes());
        toc[84..86].copy_from_slice(&3u16.to_be_bytes());
        let area = &mut iso[520 * LSN..];
        area[..8].copy_from_slice(b"TWOCHTOC");
        area[10..12].copy_from_slice(&3u16.to_be_bytes());
        area[21] = 2; // plain DSD
        area[32] = 2; // channels
        area[69] = starts.len() as u8;
        iso[521 * LSN..][..8].copy_from_slice(b"SACDTRL1");
        let times = &mut iso[522 * LSN..];
        times[..8].copy_from_slice(b"SACDTRL2");
        for (i, start) in starts.iter().enumerate() {
            times[8 + 4 * i..11 + 4 * i].copy_from_slice(start);
            times[1028 + 4 * i + 1] = 10;
        }
        iso
    }

    #[test]
    fn span_offsets_of_a_track_before_the_first() {
        let good = Temp::new("good.iso", &sacd_iso(&[[0, 2, 0], [0, 10, 0]]));
        let o = span_offsets(&good.path(), 1, 2).unwrap();
        assert!(o.len() == 2 && o[0] == (1, 0.0) && o[1].0 == 2 && (o[1].1 - 8.0).abs() < 0.01, "{o:?}");
        // A damaged TOC that puts the second track before the first.
        let bad = Temp::new("bad.iso", &sacd_iso(&[[0, 10, 0], [0, 2, 0]]));
        let e = span_offsets(&bad.path(), 1, 2).unwrap_err();
        assert!(e.to_string().contains("starts before"), "{e}");
    }
}
