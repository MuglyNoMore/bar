//! MP3 files: an ID3v2.4 tag, an Info or Xing frame with LAME's tag, the frames. The tag is after the description of its author
//! (gabriel.mp3-tech.org/mp3infotag.html).

use super::{Begin, Out};
use crate::crc::crc16;
use crate::demux::frames::mpeg::Header;
use anyhow::{Context, Result};
use std::io::SeekFrom;

/// What a decoder adds in front of what LAME did: 528 samples and one.
const DECODER: u32 = 529;
/// Places kept for the seek table: enough for its hundred to be right to a quarter of one.
const PLACES: usize = 800;

pub struct Writer<W> {
    to: W,
    /// The Info frame, once a frame has shown what it must look like; where it is in the file, and its header's place in it.
    info: Vec<u8>,
    at: u64,
    x: usize,
    priming: u32,
    vbr: bool,
    encoder: [u8; 9],
    frames: u64,
    /// Samples in a frame.
    each: u32,
    bytes: u64,
    crc: u16,
    /// Where every `step`th frame begins, counted from the first one.
    places: Vec<u64>,
    step: u64,
}

impl<W: Out> Writer<W> {
    pub fn new(mut to: W, b: &Begin) -> Result<Self> {
        to.write_all(&crate::tags::new_id3v2(b.tags, b.pictures)?)?;
        let at = to.stream_position()?;
        let mut encoder = [0; 9];
        encoder.iter_mut().zip(b.encoder.bytes()).for_each(|(to, c)| *to = c);
        Ok(Writer { to, info: Vec::new(), at, x: 0, priming: b.priming, vbr: b.vbr, encoder, frames: 0, each: b.frame, bytes: 0, crc: 0, places: Vec::new(), step: 1 })
    }

    /// One frame, as the encoder gives it.
    pub fn write(&mut self, frame: &[u8]) -> Result<()> {
        if self.info.is_empty() {
            let h = self.begin(frame).context("the encoder gave no MP3 frame")?;
            self.each = h.samples;
            // Its place: what is in it is only known at the end.
            self.to.write_all(&self.info)?;
        }
        if self.frames % self.step == 0 {
            if self.places.len() == PLACES {
                let mut n = 0;
                self.places.retain(|_| {
                    n += 1;
                    n % 2 == 1
                });
                self.step *= 2;
            }
            // Of the step just doubled this is the next one, as `PLACES` is even.
            self.places.push(self.bytes);
        }
        self.frames += 1;
        self.bytes += frame.len() as u64;
        self.crc = crc16(self.crc, frame);
        self.to.write_all(frame)?;
        Ok(())
    }

    /// An Info frame like the first one, without its CRC and padding, in a bitrate that has room for all that goes in: the file's
    /// own if it has one, else the lowest.
    fn begin(&mut self, first: &[u8]) -> Option<Header> {
        let first = first.first_chunk::<4>()?;
        for rate in if self.vbr { 1 } else { first[2] >> 4 }..15 {
            let head = [first[0], first[1] | 1, rate << 4 | first[2] & 0x0d, first[3]];
            let h = Header::parse(&head).filter(|h| h.layer == 3)?;
            self.x = h.xing();
            if h.len >= self.x + 156 {
                self.info = vec![0; h.len];
                self.info[..4].copy_from_slice(&head);
                return Some(h);
            }
        }
        None
    }

    /// `samples` of each channel were given to the encoder. Fills in what is only known now, and gives the file back.
    pub fn finish(mut self, samples: u64) -> Result<W> {
        if self.frames == 0 {
            return Ok(self.to);
        }
        let short = |n: u64| (n.min(u32::MAX.into()) as u32).to_be_bytes();
        let total = self.info.len() as u64 + self.bytes;
        let (head, f) = self.info.split_at_mut(self.x);
        f[..4].copy_from_slice(if self.vbr { b"Xing" } else { b"Info" });
        // It has frames, bytes, seek table and quality; the last, 0, is not said.
        f[7] = 15;
        f[8..12].copy_from_slice(&short(self.frames));
        f[12..16].copy_from_slice(&short(total));
        for (i, to) in f[16..116].iter_mut().enumerate() {
            let place = self.places[((i as u64 * self.frames / 100) / self.step) as usize];
            *to = (place * 256 / total) as u8;
        }
        f[120..129].copy_from_slice(&self.encoder);
        // How the bitrate is chosen: always the same, or by LAME's newer way.
        f[129] = if self.vbr { 4 } else { 1 };
        f[140] = if self.vbr { 0 } else { Header::parse(head).map_or(0, |h| h.kbps.min(255) as u8) };
        let delay = u64::from(self.priming.saturating_sub(DECODER).min(4095));
        let padding = (self.frames * u64::from(self.each)).saturating_sub(delay + samples).min(4095);
        f[141..144].copy_from_slice(&((delay << 12 | padding) as u32).to_be_bytes()[1..]);
        f[148..152].copy_from_slice(&short(total));
        f[152..154].copy_from_slice(&self.crc.to_be_bytes());
        let sum = crc16(0, &self.info[..self.x + 154]);
        self.info[self.x + 154..][..2].copy_from_slice(&sum.to_be_bytes());
        let end = self.to.stream_position()?;
        self.to.seek(SeekFrom::Start(self.at))?;
        self.to.write_all(&self.info)?;
        self.to.seek(SeekFrom::Start(end))?;
        Ok(self.to)
    }
}
