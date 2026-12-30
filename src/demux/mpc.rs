//! Musepack, streams of version 7 and 8.
//!
//! Version 7 is a row of bits in words of 32, the lowest byte first: each frame begins with its length in bits. In version 8 there
//! are chunks with a name and a length. Neither lists where its packets are, so places are noted as they are passed.

use super::io::cut_off;
use super::names::{self, Tags};
use super::{preroll, Codec, Demux, Info, Length, Packet, Params, Reader, Stream, Want};
use anyhow::{bail, Result};

/// Samples in a frame, and by how many the decoder's filter bank is late.
const FRAME: u32 = 1152;
const DELAY: i64 = 481;

pub struct Mpc {
    r: Reader,
    seven: bool,
    /// Where each packet begins and how long it is, as far as they are known. In version 7 also how many of its bits are passed over.
    places: Vec<(u64, u32, u8)>,
    /// Where to look for the next one, and in version 7 the bits there that are the last one's.
    at: u64,
    bits: u32,
    /// Where the sound ends.
    end: u64,
    /// How many there should be in version 7.
    count: u64,
    done: bool,
    /// Samples in a packet, and before the first one that is heard.
    frames: u32,
    early: i64,
    next: usize,
    info: Info,
}

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let tags = names::id3v2(&mut r, want)?;
    let start = r.at();
    let b = names::behind(&mut r, start, want)?;
    let mut own = b.ape.unwrap_or_default();
    own.add(tags);
    own.add(b.id3v1.unwrap_or_default());
    if want == Want::Audio {
        own = Tags::default();
    }
    r.seek(start)?;
    let mut params = Params { bits: 16, ..Default::default() };
    let name: [u8; 4] = r.array()?;
    let (seven, frames, early, total, count);
    if &name == b"MPCK" {
        let h = header(&mut r, b.end)?;
        (params.codec, params.rate, params.channels, params.extra) = (Some(Codec::Musepack8), h.rate, h.channels, h.extra.to_vec());
        (seven, frames, early, total, count) = (false, FRAME * h.frames, DELAY + h.silence, h.samples - h.silence, u64::MAX);
    } else if name.starts_with(b"MP+") && name[3] & 15 == 7 {
        count = r.le32()?.into();
        let extra: [u8; 16] = r.array()?;
        let last = u32::from_le_bytes(*extra[12..].first_chunk().unwrap());
        // The last frame's samples are only given in newer files; else all of them count, but for the delay.
        let last = match last >> 20 & 0x7ff {
            0 if last >> 31 == 1 => FRAME.into(),
            n @ 1..=FRAME if last >> 31 == 1 => n.into(),
            _ => i64::from(FRAME) - DELAY,
        };
        (params.codec, params.rate, params.channels, params.extra) = (Some(Codec::Musepack7), rate(extra[2] & 3), 2, extra.to_vec());
        (seven, frames, early, total) = (true, FRAME, DELAY, (count as i64 - 1) * i64::from(FRAME) + last);
    } else {
        bail!("Musepack of a version before 7");
    }
    if total <= 0 {
        bail!("no sound in it");
    }
    let stream = Stream { clock: params.rate, length: Length::Exact(total), default: true, tags: Vec::new(), params };
    let info = Info { streams: vec![stream], tags: own.fields, pictures: own.pictures, picture_count: own.picture_count };
    let mut m = Mpc { at: r.at(), r, seven, places: Vec::new(), bits: 8, end: b.end, count, done: false, frames, early, next: 0, info };
    if !m.find()? {
        bail!("no sound in it");
    }
    Ok(Box::new(m))
}

fn rate(n: u8) -> u32 {
    [44_100, 48_000, 37_800, 32_000][usize::from(n)]
}

/// Seven bits a byte, the highest first; all but the last byte have the eighth.
fn number(r: &mut Reader) -> Result<u64> {
    let mut v = 0u64;
    for _ in 0..9 {
        let b = r.u8()?;
        v = v << 7 | u64::from(b & 0x7f);
        if b < 0x80 {
            return Ok(v);
        }
    }
    bail!("a damaged Musepack number")
}

/// A chunk's name and where it ends. The reader is at its contents.
fn chunk(r: &mut Reader) -> Result<([u8; 2], u64)> {
    let at = r.at();
    let name: [u8; 2] = r.array()?;
    let end = at.saturating_add(number(r)?);
    if !name.iter().all(u8::is_ascii_uppercase) || end < r.at() {
        bail!("a damaged Musepack chunk");
    }
    Ok((name, end))
}

struct Header {
    rate: u32,
    channels: u16,
    samples: i64,
    silence: i64,
    /// Frames in a packet.
    frames: u32,
    extra: [u8; 2],
}

/// The stream's header, `SH`, which stands before all sound.
fn header(r: &mut Reader, end: u64) -> Result<Header> {
    loop {
        let (name, next) = chunk(r)?;
        match &name {
            b"SH" => {
                // A checksum and the version.
                r.skip(4)?;
                if r.u8()? != 8 {
                    bail!("Musepack of an unknown version");
                }
                let (samples, silence) = (number(r)?.min(1 << 48) as i64, number(r)?.min(1 << 48) as i64);
                let extra: [u8; 2] = r.array()?;
                r.seek(next)?;
                let rate = [44_100, 48_000, 37_800, 32_000, 0, 0, 0, 0][usize::from(extra[0] >> 5)];
                if rate == 0 {
                    bail!("Musepack of an unknown rate");
                }
                return Ok(Header { rate, channels: u16::from(extra[1] >> 4) + 1, samples, silence, frames: 1 << (2 * (extra[1] & 7)), extra });
            }
            b"AP" | b"SE" => bail!("a Musepack file without a header"),
            _ if next >= end => bail!("a Musepack file without a header"),
            _ => r.seek(next)?,
        }
    }
}

impl Mpc {
    /// Notes the next packet's place. `false`: there is none.
    fn find(&mut self) -> Result<bool> {
        if !self.done {
            self.done = !self.look()?;
        }
        Ok(!self.done)
    }

    fn look(&mut self) -> Result<bool> {
        if self.places.len() as u64 >= self.count {
            return Ok(false);
        }
        self.r.seek(self.at.min(self.r.len()))?;
        if self.seven {
            let head = self.r.peek(8)?;
            if self.at + 4 > self.end || head.len() < 4 {
                return Ok(false);
            }
            // The last word may be the file's last.
            let word = |i: usize| head.get(4 * i..4 * i + 4).map_or(0, |b| u64::from(u32::from_le_bytes(*b.first_chunk().unwrap())));
            let len = ((word(0) << 32 | word(1)) >> (44 - self.bits)) as u32 & 0xf_ffff;
            let from = self.bits + 20;
            let bytes = (from + len).div_ceil(32) * 4;
            if len == 0 || self.at + u64::from(bytes) > self.end.next_multiple_of(4).max(self.end + 3) {
                return Ok(false);
            }
            self.places.push((self.at, bytes, from as u8));
            self.at += u64::from((from + len) / 32 * 4);
            self.bits = (from + len) % 32;
        } else {
            loop {
                if self.r.at() + 3 > self.end {
                    return Ok(false);
                }
                let (name, next) = match chunk(&mut self.r) {
                    Ok(c) => c,
                    // Damage ends the sound. A disk or server that can't be read is an error.
                    Err(e) if e.chain().any(|c| c.is::<std::io::Error>()) && !cut_off(&e) => return Err(e),
                    Err(_) => return Ok(false),
                };
                match &name {
                    b"SE" => return Ok(false),
                    b"AP" if next <= self.end && next - self.r.at() <= 1 << 24 => {
                        self.places.push((self.r.at(), (next - self.r.at()) as u32, 0));
                        self.at = next;
                        break;
                    }
                    _ if next >= self.end => return Ok(false),
                    _ => self.r.seek(next)?,
                }
            }
        }
        Ok(true)
    }
}

impl Demux for Mpc {
    fn info(&self) -> &Info {
        &self.info
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        if self.next >= self.places.len() && !self.find()? {
            return Ok(false);
        }
        let (at, len, bits) = self.places[self.next];
        to.data.clear();
        if self.seven {
            // What FFmpeg's decoder wants in front: how many bits to pass over, and whether to cut this frame, which the
            // stream's length does here.
            to.data.extend_from_slice(&[bits, 0, 0, 0]);
        }
        self.r.seek(at)?;
        self.r.append(&mut to.data, len as usize)?;
        // Whole words.
        if self.seven {
            to.data.resize(4 + len as usize, 0);
        }
        (to.time, to.frames, to.end) = (Some(self.next as i64 * i64::from(self.frames) - self.early), self.frames, None);
        self.next += 1;
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let to = to.saturating_sub(preroll(&self.info.streams[0].params, FRAME)).saturating_add(self.early).max(0);
        let n = usize::try_from(to / i64::from(self.frames)).unwrap_or(usize::MAX);
        while self.places.len() <= n && self.find()? {}
        self.next = n.min(self.places.len() - 1);
        Ok(())
    }
}
