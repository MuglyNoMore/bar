/*
 * TAK common code
 * Copyright (c) 2012 Paul B Mahol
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

// Written for barfoo; how a file's and its frames' headers are laid out is known from FFmpeg's TAK decoder, whose licence this
// file therefore has. See COPYING.DTS for the LGPL text.

//! TAK. Its maker never described the format.
//!
//! "tBaK", blocks of metadata, and the frames. One doesn't say how long it is: it ends where the next one begins, whose header has a
//! checksum and a number.

use super::names;
use super::{Codec, Demux, Info, Length, Packet, Params, Reader, Stream, Want};
use crate::tak::{crc, Header, Info as Format, SYNC};
use anyhow::{bail, Context, Result};

const CHUNK: usize = 64 << 10;
/// No frame is longer: 16384 samples of six channels, 24 bits each, and what goes with them.
const LONGEST: usize = 512 << 10;
/// Frames' numbers have so many bits.
const NUMBER: u32 = 21;
/// Far more blocks than any file has before its frames.
const BLOCKS: u32 = 1000;

/// What the blocks before the first frame say. One whose checksum is wrong counts as missing.
#[derive(Default)]
struct Blocks {
    /// The stream info, also as it is there: decoders get that.
    format: Option<(Format, Vec<u8>)>,
    encoder: Option<String>,
    md5: Option<[u8; 16]>,
}

impl Blocks {
    /// The reader is at the first frame afterwards.
    fn read(r: &mut Reader) -> Result<Self> {
        if &r.array::<4>()? != b"tBaK" {
            bail!("not a TAK file");
        }
        let mut all = Blocks::default();
        for _ in 0..BLOCKS {
            let kind = r.u8()? & 0x7f;
            let size = u64::from(r.le24()?);
            if kind == 0 {
                return Ok(all);
            }
            let next = r.at() + size;
            // Of the others, seek tables are only in old files, and what they hold isn't known.
            if matches!(kind, 1 | 4 | 6) && (4..=1024).contains(&size) {
                let mut b = r.bytes(size)?;
                let good = crc::good(&b, 0, b.len());
                b.truncate(b.len() - 3);
                match (kind, &b[..]) {
                    _ if !good => {}
                    (1, _) if all.format.is_none() => all.format = Some((Format::parse(&b)?, b)),
                    (4, [c, b, a, ..]) => all.encoder = Some(format!("TAK {a}.{b}.{c}")),
                    (6, md5) => all.md5 = md5.try_into().ok(),
                    _ => {}
                }
            }
            r.seek(next)?;
        }
        bail!("damaged TAK metadata");
    }
}

/// The MD5 a file holds of its samples, which are taken as a WAV file has them, and their bits.
pub fn stored_md5(path: &str) -> Option<([u8; 16], u8)> {
    let mut r = Reader::open(path).ok()?;
    names::id3v2(&mut r, Want::Audio).ok()?;
    let b = Blocks::read(&mut r).ok()?;
    Some((b.md5?, b.format?.0.bits as u8))
}

pub struct Tak {
    r: Reader,
    from: u64,
    to: u64,
    frame: u32,
    /// How many samples there are, and how many the file says. 0 where that isn't known.
    total: i64,
    said: i64,
    /// The first frame's number. It isn't 0 where the file was cut from a longer one.
    first: u64,
    /// Bytes from `at` in the file on, in which a frame begins at `next`.
    buf: Vec<u8>,
    at: u64,
    next: usize,
    /// The number the next frame should have, counted from the first and with all of its bits.
    number: Option<u64>,
    damage: Vec<i64>,
    info: Info,
}

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let tags = names::id3v2(&mut r, want)?;
    let blocks = Blocks::read(&mut r)?;
    let from = r.at();
    let b = names::behind(&mut r, from, want)?;
    let mut own = b.ape.unwrap_or_default();
    own.add(tags);
    own.add(b.id3v1.unwrap_or_default());
    own.add(names::Tags { fields: blocks.encoder.map(|v| ("encoder".into(), v)).into_iter().collect(), ..Default::default() });
    if want == Want::Audio {
        own = Default::default();
    }
    let info = Info { tags: own.fields, pictures: own.pictures, picture_count: own.picture_count, ..Default::default() };
    let mut t = Tak { r, from, to: b.end, frame: 0, total: 0, said: 0, first: 0, buf: Vec::new(), at: 0, next: 0, number: None, damage: Vec::new(), info };
    t.begin(from)?;
    let Some((at, h)) = t.header()? else { bail!("no sound in it") };
    // Frames repeat the stream info, the first one always.
    let (f, extra) = blocks.format.or_else(|| Some((h.info?, h.config(&t.buf[at..])?.to_vec()))).context("a TAK file without stream info")?;
    (t.frame, t.said) = (f.frame as u32, f.samples as i64);
    let each = i64::from(t.frame);
    // Where the first one is damaged, the next one's number tells how many are missing, unless it can't be right.
    let number = i64::from(h.number);
    let most = if t.said > 0 { t.said } else { 10 * i64::from(f.rate) };
    if t.at + at as u64 == from || number * each >= most {
        t.first = h.number.into();
    }
    // A last frame knows best how many samples there are. Without it the file is cut off, or a little is damaged at its end.
    t.total = t.said;
    // Of most files a short stretch before the end has it.
    let mut end = None;
    for back in [64 << 10, 256 << 10, 2 * LONGEST as u64] {
        end = t.go(t.to.saturating_sub(back).max(from), t.to)?;
        if end.is_some() {
            break;
        }
    }
    let length = match end {
        Some((_, number, last)) if t.said < each << NUMBER => {
            let there = number as i64 * each + last.map_or(each, |n| n as i64);
            if last.is_some() || !(1 - each..=(t.said / 16).max(each)).contains(&(t.said - there)) {
                t.total = there;
            }
            if last.is_some() || t.total == t.said { Length::Exact(t.total) } else { Length::Estimated(there) }
        }
        _ if t.said > 0 => Length::Exact(t.said),
        _ => Length::Unknown,
    };
    let params = Params { codec: Some(Codec::Tak), rate: f.rate, channels: f.channels as u16, mask: f.mask(), bits: f.bits as u8, extra, ..Default::default() };
    t.info.streams = vec![Stream { clock: f.rate, length, default: true, tags: Vec::new(), params }];
    t.begin(from)?;
    t.number = Some(0);
    Ok(Box::new(t))
}

impl Tak {
    fn begin(&mut self, at: u64) -> Result<()> {
        self.r.seek(at)?;
        self.buf.clear();
        (self.at, self.next, self.number) = (at, 0, None);
        Ok(())
    }

    /// Where the next header is from `from` in `buf` on, reading on as needed. `None`: there is none in as much as a frame has.
    fn look(&mut self, from: usize) -> Result<Option<(usize, Header)>> {
        let mut i = from;
        loop {
            let ended = self.r.at() >= self.to;
            while i + Header::MOST <= self.buf.len() || ended && i < self.buf.len() {
                if self.buf[i..].starts_with(&SYNC) {
                    if let Ok(h) = Header::read(&self.buf[i..]) {
                        return Ok(Some((i, h)));
                    }
                }
                i += 1;
            }
            if ended || i - from > LONGEST {
                return Ok(None);
            }
            let n = (self.to - self.r.at()).min(CHUNK as u64) as usize;
            if self.r.append(&mut self.buf, n)? == 0 {
                self.to = self.r.at();
            }
        }
    }

    /// The same, however much damage is before it. What was given out, and the damage, makes room.
    fn header(&mut self) -> Result<Option<(usize, Header)>> {
        loop {
            self.buf.drain(..self.next);
            self.at += self.next as u64;
            self.next = 0;
            match self.look(0)? {
                None if self.r.at() < self.to => self.next = self.buf.len().saturating_sub(Header::MOST),
                found => return Ok(found),
            }
        }
    }

    /// Goes to `at`, and says where the first frame from there on begins, its number and, for a last one, its samples. With
    /// `until` it is the last frame that begins before that.
    fn go(&mut self, at: u64, until: u64) -> Result<Option<(u64, u64, Option<usize>)>> {
        self.begin(at)?;
        let mut found = None;
        let mut from = 0;
        while let Some((i, h)) = self.look(from)? {
            if found.is_some() && self.at + i as u64 >= until {
                break;
            }
            found = Some((self.at + i as u64, self.count(h.number), h.last));
            if until == u64::MAX {
                break;
            }
            from = i + 1;
        }
        Ok(found)
    }

    /// A frame's number counted from the first.
    fn count(&self, number: u32) -> u64 {
        u64::from(number).wrapping_sub(self.first) & ((1 << NUMBER) - 1)
    }

    /// The whole number of a frame that has these lowest bits, as near to `about` as there is one.
    pub(super) fn whole(low: u64, about: u64) -> u64 {
        let turn = 1 << NUMBER;
        let on = low.wrapping_sub(about) & (turn - 1);
        if on < turn / 2 || about + on < turn { about + on } else { about + on - turn }
    }
}

impl Demux for Tak {
    fn info(&self) -> &Info {
        &self.info
    }

    fn cut(&self) -> Option<i64> {
        matches!(self.info.streams[0].length, Length::Estimated(_)).then_some(self.total)
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        let Some((start, h)) = self.header()? else {
            // Frames are missing at the end.
            if let Some(at) = self.number.take().map(|n| n as i64 * i64::from(self.frame)).filter(|at| *at < self.said) {
                self.damage.push(at);
            }
            return Ok(false);
        };
        let end = match self.look(start + 1)? {
            Some((i, _)) => i,
            None => self.buf.len(),
        };
        let number = match self.number {
            Some(n) => Self::whole(self.count(h.number), n),
            None => self.count(h.number),
        };
        let time = number as i64 * i64::from(self.frame);
        if let Some(n) = self.number.filter(|n| *n < number) {
            self.damage.push(n as i64 * i64::from(self.frame));
        }
        self.number = Some(number + 1);
        to.data.clear();
        to.data.extend_from_slice(&self.buf[start..end]);
        let left = if self.total > 0 { (self.total - time).max(0) } else { i64::MAX };
        (to.time, to.frames, to.end) = (Some(time), h.last.map_or(self.frame, |n| n as u32).min(left.min(u32::MAX.into()) as u32), None);
        self.next = end;
        if h.last.is_some() {
            // The file may say something else.
            if self.said > 0 && self.said != self.total {
                self.damage.push(time + i64::from(to.frames));
            }
            self.number = None;
        }
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let want = (to.max(0) / i64::from(self.frame)) as u64;
        // The number is only the lowest bits: what stands there is near where it should be by the bytes.
        let whole = |low: u64, at: u64, t: &Self| {
            let guess = if t.total > 0 { u128::from(at - t.from) * u128::from(t.total as u64) / u128::from((t.to - t.from).max(1)) / u128::from(t.frame) } else { 0 } as u64;
            Self::whole(low, guess)
        };
        let (mut low, mut high) = (self.from, self.to);
        let mut number = 0;
        while high - low > LONGEST as u64 / 4 {
            let middle = low + (high - low) / 2;
            match self.go(middle, u64::MAX)? {
                Some((at, n, _)) if at < high && whole(n, at, self) <= want => (low, number) = (at, whole(n, at, self)),
                _ => high = middle,
            }
        }
        // The last one at or before it.
        self.begin(low)?;
        self.number = Some(number);
        let mut p = Packet::default();
        loop {
            let at = self.at + self.next as u64;
            if !self.read(&mut p)? || p.time.is_some_and(|t| t > to.max(0)) {
                // The one before that, or the very first.
                self.begin(low)?;
                self.number = Some(number);
                break;
            }
            (low, number) = (at, (p.time.unwrap_or(0) / i64::from(self.frame)) as u64);
        }
        self.damage.clear();
        Ok(())
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}
