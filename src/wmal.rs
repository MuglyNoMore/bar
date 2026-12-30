// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! Windows Media Audio Lossless, from packets as a container (ASF) holds them.
//!
//! All packets have the same size. Frames, of the same number of samples each, run on from one to the next, and only the
//! next packet tells where the last frame of the one before ends: so a packet's sound comes when the next one is there,
//! and the last one's with `finish`. Each frame is one tile or several. Some tiles set all filters anew: decoding can only
//! begin there.
//!
//! In a tile, each channel has a chain of predictors that learn from the signs of what they missed; then comes one over
//! all channels, the difference between two channels is undone, and a short filter that doesn't learn.
//!
//! Where FFmpeg's decoder differs from Windows', this does as Windows' does. FFmpeg ignores transients, linear prediction
//! and the signs of coefficients that are sent, and takes the first average wrong unless it is over 32 numbers. Windows'
//! encoder uses none of these.

mod bits;
mod codes;
mod lms;
pub mod made;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::decode::PcmFormat;
use crate::speakers;
use anyhow::{bail, ensure, Result};
use bits::{Bits, Store};
use codes::width;
use lms::{Joint, Lms, LONGEST};
use std::ops::Range;

/// How many samples of all channels together may come out at once. Silence takes next to no room, so damaged packets could
/// hold hours of it; Windows' encoder puts less than two seconds in one.
const MOST: usize = 1 << 24;

/// Why a frame can't be decoded.
enum Stop {
    Damaged(&'static str),
    /// Nothing has set the filters yet.
    Waiting,
}

type Step<T> = std::result::Result<T, Stop>;

fn damaged<T>(what: &'static str) -> Step<T> {
    Err(Stop::Damaged(what))
}

/// Linear prediction, which is undone after everything else: scale, and each channel's coefficients.
struct Linear {
    scale: u32,
    coefs: Vec<Vec<i32>>,
}

#[derive(Clone)]
struct Channel {
    /// The predictors that learn. The last one is undone first.
    chain: Vec<Lms>,
    /// What they learn by: 16 or 8.
    speed: i16,
    /// How many more samples they learn fast.
    fast: usize,
    /// The moving average its codes go by, times 2^`movave`.
    sum: u32,
    /// What the filters after the predictors had last.
    short: [i32; 16],
    linear: [i32; 32],
}

/// The filters of the last tile that set some.
#[derive(Default)]
struct Filters {
    /// The short filter's scale and coefficients.
    short: Option<(u32, Vec<i32>)>,
    /// The second channel is the difference to the first.
    stereo: bool,
    joint: Option<Joint>,
    movave: u32,
    quant: i32,
}

pub struct Decoder {
    format: PcmFormat,
    channels: usize,
    /// Bits of a sample.
    bits: u32,
    flags: u32,
    /// Bytes of a packet.
    block: usize,
    /// Samples of a frame, and how many tiles it can have.
    frame: usize,
    tiles: usize,
    filters: Filters,
    each: Vec<Channel>,
    /// The filters are what the encoder had.
    ready: bool,
    store: Store,
    /// What is in store begins with a frame.
    begun: bool,
    /// The last packet's number, and whether it was shorter than all are but a stream's last.
    number: Option<u32>,
    short: bool,
    /// How many packets have come since the one in which what is in store begins, and the same for the last sound.
    age: usize,
    behind: usize,
    /// Each channel's samples of a tile, with some room behind them.
    planes: Vec<Vec<i32>>,
    /// As many and one more, for vectors, which don't work in place.
    others: Vec<Vec<i32>>,
    /// Use what the processor has.
    fast: bool,
}

impl Decoder {
    /// `extra` is what the container has after the codec's usual format, 18 bytes at least; `block` the size of a packet.
    pub fn new(rate: u32, channels: usize, block: usize, extra: &[u8]) -> Result<Self> {
        Self::with(rate, channels, block, extra, vectors())
    }

    /// The same, with the portable code only (`!fast`).
    fn with(rate: u32, channels: usize, block: usize, extra: &[u8], fast: bool) -> Result<Self> {
        ensure!(extra.len() >= 18, "WMA Lossless without its configuration");
        let bits = u16::from_le_bytes([extra[0], extra[1]]) as u32;
        let mask = u32::from_le_bytes([extra[2], extra[3], extra[4], extra[5]]) as u64;
        let flags = u16::from_le_bytes([extra[14], extra[15]]) as u32;
        ensure!(bits == 16 || bits == 24, "WMA Lossless with {bits} bits");
        ensure!((1..=8).contains(&channels), "WMA Lossless with {channels} channels");
        ensure!((1..=1 << 21).contains(&block), "WMA Lossless with packets of {block} bytes");
        ensure!((1..=768_000).contains(&rate), "WMA Lossless at {rate} Hz");
        let mask = if mask.count_ones() as usize == channels { mask } else { speakers::default_mask(channels) };
        let size = match rate {
            ..=16_000 => 9,
            ..=22_050 => 10,
            ..=48_000 => 11,
            ..=96_000 => 12,
            _ => 13,
        };
        let frame = 1 << match flags & 6 {
            2 => size + 1,
            4 => size - 1,
            6 => size - 2,
            _ => size,
        };
        let each = Channel { chain: vec![], speed: 8, fast: 0, sum: 0, short: [0; 16], linear: [0; 32] };
        Ok(Decoder {
            format: PcmFormat { rate, channels: channels as u16, bits: bits as u8, chmap: speakers::order(mask, channels), spdif: None },
            channels,
            bits,
            flags,
            block,
            frame,
            tiles: 1 << (flags >> 3 & 7),
            filters: Filters::default(),
            each: vec![each; channels],
            ready: false,
            store: Store::default(),
            begun: false,
            number: None,
            short: false,
            age: 0,
            behind: 0,
            planes: vec![vec![0; frame + 8]; channels],
            others: if fast { vec![vec![0; frame + 8]; channels + 1] } else { vec![] },
            fast,
        })
    }

    pub fn format(&self) -> &PcmFormat {
        &self.format
    }

    /// The next packet comes from elsewhere. Sound begins at the first frame that can be decoded alone: `behind` tells
    /// which packet's that is.
    pub fn reset(&mut self) {
        self.store.clear();
        (self.ready, self.begun, self.number, self.short, self.age) = (false, false, None, false, 0);
    }

    /// How many packets before the last one the frame began that the last sound begins with. That packet's time in the
    /// container is this frame's.
    pub fn behind(&self) -> usize {
        self.behind
    }

    /// Adds to `out` what can be decoded now that `packet` is there, interleaved and left-justified, and returns how many
    /// samples per channel. With an error nothing is added of the frames that end in this packet: any of them can be wrong.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let (mut got, from) = (Ok(0), out.len());
        // (A container may hand over several as one.)
        for one in packet.chunks(self.block) {
            match self.one(one, out) {
                Ok(more) => got = got.map(|n| n + more),
                Err(e) => got = Err(e),
            }
            if out.len() - from > MOST {
                self.reset();
                got = Err(anyhow::anyhow!("too much in a WMA packet"));
                break;
            }
        }
        if got.is_err() {
            out.truncate(from);
        }
        got
    }

    /// The end of the stream: adds what the last packet holds. Where that is cut short, what came before is there all the same.
    pub fn finish(&mut self, out: &mut Vec<i32>) -> Result<usize> {
        let got = self.drain(out, true);
        self.reset();
        got
    }

    fn one(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let size = self.block.ilog2() as usize + 4;
        let (head, all) = (6 + size, packet.len() * 8);
        if all <= head {
            self.reset();
            bail!("a packet of {} bytes", packet.len());
        }
        let mut h = [0; 16];
        let some = packet.len().min(8);
        h[..some].copy_from_slice(&packet[..some]);
        let h = u64::from_be_bytes(*h.first_chunk().unwrap());
        let (number, before) = ((h >> 60) as u32, (h << 6 >> (64 - size)) as usize);
        let cut = std::mem::replace(&mut self.short, packet.len() < self.block);
        let gap = self.number.replace(number).is_some_and(|last| (last + 1) & 15 != number) || cut;
        if gap {
            self.store.clear();
            (self.ready, self.begun) = (false, false);
        }
        self.age += 1;
        let room = all - head;
        if self.begun {
            self.store.add(packet, head, before.min(room));
        }
        let mut got = Ok(0);
        if before < room {
            if self.begun {
                got = self.drain(out, false);
                self.store.clear();
            }
            self.store.add(packet, head + before, room - before);
            (self.begun, self.age) = (true, 0);
        } else if self.store.len() / 8 > self.frame * self.channels * 8 + 2 * self.block {
            self.store.clear();
            (self.ready, self.begun) = (false, false);
            bail!("a WMA frame without an end");
        }
        ensure!(!gap, "WMA packets are missing or cut short");
        got
    }

    /// Decodes the frames in store. They end where it ends, which tells of damage that nothing else would show. Only after
    /// the `last` ones of all there can be something else.
    fn drain(&mut self, out: &mut Vec<i32>, last: bool) -> Result<usize> {
        let mut store = std::mem::take(&mut self.store);
        let mut b = store.bits();
        let (mut got, all) = (0, out.len());
        let mut result = Ok(());
        while b.left() > 0 {
            if out.len() - all > MOST {
                self.ready = false;
                result = Err(anyhow::anyhow!("too much in a WMA packet"));
                break;
            }
            let (begin, from) = (b.clone(), out.len());
            let frame = match self.whole(&mut b, out) {
                Ok(more) if !last && more == (b.left() == 0) => damaged("frames that end elsewhere"),
                frame => frame,
            };
            match frame {
                Ok(more) => {
                    if got == 0 {
                        self.behind = self.age;
                    }
                    got += (out.len() - from) / self.channels;
                    if !more {
                        break;
                    }
                }
                Err(why) => {
                    out.truncate(from);
                    // (The last packet can end with zeros instead of a frame.)
                    if !last || !begin.blank() {
                        self.ready = false;
                        if let Stop::Damaged(what) = why {
                            result = Err(anyhow::anyhow!("damaged WMA data: {what}"));
                        }
                    }
                    break;
                }
            }
        }
        self.store = store;
        if result.is_err() && !last {
            out.truncate(all);
        }
        result.map(|()| got)
    }

    /// One frame. Whether there is another that begins in the same packet.
    fn whole(&mut self, b: &mut Bits, out: &mut Vec<i32>) -> Step<bool> {
        let begin = b.at;
        let length = if self.flags & 0x40 != 0 { b.get(self.block.ilog2() + 4) as usize } else { 0 };
        let (tiles, count) = self.layout(b)?;
        if self.flags & 0x80 != 0 {
            // How far to turn it up or down where the listener wants less of a range.
            b.get(8);
        }
        let mut skip = 0;
        if b.flag() {
            let n = self.frame.ilog2() + 1;
            if b.flag() {
                // Samples to leave out at the beginning: neither Windows nor FFmpeg does so.
                b.get(n);
            }
            if b.flag() {
                skip = b.get(n) as usize;
            }
        }
        if skip > self.frame {
            return damaged("a frame shorter than nothing");
        }
        let (from, channels) = (out.len(), self.channels);
        out.resize(from + self.frame * channels, 0);
        let mut done = 0;
        for (i, len) in tiles[..count].iter().enumerate() {
            let len = *len as usize;
            self.tile(b, len, i == 0, &mut out[from + done * channels..][..len * channels])?;
            done += len;
        }
        if self.flags & 0x40 != 0 {
            // It counts one bit more here, and the last one.
            let used = b.at - begin;
            if length < used + 2 {
                return damaged("a frame longer than it says");
            }
            b.at = begin + length - 1;
        }
        let more = b.flag();
        if b.over() {
            return damaged("a frame without its end");
        }
        out.truncate(from + (self.frame - skip) * channels);
        Ok(more)
    }

    /// How the frame is cut into tiles: their lengths and number.
    fn layout(&self, b: &mut Bits) -> Step<([u16; 128], usize)> {
        let (mut lens, mut count) = ([0; 128], 0);
        let least = self.frame / self.tiles;
        // (FFmpeg reads this bit also where there is only one tile, and then goes wrong.)
        let together = self.tiles == 1 || b.flag() || self.channels == 1;
        let mut at = 0;
        while at < self.frame {
            // Channels could have tiles of their own, but in no stream that is known they do.
            let last = at == self.frame - least;
            if !together && !last && (0..self.channels).any(|_| !b.flag()) {
                return damaged("channels with other tiles");
            }
            let len = if last { least } else { least * (b.get(width(self.tiles as u32)) as usize + 1) };
            at += len;
            lens[count] = len as u16;
            count += 1;
        }
        if at > self.frame {
            return damaged("tiles longer than a frame");
        }
        Ok((lens, count))
    }

    /// The filters a tile sets.
    fn set(&mut self, b: &mut Bits) -> Step<()> {
        self.ready = false;
        let channels = self.channels;
        if b.flag() {
            return damaged("arithmetic coding");
        }
        let (short, stereo, joint) = (b.flag(), b.flag(), b.flag());
        self.filters.stereo = stereo && channels == 2;
        self.filters.short = short.then(|| {
            let (order, scale) = (b.get(4) + 1, b.get(4));
            (scale, (0..order).map(|_| b.get(scale) as i32 + 1).collect())
        });
        // Coefficients have two bits before the point.
        let coef = |b: &mut Bits, bits: u32, scale: u32| (((b.get(bits) << (32 - bits)) as i32) >> (30 - scale)) as i16;
        self.filters.joint = joint.then(|| {
            let (order, scale) = (2 * (b.get(4) as usize + 1), b.get(4));
            let mut j = Joint::new(order, scale, channels);
            if b.flag() {
                let bits = b.get(width(scale + 1)) + 2;
                j.coefs.iter_mut().for_each(|c| *c = coef(b, bits, scale));
                for (c, all) in j.now.chunks_mut(channels).enumerate() {
                    all[..c].iter_mut().for_each(|c| *c = coef(b, bits, scale));
                }
            }
            j
        });
        let sent = b.flag();
        for each in &mut self.each {
            let count = b.get(3) + 1;
            each.chain.clear();
            for _ in 0..count {
                let order = 8 * (b.get(7) as usize + 1);
                if order > LONGEST {
                    return damaged("a predictor that is too long");
                }
                each.chain.push(Lms::new(order, 0));
            }
            each.chain.iter_mut().for_each(|l| l.scale = b.get(4));
            if sent {
                for l in &mut each.chain {
                    let count = b.get(width(l.order as u32)) as usize + 1;
                    let bits = b.get(width(l.scale + 1)) + 2;
                    l.coefs[..count].iter_mut().for_each(|c| *c = coef(b, bits, l.scale));
                }
            }
            (each.fast, each.sum) = (0, 0);
            (each.short, each.linear) = ([0; 16], [0; 32]);
        }
        self.filters.movave = b.get(3);
        self.filters.quant = b.get(8) as i32 + 1;
        if b.over() {
            return damaged("filters without their end");
        }
        self.ready = true;
        Ok(())
    }

    /// `len` samples of all channels.
    fn tile(&mut self, b: &mut Bits, len: usize, first: bool, out: &mut [i32]) -> Step<()> {
        let set = b.flag();
        if set {
            self.set(b)?;
        }
        // Samples as they are need no filters.
        let raw = b.flag();
        if !raw && !self.ready {
            return Err(Stop::Waiting);
        }
        let mut coded = [true; 8];
        let mut linear = None;
        if !raw {
            coded[..self.channels].iter_mut().for_each(|c| *c = b.flag());
            if self.flags & 0x100 != 0 && b.flag() {
                if !first {
                    // Windows' decoder undoes only some of it there.
                    return damaged("linear prediction where it can't be");
                }
                let (order, scale) = (b.get(5) + 1, b.get(4));
                let bits = scale + b.get(3) + 1;
                linear = Some(Linear { scale, coefs: (0..self.channels).map(|_| (0..order).map(|_| b.signed(bits)).collect()).collect() });
            }
        }
        // The lowest bits, which are zero in all samples.
        let zeros = if b.flag() { b.get(5) } else { 0 };
        if zeros > self.bits - raw as u32 {
            return damaged("samples without bits");
        }
        if raw {
            if b.left() < len * self.channels * (self.bits - zeros) as usize {
                return damaged("samples without their end");
            }
            for p in &mut self.planes {
                p[..len].iter_mut().for_each(|v| *v = b.signed(self.bits - zeros));
            }
        } else {
            let mut fast: [[Range<usize>; 2]; 8] = Default::default();
            for (c, coded) in coded[..self.channels].iter().enumerate() {
                if *coded {
                    fast[c] = self.missed(b, c, len, set)?;
                } else {
                    self.planes[c][..len].fill(0);
                }
            }
            self.learn(len, &coded, &fast);
            self.after(len, &coded, linear, set);
        }
        self.write(len, 32 - self.bits + zeros, out);
        Ok(())
    }

    /// A channel's codes: what its predictors missed. Returns where they learn fast.
    fn missed(&mut self, b: &mut Bits, c: usize, len: usize, set: bool) -> Step<[Range<usize>; 2]> {
        let (each, values, movave) = (&mut self.each[c], &mut self.planes[c][..len], self.filters.movave);
        let transient = if b.flag() { Some(b.get(len.ilog2()) as usize) } else { None };
        let mut from = 0;
        if set {
            each.sum = b.get(self.bits) << 6;
            values[0] = b.signed(self.bits + self.filters.stereo as u32);
            from = 1;
        }
        codes::read(b, &mut values[from..], &mut each.sum, movave, self.fast);
        if b.over() {
            return damaged("a tile without its end");
        }
        match self.fast {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `fast` says that the processor has what it needs.
            true => unsafe { x86::signs(&mut values[from..]) },
            _ => codes::signs(&mut values[from..]),
        }
        // For the length of a tile that sets them, and for half a tile from a transient on. What is left of that passes on to
        // the next tile that is coded.
        let first = if set { len } else { each.fast };
        let more = transient.map_or(0..0, |p| p..p + len / 2);
        each.fast = first.max(more.end).saturating_sub(len);
        Ok([0..first, more])
    }

    /// Adds what the channels' own predictors make of their samples.
    fn learn(&mut self, len: usize, coded: &[bool; 8], fast: &[[Range<usize>; 2]; 8]) {
        let all = self.flags & 0x100 != 0;
        let mut c = 0;
        while c < self.channels {
            if !coded[c] {
                c += 1;
                continue;
            }
            // Two at a time, if they do the same.
            let two = self.fast && c + 1 < self.channels && coded[c + 1] && fast[c] == fast[c + 1] && {
                let (a, b) = (&self.each[c], &self.each[c + 1]);
                a.speed == b.speed && a.chain.len() == b.chain.len() && a.chain.iter().zip(&b.chain).all(|(a, b)| a.like(b))
            };
            let n = 1 + two as usize;
            let mut at = 0;
            while at < len {
                let quick = fast[c].iter().any(|r| r.contains(&at));
                // To where that is so.
                let to = fast[c].iter().flat_map(|r| [r.start, r.end]).filter(|e| *e > at).fold(len, usize::min);
                let speed = if quick { 16 } else { 8 };
                for each in &mut self.each[c..c + n] {
                    if speed != each.speed {
                        each.chain.iter_mut().for_each(|l| l.change(quick, all));
                        each.speed = speed;
                    }
                }
                self.chain(c, two, at..to, len);
                at = to;
            }
            c += n;
        }
    }

    /// A stretch of the channel `c`, or of `two` from there on, through all of their predictors.
    fn chain(&mut self, c: usize, two: bool, at: Range<usize>, len: usize) {
        let speed = self.each[c].speed;
        for l in (0..self.each[c].chain.len()).rev() {
            #[cfg(target_arch = "x86_64")]
            if self.fast {
                let (from, spare) = self.others.split_at_mut(self.channels);
                let n = at.len();
                // SAFETY: `fast` says that the processor has what it needs.
                match (&mut self.each[c..], &mut from[c..], &self.planes[c..]) {
                    ([a, b, ..], [to, right, ..], [p, q, ..]) if two => unsafe {
                        x86::lms::two([&mut a.chain[l], &mut b.chain[l]], [&p[at.start..], &q[at.start..]], [&mut to[at.start..], &mut right[at.start..]], n, speed, self.bits);
                    },
                    ([a, ..], [to, ..], [p, ..]) => unsafe {
                        let l = &mut a.chain[l];
                        x86::lms::two([&mut l.clone(), l], [&p[at.start..]; 2], [&mut spare[0][at.start..], &mut to[at.start..]], n, speed, self.bits);
                    },
                    _ => {}
                }
                for (p, o) in self.planes[c..].iter_mut().zip(&mut from[c..]).take(1 + two as usize) {
                    if n == len {
                        std::mem::swap(p, o);
                    } else {
                        p[at.clone()].copy_from_slice(&o[at.clone()]);
                    }
                }
                continue;
            }
            self.each[c].chain[l].undo(&mut self.planes[c][at.clone()], speed, self.bits);
        }
        // (Only `fast` does two.)
        let _ = (two, len);
    }

    /// Everything after the channels' own predictors.
    fn after(&mut self, len: usize, coded: &[bool; 8], linear: Option<Linear>, set: bool) {
        if let Some(j) = &mut self.filters.joint {
            match (&mut self.planes[..], &mut self.others[..], j.order) {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `fast` says that the processor has what it needs.
                ([p, q], [to, right, _], 2) if self.fast && coded[0] && coded[1] => unsafe {
                    x86::lms::joint(j, [p, q], [to, right], len, self.bits);
                    std::mem::swap(p, to);
                    std::mem::swap(q, right);
                },
                (planes, ..) => j.undo(planes, len, coded, self.bits),
            }
        }
        if let ([left, right], true) = (&mut self.planes[..], self.filters.stereo) {
            match self.fast {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `fast` says that the processor has what it needs.
                true => unsafe { x86::stereo(&mut left[..len], &mut right[..len]) },
                _ => lms::stereo(&mut left[..len], &mut right[..len]),
            }
        }
        if let Some((scale, coefs)) = &self.filters.short {
            for (planes, each) in self.planes.chunks_mut(2).zip(self.each.chunks_mut(2)) {
                match (planes, each, &coefs[..]) {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `fast` says that the processor has what it needs.
                    ([left, right], [a, b], [c]) if self.fast => unsafe {
                        x86::short(&mut left[..len], &mut right[..len], [&mut a.short[0], &mut b.short[0]], *c, *scale);
                    },
                    (planes, each, _) => planes.iter_mut().zip(each).for_each(|(p, each)| lms::short(&mut p[..len], &mut each.short, coefs, *scale)),
                }
            }
        }
        if self.filters.quant != 1 {
            for p in &mut self.planes {
                p[..len].iter_mut().for_each(|v| *v = v.wrapping_mul(self.filters.quant));
            }
        }
        if let Some(l) = linear {
            for ((p, each), coefs) in self.planes.iter_mut().zip(&mut self.each).zip(&l.coefs) {
                lms::linear(&mut p[..len], &mut each.linear, coefs, l.scale, set);
            }
        }
    }

    /// The channels side by side, `shift` higher.
    fn write(&self, len: usize, shift: u32, out: &mut [i32]) {
        if shift > 31 {
            return out.fill(0);
        }
        match &self.planes[..] {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `fast` says that the processor has what it needs.
            [left, right] if self.fast => unsafe { x86::pairs(&left[..len], &right[..len], shift, out) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the same.
            planes if self.fast && planes.len() > 2 => unsafe { x86::many(planes, len, shift, out) },
            [one] => out.iter_mut().zip(&one[..len]).for_each(|(to, v)| *to = v << shift),
            [left, right] => {
                for (to, (l, r)) in out.chunks_exact_mut(2).zip(left[..len].iter().zip(&right[..len])) {
                    (to[0], to[1]) = (l << shift, r << shift);
                }
            }
            planes => {
                for (c, p) in planes.iter().enumerate() {
                    out.iter_mut().skip(c).step_by(planes.len()).zip(&p[..len]).for_each(|(to, v)| *to = v << shift);
                }
            }
        }
    }
}

/// Whether to use what the processor has: `BARFOO_WMAL` set to `plain` forces the portable code.
fn vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    return x86::here() && std::env::var_os("BARFOO_WMAL").is_none_or(|v| v != "plain");
    #[cfg(not(target_arch = "x86_64"))]
    false
}
