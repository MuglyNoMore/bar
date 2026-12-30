// The inverse of what FFmpeg's WMA Lossless decoder does (libavcodec/wmalosslessdec.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! A plain encoder, for the tests and `barfoo bench`: it makes what it is told to, not what is smallest.

use crate::made::Writer;
#[cfg(test)]
pub use crate::made::Rng;

/// What the whole stream has.
#[derive(Clone, Debug)]
pub struct Shape {
    pub rate: u32,
    pub channels: usize,
    pub bits: u32,
    pub mask: u32,
    /// The codec's flags, as in its configuration.
    pub flags: u16,
    pub block: usize,
}

impl Shape {
    pub fn extra(&self) -> Vec<u8> {
        let mut e = vec![0; 18];
        e[..2].copy_from_slice(&(self.bits as u16).to_le_bytes());
        e[2..6].copy_from_slice(&self.mask.to_le_bytes());
        e[14..16].copy_from_slice(&self.flags.to_le_bytes());
        e
    }

    /// Samples in a frame.
    pub fn frame(&self) -> usize {
        let bits = match self.rate {
            ..=16_000 => 9,
            ..=22_050 => 10,
            ..=48_000 => 11,
            ..=96_000 => 12,
            _ => 13,
        };
        1 << match self.flags & 6 {
            2 => bits + 1,
            4 => bits - 1,
            6 => bits - 2,
            _ => bits,
        }
    }

    fn tiles(&self) -> usize {
        1 << (self.flags >> 3 & 7)
    }
}

/// The filters a tile from which decoding can begin sets.
#[derive(Clone, Debug, Default)]
pub struct Filters {
    /// The first filter's scale and its coefficients, less than 2^scale + 1 and above 0.
    pub ac: Option<(u32, Vec<i32>)>,
    pub decorr: bool,
    /// Order (even, up to 32), scale, and coefficients with their width if they are sent.
    pub mclms: Option<(usize, u32, Option<(u32, Vec<i32>)>)>,
    /// For each channel orders (multiples of 8) and scales.
    pub cdlms: Vec<Vec<(usize, u32)>>,
    /// For each of these the width of the coefficients that are sent, and the numbers.
    pub sent: Option<Vec<Vec<(u32, Vec<i32>)>>>,
    pub movave: u32,
    pub quant: i32,
}

#[derive(Clone, Debug)]
pub struct Tile {
    pub len: usize,
    /// The tile sets filters.
    pub filters: Option<Filters>,
    pub raw: bool,
    /// How many of the lowest bits are zero and left out.
    pub zeros: u32,
    /// For each channel where a transient begins.
    pub transient: Vec<Option<u32>>,
    /// Scale, bits above it and coefficients.
    pub lpc: Option<(u32, u32, Vec<Vec<i32>>)>,
}

/// How many bits `0..n` takes.
pub fn width(n: u32) -> u32 {
    if n <= 1 { 0 } else { 32 - (n - 1).leading_zeros() }
}

#[derive(Clone, Default)]
struct Lms {
    order: usize,
    scale: u32,
    coefs: Vec<i16>,
    /// The latest value first.
    past: Vec<i32>,
    steps: Vec<i32>,
    /// How many more values fit before the reference decoder moves its history.
    room: usize,
}

impl Lms {
    /// The difference to the prediction.
    fn forward(&mut self, v: i32, speed: i32, range: i32) -> i32 {
        let sum = self.coefs.iter().zip(&self.past).fold((1i32 << self.scale) >> 1, |s, (c, p)| s.wrapping_add((*c as i32).wrapping_mul(*p)));
        let rest = v.wrapping_sub(sum >> self.scale);
        for (c, s) in self.coefs.iter_mut().zip(&self.steps) {
            *c = c.wrapping_add((rest.signum() * s) as i16);
        }
        self.past.rotate_right(1);
        self.steps.rotate_right(1);
        self.past[0] = v.clamp(-range, range - 1);
        self.steps[0] = v.signum() * speed;
        self.steps[self.order / 16] >>= 2;
        self.steps[self.order / 8] >>= 1;
        self.room = if self.room == 0 { self.order - 1 } else { self.room - 1 };
        rest
    }
}

pub struct Packet {
    pub data: Vec<u8>,
    /// The first frame that begins in it, or after it if none does.
    #[cfg_attr(not(test), allow(dead_code))]
    pub first: usize,
    /// Decoding can begin with that one.
    #[cfg_attr(not(test), allow(dead_code))]
    pub key: bool,
}

pub struct Encoder {
    pub shape: Shape,
    /// Say once for all channels that their tiles are the same.
    pub aligned: bool,
    bits: Writer,
    /// Where each frame begins, and whether decoding can begin there.
    starts: Vec<(usize, bool)>,
    filters: Filters,
    lms: Vec<Vec<Lms>>,
    speed: Vec<i32>,
    average: Vec<u32>,
    lpc_past: Vec<Vec<i32>>,
    fast: Vec<usize>,
    ac_past: Vec<Vec<i32>>,
    mclms: Vec<i16>,
    mclms_now: Vec<i16>,
    mclms_past: Vec<i32>,
    /// A tile that sets filters begins with a number that is larger than the format can hold: the stream is wrong.
    pub torn: bool,
}

impl Encoder {
    pub fn new(shape: Shape) -> Self {
        let n = shape.channels;
        Encoder {
            shape,
            aligned: true,
            bits: Writer { data: vec![], len: 0 },
            starts: vec![],
            filters: Filters::default(),
            lms: vec![vec![]; n],
            speed: vec![0; n],
            average: vec![0; n],
            lpc_past: vec![vec![0; 32]; n],
            fast: vec![0; n],
            ac_past: vec![vec![]; n],
            mclms: vec![],
            mclms_now: vec![],
            mclms_past: vec![],
            torn: false,
        }
    }

    /// One frame of interleaved right-justified `samples`: as many as a frame has, of which the first and last `skip` aren't
    /// heard.
    pub fn frame(&mut self, samples: &[i32], tiles: &[Tile], skip: [usize; 2]) {
        let (n, frame, parts) = (self.shape.channels, self.shape.frame(), self.shape.tiles());
        assert_eq!(samples.len(), frame * n);
        let from = self.bits.len;
        self.starts.push((from, tiles[0].filters.is_some()));
        let prefix = self.shape.flags & 0x40 != 0;
        let size = self.shape.block.ilog2() + 4;
        if prefix {
            self.bits.put(size, 0);
        }
        if parts > 1 {
            self.bits.flag(self.aligned);
        }
        let (least, mut at) = (frame / parts, 0);
        for t in tiles {
            if at != frame - least {
                // Otherwise each channel says whether it has this tile.
                if !self.aligned && parts > 1 && n > 1 {
                    (0..n).for_each(|_| self.bits.put(1, 1));
                }
                self.bits.put(width(parts as u32), (t.len / least - 1) as u32);
            }
            at += t.len;
        }
        assert_eq!(at, frame);
        if self.shape.flags & 0x80 != 0 {
            self.bits.put(8, 0);
        }
        if self.bits.flag(skip != [0; 2]) {
            for skip in skip {
                if self.bits.flag(skip > 0) {
                    self.bits.put(frame.ilog2() + 1, skip as u32);
                }
            }
        }
        let mut at = 0;
        for t in tiles {
            let planes: Vec<Vec<i32>> = (0..n).map(|c| samples[at * n..][..t.len * n].iter().skip(c).step_by(n).copied().collect()).collect();
            self.tile(t, planes);
            at += t.len;
        }
        if prefix {
            // The length counts a bit that says nothing and the last one, too.
            self.bits.flag(false);
            let len = self.bits.len - from + 1;
            assert!(len < 1 << size);
            for i in 0..size as usize {
                self.bits.data[(from + i) / 8] |= ((len >> (size as usize - 1 - i) & 1) as u8) << (7 - (from + i) % 8);
            }
        }
        // Whether there are more frames in this packet: `packets` sets it.
        self.bits.flag(false);
    }

    fn set(&mut self, f: &Filters) {
        let n = self.shape.channels;
        self.bits.flag(false);
        self.bits.flag(f.ac.is_some());
        self.bits.flag(f.decorr);
        self.bits.flag(f.mclms.is_some());
        if let Some((scale, coefs)) = &f.ac {
            self.bits.put(4, coefs.len() as u32 - 1);
            self.bits.put(4, *scale);
            coefs.iter().for_each(|c| self.bits.put(*scale, *c as u32 - 1));
        }
        self.ac_past = vec![vec![0; 16]; n];
        self.lpc_past = vec![vec![0; 32]; n];
        if let Some((order, scale, sent)) = &f.mclms {
            self.bits.put(4, *order as u32 / 2 - 1);
            self.bits.put(4, *scale);
            (self.mclms, self.mclms_now) = (vec![0; order * n * n], vec![0; n * n]);
            self.mclms_past = vec![0; order * n];
            self.bits.flag(sent.is_some());
            if let Some((bits, coefs)) = sent {
                self.bits.put(width(*scale + 1), bits - 2);
                let mut coefs = coefs.iter();
                let now = self.mclms_now.chunks_mut(n).enumerate().flat_map(|(c, all)| &mut all[..c]);
                for to in self.mclms.iter_mut().chain(now) {
                    let v = *coefs.next().unwrap();
                    self.bits.put(*bits, v as u32);
                    *to = (v << (scale + 2 - bits)) as i16;
                }
            }
        }
        self.bits.flag(f.sent.is_some());
        for (c, set) in f.cdlms.iter().enumerate() {
            self.bits.put(3, set.len() as u32 - 1);
            set.iter().for_each(|s| self.bits.put(7, s.0 as u32 / 8 - 1));
            set.iter().for_each(|s| self.bits.put(4, s.1));
            self.lms[c] = set.iter().map(|&(order, scale)| Lms { order, scale, coefs: vec![0; order], past: vec![0; order], steps: vec![0; order + 1], room: order }).collect();
            if let Some(sent) = &f.sent {
                for (l, (bits, coefs)) in self.lms[c].iter_mut().zip(&sent[c]) {
                    self.bits.put(width(l.order as u32), coefs.len() as u32 - 1);
                    self.bits.put(width(l.scale + 1), bits - 2);
                    for (to, v) in l.coefs.iter_mut().zip(coefs) {
                        self.bits.put(*bits, *v as u32);
                        *to = (v << (l.scale + 2 - bits)) as i16;
                    }
                }
            }
        }
        self.bits.put(3, f.movave);
        self.bits.put(8, f.quant as u32 - 1);
        self.average.fill(0);
        self.filters = f.clone();
    }

    /// Linear prediction, which is undone last of all. Only tiles that have it leave a past behind. In a tile that sets
    /// filters it begins with the difference to a straight line, until there is a past.
    fn lpc(&mut self, t: &Tile, planes: &mut [Vec<i32>]) {
        let Some((scale, _, coefs)) = &t.lpc else { return };
        for ((p, past), coefs) in planes.iter_mut().zip(&mut self.lpc_past).zip(coefs) {
            for (i, v) in p.iter_mut().enumerate() {
                let sum = coefs.iter().zip(past.iter()).fold(0i32, |s, (c, p)| s.wrapping_add(c.wrapping_mul(*p))) >> scale;
                let line = if i > 1 { past[1].wrapping_sub(past[0].wrapping_mul(2)) } else { past[0].wrapping_neg() };
                past.rotate_right(1);
                past[0] = *v;
                *v = v.wrapping_add(if t.filters.is_some() && i < coefs.len() { line } else { sum });
            }
        }
    }

    /// The filters that are undone last: the short one of each channel, and one channel less the other.
    fn together(&mut self, f: &Filters, planes: &mut [Vec<i32>]) {
        if let Some((scale, coefs)) = &f.ac {
            for (p, past) in planes.iter_mut().zip(&mut self.ac_past) {
                for v in p {
                    let sum = coefs.iter().zip(past.iter()).fold(0i32, |s, (c, p)| s.wrapping_add(c.wrapping_mul(*p)));
                    past.rotate_right(1);
                    past[0] = *v;
                    *v = v.wrapping_sub(sum >> scale);
                }
            }
        }
        if let ([left, right], true) = (planes, f.decorr) {
            for (l, r) in left.iter_mut().zip(right) {
                let side = r.wrapping_sub(*l);
                (*l, *r) = (l.wrapping_add(side >> 1), side);
            }
        }
    }

    fn tile(&mut self, t: &Tile, mut planes: Vec<Vec<i32>>) {
        let (n, range) = (self.shape.channels, 1 << (self.shape.bits - 1));
        if self.bits.flag(t.filters.is_some()) {
            self.set(t.filters.as_ref().unwrap());
            self.fast.fill(0);
        }
        self.bits.flag(t.raw);
        planes.iter_mut().flatten().for_each(|v| *v >>= t.zeros);
        let f = self.filters.clone();
        let mut coded = vec![true; n];
        if !t.raw {
            self.lpc(t, &mut planes);
            planes.iter_mut().flatten().for_each(|v| *v /= f.quant);
            self.together(&f, &mut planes);
            coded = planes.iter().map(|p| p.iter().any(|v| *v != 0)).collect();
            coded.iter().for_each(|c| self.bits.put(1, *c as u32));
            if self.shape.flags & 0x100 != 0 && self.bits.flag(t.lpc.is_some()) {
                let (scale, whole, coefs) = t.lpc.as_ref().unwrap();
                self.bits.put(5, coefs[0].len() as u32 - 1);
                self.bits.put(4, *scale);
                self.bits.put(3, whole - 1);
                coefs.iter().flatten().for_each(|c| self.bits.put(scale + whole, *c as u32));
            }
        }
        if self.bits.flag(t.zeros > 0) {
            self.bits.put(5, t.zeros);
        }
        if t.raw {
            planes.iter().flatten().for_each(|v| self.bits.put(self.shape.bits - t.zeros, *v as u32));
            return;
        }
        // Where a channel isn't coded what comes out of the filters before must be silent.
        if let Some((order, scale, _)) = f.mclms {
            for i in 0..t.len {
                let now: Vec<i32> = planes.iter().map(|p| p[i]).collect();
                for c in 0..n {
                    let coefs = &mut self.mclms[c * order * n..][..order * n];
                    let beside = &mut self.mclms_now[c * n..][..c];
                    let mut rest = now[c];
                    if coded[c] {
                        let sum = coefs.iter().zip(&self.mclms_past).chain(beside.iter().zip(&now)).fold((1i32 << scale) >> 1, |s, (c, p)| s.wrapping_add((*c as i32).wrapping_mul(*p)));
                        rest = rest.wrapping_sub(sum >> scale);
                    }
                    planes[c][i] = rest;
                    for (c, p) in coefs.iter_mut().zip(&self.mclms_past).chain(beside.iter_mut().zip(&now)) {
                        *c = c.wrapping_add((rest.signum() * p.signum()) as i16);
                    }
                }
                self.mclms_past.rotate_right(n);
                now.iter().zip(&mut self.mclms_past).for_each(|(v, p)| *p = (*v).clamp(-range, range - 1));
            }
        }
        for c in 0..n {
            if !coded[c] {
                assert!(planes[c].iter().all(|v| *v == 0));
                continue;
            }
            // Filters learn fast for the length of the tile that sets them, and for half a tile from a transient on. What is
            // left of that passes on to the next tile that is coded.
            let transient = t.transient[c].map_or(0..0, |p| p as usize..p as usize + t.len / 2);
            let first = if t.filters.is_some() { t.len } else { self.fast[c] };
            self.fast[c] = first.max(transient.end).saturating_sub(t.len);
            for i in 0..t.len {
                let speed = if i < first || transient.contains(&i) { 16 } else { 8 };
                if self.speed[c] != speed {
                    for l in &mut self.lms[c] {
                        let window = if self.shape.flags & 0x100 != 0 { l.order } else { l.order - l.room };
                        for s in &mut l.steps[..window] {
                            *s = if speed == 16 { *s * 2 } else { *s / 2 };
                        }
                    }
                    self.speed[c] = speed;
                }
                for l in &mut self.lms[c] {
                    planes[c][i] = l.forward(planes[c][i], speed, range);
                }
            }
            self.residual(c, &planes[c], t, f.movave, f.decorr);
        }
    }

    fn residual(&mut self, c: usize, values: &[i32], t: &Tile, movave: u32, decorr: bool) {
        if self.bits.flag(t.transient[c].is_some()) {
            self.bits.put(t.len.ilog2(), t.transient[c].unwrap());
        }
        let (mut values, mut average) = (values, self.average[c]);
        if t.filters.is_some() {
            let some = &values[..values.len().min(64)];
            let mean = some.iter().map(|v| 2 * v.unsigned_abs() as u64).sum::<u64>() / some.len() as u64;
            let mean = mean.min((1 << self.shape.bits) - 1) as u32;
            self.bits.put(self.shape.bits, mean);
            let bits = self.shape.bits + decorr as u32;
            self.torn |= values[0] != values[0] << (32 - bits) >> (32 - bits);
            self.bits.put(bits, values[0] as u32);
            average = mean << 6;
            values = &values[1..];
        }
        for v in values {
            let v = (v << 1 ^ v >> 31) as u32;
            let low = width(average.wrapping_add(1 << movave) >> (movave + 1));
            let high = v >> low;
            (0..high.min(32)).for_each(|_| self.bits.put(1, 1));
            self.bits.put(1, 0);
            if high >= 32 {
                let bits = width(high - 32 + 1).max(1);
                self.bits.put(5, bits - 1);
                self.bits.put(bits, high - 32);
            }
            self.bits.put(low, v);
            average = v.wrapping_add(average).wrapping_sub(average >> movave);
        }
        self.average[c] = average;
    }

    /// The frames cut into packets of the block size.
    pub fn packets(mut self) -> Vec<Packet> {
        let block = self.shape.block;
        let size = block.ilog2() + 4;
        let head = 6 + size as usize;
        let room = 8 * block - head;
        let total = self.bits.len;
        // Of the frames that begin in one packet all but the last are followed by more.
        for f in self.starts.windows(2) {
            if f[0].0 / room == f[1].0 / room {
                let last = f[1].0 - 1;
                self.bits.data[last / 8] |= 1 << (7 - last % 8);
            }
        }
        let bit = |i: usize| self.bits.data[i / 8] >> (7 - i % 8) & 1;
        (0..total.div_ceil(room))
            .map(|p| {
                let (from, to) = (p * room, ((p + 1) * room).min(total));
                let first = self.starts.iter().position(|s| s.0 >= from).unwrap_or(self.starts.len());
                let next = self.starts.get(first).map_or(total, |s| s.0);
                // A packet with nothing but a frame from before says so with more than there is room for.
                let before = if next >= to { 8 * block } else { next - from };
                let key = self.starts.iter().any(|s| s.1 && (from..to).contains(&s.0));
                let mut w = Writer { data: vec![], len: 0 };
                w.put(4, p as u32 & 15);
                w.flag(key);
                w.flag(false);
                w.put(size, before as u32);
                (from..to).for_each(|i| w.put(1, bit(i) as u32));
                w.data.resize(block, 0);
                Packet { data: w.data, first, key: self.starts.get(first).is_some_and(|s| s.1) }
            })
            .collect()
    }
}

/// Something like music: tones whose loudness changes, some noise, and now and then silence. Right-justified.
#[cfg(test)]
pub fn sound(rng: &mut Rng, frames: usize, channels: usize, bits: u32) -> Vec<i32> {
    let top = (1i64 << (bits - 1)) as f64;
    let mut out = Vec::with_capacity(frames * channels);
    let tones: Vec<f64> = (0..4).map(|_| rng.from(3, 900) as f64 / 3000.0).collect();
    let (mut loud, mut noise, mut left, mut quiet) = (0.0, 0.0, 0, usize::MAX);
    for i in 0..frames {
        if left == 0 {
            left = rng.from(50, 9000);
            loud = rng.of(&[0.0, 0.001, 0.02, 0.1, 0.3, 0.3, 1.2]);
            noise = loud * rng.of(&[0.0, 0.001, 0.01, 0.1, 1.0]);
            quiet = if rng.one_in(4) { rng.from(0, channels - 1) } else { usize::MAX };
        }
        left -= 1;
        for c in 0..channels {
            let wave: f64 = tones.iter().enumerate().map(|(k, t)| (i as f64 * t + (k * c) as f64 * 0.3).sin() * 0.25).sum();
            let v = wave * loud + (rng.from(0, 1 << 20) as f64 / (1 << 19) as f64 - 1.0) * noise;
            out.push(if c == quiet { 0 } else { (v * top).clamp(-top, top - 1.0) as i32 });
        }
    }
    out
}

/// How much of the format random streams have.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// What FFmpeg decodes, too.
    Common,
    /// What Windows' own decoder takes.
    Windows,
    All,
}

/// Filters at random, for a stream of this shape.
#[cfg(test)]
pub fn filters(rng: &mut Rng, shape: &Shape, kind: Kind) -> Filters {
    let n = shape.channels;
    let (scales, most) = if kind == Kind::Windows { (12, 4) } else { (14, 8) };
    let orders = |rng: &mut Rng| -> Vec<(usize, u32)> {
        let usual: [&[(usize, u32)]; 6] = [&[(16, 12)], &[(64, 12), (16, 11)], &[(8, 12)], &[(16, 12), (8, 11)], &[(256, 12), (32, 12), (16, 11)], &[(32, 12), (16, 10)]];
        if rng.one_in(2) {
            return rng.of(&usual).to_vec();
        }
        (0..rng.of(&[1, 1, 2, 2, 3, 4, most])).map(|_| (8 * rng.of(&[1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 31, 32]), rng.from(8, scales) as u32)).collect()
    };
    let same = orders(rng);
    let cdlms: Vec<_> = (0..n).map(|_| if rng.one_in(8) { orders(rng) } else { same.clone() }).collect();
    let signed = |rng: &mut Rng, bits: u32| {
        let half = 1i32 << (bits - 1);
        rng.from(0, 2 * half as usize - 1) as i32 - half
    };
    let bits = |rng: &mut Rng, scale: u32| (2 + rng.from(0, (1 << width(scale + 1)) - 1) as u32).min(scale + 2);
    let sent = (kind != Kind::Common && rng.one_in(3)).then(|| {
        let filter = |rng: &mut Rng, (order, scale): (usize, u32)| {
            let bits = bits(rng, scale);
            (bits, (0..rng.from(1, order)).map(|_| signed(rng, bits) / 8).collect())
        };
        cdlms.iter().map(|set| set.iter().map(|&s| filter(rng, s)).collect()).collect()
    });
    let mclms = rng.one_in(3).then(|| {
        let (order, scale) = (2 * rng.of(&[1, 1, 1, 2, 3, 4, if kind == Kind::Windows { 4 } else { 16 }]), rng.from(6, 12) as u32);
        let sent = (kind != Kind::Common && rng.one_in(2)).then(|| {
            let bits = bits(rng, scale);
            (bits, (0..order * n * n + n * (n - 1) / 2).map(|_| signed(rng, bits) / 16).collect())
        });
        (order, scale, sent)
    });
    let ac = (!rng.one_in(3)).then(|| {
        if rng.one_in(2) {
            return (6, vec![61]);
        }
        let scale = rng.from(1, 8) as u32;
        // Small enough together that it doesn't grow without end.
        let mut left = 1 << scale;
        let mut coefs = vec![];
        for _ in 0..rng.from(1, if kind == Kind::Windows { 4 } else { 16 }) {
            let c = rng.from(1, (left / 2).max(1));
            left = (left - c).max(1);
            coefs.push(c as i32);
        }
        (scale, coefs)
    });
    let movave = if kind == Kind::Common || rng.one_in(2) { 5 } else { rng.from(1, 7) as u32 };
    Filters { ac, decorr: n == 2 && !rng.one_in(3), mclms, cdlms, sent, movave, quant: rng.of(&[1, 1, 1, 1, 2, 3, 7, if kind == Kind::Windows { 128 } else { 256 }]) }
}

/// A stream such as Windows' encoder makes of left-justified `samples`, with these predictors for each channel, and one over
/// both of them if `joint`.
pub fn as_windows(samples: &[i32], shape: Shape, cdlms: &[(usize, u32)], joint: bool) -> Vec<Packet> {
    let (n, frame) = (shape.channels, shape.frame());
    let shift = 32 - shape.bits;
    let mut e = Encoder::new(shape);
    for (i, now) in samples.chunks(n * frame).enumerate() {
        let mut now: Vec<i32> = now.iter().map(|v| v >> shift).collect();
        let skip = frame - now.len() / n;
        now.resize(n * frame, 0);
        let filters = || Filters { ac: Some((6, vec![61])), decorr: n == 2, mclms: joint.then_some((2, 8, None)), cdlms: vec![cdlms.to_vec(); n], sent: None, movave: 5, quant: 1 };
        let tile = Tile { len: frame, filters: (i % 10 == 0).then(filters), raw: false, zeros: 0, transient: vec![None; n], lpc: None };
        e.frame(&now, &[tile], [0, skip]);
    }
    assert!(!e.torn);
    e.packets()
}

/// A whole stream at random, and its sound, interleaved and right-justified.
#[cfg(test)]
pub fn random(rng: &mut Rng, shape: Shape, frames: usize, kind: Kind) -> (Vec<Packet>, Vec<i32>) {
    let (n, frame) = (shape.channels, shape.frame());
    let mut samples = sound(rng, frames * frame, n, shape.bits);
    let mut e = Encoder::new(shape.clone());
    let mut quant = 1;
    let mut skip = 0;
    for i in 0..frames {
        let before = quant;
        let least = frame / shape.tiles();
        let (mut tiles, mut left) = (vec![], shape.tiles());
        let part = if rng.one_in(3) { rng.of(&[1, 2, 4]) } else { left };
        while left > 0 {
            let len = rng.from(1, part.min(left));
            left -= len;
            let filters: Option<Filters> = (i == 0 && tiles.is_empty() || rng.one_in(6)).then(|| filters(rng, &shape, kind));
            let raw = !(i == 0 && tiles.is_empty()) && rng.one_in(9);
            quant = filters.as_ref().map_or(quant, |f| f.quant);
            let len = len * least;
            let more = kind != Kind::Common;
            let transient = (0..n).map(|_| (more && rng.one_in(3)).then(|| if rng.one_in(3) { 0 } else { rng.from(0, (1 << len.ilog2()) - 1) as u32 })).collect();
            // With a quantiser linear prediction can't be lossless, and Windows' decoder undoes it wholly only in a frame's
            // first tile.
            let lpc = (more && quant == 1 && !raw && tiles.is_empty() && shape.flags & 0x100 != 0 && rng.one_in(5)).then(|| {
                let (scale, whole, order) = (rng.from(4, 12) as u32, rng.from(1, 3) as u32, rng.from(1, 32));
                (scale, whole, (0..n).map(|_| (0..order).map(|i| rng.from(0, 1 << scale) as i32 / (2 << i.min(20)) * rng.of(&[-1, 1])).collect()).collect())
            });
            tiles.push(Tile { len, filters, raw, zeros: if rng.one_in(9) { rng.from(1, 6) as u32 } else { 0 }, transient, lpc });
        }
        let mut now = &mut samples[i * frame * n..][..frame * n];
        if i + 1 == frames {
            skip = rng.from(0, frame - 1);
            now[(frame - skip) * n..].fill(0);
        }
        let whole = i * frame * n;
        let mut quant = before;
        for t in &tiles {
            let (these, rest) = now.split_at_mut(t.len * n);
            quant = t.filters.as_ref().map_or(quant, |f| f.quant);
            let step = (if t.raw { 1 } else { quant }) << t.zeros;
            these.iter_mut().for_each(|v| *v = *v / step * step);
            now = rest;
        }
        e.frame(&samples[whole..][..frame * n], &tiles, [0, skip]);
    }
    if e.torn {
        return random(rng, shape, frames, kind);
    }
    samples.truncate((frames * frame - skip) * n);
    (e.packets(), samples)
}
