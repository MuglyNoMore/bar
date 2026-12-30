/*
 * TAK decoder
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

// The reverse of barfoo's port of that decoder. See COPYING.DTS for the LGPL text.

//! Streams for the tests and `barfoo bench`: made up at random, which have everything the decoder knows, or
//! of real samples, by a simple encoder.

use super::*;
#[cfg(test)]
pub use crate::made::Rng;

/// Bits, the lowest of each byte first.
#[derive(Default)]
pub struct Writer {
    pub data: Vec<u8>,
    word: u64,
    held: u32,
}

impl Writer {
    pub fn put(&mut self, n: u32, v: u32) {
        self.word |= (v as u64 & ((1 << n) - 1)) << self.held;
        self.held += n;
        while self.held >= 8 {
            self.data.push(self.word as u8);
            self.word >>= 8;
            self.held -= 8;
        }
    }

    pub fn flag(&mut self, v: bool) -> bool {
        self.put(1, v as u32);
        v
    }

    pub fn align(&mut self) {
        if self.held > 0 {
            self.put(8 - self.held, 0);
        }
    }

    /// Zeros and the one that ends them, which `most` need not.
    fn zeros(&mut self, n: u32, most: u32) {
        self.put(n, 0);
        if n < most {
            self.put(1, 1);
        }
    }

    /// One bit, and four more if it is set.
    fn optional(&mut self, v: u32) {
        if self.flag(v > 0) {
            self.put(4, v - 1);
        }
    }

    /// End what began at the byte `start` with its checksum.
    fn check(&mut self, start: usize) {
        self.align();
        let crc = crc::crc24(&self.data[start..]);
        self.data.extend(&crc.to_le_bytes()[..3]);
    }

    /// The code of the kind `k` for `v`. The longest ones may take more bits than they need.
    pub fn code(&mut self, k: usize, v: u32, more: u32) {
        let [n, limit, step, zeros, longest] = codes::kind(k);
        if v < 1 << n {
            self.put(n, v);
            if v >= limit {
                self.put(1, 0);
            }
            return;
        }
        let first = |w: &mut Self, x: u32| {
            w.put(n, x);
            w.put(1, 1);
        };
        if v as u64 + (limit as u64) < zeros as u64 {
            return first(self, v + limit);
        }
        if v as u64 + (limit as u64) < zeros as u64 + 9 * step as u64 {
            let over = v + limit - zeros;
            first(self, zeros + over % step);
            return self.zeros(over / step, 9);
        }
        let over = v - longest - zeros;
        first(self, zeros + over % step);
        self.put(9, 0);
        let q = over / step;
        if q == 0 {
            return self.put(3, 0);
        }
        let size = (32 - (q - 1).leading_zeros()).max(1) + more;
        if size < 7 {
            self.put(3, size);
        } else {
            self.put(3, 7);
            self.put(5, size - 7);
        }
        self.put(size, q - 1);
    }
}

/// How many bits `Writer::code` takes.
fn code_len(k: usize, v: u32) -> u32 {
    let [n, limit, step, zeros, longest] = codes::kind(k);
    if v < limit {
        n
    } else if v < 1 << n || v as u64 + (limit as u64) < zeros as u64 {
        n + 1
    } else if v as u64 + (limit as u64) < zeros as u64 + 9 * step as u64 {
        n + 2 + (v + limit - zeros) / step
    } else {
        let q = (v - longest - zeros) / step;
        let size = if q == 0 { 0 } else { (32 - (q - 1).leading_zeros()).max(1) };
        n + 13 + size + if size < 7 { 0 } else { 5 }
    }
}

/// A number as the decoder's `unfold` takes it.
fn fold(v: i32) -> u32 {
    (v << 1 ^ v >> 31) as u32
}

fn write_info(w: &mut Writer, i: &Info, profile: u32, layout: Option<&[u32]>) {
    w.put(6, i.codec);
    w.put(4, profile);
    let rate = i.rate as usize;
    let kind = (0..10).find(|&k| i.frame == if k < 4 { rate * [3, 4, 6, 8][k] >> 5 } else { [4096, 8192, 16384, 512, 1024, 2048][k - 4] });
    w.put(4, kind.expect("a frame's length") as u32);
    w.put(32, i.samples as u32);
    w.put(3, (i.samples >> 32) as u32);
    w.put(3, 0);
    w.put(18, i.rate - 6000);
    w.put(5, i.bits - 8);
    w.put(4, i.channels as u32 - 1);
    if w.flag(layout.is_some()) {
        w.put(5, i.bits - 1);
        let ids = layout.unwrap();
        if w.flag(!ids.is_empty()) {
            ids.iter().for_each(|&id| w.put(6, id));
        }
    }
}

/// The stream info block, as a container has it.
pub fn config(i: &Info, layout: Option<&[u32]>) -> Vec<u8> {
    let mut w = Writer::default();
    write_info(&mut w, i, 2, layout);
    w.align();
    w.data
}

fn write_header(w: &mut Writer, number: u32, last: Option<usize>, info: Option<(&Info, Option<&[u32]>)>, far: Option<u32>) {
    w.data.extend(SYNC);
    w.put(3, if last.is_some() { LAST } else { 0 } | if info.is_some() { HAS_INFO } else { 0 });
    w.put(21, number);
    if let Some(n) = last {
        w.put(14, n as u32 - 1);
        w.put(2, 0);
    }
    if let Some((info, layout)) = info {
        write_info(w, info, 2, layout);
        w.put(6, far.is_some() as u32);
        if let Some(far) = far {
            w.put(25, far);
        }
    }
    w.check(0);
}

/// How `len` codes are laid out: the kind of each run. Returns their lengths.
fn write_kinds(w: &mut Writer, kinds: &[usize], run: usize, len: usize) -> Vec<usize> {
    if !w.flag(kinds.len() > 1) {
        w.put(6, kinds[0] as u32);
        return vec![len];
    }
    w.put(6, kinds[0] as u32);
    for two in kinds.windows(2) {
        let (a, b) = (two[0] as i32, two[1] as i32);
        match b - a {
            0 => w.zeros(0, 6),
            -1 => w.zeros(1, 6),
            1 => w.zeros(2, 6),
            d if d.abs() <= 4 => {
                w.zeros(d.unsigned_abs() + 1, 6);
                w.flag(d < 0);
            }
            _ => {
                w.zeros(6, 6);
                w.put(6, b as u32);
            }
        }
    }
    let mut lens = vec![run; kinds.len()];
    *lens.last_mut().unwrap() = len - run * (kinds.len() - 1);
    lens
}

/// How many runs `len` codes have, when they aren't all of one kind.
fn runs(run: usize, len: usize) -> Option<usize> {
    let n = len / run + (len % run >= run / 2) as usize;
    (2..=128).contains(&n).then_some(n)
}

/// A predictor's coefficients in as few bits as hold them. `size` is 6 or 7, `spare` keeps to larger ones.
fn write_filter(w: &mut Writer, f: &Filter, k: &[i32; 256], size: u32, spare: bool) {
    w.optional(f.shift);
    w.put(1, size - 6);
    if w.flag(f.quant != 10) {
        w.put(3, 9 - f.quant);
    }
    w.put(10, k[0] as u32);
    w.put(10, k[1] as u32);
    let down = 10 - size;
    w.put(size, (k[2] >> down) as u32);
    w.put(size, (k[3] >> down) as u32);
    if f.count > 4 {
        let need = |four: &[i32]| four.iter().map(|k| 33 - (k >> down ^ k >> 31).leading_zeros()).max().unwrap().max(2);
        let most = k[4..f.count].chunks(4).map(need).max().unwrap();
        let less = !spare && most < size;
        w.flag(less);
        for four in k[4..f.count].chunks(4) {
            let len = need(four).max(size - less as u32 - 3);
            w.put(2, size - less as u32 - len);
            four.iter().for_each(|k| w.put(len, (k >> down) as u32));
        }
    }
}

/// A made-up stream: what containers carry beside it, and its frames.
pub struct Stream {
    #[cfg_attr(not(test), allow(dead_code))]
    pub info: Info,
    pub config: Vec<u8>,
    pub frames: Vec<Vec<u8>>,
}

#[cfg(test)]
pub(super) mod random {
    use super::*;

    /// What a made-up stream is like.
    #[derive(Clone, Debug)]
    pub struct Kind {
        pub info: Info,
        pub layout: Option<Vec<u32>>,
        /// Codes of any kind, which make the samples run over, or small ones.
        pub wild: bool,
    }

    impl Kind {
        pub fn random(rng: &mut Rng) -> Kind {
            let rate = rng.of(&[6000, 8000, 11_024, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000, 268_143]);
            let codec = rng.of(&[2, 4]);
            let channels = rng.from(1, if codec == 2 { 2 } else { 6 });
            let bits = rng.of(&[8, 16, 16, 24, 24]);
            let r = rate as usize;
            let all: Vec<usize> = [3, 4, 6, 8].iter().map(|q| r * q >> 5).filter(|n| *n <= MOST).chain([4096, 8192, 16384, 512, 1024, 2048].into_iter().filter(|n| *n <= r / 4)).collect();
            let frame = rng.of(&all);
            // FFmpeg takes the speakers for a mask, so they are in its order.
            let mut left = channels;
            let ids: Vec<u32> = (1..=18).filter(|i| {
                let take = left > 0 && rng.from(0, 18 - i) < left;
                left -= take as usize;
                take
            }).map(|i| i as u32).collect();
            let layout = match rng.from(0, 3) {
                0 => None,
                1 => Some(vec![]),
                _ => Some(ids),
            };
            let mut info = Info { codec, rate, channels, bits, samples: rng.next() & 0x7_ffff_ffff, frame, speakers: [-1; 6] };
            if let Some(ids) = &layout {
                info.speakers.iter_mut().zip(ids).for_each(|(s, id)| *s = *id as i8 - 1);
            }
            Kind { info, layout, wild: rng.one_in(3) }
        }
    }

    fn code_kinds(rng: &mut Rng, wild: bool, run: usize, len: usize) -> Vec<usize> {
        let most = if wild { codes::KINDS } else { 24 };
        let mut k = rng.from(0, most);
        let runs = runs(run, len).filter(|_| !rng.one_in(3)).unwrap_or(1);
        (0..runs)
            .map(|i| {
                if i > 0 {
                    k = match rng.from(0, 11) {
                        0..=5 => k,
                        6 => rng.from(0, most),
                        _ => (k + rng.from(0, 8)).saturating_sub(4).min(most),
                    };
                }
                k
            })
            .collect()
    }

    pub fn codes(w: &mut Writer, rng: &mut Rng, wild: bool, run: usize, len: usize) {
        let kinds = code_kinds(rng, wild, run, len);
        let lens = write_kinds(w, &kinds, run, len);
        let long = rng.of(&[10, 100, 2000]);
        for (k, len) in kinds.into_iter().zip(lens) {
            if k == 0 {
                continue;
            }
            let n = codes::kind(k)[0];
            for _ in 0..len {
                // Short ones, some with zeros, and now and then one of the longest.
                let v = match rng.from(0, 5) {
                    0 => rng.next() as u32 >> (32 - n) << rng.from(0, 2),
                    1 if rng.one_in(long) => rng.next() as u32 >> (31 - rng.from(n as usize, if wild { 30 } else { 16.max(n as usize) })) as u32,
                    _ => rng.next() as u32 >> (32 - n),
                };
                let more = if rng.one_in(20) { rng.from(0, 2) as u32 } else { 0 };
                // What needs more than the longest codes hold.
                let [_, _, step, ..] = codes::kind(k);
                let v = if v as u64 > step as u64 * (1 << 26) { v >> 6 } else { v };
                w.code(k, v, more);
            }
        }
    }

    /// Reflection coefficients of some loudness.
    pub fn coefficients(rng: &mut Rng, count: usize, size: u32) -> [i32; 256] {
        let mut k = [0; 256];
        let loud = rng.of(&[2, 8, 32, 128, 512]);
        let down = 10 - size;
        for (i, k) in k.iter_mut().enumerate().take(count.max(4)) {
            let most = if i < 4 { 512 } else { loud };
            let v = (rng.from(0, 2 * most - 1) as i32) - most as i32;
            *k = if i < 2 { v } else { v >> down << down };
            if rng.one_in(8) {
                *k = 0;
            }
        }
        k
    }

    fn part(w: &mut Writer, rng: &mut Rng, kind: &Kind, run: usize, len: usize, before: usize) {
        if !w.flag(!rng.one_in(4)) {
            return codes(w, rng, kind.wild, run, len);
        }
        let again = before > 0 && rng.one_in(2);
        let most = if again { before } else { len };
        let choice = loop {
            let i = rng.from(0, 15);
            if filter::TAPS[i] <= most {
                break i;
            }
        };
        let count = filter::TAPS[choice];
        w.put(4, choice as u32);
        if before > 0 {
            w.flag(again);
        }
        if !again {
            w.put(2, rng.from(0, 2) as u32);
            codes(w, rng, kind.wild, run, count);
        }
        let mut f = Filter::new();
        f.count = count;
        f.quant = if rng.one_in(3) { rng.from(3, 9) as u32 } else { 10 };
        f.shift = if rng.one_in(3) { rng.from(0, 16) as u32 } else { rng.from(0, 4) as u32 };
        let size = rng.from(6, 7) as u32;
        let k = coefficients(rng, count, size);
        let spare = rng.one_in(2);
        write_filter(w, &f, &k, size, spare);
        codes(w, rng, kind.wild, run, if again { len } else { len - count });
    }

    fn channel(w: &mut Writer, rng: &mut Rng, kind: &Kind, n: usize) {
        let (run, step) = kind.info.steps();
        let shift = if rng.one_in(4) { rng.from(0, 16.min(kind.info.bits as usize - 1)) as u32 } else { 0 };
        w.optional(shift);
        w.put(kind.info.bits - shift, rng.next() as u32);
        w.put(2, if rng.one_in(3) { rng.from(1, 3) as u32 } else { 0 });
        // Where parts can end: the last one has at least one sample.
        let ends = 63.min((n - 2) / step);
        let mut at: Vec<usize> = (0..rng.from(0, 7)).filter(|_| ends > 0).map(|_| rng.from(1, ends.max(1))).collect();
        at.sort();
        at.dedup();
        w.put(3, at.len() as u32);
        at.iter().for_each(|&a| w.put(6, a as u32));
        let mut lens: Vec<usize> = std::iter::once(0).chain(at.iter().copied()).zip(&at).map(|(a, b)| (b - a) * step).collect();
        lens.push(n - 1 - lens.iter().sum::<usize>());
        let mut before = 0;
        for len in lens {
            part(w, rng, kind, run, len, before);
            before = len;
        }
    }

    fn pair(w: &mut Writer, rng: &mut Rng, mode: u32) {
        match mode {
            4 | 5 => {
                w.optional(rng.from(0, 16) as u32);
                w.put(10, rng.next() as u32);
            }
            6 | 7 => {
                w.optional(rng.from(0, 16) as u32);
                let long = w.flag(rng.one_in(2));
                w.put(2, rng.next() as u32);
                for _ in 0..if long { 4 } else { 2 } {
                    let less = rng.from(0, 7) as u32;
                    w.put(3, less);
                    (0..4).for_each(|_| w.put(14 - less, rng.next() as u32));
                }
            }
            _ => {}
        }
    }

    pub fn frame(rng: &mut Rng, kind: &Kind, number: u32, last: Option<usize>, with_info: bool) -> Vec<u8> {
        let i = &kind.info;
        let mut w = Writer::default();
        let far = rng.one_in(3).then(|| rng.next() as u32);
        write_header(&mut w, number, last, with_info.then_some((i, kind.layout.as_deref())), far);
        let start = w.data.len();
        let n = last.unwrap_or(i.frame);
        if n < 16 {
            (0..n * i.channels).for_each(|_| w.put(i.bits, rng.next() as u32));
        } else if i.codec == 2 {
            (0..i.channels).for_each(|_| channel(&mut w, rng, kind, n));
            if i.channels == 2 {
                if w.flag(rng.one_in(4)) {
                    w.put(6, rng.next() as u32);
                }
                let mode = rng.from(0, if n > 256 { 7 } else { 5 }) as u32;
                w.put(3, mode);
                pair(&mut w, rng, mode);
            }
        } else if w.flag(rng.one_in(2)) {
            // Entries in any order, each with a channel or two that weren't there yet.
            let mut left: Vec<usize> = (0..i.channels).collect();
            let mut entries = Vec::new();
            let mut seen: Vec<usize> = Vec::new();
            while !left.is_empty() {
                let a = left.remove(rng.from(0, left.len() - 1));
                let other = match rng.from(0, 2) {
                    0 if !left.is_empty() => Some((1, left.remove(rng.from(0, left.len() - 1)))),
                    1 if !seen.is_empty() => Some((rng.of(if n > 256 { &[0, 2, 3] } else { &[0, 2] }), rng.of(&seen))),
                    _ => None,
                };
                seen.push(a);
                if let Some((1, b)) = other {
                    seen.push(b);
                }
                entries.push((a, other));
            }
            w.put(4, entries.len() as u32 - 1);
            for (a, other) in &entries {
                w.put(4, *a as u32);
                if w.flag(other.is_some()) {
                    let (kind, b) = other.unwrap();
                    w.put(2, kind);
                    w.put(4, b as u32);
                }
            }
            for (_, other) in &entries {
                if matches!(other, Some((1, _))) {
                    channel(&mut w, rng, kind, n);
                }
                channel(&mut w, rng, kind, n);
                if let Some((kind, _)) = other {
                    pair(&mut w, rng, [1, 3, 4, 6][*kind as usize]);
                }
            }
        } else {
            (0..i.channels).for_each(|_| channel(&mut w, rng, kind, n));
        }
        w.check(start);
        w.data
    }

    pub fn stream(rng: &mut Rng, kind: &Kind, count: usize) -> Stream {
        let frames = (0..count)
            .map(|f| {
                let last = (f + 1 == count).then(|| rng.of(&[rng_len(rng.0, 1, 15), rng_len(rng.0, 16, 300), rng_len(rng.0, 1, MOST)]));
                let with_info = f == 0 || rng.one_in(4);
                frame(rng, kind, f as u32, last, with_info)
            })
            .collect();
        Stream { info: kind.info, config: config(&kind.info, kind.layout.as_deref()), frames }
    }

    fn rng_len(seed: u64, from: usize, to: usize) -> usize {
        from + (seed >> 20) as usize % (to - from + 1)
    }
}

/// How `encode` does it.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// How many taps: one of `filter::TAPS`.
    pub taps: usize,
    /// How many parts each channel of a frame has.
    pub parts: usize,
}

/// The predictor for `x`, and its coefficients as they are written.
fn design(x: &[i32], way: Way, bits: u32) -> (Filter, [i32; 256]) {
    let count = way.taps;
    let mut f = Filter::new();
    f.count = count;
    let peak = x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    f.shift = (32 - peak.leading_zeros()).saturating_sub(13).min(bits);
    // What predictors of so many taps miss, forwards and backwards.
    let mut ahead: Vec<f64> = x.iter().map(|v| *v as f64).collect();
    let mut back = ahead.clone();
    let mut a = vec![0f64; count];
    let mut k = [0i32; 256];
    for i in 0..count {
        let (mut both, mut each) = (0f64, 1f64);
        for (f, b) in ahead[i + 1..].iter().zip(&back[i..]) {
            both += f * b;
            each += f * f + b * b;
        }
        // What is written, for the ones after it to make up for.
        let exact = -2.0 * both / each * 512.0;
        k[i] = if i < 2 { exact.round().clamp(-511.0, 511.0) as i32 } else { (exact / 8.0).round().clamp(-63.0, 63.0) as i32 * 8 };
        let q = k[i] as f64 / 512.0;
        for t in (i + 1..x.len()).rev() {
            (ahead[t], back[t]) = (ahead[t] + q * back[t - 1], back[t - 1] + q * ahead[t]);
        }
        let before = a[..i].to_vec();
        for j in 0..i {
            a[j] += q * before[i - 1 - j];
        }
        a[i] = q;
    }
    // Fewer places after the point where the taps would not fit in 16 bits.
    let most = a.iter().fold(0f64, |m, a| m.max(a.abs()));
    f.quant = (3..=10).rev().find(|q| most * (1 << q) as f64 <= 32_766.0).unwrap_or(3);
    f.make(&k);
    (f, k)
}

/// The kind of codes for each run of `v`, and the bits they take.
fn best_kinds(v: &[u32], run: usize) -> Vec<usize> {
    let cost = |k: usize, v: &[u32]| if k == 0 { if v.iter().all(|v| *v == 0) { 0 } else { u64::MAX } } else { v.iter().map(|v| code_len(k, *v) as u64).sum() };
    let best = |v: &[u32], before: Option<usize>| {
        let mean = v.iter().map(|v| *v as u64).sum::<u64>() / v.len().max(1) as u64;
        let about = 2 * (64 - mean.leading_zeros() as usize);
        (about.saturating_sub(4)..=(about + 4).min(codes::KINDS)).min_by_key(|&k| cost(k, v).saturating_add(if before == Some(k) { 0 } else { 3 })).unwrap()
    };
    let Some(n) = runs(run, v.len()) else { return vec![best(v, None)] };
    let mut kinds = Vec::new();
    for i in 0..n {
        let to = if i == n - 1 { v.len() } else { (i + 1) * run };
        kinds.push(best(&v[i * run..to], kinds.last().copied()));
    }
    kinds
}

fn write_codes(w: &mut Writer, v: &[u32], run: usize) {
    let mut kinds = if v.is_empty() { vec![0] } else { best_kinds(v, run) };
    if kinds.iter().all(|k| *k == kinds[0]) {
        kinds.truncate(1);
    }
    let lens = write_kinds(w, &kinds, run, v.len());
    let mut at = 0;
    for (k, len) in kinds.into_iter().zip(lens) {
        if k > 0 {
            v[at..at + len].iter().for_each(|v| w.code(k, *v, 0));
        }
        at += len;
    }
}

/// One channel, whose first sample stands alone.
fn encode_channel(w: &mut Writer, x: &[i32], info: &Info, way: Way) {
    let (run, step) = info.steps();
    w.optional(0);
    w.put(info.bits, x[0] as u32);
    w.put(2, 0);
    let x = &x[1..];
    let ends: Vec<usize> = (1..way.parts).map(|p| x.len() * p / way.parts / step).filter(|e| (1..64).contains(e) && e * step < x.len()).collect();
    w.put(3, ends.len() as u32);
    ends.iter().for_each(|e| w.put(6, *e as u32));
    let mut before = 0;
    let mut start = 0;
    for end in ends.iter().map(|e| e * step).chain([x.len()]) {
        let len = end - start;
        let peak = x[start..end].iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        if !w.flag(way.taps < len && peak > 0) {
            write_codes(w, &x[start..end].iter().map(|v| fold(*v)).collect::<Vec<_>>(), run);
        } else {
            // Half the taps where what is said of them is too rough for so many.
            let mut count = way.taps;
            let (f, k, from, missed) = loop {
                let (f, k) = design(&x[start..end], Way { taps: count, ..way }, info.bits);
                let from = if count <= before { start - count } else { start };
                let seen: Vec<i32> = x[from..end].iter().map(|v| v >> f.shift).collect();
                let mut over = 0;
                let missed: Vec<u32> = (count..seen.len())
                    .map(|i| {
                        let sum = seen[i - count..i].iter().zip(&f.taps).fold(0i32, |s, (v, t)| s.wrapping_add(v * *t as i32));
                        let p = sum.wrapping_add(1 << (f.quant - 1)) >> f.quant;
                        over += (p != p.clamp(-8192, 8191)) as usize;
                        fold((p.clamp(-8192, 8191) << f.shift) - x[from + i])
                    })
                    .collect();
                if over <= missed.len() / 100 || count == 4 {
                    break (f, k, from, missed);
                }
                count = filter::TAPS[..15].iter().copied().filter(|t| *t <= count / 2).max().unwrap_or(4);
            };
            w.put(4, filter::TAPS.iter().position(|t| *t == count).unwrap() as u32);
            if before > 0 {
                w.flag(from < start);
            }
            if from == start {
                // The first ones as differences.
                w.put(2, 1);
                let first: Vec<u32> = (start..start + count).map(|i| fold(x[i] - if i == start { 0 } else { x[i - 1] })).collect();
                write_codes(w, &first, run);
            }
            write_filter(w, &f, &k, 7, false);
            write_codes(w, &missed, run);
        }
        before = len;
        start = end;
    }
}

/// Encode interleaved samples, left-justified. Pairs of channels become one and the difference, where that
/// is smaller.
pub fn encode(samples: &[i32], channels: usize, bits: u32, rate: u32, way: Way) -> Stream {
    let total = samples.len() / channels;
    // A quarter of a second, or what comes near it.
    let frame = if rate > 65_536 { MOST } else { rate as usize / 4 };
    let info = Info { codec: if channels > 2 { 4 } else { 2 }, rate, channels, bits, samples: total as u64, frame, speakers: [-1; 6] };
    let config = config(&info, None);
    let mut frames = Vec::new();
    for (number, all) in samples.chunks(frame * channels).enumerate() {
        let n = all.len() / channels;
        let last = (number + 1) * frame >= total;
        let mut w = Writer::default();
        write_header(&mut w, number as u32, last.then_some(n), (number == 0).then_some((&info, None)), None);
        let start = w.data.len();
        let mut planes: Vec<Vec<i32>> = (0..channels).map(|c| all[c..].iter().step_by(channels).map(|v| v >> (32 - bits)).collect()).collect();
        if n < 16 {
            planes.iter().flatten().for_each(|v| w.put(bits, *v as u32));
            w.check(start);
            frames.push(w.data);
            continue;
        }
        // The front pair, and the one at the back.
        let pairs: &[(usize, usize)] = match channels {
            0 | 1 => &[],
            2 | 3 => &[(0, 1)],
            4 | 5 => &[(0, 1), (channels - 2, channels - 1)],
            _ => &[(0, 1), (4, 5)],
        };
        let rough = |v: &[i32]| v.windows(2).map(|v| (v[1] - v[0]).unsigned_abs() as u64).sum::<u64>();
        // Each pair as left and side (1), middle and side (3), or as it is (0).
        let modes: Vec<u32> = pairs
            .iter()
            .map(|&(a, b)| {
                let (left, right) = (planes[a].clone(), planes[b].clone());
                let side: Vec<i32> = right.iter().zip(&left).map(|(r, l)| r - l).collect();
                let middle: Vec<i32> = left.iter().zip(&side).map(|(l, s)| l + (s >> 1)).collect();
                let (l, r, m, s) = (rough(&left), rough(&right), rough(&middle), rough(&side));
                let mode = if l + r <= (l + s).min(m + s) { 0 } else if l <= m { 1 } else { 3 };
                if mode > 0 {
                    planes[b][1..].copy_from_slice(&side[1..]);
                }
                if mode == 3 {
                    planes[a][1..].copy_from_slice(&middle[1..]);
                }
                mode
            })
            .collect();
        let way = if way.taps < n { way } else { Way { taps: 4, ..way } };
        if info.codec == 2 {
            planes.iter().for_each(|p| encode_channel(&mut w, p, &info, way));
            if channels == 2 {
                w.flag(false);
                w.put(3, modes[0]);
            }
        } else {
            w.flag(true);
            // The channels that are in no pair, then the pairs, whose first is that of the difference.
            let mut entries: Vec<(usize, Option<(u32, usize)>)> = Vec::new();
            for c in 0..channels {
                if !pairs.iter().any(|p| p.0 == c || p.1 == c) {
                    entries.push((c, None));
                }
            }
            for (&(a, b), mode) in pairs.iter().zip(&modes) {
                entries.push((a, None));
                entries.push((b, match mode { 0 => None, 1 => Some((0, a)), _ => Some((1, a)) }));
            }
            // A middle and its side come as one entry.
            let both: Vec<usize> = entries.iter().filter_map(|e| e.1.filter(|p| p.0 == 1).map(|p| p.1)).collect();
            entries.retain(|e| !(e.1.is_none() && both.contains(&e.0)));
            w.put(4, entries.len() as u32 - 1);
            for (c, other) in &entries {
                w.put(4, *c as u32);
                if w.flag(other.is_some()) {
                    w.put(2, other.unwrap().0);
                    w.put(4, other.unwrap().1 as u32);
                }
            }
            for (c, other) in &entries {
                if let Some((1, a)) = other {
                    encode_channel(&mut w, &planes[*a], &info, way);
                }
                encode_channel(&mut w, &planes[*c], &info, way);
            }
        }
        w.check(start);
        frames.push(w.data);
    }
    Stream { info, config, frames }
}

/// The whole of a .tak file, with what `extra` puts behind the frames, such as tags.
#[cfg(test)]
pub fn file(s: &Stream, md5: Option<[u8; 16]>, last_frame: bool, extra: &[u8]) -> Vec<u8> {
    let mut out = b"tBaK".to_vec();
    let mut block = |kind: u8, data: &[u8]| {
        out.push(kind);
        out.extend(&(data.len() as u32 + 3).to_le_bytes()[..3]);
        out.extend(data);
        out.extend(&crc::crc24(data).to_le_bytes()[..3]);
    };
    block(1, &s.config);
    // A seek table, as old versions have it, the header of a WAV file, the encoder and nothing.
    block(2, &[1, 0, 0, 0, 0, 0, 0, 0]);
    block(3, b"RIFF....WAVEfmt ");
    block(4, &[1, 3, 2, 0x12]);
    block(5, &[0; 100]);
    if let Some(md5) = md5 {
        block(6, &md5);
    }
    if last_frame {
        let len = |f: &[Vec<u8>]| f.iter().map(Vec::len).sum::<usize>();
        let (last, before) = s.frames.split_last().unwrap();
        block(7, &[&(len(before) as u64).to_le_bytes()[..5], &(last.len() as u32).to_le_bytes()[..3]].concat());
    }
    out.extend([0; 4]);
    s.frames.iter().for_each(|f| out.extend(f));
    out.extend(extra);
    out
}
