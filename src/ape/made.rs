/*
 * Monkey's Audio lossless audio decoder
 * Copyright (c) 2007 Benjamin Zores <ben@geexbox.org>
 *  based upon libdemac from Dave Chapman.
 *
 * This file is based on FFmpeg's.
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

//! Files made for the tests and `barfoo bench`: an encoder for all versions and levels, the inverse of
//! apedec.c, and as simple as can be.

use super::filter::FILTERS;
use super::predict::{Stage, Wide};
use super::range::{Scale, COUNTS_3970, COUNTS_3980, LAST};
use super::{ALIKE, SILENCE};

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub version: u16,
    pub level: u16,
    pub depth: u32,
    pub channels: usize,
    /// With the last predictor in 64 bits.
    pub wide: bool,
}

impl Plan {
    /// What FFmpeg has as extra data.
    pub fn config(&self) -> [u8; 6] {
        let ([a, b], [c, d]) = (self.version.to_le_bytes(), self.level.to_le_bytes());
        [a, b, c, d, 0, 0]
    }
}

/// The range coder.
struct Ranges {
    out: Vec<u8>,
    low: u64,
    range: u32,
}

impl Ranges {
    fn shift(&mut self) {
        if self.low >> 31 != 0 {
            for b in self.out.iter_mut().rev() {
                *b = b.wrapping_add(1);
                if *b != 0 {
                    break;
                }
            }
        }
        self.out.push((self.low >> 23) as u8);
        self.low = (self.low & 0x7f_ffff) << 8;
    }
    fn part(&mut self, of: impl Fn(u32) -> u32, from: u32, count: u32) {
        while self.range <= 1 << 23 {
            self.shift();
            self.range <<= 8;
        }
        let part = of(self.range);
        self.low += part as u64 * from as u64;
        self.range = part * count;
        assert!(self.range > 0, "too large a number for this version");
    }
    fn straight(&mut self, v: u32, n: u32) {
        self.part(|r| r >> n, v, 1);
    }
    fn symbol(&mut self, s: u32, counts: &[u32; 22]) {
        match counts.get(s as usize + 1) {
            Some(next) => self.part(|r| r >> 16, counts[s as usize], next - counts[s as usize]),
            None => self.part(|r| r >> 16, 65535 - LAST + s, 1),
        }
    }
    /// The next channel begins with the byte that has the last seven bits of what the decoder read.
    fn next_channel(&mut self) {
        self.part(|r| r, 0, 1);
        self.low = (self.low + 127) >> 7 << 7;
        (0..3).for_each(|_| self.shift());
        (self.low, self.range) = (0, 1 << 31);
    }
    fn value_3990(&mut self, x: u32, scale: &mut Scale) {
        let pivot = (scale.sum >> 5).max(1);
        let (over, base) = (x / pivot, x % pivot);
        self.symbol(over.min(LAST), &COUNTS_3980);
        if over >= LAST {
            self.straight(over >> 16, 16);
            self.straight(over & 0xffff, 16);
        }
        if pivot < 0x10000 {
            self.part(|r| r / pivot, base, 1);
        } else {
            let bits = 16 - pivot.leading_zeros();
            self.part(|r| r / ((pivot >> bits) + 1), base >> bits, 1);
            self.straight(base & ((1 << bits) - 1), bits);
        }
        scale.follow(x);
    }
    fn value_3900(&mut self, x: u32, scale: &mut Scale, early: bool) {
        let mut k = scale.k.saturating_sub(1);
        if x >> k < LAST {
            self.symbol(x >> k, &COUNTS_3970);
        } else {
            self.symbol(LAST, &COUNTS_3970);
            k = 32 - x.leading_zeros();
            self.straight(k, 5);
        }
        let rest = if k == 32 { x } else { x & ((1u32 << k) - 1) };
        if k <= 16 || early {
            self.straight(rest, k);
        } else {
            self.straight(rest & 0xffff, 16);
            self.straight(rest >> 16, k - 16);
        }
        scale.follow(x);
    }
}

/// The Rice codes.
#[derive(Default, Clone)]
struct Bits {
    out: Vec<u8>,
    len: usize,
}

impl Bits {
    fn put(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            if self.len % 8 == 0 {
                self.out.push(0);
            }
            *self.out.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.len % 8);
            self.len += 1;
        }
    }
    fn code(&mut self, x: u32, k: u32) {
        assert!(x >> k < 1 << 22, "too large a jump for a Rice code");
        (0..x >> k).for_each(|_| self.put(0, 1));
        self.put(1, 1);
        self.put(x & ((1 << k) - 1), k);
    }
    fn channel_3800(&mut self, xs: &[u32]) {
        let width = |v: u32| 32 - v.leading_zeros();
        let mut sum = 0u32;
        for (i, &x) in xs.iter().enumerate() {
            let k = match i {
                0..5 => 10,
                5 => width(sum / 10),
                6..64 => width(sum / (i as u32 * 2)),
                _ => width(sum >> 7),
            };
            self.code(x, k);
            sum += x;
            if i >= 64 {
                sum -= xs[i - 64];
            }
        }
    }
    fn channel_3860(&mut self, xs: &[u32], late: bool) {
        let Scale { mut k, mut sum } = Scale::default();
        for &x in xs {
            while late && x >> k >= 16 {
                self.put(0, 16);
                k += 4;
            }
            self.code(x, k);
            sum = sum + x - ((sum + 8) >> 4);
            if k != 0 && sum < 1 << (k + 4) {
                k -= 1;
            } else if sum >= 1 << (k + 5) && k < 24 {
                k += 1;
            }
        }
    }
}

/// One of the adaptive filters from 3.93 on.
fn filter(taps: usize, shift: u32, old: bool, data: &mut [i32]) {
    let (mut weights, mut past, mut steps, mut mean) = (vec![0i16; taps], vec![0i16; taps], vec![0i16; taps], 0i64);
    for v in data {
        let out = *v;
        let at = past.len() - taps;
        let sum = weights.iter().zip(&past[at..]).fold(0i32, |s, (w, p)| s.wrapping_add(*w as i32 * *p as i32));
        *v = out.wrapping_sub(((sum as i64 + (1 << (shift - 1))) >> shift) as i32);
        let to = v.signum() as i16;
        weights.iter_mut().zip(&steps[at..]).for_each(|(w, s)| *w = w.wrapping_add(s * to));
        past.push(out.clamp(-32768, 32767) as i16);
        let size = out.unsigned_abs() as i64;
        let new = if old {
            4
        } else if size > mean * 3 {
            32
        } else if size > mean * 4 / 3 {
            16
        } else {
            8
        };
        mean += (size - mean) / 16;
        steps.push(new * out.signum() as i16);
        let n = steps.len() - 1;
        for back in if old { &[4, 8][..] } else { &[1, 2, 8] } {
            steps[n - back] >>= 1;
        }
    }
}

/// What the last predictor from 3.95 on needs to give `y` and `x`: with 0 it gives the prediction.
fn last_two(wide: bool, y: &mut [i32], x: &mut [i32]) {
    if wide {
        let mut s = [Wide::default(); 2];
        for (y, x) in y.iter_mut().zip(x) {
            let (mut p, mut q, mut t) = ([0], [0], s);
            Wide::stereo(&mut t, &mut p, &mut q);
            let a = y.wrapping_sub(p[0]);
            // The second channel's depends on the first one's output.
            (p, q, t) = ([a], [0], s);
            Wide::stereo(&mut t, &mut p, &mut q);
            q = [x.wrapping_sub(q[0])];
            let b = q[0];
            Wide::stereo(&mut s, &mut [a], &mut q);
            (*y, *x) = (a, b);
        }
    } else {
        let [mut s, mut t] = [Stage::default(); 2];
        for (y, x) in y.iter_mut().zip(x) {
            let (out, before) = (*y, t.out);
            *y = out.wrapping_sub(s.clone().next(0, before));
            s.next(*y, before);
            let other = out;
            let out = *x;
            *x = out.wrapping_sub(t.clone().next(0, other));
            t.next(*x, other);
        }
    }
}

fn last_one(wide: bool, data: &mut [i32]) {
    if wide {
        let mut s = Wide::default();
        for v in data {
            let mut p = [0];
            s.clone().mono(&mut p);
            *v = v.wrapping_sub(p[0]);
            s.mono(&mut [*v]);
        }
    } else {
        let mut s = Stage::default();
        for v in data {
            *v = v.wrapping_sub(s.clone().next(0, 0));
            s.next(*v, 0);
        }
    }
}

fn last_early(data: &mut [i32]) {
    let mut s = Stage::default();
    for v in data {
        let mut p = [0];
        s.clone().early(&mut p);
        *v = v.wrapping_sub(p[0]);
        s.early(&mut [*v]);
    }
}

/// A whole channel of a frame before 3.93.
fn last_old(version: u16, level: u16, data: &mut [i32]) {
    let one = |v: i32| if v < 0 { -1 } else { 1 };
    if level == 1000 {
        let (mut w, mut past, mut out) = (375, [0i32; 2], 0);
        for (i, v) in data.iter_mut().enumerate() {
            let p = past[0].wrapping_mul(2).wrapping_sub(past[1]);
            let last: i32 = if i < 3 { *v } else { v.wrapping_sub(out) };
            out = *v;
            if i >= 3 {
                *v = last.wrapping_sub(p.wrapping_mul(w) >> 9);
                w += if *v ^ p > 0 { 1 } else { -1 };
            }
            past = [last, past[0]];
        }
        return;
    }
    let late = version >= 3830;
    let (taps, long, start, shift) = match level {
        2000 => (0, 0, 4, 10),
        3000 => (16, 9, 16, 10),
        _ if late => (256, 12, 256, 11),
        _ => (128, 11, 128, 10),
    };
    let (mut a, mut b, mut p, mut q, mut before) = ([0i32; 3], [0i32; 2], [64, 115, 64], [740, 0], 0i32);
    for (i, v) in data.iter_mut().enumerate() {
        let out = *v;
        let (first, second);
        if i < start {
            *v = out.wrapping_sub(before);
            (first, second) = (*v, *v);
        } else {
            let e = [b[0].wrapping_mul(2).wrapping_sub(b[1]), b[0]];
            let d = [a[0].wrapping_add(a[2].wrapping_sub(a[1]).wrapping_mul(8)), a[0].wrapping_sub(a[1]).wrapping_mul(2), a[0]];
            second = out.wrapping_sub(before.wrapping_mul(31) >> 5);
            first = second.wrapping_sub(e[0].wrapping_mul(q[0]).wrapping_sub(e[1].wrapping_mul(q[1])) >> shift);
            let sum = d.iter().zip(&p).fold(0i32, |s, (d, p)| s.wrapping_add(d.wrapping_mul(*p)));
            *v = first.wrapping_sub(sum >> 11);
            for (p, (d, by)) in p.iter_mut().zip(d.iter().zip([1, 4, 4])) {
                *p += v.signum() * one(*d) * by;
            }
            q = [q[0] + first.signum() * one(e[0]) * 2, q[1] - first.signum() * one(e[1])];
        }
        before = out;
        a = [first, a[0], a[1]];
        b = [second, b[0]];
    }
    if taps == 0 || taps >= data.len() {
        return;
    }
    let outs = data.to_vec();
    let mut w = vec![0i32; taps];
    for i in taps..data.len() {
        let sum = w.iter().zip(&outs[i - taps..]).fold(0i32, |s, (w, o)| s.wrapping_add(w.wrapping_mul(*o)));
        data[i] = outs[i].wrapping_add(sum >> long);
        let to = data[i].signum();
        w.iter_mut().zip(&outs[i - taps..]).for_each(|(w, o)| *w -= to * one(*o));
    }
    if level == 4000 && late {
        let (mut w, mut past) = ([0i32; 8], [0i32; 8]);
        for v in &mut data[256..] {
            let sum = w.iter().zip(&past).fold(0i32, |s, (w, p)| s.wrapping_add(w.wrapping_mul(*p)));
            *v = v.wrapping_add(sum >> 9);
            w.iter_mut().zip(&past).for_each(|(w, p)| *w -= v.signum() * one(*p));
            past.copy_within(..7, 1);
            past[0] = *v;
        }
    }
}

/// A frame's bytes in their order, without padding, and how many bits they have. `samples` are
/// interleaved, in their own size.
pub fn frame(plan: Plan, samples: &[i32]) -> (Vec<u8>, usize) {
    let Plan { version, level, depth, channels, wide } = plan;
    let raw: Vec<u8> = samples
        .iter()
        .flat_map(|v| {
            let b = v.to_le_bytes();
            if depth == 8 { vec![b[0] ^ 128] } else { b[..depth as usize / 8].to_vec() }
        })
        .collect();
    let sum = crc32fast::hash(&raw);
    let special = version > 3820;
    let mut flags = 0;
    if special && samples.iter().all(|v| *v == 0) {
        flags = SILENCE;
    } else if special && channels == 2 && samples.chunks(2).all(|v| v[0] == v[1]) {
        flags = ALIKE;
    }
    let mut head = Bits::default();
    head.put(if special { sum >> 1 | ((flags != 0) as u32) << 31 } else { sum }, 32);
    if flags != 0 {
        head.put(flags, 32);
    }
    if flags & SILENCE != 0 {
        // FFmpeg wants more to follow.
        head.put(0, 32);
        return (head.out, head.len);
    }

    // The channels, as sum and difference where there are two.
    let mut all: Vec<Vec<i32>> = match (channels, flags) {
        (2, 0) => {
            let y: Vec<i32> = samples.chunks(2).map(|v| v[1] - v[0]).collect();
            let x = samples.chunks(2).map(|v| v[0] + (v[1] - v[0]) / 2).collect();
            vec![y, x]
        }
        (2, _) => vec![samples.chunks(2).map(|v| v[0]).collect()],
        (n, _) => (0..n).map(|c| samples[c..].iter().step_by(n).copied().collect()).collect(),
    };
    if version < 3930 {
        all.iter_mut().for_each(|v| last_old(version, level, v));
        if all.len() == 2 {
            all.swap(0, 1);
        }
    } else {
        if version < 3950 {
            all.iter_mut().for_each(|v| last_early(v));
            if all.len() == 2 {
                all.swap(0, 1);
            }
        } else if let [y, x] = &mut all[..] {
            last_two(wide, y, x);
        } else {
            all.iter_mut().for_each(|v| last_one(wide, v));
        }
        for v in &mut all {
            for &(taps, shift) in FILTERS[level as usize / 1000 - 1].iter().rev() {
                filter(taps, shift, version < 3980, v);
            }
        }
    }
    let all: Vec<Vec<u32>> = all.into_iter().map(|v| v.into_iter().map(|v| if v > 0 { (v as u32) * 2 - 1 } else { v.unsigned_abs().wrapping_mul(2) }).collect()).collect();

    if version < 3900 {
        for v in &all {
            if version < 3860 { head.channel_3800(v) } else { head.channel_3860(v, version > 3880) }
        }
        return (head.out, head.len);
    }
    let mut out = head.out;
    // This byte is ignored.
    out.push(0x55);
    let mut c = Ranges { out, low: 0, range: 1 << 31 };
    let mut scales = vec![Scale::default(); all.len()];
    if version < 3930 {
        for (i, v) in all.iter().enumerate() {
            if i > 0 {
                c.next_channel();
            }
            v.iter().for_each(|x| c.value_3900(*x, &mut scales[i], version < 3910));
        }
    } else {
        for i in 0..all[0].len() {
            for (v, s) in all.iter().zip(&mut scales) {
                if version < 3990 { c.value_3900(v[i], s, false) } else { c.value_3990(v[i], s) }
            }
        }
    }
    (0..4).for_each(|_| c.shift());
    let len = c.out.len() * 8;
    (c.out, len)
}

/// Bytes in their order as words of 32 bits.
fn words(bytes: &[u8]) -> Vec<u8> {
    bytes.chunks(4).flat_map(|w| std::array::from_fn::<u8, 4, _>(|i| *w.get(3 - i).unwrap_or(&0))).collect()
}

/// A frame as FFmpeg's demuxer gives it, with `skip` other bytes (bits before 3.81) in front.
pub fn packet(plan: Plan, skip: u32, samples: &[i32]) -> Vec<u8> {
    let mut b = Bits::default();
    let (bytes, len) = frame(plan, samples);
    (0..if plan.version < 3810 { skip } else { skip * 8 }).for_each(|i| b.put(i & 1, 1));
    append(&mut b, &bytes, len);
    let frames = (samples.len() / plan.channels) as u32;
    [&frames.to_le_bytes()[..], &skip.to_le_bytes(), &words(&b.out)].concat()
}

fn append(b: &mut Bits, bytes: &[u8], len: usize) {
    if b.len % 8 == 0 {
        b.out.extend_from_slice(bytes);
        b.len += len;
    } else {
        for i in 0..len {
            b.put((bytes[i / 8] >> (7 - i % 8) & 1) as u32, 1);
        }
    }
}

/// How many samples each version has in a frame. From 3.98 on the file says.
#[cfg(test)]
pub fn frame_length(version: u16, level: u16) -> usize {
    match version {
        3950.. => 73728 * 4,
        3900.. => 73728,
        _ if level >= 4000 => 73728,
        _ => 9216,
    }
}

/// A whole file. `header` and `tail` are what the WAV file had around its samples; without a header
/// the file says that one is to be made.
#[cfg(test)]
pub fn file(plan: Plan, rate: u32, samples: &[i32], per_frame: usize, header: &[u8], tail: &[u8]) -> Vec<u8> {
    let Plan { version, level, depth, channels, .. } = plan;
    let per_frame = if version >= 3980 { per_frame } else { frame_length(version, level) };
    let mut stream = Bits::default();
    let mut starts = vec![];
    for s in samples.chunks(per_frame * channels) {
        if version >= 3810 {
            // Whole bytes.
            stream.len = stream.out.len() * 8;
        }
        starts.push(stream.len);
        let (bytes, len) = frame(plan, s);
        append(&mut stream, &bytes, len);
    }
    let audio = words(&stream.out);
    let last = samples.len() / channels - (starts.len() - 1) * per_frame;
    let mut out = b"MAC ".to_vec();
    let mut put = |v: u32, bytes: usize| out.extend_from_slice(&v.to_le_bytes()[..bytes]);
    put(version as u32, 2);
    let make = if header.is_empty() { 32 } else { 0 };
    let first;
    if version >= 3980 {
        first = 52 + 24 + starts.len() * 4 + header.len();
        put(0, 2);
        for v in [52, 24, starts.len() * 4, header.len(), audio.len(), 0, tail.len(), 0, 0, 0, 0] {
            put(v as u32, 4);
        }
        put(level as u32, 2);
        put(make, 2);
        [per_frame, last, starts.len()].iter().for_each(|v| put(*v as u32, 4));
        put(depth, 2);
        put(channels as u32, 2);
        put(rate, 4);
    } else {
        // With a peak level and the number of places to seek to.
        first = 40 + header.len() + starts.len() * 4 + if version < 3810 { starts.len() } else { 0 };
        put(level as u32, 2);
        put(make | 2 | 4 | 16 | match depth { 8 => 1, 24 => 8, _ => 0 }, 2);
        put(channels as u32, 2);
        for v in [rate as usize, header.len(), tail.len(), starts.len(), last, 0, starts.len()] {
            put(v as u32, 4);
        }
        out.extend_from_slice(header);
    }
    for s in &starts {
        let at = if version < 3810 { s / 32 * 4 } else { s / 8 };
        out.extend_from_slice(&((first + at) as u32).to_le_bytes());
    }
    if version < 3810 {
        out.extend(starts.iter().map(|s| (s % 32) as u8));
    }
    if version >= 3980 {
        out.extend_from_slice(header);
    }
    assert_eq!(out.len(), first);
    [&out[..], &audio, tail].concat()
}
