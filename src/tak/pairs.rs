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

// Ported to Rust for barfoo from FFmpeg 9.1's libavcodec/takdec.c and takdsp.c, the latter
// Copyright (c) 2015 Paul B Mahol. See COPYING.DTS for the LGPL text.

//! What is left to do once the predictors have done theirs: pairs of channels, sums and the output.

use super::Pair;

/// Undo what was done to a pair of channels. Their first samples have nothing to do with each other.
pub fn undo(p: &Pair, first: &mut [i32], second: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if super::avx2() {
        // SAFETY: asked just now.
        return unsafe { super::x86::undo(p, first, second) };
    }
    undo_with(p, &mut first[1..], &mut second[1..]);
}

/// The same without the first samples, compiled for what the caller is.
#[inline(always)]
pub fn undo_with(p: &Pair, first: &mut [i32], second: &mut [i32]) {
    match p.mode {
        1 => second.iter_mut().zip(first).for_each(|(b, a)| *b = a.wrapping_add(*b)),
        2 => first.iter_mut().zip(second).for_each(|(a, b)| *a = b.wrapping_sub(*a)),
        3 => first.iter_mut().zip(second).for_each(|(a, b)| {
            *a = a.wrapping_sub(*b >> 1);
            *b = a.wrapping_add(*b);
        }),
        4 => scaled(second, first, p),
        5 => scaled(first, second, p),
        6 => filtered(second, first, p),
        7 => filtered(first, second, p),
        _ => {}
    }
}

/// `to` is the difference to a multiple of the other channel.
#[inline(always)]
fn scaled(to: &mut [i32], from: &[i32], p: &Pair) {
    for (a, b) in to.iter_mut().zip(from) {
        let part = p.factor.wrapping_mul(b >> p.shift).wrapping_add(128) >> 8;
        *a = (part << p.shift).wrapping_sub(*a);
    }
}

/// `to` is the difference to the other channel through a filter, which has as many taps before a sample as
/// from it on.
#[inline(always)]
pub fn filtered(to: &mut [i32], from: &[i32], p: &Pair) {
    let count = if p.long { 16 } else { 8 };
    ends(to, from, p, count);
    let end = to.len() - (count - 1);
    // By the number of taps, so that the compiler knows it.
    if p.long { middle::<16>(to, from, p, 0, end) } else { middle::<8>(to, from, p, 0, end) }
}

/// Those samples that the filter doesn't reach may be plain differences.
pub fn ends(to: &mut [i32], from: &[i32], p: &Pair, count: usize) {
    let n = to.len();
    let add = |to: &mut [i32], from: &[i32]| to.iter_mut().zip(from).for_each(|(a, b)| *a = a.wrapping_add(*b));
    if p.begin {
        add(&mut to[..count / 2], &from[..count / 2]);
    }
    if p.end {
        let at = n - (count - 1) + count / 2;
        add(&mut to[at..], &from[at..]);
    }
}

/// Those that it does, from one to another of them.
#[inline(always)]
pub fn middle<const N: usize>(to: &mut [i32], from: &[i32], p: &Pair, start: usize, end: usize) {
    let taps: &[i16; N] = p.taps[..N].try_into().unwrap();
    let mut seen = [0i16; 256 + 16];
    let mut at = start;
    while at < end {
        let n = (end - at).min(256);
        for (s, v) in seen.iter_mut().zip(&from[at..at + n + N - 1]) {
            *s = (v >> p.shift) as i16;
        }
        for (a, s) in to[at + N / 2..at + N / 2 + n].iter_mut().zip(seen.windows(N)) {
            let s: &[i16; N] = s.try_into().unwrap();
            let sum = s.iter().zip(taps).fold(1i32 << 9, |sum, (s, t)| sum.wrapping_add(*s as i32 * *t as i32));
            *a = ((sum >> 10).clamp(-8192, 8191) << p.shift).wrapping_sub(*a);
        }
        at += n;
    }
}

/// Sum differences of the first, second or third order.
pub fn sum(order: u32, v: &mut [i32]) {
    match (order, v) {
        (1, v) => {
            let mut a = 0i32;
            for v in v {
                a = a.wrapping_add(*v);
                *v = a;
            }
        }
        // The first samples aren't differences of as high an order.
        (2, [first, v @ ..]) => {
            let (mut a, mut b) = (*first, 0i32);
            for v in v {
                b = b.wrapping_add(*v);
                a = a.wrapping_add(b);
                *v = a;
            }
        }
        (3, [first, second, v @ ..]) => {
            let (mut b, mut c) = (*second, 0i32);
            let mut a = first.wrapping_add(b);
            *second = a;
            for v in v {
                c = c.wrapping_add(*v);
                b = b.wrapping_add(c);
                a = a.wrapping_add(b);
                *v = a;
            }
        }
        _ => {}
    }
}

/// Append the channels to `out`, side by side, each shifted up by its number of bits.
pub fn interleave(planes: &[&[i32]], up: &[u32; 6], out: &mut Vec<i32>) {
    let start = out.len();
    let all = planes[0].len() * planes.len();
    #[cfg(target_arch = "x86_64")]
    if super::avx2() && planes.iter().all(|p| p.len() == planes[0].len()) {
        out.reserve(all);
        // SAFETY: asked just now. There is room for all that is written.
        unsafe {
            super::x86::interleave(planes, up, out.as_mut_ptr().add(start));
            out.set_len(start + all);
        }
        return;
    }
    out.resize(start + all, 0);
    let out = &mut out[start..];
    match planes {
        [a] => out.iter_mut().zip(*a).for_each(|(to, a)| *to = a << up[0]),
        [a, b] => {
            for (to, (a, b)) in out.as_chunks_mut::<2>().0.iter_mut().zip(a.iter().zip(*b)) {
                *to = [a << up[0], b << up[1]];
            }
        }
        _ => {
            for (c, plane) in planes.iter().enumerate() {
                for (to, v) in out[c..].iter_mut().step_by(planes.len()).zip(*plane) {
                    *to = v << up[c];
                }
            }
        }
    }
}
