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

//! The predictors of versions before 3.93, after apedec.c. The channels of these come one after the
//! other in each frame.

/// -1 for negative numbers, otherwise 1, times `to`.
#[inline(always)]
fn side(v: i32, to: i32) -> i32 {
    if v < 0 { -to } else { to }
}

#[inline(always)]
fn times(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}

/// Undoes the predictions over a channel's whole frame.
pub fn channel(version: u16, level: u16, data: &mut [i32]) {
    let late = version >= 3830;
    match level {
        1000 => fast(data),
        2000 => usual(data, 4, 10),
        3000 => {
            long::<16>(data, 9);
            usual(data, 16, 10);
        }
        _ if late => {
            if let Some(rest) = data.get_mut(256..) {
                short(rest);
            }
            long::<256>(data, 12);
            usual(data, 256, 11);
        }
        _ => {
            long::<128>(data, 11);
            usual(data, 128, 10);
        }
    }
}

fn fast(data: &mut [i32]) {
    let (mut last, mut before, mut out, mut weight) = (0i32, 0i32, 0i32, 375i32);
    for (i, v) in data.iter_mut().enumerate() {
        let new = if i < 3 {
            out = *v;
            *v
        } else {
            let p = last.wrapping_mul(2).wrapping_sub(before);
            let new = v.wrapping_add(times(p, weight) >> 9);
            weight += if *v ^ p > 0 { 1 } else { -1 };
            out = out.wrapping_add(new);
            new
        };
        (before, last) = (last, new);
        *v = out;
    }
}

/// `start` samples are only sums.
fn usual(data: &mut [i32], start: usize, shift: u32) {
    // The last three values of the first stage and two of the second.
    let (mut a, mut b) = ([0i32; 3], [0i32; 2]);
    let (mut p, mut q) = ([64, 115, 64], [740, 0]);
    let mut out = 0i32;
    for (i, v) in data.iter_mut().enumerate() {
        let (first, second);
        if i < start {
            (first, second) = (*v, *v);
            out = out.wrapping_add(*v);
        } else {
            let d = [a[0].wrapping_add(times(a[2].wrapping_sub(a[1]), 8)), times(a[0].wrapping_sub(a[1]), 2), a[0]];
            let e = [times(b[0], 2).wrapping_sub(b[1]), b[0]];
            let sum = times(d[0], p[0]).wrapping_add(times(d[1], p[1])).wrapping_add(times(d[2], p[2]));
            let to = v.signum();
            p = [p[0] + side(d[0], to), p[1] + side(d[1], 4 * to), p[2] + side(d[2], 4 * to)];
            first = v.wrapping_add(sum >> 11);
            let sum = times(e[0], q[0]).wrapping_sub(times(e[1], q[1]));
            let to = first.signum();
            q = [q[0] + side(e[0], 2 * to), q[1] - side(e[1], to)];
            second = first.wrapping_add(sum >> shift);
            out = second.wrapping_add(times(out, 31) >> 5);
        }
        a = [first, a[0], a[1]];
        b = [second, b[0]];
        *v = out;
    }
}

/// Eight weights, on what comes in.
fn short(data: &mut [i32]) {
    let (mut past, mut weights) = ([0i32; 8], [0i32; 8]);
    for v in data {
        let to = v.signum();
        let mut sum = 0i32;
        for (w, p) in weights.iter_mut().zip(past) {
            sum = sum.wrapping_add(times(p, *w));
            *w -= side(p, to);
        }
        past.copy_within(..7, 1);
        past[0] = *v;
        *v = v.wrapping_sub(sum >> 9);
    }
}

/// `N` weights, on what comes out.
fn long<const N: usize>(data: &mut [i32], shift: u32) {
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
        // SAFETY: the processor has it.
        return unsafe { super::x86::long::<N>(data, shift) };
    }
    long_plain::<N>(data, shift)
}

#[inline(always)]
pub fn long_plain<const N: usize>(data: &mut [i32], shift: u32) {
    let mut weights = [0i32; N];
    for i in N..data.len() {
        let (past, rest) = data[i - N..].split_at_mut(N);
        let to = rest[0].signum();
        let mut sum = 0i32;
        for (w, p) in weights.iter_mut().zip(past.iter()) {
            sum = sum.wrapping_add(times(*p, *w));
            *w -= times(p >> 31 | 1, to);
        }
        rest[0] = rest[0].wrapping_sub(sum >> shift);
    }
}
