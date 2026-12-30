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

//! One frame on x86-64 with AVX2.
//!
//! The range coder gives the values of range.rs without divisions in the chain that each value waits
//! for, and without branches on what the music is like.

use super::range::*;
use std::arch::x86_64::*;

/// Of the first eight symbols: the frequencies up to the end of each, as 16-bit numbers in every other
/// place of each half, and one over how often it comes.
struct Table {
    ends: [u16; 16],
    inverses: [f64; 8],
}

const fn table(counts: &[u32; 22]) -> Table {
    let mut t = Table { ends: [0; 16], inverses: [0.0; 8] };
    let mut i = 0;
    while i < 8 {
        // The lower four of each half are what `unpacklo` takes.
        t.ends[i % 4 + i / 4 * 8] = counts[i + 1] as u16;
        t.inverses[i] = 1.0 / (counts[i + 1] - counts[i]) as f64;
        i += 1;
    }
    t
}
static T_3970: Table = table(&COUNTS_3970);
static T_3980: Table = table(&COUNTS_3980);

/// A little less than one: what is made of it is right or one too small, never too large.
const LESS: f64 = 1.0 - 1.0 / (1u64 << 40) as f64;
/// One over how far each number of whole bytes makes a range larger.
static SMALLER: [f64; 4] = [1.0, 1.0 / 256.0, 1.0 / 65536.0, 1.0 / 16777216.0];
/// The largest number of parts for which their size is always larger than it.
const FEW: u32 = 1 << 11;

/// The scale of a channel. For 3.99 with what a range is divided by, one over it, and hardly more.
#[derive(Clone, Copy)]
struct Quick {
    scale: Scale,
    pivot: u32,
    inverse: f64,
}

impl Quick {
    #[inline(always)]
    fn new<const NEW: bool>(scale: Scale) -> Self {
        let mut q = Quick { scale, pivot: 0, inverse: 0.0 };
        q.renew::<NEW>();
        q
    }
    #[inline(always)]
    fn renew<const NEW: bool>(&mut self) {
        if NEW {
            self.pivot = (self.scale.sum >> 5).max(1);
            self.inverse = (1.0 + 4.0 * f64::EPSILON) / self.pivot as f64;
        } else {
            self.pivot = 1 << self.scale.k.saturating_sub(1);
        }
    }
    #[inline(always)]
    fn follow<const NEW: bool>(&mut self, x: u32) {
        let sum = self.scale.sum;
        if NEW {
            self.scale.sum = sum.wrapping_add((x.wrapping_add(1) >> 1).wrapping_sub(sum.wrapping_add(16) >> 5));
        } else {
            self.scale.follow(x);
        }
        self.renew::<NEW>();
    }
}

/// `Coder::value_3990`, or `value_3900` if not `NEW`.
#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
fn value<const NEW: bool>(c: &mut Coder, data: &[u8], q: &mut Quick) -> i32 {
    let t = if NEW { &T_3980 } else { &T_3970 };
    c.refill(data);
    c.normalize();
    let part = c.range >> 16;
    let inverse = LESS / part as f64;
    // Where each symbol ends, all at once.
    // SAFETY: there are sixteen numbers.
    let ends = unsafe { _mm256_loadu_si256(t.ends.as_ptr().cast()) };
    let parts = _mm256_broadcastw_epi16(_mm_cvtsi32_si128(part as i32));
    let ends = _mm256_unpacklo_epi16(_mm256_mullo_epi16(parts, ends), _mm256_mulhi_epu16(parts, ends));
    let above = _mm256_cmpgt_epi32(ends, _mm256_set1_epi32(c.low as i32));
    let symbol = (_mm256_movemask_ps(_mm256_castsi256_ps(above)) as u32).trailing_zeros();
    if symbol > 7 || q.pivot >= 1 << 16 {
        let x = rare::<NEW>(c, data, q);
        q.follow::<NEW>(x);
        return signed(x);
    }
    let mut from = [0u32; 10];
    // SAFETY: there is room for nine numbers.
    unsafe { _mm256_storeu_si256(from.as_mut_ptr().add(1).cast(), ends) };
    let s = symbol as usize & 7;
    c.low = c.low.wrapping_sub(from[s]);
    c.range = from[s + 1].wrapping_sub(from[s]);
    let n = c.normalize();

    let part = if NEW { (c.range as i64 as f64 * q.inverse) as i64 as u32 } else { c.range >> q.scale.k.saturating_sub(1) };
    let low = c.low as i64 as f64;
    let v = if q.pivot < FEW {
        // `low * pivot / range`, whose inverse is known without another division.
        low * (inverse * t.inverses[s] * (SMALLER[n as usize / 8 & 3] * q.pivot as f64))
    } else {
        low / part as i64 as f64
    };
    let v = truncated(v);
    let left = c.low.wrapping_sub(v.wrapping_mul(part));
    let (less, more) = left.overflowing_sub(part);
    c.low = if more { left } else { less };
    c.range = part;
    let v = v + !more as u32;
    let x = if NEW { symbol.wrapping_mul(q.pivot).wrapping_add(v) } else { (symbol << q.scale.k.saturating_sub(1)).wrapping_add(v) };
    q.follow::<NEW>(x);
    signed(x)
}

#[inline]
#[target_feature(enable = "avx2")]
fn truncated(v: f64) -> u32 {
    _mm_cvttsd_si64(_mm_set_sd(v)) as u32
}

/// Whatever is rare, in the plain way.
#[cold]
#[inline(never)]
fn rare<const NEW: bool>(c: &mut Coder, data: &[u8], q: &Quick) -> u32 {
    if NEW {
        c.plain_3990(data, q.pivot)
    } else {
        c.plain_3900(data, q.scale.k, false)
    }
}

/// `Coder::read_3990`, or `read_3900` for 3.93 to 3.98.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
pub fn read<const NEW: bool>(coder: &mut Coder, data: &[u8], scales: &mut [Scale], out: &mut [&mut [i32]]) {
    let mut c = *coder;
    let mut quick = [Quick::new::<NEW>(Scale::default()); super::MOST_CHANNELS as usize];
    let quick = &mut quick[..scales.len()];
    quick.iter_mut().zip(&*scales).for_each(|(q, s)| *q = Quick::new::<NEW>(*s));
    for i in 0..out[0].len() {
        // The only call, so that it is compiled into the loop and the coder stays in registers.
        for (q, out) in quick.iter_mut().zip(out.iter_mut()) {
            out[i] = value::<NEW>(&mut c, data, q);
        }
    }
    scales.iter_mut().zip(quick).for_each(|(s, q)| *s = q.scale);
    *coder = c;
}

/// `predict::Pair` for x86-64: the older seven terms of a channel are in a vector, and the two that
/// have to wait for the other channel's last output are not.
#[derive(Clone, Copy)]
pub struct Pair {
    channels: [Half; 2],
}

#[derive(Clone, Copy)]
struct Half {
    /// Its last value and the newest difference between them.
    last: i32,
    step: i32,
    /// The last value and three differences, the newest first; four differences; and these as they were
    /// before the newest, which are for the other channel, but the fourth.
    mine: __m128i,
    steps: __m128i,
    older: __m128i,
    /// The weights of `mine` and of the other channel's `older`.
    weights: __m256i,
    /// Those of the other channel's last value and newest difference.
    newest: __m128i,
    out: i32,
}

impl Pair {
    #[target_feature(enable = "avx2")]
    pub fn new() -> Self {
        let ([a, b, c, d], zero) = (super::predict::FIRST, _mm_setzero_si128());
        let half = Half { last: 0, step: 0, mine: zero, steps: zero, older: zero, weights: _mm256_setr_epi32(a, b, c, d, 0, 0, 0, 0), newest: zero, out: 0 };
        Pair { channels: [half; 2] }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
    pub fn run(&mut self, y: &mut [i32], x: &mut [i32]) {
        let [mut a, mut b] = self.channels;
        for (y, x) in y.iter_mut().zip(x) {
            next(&mut a, &b, y);
            next(&mut b, &a, x);
        }
        self.channels = [a, b];
    }
}

#[inline]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe,fma,popcnt")]
fn next(own: &mut Half, other: &Half, value: &mut i32) {
    let v = *value;
    let past = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(own.mine), other.older);
    let sum = _mm256_mullo_epi32(own.weights, past);
    let newest = _mm_cvtsi128_si64(own.newest);
    // The last weight has no use, and stays zero.
    // SAFETY: any four bytes will do.
    let all = _mm256_castps_si256(unsafe { _mm256_broadcast_ss(&*(value as *const i32).cast()) });
    let to = _mm256_sign_epi32(_mm256_setr_epi32(1, 1, 1, 1, 1, 1, 1, 0), all);
    own.weights = _mm256_add_epi32(own.weights, _mm256_sign_epi32(to, past));
    own.newest = _mm_add_epi32(own.newest, _mm_sign_epi32(_mm256_castsi256_si128(to), other.mine));
    // The other channel's terms count half, but only their whole sum is rounded.
    let sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32::<0xee>(sum));
    let sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32::<0x55>(sum));
    let a = _mm_cvtsi128_si32(_mm256_castsi256_si128(sum));
    let b = _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(sum));
    let b = b.wrapping_add(alone(newest as i32).wrapping_mul(other.last)).wrapping_add(alone((newest >> 32) as i32).wrapping_mul(other.step));
    let last = v.wrapping_add(a.wrapping_add(b >> 1) >> 10);
    own.step = last.wrapping_sub(own.last);
    own.last = last;
    own.out = last.wrapping_add(alone(own.out.wrapping_mul(31)) >> 5);
    *value = own.out;

    let new = _mm_cvtsi32_si128(last);
    let step = _mm_sub_epi32(new, own.mine);
    own.older = own.steps;
    own.steps = _mm_blend_epi32::<1>(_mm_shuffle_epi32::<0x90>(own.steps), step);
    own.mine = _mm_blend_epi32::<1>(_mm_shuffle_epi32::<0x90>(own.steps), new);
}

/// The same number, which the compiler can't put into a vector with its neighbour: that is slower.
#[inline(always)]
fn alone(mut v: i32) -> i32 {
    // SAFETY: it does nothing.
    unsafe { std::arch::asm!("/* {v:e} */", v = inout(reg) v, options(pure, nomem, nostack, preserves_flags)) };
    v
}
