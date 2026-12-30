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

//! The last predictors of all versions, after apedec.c: a few weights for a channel's own past, and
//! from 3.95 on for the other channel's too.

/// -1, 0 or 1.
#[inline(always)]
fn sign(v: i32) -> i32 {
    v.signum()
}

/// `v` times 31/32, rounded down.
#[inline(always)]
fn most(v: i32) -> i32 {
    v.wrapping_mul(31) >> 5
}

/// A channel's state from 3.93 on. The newest are first.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Stage {
    /// Its last value and three differences, and their weights.
    pub own: [i32; 4],
    pub own_weights: [i32; 4],
    /// The same of the other channel, with a difference more.
    pub other: [i32; 5],
    pub other_weights: [i32; 5],
    /// The last value of the other channel as it came.
    pub before: i32,
    /// The last output.
    pub out: i32,
}

/// The weights a frame begins with.
pub const FIRST: [i32; 4] = [360, 317, -109, 98];

impl Default for Stage {
    fn default() -> Self {
        Stage { own: [0; 4], own_weights: FIRST, other: [0; 5], other_weights: [0; 5], before: 0, out: 0 }
    }
}

impl Stage {
    /// From 3.95 on. `other` is the other channel's last output.
    #[inline(always)]
    pub fn next(&mut self, v: i32, other: i32) -> i32 {
        let a = self.own.iter().zip(&self.own_weights).fold(0i32, |s, (x, w)| s.wrapping_add(x.wrapping_mul(*w)));
        let first = other.wrapping_sub(most(self.before));
        self.before = other;
        let o = [first, first.wrapping_sub(self.other[0]), self.other[1], self.other[2], self.other[3]];
        let b = o.iter().zip(&self.other_weights).fold(0i32, |s, (x, w)| s.wrapping_add(x.wrapping_mul(*w)));
        let last = v.wrapping_add(a.wrapping_add(b >> 1) >> 10);
        let to = sign(v);
        for (w, x) in self.own_weights.iter_mut().zip(self.own) {
            *w = w.wrapping_add(sign(x) * to);
        }
        for (w, x) in self.other_weights.iter_mut().zip(o) {
            *w = w.wrapping_add(sign(x) * to);
        }
        self.other = o;
        self.own = [last, last.wrapping_sub(self.own[0]), self.own[1], self.own[2]];
        self.out = last.wrapping_add(most(self.out));
        self.out
    }

    pub fn mono(&mut self, data: &mut [i32]) {
        let mut s = *self;
        for v in data {
            *v = s.next(*v, 0);
        }
        *self = s;
    }

    /// 3.93 and 3.94, which have no weights for the other channel.
    pub fn early(&mut self, data: &mut [i32]) {
        let mut s = *self;
        for v in data {
            let a = s.own.iter().zip(&s.own_weights).fold(0i32, |s, (x, w)| s.wrapping_add(x.wrapping_mul(*w)));
            let last = v.wrapping_add(a >> 9);
            let to = sign(*v);
            for (w, x) in s.own_weights.iter_mut().zip(s.own) {
                *w = w.wrapping_add(if x < 0 { -to } else { to });
            }
            s.own = [last, last.wrapping_sub(s.own[0]), s.own[1], s.own[2]];
            s.out = last.wrapping_add(most(s.out));
            *v = s.out;
        }
        *self = s;
    }
}

/// What of a channel's past the predictors use: its last value, which is what comes out less 31/32 of
/// what came before, and the differences between these, the newest first. With the sign of each.
#[derive(Clone, Copy, Default)]
struct Past {
    last: i32,
    steps: [i32; 4],
    sign: i32,
    signs: [i32; 4],
}

impl Past {
    #[inline(always)]
    fn add(&mut self, last: i32) {
        let step = last.wrapping_sub(self.last);
        let ([a, b, c, _], [i, j, k, _]) = (self.steps, self.signs);
        *self = Past { last, steps: [step, a, b, c], sign: sign(last), signs: [sign(step), i, j, k] };
    }
}

/// A channel's weights, for its own past and the other's.
#[derive(Clone, Copy)]
struct Weights {
    own: [i32; 4],
    other: [i32; 5],
}

impl Default for Weights {
    fn default() -> Self {
        Weights { own: FIRST, other: [0; 5] }
    }
}

impl Weights {
    /// The channel's next value from the difference `v`, and the weights moved.
    #[inline(always)]
    fn next(&mut self, v: i32, own: &Past, other: &Past) -> i32 {
        let (w, o) = (&mut self.own, &mut self.other);
        let a = w[0].wrapping_mul(own.last).wrapping_add(w[1].wrapping_mul(own.steps[0])).wrapping_add(w[2].wrapping_mul(own.steps[1])).wrapping_add(w[3].wrapping_mul(own.steps[2]));
        let b = o[0].wrapping_mul(other.last).wrapping_add(o[1].wrapping_mul(other.steps[0]));
        let b = o[2].wrapping_mul(other.steps[1]).wrapping_add(o[3].wrapping_mul(other.steps[2])).wrapping_add(o[4].wrapping_mul(other.steps[3])).wrapping_add(b);
        let to = sign(v);
        w[0] = w[0].wrapping_add(own.sign * to);
        w[1] = w[1].wrapping_add(own.signs[0] * to);
        w[2] = w[2].wrapping_add(own.signs[1] * to);
        w[3] = w[3].wrapping_add(own.signs[2] * to);
        o[0] = o[0].wrapping_add(other.sign * to);
        o[1] = o[1].wrapping_add(other.signs[0] * to);
        o[2] = o[2].wrapping_add(other.signs[1] * to);
        o[3] = o[3].wrapping_add(other.signs[2] * to);
        o[4] = o[4].wrapping_add(other.signs[3] * to);
        v.wrapping_add(a.wrapping_add(b >> 1) >> 10)
    }
}

/// Both channels from 3.95 on.
pub enum Pair {
    Plain(Plain),
    #[cfg(target_arch = "x86_64")]
    Avx2(super::one::Pair),
}

impl Pair {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        if super::x86::avx2() {
            // SAFETY: the processor has it.
            return Pair::Avx2(unsafe { super::one::Pair::new() });
        }
        Pair::Plain(Plain::default())
    }

    pub fn run(&mut self, y: &mut [i32], x: &mut [i32]) {
        match self {
            Pair::Plain(p) => p.run(y, x),
            // SAFETY: `new` made it only where the processor has all it needs.
            #[cfg(target_arch = "x86_64")]
            Pair::Avx2(p) => unsafe { p.run(y, x) },
        }
    }
}

/// `Stage::next` by turns. Each channel needs the other's past, which is kept once.
#[derive(Clone, Copy, Default)]
pub struct Plain {
    past: [Past; 2],
    weights: [Weights; 2],
    out: [i32; 2],
}

impl Plain {
    fn run(&mut self, y: &mut [i32], x: &mut [i32]) {
        let Plain { past: [mut a, mut b], weights: [mut p, mut q], out: [mut left, mut right] } = *self;
        for (y, x) in y.iter_mut().zip(x) {
            let last = p.next(*y, &a, &b);
            a.add(last);
            left = last.wrapping_add(most(left));
            *y = left;
            let last = q.next(*x, &b, &a);
            b.add(last);
            right = last.wrapping_add(most(right));
            *x = right;
        }
        *self = Plain { past: [a, b], weights: [p, q], out: [left, right] };
    }
}

/// The same in 64 bits, as one version of the encoder made 24-bit files.
#[derive(Clone, Copy)]
pub struct Wide {
    own: [i64; 4],
    own_weights: [i64; 4],
    other: [i64; 5],
    other_weights: [i64; 5],
    before: i64,
    out: i64,
}

impl Default for Wide {
    fn default() -> Self {
        Wide { own: [0; 4], own_weights: FIRST.map(|w| w as i64), other: [0; 5], other_weights: [0; 5], before: 0, out: 0 }
    }
}

impl Wide {
    fn next(&mut self, v: i32, other: i64) -> i64 {
        let sum = |x: &[i64], w: &[i64]| x.iter().zip(w).fold(0i64, |s, (x, w)| s.wrapping_add(x.wrapping_mul(*w)));
        let a = sum(&self.own, &self.own_weights);
        let first = other.wrapping_sub(self.before.wrapping_mul(31) >> 5);
        self.before = other;
        let o = [first, first.wrapping_sub(self.other[0]), self.other[1], self.other[2], self.other[3]];
        let b = sum(&o, &self.other_weights);
        let last = (v as i64).wrapping_add(a.wrapping_add(b >> 1) >> 10);
        let to = v.signum() as i64;
        for (w, x) in self.own_weights.iter_mut().zip(self.own) {
            *w = w.wrapping_add((x as i32).signum() as i64 * to);
        }
        for (w, x) in self.other_weights.iter_mut().zip(o) {
            *w = w.wrapping_add((x as i32).signum() as i64 * to);
        }
        self.other = o;
        self.own = [last, last.wrapping_sub(self.own[0]), self.own[1], self.own[2]];
        self.out = last.wrapping_add(self.out.wrapping_mul(31) >> 5);
        self.out
    }

    pub fn mono(&mut self, data: &mut [i32]) {
        for v in data {
            *v = self.next(*v, 0) as i32;
        }
    }

    pub fn stereo(stages: &mut [Wide; 2], y: &mut [i32], x: &mut [i32]) {
        let [a, b] = stages;
        for (y, x) in y.iter_mut().zip(x) {
            *y = a.next(*y, b.out) as i32;
            *x = b.next(*x, a.out) as i32;
        }
    }
}
