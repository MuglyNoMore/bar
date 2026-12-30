// After Apple's reference decoder, dp_dec.c (Apple Lossless, https://github.com/macosforge/alac). Changed for
// barfoo: any order in one form, the oldest sample first, one step for both signs of a residual.
//
// Copyright (c) 2011 Apple Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0: see COPYING.alac at the root of this repository for the
// full text.

//! The predictors. What is predicted is the difference to the sample before all those that are looked at. After
//! each sample the coefficients move by one towards what would have been better, the one for the oldest sample
//! first, until that makes up for the residual.

use super::Channel;

/// The order that stands for a plain sum.
pub const SUM: usize = 31;

/// Makes samples of `width` bits of all channels' residuals.
pub fn all<const N: usize>(channels: &mut [Channel; N], width: u32, samples: &mut [[i32; N]]) {
    for (c, ch) in channels.iter_mut().enumerate() {
        one(ch, width, samples, c);
    }
}

/// One channel's. Leaves `ch` as it is after them.
pub fn one<const N: usize>(ch: &mut Channel, width: u32, samples: &mut [[i32; N]], c: usize) {
    if ch.twice {
        sum(width, samples, c);
    }
    match ch.order {
        0 => {}
        4 => run::<4, N>(ch, width, samples, c),
        5 => run::<5, N>(ch, width, samples, c),
        6 => run::<6, N>(ch, width, samples, c),
        8 => run::<8, N>(ch, width, samples, c),
        SUM => sum(width, samples, c),
        _ => any(ch, width, samples, c),
    }
}

#[inline(always)]
fn cut(v: i32, spare: u32) -> i32 {
    v << spare >> spare
}

pub fn sum<const N: usize>(width: u32, samples: &mut [[i32; N]], c: usize) {
    let spare = 32 - width;
    let mut last: Option<i32> = None;
    for v in samples {
        v[c] = last.map_or(v[c], |last| cut(last.wrapping_add(v[c]), spare));
        last = Some(v[c]);
    }
}

/// The first samples, which have too few before them: sums.
pub fn begin<const N: usize>(order: usize, width: u32, samples: &mut [[i32; N]], c: usize) {
    let n = samples.len().min(order + 1);
    sum(width, &mut samples[..n], c);
}

fn run<const O: usize, const N: usize>(ch: &mut Channel, width: u32, samples: &mut [[i32; N]], c: usize) {
    begin(O, width, samples, c);
    let Some((first, rest)) = samples.split_at_mut_checked(O + 1) else { return };
    // The oldest first, also the coefficients.
    let mut top = first[0][c];
    let mut old: [i32; O] = std::array::from_fn(|i| first[i + 1][c]);
    let mut coefs: [i32; O] = std::array::from_fn(|i| ch.coefs[O - 1 - i] as i32);
    let (spare, point) = (32 - width, ch.point);
    let (half, below) = ((1 << point) >> 1, (1 << point) - 1);
    for v in rest {
        let error = v[c];
        let mut total: i32 = half;
        for i in 0..O {
            total = total.wrapping_add(coefs[i].wrapping_mul(old[i].wrapping_sub(top)));
        }
        let new = cut(error.wrapping_add(top).wrapping_add(total >> point), spare);
        v[c] = new;
        // (No branch: how many of them move changes with each sample.)
        let sign = error >> 31;
        let up = sign & below;
        let mut left = error.unsigned_abs() as i64;
        for i in 0..O {
            let d = old[i].wrapping_sub(top);
            let step = (d.signum() ^ sign) - sign;
            coefs[i] = (coefs[i] + (step & -((left > 0) as i32))) as i16 as i32;
            left -= (d.wrapping_abs().wrapping_add(up) >> point).wrapping_mul(i as i32 + 1) as i64;
        }
        top = old[0];
        old.copy_within(1.., 0);
        old[O - 1] = new;
    }
    for (to, a) in ch.coefs[..O].iter_mut().rev().zip(coefs) {
        *to = a as i16;
    }
}

fn any<const N: usize>(ch: &mut Channel, width: u32, samples: &mut [[i32; N]], c: usize) {
    begin(ch.order, width, samples, c);
    let (order, spare, point) = (ch.order, 32 - width, ch.point);
    let coefs = &mut ch.coefs[..order];
    coefs.reverse();
    let (half, below) = ((1 << point) >> 1, (1 << point) - 1);
    for at in order + 1..samples.len() {
        let (old, rest) = samples.split_at_mut(at);
        let old = &old[at - order - 1..];
        let (top, old) = (old[0][c], &old[1..]);
        let error = rest[0][c];
        let total = coefs.iter().zip(old).fold(half, |s: i32, (a, v)| s.wrapping_add((*a as i32).wrapping_mul(v[c].wrapping_sub(top))));
        rest[0][c] = cut(error.wrapping_add(top).wrapping_add(total >> point), spare);
        if error != 0 {
            let up = if error < 0 { below } else { 0 };
            let sign = error >> 31;
            let mut left = error.unsigned_abs() as i64;
            for (i, (a, v)) in coefs.iter_mut().zip(old).enumerate() {
                let d = v[c].wrapping_sub(top);
                *a = a.wrapping_add(((d.signum() ^ sign) - sign) as i16);
                left -= (d.wrapping_abs().wrapping_add(up) >> point).wrapping_mul(i as i32 + 1) as i64;
                if left <= 0 {
                    break;
                }
            }
        }
    }
    coefs.reverse();
}
