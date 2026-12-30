// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c, lossless_audiodsp.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2007 Benjamin Zores, based upon libdemac from Dave Chapman
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! `Lms::undo` in AVX2, for two channels at once: each has a half of every vector.
//!
//! Each sample is predicted from those before it, so there is a chain through all of them, and its length counts most. In it
//! is only the product of the newest sample and its coefficient. All older products are summed up while the sample before is
//! being made. The signs that the coefficients change by are known beforehand.
//!
//! Predictors longer than 16 have the rest of their coefficients and samples in memory. No sample is loaded from there soon
//! after it was stored: loading it at once with something older would take long then.
//!
//! Samples are clipped before anything is predicted from them. That hardly ever changes one: it is only looked for, and a
//! batch in which it does is done again.

use super::super::lms::{keep, Joint, Lms, LONGEST};
use std::arch::x86_64::*;

/// Samples done before clipping is looked for.
const BATCH: usize = 256;
/// How often samples go to the far part.
const SOME: usize = 8;
/// Coefficients in a vector. So many are in the near part.
const GROUP: usize = 16;
/// The most vectors of coefficients in the far part.
const BLOCKS: usize = LONGEST / GROUP - 1;
/// Where a batch begins in the past.
const PAST: usize = LONGEST;

/// Two channels' latest 16 samples and their coefficients. The latest of all and its coefficient lie apart, at the beginning
/// of each half. The others are in the vectors `coefs`, `high` and `low`: the newest eight in the first, the newest at the
/// end of each half, and a place at the older end that isn't used. Samples of 24 bits are cut into the upper 16 and the
/// lower 8.
#[repr(C, align(32))]
#[derive(Clone, Default)]
struct Near {
    first: [i32; 8],
    latest: [i32; 8],
    coefs: [[i16; 16]; 2],
    high: [[i16; 16]; 2],
    low: [[i16; 16]; 2],
}

/// Where in `Near` a sample of this age lies, from 1 on.
fn place(age: usize, channel: usize) -> (usize, usize) {
    ((age - 1) / 8, channel * 8 + 7 - (age - 1) % 8)
}

/// What the coefficients change by where the two channels missed by certain signs: times 1 or -1 or 0.
#[repr(C, align(256))]
#[derive(Clone, Copy)]
struct Change {
    first: [i16; 16],
    near: [[i16; 16]; 2],
    /// Both halves for the same channel.
    far: [[i16; 16]; 2],
}

/// One channel's older samples, in the order of time, from `PAST` on those of the batch: all but the latest. (The assembly
/// knows where they begin.)
#[repr(C, align(32))]
struct Far {
    high: [i16; PAST + BATCH],
    low: [i16; PAST + BATCH],
    /// The coefficients, those of the oldest samples first in each vector.
    coefs: [[i16; GROUP]; BLOCKS],
}

/// How much a coefficient changes for its sample's age, in eighths of the speed.
fn weight(age: usize, order: usize) -> i16 {
    match age {
        _ if age >= order => 0,
        _ if age < order / 16 => 8,
        _ if age < order / 8 => 2,
        _ => 1,
    }
}

/// A sample's upper and lower part.
fn cut(v: i32, wide: bool) -> (i16, i16) {
    if wide { ((v >> 8) as i16, (v & 0xff) as i16) } else { (v as i16, 0) }
}

/// Adds two channels' predictions to the first `n` values of `from`, which are what they missed. The predictors must be
/// alike, and all slices eight values longer.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub fn two(l: [&mut Lms; 2], from: [&[i32]; 2], to: [&mut [i32]; 2], n: usize, speed: i16, bits: u32) {
    let ([a, b], [left, right]) = (l, to);
    assert!(a.like(b));
    // Those that aren't regular, or not yet.
    let begin = if a.order == 8 || a.order % GROUP == 0 { a.odd.min(n) } else { n };
    if begin > 0 {
        left[..begin].copy_from_slice(&from[0][..begin]);
        right[..begin].copy_from_slice(&from[1][..begin]);
        a.undo(&mut left[..begin], speed, bits);
        b.undo(&mut right[..begin], speed, bits);
    }
    let n = n - begin;
    if n == 0 {
        return;
    }
    let (order, scale) = (a.order, a.scale);
    let (l, from, to) = ([a, b], [&from[0][begin..], &from[1][begin..]], [&mut left[begin..], &mut right[begin..]]);
    match (bits, order, scale) {
        (16, 16, 12) => run::<false, 16, 12>(l, from, to, n, speed),
        (16, 16, 11) => run::<false, 16, 11>(l, from, to, n, speed),
        (16, 8, _) => run::<false, 8, 0>(l, from, to, n, speed),
        (16, 16, _) => run::<false, 16, 0>(l, from, to, n, speed),
        (16, _, 12) => run::<false, 32, 12>(l, from, to, n, speed),
        (16, ..) => run::<false, 32, 0>(l, from, to, n, speed),
        (_, 8, 12) => run::<true, 8, 12>(l, from, to, n, speed),
        (_, 8, 11) => run::<true, 8, 11>(l, from, to, n, speed),
        (_, 16, 12) => run::<true, 16, 12>(l, from, to, n, speed),
        (_, 8, _) => run::<true, 8, 0>(l, from, to, n, speed),
        (_, 16, _) => run::<true, 16, 0>(l, from, to, n, speed),
        _ => run::<true, 32, 0>(l, from, to, n, speed),
    }
}

/// `WIDE`: 24 bits. `ORDER`: 8, 16 or 32, which stands for all from 32 on. `SCALE`: 0 for any.
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn run<const WIDE: bool, const ORDER: usize, const SCALE: i32>(l: [&mut Lms; 2], from: [&[i32]; 2], to: [&mut [i32]; 2], n: usize, speed: i16) {
    let (order, scale, pace) = (l[0].order, l[0].scale, speed / 8);
    let near = order.min(GROUP);
    let mut s = Near::default();
    let mut plus = Change { first: [0; 16], near: [[0; 16]; 2], far: [[pace; 16]; 2] };
    for (c, l) in l.iter().enumerate() {
        s.latest[c * 4] = l.past[0];
        plus.first[c * 8] = weight(0, order) * pace;
        for age in 1..near {
            let (half, at) = place(age, c);
            s.coefs[half][at] = l.coefs[age];
            (s.high[half][at], s.low[half][at]) = cut(l.past[age], WIDE);
            plus.near[half][at] = weight(age, order) * pace;
        }
    }
    let changes = every(&plus, WIDE);
    let mut far = if ORDER == 32 { [0, 1].map(|c| Some(Far::new(l[c], WIDE))) } else { [None, None] };
    let mut signs = [0u32; BATCH];
    let mut first = [l[0].coefs[0], l[1].coefs[0]];
    // The latest batch had samples to clip.
    let mut clips = false;
    let mut at = 0;
    while at < n {
        let n = (n - at).min(BATCH);
        let (from, to) = ([&from[0][at..][..n + 8], &from[1][at..][..n + 8]], [0, 1].map(|c| to[c][at..][..n + 8].as_mut_ptr()));
        which(from, n, &mut signs);
        // With 24 bits the first coefficient isn't kept to 16 here, which is the same as long as it would fit.
        let most = i16::MAX as i32 - (weight(0, order) * pace) as i32 * BATCH as i32;
        let wraps = WIDE && first.iter().any(|c| (*c as i32).abs() > most);
        for c in 0..2 {
            s.first[c * 4] = if WIDE { first[c] as i32 } else { first[c] as u16 as i32 };
        }
        let spot = Place { from: [from[0].as_ptr(), from[1].as_ptr()], to, signs: signs.as_ptr(), changes: changes.as_ptr() as _ };
        let mut careful = clips || wraps;
        loop {
            let old = (!careful).then(|| (s.clone(), [0, 1].map(|c| far[c].as_ref().map(|f| f.coefs))));
            // SAFETY: `from` and `to` have eight values more than `n`, which is at most `BATCH`.
            clips = unsafe {
                if careful {
                    batch::<WIDE, ORDER, SCALE, true>(&mut s, &mut far, spot, n, order, scale);
                } else {
                    batch::<WIDE, ORDER, SCALE, false>(&mut s, &mut far, spot, n, order, scale);
                }
                clipped::<WIDE>(to, n)
            };
            match old {
                Some((near, coefs)) if clips => {
                    s = near;
                    for (f, coefs) in far.iter_mut().zip(coefs) {
                        if let (Some(f), Some(coefs)) = (f, coefs) {
                            f.coefs = coefs;
                        }
                    }
                    careful = true;
                }
                _ => break,
            }
        }
        first = [s.first[0] as i16, s.first[4] as i16];
        for f in far.iter_mut().flatten() {
            f.high.copy_within(n..n + PAST, 0);
            f.low.copy_within(n..n + PAST, 0);
        }
        at += n;
    }
    let most = if WIDE { 1 << 23 } else { 1 << 15 };
    for (c, l) in l.into_iter().enumerate() {
        l.coefs[0] = first[c];
        for age in 1..near {
            let (half, at) = place(age, c);
            l.coefs[age] = s.coefs[half][at];
        }
        if let Some(f) = &far[c] {
            for age in GROUP..order {
                l.coefs[age] = f.coefs[age / GROUP - 1][GROUP - 1 - age % GROUP];
            }
        }
        keep(&to[c][..n], &mut l.past[..order]);
        for age in 0..order {
            l.past[age] = l.past[age].clamp(-most, most - 1);
            l.steps[age] = l.past[age].signum() as i16 * weight(age, order) * pace;
        }
        l.count(n);
    }
}

/// The changes for all signs of the two channels: -, 0 or + each, the second channel's going by the quickest. The first
/// coefficients have 32 bits if they are to be `wide`.
#[target_feature(enable = "avx2")]
fn every(plus: &Change, wide: bool) -> [Change; 9] {
    let mut all = [*plus; 9];
    for (i, change) in all.iter_mut().enumerate() {
        let (left, right) = (_mm256_set1_epi16(i as i16 / 3 - 1), _mm256_set1_epi16(i as i16 % 3 - 1));
        let both = _mm256_blend_epi32::<0xf0>(left, right);
        let ([a, b], [c, d]) = (&mut change.near, &mut change.far);
        for (steps, sign) in [(&mut change.first, both), (a, both), (b, both), (c, left), (d, right)] {
            // SAFETY: each has 32 bytes.
            unsafe {
                let v = _mm256_loadu_si256(steps.as_ptr() as _);
                _mm256_storeu_si256(steps.as_mut_ptr() as _, _mm256_mullo_epi16(v, sign));
            }
        }
        if wide {
            for c in [0, 8] {
                change.first[c + 1] = change.first[c] >> 15;
            }
        }
    }
    all
}

/// Where in `every` each of the first `n` samples finds what it needs.
#[target_feature(enable = "avx2")]
fn which(missed: [&[i32]; 2], n: usize, signs: &mut [u32; BATCH]) {
    let one = _mm256_set1_epi32(1);
    let (left, right) = (missed[0].chunks_exact(8), missed[1].chunks_exact(8));
    for ((l, r), to) in left.zip(right).zip(signs.chunks_exact_mut(8)).take(n.div_ceil(8)) {
        // SAFETY: each has eight values.
        unsafe {
            let l = _mm256_sign_epi32(one, _mm256_loadu_si256(l.as_ptr() as _));
            let r = _mm256_sign_epi32(one, _mm256_loadu_si256(r.as_ptr() as _));
            let which = _mm256_add_epi32(_mm256_add_epi32(l, _mm256_add_epi32(l, l)), _mm256_add_epi32(r, _mm256_set1_epi32(4)));
            _mm256_storeu_si256(to.as_mut_ptr() as _, _mm256_slli_epi32::<8>(which));
        }
    }
}

/// Whether there are samples to be clipped among the first `n`.
///
/// # Safety
/// There must be eight values more.
#[target_feature(enable = "avx2")]
unsafe fn clipped<const WIDE: bool>(out: [*mut i32; 2], n: usize) -> bool {
    let most = _mm256_set1_epi32(if WIDE { 1 << 23 } else { 1 << 15 });
    let mut all = _mm256_setzero_si256();
    for out in out {
        // (What was written past the end.)
        std::slice::from_raw_parts_mut(out.add(n), 8).fill(0);
        for i in (0..n).step_by(8) {
            all = _mm256_or_si256(all, _mm256_add_epi32(_mm256_loadu_si256(out.add(i) as _), most));
        }
    }
    _mm256_testz_si256(all, _mm256_set1_epi32(if WIDE { !0 << 24 } else { !0 << 16 })) == 0
}

/// Where a batch is read from and written to. Up to three values more are touched.
#[derive(Clone, Copy)]
struct Place {
    from: [*const i32; 2],
    to: [*mut i32; 2],
    signs: *const u32,
    changes: *const u8,
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn batch<const WIDE: bool, const ORDER: usize, const SCALE: i32, const CLIP: bool>(s: &mut Near, far: &mut [Option<Far>; 2], place: Place, n: usize, order: usize, scale: u32) {
    let blocks = order / GROUP - (order >= GROUP) as usize;
    let far = far.each_mut().map(|f| f.as_mut().map_or(std::ptr::null_mut(), |f| f as *mut Far));
    if !WIDE && !CLIP && blocks > 0 && assembly(s, far, place, n, scale, blocks) {
        return;
    }
    match blocks {
        0 => near::<WIDE, ORDER, SCALE, CLIP, 0>(s, far, place, n, scale, 0),
        1 => near::<WIDE, ORDER, SCALE, CLIP, 1>(s, far, place, n, scale, 1),
        3 => near::<WIDE, ORDER, SCALE, CLIP, 3>(s, far, place, n, scale, 3),
        _ => near::<WIDE, ORDER, SCALE, CLIP, MANY>(s, far, place, n, scale, blocks),
    }
}

/// Any other number of vectors in the far part.
const MANY: usize = 99;

/// The two values at the beginnings of the halves. What follows the second comes along.
#[target_feature(enable = "avx2")]
unsafe fn both(a: *const i32, b: *const i32) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_cvtsi32_si128(*a)), _mm_loadu_si128(b as _))
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn near<const WIDE: bool, const ORDER: usize, const SCALE: i32, const CLIP: bool, const FAR: usize>(s: &mut Near, far: [*mut Far; 2], place: Place, n: usize, scale: u32, blocks: usize) {
    if (ORDER > 16) != (FAR > 0) {
        return;
    }
    let (mut c, mut x) = (_mm256_load_si256(s.first.as_ptr() as _), _mm256_load_si256(s.latest.as_ptr() as _));
    let (mut ka, mut kb) = (_mm256_load_si256(s.coefs[0].as_ptr() as _), _mm256_load_si256(s.coefs[1].as_ptr() as _));
    let (mut ha, mut hb) = (_mm256_load_si256(s.high[0].as_ptr() as _), _mm256_load_si256(s.high[1].as_ptr() as _));
    let (mut la, mut lb) = (_mm256_load_si256(s.low[0].as_ptr() as _), _mm256_load_si256(s.low[1].as_ptr() as _));
    let count = _mm_cvtsi32_si128(scale as i32);
    let half = 1i32 << scale >> 1;
    let round = _mm256_setr_epi32(half, 0, 0, 0, half, 0, 0, 0);
    let byte = _mm256_set1_epi32(0xff);
    let Place { from: [left, right], to: [out_left, out_right], signs, changes } = place;
    let blocks = if FAR < MANY { FAR } else { blocks };
    let mut i = 0;
    while i < n {
        let to = if FAR > 0 { n.min(i + SOME) } else { n };
        while i < to {
            let change = changes.add(*signs.add(i) as usize) as *const Change;
            // The sum of all but the latest sample's product.
            let mut sum = _mm256_madd_epi16(ka, ha);
            if WIDE {
                if ORDER > 8 {
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(kb, hb));
                }
                let mut low = _mm256_add_epi32(_mm256_madd_epi16(ka, la), round);
                if ORDER > 8 {
                    low = _mm256_add_epi32(low, _mm256_madd_epi16(kb, lb));
                }
                sum = _mm256_add_epi32(_mm256_slli_epi32::<8>(sum), low);
            } else if ORDER > 8 {
                sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_madd_epi16(kb, hb), round));
            } else {
                sum = _mm256_add_epi32(sum, round);
            }
            if FAR > 0 {
                let a = (*far[0]).step::<WIDE>(_mm256_load_si256((*change).far[0].as_ptr() as _), i, blocks);
                let b = (*far[1]).step::<WIDE>(_mm256_load_si256((*change).far[1].as_ptr() as _), i, blocks);
                let both = _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b));
                sum = _mm256_add_epi32(sum, both);
            }
            sum = _mm256_add_epi32(sum, _mm256_srli_epi64::<32>(sum));
            sum = _mm256_add_epi32(sum, _mm256_unpackhi_epi64(sum, sum));
            // The sample. (The compiler must not add the latest product any earlier: all waits for that.)
            std::arch::asm!("/* {} */", inout(ymm_reg) sum, options(nomem, nostack, preserves_flags));
            sum = _mm256_add_epi32(sum, if WIDE { _mm256_mul_epu32(c, x) } else { _mm256_madd_epi16(c, x) });
            sum = if SCALE == 0 { _mm256_sra_epi32(sum, count) } else { _mm256_srai_epi32::<SCALE>(sum) };
            let new = _mm256_add_epi32(sum, both(left.add(i), right.add(i)));
            _mm_storeu_si32(out_left.add(i) as _, _mm256_castsi256_si128(new));
            _mm_storeu_si128(out_right.add(i) as _, _mm256_extracti128_si256::<1>(new));
            // The coefficients.
            let first = _mm256_load_si256((*change).first.as_ptr() as _);
            c = if WIDE { _mm256_add_epi32(c, _mm256_sign_epi32(first, x)) } else { _mm256_add_epi16(c, _mm256_sign_epi16(first, x)) };
            if WIDE && CLIP {
                // As it wraps in 16 bits.
                c = _mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(c));
            }
            let signs = if WIDE { _mm256_or_si256(ha, la) } else { ha };
            ka = _mm256_add_epi16(ka, _mm256_sign_epi16(_mm256_load_si256((*change).near[0].as_ptr() as _), signs));
            if ORDER > 8 {
                let signs = if WIDE { _mm256_or_si256(hb, lb) } else { hb };
                kb = _mm256_add_epi16(kb, _mm256_sign_epi16(_mm256_load_si256((*change).near[1].as_ptr() as _), signs));
            }
            // What is older.
            if ORDER > 8 {
                hb = _mm256_alignr_epi8::<2>(ha, hb);
            }
            ha = _mm256_alignr_epi8::<2>(if WIDE { _mm256_srai_epi32::<8>(x) } else { x }, ha);
            if WIDE {
                if ORDER > 8 {
                    lb = _mm256_alignr_epi8::<2>(la, lb);
                }
                la = _mm256_alignr_epi8::<2>(_mm256_and_si256(x, byte), la);
            }
            x = match CLIP {
                false => new,
                true if WIDE => _mm256_min_epi32(_mm256_max_epi32(new, _mm256_set1_epi32(-1 << 23)), _mm256_set1_epi32((1 << 23) - 1)),
                true => _mm256_packs_epi32(new, new),
            };
            i += 1;
        }
        if FAR > 0 {
            // The eight before the latest.
            for (half, f) in far.into_iter().enumerate() {
                let at = PAST + i - 9;
                let part = |v| if half == 0 { _mm256_castsi256_si128(v) } else { _mm256_extracti128_si256::<1>(v) };
                _mm_storeu_si128((*f).high.as_mut_ptr().add(at) as _, part(ha));
                if WIDE {
                    _mm_storeu_si128((*f).low.as_mut_ptr().add(at) as _, part(la));
                }
            }
        }
    }
    _mm256_store_si256(s.first.as_mut_ptr() as _, c);
    _mm256_store_si256(s.latest.as_mut_ptr() as _, x);
    _mm256_store_si256(s.coefs[0].as_mut_ptr() as _, ka);
    _mm256_store_si256(s.coefs[1].as_mut_ptr() as _, kb);
    _mm256_store_si256(s.high[0].as_mut_ptr() as _, ha);
    _mm256_store_si256(s.high[1].as_mut_ptr() as _, hb);
    _mm256_store_si256(s.low[0].as_mut_ptr() as _, la);
    _mm256_store_si256(s.low[1].as_mut_ptr() as _, lb);
}

/// A vector of a channel's older coefficients: `$at` in `Far`'s, whose samples lie at `$past`. The products go to `$to`.
macro_rules! older {
    ($far:literal, $at:literal, $past:literal, $to:literal) => {
        concat!(
            "vmovdqu {v}, [", $far, " + 2 * {i} + ", $past, "]\n",
            "vmovdqa {k}, [", $far, " + {coefs} + ", $at, "]\n",
            "vpmaddwd ", $to, ", {k}, {v}\n",
            "vpsignw {v}, {u}, {v}\n",
            "vpaddw {k}, {k}, {v}\n",
            "vmovdqa [", $far, " + {coefs} + ", $at, "], {k}\n",
        )
    };
}

/// All of them for both channels, added to `{q}`. (`near` adds up what is in each half.)
macro_rules! far {
    ($left:expr, $right:expr) => {
        concat!(
            "vmovdqa {u}, [{changes} + {t} + 96]\n",
            $left,
            "vmovdqa {u}, [{changes} + {t} + 128]\n",
            $right,
            "vinserti128 {k}, {l}, {r:x}, 1\n",
            "vperm2i128 {l}, {l}, {r}, 0x31\n",
            "vpaddd {q}, {q}, {k}\n",
            "vpaddd {q}, {q}, {l}\n",
        )
    };
}

/// Three vectors of them for a channel.
macro_rules! three {
    ($far:literal, $to:literal) => {
        concat!(
            older!($far, "0", "448", $to),
            older!($far, "32", "416", "{p}"),
            "vpaddd ", $to, ", ", $to, ", {p}\n",
            older!($far, "64", "384", "{p}"),
            "vpaddd ", $to, ", ", $to, ", {p}\n",
        )
    };
}

/// What `near` does with 16 bits, 32 or 64 coefficients and nothing to clip, in assembly: the compiler moves too much of it
/// through memory, and lengthens the chain. (With 16 it is as fast.)
macro_rules! whole {
    ($scale:literal, $far:expr, $next:expr, $s:ident, $f:ident, $place:ident, $n:ident) => {{
        let round = _mm256_setr_epi32(1 << $scale >> 1, 0, 0, 0, 1 << $scale >> 1, 0, 0, 0);
        std::arch::asm!(
            "/* {n} {far_left} {far_right} {coefs} {k} {l} {r} */",
            ".p2align 5",
            "2:",
            "mov {t:e}, [{signs} + 4 * {i}]",
            // All but the latest sample's product.
            "vpmaddwd {q}, {kb}, {hb}",
            "vpaddd {q}, {q}, {round}",
            $far,
            "vpmaddwd {p}, {ka}, {ha}",
            "vpaddd {p}, {p}, {q}",
            "vpsrlq {q}, {p}, 32",
            "vpaddd {p}, {p}, {q}",
            "vpshufd {q}, {p}, 238",
            "vpaddd {p}, {p}, {q}",
            // The coefficients.
            "vmovdqa {u}, [{changes} + {t} + 32]",
            "vmovdqa {v}, [{changes} + {t} + 64]",
            "vpsignw {u}, {u}, {ha}",
            "vpsignw {v}, {v}, {hb}",
            "vpaddw {ka}, {ka}, {u}",
            "vpaddw {kb}, {kb}, {v}",
            // The sample.
            "vpmaddwd {q}, {c}, {x}",
            "vpaddd {p}, {p}, {q}",
            concat!("vpsrad {p}, {p}, ", $scale),
            "vmovd {q:x}, dword ptr [{left} + 4 * {i}]",
            "vinserti128 {q}, {q}, [{right} + 4 * {i}], 1",
            "vpaddd {p}, {p}, {q}",
            "vmovd dword ptr [{out_left} + 4 * {i}], {p:x}",
            "vextracti128 [{out_right} + 4 * {i}], {p}, 1",
            // The first coefficient, and what is older then.
            "vmovdqa {u}, [{changes} + {t}]",
            "vpsignw {u}, {u}, {x}",
            "vpaddw {c}, {c}, {u}",
            "vpalignr {hb}, {ha}, {hb}, 2",
            "vpalignr {ha}, {x}, {ha}, 2",
            "vmovdqa {x}, {p}",
            "inc {i}",
            $next,
            "cmp {i}, {n}",
            "jne 2b",
            i = inout(reg) 0usize => _,
            n = in(reg) $n,
            t = out(reg) _,
            left = in(reg) $place.from[0],
            right = in(reg) $place.from[1],
            out_left = in(reg) $place.to[0],
            out_right = in(reg) $place.to[1],
            signs = in(reg) $place.signs,
            changes = in(reg) $place.changes,
            far_left = in(reg) $f[0],
            far_right = in(reg) $f[1],
            coefs = const std::mem::offset_of!(Far, coefs),
            c = inout(ymm_reg) $s.c,
            x = inout(ymm_reg) $s.x,
            ka = inout(ymm_reg) $s.ka,
            kb = inout(ymm_reg) $s.kb,
            ha = inout(ymm_reg) $s.ha,
            hb = inout(ymm_reg) $s.hb,
            round = in(ymm_reg) round,
            p = out(ymm_reg) _,
            q = out(ymm_reg) _,
            u = out(ymm_reg) _,
            v = out(ymm_reg) _,
            k = out(ymm_reg) _,
            l = out(ymm_reg) _,
            r = out(ymm_reg) _,
            options(nostack),
        );
    }};
}

/// Every eighth time: the eight samples before the latest.
macro_rules! push {
    () => {
        "test {i:e}, 7
        jnz 3f
        vmovdqu [{far_left} + 2 * {i} + 494], {ha:x}
        vextracti128 [{far_right} + 2 * {i} + 494], {ha}, 1
        3:"
    };
}

/// `Near` in registers.
struct Held {
    c: __m256i,
    x: __m256i,
    ka: __m256i,
    kb: __m256i,
    ha: __m256i,
    hb: __m256i,
}

/// Does what `near` would, if there is assembly for it.
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn assembly(near: &mut Near, far: [*mut Far; 2], place: Place, n: usize, scale: u32, blocks: usize) -> bool {
    let load = |v: *const i16| _mm256_load_si256(v as _);
    let mut s = Held {
        c: load(near.first.as_ptr() as _),
        x: load(near.latest.as_ptr() as _),
        ka: load(near.coefs[0].as_ptr()),
        kb: load(near.coefs[1].as_ptr()),
        ha: load(near.high[0].as_ptr()),
        hb: load(near.high[1].as_ptr()),
    };
    match (scale, blocks) {
        (12, 1) => whole!(12, far!(older!("{far_left}", "0", "448", "{l}"), older!("{far_right}", "0", "448", "{r}")), push!(), s, far, place, n),
        (12, 3) => whole!(12, far!(three!("{far_left}", "{l}"), three!("{far_right}", "{r}")), push!(), s, far, place, n),
        _ => return false,
    }
    // As at every eighth.
    _mm_storeu_si128((*far[0]).high.as_mut_ptr().add(PAST + n - 9) as _, _mm256_castsi256_si128(s.ha));
    _mm_storeu_si128((*far[1]).high.as_mut_ptr().add(PAST + n - 9) as _, _mm256_extracti128_si256::<1>(s.ha));
    let store = |to: *mut i16, v: __m256i| _mm256_store_si256(to as _, v);
    store(near.first.as_mut_ptr() as _, s.c);
    store(near.latest.as_mut_ptr() as _, s.x);
    store(near.coefs[0].as_mut_ptr(), s.ka);
    store(near.coefs[1].as_mut_ptr(), s.kb);
    store(near.high[0].as_mut_ptr(), s.ha);
    store(near.high[1].as_mut_ptr(), s.hb);
    true
}

impl Far {
    fn new(l: &Lms, wide: bool) -> Self {
        let mut f = Far { high: [0; PAST + BATCH], low: [0; PAST + BATCH], coefs: [[0; GROUP]; BLOCKS] };
        for age in 0..l.order {
            (f.high[PAST - 1 - age], f.low[PAST - 1 - age]) = cut(l.past[age], wide);
        }
        for age in GROUP..l.order {
            f.coefs[age / GROUP - 1][GROUP - 1 - age % GROUP] = l.coefs[age];
        }
        f
    }

    /// The older products for sample `i` of the batch, summed up to eight numbers, and the coefficients after it.
    #[inline]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn step<const WIDE: bool>(&mut self, step: __m256i, i: usize, blocks: usize) -> __m256i {
        let mut sum = _mm256_setzero_si256();
        for block in 0..blocks {
            // The newest of these has the age 16, 32 and so on.
            let at = PAST + i - (block + 2) * GROUP;
            let coefs = self.coefs.as_mut_ptr().add(block) as *mut __m256i;
            let c = _mm256_load_si256(coefs);
            let high = _mm256_loadu_si256(self.high.as_ptr().add(at) as _);
            let mut signs = high;
            sum = if WIDE {
                let low = _mm256_loadu_si256(self.low.as_ptr().add(at) as _);
                signs = _mm256_or_si256(high, low);
                _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_slli_epi32::<8>(_mm256_madd_epi16(c, high)), _mm256_madd_epi16(c, low)))
            } else {
                _mm256_add_epi32(sum, _mm256_madd_epi16(c, high))
            };
            // With the longest, those up to the age of 31 change twice as much.
            let step = if blocks == BLOCKS && block == 0 { _mm256_add_epi16(step, step) } else { step };
            _mm256_store_si256(coefs, _mm256_add_epi16(c, _mm256_sign_epi16(step, signs)));
        }
        sum
    }
}

/// `Joint::undo` for two channels with two samples each, on the first `n` values of `from`. All slices must be eight values
/// longer.
///
/// Both channels lie in one chain, as the second is predicted from the first at the same time and the first from the second
/// before. It is kept in the upper halves of vectors, where only two products and two shifts are in it.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub fn joint(j: &mut Joint, from: [&[i32]; 2], to: [&mut [i32]; 2], n: usize, bits: u32) {
    let [left, right] = to;
    for at in (0..n).step_by(BATCH) {
        let n = (n - at).min(BATCH);
        let from = [&from[0][at..][..n + 8], &from[1][at..][..n + 8]];
        let to = [&mut left[at..][..n + 8], &mut right[at..][..n + 8]];
        // Coefficients have 32 bits here, which is the same as long as 16 would do.
        let small = j.coefs.iter().chain(&j.now).all(|c| c.unsigned_abs() as usize <= i16::MAX as usize - BATCH);
        let old = j.clone();
        // SAFETY: there are eight values more.
        let clipped = !small || unsafe {
            let to = [to[0].as_mut_ptr(), to[1].as_mut_ptr()];
            pair(j, [from[0].as_ptr(), from[1].as_ptr()], to, n);
            if bits == 16 { clipped::<false>(to, n) } else { clipped::<true>(to, n) }
        };
        if clipped {
            *j = old;
            let [left, right] = to;
            left[..n].copy_from_slice(&from[0][..n]);
            right[..n].copy_from_slice(&from[1][..n]);
            j.two(&mut left[..n], &mut right[..n], &[true; 2], bits);
        }
    }
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn pair(j: &mut Joint, from: [*const i32; 2], to: [*mut i32; 2], n: usize) {
    // In each half one number of 32 bits, with anything above it.
    let two = |v: &[i16]| _mm_set_epi64x(v[1] as i64, v[0] as i64);
    let (mut a, mut a_old) = (two(&j.coefs[..2]), two(&j.coefs[2..4]));
    let (mut b, mut b_old) = (two(&j.coefs[4..6]), two(&j.coefs[6..8]));
    let mut beside = _mm_set1_epi64x(j.now[2] as i64);
    let mut past = _mm_set_epi64x(j.past[1] as i64, j.past[0] as i64);
    let mut old = _mm_set_epi64x(j.past[3] as i64, j.past[2] as i64);
    let (mut l, mut r) = (_mm_set1_epi64x(j.past[0] as i64), past);
    let count = _mm_cvtsi32_si128(j.scale as i32);
    let half = _mm_set1_epi32(1i32 << j.scale >> 1);
    let one = _mm_set1_epi32(1);
    for i in 0..n {
        let (missed_l, missed_r) = (_mm_set1_epi32(*from[0].add(i)), _mm_set1_epi32(*from[1].add(i)));
        let (sign_l, sign_r) = (_mm_sign_epi32(one, missed_l), _mm_sign_epi32(one, missed_r));
        // The left one, but for the product with what was right just before.
        let sum = _mm_add_epi32(_mm_mul_epu32(a, _mm_srli_si128::<8>(l)), _mm_mul_epu32(a_old, old));
        let sum = _mm_add_epi32(_mm_add_epi32(sum, half), _mm_slli_si128::<8>(sum));
        l = _mm_add_epi32(missed_l, _mm_sra_epi32(_mm_add_epi32(sum, _mm_mul_epu32(a, r)), count));
        // The right one, but for the product with what is left now.
        let sum = _mm_add_epi32(_mm_mul_epu32(b, past), _mm_mul_epu32(b_old, old));
        let sum = _mm_add_epi32(_mm_add_epi32(sum, half), _mm_slli_si128::<8>(sum));
        r = _mm_add_epi32(missed_r, _mm_sra_epi32(_mm_add_epi32(sum, _mm_mul_epu32(beside, l)), count));
        _mm_storeh_pd(to[0].add(i) as _, _mm_castsi128_pd(l));
        _mm_storeh_pd(to[1].add(i) as _, _mm_castsi128_pd(r));
        a = _mm_add_epi32(a, _mm_sign_epi32(sign_l, past));
        a_old = _mm_add_epi32(a_old, _mm_sign_epi32(sign_l, old));
        b = _mm_add_epi32(b, _mm_sign_epi32(sign_r, past));
        b_old = _mm_add_epi32(b_old, _mm_sign_epi32(sign_r, old));
        beside = _mm_add_epi32(beside, _mm_sign_epi32(sign_r, l));
        old = past;
        past = _mm_unpackhi_epi64(l, r);
    }
    let two = |v: __m128i| [_mm_cvtsi128_si32(v), _mm_extract_epi32::<2>(v)];
    for (to, v) in j.coefs.chunks_exact_mut(2).zip([a, a_old, b, b_old]) {
        let [first, second] = two(v);
        (to[0], to[1]) = (first as i16, second as i16);
    }
    j.now[2] = two(beside)[1] as i16;
    let ([l, r], [l_old, r_old]) = (two(past), two(old));
    j.past.copy_from_slice(&[l, r, l_old, r_old]);
}
