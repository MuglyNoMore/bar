// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! The same as `codes` and `lms` for processors with AVX2 and BMI2.

pub mod lms;

use super::bits::Bits;
use super::{codes as numbers, lms as plain};
use std::arch::x86_64::*;

/// Whether the processor has what is used here.
pub fn here() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe")
}

/// The widest low part the assembly reads.
const WIDEST: usize = 25;

/// What the assembly needs for each width of the low part.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Width {
    /// The averages with which it is `k` bits wide begin at `-below`, and there are `span` of them.
    span: u32,
    below: i32,
    /// Bits of a group of numbers without their high parts.
    group: u32,
}

/// How many numbers are read before the next bits are loaded, 56 at least.
const fn group(k: usize) -> usize {
    match k {
        ..11 => 4,
        11..16 => 3,
        _ => 2,
    }
}

static WIDTHS: [Width; WIDEST + 1] = {
    let mut all = [Width { span: 96, below: 0, group: 4 }; WIDEST + 1];
    let mut k = 1;
    while k <= WIDEST {
        let least = 32 << k;
        all[k] = Width { span: least, below: -(least as i32 + 32), group: (group(k) * (k + 1)) as u32 };
        k += 1;
    }
    all
};

/// What the assembly has in memory.
#[repr(C)]
struct Read {
    /// The last place from which a group can be written, and the last from which eight bytes can be read.
    out: *mut i32,
    data: *const u8,
    /// `have` and `sum` before the group.
    have: u64,
    sum: u64,
    widths: *const Width,
    span: u32,
    group: u32,
}

/// One number: `w` has the next bits, turned round, so that its zeros are the high part. (`lzcnt` waits for the old value of
/// where it writes to, so nothing else writes there.)
macro_rules! number {
    ($at:literal, $change:literal $(, $long:literal)?) => {
        concat!(
            "lzcnt {h}, {w}\n",
            $("cmp {h:e}, 31\n", "ja ", $long, "\n",)?
            "shlx {t}, {w}, {h}\n",
            "sub {have:e}, {h:e}\n",
            "shlx {w}, {t}, {k1}\n",
            "not {t}\n",
            "shrx {t}, {t}, {nk}\n",
            "shlx {u}, {h}, {k}\n",
            "add {t:e}, {u:e}\n",
            "rorx {u}, {sum}, 5\n",
            "mov [{out} + ", $at, "], {t:e}\n",
            "sub {sum:e}, {u:e}\n",
            "add {sum:e}, {t:e}\n",
            "lea {u:e}, [{sum} + {below}]\n",
            "cmp {u:e}, [{m} + 40]\n",
            "jae ", $change, "\n"
        )
    };
}

/// Fills up `w`, or leaves if there isn't room for another group.
macro_rules! fill {
    () => {
        "cmp {out}, [{m}]
        ja 91f
        cmp {data}, [{m} + 8]
        ja 91f
        movbe {t}, [{data}]
        mov {u:e}, 63
        not {t}
        sub {u:e}, {have:e}
        shrx {t}, {t}, {have}
        shr {u:e}, 3
        or {w}, {t}
        or {have:e}, 56
        add {data}, {u}
        mov [{m} + 16], {have}
        mov [{m} + 24], {sum}"
    };
}

/// What `short` in codes.rs does, on the guess that the low part stays as wide as it is. That is nearly always true, and the
/// next number needn't wait for the average then.
///
/// High parts from 32 on mean something else. With low parts of 7 bits or more, a group with such a one takes more bits than
/// there are, so nothing else has to look for them.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
pub fn codes(b: &mut Bits, out: &mut [i32], sum: &mut u32) -> usize {
    let data = b.rest();
    if data.len() < 8 || out.len() < 4 {
        return 0;
    }
    let begin = (b.at & !7, out.as_mut_ptr());
    let range = data.as_ptr_range();
    let mut m = Read { out: out.as_mut_ptr_range().end.wrapping_sub(4), data: range.end.wrapping_sub(8), have: 0, sum: 0, widths: WIDTHS.as_ptr(), span: 0, group: 0 };
    let (mut to, mut from) = (begin.1, range.start.wrapping_add(7));
    let mut average = *sum as u64;
    // SAFETY: `data` has eight bytes. The assembly reads up to eight from `m.data` on at most and writes four numbers
    // from `m.out` on at most.
    unsafe {
        let w = !(range.start as *const u64).read_unaligned().swap_bytes() << (b.at & 7);
        let mut have = 56 - (b.at & 7) as u64;
        std::arch::asm!(
            // The width of the low part, by the average, and what follows from it.
            "80:",
            "lea {t:e}, [{sum} - 32]",
            "xor {u:e}, {u:e}",
            "lzcnt {h:e}, {t:e}",
            "mov {k:e}, 26",
            "sub {k:e}, {h:e}",
            "cmp {sum:e}, 96",
            "cmovb {k:e}, {u:e}",
            "cmp {k:e}, {widest}",
            "ja 91f",
            "lea {k1:e}, [{k} + 1]",
            "mov {nk:e}, {k:e}",
            "not {nk:e}",
            "mov {t:e}, {k:e}",
            "shl {t:e}, 4",
            "add {t}, [{m} + 32]",
            "movsxd {below}, dword ptr [{t} + 4]",
            "mov {h:e}, [{t}]",
            "mov {u:e}, [{t} + 8]",
            "mov [{m} + 40], {h:e}",
            "mov [{m} + 44], {u:e}",
            "xor {h:e}, {h:e}",
            "cmp {k:e}, 11",
            "jae 50f",
            "cmp {k:e}, 7",
            "jae 45f",
            // Four numbers.
            ".p2align 5",
            "40:",
            fill!(),
            number!("0", "51f", "90f"),
            number!("4", "52f", "90f"),
            number!("8", "53f", "90f"),
            number!("12", "54f", "90f"),
            "add {out}, 16",
            "sub {have:e}, [{m} + 44]",
            "jns 40b",
            "sub {out}, 16",
            "jmp 90f",
            // The same with longer ones.
            ".p2align 5",
            "45:",
            fill!(),
            number!("0", "51f"),
            number!("4", "52f"),
            number!("8", "53f"),
            number!("12", "54f"),
            "add {out}, 16",
            "sub {have:e}, [{m} + 44]",
            "jns 45b",
            "sub {out}, 16",
            "jmp 90f",
            // Three.
            "50:",
            "cmp {k:e}, 16",
            "jae 60f",
            ".p2align 5",
            "55:",
            fill!(),
            number!("0", "51f"),
            number!("4", "52f"),
            number!("8", "53f"),
            "add {out}, 12",
            "sub {have:e}, [{m} + 44]",
            "jns 55b",
            "sub {out}, 12",
            "jmp 90f",
            // Two.
            ".p2align 5",
            "60:",
            fill!(),
            number!("0", "51f"),
            number!("4", "52f"),
            "add {out}, 8",
            "sub {have:e}, [{m} + 44]",
            "jns 60b",
            "sub {out}, 8",
            "jmp 90f",
            // The width changes after the first number of a group, the second and so on.
            "51:",
            "mov {t:e}, 1",
            "jmp 70f",
            "52:",
            "mov {t:e}, 2",
            "jmp 70f",
            "53:",
            "mov {t:e}, 3",
            "jmp 70f",
            "54:",
            "mov {t:e}, 4",
            "70:",
            // (The high parts so far.)
            "mov {u}, [{m} + 16]",
            "sub {u:e}, {have:e}",
            "cmp {u:e}, 31",
            "ja 90f",
            "imul {k1:e}, {t:e}",
            "sub {have:e}, {k1:e}",
            "js 90f",
            "lea {out}, [{out} + 4 * {t}]",
            "jmp 80b",
            // One is too long: the group from its beginning.
            "90:",
            "mov {have}, [{m} + 16]",
            "mov {sum}, [{m} + 24]",
            "91:",
            w = inout(reg) w => _,
            have = inout(reg) have,
            data = inout(reg) from,
            out = inout(reg) to,
            sum = inout(reg) average,
            k = out(reg) _,
            k1 = out(reg) _,
            nk = out(reg) _,
            h = out(reg) _,
            t = out(reg) _,
            u = out(reg) _,
            below = out(reg) _,
            m = in(reg) &mut m,
            widest = const WIDEST,
            options(nostack),
        );
        b.at = begin.0 + from.offset_from(range.start) as usize * 8 - have as usize;
        *sum = average as u32;
        to.offset_from(begin.1) as usize
    }
}

/// Takes the signs from the lowest bits.
#[target_feature(enable = "avx2")]
pub fn signs(values: &mut [i32]) {
    numbers::signs(values);
}

#[target_feature(enable = "avx2")]
pub fn stereo(left: &mut [i32], right: &mut [i32]) {
    plain::stereo(left, right);
}

/// The filter that doesn't learn, with one coefficient, for two channels of the same length. `last` has each one's last value.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub fn short(left: &mut [i32], right: &mut [i32], last: [&mut i32; 2], coef: i32, scale: u32) {
    let n = left.len();
    assert!(right.len() == n);
    if n == 0 {
        return;
    }
    let (mut a, mut b) = (*last[0], *last[1]);
    if (coef, scale) != (61, 6) {
        for (l, r) in left.iter_mut().zip(right) {
            a = l.wrapping_add(coef.wrapping_mul(a) >> scale);
            b = r.wrapping_add(coef.wrapping_mul(b) >> scale);
            (*l, *r) = (a, b);
        }
        (*last[0], *last[1]) = (a, b);
        return;
    }
    // The one that Windows' encoder has. 61 y / 64, rounded down, is y - (3 y + 63) / 64, and of y + 21 it is simply three
    // times that: three steps instead of five.
    const MORE: i32 = 21;
    (a, b) = (a.wrapping_add(MORE), b.wrapping_add(MORE));
    // SAFETY: both have `n` values.
    unsafe {
        std::arch::asm!(
            "2:",
            "lea {t:e}, [{a:r} + 2 * {a:r}]",
            "sar {t:e}, 6",
            "add {a:e}, [{left} + 4 * {i}]",
            "sub {a:e}, {t:e}",
            "mov [{left} + 4 * {i}], {a:e}",
            "lea {t:e}, [{b:r} + 2 * {b:r}]",
            "sar {t:e}, 6",
            "add {b:e}, [{right} + 4 * {i}]",
            "sub {b:e}, {t:e}",
            "mov [{right} + 4 * {i}], {b:e}",
            "inc {i}",
            "jnz 2b",
            a = inout(reg) a,
            b = inout(reg) b,
            t = out(reg) _,
            i = inout(reg) -(n as isize) => _,
            left = in(reg) left.as_mut_ptr().add(n),
            right = in(reg) right.as_mut_ptr().add(n),
            options(nostack),
        );
    }
    let _ = (a, b);
    for (values, last) in [left, right].into_iter().zip(last) {
        let mut all = 0;
        for v in values.iter_mut() {
            *v = v.wrapping_sub(MORE);
            all |= v.wrapping_add(1 << 25);
        }
        let first = *last;
        if (first.wrapping_add(1 << 25) | all) as u32 >> 26 != 0 {
            // Too large for the product to fit in 32 bits, where it wraps. All this can be taken back.
            for i in (0..n).rev() {
                let before = if i == 0 { first } else { values[i - 1] }.wrapping_add(MORE);
                values[i] = values[i].wrapping_add(MORE).wrapping_sub(before).wrapping_add(before.wrapping_mul(3) >> 6);
            }
            let mut y = first;
            for v in values.iter_mut() {
                y = v.wrapping_add(coef.wrapping_mul(y) >> scale);
                *v = y;
            }
        }
        *last = values[n - 1];
    }
}

/// Two channels side by side, `shift` higher.
#[target_feature(enable = "avx2")]
pub fn pairs(left: &[i32], right: &[i32], shift: u32, out: &mut [i32]) {
    let count = _mm_cvtsi32_si128(shift as i32);
    let (l, r, mut to) = (left.chunks_exact(8), right.chunks_exact(8), out.chunks_exact_mut(16));
    let rest = (l.remainder(), r.remainder());
    for ((l, r), to) in l.zip(r).zip(&mut to) {
        // SAFETY: there are eight values of each and room for sixteen.
        unsafe {
            let l = _mm256_sll_epi32(_mm256_loadu_si256(l.as_ptr() as _), count);
            let r = _mm256_sll_epi32(_mm256_loadu_si256(r.as_ptr() as _), count);
            let (a, b) = (_mm256_unpacklo_epi32(l, r), _mm256_unpackhi_epi32(l, r));
            _mm256_storeu_si256(to.as_mut_ptr() as _, _mm256_permute2x128_si256::<0x20>(a, b));
            _mm256_storeu_si256(to.as_mut_ptr().add(8) as _, _mm256_permute2x128_si256::<0x31>(a, b));
        }
    }
    for ((l, r), to) in rest.0.iter().zip(rest.1).zip(to.into_remainder().chunks_exact_mut(2)) {
        (to[0], to[1]) = (l << shift, r << shift);
    }
}

/// The first `len` samples of three to eight channels side by side, `shift` higher.
#[target_feature(enable = "avx2")]
pub fn many(planes: &[Vec<i32>], len: usize, shift: u32, out: &mut [i32]) {
    let n = planes.len();
    assert!((3..=8).contains(&n) && out.len() == len * n && planes.iter().all(|p| p.len() >= len));
    let count = _mm_cvtsi32_si128(shift as i32);
    let mut at = 0;
    // Eight values are written for each frame, whatever comes after the last channel's.
    while at + 8 <= len && (at + 7) * n + 8 <= out.len() {
        let mut v = [_mm256_setzero_si256(); 8];
        // SAFETY: the loop's condition.
        unsafe {
            for (v, p) in v.iter_mut().zip(planes) {
                *v = _mm256_sll_epi32(_mm256_loadu_si256(p.as_ptr().add(at) as _), count);
            }
            let two = [_mm256_unpacklo_epi32(v[0], v[1]), _mm256_unpackhi_epi32(v[0], v[1]), _mm256_unpacklo_epi32(v[4], v[5]), _mm256_unpackhi_epi32(v[4], v[5])];
            let more = [_mm256_unpacklo_epi32(v[2], v[3]), _mm256_unpackhi_epi32(v[2], v[3]), _mm256_unpacklo_epi32(v[6], v[7]), _mm256_unpackhi_epi32(v[6], v[7])];
            for (half, first) in [(0, 0), (1, 2)] {
                let a = _mm256_unpacklo_epi64(two[half], more[half]);
                let b = _mm256_unpackhi_epi64(two[half], more[half]);
                let c = _mm256_unpacklo_epi64(two[half + 2], more[half + 2]);
                let d = _mm256_unpackhi_epi64(two[half + 2], more[half + 2]);
                let to = |frame: usize| (at + frame) * n;
                let out = out.as_mut_ptr();
                _mm256_storeu_si256(out.add(to(first)) as _, _mm256_permute2x128_si256::<0x20>(a, c));
                _mm256_storeu_si256(out.add(to(first + 1)) as _, _mm256_permute2x128_si256::<0x20>(b, d));
                // (Each is written over by the next frame, so these must wait.)
                v[first] = _mm256_permute2x128_si256::<0x31>(a, c);
                v[first + 1] = _mm256_permute2x128_si256::<0x31>(b, d);
            }
            for (frame, v) in v[..4].iter().enumerate() {
                _mm256_storeu_si256(out.as_mut_ptr().add((at + 4 + frame) * n) as _, *v);
            }
        }
        at += 8;
    }
    for (frame, to) in out.chunks_exact_mut(n).enumerate().skip(at) {
        to.iter_mut().zip(planes).for_each(|(to, p)| *to = p[frame] << shift);
    }
}
