//! What is done to samples besides predicting and coding them, in vectors for AVX2: `finish`, `float`,
//! `encode::split`, the bytes for the MD5 and the checksums. Written for barfoo.
use super::super::{
    finish::Low,
    float::Floats,
    sum_frames,
    wave::Vector,
};
use super::Avx2;
use std::arch::x86_64::*;

/// How `place` lays out one stream's frames. All that there is:
const ALL: usize = 0;
/// two samples of each frame, or
const TWO: usize = 1;
/// one side by side with those of other frames,
const ONE: usize = 2;
/// one twice, or
const TWICE: usize = 3;
/// one twice or once among other channels.
const TWICE_APART: usize = 4;
const ONE_APART: usize = 5;
/// Nothing is written.
const NONE: usize = 6;

/// # Safety
/// With `avx2()`. `count` is a multiple of 16 and more than 0, and there are that many frames at `from`. At
/// `out` there is room for as many frames of `stride` samples, of which the last may have only the
/// stream's channels. It may be `from`, where `stride` is `N`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn place<const N: usize>(from: *const [i32; 2], count: usize, sum: u32, joint: bool, up: u32, out: *mut i32, stride: usize, twice: bool) -> u32 {
    let all = match (N, stride, twice) {
        (2, 2, _) if joint => placed::<N, true, ALL>,
        (2, 2, _) => placed::<N, false, ALL>,
        (2, _, _) if joint => placed::<N, true, TWO>,
        (2, _, _) => placed::<N, false, TWO>,
        (_, 1, _) => placed::<N, false, ONE>,
        (_, 2, true) => placed::<N, false, TWICE>,
        (_, _, true) => placed::<N, false, TWICE_APART>,
        (_, _, false) => placed::<N, false, ONE_APART>,
    };
    all(from, count, sum, up, out, stride)
}

/// `sum_frames` for `count` frames, a multiple of 16 and more than 0.
///
/// # Safety
/// With `avx2()`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn sum<const N: usize>(from: &[[i32; 2]], sum: u32) -> u32 {
    debug_assert!(!from.is_empty() && from.len() % 16 == 0);
    placed::<N, false, NONE>(from.as_ptr(), from.len(), sum, 0, std::ptr::null_mut(), 0)
}

#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn placed<const N: usize, const JOINT: bool, const HOW: usize>(from: *const [i32; 2], count: usize, sum: u32, up: u32, out: *mut i32, stride: usize) -> u32 {
    let (mut from, mut out) = (from.cast::<__m256i>(), out);
    let up = _mm_cvtsi32_si128(up as i32);
    // Each sum is of every 16th frame, and their lanes come together at last.
    let times = _mm256_set1_epi32(3u32.wrapping_pow(16 * N as u32) as i32);
    let mut sums = [_mm256_setzero_si256(); 4];
    for _ in 0..count / 16 {
        let v0 = apart::<JOINT>(_mm256_loadu_si256(from));
        let v1 = apart::<JOINT>(_mm256_loadu_si256(from.add(1)));
        let v2 = apart::<JOINT>(_mm256_loadu_si256(from.add(2)));
        let v3 = apart::<JOINT>(_mm256_loadu_si256(from.add(3)));
        sums[0] = _mm256_add_epi32(_mm256_mullo_epi32(sums[0], times), v0);
        sums[1] = _mm256_add_epi32(_mm256_mullo_epi32(sums[1], times), v1);
        sums[2] = _mm256_add_epi32(_mm256_mullo_epi32(sums[2], times), v2);
        sums[3] = _mm256_add_epi32(_mm256_mullo_epi32(sums[3], times), v3);
        from = from.add(4);
        if HOW == NONE {
            continue;
        }
        if HOW == ONE {
            _mm256_storeu_si256(out.cast(), _mm256_sll_epi32(firsts(v0, v1), up));
            _mm256_storeu_si256(out.add(8).cast(), _mm256_sll_epi32(firsts(v2, v3), up));
            out = out.add(16);
            continue;
        }
        put::<HOW>(_mm256_sll_epi32(v0, up), out, stride);
        put::<HOW>(_mm256_sll_epi32(v1, up), out.add(4 * stride), stride);
        put::<HOW>(_mm256_sll_epi32(v2, up), out.add(8 * stride), stride);
        put::<HOW>(_mm256_sll_epi32(v3, up), out.add(12 * stride), stride);
        out = out.add(16 * stride);
    }
    let lanes: [[i32; 2]; 16] = std::mem::transmute(sums);
    let before = 3u32.wrapping_pow((N * (count - 16)) as u32);
    sum_frames::<N>(sum.wrapping_mul(before), &lanes)
}
/// Left and right from side and mid.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn apart<const JOINT: bool>(v: __m256i) -> __m256i {
    if !JOINT {
        return v;
    }
    let right = _mm256_sub_epi32(v, _mm256_srai_epi32::<1>(_mm256_shuffle_epi32::<0xa0>(v)));
    let left = _mm256_add_epi32(v, _mm256_shuffle_epi32::<0xf5>(right));
    _mm256_blend_epi32::<0xaa>(left, right)
}
/// The first samples of eight frames.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn firsts(a: __m256i, b: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0xd8>(_mm256_castps_si256(_mm256_shuffle_ps::<0x88>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))))
}
/// Four frames, which all have room.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn put<const HOW: usize>(v: __m256i, out: *mut i32, stride: usize) {
    let v = if HOW == TWICE || HOW == TWICE_APART { _mm256_shuffle_epi32::<0xa0>(v) } else { v };
    if HOW == ALL || HOW == TWICE {
        _mm256_storeu_si256(out.cast(), v);
        return;
    }
    let (a, b) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    if HOW == ONE_APART {
        out.write_unaligned(_mm_cvtsi128_si32(a));
        out.add(stride).write_unaligned(_mm_extract_epi32::<2>(a));
        out.add(2 * stride).write_unaligned(_mm_cvtsi128_si32(b));
        out.add(3 * stride).write_unaligned(_mm_extract_epi32::<2>(b));
    } else {
        let (a, b) = (_mm_castsi128_pd(a), _mm_castsi128_pd(b));
        _mm_storel_pd(out.cast(), a);
        _mm_storeh_pd(out.add(stride).cast(), a);
        _mm_storel_pd(out.add(2 * stride).cast(), b);
        _mm_storeh_pd(out.add(3 * stride).cast(), b);
    }
}

/// What eight samples add to the checksum of 32-bit ones, as `finish::add`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn adds(x: __m256i) -> __m256i {
    let low = _mm256_blend_epi16::<0xaa>(x, _mm256_setzero_si256());
    _mm256_add_epi32(_mm256_add_epi32(low, low), _mm256_add_epi32(low, _mm256_srli_epi32::<16>(x)))
}
/// The checksum after `count` samples, a multiple of 16 and more than 0, from `sum` before them, what
/// it is multiplied by for each, and the sums of every 16th's share.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn together(sums: [__m256i; 2], sum: u32, times: u32, count: usize) -> u32 {
    let lanes: [u32; 16] = std::mem::transmute(sums);
    lanes.iter().fold(sum.wrapping_mul(times.wrapping_pow(count as u32 - 16)), |s, x| s.wrapping_mul(times).wrapping_add(*x))
}

/// `Low::apply` for as many samples as it can, which is returned. All have `sent` bits more.
///
/// # Safety
/// With `avx2()`. `sent` is 1 to 14.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn low(xs: &mut [i32], l: &mut Low) -> usize {
    if l.fill.by == 0 { lows::<false>(xs, l) } else { lows::<true>(xs, l) }
}
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn lows<const FILL: bool>(xs: &mut [i32], l: &mut Low) -> usize {
    let s = l.sent as usize;
    // Four samples' bits are loaded at a time, in eight bytes.
    let room = (8 * l.extra.bytes.len()).saturating_sub(64 + l.extra.at);
    let groups = (xs.len() / 16).min((room / s + 4) / 16);
    if groups == 0 {
        return 0;
    }
    // Eight samples have a whole number of bytes, so all fours have one of two places in theirs.
    let at = [l.extra.at, l.extra.at + 4 * s];
    let mut from = at.map(|at| l.extra.bytes.as_ptr().add(at / 8));
    let places = |at: usize| std::array::from_fn::<_, 4, _>(|i| (at % 8 + i * s) as i64);
    let (p0, p1) = (places(at[0]), places(at[1]));
    let (p0, p1) = (_mm256_loadu_si256(p0.as_ptr().cast()), _mm256_loadu_si256(p1.as_ptr().cast()));
    let mask = _mm256_set1_epi64x((1 << s) - 1);
    let (sent, by, up) = (_mm_cvtsi32_si128(s as i32), _mm_cvtsi32_si128(l.fill.by as i32), _mm_cvtsi32_si128(l.up as i32));
    let (ones, same) = (_mm256_set1_epi32(l.fill.ones), _mm256_set1_epi32(l.fill.same));
    let times = _mm256_set1_epi32(9u32.wrapping_pow(16) as i32);
    let mut sums = [_mm256_setzero_si256(); 2];
    let mut p = xs.as_mut_ptr();
    for _ in 0..groups {
        for sum in &mut sums {
            let a = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(from[0].cast::<i64>().read_unaligned()), p0), mask);
            let b = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(from[1].cast::<i64>().read_unaligned()), p1), mask);
            from = [from[0].add(s), from[1].add(s)];
            let mut x = _mm256_or_si256(_mm256_sll_epi32(_mm256_loadu_si256(p.cast()), sent), firsts(a, b));
            if FILL {
                let last = _mm256_sign_epi32(_mm256_and_si256(x, _mm256_set1_epi32(1)), _mm256_set1_epi32(-1));
                x = _mm256_or_si256(_mm256_or_si256(_mm256_sll_epi32(x, by), ones), _mm256_and_si256(last, same));
            }
            *sum = _mm256_add_epi32(_mm256_mullo_epi32(*sum, times), adds(x));
            _mm256_storeu_si256(p.cast(), _mm256_sll_epi32(x, up));
            p = p.add(8);
        }
    }
    let count = 16 * groups;
    l.extra.at += count * s;
    l.sum = together(sums, l.sum, 9, count);
    count
}

/// `Floats::apply` for as many samples as it can, which is returned: up to eight of which one is out of
/// the ordinary, or the stream of low bits comes to its end.
///
/// # Safety
/// With `avx2()`. The largest exponent is 24 to 254, and no sample has a bit of its own that tells
/// whether its low bits are ones.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn floats(xs: &mut [i32], f: &mut Floats) -> usize {
    let done = match (f.ones(), f.low_sent()) {
        (true, _) => normalized::<true, false>(xs, f),
        (_, true) => normalized::<false, true>(xs, f),
        _ => normalized::<false, false>(xs, f),
    };
    if f.sent() {
        // After all of them, as bits that were put into memory one by one can't be loaded together at once.
        let (rows, rest) = xs[..done].as_chunks::<16>();
        if !rows.is_empty() {
            let times = _mm256_set1_epi32(27u32.wrapping_pow(16) as i32);
            let mut sums = [_mm256_setzero_si256(); 2];
            for row in rows {
                for (sum, eight) in sums.iter_mut().zip(row.as_chunks::<8>().0) {
                    let x = _mm256_loadu_si256(eight.as_ptr().cast());
                    let m = _mm256_and_si256(x, _mm256_set1_epi32(0x7fffff));
                    let e = _mm256_and_si256(_mm256_srli_epi32::<23>(x), _mm256_set1_epi32(255));
                    let m = _mm256_add_epi32(m, _mm256_slli_epi32::<3>(m));
                    let e = _mm256_add_epi32(_mm256_add_epi32(e, e), _mm256_add_epi32(e, _mm256_srli_epi32::<31>(x)));
                    *sum = _mm256_add_epi32(_mm256_mullo_epi32(*sum, times), _mm256_add_epi32(m, e));
                }
            }
            f.sum = together(sums, f.sum, 27, 16 * rows.len());
        }
        for x in rest {
            let x = *x as u32;
            f.sum = f.sum.wrapping_mul(27).wrapping_add((x & 0x7fffff) * 9 + (x >> 23 & 255) * 3 + (x >> 31));
        }
    }
    done
}
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn normalized<const ONES: bool, const LOW: bool>(xs: &mut [i32], f: &mut Floats) -> usize {
    let shift = _mm_cvtsi32_si128(f.shift as i32);
    // A conversion counts from the value's highest bit, WavPack from the 24th.
    let lift = _mm256_set1_epi32((f.max_exp as i32 - 150) << 23);
    let zero = _mm256_setzero_si256();
    let (zeros_sent, large) = (_mm256_set1_epi32(-(f.zeros_sent() as i32)), _mm256_set1_epi32(!0xffffff));
    let fewer = _mm256_set1_epi32(f.min_zeros as i32);
    let most = _mm256_set1_epi32(if f.max_ones == 0 { 32 } else { f.max_ones as i32 });
    let (bytes, mut at) = (f.extra.bytes, f.extra.at);
    let mut done = 0;
    for eight in xs.as_chunks_mut::<8>().0 {
        // Eight samples take 23 bytes at most, and the last load goes eight on.
        if LOW && at / 8 + 32 > bytes.len() {
            break;
        }
        let v = _mm256_loadu_si256(eight.as_ptr().cast());
        let m = _mm256_abs_epi32(_mm256_sll_epi32(v, shift));
        let none = _mm256_cmpeq_epi32(m, zero);
        // Too large ones, those that the shift made zeros, and zeros where they have more to them.
        let lost = _mm256_andnot_si256(_mm256_cmpeq_epi32(v, zero), none);
        let odd = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(m, large), lost), _mm256_and_si256(none, zeros_sent));
        if _mm256_testz_si256(odd, odd) == 0 {
            break;
        }
        // The float below that of the next number has all ones where this one's ends.
        let mut x = if ONES {
            let next = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_add_epi32(m, _mm256_set1_epi32(1))));
            _mm256_add_epi32(next, _mm256_set1_epi32(-1))
        } else {
            _mm256_castps_si256(_mm256_cvtepi32_ps(m))
        };
        let missing = _mm256_andnot_si256(none, _mm256_sub_epi32(_mm256_set1_epi32(150), _mm256_srli_epi32::<23>(x)));
        x = _mm256_andnot_si256(none, _mm256_add_epi32(x, lift));
        x = _mm256_or_si256(x, _mm256_and_si256(v, _mm256_set1_epi32(i32::MIN)));
        _mm256_storeu_si256(eight.as_mut_ptr().cast(), x);
        if LOW {
            let count = _mm256_min_epi32(_mm256_subs_epu16(missing, fewer), most);
            let zeros = _mm256_sub_epi32(missing, count);
            let count: [u32; 8] = std::mem::transmute(count);
            let zeros: [u32; 8] = std::mem::transmute(zeros);
            // Two samples have at most 46 bits.
            for i in [0, 2, 4, 6] {
                let word = bytes.as_ptr().add(at / 8).cast::<u64>().read_unaligned() >> (at % 8);
                eight[i] |= (_bzhi_u64(word, count[i]) << zeros[i]) as i32;
                eight[i + 1] |= (_bzhi_u64(word >> count[i], count[i + 1]) << zeros[i + 1]) as i32;
                at += (count[i] + count[i + 1]) as usize;
            }
        }
        done += 8;
    }
    f.extra.at = at;
    done
}

/// Takes `sent` bits of each sample above the lowest `shift` out to `bits` and moves the samples down by
/// both. Goes on with the checksum in `sum`. Returns for how many frames it did so.
///
/// # Safety
/// With `avx2()`. `sent` is 1 to 14.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn split<const N: usize>(data: &mut [[i32; 2]], shift: u32, sent: u32, sum: &mut u32, bits: &mut Vec<u8>) -> usize {
    let s = sent as usize;
    let count = data.len() * N / 16 * 16;
    if count == 0 {
        return 0;
    }
    // Eight samples are `s` bytes, but 16 are written.
    bits.reserve(count / 8 * s + 16);
    let mut out = bits.as_mut_ptr().add(bits.len());
    let mask = _mm256_set1_epi32((1 << s) - 1);
    let (low, two, four) = (_mm_cvtsi32_si128(shift as i32), _mm_cvtsi32_si128(32 - s as i32), _mm_cvtsi32_si128(2 * s as i32));
    let down = _mm_cvtsi32_si128(shift as i32 + s as i32);
    let pair = _mm256_set1_epi64x((1 << (2 * s)) - 1);
    let times = _mm256_set1_epi32(9u32.wrapping_pow(16) as i32);
    let mut sums = [_mm256_setzero_si256(); 2];
    let mut p = data.as_mut_ptr().cast::<__m256i>();
    for _ in 0..count / 16 {
        for sum in &mut sums {
            let v = _mm256_loadu_si256(p);
            _mm256_storeu_si256(p, _mm256_sra_epi32(v, down));
            p = p.add(1);
            let x = if N == 2 {
                v
            } else {
                let w = _mm256_loadu_si256(p);
                _mm256_storeu_si256(p, _mm256_sra_epi32(w, down));
                p = p.add(1);
                firsts(v, w)
            };
            *sum = _mm256_add_epi32(_mm256_mullo_epi32(*sum, times), adds(x));
            // Two samples' bits side by side, then four's.
            let x = _mm256_and_si256(_mm256_srl_epi32(x, low), mask);
            let x = _mm256_and_si256(_mm256_or_si256(x, _mm256_srl_epi64(x, two)), pair);
            let x = _mm256_or_si256(x, _mm256_sll_epi64(_mm256_unpackhi_epi64(x, x), four));
            let a = _mm_cvtsi128_si64(_mm256_castsi256_si128(x)) as u64;
            let b = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(x)) as u64;
            out.cast::<[u64; 2]>().write_unaligned([a | b << (4 * s), b >> (64 - 4 * s)]);
            out = out.add(s);
        }
    }
    bits.set_len(bits.len() + count / 8 * s);
    *sum = together(sums, *sum, 9, count);
    count / N
}

/// The upper three bytes of each sample, for the MD5. Returns for how many samples it did so.
///
/// # Safety
/// With `avx2()`. `out` has three bytes for each sample.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn pack_24(pcm: &[i32], out: &mut [u8]) -> usize {
    debug_assert!(out.len() >= 3 * pcm.len());
    // The last of 24 bytes is followed by four more.
    let groups = pcm.len().saturating_sub(2) / 8;
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -1, -1, -1, -1));
    let (mut from, mut to) = (pcm.as_ptr(), out.as_mut_ptr());
    for _ in 0..groups {
        let x = _mm256_shuffle_epi8(_mm256_loadu_si256(from.cast()), order);
        _mm_storeu_si128(to.cast(), _mm256_castsi256_si128(x));
        _mm_storeu_si128(to.add(12).cast(), _mm256_extracti128_si256::<1>(x));
        (from, to) = (from.add(8), to.add(24));
    }
    8 * groups
}

/// `sum_words` for whole groups of 128 bytes. Returns the sum and for how many bytes it is.
///
/// # Safety
/// With `avx2()`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn words(sum: u32, bytes: &[u8]) -> (u32, usize) {
    let (groups, _) = bytes.as_chunks::<128>();
    if groups.is_empty() {
        return (sum, 0);
    }
    // Words are taken as signed ones, which is made up for in the sum of each eight.
    let sign = _mm256_set1_epi16(i16::MIN);
    let bias = _mm256_set1_epi32(0x8000 * 3280);
    let powers = _mm256_broadcastsi128_si256(_mm_setr_epi16(2187, 729, 243, 81, 27, 9, 3, 1));
    let times = _mm256_set1_epi32(3u32.wrapping_pow(64) as i32);
    let mut all = _mm256_setzero_si256();
    for g in groups {
        let p = g.as_ptr().cast::<__m256i>();
        let a = _mm256_madd_epi16(_mm256_xor_si256(_mm256_loadu_si256(p), sign), powers);
        let b = _mm256_madd_epi16(_mm256_xor_si256(_mm256_loadu_si256(p.add(1)), sign), powers);
        let c = _mm256_madd_epi16(_mm256_xor_si256(_mm256_loadu_si256(p.add(2)), sign), powers);
        let d = _mm256_madd_epi16(_mm256_xor_si256(_mm256_loadu_si256(p.add(3)), sign), powers);
        let eights = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        all = _mm256_add_epi32(_mm256_mullo_epi32(all, times), _mm256_add_epi32(eights, bias));
    }
    let lanes: [u32; 8] = std::mem::transmute(all);
    let before = 3u32.wrapping_pow(64 * (groups.len() as u32 - 1));
    let sum = [0, 4, 1, 5, 2, 6, 3, 7].iter().fold(sum.wrapping_mul(before), |s, &i| s.wrapping_mul(6561).wrapping_add(lanes[i]));
    (sum, 128 * groups.len())
}

/// `N` samples of each frame of `stride`, from `first` on, moved down. Returns for how many frames it did so.
///
/// # Safety
/// With `avx2()`. The channels are there, and `out` has room for all frames.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn take<const N: usize>(pcm: &[i32], first: usize, stride: usize, down: u32, out: *mut [i32; 2]) -> usize {
    let groups = pcm.len() / stride / 4;
    let down = _mm_cvtsi32_si128(down as i32);
    let (mut from, mut out) = (pcm.as_ptr().add(first), out.cast::<__m256i>());
    for _ in 0..groups {
        let v = if N == 2 && stride == 2 {
            _mm256_loadu_si256(from.cast())
        } else if N == 2 {
            let a = _mm_loadh_pd(_mm_load_sd(from.cast()), from.add(stride).cast());
            let b = _mm_loadh_pd(_mm_load_sd(from.add(2 * stride).cast()), from.add(3 * stride).cast());
            _mm256_castpd_si256(_mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(a), b))
        } else {
            let a = _mm_movelh_ps(_mm_load_ss(from.cast()), _mm_load_ss(from.add(stride).cast()));
            let b = _mm_movelh_ps(_mm_load_ss(from.add(2 * stride).cast()), _mm_load_ss(from.add(3 * stride).cast()));
            _mm256_castps_si256(_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(a), b))
        };
        _mm256_storeu_si256(out, _mm256_sra_epi32(v, down));
        (from, out) = (from.wrapping_add(4 * stride), out.add(1));
    }
    4 * groups
}

/// `Entropy::scan` for two channels: both ways that a median can move are worked out while the sample is
/// being compared.
///
/// # Safety
/// With `avx2()`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn scan(medians: &mut [[u32; 3]; 2], frames: &[[i32; 2]]) {
    let each = |x: [i32; 3]| [x[0], x[1], x[2], 0, x[0], x[1], x[2], 0];
    let (up, down, by, more) = (each([128, 64, 32]), each([126, 62, 30]), each([7, 6, 5]), each([0, 1, 2]));
    let up = _mm256_loadu_si256(up.as_ptr().cast());
    let down = _mm256_loadu_si256(down.as_ptr().cast());
    let by = _mm256_loadu_si256(by.as_ptr().cast());
    let more = _mm256_loadu_si256(more.as_ptr().cast());
    let spread = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let first = _mm256_setr_epi32(-1, 0, 0, 0, -1, 0, 0, 0);
    let most = _mm256_set1_epi32(i32::MAX);
    let [l, r] = *medians;
    let mut m = _mm256_setr_epi32(l[0] as i32, l[1] as i32, l[2] as i32, 0, r[0] as i32, r[1] as i32, r[2] as i32, 0);
    for frame in frames.iter().rev() {
        let x = _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_loadl_epi64(frame.as_ptr().cast())), spread);
        // The first class ends below the first of these sums, less one, the next below the second. They fit
        // in 31 bits.
        let x = _mm256_min_epu32(_mm256_abs_epi32(x), most);
        let parts = _mm256_srli_epi32::<4>(m);
        let sums = _mm256_add_epi32(_mm256_add_epi32(parts, _mm256_bslli_epi128::<4>(parts)), _mm256_add_epi32(_mm256_bslli_epi128::<8>(parts), more));
        let above = _mm256_cmpgt_epi32(x, sums);
        // The medians below its class go up by five parts, that of its class goes down by two.
        let five = _mm256_srlv_epi32(_mm256_add_epi32(m, up), by);
        let five = _mm256_add_epi32(five, _mm256_slli_epi32::<2>(five));
        let two = _mm256_srlv_epi32(_mm256_add_epi32(m, down), by);
        let two = _mm256_add_epi32(two, two);
        let next = _mm256_or_si256(_mm256_bslli_epi128::<4>(above), first);
        let change = _mm256_sub_epi32(_mm256_and_si256(above, _mm256_add_epi32(five, two)), _mm256_and_si256(next, two));
        m = _mm256_add_epi32(m, change);
    }
    let m: [u32; 8] = std::mem::transmute(m);
    *medians = [[m[0], m[1], m[2]], [m[4], m[5], m[6]]];
}

/// `search::cost` for as many frames as go into whole groups, and how many those are. The limit is under 2^15.
///
/// # Safety
/// With `avx2()`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn cost<const N: usize>(frames: &[[i32; 2]], limit: u32) -> (u64, usize) {
    let (groups, _) = frames.as_chunks::<8>();
    let (mut sum, mut top) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    let heard = _mm256_set1_epi64x(if N == 2 { -1 } else { u32::MAX as i64 });
    // 2^17 times two sizes fit in 32 bits.
    debug_assert!(groups.len() <= 1 << 17);
    for g in groups {
        let p = g.as_ptr().cast::<__m256i>();
        let (a, b) = (_mm256_and_si256(_mm256_loadu_si256(p), heard), _mm256_and_si256(_mm256_loadu_si256(p.add(1)), heard));
        let (both, larger) = Avx2(a).sizes(Avx2(b));
        sum = _mm256_add_epi32(sum, both.0);
        top = _mm256_max_epi32(top, larger.0);
    }
    let (sum, top): ([u32; 8], [u32; 8]) = (std::mem::transmute(sum), std::mem::transmute(top));
    let done = 8 * groups.len();
    if top.iter().any(|&x| x >= limit) { (u64::MAX, done) } else { (sum.iter().map(|&x| x as u64).sum(), done) }
}
