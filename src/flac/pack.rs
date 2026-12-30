//! Samples as the bytes a stream's MD5 is computed over: interleaved, of each its low bytes, as many as its size takes, the least
//! significant first.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Appends samples that are interleaved already, and shifted left by `shift`, to `packed`: of each its low `bytes` bytes (1 to 4).
pub fn interleaved(packed: &mut Vec<u8>, samples: &[i32], bytes: usize, shift: u32) {
    let (start, shift) = (packed.len(), shift & 31);
    packed.resize(start + samples.len() * bytes, 0);
    let out = &mut packed[start..];
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        done = unsafe {
            match bytes {
                2 => twos(out, samples, shift),
                3 => threes(out, samples, shift),
                _ => 0,
            }
        };
    }
    plain(&mut out[done * bytes..], &samples[done..], bytes, shift);
}

/// What [`interleaved`] writes, in a loop for each number of bytes, so that the compiler sees fixed sizes.
fn plain(out: &mut [u8], samples: &[i32], bytes: usize, shift: u32) {
    #[inline(always)]
    fn pack<const B: usize>(out: &mut [u8], samples: &[i32], shift: u32) {
        for (bytes, &s) in out.chunks_exact_mut(B).zip(samples) {
            bytes.copy_from_slice(&(s >> shift).to_le_bytes()[..B]);
        }
    }
    match bytes {
        1 => pack::<1>(out, samples, shift),
        2 => pack::<2>(out, samples, shift),
        3 => pack::<3>(out, samples, shift),
        _ => pack::<4>(out, samples, shift),
    }
}

/// Sixteen samples at a time to two bytes each. Gives how many are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn twos(out: &mut [u8], samples: &[i32], shift: u32) -> usize {
    let (by, low) = (_mm_cvtsi32_si128(shift as i32), _mm256_set1_epi32(0xffff));
    let (sixteens, outs) = (samples.as_chunks::<16>().0, out.as_chunks_mut::<32>().0);
    for (from, to) in sixteens.iter().zip(outs) {
        // SAFETY: two times eight of sixteen samples.
        let (a, b) = unsafe { (_mm256_loadu_si256(from.as_ptr().cast()), _mm256_loadu_si256(from.as_ptr().add(8).cast())) };
        let a = _mm256_and_si256(_mm256_sra_epi32(a, by), low);
        let b = _mm256_and_si256(_mm256_sra_epi32(b, by), low);
        let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(a, b));
        // SAFETY: thirty-two bytes.
        unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), v) };
    }
    sixteens.len() * 16
}

/// Eight samples at a time to three bytes each. Gives how many are done: not the last ones, as four bytes more are written.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn threes(out: &mut [u8], samples: &[i32], shift: u32) -> usize {
    assert!(out.len() >= 3 * samples.len());
    let by = _mm_cvtsi32_si128(shift as i32);
    let low = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1));
    let mut at = 0;
    while at + 10 <= samples.len() {
        // SAFETY: eight samples from `at` on; twenty-eight bytes from their place on, of the thirty that ten samples take.
        unsafe {
            let v = _mm256_loadu_si256(samples.as_ptr().add(at).cast());
            let v = _mm256_shuffle_epi8(_mm256_sra_epi32(v, by), low);
            let to = out.as_mut_ptr().add(3 * at);
            _mm_storeu_si128(to.cast(), _mm256_castsi256_si128(v));
            _mm_storeu_si128(to.add(12).cast(), _mm256_extracti128_si256::<1>(v));
        }
        at += 8;
    }
    at
}

/// Four planes' eight samples as eight rows of four: rows 0 and 4, 1 and 5, 2 and 6, 3 and 7. Rows to planes is the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub fn turn([a, b, c, d]: [__m256i; 4]) -> [__m256i; 4] {
    let (e, f) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let (g, h) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
    [_mm256_unpacklo_epi64(e, g), _mm256_unpackhi_epi64(e, g), _mm256_unpacklo_epi64(f, h), _mm256_unpackhi_epi64(f, h)]
}

/// Samples of channels as the bytes the MD5 is of, eight frames at a time, for two channels or more. `out` must have room for
/// sixteen bytes more. Gives how many frames it has done, from the first on: none without AVX2, all but the last few with it.
#[cfg(target_arch = "x86_64")]
pub fn frames(planes: &[&[i32]], bytes: usize, out: &mut [u8]) -> usize {
    #[target_feature(enable = "avx2")]
    fn eights<const B: usize>(planes: &[&[i32]], out: &mut [u8]) -> usize {
        let (channels, n) = (planes.len(), planes[0].len());
        let frame = channels * B;
        assert!((2..=8).contains(&channels) && planes.iter().all(|plane| plane.len() == n) && out.len() >= n * frame + 16);
        // The low bytes of four samples side by side.
        let low: [i8; 16] = std::array::from_fn(|i| if i < 4 * B { (i / B * 4 + i % B) as i8 } else { -1 });
        // SAFETY: sixteen bytes of an array.
        let low = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(low.as_ptr().cast()) });
        // SAFETY: `$at` and the seven after it are places in each plane.
        macro_rules! load {
            ($c:expr, $at:expr) => {
                if $c < channels { unsafe { _mm256_loadu_si256(planes[$c].as_ptr().add($at).cast()) } } else { _mm256_setzero_si256() }
            };
        }
        // Each store is of sixteen bytes, of which those beyond its samples are gone over by the next one.
        // SAFETY: `$to` is less than `n * frame`, and `out` has sixteen bytes more.
        macro_rules! store {
            ($to:expr, $v:expr) => {
                unsafe { _mm_storeu_si128(out.as_mut_ptr().add($to).cast(), $v) }
            };
        }
        let whole = n / 8 * 8;
        for at in (0..whole).step_by(8) {
            if channels == 2 {
                let (l, r) = (load!(0, at), load!(1, at));
                if B == 2 {
                    // A frame is one word.
                    let v = _mm256_blend_epi16::<0xaa>(l, _mm256_slli_epi32::<16>(r));
                    // SAFETY: eight frames of four bytes, which `out` has from here on.
                    unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(at * frame).cast(), v) };
                    continue;
                }
                let a = _mm256_shuffle_epi8(_mm256_unpacklo_epi32(l, r), low);
                let b = _mm256_shuffle_epi8(_mm256_unpackhi_epi32(l, r), low);
                store!(at * frame, _mm256_castsi256_si128(a));
                store!((at + 2) * frame, _mm256_castsi256_si128(b));
                store!((at + 4) * frame, _mm256_extracti128_si256::<1>(a));
                store!((at + 6) * frame, _mm256_extracti128_si256::<1>(b));
                continue;
            }
            let mut first = turn([load!(0, at), load!(1, at), load!(2, at), load!(3, at)]);
            let mut second = [_mm256_setzero_si256(); 4];
            if channels > 4 {
                second = turn([load!(4, at), load!(5, at), load!(6, at), load!(7, at)]);
            }
            for r in 0..4 {
                first[r] = _mm256_shuffle_epi8(first[r], low);
                second[r] = _mm256_shuffle_epi8(second[r], low);
            }
            for r in 0..4 {
                store!((at + r) * frame, _mm256_castsi256_si128(first[r]));
                if channels > 4 {
                    store!((at + r) * frame + 4 * B, _mm256_castsi256_si128(second[r]));
                }
            }
            for r in 0..4 {
                store!((at + 4 + r) * frame, _mm256_extracti128_si256::<1>(first[r]));
                if channels > 4 {
                    store!((at + 4 + r) * frame + 4 * B, _mm256_extracti128_si256::<1>(second[r]));
                }
            }
        }
        whole
    }
    if planes.len() < 2 || !std::is_x86_feature_detected!("avx2") {
        return 0;
    }
    // SAFETY: the processor has AVX2.
    unsafe {
        match bytes {
            1 => eights::<1>(planes, out),
            2 => eights::<2>(planes, out),
            3 => eights::<3>(planes, out),
            _ => eights::<4>(planes, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_as_the_plain_loop() {
        let samples: Vec<i32> = (0..200i32).map(|i| i.wrapping_mul(0x0fed_cba9) ^ 0x1234_5678).collect();
        for bytes in 1..=4 {
            for len in (0..70).chain([199, 200]) {
                // 12 is that of 20 bits in three bytes, where the sign fills the upper four.
                for shift in [0, 8, 12, 13, 16, 31] {
                    let mut want = vec![7; 3 + len * bytes];
                    plain(&mut want[3..], &samples[..len], bytes, shift);
                    let mut got = vec![7; 3];
                    interleaved(&mut got, &samples[..len], bytes, shift);
                    assert_eq!(got, want, "{len} samples, {bytes} bytes, shift {shift}");
                }
            }
        }
    }
}
