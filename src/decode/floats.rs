//! What libavcodec's decoders of lossy formats give, as samples of 32 bits.

/// `out` gets planes of floats up to 1, interleaved and left-justified. The multiplication is exact.
pub fn weave(planes: &[&[f32]], out: &mut [i32]) {
    let ch = planes.len();
    #[cfg(target_arch = "x86_64")]
    let done = if is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has it.
        unsafe { wide(planes, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (c, plane) in planes.iter().enumerate() {
        for (to, v) in out[done * ch..].iter_mut().skip(c).step_by(ch).zip(&plane[done..]) {
            *to = (*v * 2147483648.0) as i32;
        }
    }
}

/// Does whole eights of frames of up to eight channels and returns how many frames that were.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn wide(planes: &[&[f32]], out: &mut [i32]) -> usize {
    use std::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eight(from: *const f32) -> __m256i {
        let full = _mm256_set1_ps(2147483648.0);
        let v = _mm256_mul_ps(_mm256_loadu_ps(from), full);
        // What is too loud comes as the lowest number, from which the mask makes the highest one.
        let loud = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(v, full));
        let whole = _mm256_xor_si256(_mm256_cvttps_epi32(v), loud);
        _mm256_and_si256(whole, _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(v, v)))
    }
    let ch = planes.len();
    let frames = planes.iter().map(|p| p.len()).min().unwrap_or(0).min(out.len() / ch.max(1)) / 8 * 8;
    let to = out.as_mut_ptr();
    match *planes {
        [one] => {
            for f in (0..frames).step_by(8) {
                _mm256_storeu_si256(to.add(f).cast(), eight(one.as_ptr().add(f)));
            }
        }
        [left, right] => {
            for f in (0..frames).step_by(8) {
                let (l, r) = (eight(left.as_ptr().add(f)), eight(right.as_ptr().add(f)));
                let (low, high) = (_mm256_unpacklo_epi32(l, r), _mm256_unpackhi_epi32(l, r));
                _mm256_storeu_si256(to.add(2 * f).cast(), _mm256_permute2x128_si256::<0x20>(low, high));
                _mm256_storeu_si256(to.add(2 * f + 8).cast(), _mm256_permute2x128_si256::<0x31>(low, high));
            }
        }
        _ if (3..=8).contains(&ch) => {
            // Each frame is written as eight samples, of which the next one covers those too many. So the last eight
            // frames are left.
            let frames = frames.saturating_sub(8);
            let mut from = [planes[0].as_ptr(); 8];
            for (from, plane) in from.iter_mut().zip(planes) {
                *from = plane.as_ptr();
            }
            for f in (0..frames).step_by(8) {
                let mut rows = [_mm256_setzero_si256(); 8];
                for c in 0..ch {
                    rows[c] = eight(from[c].add(f));
                }
                let [a, b, c, d, e, g, h, i] = rows;
                let (ab, cd, eg, hi) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d), _mm256_unpacklo_epi32(e, g), _mm256_unpacklo_epi32(h, i));
                let (ab2, cd2, eg2, hi2) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d), _mm256_unpackhi_epi32(e, g), _mm256_unpackhi_epi32(h, i));
                let halves = [
                    (_mm256_unpacklo_epi64(ab, cd), _mm256_unpacklo_epi64(eg, hi)),
                    (_mm256_unpackhi_epi64(ab, cd), _mm256_unpackhi_epi64(eg, hi)),
                    (_mm256_unpacklo_epi64(ab2, cd2), _mm256_unpacklo_epi64(eg2, hi2)),
                    (_mm256_unpackhi_epi64(ab2, cd2), _mm256_unpackhi_epi64(eg2, hi2)),
                ];
                let to = to.add(f * ch);
                for n in 0..4 {
                    _mm256_storeu_si256(to.add(n * ch).cast(), _mm256_permute2x128_si256::<0x20>(halves[n].0, halves[n].1));
                }
                for n in 0..4 {
                    _mm256_storeu_si256(to.add((n + 4) * ch).cast(), _mm256_permute2x128_si256::<0x31>(halves[n].0, halves[n].1));
                }
            }
            return frames;
        }
        _ => return 0,
    }
    frames
}

#[cfg(test)]
mod tests {
    #[test]
    fn floats_as_one_by_one() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0, 1e30, -1e30, 1e-40, -0.0, f32::from_bits(0x3f7f_ffff), 0.1];
        for ch in [1, 2, 3, 6, 8, 11] {
            for n in [0, 1, 7, 8, 9, 100] {
                let planes: Vec<Vec<f32>> = (0..ch).map(|c| (0..n).map(|i| if i % 3 == 0 { odd[(i / 3 + c) % 11] } else { ((i * 7 + c) as f32).sin() * 1.1 }).collect()).collect();
                let mut out = vec![0; n * ch];
                super::weave(&planes.iter().map(|p| &p[..]).collect::<Vec<_>>(), &mut out);
                for (i, v) in out.iter().enumerate() {
                    assert_eq!(*v, (planes[i % ch][i / ch] as f64 * 2147483648.0) as i32);
                }
            }
        }
    }
}
