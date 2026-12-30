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

//! What is done with vectors on x86-64, chosen at run time.

use std::arch::x86_64::*;
use std::sync::OnceLock;

#[cfg(test)]
thread_local! {
    /// Makes this thread use the portable code, for tests that compare the two.
    pub static PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether to use AVX2 and what came with it. `BARFOO_APE=plain` forces the portable code.
pub fn avx2() -> bool {
    #[cfg(test)]
    if PLAIN.get() {
        return false;
    }
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        use std::is_x86_feature_detected as has;
        std::env::var_os("BARFOO_APE").is_none_or(|v| v != "plain") && has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("movbe") && has!("fma") && has!("popcnt")
    })
}

/// `old::long_plain` with vectors.
#[target_feature(enable = "avx2")]
pub fn long<const N: usize>(data: &mut [i32], shift: u32) {
    super::old::long_plain::<N>(data, shift)
}

/// Adds samples, which are left-justified, as a WAV file has them.
#[target_feature(enable = "avx2")]
pub fn raw(samples: &[i32], depth: u32, out: &mut Vec<u8>) {
    let size = depth as usize / 8;
    let start = out.len();
    out.reserve(samples.len() * size + 32);
    let to = out.as_mut_ptr().wrapping_add(start).cast::<__m256i>();
    let from = |i: usize| {
        let s: &[i32; 8] = samples[i..i + 8].try_into().unwrap();
        // SAFETY: there are eight.
        unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
    };
    let mut done = 0;
    match depth {
        16 => {
            for i in (0..samples.len() / 16 * 16).step_by(16) {
                let v = _mm256_packs_epi32(_mm256_srai_epi32::<16>(from(i)), _mm256_srai_epi32::<16>(from(i + 8)));
                // SAFETY: there is room for all samples and 32 bytes more.
                unsafe { _mm256_storeu_si256(to.byte_add(i * 2), _mm256_permute4x64_epi64::<0xd8>(v)) };
            }
            done = samples.len() / 16 * 16;
        }
        24 => {
            let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -1, -1, -1, -1));
            for i in (0..samples.len() / 8 * 8).step_by(8) {
                let v = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(from(i), order), _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7));
                // SAFETY: as above.
                unsafe { _mm256_storeu_si256(to.byte_add(i * 3), v) };
            }
            done = samples.len() / 8 * 8;
        }
        _ => {}
    }
    // SAFETY: so many bytes were written.
    unsafe { out.set_len(start + done * size) };
    super::raw_plain(&samples[done..], depth, out);
}
