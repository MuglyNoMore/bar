//! CRC-24 with the polynomial 0x864cfb, the most significant bit first, that begins with 0xb704ce:
//! OpenPGP's. By tables, or by carry-less multiplication as FLAC's CRC-16 is (`flac::crc`).

use crate::crc::{more, tables, Tables};

const POLYNOMIAL: u32 = 0x0086_4cfb;
const START: u32 = 0x00b7_04ce;

static TABLES: Tables = tables(POLYNOMIAL << 8);

pub fn crc24(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 128 && super::avx2() {
        // SAFETY: asked just now.
        return unsafe { folded(START << 8, data) } >> 8;
    }
    more(&TABLES, START << 8, data) >> 8
}

#[cfg(test)]
thread_local! {
    /// Take any checksum, so that damage gets further.
    pub static TRUST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the bytes from `start` on end with their CRC at `end`, its lowest byte first.
pub fn good(data: &[u8], start: usize, end: usize) -> bool {
    match data.get(start..end).and_then(|d| d.split_last_chunk()) {
        #[cfg(test)]
        Some(_) if TRUST.get() => true,
        Some((d, &[a, b, c])) => crc24(d) == u32::from_le_bytes([a, b, c, 0]),
        None => false,
    }
}

/// x^n modulo the polynomial.
#[cfg(target_arch = "x86_64")]
const fn power(n: u32) -> i64 {
    let mut r = 1;
    let mut i = 0;
    while i < n {
        r <<= 1;
        if r >> 24 == 1 {
            r ^= 1 << 24 | POLYNOMIAL;
        }
        i += 1;
    }
    r as i64
}

/// Four registers of 16 bytes, each of which stands for all before it modulo the polynomial.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,ssse3")]
unsafe fn folded(crc: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    const FAR: (i64, i64) = (power(512 + 64), power(512));
    const NEAR: (i64, i64) = (power(128 + 64), power(128));
    #[target_feature(enable = "pclmulqdq,ssse3")]
    #[inline]
    unsafe fn load(b: &[u8; 16]) -> __m128i {
        _mm_shuffle_epi8(_mm_loadu_si128(b.as_ptr().cast()), _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
    }
    #[target_feature(enable = "pclmulqdq,ssse3")]
    #[inline]
    unsafe fn fold(x: __m128i, by: __m128i, next: __m128i) -> __m128i {
        _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x11>(x, by), _mm_clmulepi64_si128::<0>(x, by)), next)
    }
    let (blocks, rest) = data.as_chunks::<16>();
    let (fours, singles) = blocks.as_chunks::<4>();
    let Some((first, fours)) = fours.split_first() else { return more(&TABLES, crc, data) };
    let mut x = [
        _mm_xor_si128(load(&first[0]), _mm_set_epi64x((crc as i64) << 32, 0)),
        load(&first[1]),
        load(&first[2]),
        load(&first[3]),
    ];
    let far = _mm_set_epi64x(FAR.0, FAR.1);
    for four in fours {
        x = [fold(x[0], far, load(&four[0])), fold(x[1], far, load(&four[1])), fold(x[2], far, load(&four[2])), fold(x[3], far, load(&four[3]))];
    }
    let near = _mm_set_epi64x(NEAR.0, NEAR.1);
    let mut all = fold(fold(fold(x[0], near, x[1]), near, x[2]), near, x[3]);
    for one in singles {
        all = fold(all, near, load(one));
    }
    let mut last = [0u8; 16];
    _mm_storeu_si128(last.as_mut_ptr().cast(), _mm_shuffle_epi8(all, _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)));
    more(&TABLES, more(&TABLES, 0, &last), rest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ways_agree() {
        assert_eq!(crc24(b"123456789"), 0x21_cf02);
        assert_eq!(crc24(b""), START);
        let data: Vec<u8> = (0..1000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        for len in 0..data.len() {
            let mut one = START << 8;
            for b in &data[..len] {
                one ^= (*b as u32) << 24;
                for _ in 0..8 {
                    one = one << 1 ^ if one >> 31 == 1 { POLYNOMIAL << 8 } else { 0 };
                }
            }
            assert_eq!(more(&TABLES, START << 8, &data[..len]), one, "{len}");
            assert_eq!(crc24(&data[..len]), one >> 8, "{len}");
        }
    }
}
