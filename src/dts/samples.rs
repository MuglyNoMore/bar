// Part of barfoo's DTS decoder, under the GNU Lesser General Public License, version 2.1 or later:
// see COPYING.DTS at the root of this repository for the full text.

//! The core's samples with AVX2, where they aren't in Huffman codes. A band has as few as eight in a subframe, so that
//! a wrongly foreseen branch would cost as much as all of its work: there is only one, on whether two codes hold eight
//! samples or each has bits of its own. What is read is scaled at once.

use super::core::{FOUR_BITS, PART};
use std::arch::x86_64::*;

/// The allocations there are.
const KINDS: usize = 27;

/// How a code for four samples is taken apart.
#[derive(Clone, Copy)]
struct Four {
    bits: u32,
    /// The pairs of digits there are, and one divided by that (2^32).
    pairs: u32,
    inverse: u32,
    /// Where they begin in `DIGITS`.
    first: u32,
}

/// Room for every pair that a code could name, also those that don't exist.
const ROOM: usize = 1730;

/// For the allocations up to 7. 0 has a code of no bits, and what comes of it is multiplied by 0.
static FOURS: [Four; 8] = TABLES.0;
static DIGITS: [[i8; 2]; ROOM] = TABLES.1;

const TABLES: ([Four; 8], [[i8; 2]; ROOM]) = {
    let mut fours = [Four { bits: 0, pairs: 1, inverse: 0, first: 0 }; 8];
    let mut digits = [[0; 2]; ROOM];
    let (mut kind, mut first) = (1, 1);
    while kind < 8 {
        let levels = [3u32, 5, 7, 9, 13, 17, 25][kind - 1];
        let (bits, pairs) = (FOUR_BITS[kind - 1], levels * levels);
        fours[kind] = Four { bits, pairs, inverse: (1u64 << 32).div_ceil(pairs as u64) as u32, first };
        let mut i = 0;
        while i < pairs {
            let half = (levels as i32 - 1) / 2;
            digits[(first + i) as usize] = [((i % levels) as i32 - half) as i8, ((i / levels) as i32 - half) as i8];
            i += 1;
        }
        first += ((1 << bits) - 1) / pairs + 1;
        kind += 1;
    }
    assert!(first as usize == ROOM);
    (fours, digits)
};

/// The bits that eight samples have.
pub static BITS: [u8; KINDS] = {
    let mut to = [0; KINDS];
    let mut kind = 1;
    while kind < KINDS {
        to[kind] = if kind < 8 { 2 * FOUR_BITS[kind - 1] as u8 } else { (PART * (kind - 3)) as u8 };
        kind += 1;
    }
    to
};

/// The largest factor for which no product has more than 31 bits, or else the factor's own bits aren't those `step` has.
static LIMITS: [f64; KINDS] = {
    let mut to = [0.0; KINDS];
    let mut kind = 0;
    while kind < KINDS {
        // Numbers of `kind` - 3 bits, or digits up to 12.
        let most = 1u64 << (if kind < 8 { 8 } else { kind } - 4);
        let limit = (1u64 << 31) / most - 1;
        to[kind] = if limit < (1 << 23) - 1 { limit } else { (1 << 23) - 1 } as f64;
        kind += 1;
    }
    to
};

/// For each part, from the lowest bit on, whether the second factor counts, by the number of the first one that has it. 0 is
/// for none.
static LATER: [u32; 4] = [0, 0b1110, 0b1100, 0b1000];

/// How many bytes from that of the last bit on must be there.
pub const BEHIND: usize = 9;

/// A channel's bands in a subframe.
pub struct Channel<'a> {
    pub allocation: &'a [u8],
    pub transition: &'a [u8; 32],
    pub scales: &'a [[i32; 2]; 32],
    /// What each allocation's samples are multiplied by, besides their scale (2^22).
    pub steps: &'a [i32; KINDS],
}

pub enum Done {
    /// All bands.
    All,
    /// Those before this one: its samples can become too large for this.
    Until(usize),
    /// A code doesn't exist.
    Damaged,
}

/// Read a channel's bands from `first` on in all `parts` of a subframe, and scale them. They begin at the bit `at`, which moves
/// on, and from one part's to the next one's are `stride` bits. The rows are `row` numbers from each other.
///
/// # Safety
/// All of the bits and `BEHIND` bytes more are in `data`, and all rows in `to`.
#[target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt")]
pub unsafe fn read(data: *const u8, at: &mut usize, stride: usize, c: &Channel, first: usize, parts: usize, to: *mut i32, row: usize) -> Done {
    // See `num`.
    let whole = _mm256_set1_pd((3u64 << 51) as f64);
    // Rounds halves upwards: products have at most 22 bits behind the point.
    let little = _mm256_set1_pd(1.0 / (1 << 23) as f64);
    let (least, most) = (_mm256_set1_epi32(-(1 << 23)), _mm256_set1_epi32((1 << 23) - 1));
    // Bytes are turned round in fours of eight.
    let bytes = _mm256_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);
    // Factors have 23 bits, what is below them is cut off.
    let kept = _mm_castsi128_pd(_mm_set1_epi64x(!((1 << 30) - 1)));
    let one = _mm_set1_pd(1.0 / (1 << 22) as f64);
    let mut good = true;
    for band in first..c.allocation.len() {
        let allocation = c.allocation[band] as usize;
        let scales = _mm_cvtepi32_pd(_mm_loadl_epi64(c.scales[band].as_ptr().cast()));
        let step = _mm_cvtepi32_pd(_mm_set1_epi32(c.steps[allocation]));
        let factors = _mm_mul_pd(_mm_and_pd(_mm_mul_pd(scales, step), kept), one);
        if _mm_movemask_pd(_mm_cmpgt_pd(factors, _mm_set1_pd(LIMITS[allocation]))) != 0 {
            return if good { Done::Until(band) } else { Done::Damaged };
        }
        let mut two = [0.0; 2];
        _mm_storeu_pd(two.as_mut_ptr(), factors);
        let later = LATER[c.transition[band] as usize & 3];
        let to = to.add(band * row);
        macro_rules! put {
            ($part:ident, $v:expr) => {
                let v = $v;
                let by = _mm256_broadcast_sd(two.get_unchecked((later >> $part & 1) as usize));
                let a = _mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(v)), by, little);
                let b = _mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(v)), by, little);
                let both = _mm256_shuffle_ps::<0x88>(_mm256_castpd_ps(_mm256_add_pd(a, whole)), _mm256_castpd_ps(_mm256_add_pd(b, whole)));
                let both = _mm256_permute4x64_epi64::<0xd8>(_mm256_castps_si256(both));
                _mm256_storeu_si256(to.add($part * PART).cast(), _mm256_max_epi32(_mm256_min_epi32(both, most), least));
            };
        }
        if allocation < 8 {
            let four = &FOURS[allocation];
            let digits = DIGITS.as_ptr().add(four.first as usize);
            for part in 0..parts {
                let at = *at + part * stride;
                let window = u64::from_be_bytes(data.add(at / 8).cast::<[u8; 8]>().read()) << (at % 8);
                // In two shifts, as there may be no bits.
                let codes = [window >> 1 >> (63 - four.bits), window << four.bits >> 1 >> (63 - four.bits)];
                let mut all = 0;
                for i in 0..2 {
                    let last = codes[i] * four.inverse as u64 >> 32;
                    let first = codes[i] - last * four.pairs as u64;
                    good &= last < four.pairs as u64;
                    let pair = |i: u64| u16::from_le_bytes(digits.add(i as usize).cast::<[u8; 2]>().read()) as u64;
                    all |= (pair(first) | pair(last) << 16) << (32 * i);
                }
                put!(part, _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(all as i64)));
            }
        } else {
            let n = allocation - 3;
            // Four pairs of numbers.
            let pairs = _mm256_setr_epi64x(0, 2 * n as i64, 4 * n as i64, 6 * n as i64);
            let (seven, second, down) = (_mm256_set1_epi64x(7), _mm256_set1_epi64x(n as i64), _mm_cvtsi32_si128(32 - n as i32));
            for part in 0..parts {
                let at = *at + part * stride;
                let from = |pair: usize| data.add((at + 2 * n * pair) / 8);
                let a = _mm_loadh_pd(_mm_load_sd(from(0).cast()), from(1).cast());
                let b = _mm_loadh_pd(_mm_load_sd(from(2).cast()), from(3).cast());
                let windows = _mm256_shuffle_epi8(_mm256_castpd_si256(_mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(a), b)), bytes);
                let up = _mm256_and_si256(_mm256_add_epi64(_mm256_set1_epi64x(at as i64), pairs), seven);
                let even = _mm256_srli_epi64::<32>(_mm256_sllv_epi64(windows, up));
                let odd = _mm256_sllv_epi64(windows, _mm256_add_epi64(up, second));
                put!(part, _mm256_sra_epi32(_mm256_blend_epi32::<0xaa>(even, odd), down));
            }
        }
        *at += BITS[allocation] as usize;
    }
    if good { Done::All } else { Done::Damaged }
}
