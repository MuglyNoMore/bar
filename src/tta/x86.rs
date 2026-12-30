//! x86-64 with AVX2: up to four frames at a time.
//!
//! A frame's codes can only be read one after the other, but those of four frames go together in lanes of 64 bits, a
//! channel after the other. The filters then do eight channels at once, a vector for each coefficient. A frame alone has its codes
//! read in general registers, and the filters of two channels side by side in one vector.

use super::codes::{Mean, LONGEST};
use super::filter::{shifts, STEPS, YOUNG};
use super::*;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Frames at a time.
pub const PACKETS: usize = 4;
const LANES: usize = 8;
/// Two channels are in a group of lanes, side by side for each frame.
const GROUPS: usize = CHANNELS / 2;

/// Whether to use what is here.
pub fn usable() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2")
}

#[repr(C, align(32))]
struct Rows([[i32; LANES]; BLOCK]);
/// `Fours::stereo`'s constants.
#[repr(C, align(32))]
struct Pairs([[[u32; 2]; PACKETS]; 8]);
#[repr(C, align(32))]
struct Four([u64; PACKETS]);

/// Two channels' parameters in all frames, in the lanes of `Rows`.
#[derive(Clone, Copy)]
struct Rices {
    first: Means,
    second: Means,
}
#[derive(Clone, Copy)]
struct Means {
    k: __m256i,
    sum: __m256i,
}

/// Frames of the same length, appended to `out`: that length. `places`: their first bit and the one after their last in `data`,
/// which has `BLOCK` rows of the longest codes after them. `out` has room for all frames of `ends.all` rows.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub unsafe fn decode(h: &Header, ends: Ends, data: &[u8], places: &[(usize, usize)], out: &mut Vec<i32>) -> Result<usize> {
    let (n, count) = (h.channels, places.len());
    let mut rows = [const { Rows([[0; LANES]; BLOCK]) }; GROUPS];
    // The second ones for one frame alone.
    let (mut filters, mut alone) = ([const { Lanes::new() }; GROUPS], [Two::new(); GROUPS]);
    let mut bits = [const { Bits { data: &[], at: 0, end: 0 } }; PACKETS];
    for (bits, (at, end)) in bits.iter_mut().zip(places) {
        *bits = Bits { data, at: *at, end: *end };
    }
    let bits = &mut bits[..count];
    let mut rices = [[Rice::NEW; CHANNELS]; PACKETS];
    let mut stereos = [const { Pair { rices: [Rice::NEW; 2], high: codes::HIGH, low: codes::LOW } }; PACKETS - 1];
    let mut four = Fours::new();
    let to = out.as_mut_ptr().add(out.len());
    let mut row = 0;
    loop {
        let todo = ends.next(row, &bits[0])?;
        for bits in &bits[1..] {
            ensure!(ends.next(row, bits)? == todo, "TTA frames of different lengths");
        }
        if todo == 0 {
            break;
        }
        if count == PACKETS {
            match n {
                1 => four.read::<1>(1, bits, &mut rows, todo)?,
                2 => four.stereo(bits, &mut rows[0], todo)?,
                _ => four.read::<0>(n, bits, &mut rows, todo)?,
            }
        } else {
            for (p, (bits, rice)) in bits.iter_mut().zip(&mut rices).enumerate() {
                match n {
                    1 => one::<1>(1, bits, rice, &mut rows, p, todo)?,
                    2 => stereo(bits, &mut stereos[p], &mut rows[0].0[..todo], p * 2)?,
                    _ => one::<0>(n, bits, rice, &mut rows, p, todo)?,
                }
            }
        }
        for g in 0..n.div_ceil(2) {
            let rows = &mut rows[g];
            if count == 1 {
                alone[g].run(h.bits, &mut rows.0[..todo], row);
                if n != 2 {
                    rows.0[..todo].iter_mut().for_each(|r| r[1] = r[4]);
                }
            } else {
                filters[g].run(h.bits, rows, todo);
            }
        }
        // SAFETY: there is room for `ends.all` rows of each frame, and no frame is further than its first.
        if n == 2 && count == 1 {
            halves(&rows[0].0[..todo], to.add(row * 2), h.up());
        } else if n == 2 {
            pairs(&rows[0], todo, count, to.add(row * 2), ends.all * 2, h.up());
        } else {
            any(&rows, todo, count, n, to.add(row * n), ends.all * n, h.up());
        }
        row += todo;
    }
    ensure!(row == ends.all || count == 1, "TTA frames of different lengths");
    out.set_len(out.len() + row * n * count);
    Ok(row)
}

/// The next `todo` rows of one frame's numbers.
#[inline(always)]
unsafe fn one<const N: usize>(n: usize, bits: &mut Bits, rice: &mut [Rice; CHANNELS], rows: &mut [Rows; GROUPS], p: usize, todo: usize) -> Result<()> {
    let n = if N == 0 { n } else { N };
    for row in 0..todo {
        for (g, (rice, rows)) in rice.as_chunks_mut::<2>().0[..n.div_ceil(2)].iter_mut().zip(&mut *rows).enumerate() {
            let to = rows.0.get_unchecked_mut(row).as_mut_ptr().add(p * 2);
            if g * 2 + 1 == n {
                to.write(rice[0].number(bits)? as i32);
            } else {
                to.cast::<[u32; 2]>().write(codes::two(rice, bits)?);
            }
        }
    }
    Ok(())
}

/// One frame's parameters in stereo, and what `Mean::add` compares with.
#[repr(C)]
struct Pair {
    rices: [Rice; 2],
    high: [u32; 32],
    low: [u32; 32],
}

/// As `one` for stereo, in half the time of what the compiler makes of it.
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn stereo(bits: &mut Bits, pair: &mut Pair, rows: &mut [[i32; LANES]], p: usize) -> Result<()> {
    // A code at the beginning of the window, whose parameters begin at `o`.
    macro_rules! code {
        ($o:literal, $slow:literal) => {
            concat!(
                "mov {t}, {window}
                not {t}
                tzcnt {ones}, {t}
                mov {k:e}, [{r} + 8 + ", $o, "]
                cmovz {k:e}, [{r} + ", $o, "]
                lea {x:e}, [{ones} + 1]
                lea {to:e}, [{x} + {k}]
                cmp {to:e}, {longest}
                ja ", $slow, "f
                shrx {v}, {window}, {x}
                add {at}, {to}
                shrx {window}, {v}, {k}
                bzhi {v:e}, {v:e}, {k:e}",
                // The ones but for the first, if there are any.
                "
                cmp {ones:e}, 1
                adc {ones:e}, -1
                shlx {ones:e}, {ones:e}, {k:e}
                add {v:e}, {ones:e}",
                // The second parameter, which stays when there are none.
                "
                mov {t:e}, [{r} + 12 + ", $o, "]
                mov {y:e}, {t:e}
                shr {y:e}, 4
                sub {t:e}, {y:e}
                add {t:e}, {v:e}
                mov {y:e}, [{r} + 8 + ", $o, "]
                mov {to:e}, {y:e}
                cmp [{r} + {y} * 4 + 32], {t:e}
                adc {to:e}, 0
                cmp {t:e}, [{r} + {y} * 4 + 160]
                sbb {to:e}, 0
                xor {ones:e}, {ones:e}
                cmp {x:e}, 1
                cmovz {t:e}, [{r} + 12 + ", $o, "]
                cmovz {to:e}, {y:e}
                setnz {ones:l}
                mov [{r} + 12 + ", $o, "], {t:e}
                mov [{r} + 8 + ", $o, "], {to:e}",
                // The first one.
                "
                mov {y:e}, [{r} + ", $o, "]
                mov {t:e}, [{r} + 4 + ", $o, "]
                shlx {ones:e}, {ones:e}, {y:e}
                add {v:e}, {ones:e}
                mov {x:e}, {t:e}
                shr {x:e}, 4
                sub {t:e}, {x:e}
                add {t:e}, {v:e}
                mov {x:e}, {y:e}
                cmp [{r} + {y} * 4 + 32], {t:e}
                adc {x:e}, 0
                cmp {t:e}, [{r} + {y} * 4 + 160]
                sbb {x:e}, 0
                mov [{r} + 4 + ", $o, "], {t:e}
                mov [{r} + ", $o, "], {x:e}"
            )
        };
    }
    let mut row = rows.as_mut_ptr().cast::<i32>().add(p);
    let end = row.add(rows.len() * LANES);
    while row != end {
        let mut at = bits.at;
        let which: usize;
        // SAFETY: the block began before the frame's end, as did what came after each code that was too long for here. The others
        // are no longer than what is after the data. Parameters are below 32.
        std::arch::asm!(
            ".p2align 5",
            "2:",
            "mov {t}, {at}",
            "mov {x:e}, {at:e}",
            "shr {t}, 3",
            "and {x:e}, 7",
            "shrx {window}, qword ptr [{base} + {t}], {x}",
            code!("0", "3"),
            "mov [{row}], {v:e}",
            code!("16", "4"),
            "mov [{row} + 4], {v:e}",
            "add {row}, 32",
            "cmp {row}, {end}",
            "jne 2b",
            // Here before a code that is too long: the first or the second of a pair.
            "3:",
            "xor {t:e}, {t:e}",
            "jmp 5f",
            "4:",
            "mov {t:e}, 1",
            "5:",
            longest = const LONGEST,
            base = in(reg) bits.data.as_ptr(),
            r = in(reg) &mut *pair,
            row = inout(reg) row,
            end = in(reg) end,
            at = inout(reg) at,
            t = out(reg) which,
            window = out(reg) _, ones = out(reg) _, k = out(reg) _, x = out(reg) _, y = out(reg) _, v = out(reg) _, to = out(reg) _,
            options(nostack),
        );
        bits.at = at;
        if row != end {
            let rices = &mut pair.rices;
            if which == 0 {
                row.write(rices[0].number(bits)? as i32);
            }
            row.add(1).write(rices[1].number(bits)? as i32);
            row = row.add(LANES);
        }
    }
    Ok(())
}

/// Four frames' codes. One after the other they are in lanes of 64 bits, but the parameters are changed for two channels at once.
struct Fours {
    rices: [Rices; GROUPS],
}

impl Fours {
    #[inline(always)]
    unsafe fn new() -> Self {
        let Rice { first: Mean { k, sum }, .. } = Rice::NEW;
        let first = Means { k: _mm256_set1_epi32(k as i32), sum: _mm256_set1_epi32(sum as i32) };
        Self { rices: [Rices { first, second: first }; GROUPS] }
    }

    /// The next `todo` rows of numbers. The frames are parts of the same `data`.
    #[inline(always)]
    unsafe fn read<const N: usize>(&mut self, n: usize, bits: &mut [Bits], rows: &mut [Rows; GROUPS], todo: usize) -> Result<()> {
        let n = if N == 0 { n } else { N };
        let all = _mm256_set1_epi64x(-1);
        let (one, seven) = (_mm256_set1_epi64x(1), _mm256_set1_epi64x(7));
        let half = _mm256_set1_epi64x(0xffff_ffff);
        // A float's exponent less that of 1/2: how many ones there are, by the zero after them, and that one.
        let exponent = _mm256_set1_epi64x(126);
        let most = _mm256_set1_epi64x(LONGEST.into());
        let base: *const u8 = bits[0].data.as_ptr();
        let mut at = Four([0; PACKETS]);
        at.0.iter_mut().zip(&*bits).for_each(|(at, bits)| *at = bits.at as u64);
        // The next 64 bits, and 63 more than the place where they begin.
        let mut at = _mm256_load_si256(at.0.as_ptr().cast());
        let mut window = full(base, at);
        at = _mm256_add_epi64(at, _mm256_set1_epi64x(63));
        // The number that a window begins with, and what is left of the window: twice a pair.
        macro_rules! code {
            ($r:ident, |$both:ident| $one:expr) => {{
                let zero = _mm256_andnot_si256(window, _mm256_add_epi64(window, one));
                let count = _mm256_sub_epi32(_mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(zero))), exponent);
                // Where there are ones.
                let above = _mm256_cmpeq_epi64(_mm256_and_si256(window, one), one);
                let $both = _mm256_blendv_epi8($r.first.k, $r.second.k, above);
                let k = $one;
                let length = _mm256_add_epi32(count, k);
                let rest = _mm256_srlv_epi64(window, count);
                window = _mm256_srlv_epi64(rest, k);
                // All bits above the lowest `k` are set, which takes 1 from what is above: that is the ones, less 1 if there are any.
                let low = _mm256_or_si256(_mm256_sllv_epi64(all, k), rest);
                (_mm256_add_epi64(low, _mm256_sllv_epi64(_mm256_add_epi64(count, above), k)), above, length)
            }};
        }
        for row in 0..todo {
            for g in 0..n.div_ceil(2) {
                let r = self.rices.get_unchecked_mut(g);
                let to: *mut __m256i = rows.get_unchecked_mut(g).0.get_unchecked_mut(row).as_mut_ptr().cast();
                // What comes 63 bits on. It is read from where the pair begins, and used where it has ended.
                // SAFETY: the block began before the frames' ends, as did what came after each code that was too long for here. The
                // others are no longer than what is after the data.
                let place = _mm256_srli_epi64::<3>(at);
                let later = _mm256_srlv_epi64(_mm256_i64gather_epi64::<1>(base.cast(), place), _mm256_and_si256(at, seven));
                let (mut v, mut above, mut length) = code!(r, |k| _mm256_and_si256(k, half));
                let mut longer = length;
                if g * 2 + 1 < n {
                    let (w, up, more) = code!(r, |k| _mm256_srli_epi64::<32>(k));
                    v = _mm256_or_si256(v, _mm256_slli_epi64::<32>(w));
                    above = _mm256_blend_epi32::<0xaa>(above, up);
                    length = _mm256_add_epi32(length, more);
                    longer = _mm256_max_epu32(longer, more);
                } else {
                    above = _mm256_and_si256(above, half);
                }
                // (Below 0, or very many, where the zero is further than a float was made of.)
                if _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_min_epu32(longer, most), longer)) != -1 {
                    (*to, at) = r.long(bits, _mm256_sub_epi64(at, _mm256_set1_epi64x(63)), g * 2 + 1 < n)?;
                    window = full(base, at);
                    at = _mm256_add_epi64(at, _mm256_set1_epi64x(63));
                    continue;
                }
                at = _mm256_add_epi64(at, length);
                window = _mm256_or_si256(window, _mm256_sllv_epi64(later, _mm256_xor_si256(length, _mm256_set1_epi64x(63))));
                v = r.follow(v, above);
                *to = v;
            }
        }
        let mut to = Four([0; PACKETS]);
        _mm256_store_si256(to.0.as_mut_ptr().cast(), at);
        bits.iter_mut().zip(to.0).for_each(|(bits, at)| bits.at = at as usize - 63);
        Ok(())
    }

    /// The same for one pair of channels. The order is the best of thousands that ran on a Broadwell, where the compiler's take a
    /// quarter longer.
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn stereo(&mut self, bits: &mut [Bits], rows: &mut Rows, todo: usize) -> Result<()> {
        let r = &mut self.rices[0];
        let base: *const u8 = bits[0].data.as_ptr();
        let numbers = Pairs([[1, 0], [126, 0], [LONGEST, 0], [7, 0], [63, 0], [!0, 0], [16; 2], [!16; 2]].map(|v| [v; PACKETS]));
        let mut at = Four([0; PACKETS]);
        at.0.iter_mut().zip(&*bits).for_each(|(at, bits)| *at = bits.at as u64);
        let mut at = _mm256_load_si256(at.0.as_ptr().cast());
        let begin = rows.0.as_mut_ptr();
        let (mut row, end) = (begin, begin.add(todo));
        while row != end {
            // Sums from here on lead to the highest parameter, whose bound is too large for the loop. Only long codes make them, of
            // numbers that no samples give.
            if _mm256_movemask_epi8(_mm256_cmpgt_epi32(r.first.sum, _mm256_set1_epi32((16 << LONGEST) - 1))) != 0 {
                (*row.cast(), at) = r.long(bits, at, true)?;
                row = row.add(1);
                continue;
            }
            // SAFETY: as in `read`.
            let window = full(base, at);
            at = _mm256_add_epi64(at, _mm256_set1_epi64x(63));
            std::arch::asm!(
                ".p2align 5",
                "2:",
                "vpand ymm6, ymm4, [{n}]",
                "vpaddq ymm7, ymm4, [{n}]",
                "vpandn ymm8, ymm4, ymm7",
                "vcvtdq2ps ymm9, ymm8",
                "vpsrld ymm10, ymm9, 23",
                "vpcmpeqd ymm11, ymm11, ymm11",
                "vpsubd ymm12, ymm10, [{n} + 32]",
                "vpcmpeqq ymm13, ymm6, [{n}]",
                "vpsrlvq ymm14, ymm4, ymm12",
                "vpblendvb ymm15, ymm0, ymm2, ymm13",
                "vpand ymm7, ymm15, [{n} + 160]",
                "vpsllvq ymm8, ymm11, ymm7",
                "vpsrlvq ymm9, ymm14, ymm7",
                "vpaddq ymm10, ymm12, ymm13",
                "vpaddd ymm6, ymm12, ymm7",
                "vpor ymm15, ymm14, ymm8",
                "vpsllvq ymm11, ymm10, ymm7",
                "vpaddq ymm12, ymm15, ymm11",
                "vpaddq ymm14, ymm9, [{n}]",
                "vpandn ymm8, ymm9, ymm14",
                "vpand ymm7, ymm9, [{n}]",
                "vcvtdq2ps ymm10, ymm8",
                "vpsrld ymm11, ymm10, 23",
                "vpsubd ymm15, ymm11, [{n} + 32]",
                "vpcmpeqq ymm14, ymm7, [{n}]",
                "vpblendvb ymm8, ymm0, ymm2, ymm14",
                "vpsrlq ymm10, ymm8, 32",
                "vpsrlvq ymm11, ymm9, ymm15",
                "vpcmpeqd ymm7, ymm7, ymm7",
                "vpsllvq ymm8, ymm7, ymm10",
                "vpor ymm9, ymm11, ymm8",
                "vpsrlvq ymm7, ymm11, ymm10",
                "vpaddd ymm8, ymm15, ymm10",
                "vpaddq ymm11, ymm15, ymm14",
                "vpsllvq ymm15, ymm11, ymm10",
                "vpaddq ymm10, ymm9, ymm15",
                "vpcmpeqd ymm11, ymm11, ymm11",
                "vpmaxud ymm9, ymm6, ymm8",
                "vpminud ymm15, ymm9, [{n} + 64]",
                "vpcmpeqd ymm15, ymm15, ymm9",
                "vpaddq ymm9, ymm6, ymm8",
                "vpsrlq ymm6, ymm5, 3",
                "vpxor ymm8, ymm8, ymm8",
                "vpgatherqq ymm8, [{base} + ymm6], ymm11",
                "vmovmskps {t:e}, ymm15",
                "cmp {t:e}, 255",
                "jne 3f",
                "vpsllq ymm11, ymm10, 32",
                "vpand ymm6, ymm5, [{n} + 96]",
                "vpblendd ymm15, ymm13, ymm14, 0xaa",
                "vpsrld ymm10, ymm3, 4",
                "vpsrlvq ymm14, ymm8, ymm6",
                "vpbroadcastd ymm13, dword ptr [{n} + 192]",
                "vpxor ymm8, ymm9, [{n} + 128]",
                "vpsllvq ymm6, ymm14, ymm8",
                "vpor ymm4, ymm6, ymm7",
                "vpor ymm14, ymm12, ymm11",
                "vpand ymm8, ymm10, ymm15",
                "vpsubd ymm7, ymm3, ymm8",
                "vpand ymm6, ymm14, ymm15",
                "vpaddd ymm3, ymm7, ymm6",
                "vpsllvd ymm12, ymm13, ymm2",
                "vpand ymm11, ymm12, [{n} + 224]",
                "vpaddq ymm5, ymm5, ymm9",
                "vpsrld ymm10, ymm1, 4",
                "vpcmpgtd ymm8, ymm11, ymm3",
                "vpaddd ymm7, ymm12, ymm12",
                "vpcmpgtd ymm6, ymm3, ymm7",
                "vpsubd ymm13, ymm8, ymm6",
                "vpand ymm9, ymm13, ymm15",
                "vpaddd ymm2, ymm2, ymm9",
                "vpbroadcastd ymm11, dword ptr [{n} + 192]",
                "vpsllvd ymm12, ymm11, ymm0",
                "vpand ymm7, ymm12, [{n} + 224]",
                "vpaddd ymm8, ymm12, ymm12",
                "vpsrld ymm6, ymm12, 4",
                "vpand ymm13, ymm6, ymm15",
                "vpaddd ymm9, ymm14, ymm13",
                "vmovdqa [{rows}], ymm9",
                "vpsubd ymm11, ymm1, ymm10",
                "vpaddd ymm1, ymm11, ymm9",
                "vpcmpgtd ymm12, ymm1, ymm8",
                "vpcmpgtd ymm6, ymm7, ymm1",
                "vpaddd ymm15, ymm0, ymm6",
                "vpsubd ymm0, ymm15, ymm12",
                "add {rows}, 32",
                "cmp {rows}, {end}",
                "jne 2b",
                // Here with all as it was before the row where a code is too long.
                "3:",
                n = in(reg) &numbers,
                base = in(reg) base,
                rows = inout(reg) row,
                end = in(reg) end,
                t = out(reg) _,
                inout("ymm0") r.first.k, inout("ymm1") r.first.sum, inout("ymm2") r.second.k, inout("ymm3") r.second.sum,
                inout("ymm4") window => _, inout("ymm5") at,
                out("ymm6") _, out("ymm7") _, out("ymm8") _, out("ymm9") _, out("ymm10") _,
                out("ymm11") _, out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
                options(nostack),
            );
            at = _mm256_sub_epi64(at, _mm256_set1_epi64x(63));
            if row != end {
                (*row.cast(), at) = r.long(bits, at, true)?;
                row = row.add(1);
            }
        }
        let mut to = Four([0; PACKETS]);
        _mm256_store_si256(to.0.as_mut_ptr().cast(), at);
        bits.iter_mut().zip(to.0).for_each(|(bits, at)| bits.at = at as usize);
        Ok(())
    }
}

/// 64 bits from each place on.
#[inline(always)]
unsafe fn full(base: *const u8, at: __m256i) -> __m256i {
    let (place, bit) = (_mm256_srli_epi64::<3>(at), _mm256_and_si256(at, _mm256_set1_epi64x(7)));
    let first = _mm256_i64gather_epi64::<1>(base.cast(), place);
    let second = _mm256_i64gather_epi64::<1>(base.add(8).cast(), place);
    _mm256_or_si256(_mm256_srlv_epi64(first, bit), _mm256_sllv_epi64(second, _mm256_sub_epi64(_mm256_set1_epi64x(64), bit)))
}

impl Rices {
    /// As `Rice::above` where `above` says so, else as `Mean::add` for the first parameter. Sums have no more than 31 bits here.
    #[inline(always)]
    unsafe fn follow(&mut self, v: __m256i, above: __m256i) -> __m256i {
        let Self { first, second } = self;
        // What is above the first parameter moves the second one.
        let less = _mm256_sub_epi32(second.sum, _mm256_and_si256(_mm256_srli_epi32::<4>(second.sum), above));
        second.sum = _mm256_add_epi32(less, _mm256_and_si256(v, above));
        let low = _mm256_sllv_epi32(_mm256_set1_epi32(16), second.k);
        second.k = _mm256_add_epi32(second.k, _mm256_and_si256(moves(low, second.sum), above));
        let low = _mm256_sllv_epi32(_mm256_set1_epi32(16), first.k);
        let v = _mm256_add_epi32(v, _mm256_and_si256(_mm256_srli_epi32::<4>(low), above));
        first.sum = _mm256_add_epi32(_mm256_sub_epi32(first.sum, _mm256_srli_epi32::<4>(first.sum)), v);
        first.k = _mm256_add_epi32(first.k, moves(low, first.sum));
        v
    }

    /// A pair of codes each, one of which is too long for the window: the numbers, and where the codes end.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn long(&mut self, bits: &[Bits], at: __m256i, two: bool) -> Result<(__m256i, __m256i)> {
        let mut all = [const { Four([0; PACKETS]) }; 6];
        for (to, v) in all.iter_mut().zip([self.first.k, self.first.sum, self.second.k, self.second.sum, at]) {
            _mm256_store_si256(to.0.as_mut_ptr().cast(), v);
        }
        for l in 0..PACKETS {
            let mut rices = [Rice::NEW; 2];
            for (c, rice) in rices.iter_mut().enumerate() {
                let part = |v: &Four| (v.0[l] >> (32 * c)) as u32;
                *rice = Rice { first: Mean { k: part(&all[0]), sum: part(&all[1]) }, second: Mean { k: part(&all[2]), sum: part(&all[3]) } };
            }
            let mut bits = Bits { at: all[4].0[l] as usize, ..bits[l] };
            let v = if two { codes::two(&mut rices, &mut bits)? } else { [rices[0].number(&mut bits)?, 0] };
            ensure!(bits.at <= bits.end, "truncated TTA frame");
            let whole = |[a, b]: [u32; 2]| a as u64 | (b as u64) << 32;
            all[5].0[l] = whole(v);
            all[4].0[l] = bits.at as u64;
            for (to, v) in all.iter_mut().zip([rices.map(|r| r.first.k), rices.map(|r| r.first.sum), rices.map(|r| r.second.k), rices.map(|r| r.second.sum)]) {
                to.0[l] = whole(v);
            }
        }
        let v = |i: usize| _mm256_load_si256(all[i].0.as_ptr().cast());
        *self = Self { first: Means { k: v(0), sum: v(1) }, second: Means { k: v(2), sum: v(3) } };
        Ok((v(5), v(4)))
    }
}

/// How far a parameter moves, that is 16 times 2 to it `low`: -1, 0 or 1. (0 doesn't go down: there `low` is 16.)
#[inline(always)]
unsafe fn moves(low: __m256i, sum: __m256i) -> __m256i {
    let down = _mm256_cmpgt_epi32(_mm256_and_si256(low, _mm256_set1_epi32(!16)), sum);
    _mm256_sub_epi32(down, _mm256_cmpgt_epi32(_mm256_sub_epi32(sum, low), low))
}

/// A row that is aligned.
#[inline(always)]
unsafe fn load(row: &[i32; LANES]) -> __m256i {
    _mm256_load_si256(row.as_ptr().cast())
}

/// A group's filters: as `Filter`, a row for each value.
#[repr(C, align(32))]
struct Lanes {
    coefs: [[i32; LANES]; 8],
    old: [[i32; LANES]; 8],
    last: [i32; LANES],
    /// The first `YOUNG` samples go another way, one lane after the other.
    age: usize,
    young: [Filter; LANES],
}

/// Third differences, each with its signs beside it.
#[repr(C, align(32))]
struct Thirds([MaybeUninit<[[i32; LANES]; 2]>; BLOCK + 5]);
/// `Lanes::go`'s constants.
#[repr(C, align(32))]
struct Numbers([[i32; LANES]; 3]);

impl Lanes {
    const fn new() -> Self {
        Self { coefs: [[0; LANES]; 8], old: [[0; LANES]; 8], last: [0; LANES], age: 0, young: [const { Filter::new() }; LANES] }
    }

    /// The first `todo` rows from numbers to samples, no more than `BLOCK`.
    #[inline(always)]
    unsafe fn run(&mut self, bits: u32, rows: &mut Rows, todo: usize) {
        let first = (YOUNG - self.age).min(todo);
        if first != 0 {
            for (l, f) in self.young.iter_mut().enumerate() {
                rows.0[..first].iter_mut().for_each(|r| r[l] = codes::unfold(r[l] as u32));
                f.run(bits, &mut rows.0.as_flattened_mut()[l..first * LANES], LANES);
                (0..8).for_each(|i| (self.coefs[i][l], self.old[i][l]) = (f.coefs[i], f.old[i]));
                self.last[l] = f.last;
            }
            self.age += first;
        }
        match shifts(bits) {
            (10, 4) => self.go::<10, 4>(&mut rows.0[first..todo]),
            (9, 5) => self.go::<9, 5>(&mut rows.0[first..todo]),
            _ => self.go::<10, 5>(&mut rows.0[first..todo]),
        }
    }

    /// The same for the rows after the first ones. A third of the time goes into eight multiplications a row, whose two steps
    /// can only be done in one place, and a row can't begin before the one before it has ended.
    #[inline(always)]
    unsafe fn go<const POINT: i32, const NEAR: i32>(&mut self, rows: &mut [[i32; LANES]]) {
        const { assert!(matches!(STEPS, [1, 1, 1, 1, 1, 2, 2, 4])) };
        if rows.is_empty() {
            return;
        }
        // The third differences, and what has their signs but isn't 0: five before those of this block.
        let mut thirds = Thirds([const { MaybeUninit::uninit() }; BLOCK + 5]);
        for (to, old) in thirds.0.iter_mut().zip(&self.old[..5]) {
            to.write([*old, old.map(|v| v | 1)]);
        }
        let numbers = Numbers([[1; LANES], [1 << (POINT - 1); LANES], [(1 << NEAR) - 1; LANES]]);
        std::arch::asm!(
            "vmovdqa ymm0, [{f}]",
            "vmovdqa ymm1, [{f} + 32]",
            "vmovdqa ymm2, [{f} + 64]",
            "vmovdqa ymm3, [{f} + 96]",
            "vmovdqa ymm4, [{f} + 128]",
            "vmovdqa ymm5, [{f} + 160]",
            "vmovdqa ymm6, [{f} + 192]",
            "vmovdqa ymm7, [{f} + 224]",
            "vmovdqa ymm11, [{f} + 256 + 128]",
            "vmovdqa ymm10, [{f} + 256 + 160]",
            "vmovdqa ymm9, [{f} + 256 + 192]",
            "vmovdqa ymm8, [{f} + 256 + 224]",
            "vmovdqa ymm12, [{f} + 512]",
            ".p2align 5",
            "2:",
            // The latest value is ready last: its product is begun first and added last.
            "vpmulld ymm15, ymm4, ymm11",
            "vpmulld ymm13, ymm5, ymm10",
            "vpmulld ymm14, ymm6, ymm9",
            "vpaddd ymm13, ymm13, ymm14",
            "vpmulld ymm14, ymm7, ymm8",
            "vpaddd ymm13, ymm13, ymm14",
            "vpmulld ymm14, ymm0, [{old}]",
            "vpaddd ymm13, ymm13, ymm14",
            "vpmulld ymm14, ymm1, [{old} + 64]",
            "vpaddd ymm13, ymm13, ymm14",
            "vpmulld ymm14, ymm2, [{old} + 128]",
            "vpaddd ymm13, ymm13, ymm14",
            "vpmulld ymm14, ymm3, [{old} + 192]",
            "vpaddd ymm13, ymm13, ymm14",
            "vpaddd ymm13, ymm13, [{n} + 32]",
            "vpaddd ymm13, ymm13, ymm15",
            "vpsrad ymm13, ymm13, {point}",
            // The number, unfolded and with its sign turned.
            "vmovdqa ymm15, [{rows}]",
            "vpand ymm14, ymm15, [{n}]",
            "vpsrld ymm15, ymm15, 1",
            "vpxor ymm11, ymm11, ymm11",
            "vpsubd ymm14, ymm11, ymm14",
            "vpxor ymm15, ymm15, ymm14",
            "vpsubd ymm13, ymm13, ymm15",
            // The coefficients' steps.
            "vpcmpeqd ymm14, ymm14, ymm14",
            "vpsignd ymm15, ymm14, ymm15",
            "vpsignd ymm14, ymm15, [{old} + 32]",
            "vpaddd ymm0, ymm0, ymm14",
            "vpsignd ymm14, ymm15, [{old} + 96]",
            "vpaddd ymm1, ymm1, ymm14",
            "vpsignd ymm14, ymm15, [{old} + 160]",
            "vpaddd ymm2, ymm2, ymm14",
            "vpsignd ymm14, ymm15, [{old} + 224]",
            "vpaddd ymm3, ymm3, ymm14",
            "vpsignd ymm14, ymm15, [{old} + 288]",
            "vpaddd ymm4, ymm4, ymm14",
            "vpaddd ymm15, ymm15, ymm15",
            "vpor ymm14, ymm10, [{n}]",
            "vpsignd ymm14, ymm15, ymm14",
            "vpaddd ymm5, ymm5, ymm14",
            "vpor ymm14, ymm9, [{n}]",
            "vpsignd ymm14, ymm15, ymm14",
            "vpaddd ymm6, ymm6, ymm14",
            "vpaddd ymm15, ymm15, ymm15",
            "vpor ymm14, ymm8, [{n}]",
            "vpsignd ymm14, ymm15, ymm14",
            "vpaddd ymm7, ymm7, ymm14",
            // The differences.
            "vpsubd ymm8, ymm13, ymm8",
            "vpsubd ymm9, ymm8, ymm9",
            "vpsubd ymm11, ymm9, ymm10",
            "vmovdqa ymm10, ymm9",
            "vmovdqa ymm9, ymm8",
            "vmovdqa ymm8, ymm13",
            "vmovdqa [{old} + 320], ymm11",
            "vpor ymm14, ymm11, [{n}]",
            "vmovdqa [{old} + 352], ymm14",
            // The sample before.
            "vpaddd ymm14, ymm12, [{n} + 64]",
            "vpsrad ymm14, ymm14, {near}",
            "vpsubd ymm12, ymm12, ymm14",
            "vpaddd ymm12, ymm12, ymm13",
            "vmovdqa [{rows}], ymm12",
            "add {old}, 64",
            "add {rows}, 32",
            "cmp {rows}, {end}",
            "jne 2b",
            "vmovdqa [{f}], ymm0",
            "vmovdqa [{f} + 32], ymm1",
            "vmovdqa [{f} + 64], ymm2",
            "vmovdqa [{f} + 96], ymm3",
            "vmovdqa [{f} + 128], ymm4",
            "vmovdqa [{f} + 160], ymm5",
            "vmovdqa [{f} + 192], ymm6",
            "vmovdqa [{f} + 224], ymm7",
            "vmovdqa [{f} + 256 + 160], ymm10",
            "vmovdqa [{f} + 256 + 192], ymm9",
            "vmovdqa [{f} + 256 + 224], ymm8",
            "vmovdqa [{f} + 512], ymm12",
            f = in(reg) &mut *self,
            n = in(reg) &numbers,
            old = inout(reg) thirds.0.as_mut_ptr() => _,
            rows = inout(reg) rows.as_mut_ptr() => _,
            end = in(reg) rows.as_ptr().add(rows.len()),
            point = const POINT,
            near = const NEAR,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _, out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _, out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
        for (old, v) in self.old.iter_mut().zip(&thirds.0[rows.len()..][..5]) {
            // SAFETY: the first five are from above, and there is one more for each row.
            *old = v.assume_init_ref()[0];
        }
    }
}

/// The filters of one frame for one or two channels, which have a half of each vector. One after the other rows only wait for
/// the newest value, whose way is short: with the values before it as sums, all four that contain it are it less one of these.
/// So it is multiplied by the sum of their coefficients, and what is to be taken off is ready before.
#[derive(Clone, Copy)]
struct Two {
    /// For the third differences before the last one, and for the other four values.
    coefs: [__m256i; 2],
    old: [__m256i; 2],
    last: __m256i,
}

impl Two {
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn new() -> Self {
        let none = _mm256_setzero_si256();
        Self { coefs: [none; 2], old: [none; 2], last: none }
    }

    /// `rows` from numbers in the first two lanes to samples, one of them in each half's lanes. `age`: rows before them.
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn run(&mut self, bits: u32, rows: &mut [[i32; LANES]], age: usize) {
        let first = YOUNG.saturating_sub(age).min(rows.len());
        let (young, rest) = rows.split_at_mut(first);
        for (i, row) in young.iter_mut().enumerate() {
            // Not all move yet.
            let moving = _mm256_cmpgt_epi32(_mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3), _mm256_set1_epi32(3 - (age + i) as i32));
            self.each(bits, std::slice::from_mut(row), moving);
        }
        self.each(bits, rest, _mm256_set1_epi32(-1));
    }

    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn each(&mut self, bits: u32, rows: &mut [[i32; LANES]], moving: __m256i) {
        match shifts(bits) {
            (10, 4) => self.go::<10, 4>(rows, moving),
            (9, 5) => self.go::<9, 5>(rows, moving),
            _ => self.go::<10, 5>(rows, moving),
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2")]
    unsafe fn go<const POINT: i32, const NEAR: i32>(&mut self, rows: &mut [[i32; LANES]], moving: __m256i) {
        let Self { coefs: [mut a, mut b], old: [mut ha, mut hb], mut last } = *self;
        let (one, none) = (_mm256_set1_epi32(1), _mm256_setzero_si256());
        // (With the numbers' signs turned.)
        let steps = _mm256_sign_epi32(moving, one);
        let more = _mm256_setr_epi32(-1, -2, -2, -4, -1, -2, -2, -4);
        let half = _mm256_set1_epi32(1 << (POINT - 1));
        let up = _mm256_set1_epi32((1 << NEAR) - 1);
        let lowest = _mm256_setr_epi32(-1, 0, 0, 0, -1, 0, 0, 0);
        // A half's lanes all with its number.
        let spread = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
        let mut new = _mm256_shuffle_epi32::<0xff>(hb);
        let before = _mm256_sub_epi32(new, hb);
        // What the prediction of a row is without the newest value, and that one's factor.
        let mut ready = sums(_mm256_sub_epi32(_mm256_mullo_epi32(a, ha), _mm256_mullo_epi32(b, before)), b);
        for row in rows {
            let number = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(row.as_ptr().cast())), spread);
            // Unfolded, with its sign turned.
            let error = _mm256_xor_si256(_mm256_srli_epi32::<1>(number), _mm256_sub_epi32(none, _mm256_and_si256(number, one)));
            // The short way.
            let guess = _mm256_add_epi32(_mm256_add_epi32(ready, half), _mm256_mul_epi32(new, _mm256_srli_epi64::<32>(ready)));
            let next = _mm256_shuffle_epi32::<0>(_mm256_sub_epi32(_mm256_srai_epi32::<POINT>(guess), error));
            // Coefficients for the row after this one.
            a = _mm256_add_epi32(a, _mm256_sign_epi32(_mm256_sign_epi32(steps, error), _mm256_or_si256(ha, one)));
            b = _mm256_add_epi32(b, _mm256_sign_epi32(_mm256_sign_epi32(more, error), _mm256_or_si256(hb, one)));
            // `hb` has the last third, second and first difference and the newest value. In the next one these are the next value
            // less the sums of those after them here.
            ha = _mm256_alignr_epi8::<4>(hb, ha);
            let two = _mm256_add_epi32(_mm256_srli_si256::<4>(hb), _mm256_srli_si256::<8>(hb));
            let before = _mm256_add_epi32(two, _mm256_and_si256(new, lowest));
            hb = _mm256_sub_epi32(next, before);
            new = next;
            ready = sums(_mm256_sub_epi32(_mm256_mullo_epi32(a, ha), _mm256_mullo_epi32(b, before)), b);
            // The sample before.
            let near = _mm256_srai_epi32::<NEAR>(_mm256_add_epi32(last, up));
            last = _mm256_add_epi32(_mm256_sub_epi32(last, near), next);
            _mm256_store_si256(row.as_mut_ptr().cast(), last);
        }
        *self = Self { coefs: [a, b], old: [ha, hb], last };
    }
}

/// The sum of each half's lanes: that of `a` in its lanes 0 and 2, that of `b` in the others.
#[inline]
#[target_feature(enable = "avx2")]
fn sums(a: __m256i, b: __m256i) -> __m256i {
    let v = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    _mm256_add_epi32(v, _mm256_shuffle_epi32::<0b01_00_11_10>(v))
}

/// What `Two` leaves of `n` rows in stereo to `to`. As `filter::apart`.
#[target_feature(enable = "avx2")]
unsafe fn halves(rows: &[[i32; LANES]], to: *mut i32, up: u32) {
    let shift = _mm_cvtsi32_si128(up as i32);
    let (fours, rest) = rows.as_chunks::<4>();
    for (i, r) in fours.iter().enumerate() {
        let (a, b) = (_mm256_blend_epi32::<0b0010_0010>(load(&r[0]), load(&r[1])), _mm256_blend_epi32::<0b1000_1000>(load(&r[2]), load(&r[3])));
        let v = _mm256_blend_epi32::<0b1100_1100>(a, b);
        let (first, second) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        // Half of the first, towards 0, belongs to the second, and that is what the first is a difference to.
        let half = _mm_srai_epi32::<1>(_mm_add_epi32(first, _mm_srli_epi32::<31>(first)));
        let second = _mm_add_epi32(second, half);
        let (first, second) = (_mm_sll_epi32(_mm_sub_epi32(second, first), shift), _mm_sll_epi32(second, shift));
        let to: *mut __m128i = to.add(i * 8).cast();
        _mm_storeu_si128(to, _mm_unpacklo_epi32(first, second));
        _mm_storeu_si128(to.add(1), _mm_unpackhi_epi32(first, second));
    }
    for (i, r) in rows.iter().enumerate().skip(rows.len() - rest.len()) {
        let mut pair = [r[0], r[4]];
        filter::apart(&mut pair, 2, up);
        to.add(i * 2).cast::<[i32; 2]>().write_unaligned(pair);
    }
}

/// A row of pairs as they are in the end.
#[inline(always)]
unsafe fn put(row: &[i32; LANES], up: __m128i) -> __m256i {
    let v = load(row);
    // Half of the first, towards 0, belongs to the second, and that is what the first is a difference to.
    let second = _mm256_add_epi32(v, _mm256_slli_epi64::<32>(half(v)));
    let both = _mm256_shuffle_epi32::<0b11_11_01_01>(second);
    _mm256_sll_epi32(_mm256_sub_epi32(both, _mm256_and_si256(v, _mm256_set1_epi64x(0xffff_ffff))), up)
}

/// `n` rows of `count` frames in stereo to `to` and `apart` from there on. As `filter::apart`.
#[inline(always)]
unsafe fn pairs(rows: &Rows, n: usize, count: usize, to: *mut i32, apart: usize, up: u32) {
    let up = _mm_cvtsi32_si128(up as i32);
    let mut done = 0;
    if count == PACKETS {
        while done + 4 <= n {
            let (a, b, c, d) = (put(&rows.0[done], up), put(&rows.0[done + 1], up), put(&rows.0[done + 2], up), put(&rows.0[done + 3], up));
            let (ab, ab2) = (_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
            let (cd, cd2) = (_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
            let to = to.add(done * 2);
            _mm256_storeu_si256(to.cast(), _mm256_permute2x128_si256::<0x20>(ab, cd));
            _mm256_storeu_si256(to.add(apart).cast(), _mm256_permute2x128_si256::<0x20>(ab2, cd2));
            _mm256_storeu_si256(to.add(apart * 2).cast(), _mm256_permute2x128_si256::<0x31>(ab, cd));
            _mm256_storeu_si256(to.add(apart * 3).cast(), _mm256_permute2x128_si256::<0x31>(ab2, cd2));
            done += 4;
        }
    }
    for i in done..n {
        let mut v = [0u64; PACKETS];
        _mm256_storeu_si256(v.as_mut_ptr().cast(), put(&rows.0[i], up));
        for (p, v) in v[..count].iter().enumerate() {
            to.add(p * apart + i * 2).cast::<u64>().write_unaligned(*v);
        }
    }
}

/// The same for any number of channels, a group after the other from the last one on.
#[inline(always)]
unsafe fn any(rows: &[Rows; GROUPS], n: usize, count: usize, channels: usize, to: *mut i32, apart: usize, up: u32) {
    let up = _mm_cvtsi32_si128(up as i32);
    let first = _mm256_set1_epi64x(0xffff_ffff);
    let last = (channels - 1) / 2;
    for i in 0..n {
        let mut v = load(&rows.get_unchecked(last).0[i]);
        // The channel that a group's second one is a difference to, in both lanes. The last channel lacks half of the one before it.
        let mut next = if channels % 2 == 1 {
            if last > 0 {
                v = _mm256_add_epi32(v, _mm256_srli_epi64::<32>(half(load(&rows.get_unchecked(last - 1).0[i]))));
            }
            let mut ends = [[0; 2]; PACKETS];
            _mm256_storeu_si256(ends.as_mut_ptr().cast(), _mm256_sll_epi32(v, up));
            for (p, v) in ends[..count].iter().enumerate() {
                to.add(p * apart + (i + 1) * channels - 1).write(v[0]);
            }
            _mm256_shuffle_epi32::<0b10_10_00_00>(v)
        } else {
            _mm256_add_epi32(_mm256_shuffle_epi32::<0b11_11_01_01>(v), _mm256_shuffle_epi32::<0b10_10_00_00>(half(v)))
        };
        for g in (0..channels / 2).rev() {
            let v = load(&rows.get_unchecked(g).0[i]);
            if g != last {
                next = _mm256_sub_epi32(next, _mm256_shuffle_epi32::<0b11_11_01_01>(v));
            }
            let v = _mm256_sub_epi32(next, _mm256_and_si256(v, first));
            next = _mm256_shuffle_epi32::<0b10_10_00_00>(v);
            let v = _mm256_sll_epi32(v, up);
            let (low, high) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let to = to.add(i * channels + g * 2);
            _mm_storel_epi64(to.cast(), low);
            if count == PACKETS {
                _mm_storeh_pd(to.add(apart).cast(), _mm_castsi128_pd(low));
                _mm_storel_epi64(to.add(apart * 2).cast(), high);
                _mm_storeh_pd(to.add(apart * 3).cast(), _mm_castsi128_pd(high));
            } else if count > 1 {
                _mm_storeh_pd(to.add(apart).cast(), _mm_castsi128_pd(low));
                if count > 2 {
                    _mm_storel_epi64(to.add(apart * 2).cast(), high);
                }
            }
        }
    }
}

/// Halves, towards 0.
#[inline(always)]
unsafe fn half(v: __m256i) -> __m256i {
    _mm256_srai_epi32::<1>(_mm256_add_epi32(v, _mm256_srli_epi32::<31>(v)))
}
