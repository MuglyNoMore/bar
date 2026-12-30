//! x86-64 with AVX2 and BMI: up to eight channels at a time, of one packet or of several.
//!
//! The codes come first, a channel after the other, in assembly. Where a code begins and how long its parameter
//! is follow from the code before, which takes ten cycles: what else there is to do fits in beside it. The
//! predictors then do a sample of all channels at once, a vector for each coefficient. As the residuals are
//! known by then, the steps of all coefficients can be found without a branch: a coefficient moves while the
//! sum of what the ones before it made up for is less than the residual.

use super::codes::{Params, State, ESCAPE, QUIET, ROW, USUAL};
use super::*;
use std::arch::x86_64::*;

/// Channels at a time.
pub const LANES: usize = 8;
/// Highest order done here.
const ORDER: usize = 8;
/// Rows that stay from one block to the next: as far back as predictors look.
const PAST: usize = ORDER + 1;
/// Rows of samples between reading residuals and writing samples out: they stay in the first cache.
const BLOCK: usize = 128;

/// Whether to use what is here.
pub fn usable() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("lzcnt")
}

/// Memory that is kept.
#[derive(Default)]
pub struct Work {
    back: Vec<u8>,
    /// The channels' residuals, one channel after the other, each folded and 1 more; or samples.
    numbers: Vec<u32>,
    /// The same as `four` leaves them, of the pairs and of the single channels.
    pairs: Vec<Row>,
    singles: Vec<Row>,
}

/// A number for each lane.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Row([u32; LANES]);

/// Codes the loop in assembly reads before it is looked whether the packet has as many.
const STRETCH: usize = 512;
/// It passes over 21 bits with each at most.
const BEFORE: usize = STRETCH * 21 / 8 + 64;
/// It takes means (times 512, and `MORE`) up to here: no code is then longer than that, and no number above 0xffff.
const LOUD: u32 = 1 << 22;
/// From this mean on last bits of 0 or 1 are rare enough for a branch.
const HIGHER: u32 = 1 << 14;
/// The parameter is the logarithm of the mean and 3, that is of this more.
const MORE: u32 = 3 << 9;

/// The packet's bytes from the last to the first after `BEFORE` others, and all their bits the other way round: eight bytes from the
/// packet, the first of them highest, are then an ordinary load, and ones can be counted as zeros.
unsafe fn turn(packet: &[u8], back: &mut Vec<u8>) {
    let len = BEFORE + packet.len() + 32;
    if back.len() < len {
        back.resize(len, 0);
    }
    turned(packet, &mut back[BEFORE..]);

    #[target_feature(enable = "avx2")]
    unsafe fn turned(packet: &[u8], back: &mut [u8]) {
        let (whole, rest) = packet.as_chunks::<32>();
        let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
        let mut to = packet.len();
        for v in whole {
            to -= 32;
            let v = _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_loadu_si256(v.as_ptr().cast()), order), _mm256_set1_epi8(-1));
            _mm256_storeu_si256(back[to..to + 32].as_mut_ptr().cast(), _mm256_permute4x64_epi64::<0b01_00_11_10>(v));
        }
        for (to, v) in back[..to].iter_mut().zip(rest.iter().rev()) {
            *to = !*v;
        }
    }
}

/// Where the assembly is.
struct Place {
    /// The place in `back` of the eight bytes that begin with the next bit, in bits, and 7 more.
    q: usize,
    /// The next bits, the highest first, each the other way round: ones are zeros.
    window: u64,
    /// The mean, times 512, and `MORE`.
    mean: u64,
}

/// For means from `HIGHER / 2` to `LOUD` and each number of zeros above them: which of the 22 bits after a code's ones are the
/// first k - 1. For others none, which makes it stop. And a 7.
#[repr(C, align(64))]
struct Table([u32; 32], u64);
static TABLE: Table = {
    let mut t = [0; 32];
    let mut z = LOUD.leading_zeros() as usize + 1;
    while z <= (HIGHER / 2).leading_zeros() as usize {
        t[z] = ((1 << 22) - 1) & !((2 << z) - 1);
        z += 1;
    }
    Table(t, 7)
};

/// Reads numbers, each to be stored 1 more than it is, to `end` less `left` on until none is left, before one that is sent as
/// it is, or after one that takes the mean out of `HIGHER / 2` to `LOUD`. How many are left, and more than 8 for the second reason.
///
/// Last bits of 0 or 1 are rare at such means and take a branch, so that a code's length doesn't wait for them.
#[inline(always)]
unsafe fn often(p: &mut Place, end: *mut u32, mut left: isize) -> (isize, u64) {
    let ones;
    std::arch::asm!(
        ".p2align 5",
        "2:",
        // What is after this code, from its first bit on: too much by the code's length.
        "shrx {t}, {q}, {three}",
        "mov {next}, [{t}]",
        "andn {v}, {q}, [{table} + 128]",
        "shlx {next}, {next}, {v}",
        // Ones, and the zeros above the mean: 22 more than those left over of the 22 bits.
        "lzcnt {ones}, {window}",
        "lzcnt {z:e}, {m:e}",
        "cmp {ones:e}, 8",
        "ja 3f",
        "shlx {t}, {window}, {ones}",
        // The code's length is the ones and k and 1, less 1 if the last k bits are 0 or 1.
        "lea {len:e}, [{ones} + 23]",
        "sub {len:e}, {z:e}",
        "shr {t}, 41",
        "xor {t:e}, 0x7fffff",
        "test {t:e}, [{table} + {z}*4]",
        "jz 5f",
        "6:",
        // The ones above those bits, and less the ones: ones times 2^k - 1, and the bits.
        "rorx {v}, {ones}, 42",
        "or {t:e}, {v:e}",
        "shrx {t:e}, {t:e}, {z:e}",
        "sub {t:e}, {ones:e}",
        "mov [{end} + {left}*4], {t:e}",
        // The mean, less 40/512 of it, and 40 times the number.
        "lea {v:e}, [{m} + {m}*4 - 5120]",
        "shr {v:e}, 6",
        "sub {m:e}, {v:e}",
        "lea {t:e}, [{t} + {t}*4]",
        "lea {m:e}, [{m} + {t}*8]",
        "shlx {window}, {next}, {len}",
        "sub {q}, {len}",
        "inc {left}",
        "jnz 2b",
        "4:",
        "xor {ones:e}, {ones:e}",
        "jmp 3f",
        // 0 or 1: the number is that of 1. Or another mean.
        "5:",
        "cmp dword ptr [{table} + {z}*4], 0",
        "je 4b",
        "dec {len:e}",
        "mov {t:e}, 1",
        "shlx {t:e}, {t:e}, {z:e}",
        "jmp 6b",
        "3:",
        window = inout(reg) p.window,
        q = inout(reg) p.q,
        m = inout(reg) p.mean,
        left = inout(reg) left,
        end = in(reg) end,
        table = in(reg) &TABLE,
        three = in(reg) 3u64,
        t = out(reg) _,
        next = out(reg) _,
        v = out(reg) _,
        ones = out(reg) ones,
        z = out(reg) _,
        len = out(reg) _,
        options(nostack),
    );
    (left, ones)
}

/// The same for means from `QUIET` to `HIGHER * 2`, without a branch on the last bits.
#[inline(always)]
unsafe fn seldom(p: &mut Place, end: *mut u32, mut left: isize) -> (isize, u64) {
    let ones;
    std::arch::asm!(
        ".p2align 5",
        "2:",
        "mov {t}, {q}",
        "shr {t}, 3",
        "mov {next}, [{t}]",
        "andn {v}, {q}, {seven}",
        "shlx {next}, {next}, {v}",
        "lzcnt {ones}, {window}",
        "lzcnt {z:e}, {m:e}",
        "cmp {ones:e}, 8",
        "ja 3f",
        // The k bits after the ones and a zero.
        "shlx {t}, {other}, {ones}",
        "shr {t}, 41",
        "shrx {v}, {t}, {z}",
        "lea {len:e}, [{ones} + 23]",
        "sub {len:e}, {z:e}",
        // Ones times 2^k - 1.
        "mov {t:e}, {ones:e}",
        "shl {t:e}, 22",
        "shrx {t:e}, {t:e}, {z:e}",
        "sub {t:e}, {ones:e}",
        // Below 2 the length is 1 less, and 0 counts as 1.
        "cmp {v:e}, 2",
        "sbb {len:e}, 0",
        "cmp {v:e}, 1",
        "adc {t:e}, {v:e}",
        "mov [{end} + {left}*4], {t:e}",
        "lea {v:e}, [{m} + {m}*4 - 5120]",
        "shr {v:e}, 6",
        "sub {m:e}, {v:e}",
        "lea {t:e}, [{t} + {t}*4]",
        "lea {m:e}, [{m} + {t}*8]",
        "shlx {window}, {next}, {len}",
        "not {next}",
        "shlx {other}, {next}, {len}",
        "sub {q}, {len}",
        "lea {v:e}, [{m} - {low}]",
        "inc {left}",
        "jz 4f",
        "cmp {v:e}, {range}",
        "jb 2b",
        "4:",
        "xor {ones:e}, {ones:e}",
        "3:",
        window = inout(reg) p.window,
        other = inout(reg) !p.window => _,
        q = inout(reg) p.q,
        m = inout(reg) p.mean,
        left = inout(reg) left,
        end = in(reg) end,
        seven = in(reg) 7u64,
        t = out(reg) _,
        next = out(reg) _,
        v = out(reg) _,
        ones = out(reg) ones,
        z = out(reg) _,
        len = out(reg) _,
        low = const QUIET + MORE,
        range = const HIGHER * 2 - QUIET - MORE,
        options(nostack),
    );
    (left, ones)
}

/// As many numbers as `out` is long, each 1 more than it is, from `s` on. `back` is from `turn`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn numbers(mut s: State, bits: &Bits, back: &[u8], p: Params, out: &mut [u32]) -> Result<State> {
    let n = out.len();
    let usual = p.pace == USUAL && p.most >= 12;
    // `Place::q` of the packet's first bit.
    let origin = ((back.as_ptr() as usize + BEFORE + bits.end / 8 - 8) << 3) + 7;
    let mut i = 0;
    while i < n {
        if usual && s.least == 0 && s.mean < LOUD - MORE && s.at < bits.end {
            let stop = n.min(i + STRETCH);
            let q = origin - s.at;
            let window = ((q >> 3) as *const u64).read_unaligned() << (s.at & 7);
            let mut place = Place { q, window, mean: (s.mean + MORE).into() };
            let (end, left) = (out.as_mut_ptr().add(stop), i as isize - stop as isize);
            let (left, ones) = if place.mean < u64::from(HIGHER) { seldom(&mut place, end, left) } else { often(&mut place, end, left) };
            s.at = origin - place.q;
            s.mean = place.mean as u32 - MORE;
            i = (stop as isize + left) as usize;
            ensure!(s.at <= bits.end, "truncated ALAC packet");
            if i == n {
                break;
            }
            if ones == 0 {
                if s.mean < QUIET {
                    zeros(&mut s, bits, p, out, &mut i)?;
                }
                continue;
            }
        }
        out[i] = s.number(bits.data, p)?.wrapping_add(1);
        i += 1;
        if s.mean < QUIET && i < n {
            zeros(&mut s, bits, p, out, &mut i)?;
        }
    }
    return Ok(s);

    #[inline(always)]
    fn zeros(s: &mut State, bits: &Bits, p: Params, out: &mut [u32], i: &mut usize) -> Result<()> {
        let n = s.row(bits.data, p)?;
        out.get_mut(*i..*i + n).context(ROW)?.fill(1);
        *i += n;
        Ok(())
    }
}

const _: () = assert!(ESCAPE == 9);

/// Packets whose numbers are read together.
pub const FOUR: usize = 4;
/// Rows that `four` reads before it is looked whether the packets have as many. It passes over 21 bits with each at most.
const TOGETHER: usize = 256;
/// Zeros after the packets, which it may read, and where channels wait that have a row of zeros.
const BEYOND: usize = TOGETHER * 21 / 8 + 64;
/// The means (times 512, and `MORE`) that it begins two numbers with. After the first one they are still at least `QUIET`, and small
/// enough for parameters up to 13. With up to 7 ones no number is then above 0xffff.
const CALM: std::ops::Range<i32> = (QUIET + 11 + MORE) as i32..(1 << 23) - 40 * 0xffff;

/// The next channel of four packets: `n` numbers of each, 1 more than they are, to every second lane of `rows` from `half` on. The
/// lanes before must be there already. `bits`: of the packets that begin at `starts` in `data`, which has `BEYOND` zeros at its end.
/// False if it can't be done so, and then `rows` and `bits` are anything.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn four(spare: (&mut Vec<u8>, &mut Vec<u32>), bits: &mut [Bits; FOUR], data: &[u8], starts: &[usize], p: [Params; FOUR], rows: &mut [Row], half: usize) -> Result<bool> {
    let n = rows.len();
    if p.iter().any(|p| p.pace != USUAL || p.most < 13) {
        return Ok(false);
    }
    let mut lanes: [State; FOUR] = [State::new(&bits[0], p[0]), State::new(&bits[1], p[1]), State::new(&bits[2], p[2]), State::new(&bits[3], p[3])];
    // The row at which each has its next number.
    let mut next = [0; FOUR];
    let (mut i, mut odd) = (0, 0);
    while i < n {
        let mut stop = n.min(i + TOGETHER);
        let (mut at, mut mean, mut live) = ([0u64; FOUR], [0u64; FOUR], 0);
        let mut ready = true;
        for l in 0..FOUR {
            if next[l] <= i {
                live |= 0b11 << (2 * l);
                ready &= lanes[l].least == 0;
                (at[l], mean[l]) = ((starts[l] * 8 + lanes[l].at) as u64, (lanes[l].mean + MORE).into());
            } else {
                // Zeros give the number 0 for each bit, with a mean of 0.
                stop = stop.min(next[l]);
                (at[l], mean[l]) = (((data.len() - BEYOND) * 8) as u64, MORE.into());
            }
        }
        if live == 0 {
            rows[i..stop].iter_mut().for_each(|r| (0..FOUR).for_each(|l| r.put(half, l, 1)));
            i = stop;
            continue;
        }
        if ready && stop - i > 1 {
            let before = next;
            let done = if half == 0 { twos::<false>(data.as_ptr(), &mut at, &mut mean, live, &mut rows[i..stop]) } else { twos::<true>(data.as_ptr(), &mut at, &mut mean, live, &mut rows[i..stop]) };
            i += done;
            for l in (0..FOUR).filter(|l| before[*l] <= i - done) {
                (lanes[l].at, lanes[l].mean) = (at[l] as usize - starts[l] * 8, mean[l] as u32 - MORE);
                ensure!(lanes[l].at <= bits[l].end, "truncated ALAC packet");
                // (The first number of all has a small mean, too.)
                if done > 0 && lanes[l].mean < QUIET && i < n {
                    next[l] = i + lanes[l].row(bits[l].data, p[l])?;
                    ensure!(next[l] <= n, ROW);
                }
            }
        }
        // One by one what it leaves: ends, long codes and rows of zeros.
        let end = stop.min(i + 2);
        odd += (i < end) as usize;
        for row in i..end {
            for l in 0..FOUR {
                let mut v = 1;
                if next[l] <= row {
                    v = lanes[l].number(bits[l].data, p[l])?.wrapping_add(1);
                    if lanes[l].mean < QUIET && row + 1 < n {
                        next[l] = row + 1 + lanes[l].row(bits[l].data, p[l])?;
                        ensure!(next[l] <= n, ROW);
                    }
                    ensure!(lanes[l].at <= bits[l].end, "truncated ALAC packet");
                }
                rows[row].put(half, l, v);
            }
        }
        i = end;
        // Where there is much of that it is faster to do the rest a packet after the other.
        if odd > 16 + i / 16 {
            break;
        }
    }
    for l in 0..FOUR {
        let from = next[l].max(i);
        if i < n {
            rows[i..from].iter_mut().for_each(|r| r.put(half, l, 1));
            let packet = &bits[l].data[..bits[l].end / 8];
            turn(packet, spare.0);
            let len = n - from;
            if spare.1.len() < len {
                spare.1.resize(len, 0);
            }
            let column = &mut spare.1[..len];
            lanes[l] = numbers(lanes[l], &bits[l], spare.0, p[l], column)?;
            rows[from..].iter_mut().zip(column).for_each(|(r, v)| r.put(half, l, *v));
        }
        lanes[l].end(&mut bits[l])?;
    }
    Ok(true)
}

impl Row {
    /// The number of the packet `l`. The lanes above `half` are free.
    #[inline(always)]
    fn put(&mut self, half: usize, l: usize, v: u32) {
        self.0[l * 2 + half] = v;
        if half == 0 {
            self.0[l * 2 + 1] = 0;
        }
    }
}

#[inline(always)]
unsafe fn each(v: u32) -> __m256i {
    _mm256_set1_epi64x(v.into())
}

/// 64 bits, the highest first, from the byte on that has the bit `at`.
#[inline(always)]
unsafe fn bytes(data: *const u8, at: __m256i) -> __m256i {
    let turned = _mm256_broadcastsi128_si256(_mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8));
    _mm256_shuffle_epi8(_mm256_i64gather_epi64::<1>(data.cast(), _mm256_srli_epi64::<3>(at)), turned)
}

/// `rows` of numbers two by two, as long as the means of all that are `live` are `CALM` and codes short: how many. The others' state is
/// such that nothing can go wrong. `at`: in `data`, in bits.
///
/// A code can only be read when the one before it is known, so all is done to make that way short. What comes after the 64 bits at
/// hand is loaded when two codes begin and used after them.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn twos<const UPPER: bool>(data: *const u8, at: &mut [u64; FOUR], mean: &mut [u64; FOUR], live: i32, rows: &mut [Row]) -> usize {
    let (set, one, seven) = (_mm256_set1_epi64x(-1), each(1), each(7));
    let (least, most) = (each(CALM.start as u32), each(CALM.end as u32 - 1));
    let mut place = _mm256_loadu_si256(at.as_ptr().cast());
    let mut m = _mm256_loadu_si256(mean.as_ptr().cast());
    let bit = _mm256_and_si256(place, seven);
    let mut window = _mm256_or_si256(_mm256_sllv_epi64(bytes(data, place), bit), _mm256_srlv_epi64(bytes(data.add(8), place), _mm256_sub_epi64(each(64), bit)));
    let mut done = 0;
    while done + 2 <= rows.len() {
        let later = _mm256_sllv_epi64(bytes(data.add(8), place), _mm256_and_si256(place, seven));
        // A number that a window begins with, 1 more than it is, how many ones and bits its code has, what is left of the window, and the
        // mean after it.
        macro_rules! code {
            ($window:expr, $m:expr) => {{
                // Exponents of floats tell where the highest bit is that isn't set, and that of the mean.
                let zeros = _mm256_cvtepi32_ps(_mm256_srli_epi64::<41>(_mm256_xor_si256($window, set)));
                let zeros = _mm256_srli_epi32::<23>(_mm256_castps_si256(zeros));
                let k = _mm256_sub_epi32(_mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps($m))), each(127 + 9));
                let ones = _mm256_sub_epi32(each(127 + 22), zeros);
                let rest = _mm256_sllv_epi64($window, _mm256_sub_epi32(each(127 + 23), zeros));
                let v = _mm256_srlv_epi64(rest, _mm256_sub_epi32(each(64), k));
                // Ones times 2^k - 1. 0 and 1 are both 1, and have a bit less.
                let number = _mm256_add_epi32(_mm256_sub_epi32(_mm256_sllv_epi64(ones, k), ones), _mm256_max_epi32(v, one));
                let k = _mm256_sub_epi32(k, _mm256_cmpgt_epi32(v, one));
                let window = _mm256_sllv_epi64(rest, _mm256_sub_epi32(k, one));
                // Less 40/512 of it, and 40 times the number.
                let less = _mm256_srli_epi32::<6>(_mm256_add_epi32(_mm256_mul_epu32($m, each(59)), each(5120 + 63)));
                (number, ones, _mm256_add_epi32(ones, k), window, _mm256_add_epi32(less, _mm256_mul_epu32(number, each(40))))
            }};
        }
        let (a, ones, length, w, between) = code!(window, m);
        let (b, more, longer, w, after) = code!(w, between);
        // Below 0 where something is out of range.
        let out = _mm256_or_si256(_mm256_sub_epi32(m, least), _mm256_sub_epi32(most, m));
        let out = _mm256_or_si256(out, _mm256_sub_epi32(seven, _mm256_max_epu32(ones, more)));
        if _mm256_movemask_ps(_mm256_castsi256_ps(out)) & live != 0 {
            break;
        }
        for (i, v) in [a, b].into_iter().enumerate() {
            let to: *mut __m256i = rows.as_mut_ptr().add(done + i).cast();
            _mm256_store_si256(to, if UPPER { _mm256_or_si256(_mm256_load_si256(to), _mm256_slli_epi64::<32>(v)) } else { v });
        }
        let length = _mm256_add_epi32(length, longer);
        window = _mm256_or_si256(w, _mm256_srlv_epi64(later, _mm256_sub_epi32(each(64), length)));
        place = _mm256_add_epi64(place, length);
        m = after;
        done += 2;
    }
    _mm256_storeu_si256(at.as_mut_ptr().cast(), place);
    _mm256_storeu_si256(mean.as_mut_ptr().cast(), m);
    done
}

/// What the predictors of a row of channels take, the oldest sample's first.
#[repr(C, align(32))]
struct Lanes<const L: usize> {
    coefs: [[i32; L]; ORDER],
    /// Which of the samples count, and their weights.
    active: [[i32; L]; ORDER],
    weights: [[i32; L]; ORDER],
    /// 1 << point, halved, and 1 less.
    half: [i32; L],
    below: [i32; L],
    point: [i32; L],
    /// All bits that samples had, each half its range above what it is.
    seen: [i32; L],
    bias: [i32; L],
    /// How far back the sample is that the others are compared with, in which channels. With two of them it is one each.
    tops: [[i32; L]; TOPS],
    back: [usize; TOPS],
}
/// Different orders in a row at most.
const TOPS: usize = 6;

/// Rows of samples of `L` channels.
#[repr(C, align(32))]
struct Rows<const L: usize>([[i32; L]; PAST + BLOCK]);

/// Makes samples of `n` rows of residuals from `rows` on, which `PAST` rows of samples are before. A vector for each coefficient.
/// `O`: the highest order. `KINDS`: how many different ones; for 1 all are `O`. `POINT`: the point of all, or 0. `WIDE`: whether
/// differences below the point can have more than 15 bits.
#[target_feature(enable = "avx2")]
unsafe fn eight<const O: usize, const KINDS: usize, const POINT: i32, const WIDE: bool>(rows: *mut [i32; LANES], n: usize, s: &mut Lanes<LANES>) {
    let none = _mm256_setzero_si256();
    let mut coefs = [none; O];
    for i in 0..O {
        coefs[i] = all(&s.coefs[ORDER - O + i]);
    }
    let (half, below, point, bias) = (all(&s.half), all(&s.below), all(&s.point), all(&s.bias));
    let mut seen = all(&s.seen);
    let mut last = all(&*rows.sub(1));
    for row in 0..n {
        let row = rows.add(row);
        let Error { size, value: error, step, up } = Error::of(all(&*row), below);
        let mut top = if KINDS == 1 { all(&*row.sub(O + 1)) } else { none };
        if KINDS > 1 {
            for k in 0..KINDS {
                top = _mm256_or_si256(top, _mm256_and_si256(all(&*row.sub(*s.back.get_unchecked(k))), all(s.tops.get_unchecked(k))));
            }
        }
        let mut sum = half;
        let mut gone = none;
        for i in 0..O {
            let old = if i == O - 1 { last } else { all(&*row.sub(O - i)) };
            let mut d = _mm256_sub_epi32(top, old);
            if KINDS > 1 {
                d = _mm256_and_si256(d, all(&s.active[ORDER - O + i]));
            }
            sum = _mm256_sub_epi32(sum, _mm256_mullo_epi32(coefs[i], d));
            coefs[i] = _mm256_sub_epi32(coefs[i], _mm256_and_si256(_mm256_sign_epi32(step, d), _mm256_cmpgt_epi32(size, gone)));
            if i + 1 < O {
                let d = _mm256_add_epi32(_mm256_abs_epi32(d), up);
                let weights = if KINDS == 1 { _mm256_set1_epi32(i as i32 + 1) } else { all(&s.weights[ORDER - O + i]) };
                gone = _mm256_add_epi32(gone, if KINDS == 1 && i == 0 { below_point::<POINT>(d, point) } else { weigh::<POINT, WIDE>(d, point, weights) });
            }
        }
        let sum = if POINT == 0 { _mm256_srav_epi32(sum, point) } else { _mm256_srai_epi32::<POINT>(sum) };
        last = _mm256_add_epi32(_mm256_add_epi32(error, top), sum);
        seen = _mm256_or_si256(seen, _mm256_add_epi32(last, bias));
        _mm256_store_si256(row.cast(), last);
    }
    for i in 0..O {
        _mm256_store_si256(s.coefs[ORDER - O + i].as_mut_ptr().cast(), coefs[i]);
    }
    _mm256_store_si256(s.seen.as_mut_ptr().cast(), seen);
}

#[inline(always)]
unsafe fn all(v: &[i32; LANES]) -> __m256i {
    _mm256_load_si256(v.as_ptr().cast())
}

/// What the predictors need of residuals.
struct Error {
    size: __m256i,
    value: __m256i,
    /// 1 or -1.
    step: __m256i,
    /// What makes differences round up: where it is below 0.
    up: __m256i,
}
impl Error {
    /// `number` is 1 more than a residual folded: its half is the size, and it is even below 0.
    #[inline(always)]
    unsafe fn of(number: __m256i, below: __m256i) -> Self {
        let one = _mm256_set1_epi32(1);
        let size = _mm256_srli_epi32::<1>(number);
        let negative = _mm256_sub_epi32(_mm256_and_si256(number, one), one);
        let value = _mm256_sub_epi32(_mm256_xor_si256(size, negative), negative);
        Self { size, value, step: _mm256_or_si256(negative, one), up: _mm256_and_si256(negative, below) }
    }
}

#[inline(always)]
unsafe fn below_point<const POINT: i32>(d: __m256i, point: __m256i) -> __m256i {
    if POINT == 0 { _mm256_srlv_epi32(d, point) } else { _mm256_srli_epi32::<POINT>(d) }
}
#[inline(always)]
unsafe fn weigh<const POINT: i32, const WIDE: bool>(d: __m256i, point: __m256i, weights: __m256i) -> __m256i {
    let d = below_point::<POINT>(d, point);
    if WIDE { _mm256_mullo_epi32(d, weights) } else { _mm256_madd_epi16(d, weights) }
}

/// The same for one or two channels: a vector has four samples of both. The newest sample goes a way of its own, in lanes of 64
/// bits, as the next one waits for it. `LONG`: whether there is an order above 4. No order is 0.
#[target_feature(enable = "avx2")]
unsafe fn pair<const LONG: bool, const POINT: i32, const WIDE: bool>(rows: *mut [i32; 2], n: usize, s: &mut Lanes<2>) {
    let both = |v: &[i32; 2]| _mm256_set1_epi64x(v.as_ptr().cast::<i64>().read_unaligned());
    let apart = |v: &[i32; 2]| _mm_cvtepi32_epi64(_mm_loadl_epi64(v.as_ptr().cast()));
    let four = |v: &[[i32; 2]; ORDER], i: usize| _mm256_loadu_si256(v[i..i + 4].as_ptr().cast());
    let zero = _mm256_setzero_si256();
    // The four oldest, the three before the newest, and that one.
    let (mut far, mut near, mut new) = (four(&s.coefs, 0), _mm256_blend_epi32::<0b1100_0000>(four(&s.coefs, 4), zero), apart(&s.coefs[7]));
    let (far_on, near_on, new_on) = (four(&s.active, 0), _mm256_blend_epi32::<0b1100_0000>(four(&s.active, 4), zero), apart(&s.active[7]));
    let (far_weights, near_weights) = (four(&s.weights, 0), _mm256_blend_epi32::<0b1100_0000>(four(&s.weights, 4), zero));
    let (below, points) = (both(&s.below), both(&s.point));
    let (half, point, bias) = (apart(&s.half), apart(&s.point), apart(&s.bias));
    let upper = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    let mut seen = apart(&s.seen);
    let mut last = apart(&*rows.sub(1));
    let mut old = _mm256_loadu_si256(rows.sub(4).cast());
    let mut before = _mm_loadl_epi64(rows.sub(1).cast());
    for row in 0..n {
        let row = rows.add(row);
        let Error { size, value: error, step, up } = Error::of(_mm256_set1_epi64x(row.cast::<i64>().read_unaligned()), below);
        let (a, b) = (row.sub(s.back[0]).cast::<i64>().read_unaligned(), row.sub(s.back[1]).cast::<i64>().read_unaligned());
        let top = _mm256_blend_epi32::<0b1010_1010>(_mm256_set1_epi64x(a), _mm256_set1_epi64x(b));
        // What samples make up for, and what all before each of them do.
        macro_rules! before {
            ($w:ident) => {{
                let v = _mm256_add_epi32($w, _mm256_slli_si256::<8>($w));
                _mm256_sub_epi32(_mm256_add_epi32(v, _mm256_and_si256(_mm256_permute4x64_epi64::<0b01_01_01_01>(v), upper)), $w)
            }};
        }
        let d = _mm256_sub_epi32(top, old);
        let mut sum = _mm256_mullo_epi32(near, d);
        let w = weigh::<POINT, WIDE>(_mm256_add_epi32(_mm256_abs_epi32(d), up), points, near_weights);
        let mut gone = before!(w);
        // (The way of the sample before the newest one through here is short, as the next but one waits for it.)
        let mut most = _mm256_castsi256_si128(_mm256_add_epi32(w, _mm256_srli_si256::<8>(w)));
        if LONG {
            let d = _mm256_sub_epi32(top, _mm256_loadu_si256(row.sub(8).cast()));
            sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(far, d));
            let w = weigh::<POINT, WIDE>(_mm256_add_epi32(_mm256_abs_epi32(d), up), points, far_weights);
            let before = before!(w);
            let whole = _mm256_permute4x64_epi64::<0b11_11_11_11>(_mm256_add_epi32(before, w));
            gone = _mm256_add_epi32(gone, whole);
            most = _mm_add_epi32(most, _mm256_castsi256_si128(whole));
            let more = _mm256_cmpgt_epi32(size, before);
            far = _mm256_sub_epi32(far, _mm256_and_si256(_mm256_sign_epi32(_mm256_and_si256(step, far_on), d), more));
        }
        let more = _mm256_cmpgt_epi32(size, gone);
        near = _mm256_sub_epi32(near, _mm256_and_si256(_mm256_sign_epi32(_mm256_and_si256(step, near_on), d), more));
        let gone = _mm_add_epi32(_mm256_extracti128_si256::<1>(w), most);
        // The newest one.
        macro_rules! apart {
            ($v:expr) => {
                _mm_shuffle_epi32::<0b01_01_00_00>(_mm256_castsi256_si128($v))
            };
        }
        let top = apart!(top);
        let d = _mm_sub_epi32(top, last);
        let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
        let sum = _mm_add_epi32(_mm_shuffle_epi32::<0b01_01_00_00>(sum), _mm_shuffle_epi32::<0b11_11_10_10>(sum));
        let sum = _mm_sub_epi32(_mm_sub_epi32(half, sum), _mm_mul_epi32(new, d));
        let more = _mm_shuffle_epi32::<0b01_01_00_00>(_mm_cmpgt_epi32(_mm256_castsi256_si128(size), gone));
        new = _mm_sub_epi32(new, _mm_and_si128(_mm_sign_epi32(_mm_and_si128(apart!(step), new_on), d), more));
        let sum = if POINT == 0 { _mm_srav_epi32(sum, point) } else { _mm_srai_epi32::<POINT>(sum) };
        last = _mm_add_epi32(_mm_add_epi32(apart!(error), top), sum);
        seen = _mm_or_si128(seen, _mm_add_epi32(last, bias));
        let together = _mm_shuffle_epi32::<0b10_00_10_00>(last);
        _mm_storel_epi64(row.cast(), together);
        // The newest one comes in a row later, so that nothing waits for it.
        old = _mm256_blend_epi32::<0b1111_0000>(_mm256_permute4x64_epi64::<0b11_11_10_01>(old), _mm256_broadcastq_epi64(before));
        before = together;
    }
    _mm256_storeu_si256(s.coefs[0..4].as_mut_ptr().cast(), far);
    _mm256_storeu_si256(s.coefs[4..8].as_mut_ptr().cast(), near);
    _mm_storel_epi64(s.coefs[7].as_mut_ptr().cast(), _mm_shuffle_epi32::<0b10_00_10_00>(new));
    _mm_storel_epi64(s.seen.as_mut_ptr().cast(), _mm_shuffle_epi32::<0b10_00_10_00>(seen));
}

/// What does a group of channels.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// They are samples already.
    Done,
    /// All of order 4, or 8, with the point at 9.
    Four,
    Eight,
    /// Some of either.
    Mixed,
    /// Up to three orders up to 6, and any up to 8 with any number of bits.
    Six,
    Any,
}

/// One element of a packet.
struct Part {
    e: Element,
    /// Its packet in the lot, and its first channel in `Work::numbers`.
    packet: usize,
    lane: usize,
}

/// Packets of the same length, with up to `LANES` channels together, appended to `out`. None for what has to be done
/// the careful way, or can't be done together. `out` is as it was then, and after an error.
pub unsafe fn decode(d: &mut Decoder, packets: &[&[u8]], out: &mut Vec<i32>) -> Result<Option<usize>> {
    let begin = out.len();
    let mut work = std::mem::take(&mut d.work);
    let mut done = if packets.len() % FOUR == 0 { quad(d, &mut work, packets, out) } else { Ok(None) };
    if matches!(done, Ok(None)) && packets.len() * d.config.channels <= LANES {
        out.truncate(begin);
        done = lot(d, &mut work, packets, out);
    }
    d.work = work;
    if !matches!(done, Ok(Some(_))) {
        out.truncate(begin);
    }
    done
}

/// `lot` for four packets, or eight of one channel, if they have the same elements: numbers of four channels come at once.
unsafe fn quad(d: &mut Decoder, work: &mut Work, packets: &[&[u8]], out: &mut Vec<i32>) -> Result<Option<usize>> {
    let begin = out.len();
    let c = d.config;
    if c.bits > 24 {
        return Ok(None);
    }
    let mut starts = [0; LANES];
    d.packet.clear();
    for (start, packet) in starts.iter_mut().zip(packets) {
        *start = d.packet.len();
        d.packet.extend_from_slice(packet);
        d.packet.extend_from_slice(&[0; SLACK]);
    }
    d.packet.resize(d.packet.len() + BEYOND, 0);
    let mut frames = None;
    let mut to = out.as_mut_ptr();
    // The parts whose numbers are in `Work::singles`, every second lane.
    let mut singles: [Option<Part>; LANES] = [const { None }; LANES];
    let mut count = 0;
    for (q, lot) in packets.chunks_exact(FOUR).enumerate() {
        let of = |l: usize| Bits { data: &d.packet[starts[q * FOUR + l]..], at: 0, end: lot[l].len() * 8 };
        let mut bits = [of(0), of(1), of(2), of(3)];
        let mut walks: [Walk; FOUR] = Default::default();
        loop {
            let mut same: [Option<Element>; FOUR] = [None; FOUR];
            for l in 0..FOUR {
                same[l] = c.element(&mut bits[l], &mut walks[l])?;
            }
            let Some(first) = same[0] else {
                if same.iter().any(Option::is_some) {
                    return Ok(None);
                }
                break;
            };
            let e = same.map(|e| e.unwrap_or(first));
            // Pairs are written side by side, as they are in all layouts when elements come in their usual order.
            let odd = |e: &Element| e.raw || e.width > 25 || (e.n, e.to) != (first.n, first.to) || e.n == 2 && e.to[1] != e.to[0] + 1;
            if same.iter().any(Option::is_none) || e.iter().any(odd) {
                return Ok(None);
            }
            let n = *frames.get_or_insert(walks[0].frames.unwrap_or(0));
            if walks.iter().any(|w| w.frames != Some(n)) {
                return Ok(None);
            }
            if out.capacity() < begin + n * c.channels * packets.len() {
                out.reserve(n * c.channels * packets.len());
            }
            to = out.as_mut_ptr().add(begin);
            let mut parts: [Option<Part>; FOUR] = [const { None }; FOUR];
            let half = count / FOUR;
            for l in 0..FOUR {
                let part = Part { e: e[l], packet: q * FOUR + l, lane: 2 * l + if first.n == 1 { half } else { 0 } };
                if first.n == 1 { singles[count + l] = Some(part) } else { parts[l] = Some(part) }
            }
            let rows = if first.n == 1 { &mut work.singles } else { &mut work.pairs };
            if rows.len() < n {
                rows.resize(n, Row([0; LANES]));
            }
            let rows = &mut rows[..n];
            for i in 0..first.n {
                let p = [c.codes(&e[0], i), c.codes(&e[1], i), c.codes(&e[2], i), c.codes(&e[3], i)];
                if !four((&mut work.back, &mut work.numbers), &mut bits, &d.packet, &starts[q * FOUR..], p, rows, if first.n == 1 { half } else { i })? {
                    return Ok(None);
                }
            }
            let parts = if first.n == 2 {
                &parts[..]
            } else {
                count = (count + FOUR) % LANES;
                if count != 0 {
                    continue;
                }
                &singles[..]
            };
            if !group::<LANES>(d, Numbers::Rows(rows), &starts, parts, LANES, n, to) {
                return Ok(None);
            }
        }
        if walks.iter().any(|w| w.channels != c.channels) {
            return Ok(None);
        }
    }
    let n = frames.context("ALAC packet without audio")?;
    if count != 0 {
        // Nothing beside them.
        let rows = &mut work.singles[..n];
        rows.iter_mut().for_each(|r| (0..FOUR).for_each(|l| r.put(1, l, 1)));
        if !group::<LANES>(d, Numbers::Rows(rows), &starts, &singles[..FOUR], LANES, n, to) {
            return Ok(None);
        }
    }
    out.set_len(begin + n * c.channels * packets.len());
    Ok(Some(n))
}

unsafe fn lot(d: &mut Decoder, work: &mut Work, packets: &[&[u8]], out: &mut Vec<i32>) -> Result<Option<usize>> {
    let begin = out.len();
    let c = d.config;
    if c.bits > 24 {
        return Ok(None);
    }
    let mut parts: [Option<Part>; LANES] = [const { None }; LANES];
    let mut count = 0;
    // The packets one after the other, each with `SLACK`, as the low bits are taken from them at the end.
    d.packet.clear();
    let mut starts = [0; LANES];
    let mut frames = None;
    // A channel's numbers begin where the last one's end, but not at the same place of a page.
    let length = c.frames + 24;
    if work.numbers.len() < LANES * length {
        work.numbers.resize(LANES * length, 0);
    }
    let mut lane = 0;
    for (k, packet) in packets.iter().enumerate() {
        starts[k] = d.packet.len();
        d.packet.extend_from_slice(packet);
        d.packet.extend_from_slice(&[0; SLACK]);
        turn(packet, &mut work.back);
        let mut bits = Bits { data: &d.packet[starts[k]..], at: 0, end: packet.len() * 8 };
        let mut walk = Walk { frames, channels: 0 };
        while let Some(e) = c.element(&mut bits, &mut walk)? {
            frames = walk.frames;
            let n = walk.frames.unwrap_or(0);
            // Pairs are written side by side, as they are in all layouts when elements come in their usual order.
            if e.raw || e.width > 25 || e.n == 2 && e.to[1] != e.to[0] + 1 {
                return Ok(None);
            }
            for i in 0..e.n {
                let p = c.codes(&e, i);
                numbers(State::new(&bits, p), &bits, &work.back, p, &mut work.numbers[(lane + i) * length..][..n])?.end(&mut bits)?;
            }
            parts[count] = Some(Part { e, packet: k, lane });
            count += 1;
            lane += e.n;
        }
        walk.frames.context("ALAC packet without audio")?;
        if walk.channels != c.channels {
            return Ok(None);
        }
    }
    let n = frames.context("ALAC packet without audio")?;
    out.reserve(n * c.channels * packets.len());
    let to = out.as_mut_ptr().add(begin);
    let good = if lane <= 2 { group::<2>(d, Numbers::Columns(&mut work.numbers, length), &starts, &parts[..count], lane, n, to) } else { group::<LANES>(d, Numbers::Columns(&mut work.numbers, length), &starts, &parts[..count], lane, n, to) };
    if !good {
        return Ok(None);
    }
    out.set_len(begin + n * c.channels * packets.len());
    Ok(Some(n))
}

/// Channels' residuals, folded and 1 more.
enum Numbers<'a> {
    /// A channel after the other, so many numbers apart.
    Columns(&'a mut [u32], usize),
    Rows(&'a mut [Row]),
}

/// Residuals to samples, and those to `out`: whether they are right. `parts` has some of the first `lanes` channels.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn group<const L: usize>(d: &Decoder, mut numbers: Numbers, starts: &[usize; LANES], parts: &[Option<Part>], lanes: usize, n: usize, out: *mut i32) -> bool {
    let c = &d.config;
    // (Those that aren't there do as the first one, with nothing in them.)
    let first = parts.iter().flatten().next().map_or((Channel::default(), 1), |p| (p.e.channels[0], p.e.width));
    let (mut channels, mut widths) = ([first.0; L], [first.1; L]);
    for p in parts.iter().flatten() {
        for i in 0..p.e.n {
            channels[p.lane + i] = p.e.channels[i];
            widths[p.lane + i] = p.e.width;
        }
    }
    let used = &channels[..lanes];
    let small = |c: &Channel| c.coefs[..c.order].iter().all(|a| a.unsigned_abs() as usize + n < 32768);
    let fits = |c: &Channel| !c.twice && c.point >= 4 && (c.order == predict::SUM || c.order <= ORDER && small(c));
    let slim = widths.iter().zip(used).all(|(w, c)| *w <= 17 && c.point >= 6);
    let nine = slim && used.iter().all(|c| c.point == 9);
    let of = |orders: &[usize]| used.iter().all(|c| orders.contains(&c.order));
    // How far back the samples are that others are compared with.
    let mut backs = [1; TOPS];
    let mut kinds = 0;
    for c in used {
        let back = if c.order == predict::SUM { 1 } else { c.order + 1 };
        if c.order != 0 && !backs[..kinds].contains(&back) {
            // Orders 1 to 8 and sums are more than there is room for.
            if kinds == TOPS {
                return false;
            }
            backs[kinds] = back;
            kinds += 1;
        }
    }
    let mut kind = if !used.iter().all(fits) || L == 2 && used.iter().any(|c| c.order == 0) {
        Kind::Done
    } else if nine && of(&[4]) {
        Kind::Four
    } else if nine && of(&[8]) {
        Kind::Eight
    } else if nine && of(&[4, 8]) {
        Kind::Mixed
    } else if slim && of(&[0, 1, 2, 3, 4, 5, 6]) && kinds <= 3 {
        Kind::Six
    } else {
        Kind::Any
    };
    let order = match kind {
        Kind::Done => 0,
        Kind::Four => 4,
        Kind::Six => 6,
        _ => 8,
    };
    if n <= PAST {
        kind = Kind::Done;
    }
    if kind == Kind::Done {
        for (l, ch) in channels[..lanes].iter_mut().enumerate() {
            // SAFETY: samples have the size and alignment of numbers.
            match &mut numbers {
                Numbers::Columns(all, length) => {
                    let numbers = &mut all[l * *length..][..n];
                    numbers.iter_mut().for_each(|v| *v = unfold(*v) as u32);
                    predict::one(ch, widths[l], std::slice::from_raw_parts_mut(numbers.as_mut_ptr().cast::<[i32; 1]>(), n), 0);
                }
                Numbers::Rows(rows) => {
                    rows[..n].iter_mut().for_each(|r| r.0[l] = unfold(r.0[l]) as u32);
                    predict::one(ch, widths[l], std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<[i32; LANES]>(), n), l);
                }
            }
        }
    }
    let mut rows = Rows([[0; L]; PAST + BLOCK]);
    let mut s = Lanes::<L> {
        coefs: [[0; L]; ORDER],
        active: [[0; L]; ORDER],
        weights: [[0; L]; ORDER],
        half: [0; L],
        below: [0; L],
        point: [0; L],
        seen: [0; L],
        bias: widths.map(|w| 1 << (w - 1)),
        tops: [[0; L]; TOPS],
        back: backs,
    };
    let mut at = 0;
    while at < n {
        let count = BLOCK.min(n - at);
        let to = rows.0.as_mut_ptr().add(PAST);
        match &numbers {
            Numbers::Columns(all, length) => turn_rows(all.as_ptr().add(at), *length, lanes, to, count),
            Numbers::Rows(all) => std::ptr::copy_nonoverlapping(all[at..][..count].as_ptr().cast(), to, count),
        }
        let mut from = 0;
        if at == 0 && kind != Kind::Done {
            // The first samples have too few before them.
            from = order + 1;
            for (l, ch) in channels[..lanes].iter_mut().enumerate() {
                let first = &mut rows.0[PAST..PAST + from];
                first.iter_mut().for_each(|v| v[l] = unfold(v[l] as u32));
                predict::one(ch, widths[l], first, l);
            }
            for l in 0..L {
                let (c, sum) = (&channels[l], channels[l].order == predict::SUM);
                (s.half[l], s.below[l], s.point[l]) = ((1 << c.point) >> 1, (1 << c.point) - 1, c.point as i32);
                if sum || c.order == 0 {
                    (s.half[l], s.point[l]) = (0, 9);
                } else {
                    for i in 0..c.order {
                        s.coefs[ORDER - 1 - i][l] = c.coefs[i].into();
                        s.active[ORDER - 1 - i][l] = -1;
                        s.weights[ORDER - 1 - i][l] = (c.order - i) as i32;
                    }
                }
                let back = if sum { 1 } else { c.order + 1 };
                if L == 2 {
                    s.back[l] = back;
                } else if let Some(k) = backs[..kinds].iter().position(|b| *b == back && c.order != 0) {
                    s.tops[k][l] = -1;
                }
            }
        }
        let first = rows.0.as_mut_ptr().add(PAST + from);
        if kind != Kind::Done {
            rows_of(kind, first, count - from, &mut s);
        }
        for p in parts.iter().flatten() {
            let out = out.add((p.packet * n + at) * c.channels);
            finish(rows.0.as_ptr().add(PAST), count, p, at, &d.packet[starts[p.packet]..], out, c.channels);
        }
        rows.0.copy_within(count..count + PAST, 0);
        at += count;
    }
    // Samples that don't fit would have to be cut.
    s.seen[..lanes].iter().zip(widths).all(|(s, w)| (*s as u32) >> w == 0)
}

fn unfold(v: u32) -> i32 {
    let v = v.wrapping_sub(1);
    (v >> 1) as i32 ^ -((v & 1) as i32)
}

#[inline(always)]
unsafe fn rows_of<const L: usize>(kind: Kind, rows: *mut [i32; L], n: usize, s: &mut Lanes<L>) {
    if L == 2 {
        let (rows, s) = (rows.cast(), &mut *(s as *mut Lanes<L>).cast());
        return match kind {
            Kind::Done => {}
            Kind::Four => pair::<false, 9, false>(rows, n, s),
            Kind::Eight | Kind::Mixed => pair::<true, 9, false>(rows, n, s),
            Kind::Six => pair::<true, 0, false>(rows, n, s),
            Kind::Any => pair::<true, 0, true>(rows, n, s),
        };
    }
    let (rows, s) = (rows.cast(), &mut *(s as *mut Lanes<L>).cast());
    match kind {
        Kind::Done => {}
        Kind::Four => eight::<4, 1, 9, false>(rows, n, s),
        Kind::Eight => eight::<8, 1, 9, false>(rows, n, s),
        Kind::Mixed => eight::<8, 2, 9, false>(rows, n, s),
        Kind::Six => eight::<6, 3, 0, false>(rows, n, s),
        Kind::Any => eight::<8, TOPS, 0, true>(rows, n, s),
    }
}

/// `n` rows of what lies in columns `length` apart.
#[inline(always)]
unsafe fn turn_rows<const L: usize>(from: *const u32, length: usize, lanes: usize, rows: *mut [i32; L], n: usize) {
    let from: *const i32 = from.cast();
    let mut done = 0;
    if L == 2 {
        // (With one channel the other is whatever was there: its predictor does nothing.)
        while done + 8 <= n {
            let a = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_loadu_si256(from.add(done).cast()));
            let b = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_loadu_si256(from.add(length + done).cast()));
            _mm256_storeu_si256(rows.add(done).cast(), _mm256_unpacklo_epi32(a, b));
            _mm256_storeu_si256(rows.add(done + 4).cast(), _mm256_unpackhi_epi32(a, b));
            done += 8;
        }
    } else {
        while done + 8 <= n {
            let mut v = [_mm256_setzero_si256(); 8];
            for i in 0..lanes {
                v[i] = _mm256_loadu_si256(from.add(i * length + done).cast());
            }
            let [a, b, c, d, e, f, g, h] = v;
            let (ab, ab2) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
            let (cd, cd2) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
            let (ef, ef2) = (_mm256_unpacklo_epi32(e, f), _mm256_unpackhi_epi32(e, f));
            let (gh, gh2) = (_mm256_unpacklo_epi32(g, h), _mm256_unpackhi_epi32(g, h));
            let (a, b) = (_mm256_unpacklo_epi64(ab, cd), _mm256_unpackhi_epi64(ab, cd));
            let (c, d) = (_mm256_unpacklo_epi64(ab2, cd2), _mm256_unpackhi_epi64(ab2, cd2));
            let (e, f) = (_mm256_unpacklo_epi64(ef, gh), _mm256_unpackhi_epi64(ef, gh));
            let (g, h) = (_mm256_unpacklo_epi64(ef2, gh2), _mm256_unpackhi_epi64(ef2, gh2));
            let to: *mut __m256i = rows.add(done).cast();
            _mm256_storeu_si256(to, _mm256_permute2x128_si256::<0x20>(a, e));
            _mm256_storeu_si256(to.add(1), _mm256_permute2x128_si256::<0x20>(b, f));
            _mm256_storeu_si256(to.add(2), _mm256_permute2x128_si256::<0x20>(c, g));
            _mm256_storeu_si256(to.add(3), _mm256_permute2x128_si256::<0x20>(d, h));
            _mm256_storeu_si256(to.add(4), _mm256_permute2x128_si256::<0x31>(a, e));
            _mm256_storeu_si256(to.add(5), _mm256_permute2x128_si256::<0x31>(b, f));
            _mm256_storeu_si256(to.add(6), _mm256_permute2x128_si256::<0x31>(c, g));
            _mm256_storeu_si256(to.add(7), _mm256_permute2x128_si256::<0x31>(d, h));
            done += 8;
        }
    }
    for i in done..n {
        for l in 0..lanes {
            (*rows.add(i))[l] = from.add(l * length + i).read();
        }
    }
}

/// `n` rows of an element's samples to `out`, `at` rows after its first. As `super::finish`.
#[inline(always)]
unsafe fn finish<const L: usize>(rows: *const [i32; L], n: usize, p: &Part, at: usize, data: &[u8], out: *mut i32, channels: usize) {
    let mix = Mix { low_at: p.e.mix.low_at + at * p.e.n * p.e.mix.low as usize, ..p.e.mix };
    let [a, b] = p.e.to;
    let mut done = 0;
    if p.e.n == 2 {
        let (up, shift) = (_mm_cvtsi32_si128(mix.up as i32), _mm_cvtsi32_si128(mix.shift as i32));
        let weight = _mm256_set1_epi32(mix.weight);
        let first = _mm256_set1_epi64x(0xffff_ffff);
        // Low bits: which bytes hold them, highest first, how far down in those, and their place.
        let step = mix.low as usize / 8;
        let bytes = _mm256_broadcastsi128_si256(match step {
            1 => _mm_setr_epi8(1, 0, -1, -1, 2, 1, -1, -1, 3, 2, -1, -1, 4, 3, -1, -1),
            _ => _mm_setr_epi8(2, 1, 0, -1, 4, 3, 2, -1, 6, 5, 4, -1, 8, 7, 6, -1),
        });
        let down = _mm_cvtsi32_si128(8 - (mix.low_at & 7) as i32);
        let some = _mm256_set1_epi32((1 << mix.low) - 1);
        let place = _mm_cvtsi32_si128(mix.up as i32 - mix.low as i32);
        // The vector loads reach that much further than what they take.
        let safe = if step == 0 { n } else { n.min((data.len() - mix.low_at / 8).saturating_sub(16) / (2 * step)) };
        while done + 4 <= safe {
            let pair = |i: usize| rows.add(done + i).cast::<i32>().add(p.lane);
            let low = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(pair(0).cast())), pair(1).cast()));
            let high = _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(_mm_loadl_epi64(pair(2).cast())), pair(3).cast()));
            let mut v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
            if mix.weight != 0 {
                // The first and the second less what is mixed in, and the second more for the first.
                let second = _mm256_shuffle_epi32::<0b11_11_01_01>(v);
                let part = _mm256_sra_epi32(_mm256_mullo_epi32(second, weight), shift);
                v = _mm256_sub_epi32(_mm256_shuffle_epi32::<0b10_10_00_00>(v), part);
                v = _mm256_add_epi32(v, _mm256_and_si256(second, first));
            }
            v = _mm256_sll_epi32(v, up);
            if step != 0 {
                let from = data.as_ptr().add(mix.low_at / 8 + done * 2 * step);
                let b = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(from.cast())), _mm_loadu_si128(from.add(4 * step).cast()));
                let b = _mm256_and_si256(_mm256_srl_epi32(_mm256_shuffle_epi8(b, bytes), down), some);
                v = _mm256_or_si256(v, _mm256_sll_epi32(b, place));
            }
            if channels == 2 {
                _mm256_storeu_si256(out.add(done * 2).cast(), v);
            } else {
                // SAFETY: `lot` saw to it that `b` is next to `a`.
                debug_assert_eq!(b, a + 1);
                let (low, high) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                _mm_storel_epi64(out.add(done * channels + a).cast(), low);
                _mm_storeh_pd(out.add((done + 1) * channels + a).cast(), _mm_castsi128_pd(low));
                _mm_storel_epi64(out.add((done + 2) * channels + a).cast(), high);
                _mm_storeh_pd(out.add((done + 3) * channels + a).cast(), _mm_castsi128_pd(high));
            }
            done += 4;
        }
    }
    // SAFETY: `out` has room for all channels of `n` rows.
    let to = std::slice::from_raw_parts_mut(out.add(done * channels), (n - done) * channels);
    let mix = Mix { low_at: mix.low_at + done * p.e.n * mix.low as usize, ..mix };
    let row = |i: usize| rows.add(done + i).cast::<i32>().add(p.lane);
    for (i, to) in to.chunks_exact_mut(channels).enumerate() {
        let mix = Mix { low_at: mix.low_at + i * p.e.n * mix.low as usize, ..mix };
        match p.e.n {
            1 => super::finish(&[[row(i).read()]], mix, data, to, channels, p.e.to),
            _ => super::finish(&[[row(i).read(), row(i).add(1).read()]], mix, data, to, channels, p.e.to),
        }
    }
}
