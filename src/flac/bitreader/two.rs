//! Reading the Rice codes of two streams by turns, in assembly, for x86-64.
//!
//! A code begins where the one before it ends, so a stream is a chain: count the zeros, shift them out, shift the rest out. On
//! Intel's processors the count alone takes three cycles, and most of what the processor could do meanwhile is left undone. The
//! codes of another frame fill that time.
//!
//! The loop only stores what it finds: how many zeros there were, and the window after them, whose top is the code's stop bit
//! and its low bits. That is written as eight bytes of which only the upper four count, from the highest place downwards, so
//! that the next code goes over the lower four. [`join`] makes numbers of the pieces, and puts them in order.

use super::{BitReader, RiceError, RICE_GROUPS_MAX_PARAMETER};
use std::arch::asm;
use std::arch::x86_64::*;

/// The most codes read from each stream before their pieces are put together: whole groups of any size.
const MOST: usize = 240;
/// From one kind of pieces to the next: the codes of the first stream, those of the second, the zeros of the first, those of the
/// second. Before the first there are eight places, as before the others: `join` may load them, and they may be written to.
const STRIDE: usize = MOST + 8;

/// Room for the pieces, kept so that it need not be cleared each time.
#[repr(align(64))]
pub struct Pieces([u32; 8 + 4 * STRIDE]);

impl Pieces {
    pub fn new() -> Pieces {
        Pieces([0; 8 + 4 * STRIDE])
    }
}

/// A code of the stream in `$w`, of which `$l` bits are left and whose codes have `$e` bits after their zeros: number `$j` of a
/// group. (The zeros of a window without a one are 64, which the shift takes for none.)
///
/// Each stream counts into a register `$z` of its own: before Skylake `lzcnt` waits for what it overwrites.
macro_rules! code {
    ($w:literal, $l:literal, $e:literal, $z:literal, $codes:literal, $zeros:literal, $j:literal) => {
        concat!(
            "lzcnt {", $z, "}, {", $w, "}\n",
            "shlx {t}, {", $w, "}, {", $z, "}\n",
            "shlx {", $w, "}, {", $w, "}, {", $e, "}\n",
            "mov [{p} + ", $codes, " - 4*", $j, " - 8], {t}\n",
            "shlx {", $w, "}, {", $w, "}, {", $z, "}\n",
            "mov [{p} + ", $zeros, " - 4*", $j, " - 4], {", $z, ":e}\n",
            "sub {", $l, ":e}, {", $z, ":e}\n",
        )
    };
}
/// One code of each stream.
macro_rules! codes {
    ($j:literal) => {
        concat!(code!("wa", "la", "ea", "za", "0", "1984", $j), code!("wb", "lb", "eb", "zb", "992", "2976", $j))
    };
}
/// As many whole bytes as fit into the window `$w`, from `$from` on; then `$l` is what is left once a group is read, if its zeros
/// take no more.
macro_rules! refill {
    ($w:literal, $l:literal, $from:literal, $z:literal, $group:literal) => {
        concat!(
            "movbe {", $z, "}, [{", $from, "}]\n",
            "shrx {", $z, "}, {", $z, "}, {", $l, "}\n",
            "or {", $w, "}, {", $z, "}\n",
            "mov {", $z, ":e}, {", $l, ":e}\n",
            "xor {", $z, ":e}, 63\n",
            "shr {", $z, ":e}, 3\n",
            "add {", $from, "}, {", $z, "}\n",
            "or {", $l, ":e}, 56\n",
            "sub {", $l, ":e}, dword ptr [{end} - ", $group, "]\n",
        )
    };
}
/// Groups of `$size` codes of each stream until `{p}` is at `{end}`, or one that doesn't fit in its window.
macro_rules! groups {
    ($size:literal; $($j:literal)*; $a:ident, $b:ident, $extra:ident, $p:ident, $end:ident) => {
        // SAFETY: `$p` begins as many codes above `$end` as are to be read, and goes down to it: the codes and the zeros of both
        // streams have that many places in `Pieces`, and one more below them. The caller has seen to it that eight bytes can be
        // loaded from where each stream is at the start of every group, as a refill goes on by seven at most.
        unsafe {
            asm!(
                ".p2align 5",
                "2:",
                refill!("wa", "la", "fa", "za", "32"),
                refill!("wb", "lb", "fb", "zb", "28"),
                $(codes!($j),)*
                "mov {za:e}, {la:e}",
                "or {za:e}, {lb:e}",
                "js 3f",
                concat!("sub {p}, 4*", $size),
                "cmp {p}, {end}",
                "ja 2b",
                "3:",
                t = out(reg) _,
                za = out(reg) _,
                zb = out(reg) _,
                p = inout(reg) $p,
                end = in(reg) $end,
                wa = inout(reg) $a.window,
                la = inout(reg) $a.left,
                fa = inout(reg) $a.from,
                ea = in(reg) $extra[0],
                wb = inout(reg) $b.window,
                lb = inout(reg) $b.left,
                fb = inout(reg) $b.from,
                eb = in(reg) $extra[1],
                options(nostack),
            )
        }
    };
}

/// Where a stream is, for the assembly.
struct Place {
    window: u64,
    left: u64,
    from: *const u8,
}

/// Reads Rice codes with parameters `k`, of each stream as many, into `out`, whose two parts are equally long: up to [`MOST`],
/// whole groups of two to four, until one is long or the data's end is near. Gives how many, and whether that stopped it.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
fn read_groups(a: &mut BitReader<'_>, b: &mut BitReader<'_>, out: [&mut [i32]; 2], k: [u32; 2], pieces: &mut Pieces) -> (usize, bool) {
    let largest = k[0].max(k[1]);
    assert!(largest <= RICE_GROUPS_MAX_PARAMETER && out[0].len() == out[1].len());
    // As many as usually fit into 56 bits.
    let size = match largest {
        0..=8 => 4,
        9..=13 => 3,
        _ => 2,
    };
    // How often eight bytes can be loaded, if each time but the first is seven bytes further on.
    let loads = |reader: &BitReader<'_>| reader.data.len().checked_sub(reader.pos + 8).map_or(0, |more| more / 7 + 1);
    let wanted = out[0].len().min(MOST) / size;
    let n = size * wanted.min(loads(a)).min(loads(b));
    if n == 0 {
        return (0, true);
    }
    let extra = k.map(|k| u64::from(k + 1));
    pieces.0[0] = size as u32 * (k[0] + 1);
    pieces.0[1] = size as u32 * (k[1] + 1);
    let end = &raw mut pieces.0[8];
    let first = end.wrapping_add(n);
    let mut p = first;
    let place = |reader: &BitReader<'_>| Place {
        window: reader.window,
        left: u64::from(reader.avail),
        from: reader.data[reader.pos..].as_ptr(),
    };
    let (mut in_a, mut in_b) = (place(a), place(b));
    match size {
        4 => groups!(4; 0 1 2 3; in_a, in_b, extra, p, end),
        3 => groups!(3; 0 1 2; in_a, in_b, extra, p, end),
        _ => groups!(2; 0 1; in_a, in_b, extra, p, end),
    }
    let done = (first as usize - p as usize) / 4;
    // Where the stream is now, the first or the second.
    macro_rules! leave {
        ($reader:ident, $place:ident, $which:literal) => {
            if done == n {
                $reader.pos = $place.from as usize - $reader.data.as_ptr() as usize;
                $reader.window = $place.window;
                $reader.avail = $place.left as u32;
            } else {
                // The group that didn't fit has changed all that. Its codes begin where those before it end.
                let zeros = &pieces.0[8 + (2 + $which) * STRIDE..][n - done..n];
                let bits = done * (k[$which] as usize + 1) + zeros.iter().map(|&zeros| zeros as usize).sum::<usize>();
                $reader.go_to($reader.bit_position() + bits);
            }
        };
    }
    leave!(a, in_a, 0);
    leave!(b, in_b, 1);
    for (which, out) in out.into_iter().enumerate() {
        join(pieces, which, n, &mut out[..done], k[which]);
    }
    (done, done < size * wanted)
}

/// Makes the numbers of stream `which`'s pieces: of `n` codes, the first ones, as many as `out` has room for.
#[target_feature(enable = "avx2")]
fn join(pieces: &Pieces, which: usize, n: usize, out: &mut [i32], k: u32) {
    assert!(which < 2 && n <= MOST && out.len() <= n && k < 32);
    let codes = 8 + which * STRIDE;
    let zeros = codes + 2 * STRIDE;
    let (down, up) = (_mm_cvtsi32_si128(31 - k as i32), _mm_cvtsi32_si128(k as i32));
    let bias = _mm256_set1_epi32(1 << k);
    let one = _mm256_set1_epi32(1);
    let turned = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let len = out.len();
    for (i, out) in out.chunks_mut(8).enumerate() {
        // SAFETY: code c is `n - 1 - c` places from the first, and `8 * i` is less than `n`; there are eight places before each kind.
        let (code, zero) = unsafe {
            let at = pieces.0.as_ptr().add(n - 8 * i - 8 + codes);
            (_mm256_loadu_si256(at.cast()), _mm256_loadu_si256(at.add(zeros - codes).cast()))
        };
        // The stop bit is above the low bits, and is taken off.
        let folded = _mm256_add_epi32(_mm256_srl_epi32(code, down), _mm256_sub_epi32(_mm256_sll_epi32(zero, up), bias));
        let sign = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_and_si256(folded, one));
        let v = _mm256_permutevar8x32_epi32(_mm256_xor_si256(_mm256_srli_epi32::<1>(folded), sign), turned);
        if let Some(eight) = out.first_chunk_mut::<8>() {
            // SAFETY: eight places.
            unsafe { _mm256_storeu_si256(eight.as_mut_ptr().cast(), v) };
        } else {
            let wanted = _mm256_cmpgt_epi32(_mm256_set1_epi32((len - 8 * i) as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            // SAFETY: writes only the places `out` has.
            unsafe { _mm256_maskstore_epi32(out.as_mut_ptr(), wanted, v) };
        }
    }
}

/// Reads Rice codes with the parameters `k` (0 to 30) from two streams, as many of each: what [`BitReader::read_rice_block`]
/// reads from one after the other. A stream's codes are all read even if the other's can't be.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,movbe")]
pub fn read(a: &mut BitReader<'_>, b: &mut BitReader<'_>, out: [&mut [i32]; 2], k: [u32; 2], pieces: &mut Pieces) -> [Result<(), RiceError>; 2] {
    let [out_a, out_b] = out;
    let n = out_a.len();
    assert_eq!(n, out_b.len());
    let mut done = 0;
    if k[0].max(k[1]) <= RICE_GROUPS_MAX_PARAMETER {
        while n - done >= 8 {
            let (got, stopped) = read_groups(a, b, [&mut out_a[done..], &mut out_b[done..]], k, pieces);
            done += got;
            if !stopped {
                continue;
            }
            // It is among the next four, of which there are at least two.
            let few = (n - done).min(4);
            for value in out_a[done..done + few].iter_mut() {
                match a.read_rice_one(k[0]) {
                    Ok(folded) => *value = super::unfold(folded),
                    Err(e) => return [Err(e), Ok(())],
                }
            }
            for value in out_b[done..done + few].iter_mut() {
                match b.read_rice_one(k[1]) {
                    Ok(folded) => *value = super::unfold(folded),
                    Err(e) => return [a.read_rice_block(&mut out_a[done + few..], k[0]), Err(e)],
                }
            }
            done += few;
        }
    }
    [a.read_rice_block(&mut out_a[done..], k[0]), b.read_rice_block(&mut out_b[done..], k[1])]
}

#[cfg(test)]
mod tests {
    use super::super::super::made::Lcg;
    use super::super::tests::Bits;
    use super::*;

    /// Streams of partitions with parameters and lengths of all sorts, long codes and what doesn't fit 32 bits among them, cut off
    /// at all sorts of places: the same values, places and errors as from one after the other.
    #[test]
    fn two_streams_as_one_by_one() {
        let runs = std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("movbe");
        if !runs {
            return;
        }
        let mut rng = Lcg(22);
        let mut pieces = Pieces::new();
        let mut errors = 0;
        for round in 0..1500u32 {
            let parts: Vec<(usize, [u32; 2])> = (0..1 + rng.next() % 5)
                .map(|_| {
                    let n = [3, 8, 57, 64, 239, 240, 241, 500][rng.next() as usize % 8];
                    let k = rng.next() % [9, 14, 23, 31][round as usize % 4];
                    (n, [k, if round % 3 == 0 { rng.next() % 31 } else { (k + rng.next() % 3).min(30) }])
                })
                .collect();
            let streams = [0, 1].map(|which| {
                let mut bits = Bits::default();
                bits.put(0, rng.next() % 9);
                for &(n, k) in &parts {
                    let k = k[which];
                    for _ in 0..n {
                        // Usual codes, now and then a long one, and one that is too large where few zeros do for that.
                        let zeros = match rng.next() % 4000 {
                            0..=9 => 20 + rng.next() % 100,
                            10 if k > 24 => (u32::MAX >> k) + 1,
                            _ => (rng.next() % 1024).leading_zeros() - 22,
                        };
                        for _ in 0..zeros {
                            bits.put(0, 1);
                        }
                        bits.put(1, 1);
                        bits.put(u64::from(rng.next()) & ((1 << k) - 1), k);
                    }
                }
                let cut = if rng.next() % 4 == 0 { rng.next() as usize % (bits.bytes.len() + 1) } else { 0 };
                bits.bytes.truncate(bits.bytes.len() - cut);
                bits.bytes
            });
            let before = [0, 1].map(|_| rng.next() % 9);
            let mut want: [BitReader; 2] = [BitReader::new(&streams[0]), BitReader::new(&streams[1])];
            let mut got: [BitReader; 2] = [BitReader::new(&streams[0]), BitReader::new(&streams[1])];
            for i in 0..2 {
                assert_eq!(want[i].read_bits(before[i]), got[i].read_bits(before[i]));
            }
            for &(n, k) in &parts {
                let mut a = [vec![0i32; n], vec![0i32; n]];
                let mut b = [vec![0i32; n], vec![0i32; n]];
                let one_by_one = [0, 1].map(|i| want[i].read_rice_block(&mut a[i], k[i]));
                let [x, y] = &mut got;
                let [out_x, out_y] = &mut b;
                // SAFETY: the processor has what it needs, as was asked above.
                let by_turns = unsafe { read(x, y, [out_x, out_y], k, &mut pieces) };
                if one_by_one.iter().any(|result| result.is_err()) {
                    // The first one's error is given alone.
                    assert_eq!(by_turns[0], one_by_one[0], "round {round}: {k:?}");
                    if one_by_one[0].is_ok() {
                        assert_eq!(by_turns[1], one_by_one[1], "round {round}: {k:?}");
                        assert_eq!((&a[0], want[0].bit_position()), (&b[0], got[0].bit_position()), "round {round}: {k:?}");
                    }
                    errors += 1;
                    break;
                }
                assert_eq!(by_turns, [Ok(()), Ok(())]);
                assert_eq!(a, b, "round {round}: {n} codes, {k:?}");
                assert_eq!([0, 1].map(|i| want[i].bit_position()), [0, 1].map(|i| got[i].bit_position()), "round {round}: {k:?}");
            }
        }
        assert!(errors > 50);
    }
}
