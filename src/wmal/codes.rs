// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! What the predictors missed, as Golomb codes: ones for the high part and a zero, then the low part, whose width follows a
//! moving average.

use super::bits::Bits;

/// How many bits a number below `n` takes.
#[inline(always)]
pub fn width(n: u32) -> u32 {
    32 - n.saturating_sub(1).leading_zeros()
}

/// How wide the low part of the next number is, by the average so far.
#[inline(always)]
pub fn low_bits(sum: u32, movave: u32) -> u32 {
    width(sum.wrapping_add(1 << movave) >> (movave + 1))
}

/// One number, however long it is.
#[cold]
#[inline(never)]
pub fn long(b: &mut Bits, sum: &mut u32, movave: u32) -> u32 {
    let mut high = 0u32;
    loop {
        // After the end come zeros, so this ends.
        let ones = (!b.get(32)).leading_zeros();
        high += ones;
        if ones < 32 {
            b.at -= 31 - ones as usize;
            break;
        }
    }
    if high >= 32 {
        let bits = b.get(5) + 1;
        high = high.wrapping_add(b.get(bits));
    }
    let low = low_bits(*sum, movave);
    let v = if low < 32 { high << low } else { 0 }.wrapping_add(b.get(low));
    *sum = v.wrapping_add(*sum).wrapping_sub(*sum >> movave);
    v
}

/// Fills `out` with numbers whose signs are still in their lowest bits.
pub fn read(b: &mut Bits, out: &mut [i32], sum: &mut u32, movave: u32, fast: bool) {
    let mut done = 0;
    while done < out.len() {
        #[cfg(target_arch = "x86_64")]
        if fast && movave == 5 {
            // SAFETY: `fast` says that the processor has all it needs.
            done += unsafe { super::x86::codes(b, &mut out[done..], sum) };
        }
        if !fast || movave != 5 {
            done += short(b, &mut out[done..], sum, movave);
        }
        if let Some(v) = out.get_mut(done) {
            *v = long(b, sum, movave) as i32;
            done += 1;
        }
    }
}

/// As many as come before one that is too long for this, or before the end of the data. How many there were.
fn short(b: &mut Bits, out: &mut [i32], sum: &mut u32, movave: u32) -> usize {
    let mut data = b.rest();
    let Some(first) = data.first_chunk() else { return 0 };
    // The next bits, and how many of them are good.
    let (mut w, mut have) = (u64::from_be_bytes(*first) << (b.at & 7), 56 - (b.at & 7) as u32);
    data = &data[7..];
    let (end, all) = ((b.at & !7) + 56 + data.len() * 8, out.len());
    let (mut average, mut done) = (*sum, 0);
    'all: for two in out.chunks_mut(2) {
        let Some(next) = data.first_chunk() else { break };
        w |= u64::from_be_bytes(*next) >> have;
        data = &data[((63 - have) >> 3) as usize..];
        have |= 56;
        for v in two {
            let high = (!w).leading_zeros();
            let low = low_bits(average, movave);
            if high >= 32 || high + 1 + low > have {
                break 'all;
            }
            w = w << high << 1;
            *v = ((high << low) + (w >> 1 >> (63 - low)) as u32) as i32;
            w <<= low;
            have -= high + 1 + low;
            average = (*v as u32).wrapping_add(average).wrapping_sub(average >> movave);
            done += 1;
        }
    }
    debug_assert!(done <= all);
    (*sum, b.at) = (average, end - data.len() * 8 - have as usize);
    done
}

/// Takes the signs from the lowest bits.
#[inline(always)]
pub fn signs(values: &mut [i32]) {
    for v in values {
        *v = (*v as u32 >> 1) as i32 ^ -(*v & 1);
    }
}
