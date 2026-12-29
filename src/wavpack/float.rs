//! WavPack floating-point restoration. See reference/wavpack-5.9.0/src/unpack_floats.c
//! and COPYING.WavPack. Keep the IEEE bits until playback or MD5 verification.
use super::{le, take, Bits};
use anyhow::{ensure, Result};

pub(super) fn restore(out: &mut [i32], stride: usize, coded: usize, duplicate: bool,
                      fields: &[&[u8]; 64]) -> Result<()> {
    let [flags, shift, max_exp, _] = <[u8; 4]>::try_from(fields[8])?.map(u32::from);
    ensure!(shift < 32, "invalid WavPack float shift");
    let new = !fields[44].is_empty();
    let mut ext = fields[if new { 44 } else { 12 }];
    let sent = !ext.is_empty();
    let expected = if sent { le(take(&mut ext, 4)?) } else { 0 };
    let mut bits = Bits::new(ext);
    let (min_zeros, max_ones) = if new { (bits.get(5)?, bits.get(5)?) } else { (0, 0) };
    let mut crc = u32::MAX;
    for frame in out.chunks_mut(stride) {
        for v in &mut frame[..coded] {
            let mut exp = max_exp;
            let mut sign = u32::from(*v < 0);
            let mut m = (*v << shift).unsigned_abs();
            if *v == 0 {
                exp = 0;
                if sent && flags & 8 != 0 {
                    // Values too small to survive alignment, and negative zero.
                    if bits.get(1)? != 0 {
                        m = bits.get(23)?;
                        if max_exp >= 25 { exp = bits.get(8)?; }
                        sign = bits.get(1)?;
                    } else if flags & 16 != 0 {
                        sign = bits.get(1)?;
                    }
                }
            } else if m >= 1 << 24 {
                if sent {
                    ensure!(m == 1 << 24, "invalid WavPack float exception");
                    exp = 255;
                    m = if bits.get(1)? == 0 { 0 } else { bits.get(23)? };
                } else {
                    let n = 8 - m.leading_zeros();
                    m >>= n;
                    exp = (exp + n) & 255;
                }
            } else {
                // Normalise up to the hidden bit, stopping at subnormal values.
                let n = (m.leading_zeros() - 8).min(exp.saturating_sub(1));
                exp = exp.saturating_sub(n);
                if m << n < 1 << 23 { exp = 0; }
                if n > 0 {
                    m <<= n;
                    if flags & 1 != 0 || (sent && flags & 2 != 0 && bits.get(1)? != 0) {
                        m |= (1 << n) - 1;
                    } else if sent && flags & 4 != 0 {
                        let zeros = min_zeros.min(n).max(if max_ones == 0 { 0 } else { n.saturating_sub(max_ones) });
                        m |= bits.get(n - zeros)? << zeros;
                    }
                }
            }
            m &= 0x7fffff;
            crc = crc.wrapping_mul(27).wrapping_add(m * 9 + exp * 3 + sign);
            *v = ((sign << 31) | (exp << 23) | m) as i32;
        }
        if duplicate { frame[1] = frame[0]; }
    }
    ensure!(!sent || crc == expected, "WavPack float checksum mismatch");
    Ok(())
}
