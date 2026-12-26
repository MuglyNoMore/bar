//! Four independent arithmetic decoders in the four 32-bit lanes of a NEON vector.
//! Each frame keeps its own filter history and segment boundaries. Use the same
//! lookup tables and rolling sums as the single-frame Rust loop.

use super::{add_row, DstDecoder, Start, Word, AC_HISMAX, AC_QSTEP, AC_TOP, FAR, GROUP, MAX_CHANNELS, NEAR, REACH, WINDOW};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "arm")]
use std::arch::arm::*;

pub(super) const LANES: usize = 4;
pub(super) const MINIMUM: usize = LANES;
pub(super) type Frame<'a> = (&'a mut DstDecoder, Start, &'a mut [u8]);
pub(super) struct Many;

impl Many {
    // Keep normal playback's thread scheduling until measured on ARM hardware.
    pub(super) fn new() -> Option<Self> {
        (std::env::var("BARFOO_DST").as_deref() == Ok("neon4")).then_some(Self)
    }

    pub(super) fn worthwhile(&self, _: usize, frames: &[Frame]) -> bool {
        frames.len() == LANES
    }

    pub(super) fn decode(&mut self, frames: &mut [Frame]) {
        let frames: &mut [Frame; LANES] = frames.try_into().unwrap_or_else(|_| unreachable!());
        // Safety: like the ARM single-frame loop, these builds require NEON.
        unsafe { run(frames) }
    }
}

#[derive(Default)]
struct Channel {
    filter: Option<usize>,
    table: usize,
    even: usize,
}

impl Channel {
    fn select(&mut self, dst: &mut DstDecoder, out: &[u8], ch: usize, bit: usize) {
        let filter = dst.fseg.table_at(ch, bit);
        if self.filter != Some(filter) {
            self.filter = Some(filter);
            dst.rows[filter].restart(&mut dst.work.sums[ch][bit % WINDOW..], out, dst.channels, ch, bit);
        }
        self.table = dst.pseg.table_at(ch, bit);
        if bit == 0 && dst.half_prob[ch] {
            self.even = dst.pred_order[filter];
        }
    }

    #[inline(always)]
    fn predict(&self, dst: &mut DstDecoder, ch: usize, bit: usize) -> u32 {
        let at = bit % WINDOW;
        let filter = self.filter.unwrap();
        let h = dst.work.near[ch];
        let sums = &mut dst.work.sums[ch];
        if bit % GROUP == 0 {
            let row = &dst.rows[filter].0[(h & 15) as usize];
            let sums = sums[at + NEAR - GROUP..].first_chunk_mut::<REACH>().unwrap();
            if dst.pred_order[filter] <= 32 {
                add_row::<16>(sums, row);
            } else {
                add_row::<FAR>(sums, row);
            }
        }
        let near = &dst.near[filter];
        let prediction = sums[at].wrapping_add(near[0][h as u8 as usize]).wrapping_add(near[1][(h >> 8) as u8 as usize]);
        dst.work.near[ch] = (h << 1) | (prediction as u16 >> 15) as u32;
        let index = (prediction.unsigned_abs() as usize >> AC_QSTEP).min(AC_HISMAX - 1);
        if bit < self.even { 128 << 20 } else { (dst.p_code[self.table][index] >> (AC_TOP - 20)) as u32 }
    }
}

/// Safety: the target has NEON. Vector loads and stores below always use
/// four-element arrays. Each frame must have completed `begin`.
unsafe fn run(frames: &mut [Frame; LANES]) {
    const { assert!(LANES == 4 && GROUP == 4 && WINDOW % 8 == 0) };
    let channels = frames[0].0.channels;
    let len = frames[0].0.frame_len;
    let mut selected: [[Channel; MAX_CHANNELS]; LANES] = Default::default();
    let mut interval = [0; LANES];
    let mut code = [0; LANES];
    let mut valid = [0; LANES];
    let mut next = [0; LANES];
    let mut changes = vec![0];
    for (lane, (dst, start, _)) in frames.iter_mut().enumerate() {
        dst.prepare_tables();
        dst.work.near.fill(0xaaaa);
        interval[lane] = (start.a >> (Word::BITS - 32)) as u32;
        code[lane] = (start.v >> (Word::BITS - 32)) as u32;
        // Give back whole bytes until a refill fits in a 32-bit lane.
        let back = start.valid.saturating_sub(24) / 8;
        valid[lane] = start.valid - 8 * back;
        next[lane] = start.byte - back as usize;
        for seg in [&dst.fseg, &dst.pseg] {
            for ch in 0..channels {
                let mut end = 0;
                for length in &seg.length[ch][..seg.count[ch] - 1] {
                    end += (length * seg.resolution) as usize;
                    changes.push(end);
                }
            }
        }
    }
    changes.sort_unstable();
    changes.dedup();
    let mut changes = changes.into_iter().peekable();
    let mut a = vld1q_u32(interval.as_ptr());
    let mut v = vld1q_u32(code.as_ptr());
    let mut left = vld1q_u32(valid.as_ptr());
    for byte in 0..len {
        if byte != 0 && byte % (WINDOW / 8) == 0 {
            for (dst, _, _) in frames.iter_mut() {
                for sums in &mut dst.work.sums[..channels] {
                    sums.copy_within(WINDOW.., 0);
                }
            }
        }
        if changes.next_if_eq(&byte).is_some() {
            for (lane, (dst, _, out)) in frames.iter_mut().enumerate() {
                for ch in 0..channels {
                    selected[lane][ch].select(dst, out, ch, byte * 8);
                }
            }
        }
        for k in 0..8 {
            for ch in 0..channels {
                // At least 24 bits after refill. Two decisions need the top
                // twelve bits each and consume at most eight each.
                if (k * channels + ch) % 2 == 0 {
                    vst1q_u32(valid.as_mut_ptr(), left);
                    let mut words = [0; LANES];
                    for lane in 0..LANES {
                        let data = &frames[lane].0.padded;
                        let pos = next[lane].min(data.len() - 4);
                        words[lane] = u32::from_be_bytes(*data[pos..].first_chunk().unwrap());
                        next[lane] = pos + ((31 - valid[lane]) >> 3) as usize;
                    }
                    let shifts = vnegq_s32(vreinterpretq_s32_u32(left));
                    v = vorrq_u32(v, vshlq_u32(vld1q_u32(words.as_ptr()), shifts));
                    left = vorrq_u32(left, vdupq_n_u32(24));
                }
                let mut p = [0; LANES];
                for lane in 0..LANES {
                    p[lane] = selected[lane][ch].predict(frames[lane].0, ch, byte * 8 + k);
                }
                // Ac::bit, with unsigned comparisons and per-lane normalisation.
                let top = vorrq_u32(vshrq_n_u32::<28>(a), vandq_u32(vshrq_n_u32::<27>(a), vdupq_n_u32(1)));
                let ap = vmulq_u32(top, vld1q_u32(p.as_ptr()));
                let h = vsubq_u32(a, ap);
                let one = vcltq_u32(v, h);
                a = vbslq_u32(one, h, ap);
                v = vbslq_u32(one, v, vsubq_u32(v, h));
                let shift = vclzq_u32(a);
                a = vshlq_u32(a, vreinterpretq_s32_u32(shift));
                v = vshlq_u32(v, vreinterpretq_s32_u32(shift));
                left = vsubq_u32(left, shift);
                let mut bits = [0; LANES];
                vst1q_u32(bits.as_mut_ptr(), one);
                for (lane, (dst, _, out)) in frames.iter_mut().enumerate() {
                    dst.work.near[ch] ^= bits[lane] & 1;
                    if k == 7 {
                        out[byte * channels + ch] = dst.work.near[ch] as u8;
                    }
                }
            }
        }
    }
}
