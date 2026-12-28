//! Residuals of 24-bit samples with SVE's multiplications of four times 16 bits into sums of 64, where the
//! processor has it: an A510, A715 or X3 does at least half as many of them a cycle as of the `f64` ones, which do a quarter of the
//! work. Eight samples at a time, as a sum takes four cycles to be ready for the next addition.

use super::super::lpc::{self, FormState, SignalForms, MAX_LPC_ORDER};
use std::arch::{aarch64::*, asm};

/// Rows of four coefficients.
const MOST: usize = 3;
/// Zeros before the first sample, which only coefficients of 0 are for.
const BEFORE: usize = 4 * MOST;

pub(super) fn wanted(order: u32) -> bool {
    order as usize <= 4 * MOST && std::arch::is_aarch64_feature_detected!("sve")
}

/// [`lpc::compute_residual_from_qlp_coefficients_wide`]. False if the numbers are too large for it.
#[allow(clippy::too_many_arguments)]
pub(super) fn residual(
    signal: &[i32],
    at: usize,
    data_len: u32,
    c: &[i32; MAX_LPC_ORDER],
    order: u32,
    shift: i32,
    out: &mut [i32],
    forms: &mut SignalForms,
) -> bool {
    let (reach, n) = (order as usize, data_len as usize);
    let end = at + n;
    assert!((1..=4 * MOST).contains(&reach) && reach <= at && end <= signal.len() && n <= out.len() && (0..64).contains(&shift));
    let mut rows = [[0i16; 4]; MOST];
    for (j, &c) in c[..reach].iter().enumerate() {
        let Ok(c) = i16::try_from(c) else { return false };
        rows[j / 4][3 - j % 4] = c;
    }
    if forms.len != end {
        forms.reset();
        forms.len = end;
    }
    if forms.split == FormState::NotMade {
        make_fours(&signal[..end], forms);
    }
    if forms.split != FormState::Made {
        return false;
    }
    // The first alone where it is an odd one, so that the vectors are aligned.
    let first = at % 2;
    let whole = n.saturating_sub(first) / 8 * 8;
    let mut plain = |from: usize, n: usize| {
        lpc::compute_residual_from_qlp_coefficients_wide_inline(signal, at + from, n as u32, c, order, shift, &mut out[from..from + n]);
    };
    if whole == 0 {
        plain(0, n);
        return true;
    }
    plain(0, first);
    plain(first + whole, n - first - whole);
    let run = match reach.div_ceil(4) {
        1 => one,
        2 => two,
        _ => three,
    };
    let from = 2 * (BEFORE + at + first);
    let (low, high) = (&forms.pairs_low[from - 2 * BEFORE..][..2 * (BEFORE + whole)], &forms.pairs_high[from - 2 * BEFORE..][..2 * (BEFORE + whole)]);
    let (data, out) = (&signal[at + first..][..whole], &mut out[first..][..whole]);
    // SAFETY: it reads up to `BEFORE` samples' fours before the first and those of `whole`, as many of `data`, and
    // writes as many of `out`: a multiple of 8, not 0. `wanted` and the test look for SVE.
    unsafe {
        let start = 2 * BEFORE;
        run(low.as_ptr().add(start).cast(), high.as_ptr().add(start).cast(), data.as_ptr(), out.as_mut_ptr(), whole, &rows, -i64::from(shift));
    }
    true
}

/// Each sample's lower 16 bits, taken as a signed number, in `pairs_low` and what that leaves above in `pairs_high`:
/// for each sample, `BEFORE` zeros first, it and the three after it, so that a vector has two samples' fours.
fn make_fours(signal: &[i32], forms: &mut SignalForms) {
    let most = signal.iter().fold(i32::MIN, |most, &x| most.max(x));
    if most >= i32::MAX - (1 << 15) {
        forms.split = FormState::Impossible;
        return;
    }
    let len = 2 * (BEFORE + signal.len());
    for fours in [&mut forms.pairs_low, &mut forms.pairs_high] {
        fours.clear();
        fours.resize(len, 0);
    }
    let mut last = [0i32; 8];
    let (mut low, mut high) = (forms.pairs_low.chunks_exact_mut(8), forms.pairs_high.chunks_exact_mut(8));
    let mut put = |x: &[i32; 8]| {
        let (Some(low), Some(high)) = (low.next(), high.next()) else { return };
        // SAFETY: eight are read, and each pair of stores fills eight of 32 bits.
        unsafe {
            let (a, b) = (vld1q_s32(x.as_ptr()), vld1q_s32(x[4..].as_ptr()));
            let l = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
            let h = vrshrn_high_n_s32::<16>(vrshrn_n_s32::<16>(a), b);
            for (v, to) in [(l, low), (h, high)] {
                let v = vreinterpretq_s64_s16(v);
                let by = |n: int64x2_t| vreinterpretq_s32_s64(n);
                let one = vreinterpretq_s64_s16(vextq_s16::<1>(vreinterpretq_s16_s64(v), vreinterpretq_s16_s64(v)));
                let two = vreinterpretq_s64_s16(vextq_s16::<2>(vreinterpretq_s16_s64(v), vreinterpretq_s16_s64(v)));
                let three = vreinterpretq_s64_s16(vextq_s16::<3>(vreinterpretq_s16_s64(v), vreinterpretq_s16_s64(v)));
                vst1q_s32(to.as_mut_ptr(), by(vzip1q_s64(v, one)));
                vst1q_s32(to[4..].as_mut_ptr(), by(vzip1q_s64(two, three)));
            }
        }
    };
    // Four samples' fours take seven samples.
    let sample = |i: usize| if i < BEFORE { 0 } else { signal.get(i - BEFORE).copied().unwrap_or(0) };
    let mut i = 0;
    while i < BEFORE + signal.len() {
        match i.checked_sub(BEFORE).and_then(|at| signal.get(at..at + 8)) {
            Some(x) => put(x.try_into().unwrap()),
            None => {
                for (k, x) in last.iter_mut().enumerate() {
                    *x = sample(i + k);
                }
                put(&last);
            }
        }
        i += 4;
    }
    drop(put);
    // What is over when the number of samples is no multiple of four.
    let done = (BEFORE + signal.len()) / 4 * 4;
    for i in done..BEFORE + signal.len() {
        let four = |f: fn(i32) -> i16| -> [i32; 2] {
            let v: [i16; 4] = std::array::from_fn(|k| f(sample(i + k)));
            [i32::from(v[0] as u16) | i32::from(v[1]) << 16, i32::from(v[2] as u16) | i32::from(v[3]) << 16]
        };
        forms.pairs_low[2 * i..2 * i + 2].copy_from_slice(&four(|x| x as i16));
        forms.pairs_high[2 * i..2 * i + 2].copy_from_slice(&four(|x| (x.wrapping_add(1 << 15) >> 16) as i16));
    }
    forms.split = FormState::Made;
}

/// A function for a number of rows: `$row` says where each row's samples are, before those to be predicted.
macro_rules! rows {
    ($name:ident: $($c:literal $($place:literal)*),*) => {
        unsafe fn $name(low: *const i16, high: *const i16, data: *const i32, out: *mut i32, n: usize, rows: *const [[i16; 4]; MOST], shift: i64) {
            asm!(
                ".arch_extension sve",
                "ld1r {{v24.2d}}, [{c}], #8", "ld1r {{v25.2d}}, [{c}], #8", "ld1r {{v26.2d}}, [{c}]",
                "dup v27.2d, {shift}",
                ".p2align 5",
                "2:",
                "movi v16.2d, #0", "movi v17.2d, #0", "movi v18.2d, #0", "movi v19.2d, #0",
                "movi v20.2d, #0", "movi v21.2d, #0", "movi v22.2d, #0", "movi v23.2d, #0",
                $(rows!(@row $c $($place)*),)*
                "subs {n}, {n}, #8",
                "shl v16.2d, v16.2d, #16", "shl v17.2d, v17.2d, #16", "shl v18.2d, v18.2d, #16", "shl v19.2d, v19.2d, #16",
                "ldp q0, q1, [{data}], #32",
                "add v16.2d, v16.2d, v20.2d", "add v17.2d, v17.2d, v21.2d", "add v18.2d, v18.2d, v22.2d", "add v19.2d, v19.2d, v23.2d",
                "sshl v16.2d, v16.2d, v27.2d", "sshl v17.2d, v17.2d, v27.2d", "sshl v18.2d, v18.2d, v27.2d", "sshl v19.2d, v19.2d, v27.2d",
                "add {low}, {low}, #64", "add {high}, {high}, #64",
                "uzp1 v16.4s, v16.4s, v17.4s", "uzp1 v18.4s, v18.4s, v19.4s",
                "sub v0.4s, v0.4s, v16.4s", "sub v1.4s, v1.4s, v18.4s",
                "stp q0, q1, [{out}], #32",
                "b.ne 2b",
                low = inout(reg) low => _, high = inout(reg) high => _, data = inout(reg) data => _, out = inout(reg) out => _, n = inout(reg) n => _,
                c = inout(reg) rows => _, shift = in(reg) shift,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, options(nostack),
            )
        }
    };
    (@row $c:literal $a:literal $b:literal) => {
        concat!(
            "ldp q0, q1, [{high}, #-", $a, "]\n ldp q2, q3, [{high}, #-", $b, "]\n",
            "sdot z16.d, z0.h, z", $c, ".h\n sdot z17.d, z1.h, z", $c, ".h\n",
            "ldp q4, q5, [{low}, #-", $a, "]\n",
            "sdot z18.d, z2.h, z", $c, ".h\n sdot z19.d, z3.h, z", $c, ".h\n",
            "ldp q6, q7, [{low}, #-", $b, "]\n",
            "sdot z20.d, z4.h, z", $c, ".h\n sdot z21.d, z5.h, z", $c, ".h\n",
            "sdot z22.d, z6.h, z", $c, ".h\n sdot z23.d, z7.h, z", $c, ".h\n",
        )
    };
}
// Four samples are 32 bytes further back, and the four sums after the first four as many further on.
rows! { one: "24" "32" "0" }
rows! { two: "24" "32" "0", "25" "64" "32" }
rows! { three: "24" "32" "0", "25" "64" "32", "26" "96" "64" }
