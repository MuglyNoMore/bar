//! Applying predictions in assembly, one predictor after the other, for the cores that `wave`'s vectors don't
//! suit. The arithmetic is that of `predict`, which follows WavPack 5.9.0 (see COPYING.WavPack).
//!
//! All samples are there from the start, so only the weights wait for the frame before. As in `small`, the sample
//! goes into the multiplication, shifted up by 10 and with the rounding, and a shift gives the residual. The delta
//! with the prediction's sign, or 0 for a prediction of 0, is ready by then: the residual's sign turns it round.
use super::super::{predict::Pass, wave::reach};
use crate::flac::{core_lately, Core};
use std::arch::naked_asm;

#[repr(C)]
pub(super) struct State {
    delta: i32,
    weights: [i32; 2],
    /// How many bytes back a delay goes.
    back: u32,
}
type Run = unsafe extern "C" fn(*const [i32; 2], *const [i32; 2], *mut [i32; 2], *mut State);

/// Predicts the frames of `data` from the ninth on, as many as are even, and says up to where. The residuals
/// go to `out` or, where that is empty, nowhere. Only the weights are left as they are to be.
pub(crate) fn ahead(pass: &mut Pass, data: &[[i32; 2]], out: &mut [[i32; 2]], n: usize) -> usize {
    const HEAD: usize = 8;
    const NOWHERE: usize = 512;
    let done = HEAD + data.len().saturating_sub(HEAD) / 2 * 2;
    if done == HEAD || !super::neon() {
        return HEAD;
    }
    let term = pass.term();
    macro_rules! pick {
        ($at:ident) => {
            match (term, n) {
                (17, 2) => $at::twice_2,
                (18, 2) => $at::thrice_2,
                (-1, _) => $at::right_2,
                (-2, _) => $at::left_2,
                (-3, _) => $at::crossed_2,
                (_, 2) => $at::far_2,
                (17, _) => $at::twice_1,
                (18, _) => $at::thrice_1,
                _ => $at::far_1,
            }
        };
    }
    let run: Run = if core_lately() == Core::A510 { pick!(a510) } else { pick!(self) };
    let mut s = State { delta: pass.delta(), weights: pass.weights(), back: 8 * reach(term) as u32 };
    let base = data.as_ptr();
    if out.is_empty() {
        let mut nowhere = [[0; 2]; NOWHERE];
        for from in (HEAD..done).step_by(NOWHERE) {
            // SAFETY: as below, and no more are done than there is room for.
            unsafe { run(base.add(from), base.add(done.min(from + NOWHERE)), nowhere.as_mut_ptr(), &mut s) };
        }
    } else {
        assert!(out.len() >= data.len());
        // SAFETY: that many frames are there, an even number, and eight before them.
        unsafe { run(base.add(HEAD), base.add(done), out.as_mut_ptr().add(HEAD), &mut s) };
    }
    for c in 0..n {
        pass.set_weight(c, s.weights[c]);
    }
    done
}

/// A function that applies a prediction, two frames at a time. x0 is the frame, x1 the end, x2 where the residuals
/// go, w4 and w5 the weights, w6 the delta, x7 the rounding, w8 and w9 the last samples, w10 and w11 those before
/// them, x12 the frame that a delay goes back to, w13 and w14 the weights' limits.
macro_rules! ahead {
    ($name:ident: $($line:literal)*) => {
        #[unsafe(naked)]
        pub(super) unsafe extern "C" fn $name(from: *const [i32; 2], to: *const [i32; 2], out: *mut [i32; 2], s: *mut State) {
            naked_asm!(
                "stp x19, x20, [sp, #-32]!",
                "stp x21, x22, [sp, #16]",
                "ldp w4, w5, [x3, #4]",
                "ldr w12, [x3, #12]",
                "ldr w6, [x3]",
                "mov w7, #511",
                "ldp w8, w9, [x0, #-8]",
                "ldp w10, w11, [x0, #-16]",
                "sub x12, x0, x12",
                "mov w13, #1024",
                "mov w14, #-1024",
                ".p2align 5",
                "2:",
                $($line,)*
                "add x0, x0, #16",
                "add x2, x2, #16",
                "cmp x0, x1",
                "b.lo 2b",
                "stp w4, w5, [x3, #4]",
                "ldp x21, x22, [sp, #16]",
                "ldp x19, x20, [sp], #32",
                "ret",
            )
        }
    };
}

mod a510;

// The order of the instructions was found by a program (tools/order), by the times they take on a Cortex-A55.
ahead! { twice_2:
    "sub w16, w9, w11"
    "sub w15, w8, w10"
    "adds w15, w15, w8"
    "ldp w10, w11, [x0, #0]"
    "cneg w17, w6, mi"
    "csel w17, w17, wzr, ne"
    "adds w16, w16, w9"
    "add x20, x7, x10, lsl #10"
    "cneg w19, w6, mi"
    "add x21, x7, x11, lsl #10"
    "csel w19, w19, wzr, ne"
    "smsubl x20, w15, w4, x20"
    "sub w22, w10, w8"
    "smsubl x21, w16, w5, x21"
    "sub w13, w11, w9"
    "ldp w8, w9, [x0, #8]"
    "lsr x14, x20, #10"
    "cmp w14, #0"
    "cneg w17, w17, lt"
    "add x15, x7, x8, lsl #10"
    "lsr x12, x21, #10"
    "csel w17, w17, wzr, ne"
    "cmp w12, #0"
    "cneg w19, w19, lt"
    "add x16, x7, x9, lsl #10"
    "csel w19, w19, wzr, ne"
    "add w4, w4, w17"
    "adds w22, w22, w10"
    "add w5, w5, w19"
    "cneg w20, w6, mi"
    "smsubl x15, w22, w4, x15"
    "csel w20, w20, wzr, ne"
    "adds w13, w13, w11"
    "cneg w21, w6, mi"
    "smsubl x16, w13, w5, x16"
    "csel w21, w21, wzr, ne"
    "lsr x17, x15, #10"
    "stp w14, w12, [x2, #0]"
    "cmp w17, #0"
    "lsr x19, x16, #10"
    "cneg w20, w20, lt"
    "csel w20, w20, wzr, ne"
    "cmp w19, #0"
    "cneg w21, w21, lt"
    "add w4, w4, w20"
    "csel w21, w21, wzr, ne"
    "stp w17, w19, [x2, #8]"
    "add w5, w5, w21"
}
ahead! { thrice_2:
    "add w15, w8, w8, lsl #1"
    "add w16, w9, w9, lsl #1"
    "sub w15, w15, w10"
    "sub w16, w16, w11"
    "ldp w10, w11, [x0, #0]"
    "asr w16, w16, #1"
    "asr w15, w15, #1"
    "add x20, x7, x11, lsl #10"
    "cmp w15, #0"
    "add x17, x7, x10, lsl #10"
    "cneg w19, w6, mi"
    "csel w19, w19, wzr, ne"
    "smsubl x20, w16, w5, x20"
    "cmp w16, #0"
    "smsubl x17, w15, w4, x17"
    "cneg w21, w6, mi"
    "add w22, w11, w11, lsl #1"
    "add w13, w10, w10, lsl #1"
    "lsr x14, x20, #10"
    "sub w13, w13, w8"
    "lsr x12, x17, #10"
    "csel w21, w21, wzr, ne"
    "sub w22, w22, w9"
    "ldp w8, w9, [x0, #8]"
    "cmp w12, #0"
    "asr w22, w22, #1"
    "asr w13, w13, #1"
    "cneg w19, w19, lt"
    "csel w19, w19, wzr, ne"
    "cmp w14, #0"
    "cneg w21, w21, lt"
    "add x16, x7, x9, lsl #10"
    "add x15, x7, x8, lsl #10"
    "csel w21, w21, wzr, ne"
    "cmp w13, #0"
    "add w4, w4, w19"
    "smsubl x15, w13, w4, x15"
    "cneg w20, w6, mi"
    "add w5, w5, w21"
    "csel w20, w20, wzr, ne"
    "cmp w22, #0"
    "smsubl x16, w22, w5, x16"
    "cneg w17, w6, mi"
    "lsr x19, x15, #10"
    "csel w17, w17, wzr, ne"
    "cmp w19, #0"
    "lsr x13, x16, #10"
    "cneg w20, w20, lt"
    "csel w20, w20, wzr, ne"
    "cmp w13, #0"
    "stp w19, w13, [x2, #8]"
    "cneg w17, w17, lt"
    "stp w12, w14, [x2, #0]"
    "csel w17, w17, wzr, ne"
    "add w4, w4, w20"
    "add w5, w5, w17"
}
ahead! { far_2:
    "ldp w15, w16, [x0, #0]"
    "ldp w17, w19, [x12, #8]"
    "ldp w20, w21, [x12, #0]"
    "add x14, x7, x15, lsl #10"
    "add x8, x7, x16, lsl #10"
    "ldp w22, w13, [x0, #8]"
    "smsubl x14, w20, w4, x14"
    "cmp w20, #0"
    "smsubl x8, w21, w5, x8"
    "cneg w9, w6, mi"
    "add x10, x7, x13, lsl #10"
    "csel w9, w9, wzr, ne"
    "lsr x11, x14, #10"
    "cmp w21, #0"
    "lsr x16, x8, #10"
    "cneg w15, w6, mi"
    "csel w15, w15, wzr, ne"
    "cmp w11, #0"
    "cneg w9, w9, lt"
    "add x20, x7, x22, lsl #10"
    "csel w9, w9, wzr, ne"
    "cmp w16, #0"
    "cneg w15, w15, lt"
    "add w4, w4, w9"
    "csel w15, w15, wzr, ne"
    "cmp w17, #0"
    "smsubl x20, w17, w4, x20"
    "add w5, w5, w15"
    "cneg w13, w6, mi"
    "csel w13, w13, wzr, ne"
    "cmp w19, #0"
    "cneg w21, w6, mi"
    "smsubl x10, w19, w5, x10"
    "stp w11, w16, [x2, #0]"
    "lsr x14, x20, #10"
    "csel w21, w21, wzr, ne"
    "cmp w14, #0"
    "lsr x8, x10, #10"
    "cneg w13, w13, lt"
    "csel w13, w13, wzr, ne"
    "cmp w8, #0"
    "cneg w21, w21, lt"
    "add w4, w4, w13"
    "csel w21, w21, wzr, ne"
    "stp w14, w8, [x2, #8]"
    "add w5, w5, w21"
    "add x12, x12, #16"
}
ahead! { right_2:
    "ldp w10, w11, [x0, #0]"
    "cmp w9, #0"
    "cneg w15, w6, mi"
    "csel w15, w15, wzr, ne"
    "add x16, x7, x10, lsl #10"
    "cmp w10, #0"
    "smsubl x16, w9, w4, x16"
    "cneg w17, w6, mi"
    "csel w17, w17, wzr, ne"
    "add x19, x7, x11, lsl #10"
    "ldp w8, w9, [x0, #8]"
    "smsubl x19, w10, w5, x19"
    "lsr x20, x16, #10"
    "cmp w20, #0"
    "cneg w15, w15, lt"
    "csel w15, w15, wzr, ne"
    "add x22, x7, x8, lsl #10"
    "add w4, w4, w15"
    "lsr x21, x19, #10"
    "cmp w4, #1024"
    "stp w20, w21, [x2, #0]"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "csel w4, w4, w14, gt"
    "cmp w21, #0"
    "cneg w17, w17, lt"
    "csel w17, w17, wzr, ne"
    "smsubl x22, w11, w4, x22"
    "add w5, w5, w17"
    "cmp w5, #1024"
    "csel w5, w5, w13, lt"
    "cmn w5, #1024"
    "lsr x12, x22, #10"
    "csel w5, w5, w14, gt"
    "cmp w11, #0"
    "cneg w16, w6, mi"
    "csel w16, w16, wzr, ne"
    "cmp w8, #0"
    "cneg w19, w6, mi"
    "csel w19, w19, wzr, ne"
    "cmp w12, #0"
    "cneg w16, w16, lt"
    "add x15, x7, x9, lsl #10"
    "csel w16, w16, wzr, ne"
    "smsubl x15, w8, w5, x15"
    "add w4, w4, w16"
    "cmp w4, #1024"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "lsr x20, x15, #10"
    "csel w4, w4, w14, gt"
    "cmp w20, #0"
    "cneg w19, w19, lt"
    "csel w19, w19, wzr, ne"
    "stp w12, w20, [x2, #8]"
    "add w5, w5, w19"
    "cmp w5, #1024"
    "csel w5, w5, w13, lt"
    "cmn w5, #1024"
    "csel w5, w5, w14, gt"
}
ahead! { left_2:
    "ldp w10, w11, [x0, #0]"
    "cmp w11, #0"
    "cneg w15, w6, mi"
    "add x16, x7, x10, lsl #10"
    "csel w15, w15, wzr, ne"
    "smsubl x16, w11, w4, x16"
    "cmp w8, #0"
    "cneg w17, w6, mi"
    "lsr x19, x16, #10"
    "csel w17, w17, wzr, ne"
    "add x20, x7, x11, lsl #10"
    "cmp w19, #0"
    "cneg w15, w15, lt"
    "smsubl x20, w8, w5, x20"
    "csel w15, w15, wzr, ne"
    "ldp w8, w9, [x0, #8]"
    "add w4, w4, w15"
    "cmp w4, #1024"
    "lsr x21, x20, #10"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "stp w19, w21, [x2, #0]"
    "csel w4, w4, w14, gt"
    "cmp w21, #0"
    "cneg w17, w17, lt"
    "csel w17, w17, wzr, ne"
    "add x22, x7, x8, lsl #10"
    "add w5, w5, w17"
    "cmp w5, #1024"
    "smsubl x22, w9, w4, x22"
    "csel w5, w5, w13, lt"
    "cmn w5, #1024"
    "csel w5, w5, w14, gt"
    "cmp w9, #0"
    "cneg w12, w6, mi"
    "lsr x16, x22, #10"
    "csel w12, w12, wzr, ne"
    "cmp w10, #0"
    "cneg w15, w6, mi"
    "csel w15, w15, wzr, ne"
    "cmp w16, #0"
    "cneg w12, w12, lt"
    "add x20, x7, x9, lsl #10"
    "csel w12, w12, wzr, ne"
    "smsubl x20, w10, w5, x20"
    "add w4, w4, w12"
    "cmp w4, #1024"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "lsr x19, x20, #10"
    "csel w4, w4, w14, gt"
    "cmp w19, #0"
    "cneg w15, w15, lt"
    "stp w16, w19, [x2, #8]"
    "csel w15, w15, wzr, ne"
    "add w5, w5, w15"
    "cmp w5, #1024"
    "csel w5, w5, w13, lt"
    "cmn w5, #1024"
    "csel w5, w5, w14, gt"
}
ahead! { crossed_2:
    "ldp w10, w11, [x0, #0]"
    "cmp w9, #0"
    "cneg w15, w6, mi"
    "csel w15, w15, wzr, ne"
    "add x17, x7, x10, lsl #10"
    "smsubl x17, w9, w4, x17"
    "cmp w8, #0"
    "cneg w16, w6, mi"
    "lsr x19, x17, #10"
    "csel w16, w16, wzr, ne"
    "cmp w19, #0"
    "add x20, x7, x11, lsl #10"
    "cneg w15, w15, lt"
    "smsubl x20, w8, w5, x20"
    "csel w15, w15, wzr, ne"
    "ldp w8, w9, [x0, #8]"
    "add w4, w4, w15"
    "cmp w4, #1024"
    "lsr x21, x20, #10"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "stp w19, w21, [x2, #0]"
    "csel w4, w4, w14, gt"
    "cmp w21, #0"
    "cneg w16, w16, lt"
    "add x22, x7, x8, lsl #10"
    "csel w16, w16, wzr, ne"
    "smsubl x22, w11, w4, x22"
    "add x15, x7, x9, lsl #10"
    "add w5, w5, w16"
    "cmp w5, #1024"
    "csel w5, w5, w13, lt"
    "lsr x12, x22, #10"
    "cmn w5, #1024"
    "csel w5, w5, w14, gt"
    "cmp w11, #0"
    "cneg w17, w6, mi"
    "csel w17, w17, wzr, ne"
    "cmp w10, #0"
    "cneg w20, w6, mi"
    "smsubl x15, w10, w5, x15"
    "csel w20, w20, wzr, ne"
    "cmp w12, #0"
    "cneg w17, w17, lt"
    "csel w17, w17, wzr, ne"
    "lsr x19, x15, #10"
    "add w4, w4, w17"
    "cmp w4, #1024"
    "stp w12, w19, [x2, #8]"
    "csel w4, w4, w13, lt"
    "cmn w4, #1024"
    "csel w4, w4, w14, gt"
    "cmp w19, #0"
    "cneg w20, w20, lt"
    "csel w20, w20, wzr, ne"
    "add w5, w5, w20"
    "cmp w5, #1024"
    "csel w5, w5, w13, lt"
    "cmn w5, #1024"
    "csel w5, w5, w14, gt"
}
ahead! { twice_1:
    "sub w15, w8, w10"
    "ldr w10, [x0, #0]"
    "adds w15, w15, w8"
    "cneg w16, w6, mi"
    "sub w19, w10, w8"
    "csel w16, w16, wzr, ne"
    "add x17, x7, x10, lsl #10"
    "ldr w8, [x0, #8]"
    "smsubl x17, w15, w4, x17"
    "lsr x20, x17, #10"
    "cmp w20, #0"
    "str w20, [x2, #0]"
    "cneg w16, w16, lt"
    "add x21, x7, x8, lsl #10"
    "csel w16, w16, wzr, ne"
    "add w4, w4, w16"
    "adds w19, w19, w10"
    "cneg w22, w6, mi"
    "csel w22, w22, wzr, ne"
    "smsubl x21, w19, w4, x21"
    "lsr x13, x21, #10"
    "cmp w13, #0"
    "str w13, [x2, #8]"
    "cneg w22, w22, lt"
    "csel w22, w22, wzr, ne"
    "add w4, w4, w22"
}
ahead! { thrice_1:
    "add w15, w8, w8, lsl #1"
    "sub w15, w15, w10"
    "ldr w10, [x0, #0]"
    "asr w15, w15, #1"
    "add x16, x7, x10, lsl #10"
    "cmp w15, #0"
    "add w17, w10, w10, lsl #1"
    "sub w17, w17, w8"
    "smsubl x16, w15, w4, x16"
    "cneg w19, w6, mi"
    "ldr w8, [x0, #8]"
    "lsr x20, x16, #10"
    "csel w19, w19, wzr, ne"
    "cmp w20, #0"
    "asr w17, w17, #1"
    "add x21, x7, x8, lsl #10"
    "cneg w19, w19, lt"
    "csel w19, w19, wzr, ne"
    "add w4, w4, w19"
    "smsubl x21, w17, w4, x21"
    "str w20, [x2, #0]"
    "cmp w17, #0"
    "cneg w22, w6, mi"
    "lsr x13, x21, #10"
    "csel w22, w22, wzr, ne"
    "cmp w13, #0"
    "str w13, [x2, #8]"
    "cneg w22, w22, lt"
    "csel w22, w22, wzr, ne"
    "add w4, w4, w22"
}
ahead! { far_1:
    "ldr w15, [x0, #0]"
    "ldr w16, [x12, #0]"
    "cmp w16, #0"
    "add x20, x7, x15, lsl #10"
    "ldr w17, [x0, #8]"
    "smsubl x20, w16, w4, x20"
    "cneg w21, w6, mi"
    "csel w21, w21, wzr, ne"
    "add x22, x7, x17, lsl #10"
    "lsr x13, x20, #10"
    "ldr w19, [x12, #8]"
    "str w13, [x2, #0]"
    "cmp w13, #0"
    "cneg w21, w21, lt"
    "csel w21, w21, wzr, ne"
    "cmp w19, #0"
    "cneg w14, w6, mi"
    "add w4, w4, w21"
    "smsubl x22, w19, w4, x22"
    "csel w14, w14, wzr, ne"
    "lsr x8, x22, #10"
    "cmp w8, #0"
    "str w8, [x2, #8]"
    "cneg w14, w14, lt"
    "csel w14, w14, wzr, ne"
    "add w4, w4, w14"
    "add x12, x12, #16"
}
