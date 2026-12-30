//! `Entropy::write` for Intel's processors. Written for barfoo.
//!
//! Every step of a sample waits for the one before it, some 45 cycles long from its class to its bits, and
//! a processor looks only so far ahead. So the loops here work on two frames at once: on the medians
//! and the classes of one, and on the words of the frame before it. The order of their instructions is the
//! best of thousands that ran on a Broadwell.
use super::super::words::{Entropy, Medians, Put, CODES, MOST};
use std::arch::{asm, x86_64::*};
use std::mem::offset_of;

/// # Safety
/// Only with `avx2()`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(in super::super) unsafe fn write<const N: usize>(e: &mut Entropy, frames: &[[i32; 2]]) -> Vec<u8> {
    e.write::<N, Pipeline<N>>(frames)
}
/// The medians of `N` channels, one in each half. Made only by `write`.
#[derive(Clone, Copy)]
struct Pipeline<const N: usize>(__m256i);
impl<const N: usize> Medians for Pipeline<N> {
    #[inline(always)]
    fn new([l, r]: [[u32; 3]; 2]) -> Self {
        // SAFETY: only used where there is AVX2, here and below.
        Self(unsafe { _mm256_loadu_si256([l[0], l[1], l[2], 0, r[0], r[1], r[2], 0].as_ptr().cast()) })
    }
    #[inline(always)]
    fn get(self) -> [[u32; 3]; 2] {
        let mut m = [0u32; 8];
        unsafe { _mm256_storeu_si256(m.as_mut_ptr().cast(), self.0) };
        [[m[0], m[1], m[2]], [m[4], m[5], m[6]]]
    }
    #[inline(always)]
    fn write(&mut self, frames: &[[i32; 2]], p: &mut Put, bytes: &mut [u8]) -> usize {
        // SAFETY: only used where there is AVX2.
        unsafe { if N == 2 { two(&mut self.0, frames, p, bytes) } else { one(&mut self.0, frames, p, bytes) } }
    }
}

/// What the loops calculate with.
#[repr(C, align(32))]
struct Table {
    /// The first medians' bits of which one must be set for there to be no run of zeros: with two channels it may
    /// begin with the second sample, and the first one can take 2 off its median before that.
    loud: [i32; 8],
    loud_one: [i32; 8],
    /// The first sample to the first four lanes, the second to the others.
    spread: [i32; 8],
    number: [i32; 8],
    /// How the medians move: see `MOVES`.
    up: [i32; 8],
    down: [i32; 8],
    by: [i32; 8],
    /// From here on a sample has 64 bits.
    one: [i32; 4],
    two: [i32; 4],
    bias: [i32; 4],
    lower: [i32; 4],
    /// What the highest value of a class may be, so that a float holds it.
    large: [i32; 4],
    /// A frame for the medians' part to work on while the last one's words are written.
    nothing: [[i32; 2]; 2],
    /// By the state times 16 (or 4) and the classes: where the two samples' values begin after their unary
    /// codes, those, and at `next` the state after them times 64 (or 16), as an index here.
    codes: [[u64; 4]; 80],
    codes_one: [[u64; 4]; 20],
    next: [u32; 80],
    next_one: [u32; 20],
    /// By the comparisons' signs, a channel's in each half byte: the lanes of the two classes' parts and of their
    /// highest values, with zeros between them. `vpermd` ignores the higher bits: the second has the classes.
    pick: [[u32; 8]; 256],
    /// The same as bytes for one, and its class.
    pick_one: [[u32; 8]; 16],
    class: [u32; 16],
}
static TABLE: Table = {
    let mut t = Table {
        loud: [-4, 0, 0, 0, -2, 0, 0, 0],
        loud_one: [-2, 0, 0, 0, 0, 0, 0, 0],
        spread: [0x0302_0100, 0x0302_0100, 0x0302_0100, 0x0302_0100, 0x0706_0504, 0x0706_0504, 0x0706_0504, 0x0706_0504],
        number: [0, 1, 2, 3, 0, 1, 2, 3],
        up: [128, 64, 32, 0, 128, 64, 32, 0],
        down: [126, 62, 30, 0, 126, 62, 30, 0],
        by: [7, 6, 5, 0, 7, 6, 5, 0],
        one: [1, 0, 1, 0],
        two: [2, 0, 2, 0],
        bias: [127, 0, 127, 0],
        lower: [-1, 0, -1, 0],
        large: [(1 << 24) - 1, 0, (1 << 24) - 1, 0],
        nothing: [[0; 2]; 2],
        codes: [[0; 4]; 80],
        codes_one: [[0; 4]; 20],
        next: [0; 80],
        next_one: [0; 20],
        pick: [[0; 8]; 256],
        pick_one: [[!0; 8]; 16],
        class: [0; 16],
    };
    let mut i = 0;
    while i < 80 {
        let c = CODES[i];
        t.codes[i] = [c[2] as u64, c[3] as u64, c[0] as u64, c[1] as u64];
        t.next[i] = c[4] as u32 * 4;
        if i % 4 == 0 {
            // The first sample's part. The second one's is without a code if this leaves it none.
            let class = i as u32 / 4 % 4;
            t.codes_one[i / 4] = [c[2] as u64, 0, c[0] as u64, 0];
            t.next_one[i / 4] = if c[3] == 0 { 0 } else { (class - (class != 0 && i >= 16) as u32 + 1) * 16 };
        }
        i += 1;
    }
    let mut i = 0;
    while i < 16 {
        let (a, b) = (i as u32 / 4, i as u32 % 4);
        t.pick[((14u8 << a & 15) | (14u8 << b & 15) << 4) as usize] = [a, i as u32 * 4, 4 + b, 0, highest(a), 3, 4 + highest(b), 3];
        if a == 0 {
            let signs = (14u8 << b & 15) as usize;
            t.pick_one[signs] = [bytes(b), !0, !0, !0, bytes(highest(b)), !0, !0, !0];
            t.class[signs] = b * 4;
        }
        i += 1;
    }
    t
};
/// Which median bounds a class.
const fn highest(class: u32) -> u32 {
    if class > 2 { 2 } else { class }
}
/// A lane as `vpshufb` has it.
const fn bytes(lane: u32) -> u32 {
    0x0302_0100 + lane * 0x0404_0404
}

/// `Medians::write`. The word `$lane` of a frame is held back. `apart` is for two words that are too long for one go.
macro_rules! writer {
    ($name:ident, $lane:literal, $scale:literal, $loud:ident, $codes:ident, $next:ident, $pick:ident,
     first: [$($first:literal,)*], both: [$($both:literal,)*], apart: [$($apart:literal,)*]) => {
        /// # Safety
        /// Only with `avx2()`.
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        unsafe fn $name(medians: &mut __m256i, frames: &[[i32; 2]], p: &mut Put, bytes: &mut [u8]) -> usize {
            if frames.is_empty() || p.ones > 6 {
                return 0;
            }
            // Two words are at most 75 bits here, and 8 bytes are stored.
            assert!(bytes.len() - p.at >= 10 * frames.len() + 8 && p.used < 8);
            let mut state = if p.unary == 0 { 0 } else { $scale * (1 + p.ones as u64 / 2) };
            let mut at = bytes.as_mut_ptr().add(p.at);
            let mut left = -(frames.len() as isize);
            let mut used = p.used as u64;
            let held = |x: u32| {
                let mut lanes = [0; 8];
                lanes[$lane] = x;
                _mm256_loadu_si256(lanes.as_ptr().cast())
            };
            let (mut body, mut len) = (held(p.body), held(p.len));
            // SAFETY: reads the frames there are, `nothing` once instead of the next one, and the tables within their
            // bounds: only the signs that `pick` has can come up, as the lowest values rise.
            asm!(
                "# {spread} {lower} {most} {class}",
                "vptest {m}, [{k} + {loud}]\n jz 5f",
                $($first,)*
                "jmp 3f",
                ".p2align 5",
                "2:",
                "vmovdqa {m}, {u}",
                $($both,)*
                "3:",
                // The next frame's medians count when it is to be written: not where a class is above 3.
                "vpcmpgtd {t:x}, {value:x}, {top:x}\n vpcmpgtd {v:x}, {top:x}, [{k} + {large}]\n vpor {t:x}, {t:x}, {v:x}",
                "vpmovmskb {c:e}, {t:x}\n test {c:e}, {c:e}\n jnz 5f",
                "vptest {u}, [{k} + {loud}]\n jz 4f",
                "inc {left}\n jnz 2b",
                "jmp 6f",
                // The last frame is this one. Once more, for its words.
                "4:\n inc {left}",
                "6:\n lea {c}, [{k} + {nothing} + 8]\n cmp {end}, {c}\n je 5f",
                "push {left}\n mov {end}, {c}\n mov {left}, -1\n jmp 2b",
                $($apart,)*
                "5:\n lea {c}, [{k} + {nothing} + 8]\n cmp {end}, {c}\n jne 9f\n pop {left}\n 9:",
                m = inout(ymm_reg) *medians,
                held = inout(ymm_reg) body,
                held_len = inout(ymm_reg) len,
                x = out(ymm_reg) _,
                max = out(ymm_reg) _,
                sign = out(ymm_reg) _,
                t = out(ymm_reg) _,
                u = out(ymm_reg) _,
                v = out(ymm_reg) _,
                value = out(ymm_reg) _,
                top = out(ymm_reg) _,
                minus = out(ymm_reg) _,
                p = out(ymm_reg) _,
                q = out(ymm_reg) _,
                s = out(ymm_reg) _,
                h = out(ymm_reg) _,
                k = in(reg) &TABLE,
                end = inout(reg) frames.as_ptr().add(frames.len()) => _,
                left = inout(reg) left,
                state = inout(reg) state,
                at = inout(reg) at,
                bits = inout(reg) p.bits,
                used = inout(reg) used,
                three = in(reg) 3u64,
                a = out(reg) _,
                b = out(reg) _,
                c = out(reg) _,
                w = out(reg) _,
                loud = const offset_of!(Table, $loud),
                spread = const offset_of!(Table, spread),
                number = const offset_of!(Table, number),
                up = const offset_of!(Table, up),
                down = const offset_of!(Table, down),
                by = const offset_of!(Table, by),
                one = const offset_of!(Table, one),
                two = const offset_of!(Table, two),
                bias = const offset_of!(Table, bias),
                lower = const offset_of!(Table, lower),
                large = const offset_of!(Table, large),
                nothing = const offset_of!(Table, nothing),
                codes = const offset_of!(Table, $codes),
                next = const offset_of!(Table, $next),
                pick = const offset_of!(Table, $pick),
                class = const offset_of!(Table, class),
                most = const MOST,
            );
            p.at = at.offset_from(bytes.as_ptr()) as usize;
            p.used = used as u32;
            p.unary = (state != 0) as u32;
            p.ones = (state as u32 / $scale).saturating_sub(1) * 2;
            p.body = _mm256_extract_epi32::<$lane>(body) as u32;
            p.len = _mm256_extract_epi32::<$lane>(len) as u32;
            (frames.len() as isize + left) as usize
        }
    };
}
writer! {
    two, 2, 64, loud, codes, next, pick,
    first: [
        "vpbroadcastq {x}, qword ptr [{end} + 8 * {left}]\n vpsrld {max}, {m}, 4\n vpaddd {u}, {m}, [{k} + {up}]\n vpsrad {sign}, {x}, 31",
        "vpslldq {t}, {max}, 4\n vpslldq {v}, {max}, 8\n vpxor {x}, {x}, {sign}\n vpshufb {x}, {x}, [{k} + {spread}]\n vpaddd {t}, {t}, {v}",
        "vpslldq {v}, {max}, 12\n vpsubd {x}, {x}, [{k} + {number}]\n vpsrlvd {u}, {u}, [{k} + {by}]\n vpaddd {t}, {t}, {v}\n vpaddd {v}, {m}, [{k} + {down}]",
        "vpsubd {x}, {x}, {t}\n vpsrlvd {v}, {v}, [{k} + {by}]\n vpaddd {t}, {u}, {u}\n vpaddd {v}, {v}, {v}\n vmovmskps {a:e}, {x}\n vpaddd {u}, {u}, {m}",
        "vpaddd {t}, {t}, {t}\n vpsubd {v}, {m}, {v}\n vpaddd {u}, {u}, {t}\n shl {a:e}, 2\n vpsrldq {t}, {x}, 4\n vblendvps {u}, {u}, {v}, {t}",
        "vblendvps {u}, {u}, {m}, {x}\n vmovdqa {t:x}, xmmword ptr [{k} + 8 * {a} + {pick}]\n vmovdqa {v:x}, xmmword ptr [{k} + 8 * {a} + {pick} + 16]",
        "mov {a:e}, dword ptr [{k} + 8 * {a} + {pick} + 4]\n vpunpckldq {minus:x}, {sign:x}, {sign:x}\n vpermd {value}, {t}, {x}\n vpermd {top}, {v}, {max}",
        "vpand {value:x}, {value:x}, [{k} + {lower}]",
    ],
    both: [
        "vpbroadcastq {x}, qword ptr [{end} + 8 * {left}]\n vpaddd {u}, {m}, [{k} + {up}]\n vpor {p:x}, {top:x}, [{k} + {one}]\n add {state:e}, {a:e}",
        "vcvtdq2ps {p:x}, {p:x}\n vpsrld {max}, {m}, 4\n vpsrld {s:x}, {p:x}, 23\n vpslldq {t}, {max}, 4\n vpslldq {v}, {max}, 8\n vpsrad {sign}, {x}, 31",
        "vmovdqa {q:x}, [{k} + {two}]\n vpxor {x}, {x}, {sign}\n vpshufb {x}, {x}, [{k} + {spread}]\n vpsubd {s:x}, {s:x}, [{k} + {bias}]",
        "vpaddd {t}, {t}, {v}\n vpslldq {v}, {max}, 12\n vpsubd {x}, {x}, [{k} + {number}]\n vpsllvq {p:x}, {q:x}, {s:x}\n vpsubd {p:x}, {p:x}, {top:x}",
        "vpsubd {p:x}, {p:x}, [{k} + {one}]\n vpcmpgtd {h:x}, {p:x}, {value:x}\n vpminsd {p:x}, {p:x}, {value:x}\n vpsrlvd {u}, {u}, [{k} + {by}]",
        "vpaddd {q:x}, {q:x}, {h:x}\n vpaddd {t}, {t}, {v}\n vpaddd {v}, {m}, [{k} + {down}]\n vpaddd {value:x}, {value:x}, {p:x}\n vpsubd {x}, {x}, {t}",
        "vpaddd {top:x}, {s:x}, {q:x}\n vpsrlvd {v}, {v}, [{k} + {by}]\n vpand {q:x}, {q:x}, {minus:x}\n vpaddd {v}, {v}, {v}\n vpaddd {t}, {u}, {u}",
        "vpaddd {u}, {u}, {m}\n vpand {p:x}, {value:x}, [{k} + {one}]\n vpaddd {t}, {t}, {t}\n vpor {q:x}, {q:x}, {p:x}\n vpsllvq {q:x}, {q:x}, {s:x}",
        "vmovmskps {a:e}, {x}\n vpaddd {u}, {u}, {t}\n vpsrld {value:x}, {value:x}, 1\n vpor {value:x}, {value:x}, {q:x}",
        "vpalignr {q:x}, {top:x}, {held_len:x}, 8\n vpsubd {v}, {m}, {v}\n vpalignr {p:x}, {value:x}, {held:x}, 8\n vmovdqa {held:x}, {value:x}",
        "vpsrldq {t}, {x}, 4\n vblendvps {u}, {u}, {v}, {t}\n vmovdqa {held_len:x}, {top:x}\n shl {a:e}, 2",
        "vmovdqa {t:x}, xmmword ptr [{k} + 8 * {a} + {pick}]\n vmovdqa {v:x}, xmmword ptr [{k} + 8 * {a} + {pick} + 16]",
        "vpsllvq {p:x}, {p:x}, [{k} + 8 * {state} + {codes}]\n vblendvps {u}, {u}, {m}, {x}\n vpaddd {q:x}, {q:x}, [{k} + 8 * {state} + {codes}]",
        "vpor {p:x}, {p:x}, [{k} + 8 * {state} + {codes} + 16]\n vpslldq {s:x}, {q:x}, 8\n mov {state:e}, dword ptr [{k} + {state} + {next}]",
        "vpsllvq {h:x}, {p:x}, {s:x}\n vpunpckhqdq {minus:x}, {h:x}, {h:x}\n vpermd {top}, {v}, {max}\n mov {a:e}, dword ptr [{k} + 8 * {a} + {pick} + 4]",
        "vpor {h:x}, {h:x}, {minus:x}\n vpermd {value}, {t}, {x}\n vpaddd {s:x}, {s:x}, {q:x}\n vpextrd {b:e}, {s:x}, 2\n vmovq {w}, {h:x}\n cmp {b:e}, {most}",
        "ja 7f\n 8:\n shlx {w}, {w}, {used}\n or {bits}, {w}\n add {used:e}, {b:e}\n shrx {c:e}, {used:e}, {three:e}\n vpunpckldq {minus:x}, {sign:x}, {sign:x}",
        "mov qword ptr [{at}], {bits}\n add {at}, {c}\n mov {c:e}, {used:e}\n vpand {value:x}, {value:x}, [{k} + {lower}]\n and {c:e}, 56\n and {used:e}, 7",
        "shrx {bits}, {bits}, {c}",
    ],
    apart: [
        "7:",
        "vmovq {w}, {p:x}\n vmovd {b:e}, {q:x}\n shlx {w}, {w}, {used}\n add {used:e}, {b:e}\n or {bits}, {w}\n shrx {c:e}, {used:e}, {three:e}",
        "mov qword ptr [{at}], {bits}\n add {at}, {c}\n mov {c:e}, {used:e}\n and {c:e}, 56\n and {used:e}, 7\n shrx {bits}, {bits}, {c}",
        "vpextrq {w}, {p:x}, 1\n vpextrd {b:e}, {q:x}, 2",
        "jmp 8b",
    ]
}
writer! {
    one, 0, 16, loud_one, codes_one, next_one, pick_one,
    first: [
        "vpbroadcastd {x:x}, dword ptr [{end} + 8 * {left}]\n vpsrld {max:x}, {m:x}, 4\n vpaddd {u:x}, {m:x}, [{k} + {up}]\n vpsrad {sign:x}, {x:x}, 31",
        "vpslldq {t:x}, {max:x}, 4\n vpslldq {v:x}, {max:x}, 8\n vpxor {x:x}, {x:x}, {sign:x}\n vpaddd {t:x}, {t:x}, {v:x}\n vpslldq {v:x}, {max:x}, 12",
        "vpsubd {x:x}, {x:x}, [{k} + {number}]\n vpsrlvd {u:x}, {u:x}, [{k} + {by}]\n vpaddd {t:x}, {t:x}, {v:x}\n vpaddd {v:x}, {m:x}, [{k} + {down}]",
        "vpsubd {x:x}, {x:x}, {t:x}\n vpsrlvd {v:x}, {v:x}, [{k} + {by}]\n vpaddd {t:x}, {u:x}, {u:x}\n vpaddd {v:x}, {v:x}, {v:x}\n vmovmskps {a:e}, {x:x}",
        "vpaddd {u:x}, {u:x}, {m:x}\n vpaddd {t:x}, {t:x}, {t:x}\n vpsubd {v:x}, {m:x}, {v:x}\n vpaddd {u:x}, {u:x}, {t:x}\n shl {a:e}, 2",
        "vpsrldq {t:x}, {x:x}, 4\n vblendvps {u:x}, {u:x}, {v:x}, {t:x}\n vblendvps {u:x}, {u:x}, {m:x}, {x:x}\n vmovdqa {minus:x}, {sign:x}",
        "vpshufb {value:x}, {x:x}, [{k} + 8 * {a} + {pick}]\n vpshufb {top:x}, {max:x}, [{k} + 8 * {a} + {pick} + 16]",
        "mov {a:e}, dword ptr [{k} + {a} + {class}]",
    ],
    both: [
        "add {state:e}, {a:e}\n vpor {p:x}, {top:x}, [{k} + {one}]\n vpsrld {max:x}, {m:x}, 4\n vcvtdq2ps {p:x}, {p:x}\n vpaddd {u:x}, {m:x}, [{k} + {up}]",
        "vpsrld {s:x}, {p:x}, 23\n vpbroadcastd {x:x}, dword ptr [{end} + 8 * {left}]\n vpsrad {sign:x}, {x:x}, 31\n vpsubd {s:x}, {s:x}, [{k} + {bias}]",
        "vpslldq {t:x}, {max:x}, 4\n vmovdqa {q:x}, [{k} + {two}]\n vpsllvq {p:x}, {q:x}, {s:x}\n vpxor {x:x}, {x:x}, {sign:x}\n vpsubd {p:x}, {p:x}, {top:x}",
        "vpslldq {v:x}, {max:x}, 8\n vpaddd {t:x}, {t:x}, {v:x}\n vpslldq {v:x}, {max:x}, 12\n vpsubd {p:x}, {p:x}, [{k} + {one}]",
        "vpsubd {x:x}, {x:x}, [{k} + {number}]\n vpcmpgtd {h:x}, {p:x}, {value:x}\n vpminsd {p:x}, {p:x}, {value:x}\n vpsrlvd {u:x}, {u:x}, [{k} + {by}]",
        "vpaddd {q:x}, {q:x}, {h:x}\n vpaddd {t:x}, {t:x}, {v:x}\n vpaddd {value:x}, {value:x}, {p:x}\n vpaddd {v:x}, {m:x}, [{k} + {down}]",
        "vpaddd {top:x}, {s:x}, {q:x}\n vpsubd {x:x}, {x:x}, {t:x}\n vpand {q:x}, {q:x}, {minus:x}\n vpsrlvd {v:x}, {v:x}, [{k} + {by}]",
        "vpand {p:x}, {value:x}, [{k} + {one}]\n vpaddd {t:x}, {u:x}, {u:x}\n vpaddd {v:x}, {v:x}, {v:x}\n vpor {q:x}, {q:x}, {p:x}",
        "vpsllvq {q:x}, {q:x}, {s:x}\n vmovmskps {a:e}, {x:x}\n vpsrld {value:x}, {value:x}, 1\n vpaddd {u:x}, {u:x}, {m:x}\n vpor {value:x}, {value:x}, {q:x}",
        "vpaddd {t:x}, {t:x}, {t:x}\n vpaddd {q:x}, {held_len:x}, [{k} + 8 * {state} + {codes}]\n vpsubd {v:x}, {m:x}, {v:x}\n vmovdqa {held_len:x}, {top:x}",
        "vpsllvq {p:x}, {held:x}, [{k} + 8 * {state} + {codes}]\n shl {a:e}, 2\n vmovdqa {held:x}, {value:x}\n vpaddd {u:x}, {u:x}, {t:x}",
        "vpsrldq {t:x}, {x:x}, 4\n vblendvps {u:x}, {u:x}, {v:x}, {t:x}\n vpor {p:x}, {p:x}, [{k} + 8 * {state} + {codes} + 16]",
        "mov {state:e}, dword ptr [{k} + {state} + {next}]\n vblendvps {u:x}, {u:x}, {m:x}, {x:x}\n vmovd {b:e}, {q:x}\n vmovdqa {minus:x}, {sign:x}",
        "vmovq {w}, {p:x}\n shlx {w}, {w}, {used}\n add {used:e}, {b:e}\n vpshufb {top:x}, {max:x}, [{k} + 8 * {a} + {pick} + 16]",
        "vpshufb {value:x}, {x:x}, [{k} + 8 * {a} + {pick}]\n mov {a:e}, dword ptr [{k} + {a} + {class}]\n or {bits}, {w}\n shrx {c:e}, {used:e}, {three:e}",
        "mov qword ptr [{at}], {bits}\n add {at}, {c}\n mov {c:e}, {used:e}\n and {c:e}, 56\n and {used:e}, 7\n shrx {bits}, {bits}, {c}",
    ],
    apart: []
}
