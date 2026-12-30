// The arithmetic is that of the Rust crate truehd 0.9.0 (https://github.com/truehdd/truehdd), as
// in mod.rs; this way of doing it is barfoo's own.
//
// Copyright 2025-2026 Rainbaby
//
// Licensed under the Apache License, Version 2.0: see COPYING.truehd at the root of this
// repository for the full text.

//! `super::rows` for Intel's processors without AVX-512, where `bextr` takes two steps and two cycles.
//!
//! Each channel has a table of its own that gives all the bits its next residual takes, code and low
//! bits, and with the last channel's the next row's bypassed ones. With the bytes' bits turned round the
//! next code is at the bottom of the window, and `movzx` takes it from there in no time: six cycles from
//! one residual to the next. The low bits then have to be turned back, which one or two channels have no
//! time for: they go by the bytes in opposite order, seven cycles for each, as a load needs no `movbe` then.

use super::*;

/// Whether a substream of `n` channels is read with the bits turned round.
const fn turned(n: usize) -> bool {
    n > 2 && n != 5
}

/// What the loop needs beside what is in `super::Plan`.
#[repr(C, align(64))]
pub struct Lean {
    /// By a residual's next eight bits: how many it takes in all, and above them its code's number
    /// and `UP`.
    tables: [[u16; 256]; CHANNELS],
    /// What is left of a residual's bits without its code.
    after: [i64; 8],
    /// To move the low bits down from the top, with the code's number above them if `turned`.
    down: [i64; 8],
    add: [i64; 8],
    /// How to find the next row's bypassed bits in `Work::aside`.
    bits: u32,
}

/// Added to a code's number, so that it is above 0.
const UP: i64 = 8;

#[repr(C, align(32))]
struct Bytes([u8; 32]);

/// The same for both halves of a vector.
const fn twice(from: [u8; 16]) -> Bytes {
    let mut to = [0; 32];
    let mut i = 0;
    while i < 32 {
        to[i] = from[i % 16];
        i += 1;
    }
    Bytes(to)
}

/// The byte `from + 2 * lane` of four words goes to the byte `to` of each lane.
const fn spread(from: u8, to: usize) -> Bytes {
    let mut v = [0x80; 32];
    let mut lane = 0;
    while lane < 4 {
        v[8 * lane + to] = from + 2 * lane as u8;
        lane += 1;
    }
    Bytes(v)
}

static LENGTHS: Bytes = spread(0, 0);
static NUMBERS: Bytes = spread(1, 0);
static NUMBERS_ABOVE: Bytes = spread(1, 7);
static NIBBLES: Bytes = Bytes([15; 32]);
/// Four bits turned round, for the lower half of a byte and for the upper.
static LOWER: Bytes = twice([0x00, 0x80, 0x40, 0xc0, 0x20, 0xa0, 0x60, 0xe0, 0x10, 0x90, 0x50, 0xd0, 0x30, 0xb0, 0x70, 0xf0]);
static UPPER: Bytes = twice([0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf]);
/// The bytes of each lane in opposite order, one lower than they would be.
static OPPOSITE: Bytes = twice([6, 5, 4, 3, 2, 1, 0, 0x80, 14, 13, 12, 11, 10, 9, 8, 0x80]);

/// The tables of each kind of residual without low bits: for eight bits as they come, and turned round.
static CODES: [[[u16; 256]; 4]; 2] = {
    let mut all = [[[0; 256]; 4]; 2];
    let mut kind = 0;
    while kind < 4 {
        let mut i = 0;
        while i < 256 {
            // The ninth bit isn't looked at.
            let entry = bits::TABLES[kind][2 * i];
            let v = ((entry >> 8) + UP as i16) as u16 * 256 + (entry as u16 & 63);
            all[0][kind][i] = v;
            all[1][kind][(i as u8).reverse_bits() as usize] = v;
            i += 1;
        }
        kind += 1;
    }
    all
};

/// Part `$n` of twelve of a prediction, and before it the residual whose turn it is, if any. Each residual waits for the one
/// before, and what waits takes the room of what could begin: all in one place they would hold up the prediction, and that the
/// next row's. With two channels it is better not to begin with one.
macro_rules! part {
    ($n:literal, $part:expr) => {
        concat!("
            .if {WHAT} & 1
            .irp c, 0, 1, 2, 3, 4, 5, 6, 7
            .if (\\c < {N}) && ((\\c * 12 + {FIRST}) / {N} == ", $n, ")
            movzx {e:e}, word ptr [{p} + 2*{index} + {TABLES} + 512*\\c]
            mov [{r} + {OUTPUTS} + 8*\\c], rax
            mov [{r} + {ERRORS} + 2*\\c], {e:x}
            sub {have:e}, {e:e}
            .if {TURNED}
            shrx rax, rax, {e}
            movzx {index:e}, al
            .else
            shlx rax, rax, {e}
            shrx {index}, rax, {top}
            .endif
            .if (\\c + 1 == {N}) || ((\\c + 1) % {GROUP} == 0)
            mov {t}, [{data}]
            .if {TURNED}
            shlx {t}, {t}, {have}
            .else
            shrx {t}, {t}, {have}
            .endif
            or rax, {t}
            andn {t:e}, {have:e}, {ones:e}
            shr {t:e}, 3
            .if {TURNED}
            add {data}, {t}
            .else
            sub {data}, {t}
            .endif
            or {have:e}, 56
            .endif
            .endif
            .endr
            .endif
            .if {WHAT} & 2
            ", $part, "
            .endif")
    };
}

/// The loop, laid out as `super::rows`: `$start` is what comes before it, `$tap` takes in another past output or
/// error, and `$body`, twelve times `part!`, does the rest and reads. The window is in `rax`, as `movzx` takes no time only from
/// some registers.
macro_rules! rows {
    ($row:literal, $tap:ident, $start:expr, $body:expr, $plan:ident, $work:ident, $from:ident, $to:ident, $at:ident) => {
        std::arch::asm!(
            concat!("
            .if {WHAT} & 2
            lea {t}, [rip + 90f]
            mov {pasts}, [{p} + {ORDERS} + 8]
            movsxd {pasts}, dword ptr [{t} + 4*{pasts}]
            add {pasts}, {t}
            mov {taps}, [{p} + {ORDERS}]
            movsxd {taps}, dword ptr [{t} + 4*{taps} + 20]
            add {taps}, {t}
            cmp qword ptr [{p} + {ORDERS} + 8], 1
            cmovbe {pasts}, {taps}
            jmp 91f
            .p2align 2
            90:
            .long 61f - 90b, 61f - 90b, 62f - 90b, 63f - 90b, 64f - 90b
            .long 71f - 90b, 71f - 90b, 72f - 90b, 73f - 90b, 74f - 90b, 75f - 90b, 76f - 90b, 77f - 90b, 78f - 90b
            91:
            ", $start, "
            .endif
            .p2align 5
            2:
            .if {WHAT} & 2
            jmp {pasts}
            64:
            ", $tap!("ERRORS", "4", "B", "3"), "
            63:
            ", $tap!("ERRORS", "3", "B", "2"), "
            62:
            ", $tap!("ERRORS", "2", "B", "1"), "
            61:
            jmp {taps}
            78:
            ", $tap!("OUTPUTS", "8", "A", "7"), "
            77:
            ", $tap!("OUTPUTS", "7", "A", "6"), "
            76:
            ", $tap!("OUTPUTS", "6", "A", "5"), "
            75:
            ", $tap!("OUTPUTS", "5", "A", "4"), "
            74:
            ", $tap!("OUTPUTS", "4", "A", "3"), "
            73:
            ", $tap!("OUTPUTS", "3", "A", "2"), "
            72:
            ", $tap!("OUTPUTS", "2", "A", "1"), "
            71:
            .endif
            ", $body, "
            add {r}, ", $row, "
            cmp {r}, {end}
            jne 2b
            "),
            p = in(reg) $plan,
            r = inout(reg) $work.cast::<u8>().add($from * $row) => _,
            end = in(reg) $work.cast::<u8>().add($to * $row),
            data = inout(reg) $at.data,
            inout("rax") $at.window,
            have = inout(reg) $at.have,
            index = inout(reg) $at.index,
            ones = in(reg) 63u64,
            top = in(reg) 56u64,
            t = out(reg) _,
            e = out(reg) _,
            pasts = out(reg) _,
            taps = out(reg) _,
            N = const N,
            GROUP = const GROUP,
            FIRST = const if N == 2 { 6 } else { 0 },
            TURNED = const turned(N) as usize,
            QUANTISED = const QUANTISED as usize,
            WHAT = const WHAT,
            BACK = const if WHAT == BOTH { BEHIND * $row } else { 0 },
            ORDERS = const offset_of!(Plan, orders),
            LOW = const offset_of!(Plan, low),
            QUANTISER = const offset_of!(Plan, quantiser),
            MASK = const offset_of!(Plan, mask),
            SHIFT = const offset_of!(Plan, shift),
            A = const offset_of!(Plan, a),
            B = const offset_of!(Plan, b),
            TABLES = const offset_of!(Plan, lean) + offset_of!(Lean, tables),
            AFTER = const offset_of!(Plan, lean) + offset_of!(Lean, after),
            DOWN = const offset_of!(Plan, lean) + offset_of!(Lean, down),
            ADD = const offset_of!(Plan, lean) + offset_of!(Lean, add),
            ASIDE = const offset_of!(Work, aside),
            // The first eight rows are of the block before.
            OUTPUTS = const offset_of!(Work, outputs) + 8 * $row,
            ERRORS = const offset_of!(Work, errors) + 8 * $row,
            LENGTHS = sym LENGTHS,
            NUMBERS = sym NUMBERS,
            NUMBERS_ABOVE = sym NUMBERS_ABOVE,
            NIBBLES = sym NIBBLES,
            LOWER = sym LOWER,
            UPPER = sym UPPER,
            OPPOSITE = sym OPPOSITE,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        )
    };
}

/// The residuals of four channels, in `$x`, from their windows and entries, the latter `$entries` bytes on, in four steps. `$e`
/// and `$y` are for use on the way. The channels' numbers are `$half` bytes on in each part of the plan. The window of a row's
/// last channel comes from the `$last` four, and is kept for the bypassed bits.
macro_rules! residuals {
    (1, $x:literal, $y:literal, $e:literal, $entries:literal, $half:literal) => {
        concat!("
            vpbroadcastq ", $e, ", qword ptr [{r} - {BACK} + {ERRORS} + ", $entries, "]
            vpshufb ", $x, ", ", $e, ", [rip + {LENGTHS}]
            vpsubq ", $x, ", ", $x, ", [{p} + {AFTER} + ", $half, "]
            vmovdqa ", $y, ", [{r} - {BACK} + {OUTPUTS} + ", $half, "]
            .if {TURNED}
            vpsrlvq ", $x, ", ", $y, ", ", $x, "
            .else
            vpsllvq ", $x, ", ", $y, ", ", $x, "
            .endif")
    };
    (2, $x:literal, $y:literal) => {
        concat!("
            .if {TURNED}
            vpsrlq ", $y, ", ", $x, ", 4
            vpand ", $x, ", ", $x, ", [rip + {NIBBLES}]
            vpand ", $y, ", ", $y, ", [rip + {NIBBLES}]
            vpshufb ", $x, ", ymm14, ", $x, "
            vpshufb ", $y, ", ymm15, ", $y, "
            .endif")
    };
    (3, $x:literal, $y:literal, $e:literal, $half:literal, $last:literal) => {
        concat!("
            .if {TURNED}
            vpor ", $x, ", ", $x, ", ", $y, "
            vpshufb ", $x, ", ", $x, ", [rip + {OPPOSITE}]
            .endif
            .if ", $last, "
            vmovdqa [{r} - {BACK} + {ASIDE}], ", $x, "
            .endif
            .if {TURNED}
            vpshufb ", $e, ", ", $e, ", [rip + {NUMBERS_ABOVE}]
            vpor ", $x, ", ", $x, ", ", $e, "
            .else
            vpshufb ", $e, ", ", $e, ", [rip + {NUMBERS}]
            vpsllvq ", $e, ", ", $e, ", [{p} + {LOW} + ", $half, "]
            .endif")
    };
    (4, $x:literal, $e:literal, $half:literal) => {
        concat!("
            vpsrlvq ", $x, ", ", $x, ", [{p} + {DOWN} + ", $half, "]
            .if !{TURNED}
            vpaddq ", $x, ", ", $x, ", ", $e, "
            .endif
            vpaddq ", $x, ", ", $x, ", [{p} + {ADD} + ", $half, "]
            .if {QUANTISED}
            vpsllvq ", $x, ", ", $x, ", [{p} + {QUANTISER} + ", $half, "]
            .endif")
    };
}

/// Samples in `$v` and errors in `$e` from residuals in `$x` and the predictions' sums in `$s`. Without a quantiser
/// the errors are the residuals.
macro_rules! samples {
    ($s:literal, $x:literal, $v:literal, $e:literal, $half:literal) => {
        concat!("
            vpsrlvq ", $s, ", ", $s, ", [{p} + {SHIFT} + ", $half, "]
            .if {QUANTISED}
            vpand ", $v, ", ", $s, ", [{p} + {MASK} + ", $half, "]
            vpaddq ", $v, ", ", $v, ", ", $x, "
            vpsubq ", $e, ", ", $v, ", ", $s, "
            .else
            vpaddq ", $v, ", ", $s, ", ", $x, "
            vmovdqa ", $e, ", ", $x, "
            .endif
            vmovdqa [{r} - {BACK} + {OUTPUTS} + ", $half, "], ", $v, "
            vmovdqa [{r} - {BACK} + {ERRORS} + ", $half, "], ", $e)
    };
}

/// The coefficients' registers, for up to four channels.
macro_rules! tap_one {
    ("ERRORS", "4", $by:tt, $n:tt) => { tap_one!(memory "ERRORS", "4", $by, $n) };
    ("ERRORS", "3", $by:tt, $n:tt) => { tap_one!(memory "ERRORS", "3", $by, $n) };
    (memory $past:literal, $back:literal, $by:tt, $n:tt) => {
        concat!("vmovdqa ymm1, [{r} - {BACK} + {", $past, "} - 32*", $back, "]
            vpmuldq ymm1, ymm1, [{p} + {", $by, "} + 64*", $n, "]
            vpaddq ymm0, ymm0, ymm1")
    };
    ($past:literal, $back:literal, $by:tt, $n:tt) => {
        concat!("vpmuldq ymm1, ymm", register!($by, $n), ", [{r} - {BACK} + {", $past, "} - 32*", $back, "]
            vpaddq ymm0, ymm0, ymm1")
    };
}

/// For more, with some of the coefficients in registers.
macro_rules! tap_two {
    ("OUTPUTS", "2", $by:tt, $n:tt) => {
        "vpmuldq ymm1, ymm6, [{r} - {BACK} + {OUTPUTS} - 128]
        vpmuldq ymm9, ymm7, [{r} - {BACK} + {OUTPUTS} - 96]
        vpaddq ymm0, ymm0, ymm1
        vpaddq ymm8, ymm8, ymm9"
    };
    ("OUTPUTS", "3", $by:tt, $n:tt) => {
        "vpmuldq ymm1, ymm12, [{r} - {BACK} + {OUTPUTS} - 192]
        vpmuldq ymm9, ymm13, [{r} - {BACK} + {OUTPUTS} - 160]
        vpaddq ymm0, ymm0, ymm1
        vpaddq ymm8, ymm8, ymm9"
    };
    ($past:literal, $back:literal, $by:tt, $n:tt) => {
        concat!(
            "vmovdqa ymm1, [{r} - {BACK} + {", $past, "} - 64*", $back, "]
            vmovdqa ymm9, [{r} - {BACK} + {", $past, "} - 64*", $back, " + 32]
            vpmuldq ymm1, ymm1, [{p} + {", $by, "} + 64*", $n, "]
            vpmuldq ymm9, ymm9, [{p} + {", $by, "} + 64*", $n, " + 32]
            vpaddq ymm0, ymm0, ymm1
            vpaddq ymm8, ymm8, ymm9"
        )
    };
}

/// Go through the rows `from` to `to`, not none, of a substream of `N` channels.
///
/// # Safety
/// As for `super::rows`.
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn rows<const N: usize, const GROUP: usize, const QUANTISED: bool, const WHAT: usize>(plan: *const Plan, work: *mut Work, from: usize, to: usize, at: &mut Place) {
    use std::mem::offset_of;
    if N <= 4 {
        rows!(
            32, tap_one,
            "vmovdqa ymm2, [{r} - {BACK} + {OUTPUTS} - 32]
            vmovdqa ymm3, [{r} - {BACK} + {ERRORS} - 32]
            vmovdqa ymm4, [{p} + {A}]
            vmovdqa ymm5, [{p} + {A} + 64]
            vmovdqa ymm6, [{p} + {A} + 128]
            vmovdqa ymm7, [{p} + {A} + 192]
            vmovdqa ymm8, [{p} + {A} + 256]
            vmovdqa ymm9, [{p} + {A} + 320]
            vmovdqa ymm10, [{p} + {A} + 384]
            vmovdqa ymm11, [{p} + {A} + 448]
            vmovdqa ymm12, [{p} + {B}]
            vmovdqa ymm13, [{p} + {B} + 64]
            vmovdqa ymm14, [rip + {LOWER}]
            vmovdqa ymm15, [rip + {UPPER}]
            vpmuldq ymm0, ymm3, ymm12
            vpmuldq ymm2, ymm2, ymm4",
            concat!(
                part!("0", "vpaddq ymm0, ymm0, ymm2"),
                part!("1", residuals!(1, "ymm1", "ymm2", "ymm3", "0", "0")),
                part!("2", ""),
                part!("3", residuals!(2, "ymm1", "ymm2")),
                part!("4", ""),
                part!("5", ""),
                part!("6", residuals!(3, "ymm1", "ymm2", "ymm3", "0", "1")),
                part!("7", ""),
                part!("8", residuals!(4, "ymm1", "ymm3", "0")),
                part!("9", samples!("ymm0", "ymm1", "ymm2", "ymm3", "0")),
                part!("10", ""),
                part!("11", "vpmuldq ymm0, ymm3, ymm12
                    vpmuldq ymm2, ymm2, ymm4")
            ),
            plan, work, from, to, at
        );
    } else {
        rows!(
            64, tap_two,
            "vmovdqa ymm2, [{r} - {BACK} + {OUTPUTS} - 64]
            vmovdqa ymm10, [{r} - {BACK} + {OUTPUTS} - 32]
            vmovdqa ymm3, [{r} - {BACK} + {ERRORS} - 64]
            vmovdqa ymm11, [{r} - {BACK} + {ERRORS} - 32]
            vmovdqa ymm4, [{p} + {A}]
            vmovdqa ymm5, [{p} + {A} + 32]
            vmovdqa ymm6, [{p} + {A} + 64]
            vmovdqa ymm7, [{p} + {A} + 96]
            vmovdqa ymm12, [{p} + {A} + 128]
            vmovdqa ymm13, [{p} + {A} + 160]
            vmovdqa ymm14, [rip + {LOWER}]
            vmovdqa ymm15, [rip + {UPPER}]
            vpmuldq ymm0, ymm3, [{p} + {B}]
            vpmuldq ymm8, ymm11, [{p} + {B} + 32]
            vpmuldq ymm2, ymm2, ymm4
            vpmuldq ymm10, ymm10, ymm5",
            concat!(
                part!("0", "vpaddq ymm0, ymm0, ymm2
                    vpaddq ymm8, ymm8, ymm10"),
                part!("1", residuals!(1, "ymm1", "ymm2", "ymm3", "0", "0")),
                part!("2", residuals!(1, "ymm9", "ymm10", "ymm11", "8", "32")),
                part!("3", residuals!(2, "ymm1", "ymm2")),
                part!("4", residuals!(2, "ymm9", "ymm10")),
                part!("5", residuals!(3, "ymm1", "ymm2", "ymm3", "0", "0")),
                part!("6", residuals!(3, "ymm9", "ymm10", "ymm11", "32", "1")),
                part!("7", residuals!(4, "ymm1", "ymm3", "0")),
                part!("8", residuals!(4, "ymm9", "ymm11", "32")),
                part!("9", samples!("ymm0", "ymm1", "ymm2", "ymm3", "0")),
                part!("10", samples!("ymm8", "ymm9", "ymm10", "ymm11", "32")),
                part!("11", "vpmuldq ymm0, ymm3, [{p} + {B}]
                    vpmuldq ymm8, ymm11, [{p} + {B} + 32]
                    vpmuldq ymm2, ymm2, ymm4
                    vpmuldq ymm10, ymm10, ymm5")
            ),
            plan, work, from, to, at
        );
    }
}

/// Where reading is.
pub struct Place {
    /// The next byte to load.
    data: *const u8,
    /// Bits to come, from the top or, if `turned`, from the bottom. Those after the first `have` are right too, or zero.
    window: u64,
    /// Only the lowest six bits count.
    have: u64,
    /// The next residual's eight bits.
    index: u64,
}

pub type Run = unsafe fn(*const Plan, *mut Work, usize, &mut Place);

/// A block's rows, all of them.
unsafe fn all<const N: usize, const GROUP: usize, const QUANTISED: bool>(plan: *const Plan, work: *mut Work, count: usize, at: &mut Place) {
    let ahead = BEHIND.min(count);
    rows::<N, GROUP, QUANTISED, READ>(plan, work, 0, ahead, at);
    if count > ahead {
        rows::<N, GROUP, QUANTISED, BOTH>(plan, work, ahead, count, at);
    }
    rows::<N, GROUP, QUANTISED, PREDICT>(plan, work, count - ahead, count, at);
}

/// `all` for the most residuals that can go from one refill to the next, by the most bits each may take, and the last
/// one's next row's bypassed ones: a refill leaves 56 at least, which must also hold the eight that are looked at
/// before it. None when that isn't so even for one.
pub fn chosen(most: &[usize], bypass: usize, quantiser: &[u32]) -> Option<Run> {
    let quantised = quantiser.iter().any(|q| *q != 0);
    let fits = |group: usize| most.chunks(group).enumerate().all(|(i, some)| some.iter().sum::<usize>() + if (i + 1) * group >= most.len() { bypass } else { 0 } + 8 <= 56);
    macro_rules! find {
        ($($n:literal: $($g:literal)*;)*) => {
            match most.len() {
                $($n => {
                    $(if fits($g) {
                        return Some(if quantised { all::<$n, $g, true> } else { all::<$n, $g, false> });
                    })*
                    None
                })*
                _ => None,
            }
        };
    }
    find! {
        1: 1;
        2: 2 1;
        3: 3 2 1;
        4: 2 1;
        5: 3 2 1;
        6: 3 2 1;
        7: 3 2 1;
        8: 3 2 1;
    }
}

impl Lean {
    /// Take in channel `k` of `n`: its kind of code, its low bits, those and any bypassed ones after them, and `Plan::add`.
    ///
    /// # Safety
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn channel(&mut self, k: usize, n: usize, kind: usize, low: u32, all: u32, add: i64) {
        let to = self.tables[k].as_mut_ptr();
        let from = CODES[turned(n) as usize][kind].as_ptr();
        let more = _mm256_set1_epi16(all as i16);
        for at in (0..256).step_by(16) {
            _mm256_storeu_si256(to.add(at).cast(), _mm256_add_epi16(_mm256_loadu_si256(from.add(at).cast()), more));
        }
        let top = if turned(n) { 56 } else { 64 };
        self.after[k] = all as i64;
        self.down[k] = top - low as i64;
        self.add[k] = add - (UP << low);
        if k + 1 == n {
            self.bits = (top as u32 - all) % 64;
        }
    }
}

/// A substream's bytes as the loop reads them.
#[repr(C, align(64))]
pub struct Turned {
    data: [u8; ROOM],
    /// How many there are, and in which way they are here already, if any.
    len: usize,
    way: Option<bool>,
}

impl Turned {
    /// There are `len` new bytes.
    pub fn renew(&mut self, len: usize) {
        (self.len, self.way) = (len, None);
    }

    /// Have the bytes of `data` here with their bits turned round, or else in opposite order from the end.
    #[target_feature(enable = "avx2")]
    fn arrange(&mut self, data: &[u8; ROOM], turned: bool) {
        if self.way.replace(turned) == Some(turned) {
            return;
        }
        // SAFETY: whole vectors, and both have the same room.
        unsafe {
            let load = |b: &Bytes| _mm256_load_si256(b.0.as_ptr().cast());
            let (nibbles, lower, upper) = (load(&NIBBLES), load(&LOWER), load(&UPPER));
            let opposite = _mm256_broadcastsi128_si256(_mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
            for at in (0..self.len.min(ROOM - 32)).step_by(32) {
                let v = _mm256_load_si256(data.as_ptr().add(at).cast());
                if turned {
                    let (a, b) = (_mm256_and_si256(v, nibbles), _mm256_and_si256(_mm256_srli_epi64::<4>(v), nibbles));
                    let v = _mm256_or_si256(_mm256_shuffle_epi8(lower, a), _mm256_shuffle_epi8(upper, b));
                    _mm256_store_si256(self.data.as_mut_ptr().add(at).cast(), v);
                } else {
                    let v = _mm256_permute4x64_epi64::<0x4e>(_mm256_shuffle_epi8(v, opposite));
                    _mm256_store_si256(self.data.as_mut_ptr().add(ROOM - 32 - at).cast(), v);
                }
            }
        }
    }
}

/// Read and predict a block with `run`.
///
/// # Safety
/// As for `super::go`.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub unsafe fn go(run: Run, s: &Part, plan: *const Plan, work: &mut Work, data: &[u8; ROOM], bits: &mut Bits, bypassed: &mut [i32], rows: usize) {
    let n = s.channels.len();
    let turned = turned(n);
    work.turned.arrange(data, turned);
    let from = bits.at() + s.bypass as usize;
    // The bits before the first row are read as ever.
    let first = bits.get(s.bypass);
    let start = work.turned.data.as_ptr();
    let load = |at: usize| start.add(if turned { at } else { ROOM - 8 - at });
    let (data, bit) = (load(from / 8), from as u64 % 8);
    let window = data.cast::<u64>().read_unaligned();
    let have = 56 - bit;
    // Bits beyond the 56 are there already, and right.
    let window = if turned { window >> bit } else { window << bit };
    let index = if turned { window & 255 } else { window >> 56 };
    let mut at = Place { data: if turned { data.add(7) } else { data.sub(7) }, window, have, index };
    run(plan, work, rows, &mut at);
    let next = if turned { at.data.offset_from(start) } else { start.add(ROOM - 8).offset_from(at.data) } as usize;
    bits.go_to(8 * next - (at.have & 63) as usize - s.bypass as usize);
    if s.bypass > 0 {
        bypassed[0] = first as i32;
        // The last four channels' windows, a row after the other.
        let saved = work.aside.as_flattened();
        assert!(rows > 0 && rows * if n > 4 { 8 } else { 4 } <= saved.len());
        take_bypassed(saved.as_ptr().add((n - 1) % 4), if n > 4 { 8 } else { 4 }, (*plan).lean.bits, s.bypass, &mut bypassed[1..rows]);
    }
}

/// The `bits` bits from bit `down` on of every `apart`th of the numbers `from`.
///
/// # Safety
/// AVX2, and there are that many.
#[target_feature(enable = "avx2")]
unsafe fn take_bypassed(from: *const u64, apart: usize, down: u32, bits: u32, to: &mut [i32]) {
    let (by, mask) = (_mm_set1_epi64x(down as i64), _mm_set1_epi32(((1u64 << bits) - 1) as i32));
    macro_rules! two {
        ($i:expr) => {{
            let v = _mm_castsi128_pd(_mm_loadl_epi64(from.add($i * apart).cast()));
            _mm_castsi128_ps(_mm_srlv_epi64(_mm_castpd_si128(_mm_loadh_pd(v, from.add(($i + 1) * apart).cast())), by))
        }};
    }
    let (fours, rest) = to.as_chunks_mut::<4>();
    let done = 4 * fours.len();
    for (i, to) in fours.iter_mut().enumerate() {
        let v = _mm_castps_si128(_mm_shuffle_ps::<0x88>(two!(4 * i), two!(4 * i + 2)));
        _mm_storeu_si128(to.as_mut_ptr().cast(), _mm_and_si128(v, mask));
    }
    for (i, to) in rest.iter_mut().enumerate() {
        *to = (*from.add((done + i) * apart) >> down) as i32 & _mm_cvtsi128_si32(mask);
    }
}
