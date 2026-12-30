/*
 * TAK decoder
 * Copyright (c) 2012 Paul B Mahol
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

// Written for barfoo's port of that decoder. See COPYING.DTS for the LGPL text.

//! What x86-64 processors with AVX2 and BMI2 do instead of the portable loops.
//!
//! Codes and predictors both wait for one thing after another: where a code ends tells where the next one
//! begins, and each sample is needed for the one after it. So eight codes are read while eight samples are
//! predicted from codes read before, instruction by instruction in turns, and neither waits alone.
//!
//! A predictor takes its samples four by four. A sum has all that earlier samples give to each. Of four only
//! the first is whole at once: its sample is added to the other three, which makes the second whole, and so
//! on. Pairs of samples then go to those after the four. What is further back goes to eight samples at once,
//! pair by pair, while the eight before them are made.
//!
//! Of a code only its bits and what the table says of it are stored. Eight are put together at once, a round
//! later, as loading in one go what was only just stored piece by piece holds the processor up.
//!
//! What was missed is put into the sums, shifted up, so that shifting them down gives a sample as the
//! predictor sees it. That is right as long as no prediction runs over its 14 bits. Each eight are checked
//! for that, and made again one by one if any did.

use super::bits::Bits;
use super::codes::{self, unfold, Segments};
use super::filter::{Filter, LEAD, MOST_TAPS};
use super::{pairs, Pair};
use anyhow::{bail, ensure, Result};
use std::arch::asm;
use std::arch::x86_64::*;
use std::mem::offset_of;

/// How many codes are read before their samples are predicted.
const LAG: usize = 16;
/// More bytes than eight codes take, with what is read past them.
const MARGIN: usize = 128;

/// How many bits the tables here are asked with: one less than elsewhere, for as many codes to fit in 56 bits
/// with the beginning of the next.
const ASKED: u32 = 9;
static TABLES: [[u16; 1 << ASKED]; 6] = [codes::table(1), codes::table(2), codes::table(3), codes::table(4), codes::table(5), codes::table(6)];

/// How to read a kind of codes.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Kind {
    /// The bits that belong to the value, the bytes with what the table adds, and what these are multiplied
    /// with to be where they belong.
    mask: [i32; 8],
    spread: [u8; 32],
    up: [i32; 8],
    /// How many bits so many codes have at least.
    least: [u32; 5],
    /// What the table would say of long ones without zeros, and more for each zero.
    more: u32,
    step: u32,
    /// What the longest begin with, but for their own bits.
    longest: u32,
    /// The bits of a code, those of them that the table isn't asked with, and the others.
    bits: u32,
    low: u32,
    high: u32,
}

static KIND: [Kind; codes::KINDS + 1] = {
    let mut all = [Kind::new(1); codes::KINDS + 1];
    let mut k = 1;
    while k <= codes::KINDS {
        all[k] = Kind::new(k);
        k += 1;
    }
    all
};

impl Kind {
    const fn new(k: usize) -> Self {
        let [n, limit, step, _, longest] = codes::kind(k);
        let from = if n < 4 { 0 } else { n - 4 };
        // The multiplication takes 16 bits with a sign.
        let up = if from > 14 { 1 } else { 0 };
        let mut spread = [0x80; 32];
        let mut i = 0;
        while i < 8 {
            spread[4 * i + up] = 2 * i as u8 + 1;
            i += 1;
        }
        Self {
            mask: [(1 << n) - 1; 8],
            spread,
            up: [1 << (from - 8 * up as u32); 8],
            least: [0, n, 2 * n, 3 * n, 4 * n],
            more: ((1 << n) - limit) >> from << 8,
            step: step >> from << 8,
            longest: (1 << n) + longest,
            bits: n,
            low: from,
            high: n - from,
        }
    }
}

/// What the assembly keeps in memory.
#[repr(C, align(64))]
struct State {
    /// The taps from pairs of samples to the next eight. The pair `k` begins 2 + 2k before them.
    pairs: [[i16; 16]; MOST_TAPS / 2],
    /// Those from each of the first three of four samples to the ones after it, twice.
    near: [[i16; 16]; 3],
    /// What earlier samples give to the next eight.
    sums: [i32; 8],
    half: [i32; 8],
    one: [i32; 8],
    ones: [i32; 8],
    limit: [i32; 8],
    over: [i32; 8],
    /// Bytes that make pairs of the first two and the last two of four samples, and put all side by side.
    first: [u8; 32],
    second: [u8; 32],
    pack: [u8; 32],
    kind: Kind,
    /// How many steps the longest of the last eight codes have, and which of the eight those are.
    steps: [u32; 8],
    longest: u32,
    /// Where to stop reading and writing.
    end: *const u8,
    stop: *const i32,
}

/// Where the assembly is: the bits it holds and how many, the next byte, the next sample to predict, the
/// same among those the predictor sees, and where the next code goes and what the table says of it.
struct Place {
    word: u64,
    held: u64,
    from: *const u8,
    to: *mut i32,
    past: *mut i16,
    codes: *mut i32,
    said: *mut u16,
}

/// Fill up the bits. `$at` is how many times that was done since `p` was moved.
macro_rules! refill {
    ($at:expr) => {
        concat!(
            "shlx {i}, qword ptr [{p} + 7 * (", $at, ")], {c}\n",
            "or {w}, {i}\n",
            "mov {i:e}, {c:e}\n",
            "shr {i:e}, 3\n",
            "sub {p}, {i}\n",
            "or {c:e}, 56\n",
        )
    };
}

/// The same in between.
macro_rules! refill_between {
    ($at:expr) => {
        concat!(
            "shlx {i}, qword ptr [{p} + 7 * (", $at, ")], {c}\n",
            "or {w}, {i}\n",
            "mov {i:e}, {c:e}\n",
            "shr {i:e}, 3\n",
            "xor {i:e}, 7\n",
            "add {p}, {i}\n",
            "or {c:e}, 56\n",
        )
    };
}

/// How many refills there were once the code `$i` was read, and how many codes come behind it before the next.
macro_rules! refills {
    ($i:literal) => { concat!("(({refills} >> (4 * ", $i, ")) & 7)") };
}
macro_rules! behind {
    ($i:literal) => { concat!("(({behind} >> (4 * ", $i, ")) & 3)") };
}

/// Read the code `$i` of eight. The bits held begin with its highest four, or all if it has less. Its other ones
/// were stored with the code before it, as those of the next are here, behind `high` bits that count for nothing.
macro_rules! code {
    ($i:literal) => {
        concat!(
            ".if ({when} >> ", $i, ") & 1\n",
            refill!(concat!(refills!($i), " - 1")),
            "sub {c:e}, dword ptr [{s} + {least} + 4 + 4 * ", behind!($i), "]\n",
            ".endif\n",
            "bzhi {i}, {w}, {asked}\n",
            "movzx {e:e}, word ptr [{table} + 2 * {i}]\n",
            "test {e:l}, {e:l}\n",
            "js 2", $i, "f\n",
            "shrx {i}, {w}, {e}\n",
            "shrx {w}, {w}, {n}\n",
            "mov dword ptr [{q} + 4 + 4 * ", $i, "], {i:e}\n",
            "shrx {w}, {w}, {e}\n",
            "sub {c:l}, {e:l}\n",
            "6", $i, ":\n",
            "mov word ptr [{t} + 2 * ", $i, "], {e:x}\n",
        )
    };
}

/// The code `$i` if it is a long one.
macro_rules! long {
    ($i:literal) => {
        concat!(
            "2", $i, ":\n",
            "add {c:e}, dword ptr [{s} + {least} + 4 + 4 * ", behind!($i), "]\n",
            refill_between!(refills!($i)),
            "mov {i:e}, dword ptr [{s} + {high}]\n",
            "shrx {w}, {w}, {i}\n",
            "sub {c:e}, {i:e}\n",
            "shr {w}, 1\n",
            "tzcnt {i}, {w}\n",
            "cmp {i:e}, 9\n",
            "jae 3", $i, "f\n",
            "mov {e:e}, dword ptr [{s} + {step}]\n",
            "imul {e:e}, {i:e}\n",
            "add {e:e}, dword ptr [{s} + {more}]\n",
            "add {i:e}, 1\n",
            "shrx {w}, {w}, {i}\n",
            "add {i:e}, 1\n",
            "sub {c:e}, {i:e}\n",
            "jmp 5", $i, "f\n",
            // One of the longest. No more are read after these eight before it has been put right.
            "3", $i, ":\n",
            "shr {w}, 9\n",
            "sub {c:e}, 10\n",
            refill_between!(refills!($i)),
            "mov qword ptr [{s} + {stop}], 0\n",
            "or dword ptr [{s} + {longest}], 1 << ", $i, "\n",
            "mov {e:e}, {w:e}\n",
            "xor {i:e}, {i:e}\n",
            "shr {w}, 3\n",
            "sub {c:e}, 3\n",
            "and {e:e}, 7\n",
            "jz 7", $i, "f\n",
            "cmp {e:e}, 7\n",
            "jne 4", $i, "f\n",
            "mov {i:e}, {w:e}\n",
            "shr {w}, 5\n",
            "sub {c:e}, 5\n",
            "and {i:e}, 31\n",
            "add {e:e}, {i:e}\n",
            "cmp {e:e}, 30\n",
            "jae 97f\n",
            "4", $i, ":\n",
            "bzhi {i}, {w}, {e}\n",
            "shrx {w}, {w}, {e}\n",
            "sub {c:e}, {e:e}\n",
            "add {i:e}, 1\n",
            "7", $i, ":\n",
            "mov dword ptr [{s} + {steps} + 4 * ", $i, "], {i:e}\n",
            "5", $i, ":\n",
            refill_between!(refills!($i)),
            "sub {c:e}, dword ptr [{s} + {least} + 4 * ", behind!($i), "]\n",
            "mov {i:e}, dword ptr [{s} + {high}]\n",
            "shlx {i}, {w}, {i}\n",
            "mov dword ptr [{q} + 4 + 4 * ", $i, "], {i:e}\n",
            "mov {i:e}, dword ptr [{s} + {low}]\n",
            "shrx {w}, {w}, {i}\n",
            "sub {c:e}, {i:e}\n",
            "jmp 6", $i, "b\n",
        )
    };
}

/// An eighth of what samples from before the last eight give to the next.
macro_rules! far {
    ($i:literal) => {
        concat!(
            ".rept ((({pairs} - 4) * (", $i, " + 1)) >> 3) - ((({pairs} - 4) * ", $i, ") >> 3)\n",
            "vpbroadcastd {u}, dword ptr [{h} + 12 - 4 * barfoo_k]\n",
            "vpmaddwd {u}, {u}, ymmword ptr [{s} + 32 * barfoo_k]\n",
            "vpaddd {f}, {f}, {u}\n",
            ".set barfoo_k, barfoo_k + 1\n",
            ".endr\n",
        )
    };
}

/// The first or third of four samples to those after it.
macro_rules! one {
    ($a:literal, $u:literal, $ptr:literal, $lane:literal, $at:literal) => {
        concat!(
            "vpsrad ", $u, ", ", $a, ", {quant:x}\n",
            "vpshufd ", $u, ", ", $u, ", ", $lane, "\n",
            "vpmaddwd ", $u, ", ", $u, ", ", $ptr, " ptr [{s} + {near} + ", $at, "]\n",
            "vpaddd ", $a, ", ", $a, ", ", $u, "\n",
        )
    };
}

/// An eighth of what these eight samples give to each other and to the next. `m` is what was missed with its
/// sign turned, `r` what the predictor sees of it. What waits for these samples has a sum of its own, `g`, for
/// the rest not to wait too.
macro_rules! near {
    (begin) => {
        concat!(
            "vmovdqu {m}, ymmword ptr [{o}]\n",
            "vpand {u}, {m}, ymmword ptr [{s} + {one}]\n",
            "vpsrld {m}, {m}, 1\n",
            "vpaddd {u}, {u}, ymmword ptr [{s} + {ones}]\n",
            "vpxor {m}, {m}, {u}\n",
            "vpsubd {m}, {m}, ymmword ptr [{s} + {ones}]\n",
            "vpsrad {r}, {m}, {shift:x}\n",
            "vpslld {a}, {r}, {quant:x}\n",
            "vpaddd {a}, {a}, {f}\n",
            "vpaddd {a}, {a}, {g}\n",
            "vmovdqa {f}, ymmword ptr [{s} + {half}]\n",
            "vextracti128 {b:x}, {a}, 1\n",
            ".set barfoo_k, 4\n",
        )
    };
    (0) => { one!("{a:x}", "{u:x}", "xmmword", "0x00", "0") };
    (1) => {
        concat!(
            "vpsrad {k:x}, {a:x}, {quant:x}\n",
            "vpshufd {u:x}, {k:x}, 0x55\n",
            "vpmaddwd {u:x}, {u:x}, xmmword ptr [{s} + {near} + 32]\n",
            "vpshufb {k:x}, {k:x}, xmmword ptr [{s} + {first}]\n",
            "vpmaddwd {k:x}, {k:x}, xmmword ptr [{s} + 32]\n",
            "vpaddd {a:x}, {a:x}, {u:x}\n",
            "vpaddd {b:x}, {b:x}, {k:x}\n",
        )
    };
    (2) => { one!("{a:x}", "{u:x}", "xmmword", "0xaa", "64") };
    (3) => {
        concat!(
            "vpsrad {x:x}, {a:x}, {quant:x}\n",
            "vpshufb {u:x}, {x:x}, xmmword ptr [{s} + {second}]\n",
            "vpmaddwd {u:x}, {u:x}, xmmword ptr [{s}]\n",
            "vpshufb {k:x}, {x:x}, xmmword ptr [{s} + {pack}]\n",
            "vpaddd {b:x}, {b:x}, {u:x}\n",
            "vmovq qword ptr [{h}], {k:x}\n",
            "vpermq {b}, {b}, 0x44\n",
        )
    };
    (4) => { one!("{b}", "{u}", "ymmword", "0x00", "0") };
    (5) => {
        concat!(
            "vpsrad {k}, {b}, {quant:x}\n",
            "vpshufd {u}, {k}, 0x55\n",
            "vpmaddwd {u}, {u}, ymmword ptr [{s} + {near} + 32]\n",
            "vpshufb {k}, {k}, ymmword ptr [{s} + {first}]\n",
            "vpmaddwd {k}, {k}, ymmword ptr [{s} + 32]\n",
            "vpaddd {b}, {b}, {u}\n",
            "vpbroadcastd {u}, dword ptr [{h} + 4]\n",
            "vpmaddwd {u}, {u}, ymmword ptr [{s} + 64]\n",
            "vpaddd {g}, {k}, {u}\n",
        )
    };
    (6) => {
        concat!(
            one!("{b}", "{u}", "ymmword", "0xaa", "64"),
            "vpbroadcastd {u}, dword ptr [{h}]\n",
            "vpmaddwd {u}, {u}, ymmword ptr [{s} + 96]\n",
            "vpaddd {g}, {g}, {u}\n",
        )
    };
    (7) => {
        concat!(
            "vpsrad {k}, {b}, {quant:x}\n",
            "vpshufb {u}, {k}, ymmword ptr [{s} + {second}]\n",
            "vpmaddwd {u}, {u}, ymmword ptr [{s}]\n",
            "vpblendd {x}, {x}, {k}, 0xf0\n",
            "vpshufb {k:x}, {k:x}, xmmword ptr [{s} + {pack}]\n",
            "vpaddd {g}, {g}, {u}\n",
            "vmovq qword ptr [{h} + 8], {k:x}\n",
        )
    };
    // Go to 98 if a prediction ran over.
    (end) => {
        concat!(
            "vpsubd {r}, {x}, {r}\n",
            "vpaddd {u}, {r}, ymmword ptr [{s} + {limit}]\n",
            "vptest {u}, ymmword ptr [{s} + {over}]\n",
            "jnz 98f\n",
            "vpslld {r}, {r}, {shift:x}\n",
            "vpaddd {m}, {m}, {r}\n",
            "vmovdqu ymmword ptr [{o}], {m}\n",
            "add {o}, 32\n",
            "add {h}, 16\n",
        )
    };
}

/// Read eight codes and predict eight samples at a time until there is no room for more. 0 then, 1 when the
/// next eight samples have to be made one by one, and 2 after an invalid code. The last eight codes aren't put
/// together yet. `G` codes are read from each refill.
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn woven<const PAIRS: usize, const G: usize>(s: &mut State, at: &mut Place, table: &[u16; 1 << ASKED], quant: __m128i, shift: __m128i) -> u32 {
    let why: u64;
    asm!(
        "vmovdqa {f}, ymmword ptr [{s} + {sums}]",
        "vpxor {g}, {g}, {g}",
        "jmp 80f",
        ".p2align 5",
        "82:",
        "vmovdqu {k}, ymmword ptr [{q} - 32]",
        "vpsrld {k}, {k}, {above:x}",
        "vpand {k}, {k}, {mask}",
        "vbroadcasti128 {u}, xmmword ptr [{t} - 16]",
        "vpshufb {u}, {u}, {spread}",
        "vpmaddwd {u}, {u}, {up}",
        "vpaddd {k}, {k}, {u}",
        "vmovdqu ymmword ptr [{q} - 32], {k}",
        "80:",
        concat!(
            near!(begin),
            code!(0), near!(0), far!(0),
            code!(1), near!(1), far!(1),
            code!(2), near!(2), far!(2),
            code!(3), near!(3), far!(3),
            code!(4), near!(4), far!(4),
            code!(5), near!(5), far!(5),
            code!(6), near!(6), far!(6),
            code!(7), near!(7), far!(7),
            "add {p}, 7 * ", refills!(7), "\n",
            "add {q}, 32\n",
            "add {t}, 16\n",
            near!(end),
        ),
        "cmp {p}, qword ptr [{s} + {end}]",
        "ja 96f",
        "cmp {q}, qword ptr [{s} + {stop}]",
        "jbe 82b",
        "96:",
        "xor {i:e}, {i:e}",
        "vpaddd {f}, {f}, {g}",
        "vmovdqa ymmword ptr [{s} + {sums}], {f}",
        "jmp 99f",
        concat!(long!(0), long!(1), long!(2), long!(3), long!(4), long!(5), long!(6), long!(7)),
        "97:",
        "mov {i:e}, 2",
        "jmp 99f",
        "98:",
        "mov {i:e}, 1",
        "99:",
        s = in(reg) s,
        w = inout(reg) at.word,
        c = inout(reg) at.held,
        p = inout(reg) at.from,
        o = inout(reg) at.to,
        h = inout(reg) at.past,
        q = inout(reg) at.codes,
        t = inout(reg) at.said,
        i = out(reg) why,
        e = out(reg) _,
        n = in(reg) s.kind.bits as u64,
        asked = in(reg) ASKED as u64,
        table = in(reg) table.as_ptr(),
        a = out(ymm_reg) _,
        b = out(ymm_reg) _,
        f = out(ymm_reg) _,
        g = out(ymm_reg) _,
        k = out(ymm_reg) _,
        m = out(ymm_reg) _,
        r = out(ymm_reg) _,
        u = out(ymm_reg) _,
        x = out(ymm_reg) _,
        mask = in(ymm_reg) _mm256_load_si256(s.kind.mask.as_ptr().cast()),
        spread = in(ymm_reg) _mm256_load_si256(s.kind.spread.as_ptr().cast()),
        up = in(ymm_reg) _mm256_load_si256(s.kind.up.as_ptr().cast()),
        above = in(xmm_reg) _mm_cvtsi32_si128(s.kind.high as i32),
        quant = in(xmm_reg) quant,
        shift = in(xmm_reg) shift,
        pairs = const PAIRS,
        // Before which codes there is a refill, and for each code what `refills` and `behind` say.
        when = const match G { 2 => 0x55, 3 => 0x49, _ => 0x11 },
        refills = const match G { 2 => 0x4433_2211, 3 => 0x3322_2111, _ => 0x2222_1111 },
        behind = const match G { 2 => 0x0101_0101, 3 => 0x0101_2012, _ => 0x0123_0123 },
        near = const offset_of!(State, near),
        sums = const offset_of!(State, sums),
        half = const offset_of!(State, half),
        one = const offset_of!(State, one),
        ones = const offset_of!(State, ones),
        limit = const offset_of!(State, limit),
        over = const offset_of!(State, over),
        first = const offset_of!(State, first),
        second = const offset_of!(State, second),
        pack = const offset_of!(State, pack),
        least = const offset_of!(State, kind.least),
        more = const offset_of!(State, kind.more),
        step = const offset_of!(State, kind.step),
        low = const offset_of!(State, kind.low),
        high = const offset_of!(State, kind.high),
        steps = const offset_of!(State, steps),
        longest = const offset_of!(State, longest),
        end = const offset_of!(State, end),
        stop = const offset_of!(State, stop),
        options(nostack),
    );
    why as u32
}

/// Predict `n` times eight samples whose codes have been read, but no more once a prediction ran over.
/// Whether none did.
#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn alone<const PAIRS: usize>(s: &mut State, at: &mut Place, n: usize, quant: __m128i, shift: __m128i) -> bool {
    let left: u64;
    asm!(
        "vmovdqa {f}, ymmword ptr [{s} + {sums}]",
        "vpxor {g}, {g}, {g}",
        ".p2align 5",
        "2:",
        concat!(
            near!(begin),
            near!(0), far!(0), near!(1), far!(1), near!(2), far!(2), near!(3), far!(3),
            near!(4), far!(4), near!(5), far!(5), near!(6), far!(6), near!(7), far!(7),
            near!(end),
        ),
        "sub {n}, 1",
        "jnz 2b",
        "vpaddd {f}, {f}, {g}",
        "vmovdqa ymmword ptr [{s} + {sums}], {f}",
        "98:",
        s = in(reg) s,
        n = inout(reg) n as u64 => left,
        o = inout(reg) at.to,
        h = inout(reg) at.past,
        a = out(ymm_reg) _,
        b = out(ymm_reg) _,
        f = out(ymm_reg) _,
        g = out(ymm_reg) _,
        k = out(ymm_reg) _,
        m = out(ymm_reg) _,
        r = out(ymm_reg) _,
        u = out(ymm_reg) _,
        x = out(ymm_reg) _,
        quant = in(xmm_reg) quant,
        shift = in(xmm_reg) shift,
        pairs = const PAIRS,
        near = const offset_of!(State, near),
        sums = const offset_of!(State, sums),
        half = const offset_of!(State, half),
        one = const offset_of!(State, one),
        ones = const offset_of!(State, ones),
        limit = const offset_of!(State, limit),
        over = const offset_of!(State, over),
        first = const offset_of!(State, first),
        second = const offset_of!(State, second),
        pack = const offset_of!(State, pack),
        options(nostack),
    );
    left == 0
}

impl State {
    /// Lay the taps out for the assembly.
    #[target_feature(enable = "avx2")]
    unsafe fn new(f: &Filter) -> Self {
        let shuffle = |b: [u8; 4]| std::array::from_fn(|i| b[i % 4]);
        let mut s = Self {
            pairs: [[0; 16]; MOST_TAPS / 2],
            near: [[0; 16]; 3],
            sums: [0; 8],
            half: [1 << (f.quant - 1); 8],
            one: [1; 8],
            ones: [-1; 8],
            limit: [8192; 8],
            over: [!16383; 8],
            first: shuffle([0, 1, 4, 5]),
            second: shuffle([8, 9, 12, 13]),
            pack: std::array::from_fn(|i| if i < 8 { (i as u8 / 2) * 4 + (i as u8 & 1) } else { 0x80 }),
            kind: KIND[0],
            steps: [0; 8],
            longest: 0,
            end: std::ptr::null(),
            stop: std::ptr::null(),
        };
        // By how far back their samples are, with zeros on both sides.
        let mut taps = [0i16; 8 + MOST_TAPS + 24];
        taps[8 + 1..][..f.count].iter_mut().zip(f.taps[..f.count].iter().rev()).for_each(|(to, t)| *to = *t);
        for (j, near) in s.near.iter_mut().enumerate() {
            for i in 0..16 {
                near[i] = if i % 2 == 0 && i / 2 % 4 > j { taps[8 + i / 2 % 4 - j] } else { 0 };
            }
        }
        for (k, to) in s.pairs[..f.count.next_multiple_of(8) / 2].iter_mut().enumerate() {
            let older = _mm_loadu_si128(taps.as_ptr().add(8 + 2 + 2 * k).cast());
            let newer = _mm_loadu_si128(taps.as_ptr().add(8 + 1 + 2 * k).cast());
            let (low, high) = (_mm_unpacklo_epi16(older, newer), _mm_unpackhi_epi16(older, newer));
            _mm256_store_si256(to.as_mut_ptr().cast(), _mm256_set_m128i(high, low));
        }
        s
    }

    /// Put the last eight codes together.
    #[target_feature(enable = "avx2")]
    unsafe fn put_together(&mut self, k: usize, at: &Place) {
        let load = |v: *const i32| _mm256_load_si256(v.cast());
        let last = at.codes.sub(8);
        let said = _mm256_broadcastsi128_si256(_mm_loadu_si128(at.said.sub(8).cast()));
        let add = _mm256_madd_epi16(_mm256_shuffle_epi8(said, load(self.kind.spread.as_ptr().cast())), load(self.kind.up.as_ptr()));
        let high = _mm_cvtsi32_si128(self.kind.high as i32);
        let bits = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(last.cast()), high), load(self.kind.mask.as_ptr()));
        _mm256_storeu_si256(last.cast(), _mm256_add_epi32(bits, add));
        if self.longest != 0 {
            let bits: [i32; 8] = std::mem::transmute(bits);
            let step = codes::kind(k)[2];
            for i in (0..8).filter(|i| self.longest >> i & 1 != 0) {
                *last.add(i) = (bits[i] as u32).wrapping_add(self.kind.longest).wrapping_add(step.wrapping_mul(self.steps[i])) as i32;
            }
            self.longest = 0;
        }
    }

    /// Sum up what the samples before `past` give to the eight from there on.
    #[target_feature(enable = "avx2")]
    unsafe fn begin(&mut self, pairs: usize, past: *const i16) {
        let mut sums = _mm256_load_si256(self.half.as_ptr().cast());
        for (k, taps) in self.pairs[..pairs].iter().enumerate() {
            let pair = _mm256_set1_epi32(past.sub(2 + 2 * k).cast::<i32>().read_unaligned());
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pair, _mm256_load_si256(taps.as_ptr().cast())));
        }
        _mm256_store_si256(self.sums.as_mut_ptr().cast(), sums);
    }

    /// Eight samples one by one, as predictions run over among them.
    #[cold]
    #[target_feature(enable = "avx2")]
    unsafe fn one_by_one(&mut self, f: &Filter, pairs: usize, at: &mut Place) {
        for _ in 0..8 {
            let past = std::slice::from_raw_parts(at.past.sub(f.count), f.count);
            let sum = past.iter().zip(&f.taps[..f.count]).fold(1i32 << (f.quant - 1), |s, (p, t)| s.wrapping_add(*p as i32 * *t as i32));
            let v = ((sum >> f.quant).clamp(-8192, 8191) << f.shift).wrapping_sub(unfold(*at.to as u32));
            *at.to = v;
            *at.past = (v >> f.shift) as i16;
            (at.to, at.past) = (at.to.add(1), at.past.add(1));
        }
        self.begin(pairs, at.past);
    }
}

/// What `Filter::run` does.
///
/// # Safety
/// The processor must have AVX2, BMI and BMI2. There must be room for 64 more samples behind the last.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub unsafe fn run(f: &mut Filter, bits: &mut Bits, segments: &Segments, plane: &mut [i32]) -> Result<()> {
    macro_rules! with {
        ($pairs:literal) => {
            all::<$pairs>(f, bits, segments, plane)
        };
    }
    let r = match f.count {
        ..=8 => with!(4),
        ..=16 => with!(8),
        ..=32 => with!(16),
        ..=48 => with!(24),
        ..=64 => with!(32),
        ..=80 => with!(40),
        ..=96 => with!(48),
        ..=128 => with!(64),
        ..=160 => with!(80),
        ..=192 => with!(96),
        ..=224 => with!(112),
        _ => with!(128),
    };
    _mm256_zeroupper();
    r
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
unsafe fn all<const PAIRS: usize>(f: &mut Filter, bits: &mut Bits, segments: &Segments, plane: &mut [i32]) -> Result<()> {
    let len: usize = segments.iter().map(|s| s.1).sum();
    ensure!(f.count + len + 8 <= plane.len() && f.past.len() >= LEAD + plane.len() + 8);
    let mut s = State::new(f);
    let (quant, shift) = (_mm_cvtsi32_si128(f.quant as i32), _mm_cvtsi32_si128(f.shift as i32));
    // Only this one from here on, for all of it.
    let base = plane.as_mut_ptr().add(f.count);
    f.said.resize(plane.len(), 0);
    let said = f.said.as_mut_ptr();
    let mut at = Place { word: 0, held: 0, from: std::ptr::null(), to: base, past: f.past.as_mut_ptr().add(LEAD + f.count), codes: base, said };
    s.begin(PAIRS, at.past);
    let data = bits.data();
    s.end = data.as_ptr().wrapping_add(data.len().saturating_sub(MARGIN));
    macro_rules! predict {
        ($n:expr) => {{
            let end = at.to.add(8 * $n);
            while at.to < end {
                let n = end.offset_from(at.to) as usize / 8;
                if !alone::<PAIRS>(&mut s, &mut at, n, quant, shift) {
                    s.one_by_one(f, PAIRS, &mut at);
                }
            }
        }};
    }
    for (k, len) in segments.iter() {
        s.kind = KIND[k];
        let stop = at.codes.add(len);
        while at.codes < stop {
            let ahead = at.codes.offset_from(at.to) as usize;
            let left = stop.offset_from(at.codes) as usize;
            if k == 0 {
                std::slice::from_raw_parts_mut(at.codes, left).fill(0);
                at.codes = stop;
            } else if ahead < LAG {
                let n = left.min((LAG - ahead).next_multiple_of(8));
                codes::read(bits, k, std::slice::from_raw_parts_mut(at.codes, n))?;
                at.codes = at.codes.add(n);
            } else if ahead >= LAG + 8 {
                predict!((ahead - LAG) / 8);
            } else if left >= 8 && s.kind.bits <= 21 && bits.at() / 8 + MARGIN <= data.len() {
                let word = |at: usize| data.as_ptr().add(at / 8).cast::<u64>().read_unaligned() >> (at % 8);
                *at.codes = (word(bits.at()) << s.kind.high) as i32;
                let pos = bits.at() + s.kind.low as usize;
                (at.word, at.held) = (word(pos), 56 - pos as u64 % 8);
                at.from = data.as_ptr().add(pos / 8 + 7);
                at.said = said.offset(at.codes.offset_from(base));
                s.stop = stop.wrapping_sub(8);
                let table = &TABLES[codes::table_of(k)];
                let why = match s.kind.bits {
                    ..=8 => woven::<PAIRS, 4>(&mut s, &mut at, table, quant, shift),
                    ..=12 => woven::<PAIRS, 3>(&mut s, &mut at, table, quant, shift),
                    _ => woven::<PAIRS, 2>(&mut s, &mut at, table, quant, shift),
                };
                bits.go_to(at.from.offset_from(data.as_ptr()) as usize * 8 - at.held as usize - s.kind.low as usize);
                s.put_together(k, &at);
                match why {
                    0 => {}
                    1 => s.one_by_one(f, PAIRS, &mut at),
                    _ => bail!("invalid TAK code"),
                }
            } else {
                let n = left.min(8);
                codes::read(bits, k, std::slice::from_raw_parts_mut(at.codes, n))?;
                at.codes = at.codes.add(n);
            }
        }
        ensure!(!bits.over(), "truncated TAK frame");
    }
    let left = at.codes.offset_from(at.to) as usize;
    if left > 0 {
        predict!(left.div_ceil(8));
    }
    Ok(())
}

/// Read all codes with what these processors have.
///
/// # Safety
/// The processor must have BMI and BMI2.
#[target_feature(enable = "avx2,bmi1,bmi2")]
pub unsafe fn codes(bits: &mut Bits, segments: &Segments, out: &mut [i32]) -> Result<()> {
    codes::all_with(bits, segments, out)
}

/// What `filter::steps` does.
///
/// # Safety
/// The processor must have AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn steps(k: &[i32], taps: &mut [i32; MOST_TAPS]) {
    let Some(first) = k.first() else { return };
    assert!(k.len() <= MOST_TAPS);
    // Each step reads the taps of the one before and writes its own elsewhere, whole vectors with some past
    // the end, which count for nothing. There are zeros in front, as those are read from the other end too.
    #[repr(align(32))]
    struct Room([i32; 8 + MOST_TAPS + 8]);
    let mut rooms = [Room([0; 8 + MOST_TAPS + 8]), Room([0; 8 + MOST_TAPS + 8])];
    let [from, to] = &mut rooms;
    let (mut from, mut to) = (from.0.as_mut_ptr().add(8), to.0.as_mut_ptr().add(8));
    // All but the first two coefficients are multiples of 8, which leaves 7 bits of them. A tap of up to 24
    // bits is its lowest byte and the 16 bits above, and those times the coefficient and 256 times that are one
    // multiplication of pairs.
    let bytes = _mm256_setr_epi8(12, -1, 13, 14, 8, -1, 9, 10, 4, -1, 5, 6, 0, -1, 1, 2, 12, -1, 13, 14, 8, -1, 9, 10, 4, -1, 5, 6, 0, -1, 1, 2);
    let (half, middle, over) = (_mm256_set1_epi32(32), _mm256_set1_epi32((1 << 22) - 1), _mm256_set1_epi32(!0x7f_ffff));
    // Once a tap is so large that its product may need more than 32 bits, all others are whole ones, which wrap.
    let mut large = false;
    let whole = _mm256_set1_epi32(256);
    *from = first * 64;
    if k.len() > 1 {
        let by = |v: i32| k[1].wrapping_mul(v).wrapping_add(256) >> 9;
        *from = (*from).wrapping_add(by(*from));
        *from.add(1) = k[1] * 64;
    }
    for i in 2..k.len() {
        // The eight from `$j` on: `$part` is what they get of `$other`, the eight that end with the last but `$j`.
        macro_rules! eight {
            ($j:expr, $own:ident, $other:ident, $part:expr) => {
                let $own = _mm256_load_si256(from.add($j).cast());
                let $other = _mm256_permute4x64_epi64::<0x4e>(_mm256_loadu_si256(from.offset(i as isize - 8 - $j as isize).cast()));
                _mm256_store_si256(to.add($j).cast(), _mm256_add_epi32($own, $part));
            };
        }
        // From both ends to the middle, so that nothing is read that was only just written.
        macro_rules! all {
            ($own:ident, $other:ident, $part:expr) => {
                let (mut j, mut l) = (0, (i - 1) & !7);
                while j < l {
                    eight!(j, $own, $other, $part);
                    eight!(l, $own, $other, $part);
                    (j, l) = (j + 8, l - 8);
                }
                if j == l {
                    eight!(j, $own, $other, $part);
                }
            };
        }
        // Those at the end of many are often 0.
        if k[i] != 0 {
            if !large {
                let by = _mm256_set1_epi32((k[i] << 5 << 16) | (k[i] >> 3 & 0xffff));
                let mut seen = _mm256_setzero_si256();
                all!(own, other, {
                    // Those past the end are zeros, or came from some that were looked at.
                    seen = _mm256_or_si256(seen, _mm256_add_epi32(own, middle));
                    _mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_madd_epi16(_mm256_shuffle_epi8(other, bytes), by), half))
                });
                large = _mm256_testz_si256(seen, over) == 0;
            }
            if large {
                let by = _mm256_set1_epi32(k[i]);
                all!(own, other, _mm256_srai_epi32::<9>(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_shuffle_epi32::<0x1b>(other), by), whole)));
            }
            std::mem::swap(&mut from, &mut to);
        }
        *from.add(i) = k[i] * 64;
    }
    std::ptr::copy_nonoverlapping(from, taps.as_mut_ptr(), k.len());
}

/// What `pairs::undo` does.
///
/// # Safety
/// The processor must have AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn undo(p: &Pair, first: &mut [i32], second: &mut [i32]) {
    let (first, second) = (&mut first[1..], &mut second[1..]);
    match p.mode {
        6 => filtered(second, first, p),
        7 => filtered(first, second, p),
        _ => pairs::undo_with(p, first, second),
    }
}

/// What `pairs::filtered` does.
#[target_feature(enable = "avx2")]
unsafe fn filtered(to: &mut [i32], from: &[i32], p: &Pair) {
    assert_eq!(to.len(), from.len());
    let count = if p.long { 16 } else { 8 };
    pairs::ends(to, from, p, count);
    let all = to.len() - (count - 1);
    if p.long { middle::<8>(to, from, p, all) } else { middle::<4>(to, from, p, all) }
    // What is left of less than eight.
    let start = all & !7;
    if p.long { pairs::middle::<16>(to, from, p, start, all) } else { pairs::middle::<8>(to, from, p, start, all) }
}

/// What `pairs::middle` does with twice `PAIRS` taps for all whole eights of `n` samples.
#[target_feature(enable = "avx2")]
unsafe fn middle<const PAIRS: usize>(to: &mut [i32], from: &[i32], p: &Pair, n: usize) {
    const ROOM: usize = 256;
    // Each sample with the one after it.
    let mut both = [_mm256_setzero_si256(); (ROOM + 16) / 8];
    let both = both.as_mut_ptr().cast::<i32>();
    let shift = _mm_cvtsi32_si128(p.shift as i32);
    let mut taps = [_mm256_setzero_si256(); PAIRS];
    for (k, t) in taps.iter_mut().enumerate() {
        *t = _mm256_set1_epi32(p.taps[2 * k] as u16 as i32 | (p.taps[2 * k + 1] as i32) << 16);
    }
    let (low, high) = (_mm256_set1_epi32(-8192), _mm256_set1_epi32(8191));
    let mut at = 0;
    while at + 8 <= n {
        let len = (n - at).min(ROOM) & !7;
        // The last sample that counts. No pair begins with it: there may be nothing behind it.
        let last = len + 2 * PAIRS - 2;
        let mut i = 0;
        while i + 8 <= last {
            let v = from.as_ptr().add(at + i);
            let (one, next) = (_mm256_sra_epi32(_mm256_loadu_si256(v.cast()), shift), _mm256_sra_epi32(_mm256_loadu_si256(v.add(1).cast()), shift));
            _mm256_store_si256(both.add(i).cast(), _mm256_blend_epi16::<0xaa>(one, _mm256_slli_epi32::<16>(next)));
            i += 8;
        }
        while i < last {
            let v = |i: usize| from[at + i] >> p.shift;
            *both.add(i) = (v(i) & 0xffff) | v(i + 1) << 16;
            i += 1;
        }
        for i in (0..len).step_by(8) {
            let mut sum = _mm256_set1_epi32(1 << 9);
            for (k, t) in taps.iter().enumerate() {
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_loadu_si256(both.add(i + 2 * k).cast()), *t));
            }
            let part = _mm256_max_epi32(_mm256_min_epi32(_mm256_srai_epi32::<10>(sum), high), low);
            let to = to.as_mut_ptr().add(at + i + PAIRS).cast::<__m256i>();
            _mm256_storeu_si256(to, _mm256_sub_epi32(_mm256_sll_epi32(part, shift), _mm256_loadu_si256(to)));
        }
        at += len;
    }
}

/// What `pairs::interleave` does, to `out`, which has room for all of it.
///
/// # Safety
/// The processor must have AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn interleave(planes: &[&[i32]], up: &[u32; 6], out: *mut i32) {
    let n = planes[0].len();
    let whole = n & !7;
    let mut shift = [_mm_setzero_si128(); 6];
    for (shift, up) in shift.iter_mut().zip(up) {
        *shift = _mm_cvtsi32_si128(*up as i32);
    }
    macro_rules! load {
        ($c:expr, $i:expr) => {
            _mm256_sll_epi32(_mm256_loadu_si256(planes[$c].as_ptr().add($i).cast()), shift[$c])
        };
    }
    macro_rules! store {
        ($at:expr, $v:expr) => {
            _mm256_storeu_si256(out.add($at).cast(), $v)
        };
    }
    match planes.len() {
        1 => {
            for i in (0..whole).step_by(8) {
                store!(i, load!(0, i));
            }
        }
        2 => {
            for i in (0..whole).step_by(8) {
                let (a, b) = (load!(0, i), load!(1, i));
                let (low, high) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
                store!(2 * i, _mm256_permute2x128_si256::<0x20>(low, high));
                store!(2 * i + 8, _mm256_permute2x128_si256::<0x31>(low, high));
            }
        }
        count => {
            // Four channels as four frames in each half, the others beside them in the same way. Each frame is
            // written with some past its end, which the next one covers.
            let none = _mm256_setzero_si256();
            // The last eight frames would be written past the end.
            for i in (0..whole.saturating_sub(8)).step_by(8) {
                let d = if count > 3 { load!(3, i) } else { none };
                let (a, b, c) = (load!(0, i), load!(1, i), load!(2, i));
                let (ab0, ab1) = (_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
                let (cd0, cd1) = (_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
                let left = [_mm256_unpacklo_epi64(ab0, cd0), _mm256_unpackhi_epi64(ab0, cd0), _mm256_unpacklo_epi64(ab1, cd1), _mm256_unpackhi_epi64(ab1, cd1)];
                if count > 4 {
                    let f = if count > 5 { load!(5, i) } else { none };
                    let e = load!(4, i);
                    let (low, high) = (_mm256_unpacklo_epi32(e, f), _mm256_unpackhi_epi32(e, f));
                    let right = [low, _mm256_unpackhi_epi64(low, low), high, _mm256_unpackhi_epi64(high, high)];
                    for f in 0..4 {
                        let at = out.add((i + f) * count);
                        _mm_storeu_si128(at.cast(), _mm256_castsi256_si128(left[f]));
                        _mm_storel_epi64(at.add(4).cast(), _mm256_castsi256_si128(right[f]));
                    }
                    for f in 0..4 {
                        let at = out.add((i + 4 + f) * count);
                        _mm_storeu_si128(at.cast(), _mm256_extracti128_si256::<1>(left[f]));
                        _mm_storel_epi64(at.add(4).cast(), _mm256_extracti128_si256::<1>(right[f]));
                    }
                } else {
                    for (f, v) in left.iter().enumerate() {
                        _mm_storeu_si128(out.add((i + f) * count).cast(), _mm256_castsi256_si128(*v));
                    }
                    for (f, v) in left.iter().enumerate() {
                        _mm_storeu_si128(out.add((i + 4 + f) * count).cast(), _mm256_extracti128_si256::<1>(*v));
                    }
                }
            }
        }
    }
    let done = if planes.len() > 2 { whole.saturating_sub(8) } else { whole };
    for i in done..n {
        for (c, plane) in planes.iter().enumerate() {
            *out.add(i * planes.len() + c) = *plane.get_unchecked(i) << up[c];
        }
    }
}
