// Part of barfoo's DTS decoder, under the GNU Lesser General Public License, version 2.1 or later:
// see COPYING.DTS at the root of this repository for the full text.

//! Assembly for x86-64 processors with BMI2, where the compiler needs more registers than there are.

use super::bits::{unfold, Two};
use std::arch::asm;

/// The most codes of a row at a time.
pub const MOST: usize = 512;
/// So many bytes behind the first row's codes are the second one's. Not a multiple of 4096, for the processor to tell them apart.
macro_rules! row { () => { 2112 } }
const ROW: usize = row!() / 4;

/// One code of a row, to `$to`, still with the one that ends its zeros. `$bits` are those to come.
macro_rules! code {
    ($bits:literal, $zeros:literal, $k:literal, $k1:literal, $rest:literal, $to:expr) => {
        concat!(
            "lzcnt ", $zeros, ", ", $bits, "\n",
            "shlx ", $bits, ", ", $bits, ", ", $zeros, "\n",
            "shlx ", $zeros, ", ", $zeros, ", ", $k, "\n",
            "shrx rdx, ", $bits, ", ", $rest, "\n",
            "shlx ", $bits, ", ", $bits, ", ", $k1, "\n",
            "add rdx, ", $zeros, "\n",
            "mov dword ptr [", $to, "], edx\n",
        )
    };
}

/// Load the bits from the byte that is `$on` behind the one `$at` is in.
macro_rules! load {
    ($bits:literal, $at:literal, $shift:literal, $on:literal) => {
        concat!(
            "mov ", $bits, ", ", $at, "\n",
            "mov ", $shift, ", ", $at, "\n",
            "shr ", $bits, ", 3\n",
            "and ", $shift, ", 7\n",
            "movbe ", $bits, ", qword ptr [rsi + ", $bits, " + ", $on, "]\n",
            "shlx ", $bits, ", ", $bits, ", ", $shift, "\n",
        )
    };
}

/// Go on by what was read of `$bits`, `$n`, and fill them up again from `$more`, which begins 56 bits behind them.
macro_rules! fill {
    ($bits:literal, $n:literal, $at:literal, $more:literal) => {
        concat!(
            "mov edx, 56\n",
            "blsr ", $bits, ", ", $bits, "\n",
            "sub rdx, ", $n, "\n",
            "add ", $at, ", ", $n, "\n",
            "shrx rdx, qword ptr [", $more, "], rdx\n",
            "or ", $bits, ", rdx\n",
            "or ", $bits, ", 1\n",
        )
    };
}

macro_rules! two {
    ($name:ident: $size:literal, $($to:literal)*) => {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,movbe")]
        unsafe fn $name(two: &mut Two, to: *mut i32) -> bool {
            let stopped: *mut i32;
            asm!(
                "push rbx",
                "push rbp",
                "push rdi",
                "push qword ptr [rdi + 56]",
                "mov rsi, qword ptr [rdi]",
                "mov r8, qword ptr [rdi + 8]",
                "mov r9, qword ptr [rdi + 16]",
                "mov r10, qword ptr [rdi + 24]",
                "mov r13, qword ptr [rdi + 32]",
                "mov rdi, rax",
                "lea r11, [r10 + 1]",
                "lea r14, [r13 + 1]",
                "mov r12d, 63",
                "mov r15d, 63",
                "sub r12, r10",
                "sub r15, r13",
                "sub rsp, 16",
                load!("rax", "r8", "rcx", "0"),
                load!("rbx", "r9", "rcx", "0"),
                "or rax, 1",
                "or rbx, 1",
                ".p2align 5",
                "2:",
                // What the bits after these are made of is loaded long before they are needed.
                load!("rdx", "r8", "rcx", "7"),
                "mov qword ptr [rsp], rdx",
                load!("rdx", "r9", "rbp", "7"),
                "mov qword ptr [rsp + 8], rdx",
                // By turns, as so few instructions can wait at a time that one row's would keep the other's out.
                $(
                    code!("rax", "rcx", "r10", "r11", "r12", concat!("rdi + ", $to)),
                    code!("rbx", "rbp", "r13", "r14", "r15", concat!("rdi + ", row!(), " + ", $to)),
                )*
                "tzcnt rcx, rax",
                "tzcnt rbp, rbx",
                "cmp ecx, 56",
                "ja 3f",
                "cmp ebp, 56",
                "ja 3f",
                fill!("rax", "rcx", "r8", "rsp"),
                fill!("rbx", "rbp", "r9", "rsp + 8"),
                concat!("add rdi, ", $size),
                "dec qword ptr [rsp + 16]",
                "jnz 2b",
                "xor eax, eax",
                "jmp 5f",
                "3:",
                "mov eax, 1",
                "5:",
                "add rsp, 16",
                "pop rcx",
                "pop rdx",
                "mov qword ptr [rdx + 8], r8",
                "mov qword ptr [rdx + 16], r9",
                "mov qword ptr [rdx + 56], rcx",
                "pop rbp",
                "pop rbx",
                inout("rdi") two as *mut Two => _, inout("rax") to => stopped, out("rcx") _, out("rdx") _, out("rsi") _, out("r8") _, out("r9") _,
                out("r10") _, out("r11") _, out("r12") _, out("r13") _, out("r14") _, out("r15") _,
            );
            !stopped.is_null()
        }
    };
}

two!(groups_2: 8, 0 4);
two!(groups_3: 12, 0 4 8);
two!(groups_4: 16, 0 4 8 12);
two!(groups_5: 20, 0 4 8 12 16);
two!(groups_6: 24, 0 4 8 12 16 20);
two!(groups_7: 28, 0 4 8 12 16 20 24);
two!(groups_8: 32, 0 4 8 12 16 20 24 28);

/// Read `two.groups` groups of `N` codes, 2 to 8, of both rows by turns, and unfold them. When a code of either row is too
/// long it stops before that group, and gives true.
///
/// # Safety
/// BMI2 and MOVBE must be there, `N` times `groups` be no more than `MOST`, and there must be room for as many codes in each
/// row. Of the data there must be 8 bytes a group from where each is at, and 8 more.
#[inline(always)]
pub unsafe fn groups<const N: usize>(two: &mut Two) -> bool {
    debug_assert!(N * two.groups as usize <= MOST);
    let mut buffer = std::mem::MaybeUninit::<[i32; 2 * ROW]>::uninit();
    let from = buffer.as_mut_ptr().cast::<i32>();
    let all = two.groups;
    let stopped = match N {
        2 => groups_2(two, from),
        3 => groups_3(two, from),
        4 => groups_4(two, from),
        5 => groups_5(two, from),
        6 => groups_6(two, from),
        7 => groups_7(two, from),
        8 => groups_8(two, from),
        _ => unreachable!(),
    };
    let done = N * (all - two.groups) as usize;
    for i in 0..2 {
        let codes = std::slice::from_raw_parts(from.add(i * ROW), done);
        for (to, v) in std::slice::from_raw_parts_mut(two.to[i], done).iter_mut().zip(codes) {
            *to = unfold((*v as u32).wrapping_sub(1 << two.k[i]));
        }
        two.to[i] = two.to[i].add(done);
    }
    stopped
}
