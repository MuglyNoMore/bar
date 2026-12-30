//! What kind of core a thread is on, and macros that lay out assembly for it.

/// What assembly has different orders of instructions for.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Core {
    /// Larger cores, as the Cortex-A76.
    #[default]
    Large,
    /// Those with SVE, up to the A720.
    A715,
    /// The largest, from the X2 to the X4.
    X3,
    /// Small cores that run instructions in the order given, up to two at a time.
    A55,
    /// The same, but up to three at a time, with quick loads of whole vectors.
    A510,
}

/// Whether the thread is on one of the small cores that run instructions in the order given: some
/// arrangements that keep a larger core busy only hold those up.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn in_order() -> bool {
    matches!(core(), Core::A55 | Core::A510)
}

/// The kind of core the thread is on. Threads move between cores, so this is to be asked again now
/// and then; the kernel answers, in about a microsecond.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn core() -> Core {
    #[cfg(test)]
    if let Some(core) = TAKEN_FOR.get() {
        return core;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        extern "C" {
            fn getauxval(kind: std::ffi::c_ulong) -> std::ffi::c_ulong;
        }
        const AT_HWCAP: std::ffi::c_ulong = 16;
        const HWCAP_CPUID: std::ffi::c_ulong = 1 << 11;
        // SAFETY: that flag says that the kernel answers for this register.
        let id = unsafe {
            if getauxval(AT_HWCAP) & HWCAP_CPUID == 0 {
                return Core::Large;
            }
            let id: u64;
            std::arch::asm!("mrs {}, midr_el1", out(reg) id, options(nomem, nostack, preserves_flags));
            id
        };
        match (id >> 24 & 0xff, id >> 4 & 0xfff) {
            // ARM's Cortex-A53, A35 and A55.
            (0x41, 0xd03 | 0xd04 | 0xd05) => Core::A55,
            // Qualcomm's names for the A53 and the A55.
            (0x51, 0x801 | 0x803 | 0x805) => Core::A55,
            // The A510 and the A520.
            (0x41, 0xd46 | 0xd80) => Core::A510,
            // The A710, A715 and A720.
            (0x41, 0xd47 | 0xd4d | 0xd81) => Core::A715,
            // The X2, X3 and X4.
            (0x41, 0xd48 | 0xd4e | 0xd82) => Core::X3,
            _ => Core::Large,
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    Core::Large
}
#[cfg(test)]
thread_local! {
    /// Another core than the one a test runs on.
    static TAKEN_FOR: std::cell::Cell<Option<Core>> = const { std::cell::Cell::new(None) };
}

/// `core` for what is done very often: it is only asked now and then.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn core_lately() -> Core {
    #[cfg(test)]
    if let Some(core) = TAKEN_FOR.get() {
        return core;
    }
    use std::cell::Cell;
    thread_local! {
        /// How many times the answer still counts, and the answer.
        static LAST: Cell<(u32, Core)> = const { Cell::new((0, Core::Large)) };
    }
    LAST.with(|last| {
        let (left, core) = match last.get() {
            (0, _) => (256, core()),
            known => known,
        };
        last.set((left - 1, core));
        core
    })
}

/// Whether `vpmulld` is a slow way to multiply, as on all Intel's processors: two steps and 10 cycles,
/// where `vpmaddwd` and `vpmuldq` take one and 5. AMD's do it as fast as those.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn slow_vpmulld() -> bool {
    static SLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SLOW.get_or_init(|| {
        let id = std::arch::x86_64::__cpuid(0);
        [id.ebx, id.edx, id.ecx].map(u32::to_le_bytes).as_flattened() == b"GenuineIntel"
    })
}

/// The lines of a list of instructions.
#[cfg(target_arch = "aarch64")]
macro_rules! straight {
    ([$($line:literal)*]) => { concat!($($line, "\n"),*) };
}
/// The lines of two lists by turns, and then what is left of the longer one.
#[cfg(target_arch = "aarch64")]
macro_rules! woven {
    ([$a:literal $($more_a:literal)*] [$b:literal $($more_b:literal)*]) => {
        concat!($a, "\n", $b, "\n", woven!([$($more_a)*] [$($more_b)*]))
    };
    ([$($a:literal)*] []) => { straight!([$($a)*]) };
    ([] [$($b:literal)*]) => { straight!([$($b)*]) };
}
/// The same with two lines of the first list to one of the second, which must be the shorter by half.
#[cfg(target_arch = "aarch64")]
macro_rules! woven_two {
    ([$a:literal $b:literal $($more:literal)*] [$c:literal $($more_c:literal)*]) => {
        concat!($a, "\n", $b, "\n", $c, "\n", woven_two!([$($more)*] [$($more_c)*]))
    };
    ([$($a:literal)*] []) => { straight!([$($a)*]) };
}
#[cfg(target_arch = "aarch64")]
pub(crate) use {straight, woven, woven_two};

/// Runs a test with the code for each kind of core, all of which any can run.
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) fn on_all_cores(test: impl Fn()) {
    for core in [Core::Large, Core::A715, Core::X3, Core::A55, Core::A510] {
        TAKEN_FOR.set(Some(core));
        test();
    }
    TAKEN_FOR.set(None);
}
