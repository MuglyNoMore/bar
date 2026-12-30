//! Loops over samples that the compiler makes vectors of.

/// Compiles a function for AVX2 as well, which runs where the processor has it.
macro_rules! vectors {
    ($(#[$doc:meta])* $see:vis fn $name:ident $(<const $n:ident: usize>)? ($($arg:ident: $type:ty),*) $(-> $out:ty)? $body:block) => {
        $(#[$doc])*
        $see fn $name $(<const $n: usize>)? ($($arg: $type),*) $(-> $out)? {
            #[inline(always)]
            fn plain $(<const $n: usize>)? ($($arg: $type),*) $(-> $out)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn wide $(<const $n: usize>)? ($($arg: $type),*) $(-> $out)? {
                    plain $(::<$n>)? ($($arg),*)
                }
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has it.
                    return unsafe { wide $(::<$n>)? ($($arg),*) };
                }
            }
            plain $(::<$n>)? ($($arg),*)
        }
    };
}
pub(crate) use vectors;
