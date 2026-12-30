//! Samples of all kinds on their way into a stream's stages and out of them, each rounded once at most. barfoo's own.

use super::simd::Real;

/// Samples that a stream of `T` takes in.
pub(crate) trait Goes<T>: Copy {
    /// In what the stages work in.
    fn level<S: Real>(self) -> S;
    /// Does the first of `n` samples, `step` apart, with vectors where that is faster than what the compiler makes, and tells how many.
    ///
    /// # Safety
    /// They must be there, `to` have room for them and the processor AVX2 and FMA.
    unsafe fn vectors<S: Real>(_from: *const Self, _step: usize, _n: usize, _to: *mut S) -> usize {
        0
    }
}

/// Samples that a stream of `T` gives.
pub(crate) trait Comes<T>: Copy {
    fn of<S: Into<f64>>(x: S) -> Self;
    /// Puts the first of `n` frames of all channels side by side with vectors, where there are some for it, and tells how many.
    ///
    /// # Safety
    /// They must be there, `to` have room for them and the processor AVX2 and FMA.
    unsafe fn rows<S: Real>(_from: &[*const S], _n: usize, _to: *mut Self) -> usize {
        0
    }
}

macro_rules! goes {
    ($($i:ident, $t:ty, $x:ident => $do:expr, $single:expr;)*) => {
        $(impl Goes<$t> for $i {
            #[inline(always)]
            fn level<S: Real>(self) -> S {
                let $x = self;
                // An f32 needs no detour, and is the same without.
                S::of(if size_of::<S>() == 4 { f64::from($single) } else { $do })
            }
            goes!(@$i);
        })*
    };
    (@i32) => {
        #[cfg(target_arch = "x86_64")]
        unsafe fn vectors<S: Real>(from: *const i32, step: usize, n: usize, to: *mut S) -> usize {
            if size_of::<S>() == 8 { x86::doubles(from, step, n, to.cast()) } else { x86::floats(from, step, n, to.cast()) }
        }
    };
    (@$i:ident) => {};
}
goes! {
    f32, f32, x => f64::from(x), x;
    f64, f64, x => x, x as f32;
    i32, f32, x => f64::from(x) / 2147483648., x as f32 / 2147483648.;
    i16, f32, x => f64::from(x) / 32768., f32::from(x) / 32768.;
    u8, f32, x => (f64::from(x) - 128.) / 128., (f32::from(x) - 128.) / 128.;
    i64, f64, x => x as f64 / 9223372036854775808., (x as f64 / 9223372036854775808.) as f32;
}

impl Comes<f32> for f32 {
    #[inline(always)]
    fn of<S: Into<f64>>(x: S) -> f32 {
        x.into() as f32
    }
}

impl Comes<f64> for f64 {
    #[inline(always)]
    fn of<S: Into<f64>>(x: S) -> f64 {
        x.into()
    }
}

macro_rules! whole {
    ($($t:ty)*) => {
        $(impl Comes<$t> for i32 {
            /// `(x * 2147483648.).round_ties_even() as i32`, so that every processor has vectors for it: numbers of this size plus 1.5 * 2^52 have
            /// their whole part in the lowest bits, rounded as wanted.
            #[inline(always)]
            fn of<S: Into<f64>>(x: S) -> i32 {
                let x = x.into();
                let x = if x == x { x * 2147483648. } else { 0. };
                let x = if x < 2147483647. { x } else { 2147483647. };
                let x = if x > -2147483648. { x } else { -2147483648. };
                (x + 6755399441055744.).to_bits() as i32
            }
            #[cfg(target_arch = "x86_64")]
            unsafe fn rows<S: Real>(from: &[*const S], n: usize, to: *mut i32) -> usize {
                // SAFETY: a pointer is a pointer.
                if size_of::<S>() == 8 { x86::from_doubles(std::mem::transmute::<&[*const S], &[*const f64]>(from), n, to) } else { x86::from_floats(std::mem::transmute::<&[*const S], &[*const f32]>(from), n, to) }
            }
        })*
    };
}
whole!(f32 f64);

/// Where the samples of a stream's channels are, at any address.
pub(crate) enum Input<'a, I> {
    /// All channels' in turn.
    Frames(*const I),
    /// Each channel's by themselves.
    Planes(&'a [*const I]),
}

impl<I> Input<'_, I> {
    /// The first sample of one of `ch` channels, and how far it is to the next.
    pub(super) fn channel(&self, c: usize, ch: usize) -> (*const I, usize) {
        match self {
            Input::Frames(p) => (p.wrapping_add(c), ch),
            Input::Planes(p) => (p[c], 1),
        }
    }
}

/// Compiles loops for AVX2 as well. `wide` may only be true where the processor has it.
macro_rules! twice {
    ($(#[$doc:meta])* fn $name:ident<$($g:ident),*>($($arg:ident: $type:ty),*) where [$($bounds:tt)*] $body:block) => {
        $(#[$doc])*
        pub(super) unsafe fn $name<$($g),*>($($arg: $type,)* wide: bool) where $($bounds)* {
            #[inline(always)]
            unsafe fn body<$($g),*>($($arg: $type),*) where $($bounds)* $body
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn vectors<$($g),*>($($arg: $type),*) where $($bounds)* {
                body::<$($g),*>($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            if wide {
                return vectors::<$($g),*>($($arg),*);
            }
            let _ = wide;
            body::<$($g),*>($($arg),*)
        }
    };
}

twice! {
    /// One channel's samples, `step` apart, for the stages.
    fn take_plain<I, T, S>(from: *const I, step: usize, n: usize, to: *mut S) where [I: Goes<T>, S: Real] {
        // A loop of its own for a step that is known has vectors.
        match step {
            1 => (0..n).for_each(|i| *to.add(i) = from.add(i).read_unaligned().level()),
            2 => (0..n).for_each(|i| *to.add(i) = from.add(2 * i).read_unaligned().level()),
            _ => (0..n).for_each(|i| *to.add(i) = from.add(step * i).read_unaligned().level()),
        }
    }
}

twice! {
    /// The reverse of `take`.
    fn put<S, T, O>(from: *const S, n: usize, to: *mut O, step: usize) where [S: Real + Into<f64>, O: Comes<T>] {
        if step == 1 {
            (0..n).for_each(|i| to.add(i).write(O::of(*from.add(i))));
        } else {
            (0..n).for_each(|i| to.add(step * i).write(O::of(*from.add(i))));
        }
    }
}

twice! {
    /// Two channels at once.
    fn weave<S, T, O>(left: *const S, right: *const S, n: usize, to: *mut O) where [S: Real + Into<f64>, O: Comes<T>] {
        for i in 0..n {
            to.add(2 * i).write(O::of(*left.add(i)));
            to.add(2 * i + 1).write(O::of(*right.add(i)));
        }
    }
}

/// One channel's samples, `step` apart, for the stages.
///
/// # Safety
/// They must be there, `to` have room for them, and `wide` be only true where the processor has AVX2 and FMA.
pub(super) unsafe fn take<I: Goes<T>, T, S: Real>(from: *const I, step: usize, n: usize, to: *mut S, wide: bool) {
    let done = if wide { I::vectors(from, step, n, to) } else { 0 };
    take_plain::<I, T, S>(from.wrapping_add(done * step), step, n - done, to.add(done), wide);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::quantise::{rows, Four};
    use std::arch::x86_64::*;

    /// Whole numbers to `f64`. Those of four frames are in the lower halves of 64 bits each: with the bits of 2^21 above them they are
    /// numbers between that and 2^21 + 2.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn doubles(from: *const i32, step: usize, n: usize, to: *mut f64) -> usize {
        let (above, sign, middle) = (_mm256_set1_epi64x(2097152f64.to_bits() as i64), _mm256_set1_epi64x(1 << 31), _mm256_set1_pd(2097153.));
        let mut i = 0;
        macro_rules! all {
            ($last:expr, $at:ident => $load:expr) => {
                while i + $last <= n {
                    let $at = from.add(i * step);
                    let x = _mm256_xor_si256(_mm256_blend_epi32::<0b1010_1010>($load, above), sign);
                    _mm256_storeu_pd(to.add(i), _mm256_sub_pd(_mm256_castsi256_pd(x), middle));
                    i += 4;
                }
            };
        }
        match step {
            1 => all!(4, p => _mm256_cvtepu32_epi64(_mm_loadu_si128(p.cast()))),
            // The number after the last one belongs to a frame that is there.
            2 => all!(5, p => _mm256_loadu_si256(p.cast())),
            _ => all!(4, p => {
                let (a, b) = (_mm_loadu_si32(p.cast()), _mm_loadu_si32(p.add(step).cast()));
                let (c, d) = (_mm_loadu_si32(p.add(2 * step).cast()), _mm_loadu_si32(p.add(3 * step).cast()));
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_unpacklo_epi64(a, b)), _mm_unpacklo_epi64(c, d))
            }),
        }
        i
    }

    /// The same to `f32`, only for two channels.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn floats(from: *const i32, step: usize, n: usize, to: *mut f32) -> usize {
        let mut i = 0;
        while step == 2 && i + 9 <= n {
            let (a, b) = (_mm256_loadu_ps(from.add(2 * i).cast()), _mm256_loadu_ps(from.add(2 * i + 8).cast()));
            let x = _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)));
            _mm256_storeu_ps(to.add(i), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_castpd_si256(x)), _mm256_set1_ps(1. / 2147483648.)));
            i += 8;
        }
        i
    }

    /// The nearest whole numbers. What isn't a number is 0, and what is too low becomes the least by itself.
    struct Doubles;
    impl Four for Doubles {
        type From = f64;
        #[inline(always)]
        unsafe fn four(p: *const f64) -> __m128i {
            let x = _mm256_loadu_pd(p);
            let x = _mm256_mul_pd(_mm256_and_pd(x, _mm256_cmp_pd::<_CMP_ORD_Q>(x, x)), _mm256_set1_pd(2147483648.));
            _mm256_cvtpd_epi32(_mm256_min_pd(x, _mm256_set1_pd(2147483647.)))
        }
    }
    struct Floats;
    impl Four for Floats {
        type From = f32;
        #[inline(always)]
        unsafe fn four(p: *const f32) -> __m128i {
            let (x, one) = (_mm_loadu_ps(p), _mm_set1_ps(2147483648.));
            let x = _mm_mul_ps(_mm_and_ps(x, _mm_cmpord_ps(x, x)), one);
            // What is too high becomes the least, which is one more than the largest.
            _mm_xor_si128(_mm_cvtps_epi32(x), _mm_castps_si128(_mm_cmpge_ps(x, one)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn from_doubles(from: &[*const f64], n: usize, to: *mut i32) -> usize {
        rows::<Doubles>(from, n, to)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn from_floats(from: &[*const f32], n: usize, to: *mut i32) -> usize {
        rows::<Floats>(from, n, to)
    }
}
