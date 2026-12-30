//! What the resampler's loops are made of: vectors of four or eight samples, for processors with AVX2 and FMA, and
//! arrays of four that the compiler makes into whatever the processor has. barfoo's own.

use std::ops::{Add, Deref, DerefMut, Mul, Neg, Sub};

pub trait Real: Copy + Default + PartialEq + Send + Sync + 'static + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self> {
    type Plain: Vector<S = Self>;
    #[cfg(target_arch = "x86_64")]
    type Wide: Vector<S = Self>;
    fn of(x: f64) -> Self;
    /// `self * b + c`, rounded once where the processor can.
    fn madd(self, b: Self, c: Self) -> Self;
}

/// Vectors are used as groups of four lanes. Everything that moves samples between lanes stays in a group, so that one
/// of eight lanes does two blocks at once where one of four does one.
///
/// All of it is put in place, so functions of `WIDE` vectors may only be called where AVX2 and FMA are enabled.
pub trait Vector: Copy {
    type S: Real;
    /// Lanes.
    const N: usize;
    /// Groups of four.
    const G: usize = Self::N / 4;
    /// Takes AVX2 and FMA.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    const WIDE: bool;
    /// How many numbers hold a constant for each of `G` blocks, as `each_block` reads it.
    const EACH: usize;
    /// The transform's loops, where there is assembly for them.
    const LOOPS: Option<Loops<Self::S>> = None;
    unsafe fn zero() -> Self;
    unsafe fn load(p: *const Self::S) -> Self;
    unsafe fn store(self, p: *mut Self::S);
    unsafe fn splat(p: *const Self::S) -> Self;
    #[inline(always)]
    unsafe fn each_block(p: *const Self::S) -> Self {
        Self::splat(p)
    }
    /// Groups that are `stride` samples apart, where there are several.
    #[inline(always)]
    unsafe fn load_groups(p: *const Self::S, _stride: usize) -> Self {
        Self::load(p)
    }
    #[inline(always)]
    unsafe fn store_groups(self, p: *mut Self::S, _stride: usize) {
        self.store(p)
    }
    unsafe fn add(self, b: Self) -> Self;
    unsafe fn sub(self, b: Self) -> Self;
    unsafe fn mul(self, b: Self) -> Self;
    /// `self * b + c`
    unsafe fn madd(self, b: Self, c: Self) -> Self;
    /// `c - self * b`
    unsafe fn nmadd(self, b: Self, c: Self) -> Self;
    /// `self * b - c`
    unsafe fn msub(self, b: Self, c: Self) -> Self;
    /// Rows and columns of four by four, in each group.
    unsafe fn turn(m: [Self; 4]) -> [Self; 4];
    /// `2 * G` blocks of eight one after another, in four vectors that begin `2 * N` samples apart. Vector `i` gets samples `2 * i` and
    /// `2 * i + 1` of each: in the lanes of a group those of block `g` and of block `g + G`.
    unsafe fn load_pairs(p: *const Self::S) -> [Self; 4];
    unsafe fn store_pairs(m: [Self; 4], p: *mut Self::S);
    /// Every second sample of two vectors: those that begin with the first, and the others.
    unsafe fn unzip(a: Self, b: Self) -> (Self, Self);
    /// The sums of the lanes of four vectors.
    unsafe fn sums(m: [Self; 4]) -> [Self::S; 4];
}

/// Loops over batches of blocks: where these are, how many batches, and the table.
pub struct Loops<S> {
    pub filter: Loop<S>,
    pub filter_down: Loop<S>,
    pub filter_up: Loop<S>,
}

type Loop<S> = unsafe fn(*mut S, usize, *const S);

macro_rules! real {
    ($t:ty, $wide:ty) => {
        impl Real for $t {
            type Plain = Plain<$t>;
            #[cfg(target_arch = "x86_64")]
            type Wide = $wide;
            #[inline(always)]
            fn of(x: f64) -> Self {
                x as $t
            }
            #[inline(always)]
            fn madd(self, b: Self, c: Self) -> Self {
                if FUSED { self.mul_add(b, c) } else { self * b + c }
            }
        }
    };
}
real!(f32, x86::Eight);
real!(f64, x86::Four);

/// Whether the portable code's processor multiplies and adds in one: others would call a slow function for it.
const FUSED: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct Plain<S>([S; 4]);

macro_rules! lanes {
    ($i:ident: $e:expr) => {{
        let $i = 0;
        let a = $e;
        let $i = 1;
        let b = $e;
        let $i = 2;
        let c = $e;
        let $i = 3;
        Plain([a, b, c, $e])
    }};
}

impl<S: Real> Vector for Plain<S> {
    type S = S;
    const N: usize = 4;
    const WIDE: bool = false;
    const EACH: usize = 1;
    #[inline(always)]
    unsafe fn zero() -> Self {
        Plain([S::default(); 4])
    }
    #[inline(always)]
    unsafe fn load(p: *const S) -> Self {
        Plain(p.cast::<[S; 4]>().read_unaligned())
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut S) {
        p.cast::<[S; 4]>().write_unaligned(self.0)
    }
    #[inline(always)]
    unsafe fn splat(p: *const S) -> Self {
        Plain([*p; 4])
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        lanes!(i: self.0[i] + b.0[i])
    }
    #[inline(always)]
    unsafe fn sub(self, b: Self) -> Self {
        lanes!(i: self.0[i] - b.0[i])
    }
    #[inline(always)]
    unsafe fn mul(self, b: Self) -> Self {
        lanes!(i: self.0[i] * b.0[i])
    }
    #[inline(always)]
    unsafe fn madd(self, b: Self, c: Self) -> Self {
        lanes!(i: self.0[i].madd(b.0[i], c.0[i]))
    }
    #[inline(always)]
    unsafe fn nmadd(self, b: Self, c: Self) -> Self {
        if FUSED { lanes!(i: (-self.0[i]).madd(b.0[i], c.0[i])) } else { lanes!(i: c.0[i] - self.0[i] * b.0[i]) }
    }
    #[inline(always)]
    unsafe fn msub(self, b: Self, c: Self) -> Self {
        if FUSED { lanes!(i: self.0[i].madd(b.0[i], -c.0[i])) } else { lanes!(i: self.0[i] * b.0[i] - c.0[i]) }
    }
    #[inline(always)]
    unsafe fn turn(m: [Self; 4]) -> [Self; 4] {
        [lanes!(i: m[i].0[0]), lanes!(i: m[i].0[1]), lanes!(i: m[i].0[2]), lanes!(i: m[i].0[3])]
    }
    #[inline(always)]
    unsafe fn load_pairs(p: *const S) -> [Self; 4] {
        let row = |at: usize| Plain([*p.add(at), *p.add(at + 1), *p.add(at + 16), *p.add(at + 17)]);
        [row(0), row(2), row(8), row(10)]
    }
    #[inline(always)]
    unsafe fn store_pairs(m: [Self; 4], p: *mut S) {
        for (m, at) in m.iter().zip([0, 2, 8, 10]) {
            p.add(at).cast::<[S; 2]>().write_unaligned([m.0[0], m.0[1]]);
            p.add(at + 16).cast::<[S; 2]>().write_unaligned([m.0[2], m.0[3]]);
        }
    }
    #[inline(always)]
    unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
        (Plain([a.0[0], a.0[2], b.0[0], b.0[2]]), Plain([a.0[1], a.0[3], b.0[1], b.0[3]]))
    }
    #[inline(always)]
    unsafe fn sums(m: [Self; 4]) -> [S; 4] {
        m.map(|m| (m.0[0] + m.0[1]) + (m.0[2] + m.0[3]))
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Loops, Vector};
    use crate::soxr::x86 as asm;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Four(__m256d);
    #[derive(Clone, Copy)]
    pub struct Eight(__m256);

    impl Vector for Four {
        type S = f64;
        const N: usize = 4;
        const WIDE: bool = true;
        const EACH: usize = 1;
        const LOOPS: Option<Loops<f64>> = Some(Loops { filter: asm::filter_pd, filter_down: asm::filter_down_pd, filter_up: asm::filter_up_pd });
        #[inline(always)]
        unsafe fn zero() -> Self {
            Four(_mm256_setzero_pd())
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self {
            Four(_mm256_loadu_pd(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64) {
            _mm256_storeu_pd(p, self.0)
        }
        #[inline(always)]
        unsafe fn splat(p: *const f64) -> Self {
            Four(_mm256_broadcast_sd(&*p))
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Four(_mm256_add_pd(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Four(_mm256_sub_pd(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Four(_mm256_mul_pd(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn madd(self, b: Self, c: Self) -> Self {
            Four(_mm256_fmadd_pd(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn nmadd(self, b: Self, c: Self) -> Self {
            Four(_mm256_fnmadd_pd(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn msub(self, b: Self, c: Self) -> Self {
            Four(_mm256_fmsub_pd(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn turn(m: [Self; 4]) -> [Self; 4] {
            let (a, b) = (_mm256_unpacklo_pd(m[0].0, m[1].0), _mm256_unpackhi_pd(m[0].0, m[1].0));
            let (c, d) = (_mm256_unpacklo_pd(m[2].0, m[3].0), _mm256_unpackhi_pd(m[2].0, m[3].0));
            [
                Four(_mm256_permute2f128_pd::<0x20>(a, c)),
                Four(_mm256_permute2f128_pd::<0x20>(b, d)),
                Four(_mm256_permute2f128_pd::<0x31>(a, c)),
                Four(_mm256_permute2f128_pd::<0x31>(b, d)),
            ]
        }
        #[inline(always)]
        unsafe fn load_pairs(p: *const f64) -> [Self; 4] {
            macro_rules! row {
                ($at:literal) => {
                    Four(_mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(p.add($at))), _mm_loadu_pd(p.add($at + 16))))
                };
            }
            [row!(0), row!(2), row!(8), row!(10)]
        }
        #[inline(always)]
        unsafe fn store_pairs(m: [Self; 4], p: *mut f64) {
            _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(m[0].0, m[1].0));
            _mm256_storeu_pd(p.add(8), _mm256_permute2f128_pd::<0x20>(m[2].0, m[3].0));
            _mm256_storeu_pd(p.add(16), _mm256_permute2f128_pd::<0x31>(m[0].0, m[1].0));
            _mm256_storeu_pd(p.add(24), _mm256_permute2f128_pd::<0x31>(m[2].0, m[3].0));
        }
        #[inline(always)]
        unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
            let (a, b) = (_mm256_permute2f128_pd::<0x20>(a.0, b.0), _mm256_permute2f128_pd::<0x31>(a.0, b.0));
            (Four(_mm256_unpacklo_pd(a, b)), Four(_mm256_unpackhi_pd(a, b)))
        }
        #[inline(always)]
        unsafe fn sums(m: [Self; 4]) -> [f64; 4] {
            // Pairs: 0 and 1, 2 and 3 of each.
            let (a, b) = (_mm256_hadd_pd(m[0].0, m[1].0), _mm256_hadd_pd(m[2].0, m[3].0));
            let halves = _mm256_add_pd(_mm256_permute2f128_pd::<0x21>(a, b), _mm256_blend_pd::<0b1100>(a, b));
            std::mem::transmute(halves)
        }
    }

    impl Vector for Eight {
        type S = f32;
        const N: usize = 8;
        const WIDE: bool = true;
        const EACH: usize = 8;
        const LOOPS: Option<Loops<f32>> = Some(Loops { filter: asm::filter_ps, filter_down: asm::filter_down_ps, filter_up: asm::filter_up_ps });
        #[inline(always)]
        unsafe fn zero() -> Self {
            Eight(_mm256_setzero_ps())
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Eight(_mm256_loadu_ps(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0)
        }
        #[inline(always)]
        unsafe fn splat(p: *const f32) -> Self {
            Eight(_mm256_broadcast_ss(&*p))
        }
        #[inline(always)]
        unsafe fn each_block(p: *const f32) -> Self {
            Self::load(p)
        }
        #[inline(always)]
        unsafe fn load_groups(p: *const f32, stride: usize) -> Self {
            Eight(_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm_loadu_ps(p.add(stride))))
        }
        #[inline(always)]
        unsafe fn store_groups(self, p: *mut f32, stride: usize) {
            _mm_storeu_ps(p, _mm256_castps256_ps128(self.0));
            _mm_storeu_ps(p.add(stride), _mm256_extractf128_ps::<1>(self.0));
        }
        #[inline(always)]
        unsafe fn add(self, b: Self) -> Self {
            Eight(_mm256_add_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn sub(self, b: Self) -> Self {
            Eight(_mm256_sub_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn mul(self, b: Self) -> Self {
            Eight(_mm256_mul_ps(self.0, b.0))
        }
        #[inline(always)]
        unsafe fn madd(self, b: Self, c: Self) -> Self {
            Eight(_mm256_fmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn nmadd(self, b: Self, c: Self) -> Self {
            Eight(_mm256_fnmadd_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn msub(self, b: Self, c: Self) -> Self {
            Eight(_mm256_fmsub_ps(self.0, b.0, c.0))
        }
        #[inline(always)]
        unsafe fn turn(m: [Self; 4]) -> [Self; 4] {
            let (a, b) = (_mm256_unpacklo_ps(m[0].0, m[1].0), _mm256_unpackhi_ps(m[0].0, m[1].0));
            let (c, d) = (_mm256_unpacklo_ps(m[2].0, m[3].0), _mm256_unpackhi_ps(m[2].0, m[3].0));
            let (a, b, c, d) = (_mm256_castps_pd(a), _mm256_castps_pd(b), _mm256_castps_pd(c), _mm256_castps_pd(d));
            [
                Eight(_mm256_castpd_ps(_mm256_unpacklo_pd(a, c))),
                Eight(_mm256_castpd_ps(_mm256_unpackhi_pd(a, c))),
                Eight(_mm256_castpd_ps(_mm256_unpacklo_pd(b, d))),
                Eight(_mm256_castpd_ps(_mm256_unpackhi_pd(b, d))),
            ]
        }
        #[inline(always)]
        unsafe fn load_pairs(p: *const f32) -> [Self; 4] {
            let p = p.cast::<f64>();
            macro_rules! two {
                ($at:literal) => {
                    _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(p.add($at))), _mm_loadu_pd(p.add($at + 8)))
                };
            }
            // Of the first two blocks, and of the other two.
            let (a, b, c, d) = (two!(0), two!(16), two!(2), two!(18));
            [
                Eight(_mm256_castpd_ps(_mm256_unpacklo_pd(a, b))),
                Eight(_mm256_castpd_ps(_mm256_unpackhi_pd(a, b))),
                Eight(_mm256_castpd_ps(_mm256_unpacklo_pd(c, d))),
                Eight(_mm256_castpd_ps(_mm256_unpackhi_pd(c, d))),
            ]
        }
        #[inline(always)]
        unsafe fn store_pairs(m: [Self; 4], p: *mut f32) {
            let p = p.cast::<f64>();
            let m = [_mm256_castps_pd(m[0].0), _mm256_castps_pd(m[1].0), _mm256_castps_pd(m[2].0), _mm256_castps_pd(m[3].0)];
            let (a, b) = (_mm256_unpacklo_pd(m[0], m[1]), _mm256_unpackhi_pd(m[0], m[1]));
            let (c, d) = (_mm256_unpacklo_pd(m[2], m[3]), _mm256_unpackhi_pd(m[2], m[3]));
            _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(a, c));
            _mm256_storeu_pd(p.add(8), _mm256_permute2f128_pd::<0x31>(a, c));
            _mm256_storeu_pd(p.add(16), _mm256_permute2f128_pd::<0x20>(b, d));
            _mm256_storeu_pd(p.add(24), _mm256_permute2f128_pd::<0x31>(b, d));
        }
        #[inline(always)]
        unsafe fn unzip(a: Self, b: Self) -> (Self, Self) {
            let (a, b) = (_mm256_permute2f128_ps::<0x20>(a.0, b.0), _mm256_permute2f128_ps::<0x31>(a.0, b.0));
            (Eight(_mm256_shuffle_ps::<0b10_00_10_00>(a, b)), Eight(_mm256_shuffle_ps::<0b11_01_11_01>(a, b)))
        }
        #[inline(always)]
        unsafe fn sums(m: [Self; 4]) -> [f32; 4] {
            let all = _mm256_hadd_ps(_mm256_hadd_ps(m[0].0, m[1].0), _mm256_hadd_ps(m[2].0, m[3].0));
            std::mem::transmute(_mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps::<1>(all)))
        }
    }
}

/// Makes a function of vectors of one that is always put in place: compiled for AVX2 and FMA where `V` takes them.
macro_rules! kernel {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $type:ty),* $(,)?) $(-> $result:ty)? $body:block) => {
        $(#[$doc])*
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe fn $name<V: Vector>($($arg: $type),*) $(-> $result)? {
            #[inline(always)]
            unsafe fn body<V: Vector>($($arg: $type),*) $(-> $result)? $body
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn wide<V: Vector>($($arg: $type),*) $(-> $result)? {
                body::<V>($($arg),*)
            }
            #[inline(never)]
            unsafe fn plain<V: Vector>($($arg: $type),*) $(-> $result)? {
                body::<V>($($arg),*)
            }
            #[cfg(target_arch = "x86_64")]
            if V::WIDE {
                return wide::<V>($($arg),*);
            }
            plain::<V>($($arg),*)
        }
    };
}
pub(super) use kernel;

/// Numbers that begin at a whole cache line.
pub struct Aligned<S> {
    lines: Vec<Line>,
    len: usize,
    kind: std::marker::PhantomData<S>,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

impl<S: Real> Aligned<S> {
    pub fn new(len: usize) -> Self {
        Aligned { lines: vec![Line([0; 64]); (len * size_of::<S>()).div_ceil(64)], len, kind: std::marker::PhantomData }
    }

    pub fn of(from: &[f64]) -> Self {
        let mut a = Self::new(from.len());
        a.iter_mut().zip(from).for_each(|(a, x)| *a = S::of(*x));
        a
    }
}

impl<S: Real> Deref for Aligned<S> {
    type Target = [S];
    fn deref(&self) -> &[S] {
        // SAFETY: the lines hold `len` numbers, and any bits are one.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl<S: Real> DerefMut for Aligned<S> {
    fn deref_mut(&mut self) -> &mut [S] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}
