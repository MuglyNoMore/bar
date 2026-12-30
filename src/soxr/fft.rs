//! Convolution of real blocks with a symmetric filter by Fourier transforms, up or down in rate on the way. barfoo's own.
//!
//! A block of `r` samples is folded: the sums of its halves are a block of half the length, which has the even
//! frequencies and is dealt with in the same way. The differences have the odd ones, and `x[j] - x[j + r / 2]` with
//! `x[j + r / 4] - x[j + 3 * r / 4]` as its imaginary part is one complex block of a quarter of the length that needs no
//! further sorting: a polynomial modulo `t^n - i`. This is split into `t^(n / 2) - w` and `t^(n / 2) + w`, `w` being the
//! root of what is taken off, and so on, down to a value for each frequency, in an order that is never undone.
//! All of a block's butterflies thus have the same factor. The way back is the same backwards.
//!
//! The filter is centred on sample 0, so its spectrum has no imaginary part. The last steps there, the
//! multiplication and the first steps back are one loop. The shortest blocks are multiplied by a matrix.

use super::simd::{kernel, Aligned, Real, Vector};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// The point `turns / parts` of the way round the unit circle, as exactly as an f64 has it.
fn unit(turns: u64, parts: u64) -> (f64, f64) {
    let eighths = turns % parts * 8;
    let (octant, rest) = (eighths / parts, eighths % parts);
    let angle = |x: u64| TAU / 8. * (x as f64 / parts as f64);
    // Odd octants are measured from their end.
    let (sin, cos) = if octant & 1 == 0 { angle(rest).sin_cos() } else { angle(parts - rest).sin_cos() };
    match octant {
        0 => (cos, sin),
        1 => (sin, cos),
        2 => (-sin, cos),
        3 => (-cos, sin),
        4 => (-cos, -sin),
        5 => (-sin, -cos),
        6 => (sin, -cos),
        _ => (cos, -sin),
    }
}

/// Block `b` of the `2^depth` that a complex block is split into is modulo `t^k - e^(i * a)`. This is `a`, in turns:
/// a numerator over `4 << depth`.
fn node(depth: u32, b: usize) -> u64 {
    (0..depth).fold(1, |a, i| a + ((b as u64 >> (depth - 1 - i) & 1) << (2 + i)))
}

/// The spectrum of a filter of `length` places, times 2 / `length`. `coefs` are centred on place 0.
pub fn spectrum(coefs: &[f64], length: usize) -> Vec<f64> {
    let half = coefs.len() / 2;
    let (mut re, mut im) = (vec![0.; length], vec![0.; length]);
    let bits = length.trailing_zeros();
    for (i, h) in coefs.iter().enumerate() {
        let place = (i + length - half) % length;
        re[place.reverse_bits() >> (usize::BITS - bits)] = h * 2. / length as f64;
    }
    let roots: Vec<_> = (0..length / 2).map(|i| unit(i as u64, length as u64)).collect();
    let mut size = 2;
    while size <= length {
        for start in (0..length).step_by(size) {
            for j in 0..size / 2 {
                let (c, s) = roots[j * (length / size)];
                let (a, b) = (start + j, start + j + size / 2);
                let (r, i) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                (re[b], im[b]) = (re[a] - r, im[a] - i);
                (re[a], im[a]) = (re[a] + r, im[a] + i);
            }
        }
        size *= 2;
    }
    re.truncate(length / 2 + 1);
    re
}

#[derive(Clone, Copy)]
struct Complex<V> {
    r: V,
    i: V,
}

impl<V: Vector> Complex<V> {
    /// The numbers from `at` on, a multiple of `V::N`. A vector of real parts and one of imaginary parts lie side by side.
    #[inline(always)]
    unsafe fn load(z: *const V::S, at: usize) -> Self {
        Complex { r: V::load(z.add(2 * at)), i: V::load(z.add(2 * at + V::N)) }
    }
    #[inline(always)]
    unsafe fn store(self, z: *mut V::S, at: usize) {
        self.r.store(z.add(2 * at));
        self.i.store(z.add(2 * at + V::N));
    }
    /// Four, each `h` numbers after the one before.
    #[inline(always)]
    unsafe fn load_four(z: *const V::S, at: usize, h: usize) -> [Self; 4] {
        [Self::load(z, at), Self::load(z, at + h), Self::load(z, at + 2 * h), Self::load(z, at + 3 * h)]
    }
    #[inline(always)]
    unsafe fn store_four(x: [Self; 4], z: *mut V::S, at: usize, h: usize) {
        x[0].store(z, at);
        x[1].store(z, at + h);
        x[2].store(z, at + 2 * h);
        x[3].store(z, at + 3 * h);
    }
    #[inline(always)]
    unsafe fn add(self, b: Self) -> Self {
        Complex { r: self.r.add(b.r), i: self.i.add(b.i) }
    }
    #[inline(always)]
    unsafe fn sub(self, b: Self) -> Self {
        Complex { r: self.r.sub(b.r), i: self.i.sub(b.i) }
    }
    /// `self - i * b`
    #[inline(always)]
    unsafe fn sub_i(self, b: Self) -> Self {
        Complex { r: self.r.add(b.i), i: self.i.sub(b.r) }
    }
    /// `self + i * b`
    #[inline(always)]
    unsafe fn add_i(self, b: Self) -> Self {
        Complex { r: self.r.sub(b.i), i: self.i.add(b.r) }
    }
    /// By `1 + i * t`. A turn is this and its cosine, which is multiplied by together with the addition that follows.
    #[inline(always)]
    unsafe fn turned(self, t: V) -> Self {
        Complex { r: self.i.nmadd(t, self.r), i: self.r.madd(t, self.i) }
    }
    /// `a + c * self` and `a - c * self`
    #[inline(always)]
    unsafe fn both(self, c: V, a: Self) -> (Self, Self) {
        (Complex { r: self.r.madd(c, a.r), i: self.i.madd(c, a.i) }, Complex { r: self.r.nmadd(c, a.r), i: self.i.nmadd(c, a.i) })
    }
    /// By `1 - i * t`: the turn backwards, but for the cosine.
    #[inline(always)]
    unsafe fn turned_back(self, t: V) -> Self {
        Complex { r: self.i.madd(t, self.r), i: self.r.nmadd(t, self.i) }
    }
    /// By `c * (1 - i * t)`
    #[inline(always)]
    unsafe fn back(self, c: V, t: V) -> Self {
        self.turned_back(t).scaled(c)
    }
    #[inline(always)]
    unsafe fn scaled(self, k: V) -> Self {
        Complex { r: self.r.mul(k), i: self.i.mul(k) }
    }
    /// `self * (kr + i * ki)`
    #[inline(always)]
    unsafe fn times(self, kr: V, ki: V) -> Self {
        Complex { r: self.r.msub(kr, self.i.mul(ki)), i: self.r.madd(ki, self.i.mul(kr)) }
    }
    /// `a + self * (kr + i * ki)`
    #[inline(always)]
    unsafe fn times_add(self, kr: V, ki: V, a: Self) -> Self {
        Complex { r: self.i.nmadd(ki, self.r.madd(kr, a.r)), i: self.r.madd(ki, self.i.madd(kr, a.i)) }
    }
    /// `a + self * (kr - i * ki)`
    #[inline(always)]
    unsafe fn times_conj_add(self, kr: V, ki: V, a: Self) -> Self {
        Complex { r: self.i.madd(ki, self.r.madd(kr, a.r)), i: self.r.nmadd(ki, self.i.madd(kr, a.i)) }
    }
    #[inline(always)]
    unsafe fn turn(m: [Self; 4]) -> [Self; 4] {
        let (r, i) = (V::turn([m[0].r, m[1].r, m[2].r, m[3].r]), V::turn([m[0].i, m[1].i, m[2].i, m[3].i]));
        Self::zip(r, i)
    }
    #[inline(always)]
    fn zip(r: [V; 4], i: [V; 4]) -> [Self; 4] {
        [Complex { r: r[0], i: i[0] }, Complex { r: r[1], i: i[1] }, Complex { r: r[2], i: i[2] }, Complex { r: r[3], i: i[3] }]
    }
}

/// The cosine and tangent of half and of a quarter of a node's angle, and those of both together for the way back.
#[derive(Clone, Copy)]
struct Turns<V> {
    c1: V,
    t1: V,
    c2: V,
    t2: V,
}

/// Two splits in one: `x` are the quarters of a block, the results its four parts in order.
#[inline(always)]
unsafe fn split<V: Vector>(x: [Complex<V>; 4], w: Turns<V>) -> [Complex<V>; 4] {
    let (p0, p1) = x[2].turned(w.t2).both(w.c2, x[0]);
    let (q0, q1) = x[3].turned(w.t2).both(w.c2, x[1]);
    let (y0, y1) = q0.turned(w.t1).both(w.c1, p0);
    let u = q1.turned(w.t1);
    let y2 = Complex { r: u.i.nmadd(w.c1, p1.r), i: u.r.madd(w.c1, p1.i) };
    let y3 = Complex { r: u.i.madd(w.c1, p1.r), i: u.r.nmadd(w.c1, p1.i) };
    [y0, y1, y2, y3]
}

/// The reverse of `split`, times four, before the cosines are multiplied by.
#[inline(always)]
unsafe fn joined<V: Vector>(y: [Complex<V>; 4], w: Turns<V>, t3: V) -> [Complex<V>; 4] {
    let (p0, d0) = (y[0].add(y[1]), y[0].sub(y[1]));
    let (p1, d1) = (y[2].add(y[3]), y[2].sub(y[3]));
    [p0.add(p1), d0.sub_i(d1).turned_back(w.t1), p0.sub(p1).turned_back(w.t2), d0.add_i(d1).turned_back(t3)]
}

/// The reverse of `split`, times four.
#[inline(always)]
unsafe fn merge<V: Vector>(y: [Complex<V>; 4], w: Turns<V>, c3: V, t3: V) -> [Complex<V>; 4] {
    let x = joined(y, w, t3);
    [x[0], x[1].scaled(w.c1), x[2].scaled(w.c2), x[3].scaled(c3)]
}

/// Reads constants one after another.
struct Table<S>(*const S);

impl<S: Real> Table<S> {
    #[inline(always)]
    unsafe fn next(&mut self, n: usize) -> *const S {
        let p = self.0;
        self.0 = p.add(n);
        p
    }
    #[inline(always)]
    unsafe fn vector<V: Vector<S = S>>(&mut self) -> V {
        V::load(self.next(V::N))
    }
    #[inline(always)]
    unsafe fn splat<V: Vector<S = S>>(&mut self) -> V {
        V::splat(self.next(1))
    }
    #[inline(always)]
    unsafe fn each<V: Vector<S = S>>(&mut self) -> V {
        V::each_block(self.next(V::EACH))
    }
    /// Past what fills up the vector after `n` of `each`.
    #[inline(always)]
    unsafe fn past<V: Vector<S = S>>(&mut self, n: usize) {
        self.next((n * V::EACH).next_multiple_of(V::N) - n * V::EACH);
    }
}

macro_rules! turns {
    ($t:ident.$how:ident) => {
        Turns { c1: $t.$how(), t1: $t.$how(), c2: $t.$how(), t2: $t.$how() }
    };
}

kernel! {
    /// Folds a block of `4 * n` into `2 * n` sums and `n` complex differences.
    fn fold1(x: *const V::S, n: usize, sums: *mut V::S, z: *mut V::S) {
        let mut j = 0;
        while j < n {
            folded::<V>(x, n, sums, j).store(z, j);
            j += V::N;
        }
    }
}

/// One complex difference of `fold1`, its sums stored.
#[inline(always)]
unsafe fn folded<V: Vector>(x: *const V::S, n: usize, sums: *mut V::S, j: usize) -> Complex<V> {
    let (a, b) = (V::load(x.add(j)), V::load(x.add(j + 2 * n)));
    let (c, d) = (V::load(x.add(j + n)), V::load(x.add(j + 3 * n)));
    a.add(b).store(sums.add(j));
    c.add(d).store(sums.add(j + n));
    Complex { r: a.sub(b), i: c.sub(d) }
}

kernel! {
    /// `fold1` and a first split.
    fn fold2(x: *const V::S, n: usize, sums: *mut V::S, z: *mut V::S, root: *const V::S) {
        let (h, c) = (n / 2, V::splat(root));
        let mut j = 0;
        while j < h {
            let (a, b) = (folded::<V>(x, n, sums, j), folded::<V>(x, n, sums, j + h));
            // An eighth of a turn: the tangent is 1.
            let (y0, y1) = Complex { r: b.r.sub(b.i), i: b.i.add(b.r) }.both(c, a);
            y0.store(z, j);
            y1.store(z, j + h);
            j += V::N;
        }
    }
}

kernel! {
    /// `fold1` and the first two splits.
    fn fold4(x: *const V::S, n: usize, sums: *mut V::S, z: *mut V::S, turns: *const V::S) {
        let (h, mut t) = (n / 4, Table(turns));
        let w: Turns<V> = turns!(t.splat);
        let mut j = 0;
        while j < h {
            let a = folded::<V>(x, n, sums, j);
            let b = folded::<V>(x, n, sums, j + h);
            let c = folded::<V>(x, n, sums, j + 2 * h);
            let d = folded::<V>(x, n, sums, j + 3 * h);
            Complex::store_four(split([a, b, c, d], w), z, j, h);
            j += V::N;
        }
    }
}

kernel! {
    /// Splits each of `blocks` blocks of `n` twice.
    fn split4(z: *mut V::S, n: usize, blocks: usize, turns: *const V::S) {
        let (h, mut t) = (n / 4, Table(turns));
        for b in 0..blocks {
            let z = z.add(2 * b * n);
            let w: Turns<V> = turns!(t.splat);
            let mut j = 0;
            while j < h {
                let x = Complex::<V>::load_four(z, j, h);
                Complex::store_four(split(x, w), z, j, h);
                j += V::N;
            }
        }
    }
}

kernel! {
    /// The reverse of `split4`.
    fn merge4(z: *mut V::S, n: usize, blocks: usize, turns: *const V::S) {
        let (h, mut t) = (n / 4, Table(turns));
        for b in 0..blocks {
            let z = z.add(2 * b * n);
            let w: Turns<V> = turns!(t.splat);
            let (c3, t3) = (t.splat(), t.splat());
            let mut j = 0;
            while j < h {
                let y = Complex::<V>::load_four(z, j, h);
                Complex::store_four(merge(y, w, c3, t3), z, j, h);
                j += V::N;
            }
        }
    }
}

/// Where the result goes: a pointer for each quarter of each of its quarters, or as many of them as `unfold` splits into.
type Places<S> = [*mut S; 16];

/// Where the results of `unfolded` go, and the sums it takes.
struct Unfold<'a, V: Vector> {
    sums: *const V::S,
    to: &'a Places<V::S>,
    n: usize,
    /// The length of each of the parts that each quarter is divided into.
    h: usize,
}

impl<V: Vector> Unfold<'_, V> {
    /// The reverse of `folded` for part `leg` of each quarter.
    #[inline(always)]
    unsafe fn put(&self, z: Complex<V>, leg: usize, j: usize) {
        let (a, b) = self.load(leg, j);
        self.store([a.add(z.r), b.add(z.i), a.sub(z.r), b.sub(z.i)], leg, j);
    }
    /// The same with `z` times `c`.
    #[inline(always)]
    unsafe fn put_scaled(&self, z: Complex<V>, c: V, leg: usize, j: usize) {
        let (a, b) = self.load(leg, j);
        self.store([z.r.madd(c, a), z.i.madd(c, b), z.r.nmadd(c, a), z.i.nmadd(c, b)], leg, j);
    }
    #[inline(always)]
    unsafe fn load(&self, leg: usize, j: usize) -> (V, V) {
        let at = leg * self.h + j;
        (V::load(self.sums.add(at)), V::load(self.sums.add(self.n + at)))
    }
    #[inline(always)]
    unsafe fn store(&self, x: [V; 4], leg: usize, j: usize) {
        for (q, x) in x.iter().enumerate() {
            x.store(self.to[4 * q + leg].add(j));
        }
    }
}

kernel! {
    /// The reverse of `fold1`.
    fn unfold1(z: *const V::S, n: usize, sums: *const V::S, to: &Places<V::S>) {
        let u = Unfold::<V> { sums, to, n, h: n };
        let mut j = 0;
        while j < n {
            u.put(Complex::load(z, j), 0, j);
            j += V::N;
        }
    }
}

kernel! {
    /// The reverse of `fold2`.
    fn unfold2(z: *const V::S, n: usize, sums: *const V::S, to: &Places<V::S>, root: *const V::S) {
        let (h, c) = (n / 2, V::splat(root));
        let u = Unfold::<V> { sums, to, n, h };
        let mut j = 0;
        while j < h {
            let (a, b) = (Complex::<V>::load(z, j), Complex::load(z, j + h));
            let d = a.sub(b);
            u.put(a.add(b), 0, j);
            u.put_scaled(Complex { r: d.r.add(d.i), i: d.i.sub(d.r) }, c, 1, j);
            j += V::N;
        }
    }
}

kernel! {
    /// The reverse of `fold4`.
    fn unfold4(z: *const V::S, n: usize, sums: *const V::S, to: &Places<V::S>, turns: *const V::S) {
        let (h, mut t) = (n / 4, Table(turns));
        let w: Turns<V> = turns!(t.splat);
        let (c3, t3) = (t.splat(), t.splat());
        let u = Unfold::<V> { sums, to, n, h };
        let mut j = 0;
        while j < h {
            let x = joined(Complex::<V>::load_four(z, j, h), w, t3);
            u.put(x[0], 0, j);
            u.put_scaled(x[1], w.c1, 1, j);
            u.put_scaled(x[2], w.c2, 2, j);
            u.put_scaled(x[3], c3, 3, j);
            j += V::N;
        }
    }
}

/// Where the real part of number `e` is. The imaginary one is `n` further on, the number of lanes.
#[inline(always)]
const fn place(e: usize, n: usize) -> usize {
    e / n * 2 * n + e % n
}

/// The quarters of `G` blocks of 16.
#[inline(always)]
unsafe fn sixteen<V: Vector>(z: *const V::S) -> [Complex<V>; 4] {
    let mut x = [Complex { r: V::zero(), i: V::zero() }; 4];
    for (q, x) in x.iter_mut().enumerate() {
        let z = z.add(place(4 * q, V::N));
        *x = Complex { r: V::load_groups(z, 32), i: V::load_groups(z.add(V::N), 32) };
    }
    x
}

/// The reverse of `sixteen`.
#[inline(always)]
unsafe fn store_quarters<V: Vector>(x: [Complex<V>; 4], z: *mut V::S) {
    for (q, x) in x.iter().enumerate() {
        let z = z.add(place(4 * q, V::N));
        x.r.store_groups(z, 32);
        x.i.store_groups(z.add(V::N), 32);
    }
}

/// Blocks of 16 from groups of four in the lanes, `x[i]` having number `i` of each: the end of all middle kernels.
#[inline(always)]
unsafe fn store_sixteen<V: Vector>(x: [Complex<V>; 4], w: Turns<V>, c3: V, t3: V, z: *mut V::S) {
    store_quarters(merge(Complex::turn(x), w, c3, t3), z);
}

/// The first of a group's last two splits.
#[inline(always)]
unsafe fn halves<V: Vector>(v: [Complex<V>; 4], c2: V, t2: V) -> [Complex<V>; 4] {
    let (p0, p1) = v[2].turned(t2).both(c2, v[0]);
    let (q0, q1) = v[3].turned(t2).both(c2, v[1]);
    [p0, p1, q0, q1]
}

kernel! {
    /// The last four splits of `G * batches` blocks of 16, the filter, and the first four merges.
    fn filter(z: *mut V::S, batches: usize, table: *const V::S) {
        let mut t = Table(table);
        for b in 0..batches {
            let z = z.add(32 * V::G * b);
            let w: Turns<V> = turns!(t.each);
            let (c3, t3) = (t.each(), t.each());
            t.past::<V>(6);
            let v = Complex::turn(split(sixteen(z), w));
            let (c2, t2) = (t.vector(), t.vector());
            let [p0, p1, q0, q1] = halves(v, c2, t2);
            // The last split, the filter's two values and the first merge are a product modulo `t^2 - w`.
            let (s, kr, ki) = (t.vector(), t.vector(), t.vector());
            let (a0, b0) = (q0.times_add(kr, ki, p0.scaled(s)), p0.times_conj_add(kr, ki, q0.scaled(s)));
            let (s, kr, ki) = (t.vector(), t.vector(), t.vector());
            let (a1, b1) = (q1.times_add(kr, ki, p1.scaled(s)), p1.times_conj_add(kr, ki, q1.scaled(s)));
            let x = [a0.add(a1), b0.add(b1), a0.sub(a1).back(c2, t2), b0.sub(b1).back(c2, t2)];
            store_sixteen(x, w, c3, t3, z);
        }
    }
}

kernel! {
    /// The same, but only the lower half of the spectrum comes back: `2 * G * batches` blocks of 16 become ones of 8.
    fn filter_down(z: *mut V::S, batches: usize, table: *const V::S) {
        let mut t = Table(table);
        for b in 0..batches {
            let mut pairs = [Complex { r: V::zero(), i: V::zero() }; 4];
            for k in 0..2 {
                let v = Complex::turn(split(sixteen(z.add(32 * V::G * (2 * b + k))), turns!(t.each)));
                let (c2, t2) = (t.vector(), t.vector());
                let [p0, p1, q0, q1] = halves(v, c2, t2);
                let (h, kr, ki) = (t.vector(), t.vector(), t.vector());
                let y0 = q0.times_add(kr, ki, p0.scaled(h));
                let (h, kr, ki) = (t.vector(), t.vector(), t.vector());
                let y1 = q1.times_add(kr, ki, p1.scaled(h));
                pairs[2 * k] = y0.add(y1);
                pairs[2 * k + 1] = y0.sub(y1).back(c2, t2);
            }
            let w: Turns<V> = turns!(t.vector);
            let x = merge(Complex::turn(pairs), w, t.vector(), t.vector());
            let z = z.add(32 * V::G * b);
            V::store_pairs([x[0].r, x[1].r, x[2].r, x[3].r], z);
            V::store_pairs([x[0].i, x[1].i, x[2].i, x[3].i], z.add(V::N));
        }
    }
}

kernel! {
    /// The same for a block between whose samples zeros belong: `2 * G * batches` blocks of 8 become ones of 16.
    fn filter_up(z: *mut V::S, batches: usize, table: *const V::S) {
        let mut t = Table(table);
        for b in (0..batches).rev() {
            let from = z.add(32 * V::G * b);
            let w: Turns<V> = turns!(t.vector);
            let x = Complex::zip(V::load_pairs(from), V::load_pairs(from.add(V::N)));
            let pairs = Complex::turn(split(x, w));
            for k in 0..2 {
                let (c2, t2) = (t.vector(), t.vector());
                let (x0, x1) = pairs[2 * k + 1].turned(t2).both(c2, pairs[2 * k]);
                // Each value is two of the new spectrum's.
                let (s0, s1) = (t.vector(), t.vector());
                let p = x0.scaled(s0);
                let (a, d) = x1.both(s1, p);
                let (kr, ki) = (t.vector(), t.vector());
                let q0 = x0.times(kr, ki);
                let (kr, ki) = (t.vector(), t.vector());
                let q1 = x1.times(kr, ki);
                let x = [a, q0.add(q1), d.back(c2, t2), q0.sub(q1).back(c2, t2)];
                let w: Turns<V> = turns!(t.each);
                let (c3, t3) = (t.each(), t.each());
                t.past::<V>(6);
                store_sixteen(x, w, c3, t3, z.add(32 * V::G * (2 * b + k)));
            }
        }
    }
}

kernel! {
    /// The last four splits alone.
    fn values(z: *mut V::S, batches: usize, table: *const V::S) {
        let mut t = Table(table);
        for b in 0..batches {
            let z = z.add(32 * V::G * b);
            let v = Complex::turn(split(sixteen(z), turns!(t.each)));
            store_quarters(Complex::turn(split::<V>(v, turns!(t.vector))), z);
        }
    }
}

kernel! {
    /// Each value is four of the new spectrum's. Then the filter and the first four merges.
    fn filter_four(z: *mut V::S, batches: usize, table: *const V::S) {
        let mut t = Table(table);
        for b in (0..batches).rev() {
            let y = Complex::<V>::load(z, b * V::N);
            let x0 = y.scaled(t.vector());
            let x1 = y.times(t.vector(), t.vector());
            let x2 = y.times(t.vector(), t.vector());
            let x3 = y.times(t.vector(), t.vector());
            let w: Turns<V> = turns!(t.each);
            let (c3, t3) = (t.each(), t.each());
            t.past::<V>(6);
            store_sixteen([x0, x1, x2, x3], w, c3, t3, z.add(32 * V::G * b));
        }
    }
}

/// `W` vectors of results from `K` samples at a time.
#[inline(always)]
unsafe fn columns<V: Vector, const W: usize, const K: usize>(x: *const V::S, ins: usize, y: *mut V::S, outs: usize, table: *const V::S, places: &[u32]) {
    let mut o = 0;
    while o < outs {
        let mut sums = [[V::zero(); W]; K];
        let mut j = 0;
        while j < ins {
            for (k, sums) in sums.iter_mut().enumerate() {
                let (v, column) = (V::splat(x.add(j + k)), table.add(places[j + k] as usize + o));
                for (w, sum) in sums.iter_mut().enumerate() {
                    *sum = V::load(column.add(w * V::N)).madd(v, *sum);
                }
            }
            j += K;
        }
        for w in 0..W {
            let mut sum = sums[0][w];
            for s in &sums[1..] {
                sum = sum.add(s[w]);
            }
            sum.store(y.add(o + w * V::N));
        }
        o += W * V::N;
    }
}

kernel! {
    /// `y = matrix * x`. Column `j` begins at `places[j]` in the table.
    fn matrix(x: *const V::S, ins: usize, y: *mut V::S, outs: usize, table: *const V::S, places: &[u32]) {
        match outs / V::N {
            2 => columns::<V, 2, 4>(x, ins, y, outs, table, places),
            4 => columns::<V, 4, 2>(x, ins, y, outs, table, places),
            _ => columns::<V, 8, 1>(x, ins, y, outs, table, places),
        }
    }
}

/// Calls one of the loops above, in assembly if there is some.
macro_rules! looped {
    ($name:ident($l:expr, $z:expr)) => {
        match V::LOOPS {
            Some(loops) => (loops.$name)($z, $l.batches, $l.table.as_ptr()),
            None => $name::<V>($z, $l.batches, $l.table.as_ptr()),
        }
    };
}

/// The odd frequencies of a block of `4 * ins * up` places.
struct Level<S> {
    ins: usize,
    outs: usize,
    /// How often to split, and to merge, in passes of their own.
    splits: u32,
    merges: u32,
    batches: usize,
    table: Aligned<S>,
    /// For the values alone, where these are more than doubled.
    values: Aligned<S>,
    value_batches: usize,
    /// Where in the scratch memory the differences and the sums are. The next level's result takes the place of the sums.
    z: usize,
    sums: usize,
}

/// A filter for blocks of one length.
pub struct Blocks<S> {
    /// Samples in and out.
    ins: usize,
    outs: usize,
    levels: Vec<Level<S>>,
    /// For the passes, by the number of blocks as a power of 2: four constants a block, and six.
    split: Vec<Aligned<S>>,
    merge: Vec<Aligned<S>>,
    /// The cosine of an eighth of a turn.
    root: [S; 1],
    matrix: Aligned<S>,
    places: Vec<u32>,
    last: (usize, usize),
    /// Where the result of what is left of the block goes, and those parts of the whole one that aren't wanted.
    first: usize,
    whole: usize,
    /// Numbers of scratch memory that `run` takes.
    pub scratch: usize,
}

/// The cosine and the tangent of `turns / parts`.
fn turning(turns: u64, parts: u64) -> [f64; 2] {
    let (c, s) = unit(turns, parts);
    [c, s / c]
}

/// `[c1, t1, c2, t2, c3, t3]` for a node.
fn node_turns(depth: u32, b: usize) -> [f64; 6] {
    let (a, parts) = (node(depth, b), 4u64 << depth);
    let ([c1, t1], [c2, t2], [c3, t3]) = (turning(a, parts * 4), turning(a, parts * 2), turning(3 * a, parts * 4));
    [c1, t1, c2, t2, c3, t3]
}

impl<S: Real> Blocks<S> {
    /// `spectrum`: the filter's from 0 to half of `grid`, as `spectrum` makes it. `up`: how many places of the grid there are for each
    /// sample that comes in, a power of 2. `down`: 1, or 2 to leave out the upper half of the spectrum and every second sample.
    pub fn new<V: Vector<S = S>>(spectrum: &[f64], up: usize, down: usize) -> Self {
        let grid = (spectrum.len() - 1) * 2;
        assert!(grid.is_power_of_two() && up.is_power_of_two() && (down == 1 || down == 2 && up == 1) && grid >= 32 && grid >= up);
        let h = |bin: u64, r: usize| {
            let k = bin as usize * (grid / r) % grid;
            spectrum[k.min(grid - k)]
        };
        let mut r = grid;
        let mut levels: Vec<Level<S>> = Vec::new();
        let mut scratch = 0;
        // Everything begins at a cache line of its own, those of one level not at the same place of a page.
        let mut room = |n: usize| {
            let at = scratch;
            scratch += (n + 24).next_multiple_of(16) + 16;
            at
        };
        while r >= 64 * if up > 2 { up } else { 1 } {
            let (ins, outs) = (r / 4 / up, r / 4 / down);
            let (unit_in, unit_out) = (if up == 2 { 8 } else { 16 }, if down == 2 { 8 } else { 16 });
            let (table, batches) = match (up, down) {
                (1, 1) => Self::table_filter::<V>(r, &h),
                (1, _) => Self::table_down::<V>(r, &h),
                (2, _) => Self::table_up::<V>(r, &h),
                _ => Self::table_four::<V>(r, &h),
            };
            let (values, value_batches) = if up > 2 { Self::table_values::<V>(ins) } else { (Aligned::new(0), 0) };
            let size = 2 * ins.max(outs).max(32 * V::G);
            levels.push(Level {
                ins,
                outs,
                splits: (ins / unit_in).trailing_zeros(),
                merges: (outs / unit_out).trailing_zeros(),
                batches,
                table,
                values,
                value_batches,
                z: room(size),
                sums: room(ins.max(outs) * 2),
            });
            r /= 2;
        }
        let turns = |n: usize| {
            (0..levels.iter().map(|l| l.splits.max(l.merges)).max().unwrap_or(0).max(1))
                .map(|depth| Aligned::of(&(0..1 << depth).flat_map(|b| node_turns(depth, b)[..n].to_vec()).collect::<Vec<_>>()))
                .collect()
        };
        // What is left has all the remaining frequencies. The outermost of those that are kept count half on either side.
        let (ins, outs) = (r / up, r / down);
        let half = r / 2 / down;
        let response: Vec<f64> = (0..r)
            .map(|t| {
                let part = |k: usize| h(k as u64, r) * unit((k * t) as u64, r as u64).0;
                0.5 * part(0) + (1..half).map(part).sum::<f64>() + 0.5 * part(half)
            })
            .collect();
        // Of each column only the start in the filter's response differs. Going down, those of odd samples take the places between.
        let row = r / down;
        let doubled: Vec<f64> = (0..down).flat_map(|odd| (0..2 * row).map(move |t| (odd, t))).map(|(odd, t)| response[(t * down + r - odd) % r]).collect();
        let places = (0..ins).map(|j| (j % down * 2 * row + (row - j * up / down) % row) as u32).collect();
        let (first, whole) = (room(outs), room(grid / down));
        Blocks {
            ins: grid / up,
            outs: grid / down,
            split: turns(4),
            merge: turns(6),
            root: [S::of(FRAC_1_SQRT_2)],
            matrix: Aligned::of(&doubled),
            places,
            last: (ins, outs),
            levels,
            first,
            whole,
            scratch,
        }
    }

    /// Lays out a table in batches of `at_once * G` blocks. `block` gives each block's constants, the first `per_block` of which are
    /// the same for its four groups, the others with one for each. The first are filled up to a whole vector.
    fn lay_out<V: Vector<S = S>>(blocks: usize, per_block: usize, per_group: usize, block: impl Fn(usize) -> (Vec<f64>, Vec<[f64; 4]>)) -> (Vec<f64>, usize) {
        let mut table = Vec::new();
        let batches = blocks.div_ceil(V::G);
        for b in 0..batches {
            // Blocks there aren't become silence.
            let of: Vec<_> = (0..V::G).map(|g| b * V::G + g).map(|b| if b < blocks { block(b) } else { (vec![0.; per_block], vec![[0.; 4]; per_group]) }).collect();
            for i in 0..per_block {
                of.iter().for_each(|(same, _)| table.extend(std::iter::repeat_n(same[i], V::EACH / V::G.min(V::EACH))));
            }
            table.resize(table.len().next_multiple_of(V::N), 0.);
            for i in 0..per_group {
                of.iter().for_each(|(_, groups)| table.extend(groups[i]));
            }
        }
        (table, batches)
    }

    /// For a block of 16 of a level that has `r` places: each group's cosine and tangent, `w` and the filter at its four frequencies.
    fn groups(r: usize, b: usize, h: &impl Fn(u64, usize) -> f64) -> [([f64; 6], (f64, f64), [f64; 4]); 4] {
        let n = r / 4;
        let depth = (n / 4).trailing_zeros();
        std::array::from_fn(|g| {
            let g = 4 * b + g;
            let a = node(depth, g);
            let n = n as u64;
            (node_turns(depth, g), unit(a, 16 << depth), [h(a, r), h(a + 2 * n, r), h(a + n, r), h(a + 3 * n, r)])
        })
    }

    /// Adds to a table for the way back what the `G` blocks from `first` on need: for each group what `row` makes of
    /// its numbers from `groups`, and then the blocks' turns, filled up to a whole vector.
    fn lay_back<V: Vector<S = S>, const N: usize>(
        table: &mut Vec<f64>,
        r: usize,
        first: usize,
        h: &impl Fn(u64, usize) -> f64,
        row: impl Fn([f64; 6], (f64, f64), [f64; 4]) -> [f64; N],
    ) {
        let blocks = r / 64;
        let of = first..first + V::G;
        // Blocks there aren't become silence.
        let rows: Vec<_> = of.clone().map(|b| if b < blocks { Self::across(Self::groups(r, b, h).map(|(t, w, h)| row(t, w, h))) } else { vec![[0.; 4]; N] }).collect();
        (0..N).for_each(|i| rows.iter().for_each(|r| table.extend(r[i])));
        for i in 0..6 {
            of.clone().for_each(|b| table.extend(std::iter::repeat_n(if b < blocks { node_turns(blocks.trailing_zeros(), b)[i] } else { 0. }, V::EACH / V::G.min(V::EACH))));
        }
        table.resize(table.len().next_multiple_of(V::N), 0.);
    }

    fn across<const N: usize>(rows: [[f64; N]; 4]) -> Vec<[f64; 4]> {
        (0..N).map(|i| rows.map(|r| r[i])).collect()
    }

    fn table_filter<V: Vector<S = S>>(r: usize, h: &impl Fn(u64, usize) -> f64) -> (Aligned<S>, usize) {
        let blocks = r / 64;
        let (table, batches) = Self::lay_out::<V>(blocks, 6, 8, |b| {
            let groups = Self::groups(r, b, h).map(|(t, (c, s), h)| {
                let (d0, d1) = (h[0] - h[1], h[2] - h[3]);
                [t[2], t[3], h[0] + h[1], d0 * c, d0 * s, h[2] + h[3], -d1 * s, d1 * c]
            });
            (node_turns(blocks.trailing_zeros(), b).to_vec(), Self::across(groups))
        });
        (Aligned::of(&table), batches)
    }

    fn table_down<V: Vector<S = S>>(r: usize, h: &impl Fn(u64, usize) -> f64) -> (Aligned<S>, usize) {
        let blocks = r / 64;
        let depth = blocks.trailing_zeros();
        let (front, _) = Self::lay_out::<V>(blocks.next_multiple_of(2 * V::G), 4, 8, |b| {
            if b >= blocks {
                return (vec![0.; 4], vec![[0.; 4]; 8]);
            }
            let groups = Self::groups(r, b, h).map(|(t, (c, s), h)| [t[2], t[3], h[0], h[0] * c, h[0] * s, h[3], h[3] * s, -h[3] * c]);
            (node_turns(depth, b)[..4].to_vec(), Self::across(groups))
        });
        let batches = blocks.div_ceil(2 * V::G);
        let table: Vec<f64> = (0..batches).flat_map(|b| [front[front.len() / batches * b..front.len() / batches * (b + 1)].to_vec(), Self::pair_turns::<V>(depth, blocks, b, 6)].concat()).collect();
        (Aligned::of(&table), batches)
    }

    /// The first `n` turns of batch `b`'s `2 * G` blocks, laid out as `load_pairs` does.
    fn pair_turns<V: Vector<S = S>>(depth: u32, blocks: usize, b: usize, n: usize) -> Vec<f64> {
        let block = |i: usize| if i < blocks { node_turns(depth, i) } else { [0.; 6] };
        let first = 2 * V::G * b;
        (0..n).flat_map(|i| (0..V::G).flat_map(move |g| [block(first + g)[i]; 2].into_iter().chain([block(first + g + V::G)[i]; 2]))).collect()
    }

    fn table_up<V: Vector<S = S>>(r: usize, h: &impl Fn(u64, usize) -> f64) -> (Aligned<S>, usize) {
        let blocks = r / 64;
        let depth = blocks.trailing_zeros();
        let batches = blocks.div_ceil(2 * V::G);
        let mut table = Vec::new();
        for b in (0..batches).rev() {
            table.extend(Self::pair_turns::<V>(depth, blocks, b, 4));
            for k in 0..2 {
                Self::lay_back::<V, 8>(&mut table, r, (2 * b + k) * V::G, h, |t, (c, s), h| {
                    let (d0, d1) = (h[0] - h[1], h[2] - h[3]);
                    [t[2], t[3], h[0] + h[1], h[2] + h[3], d0 * c, -d0 * s, -d1 * s, -d1 * c]
                });
            }
        }
        (Aligned::of(&table), batches)
    }

    fn table_four<V: Vector<S = S>>(r: usize, h: &impl Fn(u64, usize) -> f64) -> (Aligned<S>, usize) {
        let batches = (r / 64).div_ceil(V::G);
        let mut table = Vec::new();
        for b in (0..batches).rev() {
            Self::lay_back::<V, 7>(&mut table, r, b * V::G, h, |t, (c, s), h| {
                let (d0, d1) = (h[0] - h[1], h[2] - h[3]);
                let (c2, s2) = (t[2], t[2] * t[3]);
                // By `w` backwards, and by `i * w` backwards.
                let ((ar, ai), (br, bi)) = ((d0 * c, -d0 * s), (-d1 * s, -d1 * c));
                let ((sr, si), (dr, di)) = ((ar + br, ai + bi), (ar - br, ai - bi));
                let e = h[0] + h[1] - h[2] - h[3];
                [h.iter().sum(), sr, si, e * c2, -e * s2, dr * c2 + di * s2, di * c2 - dr * s2]
            });
        }
        (Aligned::of(&table), batches)
    }

    fn table_values<V: Vector<S = S>>(n: usize) -> (Aligned<S>, usize) {
        let blocks = n / 16;
        let depth = blocks.trailing_zeros();
        let (table, batches) = Self::lay_out::<V>(blocks, 4, 4, |b| {
            let groups: [[f64; 4]; 4] = std::array::from_fn(|g| node_turns(depth + 2, 4 * b + g)[..4].try_into().unwrap());
            (node_turns(depth, b)[..4].to_vec(), Self::across(groups))
        });
        (Aligned::of(&table), batches)
    }

    /// Filters the block at `x` and writes the results `from..from + count` to `to`.
    ///
    /// # Safety
    /// `x` must have the samples that go in, `to` room for `count`, `scratch` be the `scratch` numbers that only this uses, and `V`
    /// what the tables were made for.
    pub unsafe fn run<V: Vector<S = S>>(&self, x: *const S, scratch: *mut S, to: *mut S, from: usize, count: usize) {
        let mut from_x = x;
        for l in &self.levels {
            let (z, sums) = (scratch.add(l.z), scratch.add(l.sums));
            let mut depth = if l.splits & 1 != 0 {
                fold2::<V>(from_x, l.ins, sums, z, self.root.as_ptr());
                1
            } else if l.splits > 0 {
                fold4::<V>(from_x, l.ins, sums, z, self.split[0].as_ptr());
                2
            } else {
                fold1::<V>(from_x, l.ins, sums, z);
                0
            };
            from_x = sums;
            while depth < l.splits {
                split4::<V>(z, l.ins >> depth, 1 << depth, self.split[depth as usize].as_ptr());
                depth += 2;
            }
            if l.value_batches > 0 {
                values::<V>(z, l.value_batches, l.values.as_ptr());
                let times = l.outs / 4 / l.ins;
                if times > 1 {
                    for e in (0..l.ins).rev() {
                        let from = z.add(place(e, V::N));
                        let (r, i) = (*from, *from.add(V::N));
                        for k in 0..times {
                            let to = z.add(place(e * times + k, V::N));
                            (*to, *to.add(V::N)) = (r, i);
                        }
                    }
                }
                filter_four::<V>(z, l.batches, l.table.as_ptr());
            } else if l.ins > l.outs {
                looped!(filter_down(l, z));
            } else if l.ins < l.outs {
                looped!(filter_up(l, z));
            } else {
                looped!(filter(l, z));
            }
            // The last one or two merges are left to `unfold`.
            let mut depth = l.merges;
            while depth > 2 {
                depth -= 2;
                merge4::<V>(z, l.outs >> depth, 1 << depth, self.merge[depth as usize].as_ptr());
            }
        }
        let first = scratch.add(self.first);
        matrix::<V>(from_x, self.last.0, first, self.last.1, self.matrix.as_ptr(), &self.places);
        let mut sums = first;
        for (i, l) in self.levels.iter().enumerate().rev() {
            let result = if i == 0 { scratch.add(self.whole) } else { scratch.add(self.levels[i - 1].sums) };
            let legs = match l.merges {
                0 => 1,
                m => 1 << (2 - (m & 1)),
            };
            let h = l.outs / legs;
            let place = |k: usize| {
                let at = l.outs * (k / 4) + h * (k % 4);
                // Straight to where it is wanted, if all of it is.
                if i == 0 && k % 4 < legs && at >= from && at + h <= from + count { to.add(at - from) } else { result.add(at) }
            };
            let places: Places<S> = [
                place(0), place(1), place(2), place(3), place(4), place(5), place(6), place(7),
                place(8), place(9), place(10), place(11), place(12), place(13), place(14), place(15),
            ];
            let z = scratch.add(l.z);
            match legs {
                1 => unfold1::<V>(z, l.outs, sums, &places),
                2 => unfold2::<V>(z, l.outs, sums, &places, self.root.as_ptr()),
                _ => unfold4::<V>(z, l.outs, sums, &places, self.merge[0].as_ptr()),
            }
            if i == 0 {
                for at in (0..self.outs).step_by(h) {
                    let (a, b) = (at.max(from), (at + h).min(from + count));
                    if a < b && b - a < h {
                        std::ptr::copy_nonoverlapping(result.add(a), to.add(a - from), b - a);
                    }
                }
            }
            sums = result;
        }
        if self.levels.is_empty() {
            std::ptr::copy_nonoverlapping(first.add(from), to, count);
        }
        debug_assert!(self.ins >= self.last.0);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// The loops in assembly against those that they stand for.
    #[test]
    fn assembly_as_the_loops() {
        if !crate::soxr::wide() {
            return;
        }
        fn check<V: Vector>() {
            let mut seed = 7u64;
            let mut noise = |n: usize| {
                let x: Vec<f64> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                        (seed >> 32) as f64 / (1u64 << 31) as f64 - 1.
                    })
                    .collect();
                Aligned::<V::S>::of(&x)
            };
            let loops = V::LOOPS.unwrap();
            let kernels: [unsafe fn(*mut V::S, usize, *const V::S); 3] = [filter::<V>, filter_down::<V>, filter_up::<V>];
            for (i, (fast, usual)) in [loops.filter, loops.filter_down, loops.filter_up].into_iter().zip(kernels).enumerate() {
                for batches in [0, 1, 2, 3, 8, 17] {
                    // Enough for the largest table there is, and room to see what is written beyond.
                    let (table, z) = (noise(batches * 64 * V::N), noise((2 * batches + 1) * 32 * V::N));
                    let (mut a, mut b) = (Aligned::<V::S>::new(z.len()), Aligned::<V::S>::new(z.len()));
                    a.copy_from_slice(&z);
                    b.copy_from_slice(&z);
                    // SAFETY: the processor has what they take.
                    unsafe {
                        fast(a.as_mut_ptr(), batches, table.as_ptr());
                        usual(b.as_mut_ptr(), batches, table.as_ptr());
                    }
                    assert!(a[..] == b[..], "loop {i}, {batches} batches");
                }
            }
        }
        check::<<f64 as Real>::Wide>();
        check::<<f32 as Real>::Wide>();
    }
}
