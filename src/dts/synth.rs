// Ported from the DTS decoder of the Rust crates karbon-audio and karbon-audio-lgpl 0.3.6, which
// follows FFmpeg's (libavcodec/dca*.c).
//
// Copyright 2016 foo86 and FFmpeg's other authors
// Copyright 2026 LaRevueGeeK
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! Bands to samples: a transform and a window over the last 16 of them, in whole numbers that are
//! rounded and clipped to 24 bits just where the encoder's were.
//!
//! Eight samples of each band are transformed at once, one in each lane of the vectors, and so is
//! the window: nothing has to be moved between lanes until the output is put in order.

use super::fast::*;
use super::tables::*;
use super::{clip23, norm};
use std::mem::MaybeUninit;

/// The transforms before that the window needs, one more than it reaches back.
const PAST: usize = 16;
/// How many times new values come after the last ones, until what is needed of them is moved back to the
/// beginning.
const TURNS: usize = if cfg!(target_arch = "x86_64") { 4 } else { 1 };

/// For each number of a transform its last `PAST` values, oldest first, and the new ones.
type Rows = [[Num; PAST + TURNS * LANES]; 64];

/// At the beginning of a cache line, as vectors as wide as that are slow across two.
#[repr(align(64))]
struct Past(Rows);

/// One channel's synthesis.
pub struct Synth {
    past: Box<Past>,
    /// Which of the `TURNS` is next.
    turn: usize,
    /// The window of 32 that was used last, and still counts for half of the next output.
    perfect: bool,
}

/// A table as factors of `bits` bits.
const fn scaled<const N: usize>(from: &[i32; N], bits: u32) -> [Num; N] {
    let mut to = [ZERO; N];
    let mut i = 0;
    while i < N {
        to[i] = factor(from[i], bits);
        i += 1;
    }
    to
}

const fn scaled_rows<const N: usize, const M: usize>(from: &[[i32; N]; M]) -> [[Num; N]; M] {
    let mut to = [[ZERO; N]; M];
    let mut i = 0;
    while i < M {
        to[i] = scaled(&from[i], 23);
        i += 1;
    }
    to
}

static A: [[Num; 8]; 8] = scaled_rows(&DCT_A);
static B: [[Num; 7]; 8] = scaled_rows(&DCT_B);
static JOIN_A: [Num; 16] = scaled(&MOD_A, 23);
static JOIN_B: [Num; 8] = scaled(&MOD_B, 23);
static JOIN_C: [Num; 32] = scaled(&MOD_C, 23);
static JOIN64_A: [Num; 32] = scaled(&MOD64_A, 23);
static JOIN64_B: [Num; 16] = scaled(&MOD64_B, 23);
static JOIN64_C: [Num; 64] = scaled(&MOD64_C, 23);

/// What each output is made of: every second transform from the newest on, and every second from
/// the one before on, whose sum is rounded by itself.
type Window<const N: usize> = [[[Num; 8]; 2]; N];

const fn window<const N: usize, const ALL: usize>(from: &[i32; ALL], bits: u32) -> Window<N> {
    let mut to = [[[ZERO; 8]; 2]; N];
    let mut i = 0;
    while i < N * 16 {
        to[i % N][i / N % 2][i / N / 2] = factor(from[i], bits);
        i += 1;
    }
    to
}

static WINDOW: Window<32> = window(&WINDOW_32, 21);
static PERFECT: Window<32> = window(&WINDOW_32_PERFECT, 21);
static DOUBLE: Window<64> = window(&WINDOW_64, 20);

/// Whether the transform is made without clipping where no band is loud. Then the sizes of all bands add up to
/// 2^22 at most, and no number in it is more than 1.9952 times that, or 47 more by rounding, as `CLIP` false
/// in `tests` shows: all have 24 bits.
const UNCLIPPED: bool = cfg!(target_arch = "x86_64");

/// Room for `N` numbers or vectors, not cleared: that would take a tenth of the synthesis' time.
struct Room<T, const N: usize>(MaybeUninit<[T; N]>);

impl<T: Copy, const N: usize> Room<T, N> {
    #[inline(always)]
    fn new() -> Self {
        Room(MaybeUninit::uninit())
    }

    /// # Safety
    /// Each must be written before it is read, and all bits must make a `T`.
    #[inline(always)]
    unsafe fn all(&mut self) -> &mut [T; N] {
        &mut *self.0.as_mut_ptr()
    }
}

#[inline(always)]
fn clip<E: Eight, const CLIP: bool>(v: E) -> E {
    if CLIP { v.clip() } else { v }
}

#[inline(always)]
fn clip_all<E: Eight, const CLIP: bool>(values: &mut [E]) {
    if CLIP {
        for v in values {
            *v = v.clip();
        }
    }
}

/// How many of a transform's `n` numbers have to be looked at. With `LOW` all behind the one in the middle are 0, and then so
/// they are in the halves it is split into, down to the last ones: they are neither written nor read.
#[inline(always)]
const fn used<const LOW: bool>(n: usize) -> usize {
    if LOW { n / 2 + 1 } else { n }
}

/// Split `from` for two transforms of half the size: sums of neighbours, in pairs from the first
/// one on and from the second.
#[inline(always)]
fn split<E: Eight, const LOW: bool>(from: &[E], to: &mut [E]) {
    let half = from.len() / 2;
    let (even, odd) = to.split_at_mut(half);
    for i in 0..used::<LOW>(half) {
        if LOW && 2 * i == half {
            // The one in the middle is the last that isn't 0.
            even[i] = from[2 * i];
            odd[i] = from[2 * i].add(from[2 * i - 1]);
            break;
        }
        even[i] = from[2 * i].add(from[2 * i + 1]);
        odd[i] = if i > 0 { from[2 * i].add(from[2 * i - 1]) } else { from[0] };
    }
}

/// The same for what came out as `odd`: every other one, and sums of the rest.
#[inline(always)]
fn split_odd<E: Eight, const LOW: bool>(from: &[E], to: &mut [E]) {
    let half = from.len() / 2;
    let (even, odd) = to.split_at_mut(half);
    for i in 0..used::<LOW>(half) {
        if LOW && 2 * i == half {
            (even[i], odd[i]) = (from[2 * i], from[2 * i - 1]);
            break;
        }
        even[i] = from[2 * i];
        odd[i] = if i > 0 { from[2 * i - 1].add(from[2 * i + 1]) } else { from[1] };
    }
}

#[inline(always)]
fn dct_a<E: Eight, const CLIP: bool, const LOW: bool>(from: &[E], to: &mut [E]) {
    let from: &[E; 8] = from.first_chunk().unwrap();
    for (to, by) in to.iter_mut().zip(&A) {
        let mut sum = from[0].first_times(by[0]);
        for k in 1..used::<LOW>(8) {
            sum = from[k].times_add(by[k], sum);
        }
        *to = clip::<E, CLIP>(E::rounded(sum));
    }
}

/// The outputs are the sums and the differences of two halves.
#[inline(always)]
fn dct_b<E: Eight, const CLIP: bool, const LOW: bool>(from: &[E], to: &mut [E]) {
    let (from, to): (&[E; 8], &mut [E; 8]) = (from.first_chunk().unwrap(), to.first_chunk_mut().unwrap());
    let first = from[0].first_wide();
    for i in 0..4 {
        let by = &B[i];
        let (mut even, mut odd) = (first, from[1].times(by[0]));
        for k in [2, 4, 6] {
            if k < used::<LOW>(8) {
                even = from[k].times_add(by[k - 1], even);
            }
            if k + 1 < used::<LOW>(8) {
                odd = from[k + 1].times_add(by[k], odd);
            }
        }
        to[i] = clip::<E, CLIP>(E::rounded(E::add_wide(even, odd)));
        to[7 - i] = clip::<E, CLIP>(E::rounded(E::sub_wide(even, odd)));
    }
}

/// Join two halves into one of twice the size: sums, then differences backwards, each scaled.
#[inline(always)]
fn join<E: Eight>(by: &[Num], from: &[E], to: &mut [E]) {
    let half = by.len() / 2;
    let (from, to, by) = (&from[..2 * half], &mut to[..2 * half], &by[..2 * half]);
    for i in 0..half {
        let (a, b) = (from[i], from[half + i]);
        to[i] = E::rounded(a.add(b).first_times(by[i]));
        to[2 * half - 1 - i] = E::rounded(a.sub(b).first_times(by[2 * half - 1 - i]));
    }
}

/// The same for the odd ones, where only the second half is scaled, beforehand.
#[inline(always)]
fn join_odd<E: Eight>(by: &[Num], from: &[E], to: &mut [E]) {
    let half = by.len();
    let (from, to) = (&from[..2 * half], &mut to[..2 * half]);
    for i in 0..half {
        let second = E::rounded(from[half + i].first_times(by[i]));
        to[i] = from[i].add(second);
        to[2 * half - 1 - i] = from[i].sub(second);
    }
}

/// The transform's last step, to where `past` goes on. Loud input was divided by four, and now its output is
/// multiplied.
#[inline(always)]
fn finish<E: Eight, const CLIP: bool>(from: &mut [E], loud: Option<E>, to: &mut Rows, at: usize) {
    if let Some(loud) = loud {
        for v in &mut *from {
            *v = v.up(loud);
        }
    }
    let half = from.len() / 2;
    let (first, second) = to[..2 * half].split_at_mut(half);
    for i in 0..half {
        let (a, b) = (clip::<E, CLIP>(from[i]), clip::<E, CLIP>(from[2 * half - 1 - i]));
        clip::<E, CLIP>(a.sub(b)).store(first[i][PAST + at..].first_chunk_mut().unwrap());
        clip::<E, CLIP>(a.add(b)).store(second[i][PAST + at..].first_chunk_mut().unwrap());
    }
}

#[inline(always)]
fn transform_32<E: Eight, const CLIP: bool>(a: &mut [E; 32], loud: Option<E>, to: &mut Rows, at: usize) {
    let mut room = Room::<E, 32>::new();
    // SAFETY: `split` writes all of it.
    let b = unsafe { room.all() };
    // Sums of two can't be too large yet.
    split::<E, false>(a, b);
    split::<E, false>(&b[..16], &mut a[..16]);
    split_odd::<E, false>(&b[16..], &mut a[16..]);
    clip_all::<E, CLIP>(a);
    dct_a::<E, CLIP, false>(&a[..8], &mut b[..8]);
    for i in [8, 16, 24] {
        dct_b::<E, CLIP, false>(&a[i..i + 8], &mut b[i..i + 8]);
    }
    join(&JOIN_A, &b[..16], &mut a[..16]);
    join_odd(&JOIN_B, &b[16..], &mut a[16..]);
    clip_all::<E, CLIP>(a);
    join(&JOIN_C, a, b);
    finish::<E, CLIP>(b, loud, to, at);
}

#[inline(always)]
fn transform_64<E: Eight, const CLIP: bool, const LOW: bool>(a: &mut [E; 64], loud: Option<E>, to: &mut Rows, at: usize) {
    let mut room = Room::<E, 64>::new();
    // SAFETY: `split` writes all of it.
    let b = unsafe { room.all() };
    split::<E, LOW>(a, b);
    clip_all::<E, CLIP>(b);
    split::<E, LOW>(&b[..32], &mut a[..32]);
    split_odd::<E, LOW>(&b[32..], &mut a[32..]);
    clip_all::<E, CLIP>(a);
    split::<E, LOW>(&a[..16], &mut b[..16]);
    for i in [16, 32, 48] {
        split_odd::<E, LOW>(&a[i..i + 16], &mut b[i..i + 16]);
    }
    clip_all::<E, CLIP>(b);
    dct_a::<E, CLIP, LOW>(&b[..8], &mut a[..8]);
    for i in (8..64).step_by(8) {
        dct_b::<E, CLIP, LOW>(&b[i..i + 8], &mut a[i..i + 8]);
    }
    join(&JOIN_A, &a[..16], &mut b[..16]);
    for i in [16, 32, 48] {
        join_odd(&JOIN_B, &a[i..i + 16], &mut b[i..i + 16]);
    }
    clip_all::<E, CLIP>(b);
    join(&JOIN64_A, &b[..32], &mut a[..32]);
    join_odd(&JOIN64_B, &b[32..], &mut a[32..]);
    clip_all::<E, CLIP>(a);
    join(&JOIN64_C, a, b);
    finish::<E, CLIP>(b, loud, to, at);
}

by_eight! {
    make_32 = plain_32(past: &mut Rows, at: usize, perfect: [bool; 2], bands: &[[i32; LANES]; 32], to: &mut [i32])
}

#[inline(always)]
fn plain_32<E: Eight>(past: &mut Rows, at: usize, perfect: [bool; 2], bands: &[[i32; LANES]; 32], to: &mut [i32]) {
    let mut room = Room::new();
    // SAFETY: `load_rows` writes as many as there are bands.
    let a: &mut [E; 32] = unsafe { room.all() };
    match E::load_rows(bands, a) {
        None if UNCLIPPED => transform_32::<E, false>(a, None, past, at),
        loud => {
            if let Some(loud) = loud {
                a.iter_mut().for_each(|v| *v = v.down(loud));
            }
            transform_32::<E, true>(a, loud, past, at);
        }
    }
    let [last, now] = perfect.map(|p| if p { &PERFECT } else { &WINDOW });
    put::<E, 32, 21>(past, at, last, now, to);
}

by_eight! {
    make_64 = plain_64(past: &mut Rows, at: usize, low: bool, bands: &[[i32; LANES]; 64], to: &mut [i32])
}

#[inline(always)]
fn plain_64<E: Eight>(past: &mut Rows, at: usize, low: bool, bands: &[[i32; LANES]; 64], to: &mut [i32]) {
    let mut room = Room::new();
    // SAFETY: `load_rows` writes the bands that count, and below come zeros for the one in the middle, or for all others.
    let a: &mut [E; 64] = unsafe { room.all() };
    let count = if low { 32 } else { 64 };
    match E::load_rows(&bands[..count], &mut a[..count]) {
        None if UNCLIPPED && low => {
            a[32] = E::load(&[ZERO; LANES]);
            transform_64::<E, false, true>(a, None, past, at);
        }
        None if UNCLIPPED => transform_64::<E, false, false>(a, None, past, at),
        loud => {
            a[count..].fill(E::load(&[ZERO; LANES]));
            if let Some(loud) = loud {
                a.iter_mut().for_each(|v| *v = v.down(loud));
            }
            transform_64::<E, true, false>(a, loud, past, at);
        }
    }
    put::<E, 64, 20>(past, at, &DOUBLE, &DOUBLE, to);
}

/// Make the first output again with the window before in its second sum.
#[cold]
#[inline(never)]
fn change<const N: usize, const BITS: i32>(past: &Rows, from: usize, last: &Window<N>, window: &Window<N>, out: &mut [[i32; LANES]; N]) {
    let half = N / 2;
    for (i, out) in out.iter_mut().enumerate() {
        let at = if i < half { i } else { N - 1 - i };
        let [first, _] = Plain::products::<BITS>([&window[i][0]; 2], past[at][from + PAST - 14..].first_chunk().unwrap());
        let [second, _] = Plain::products::<BITS>([&last[i][1]; 2], past[half + at][from + PAST - 15..].first_chunk().unwrap());
        out[0] = first.add(second).clip().whole()[0];
    }
}

/// The window, and the output in order. `last` is the window of the output before.
#[inline(always)]
fn put<E: Eight, const N: usize, const BITS: i32>(past: &mut Rows, at: usize, last: &Window<N>, window: &Window<N>, to: &mut [i32]) {
    let half = N / 2;
    let mut room = Room::<[i32; LANES], N>::new();
    // SAFETY: the loop writes both halves of it.
    let out = unsafe { room.all() };
    // The second half of the output has the transform's numbers backwards.
    for i in 0..half {
        let (first, second) = (past[i][at + PAST - 14..].first_chunk().unwrap(), past[half + i][at + PAST - 15..].first_chunk().unwrap());
        [out[i], out[N - 1 - i]] = E::outputs::<BITS>([&window[i], &window[N - 1 - i]], first, second);
    }
    if !std::ptr::eq(last, window) {
        change::<N, BITS>(past, at, last, window, out);
    }
    for (i, rows) in out.as_chunks::<8>().0.iter().enumerate() {
        E::turn(rows, &mut to[8 * i..], N);
    }
    if at == (TURNS - 1) * LANES {
        for row in &mut past[..N] {
            // By value: moving so few within a slice is a call, which takes four times as long.
            let last: [Num; PAST] = *row.last_chunk().unwrap();
            *row.first_chunk_mut().unwrap() = last;
        }
    }
}

impl Synth {
    pub fn new() -> Self {
        Synth { past: Box::new(Past([[ZERO; _]; _])), turn: 0, perfect: false }
    }

    pub fn reset(&mut self) {
        self.past.0 = [[ZERO; _]; _];
    }

    /// Where the new values go.
    fn next(&mut self) -> usize {
        let turn = self.turn % TURNS;
        self.turn = turn + 1;
        turn * LANES
    }

    /// Eight times 32 samples out of eight of each of 32 bands.
    pub fn make_32(&mut self, perfect: bool, bands: &[[i32; LANES]; 32], to: &mut [i32]) {
        let at = self.next();
        make_32(&mut self.past.0, at, [self.perfect, perfect], bands, to);
        self.perfect = perfect;
    }

    /// Eight times 64 samples out of eight of each of 64 bands. If `low`, the upper 32 are silent, whatever `bands` has there.
    pub fn make_64(&mut self, low: bool, bands: &[[i32; LANES]; 64], to: &mut [i32]) {
        let at = self.next();
        make_64(&mut self.past.0, at, low, bands, to);
    }
}

/// The LFE's filter for eight outputs at a time, by the sample they are made of.
static LFE: [[Lanes; 8]; 8] = {
    let mut to = [[[ZERO; LANES]; 8]; 8];
    let mut i = 0;
    while i < 256 {
        let v = factor(LFE_FIR[i], 23);
        let (first, last) = (i / 8, 63 - i / 8);
        to[first / 8][i % 8][first % 8] = v;
        to[last / 8][7 - i % 8][last % 8] = v;
        i += 1;
    }
    to
};

by_eight! {
    /// Make 64 samples of the LFE out of each but the first seven, which are the past.
    pub interpolate = plain_interpolate(lfe: &[i32], to: &mut [i32])
}

#[inline(always)]
fn plain_interpolate<E: Eight>(lfe: &[i32], to: &mut [i32]) {
    for (lfe, to) in lfe.windows(8).zip(to.chunks_exact_mut(64)) {
        for (to, by) in to.chunks_exact_mut(LANES).zip(&LFE) {
            let mut sum = E::load(&by[0]).times(number(lfe[7]));
            for k in 1..8 {
                sum = E::load(&by[k]).times_add(number(lfe[7 - k]), sum);
            }
            to.copy_from_slice(&E::round::<23>(sum).clip().whole());
        }
    }
}

/// Twice as many samples of the LFE, from the second half of `plane` to all of it: a quarter and
/// three quarters of the way between two. `last` is the one before.
pub fn lfe_to_double_rate(plane: &mut [i32], last: &mut i32) {
    let half = plane.len() / 2;
    for i in 0..half {
        let (a, b) = (*last as i64, plane[half + i] as i64);
        plane[2 * i] = clip23(norm(2_097_471 * b + 6_291_137 * a, 23) as i64);
        plane[2 * i + 1] = clip23(norm(6_291_137 * b + 2_097_471 * a, 23) as i64);
        *last = b as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dts::fast::MOST;
    use crate::flac::made::Lcg;

    /// Made-up numbers, and bands of which no sum of eight is above `limit`.
    struct Made(Lcg);

    impl Made {
        fn next(&mut self, below: u32) -> u32 {
            self.0.next() % below
        }

        /// All of the limit in one band, the same in some, or by chance.
        fn bands<const N: usize>(&mut self, limit: i32) -> [[i32; LANES]; N] {
            let mut bands = [[0; LANES]; N];
            for lane in 0..LANES {
                let count = [1, N, 1 + self.next(N as u32) as usize][self.next(3) as usize];
                let (first, even, mut left) = (self.next(N as u32) as usize, self.next(2) == 0, limit);
                for k in 0..count {
                    let size = if even || k + 1 == count { left / (count - k) as i32 } else { self.next(left as u32 + 1) as i32 };
                    left -= size;
                    bands[(first + k) % N][lane] = if self.next(2) == 0 { size } else { -size };
                }
            }
            bands
        }
    }

    /// Where no band is loud, nothing in the transforms is ever clipped.
    #[test]
    fn nothing_to_clip_where_nothing_is_loud() {
        fn both<const N: usize>(made: &mut Made, transform: [fn(&mut [Plain; N], &mut Rows); 2]) {
            let bands = made.bands::<N>(1 << 22);
            let done = transform.map(|transform| {
                let mut a = [Plain::load(&[ZERO; LANES]); N];
                assert!(Plain::load_rows(&bands, &mut a).is_none());
                let mut to = Box::new(Past([[ZERO; _]; _]));
                transform(&mut a, &mut to.0);
                to
            });
            assert!(done[0].0 == done[1].0, "{bands:?}");
        }
        let mut made = Made(Lcg(1));
        for _ in 0..2000 {
            both::<32>(&mut made, [|a, to| transform_32::<_, true>(a, None, to, 0), |a, to| transform_32::<_, false>(a, None, to, 0)]);
            both::<64>(&mut made, [|a, to| transform_64::<_, true, false>(a, None, to, 0), |a, to| transform_64::<_, false, false>(a, None, to, 0)]);
        }
    }

    /// All versions make the same of quiet and loud bands, at the edge between the two too, and where the window changes.
    #[test]
    fn synthesis_as_the_plain_one() {
        let mut made = Made(Lcg(2));
        for round in 0..200 {
            let limits: [i32; 11] = std::array::from_fn(|_| [1 << 22, (1 << 22) + 1, 1 << 23, 5 << 22, 1 << made.next(23)][made.next(5) as usize]);
            let perfect = limits.map(|_| made.next(4) == 0);
            let low = limits.map(|_| made.next(2) == 0);
            let bands = limits.map(|l| (made.bands::<32>(l), made.bands::<64>(l)));
            // The last ones are told that the upper half is silent where it is.
            let done = [(0, false), (1, false), (u8::MAX, false), (0, true), (1, true), (u8::MAX, true)].map(|(most, told)| {
                MOST.set(most);
                let (mut a, mut b) = (Synth::new(), Synth::new());
                let mut out = vec![0; 11 * 96 * LANES];
                for ((((of_32, of_64), perfect), low), out) in bands.iter().zip(perfect).zip(low).zip(out.chunks_exact_mut(96 * LANES)) {
                    let (first, second) = out.split_at_mut(32 * LANES);
                    a.make_32(perfect, of_32, first);
                    let mut of_64 = *of_64;
                    if low && !told {
                        of_64[32..].fill([0; LANES]);
                    }
                    b.make_64(low && told, &of_64, second);
                }
                MOST.set(u8::MAX);
                out
            });
            assert!(done.iter().all(|d| *d == done[0]), "round {round}: {limits:?}");
        }
    }
}
