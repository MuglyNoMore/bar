/* SoX Resampler Library      Copyright (c) 2007-18 robs@users.sourceforge.net
 *
 * This library is free software; you can redistribute it and/or modify it
 * under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or (at
 * your option) any later version.
 *
 * This library is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser
 * General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this library; if not, see <https://www.gnu.org/licenses/>.
 */

// Ported to Rust for barfoo from libsoxr 0.1.3's cr.c (dft_stage_fn, dft_stage_init), half-fir.h, poly-fir.h, poly-fir0.h and
// fifo.h. See COPYING.soxr.

//! The stages at work. Each does as much as what has come in allows, so that packets of any size give the same samples.

use super::fft::{spectrum, Blocks};
use super::plan::{Dft, Kind, Plan, Poly, MULT32};
use super::simd::{kernel, Aligned, Real, Vector};

/// Samples on their way from one stage to the next.
pub struct Fifo<S> {
    data: Aligned<S>,
    begin: usize,
    end: usize,
}

impl<S: Real> Fifo<S> {
    pub fn new() -> Self {
        Fifo { data: Aligned::new(0), begin: 0, end: 0 }
    }

    /// Empty, but with its memory.
    pub fn clear(&mut self) {
        (self.begin, self.end) = (0, 0);
    }

    pub fn len(&self) -> usize {
        self.end - self.begin
    }

    pub fn samples(&self) -> &[S] {
        &self.data[self.begin..self.end]
    }

    fn consume(&mut self, n: usize) {
        debug_assert!(n <= self.len());
        self.begin += n;
    }

    pub fn zeros(&mut self, n: usize) {
        self.room(n);
        self.data[self.end..self.end + n].fill(S::default());
        self.end += n;
    }

    /// Room for `n` more, which count once `written` says so. What is left goes to the front where that is little work, so that the
    /// memory is the same over and over and stays in the cache.
    pub fn room(&mut self, n: usize) -> *mut S {
        let (len, short) = (self.len(), self.data.len() - self.end < n);
        if self.begin > 0 && (len <= n || short) {
            self.data.copy_within(self.begin..self.end, 0);
            (self.begin, self.end) = (0, len);
        }
        if self.data.len() - self.end < n {
            let mut data = Aligned::new(2 * (len + n));
            data[..len].copy_from_slice(self.samples());
            (self.data, self.begin, self.end) = (data, 0, len);
        }
        self.data[self.end..].as_mut_ptr()
    }

    /// `n` samples were written where `room` for at least as many said.
    pub fn written(&mut self, n: usize) {
        debug_assert!(n <= self.data.len() - self.end);
        self.end += n;
    }
}

/// A stage of one channel: what waits for it, and where it is.
pub struct State<S> {
    pub fifo: Fifo<S>,
    /// Places or phases to the next sample, or parts of `MULT32`.
    at: u64,
    /// Samples to leave out before the next one kept.
    skip: usize,
}

/// What channels and streams share.
pub struct Design<S> {
    pub stages: Vec<Stage<S>>,
    pub scratch: usize,
}

pub struct Stage<S> {
    preload: usize,
    kind: Work<S>,
}

enum Work<S> {
    Half(HalfStage<S>),
    Dft(DftStage<S>),
    Lanes(LaneStage<S>),
    Phases(PhaseStage<S>),
    Between(BetweenStage<S>),
}

impl<S: Real> Design<S> {
    pub fn new<V: Vector<S = S>>(plan: &Plan) -> Self {
        let mut scratch = 0;
        let mut stages = Vec::new();
        for stage in &plan.stages {
            let mut less = 0;
            let (kind, padding) = match &stage.kind {
                Kind::Half(coefs) => {
                    let h = HalfStage::new(coefs, V::WIDE);
                    let more = 2 * (h.coefs.len() - coefs.len());
                    (Work::Half(h), more)
                }
                Kind::Dft(d) => {
                    let d = DftStage::new::<V>(d);
                    scratch = scratch.max(d.scratch);
                    (Work::Dft(d), 0)
                }
                Kind::Poly(p) => {
                    let taps = p.taps.next_multiple_of(V::N);
                    let period = (1..).find(|n| *n as u64 * p.step % p.phases as u64 == 0).unwrap_or(1);
                    if p.order > 0 {
                        (Work::Between(BetweenStage::new(p, taps)), taps - p.taps)
                    } else if period < PERIOD.end {
                        let lanes = LaneStage::new(p, period * PERIOD.start.div_ceil(period));
                        scratch = scratch.max(lanes.scratch::<V>());
                        // The zeros in front of the taps, all but the one that makes them even.
                        less = p.zeros - lanes.pad;
                        (Work::Lanes(lanes), 0)
                    } else {
                        (Work::Phases(PhaseStage::new(p, taps, period)), taps - p.taps)
                    }
                }
            };
            stages.push(Stage { preload: stage.preload + padding - less, kind });
        }
        Design { stages, scratch: scratch.max(HALF_SCRATCH) }
    }

    /// The states of a new channel.
    pub fn states(&self) -> Vec<State<S>> {
        self.stages.iter().map(|_| State { fifo: Fifo::new(), at: 0, skip: 0 }).collect()
    }

    pub fn reset(&self, states: &mut [State<S>]) {
        for (stage, state) in self.stages.iter().zip(states) {
            state.fifo.clear();
            state.fifo.zeros(stage.preload);
            state.skip = 0;
            state.at = match &stage.kind {
                Work::Dft(d) => d.at,
                Work::Between(b) => b.at,
                _ => 0,
            };
        }
    }

    /// Takes what is in the first stage's `fifo` through all of them.
    ///
    /// # Safety
    /// `V` must be what the design was made for, and the processor's.
    pub unsafe fn run<V: Vector<S = S>>(&self, states: &mut [State<S>], out: &mut Fifo<S>, scratch: &mut [S]) {
        debug_assert!(scratch.len() >= self.scratch);
        for (i, stage) in self.stages.iter().enumerate() {
            let (before, after) = states.split_at_mut(i + 1);
            let state = &mut before[i];
            let out = after.first_mut().map_or(&mut *out, |s| &mut s.fifo);
            match &stage.kind {
                Work::Half(h) => h.run::<V>(state, out, scratch),
                Work::Dft(d) => d.run::<V>(state, out, scratch),
                Work::Lanes(l) => l.run::<V>(state, out, scratch),
                Work::Phases(p) => p.run::<V>(state, out),
                Work::Between(b) => b.run::<V>(state, out),
            }
        }
    }
}

/// Overlap and save.
struct DftStage<S> {
    blocks: Blocks<S>,
    length: usize,
    overlap: usize,
    l: usize,
    /// Zeros go between the samples by hand, as `l` isn't a power of 2.
    stuffed: bool,
    /// Every second sample is left out with the upper half of the spectrum.
    down: usize,
    /// Of what comes out then one in so many is kept.
    keep: usize,
    /// Where the first sample is.
    at: u64,
    scratch: usize,
}

impl<S: Real> DftStage<S> {
    fn new<V: Vector<S = S>>(d: &Dft) -> Self {
        let mut spectrum = spectrum(&d.coefs, d.length);
        let down = if d.drop { 2 } else { 1 };
        if d.drop && d.m == 4 {
            // Three quarters are left out, and half of what is at the edge.
            let edge = d.length / 8;
            spectrum[edge] *= 0.5;
            spectrum[edge + 1..].fill(0.);
        }
        let stuffed = !d.l.is_power_of_two();
        let blocks = Blocks::new::<V>(&spectrum, if stuffed { 1 } else { d.l }, down);
        // Room for a stuffed block, and for one of which not all is kept.
        let scratch = blocks.scratch + 2 * d.length;
        let at = (d.coefs.len() / 2 % d.l) as u64;
        DftStage { blocks, length: d.length, overlap: d.coefs.len() - 1, l: d.l, stuffed, down, keep: d.m / down, at, scratch }
    }

    unsafe fn run<V: Vector<S = S>>(&self, state: &mut State<S>, out: &mut Fifo<S>, scratch: &mut [S]) {
        let (extra, scratch) = scratch.split_at_mut(2 * self.length);
        let (block, whole) = extra.split_at_mut(self.length);
        while state.at as usize + self.l * state.fifo.len() >= self.length {
            let at = state.at as usize;
            let input = state.fifo.samples();
            let x = if self.stuffed {
                block.fill(S::default());
                block[at..].iter_mut().step_by(self.l).zip(input).for_each(|(b, x)| *b = *x);
                block.as_ptr()
            } else {
                input.as_ptr()
            };
            let (from, count) = (self.overlap / 2 / self.down, (self.length - self.overlap) / self.down);
            if self.keep == 1 {
                self.blocks.run::<V>(x, scratch.as_mut_ptr(), out.room(count), from, count);
                out.written(count);
            } else {
                self.blocks.run::<V>(x, scratch.as_mut_ptr(), whole.as_mut_ptr(), from, count);
                let kept = (count - state.skip.min(count)).div_ceil(self.keep);
                let to = out.room(kept);
                for i in 0..kept {
                    *to.add(i) = whole[state.skip + i * self.keep];
                }
                out.written(kept);
                state.skip = state.skip + kept * self.keep - count;
            }
            let places = self.length - self.overlap - at + self.l - 1;
            state.fifo.consume(places / self.l);
            if self.stuffed {
                state.at = (self.l - 1 - places % self.l) as u64;
            }
        }
    }
}

/// Decimate by 2 using a FIR with odd length. All but the middle one of its even coefficients are 0.
struct HalfStage<S> {
    coefs: Aligned<S>,
}

/// Samples made at a time, and what they take: the odd samples around them, and the even ones.
const HALF_AT_ONCE: usize = 512;
/// The most coefficients there are.
const HALF_COEFS: usize = 13;
/// Room for the samples of one kind, with a stretch around them for each of up to eight lanes.
const HALF_ROOM: usize = HALF_AT_ONCE + 2 * HALF_COEFS * 8;
const HALF_SCRATCH: usize = 2 * HALF_ROOM;

impl<S: Real> HalfStage<S> {
    /// Filled up with zeros to a length that there is a loop for.
    fn new(coefs: &[f64], wide: bool) -> Self {
        let len = [8, 11, HALF_COEFS].into_iter().find(|l| wide && *l >= coefs.len()).unwrap_or(coefs.len());
        HalfStage { coefs: Aligned::of(&[coefs, &vec![0.; len - coefs.len()]].concat()) }
    }

    unsafe fn run<V: Vector<S = S>>(&self, state: &mut State<S>, out: &mut Fifo<S>, scratch: &mut [S]) {
        let n = self.coefs.len();
        // With wide vectors what is too little for all lanes waits for more.
        while V::WIDE {
            let each = (state.fifo.len().saturating_sub(4 * n) / (8 * V::N) * 4).min(HALF_AT_ONCE / V::N);
            if each == 0 {
                return;
            }
            halve_lanes::<V>(state.fifo.samples().as_ptr(), &self.coefs, each, out.room(each * V::N), scratch.as_mut_ptr());
            out.written(each * V::N);
            state.fifo.consume(2 * each * V::N);
        }
        let mut left = state.fifo.len().saturating_sub(4 * n).div_ceil(2);
        while left > 0 {
            let count = left.min(HALF_AT_ONCE);
            halve::<V>(state.fifo.samples().as_ptr(), &self.coefs, count, out.room(count.next_multiple_of(4 * V::N)), scratch.as_mut_ptr());
            out.written(count);
            state.fifo.consume(2 * count);
            left -= count;
        }
    }
}

kernel! {
    /// `halve` for `each` results of every lane, a multiple of four, to the bit. A lane has a stretch of its own, so that all loads are of whole
    /// aligned vectors. Takes one sample more than are needed.
    fn halve_lanes(x: *const V::S, coefs: &[V::S], each: usize, to: *mut V::S, scratch: *mut V::S) {
        match coefs.len() {
            8 => halve_loop::<V, 8>(x, coefs, each, to, scratch),
            11 => halve_loop::<V, 11>(x, coefs, each, to, scratch),
            _ => halve_loop::<V, HALF_COEFS>(x, coefs, each, to, scratch),
        }
    }
}

#[inline(always)]
unsafe fn halve_loop<V: Vector, const C: usize>(x: *const V::S, coefs: &[V::S], each: usize, to: *mut V::S, scratch: *mut V::S) {
    let coefs: &[V::S; C] = coefs.try_into().unwrap();
    let (evens, odds) = (scratch, scratch.add(HALF_ROOM));
    for i in (0..2 * each + 4 * C).step_by(4) {
        let mut m = [V::zero(); 4];
        for (k, m) in m.iter_mut().enumerate() {
            *m = V::load_groups(x.add(2 * k * each + i), 8 * each);
        }
        for (k, m) in V::turn(m).iter().enumerate() {
            m.store(if k % 2 == 0 { evens } else { odds }.add((i / 2 + k / 2) * V::N));
        }
    }
    let half = V::splat(&V::S::of(0.5));
    let (middle, before, after) = (evens.add(C * V::N), odds.add((C - 1) * V::N), odds.add(C * V::N));
    for i in (0..each).step_by(4) {
        let (mut left, mut right) = ([V::zero(); 4], [V::zero(); 4]);
        for (k, left) in left.iter_mut().enumerate() {
            *left = V::load(middle.add((i + k) * V::N)).mul(half);
        }
        let (before, after) = (before.add(i * V::N), after.add(i * V::N));
        for (j, c) in coefs.iter().enumerate() {
            let c = V::splat(c);
            for k in 0..4 {
                left[k] = V::load(before.add(k * V::N).sub(j * V::N)).madd(c, left[k]);
                right[k] = V::load(after.add((k + j) * V::N)).madd(c, right[k]);
            }
        }
        for k in 0..4 {
            left[k] = left[k].add(right[k]);
        }
        for (k, m) in V::turn(left).iter().enumerate() {
            m.store_groups(to.add(k * each + i), 4 * each);
        }
    }
}

kernel! {
    /// `x`: the first sample any of the `count` results takes, twice as many before the middle as there are coefficients.
    /// Writes four vectors at a time.
    fn halve(x: *const V::S, coefs: &[V::S], count: usize, to: *mut V::S, scratch: *mut V::S) {
        let (evens, odds, n) = (scratch, scratch.add(HALF_ROOM), coefs.len());
        // The last vectors must not be loaded past the samples there are.
        let total = 2 * count + 4 * n - 1;
        let pairs = total / 2;
        let mut i = 0;
        while 2 * i + 2 * V::N <= total {
            let (e, o) = V::unzip(V::load(x.add(2 * i)), V::load(x.add(2 * i + V::N)));
            e.store(evens.add(i));
            o.store(odds.add(i));
            i += V::N;
        }
        while i < pairs {
            *evens.add(i) = *x.add(2 * i);
            *odds.add(i) = *x.add(2 * i + 1);
            i += 1;
        }
        // Result `i` is at even sample `i + n`, between odd ones `i + n - 1` and `i + n`. Eight sums at once keep the multipliers busy.
        let half = V::splat(&V::S::of(0.5));
        let (middle, before, after, coefs) = (evens.add(n), odds.add(n - 1), odds.add(n), coefs.as_ptr());
        let mut i = 0;
        while i < count {
            let (mut left, mut right) = ([V::zero(); 4], [V::zero(); 4]);
            for (k, left) in left.iter_mut().enumerate() {
                *left = V::load(middle.add(i + k * V::N)).mul(half);
            }
            for j in 0..n {
                let c = V::splat(coefs.add(j));
                for k in 0..4 {
                    let at = i + k * V::N;
                    left[k] = V::load(before.add(at - j)).madd(c, left[k]);
                    right[k] = V::load(after.add(at + j)).madd(c, right[k]);
                }
            }
            // With conditions here the compiler takes the sums apart.
            for k in 0..4 {
                left[k].add(right[k]).store(to.add(i + k * V::N));
            }
            i += 4 * V::N;
        }
    }
}

/// Resample using a non-interpolated poly-phase FIR whose phases come again soon: each lane has a period of its own, so that all lanes
/// take the same coefficients.
struct LaneStage<S> {
    /// Taps, an even number: `pad` more than there are, at the front.
    taps: usize,
    pad: usize,
    /// Results of a period, and the samples that go in.
    period: usize,
    advance: usize,
    /// Where each result of a period begins. Result `period - i` has the coefficients of `i` backwards: only those of the first half are kept,
    /// and `ends` has where the other half's last samples are.
    places: Vec<u32>,
    ends: Vec<u32>,
    coefs: Aligned<S>,
}

/// Periods are at least so long, or are done several times over, and at most so long.
const PERIOD: std::ops::Range<usize> = 64..640;

impl<S: Real> LaneStage<S> {
    fn new(p: &Poly, period: usize) -> Self {
        let real = p.taps - p.zeros;
        let taps = real.next_multiple_of(2);
        let pad = taps - real;
        let at = |i: usize| p.at as usize + i * p.step as usize;
        let mut coefs = Vec::new();
        for i in 0..period / 2 + 2 {
            let row = at(i) % p.phases * p.taps;
            coefs.resize(coefs.len() + pad, 0.);
            coefs.extend_from_slice(&p.coefs[row + p.zeros..row + p.taps]);
        }
        let place = |i: usize| (at(i) / p.phases) as u32;
        // The last coefficient of phase 0 is 0, and the others of it are the same backwards.
        let ends = (0..period / 2 + 2).map(|i| place(period - i) + (taps - 1 + pad) as u32 - u32::from(at(i) % p.phases == 0)).collect();
        LaneStage { taps, pad, period, advance: period * p.step as usize / p.phases, places: (0..=period).map(place).collect(), ends, coefs: Aligned::of(&coefs) }
    }

    /// Samples of each lane.
    fn rows(&self) -> usize {
        (self.places[self.period] as usize + self.taps + self.pad).next_multiple_of(4)
    }

    fn scratch<V: Vector>(&self) -> usize {
        (self.rows() + self.period + 24) * V::N
    }

    unsafe fn run<V: Vector<S = S>>(&self, state: &mut State<S>, out: &mut Fifo<S>, scratch: &mut [S]) {
        let count = self.period * V::N;
        while state.fifo.len() >= self.advance * (V::N - 1) + self.rows() {
            side_by_side::<V>(state.fifo.samples().as_ptr(), self.rows(), self.advance, self.taps, &self.places, &self.ends, self.coefs.as_ptr(), out.room(count + 4), scratch.as_mut_ptr());
            out.written(count);
            state.fifo.consume(self.advance * V::N);
        }
    }
}

kernel! {
    fn side_by_side(x: *const V::S, rows: usize, advance: usize, taps: usize, places: &[u32], ends: &[u32], coefs: *const V::S, to: *mut V::S, scratch: *mut V::S) {
        let made = scratch.add((rows + 9) * V::N);
        // Row `i` gets sample `i` of all lanes.
        for i in (0..rows).step_by(4) {
            let mut m = [V::zero(); 4];
            for (k, m) in m.iter_mut().enumerate() {
                *m = V::load_groups(x.add(k * advance + i), 4 * advance);
            }
            for (k, m) in V::turn(m).iter().enumerate() {
                m.store(scratch.add((i + k) * V::N));
            }
        }
        let period = places.len() - 1;
        for i in (0..=period / 2).step_by(2) {
            // Two results, and the two that are as far from the end.
            let (x0, x1) = (scratch.add(V::N * *places.get_unchecked(i) as usize), scratch.add(V::N * *places.get_unchecked(i + 1) as usize));
            let (y0, y1) = (scratch.add(V::N * *ends.get_unchecked(i) as usize), scratch.add(V::N * *ends.get_unchecked(i + 1) as usize));
            let (c0, c1) = (coefs.add(i * taps), coefs.add((i + 1) * taps));
            let mut s = [V::zero(); 8];
            for t in (0..taps).step_by(2) {
                let u = t + 1;
                let c = V::splat(c0.add(t));
                s[0] = V::load(x0.add(t * V::N)).madd(c, s[0]);
                s[1] = V::load(y0.sub(t * V::N)).madd(c, s[1]);
                let c = V::splat(c1.add(t));
                s[2] = V::load(x1.add(t * V::N)).madd(c, s[2]);
                s[3] = V::load(y1.sub(t * V::N)).madd(c, s[3]);
                let c = V::splat(c0.add(u));
                s[4] = V::load(x0.add(u * V::N)).madd(c, s[4]);
                s[5] = V::load(y0.sub(u * V::N)).madd(c, s[5]);
                let c = V::splat(c1.add(u));
                s[6] = V::load(x1.add(u * V::N)).madd(c, s[6]);
                s[7] = V::load(y1.sub(u * V::N)).madd(c, s[7]);
            }
            s[1].add(s[5]).store(made.add((period - i) * V::N));
            s[3].add(s[7]).store(made.add((period - i - 1) * V::N));
            s[0].add(s[4]).store(made.add(i * V::N));
            s[2].add(s[6]).store(made.add((i + 1) * V::N));
        }
        // The last four first, as they reach into the next lane's.
        for i in (0..period).step_by(4).rev() {
            let mut m = [V::zero(); 4];
            for (k, m) in m.iter_mut().enumerate() {
                *m = V::load(made.add((i + k) * V::N));
            }
            for (k, m) in V::turn(m).iter().enumerate() {
                m.store_groups(to.add(k * period + i), 4 * period);
            }
        }
    }
}

/// The same with longer periods, one result after the other.
struct PhaseStage<S> {
    taps: usize,
    phases: usize,
    /// Where the first sample is, and how far it is to the next, in phases.
    at: usize,
    step: usize,
    /// How many samples come out before the first phase comes again, and how many went in.
    period: usize,
    advance: usize,
    /// Coefficients in the order they are used, and the sample at which each phase begins. The first three come again at the end.
    coefs: Aligned<S>,
    places: Vec<u32>,
}

impl<S: Real> PhaseStage<S> {
    /// `period`: at least four, as `phase_loop` takes four at once, and goes back by one period at most.
    fn new(p: &Poly, taps: usize, period: usize) -> Self {
        let (phases, period) = (p.phases as u64, period as u64);
        let (mut coefs, mut places) = (Vec::new(), Vec::new());
        for i in 0..period + 3 {
            let at = p.at + i * p.step;
            places.push((at / phases) as u32);
            let phase = (at % phases) as usize;
            coefs.resize(coefs.len() + taps - p.taps, 0.);
            coefs.extend_from_slice(&p.coefs[phase * p.taps..(phase + 1) * p.taps]);
        }
        PhaseStage { taps, phases: p.phases, at: p.at as usize, step: p.step as usize, period: period as usize, advance: (period * p.step / phases) as usize, coefs: Aligned::of(&coefs), places }
    }

    /// `state.at` counts in the period.
    unsafe fn run<V: Vector<S = S>>(&self, state: &mut State<S>, out: &mut Fifo<S>) {
        let ins = state.fifo.len().saturating_sub(self.taps - 1);
        // Positions are counted from where the period began, which may be before what is there.
        let first = self.places[state.at as usize] as usize;
        let count = (((ins + first) * self.phases).saturating_sub(self.at).div_ceil(self.step)).saturating_sub(state.at as usize);
        if count == 0 {
            return;
        }
        let to = out.room(count.next_multiple_of(4));
        let x = state.fifo.samples().as_ptr();
        let at = phases::<V>(x, first, self.taps, &self.coefs, &self.places, self.period, self.advance, state.at as usize, count, to);
        out.written(count);
        let next = self.advance * (at / self.period) + self.places[at % self.period] as usize;
        state.fifo.consume(next - first);
        state.at = (at % self.period) as u64;
    }
}

/// The sum in lanes of `W` vectors' products, the odd vectors' summed apart.
#[inline(always)]
unsafe fn products<V: Vector, const W: usize>(x: *const V::S, coefs: *const V::S) -> V {
    let mut sums = [V::zero(); 2];
    for w in 0..W {
        let (x, c) = (V::load(x.add(w * V::N)), V::load(coefs.add(w * V::N)));
        sums[w & 1] = if w < 2 { x.mul(c) } else { x.madd(c, sums[w & 1]) };
    }
    if W == 1 { sums[0] } else { sums[0].add(sums[1]) }
}

/// Calls the version of a function for so many vectors of taps.
macro_rules! by_width {
    ($taps:expr, $name:ident::<$v:ident $(, $more:tt)*>($($arg:expr),*)) => {
        match $taps / $v::N {
            1 => $name::<$v, 1 $(, $more)*>($($arg),*),
            2 => $name::<$v, 2 $(, $more)*>($($arg),*),
            3 => $name::<$v, 3 $(, $more)*>($($arg),*),
            4 => $name::<$v, 4 $(, $more)*>($($arg),*),
            5 => $name::<$v, 5 $(, $more)*>($($arg),*),
            6 => $name::<$v, 6 $(, $more)*>($($arg),*),
            _ => unreachable!("no filter has so many taps"),
        }
    };
}

kernel! {
    fn phases(x: *const V::S, first: usize, taps: usize, coefs: &[V::S], places: &[u32], period: usize, advance: usize, at: usize, count: usize, to: *mut V::S) -> usize {
        by_width!(taps, phase_loop::<V>(x, first, coefs, places, period, advance, at, count, to))
    }
}

/// Returns `at + count`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn phase_loop<V: Vector, const W: usize>(
    x: *const V::S, first: usize, coefs: &[V::S], places: &[u32], period: usize, advance: usize, at: usize, count: usize, to: *mut V::S,
) -> usize {
    let (coefs, places) = (coefs.as_ptr(), places.as_ptr());
    let mut base = x.wrapping_sub(first);
    let (mut i, mut done) = (at, 0);
    while done < count {
        // Fewer than four are left at the end: what isn't wanted is made of the last one.
        let last = (count - done - 1).min(3);
        let mut rows = [V::zero(); 4];
        for (k, row) in rows.iter_mut().enumerate() {
            let k = i + k.min(last);
            *row = products::<V, W>(base.wrapping_add(*places.add(k) as usize), coefs.add(k * W * V::N));
        }
        let sums = V::sums(rows);
        to.add(done).cast::<[V::S; 4]>().write_unaligned(sums);
        done += last + 1;
        i += last + 1;
        if i >= period {
            i -= period;
            base = base.wrapping_add(advance);
        }
    }
    at + count
}

/// Resample using an interpolated poly-phase FIR.
struct BetweenStage<S> {
    taps: usize,
    bits: u32,
    order: usize,
    /// For each phase a row for each power of the distance to it.
    coefs: Aligned<S>,
    at: u64,
    step: u64,
}

impl<S: Real> BetweenStage<S> {
    fn new(p: &Poly, taps: usize) -> Self {
        let rows = p.order + 1;
        let mut coefs = Aligned::new(taps * rows * p.phases);
        for phase in 0..p.phases {
            for tap in 0..p.taps {
                for row in 0..rows {
                    coefs[(phase * rows + row) * taps + taps - p.taps + tap] = S::of(p.coefs[(phase * p.taps + tap) * rows + row]);
                }
            }
        }
        BetweenStage { taps, bits: p.phases.trailing_zeros(), order: p.order, coefs, at: p.at, step: p.step }
    }

    unsafe fn run<V: Vector<S = S>>(&self, state: &mut State<S>, out: &mut Fifo<S>) {
        let ins = state.fifo.len().saturating_sub(self.taps - 1) as u64;
        let count = (ins << 32).saturating_sub(state.at).div_ceil(self.step) as usize;
        if count == 0 {
            return;
        }
        let to = out.room(count.next_multiple_of(4));
        let at = between::<V>(state.fifo.samples().as_ptr(), self.taps, &self.coefs, self.bits, self.order, state.at, self.step, count, to);
        out.written(count);
        state.fifo.consume((at >> 32) as usize);
        state.at = at & 0xffff_ffff;
    }
}

kernel! {
    fn between(x: *const V::S, taps: usize, coefs: &[V::S], bits: u32, order: usize, at: u64, step: u64, count: usize, to: *mut V::S) -> u64 {
        match order {
            1 => by_width!(taps, between_loop::<V, 2>(x, coefs, bits, at, step, count, to)),
            2 => by_width!(taps, between_loop::<V, 3>(x, coefs, bits, at, step, count, to)),
            _ => by_width!(taps, between_loop::<V, 4>(x, coefs, bits, at, step, count, to)),
        }
    }
}

/// Returns where the next sample is.
#[inline(always)]
unsafe fn between_loop<V: Vector, const W: usize, const R: usize>(x: *const V::S, coefs: &[V::S], bits: u32, mut at: u64, step: u64, count: usize, to: *mut V::S) -> u64 {
    let coefs = coefs.as_ptr();
    let mut done = 0;
    while done < count {
        let last = (count - done - 1).min(3);
        let mut dots = [V::zero(); 4];
        for (k, dot) in dots.iter_mut().enumerate() {
            // High-order bits, and the low-order ones scaled to [0, 1).
            let phase = ((at & 0xffff_ffff) << bits >> 32) as usize;
            let distance = V::S::of(f64::from(((at & 0xffff_ffff) << bits) as u32) * (1. / MULT32));
            let (x, rows, distance) = (x.add((at >> 32) as usize), coefs.add(phase * R * W * V::N), V::splat(&distance));
            let mut sums = [V::zero(); 2];
            for w in 0..W {
                let mut c = V::load(rows.add(((R - 1) * W + w) * V::N));
                for r in (0..R - 1).rev() {
                    c = c.madd(distance, V::load(rows.add((r * W + w) * V::N)));
                }
                let x = V::load(x.add(w * V::N));
                sums[w & 1] = if w < 2 { c.mul(x) } else { c.madd(x, sums[w & 1]) };
            }
            *dot = if W == 1 { sums[0] } else { sums[0].add(sums[1]) };
            if k < last {
                at += step;
            }
        }
        at += step;
        let result = V::sums(dots);
        to.add(done).cast::<[V::S; 4]>().write_unaligned(result);
        done += last + 1;
    }
    at
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Halving with a stretch for each lane, to the bit as one after the other. What lies behind the samples isn't looked at.
    #[test]
    fn stretches_as_one_after_the_other() {
        fn compare<S: Real + Into<f64>>() {
            let mut x = 1u64;
            let mut noise = |n: usize| -> Vec<f64> {
                (0..n)
                    .map(|_| {
                        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                        (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                    })
                    .collect()
            };
            let lanes = <S::Wide as Vector>::N;
            for n in 5..=HALF_COEFS {
                let (coefs, mut scratch) = (noise(n), Aligned::<S>::new(HALF_SCRATCH));
                let h = HalfStage::<S>::new(&coefs, true);
                let (coefs, more) = (Aligned::<S>::of(&coefs), h.coefs.len() - n);
                for len in [0, 1, 4 * h.coefs.len(), 4 * h.coefs.len() + 8 * lanes - 1, 4 * h.coefs.len() + 8 * lanes, 777, 1100, 5000] {
                    let input: Vec<S> = noise(len).into_iter().map(S::of).collect();
                    let (mut state, mut out) = (State { fifo: Fifo::<S>::new(), at: 0, skip: 0 }, Fifo::<S>::new());
                    // SAFETY: there is as much room as is written to, and `wide` found what the vectors take. `halve` is only told of samples that are there.
                    unsafe {
                        let to: *mut S = state.fifo.room(len + 100);
                        (0..len + 100).for_each(|i| *to.add(i) = input.get(i).copied().unwrap_or(S::of(f64::NAN)));
                        state.fifo.written(len);
                        h.run::<S::Wide>(&mut state, &mut out, &mut scratch);
                        let made = out.len();
                        let could = len.saturating_sub(4 * h.coefs.len()) / 2;
                        assert!(state.fifo.len() == len - 2 * made && made <= could && could - made < 4 * lanes, "{n} coefficients, {len} samples: {made} results");
                        for at in (0..made).step_by(HALF_AT_ONCE) {
                            let count = (made - at).min(HALF_AT_ONCE);
                            let mut expected = vec![S::default(); count.next_multiple_of(4 * lanes)];
                            halve::<S::Wide>(input.as_ptr().add(2 * (at + more)), &coefs, count, expected.as_mut_ptr(), scratch.as_mut_ptr());
                            assert!(expected[..count] == out.samples()[at..at + count], "{n} coefficients, {len} samples");
                        }
                    }
                }
            }
        }
        if super::super::wide() {
            compare::<f32>();
            compare::<f64>();
        }
    }
}
