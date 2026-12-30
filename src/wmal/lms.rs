// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c, lossless_audiodsp.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2007 Benjamin Zores, based upon libdemac from Dave Chapman
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! The predictors that learn, in plain Rust: several in a row for each channel, then one over all channels.

/// The longest that a channel's predictors can be.
pub const LONGEST: usize = 256;
/// How many samples are done before the past is moved back.
const ROOM: usize = 512;

/// One predictor of a channel. Its arrays begin with what belongs to the latest sample.
#[derive(Clone)]
#[repr(align(32))]
pub struct Lms {
    pub coefs: [i16; LONGEST],
    /// The samples, clipped to the range they are to have.
    pub past: [i32; LONGEST],
    /// What a coefficient changes by: the sign of its sample times the speed, less for older ones.
    pub steps: [i16; LONGEST],
    pub order: usize,
    pub scale: u32,
    /// How many more samples fit in FFmpeg's buffer before it moves its past.
    pub room: usize,
    /// For how many more samples there are steps that don't follow from the past and the speed.
    pub odd: usize,
}

impl Lms {
    pub fn new(order: usize, scale: u32) -> Self {
        Lms { coefs: [0; LONGEST], past: [0; LONGEST], steps: [0; LONGEST], order, scale, room: order, odd: 0 }
    }

    /// Learn twice as fast from now on, or half as fast. Encoders before the format was finished (`!all`) only change what
    /// is in the lower half of the buffer.
    pub fn change(&mut self, faster: bool, all: bool) {
        let n = if all { self.order } else { self.order - self.room };
        for s in &mut self.steps[..n] {
            *s = if faster { *s * 2 } else { *s / 2 };
        }
        if !all {
            self.odd = self.order;
        }
    }

    /// After `n` samples.
    pub fn count(&mut self, n: usize) {
        self.odd = self.odd.saturating_sub(n);
        self.room = if n <= self.room { self.room - n } else { self.order - 1 - (n - self.room - 1) % self.order };
    }

    /// Whether it does the same as another, but for what they have learned.
    pub fn like(&self, other: &Lms) -> bool {
        (self.order, self.scale, self.room, self.odd) == (other.order, other.scale, other.room, other.odd)
    }

    /// Adds the predictions to `values`, which are what they missed.
    #[inline(always)]
    pub fn undo(&mut self, values: &mut [i32], speed: i16, bits: u32) {
        if bits == 16 {
            self.with::<i16>(values, speed, bits)
        } else {
            self.with::<i32>(values, speed, bits)
        }
    }

    #[inline(always)]
    fn with<T: Past>(&mut self, values: &mut [i32], speed: i16, bits: u32) {
        match self.order {
            8 => self.run::<T, 8>(values, speed, bits),
            16 => self.run::<T, 16>(values, speed, bits),
            32 => self.run::<T, 32>(values, speed, bits),
            64 => self.run::<T, 64>(values, speed, bits),
            _ => self.run::<T, 0>(values, speed, bits),
        }
    }

    #[inline(always)]
    fn run<T: Past, const N: usize>(&mut self, values: &mut [i32], speed: i16, bits: u32) {
        let n = if N > 0 { N } else { self.order };
        let (low, high) = (-1 << (bits - 1), (1 << (bits - 1)) - 1);
        let (mut past, mut steps) = ([T::of(0); ROOM + LONGEST], [0i16; ROOM + LONGEST]);
        for (to, from) in past[ROOM..].iter_mut().zip(&self.past[..n]) {
            *to = T::of(*from);
        }
        steps[ROOM..][..n].copy_from_slice(&self.steps[..n]);
        let half = 1i32 << self.scale >> 1;
        let coefs = &mut self.coefs[..n];
        for part in values.chunks_mut(ROOM) {
            let mut at = ROOM;
            for v in part {
                let sum = coefs.iter().zip(&past[at..at + n]).fold(half, |s, (c, p)| s.wrapping_add(p.times(*c)));
                let sign = v.signum() as i16;
                for (c, s) in coefs.iter_mut().zip(&steps[at..at + n]) {
                    *c = c.wrapping_add(s.wrapping_mul(sign));
                }
                *v = v.wrapping_add(sum >> self.scale);
                at -= 1;
                past[at] = T::of((*v).clamp(low, high));
                steps[at] = v.signum() as i16 * speed;
                steps[at + n / 16] >>= 2;
                steps[at + n / 8] >>= 1;
            }
            past.copy_within(at..at + n, ROOM);
            steps.copy_within(at..at + n, ROOM);
        }
        for (to, from) in self.past[..n].iter_mut().zip(&past[ROOM..]) {
            *to = from.wide();
        }
        self.steps[..n].copy_from_slice(&steps[ROOM..][..n]);
        self.count(values.len());
    }
}

/// A sample of the past, in as few bits as will do.
trait Past: Copy {
    fn of(v: i32) -> Self;
    fn wide(self) -> i32;
    fn times(self, c: i16) -> i32;
}

impl Past for i16 {
    #[inline(always)]
    fn of(v: i32) -> Self {
        v as i16
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn times(self, c: i16) -> i32 {
        self as i32 * c as i32
    }
}

impl Past for i32 {
    #[inline(always)]
    fn of(v: i32) -> Self {
        v
    }

    #[inline(always)]
    fn wide(self) -> i32 {
        self
    }

    #[inline(always)]
    fn times(self, c: i16) -> i32 {
        self.wrapping_mul(c as i32)
    }
}

/// The predictor over all channels: from what they had before, and from the channels before this one at the same time.
#[derive(Clone, Default)]
pub struct Joint {
    pub order: usize,
    pub scale: u32,
    /// For each channel one for each sample of the past, whose channels lie side by side, the latest first.
    pub coefs: Vec<i16>,
    /// For each channel one for each other channel.
    pub now: Vec<i16>,
    pub past: Vec<i32>,
}

impl Joint {
    pub fn new(order: usize, scale: u32, channels: usize) -> Self {
        let n = order * channels;
        Joint { order, scale, coefs: vec![0; n * channels], now: vec![0; channels * channels], past: vec![0; n] }
    }

    /// Adds the predictions to the first `len` samples of the channels that are `coded`.
    pub fn undo(&mut self, planes: &mut [Vec<i32>], len: usize, coded: &[bool], bits: u32) {
        match (planes, self.order) {
            ([left, right], 2) => self.two(&mut left[..len], &mut right[..len], coded, bits),
            (planes, _) => self.any(planes, len, coded, bits),
        }
    }

    fn any(&mut self, planes: &mut [Vec<i32>], len: usize, coded: &[bool], bits: u32) {
        let channels = planes.len();
        let n = self.order * channels;
        let (low, high) = (-1 << (bits - 1), (1 << (bits - 1)) - 1);
        let half = 1i32 << self.scale >> 1;
        let room = ROOM * channels;
        let mut past = vec![0i32; room + n];
        past[room..].copy_from_slice(&self.past);
        let mut steps: Vec<i16> = past.iter().map(|v| v.signum() as i16).collect();
        let mut at = room;
        for i in 0..len {
            if at == 0 {
                past.copy_within(..n, room);
                steps.copy_within(..n, room);
                at = room;
            }
            let (then, signs) = (&past[at..][..n], &steps[at..][..n]);
            let mut now = [0i32; 8];
            for c in (0..channels).filter(|c| coded[*c]) {
                let coefs = &mut self.coefs[c * n..][..n];
                let beside = &mut self.now[c * channels..][..c];
                let missed = planes[c][i];
                let mut sum = coefs.iter().zip(then).fold(half, |s, (c, p)| s.wrapping_add(p.wrapping_mul(*c as i32)));
                sum = beside.iter().zip(&now).fold(sum, |s, (c, p)| s.wrapping_add(p.wrapping_mul(*c as i32)));
                now[c] = missed.wrapping_add(sum >> self.scale);
                planes[c][i] = now[c];
                let sign = missed.signum() as i16;
                for (c, s) in coefs.iter_mut().zip(signs) {
                    *c = c.wrapping_add(s.wrapping_mul(sign));
                }
                for (c, p) in beside.iter_mut().zip(&now) {
                    *c = c.wrapping_add(p.signum() as i16 * sign);
                }
            }
            at -= channels;
            for (c, v) in now[..channels].iter().enumerate() {
                past[at + c] = (*v).clamp(low, high);
                steps[at + c] = v.signum() as i16;
            }
        }
        self.past.copy_from_slice(&past[at..][..n]);
    }

    /// Two channels and two samples of each: Windows' encoder makes no other kind.
    pub fn two(&mut self, left: &mut [i32], right: &mut [i32], coded: &[bool], bits: u32) {
        let (low, high) = (-1 << (bits - 1), (1 << (bits - 1)) - 1);
        let half = 1i32 << self.scale >> 1;
        let mut a: [i16; 4] = self.coefs[..4].try_into().unwrap();
        let mut b: [i16; 4] = self.coefs[4..].try_into().unwrap();
        let mut beside = self.now[2];
        let mut past: [i32; 4] = self.past[..].try_into().unwrap();
        let mut steps = past.map(|v| v.signum() as i16);
        for (l, r) in left.iter_mut().zip(right) {
            let (first, second) = (l.signum() as i16, r.signum() as i16);
            if coded[0] {
                let sum = a.iter().zip(&past).fold(half, |s, (c, p)| s.wrapping_add(p.wrapping_mul(*c as i32)));
                *l = l.wrapping_add(sum >> self.scale);
            }
            if coded[1] {
                let sum = b.iter().zip(&past).fold(half, |s, (c, p)| s.wrapping_add(p.wrapping_mul(*c as i32)));
                *r = r.wrapping_add(sum.wrapping_add(l.wrapping_mul(beside as i32)) >> self.scale);
            }
            for i in 0..4 {
                a[i] = a[i].wrapping_add(steps[i] * first);
                b[i] = b[i].wrapping_add(steps[i] * second);
            }
            let sign = l.signum() as i16;
            beside = beside.wrapping_add(sign * second);
            past = [(*l).clamp(low, high), (*r).clamp(low, high), past[0], past[1]];
            steps = [sign, r.signum() as i16, steps[0], steps[1]];
        }
        self.coefs[..4].copy_from_slice(&a);
        self.coefs[4..].copy_from_slice(&b);
        self.now[2] = beside;
        self.past.copy_from_slice(&past);
    }
}

/// One channel holds the difference to the other, which holds what is between them.
#[inline(always)]
pub fn stereo(left: &mut [i32], right: &mut [i32]) {
    for (l, r) in left.iter_mut().zip(right) {
        *l = l.wrapping_sub(*r >> 1);
        *r = r.wrapping_add(*l);
    }
}

/// The short filter that doesn't learn. `past` begins with the latest sample.
pub fn short(values: &mut [i32], past: &mut [i32; 16], coefs: &[i32], scale: u32) {
    if let [c] = *coefs {
        let mut last = past[0];
        for v in values {
            last = v.wrapping_add(c.wrapping_mul(last) >> scale);
            *v = last;
        }
        past[0] = last;
        return;
    }
    let n = coefs.len();
    let begin = values.len().min(n);
    for i in 0..begin {
        let older = &past[..n - i];
        let newer = values[..i].iter().rev().chain(older);
        let sum = coefs.iter().zip(newer).fold(0i32, |s, (c, p)| s.wrapping_add(c.wrapping_mul(*p)));
        values[i] = values[i].wrapping_add(sum >> scale);
    }
    for i in n..values.len() {
        let sum = coefs.iter().zip(values[i - n..i].iter().rev()).fold(0i32, |s, (c, p)| s.wrapping_add(c.wrapping_mul(*p)));
        values[i] = values[i].wrapping_add(sum >> scale);
    }
    keep(values, past);
}

/// Linear prediction, undone last of all. A tile that sets filters begins with the difference to a straight line (`line`).
pub fn linear(values: &mut [i32], past: &mut [i32; 32], coefs: &[i32], scale: u32, line: bool) {
    let mut then = *past;
    for (i, v) in values.iter_mut().enumerate() {
        let sum = if line && i < coefs.len() {
            if i > 1 { then[1].wrapping_sub(then[0].wrapping_mul(2)) } else { then[0].wrapping_neg() }
        } else {
            coefs.iter().zip(&then).fold(0i32, |s, (c, p)| s.wrapping_add(c.wrapping_mul(*p))) >> scale
        };
        *v = v.wrapping_sub(sum);
        then.copy_within(..31, 1);
        then[0] = *v;
    }
    *past = then;
}

/// The latest samples go into `past`, and as many of those that are there move on.
pub fn keep(values: &[i32], past: &mut [i32]) {
    let new = values.len().min(past.len());
    past.copy_within(..past.len() - new, new);
    past.iter_mut().zip(values.iter().rev()).for_each(|(p, v)| *p = *v);
}
