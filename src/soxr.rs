//! Changes of sample rate: libsoxr's constant-rate engine for linear phase, in Rust.
//!
//! [design.rs](soxr/design.rs), [plan.rs](soxr/plan.rs) and [stages.rs](soxr/stages.rs) are ported from libsoxr (LGPL): which filters a
//! change of rate takes, and what they do to the samples. The transforms ([fft.rs](soxr/fft.rs)) are barfoo's own. Up to 20 bits of
//! precision everything is done in f32, above that in f64, whatever goes in and comes out. Where the processor has AVX2 and FMA the stages
//! take vectors ([simd.rs](soxr/simd.rs)); the results may then differ by rounding.
//!
//! `BARFOO_SOXR=plain` forces the portable code.

mod design;
mod fft;
mod plan;
mod samples;
mod simd;
mod stages;
#[cfg(target_arch = "x86_64")]
mod x86;

use anyhow::{ensure, Context, Result};
use plan::Plan;
pub(crate) use samples::{Comes, Goes, Input};
use samples::{put, take, weave};
use simd::{Aligned, Real};
use stages::{Design, Fifo, State};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// How many times higher a rate can become. (A file may say that it has one of 1 Hz, and each step would take gigabytes.)
const MOST_UP: u64 = 1024;

/// Frames taken through all stages at once, so that they stay in the cache.
const AT_ONCE: usize = 1024;
/// The same where whoever makes them has tables that take most of the cache, so that these come and go less often: what a frame of a SACD has.
const FILL_AT_ONCE: usize = 4704;

/// Whether to use AVX2 and FMA.
fn wide() -> bool {
    static WIDE: OnceLock<bool> = OnceLock::new();
    *WIDE.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        let has = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has = false;
        has && std::env::var_os("BARFOO_SOXR").is_none_or(|v| v != "plain")
    })
}

/// The filters for a change of rate, shared by all streams that have the same: rates, precision and whether they are for vectors.
type Key = (u32, u32, u8, bool);
type Shared<S> = Mutex<HashMap<Key, Weak<Design<S>>>>;

/// What the stages can work in.
trait Work: Real {
    fn shared() -> &'static Shared<Self>;
}

macro_rules! work {
    ($t:ty) => {
        impl Work for $t {
            fn shared() -> &'static Shared<Self> {
                static SHARED: OnceLock<Shared<$t>> = OnceLock::new();
                SHARED.get_or_init(Default::default)
            }
        }
    };
}
work!(f32);
work!(f64);

/// All channels' stages.
struct Channels<S> {
    /// `wide` says what it was made for, and is only true where the processor has it.
    design: Arc<Design<S>>,
    wide: bool,
    /// For each channel its stages and what came out of them.
    states: Vec<(Vec<State<S>>, Fifo<S>)>,
    scratch: Aligned<S>,
}

/// Room that a thread needs for its lanes. Kept for its memory.
#[derive(Default)]
pub(crate) struct Scratch {
    float: Option<Aligned<f32>>,
    double: Option<Aligned<f64>>,
}

/// One channel of a stream, for whichever thread takes it on.
pub(crate) enum Lane<'a> {
    Float(&'a Design<f32>, bool, &'a mut (Vec<State<f32>>, Fifo<f32>)),
    Double(&'a Design<f64>, bool, &'a mut (Vec<State<f64>>, Fifo<f64>)),
}

/// Room for some of a lane's next samples, in what its stages work in.
pub(crate) enum Room<'a> {
    Float(&'a mut [f32]),
    Double(&'a mut [f64]),
}

impl Lane<'_> {
    /// Takes in this channel's next `frames` samples: `make` writes them, those from its first argument on, as many as there is room for.
    pub fn fill(&mut self, frames: usize, scratch: &mut Scratch, mut make: impl FnMut(usize, Room)) {
        // SAFETY: `wide` is only true where the processor has what it says.
        unsafe {
            match self {
                Lane::Float(design, wide, state) => through(design, *wide, state, enough(&mut scratch.float, design.scratch), (frames, FILL_AT_ONCE), |at, to| make(at, Room::Float(to))),
                Lane::Double(design, wide, state) => through(design, *wide, state, enough(&mut scratch.double, design.scratch), (frames, FILL_AT_ONCE), |at, to| make(at, Room::Double(to))),
            }
        }
    }
}

/// The room that is there, or a new one where a stream with other filters left too little.
fn enough<S: Real>(room: &mut Option<Aligned<S>>, len: usize) -> &mut Aligned<S> {
    if room.as_ref().is_some_and(|r| r.len() < len) {
        *room = None;
    }
    room.get_or_insert_with(|| Aligned::new(len))
}

/// Takes `frames` samples of one channel through its stages, `at_once` at a time. `make` writes those from the place it is told on.
///
/// # Safety
/// The processor must have what `wide` says.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
unsafe fn through<S: Work>(design: &Design<S>, wide: bool, (stages, out): &mut (Vec<State<S>>, Fifo<S>), scratch: &mut [S], (frames, at_once): (usize, usize), mut make: impl FnMut(usize, &mut [S])) {
    for start in (0..frames).step_by(at_once) {
        let n = at_once.min(frames - start);
        make(start, std::slice::from_raw_parts_mut(stages[0].fifo.room(n), n));
        stages[0].fifo.written(n);
        #[cfg(target_arch = "x86_64")]
        if wide {
            design.run::<S::Wide>(stages, out, scratch);
            continue;
        }
        design.run::<S::Plain>(stages, out, scratch);
    }
}

impl<S: Work> Channels<S> {
    fn new(channels: usize, plan: &Plan, key: Key) -> Self {
        let mut shared = S::shared().lock().unwrap_or_else(|e| e.into_inner());
        let design = shared.get(&key).and_then(Weak::upgrade).unwrap_or_else(|| {
            #[cfg(target_arch = "x86_64")]
            let new = if key.3 { Design::new::<S::Wide>(plan) } else { Design::new::<S::Plain>(plan) };
            #[cfg(not(target_arch = "x86_64"))]
            let new = Design::new::<S::Plain>(plan);
            let design = Arc::new(new);
            shared.retain(|_, d| d.strong_count() > 0);
            shared.insert(key, Arc::downgrade(&design));
            design
        });
        let states = (0..channels).map(|_| (design.states(), Fifo::new())).collect();
        let mut new = Channels { scratch: Aligned::new(design.scratch), design, wide: key.3, states };
        new.reset();
        new
    }

    fn reset(&mut self) {
        for (stages, out) in &mut self.states {
            self.design.reset(stages);
            out.clear();
        }
    }

    /// Takes in `frames`.
    ///
    /// # Safety
    /// They must be where `input` says, for each channel.
    unsafe fn run<T: Real + Into<f64>, I: Goes<T>>(&mut self, input: Input<I>, frames: usize) {
        let ch = self.states.len();
        for (c, state) in self.states.iter_mut().enumerate() {
            let ((from, step), wide) = (input.channel(c, ch), self.wide);
            through(&self.design, wide, state, &mut self.scratch, (frames, AT_ONCE), |at, to| take::<I, T, S>(from.wrapping_add(at * step), step, to.len(), to.as_mut_ptr(), wide));
        }
    }

    /// Frames that came out of all of them.
    fn ready(&self) -> usize {
        self.states.iter().map(|(_, out)| out.len()).min().unwrap_or(0)
    }

    /// Hands over what came out, up to `most` frames, and forgets the rest.
    fn give<T: Real, O: Comes<T>>(&mut self, most: usize) -> Result<Vec<O>>
    where
        S: Into<f64>,
    {
        let (ch, frames) = (self.states.len(), self.ready().min(most));
        let count = frames.checked_mul(ch).context("resampler output too large")?;
        let mut all: Vec<O> = Vec::new();
        all.try_reserve_exact(count)?;
        let to = all.as_mut_ptr();
        let from: Vec<*const S> = self.states.iter().map(|(_, out)| out.samples().as_ptr()).collect();
        // SAFETY: there is room for `count`, and all of them are written: each channel has as many frames or more.
        unsafe {
            let done = if self.wide { O::rows(&from, frames, to) } else { 0 };
            if let [left, right] = from[..] {
                weave::<S, T, O>(left.add(done), right.add(done), frames - done, to.add(2 * done), self.wide);
            } else {
                for (c, from) in from.iter().enumerate() {
                    put::<S, T, O>(from.add(done), frames - done, to.add(done * ch).wrapping_add(c), ch, self.wide);
                }
            }
            all.set_len(count);
        }
        self.states.iter_mut().for_each(|(_, out)| out.clear());
        Ok(all)
    }
}

enum Engine {
    Float(Channels<f32>),
    Double(Channels<f64>),
}

macro_rules! either {
    ($engine:expr, $e:ident => $do:expr) => {
        match $engine {
            Engine::Float($e) => $do,
            Engine::Double($e) => $do,
        }
    };
}

pub(crate) struct Stream<T> {
    engine: Engine,
    channels: usize,
    io_ratio: f64,
    /// Frames so far, and whether the end was reached.
    samples_in: u64,
    samples_out: u64,
    ended: bool,
    kind: std::marker::PhantomData<T>,
}

impl Stream<f32> {
    pub fn float(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::new(channels, from, to, precision, wide())
    }

    /// The stream's channels, which several threads can share out. Each has to take in the next `frames` samples, in any pieces. `made` then
    /// has what came out.
    pub fn lanes(&mut self, frames: usize) -> Result<Vec<Lane<'_>>> {
        ensure!(!self.ended || frames == 0, "the resampler's stream has ended");
        self.samples_in += frames as u64;
        Ok(match &mut self.engine {
            Engine::Float(e) => e.states.iter_mut().map(|s| Lane::Float(&e.design, e.wide, s)).collect(),
            Engine::Double(e) => e.states.iter_mut().map(|s| Lane::Double(&e.design, e.wide, s)).collect(),
        })
    }
}

impl Stream<f64> {
    pub fn double(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::new(channels, from, to, precision, wide())
    }
}

impl<T: Real + Into<f64>> Stream<T> {
    fn new(channels: usize, from: u32, to: u32, precision: u8, wide: bool) -> Result<Self> {
        ensure!(channels > 0 && from > 0 && to > 0 && from != to, "invalid resampling parameters");
        ensure!(to as u64 <= from as u64 * MOST_UP, "can't resample {from} Hz to {to} Hz");
        let plan = Plan::new(from, to, precision)?;
        let key = (from, to, precision, wide);
        let engine = if plan.double { Engine::Double(Channels::new(channels, &plan, key)) } else { Engine::Float(Channels::new(channels, &plan, key)) };
        Ok(Stream { engine, channels, io_ratio: plan.io_ratio, samples_in: 0, samples_out: 0, ended: false, kind: std::marker::PhantomData })
    }

    pub fn reset(&mut self) -> Result<()> {
        either!(&mut self.engine, e => e.reset());
        (self.samples_in, self.samples_out, self.ended) = (0, 0, false);
        Ok(())
    }

    /// Interleaved frames. A missing input ends the stream. A zero-length packet does not.
    pub fn run(&mut self, data: Option<&[T]>) -> Result<Vec<T>>
    where
        T: Goes<T> + Comes<T>,
    {
        let Some(input) = data else {
            return self.finish();
        };
        ensure!(input.len() % self.channels == 0, "incomplete PCM frame");
        // SAFETY: the slice holds that many.
        unsafe { self.convert(Input::Frames(input.as_ptr()), input.len() / self.channels) }
    }

    /// The same for samples of any kind.
    ///
    /// # Safety
    /// `frames` must be where `input` says, for each channel.
    pub unsafe fn convert<I: Goes<T>, O: Comes<T>>(&mut self, input: Input<I>, frames: usize) -> Result<Vec<O>> {
        ensure!(!self.ended || frames == 0, "the resampler's stream has ended");
        self.samples_in += frames as u64;
        either!(&mut self.engine, e => e.run(input, frames));
        self.made()
    }

    /// Interleaved frames that came out since the last ones.
    pub fn made<O: Comes<T>>(&mut self) -> Result<Vec<O>> {
        let out: Vec<O> = either!(&mut self.engine, e => e.give::<T, O>(usize::MAX)?);
        self.samples_out += (out.len() / self.channels) as u64;
        Ok(out)
    }

    /// Ends the stream: silence goes in until everything has come out.
    pub fn finish<O: Comes<T>>(&mut self) -> Result<Vec<O>>
    where
        T: Goes<T>,
    {
        const FRAMES: usize = 1024;
        let all = if self.ended { 0 } else { (self.samples_in as f64 / self.io_ratio + 0.5) as u64 };
        let left = all.saturating_sub(self.samples_out).try_into()?;
        self.ended = true;
        let silence = [T::default(); FRAMES];
        let planes = vec![silence.as_ptr(); self.channels];
        either!(&mut self.engine, e => {
            while e.ready() < left {
                // SAFETY: each plane has so many.
                unsafe { e.run(Input::Planes(&planes), FRAMES) };
            }
            e.give::<T, O>(left)
        })
    }
}

#[cfg(test)]
mod tests;
