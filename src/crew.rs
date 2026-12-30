//! How many threads the converter uses, and whether each is kept to one core.
//!
//! It begins with a thread for each core. Whether a second thread on each core (Hyper-Threading,
//! SMT) helps depends on the processor, the codec and the disk, and so does pinning: both are
//! measured on the conversion itself, by turning them on and off for a few seconds at a time.
//! A thread that is too many waits in the middle of its track and goes on with it later.
//!
//! With fewer tracks left than threads, those over are lent to the tracks that are DST, whose
//! unpacking takes by far the longest and can be shared out.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::track::Track;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// After a change, before measuring: threads start their tracks and caches fill.
const SETTLE: Duration = Duration::from_millis(1500);
const MEASURE: Duration = Duration::from_secs(4);
/// The usual way (0) and the other one (1), so that a steady drift counts for both alike.
const ORDER: [usize; 4] = [0, 1, 1, 0];
/// The other way must be this much faster: less may be chance.
const MARGIN: f64 = 1.03;
/// Then all is measured afresh.
const AGAIN: Duration = Duration::from_secs(300);
/// Of the work that the time left is reckoned from, in seconds of one thread.
const REMEMBERED: f64 = 120.0;
/// More threads than this don't help one track: its encoder has only one.
const MOST_LENT: usize = 16;

#[derive(Clone, Copy)]
struct Mode {
    threads: usize,
    pinned: bool,
}

/// Work done and the seconds one thread took for it.
#[derive(Clone, Copy, Default)]
struct Pace {
    work: f64,
    time: f64,
}

impl Pace {
    fn add(&mut self, work: f64, time: f64) {
        self.work += work;
        self.time += time;
    }
    /// The same, but older work counts less and less, as the speed changes with the threads in use.
    fn follow(&mut self, work: f64, time: f64) {
        let keep = (-time / REMEMBERED).exp();
        self.work *= keep;
        self.time *= keep;
        self.add(work, time);
    }
    fn known(&self) -> bool {
        self.work > 0.0 && self.time > 0.0
    }
}

struct Test {
    modes: [Mode; 2],
    step: usize,
    since: Instant,
    measuring: bool,
    /// For each kind of track, in the usual way and the other one.
    paces: Vec<[Pace; 2]>,
}

impl Test {
    fn new(usual: Mode, other: Mode, kinds: usize) -> Self {
        Test { modes: [usual, other], step: 0, since: Instant::now(), measuring: false, paces: vec![[Pace::default(); 2]; kinds] }
    }

    /// How many times as fast the other way is. Each kind of track is compared with itself only: the
    /// tracks being converted change meanwhile, and a slow format must not count as a slow way.
    /// None when too little of the time was spent on kinds that were there both times.
    fn ratio(&self) -> Option<f64> {
        let (mut sum, mut weight) = (0.0, 0.0);
        for [a, b] in self.paces.iter().filter(|[a, b]| a.known() && b.known()) {
            let w = a.time.min(b.time);
            sum += w * ((b.work / b.time) / (a.work / a.time)).ln();
            weight += w;
        }
        let total = |i: usize| self.paces.iter().map(|p| p[i].time).sum::<f64>();
        let threads = self.modes[1].threads as f64 / self.modes[0].threads as f64;
        (weight > 0.0 && weight >= 0.5 * total(0).min(total(1))).then(|| threads * (sum / weight).exp())
    }
}

/// What the window is told.
pub struct Change {
    pub threads: usize,
    /// What was found out, when a measurement is over.
    pub note: Option<String>,
}

struct Job {
    kind: usize,
    /// It is DST, and can use several threads.
    shares: bool,
    /// Its samples, or bytes of DSD: about as much work each.
    work: f64,
    /// How far it is (0 to 1).
    at: f64,
}

struct State {
    mode: Mode,
    /// What every round of measurements begins with.
    usual: Mode,
    /// The threads there may be, also with fewer tracks than that.
    total: usize,
    /// How many are in use, as last told.
    used: usize,
    test: Option<Test>,
    /// Counts the stretches measured.
    stretch: usize,
    /// When the last round ended, and what it chose.
    chosen: Option<(Instant, Mode)>,
    /// Tracks being worked on, those waiting half done, and those not begun.
    running: usize,
    parked: usize,
    waiting: usize,
    jobs: Vec<Job>,
    /// How many of them can use several threads and aren't done.
    sharing: usize,
    /// How fast each kind of track goes, for the time left.
    paces: Vec<Pace>,
    told: Instant,
    /// Threads pinned to each core.
    loads: Vec<usize>,
}

impl State {
    /// A round of measurements, for `size` threads at most.
    fn round(&mut self, size: usize) {
        self.mode = self.usual;
        let kinds = self.paces.len();
        self.test = if size > self.usual.threads {
            Some(Test::new(self.usual, Mode { threads: size, pinned: false }, kinds))
        } else {
            (!self.loads.is_empty()).then(|| Test::new(self.usual, Mode { pinned: true, ..self.usual }, kinds))
        };
    }

    fn tracks_left(&self) -> usize {
        self.running + self.parked + self.waiting
    }

    /// The threads that each DST track may use: 1 while all are needed for tracks of their own.
    fn share(&self) -> usize {
        let spare = self.total.max(self.mode.threads).saturating_sub(self.tracks_left());
        match self.sharing {
            0 => 1,
            sharing => (1 + spare / sharing).min(MOST_LENT),
        }
    }

    /// A track is so far. Returns its kind, and the work done since it was last told of.
    fn reached(&mut self, job: usize, at: f64) -> (usize, f64) {
        let job = &mut self.jobs[job];
        let open = |at: f64| usize::from(job.shares && at < 1.0);
        self.sharing = self.sharing + open(at) - open(job.at);
        let work = job.work * (at - job.at).max(0.0);
        job.at = at;
        (job.kind, work)
    }

    /// The threads at work.
    fn in_use(&self) -> usize {
        self.mode.threads.min(self.tracks_left()) + self.sharing * (self.share() - 1)
    }

    /// Go on with the measurement, if there is one.
    fn advance(&mut self, size: usize) -> Option<Change> {
        let left = self.tracks_left();
        if self.share() > 1 {
            // The number of threads changes with each track that ends now, and those that help must be
            // free to run anywhere.
            self.test = None;
            self.mode.pinned = false;
            return None;
        }
        let Some(t) = self.test.as_mut() else {
            // At the end cores become free: whoever shares one may move there.
            if left < self.mode.threads {
                self.mode.pinned = false;
            } else if left > size && self.chosen.is_some_and(|(at, _)| at.elapsed() >= AGAIN) {
                // Other formats may have come up meanwhile.
                self.round(size);
                return Some(Change { threads: self.mode.threads, note: None });
            }
            return None;
        };
        // Too few tracks to go on measuring: the usual way.
        if left < t.modes[0].threads.max(t.modes[1].threads) {
            self.mode = t.modes[0];
            self.test = None;
            return Some(Change { threads: self.mode.threads, note: None });
        }
        let gone = t.since.elapsed();
        if !t.measuring {
            if gone >= SETTLE && self.running == self.mode.threads {
                t.measuring = true;
                t.since = Instant::now();
                self.stretch += 1;
            }
            return None;
        }
        if gone < MEASURE {
            return None;
        }
        t.step += 1;
        t.since = Instant::now();
        t.measuring = false;
        if let Some(&next) = ORDER.get(t.step) {
            self.mode = t.modes[next];
            return Some(Change { threads: self.mode.threads, note: None });
        }
        let [usual, other] = t.modes;
        let Some(ratio) = t.ratio() else {
            // The formats changed too much meanwhile: once more.
            *t = Test::new(usual, other, t.paces.len());
            self.mode = usual;
            return Some(Change { threads: usual.threads, note: None });
        };

        self.mode = if ratio > MARGIN { other } else { usual };
        // The time left is to follow the way that is used from now on.
        for p in &mut self.paces {
            p.work *= 0.1;
            p.time *= 0.1;
        }
        let percent = (ratio - 1.0) * 100.0;
        let note = if other.pinned {
            self.test = None;
            format!("Measured: pinning threads to cores: {percent:+.0}% speed, so {}", if self.mode.pinned { "on" } else { "off" })
        } else {
            self.test = (!self.loads.is_empty()).then(|| Test::new(self.mode, Mode { pinned: true, ..self.mode }, self.paces.len()));
            format!(
                "Measured: {} threads (Hyper-Threading/SMT) instead of {}: {percent:+.0}% speed, so using {}",
                other.threads, usual.threads, self.mode.threads
            )
        };
        // Later rounds are only worth a line when they choose something else.
        let mut news = true;
        if let Some((_, before)) = self.chosen {
            news = if other.pinned { before.pinned != self.mode.pinned } else { before.threads != self.mode.threads };
        }
        if self.test.is_none() {
            self.chosen = Some((Instant::now(), self.mode));
        }
        Some(Change { threads: self.mode.threads, note: news.then_some(note) })
    }

    /// The seconds left, from how fast each kind of track has gone so far. Each track goes to the
    /// thread that is free first, so the end, when some have nothing left to do, is counted too.
    fn left(&self) -> Option<f64> {
        let mut all = Pace::default();
        self.paces.iter().filter(|p| p.known()).for_each(|p| all.add(p.work, p.time));
        if !all.known() {
            return None;
        }
        let mut threads = vec![0.0f64; self.mode.threads];
        let begun = self.jobs.iter().filter(|j| j.at > 0.0 && j.at < 1.0);
        for j in begun.chain(self.jobs.iter().filter(|j| j.at <= 0.0)) {
            // A kind that hasn't come up yet is taken for an average one.
            let p = Some(self.paces[j.kind]).filter(Pace::known).unwrap_or(all);
            let first = threads.iter_mut().min_by(|a, b| a.total_cmp(b))?;
            *first += j.work * (1.0 - j.at) * p.time / p.work;
        }
        threads.into_iter().reduce(f64::max)
    }
}

pub struct Crew {
    state: Mutex<State>,
    wake: Condvar,
    places: Vec<affinity::Place>,
    /// The threads to start: the most that are ever used.
    pub size: usize,
}

impl Crew {
    /// For these tracks. `wanted`: the number of threads the user set, which then stays.
    pub fn new(tracks: &[Track], wanted: Option<usize>) -> Arc<Self> {
        let places = affinity::cores();
        let most = tracks.len().max(1);
        let usual = Mode { threads: wanted.unwrap_or_else(cores).clamp(1, most), pinned: false };
        let size = if wanted.is_some() { usual.threads } else { logical().min(most).max(usual.threads) };
        let mut kinds: Vec<(&str, u32, u8, u16)> = Vec::new();
        let jobs: Vec<Job> = tracks
            .iter()
            .map(|t| {
                let kind = (t.codec.as_str(), t.rate, t.bits, t.channels);
                let kind = kinds.iter().position(|k| *k == kind).unwrap_or_else(|| {
                    kinds.push(kind);
                    kinds.len() - 1
                });
                let rate = if t.bits == 1 { t.rate / 8 } else { t.rate };
                Job { kind, shares: t.codec.eq_ignore_ascii_case("dst"), work: seconds(t).max(1.0) * rate.max(1) as f64 * t.channels.max(1) as f64, at: 0.0 }
            })
            .collect();
        let mut state = State {
            mode: usual,
            usual,
            total: wanted.unwrap_or_else(cores).max(1),
            used: 0,
            test: None,
            stretch: 0,
            chosen: None,
            running: 0,
            parked: 0,
            waiting: tracks.len(),
            sharing: jobs.iter().filter(|j| j.shares).count(),
            jobs,
            paces: vec![Pace::default(); kinds.len()],
            told: Instant::now(),
            loads: vec![0; places.len()],
        };
        state.round(size);
        Arc::new(Crew { state: Mutex::new(state), wake: Condvar::new(), places, size })
    }

    pub fn threads(&self) -> usize {
        self.state.lock().unwrap().in_use()
    }
}

/// How long a track is.
pub fn seconds(t: &Track) -> f64 {
    if t.end > t.start { t.end - t.start } else { t.duration }
}

/// One of the threads, made on it.
pub struct Worker {
    crew: Arc<Crew>,
    running: bool,
    job: usize,
    /// When its track was last heard of, and in which measured stretch (0: none).
    seen: Instant,
    stretch: usize,
    core: Option<usize>,
    /// Where it ran before it was pinned.
    before: Option<affinity::Place>,
}

impl Worker {
    pub fn new(crew: Arc<Crew>) -> Self {
        Worker { crew, running: false, job: 0, seen: Instant::now(), stretch: 0, core: None, before: None }
    }

    /// Wait until this thread may begin another track. False when there is none left.
    pub fn enter(&mut self, cancel: &AtomicBool) -> bool {
        let crew = self.crew.clone();
        let mut s = crew.state.lock().unwrap();
        // Where it goes straight on with the next track the others needn't hear of it: with short tracks they would do little else.
        let mut left = self.leave(&mut s);
        loop {
            let over = s.waiting == 0 || cancel.load(Ordering::Relaxed);
            // Tracks half done come first.
            if !over && s.parked == 0 && s.running < s.mode.threads {
                break;
            }
            if std::mem::take(&mut left) {
                crew.wake.notify_all();
            }
            if over {
                return false;
            }
            s = crew.wake.wait_timeout(s, Duration::from_millis(100)).unwrap().0;
        }
        s.waiting -= 1;
        s.running += 1;
        self.running = true;
        drop(s);
        self.settle();
        true
    }

    /// It begins with track `job`.
    pub fn begin(&mut self, job: usize) {
        self.job = job;
        let s = self.crew.state.lock().unwrap();
        self.stretch = if s.test.as_ref().is_some_and(|t| t.measuring) { s.stretch } else { 0 };
        crate::spread::lend(if s.jobs[job].shares { s.share() } else { 1 });
        self.seen = Instant::now();
    }

    /// The track is so far (0 to 1). Returns what has changed, and now and then the seconds left.
    pub fn progress(&mut self, at: f64) -> (Option<Change>, Option<f64>) {
        let mut guard = self.crew.state.lock().unwrap();
        let s = &mut *guard;
        let now = Instant::now();
        let time = (now - self.seen).as_secs_f64();
        self.seen = now;
        let (kind, work) = s.reached(self.job, at);
        s.paces[kind].follow(work, time);
        let measured = s.test.as_mut().filter(|t| t.measuring);
        let stretch = if measured.is_some() { s.stretch } else { 0 };
        if let Some(t) = measured.filter(|_| self.stretch == stretch) {
            t.paces[kind][ORDER[t.step]].add(work, time);
        }
        self.stretch = stretch;

        let mut change = s.advance(self.crew.size);
        let used = s.in_use();
        if let Some(c) = &mut change {
            c.threads = used;
        } else if used != s.used {
            change = Some(Change { threads: used, note: None });
        }
        s.used = used;
        let mut left = None;
        if s.told.elapsed() >= Duration::from_secs(1) {
            s.told = now;
            left = s.left();
        }
        if change.is_some() {
            self.crew.wake.notify_all();
        }
        (change, left)
    }

    /// Its track failed: nothing of it is left to do.
    pub fn failed(&mut self) {
        self.crew.state.lock().unwrap().reached(self.job, 1.0);
    }

    /// Wait here while there are more threads than there should be, and move to the right core.
    pub fn hold(&mut self, cancel: &AtomicBool) {
        let crew = self.crew.clone();
        let mut s = crew.state.lock().unwrap();
        if s.running > s.mode.threads {
            s.running -= 1;
            s.parked += 1;
            if let Some(core) = self.core.take() {
                s.loads[core] -= 1;
            }
            while s.running >= s.mode.threads && !cancel.load(Ordering::Relaxed) {
                s = crew.wake.wait_timeout(s, Duration::from_millis(100)).unwrap().0;
            }
            s.parked -= 1;
            s.running += 1;
            crew.wake.notify_all();
            // The wait isn't work.
            self.seen = Instant::now();
            self.stretch = 0;
        }
        crate::spread::lend(if s.jobs[self.job].shares { s.share() } else { 1 });
        drop(s);
        self.settle();
    }

    /// Pin this thread, or let it go, as is wanted now.
    fn settle(&mut self) {
        let mut s = self.crew.state.lock().unwrap();
        if s.mode.pinned {
            if self.core.is_some() {
                return;
            }
            let Some(core) = (0..s.loads.len()).min_by_key(|&i| s.loads[i]) else { return };
            s.loads[core] += 1;
            self.core = Some(core);
            drop(s);
            let before = affinity::set(&self.crew.places[core]);
            if self.before.is_none() {
                self.before = before;
            }
        } else {
            if let Some(core) = self.core.take() {
                s.loads[core] -= 1;
            }
            drop(s);
            if let Some(before) = self.before.take() {
                affinity::set(&before);
            }
        }
    }

    /// Done with its track. Returns whether it had one.
    fn leave(&mut self, s: &mut State) -> bool {
        if let Some(core) = self.core.take() {
            s.loads[core] -= 1;
        }
        let had = std::mem::take(&mut self.running);
        s.running -= usize::from(had);
        had
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let crew = self.crew.clone();
        let had = self.leave(&mut crew.state.lock().unwrap());
        if had {
            crew.wake.notify_all();
        }
    }
}

/// The threads this machine runs at once.
pub fn logical() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get())
}

/// Its real cores.
pub fn cores() -> usize {
    match affinity::cores().len() {
        0 => (logical() / 2).max(1),
        n => n.min(logical()),
    }
}

/// Which processors belong to a core, and keeping a thread to them.
#[cfg(windows)]
mod affinity {
    /// Windows' GROUP_AFFINITY.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Place {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetLogicalProcessorInformationEx(relationship: i32, buffer: *mut u8, length: *mut u32) -> i32;
        fn SetThreadGroupAffinity(thread: isize, to: *const Place, before: *mut Place) -> i32;
    }

    pub fn cores() -> Vec<Place> {
        /// RelationProcessorCore: an entry for each core.
        const CORE: i32 = 0;
        /// In an entry: its size, and its first GROUP_AFFINITY.
        const SIZE: usize = 4;
        const MASK: usize = 32;
        let mut length = 0;
        // SAFETY: without a buffer it only says how long one must be.
        unsafe { GetLogicalProcessorInformationEx(CORE, std::ptr::null_mut(), &mut length) };
        // In u64, as the entries are aligned to 8 bytes.
        let mut buffer = vec![0u64; (length as usize).div_ceil(8)];
        // SAFETY: the buffer has `length` bytes.
        if length == 0 || unsafe { GetLogicalProcessorInformationEx(CORE, buffer.as_mut_ptr().cast(), &mut length) } == 0 {
            return Vec::new();
        }
        let data: Vec<u8> = buffer.iter().flat_map(|v| v.to_ne_bytes()).take(length as usize).collect();
        let mut out = Vec::new();
        let mut rest = &data[..];
        while rest.len() >= MASK + 10 {
            let size = u32::from_ne_bytes(rest[SIZE..SIZE + 4].try_into().unwrap()) as usize;
            let mask = u64::from_ne_bytes(rest[MASK..MASK + 8].try_into().unwrap()) as usize;
            let group = u16::from_ne_bytes(rest[MASK + 8..MASK + 10].try_into().unwrap());
            out.push(Place { mask, group, reserved: [0; 3] });
            if size == 0 || size > rest.len() {
                break;
            }
            rest = &rest[size..];
        }
        out
    }

    /// Keep this thread there. Returns where it was allowed before.
    pub fn set(to: &Place) -> Option<Place> {
        let mut before = Place::default();
        // SAFETY: it reads one structure and writes the other.
        (unsafe { SetThreadGroupAffinity(GetCurrentThread(), to, &mut before) } != 0).then_some(before)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod affinity {
    pub type Place = libc::cpu_set_t;

    fn allowed() -> Option<Place> {
        // SAFETY: the kernel fills a set of the size given.
        unsafe {
            let mut set: Place = std::mem::zeroed();
            (libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set) == 0).then_some(set)
        }
    }

    pub fn cores() -> Vec<Place> {
        let Some(allowed) = allowed() else { return Vec::new() };
        // The processors of one core name the same siblings.
        let mut found: Vec<(String, Place)> = Vec::new();
        for cpu in 0..libc::CPU_SETSIZE as usize {
            // SAFETY: `cpu` is within the set.
            if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
                continue;
            }
            let Ok(siblings) = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")) else {
                return Vec::new();
            };
            let i = found.iter().position(|(s, _)| *s == siblings).unwrap_or_else(|| {
                // SAFETY: a set is plain numbers; none of them is an empty one.
                found.push((siblings, unsafe { std::mem::zeroed() }));
                found.len() - 1
            });
            // SAFETY: as above.
            unsafe { libc::CPU_SET(cpu, &mut found[i].1) };
        }
        found.into_iter().map(|(_, set)| set).collect()
    }

    /// Keep this thread there. Returns where it was allowed before.
    pub fn set(to: &Place) -> Option<Place> {
        let before = allowed()?;
        // SAFETY: the kernel reads a set of the size given.
        (unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(to), to) } == 0).then_some(before)
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
mod affinity {
    pub struct Place;

    pub fn cores() -> Vec<Place> {
        Vec::new()
    }

    pub fn set(_: &Place) -> Option<Place> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However tracks go on, fail and end, the ones that can use several threads are counted right, and no thread is left waiting.
    #[test]
    fn every_track_has_its_turn() {
        let tracks: Vec<Track> = (0..500).map(|i| Track { codec: ["flac", "dst", "wavpack"][i % 3].into(), duration: 1.0 + i as f64, rate: 44_100, channels: 2, ..Default::default() }).collect();
        for wanted in [Some(1), Some(7), None] {
            let crew = Crew::new(&tracks, wanted);
            let (next, cancel) = (std::sync::atomic::AtomicUsize::new(0), AtomicBool::new(false));
            std::thread::scope(|s| {
                for _ in 0..crew.size {
                    s.spawn(|| {
                        let mut w = Worker::new(crew.clone());
                        while w.enter(&cancel) {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            w.begin(i);
                            for at in [0.3, 0.2, 1.0].into_iter().take(1 + i % 3) {
                                w.progress(at);
                                w.hold(&cancel);
                                let s = crew.state.lock().unwrap();
                                assert_eq!(s.sharing, s.jobs.iter().filter(|j| j.shares && j.at < 1.0).count());
                            }
                            if i % 3 < 2 {
                                w.failed();
                            }
                        }
                    });
                }
            });
            let s = crew.state.lock().unwrap();
            assert_eq!((next.into_inner(), s.sharing, s.running, s.parked, s.waiting), (500, 0, 0, 0, 0));
        }
    }
}
