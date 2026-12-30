//! Decoding ahead of the output, on a thread of its own: a slow stretch, or a share that keeps a read
//! waiting, isn't heard as long as what is held lasts.

use crate::decode::{Chunk, PcmFormat, Stream};
use crate::titlefmt::Fields;
use crate::track::Track;
use anyhow::{anyhow, Result};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How much is held at most, in seconds. The output's own buffer comes on top.
const HELD: f64 = 3.0;
/// Chunks are handed out in pieces of at most this many seconds, so that the engine sees to its commands
/// between them.
const PIECE: f64 = 0.05;
/// How long to wait for a track or its sound before looking at the commands again.
pub const LOOK: Duration = Duration::from_millis(20);
/// How long an `Ahead` waits for its thread as it is dropped. One that waits for a share takes longer, and ends by itself.
const PARTING: Duration = Duration::from_secs(1);

/// A track's tags or why it has none, where they were asked for.
pub type Tags = Option<Result<Fields>>;

/// A track on its way to being open. Its decoding goes on from there, so it is ready to be heard at once.
pub struct Opening {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    opened: Receiver<Result<(PcmFormat, String, bool, Tags, f64)>>,
}

impl Opening {
    /// The track once it is open, or why it can't be opened. None if neither is so after `wait`.
    pub fn within(&mut self, wait: Duration) -> Option<Result<Ahead>> {
        let opened = match self.opened.recv_timeout(wait) {
            Err(RecvTimeoutError::Timeout) => return None,
            Err(RecvTimeoutError::Disconnected) => Err(anyhow!("the decoder crashed")),
            Ok(opened) => opened,
        };
        Some(opened.map(|(fmt, codec, raw_dts, tags, turned)| Ahead { shared: self.shared.clone(), thread: self.thread.take(), fmt, codec, raw_dts, tags, turned }))
    }
}

impl Drop for Opening {
    /// One that isn't wanted any more ends by itself: opening can take long on a share.
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.shared.lock().quit = true;
            self.shared.changed.notify_all();
        }
    }
}

/// `Stream`, with the decoding done ahead.
pub struct Ahead {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    fmt: PcmFormat,
    codec: String,
    raw_dts: bool,
    /// Kept while it plays: what they are used for may change meanwhile.
    pub tags: Tags,
    /// How many times as loud the decoder makes it already.
    pub turned: f64,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// What was decoded, in order; the end or an error comes last.
    ready: VecDeque<Result<Option<Chunk>>>,
    /// Samples in `ready`.
    held: usize,
    /// Nothing more comes, unless there is a seek.
    ended: bool,
    /// Where to go, and what came of the last one asked for.
    seek: Option<f64>,
    sought: Option<Result<()>>,
    /// The thread is to end.
    quit: bool,
    /// The thread has ended.
    gone: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed.wait(state).unwrap_or_else(|e| e.into_inner())
    }
}

/// Says that the thread has ended, also when it panicked: nobody must wait for it then.
struct Leaving(Arc<Shared>);
impl Drop for Leaving {
    fn drop(&mut self) {
        self.0.lock().gone = true;
        self.0.changed.notify_all();
    }
}

impl Ahead {
    /// As `Stream::open`, but without waiting for it. With `gain` the tags are read there too, as the file may be on a
    /// share that keeps a read waiting, and it tells how loud it is to be by them. What is to be turned down is so by the decoder,
    /// where that can: lossy sound may go above full scale.
    pub fn begin(track: &Arc<Track>, sink: &[String], gain: Option<impl Fn(&Fields) -> f64 + Send + 'static>) -> Result<Opening> {
        let (track, sink) = (track.clone(), sink.to_vec());
        Self::start(move || {
            let tags = gain.as_ref().map(|_| crate::tags::read_t(&track));
            let down = gain.zip(tags.as_ref().and_then(|t| t.as_ref().ok())).map(|(gain, tags)| gain(tags)).filter(|g| *g < 1.0);
            let mut stream = Stream::open_with(&track, &sink, down)?;
            stream.spread(crate::spread::threads());
            let turned = down.filter(|_| stream.has_gain()).unwrap_or(1.0);
            Ok((stream, tags, turned))
        })
    }

    /// `open` is called on the new thread.
    pub fn start(open: impl FnOnce() -> Result<(Stream, Tags, f64)> + Send + 'static) -> Result<Opening> {
        let shared = Arc::new(Shared::default());
        let (tx, opened) = std::sync::mpsc::channel();
        let theirs = Leaving(shared.clone());
        let thread = std::thread::Builder::new().name("decoder".into()).spawn(move || {
            let (stream, tags, turned) = match open() {
                Ok(s) => s,
                Err(e) => return drop(tx.send(Err(e))),
            };
            let _ = tx.send(Ok((stream.fmt().clone(), stream.codec().to_string(), stream.raw_dts(), tags, turned)));
            decode(stream, &theirs.0);
        })?;
        Ok(Opening { shared, thread: Some(thread), opened })
    }

    /// Whether all of it has been decoded, though not all of that may have been heard.
    pub fn ended(&self) -> bool {
        self.shared.lock().ended
    }

    pub fn fmt(&self) -> &PcmFormat {
        &self.fmt
    }

    pub fn codec(&self) -> &str {
        &self.codec
    }

    /// See `Decoder::raw_dts`.
    pub fn raw_dts(&self) -> bool {
        self.raw_dts
    }

    /// The next piece of audio. None if there is none after `wait`.
    pub fn within(&mut self, wait: Duration) -> Option<Result<Option<Chunk>>> {
        let mut until = None;
        let mut state = self.shared.lock();
        loop {
            if let Some(chunk) = state.ready.pop_front() {
                if let Ok(Some(c)) = &chunk {
                    state.held -= c.data.len();
                    self.shared.changed.notify_all();
                }
                return Some(chunk);
            }
            if state.gone {
                return Some(Err(anyhow!("the decoder crashed")));
            }
            if state.ended {
                return Some(Ok(None));
            }
            let left = until.get_or_insert_with(|| Instant::now() + wait).saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            state = self.shared.changed.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Go to `secs`. What was decoded before is dropped, unless it can't be done. `wanted` tells, at once and while it takes long,
    /// whether that is still to be waited for. None: it wasn't, and another seek or the end of this is to follow.
    pub fn seek(&mut self, secs: f64, mut wanted: impl FnMut() -> bool) -> Option<Result<()>> {
        let mut state = self.shared.lock();
        (state.seek, state.sought) = (Some(secs), None);
        self.shared.changed.notify_all();
        drop(state);
        while wanted() {
            let state = self.shared.lock();
            let mut state = self.shared.changed.wait_timeout_while(state, LOOK, |s| s.sought.is_none() && !s.gone).unwrap_or_else(|e| e.into_inner()).0;
            if let Some(result) = state.sought.take() {
                return Some(result);
            }
            if state.gone {
                return Some(Err(anyhow!("the decoder crashed")));
            }
        }
        None
    }
}

impl Drop for Ahead {
    /// Waits for the thread, whose decoder has its say in the log as it is dropped, but not as long as a share may take.
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        state.quit = true;
        self.shared.changed.notify_all();
        let (state, waited) = self.shared.changed.wait_timeout_while(state, PARTING, |s| !s.gone).unwrap_or_else(|e| e.into_inner());
        drop(state);
        if let Some(t) = self.thread.take().filter(|_| !waited.timed_out()) {
            let _ = t.join();
        }
    }
}

/// Puts `c` behind what is ready, in pieces of `piece` samples, of which `second` are heard in a second. Some decoders give out
/// less than a millisecond at once: that is joined to the piece before, if it follows on that.
fn store(ready: &mut VecDeque<Result<Option<Chunk>>>, c: Chunk, piece: usize, second: f64) {
    let follows = |last: &Chunk| last.data.len() + c.data.len() <= piece && (last.pos + last.data.len() as f64 / second - c.pos).abs() * second < 0.5;
    match ready.back_mut() {
        Some(Ok(Some(last))) if follows(last) => {
            last.data.reserve_exact(piece - last.data.len());
            last.data.extend_from_slice(&c.data);
        }
        _ if c.data.len() <= piece => ready.push_back(Ok(Some(c))),
        _ => ready.extend(c.data.chunks(piece).enumerate().map(|(i, data)| Ok(Some(Chunk { data: data.to_vec(), pos: c.pos + (i * piece) as f64 / second })))),
    }
}

/// The thread's work.
fn decode(mut stream: Stream, shared: &Shared) {
    let channels = stream.fmt().channels.max(1) as usize;
    let second = stream.fmt().rate as f64 * channels as f64;
    let most = (HELD * second) as usize;
    let piece = ((PIECE * stream.fmt().rate as f64) as usize).max(1) * channels;
    loop {
        let mut state = shared.lock();
        while !state.quit && state.seek.is_none() && (state.ended || state.held >= most) {
            state = shared.wait(state);
        }
        if state.quit {
            return;
        }
        let seek = state.seek.take();
        drop(state);
        if let Some(secs) = seek {
            let result = stream.seek(secs);
            let mut state = shared.lock();
            if result.is_ok() {
                state.ready.clear();
                state.held = 0;
                state.ended = false;
            }
            // One that came meanwhile has its own.
            if state.seek.is_none() {
                state.sought = Some(result);
            }
            shared.changed.notify_all();
            continue;
        }
        let chunk = stream.next();
        let mut state = shared.lock();
        match chunk {
            Ok(Some(c)) => {
                state.held += c.data.len();
                store(&mut state.ready, c, piece, second);
            }
            last => {
                state.ended = true;
                state.ready.push_back(last);
            }
        }
        shared.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Decoder;

    /// A FLAC file of noise, removed when dropped, and its samples.
    struct Noise(std::path::PathBuf, Vec<i32>);
    impl Drop for Noise {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const RATE: usize = 8000;
    fn noise(name: &str, seconds: usize) -> Noise {
        let path = std::env::temp_dir().join(format!("barfoo-ahead-{name}-{}.flac", std::process::id()));
        let mut state = 1u32;
        let samples: Vec<i32> = (0..seconds * RATE * 2)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state as i32 >> 16 << 16
            })
            .collect();
        crate::testing::flac(&path, &samples, RATE as u32, 2, 16);
        Noise(path, samples)
    }

    fn open(n: &Noise) -> Ahead {
        let path = n.0.to_str().unwrap().to_string();
        finish(Ahead::start(move || Ok((Stream::Pcm(Decoder::open(&path, 0)?), None, 1.0))).unwrap()).unwrap()
    }

    const LONG: Duration = Duration::from_secs(60);
    fn finish(mut opening: Opening) -> Result<Ahead> {
        opening.within(LONG).expect("opened in time")
    }
    fn next(a: &mut Ahead) -> Result<Option<Chunk>> {
        a.within(LONG).expect("decoded in time")
    }

    fn rest(a: &mut Ahead) -> Vec<i32> {
        let mut all = Vec::new();
        while let Some(c) = next(a).unwrap() {
            all.extend(c.data);
        }
        all
    }

    /// Waits until the thread has done all it does unasked.
    fn settled(a: &Ahead) -> usize {
        loop {
            let state = a.shared.lock();
            if state.ended || state.held >= (HELD * RATE as f64 * 2.0) as usize {
                return state.held;
            }
            drop(a.shared.wait(state));
        }
    }

    #[test]
    fn all_of_it_comes_in_order() {
        let n = noise("order", 10);
        let mut a = open(&n);
        let (mut all, mut at) = (Vec::new(), 0.0);
        while let Some(c) = next(&mut a).unwrap() {
            assert!((c.pos - at).abs() < 1e-6, "{} is not {at}", c.pos);
            assert!(c.data.len() <= (PIECE * RATE as f64) as usize * 2);
            at += c.data.len() as f64 / 2.0 / RATE as f64;
            all.extend(c.data);
        }
        assert!(all == n.1);
        assert!(next(&mut a).unwrap().is_none());
    }

    #[test]
    fn crumbs_are_joined_and_blocks_cut() {
        let mut ready = VecDeque::new();
        // Crumbs of 6 samples, a gap in the time, more crumbs and a block.
        let (mut from, second) = (0, 1000.0);
        for (n, skipped) in [(6, 0), (6, 0), (6, 0), (6, 0), (6, 10), (6, 0), (45, 0), (6, 0)] {
            let at = from + skipped;
            store(&mut ready, Chunk { data: (at..at + n).collect(), pos: at as f64 / second }, 20, second);
            from = at + n;
        }
        ready.push_back(Ok(None));
        store(&mut ready, Chunk { data: vec![1], pos: 0.0 }, 20, second);
        let lengths: Vec<_> = ready.iter().map(|c| c.as_ref().unwrap().as_ref().map_or(0, |c| c.data.len())).collect();
        assert_eq!(lengths, [18, 6, 12, 20, 20, 11, 0, 1]);
        for c in ready.iter().take(6).filter_map(|c| c.as_ref().unwrap().as_ref()) {
            assert!(c.data.iter().enumerate().all(|(i, v)| (c.pos * second + i as f64 - *v as f64).abs() < 1e-6));
        }
    }

    #[test]
    fn no_more_is_held_than_wanted() {
        let n = noise("held", 20);
        let mut a = open(&n);
        let most = (HELD * RATE as f64 * 2.0) as usize;
        // A FLAC block may go over it.
        assert!((most..most + 2 * 65536).contains(&settled(&a)));
        assert!(rest(&mut a) == n.1);
    }

    #[test]
    fn seeks_drop_what_was_held() {
        let n = noise("seek", 10);
        let mut a = open(&n);
        // Before anything is read, in the middle, at the end of the decoding but not of the playing,
        // and after the end.
        for (secs, read) in [(4.0, 3), (1.0, 0), (8.0, 1), (9.5, usize::MAX), (2.0, usize::MAX)] {
            a.seek(secs, || true).unwrap().unwrap();
            settled(&a);
            let first = next(&mut a).unwrap().unwrap();
            assert!((first.pos - secs).abs() < 1e-6);
            let from = (secs * RATE as f64) as usize * 2;
            let mut got = first.data;
            for _ in 0..read {
                let Some(c) = next(&mut a).unwrap() else { break };
                got.extend(c.data);
            }
            assert!(n.1[from..].starts_with(&got));
            assert!(read < usize::MAX || got.len() == n.1.len() - from);
        }
    }

    /// One that isn't waited for leaves nothing to those after it.
    #[test]
    fn the_last_seek_counts() {
        let n = noise("last", 10);
        let mut a = open(&n);
        for i in 0..300 {
            assert!(a.seek((i * 7 % 10) as f64, || false).is_none());
            let secs = (i * 3 % 9) as f64 + 0.5;
            a.seek(secs, || true).unwrap().unwrap();
            let c = next(&mut a).unwrap().unwrap();
            assert!((c.pos - secs).abs() < 1e-6 && n.1[(secs * RATE as f64) as usize * 2..].starts_with(&c.data), "{i}");
        }
    }

    #[test]
    fn it_ends_when_dropped_or_crashed() {
        let n = noise("drop", 20);
        drop(open(&n));
        let a = open(&n);
        settled(&a);
        drop(a);
        assert!(finish(Ahead::start(|| Err(anyhow!("no such file"))).unwrap()).is_err());
        assert!(finish(Ahead::start(|| panic!("meant to happen")).unwrap()).is_err());
    }

    /// Tags that take long to read hold up nobody once the track is open.
    #[test]
    fn tags_are_read_with_the_opening() {
        let n = noise("tags", 1);
        let path = n.0.to_str().unwrap().to_string();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let mut opening = Ahead::start(move || {
            let stream = Stream::Pcm(Decoder::open(&path, 0)?);
            let _ = wait.recv();
            Ok((stream, Some(Ok([("title".to_string(), "t".to_string())].into())), 1.0))
        })
        .unwrap();
        assert!(opening.within(Duration::ZERO).is_none());
        drop(go);
        let mut a = finish(opening).unwrap();
        assert_eq!(a.tags.as_ref().unwrap().as_ref().unwrap()["title"], "t");
        assert!(rest(&mut a) == n.1);
    }

    #[test]
    fn one_that_is_not_wanted_ends_by_itself() {
        let n = noise("unwanted", 20);
        let path = n.0.to_str().unwrap().to_string();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let opening = Ahead::start(move || {
            let _ = wait.recv();
            Ok((Stream::Pcm(Decoder::open(&path, 0)?), None, 1.0))
        })
        .unwrap();
        let shared = opening.shared.clone();
        // It doesn't wait for the opening, which hasn't even begun.
        drop(opening);
        drop(go);
        let mut state = shared.lock();
        while !state.gone {
            state = shared.wait(state);
        }
    }
}
