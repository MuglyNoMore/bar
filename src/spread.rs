//! One track's work shared out over several threads, for what a slow processor can't do in time on
//! one core: playing and streaming ask for it. The converter has a track for each thread instead, and
//! lends the threads it has no tracks for to those that are unpacking DST.
//! What comes out is the same with any number of threads.

use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// More threads than this gain little: most work comes in as many parts as there are channels.
const MOST: usize = 4;

/// How many threads one track may use on this machine: one where the settings say so.
pub fn threads() -> usize {
    if !crate::config::threaded() {
        return 1;
    }
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(MOST)
}

thread_local! {
    static LENT: Cell<usize> = const { Cell::new(0) };
}

/// Let the track that is converted on this thread use so many threads, this one among them.
pub fn lend(threads: usize) {
    LENT.set(threads);
}

/// How many the track converted on this thread may use now. None where nothing is converted.
pub fn lent() -> Option<usize> {
    Some(LENT.get()).filter(|&n| n > 0)
}

/// Does `f` for each of `items`, on as many threads as there are `workers`, this one among them. Each
/// thread has a worker of its own, and takes the next item when it is done with one.
pub fn spread<W: Send, T>(workers: &mut [W], items: impl ExactSizeIterator<Item = T> + Send, f: impl Fn(&mut W, T) + Sync) {
    let helpers = workers.len().min(items.len()).saturating_sub(1);
    let items = Mutex::new(items);
    let work = |worker: &mut W| loop {
        // Not in the `while let`, which would hold the lock during the work.
        let item = items.lock().unwrap().next();
        let Some(item) = item else { break };
        f(worker, item);
    };

    let (first, rest) = workers.split_first_mut().expect("a worker");
    if helpers == 0 {
        return work(first);
    }
    let rest = Mutex::new(rest.iter_mut());
    let help = || {
        let worker = rest.lock().unwrap().next();
        if let Some(worker) = worker {
            work(worker);
        }
    };
    let asked = Asked::new(&help, helpers);
    work(first);
    drop(asked);
}

/// How long a helper waits for more work before it ends. Starting one takes a tenth of a millisecond, and sound is
/// decoded in stretches that take little longer.
const PATIENCE: Duration = Duration::from_secs(10);

/// The helpers, which stay for the next `spread`.
struct Pool {
    tasks: VecDeque<Task>,
    /// Threads that take a task as soon as they get to it.
    idle: usize,
}

static POOL: Mutex<Pool> = Mutex::new(Pool { tasks: VecDeque::new(), idle: 0 });
static MORE: Condvar = Condvar::new();

fn pool() -> MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// One helper's part in a `spread`.
struct Task {
    help: *const (dyn Fn() + Sync),
    group: Arc<Group>,
}
// SAFETY: `help` can be called from any thread, and `Asked` sees to it that it is there.
unsafe impl Send for Task {}

/// The parts of one `spread`: how many are done, and whether one panicked.
#[derive(Default)]
struct Group {
    done: Mutex<(usize, bool)>,
    more: Condvar,
}

/// Helpers asked for. Dropped, it waits for those that have begun, and the others don't begin any more.
struct Asked<'a> {
    group: Arc<Group>,
    helpers: usize,
    help: std::marker::PhantomData<&'a ()>,
}

impl<'a> Asked<'a> {
    fn new(help: &'a (dyn Fn() + Sync), helpers: usize) -> Self {
        // SAFETY: only the lifetime changes, and `drop` waits until nobody calls it any more.
        let help = unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + 'a), *const (dyn Fn() + Sync + 'static)>(help) };
        let group = Arc::new(Group::default());
        let mut pool = pool();
        pool.tasks.extend((0..helpers).map(|_| Task { help, group: group.clone() }));
        while pool.idle < pool.tasks.len() {
            // Without the thread the others do its share.
            if std::thread::Builder::new().name("decoding".into()).spawn(helper).is_err() {
                break;
            }
            pool.idle += 1;
        }
        drop(pool);
        (0..helpers).for_each(|_| MORE.notify_one());
        Asked { group, helpers, help: Default::default() }
    }
}

impl Drop for Asked<'_> {
    fn drop(&mut self) {
        let mut pool = pool();
        let before = pool.tasks.len();
        pool.tasks.retain(|t| !Arc::ptr_eq(&t.group, &self.group));
        let begun = self.helpers - (before - pool.tasks.len());
        drop(pool);
        let mut done = self.group.done.lock().unwrap_or_else(|e| e.into_inner());
        while done.0 < begun {
            done = self.group.more.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        let failed = done.1;
        drop(done);
        if failed && !std::thread::panicking() {
            panic!("a decoding thread panicked");
        }
    }
}

/// A helper's life.
fn helper() {
    let mut pool = pool();
    loop {
        if let Some(Task { help, group }) = pool.tasks.pop_front() {
            pool.idle -= 1;
            drop(pool);
            // SAFETY: `Asked` waits for this.
            let failed = catch_unwind(AssertUnwindSafe(|| unsafe { (*help)() })).is_err();
            let mut done = group.done.lock().unwrap_or_else(|e| e.into_inner());
            *done = (done.0 + 1, done.1 || failed);
            group.more.notify_one();
            drop(done);
            pool = self::pool();
            pool.idle += 1;
            continue;
        }
        let waited = MORE.wait_timeout(pool, PATIENCE).unwrap_or_else(|e| e.into_inner());
        pool = waited.0;
        if waited.1.timed_out() && pool.tasks.is_empty() {
            pool.idle -= 1;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_item_is_done_once() {
        for workers in 1..6 {
            for items in 0..20 {
                let mut done = vec![0; items];
                let mut counts = vec![0; workers];
                super::spread(&mut counts, done.iter_mut().enumerate(), |count, (i, d)| {
                    *d += i + 1;
                    *count += 1;
                });
                assert!(done.iter().enumerate().all(|(i, d)| *d == i + 1));
                assert_eq!(counts.iter().sum::<usize>(), items);
            }
        }
    }

    /// Several at once, each with others within it, and none that ends before its helpers have.
    #[test]
    fn within_each_other() {
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for round in 0..200 {
                        let mut sums = [0usize; 3];
                        super::spread(&mut sums, 0..8, |sum, i| {
                            let mut parts = [0usize; 2];
                            super::spread(&mut parts, 0..5, |part, j| *part += i * j + round);
                            *sum += parts.iter().sum::<usize>();
                        });
                        assert_eq!(sums.iter().sum::<usize>(), 28 * 10 + 40 * round);
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_comes_through() {
        for bad in 0..6 {
            let result = std::panic::catch_unwind(|| {
                super::spread(&mut [(), (), ()], 0..6, |_, i| {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    assert!(i != bad, "meant to happen");
                })
            });
            assert!(result.is_err());
        }
        // The helpers are there for others still.
        let mut counts = [0; 3];
        super::spread(&mut counts, 0..9, |count, _| *count += 1);
        assert_eq!(counts.iter().sum::<i32>(), 9);
    }
}
