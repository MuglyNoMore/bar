//! Where a track's samples are, how long they are and how long they last: the tables of `stbl` as they are in the file, and
//! the runs of a fragmented one. Nothing is made of them but what is asked for next, as most have an entry per sample.

/// Samples of PCM given in one piece.
const RUN: u32 = 4096;

/// A sample, or a run of them where each is only a few bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// Where in the file.
    pub at: u64,
    pub size: u32,
    /// When it begins, counted from the first sample, and how long it lasts.
    pub time: i64,
    pub ticks: u32,
}

/// `samples` of the tables in `bytes`: PCM, and QuickTime's old codecs whose samples aren't packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub samples: u32,
    pub bytes: u32,
}

/// Chunks from `first` (0 is the file's first) on have `count` samples each, described by the entry `id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chunks {
    first: u32,
    count: u32,
    id: u32,
}

/// The samples a fragment has in a row.
#[derive(Clone, Debug, Default)]
pub struct Run {
    pub at: u64,
    pub time: i64,
    pub count: u32,
    /// For all of them, unless `entries` says it for each.
    pub ticks: u32,
    pub size: u32,
    /// `each` bytes for every sample, with its duration and size at these places in them.
    pub entries: Vec<u8>,
    pub each: usize,
    pub ticks_at: Option<usize>,
    pub size_at: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Table {
    /// Pairs of a number of samples and how long each of them lasts.
    stts: Vec<u8>,
    stsc: Vec<Chunks>,
    /// A size for each sample, of so many bits; or one for all.
    sizes: Vec<u8>,
    width: u32,
    size: u32,
    samples: u32,
    chunks: Vec<u8>,
    wide: bool,
    /// The samples a decoder can begin with, counted from 1. Empty: all.
    sync: Vec<u8>,
    pub unit: Option<Unit>,
    pub runs: Vec<Run>,
    /// The entry the others have to be like: chunks with another one are passed over.
    id: u32,
    /// Where the first one of them would have been heard, since somebody took it from here.
    pub passed: Option<i64>,
    place: Place,
}

/// What comes next.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    sample: u32,
    time: i64,
    /// In `stts`: the entry, and how many of its samples are over.
    entry: usize,
    over: u32,
    /// `u32::MAX`: the tables are over.
    chunk: u32,
    /// The entry of `stsc`, and how many samples of the chunk are over, which takes them to `at`.
    group: usize,
    within: u32,
    at: u64,
    /// In `runs`, once the tables are over.
    run: usize,
}

fn be32(d: &[u8], n: usize) -> Option<u32> {
    d.get(n.checked_mul(4)?..)?.first_chunk().map(|b| u32::from_be_bytes(*b))
}

/// The entries after a count, as many as there are bytes for.
fn counted(d: &[u8], at: usize, each: usize) -> &[u8] {
    let n = be32(d.get(at..).unwrap_or_default(), 0).unwrap_or(0) as usize;
    let rest = d.get(at + 4..).unwrap_or_default();
    &rest[..n.min(rest.len() / each) * each]
}

impl Table {
    /// An atom of `stbl`, with its version and flags. False: it isn't one of these.
    pub fn atom(&mut self, kind: &[u8; 4], d: &[u8]) -> bool {
        match kind {
            b"stts" => self.stts = counted(d, 4, 8).to_vec(),
            b"stsc" => self.stsc = groups(counted(d, 4, 12)),
            b"stsz" => {
                (self.size, self.samples) = (be32(d, 1).unwrap_or(0), be32(d, 2).unwrap_or(0));
                if self.size == 0 {
                    self.width = 32;
                    self.sizes = counted(d, 8, 4).to_vec();
                    self.samples = (self.sizes.len() / 4) as u32;
                }
            }
            b"stz2" => {
                self.width = d.get(7).copied().unwrap_or(0).into();
                let n = be32(d, 2).unwrap_or(0);
                self.sizes = d.get(12..).unwrap_or_default().to_vec();
                (self.size, self.samples) = (0, if matches!(self.width, 4 | 8 | 16) { n.min((self.sizes.len() * 8 / self.width as usize) as u32) } else { 0 });
            }
            b"stco" => (self.wide, self.chunks) = (false, counted(d, 4, 4).to_vec()),
            b"co64" => (self.wide, self.chunks) = (true, counted(d, 4, 8).to_vec()),
            b"stss" => self.sync = counted(d, 4, 4).to_vec(),
            _ => return false,
        }
        true
    }

    /// Has it all that finding a sample takes?
    pub fn sound(&self) -> bool {
        self.samples > 0 && !self.stts.is_empty() && !self.stsc.is_empty() && !self.chunks.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        !self.sound() && self.runs.is_empty()
    }

    /// One sample's length in the tables is one tick, all through: they count single samples of audio, not packets.
    pub fn counts_samples(&self) -> bool {
        self.stts.len() == 8 && be32(&self.stts, 1) == Some(1)
    }

    /// The size of every sample, if they are all the same.
    pub fn same_size(&self) -> u32 {
        self.size
    }

    pub fn set_same_size(&mut self, size: u32) {
        self.size = size;
    }

    fn chunk_count(&self) -> u32 {
        (self.chunks.len() / if self.wide { 8 } else { 4 }) as u32
    }

    fn chunk(&self, n: u32) -> Option<u64> {
        let n = n as usize;
        if self.wide { self.chunks.get(n.checked_mul(8)?..)?.first_chunk().map(|b| u64::from_be_bytes(*b)) } else { be32(&self.chunks, n).map(u64::from) }
    }

    fn size_of(&self, n: u32) -> u32 {
        let n = n as usize;
        match self.width {
            _ if self.size > 0 => self.size,
            4 => self.sizes.get(n / 2).map_or(0, |b| u32::from(if n % 2 == 0 { b >> 4 } else { b & 15 })),
            8 => self.sizes.get(n).copied().unwrap_or(0).into(),
            16 => self.sizes.get(n * 2..).and_then(|d| d.first_chunk()).map_or(0, |b| u16::from_be_bytes(*b).into()),
            _ => be32(&self.sizes, n).unwrap_or(0),
        }
    }

    /// An entry of `stts`; the last one goes on for as long as there are samples.
    fn ticks_of(&self, entry: usize) -> (u32, u32) {
        let last = (self.stts.len() / 8).saturating_sub(1);
        let n = be32(&self.stts, entry * 2).unwrap_or(0);
        // Lengths over 2^31 are meant to be below 0, which no time can go by.
        let ticks = be32(&self.stts, entry * 2 + 1).filter(|t| *t < 1 << 31).unwrap_or(0);
        (if entry >= last { u32::MAX } else { n }, ticks)
    }

    /// How long a sample usually lasts.
    pub fn usual(&self) -> u32 {
        match self.unit {
            Some(u) => u.samples,
            None if self.sound() => self.ticks_of(0).1,
            None => self.runs.first().map_or(0, |r| r.ticks_of(0)),
        }
    }

    /// How long all samples last together.
    pub fn total(&self) -> i64 {
        if let Some(r) = self.runs.last() {
            return r.time.saturating_add(r.ticks());
        }
        self.time_of(self.samples)
    }

    /// Of the tables' samples, in ticks.
    fn time_of(&self, sample: u32) -> i64 {
        self.find(|n, _, _| sample.saturating_sub(n)).2
    }

    /// Goes over the entries of `stts`: `take(samples before, time before, ticks of each)` says how many samples of this one to
    /// pass over. Gives the entry, the samples of it that are over, the time, and the sample.
    fn find(&self, take: impl Fn(u32, i64, u32) -> u32) -> (usize, u32, i64, u32) {
        let (mut entry, mut time, mut sample) = (0, 0i64, 0u32);
        loop {
            let (n, ticks) = self.ticks_of(entry);
            let want = take(sample, time, ticks);
            let passed = want.min(n);
            let to = time.saturating_add(i64::from(passed) * i64::from(ticks));
            if want < n || entry + 1 >= self.stts.len() / 8 {
                return (entry, passed, to, sample.saturating_add(passed));
            }
            (time, sample, entry) = (to, sample.saturating_add(n), entry + 1);
        }
    }

    /// Bytes of all samples, for the bitrate.
    pub fn bytes(&self) -> u64 {
        let tables = if self.size > 0 { u64::from(self.size) * u64::from(self.samples) } else { (0..self.samples).map(|n| u64::from(self.size_of(n))).sum() };
        let tables = self.unit.map_or(tables, |u| u64::from(self.samples) / u64::from(u.samples) * u64::from(u.bytes));
        self.runs.iter().fold(tables, |all, r| all.saturating_add(r.bytes()))
    }

    /// To the first sample. Its entry is the one that counts from here on.
    pub fn begin(&mut self) -> u32 {
        self.id = self.stsc.first().map_or(1, |g| g.id);
        self.to_sample(0);
        self.id
    }

    /// Chunks whose entry is `like` that of the first one are as good as those with that very one.
    pub fn join(&mut self, like: impl Fn(u32) -> bool) {
        for g in self.stsc.iter_mut().filter(|g| like(g.id)) {
            g.id = self.id;
        }
    }

    fn to_sample(&mut self, sample: u32) {
        if !self.sound() || sample >= self.samples {
            self.place = Place { sample, chunk: u32::MAX, ..Default::default() };
            return;
        }
        let (entry, over, time, _) = self.find(|n, _, _| sample.saturating_sub(n));
        let (mut left, mut group, mut chunk) = (sample, 0, None);
        for (i, g) in self.stsc.iter().enumerate() {
            let next = self.stsc.get(i + 1).map_or(self.chunk_count(), |g| g.first).max(g.first);
            let all = u64::from(next - g.first) * u64::from(g.count);
            group = i;
            if u64::from(left) < all {
                chunk = Some(g.first + left / g.count);
                break;
            }
            left -= all as u32;
        }
        let Some((chunk, at)) = chunk.and_then(|c| Some((c, self.chunk(c)?))) else {
            // There are more samples than places for them.
            self.place = Place { sample, chunk: u32::MAX, ..Default::default() };
            return;
        };
        let within = left % self.stsc[group].count;
        let before = if let Some(u) = self.unit {
            u64::from(within / u.samples) * u64::from(u.bytes)
        } else if self.size > 0 {
            u64::from(within) * u64::from(self.size)
        } else {
            (sample - within..sample).map(|n| u64::from(self.size_of(n))).sum()
        };
        self.place = Place { sample, time, entry, over, chunk, group, within, at: at.saturating_add(before), run: 0 };
    }

    /// To a run's first sample, and to the next one for as long as `on` says so, which gets how many are over by now and when the
    /// next one begins.
    fn to_run(&mut self, run: usize, on: impl Fn(u32, i64) -> bool) {
        let r = &self.runs[run];
        let (mut n, mut time, mut at) = (0, r.time, r.at);
        while n + 1 < r.count {
            let next = time.saturating_add(r.ticks_of(n).into());
            if !on(n, next) {
                break;
            }
            at = at.saturating_add(r.size_of(n).into());
            (n, time) = (n + 1, next);
        }
        self.place = Place { sample: self.samples, chunk: u32::MAX, run, within: n, time, at, ..Default::default() };
    }

    /// To the last sample that begins at `to` or before, or the first one.
    pub fn seek(&mut self, to: i64) {
        if let Some(run) = self.runs.iter().rposition(|r| r.time <= to).or(if self.sound() { None } else { Some(0) }).filter(|_| !self.runs.is_empty()) {
            return self.to_run(run, |_, next| next <= to);
        }
        let sample = self.find(|_, time, ticks| match to.saturating_sub(time) {
            t if t < 0 => 0,
            t if ticks == 0 => if t > 0 { u32::MAX } else { 0 },
            t => u32::try_from(t / i64::from(ticks)).unwrap_or(u32::MAX),
        }).3;
        let mut sample = sample.min(self.samples.saturating_sub(1));
        if let Some(u) = self.unit {
            // Only a chunk's beginning is sure to be a packet's.
            self.to_sample(sample);
            sample -= self.place.within % u.samples;
        }
        self.to_sample(sample);
    }

    /// Back to a sample a decoder can begin with. False: the file doesn't say which.
    pub fn to_sync(&mut self) -> bool {
        if self.sync.is_empty() || self.place.sample >= self.samples {
            return false;
        }
        let (mut from, mut to) = (0, self.sync.len() / 4);
        while from < to {
            let mid = (from + to) / 2;
            if be32(&self.sync, mid).unwrap_or(0) <= self.place.sample + 1 { from = mid + 1 } else { to = mid }
        }
        let sample = from.checked_sub(1).and_then(|n| be32(&self.sync, n)).unwrap_or(1).max(1) - 1;
        self.to_sample(sample.min(self.place.sample));
        true
    }

    /// So many samples back, for a decoder that has to look for its beginning.
    pub fn back(&mut self, n: u32) {
        if self.place.sample < self.samples {
            self.to_sample(self.place.sample.saturating_sub(n));
        } else if !self.runs.is_empty() {
            let (mut run, mut within, mut n) = (self.place.run.min(self.runs.len() - 1), self.place.within, n);
            while n > within && run > 0 {
                (n, run) = (n - within, run - 1);
                within = self.runs[run].count;
            }
            self.to_run(run, |over, _| over < within.saturating_sub(n));
        }
    }

    /// Passes over what is left of a chunk or a fragment's run, as what is there can't be read.
    pub fn next_chunk(&mut self) {
        if self.leave_tables() {
            return;
        }
        let p = &mut self.place;
        if p.chunk == u32::MAX {
            if let Some(r) = self.runs.get(p.run) {
                p.within = r.count;
            }
            return;
        }
        let left = (self.stsc[p.group].count - p.within).min(self.samples - p.sample);
        self.pass(left);
    }

    /// Behind the tables' last sample come the runs, from the first one's beginning. False: it isn't there just now.
    fn leave_tables(&mut self) -> bool {
        let p = &mut self.place;
        let now = p.sample >= self.samples && p.chunk != u32::MAX;
        if now {
            (p.chunk, p.within) = (u32::MAX, 0);
        }
        now
    }

    /// Takes `n` samples of the current chunk off, whose bytes the caller counts.
    fn pass(&mut self, n: u32) {
        self.place.sample += n;
        self.place.within += n;
        let mut n = n;
        loop {
            let (all, ticks) = self.ticks_of(self.place.entry);
            let p = &mut self.place;
            let here = n.min(all - p.over.min(all));
            p.time = p.time.saturating_add(i64::from(here) * i64::from(ticks));
            (p.over, n) = (p.over.saturating_add(here), n - here);
            // Entries for no samples at all are passed over, too. The last one never ends.
            if p.over < all || all == u32::MAX {
                break;
            }
            (p.over, p.entry) = (0, p.entry + 1);
        }
    }

    pub fn next(&mut self) -> Option<Piece> {
        loop {
            self.leave_tables();
            let p = &mut self.place;
            if p.chunk == u32::MAX {
                break;
            }
            let count = self.stsc[p.group].count;
            if p.within >= count {
                p.chunk += 1;
                p.within = 0;
                if self.stsc.get(p.group + 1).is_some_and(|g| g.first <= p.chunk) {
                    p.group += 1;
                }
                match self.chunk(self.place.chunk) {
                    Some(at) => self.place.at = at,
                    None => {
                        self.place.chunk = u32::MAX;
                        break;
                    }
                }
                continue;
            }
            if self.stsc[p.group].id != self.id {
                self.passed.get_or_insert(p.time);
                self.next_chunk();
                continue;
            }
            let ticks = self.ticks_of(self.place.entry).1;
            let p = &self.place;
            let left = (count - p.within).min(self.samples - p.sample);
            let (samples, size, ticks) = match self.unit {
                Some(u) => {
                    let n = left.min((RUN / u.samples).max(1) * u.samples);
                    // A last packet may be cut short in the count, but not in the file.
                    (n, u64::from(n.div_ceil(u.samples)) * u64::from(u.bytes), n)
                }
                None => (1, self.size_of(self.place.sample).into(), ticks),
            };
            let p = &mut self.place;
            let piece = Piece { at: p.at, size: size.min(u32::MAX.into()) as u32, time: p.time, ticks };
            p.at = p.at.saturating_add(size);
            self.pass(samples);
            if piece.size > 0 {
                return Some(piece);
            }
        }
        self.next_of_runs()
    }

    fn next_of_runs(&mut self) -> Option<Piece> {
        loop {
            let r = self.runs.get(self.place.run)?;
            let p = &mut self.place;
            if p.within == 0 {
                (p.at, p.time) = (r.at, r.time);
            }
            if p.within >= r.count {
                (p.run, p.within) = (p.run + 1, 0);
                continue;
            }
            // Single samples of PCM come in one piece.
            let n = if r.each == 0 && self.unit.is_some_and(|u| u.bytes == r.size) { (r.count - p.within).min(RUN) } else { 1 };
            let (size, ticks) = (r.size_of(p.within).saturating_mul(n), r.ticks_of(p.within).saturating_mul(n));
            let piece = Piece { at: p.at, size, time: p.time, ticks };
            p.at = p.at.saturating_add(size.into());
            p.time = p.time.saturating_add(ticks.into());
            p.within += n;
            if size > 0 {
                return Some(piece);
            }
        }
    }
}

impl Run {
    fn field(&self, n: u32, at: usize) -> u32 {
        self.entries.get(n as usize * self.each + at..).and_then(|d| be32(d, 0)).unwrap_or(0)
    }

    pub fn ticks_of(&self, n: u32) -> u32 {
        self.ticks_at.map_or(self.ticks, |at| self.field(n, at))
    }

    pub fn size_of(&self, n: u32) -> u32 {
        self.size_at.map_or(self.size, |at| self.field(n, at))
    }

    /// How long all of it lasts.
    pub fn ticks(&self) -> i64 {
        if self.ticks_at.is_none() { i64::from(self.count) * i64::from(self.ticks) } else { (0..self.count).map(|n| i64::from(self.ticks_of(n))).sum() }
    }

    pub fn bytes(&self) -> u64 {
        if self.size_at.is_none() { u64::from(self.count) * u64::from(self.size) } else { (0..self.count).map(|n| u64::from(self.size_of(n))).sum() }
    }
}

/// The groups of `stsc`. Those that don't go up are damage and left out.
fn groups(d: &[u8]) -> Vec<Chunks> {
    let mut all: Vec<Chunks> = Vec::new();
    for g in d.chunks_exact(12) {
        let (first, count, id) = (be32(g, 0).unwrap_or(0), be32(g, 1).unwrap_or(0), be32(g, 2).unwrap_or(0));
        if first > 0 && count > 0 && all.last().map_or(first == 1, |l| first - 1 > l.first) {
            all.push(Chunks { first: first - 1, count, id });
        } else if all.is_empty() && count > 0 {
            all.push(Chunks { first: 0, count, id });
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    fn table(stts: &[u32], stsc: &[u32], stsz: &[u32], stco: &[u32]) -> Table {
        let mut t = Table::default();
        let with = |each: usize, v: &[u32]| atom(&[&[0, (v.len() / each) as u32], v].concat());
        assert!(t.atom(b"stts", &with(2, stts)) && t.atom(b"stsc", &with(3, stsc)) && t.atom(b"stsz", &atom(stsz)) && t.atom(b"stco", &with(1, stco)));
        t.begin();
        t
    }

    fn all(t: &mut Table) -> Vec<Piece> {
        std::iter::from_fn(|| t.next()).collect()
    }

    #[test]
    fn samples_are_found_from_everywhere() {
        // Seven samples in chunks of two, two, one and two; the last lasts shorter.
        let mut t = table(&[4, 100, 0, 7, 2, 50, 1, 20], &[1, 2, 1, 3, 1, 1, 4, 2, 1], &[0, 0, 7, 10, 11, 12, 13, 14, 15, 16], &[1000, 2000, 3000, 4000]);
        let whole = all(&mut t);
        let want = [(1000, 10, 0, 100), (1010, 11, 100, 100), (2000, 12, 200, 100), (2012, 13, 300, 100), (3000, 14, 400, 50), (4000, 15, 450, 50), (4015, 16, 500, 20)];
        assert_eq!(whole, want.map(|(at, size, time, ticks)| Piece { at, size, time, ticks }));
        assert_eq!((t.total(), t.bytes()), (520, 91));
        for to in -5..600 {
            t.seek(to);
            let from = whole.iter().rposition(|p| p.time <= to).unwrap_or(0);
            assert_eq!(all(&mut t), whole[from..], "{to}");
        }
        // Past a chunk.
        t.begin();
        t.next();
        t.next_chunk();
        assert_eq!(t.next(), Some(whole[2]));
        t.next();
        t.next();
        t.next_chunk();
        assert_eq!(t.next(), Some(whole[5]));
        // Sync samples 1, 3 and 6.
        t.atom(b"stss", &atom(&[0, 3, 1, 3, 6]));
        for (to, first) in [(0, 0), (199, 0), (200, 2), (430, 2), (470, 5), (999, 5)] {
            t.seek(to);
            assert!(t.to_sync());
            assert_eq!(t.next(), Some(whole[first]));
        }
    }

    #[test]
    fn single_samples_come_in_runs() {
        // 16 bits, two channels, 10,000 samples in chunks of 6000: QuickTime says size 1.
        let mut t = table(&[10_000, 1], &[1, 6000, 1], &[0, 1, 10_000], &[100, 50_000]);
        assert!(t.counts_samples());
        t.unit = Some(Unit { samples: 1, bytes: 4 });
        let whole = all(&mut t);
        assert_eq!(whole.iter().map(|p| (p.at, p.size, p.time, p.ticks)).collect::<Vec<_>>(), [(100, 16_384, 0, 4096), (16_484, 7616, 4096, 1904), (50_000, 16_000, 6000, 4000)]);
        t.seek(6001);
        assert_eq!(t.next(), Some(Piece { at: 50_004, size: 15_996, time: 6001, ticks: 3999 }));
        // IMA: 64 samples in 34 bytes.
        t.unit = Some(Unit { samples: 64, bytes: 34 });
        t.seek(6100);
        assert_eq!(t.next(), Some(Piece { at: 50_034, size: 62 * 34, time: 6064, ticks: 3936 }));
    }

    #[test]
    fn back_through_the_runs() {
        let run = |n: u32| Run { at: 1000 * u64::from(n), time: 500 * i64::from(n), count: 50, ticks: 10, size: 3, ..Default::default() };
        let mut t = Table { runs: (0..3).map(run).collect(), ..Default::default() };
        for (n, at) in [(0, 110u32), (10, 100), (11, 99), (70, 40), (110, 0), (500, 0)] {
            t.seek(1105);
            assert!(!t.to_sync());
            t.back(n);
            assert_eq!(t.next(), Some(Piece { at: u64::from(at / 50 * 1000 + at % 50 * 3), size: 3, time: i64::from(at) * 10, ticks: 10 }), "{n} back");
        }
    }

    #[test]
    fn small_sizes() {
        let mut t = table(&[4, 10], &[1, 9, 1], &[0, 5, 9], &[0]);
        t.atom(b"stz2", &[0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 3, 0x12, 0x30]);
        t.begin();
        assert_eq!(all(&mut t).iter().map(|p| p.size).collect::<Vec<_>>(), [1, 2, 3]);
        t.atom(b"stz2", &[0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 9, 1, 2, 3, 4]);
        t.begin();
        assert_eq!(all(&mut t).iter().map(|p| p.size).collect::<Vec<_>>(), [0x102, 0x304]);
    }

    #[test]
    fn nonsense_ends() {
        // More samples than places, places with none, huge numbers.
        let mut t = table(&[u32::MAX, u32::MAX, u32::MAX, 1 << 30], &[1, u32::MAX, 1, 2, 5, 1], &[0, 0, 3, 1, 2, 3], &[7, 8]);
        assert_eq!(all(&mut t).len(), 3);
        for to in [i64::MIN, -1, 0, 1 << 40, i64::MAX] {
            t.seek(to);
            all(&mut t);
        }
        let mut t = table(&[1, 0], &[1, 1, 1], &[0, 9, u32::MAX], &[7, 8]);
        assert_eq!(all(&mut t).len(), 2);
        t.next_chunk();
        assert_eq!(t.next(), None);
        // A chunk the file has no place for isn't at its beginning.
        let mut t = table(&[4, 10], &[1, 1, 1, 9, 1, 1], &[0, 5, 4], &[7, 8]);
        t.seek(30);
        assert_eq!(t.next(), None);
        t.back(2);
        assert_eq!(t.next(), Some(Piece { at: 8, size: 5, time: 10, ticks: 10 }));
        let mut t = Table::default();
        t.begin();
        t.seek(5);
        t.next_chunk();
        t.back(3);
        assert!(!t.to_sync() && t.next().is_none() && t.is_empty() && t.total() == 0);
    }
}
