//! Frames made up at random, for the tests and `barfoo bench`.

use super::*;

/// Pseudo-random numbers, the same on every run.
pub(super) struct Random(pub(super) u64);

impl Random {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A frame built bit by bit.
#[derive(Default)]
pub(super) struct Writer {
    pub(super) bytes: Vec<u8>,
    bits: usize,
}

impl Writer {
    pub(super) fn put(&mut self, value: u32, width: u32) {
        for i in (0..width).rev() {
            if self.bits % 8 == 0 {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= (((value >> i) & 1) as u8) << (7 - self.bits % 8);
            self.bits += 1;
        }
    }
}

/// The rest of a random frame, after its segmentation and mapping.
pub(super) fn contents(w: &mut Writer, channels: usize, filters: u32, tables: u32, random: &mut Random) {
    for _ in 0..channels {
        w.put(random.below(2) as u32, 1); // half probability to start with
    }
    for _ in 0..filters {
        // Filters of every length, short ones and ones with small coefficients included.
        let order = match random.below(4) {
            0 => 1 + random.below(16),
            1 => 1 + random.below(128),
            _ => 128,
        } as u32;
        let width = 1 + random.below(9) as u32;
        w.put(order - 1, SIZE_CODEDPREDORDER);
        w.put(0, 1); // coefficients as they are
        for _ in 0..order {
            let coef = (random.next() as i32) >> (32 - width);
            w.put(coef as u32 & 0x1ff, SIZE_PREDCOEF);
        }
    }
    for _ in 0..tables {
        let len = 1 + random.below(AC_HISMAX as u64) as u32;
        w.put(len - 1, AC_HISBITS);
        if len > 1 {
            w.put(0, 1); // entries as they are
            for _ in 0..len {
                w.put(random.below(128) as u32, AC_BITS - 1);
            }
        }
    }
    w.put(0, 1); // the arithmetic code starts with a zero
    let code = random.below(2000) as usize;
    w.bytes.extend((0..code).map(|_| random.next() as u8));
}

/// Like `random_frame`, but every channel changes filter and probability table along the
/// way, each at places of its own.
pub(super) fn random_segmented_frame(channels: usize, frame_len: u32, random: &mut Random) -> Vec<u8> {
    let mut w = Writer::default();
    w.put(1, 1); // DST, not plain DSD
    w.put(0, 1); // probability tables are segmented by themselves
    let mut counts = Vec::new();
    for (max_segs, min_len) in [(MAXNROF_FSEGS, MIN_FSEG_LEN), (MAXNROF_PSEGS, MIN_PSEG_LEN)] {
        w.put(0, 1); // every channel is segmented by itself
        let limit = frame_len - min_len / 8;
        let resolution = 1 + random.below(9) as u32;
        let mut resolution_written = false;
        for _ in 0..channels {
            let (mut count, mut defined, mut max_size) = (1, 0, limit);
            for _ in 0..random.below(max_segs as u64) {
                // Lengths are in units of `resolution` bytes.
                let least = min_len.div_ceil(resolution * 8);
                let most = (frame_len * 8 - defined - min_len) / (resolution * 8);
                if most < least {
                    break;
                }
                let len = least + random.below(((most - least) / 2 + 1) as u64) as u32;
                w.put(0, 1); // a length follows
                if !resolution_written {
                    w.put(resolution, log2_round_up(limit));
                    resolution_written = true;
                }
                w.put(len, log2_round_up(max_size / resolution));
                defined += resolution * 8 * len;
                max_size -= resolution * len;
                count += 1;
            }
            w.put(1, 1); // the channel's last segment
            counts.push(count);
        }
    }
    w.put(0, 1); // probability tables are mapped by themselves
    let mut used = Vec::new();
    for counts in counts.chunks(channels) {
        w.put(0, 1); // each channel is mapped by itself
        let mut tables = 1;
        for _ in 1..counts.iter().sum::<usize>() {
            let new = tables < 2 * channels as u32 && random.below(2) == 0;
            let table = if new { tables } else { random.below(tables as u64) as u32 };
            w.put(table, log2_round_up(tables));
            tables += new as u32;
        }
        used.push(tables);
    }
    contents(&mut w, channels, used[0], used[1], random);
    w.bytes
}

/// Well-formed frames for DSD64, one of them damaged.
pub(crate) fn frames(channels: usize, count: usize) -> Vec<Vec<u8>> {
    let mut random = Random(0xbb67_ae85_84ca_a73b);
    let mut frames: Vec<_> = (0..count).map(|_| random_segmented_frame(channels, 4704, &mut random)).collect();
    frames[count / 2].truncate(3);
    frames
}
