//! Streams made up at random, which use every feature of the format, for the tests and `barfoo bench`.
//! None is anyone's music.

use super::*;
use ffmpeg_next as ff;

pub struct Rng(pub u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }
    /// From `a` up to and including `b`.
    pub fn from(&mut self, a: i64, b: i64) -> i64 {
        a + (self.next() % (b - a + 1) as u64) as i64
    }
    pub(super) fn one_in(&mut self, n: u64) -> bool {
        self.next() % n == 0
    }
}

#[derive(Default)]
struct Writer {
    data: Vec<u8>,
    len: usize,
}

impl Writer {
    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            if self.len % 8 == 0 {
                self.data.push(0);
            }
            *self.data.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.len % 8);
            self.len += 1;
        }
    }
    fn align16(&mut self) {
        while self.len % 16 != 0 {
            self.put(1, 0);
        }
    }
}

/// What a substream's writer has to remember.
struct State {
    min: usize,
    max: usize,
    guards: u8,
    block: usize,
    /// How many bits each matrix takes from the stream.
    matrices: Vec<u32>,
    quantiser: [u32; ROW],
    kinds: [(usize, u32); ROW],
    protected: bool,
    loud: bool,
    /// The restart header's mark for the second kind of noise.
    second: bool,
    /// The access unit's time, for the restart header.
    time: u16,
    /// Atmos's substream: each matrix's fraction, channels and bits of its changes.
    wide: bool,
    long: bool,
    config: Vec<(u32, u32, u32)>,
}

/// How to make a stream up.
#[derive(Clone, Copy)]
pub struct Plan {
    pub rate_code: u8,
    pub assignment: u8,
    pub units: usize,
    /// Samples too many in the last unit.
    pub spare: usize,
    /// Residuals of up to 24 bits and more, which an output shift to the right makes up for.
    /// Without filters.
    pub loud: bool,
    pub kind: Kind,
}

/// What a stream is made of. TrueHD's channel assignments, for up to six and for up to eight,
/// begin with a front pair, but for a centre alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind {
    pub truehd: bool,
    pub six: u16,
    pub eight: u16,
    /// The fifth pair of eight is at the sides, above.
    pub side: bool,
    /// How many substreams, 1 to 4.
    pub substreams: usize,
    /// The set of eight takes the first and third substream, and that of six the second alone.
    pub apart: bool,
    /// The third substream has every channel, and is the set of eight by itself.
    pub alone: bool,
    /// Every substream has the first kind of noise.
    pub first: bool,
    /// The fourth substream has so many channels with Atmos's objects.
    pub objects: usize,
}

pub const MLP: Kind = Kind { truehd: false, six: 0, eight: 0, side: false, substreams: 0, apart: false, alone: false, first: false, objects: 0 };

/// How many channels an assignment has.
pub(super) fn count(assignment: u16) -> usize {
    SPEAKERS.iter().enumerate().filter(|(i, _)| assignment >> i & 1 != 0).map(|(_, s)| s.len()).sum()
}

impl Kind {
    pub(super) fn random(rng: &mut Rng) -> Kind {
        let substreams = rng.from(1, 4) as usize;
        let side = rng.one_in(4);
        loop {
            let six = rng.next() as u16 & 0x1f | 1;
            let eight = rng.next() as u16 & rng.next() as u16 & if side { 0x1f } else { 0x1fff } | 1;
            if !(3..=6).contains(&count(six)) || !(count(six)..=8).contains(&count(eight)) {
                continue;
            }
            // A single substream has one or two channels.
            let six = if substreams == 1 { rng.from(1, 2) as u16 } else { six };
            // Up to two substreams the set of eight is that of six.
            let eight = if substreams < 3 { six } else { eight };
            return Kind { truehd: true, six, eight, side, substreams, apart: false, alone: false, first: false, objects: 0 };
        }
    }

    /// Forms that FFmpeg doesn't decode, for a third of the streams each.
    #[cfg(test)]
    pub(super) fn odd(mut self, rng: &mut Rng) -> Kind {
        self.first = rng.one_in(3);
        self.alone = self.substreams > 2 && rng.one_in(3);
        self
    }

    /// With objects in the fourth substream.
    pub fn atmos(rng: &mut Rng) -> Kind {
        loop {
            let kind = Kind::random(rng);
            if kind.substreams == 4 {
                let alone = rng.one_in(2);
                let objects = rng.from((count(kind.eight) as i64 + 1).max(7), 16) as usize;
                return Kind { alone, objects, ..kind };
            }
        }
    }

    /// Which of the others the fourth substream builds on, as the major sync has it: all, or the third.
    fn below(&self) -> u8 {
        if self.alone { 1 } else { 3 }
    }

    /// Each substream's channels.
    fn ranges(&self) -> Vec<(usize, usize)> {
        let (six, eight) = (count(self.six), count(self.eight));
        let mut ranges = match (self.apart, self.substreams) {
            _ if self.alone => vec![(0, 1), (0, six - 1), (0, eight - 1)],
            (true, _) => vec![(0, 1), (0, six - 1), (2, eight - 1)],
            (_, 1) => vec![(0, six - 1)],
            _ => vec![(0, 1), (2, six - 1), (six, eight - 1)],
        };
        ranges.push(if self.objects > 0 { (count(self.eight), self.objects - 1) } else { (0, 15) });
        ranges.truncate(self.substreams);
        ranges
    }

    fn write_sync(&self, rng: &mut Rng, rate_code: u8) -> Vec<u8> {
        let mut d = vec![0u8; SYNC_BYTES - 2];
        d[..4].copy_from_slice(&SYNC_TRUEHD);
        let info = (rate_code as u32) << 28 | (self.six as u32) << 15 | self.eight as u32 | if self.six == 2 { 0xf0_6000 } else { 0 };
        d[4..8].copy_from_slice(&info.to_be_bytes());
        d[8..10].copy_from_slice(&[0xb7, 0x52]);
        d[10] = if self.side { 8 } else { 0 };
        d[14] = 0x80;
        d[15] = 0xff;
        d[16] = (self.substreams as u8) << 4;
        d[17] = match (self.apart, self.substreams) {
            _ if self.alone => 0x48,
            (true, _) => 0x58,
            (_, 1) => 0x14,
            (_, 2) => 0x3c,
            _ => 0x7c,
        };
        if self.substreams == 4 {
            d[17] |= 0x80;
            d[25] |= 1;
            if self.objects > 0 {
                d[10] |= 0x10;
                d[16] |= self.below();
                let mut w = Writer::default();
                // Two words more than this one; levels, and the number of channels.
                w.put(4, 2);
                w.put(11, 0);
                w.put(5, self.objects as u32 - 1);
                // A bed of 5.1 and objects.
                w.put(5, 5);
                w.put(4, 1);
                w.put(10, 0xf);
                w.put(5, 0);
                while w.len < 48 {
                    w.put(1, 0);
                }
                // The first byte of these stands where the sync's checksum would be otherwise.
                d.extend(w.data);
            } else {
                let words = rng.from(0, 15) as u8;
                d.push(words << 4);
                d.extend((0..2 * words + 1).map(|_| rng.next() as u8));
            }
        }
        let crc = crc16(&d).to_be_bytes();
        d.extend(crc);
        d
    }
}

/// A stream made up at random, as access units. Its restart headers' checks aren't right.
pub fn random_stream(rng: &mut Rng, plan: Plan) -> Vec<Vec<u8>> {
    let channels = if plan.kind.truehd { 0 } else { crate::dvda::channel_order(plan.assignment).len() };
    let samples = 40usize << (plan.rate_code & 7);
    let two = !plan.kind.truehd && channels > 2 && !rng.one_in(3);
    let checked = !rng.one_in(3);
    let ranges = if plan.kind.truehd {
        plan.kind.ranges()
    } else if two { vec![(0, 1), (2, channels - 1)] } else { vec![(0, channels - 1)] };
    let mut states: Vec<State> = ranges
        .iter()
        .enumerate()
        .map(|(n, r)| State { wide: n == 3, long: plan.rate_code & 7 > 0, config: vec![], second: plan.kind.truehd && n > 0 && !plan.kind.first, time: 0, min: r.0, max: r.1, guards: 255, block: 8, matrices: vec![], quantiser: [0; ROW], kinds: [(0, 24); ROW], protected: false, loud: plan.loud && (n == 3 || plan.kind.objects == 0) })
        .collect();
    let mut until_sync = 0;
    let mut units = Vec::new();
    for n in 0..plan.units {
        let sync = until_sync == 0;
        if sync {
            until_sync = rng.from(1, 20);
        }
        until_sync -= 1;
        let mut segments = Vec::new();
        for (i, s) in states.iter_mut().enumerate() {
            if i == 3 && plan.kind.objects == 0 {
                // Objects, which only the decoders that know of them look at.
                segments.push((0..2 * rng.from(1, 100)).map(|_| rng.next() as u8).collect());
                continue;
            }
            let mut w = Writer::default();
            s.time = if plan.kind.truehd { (n * samples) as u16 } else { 0 };
            // Filters can change once per unit. Matrices, shifts and quantisers do so in its first
            // block only: FFmpeg applies a unit's last ones to all of it, barfoo goes by blocks.
            let mut filters = [true; ROW];
            let mut done = 0;
            let mut blocks = 0;
            while done < samples {
                let restart = sync && done == 0;
                let left = samples - done;
                let mut size = if blocks == 4 { left } else { rng.from(8, left as i64) as usize };
                if left - size < 8 {
                    size = left;
                }
                let header = restart || size != s.block || rng.one_in(2);
                w.put(1, header as u32);
                if header {
                    w.put(1, restart as u32);
                    if restart {
                        write_restart(&mut w, rng, s);
                    }
                    write_header(&mut w, rng, s, restart, done == 0, size, &mut filters);
                    // The guards may have been against it.
                    size = s.block;
                }
                write_samples(&mut w, rng, s);
                done += size;
                blocks += 1;
                w.put(1, (done == samples) as u32);
            }
            w.align16();
            if n + 1 == plan.units {
                w.put(18, 0x348d3);
                match plan.spare {
                    0 => w.put(14, 0x1234),
                    some => w.put(14, 0x2000 | some as u32),
                }
            }
            if checked {
                let (parity, crc) = sums(&w.data);
                w.data.extend([parity ^ 0xa9, crc]);
            }
            segments.push(w.data);
        }
        let format = sync.then(|| match plan.kind.truehd {
            true => plan.kind.write_sync(rng, plan.rate_code),
            false => write_sync(plan, channels, segments.len()),
        });
        let mut directory = Vec::new();
        let mut end = 0;
        for s in &segments {
            end += s.len() / 2;
            let more = plan.kind.truehd && rng.one_in(4);
            directory.extend(((more as u16) << 15 | (!sync as u16) << 14 | (checked as u16) << 13 | end as u16).to_be_bytes());
            if more {
                directory.extend((rng.next() as u16).to_be_bytes());
            }
        }
        if plan.kind.objects > 0 {
            if rng.one_in(3) {
                let extra = evolution(rng, plan.kind.objects);
                end += extra.len() / 2;
                segments.push(extra);
            }
        } else if plan.kind.truehd && rng.one_in(3) {
            // Something after the substreams, which has a length of its own.
            let len = rng.from(1, 20) as u16;
            let parity = [len, len >> 4, len >> 8].iter().fold(15, |p, n| p ^ n & 15);
            let mut extra = (parity << 12 | len).to_be_bytes().to_vec();
            extra.extend((0..2 * len).map(|_| rng.next() as u8));
            end += extra.len() / 2;
            segments.push(extra);
        }
        let len = 4 + format.as_ref().map_or(0, |f| f.len()) + directory.len() + 2 * end;
        let mut head = [(len / 512) as u8, (len / 2) as u8, 0, 0];
        head[2..].copy_from_slice(&((n * samples) as u16).to_be_bytes());
        let parity = head.iter().chain(&directory).fold(0, |p, b| p ^ b);
        head[0] |= ((parity ^ parity >> 4) & 15 ^ 15) << 4;
        units.push([&head[..], &format.unwrap_or_default(), &directory, &segments.concat()].concat());
    }
    units
}

fn write_sync(plan: Plan, channels: usize, substreams: usize) -> Vec<u8> {
    let mut d = vec![0u8; SYNC_BYTES];
    d[..4].copy_from_slice(&SYNC);
    d[4] = if channels > 2 { 0x22 } else { 0x2f };
    d[5] = plan.rate_code << 4 | if channels > 2 { plan.rate_code } else { 15 };
    d[7] = plan.assignment;
    d[8..10].copy_from_slice(&[0xb7, 0x52]);
    d[14] = 0x80;
    d[15] = 0xff;
    d[16] = (substreams as u8) << 4;
    d[17] = if substreams == 2 { 0x0d } else { 0x05 };
    let crc = crc16(&d[..SYNC_BYTES - 2]).to_be_bytes();
    d[SYNC_BYTES - 2..].copy_from_slice(&crc);
    d
}

fn write_restart(w: &mut Writer, rng: &mut Rng, s: &mut State) {
    let start = w.len;
    w.put(14, if s.wide { 0x31ec } else { 0x31ea + s.second as u32 });
    w.put(16, s.time as u32);
    for v in [s.min, s.max, s.max] {
        w.put(4, v as u32);
    }
    w.put(4, rng.from(0, 6) as u32);
    w.put(23, rng.from(0, 0x7f_ffff) as u32);
    w.put(4, 4);
    w.put(5, if s.wide { 31 } else { 24 });
    w.put(10, 24 << 5 | 24);
    // A protected block has a greatest size, which many channels could go beyond in long units.
    s.protected = rng.one_in(3) && !(s.wide && (s.loud || s.long));
    w.put(1, s.protected as u32);
    w.put(8, 0);
    w.put(16, 0);
    let mut places: Vec<u32> = (0..=s.max as u32).collect();
    for i in (1..places.len()).rev() {
        places.swap(i, rng.from(0, i as i64) as usize);
    }
    places.iter().for_each(|p| w.put(6, *p));
    let crc = crc8_bits(&Bits::new(&w.data), start, w.len);
    w.put(8, crc as u32);
    s.guards = 255;
    s.block = 8;
    s.matrices.clear();
    s.config.clear();
    s.quantiser = [0; ROW];
}

/// A number whose size is up to `most`, in units of `1 << shift`, and the bits it takes.
fn small(rng: &mut Rng, most: i64, shift: u32) -> (i32, u32) {
    let v = rng.from(-(most >> shift), most >> shift) as i32;
    (v, 33 - if v < 0 { !v } else { v }.leading_zeros())
}

fn write_header(w: &mut Writer, rng: &mut Rng, s: &mut State, restart: bool, first: bool, size: usize, filters: &mut [bool; ROW]) {
    if s.guards & guard::GUARDS != 0 {
        let new = !s.loud && rng.one_in(6);
        w.put(1, new as u32);
        if new {
            // Never against what has to change at a restart, or the size of a block.
            s.guards = rng.next() as u8 | guard::BLOCK_SIZE | if restart { guard::QUANTISER } else { 0 };
            w.put(8, s.guards as u32);
        }
    }
    let changed = size != s.block;
    w.put(1, changed as u32);
    if changed {
        s.block = size;
        w.put(9, size as u32);
    }
    if s.guards & guard::MATRICES != 0 {
        let new = first && rng.one_in(2);
        w.put(1, new as u32);
        if new && s.wide {
            write_wide_matrices(w, rng, s);
        } else if new {
            s.matrices.clear();
            let count = rng.from(0, 6);
            w.put(4, count as u32);
            for _ in 0..count {
                w.put(4, rng.from(0, s.max as i64) as u32);
                let fraction = rng.from(0, 14) as u32;
                w.put(4, fraction);
                s.matrices.push(rng.one_in(2) as u32);
                w.put(1, s.matrices[s.matrices.len() - 1]);
                // The sum of their sizes stays at one or under.
                let mut left = 1i64 << fraction;
                for _ in 0..s.max + if s.second { 1 } else { 3 } {
                    let v = small(rng, left, 0).0;
                    left -= v.unsigned_abs() as i64;
                    w.put(1, (v != 0) as u32);
                    if v != 0 {
                        w.put(fraction + 2, v as u32);
                    }
                }
                if s.second {
                    w.put(4, if rng.one_in(2) { rng.from(1, 15) as u32 } else { 0 });
                }
            }
        }
    }
    if s.guards & guard::SHIFT != 0 {
        let new = first && (rng.one_in(3) || s.loud && restart);
        w.put(1, new as u32);
        for _ in 0..if new { s.max + 1 } else { 0 } {
            w.put(4, if s.loud { -rng.from(5, 8) } else { rng.from(0, 3) } as u32);
        }
    }
    let mut all = restart;
    if s.guards & guard::QUANTISER != 0 {
        let new = first && rng.one_in(3);
        w.put(1, new as u32);
        if new {
            all = true;
            for q in &mut s.quantiser[..=s.max] {
                *q = rng.from(0, 6) as u32;
                w.put(4, *q);
            }
        }
    }
    for c in s.min..=s.max {
        let new = all || rng.one_in(3);
        w.put(1, new as u32);
        if !new {
            continue;
        }
        // Both filters or none, as they share a shift. None right after a restart, where FFmpeg still
        // has the past from before it, and barfoo begins with zeros.
        let filter = !restart && !s.loud && filters[c] && s.guards & (guard::FILTER_A | guard::FILTER_B) == guard::FILTER_A | guard::FILTER_B && rng.one_in(2);
        let b = rng.from(0, 4) as usize;
        let a = rng.from(0, 8 - b as i64) as usize;
        let precision = rng.from(8, 15) as u32;
        for (guard, order, second) in [(guard::FILTER_A, a, false), (guard::FILTER_B, b, true)] {
            if s.guards & guard == 0 {
                continue;
            }
            w.put(1, filter as u32);
            if !filter {
                continue;
            }
            filters[c] = false;
            w.put(4, order as u32);
            if order == 0 {
                continue;
            }
            let shift = rng.from(0, 3) as u32;
            let most = (1i64 << precision) * 8 / 10 / (a + b) as i64;
            let coeffs: Vec<_> = (0..order).map(|_| small(rng, most, shift)).collect();
            let width = coeffs.iter().map(|c| c.1).max().unwrap();
            let width = rng.from(width as i64, 16 - shift as i64) as u32;
            w.put(4, precision);
            w.put(5, width);
            w.put(3, shift);
            coeffs.iter().for_each(|c| w.put(width, c.0 as u32));
            let past = second && rng.one_in(2);
            w.put(1, past as u32);
            if past {
                let (width, shift) = (rng.from(0, 12) as u32, rng.from(0, 5) as u32);
                w.put(4, width);
                w.put(4, shift);
                (0..order).for_each(|_| w.put(width, rng.next() as u32));
            }
        }
        let q = s.quantiser[c];
        if s.guards & guard::OFFSET != 0 {
            let new = rng.one_in(2);
            w.put(1, new as u32);
            if new {
                w.put(15, small(rng, 1 << 12 >> q, 0).0 as u32);
            }
        }
        let kind = rng.from(0, 3) as usize;
        let most = if s.loud { if s.wide { 28 } else { 24 } } else if kind == 0 { 14 } else { 11 };
        let lsbs = q + rng.from(0, most - q as i64) as u32;
        w.put(2, kind as u32);
        w.put(5, lsbs);
        s.kinds[c] = (kind, lsbs);
    }
}

/// Matrices as Atmos's substream has them.
fn write_wide_matrices(w: &mut Writer, rng: &mut Rng, s: &mut State) {
    let new = s.config.is_empty() || rng.one_in(2);
    w.put(1, new as u32);
    let mut shifts = vec![0; s.config.len()];
    if new {
        let config = s.config.is_empty() || rng.one_in(2);
        w.put(1, config as u32);
        if config {
            s.matrices.clear();
            s.config.clear();
            let count = rng.from(1, 16) as usize;
            w.put(4, count as u32 - 1);
            for _ in 0..count {
                let fraction = rng.from(0, 14) as u32;
                let shift = if rng.one_in(4) { rng.from(0, 2) } else { 1 } as u32;
                w.put(4, rng.from(0, s.max as i64) as u32);
                w.put(4, fraction);
                w.put(3, shift);
                let bypass = rng.from(0, 3) as u32;
                w.put(2, bypass);
                w.put(4, if rng.one_in(2) { rng.from(1, 15) as u32 } else { 0 });
                let mask = (rng.next() & rng.next()) as u32 & ((1 << (s.max + 1)) - 1);
                w.put(s.max as u32 + 1, mask);
                s.matrices.push(bypass);
                s.config.push((fraction, mask, 0));
                shifts.push(shift);
            }
        }
        for (n, (fraction, mask, _)) in s.config.iter().enumerate() {
            let mut left = 1i64 << fraction >> shifts.get(n).copied().unwrap_or(1).saturating_sub(1);
            for _ in 0..mask.count_ones() {
                let v = small(rng, left, 0).0;
                left -= v.unsigned_abs() as i64;
                w.put(fraction + 2, v as u32);
            }
        }
    }
    let moving = rng.one_in(2);
    w.put(1, moving as u32);
    if moving {
        let new = rng.one_in(2);
        w.put(1, new as u32);
        if new {
            // With the changes' sizes at first, too.
            let config = rng.one_in(2) || s.config.iter().all(|c| c.2 == 0);
            w.put(1, config as u32);
            if config {
                for c in &mut s.config {
                    c.2 = rng.from(0, 7) as u32;
                    w.put(4, c.2);
                    w.put(2, rng.from(0, 3) as u32);
                }
            }
            for (_, mask, bits) in s.config.iter().filter(|c| c.2 > 0) {
                (0..mask.count_ones()).for_each(|_| w.put(bits + 1, rng.next() as u32));
            }
        }
    }
}

/// The extra data after an access unit with metadata for so many channels, the first six a bed.
pub fn evolution(rng: &mut Rng, channels: usize) -> Vec<u8> {
    let mut frame = Writer::default();
    frame.put(5, 0);
    for other in [true, false] {
        if other && rng.one_in(2) {
            // Of another kind.
            frame.put(5, rng.from(1, 10) as u32);
            frame.put(5, 1);
            frame.put(9, 3 << 1);
            frame.put(24, rng.next() as u32);
        }
        if !other {
            frame.put(5, 11);
            let offset = rng.one_in(2);
            frame.put(1, offset as u32);
            if offset {
                frame.put(12, (rng.from(0, 39) as u32) << 1);
            }
            frame.put(4, if offset { 0 } else { 1 });
            if offset {
                frame.put(7, 0);
            }
            let payload = random_metadata(rng, channels);
            // Numbers of eight bits that go on.
            let len = payload.len() as u32;
            if len >= 256 {
                frame.put(8, (len >> 8) - 1);
                frame.put(1, 1);
            }
            frame.put(8, len & 255);
            frame.put(1, 0);
            payload.iter().for_each(|b| frame.put(8, *b as u32));
        }
    }
    // No more, and no protection.
    frame.put(9, 0);
    let mut d = vec![(frame.data.len() >> 8) as u8, frame.data.len() as u8];
    d.extend(frame.data);
    if d.len() % 2 == 0 {
        d.push(0);
    }
    d.push(d.iter().fold(0xa9, |p, b| p ^ b));
    let len = d.len() as u16 / 2;
    let parity = [len, len >> 4, len >> 8].iter().fold(15, |p, n| p ^ n & 15);
    [&(parity << 12 | len).to_be_bytes()[..], &d].concat()
}

/// Object audio metadata that uses all there is, for a bed of 5.1 and objects.
fn random_metadata(rng: &mut Rng, channels: usize) -> Vec<u8> {
    let mut w = Writer::default();
    let mut any = |w: &mut Writer, bits: u32| {
        let v = rng.next() as u32 & ((1u64 << bits) - 1) as u32;
        w.put(bits, v);
        v
    };
    w.put(2, 0);
    w.put(5, channels as u32 - 1);
    w.put(5, 5);
    // One bed, of the usual kind.
    w.put(4, 1);
    w.put(10, 0xf);
    w.put(5, channels as u32 - 7);
    w.put(1, 0);
    w.put(4, 4);
    let element = |w: &mut Writer, id: u32, e: Writer| {
        w.put(4, id);
        // Its flag, and up to whole bytes.
        let size = (e.len + 1).div_ceil(8);
        let mut v = vec![size - 1];
        while v[0] >= 16 {
            let rest = v[0];
            v[0] = (rest >> 4) - 1;
            v.insert(1, rest & 15);
        }
        for (i, n) in v.iter().enumerate() {
            w.put(4, *n as u32);
            w.put(1, (i + 1 < v.len()) as u32);
        }
        w.put(1, 0);
        for i in 0..size * 8 - 1 {
            w.put(1, if i < e.len { (e.data[i / 8] >> (7 - i % 8) & 1) as u32 } else { 0 });
        }
    };
    // An element that barfoo passes over.
    let mut e = Writer::default();
    any(&mut e, 21);
    element(&mut w, 9, e);
    let mut e = Writer::default();
    any(&mut e, 4);
    e.put(3, 0);
    element(&mut w, 2, e);
    let mut e = Writer::default();
    match any(&mut e, 1) {
        // The first bit of two for the offset.
        0 => {
            if any(&mut e, 1) == 1 {
                any(&mut e, 2);
            }
        }
        _ => {
            e.put(1, 0);
            any(&mut e, 5);
        }
    }
    let updates = any(&mut e, 3) + 1;
    for _ in 0..updates {
        any(&mut e, 6);
        if any(&mut e, 2) == 3 {
            match any(&mut e, 1) {
                1 => any(&mut e, 4),
                _ => any(&mut e, 11),
            };
        }
    }
    if any(&mut e, 1) == 0 {
        any(&mut e, 5);
    }
    let mut active = vec![];
    for n in 0..channels {
        for update in 0..updates {
            let silent = any(&mut e, 1) == 1;
            if n >= 6 {
                active.push(!silent);
            }
            let kind = if silent { 0 } else if update == 0 { 1 } else { any(&mut e, 2) };
            if kind & 1 != 0 {
                let which = if kind == 1 { 3 } else { any(&mut e, 2) };
                if which & 1 != 0 && any(&mut e, 2) == 2 {
                    any(&mut e, 6);
                }
                if which & 2 != 0 && any(&mut e, 1) == 0 {
                    any(&mut e, 5);
                }
            }
            let kind = if silent || n < 6 { 0 } else if update == 0 { 1 } else { any(&mut e, 2) };
            if kind & 1 != 0 {
                let which = if kind == 1 { 15 } else { any(&mut e, 4) };
                if which & 1 != 0 {
                    if update > 0 && any(&mut e, 1) == 1 {
                        any(&mut e, 9);
                    } else {
                        any(&mut e, 17);
                    }
                    if any(&mut e, 1) == 1 && any(&mut e, 1) == 0 {
                        any(&mut e, 4);
                    }
                }
                if which & 2 != 0 {
                    any(&mut e, 4);
                }
                if which & 4 != 0 {
                    match any(&mut e, 2) {
                        1 => any(&mut e, 5),
                        2 => any(&mut e, 15),
                        _ => 0,
                    };
                }
                if which & 8 != 0 && any(&mut e, 1) == 1 {
                    any(&mut e, 5);
                }
                any(&mut e, 1);
            }
            if any(&mut e, 1) == 1 {
                let more = any(&mut e, 4) + 1;
                (0..more).for_each(|_| _ = any(&mut e, 8));
            }
        }
    }
    element(&mut w, 1, e);
    let mut e = Writer::default();
    if any(&mut e, 1) == 1 {
        for _ in active.iter().filter(|a| **a) {
            if any(&mut e, 1) == 1 {
                match any(&mut e, 2) {
                    0 => any(&mut e, 2),
                    1 => 0,
                    _ => any(&mut e, 6),
                };
            }
        }
    }
    if any(&mut e, 1) == 1 {
        for _ in active.iter().filter(|a| **a) {
            if any(&mut e, 1) == 1 {
                let which = any(&mut e, 3);
                any(&mut e, 2 * which.count_ones());
            }
        }
    }
    element(&mut w, 5, e);
    w.data
}

fn write_samples(w: &mut Writer, rng: &mut Rng, s: &State) {
    let head = w.len;
    if s.protected {
        w.put(16, 0);
    }
    for _ in 0..s.block {
        for bits in &s.matrices {
            w.put(*bits, rng.next() as u32);
        }
        for c in s.min..=s.max {
            let (kind, lsbs) = s.kinds[c];
            if kind > 0 {
                // Any nine bits begin with a code; the longest ends with a 1.
                let bits = rng.next() as usize & 511;
                let len = bits::table(kind)[bits] as u32 & 63;
                w.put(len, (bits >> (9 - len)) as u32 | (len == 9) as u32);
            }
            w.put(lsbs - s.quantiser[c], rng.next() as u32);
        }
    }
    if s.protected {
        // The longest that is allowed.
        let len = (w.len - head - 16).min(16000) as u16;
        for (i, bit) in (0..16).rev().enumerate() {
            let at = head + i;
            w.data[at / 8] |= ((len >> bit & 1) as u8) << (7 - at % 8);
        }
        w.put(8, 0);
    }
}

/// Made-up music through FFmpeg's encoder: the access units, and the samples left-justified.
pub fn encoded(truehd: bool, rate: i32, layout: ff::ChannelLayout, wide: bool, length: usize) -> Option<(Vec<Vec<u8>>, Vec<i32>)> {
    use ff::format::sample::{Sample, Type};
    let codec = ff::encoder::find(if truehd { ff::codec::Id::TRUEHD } else { ff::codec::Id::MLP })?;
    let format = if wide { Sample::I32(Type::Planar) } else { Sample::I16(Type::Planar) };
    let mut enc = ff::codec::context::Context::new_with_codec(codec).encoder().audio().ok()?;
    enc.set_rate(rate);
    enc.set_channel_layout(layout);
    enc.set_format(format);
    enc.compliance(ff::codec::Compliance::Experimental);
    let mut enc = enc.open_as(codec).ok()?;
    let channels = layout.channels() as usize;
    let mut rng = Rng(rate as u64 * 77 + 1);
    let (mut units, mut samples) = (Vec::new(), Vec::new());
    let size = enc.frame_size() as usize;
    let mut take = |enc: &mut ff::encoder::Audio| {
        let mut pkt = ff::Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            units.push(pkt.data().unwrap().to_vec());
        }
    };
    for n in 0..length / size {
        let mut f = ff::frame::Audio::new(format, size, layout);
        f.set_rate(rate as u32);
        f.set_pts(Some((n * size) as i64));
        let mut block = vec![0i32; size * channels];
        for i in 0..size {
            let t = (n * size + i) as f64;
            for c in 0..channels {
                let v = (t * 0.031 * (c + 1) as f64).sin() * 0.3 + (t * 0.0071).cos() * 0.2;
                let v = (v * 8_388_608.0) as i32 + rng.from(-2000, 2000) as i32;
                block[i * channels + c] = if wide { v << 8 } else { v >> 8 << 16 };
            }
        }
        for c in 0..channels {
            for i in 0..size {
                let v = block[i * channels + c];
                match wide {
                    true => f.data_mut(c)[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes()),
                    false => f.data_mut(c)[2 * i..2 * i + 2].copy_from_slice(&((v >> 16) as i16).to_ne_bytes()),
                }
            }
        }
        samples.extend(block);
        enc.send_frame(&f).ok()?;
        take(&mut enc);
    }
    enc.send_eof().ok()?;
    take(&mut enc);
    Some((units, samples))
}
