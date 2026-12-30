//! Makes TTA, for tests and `barfoo bench`.

use super::codes::Rice;
use super::filter::{shifts, STEPS, YOUNG};
use super::*;

#[derive(Default)]
struct Writer {
    data: Vec<u8>,
    bits: usize,
}
impl Writer {
    fn put(&mut self, v: u32, n: u32) {
        for i in 0..n {
            if self.bits % 8 == 0 {
                self.data.push(0);
            }
            *self.data.last_mut().unwrap() |= ((v >> i & 1) as u8) << (self.bits % 8);
            self.bits += 1;
        }
    }

    fn number(&mut self, rice: &mut Rice, v: u32) {
        let mut code = |k: u32, ones: u32, v: u32| {
            (0..ones).for_each(|_| self.put(1, 1));
            self.put(0, 1);
            self.put(v, k);
        };
        let k = rice.first.k;
        if v < 1 << k {
            code(k, 0, v);
        } else {
            let (v, k) = (v - (1 << k), rice.second.k);
            code(k, 1 + (v >> k), v);
        }
        // (By the decoder's own way to follow the sums, which FFmpeg's checks.)
        rice.follow(v);
    }

    /// The frame, with its checksum.
    fn end(mut self) -> Vec<u8> {
        let sum = crc32fast::hash(&self.data);
        self.data.extend(sum.to_le_bytes());
        self.data
    }
}

/// What the decoder's filter gives `v` for, folded.
#[derive(Default)]
struct Filter {
    coefs: [i32; 8],
    old: [i32; 8],
    last: i32,
    age: usize,
}
impl Filter {
    fn number(&mut self, bits: u32, v: i32) -> u32 {
        let (point, near) = shifts(bits);
        let new = v.wrapping_sub(self.last.wrapping_add(self.last.wrapping_neg() >> near));
        self.last = v;
        let sum = self.coefs.iter().zip(&self.old).fold(1 << (point - 1), |s: i32, (a, b)| s.wrapping_add(a.wrapping_mul(*b)));
        let error = new.wrapping_sub(sum >> point);
        for i in YOUNG.saturating_sub(self.age)..8 {
            self.coefs[i] += STEPS[i] * error.signum() * if self.old[i] < 0 { -1 } else { 1 };
        }
        self.age += 1;
        let [_, a, b, c, d, second, first, last] = self.old;
        let one = new.wrapping_sub(last);
        let two = one.wrapping_sub(first);
        self.old = [a, b, c, d, two.wrapping_sub(second), two, one, new];
        if error > 0 { (error as u32) * 2 - 1 } else { error.wrapping_neg() as u32 * 2 }
    }
}

/// A frame of `x`, interleaved and left-justified.
fn frame(h: &Header, x: &[i32]) -> Vec<u8> {
    let n = h.channels;
    let mut w = Writer::default();
    let mut rices = [Rice::NEW; CHANNELS];
    let mut filters: [Filter; CHANNELS] = Default::default();
    for x in x.chunks(n) {
        let mut v: Vec<i32> = x.iter().map(|v| v >> h.up()).collect();
        if n > 1 {
            (0..n - 1).for_each(|c| v[c] = v[c + 1] - v[c]);
            v[n - 1] -= v[n - 2] / 2;
        }
        for (c, v) in v.iter().enumerate() {
            w.number(&mut rices[c], filters[c].number(h.bits, *v));
        }
    }
    w.end()
}

/// A frame of these folded numbers, whatever samples they give.
#[cfg(test)]
pub fn numbers(channels: usize, x: &[u32]) -> Vec<u8> {
    let mut w = Writer::default();
    let mut rices = [Rice::NEW; CHANNELS];
    x.iter().enumerate().for_each(|(i, v)| w.number(&mut rices[i % channels], *v));
    w.end()
}

/// A file's head and the frames of `x`, interleaved and left-justified.
pub fn stream(bits: u32, channels: usize, rate: u32, x: &[i32]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let total = (x.len() / channels) as u64;
    let h = Header { channels, bits, rate, total };
    let mut head = b"TTA1\x01\0".to_vec();
    head.extend((channels as u16).to_le_bytes());
    head.extend((bits as u16).to_le_bytes());
    head.extend(rate.to_le_bytes());
    head.extend((total as u32).to_le_bytes());
    head.extend(crc32fast::hash(&head).to_le_bytes());
    (head, x.chunks(h.frame() * channels).map(|x| frame(&h, x)).collect())
}

/// A whole file of them.
#[cfg(test)]
pub fn file(head: &[u8], frames: &[Vec<u8>]) -> Vec<u8> {
    let table: Vec<u8> = frames.iter().flat_map(|f| (f.len() as u32).to_le_bytes()).collect();
    [head, &table, &crc32fast::hash(&table).to_le_bytes(), &frames.concat()].concat()
}
