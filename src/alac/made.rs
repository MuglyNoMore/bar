//! Makes ALAC, for tests and `barfoo bench`. It tries nothing: what the packets hold is asked for.

use super::codes::{ESCAPE, QUIET};
use super::LAYOUTS;

/// How a packet's channels are coded, all alike.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub order: usize,
    /// Residuals of residuals.
    pub twice: bool,
    pub point: u32,
    /// The channel's part of the codes' pace; 4 is the usual one.
    pub pace: u32,
    /// How pairs are mixed: the bits below the point of the second channel's weight, and that.
    pub mix: (u32, i32),
    /// Bits sent as they are: 0, 8 or 16.
    pub low: u32,
    /// Nothing is coded.
    pub raw: bool,
    /// Coefficients to begin with, for the newest sample first.
    pub coefs: [i16; 32],
}

impl Shape {
    /// As most encoders do it.
    pub fn usual(order: usize, bits: u32) -> Self {
        let mut coefs = [0; 32];
        // The coefficients Apple's encoder begins with.
        coefs[..3].copy_from_slice(&[160, -190, 170]);
        coefs[order.min(32)..].fill(0);
        Self { order, twice: false, point: 9, pace: 4, mix: (2, 1), low: bits.saturating_sub(16) / 8 * 8, raw: false, coefs }
    }
}

/// The configuration of a stream, without atoms.
pub fn config(frames: u32, bits: u8, channels: u8, rate: u32) -> Vec<u8> {
    let mut b = frames.to_be_bytes().to_vec();
    b.extend([0, bits, 40, 10, 14, channels, 0, 255]);
    b.extend([0; 8]);
    b.extend(rate.to_be_bytes());
    b
}

#[derive(Default)]
pub struct Writer {
    pub data: Vec<u8>,
    /// Bits of the last byte that aren't used.
    pub free: u32,
}
impl Writer {
    pub fn put(&mut self, v: u32, n: u32) {
        for i in (0..n).rev() {
            if self.free == 0 {
                self.data.push(0);
                self.free = 8;
            }
            self.free -= 1;
            *self.data.last_mut().unwrap() |= ((v >> i & 1) as u8) << self.free;
        }
    }
}

fn cut(v: i32, width: u32) -> i32 {
    v << (32 - width) >> (32 - width)
}

/// The residuals of samples of `width` bits, as the decoder will undo them.
fn residuals(s: &Shape, width: u32, x: &[i32]) -> Vec<i32> {
    let sums = |x: &[i32]| -> Vec<i32> { (0..x.len()).map(|i| if i == 0 { x[0] } else { cut(x[i].wrapping_sub(x[i - 1]), width) }).collect() };
    let mut out = match s.order {
        0 => x.to_vec(),
        31 => sums(x),
        n => {
            let mut out = sums(&x[..x.len().min(n + 1)]);
            let mut a = s.coefs;
            for i in out.len()..x.len() {
                let top = x[i - n - 1];
                let sum = (0..n).fold((1 << s.point) >> 1, |t: i32, k| t.wrapping_add((a[k] as i32).wrapping_mul(x[i - 1 - k].wrapping_sub(top))));
                let error = cut(x[i].wrapping_sub(top).wrapping_sub(sum >> s.point), width);
                out.push(error);
                let mut left = error;
                for k in (0..n).rev() {
                    if left == 0 {
                        break;
                    }
                    let d = top.wrapping_sub(x[i - 1 - k]);
                    let sign = d.signum() * error.signum();
                    a[k] = a[k].wrapping_sub(sign as i16);
                    left = left.wrapping_sub((n - k) as i32 * (sign.wrapping_mul(d) >> s.point));
                    if left.signum() != error.signum() {
                        break;
                    }
                }
            }
            out
        }
    };
    if s.twice {
        out = sums(&out);
    }
    out
}

/// Writes them. `pace` as in `codes::Params`; `most` is 14, and the mean begins at 10.
fn codes(w: &mut Writer, pace: u32, width: u32, x: &[i32]) {
    let code = |w: &mut Writer, n: u32, k: u32, m: u32, raw: u32| {
        let (ones, rest) = (n / m, n % m);
        if ones >= ESCAPE {
            w.put((1 << ESCAPE) - 1, ESCAPE);
            w.put(n, raw);
            return;
        }
        w.put((2 << ones) - 2, ones + 1);
        if rest == 0 { w.put(0, k - 1) } else { w.put(rest + 1, k) }
    };
    let (mut mean, mut least, mut i) = (10u32, 0, 0);
    while i < x.len() {
        let k = (31 - ((mean >> 9) + 3).leading_zeros()).min(14);
        let n1 = (x[i] << 1 ^ x[i] >> 31) as u32;
        let n = n1 - least;
        code(w, n, k, (1 << k) - 1, width);
        mean = if n > 0xffff { 0xffff } else { mean.wrapping_sub(pace.wrapping_mul(mean) >> 9).wrapping_add(pace.wrapping_mul(n1)) };
        (least, i) = (0, i + 1);
        if mean < QUIET && i < x.len() {
            let row = x[i..].iter().take(0xffff).take_while(|v| **v == 0).count();
            let k = mean.leading_zeros() - 24 + ((mean + 16) >> 6);
            code(w, row as u32, k, (1 << k) - 1, 16);
            (mean, least, i) = (0, (row < 0xffff) as u32, i + row);
        }
    }
}

/// A packet of `x`, interleaved and left-justified in the decoder's order, whose length is said when it isn't `frames`.
pub fn packet(s: &Shape, frames: usize, bits: u32, channels: usize, x: &[i32]) -> Vec<u8> {
    elements(s, frames, bits, [&[1][..], &[2], &[1, 2], &[1, 2, 1], &[1, 2, 2], &[1, 2, 2, 1], &[1, 2, 2, 1, 1], &[1, 2, 2, 2, 1]][channels - 1], x)
}

/// The same with elements of so many channels, 1 or 2, one after the other. Usually they are as `packet` has them.
pub fn elements(s: &Shape, frames: usize, bits: u32, kinds: &[usize], x: &[i32]) -> Vec<u8> {
    let mut w = Writer::default();
    let channels = kinds.iter().sum::<usize>();
    let order = LAYOUTS[channels - 1].1;
    let n = x.len() / channels;
    let mut done = 0;
    for (tag, &width) in kinds.iter().enumerate() {
        let of = |c: usize| -> Vec<i32> { x.chunks(channels).map(|f| f[order[done + c] as usize] >> (32 - bits)).collect() };
        let mut two: Vec<Vec<i32>> = (0..width).map(of).collect();
        let lfe = width == 1 && channels > 4 && tag == kinds.len() - 1;
        w.put(if width == 2 { 1 } else if lfe { 3 } else { 0 }, 3);
        w.put(tag as u32, 4);
        w.put(0, 12);
        w.put((n != frames) as u32, 1);
        w.put(if s.raw { 0 } else { s.low / 8 }, 2);
        w.put(s.raw as u32, 1);
        if n != frames {
            w.put(n as u32, 32);
        }
        done += width;
        if s.raw {
            (0..n).for_each(|i| two.iter().for_each(|c| w.put(c[i] as u32, bits)));
            continue;
        }
        let low: Vec<u32> = (0..n).flat_map(|i| two.iter().map(move |c| c[i] as u32).collect::<Vec<_>>()).collect();
        two.iter_mut().flatten().for_each(|v| *v >>= s.low);
        let size = bits - s.low + width as u32 - 1;
        let (shift, weight) = s.mix;
        if width == 2 && weight != 0 {
            for i in 0..n {
                let (l, r) = (two[0][i], two[1][i]);
                two[1][i] = l - r;
                two[0][i] = cut(r + ((weight * (l - r)) >> shift), size);
            }
        }
        w.put(shift, 8);
        w.put(weight as u32, 8);
        for _ in 0..width {
            w.put(if s.twice { 15 << 4 } else { 0 } | s.point, 8);
            w.put(s.pace << 5 | s.order as u32, 8);
            s.coefs[..s.order].iter().for_each(|a| w.put(*a as u32, 16));
        }
        if s.low != 0 {
            low.iter().for_each(|v| w.put(*v, s.low));
        }
        for c in &two {
            codes(&mut w, 40 * s.pace / 4, size, &residuals(s, size, c));
        }
    }
    w.put(7, 3);
    w.data
}

/// A stream of packets, each of 4096 frames but for the last one, and its configuration.
pub fn stream(s: &Shape, bits: u32, channels: usize, rate: u32, x: &[i32]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let packets = x.chunks(4096 * channels).map(|x| packet(s, 4096, bits, channels, x)).collect();
    (config(4096, bits as u8, channels as u8, rate), packets)
}
