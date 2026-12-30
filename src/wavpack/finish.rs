//! The last steps from predicted samples to those that are played: joint stereo, the checksum, low bits
//! that were kept apart, the shift up and the places among the other channels. After unpack.c of WavPack
//! 5.9.0 (see COPYING.WavPack); the vectors that do the same, in `x86::samples`, are barfoo's own.
use super::{float::Floats, hybrid, le, sum_frames, take, FLOAT, INT32};
use anyhow::{ensure, Result};

/// A bitstream of low bits, which ends where its bytes do.
pub(super) struct Extra<'a> {
    pub bytes: &'a [u8],
    /// How many of its bits are used up.
    pub at: usize,
}
impl<'a> Extra<'a> {
    /// A block's, with their checksum if there are any, and whether they are of the newer kind.
    pub fn of(fields: &[&'a [u8]; 64]) -> Result<(Self, Option<u32>, bool)> {
        let new = !fields[44].is_empty();
        let mut ext = fields[if new { 44 } else { 12 }];
        let expected = if ext.is_empty() { None } else { Some(le(take(&mut ext, 4)?)) };
        Ok((Self::new(ext), expected, new))
    }
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    #[inline]
    pub fn get(&mut self, n: u32) -> Result<u32> {
        let end = self.at + n as usize;
        ensure!(end <= 8 * self.bytes.len(), "truncated WavPack bitstream");
        let from = &self.bytes[self.at / 8..];
        let word = match from.first_chunk::<8>() {
            Some(word) => u64::from_le_bytes(*word),
            None => from.iter().rev().fold(0, |v, &b| v << 8 | b as u64),
        };
        let x = word >> (self.at % 8) & ((1 << n) - 1);
        self.at = end;
        Ok(x as u32)
    }
}

/// Low bits that were the same in all samples of a block, or as the lowest one left: shifted in again.
#[derive(Clone, Copy)]
pub(super) struct Fill {
    pub by: u32,
    /// Those that are ones, and those that are as the lowest bit there is.
    pub ones: i32,
    pub same: i32,
}
impl Fill {
    pub fn new(zeros: u32, ones: u32, same: u32) -> Self {
        let mask = |n: u32| ((1u32 << n) - 1) as i32;
        if zeros != 0 {
            Self { by: zeros, ones: 0, same: 0 }
        } else if ones != 0 {
            Self { by: ones, ones: mask(ones), same: 0 }
        } else {
            Self { by: same, ones: 0, same: mask(same) }
        }
    }
    #[inline(always)]
    pub fn low(&self, x: i32) -> i32 {
        x << self.by | self.ones | -(x & 1) & self.same
    }
}

/// Integers of which some low bits aren't among those that were predicted.
pub(super) struct Low<'a> {
    /// How many of each sample are in `extra`, or fewer where it has more than `width` bits then, unless
    /// that is 0.
    pub sent: u32,
    width: u32,
    pub fill: Fill,
    /// How far they are moved up at last.
    pub up: u32,
    pub extra: Extra<'a>,
    expected: Option<u32>,
    pub sum: u32,
}
impl Low<'_> {
    fn apply(&mut self, mut xs: &mut [i32]) -> Result<()> {
        if self.expected.is_none() {
            fill(xs, self.fill, self.up);
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if self.width == 0 && (1..=14).contains(&self.sent) && super::x86::avx2() {
            // SAFETY: the processor has what it takes.
            let done = unsafe { super::x86::samples::low(xs, self) };
            xs = &mut xs[done..];
        }
        for v in xs {
            let mut x = *v;
            if self.sent != 0 {
                let used = 32 - (x ^ (x >> 31)).leading_zeros();
                let read = if self.width == 0 { self.sent } else { self.sent.min(self.width.saturating_sub(used)) };
                x = ((x << read) | self.extra.get(read)? as i32) << (self.sent - read);
            }
            x = self.fill.low(x);
            self.sum = self.sum.wrapping_mul(9).wrapping_add(add(x));
            *v = x << self.up;
        }
        Ok(())
    }
}
/// What a 32-bit sample adds to nine times the checksum of those before it.
#[inline(always)]
pub(super) fn add(x: i32) -> u32 {
    (x as u32 & 65535) * 3 + (x as u32 >> 16)
}
compiled! {
    fn fill(xs: &mut [i32], by: Fill, up: u32) as fill_plain
}
#[inline(always)]
fn fill_plain(xs: &mut [i32], by: Fill, up: u32) {
    for x in xs {
        *x = by.low(*x) << up;
    }
}

/// What is left to do with a block's samples when they are as its checksum has them.
pub(super) enum Last<'a> {
    /// They are moved up by this much, by 32 or more to nothing.
    Up(u32),
    Low(Low<'a>),
    Float(Floats<'a>),
    /// Lossy ones, which can be too large. The bytes of one, their shift, and the numbers of low bits.
    Lossy(u32, u32, [u32; 4]),
}
impl<'a> Last<'a> {
    pub fn new(flags: u32, lossy: bool, fields: &[&'a [u8]; 64]) -> Result<Self> {
        if flags & FLOAT != 0 {
            return Ok(Self::Float(Floats::new(fields)?));
        }
        let shift = flags >> 13 & 31;
        let bits = ((flags & 3) + 1) * 8;
        let info = if flags & INT32 != 0 {
            <[u8; 4]>::try_from(fields[9])?.map(|x| (x & 31) as u32)
        } else {
            [0; 4]
        };
        if lossy {
            return Ok(Self::Lossy(bits / 8, shift, info));
        }
        let [sent, zeros, ones, same] = info;
        let (mut extra, expected, new) = Extra::of(fields)?;
        let width = if new { extra.get(5)? } else { 0 };
        ensure!(sent == 0 || expected.is_some(), "missing WavPack extended samples");
        ensure!(shift < bits, "invalid WavPack sample shift");
        let up = 32 - bits + shift;
        let fill = Fill::new(zeros, ones, same);
        if expected.is_none() && fill.ones == 0 && fill.same == 0 {
            return Ok(Self::Up(up + fill.by));
        }
        Ok(Self::Low(Low { sent, width, fill, up, extra, expected, sum: u32::MAX }))
    }
    /// Does it for samples that lie side by side.
    fn apply(&mut self, xs: &mut [i32]) -> Result<()> {
        match self {
            Self::Up(up) => xs.iter_mut().for_each(|x| *x = x.unbounded_shl(*up)),
            Self::Low(l) => l.apply(xs)?,
            Self::Float(f) => f.apply(xs)?,
            Self::Lossy(bytes, shift, info) => hybrid::finish(xs, *bytes, *shift, *info),
        }
        Ok(())
    }
    /// Whether the low bits were what the encoder had, when all samples are through.
    pub fn check(&self) -> Result<()> {
        let as_expected = match self {
            Self::Low(l) => l.expected.is_none_or(|sum| sum == l.sum),
            Self::Float(f) => f.as_expected(),
            _ => true,
        };
        ensure!(as_expected, "WavPack extended sample checksum mismatch");
        Ok(())
    }
}

/// Writes a batch of a stream's samples to its channels' places in `out`, where a frame has `stride`
/// samples. `joint`: they are side and mid. `twice`: the one channel there is goes to two. Returns the
/// checksum of them and all before.
pub(super) fn store<const N: usize>(batch: &mut [[i32; 2]], sum: u32, joint: bool, last: &mut Last, out: &mut [i32], stride: usize, twice: bool) -> Result<u32> {
    if let Last::Up(up) = *last {
        return Ok(place::<N>(batch, sum, joint, up, out, stride, twice));
    }
    let len = batch.len() * N;
    if N == stride {
        let sum = place::<N>(batch, sum, joint, 0, out, stride, twice);
        last.apply(&mut out[..len])?;
        return Ok(sum);
    }
    let sum = gather::<N>(batch, sum, joint);
    let xs = &mut batch.as_flattened_mut()[..len];
    last.apply(xs)?;
    for (out, x) in out.chunks_mut(stride).zip(xs.chunks_exact(N)) {
        out[..N].copy_from_slice(x);
        if twice {
            out[1] = x[0];
        }
    }
    Ok(sum)
}

/// Left and right from side and mid.
#[inline(always)]
fn apart_plain(frames: &mut [[i32; 2]]) {
    for v in frames {
        v[1] = v[1].wrapping_sub(v[0] >> 1);
        v[0] = v[0].wrapping_add(v[1]);
    }
}

compiled! {
    pub(super) fn apart(frames: &mut [[i32; 2]]) as apart_plain
}

/// `store` for samples that are only moved up.
fn place<const N: usize>(mut batch: &mut [[i32; 2]], mut sum: u32, joint: bool, up: u32, mut out: &mut [i32], stride: usize, twice: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if batch.len() >= 16 && super::x86::avx2() {
        let done = batch.len() / 16 * 16;
        assert!(out.len() >= (batch.len() - 1) * stride + N.max(1 + twice as usize) && stride >= N.max(1 + twice as usize));
        // SAFETY: the processor has what it takes, and there is room for all frames.
        sum = unsafe { super::x86::samples::place::<N>(batch.as_ptr(), done, sum, joint, up, out.as_mut_ptr(), stride, twice) };
        batch = &mut batch[done..];
        if batch.is_empty() {
            return sum;
        }
        out = &mut out[done * stride..];
    }
    if joint && N == 2 {
        apart(batch);
    }
    sum = sum_frames::<N>(sum, batch);
    let up = |x: i32| x.unbounded_shl(up);
    if N == 2 && stride == 2 {
        for (out, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(batch) {
            *out = [up(x[0]), up(x[1])];
        }
    } else {
        for (out, x) in out.chunks_mut(stride).zip(batch) {
            out[0] = up(x[0]);
            if N == 2 || twice {
                out[1] = up(x[N - 1]);
            }
        }
    }
    sum
}

/// `place` for samples that stay where they are: with one channel those come to lie side by side.
fn gather<const N: usize>(mut batch: &mut [[i32; 2]], mut sum: u32, joint: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if batch.len() >= 16 && super::x86::avx2() {
        let len = batch.len();
        let done = len / 16 * 16;
        let data = batch.as_mut_ptr();
        // SAFETY: as above. Nothing is written before it was read.
        sum = unsafe { super::x86::samples::place::<N>(data, done, sum, joint, 0, data.cast(), N, false) };
        if N == 2 {
            batch = &mut batch[done..];
        } else {
            sum = sum_frames::<N>(sum, &batch[done..]);
            let xs = batch.as_flattened_mut();
            for i in done..len {
                xs[i] = xs[2 * i];
            }
            return sum;
        }
    }
    if N == 2 {
        if joint {
            apart(batch);
        }
        return sum_frames::<N>(sum, batch);
    }
    sum = sum_frames::<N>(sum, batch);
    let len = batch.len();
    let xs = batch.as_flattened_mut();
    for i in 0..len {
        xs[i] = xs[2 * i];
    }
    sum
}
