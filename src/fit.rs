//! Brings sound that changes its format on the way, as a disc's clips may, to the format that a track began in.

use crate::decode::{PcmFormat, Resampler};
use crate::mlpsrc::remix;
use anyhow::Result;

/// What a block of sound is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kind {
    pub rate: u32,
    pub bits: u16,
    /// Speakers by FFmpeg's ids, in the order the samples have.
    pub chmap: Vec<i32>,
}

impl Kind {
    pub fn of(fmt: &PcmFormat) -> Kind {
        Kind { rate: fmt.rate, bits: u16::from(fmt.bits), chmap: fmt.chmap.clone() }
    }

    /// The format that such sound is delivered in.
    pub fn format(&self) -> PcmFormat {
        let bits = if self.bits <= 16 { 16 } else if self.bits <= 24 { 24 } else { 32 };
        PcmFormat { rate: self.rate, channels: self.chmap.len() as u16, bits, chmap: self.chmap.clone(), spdif: None }
    }
}

struct Converter {
    from: Kind,
    weights: Option<Vec<Vec<f64>>>,
    resampler: Option<Resampler>,
}

/// Samples in the format they are in already are left alone.
pub struct Fit {
    converter: Option<Converter>,
    /// Of a change of the rate, in bits.
    precision: u8,
}

impl Default for Fit {
    fn default() -> Self {
        Self::new(28)
    }
}

/// What makes the channels `from` those of `to`. Where speakers aren't known it is one channel after another.
fn weights(from: &[i32], to: &PcmFormat) -> Option<Vec<Vec<f64>>> {
    let out = usize::from(to.channels);
    if to.chmap.len() == out && from.iter().chain(&to.chmap).all(|id| *id >= 0) {
        return (from != to.chmap).then(|| crate::convert::matrix(from, &to.chmap));
    }
    (from.len() != out).then(|| (0..out).map(|o| (0..from.len()).map(|i| f64::from(i == o)).collect()).collect())
}

/// `data` is to have no more bits than `to`: rounded to the nearest step, and not past the highest one.
fn whole_bits(data: &mut [i32], to: &PcmFormat) {
    let spare = 32 - u32::from(to.bits.clamp(1, 32));
    if spare > 0 {
        let (half, mask) = (1i32 << (spare - 1), -1i32 << spare);
        data.iter_mut().for_each(|v| *v = v.saturating_add(half) & mask);
    }
}

impl Fit {
    pub fn new(precision: u8) -> Self {
        Fit { converter: None, precision }
    }

    /// Brings `data` from `start` on, which is of the kind `from`, to the format `to`. A resampler gives its samples later than
    /// it gets them: what an earlier one still held comes first.
    pub fn run(&mut self, data: &mut Vec<i32>, start: usize, from: &Kind, to: &PcmFormat) -> Result<()> {
        if self.converter.as_ref().is_some_and(|c| c.from != *from) {
            let new = data.split_off(start);
            self.finish(data, to)?;
            let start = data.len();
            data.extend(new);
            return self.run(data, start, from, to);
        }
        if from.rate == to.rate && from.bits <= u16::from(to.bits) && from.chmap == to.chmap {
            return Ok(());
        }
        if self.converter.is_none() {
            let mut resampler = if from.rate == to.rate { None } else { Some(Resampler::pcm(to.channels, from.rate, to.rate, false, self.precision)?) };
            if let Some(r) = &mut resampler {
                r.whole = to.bits > 24;
            }
            self.converter = Some(Converter { from: from.clone(), weights: weights(&from.chmap, to), resampler });
        }
        let Some(c) = &mut self.converter else { return Ok(()) };
        if let Some(weights) = &c.weights {
            remix(data, start, from.chmap.len(), weights);
        }
        if let Some(r) = &mut c.resampler {
            let new = r.run_pcm(&data[start..])?;
            data.truncate(start);
            data.extend(new);
        }
        whole_bits(&mut data[start..], to);
        Ok(())
    }

    /// Adds what a resampler still holds to `data`: something else follows, or nothing.
    pub fn finish(&mut self, data: &mut Vec<i32>, to: &PcmFormat) -> Result<()> {
        let Some(mut r) = self.converter.take().and_then(|c| c.resampler) else { return Ok(()) };
        let start = data.len();
        data.extend(r.drain()?);
        whole_bits(&mut data[start..], to);
        Ok(())
    }

    /// Does it have to do with what comes next, even if that needs no conversion?
    pub fn busy(&self) -> bool {
        self.converter.is_some()
    }

    /// Sound from elsewhere follows.
    pub fn reset(&mut self) {
        self.converter = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_speakers_keep_their_order() {
        let to = PcmFormat { rate: 48000, channels: 3, bits: 24, chmap: vec![-1; 3], spdif: None };
        let run = |chmap: Vec<i32>, mut data: Vec<i32>| {
            Fit::default().run(&mut data, 0, &Kind { rate: 48000, bits: 32, chmap }, &to).unwrap();
            data
        };
        // The same number of channels: only the bits are fewer.
        assert_eq!(run(vec![0, 1, 2], vec![0x1ff, 0x2ff, 0x3ff]), [0x200, 0x300, 0x400]);
        assert_eq!(run(vec![0, 1, 2], vec![-1, 0x7f, i32::MAX]), [0, 0, 0x7fff_ff00]);
        assert_eq!(run(vec![0, 1], vec![0x100, 0x200, 0x300, 0x400]), [0x100, 0x200, 0, 0x300, 0x400, 0]);
        assert_eq!(run(vec![-1; 4], vec![0x100, 0x200, 0x300, 0x400]), [0x100, 0x200, 0x300]);
    }

    /// What is played in one rate, another and the first again keeps its length, and what needs no conversion its samples.
    #[test]
    fn nothing_is_lost_between_formats() {
        let kind = |rate, chmap: &[i32]| Kind { rate, bits: 24, chmap: chmap.to_vec() };
        for (a, b) in [(48_000, 96_000), (96_000, 48_000), (192_000, 48_000)] {
            let (first, other) = (kind(a, &[0, 1]), kind(b, &[0, 1, 2, 3, 9, 10]));
            let to = first.format();
            let (mut fit, mut data) = (Fit::default(), Vec::new());
            // Half a second of each, in pieces.
            for part in 0..5 {
                let from = if part % 2 == 0 { &first } else { &other };
                for piece in 0..10 {
                    let start = data.len();
                    let n = from.rate as usize / 20 * from.chmap.len();
                    data.extend((0..n).map(|i| ((i + piece * n) as i32 * 7919 & 0xffff) << 8));
                    fit.run(&mut data, start, from, &to).unwrap();
                }
            }
            fit.finish(&mut data, &to).unwrap();
            assert_eq!(data.len(), a as usize / 2 * 5 * 2, "{a} {b}");
            for part in [0, 2, 4] {
                let half = &data[a as usize * part..][..a as usize];
                assert!(half.iter().enumerate().all(|(i, v)| *v == (i as i32 * 7919 & 0xffff) << 8), "{a} {b} {part}");
            }
        }
    }
}
