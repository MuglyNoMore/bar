//! DSD to PCM: native conversion to 32-bit float at an eighth of the rate, then SoX's resampler. Each
//! channel has its own of both, so that they can be converted on several threads.

use crate::decode::Resampler;
use crate::spread::spread;
use anyhow::{anyhow, Result};
use ffmpeg_next as ff;
use ff::format::sample::{Sample, Type};
use std::ops::Range;

mod filter;

/// How a packet of DSD is laid out: bytes of eight samples.
#[derive(Clone, Copy)]
pub struct Layout {
    /// The first sample is in a byte's lowest bit.
    pub lsb: bool,
    /// All of a channel's bytes together, not a byte from each channel in turn.
    pub planar: bool,
}

impl Layout {
    /// As the discs, WavPack and barfoo's DST decoder have it.
    pub const PLAIN: Layout = Layout { lsb: false, planar: false };

    /// That of one of FFmpeg's codecs, when it is DSD.
    pub fn of(id: ff::codec::Id) -> Option<Layout> {
        use ff::codec::Id;
        Some(match id {
            Id::DSD_MSBF => Layout { lsb: false, planar: false },
            Id::DSD_LSBF => Layout { lsb: true, planar: false },
            Id::DSD_MSBF_PLANAR => Layout { lsb: false, planar: true },
            Id::DSD_LSBF_PLANAR => Layout { lsb: true, planar: true },
            _ => return None,
        })
    }
}

struct Channel {
    filter: filter::Filter,
    /// None: the float samples are at the rate wanted.
    resampler: Option<Resampler>,
    out: Vec<i32>,
    error: Option<anyhow::Error>,
}

pub struct DsdPcm {
    layout: Layout,
    /// Bytes a second from each channel.
    pub rate: u32,
    pub out_rate: u32,
    channels: Vec<Channel>,
    /// One for each thread.
    workers: Vec<()>,
    /// Packets to convert.
    pub packets: Vec<Vec<u8>>,
}

impl DsdPcm {
    /// `whole`: with all 32 bits, not 24.
    pub fn new(layout: Layout, channels: usize, rate: u32, out_rate: u32, gain: f64, whole: bool, precision: u8) -> Result<Self> {
        if channels == 0 || rate == 0 || out_rate == 0 {
            return Err(anyhow!("DSD without channels or a rate"));
        }
        let mono = ff::ChannelLayout::default(1);
        let mut like = ff::frame::Audio::empty();
        like.set_format(Sample::F32(Type::Planar));
        like.set_channel_layout(mono);
        like.set_rate(rate);
        let channel = || -> Result<Channel> {
            let resampler = if out_rate == rate {
                None
            } else {
                // SAFETY: the frame describes our mono, planar float samples.
                let mut r = unsafe { Resampler::new(like.as_ptr(), out_rate, gain, false, precision)? };
                r.whole = whole;
                Some(r)
            };
            Ok(Channel { filter: filter::Filter::new(), resampler, out: Vec::new(), error: None })
        };
        let channels = (0..channels).map(|_| channel()).collect::<Result<Vec<_>>>()?;
        Ok(DsdPcm { layout, rate, out_rate, channels, workers: vec![()], packets: Vec::new() })
    }

    /// Use this many threads.
    pub fn spread(&mut self, threads: usize) {
        self.workers.resize(threads.max(1), ());
    }

    pub fn channels(&self) -> usize {
        self.channels.len()
    }

    /// Whether there are several.
    pub fn is_spread(&self) -> bool {
        self.workers.len() > 1
    }

    /// Of all channels together.
    pub fn bytes_per_second(&self) -> f64 {
        self.rate as f64 * self.channels.len() as f64
    }

    /// How many bytes it is best to convert at once: the more, the less often threads start.
    pub fn at_once(&self) -> usize {
        if self.workers.len() > 1 { self.rate as usize * self.channels() / 10 } else { 1 }
    }

    /// Start afresh, after a seek.
    pub fn reset(&mut self) -> Result<()> {
        self.packets.clear();
        for c in &mut self.channels {
            c.filter.reset();
            c.out.clear();
            c.error = None;
            if let Some(r) = c.resampler.as_mut() {
                // SAFETY: it was set up in `new`.
                unsafe { r.reset()? };
            }
        }
        Ok(())
    }

    /// `packets` as interleaved samples, left-justified.
    pub fn convert(&mut self) -> Result<Vec<i32>> {
        let (n, threads, layout, packets) = (self.channels.len(), self.workers.len(), self.layout, std::mem::take(&mut self.packets));
        let len: usize = packets.iter().map(|p| p.len() / n).sum();
        // Six channels on four threads would leave two of them idle half the time. So the stretch is cut
        // into parts, and each round has as many channels as there are threads, going round them all: every
        // channel gets its parts in order, and no channel is in one round twice.
        let parts = if n > threads { threads / common(n, threads) } else { 1 };
        for round in 0..(n * parts).div_ceil(threads) {
            let first = round * threads;
            let part_of = |c: usize| (first..(first + threads).min(n * parts)).find(|t| t % n == c).map(|t| t / n);
            let turn: Vec<_> = self.channels.iter_mut().enumerate().filter_map(|(c, channel)| Some((c, channel, part_of(c)?))).collect();
            spread(&mut self.workers, turn.into_iter(), |_, (c, channel, part)| {
                if channel.error.is_none() {
                    channel.error = channel.convert(&packets, layout, c, n, len * part / parts..len * (part + 1) / parts).err();
                }
            });
        }
        self.interleaved()
    }

    /// What the resamplers still hold, at the end.
    pub fn rest(&mut self) -> Result<Vec<i32>> {
        spread(&mut self.workers, self.channels.iter_mut(), |_, c| {
            if let Some(r) = c.resampler.as_mut() {
                // SAFETY: a null frame asks for the rest.
                match unsafe { r.run(std::ptr::null()) } { Ok(out) => c.out.extend(out), Err(e) => c.error = Some(e) }
            }
        });
        self.interleaved()
    }

    fn interleaved(&mut self) -> Result<Vec<i32>> {
        if let Some(e) = self.channels.iter_mut().find_map(|c| c.error.take()) { return Err(e); }
        let n = self.channels.len();
        let frames = self.channels.iter().map(|c| c.out.len()).min().unwrap_or(0);
        let mut all = vec![0; frames * n];
        if frames == 0 {
            // The resamplers may give nothing at first.
            return Ok(all);
        }
        for (c, channel) in self.channels.iter_mut().enumerate() {
            for (to, v) in all[c..].iter_mut().step_by(n).zip(&channel.out) {
                *to = *v;
            }
            channel.out.clear();
        }
        Ok(all)
    }
}

/// The greatest common divisor.
fn common(a: usize, b: usize) -> usize {
    if b == 0 { a } else { common(b, a % b) }
}

impl Channel {
    /// Converts channel `c` of the `n` in these packets onto the end of `out`: those of its bytes that are
    /// in `part`.
    fn convert(&mut self, packets: &[Vec<u8>], layout: Layout, c: usize, n: usize, part: Range<usize>) -> Result<()> {
        let mut start = 0;
        for packet in packets {
            let len = packet.len() / n;
            let (from, to) = (part.start.clamp(start, start + len) - start, part.end.clamp(start, start + len) - start);
            start += len;
            if from == to {
                continue;
            }
            let (input, stride) = if layout.planar {
                (&packet[c * len + from..c * len + to], 1)
            } else {
                (&packet[from * n + c..to * n], n)
            };
            let samples = self.filter.run(input, stride, layout.lsb);
            match self.resampler.as_mut() {
                Some(r) => self.out.extend(r.run_mono(samples)?),
                None => self.out.extend(samples.iter().map(|&v| (v as f64 * 2147483648.0) as i32)),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_matches_reference_float_samples() {
        use md5::{Digest, Md5};
        // FFmpeg 9.1, DSD_MSBF to f32le at the byte rate, one channel of a stereo DFF.
        let data: Vec<_> = (0..65537u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as u8).collect();
        let mut filter = filter::Filter::new();
        let samples = filter.run(&data, 1, false).to_vec();
        let mut hash = Md5::new();
        for sample in &samples {
            hash.update(sample.to_le_bytes());
        }
        assert_eq!(format!("{:x}", hash.finalize()), "2c40e104b99df8d37a0da08fa0a47f40");

        // Cross the filter's history boundary in both directions, with other channels in between.
        for len in [1, 5, 11, 12, 4096, 4704] {
            filter.reset();
            for (packet, expected) in data.chunks(len).zip(samples.chunks(len)) {
                let bytes: Vec<_> = packet.iter().flat_map(|b| [b.reverse_bits(), 0, 255]).collect();
                assert_eq!(filter.run(&bytes, 3, true), expected);
            }
        }
    }

    #[test]
    fn channel_layout_threads_and_rewind_agree() {
        let channels = 6;
        let data: Vec<_> = (0..257 * channels).map(|i| (i * 71 + i / 13) as u8).collect();
        for out_rate in [352_800, 176_400, 48_000] {
            let mut expected = None;
            for layout in [Layout::PLAIN, Layout { planar: true, lsb: false }, Layout { planar: false, lsb: true }, Layout { planar: true, lsb: true }] {
                let mut d = DsdPcm::new(layout, channels, 352_800, out_rate, 1.0, true, 28).unwrap();
                for threads in [1, 4] {
                    d.spread(threads);
                    d.reset().unwrap();
                    for packet in data.chunks(41 * channels) {
                        let mut bytes = if layout.planar {
                            (0..channels).flat_map(|c| packet.iter().skip(c).step_by(channels).copied()).collect()
                        } else {
                            packet.to_vec()
                        };
                        if layout.lsb { bytes.iter_mut().for_each(|b| *b = b.reverse_bits()); }
                        d.packets.push(bytes);
                    }
                    let mut pcm = d.convert().unwrap();
                    pcm.extend(d.rest().unwrap());
                    assert!(!pcm.is_empty());
                    assert_eq!(&pcm, expected.get_or_insert_with(|| pcm.clone()));
                }
            }
        }
    }
}
