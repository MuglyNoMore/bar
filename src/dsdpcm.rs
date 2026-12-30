//! DSD to PCM: conversion to 32-bit float at an eighth of the rate, then the resampler. No channel needs another one for
//! either, so several threads can share them out. They only come together as whole numbers side by side.

#[cfg(not(target_arch = "x86_64"))]
use crate::flac::decoder::output::interleave;
use crate::quantise;
use crate::soxr::{Lane, Room, Scratch, Stream};
use crate::spread::spread;
use anyhow::{anyhow, Result};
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
}

/// How many samples there may be for each byte of a channel. No real DSD gets to 3.
const MOST_UP: u32 = 64;

struct Resampler {
    stream: Stream<f32>,
    gain: f64,
    /// With all 32 bits, not 24.
    whole: bool,
}

impl Resampler {
    fn finished(&self, mut samples: Vec<i32>) -> Vec<i32> {
        match self.gain {
            1.0 if self.whole => {}
            1.0 => quantise::round(&mut samples),
            gain => quantise::amplify(&mut samples, gain),
        }
        samples
    }
}

pub struct DsdPcm {
    layout: Layout,
    /// Bytes a second from each channel.
    pub rate: u32,
    pub out_rate: u32,
    filters: Vec<filter::Filter>,
    /// Without a resampler each channel's samples, which are at the rate wanted. Kept for their memory.
    planes: Vec<Vec<f32>>,
    resampler: Option<Resampler>,
    /// One for each thread.
    workers: Vec<Scratch>,
    /// Packets to convert.
    pub packets: Vec<Vec<u8>>,
}

impl DsdPcm {
    /// `whole`: with all 32 bits, not 24.
    pub fn new(layout: Layout, channels: usize, rate: u32, out_rate: u32, gain: f64, whole: bool, precision: u8) -> Result<Self> {
        if channels == 0 || rate == 0 || out_rate == 0 {
            return Err(anyhow!("DSD without channels or a rate"));
        }
        // From a damaged header: a second of music would come out of a few bytes, and gigabytes out of a packet.
        if rate < out_rate / MOST_UP {
            return Err(anyhow!("DSD at only {} Hz", rate as u64 * 8));
        }
        let resampler = if out_rate == rate { None } else { Some(Resampler { stream: Stream::float(channels, rate, out_rate, precision)?, gain, whole }) };
        let filters = (0..channels).map(|_| filter::Filter::new()).collect();
        Ok(DsdPcm { layout, rate, out_rate, filters, planes: vec![Vec::new(); channels], resampler, workers: vec![Scratch::default()], packets: Vec::new() })
    }

    /// Use this many threads.
    pub fn spread(&mut self, threads: usize) {
        self.workers.resize_with(threads.max(1), Scratch::default);
    }

    pub fn channels(&self) -> usize {
        self.filters.len()
    }

    /// Whether there are several.
    pub fn is_spread(&self) -> bool {
        self.workers.len() > 1
    }

    /// Of all channels together.
    pub fn bytes_per_second(&self) -> f64 {
        self.rate as f64 * self.channels() as f64
    }

    /// How many bytes it is best to convert at once: the more, the less often threads start.
    pub fn at_once(&self) -> usize {
        if self.workers.len() > 1 { self.rate as usize * self.channels() / 10 } else { 1 }
    }

    /// Start afresh, after a seek.
    pub fn reset(&mut self) -> Result<()> {
        self.packets.clear();
        self.filters.iter_mut().for_each(|f| f.reset());
        self.resampler.as_mut().map_or(Ok(()), |r| r.stream.reset())
    }

    /// `packets` as interleaved samples, left-justified.
    pub fn convert(&mut self) -> Result<Vec<i32>> {
        let (n, threads, layout, packets) = (self.filters.len(), self.workers.len(), self.layout, &self.packets);
        let len: usize = packets.iter().map(|p| p.len() / n).sum();
        // Six channels on four threads would leave two of them idle half the time. So the stretch is cut
        // into parts, and each round has as many channels as there are threads, going round them all: every
        // channel gets its parts in order, and no channel is in one round twice.
        let parts = if n > threads { threads / common(n, threads) } else { 1 };
        let to: Vec<To> = match &mut self.resampler {
            Some(r) => r.stream.lanes(len)?.into_iter().map(To::Lane).collect(),
            None => {
                // What is there is written over.
                self.planes.iter_mut().for_each(|p| p.resize(len, 0.0));
                self.planes.iter_mut().map(|p| To::Plane(p)).collect()
            }
        };
        let mut channels: Vec<_> = self.filters.iter_mut().zip(to).collect();
        for round in 0..(n * parts).div_ceil(threads) {
            let first = round * threads;
            let part_of = |c: usize| (first..(first + threads).min(n * parts)).find(|t| t % n == c).map(|t| t / n);
            let turn: Vec<_> = channels.iter_mut().enumerate().filter_map(|(c, channel)| Some((c, channel, part_of(c)?))).collect();
            spread(&mut self.workers, turn.into_iter(), |scratch, (c, (filter, to), part)| {
                convert(filter, to, scratch, packets, layout, c, n, len * part / parts..len * (part + 1) / parts);
            });
        }
        self.packets.clear();
        if let Some(r) = &mut self.resampler {
            // (It may give nothing at first.)
            let made = r.stream.made()?;
            return Ok(r.finished(made));
        }
        Ok(whole(&self.planes.iter().map(|p| &p[..]).collect::<Vec<_>>()))
    }

    /// What the resampler still holds, at the end.
    pub fn rest(&mut self) -> Result<Vec<i32>> {
        let Some(r) = &mut self.resampler else { return Ok(Vec::new()) };
        let rest = r.stream.finish()?;
        Ok(r.finished(rest))
    }
}

/// The greatest common divisor.
fn common(a: usize, b: usize) -> usize {
    if b == 0 { a } else { common(b, a % b) }
}

/// Channels side by side, as whole numbers of 32 bits. The filter gives up to 2 dB more than there is room for.
fn whole(planes: &[&[f32]]) -> Vec<i32> {
    let frames = planes.iter().map(|p| p.len()).min().unwrap_or(0);
    let mut all = Vec::with_capacity(planes.len() * frames);
    #[cfg(target_arch = "x86_64")]
    {
        /// SSE2 has no conversion that stops at the largest number: what is out of range becomes the least, which is one more.
        struct Cut;
        impl quantise::Four for Cut {
            type From = f32;
            #[inline(always)]
            unsafe fn four(p: *const f32) -> __m128i {
                let one = _mm_set1_ps(2147483648.0);
                let v = _mm_mul_ps(_mm_loadu_ps(p), one);
                _mm_xor_si128(_mm_cvttps_epi32(v), _mm_castps_si128(_mm_cmpge_ps(v, one)))
            }
        }
        use std::arch::x86_64::*;
        let from: Vec<*const f32> = planes.iter().map(|p| p.as_ptr()).collect();
        // SAFETY: every x86-64 processor has SSE2. Each plane has `frames` samples, and there is room for all of them.
        let done = unsafe {
            let done = quantise::rows::<Cut>(&from, frames, all.as_mut_ptr());
            all.set_len(done * planes.len());
            done
        };
        for at in done..frames {
            all.extend(planes.iter().map(|p| (p[at] * 2147483648.0) as i32));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let planes: Vec<Vec<i32>> = planes.iter().map(|p| p[..frames].iter().map(|&v| (v * 2147483648.0) as i32).collect()).collect();
        interleave(&mut all, &planes.iter().map(|p| &p[..]).collect::<Vec<_>>(), 0);
    }
    all
}

/// Where a channel's samples go.
enum To<'a> {
    Lane(Lane<'a>),
    Plane(&'a mut [f32]),
}

/// Converts channel `c` of the `n` in these packets: those of its bytes that are in `part`.
#[allow(clippy::too_many_arguments)]
fn convert(filter: &mut filter::Filter, dest: &mut To, scratch: &mut Scratch, packets: &[Vec<u8>], layout: Layout, c: usize, n: usize, part: Range<usize>) {
    let mut start = 0;
    for packet in packets {
        let len = packet.len() / n;
        let (from, to) = (part.start.clamp(start, start + len) - start, part.end.clamp(start, start + len) - start);
        let at = start + from;
        start += len;
        if from == to {
            continue;
        }
        let (input, stride) = if layout.planar {
            (&packet[c * len + from..c * len + to], 1)
        } else {
            (&packet[from * n + c..to * n], n)
        };
        let count = to - from;
        match dest {
            To::Lane(lane) => lane.fill(count, scratch, |at, room| {
                // Straight to where the resampler's first stage takes them, a piece at a time.
                let input = &input[at * stride..];
                match room {
                    Room::Float(out) => filter.run(&input[..input.len().min(out.len() * stride)], stride, layout.lsb, out),
                    Room::Double(out) => filter.run(&input[..input.len().min(out.len() * stride)], stride, layout.lsb, out),
                }
            }),
            To::Plane(plane) => filter.run(input, stride, layout.lsb, &mut plane[at..at + count]),
        }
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
        let mut samples = vec![0f32; data.len()];
        filter.run(&data, 1, false, &mut samples);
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
                let mut got = vec![0f32; expected.len()];
                filter.run(&bytes, 3, true, &mut got);
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn whole_numbers_stop_at_their_ends() {
        let mut all = vec![0.0, -0.0, 1.0, -1.0, 0.99999994, -0.99999994, 1.273, -1.273, 1e-10, -1e-10, 4.6e-10, 4.7e-10, 1e-40, 0.5, -0.3, 0.1];
        all.extend((0..1000).map(|i| (i as f32 * 0.7).sin() * 1.273));
        for channels in 1..=11 {
            for len in (0..20).chain([all.len() - channels]) {
                // One of them longer than the others.
                let planes: Vec<_> = (0..channels).map(|c| &all[c..c + len + usize::from(c == 1)]).collect();
                let expected: Vec<_> = (0..len).flat_map(|i| planes.iter().map(move |p| (p[i] as f64 * 2147483648.0) as i32)).collect();
                assert_eq!(whole(&planes), expected, "{channels} channels, {len} rows");
            }
        }
    }

    #[test]
    fn senseless_formats_are_refused() {
        let new = |channels, rate, out_rate| DsdPcm::new(Layout::PLAIN, channels, rate, out_rate, 1.0, true, 28);
        for (channels, rate, out_rate) in [(0, 352_800, 176_400), (2, 0, 176_400), (2, 352_800, 0), (2, 1, 352_800), (2, 1088, 176_400)] {
            assert!(new(channels, rate, out_rate).is_err());
        }
        assert!(new(2, 352_800, 768_000).is_ok() && new(2, 1088, 1088).is_ok());
    }

    /// The filter's sums go into the resampler as they are and come out rounded once, to 32 bits: all else that is lost lies below that. In `f32` in between, as
    /// the reference has them, they lose more.
    #[test]
    fn rounded_only_at_the_end() {
        let (mut a, mut b) = (0f64, 0f64);
        let bytes: Vec<u8> = (0..60_000)
            .map(|i| {
                let v = 0.4 * (i as f64 * 0.013).sin() + 0.1 * (i as f64 * 0.11).sin();
                (0..8).fold(0, |byte, _| {
                    let bit = b >= 0.;
                    let out = if bit { 1. } else { -1. };
                    a += v - out;
                    b += a - out / 2.;
                    byte << 1 | u8::from(bit)
                })
            })
            .collect();
        for (out_rate, precision) in [(176_400, 28), (88_200, 32), (48_000, 24)] {
            let mut sums = vec![0f64; bytes.len()];
            let mut filter = filter::Filter::new();
            filter.plain();
            filter.run(&bytes, 1, false, &mut sums);
            let mut stream = Stream::double(1, 352_800, out_rate, precision).unwrap();
            let mut exact = stream.run(Some(&sums)).unwrap();
            exact.extend(stream.run(None).unwrap());
            let mut d = DsdPcm::new(Layout::PLAIN, 1, 352_800, out_rate, 1., true, precision).unwrap();
            d.packets.extend(bytes.chunks(4704).map(<[u8]>::to_vec));
            let mut got = d.convert().unwrap();
            got.extend(d.rest().unwrap());
            let mut stream = Stream::float(1, 352_800, out_rate, precision).unwrap();
            let mut floats = stream.run(Some(&sums.iter().map(|x| *x as f32).collect::<Vec<_>>())).unwrap();
            floats.extend(stream.run(None).unwrap());
            assert!(got.len() == exact.len() && floats.len() == exact.len());
            // Of full scale.
            let level = |x: &dyn Fn(usize) -> f64| 10. * ((0..exact.len()).map(|i| (x(i) - exact[i]).powi(2)).sum::<f64>() / exact.len() as f64).log10();
            let (now, floats) = (level(&|i| f64::from(got[i]) / 2147483648.), level(&|i| f64::from(floats[i])));
            println!("DSD to {out_rate} Hz, {precision} bits: noise {now:.1} dB, by way of f32 {floats:.1} dB");
            assert!(now < -195. && now < floats, "{out_rate} Hz, {precision} bits: {now} dB, by way of f32 {floats} dB");
        }
    }

    #[test]
    fn channel_layout_threads_and_rewind_agree() {
        for (channels, out_rate) in [1, 2, 3, 6].into_iter().flat_map(|n| [352_800, 176_400, 48_000].map(|rate| (n, rate))) {
            let data: Vec<_> = (0..257 * channels).map(|i| (i * 71 + i / 13) as u8).collect();
            // Each channel alone.
            let planes: Vec<_> = (0..channels).map(|c| {
                let mut d = DsdPcm::new(Layout::PLAIN, 1, 352_800, out_rate, 1.0, true, 28).unwrap();
                d.packets.push(data[c..].iter().step_by(channels).copied().collect());
                let mut pcm = d.convert().unwrap();
                pcm.extend(d.rest().unwrap());
                pcm
            }).collect();
            assert!(!planes[0].is_empty());
            let expected: Vec<_> = (0..planes[0].len()).flat_map(|i| planes.iter().map(move |p| p[i])).collect();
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
                    assert_eq!(pcm, expected);
                }
            }
        }
    }
}
