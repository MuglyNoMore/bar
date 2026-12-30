//! The lossless codecs that barfoo decodes by itself from a container's packets, all used alike: ALAC, TTA, Monkey's Audio, TAK, WMA
//! Lossless, WavPack and PCM.

use super::{Codec, Params};
use crate::decode::PcmFormat;
use anyhow::{bail, ensure, Context, Result};

/// A decoder that takes a stream packet by packet, as `Demux` gives them.
pub trait PacketDecoder: Send {
    fn new(config: &Params) -> Result<Self>
    where
        Self: Sized;

    /// Of what `decode` gives. None for WavPack, and TAK without configuration, until a frame has it.
    fn format(&self) -> Option<PcmFormat>;

    /// Adds a packet's samples to `out`: interleaved, left-justified. How many of each channel. After an error `out` is as it was.
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize>;

    /// The next packet comes from elsewhere.
    fn reset(&mut self);

    /// How many packets are best given to `decode_many`.
    fn at_once(&self) -> usize {
        1
    }

    /// Several packets, one after the other in `out`: the same as one by one, and with some codecs several times as fast. What `decode` gives
    /// for each is added to `done`.
    fn decode_many(&mut self, packets: &[&[u8]], out: &mut Vec<i32>, done: &mut Vec<Result<usize>>) {
        done.extend(packets.iter().map(|p| self.decode(p, out)));
    }

    /// How many packets before the last one the sound decoded last begins. Only WMA Lossless has frames across packets.
    fn behind(&self) -> usize {
        0
    }

    /// Whether what `decode` gives are floats, and of how many bits: see `pcm::Unpacker`.
    fn float_bits(&self) -> Option<u8> {
        None
    }

    /// The end of the stream: adds what was held back. After an error what came before the damage is in `out` all the same.
    fn finish(&mut self, _: &mut Vec<i32>) -> Result<usize> {
        Ok(0)
    }
}

/// The one for a stream. An error for codecs that have none, or a configuration it can't make sense of.
pub fn decoder(p: &Params) -> Result<Box<dyn PacketDecoder>> {
    Ok(match p.codec.context("a stream without a codec")? {
        Codec::Alac => Box::new(<crate::alac::Decoder as PacketDecoder>::new(p)?),
        Codec::Tta => Box::new(<crate::tta::Decoder as PacketDecoder>::new(p)?),
        Codec::Ape => Box::new(<crate::ape::Decoder as PacketDecoder>::new(p)?),
        Codec::Tak => Box::new(<crate::tak::Decoder as PacketDecoder>::new(p)?),
        Codec::WmaLossless => Box::new(<crate::wmal::Decoder as PacketDecoder>::new(p)?),
        Codec::WavPack => Box::new(<crate::wavpack::packets::Packets as PacketDecoder>::new(p)?),
        Codec::Pcm(_) => Box::new(crate::pcm::Unpacker::new(p)?),
        Codec::BlurayPcm => Box::new(<BlurayPcm as PacketDecoder>::new(p)?),
        other => bail!("no packet decoder for {}", other.name()),
    })
}

/// A Blu-ray's PCM in a file by itself.
struct BlurayPcm {
    fmt: PcmFormat,
    unpacker: crate::bluray::lpcm::Unpacker,
}

impl PacketDecoder for BlurayPcm {
    fn new(p: &Params) -> Result<Self> {
        Ok(BlurayPcm { fmt: PcmFormat { rate: p.rate, channels: p.channels, bits: if p.bits == 16 { 16 } else { 24 }, chmap: crate::speakers::order(p.mask, p.channels.into()), spdif: None }, unpacker: Default::default() })
    }
    fn format(&self) -> Option<PcmFormat> {
        Some(self.fmt.clone())
    }
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        use crate::bluray::lpcm;
        let (kind, _, samples) = lpcm::read(packet).context("a damaged packet of PCM")?;
        ensure!(kind.rate == self.fmt.rate && kind.chmap == self.fmt.chmap && (kind.bits == 16) == (self.fmt.bits == 16), "the PCM's format changes");
        self.unpacker.unpack(packet, out);
        Ok(lpcm::frames(&kind, samples))
    }
    fn reset(&mut self) {}
}

/// What all have under the same names.
macro_rules! same {
    () => {
        fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
            self.decode(packet, out)
        }
        fn reset(&mut self) {
            self.reset()
        }
    };
}

/// The same for those that take several packets at once.
macro_rules! together {
    () => {
        fn at_once(&self) -> usize {
            self.at_once()
        }
        fn decode_many(&mut self, packets: &[&[u8]], out: &mut Vec<i32>, done: &mut Vec<Result<usize>>) {
            self.decode_many(packets, out, done)
        }
    };
}

impl PacketDecoder for crate::alac::Decoder {
    fn new(p: &Params) -> Result<Self> {
        Self::new(&p.extra)
    }
    fn format(&self) -> Option<PcmFormat> {
        Some(self.fmt.clone())
    }
    same!();
    together!();
}

impl PacketDecoder for crate::tta::Decoder {
    fn new(p: &Params) -> Result<Self> {
        Self::new(&p.extra)
    }
    fn format(&self) -> Option<PcmFormat> {
        Some(self.fmt.clone())
    }
    same!();
    together!();
}

impl PacketDecoder for crate::ape::Decoder {
    fn new(p: &Params) -> Result<Self> {
        let mut d = Self::new(&p.extra, p.rate, p.channels, p.bits)?;
        if p.mask.count_ones() == u32::from(p.channels) {
            d.fmt.chmap = crate::speakers::order(p.mask, p.channels.into());
        }
        Ok(d)
    }
    fn format(&self) -> Option<PcmFormat> {
        Some(self.fmt.clone())
    }
    same!();
    together!();
}

impl PacketDecoder for crate::tak::Decoder {
    fn new(p: &Params) -> Result<Self> {
        Self::new(&p.extra)
    }
    fn format(&self) -> Option<PcmFormat> {
        self.format()
    }
    same!();
}

impl PacketDecoder for crate::wmal::Decoder {
    fn new(p: &Params) -> Result<Self> {
        Self::new(p.rate, p.channels.into(), p.block as usize, &p.extra)
    }
    fn format(&self) -> Option<PcmFormat> {
        Some(self.format().clone())
    }
    same!();
    fn behind(&self) -> usize {
        self.behind()
    }
    fn finish(&mut self, out: &mut Vec<i32>) -> Result<usize> {
        self.finish(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Something for each codec: what the container says, the packets and the samples.
    fn streams() -> Vec<(Params, Vec<Vec<u8>>, Vec<i32>)> {
        let (rate, bits, channels, frames) = (44_100, 16, 2, 100_000);
        let samples = crate::bench::music(frames, channels, bits, rate);
        let params = |codec, extra| Params { codec: Some(codec), rate, channels: channels as u16, bits: bits as u8, extra, ..Default::default() };
        let mut all = Vec::new();

        let (extra, packets) = crate::alac::made::stream(&crate::alac::made::Shape::usual(8, bits), bits, channels, rate, &samples);
        all.push((params(Codec::Alac, extra), packets, samples.clone()));

        let (extra, packets) = crate::tta::made::stream(bits, channels, rate, &samples);
        all.push((params(Codec::Tta, extra), packets, samples.clone()));

        // More than are taken at once, the last one shorter, and one of silence.
        let plan = crate::ape::made::Plan { version: 3990, level: 2000, depth: bits, channels, wide: false };
        let mut quiet = samples.clone();
        quiet[2 * 18_000..2 * 24_000].fill(0);
        let packets = quiet.chunks(6000 * channels).map(|s| {
            let s: Vec<i32> = s.iter().map(|v| v >> (32 - bits)).collect();
            crate::ape::made::packet(plan, 0, &s)
        });
        all.push((params(Codec::Ape, plan.config().to_vec()), packets.collect(), quiet.clone()));

        let s = crate::tak::made::encode(&samples, channels, bits, rate, crate::tak::made::Way { taps: 32, parts: 2 });
        all.push((params(Codec::Tak, s.config), s.frames, samples.clone()));

        let shape = crate::wmal::made::Shape { rate, channels, bits, mask: 3, flags: 0x1a1, block: 12288 };
        let packets = crate::wmal::made::as_windows(&samples, shape.clone(), &[(16, 12)], false).into_iter().map(|p| p.data);
        all.push((Params { block: shape.block as u32, ..params(Codec::WmaLossless, shape.extra()) }, packets.collect(), samples));
        all
    }

    #[test]
    fn all_are_used_alike() {
        for (params, packets, samples) in streams() {
            let name = params.codec.unwrap().name();
            let mut d = decoder(&params).unwrap();
            let packets: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
            for many in [1, d.at_once(), usize::MAX] {
                let (mut out, mut done) = (vec![5], Vec::new());
                for lot in packets.chunks(many) {
                    if many == 1 { done.push(d.decode(lot[0], &mut out)) } else { d.decode_many(lot, &mut out, &mut done) }
                }
                assert_eq!(done.len(), packets.len(), "{name}");
                let frames: usize = done.into_iter().map(|n| n.unwrap()).sum::<usize>() + d.finish(&mut out).unwrap();
                assert_eq!(frames * 2, samples.len(), "{name}");
                assert!(out[0] == 5 && out[1..] == samples[..], "{name}, {many} at once");
                let f = d.format().unwrap();
                assert_eq!((f.rate, f.channels, f.bits, &f.chmap[..]), (44_100, 2, 16, &[0, 1][..]), "{name}");
                d.reset();
            }
            // One that can't be decoded leaves no trace, whatever is beside it.
            if params.codec != Some(Codec::WmaLossless) {
                let (mut out, mut done) = (Vec::new(), Vec::new());
                d.decode_many(&[packets[0], &packets[1][..packets[1].len() / 2], packets[1], packets[2]], &mut out, &mut done);
                assert_eq!(done.iter().map(|d| d.is_ok()).collect::<Vec<_>>(), [true, false, true, true], "{name}");
                assert!(out[..] == samples[..out.len()] && out.len() / 2 == done.into_iter().flatten().sum::<usize>(), "{name}");
            }
        }
        assert!(decoder(&Params::default()).is_err() && decoder(&Params { codec: Some(Codec::Mp3), ..Default::default() }).is_err());
    }
}
