//! WavPack from the packets of another container, each with the blocks of all channels for a stretch of time.

use super::{decode_block, words, Block, Header, DSD, FIRST, FLOAT, HYBRID, INT32, LAST, MONO, FALSE_STEREO};
use crate::{decode::PcmFormat, demux::{PacketDecoder, Params}};
use anyhow::{bail, ensure, Context, Result};

#[derive(Default)]
pub struct Packets {
    fmt: Option<PcmFormat>,
    /// The flags that say how samples are stored.
    kind: u32,
    /// A block's memory, to be used again.
    spare: Vec<u8>,
}

const KIND: u32 = 3 | HYBRID | FLOAT;

impl Packets {
    fn blocks(&mut self, mut packet: &[u8], out: &mut Vec<i32>, start: usize) -> Result<usize> {
        let (mut frames, mut offset) = (0, 0);
        while !packet.is_empty() {
            let (raw, rest) = packet.split_first_chunk().context("a WavPack block that is cut off")?;
            let h = Header::parse(*raw)?;
            let (data, rest) = rest.split_at_checked(h.size).context("a WavPack block that is cut off")?;
            packet = rest;
            if h.frames == 0 {
                // It tells something of the file.
                continue;
            }
            self.spare.clear();
            self.spare.extend_from_slice(data);
            // The bitstream is read eight bytes at a time.
            self.spare.resize(h.size + words::SLACK, 0);
            let fields = Block::parse(&h, &self.spare[..h.size], false)?;
            let block = Block { h, start: 0, data: std::mem::take(&mut self.spare), fields, dsd: None };
            let done = self.block(&block, &mut frames, &mut offset, out, start);
            self.spare = block.data;
            done?;
        }
        ensure!(frames > 0 && self.fmt.as_ref().is_some_and(|f| offset == usize::from(f.channels)), "missing WavPack channels");
        Ok(frames)
    }

    fn block(&mut self, b: &Block, frames: &mut usize, offset: &mut usize, out: &mut Vec<i32>, start: usize) -> Result<()> {
        let h = &b.h;
        ensure!((h.flags & FIRST != 0) == (*offset == 0) && (*offset == 0 || h.frames == *frames), "misaligned WavPack block");
        if *offset == 0 {
            ensure!(h.flags & DSD == 0, "DSD in WavPack is only played from .wv files");
            ensure!(h.flags & FLOAT == 0 || h.flags & (INT32 | 3) == 3 && b.field(8).len() == 4, "WavPack with floating-point samples of a rare kind");
            let mut fmt = b.format()?.context("WavPack with a rare layout of channels")?;
            fmt.bits = ((h.flags & 3) + 1).max(2) as u8 * 8;
            ensure!(self.fmt.as_ref().is_none_or(|f| *f == fmt && self.kind == h.flags & KIND), "WavPack format changed");
            (self.kind, *frames) = (h.flags & KIND, h.frames);
            ensure!(h.frames * usize::from(fmt.channels) <= 16 << 20, "oversized WavPack channel group");
            out.resize(start + h.frames * usize::from(fmt.channels), 0);
            self.fmt = Some(fmt);
        }
        let channels = self.fmt.as_ref().map_or(0, |f| usize::from(f.channels));
        ensure!(*offset + h.channels() <= channels && h.flags & (MONO | FALSE_STEREO) != (MONO | FALSE_STEREO), "invalid WavPack channel count");
        ensure!(h.flags & KIND == self.kind, "WavPack format changed");
        ensure!((h.flags & LAST != 0) == (*offset + h.channels() == channels), "missing WavPack channels");
        decode_block(b, None, &mut out[start + *offset..], channels)?;
        *offset += h.channels();
        Ok(())
    }
}

impl PacketDecoder for Packets {
    fn new(p: &Params) -> Result<Self> {
        if p.codec != Some(crate::demux::Codec::WavPack) {
            bail!("no WavPack");
        }
        Ok(Self::default())
    }

    /// Known after the first packet.
    fn format(&self) -> Option<PcmFormat> {
        self.fmt.clone()
    }

    fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let start = out.len();
        self.blocks(packet, out, start).inspect_err(|_| out.truncate(start))
    }

    fn reset(&mut self) {}

    fn float_bits(&self) -> Option<u8> {
        (self.kind & FLOAT != 0).then_some(32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::Codec;

    #[test]
    fn blocks_of_a_packet_belong_together() {
        let samples = crate::bench::music(4000, 6, 24, 48_000);
        let path = crate::testing::Temp(crate::testing::path("packet.wv"));
        let file = std::fs::File::create(path.path()).unwrap();
        let mut e = crate::wavpack::Encoder::new(file, &[0, 1, 2, 3, 4, 5], 0x3f, 24, 48_000, 1).unwrap();
        e.write(&samples).unwrap();
        e.finish().unwrap();
        let bytes = std::fs::read(path.path()).unwrap();
        let mut d = <Packets as PacketDecoder>::new(&Params { codec: Some(Codec::WavPack), ..Default::default() }).unwrap();
        let mut out = vec![3];
        assert_eq!(d.decode(&bytes, &mut out).unwrap(), 4000);
        assert!(out[1..] == samples);
        let f = d.format().unwrap();
        assert_eq!((f.rate, f.channels, f.bits, d.float_bits()), (48_000, 6, 24, None));
        // One that is cut off leaves no trace.
        for n in [10, 40, bytes.len() / 2, bytes.len() - 1] {
            assert!(d.decode(&bytes[..n], &mut out).is_err());
            assert_eq!(out.len(), 1 + samples.len());
        }
    }
}
