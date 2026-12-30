//! Sound in pieces that are all of one size: PCM, ADPCM and the codecs of old, as WAV, W64 and AIFF have them.

use crate::demux::{Codec, Demux, Info, Length, Packet, Params, Reader, Stream};
use anyhow::{bail, Result};

/// So many samples go into a packet where a piece has few.
const MANY: u32 = 4096;

pub struct Blocks {
    r: Reader,
    from: u64,
    to: u64,
    /// Bytes of the smallest piece that can be decoded by itself, and the samples of a channel in it. 0: only decoding tells.
    piece: u64,
    samples: u64,
    /// Bytes in a packet.
    packet: usize,
    /// The next packet begins anew, or is the first.
    fresh: bool,
    /// How many samples there should be, where the file was cut off.
    cut: Option<i64>,
    info: Info,
}

/// The bytes of the smallest piece.
fn piece(p: &Params) -> u32 {
    let each = u32::from(p.channels);
    match p.codec {
        Some(Codec::Pcm(s)) => u32::from(s.bits) / 8 * each,
        Some(Codec::Other("pcm_alaw" | "pcm_mulaw" | "sdx2_dpcm" | "adpcm_ct" | "adpcm_yamaha" | "adpcm_g722")) => each,
        // Eight codes always end with a byte.
        Some(Codec::Other("adpcm_g726")) => p.bits.into(),
        _ => p.block,
    }
}

/// The samples of a channel in so many bytes of a piece.
fn samples(p: &Params, len: u32) -> Option<u32> {
    let (each, bits) = (u32::from(p.channels), u32::from(p.bits));
    Some(match p.codec? {
        Codec::Pcm(_) => len / piece(p).max(1),
        Codec::Other(name) => match name {
            "pcm_alaw" | "pcm_mulaw" | "sdx2_dpcm" => len / each,
            "adpcm_ct" | "adpcm_yamaha" | "adpcm_g722" => 2 * len / each,
            "adpcm_g726" => 8 * len / bits.max(1),
            // Two samples of each channel are in the head.
            "adpcm_ms" => len.checked_sub(7 * each)? * 2 / each + 2,
            // One is in the head, and then words of 32 bits for each channel by turns.
            "adpcm_ima_wav" if bits == 4 => len.checked_sub(4 * each)? / (4 * each) * 8 + 1,
            "adpcm_ima_wav" => len.checked_sub(4 * each)? * 8 / (bits * each).max(1) + 1,
            "adpcm_ima_xbox" => len / (36 * each) * 64,
            "adpcm_ima_dk4" => len.checked_sub(4 * each)? * 2 / each + 1,
            "adpcm_ima_dk3" => len.checked_sub(16)? / 3 * 8 / each,
            "adpcm_ima_qt" => len / (34 * each) * 64,
            "mace3" => len / (2 * each) * 6,
            "mace6" => len / each * 6,
            "gsm" => len / 33 * 160,
            "gsm_ms" => len / 65 * 320,
            "truespeech" => len / 32 * 240,
            "g723_1" => len / 24 * 240,
            "g729" => len / 10 * 80,
            "msnsiren" => len / 40 * 320,
            "imc" | "iac" => len / (64 * each) * 256,
            "atrac3" => len / p.block.max(1) * 1024,
            "atrac3p" => len / p.block.max(1) * 2048,
            _ => return None,
        },
        _ => return None,
    })
}

impl Blocks {
    /// `count`: how many samples there are by what the file says.
    pub fn open(mut r: Reader, p: Params, from: u64, to: u64, count: Option<u64>, told: impl FnOnce(Stream) -> Info) -> Result<Self> {
        let piece = piece(&p);
        if piece == 0 {
            bail!("no size of a block of sound");
        }
        let each = samples(&p, piece).unwrap_or(0);
        let whole = (to - from) / u64::from(piece);
        let rest = (to - from) % u64::from(piece);
        let (to, length) = if each > 0 {
            // A last block that is cut off has what fits into it.
            let more = if each > 64 { samples(&p, rest as u32).unwrap_or(0) } else { 0 };
            let there = (whole * u64::from(each)).saturating_add(more.into());
            let length = match count {
                // The last block is filled up.
                Some(n) if n <= there && there - n < u64::from(each) => Length::Exact(n as i64),
                _ if matches!(p.codec, Some(Codec::Pcm(_))) => Length::Exact(there as i64),
                _ => Length::Given(there as i64),
            };
            (to - if more > 0 { 0 } else { rest }, length)
        } else {
            let bytes = u64::from(p.bit_rate / 8);
            match count {
                Some(n) if n > 0 => (to, Length::Given(n.min(i64::MAX as u64) as i64)),
                _ if bytes > 0 => (to, Length::Estimated((u128::from(to - from) * u128::from(p.rate) / u128::from(bytes)) as i64)),
                _ => (to, Length::Unknown),
            }
        };
        if to == from {
            bail!("no sound in it");
        }
        // The number of all channels' samples, as some programs write, says nothing.
        let there = length.ticks().unwrap_or(0) as u64;
        let cut = count.filter(|n| each > 0 && to + rest >= r.len() && *n > there + there / 16 && *n != there * u64::from(p.channels));
        r.seek(from)?;
        let many = if (1..=64).contains(&each) { MANY / each } else { 1 };
        // With hundreds of channels in 64 bits a packet stays small.
        let packet = (piece * many.min((1 << 18) / piece).max(1)) as usize;
        let stream = Stream { clock: p.rate, length, default: true, tags: Vec::new(), params: p };
        Ok(Blocks { r, from, to, piece: piece.into(), samples: each.into(), packet, fresh: true, cut: cut.and_then(|n| n.try_into().ok()), info: told(stream) })
    }

    fn time(&self, at: u64) -> i64 {
        let p = &self.info.streams[0].params;
        match (at - self.from, u64::from(p.bit_rate / 8)) {
            (n, _) if self.samples > 0 => (n / self.piece).saturating_mul(self.samples) as i64,
            (_, 0) => 0,
            (n, bytes) => (u128::from(n) * u128::from(p.rate) / u128::from(bytes)) as i64,
        }
    }
}

impl Demux for Blocks {
    fn info(&self) -> &Info {
        &self.info
    }

    fn cut(&self) -> Option<i64> {
        self.cut
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        let at = self.r.at();
        to.data.clear();
        let n = (self.to.saturating_sub(at)).min(self.packet as u64) as usize;
        if self.r.append(&mut to.data, n)? == 0 {
            return Ok(false);
        }
        let len = to.data.len() as u64;
        let fresh = std::mem::take(&mut self.fresh);
        to.time = (self.samples > 0 || fresh).then(|| self.time(at));
        to.end = None;
        to.frames = if self.samples == 0 {
            0
        } else if len < self.piece {
            samples(&self.info.streams[0].params, len as u32).unwrap_or(0)
        } else {
            (len / self.piece * self.samples) as u32
        };
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        let p = &self.info.streams[0].params;
        let lead = match p.codec {
            // Each sample is the difference to the one before, from the first one on.
            Some(Codec::Other("adpcm_yamaha")) => i64::MAX,
            // Each block begins anew.
            Some(Codec::Pcm(_)) => 0,
            Some(Codec::Other("pcm_alaw" | "pcm_mulaw" | "adpcm_ms" | "adpcm_ima_wav" | "adpcm_ima_xbox" | "adpcm_ima_dk3" | "adpcm_ima_dk4" | "adpcm_ima_qt")) => 0,
            // The others adapt to the sound all the time, or their blocks reach into the next.
            _ => 1 << 14,
        };
        let to = to.max(0).saturating_sub(lead).max(0) as u64;
        let bytes = u64::from(p.bit_rate / 8);
        let n = match self.samples {
            0 => (u128::from(to) * u128::from(bytes) / u128::from(p.rate.max(1)) / u128::from(self.piece)) as u64,
            each => to / each,
        };
        // The last one at the most.
        let last = (self.to - self.from - 1) / self.piece;
        self.fresh = true;
        self.r.seek(self.from + n.min(last) * self.piece)
    }
}
