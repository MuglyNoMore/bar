//! True Audio (TTA1): its frames. Written from the format's published description.
//!
//! A frame is a little over a second (256/245 of one) and depends on no other. Its samples are taken in the order
//! of time, each time's channels one after the other. What each channel has is, in the order of decoding, a code
//! whose parameters follow the numbers before it ([`codes`]), a filter with eight coefficients that learns from
//! the sign of what it got wrong, and the sample before ([`filter`]). The channels are then differences to the
//! next one, and the last one lacks half of the one before it. Each frame ends with a CRC-32.
//!
//! A file has a head, a table of the frames' sizes, each with a CRC-32 of its own, and the frames: see `demux::tta`.

mod codes;
mod filter;
pub mod made;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use crate::decode::PcmFormat;
use anyhow::{bail, ensure, Context, Result};
use codes::{Bits, Rice};
use filter::Filter;

/// The most channels that are taken.
const CHANNELS: usize = 8;
/// Rows of samples that go through all steps before the next ones: they stay in the first cache.
const BLOCK: usize = 128;
/// Bytes of a file's head.
const HEAD: usize = 22;

/// The channels' speakers by their number, in the order they are stored in. A file doesn't say, and is made of WAV files:
/// these are the usual ones there, for 3, 4 and 7 channels with one below or behind.
const LAYOUTS: [&[i32]; CHANNELS] =
    [&[2], &[0, 1], &[0, 1, 3], &[0, 1, 4, 5], &[0, 1, 2, 4, 5], &[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4, 5, 8], &[0, 1, 2, 3, 4, 5, 9, 10]];

/// What a file's head says.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Header {
    channels: usize,
    bits: u32,
    rate: u32,
    /// Frames of samples in all. 0 when it isn't known.
    total: u64,
}

impl Header {
    /// `b`: the 22 bytes a file begins with. Its checksum isn't looked at, as containers may leave it out.
    fn parse(b: &[u8]) -> Result<Self> {
        let b: &[u8; HEAD] = b.first_chunk().context("truncated TTA header")?;
        ensure!(b.starts_with(b"TTA1"), "not TTA1");
        let short = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        match short(4) {
            1 => {}
            2 => bail!("TTA with a password"),
            3 => bail!("TTA with floating-point samples"),
            kind => bail!("TTA of an unknown kind ({kind})"),
        }
        let h = Self { channels: short(6).into(), bits: short(8).into(), rate: word(10), total: word(14).into() };
        ensure!((1..=CHANNELS).contains(&h.channels), "TTA with {} channels", h.channels);
        ensure!((8..=24).contains(&h.bits), "TTA with {} bits", h.bits);
        ensure!((1..=1_536_000).contains(&h.rate), "TTA at {} Hz", h.rate);
        Ok(h)
    }
    /// Samples of each channel in a frame, but for the last one.
    fn frame(&self) -> usize {
        (self.rate as u64 * 256 / 245) as usize
    }
    fn ends(&self) -> Ends {
        let all = self.frame();
        Ends { last: Some((self.total % all as u64) as usize).filter(|n| *n > 0).unwrap_or(all), all }
    }
    /// How far samples are from the top of an i32: they fill whole bytes.
    fn up(&self) -> u32 {
        32 - self.bits.next_multiple_of(8)
    }
    fn format(&self) -> PcmFormat {
        let bits = self.bits.next_multiple_of(8).max(16) as u8;
        PcmFormat { rate: self.rate, channels: self.channels as u16, bits, chmap: LAYOUTS[self.channels - 1].to_vec(), spdif: None }
    }
}

/// Which code decodes. All give the same.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Path {
    /// The fastest here. `BARFOO_TTA=plain` forces the portable code, for testing.
    fn best() -> Self {
        static BEST: std::sync::OnceLock<Path> = std::sync::OnceLock::new();
        *BEST.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            if std::env::var_os("BARFOO_TTA").is_none_or(|v| v != "plain") && x86::usable() {
                return Path::Avx2;
            }
            Path::Plain
        })
    }
}

pub struct Decoder {
    header: Header,
    /// At least 16 bits, as elsewhere.
    pub fmt: PcmFormat,
    path: Path,
    /// Frames with some bytes after them.
    data: Vec<u8>,
}

impl Decoder {
    /// From a file's head, which containers carry as the codec's configuration.
    pub fn new(config: &[u8]) -> Result<Self> {
        Ok(Self::with(Header::parse(config)?, Path::best()))
    }

    fn with(header: Header, path: Path) -> Self {
        Self { header, fmt: header.format(), path, data: Vec::new() }
    }

    /// Frames don't depend on each other: nothing needs forgetting.
    pub fn reset(&mut self) {}

    /// Appends a frame's samples, interleaved and left-justified, in the order of `fmt.chmap`. How many of each channel.
    /// After an error `out` is as it was.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let begin = out.len();
        self.lot(&[packet], self.header.ends(), out).or_else(|_| self.other(packet, out)).inspect_err(|_| out.truncate(begin))
    }

    /// How many frames `decode_many` does side by side.
    pub fn at_once(&self) -> usize {
        match self.path {
            Path::Plain => 1,
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => x86::PACKETS,
        }
    }

    /// Several frames, one after the other in `out`, which is faster than one by one. What `decode` gives for each is
    /// added to `done`.
    pub fn decode_many(&mut self, packets: &[&[u8]], out: &mut Vec<i32>, done: &mut Vec<Result<usize>>) {
        for lot in packets.chunks(self.at_once()) {
            if lot.len() > 1 {
                if let Ok(rows) = self.lot(lot, self.header.ends(), out) {
                    done.extend(lot.iter().map(|_| Ok(rows)));
                    continue;
                }
            }
            for packet in lot {
                done.push(self.decode(packet, out));
            }
        }
    }

    /// How many bytes the frame has that `data` begins with, if all of it is there and whole. `rows`: samples of each channel.
    /// Frames follow each other without a gap, so this finds the next one where a file's table is damaged.
    pub fn size(&mut self, data: &[u8], rows: usize) -> Option<usize> {
        self.data.clear();
        self.data.extend_from_slice(data);
        self.data.resize(data.len() + 8, 0);
        let mut bits = Bits { data: &self.data, at: 0, end: data.len() * 8 };
        let mut rice = [Rice::NEW; CHANNELS];
        for _ in 0..rows {
            for rice in &mut rice[..self.header.channels] {
                rice.number(&mut bits).ok()?;
            }
        }
        let (coded, sum) = data.split_at_checked(bits.at.div_ceil(8))?;
        (sum.first_chunk() == Some(&crc32fast::hash(coded).to_le_bytes())).then_some(coded.len() + 4)
    }

    /// Copies frames into `data`, with enough after them for a block of the longest codes that are read without looking. Where
    /// their codes begin and end there, in bits.
    fn copy(&mut self, packets: &[&[u8]]) -> Result<[(usize, usize); 8]> {
        self.data.clear();
        let mut places = [(0, 0); 8];
        for (p, place) in packets.iter().zip(&mut places) {
            let (coded, sum) = p.split_last_chunk().context("truncated TTA frame")?;
            ensure!(crc32fast::hash(coded) == u32::from_le_bytes(*sum), "damaged TTA frame");
            *place = (self.data.len() * 8, (self.data.len() + coded.len()) * 8);
            self.data.extend_from_slice(coded);
        }
        self.data.resize(self.data.len() + self.header.channels * BLOCK * codes::LONGEST as usize / 8 + 24, 0);
        Ok(places)
    }

    /// Frames of the same length: that length.
    fn lot(&mut self, packets: &[&[u8]], ends: Ends, out: &mut Vec<i32>) -> Result<usize> {
        let places = &self.copy(packets)?[..packets.len()];
        let h = &self.header;
        // A sample has a bit at least. Only a single frame may end before `all`.
        let mut room = ends.all;
        for (at, end) in places {
            let most = (end - at) / h.channels;
            ensure!(most >= if packets.len() == 1 { ends.last } else { ends.all }, "truncated TTA frame");
            room = room.min(most + BLOCK);
        }
        let begin = out.len();
        out.reserve(room * h.channels * packets.len());
        let done = match self.path {
            Path::Plain => self.plain(places[0], ends, out),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the processor has what it takes, and there is room.
            Path::Avx2 => unsafe { x86::decode(h, ends, &self.data, places, out) },
        };
        if done.is_err() {
            out.truncate(begin);
        }
        done
    }

    /// A frame of some other length, that ends where its data does. Containers may only know about how long a stream is, and
    /// then its last frame is one. (A few samples of silence at its end may be missed, if they are in its last byte.)
    fn other(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let (at, end) = self.copy(&[packet])?[0];
        let h = self.header;
        let (begin, n) = (out.len(), h.channels);
        let mut bits = Bits { data: &self.data, at, end };
        let mut rice = [Rice::NEW; CHANNELS];
        while bits.end - bits.at >= 8 || bits.rest()? != 0 {
            ensure!(out.len() - begin < h.frame() * n, "TTA frame with more than its samples");
            for rice in &mut rice[..n] {
                out.push(codes::unfold(rice.number(&mut bits)?));
            }
            ensure!(bits.at <= bits.end, "truncated TTA frame");
        }
        let block = &mut out[begin..];
        ensure!(!block.is_empty(), "empty TTA frame");
        for c in 0..n {
            Filter::new().run(h.bits, &mut block[c..], n);
        }
        filter::apart(block, n, h.up());
        Ok(block.len() / n)
    }

    fn plain(&self, (at, end): (usize, usize), ends: Ends, out: &mut Vec<i32>) -> Result<usize> {
        let bits = Bits { data: &self.data, at, end };
        match self.header.channels {
            // (Said here once more, so that they are constants.)
            1 => one(Header { channels: 1, ..self.header }, ends, bits, out),
            2 => one(Header { channels: 2, ..self.header }, ends, bits, out),
            _ => one(self.header, ends, bits, out),
        }
    }
}

/// Where a frame may end.
#[derive(Clone, Copy)]
struct Ends {
    /// Here if its data does, as that of a stream's last one.
    last: usize,
    /// Else here.
    all: usize,
}

impl Ends {
    /// How many rows of samples come next, after `row`: up to a block, but not past where the last frame may end. 0 where this
    /// one does.
    #[inline(always)]
    fn next(self, row: usize, bits: &Bits) -> Result<usize> {
        ensure!(bits.at <= bits.end, "truncated TTA frame");
        // Fewer than eight bits are left over at the end.
        if row == self.last && bits.end - bits.at < 8 {
            return Ok(0);
        }
        Ok((if row < self.last { self.last } else { self.all } - row).min(BLOCK))
    }
}

#[inline(always)]
fn one(h: Header, ends: Ends, mut bits: Bits, out: &mut Vec<i32>) -> Result<usize> {
    let n = h.channels;
    let mut rice = [Rice::NEW; CHANNELS];
    let mut filters = [Filter::new(); CHANNELS];
    let mut row = 0;
    loop {
        let rows = ends.next(row, &bits)?;
        if rows == 0 {
            return Ok(row);
        }
        let begin = out.len();
        out.resize(begin + rows * n, 0);
        let block = &mut out[begin..];
        for frame in block.chunks_exact_mut(n) {
            for (v, rice) in frame.chunks_mut(2).zip(rice.as_chunks_mut::<2>().0) {
                match v {
                    [v, w] => {
                        let [a, b] = codes::two(rice, &mut bits)?;
                        (*v, *w) = (codes::unfold(a), codes::unfold(b));
                    }
                    [v] => *v = codes::unfold(rice[0].number(&mut bits)?),
                    _ => {}
                }
            }
        }
        for (c, f) in filters[..n].iter_mut().enumerate() {
            f.run(h.bits, &mut block[c..], n);
        }
        filter::apart(block, n, h.up());
        row += rows;
    }
}
