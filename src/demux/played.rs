//! Files as they are played, for the tests of the lossless codecs.

use super::{decoder, open, Packet, Want};
use crate::decode::{Decoder, PcmFormat};
use crate::testing::Temp;
use anyhow::Result;

impl Temp {
    pub fn open(&self) -> Result<Played> {
        Played::open(self.path())
    }
}

pub struct Played {
    d: Decoder,
    pub fmt: PcmFormat,
    /// How many samples of each channel the file has, by what it says or shows.
    pub frames: Option<u64>,
    pub tags: Vec<(String, String)>,
    /// Where the block that `read` gave last begins, in samples.
    pub at: u64,
}

impl Played {
    pub fn open(path: &str) -> Result<Self> {
        let d = Decoder::open(path, 0)?;
        let input = open(path, Want::Tags)?;
        let fmt = d.fmt.clone();
        Ok(Played { d, fmt, frames: input.stream().length.ticks().map(|n| n as u64), tags: input.info().tags.clone(), at: 0 })
    }

    /// The next block. None at the end.
    pub fn read(&mut self) -> Option<Vec<i32>> {
        let c = self.d.next().unwrap()?;
        self.at = (c.pos * f64::from(self.fmt.rate)).round() as u64;
        assert!(!c.data.is_empty() && (self.at as f64 / f64::from(self.fmt.rate) - c.pos).abs() < 1e-9, "a block at {}", c.pos);
        Some(c.data)
    }

    /// All that is left, each block where the one before it ended.
    pub fn rest(&mut self) -> Vec<i32> {
        let (mut all, mut begin) = (Vec::new(), None);
        while let Some(b) = self.read() {
            let begin = *begin.get_or_insert(self.at);
            assert_eq!(self.at, begin + (all.len() / usize::from(self.fmt.channels)) as u64);
            all.extend(b);
        }
        all
    }

    pub fn seek(&mut self, to: usize) {
        self.d.seek(to as f64 / f64::from(self.fmt.rate)).unwrap();
    }
}

/// Where a file is damaged, by its demuxer and by its packets' decoder: in samples, each place once.
pub fn damage(path: &str) -> Vec<u64> {
    let mut input = open(path, Want::Audio).unwrap();
    let mut d = decoder(&input.stream().params).unwrap();
    let (mut p, mut out, mut all) = (Packet::default(), Vec::new(), Vec::new());
    loop {
        let more = input.read(&mut p).unwrap();
        all.extend(input.damage().into_iter().map(|t| input.stream().ticks(t) as u64));
        if !more {
            break;
        }
        out.clear();
        if d.decode(&p.data, &mut out).is_err() {
            all.push(p.time.unwrap() as u64);
        }
    }
    all.sort();
    all.dedup();
    all
}
