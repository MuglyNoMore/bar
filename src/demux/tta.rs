//! TTA, and what it shares with Monkey's Audio: a table of packets.

use super::names::{self, Tags};
use super::{Codec, Demux, Info, Length, Packet, Params, Reader, Stream, Want};
use crate::tta::Decoder;
use anyhow::{bail, Result};

/// More packets than this no file has: it is damaged, and the list would be large.
pub(super) const MOST: u32 = 1 << 20;

/// Where a packet is in the file.
pub(super) struct Place {
    pub at: u64,
    pub len: u32,
    /// What its decoder is told of it: these bytes go before those of the file.
    pub head: Vec<u8>,
}

/// What a file says of its packets.
pub(super) struct List {
    pub places: Vec<Place>,
    /// Samples in each but the last one, and in all.
    pub frame: u32,
    pub total: u64,
    /// Where the sound ends in the file.
    pub end: u64,
}

/// A stream whose packets are listed at the start of its file, all but the last one with the same number of samples.
pub(super) struct Listed {
    r: Reader,
    places: Vec<Place>,
    frame: u32,
    /// Samples there are by the file's header.
    total: i64,
    next: usize,
    damage: Vec<i64>,
    info: Info,
}

impl Listed {
    pub fn open(r: Reader, params: Params, list: List, want: Want, tags: Tags) -> Result<Self> {
        let List { mut places, frame, total, end } = list;
        let all = places.len();
        // The last one may be cut short: something can still be made of it.
        while places.pop_if(|p| p.at >= end || p.len == 0).is_some() {}
        if let Some(p) = places.last_mut() {
            p.len = p.len.min((end - p.at).min(u32::MAX.into()) as u32);
        }
        if places.is_empty() || frame == 0 || total == 0 {
            bail!("no sound in it");
        }
        let there = (places.len() as u64 * u64::from(frame)).min(total) as i64;
        let total = total.min(all as u64 * u64::from(frame)).min(i64::MAX as u64) as i64;
        let length = if total - there > total / 16 { Length::Estimated(there) } else { Length::Exact(total) };
        let stream = Stream { clock: params.rate, length, default: true, tags: Vec::new(), params };
        let tags = if want > Want::Audio { tags } else { Tags::default() };
        let info = Info { streams: vec![stream], tags: tags.fields, pictures: tags.pictures, picture_count: tags.picture_count };
        Ok(Listed { r, places, frame, total, next: 0, damage: Vec::new(), info })
    }
}

impl Demux for Listed {
    fn info(&self) -> &Info {
        &self.info
    }

    fn read(&mut self, to: &mut Packet) -> Result<bool> {
        let time = self.next as i64 * i64::from(self.frame);
        let Some(p) = self.places.get(self.next) else {
            // Frames are missing at the end.
            if self.next == self.places.len() && time < self.total {
                self.damage.push(time);
                self.next += 1;
            }
            return Ok(false);
        };
        self.next += 1;
        self.r.seek(p.at)?;
        to.data.clear();
        to.data.extend_from_slice(&p.head);
        self.r.append(&mut to.data, p.len as usize)?;
        (to.time, to.frames, to.end) = (Some(time), (self.total - time).min(self.frame.into()) as u32, None);
        Ok(true)
    }

    fn seek(&mut self, to: i64) -> Result<()> {
        // Every packet can be decoded by itself.
        self.next = ((to.max(0) / i64::from(self.frame)) as usize).min(self.places.len() - 1);
        Ok(())
    }

    fn cut(&self) -> Option<i64> {
        matches!(self.info.streams[0].length, Length::Estimated(_)).then_some(self.total)
    }

    fn damage(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.damage)
    }
}

/// Whether these bytes end with their checksum, as the head, the table and each frame do.
fn whole(b: &[u8]) -> bool {
    b.split_last_chunk().is_some_and(|(b, sum)| crc32fast::hash(b) == u32::from_le_bytes(*sum))
}

/// Finds frames where the table is damaged.
struct Walk<'a> {
    r: &'a mut Reader,
    d: Decoder,
    /// Enough bytes for nearly all frames. Others are looked at up to 16 times this.
    usual: u64,
    end: u64,
    data: Vec<u8>,
}

impl Walk<'_> {
    fn load(&mut self, at: u64, n: u64) -> Result<()> {
        self.data.clear();
        self.r.seek(at)?;
        self.r.append(&mut self.data, n.min(self.end.saturating_sub(at)) as usize)?;
        Ok(())
    }

    /// How long the frame at `at` is, if there is one and it is whole. Its checksum tells whether the table is right about it; else it is
    /// read to its end.
    fn length(&mut self, at: u64, said: u64, rows: u32) -> Result<Option<u64>> {
        let most = (16 * self.usual).min(self.end.saturating_sub(at));
        if (5..=most).contains(&said) {
            self.load(at, said)?;
            if whole(&self.data) {
                return Ok(Some(said));
            }
        }
        let mut room = self.usual;
        loop {
            self.load(at, room)?;
            match self.d.size(&self.data, rows as usize) {
                None if room < most => room *= 2,
                n => return Ok(n.map(|n| n as u64)),
            }
        }
    }

    /// The lengths of all frames from `at` on, instead of those in the table. For one that is damaged itself it helps if the next one is
    /// where the table says, or as far before the end as the table has bytes behind it. Else there is no way on, and what is left is missing.
    fn all(&mut self, mut at: u64, table: &[u32], frame: u32, total: u32) -> Result<Vec<u32>> {
        let mut found = Vec::with_capacity(table.len());
        let mut behind: u64 = table.iter().map(|n| u64::from(*n)).sum();
        let rows = |i: usize| frame.min(total - i as u32 * frame);
        for (i, said) in table.iter().map(|n| u64::from(*n)).enumerate() {
            behind -= said;
            let mut len = self.length(at, said, rows(i))?;
            if let (None, Some(next)) = (len, table.get(i + 1)) {
                for place in [at + said, self.end.saturating_sub(behind)] {
                    if len.is_none() && place > at && self.length(place, (*next).into(), rows(i + 1))?.is_some() {
                        len = Some(place - at);
                    }
                }
            } else if len.is_none() {
                len = Some(self.end.saturating_sub(at));
            }
            let Some(len) = len else { break };
            found.push(len.min(u32::MAX.into()) as u32);
            at += len;
        }
        Ok(found)
    }
}

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let mut tags = names::id3v2(&mut r, want)?;
    let head: [u8; 22] = r.array()?;
    let word = |i: usize| u16::from_le_bytes([head[i], head[i + 1]]);
    let long = |i: usize| u32::from_le_bytes([head[i], head[i + 1], head[i + 2], head[i + 3]]);
    if &head[..4] != b"TTA1" {
        bail!("not a TTA file of the first version");
    }
    match word(4) {
        1 => {}
        2 => bail!("protected by a password"),
        n => bail!("TTA of kind {n}"),
    }
    let (channels, bits, rate, total) = (word(6), word(8), long(10), long(14));
    if channels == 0 || channels > 64 || !(1..=32).contains(&bits) || !(8..=1_536_000).contains(&rate) {
        bail!("{channels} channels of {bits} bits at {rate} Hz");
    }
    // 1.04 seconds and a bit.
    let frame = (u64::from(rate) * 256 / 245) as u32;
    let count = total.div_ceil(frame);
    // With other channels or bits than there are it would be noise.
    if count > MOST || !whole(&head) {
        bail!("a damaged TTA header");
    }
    let table = r.bytes(4 * u64::from(count) + 4)?;
    let mut at = r.at();
    let b = names::behind(&mut r, at, want)?;
    let mut sizes: Vec<u32> = table[..table.len() - 4].as_chunks().0.iter().map(|n| u32::from_le_bytes(*n)).collect();
    // If they fill the file, only their checksum is damaged.
    if !whole(&table) && at + sizes.iter().map(|n| u64::from(*n)).sum::<u64>() != b.end {
        let usual = u64::from(frame) * u64::from(channels) * 4 + 64;
        sizes = Walk { r: &mut r, d: Decoder::new(&head)?, usual, end: b.end, data: Vec::new() }.all(at, &sizes, frame, total)?;
    }
    // Those that weren't found are behind the end.
    sizes.resize(count as usize, 0);
    let places = sizes.into_iter().map(|len| {
        let place = Place { at, len, head: Vec::new() };
        at = at.saturating_add(len.into());
        place
    });
    let places = places.collect();
    let mut own = b.ape.unwrap_or_default();
    own.add(std::mem::take(&mut tags));
    own.add(b.id3v1.unwrap_or_default());
    let params = Params { codec: Some(Codec::Tta), rate, channels, bits: bits as u8, extra: head.to_vec(), ..Default::default() };
    Ok(Box::new(Listed::open(r, params, List { places, frame, total: total.into(), end: b.end }, want, own)?))
}
