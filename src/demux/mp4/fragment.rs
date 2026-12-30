//! Fragmented files: `moov` describes the streams, and the samples' tables follow in pieces, a `moof` ahead of each part of the
//! data (ISO 14496-12, 8.8).

use super::table::Run;
use super::{atoms, Atom, Reader};
use anyhow::Result;

/// What a track's samples have in common, from `trex`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Common {
    pub track: u32,
    pub ticks: u32,
    pub size: u32,
}

/// More than any table needs: what is larger is damage.
const LONGEST: u64 = 64 << 20;

impl Common {
    /// Of the atom's contents, version and flags included.
    pub fn parse(d: &[u8]) -> Option<Common> {
        let word = |n: usize| d.get(n * 4..)?.first_chunk().map(|b| u32::from_be_bytes(*b));
        Some(Common { track: word(1)?, ticks: word(3)?, size: word(4)? })
    }
}

/// The runs of one `moof`: `give` gets the track, the time and the samples of each. Without a time it goes on where the track's
/// last one ended.
pub fn moof(r: &mut Reader, a: Atom, common: &[Common], mut give: impl FnMut(u32, Option<i64>, Run)) -> Result<()> {
    let start = a.start;
    // Where data goes on that isn't said to begin anywhere.
    let mut follow = start;
    let mut at = a.at;
    while let Some(traf) = atoms(r, &mut at, a.end)? {
        if &traf.kind != b"traf" {
            continue;
        }
        let (mut all, mut base, mut time, mut first) = (Common::default(), start, None, true);
        let mut at = traf.at;
        while let Some(b) = atoms(r, &mut at, traf.end)? {
            if !matches!(&b.kind, b"tfhd" | b"tfdt" | b"trun") || b.end - b.at > LONGEST {
                continue;
            }
            r.seek(b.at)?;
            let d = r.bytes(b.end - b.at)?;
            let mut words = Words(&d);
            let flags = words.next().unwrap_or(0);
            match &b.kind {
                b"tfhd" => {
                    let track = words.next().unwrap_or(0);
                    all = common.iter().find(|c| c.track == track).copied().unwrap_or(Common { track, ..Default::default() });
                    base = match flags {
                        f if f & 1 != 0 => words.long().unwrap_or(0),
                        f if f & 0x2_0000 != 0 => start,
                        _ => follow,
                    };
                    if flags & 2 != 0 {
                        words.next();
                    }
                    if flags & 8 != 0 {
                        all.ticks = words.next().unwrap_or(0);
                    }
                    if flags & 0x10 != 0 {
                        all.size = words.next().unwrap_or(0);
                    }
                }
                b"tfdt" => time = if flags >> 24 == 1 { words.long().map(|t| t.min(i64::MAX as u64) as i64) } else { words.next().map(i64::from) },
                _ => {
                    let count = words.next().unwrap_or(0);
                    let from = if flags & 1 != 0 { words.next().map(|o| base.saturating_add_signed((o as i32).into())) } else { None };
                    if flags & 4 != 0 {
                        words.next();
                    }
                    let has = |bit: u32| flags & bit != 0;
                    let each = 4 * (flags >> 8 & 15).count_ones() as usize;
                    let entries = words.0;
                    let mut run = Run {
                        at: from.unwrap_or(if first { base } else { follow }),
                        time: 0,
                        count: if each > 0 { count.min((entries.len() / each) as u32) } else { count },
                        ticks: all.ticks,
                        size: all.size,
                        each,
                        ticks_at: has(0x100).then_some(0),
                        size_at: has(0x200).then_some(if has(0x100) { 4 } else { 0 }),
                        entries: Vec::new(),
                    };
                    if run.size_at.is_none() {
                        // No more than the file has room for.
                        run.count = run.count.min(r.len().saturating_sub(run.at).checked_div(run.size.into()).unwrap_or(0).min(u32::MAX.into()) as u32);
                    }
                    if run.ticks_at.is_some() || run.size_at.is_some() {
                        run.entries = entries[..run.count as usize * each].to_vec();
                    } else {
                        run.each = 0;
                    }
                    first = false;
                    follow = run.at.saturating_add(run.bytes());
                    let next = time.map(|t| t.saturating_add(run.ticks()));
                    if run.count > 0 {
                        give(all.track, time, run);
                    }
                    time = next;
                }
            }
        }
    }
    Ok(())
}

struct Words<'a>(&'a [u8]);

impl Words<'_> {
    fn next(&mut self) -> Option<u32> {
        let (word, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(u32::from_be_bytes(*word))
    }

    fn long(&mut self) -> Option<u64> {
        Some(u64::from(self.next()?) << 32 | u64::from(self.next()?))
    }
}
