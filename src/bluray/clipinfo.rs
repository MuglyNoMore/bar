//! A clip's `.clpi` file: where in its `.m2ts` which time can be entered.

/// The places of one clip file, in packets of 192 bytes, and their times in 1/90000 s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entries {
    /// Where the clock begins that the clip goes by, and where the next one does.
    pub first: u64,
    pub end: Option<u64>,
    /// Each entry's time, which may be 512 too early, and place, in order.
    all: Vec<(u64, u64)>,
}

fn be<const N: usize>(d: &[u8], at: usize) -> Option<u64> {
    d.get(at..at.checked_add(N)?).map(|b| b.iter().fold(0, |v, b| v << 8 | u64::from(*b)))
}

impl Entries {
    /// `time`: one that lies in the clip, as a file may have several clocks one after the other.
    pub fn read(d: &[u8], time: u64) -> Option<Entries> {
        if d.get(..4)? != b"HDMV" {
            return None;
        }
        let mut entries = Entries::default();
        let sequences = be::<4>(d, 8)? as usize;
        let mut at = sequences.checked_add(6)?;
        let mut found = false;
        for _ in 0..*d.get(sequences.checked_add(5)?)? {
            let clocks = *d.get(at.checked_add(4)?)?;
            at += 6;
            for _ in 0..clocks {
                // The clock's own stream, its place, and the first and last time shown.
                let (first, from, to) = (be::<4>(d, at + 2)?, 2 * be::<4>(d, at + 6)?, 2 * be::<4>(d, at + 10)?);
                at += 14;
                if found {
                    entries.end = entries.end.or(Some(first).filter(|f| *f > entries.first));
                } else if (from..=to).contains(&time) {
                    (entries.first, found) = (first, true);
                }
            }
        }
        let map = (be::<4>(d, 16)? as usize).checked_add(6)?;
        // The first stream's: the picture, or the sound where there is none.
        if be::<4>(d, map - 6)? > 2 && *d.get(map + 1)? > 0 {
            let counts = be::<8>(d, map + 2)?;
            let (coarse, fine) = ((counts >> 18 & 0xffff) as usize, (counts & 0x3ffff) as usize);
            entries.all = Self::map(d, map.checked_add(be::<4>(d, map + 10)? as usize)?, coarse, fine)?;
        }
        let (first, end) = (entries.first, entries.end.unwrap_or(u64::MAX));
        entries.all.retain(|e| (first..end).contains(&e.1));
        Some(entries)
    }

    /// Two tables: the upper bits of times and places, each for a run of entries in the second, which has the lower ones.
    fn map(d: &[u8], at: usize, coarse: usize, fine: usize) -> Option<Vec<(u64, u64)>> {
        let lower = at.checked_add(be::<4>(d, at)? as usize)?;
        let upper = |i: usize| be::<8>(d, at.checked_add(4 + 8 * i)?);
        let mut all = Vec::new();
        for i in 0..coarse {
            let v = upper(i)?;
            let from = (v >> 46) as usize;
            let to = if i + 1 < coarse { (upper(i + 1)? >> 46) as usize } else { fine };
            // Each entry belongs to one run.
            if to.min(fine).saturating_sub(from) > fine - all.len() {
                return None;
            }
            for j in from..to.min(fine) {
                let low = be::<4>(d, lower.checked_add(4 * j)?)?;
                let time = (v >> 32 & 0x3ffe) << 19 | (low >> 17 & 0x7ff) << 9;
                all.push((time, (v & 0xfffe_0000) + (low & 0x1ffff)));
            }
        }
        Some(all)
    }

    pub fn all(&self) -> &[(u64, u64)] {
        &self.all
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A file with these clocks (place, first and last time in 1/45000 s) and entries (time in 1/90000 s, place).
    pub fn made(clocks: &[(u32, u32, u32)], entries: &[(u64, u32)]) -> Vec<u8> {
        let mut d = b"HDMV0200".to_vec();
        d.resize(40, 0);
        let put = |d: &mut Vec<u8>, at: usize, v: u32| d[at..at + 4].copy_from_slice(&v.to_be_bytes());
        let at = d.len();
        put(&mut d, 8, at as u32);
        d.extend(((8 + 14 * clocks.len()) as u32).to_be_bytes());
        d.extend([0, 1, 0, 0, 0, 0, clocks.len() as u8, 0]);
        for (place, from, to) in clocks {
            d.extend([0x10, 1]);
            [place, from, to].iter().for_each(|v| d.extend(v.to_be_bytes()));
        }
        let at = d.len();
        put(&mut d, 16, at as u32);
        // A new coarse entry whenever the upper bits of the time or the place change.
        let upper = |e: &(u64, u32)| (e.0 >> 20, e.1 >> 17);
        let (mut coarse, mut last) = (Vec::new(), None);
        for (i, e) in entries.iter().enumerate() {
            if last != Some(upper(e)) {
                coarse.push((i as u64) << 46 | (e.0 >> 19 & 0x3fff) << 32 | u64::from(e.1));
                last = Some(upper(e));
            }
        }
        d.extend(((2 + 14 + 4 + 8 * coarse.len() + 4 * entries.len()) as u32).to_be_bytes());
        d.extend([0, 1, 0, 1, 0x10, 0x11]);
        d.extend(&(1u64 << 34 | (coarse.len() as u64) << 18 | entries.len() as u64).to_be_bytes()[2..]);
        d.extend(14u32.to_be_bytes());
        d.extend((4 + 8 * coarse.len() as u32).to_be_bytes());
        coarse.iter().for_each(|c| d.extend(c.to_be_bytes()));
        for (time, place) in entries {
            d.extend(((time >> 9 & 0x7ff) << 17 | u64::from(place & 0x1ffff)).to_be_bytes()[4..].to_vec());
        }
        d
    }

    #[test]
    fn entries_are_found() {
        let times: Vec<(u64, u32)> = (0..900).map(|i| (54_000_000 + i * 45_056, 7 + i as u32 * 3000)).collect();
        let d = made(&[(0, 27_000_000, 47_000_000)], &times);
        let e = Entries::read(&d, 60_000_000).unwrap();
        assert_eq!((e.first, e.end, e.all.len()), (0, None, 900));
        for (i, (time, place)) in times.iter().enumerate() {
            // Times lose their lowest bits.
            let kept = time >> 9 << 9;
            assert_eq!(e.all[i], (kept, u64::from(*place)), "{i}");
        }
    }

    /// The same times come again where a file has a second clock.
    #[test]
    fn the_clock_the_clip_goes_by() {
        let times: Vec<(u64, u32)> = (0..40).map(|i| (54_001_664 + i % 20 * 90_112, 100 * i as u32)).collect();
        let d = made(&[(0, 27_000_000, 27_900_000), (2000, 27_000_000, 28_000_000)], &times);
        let e = Entries::read(&d, 54_500_000).unwrap();
        assert_eq!((e.first, e.end, e.all.len()), (0, Some(2000), 20));
        let e = Entries::read(&d, 55_900_000).unwrap();
        assert_eq!((e.first, e.end, e.all.len()), (2000, None, 20));
    }

    /// Runs that lie over each other would make a table of thousands of millions of entries out of a small file.
    #[test]
    fn runs_that_overlap() {
        let times: Vec<(u64, u32)> = (0..50).map(|i| (54_000_000 + i * 45_056, i as u32 * 140_000)).collect();
        let mut d = made(&[(0, 27_000_000, 47_000_000)], &times);
        assert_eq!(Entries::read(&d, 54_000_000).unwrap().all.len(), 50);
        let table = be::<4>(&d, 16).unwrap() as usize + 6 + 14 + 4;
        for i in 0..50 {
            let from = if i % 2 == 0 { 0 } else { 50u32 };
            let low = d[table + 8 * i + 2] & 0x3f;
            d[table + 8 * i..table + 8 * i + 3].copy_from_slice(&(from << 6).to_be_bytes()[1..]);
            d[table + 8 * i + 2] |= low;
        }
        assert_eq!(Entries::read(&d, 54_000_000), None);
    }

    #[test]
    fn damaged_files_end_quietly() {
        let times: Vec<(u64, u32)> = (0..50).map(|i| (54_000_000 + i * 45_056, i as u32 * 40_000)).collect();
        let d = made(&[(0, 27_000_000, 47_000_000)], &times);
        for n in 0..d.len() {
            assert!(Entries::read(&d[..n], 54_000_000).is_none_or(|e| e.all.len() <= 50), "{n}");
            for bit in 0..8 {
                let mut bad = d.clone();
                bad[n] ^= 1 << bit;
                let _ = Entries::read(&bad, 54_000_000);
            }
        }
    }
}
