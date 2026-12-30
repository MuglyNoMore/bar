//! What a clip's transport stream has under one PID: packets of 192 bytes put together to PES packets, and those cut into
//! the units that a decoder or a receiver takes one at a time.

use crate::demux::ts::Header;
use std::collections::VecDeque;

/// libbluray's coding types, as the disc's tables have them.
pub const PCM: u8 = 0x80;
pub const AC3: u8 = 0x81;
pub const DTS: u8 = 0x82;
pub const TRUEHD: u8 = 0x83;
pub const EAC3: u8 = 0x84;
pub const DTS_HRA: u8 = 0x85;
pub const DTS_MA: u8 = 0x86;

/// Stamps are in 1/90000 s.
pub const CLOCK: f64 = 90_000.0;

fn be16(d: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(*d.get(at)?) << 8 | usize::from(*d.get(at + 1)?))
}

/// A unit of sound as it is stored.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cut {
    pub data: Vec<u8>,
    /// Its time, when it is the first that begins in a PES packet.
    pub stamp: Option<i64>,
    /// How long it is in 1/90000 s, where its header says.
    pub lasts: Option<f64>,
}

/// The number of samples and the rate of a PCM packet, by its header.
fn pcm_length(d: &[u8]) -> Option<f64> {
    let (kind, _, samples) = super::lpcm::read(d)?;
    Some(super::lpcm::frames(&kind, samples) as f64 / f64::from(kind.rate) * CLOCK)
}

/// The size of the AC-3 or E-AC-3 frame at the start, its length, and whether it adds to the one before.
fn ac3(d: &[u8]) -> Option<(usize, f64, bool)> {
    if d.len() < 6 || d[..2] != [0x0b, 0x77] {
        return None;
    }
    let rate = [48_000usize, 44_100, 32_000, 0][usize::from(d[4] >> 6)];
    if d[5] >> 3 <= 10 {
        let kbps = *[32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640].get(usize::from(d[4] & 63) / 2)?;
        if rate == 0 {
            return None;
        }
        let words = kbps * 96_000 / rate + usize::from(rate == 44_100 && d[4] & 1 != 0);
        return Some((2 * words, 1536.0 / rate as f64 * CLOCK, false));
    }
    let (rate, blocks) = if rate == 0 {
        ([24_000, 22_050, 16_000, 0][usize::from(d[4] >> 4 & 3)], 6)
    } else {
        (rate, [1, 2, 3, 6][usize::from(d[4] >> 4 & 3)])
    };
    (rate > 0).then(|| (2 * ((usize::from(d[2] & 7) << 8 | usize::from(d[3])) + 1), (256 * blocks) as f64 / rate as f64 * CLOCK, d[2] >> 6 == 1))
}

const DTS_RATES: [u32; 16] = [0, 8000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 96_000, 192_000];
const DTS_CORE: [u8; 4] = [0x7f, 0xfe, 0x80, 0x01];
const DTS_MORE: [u8; 4] = [0x64, 0x58, 0x20, 0x25];

/// What may come as several parts, in PES packets of their own.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Whole,
    /// Others may follow that add to it.
    First,
    More,
}

/// The size of a DTS core frame and what follows it, and its length if there is a core. Some discs have what follows in a PES
/// packet of its own.
fn dts(d: &[u8]) -> Option<(usize, Option<f64>, Part)> {
    let (mut size, mut lasts, mut part) = (0, None, Part::More);
    if d.starts_with(&DTS_CORE) {
        let samples = (be16(d, 4)? >> 2 & 127) + 1;
        size = (usize::from(*d.get(7)?) >> 4 | usize::from(d[6]) << 4 | usize::from(d[5] & 3) << 12) + 1;
        let rate = DTS_RATES[usize::from(*d.get(8)? >> 2 & 15)];
        lasts = (rate > 0).then(|| (samples * 32) as f64 / f64::from(rate) * CLOCK);
        // The next part begins at a multiple of four.
        let next = size.next_multiple_of(4);
        part = Part::First;
        if d.get(next..).is_some_and(|d| d.starts_with(&DTS_MORE)) {
            (size, part) = (next, Part::Whole);
        } else if (size..next + 4).contains(&d.len()) {
            size = next.min(d.len());
        }
    } else if !d.starts_with(&DTS_MORE) {
        return None;
    }
    while let Some(d) = d.get(size..).filter(|d| d.len() >= 10 && d.starts_with(&DTS_MORE)) {
        let v = d[5..10].iter().fold(0u64, |v, b| v << 8 | u64::from(*b));
        // Two bits, then whether the sizes are of 8 and 16 bits or of 12 and 20.
        let its = if v >> 37 & 1 == 0 { v >> 13 & 0xffff } else { v >> 5 & 0xf_ffff } + 1;
        size += its as usize;
    }
    (size > 8).then_some((size, lasts, part))
}

/// The size of a TrueHD unit.
fn truehd(d: &[u8]) -> Option<usize> {
    let size = 2 * (be16(d, 0)? & 0xfff);
    (size >= 4).then_some(size)
}

pub fn has_sync(unit: &[u8]) -> bool {
    unit.get(4..8).is_some_and(|s| s == [0xf8, 0x72, 0x6f, 0xba])
}

/// What a clip's first PES packet holds, whatever the tables say. `coding` where it could be anything.
fn told(unit: &[u8], coding: u8) -> u8 {
    if unit.starts_with(&DTS_CORE) || unit.starts_with(&DTS_MORE) {
        if matches!(coding, DTS | DTS_HRA | DTS_MA) { coding } else { DTS_MA }
    } else if has_sync(unit) {
        TRUEHD
    } else if super::lpcm::read(unit).is_some() {
        PCM
    } else if coding != TRUEHD && ac3(unit).is_some() {
        if coding == EAC3 || unit[5] >> 3 > 10 { EAC3 } else { AC3 }
    } else {
        coding
    }
}

/// No PES packet of sound is as long.
const ENDLESS: usize = 1 << 20;

/// Cuts PES packets into units.
#[derive(Default)]
struct Cutter {
    /// What is left of the packet before: a unit's beginning.
    rest: Vec<u8>,
    /// A frame that others may still add to.
    held: Option<Cut>,
}

/// No unit is as long: what is left of data that can't be cut is thrown away.
const LONGEST: usize = 64 << 10;

impl Cutter {
    fn push(&mut self, data: &[u8], mut stamp: Option<i64>, coding: u8, out: &mut VecDeque<Cut>) {
        if coding == PCM {
            out.extend(pcm_length(data).map(|lasts| Cut { data: data.to_vec(), stamp, lasts: Some(lasts) }));
            return;
        }
        let new = self.rest.len();
        let mut all = std::mem::take(&mut self.rest);
        all.extend_from_slice(data);
        let mut at = 0;
        while at < all.len() {
            let d = &all[at..];
            let kind = match coding {
                TRUEHD => truehd(d).map(|size| (size, Some(CLOCK / 1200.0), Part::Whole)),
                DTS | DTS_HRA | DTS_MA => dts(d),
                _ => ac3(d).map(|(size, lasts, adds)| (size, Some(lasts), if coding != EAC3 { Part::Whole } else if adds { Part::More } else { Part::First })),
            };
            let Some((size, lasts, part)) = kind else {
                // Too little to tell, or not a unit: then from the next that is one.
                if d.len() < 10 {
                    break;
                }
                at += match coding {
                    TRUEHD => (1..d.len() - 7).find(|&i| has_sync(&d[i..])),
                    DTS | DTS_HRA | DTS_MA => [DTS_CORE, DTS_MORE].iter().find_map(|sync| (1..d.len() - 3).find(|&i| d[i..].starts_with(sync))),
                    _ => (1..d.len() - 1).find(|&i| d[i..].starts_with(&[0x0b, 0x77])),
                }
                .unwrap_or(d.len());
                continue;
            };
            if size > d.len() {
                break;
            }
            let cut = Cut { data: d[..size].to_vec(), stamp: if at >= new { stamp.take() } else { None }, lasts };
            at += size;
            match self.held.take() {
                Some(mut held) if part == Part::More => {
                    if coding == EAC3 {
                        held.data.extend(cut.data);
                        self.held = Some(held);
                    } else {
                        held.data.resize(held.data.len().next_multiple_of(4), 0);
                        held.data.extend(cut.data);
                        out.push_back(held);
                    }
                }
                held => {
                    out.extend(held);
                    if part == Part::First || part == Part::More && coding == EAC3 {
                        self.held = Some(cut);
                    } else {
                        out.push_back(cut);
                    }
                }
            }
        }
        if all.len() - at.min(all.len()) < LONGEST {
            self.rest = all.split_off(at.min(all.len()));
        }
    }

    /// Nothing more follows what came so far.
    fn flush(&mut self, out: &mut VecDeque<Cut>) {
        self.rest.clear();
        out.extend(self.held.take());
    }
}

/// Puts one PID's PES packets together.
pub struct Units {
    pub pid: u16,
    /// By the clip's tables until the first packet has told.
    pub coding: u8,
    told: bool,
    /// The PES packet being read, and how much of it is still to come.
    data: Vec<u8>,
    stamp: Option<i64>,
    left: Option<usize>,
    counter: Option<u8>,
    cutter: Cutter,
    /// Something was lost on the way.
    pub lost: bool,
}

/// AC-3 beside TrueHD, under the same PID.
const CORE: u8 = 0x76;

impl Units {
    pub fn new(pid: u16, coding: u8) -> Self {
        Units { pid, coding, told: false, data: Vec::new(), stamp: None, left: None, counter: None, cutter: Cutter::default(), lost: false }
    }

    /// Takes the stream's next packet, and adds the units that it completes to `out`.
    pub fn push(&mut self, packet: &[u8; 192], out: &mut VecDeque<Cut>) {
        let Some((begins, whole, payload)) = self.payload(packet) else { return };
        if !whole {
            self.cut_off(out);
        }
        if begins {
            self.end(out);
            let Some(Header { len: head, stamp, kind }) = Header::parse(payload) else {
                self.lost = true;
                return;
            };
            if self.coding == TRUEHD && (kind == Some(CORE) || kind.is_none() && ac3(&payload[head..]).is_some() && !has_sync(&payload[head..])) {
                return;
            }
            let length = be16(payload, 4).unwrap_or(0);
            // 0: up to the next.
            self.left = Some(if length == 0 { usize::MAX } else { (length + 6).saturating_sub(head) });
            self.stamp = stamp;
            self.add(&payload[head..], out);
        } else if self.left.is_some() {
            self.add(payload, out);
        }
    }

    /// What a packet has for this stream, whether a PES packet begins there, and whether none is missing before.
    fn payload<'a>(&mut self, packet: &'a [u8; 192]) -> Option<(bool, bool, &'a [u8])> {
        let ts = &packet[4..];
        if ts[0] != 0x47 || be16(ts, 1)? & 0x1fff != usize::from(self.pid) || ts[3] & 0x10 == 0 {
            return None;
        }
        let from = if ts[3] & 0x20 != 0 { 5 + usize::from(ts[4]) } else { 4 };
        let counter = ts[3] & 15;
        let whole = match self.counter.replace(counter) {
            // The same packet again.
            Some(last) if last == counter => return None,
            Some(last) => last + 1 & 15 == counter,
            None => true,
        };
        Some((ts[1] & 0x40 != 0, whole, ts.get(from..)?))
    }

    /// Packets are missing: nothing goes on over them, but what came is given.
    pub fn cut_off(&mut self, out: &mut VecDeque<Cut>) {
        self.finish(out);
        self.lost = true;
    }

    fn add(&mut self, data: &[u8], out: &mut VecDeque<Cut>) {
        let Some(left) = &mut self.left else { return };
        let n = data.len().min(*left);
        *left -= n;
        self.data.extend_from_slice(&data[..n]);
        // Without a length and an end it is none.
        self.lost |= self.data.len() > ENDLESS;
        if *left == 0 || self.data.len() > ENDLESS {
            self.end(out);
        }
    }

    /// The PES packet is complete.
    fn end(&mut self, out: &mut VecDeque<Cut>) {
        if let Some(left) = self.left.take() {
            // One that is too short can only be cut where its units say how long they are.
            self.lost |= left > 0 && left < 1 << 17;
            if !std::mem::replace(&mut self.told, true) {
                self.coding = told(&self.data, self.coding);
            }
            self.cutter.push(&self.data, self.stamp.take(), self.coding, out);
        }
        self.data.clear();
    }

    /// The stream is over.
    pub fn finish(&mut self, out: &mut VecDeque<Cut>) {
        self.end(out);
        self.cutter.flush(out);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A PES packet in packets of 192 bytes, with one of the picture's before each.
    pub fn packed(pid: u16, coding: u8, counter: &mut u8, stamp: i64, data: &[u8]) -> Vec<u8> {
        let kind = match coding {
            TRUEHD => 0x72,
            AC3 => 0x71,
            _ => 0x70,
        };
        let mut pes = vec![0, 0, 1, 0xfd];
        pes.extend(((data.len() + 11) as u16).to_be_bytes());
        pes.extend([0x81, 0x81, 8, 0x21 | (stamp >> 29) as u8 & 14, (stamp >> 22) as u8, (stamp >> 14) as u8 | 1, (stamp >> 7) as u8, (stamp << 1) as u8 | 1, 1, 0x81, kind]);
        pes.extend_from_slice(data);
        let mut out = Vec::new();
        for (i, part) in pes.chunks(184).enumerate() {
            out.extend([0, 0, 0, 0, 0x47, 0x10, 0x11, 0x10]);
            out.extend([0x5a; 184]);
            let begins = if i == 0 { 0x40 } else { 0 };
            out.extend([0, 0, 0, 0, 0x47, begins | (pid >> 8) as u8, pid as u8]);
            let spare = 184 - part.len();
            out.push(if spare > 0 { 0x30 } else { 0x10 } | *counter);
            *counter = *counter + 1 & 15;
            if spare > 0 {
                out.push(spare as u8 - 1);
                if spare > 1 {
                    out.push(0);
                    out.extend(vec![0xff; spare - 2]);
                }
            }
            out.extend_from_slice(part);
        }
        out
    }

    fn units(ts: &[u8], pid: u16, coding: u8) -> (Vec<Cut>, bool) {
        let (mut u, mut out) = (Units::new(pid, coding), VecDeque::new());
        ts.as_chunks::<192>().0.iter().for_each(|p| u.push(p, &mut out));
        u.finish(&mut out);
        (out.into(), u.lost)
    }

    /// TrueHD units of these sizes, a sync in the first.
    fn made(sizes: &[usize]) -> Vec<Vec<u8>> {
        sizes.iter().enumerate().map(|(i, size)| {
            let mut unit = vec![i as u8 + 1; *size];
            unit[..2].copy_from_slice(&((size / 2) as u16).to_be_bytes());
            if i % 16 == 0 {
                unit[4..8].copy_from_slice(&[0xf8, 0x72, 0x6f, 0xba]);
            }
            unit
        }).collect()
    }

    #[test]
    fn truehd_beside_its_core() {
        let all = made(&[400, 30, 180, 184, 1200, 12, 600, 90, 90, 90]);
        let (mut ts, mut counter) = (Vec::new(), 0);
        let stamps = [0x1_2345_6789, 0x1_2345_6789 + 375];
        for (part, stamp) in all.chunks(5).zip(stamps) {
            ts.extend(packed(0x1100, TRUEHD, &mut counter, stamp, &part.concat()));
            // The core has a kind of its own.
            let mut core = packed(0x1100, 0x76, &mut counter, stamp, &[0x0b, 0x77, 0, 0, 0x1e, 0x40, 0, 0]);
            let at = core.windows(3).position(|w| w == [1, 0x81, 0x70]).unwrap();
            core[at + 2] = 0x76;
            ts.extend(core);
        }
        let (got, lost) = units(&ts, 0x1100, TRUEHD);
        assert!(!lost);
        assert_eq!(got.iter().map(|c| &c.data).collect::<Vec<_>>(), all.iter().collect::<Vec<_>>());
        let want = |i: usize| (i % 5 == 0).then(|| stamps[i / 5]);
        assert!(got.iter().enumerate().all(|(i, c)| c.stamp == want(i) && c.lasts == Some(75.0)));
        assert!(units(&ts, 0x1101, TRUEHD).0.is_empty());
    }

    /// A unit may go on in the next PES packet, whose stamp is that of the first which begins there.
    #[test]
    fn units_across_packets() {
        let all = made(&[400, 300, 500, 600]);
        let bytes = all.concat();
        let mut counter = 7;
        let mut ts = packed(0x1100, TRUEHD, &mut counter, 9000, &bytes[..550]);
        ts.extend(packed(0x1100, TRUEHD, &mut counter, 9150, &bytes[550..]));
        let got = units(&ts, 0x1100, TRUEHD).0;
        assert_eq!(got.iter().map(|c| c.stamp).collect::<Vec<_>>(), [Some(9000), None, Some(9150), None]);
        assert!(got.iter().zip(&all).all(|(c, u)| c.data == *u));
    }

    /// With a packet missing its unit is lost, and what follows is whole again.
    #[test]
    fn missing_packets_are_told() {
        let all = made(&[400; 40]);
        let (mut ts, mut counter) = (Vec::new(), 0);
        for (i, part) in all.chunks(4).enumerate() {
            ts.extend(packed(0x1100, TRUEHD, &mut counter, i as i64 * 300, &part.concat()));
        }
        ts.drain(192 * 25..192 * 26);
        let (got, lost) = units(&ts, 0x1100, TRUEHD);
        assert!(lost && got.len() < 40 && got.iter().all(|c| all.contains(&c.data)));
        // The same packet twice isn't damage.
        let mut twice = packed(0x1100, TRUEHD, &mut 0, 0, &all[0]);
        let again: Vec<u8> = twice[192..384].to_vec();
        twice.splice(384..384, again);
        assert_eq!(units(&twice, 0x1100, TRUEHD), (vec![Cut { data: all[0].clone(), stamp: Some(0), lasts: Some(75.0) }], false));
    }

    #[test]
    fn dts_frames() {
        let packets = crate::dts::made::for_a_file(1, 6);
        let (mut ts, mut counter) = (Vec::new(), 0);
        for (i, two) in packets.chunks(2).enumerate() {
            ts.extend(packed(0x1101, DTS_MA, &mut counter, i as i64 * 1920, &two.concat()));
        }
        let (got, lost) = units(&ts, 0x1101, DTS_MA);
        assert!(!lost);
        assert_eq!(got.iter().map(|c| &c.data).collect::<Vec<_>>(), packets.iter().collect::<Vec<_>>());
        assert!(got.iter().all(|c| c.lasts == Some(960.0)));
        assert_eq!((told(&got[0].data, PCM), units(&ts, 0x1101, PCM).0), (DTS_MA, got));
        // The core and what adds to it in PES packets of their own, both stamped, and then a core alone.
        let core = |p: &[u8]| (8..).step_by(4).find(|i| p[*i..].starts_with(&DTS_MORE)).unwrap();
        for short in 0..2 {
            // Without what fills the core up to four bytes.
            let (mut ts, mut counter, mut whole) = (Vec::new(), 0, Vec::new());
            for (i, p) in packets.iter().enumerate() {
                let (first, more) = p.split_at(core(p));
                let size = (usize::from(first[5] & 3) << 12 | usize::from(first[6]) << 4 | usize::from(first[7] >> 4)) + 1;
                let short = short * (first.len() - size);
                ts.extend(packed(0x1101, DTS_MA, &mut counter, i as i64 * 960, &first[..first.len() - short]));
                whole.push(p.clone());
                if i < 5 {
                    ts.extend(packed(0x1101, DTS_MA, &mut counter, i as i64 * 960, more));
                } else {
                    whole[i] = first[..first.len() - short].to_vec();
                }
            }
            for coding in [DTS_MA, DTS] {
                let (got, lost) = units(&ts, 0x1101, coding);
                assert!(!lost);
                assert_eq!(got.iter().map(|c| c.data.len()).collect::<Vec<_>>(), whole.iter().map(|c| c.len()).collect::<Vec<_>>());
                assert!(got.iter().enumerate().all(|(i, c)| c.data == whole[i] && c.lasts == Some(960.0) && c.stamp == Some(i as i64 * 960)));
            }
        }
        // Without a core each part is a unit.
        let bare = crate::dts::made::without_core(5);
        let mut counter = 0;
        let ts: Vec<u8> = bare.iter().enumerate().flat_map(|(i, p)| packed(0x1101, DTS_MA, &mut counter, i as i64 * 960, p)).collect();
        assert!(units(&ts, 0x1101, DTS_MA).0.iter().map(|c| &c.data).eq(&bare));
    }

    #[test]
    fn ac3_frames() {
        // 640 and 448 kbit/s at 48 kHz, and an E-AC-3 frame that adds to one.
        let frame = |head: [u8; 6], size: usize| -> Vec<u8> { head.into_iter().chain((6..size).map(|i| i as u8)).collect() };
        let (a, b) = (frame([0x0b, 0x77, 1, 2, 0x24, 0x40], 2560), frame([0x0b, 0x77, 1, 2, 0x1e, 0x40], 1792));
        let more = frame([0x0b, 0x77, 0x42, 0xff, 0x3f, 0x80], 1536);
        let all = [a.clone(), b.clone(), a.clone()].concat();
        let ts = packed(0x1100, AC3, &mut 0, 100, &all);
        let got = units(&ts, 0x1100, AC3).0;
        assert_eq!(got.iter().map(|c| c.data.len()).collect::<Vec<_>>(), [2560, 1792, 2560]);
        assert!(got.iter().all(|c| c.lasts == Some(2880.0)) && got[0].stamp == Some(100) && got[1].stamp.is_none());
        let mut counter = 0;
        let ts = [&a, &more, &a, &more].map(|f| packed(0x1100, EAC3, &mut counter, 100, f)).concat();
        let got = units(&ts, 0x1100, EAC3).0;
        assert_eq!(got.iter().map(|c| c.data.clone()).collect::<Vec<_>>(), [[&a[..], &more].concat(), [&a[..], &more].concat()]);
    }

    /// Whatever comes, nothing breaks.
    #[test]
    fn damaged_packets() {
        let mut rng = crate::mlp::made::Rng(77);
        let packets = crate::dts::made::for_a_file(2, 8);
        for coding in [PCM, AC3, DTS, TRUEHD, EAC3, DTS_MA] {
            let mut counter = 0;
            let ts: Vec<u8> = packets.iter().enumerate().flat_map(|(i, p)| packed(0x1100, coding, &mut counter, i as i64 * 960, p)).collect();
            for _ in 0..200 {
                let mut bad = ts.clone();
                for _ in 0..rng.from(1, 12) {
                    let at = rng.from(0, bad.len() as i64 - 1) as usize;
                    bad[at] = rng.from(0, 255) as u8;
                }
                units(&bad, 0x1100, coding);
            }
        }
    }
}
