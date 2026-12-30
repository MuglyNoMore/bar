//! MLP's and TrueHD's access units. Only those with a major sync can be told by their first bytes, the others by following on
//! from one: each says how long it is, and has a check of four bits over that and its list of substreams.

use super::{Framer, Held, Packet};

/// What a major sync says of the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub truehd: bool,
    pub rate: u32,
    /// Of each channel in a unit.
    pub samples: u32,
    /// Those of the largest set of channels. What the substreams really hold can differ.
    pub channels: u16,
    /// 16, 20 or 24. TrueHD doesn't say: 24.
    pub bits: u8,
    pub substreams: usize,
    /// Of the sync itself, in bytes.
    pub len: usize,
}

/// How many channels each bit of TrueHD's sets stands for.
const SETS: [u8; 13] = [2, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 1, 1];

/// The shortest major sync, and the longest.
const SYNC: usize = 28;
const LONGEST: usize = SYNC + 32;

/// Is this a major sync's first four bytes?
fn syncs(b: &[u8]) -> bool {
    matches!(b, [0xf8, 0x72, 0x6f, 0xba | 0xbb, ..])
}

fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0, |crc, b| (0..8).fold(crc ^ u16::from(*b) << 8, |c, _| c << 1 ^ if c & 0x8000 != 0 { 0x2d } else { 0 }))
}

impl Header {
    /// `b` begins at the sync, which is four bytes into its unit. `LONGEST` bytes are always enough.
    pub fn parse(b: &[u8]) -> Option<Header> {
        if !syncs(b) || b.len() < SYNC {
            return None;
        }
        let truehd = b[3] == 0xba;
        let len = SYNC + if truehd && b[25] & 1 == 1 { 2 * usize::from(b[26] >> 4) + 2 } else { 0 };
        // The last two bytes are the checksum; the two before are added to it as they are.
        let (told, sum) = b.get(..len)?.split_at(len - 2);
        let (told, mask) = told.split_at(len - 4);
        if crc16(told) ^ u16::from_be_bytes([mask[0], mask[1]]) != u16::from_be_bytes([sum[0], sum[1]]) {
            return None;
        }
        let code = if truehd { b[4] } else { b[5] } >> 4;
        let base = match code {
            0..=2 => 48_000,
            8..=10 => 44_100,
            _ => return None,
        };
        let (channels, bits) = if truehd {
            let info = u32::from_be_bytes([b[4], b[5], b[6], b[7]]);
            let count = |set: u32| SETS.iter().enumerate().map(|(i, n)| u32::from(*n) * (set >> i & 1)).sum::<u32>();
            let (six, eight) = (count(info >> 15 & 0x1f), count(info & 0x1fff));
            (if eight > 0 { eight } else { six }, 24)
        } else {
            let assignment = Some(b[7] & 0x1f).filter(|a| *a <= 20)?;
            (crate::dvda::channel_order(assignment).len() as u32, 16 + 4 * (b[4] >> 4).min(2))
        };
        let substreams = usize::from(b[16] >> 4);
        let shift = code & 7;
        (substreams > 0).then_some(Header { truehd, rate: base << shift, samples: 40 << shift, channels: channels as u16, bits, substreams, len })
    }
}

/// What is at a place where a unit should begin.
enum Unit {
    Sound { len: usize, sync: Option<Header> },
    /// Its check is wrong, but it may still be so long.
    Doubtful(usize),
    No,
    Short,
}

/// `substreams`: how many the last major sync named.
fn unit(b: &[u8], substreams: usize) -> Unit {
    if b.len() < 4 {
        return Unit::Short;
    }
    let len = 2 * (usize::from(b[0] & 15) << 8 | usize::from(b[1]));
    if len < 4 + 2 * substreams {
        return Unit::No;
    }
    // All that is looked at, if the unit has so much.
    if b.len() < len.min(4 + LONGEST + 4 * 15) {
        return Unit::Short;
    }
    let b = &b[..len.min(b.len())];
    let sync = if syncs(&b[4..]) { Header::parse(&b[4..]) } else { None };
    if sync.is_none() && syncs(&b[4..]) {
        return Unit::Doubtful(len);
    }
    let (mut at, substreams) = sync.map_or((4, substreams), |s| (4 + s.len, s.substreams));
    let mut parity = b[..4].iter().fold(0, |p, b| p ^ b);
    for _ in 0..substreams {
        let size = match b.get(at) {
            Some(first) if first & 0x80 != 0 => 4,
            _ => 2,
        };
        let Some(entry) = b.get(at..at + size) else { return Unit::Doubtful(len) };
        parity = entry.iter().fold(parity, |p, b| p ^ b);
        at += size;
    }
    if (parity ^ parity >> 4) & 15 == 15 { Unit::Sound { len, sync } } else { Unit::Doubtful(len) }
}

/// The framer. What comes before the first major sync can't be decoded and is passed over. A stream's last unit may be worth fewer
/// samples than `Packet::frames` says, which only its decoder finds out.
#[derive(Default)]
pub struct Units {
    pub(super) held: Held,
    /// The last major sync, while the units follow on from it.
    sync: Option<Header>,
    /// The place has been searched for, so a time that came before it needn't be this unit's.
    searched: bool,
}

impl Units {
    fn pass(&mut self, n: usize) {
        self.held.from += n;
        (self.sync, self.searched) = (None, true);
    }

    /// Goes on to the next unit with a major sync. False: more has to come first.
    fn search(&mut self) -> bool {
        loop {
            let b = self.held.rest();
            let Some(at) = b.windows(4).skip(4).position(syncs) else {
                self.pass(b.len().saturating_sub(7));
                return false;
            };
            if let Some(h) = Header::parse(&b[at + 4..]) {
                if at > 0 {
                    self.pass(at);
                }
                self.sync = Some(h);
                return true;
            }
            if b.len() < at + 4 + LONGEST && !self.held.ended {
                self.pass(at);
                return false;
            }
            self.pass(at + 1);
        }
    }

    /// Do two sound units follow each other at `at`? None: more has to come first.
    fn goes_on(&self, at: usize, substreams: usize) -> Option<bool> {
        let mut at = at;
        for _ in 0..2 {
            match unit(self.held.rest().get(at..).unwrap_or_default(), substreams) {
                Unit::Sound { len, .. } => at += len,
                Unit::Short => return self.held.ended.then_some(false),
                _ => return Some(false),
            }
        }
        Some(true)
    }

    fn give(&mut self, len: usize, samples: u32, to: &mut Packet) -> bool {
        let exact = self.held.times.iter().any(|(at, _)| *at == self.held.at());
        self.held.give(len, samples, to);
        if std::mem::take(&mut self.searched) && !exact {
            to.time = None;
        }
        true
    }
}

impl Framer for Units {
    held!();

    fn reset(&mut self) {
        *self = Units { held: std::mem::take(&mut self.held), ..Default::default() };
        self.held.reset();
    }

    fn pop(&mut self, to: &mut Packet) -> bool {
        loop {
            let Some(last) = self.sync else {
                if self.search() {
                    continue;
                }
                return false;
            };
            let have = self.held.rest().len();
            match unit(self.held.rest(), last.substreams) {
                Unit::Sound { len, sync } if len <= have => {
                    let now = sync.unwrap_or(last);
                    self.sync = Some(now);
                    return self.give(len, now.samples, to);
                }
                // Damaged within its head only: whoever decodes it finds out, and what follows keeps its time.
                Unit::Doubtful(len) => match self.goes_on(len, last.substreams) {
                    Some(true) => return self.give(len, last.samples, to),
                    Some(false) => self.pass(1),
                    None => return false,
                },
                Unit::No => self.pass(1),
                Unit::Sound { .. } | Unit::Short if self.held.ended => {
                    // Cut off.
                    self.held.from = self.held.buf.len();
                    return false;
                }
                _ => return false,
            }
        }
    }
}
