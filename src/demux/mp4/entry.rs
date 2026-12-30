//! The entries of `stsd`: which codec, and what its decoder has to be told. The formats are ISO 14496-1, 14496-3, 14496-12 and
//! 23003-5, Apple's QuickTime File Format and Core Audio's channel layouts, and the encapsulations of ALAC, FLAC and Opus.

use super::super::{self as demux, other, Codec, Params, PcmKind};
use super::table::Unit;
use anyhow::{bail, ensure, Result};

#[derive(Debug, Default)]
pub struct Entry {
    pub params: Params,
    /// What a sample of the tables is, where that isn't a packet.
    pub unit: Option<Unit>,
    /// Opus' samples at the start that aren't heard, at 48 kHz.
    pub skip: u16,
    /// Rate and channels may be others than the configuration says: HE-AAC can hide in AAC.
    pub hides: bool,
}

impl Entry {
    /// Is it the same to a decoder?
    pub fn like(&self, other: &Entry) -> bool {
        let (a, b) = (&self.params, &other.params);
        self.unit == other.unit && (a.codec, a.rate, a.channels, a.bits, a.block) == (b.codec, b.rate, b.channels, b.bits, b.block) && a.extra == b.extra
    }
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    d.get(at..)?.first_chunk().map(|b| u16::from_be_bytes(*b))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    d.get(at..)?.first_chunk().map(|b| u32::from_be_bytes(*b))
}

/// The atoms in `d` with their contents, also those in `wave`.
fn walk<'a>(mut d: &'a [u8], deep: u32, give: &mut impl FnMut(&[u8; 4], &'a [u8])) {
    while let (Some(len), Some(kind)) = (be32(d, 0), d.get(4..).and_then(|d| d.first_chunk::<4>())) {
        // QuickTime ends a list with a 0.
        let len = (len as usize).min(d.len());
        if len < 8 {
            break;
        }
        if kind == b"wave" && deep < 4 {
            walk(&d[8..len], deep + 1, give);
        }
        give(kind, &d[8..len]);
        d = &d[len..];
    }
}

fn pcm(kind: PcmKind, bits: u16, big: bool) -> Result<Codec> {
    let bits = match (kind, bits) {
        (PcmKind::Float, 32 | 64) | (PcmKind::Signed | PcmKind::Unsigned, 8 | 16 | 24 | 32) => bits as u8,
        _ => bail!("PCM with {bits} bits"),
    };
    Ok(Codec::Pcm(demux::Pcm { bits, kind, big: big && bits > 8 }))
}

/// An entry of kind `kind`, from the byte after that on. `newer`: `stsd` has version 1, where the entry's own version doesn't mean
/// QuickTime's longer ones. `clock` stands in for a rate that has no room.
pub fn entry(kind: [u8; 4], d: &[u8], newer: bool, clock: u32) -> Result<Entry> {
    use Codec::*;
    let head = d.get(..28);
    ensure!(head.is_some(), "truncated description of the sound");
    let get = |at: usize| be16(d, at).unwrap_or(0);
    let long = |at: usize| be32(d, at).unwrap_or(0);
    let version = if newer { 0 } else { get(8) };
    let (mut channels, mut bits, mut rate) = (get(16), get(18), u32::from(get(24)));
    // The packets of the old codecs, as version 1 has them; version 2 has its own numbers and flags.
    let (mut per, mut of, mut flags, mut size) = (0, 0, None, 28);
    match version {
        1 => (per, of, size) = (long(28), long(36), 44),
        2 => {
            let hz = f64::from_bits(u64::from(long(32)) << 32 | u64::from(long(36)));
            (rate, channels, bits) = (if hz >= 1.0 { hz as u32 } else { 0 }, long(40).min(u16::MAX.into()) as u16, long(48) as u16);
            (flags, size) = (Some(long(52)), 64);
        }
        _ => {}
    }
    // Sixteen bits are all there are for a rate.
    if rate == 0 || clock > 0xffff && rate == clock & 0xffff {
        rate = clock;
    }
    let (mut esds, mut cookie, mut flac, mut opus, mut little, mut iso, mut order, mut whole) = (None, None, None, None, false, None, None, None);
    walk(d.get(size..).unwrap_or_default(), 0, &mut |kind, d| match kind {
        b"esds" => esds = esds.or(Some(d)),
        b"alac" => cookie = cookie.or(d.get(4..)),
        b"dfLa" => flac = d.get(4..),
        b"dOps" => opus = Some(d),
        b"enda" => little = d.last() == Some(&1),
        b"pcmC" => iso = d.get(4..6),
        b"srat" if newer => rate = be32(d, 4).filter(|r| *r > 0).unwrap_or(rate),
        b"chan" => order = Some(chan(d.get(4..).unwrap_or_default())),
        b"chnl" => order = Some(chnl(d)),
        b"wave" => whole = Some(d),
        _ => {}
    });
    let mut e = Entry { params: Params { rate, channels, bits: if (1..=64).contains(&bits) { bits as u8 } else { 16 }, ..Default::default() }, ..Default::default() };
    let signed = |big: bool| pcm(PcmKind::Signed, if matches!(bits, 8 | 24 | 32) { bits } else { 16 }, big);
    let p = &mut e.params;
    let codec = match &kind {
        b"mp4a" => {
            let (object, config) = esds.map_or((0x40, &[][..]), decoder_config);
            match object {
                0x69 | 0x6b => Mp3,
                0xa5 => Ac3,
                0xa6 => Eac3,
                0xa9 | 0xaa..=0xac => Dts,
                0xad => Opus,
                0xdd => {
                    p.extra = config.to_vec();
                    Vorbis
                }
                0x40 | 0x66..=0x68 | 0 => {
                    // MPEG's layers as MP4 packs them, DST and ALS. libavcodec's decoder of AAC knows none of them.
                    if let Some(o @ 32..=36) = Bits(config, 0).object() {
                        bail!("MPEG-4 sound of type {o}, which barfoo can't play");
                    }
                    p.extra = config.to_vec();
                    if let Some(a) = Config::parse(config) {
                        (p.rate, p.channels, p.mask, e.hides) = (a.rate, a.channels, a.mask, a.hides);
                    }
                    Aac
                }
                o => bail!("MPEG-4 sound of the unknown kind {o:#x}"),
            }
        }
        b"alac" => {
            let c = cookie.filter(|c| c.len() >= 24);
            let Some(c) = c.or(whole.filter(|w| w.len() >= 28).map(|w| &w[4..])) else { bail!("ALAC without its configuration") };
            (p.bits, p.channels, p.rate) = (c[5], c[9].into(), long_of(c, 20));
            const MASKS: [u64; 8] = [0x4, 0x3, 0x7, 0x107, 0x37, 0x3f, 0x13f, 0xff];
            p.mask = MASKS.get(usize::from(p.channels).wrapping_sub(1)).copied().unwrap_or(0);
            p.extra = c.to_vec();
            Alac
        }
        b"fLaC" => {
            let Some(info) = flac.and_then(|f| f.get(4..38)) else { bail!("FLAC without its configuration") };
            let word = long_of(info, 10);
            (p.rate, p.channels, p.bits) = (word >> 12, (word >> 9 & 7) as u16 + 1, (word >> 4 & 31) as u8 + 1);
            const MASKS: [u64; 8] = [0x4, 0x3, 0x7, 0x33, 0x607, 0x60f, 0x70f, 0x63f];
            p.mask = order.as_deref().map(set).filter(|m| m.count_ones() == u32::from(p.channels)).unwrap_or(MASKS[usize::from(p.channels) - 1]);
            p.extra = info.to_vec();
            Flac
        }
        b"Opus" => {
            let Some(o) = opus.filter(|o| o.len() >= 11 && o[0] == 0) else { bail!("Opus without its configuration") };
            // The same as its header in Ogg, but for the order of the bytes.
            p.extra = [&b"OpusHead\x01"[..], &o[1..2], &[o[3], o[2]], &[o[7], o[6], o[5], o[4]], &[o[9], o[8]], &o[10..]].concat();
            (p.rate, p.channels) = (48_000, o[1].into());
            const MASKS: [u64; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f];
            p.mask = MASKS.get(usize::from(o[1]).wrapping_sub(1)).copied().unwrap_or(0);
            e.skip = u16::from_be_bytes([o[2], o[3]]);
            Opus
        }
        b"ac-3" | b"sac3" => Ac3,
        b"ec-3" => Eac3,
        b"mlpa" => TrueHd,
        b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" | b"DTS " => {
            p.dts = match &kind {
                b"dtsh" => demux::Dts::HighRes,
                b"dtsl" => demux::Dts::Lossless,
                b"dtse" => demux::Dts::Express,
                _ => demux::Dts::Core,
            };
            Dts
        }
        b".mp3" | b"mp3 " | b"ms\0\x55" => Mp3,
        b".mp2" | b".mp1" => Mp2,
        b"twos" => signed(true)?,
        b"sowt" => signed(false)?,
        b"raw " | b"NONE" => if bits == 16 { signed(true)? } else { pcm(PcmKind::Unsigned, 8, false)? },
        b"in24" => pcm(PcmKind::Signed, 24, !little)?,
        b"in32" => pcm(PcmKind::Signed, 32, !little)?,
        b"42ni" => pcm(PcmKind::Signed, 24, false)?,
        b"23ni" => pcm(PcmKind::Signed, 32, false)?,
        b"fl32" => pcm(PcmKind::Float, 32, !little)?,
        b"fl64" => pcm(PcmKind::Float, 64, !little)?,
        b"lpcm" => match flags {
            Some(f) => pcm(if f & 1 != 0 { PcmKind::Float } else if f & 4 != 0 { PcmKind::Signed } else { PcmKind::Unsigned }, bits.clamp(1, 64).next_multiple_of(8), f & 2 != 0)?,
            None => signed(!little)?,
        },
        b"ipcm" | b"fpcm" => {
            let Some(c) = iso else { bail!("PCM without its configuration") };
            pcm(if &kind == b"ipcm" { PcmKind::Signed } else { PcmKind::Float }, c[1].into(), c[0] & 1 == 0 && !little)?
        }
        b"ulaw" => const { other("pcm_mulaw") },
        b"alaw" => const { other("pcm_alaw") },
        b"ima4" => const { other("adpcm_ima_qt") },
        b"MAC3" => const { other("mace3") },
        b"MAC6" => const { other("mace6") },
        b"agsm" => const { other("gsm") },
        b"samr" => const { other("amr_nb") },
        b"sawb" => const { other("amr_wb") },
        b"ms\0\x02" => const { other("adpcm_ms") },
        b"ms\0\x11" => const { other("adpcm_ima_wav") },
        b"QDM2" | b"QDMC" => {
            // Its header is in there somewhere, and the decoder looks for it.
            p.extra = whole.unwrap_or_default().to_vec();
            if &kind == b"QDM2" { const { other("qdm2") } } else { const { other("qdmc") } }
        }
        b"enca" | b"drms" | b"p608" => bail!("the sound is encrypted"),
        k => bail!("sound of the unknown kind \"{}\"", k.escape_ascii()),
    };
    p.codec = Some(codec);
    let each = u32::from(p.channels);
    let unit = |samples: u32, bytes: u32| Some(Unit { samples, bytes }).filter(|u| u.samples > 0 && u.bytes > 0);
    e.unit = match codec {
        Pcm(k) => {
            p.bits = k.bits;
            // Only this kind says it where the bytes aren't filled.
            if flags.is_some() && bits < k.bits.into() {
                p.bits = bits as u8;
            }
            unit(1, each * u32::from(k.bits) / 8)
        }
        Other("pcm_mulaw" | "pcm_alaw") => unit(1, each),
        Other("adpcm_ima_qt") => unit(64, 34 * each),
        Other("mace3") => unit(6, 2 * each),
        Other("mace6") => unit(6, each),
        Other("gsm") => unit(160, 33),
        // `of` counts all channels.
        _ => unit(per, of),
    };
    if let (Other(name), Some(u)) = (codec, e.unit) {
        p.block = u.bytes;
        // The bits as stored, which decoders ask for.
        p.bits = match name {
            "pcm_mulaw" | "pcm_alaw" => 8,
            "adpcm_ima_qt" | "adpcm_ms" | "adpcm_ima_wav" => 4,
            _ => p.bits,
        };
    }
    if matches!(codec, Pcm(_) | Other(_)) {
        p.order = order.filter(|o| o.len() == usize::from(p.channels)).unwrap_or_default();
        p.mask = match each {
            _ if !p.order.is_empty() => set(&p.order),
            1 => 0x4,
            2 => 0x3,
            _ => 0,
        };
    }
    Ok(e)
}

fn long_of(d: &[u8], at: usize) -> u32 {
    be32(d, at).unwrap_or(0)
}

/// `esds`: the kind of object, and its decoder's configuration.
fn decoder_config(d: &[u8]) -> (u8, &[u8]) {
    fn part(d: &[u8]) -> Option<(u8, &[u8])> {
        let (tag, mut d) = d.split_first()?;
        let mut len = 0;
        for _ in 0..4 {
            let (b, rest) = d.split_first()?;
            (len, d) = (len << 7 | usize::from(b & 127), rest);
            if b & 128 == 0 {
                break;
            }
        }
        // Some programs name lengths that are too long.
        Some((*tag, &d[..len.min(d.len())]))
    }
    let find = || {
        let (tag, mut d) = part(d.get(4..)?)?;
        if tag == 3 {
            let flags = *d.get(2)?;
            let url = if flags & 0x40 != 0 { 1 + usize::from(*d.get(3 + if flags & 0x80 != 0 { 2 } else { 0 })?) } else { 0 };
            let skip = 3 + if flags & 0x80 != 0 { 2 } else { 0 } + url + if flags & 0x20 != 0 { 2 } else { 0 };
            (_, d) = part(d.get(skip..)?).filter(|p| p.0 == 4)?;
        } else if tag != 4 {
            return None;
        }
        let config = d.get(13..).and_then(part).filter(|p| p.0 == 5).map_or(&[][..], |p| p.1);
        Some((*d.first()?, config))
    };
    find().unwrap_or((0x40, &[]))
}

/// What AudioSpecificConfig says of the sound that comes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub rate: u32,
    pub channels: u16,
    pub mask: u64,
    pub hides: bool,
}

struct Bits<'a>(&'a [u8], usize);

impl Bits<'_> {
    fn get(&mut self, n: usize) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            v = v << 1 | u32::from(self.0.get(self.1 / 8)? >> (7 - self.1 % 8) & 1);
            self.1 += 1;
        }
        Some(v)
    }

    fn object(&mut self) -> Option<u32> {
        Some(match self.get(5)? {
            31 => 32 + self.get(6)?,
            o => o,
        })
    }

    fn rate(&mut self) -> Option<u32> {
        const RATES: [u32; 13] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000, 7_350];
        match self.get(4)? {
            15 => self.get(24),
            n => RATES.get(n as usize).copied(),
        }
    }
}

/// Channels and speakers of a channel configuration (14496-3, table 1.19).
fn configured(n: u32) -> (u16, u64) {
    match n {
        1 => (1, 0x4),
        2 => (2, 0x3),
        3 => (3, 0x7),
        4 => (4, 0x107),
        5 => (5, 0x37),
        6 => (6, 0x3f),
        7 => (8, 0xff),
        11 => (7, 0x13f),
        12 => (8, 0x63f),
        14 => (8, 0x503f),
        _ => (0, 0),
    }
}

impl Config {
    pub fn parse(d: &[u8]) -> Option<Config> {
        let mut b = Bits(d, 0);
        let mut object = b.object()?;
        let mut rate = b.rate()?;
        let core = rate;
        let config = b.get(4)?;
        let (mut channels, mut mask) = configured(config);
        let (mut told, mut stereo) = (false, false);
        if matches!(object, 5 | 29) {
            (told, stereo, rate) = (true, object == 29, b.rate()?);
            object = b.object()?;
        }
        // Of the general kind: its own header, with the channels' list where there is no number for them.
        if matches!(object, 1..=4 | 6 | 7 | 17 | 19..=23) {
            b.get(1)?;
            if b.get(1)? == 1 {
                b.get(14)?;
            }
            let more = b.get(1)?;
            if config == 0 {
                (channels, mask) = b.elements()?;
            }
            if matches!(object, 6 | 20) {
                b.get(3)?;
            }
            if more == 1 && object >= 17 {
                b.get(match object { 22 => 16, 17 | 19 | 20 | 23 => 3, _ => 0 })?;
                b.get(1)?;
            }
        }
        // The extension that old decoders pass over.
        if !told && b.get(11) == Some(0x2b7) && b.object() == Some(5) && b.get(1).is_some_and(|sbr| {
            told = true;
            sbr == 1
        }) {
            rate = b.rate()?;
            stereo = b.get(11) == Some(0x548) && b.get(1) == Some(1);
        }
        if stereo && channels == 1 {
            (channels, mask) = (2, 3);
        }
        Some(Config { rate, channels, mask, hides: object == 2 && core <= 24_000 && (!told || channels == 1 && rate > core && !stereo) })
    }
}

impl Bits<'_> {
    /// A program config element: how many channels it lists, and where they are if that is as usual.
    fn elements(&mut self) -> Option<(u16, u64)> {
        self.get(10)?;
        let counts = [self.get(4)?, self.get(4)?, self.get(4)?];
        let (lfe, data, coupled) = (self.get(2)?, self.get(3)?, self.get(4)?);
        for n in [4, 4, 3] {
            if self.get(1)? == 1 {
                self.get(n)?;
            }
        }
        // Single channels and pairs, in front, at the sides and behind.
        let (mut found, mut all) = ([(0, 0); 3], 0);
        for (n, to) in counts.iter().zip(&mut found) {
            for _ in 0..*n {
                if self.get(5)? >> 4 == 1 { to.1 += 1 } else { to.0 += 1 }
            }
            all += to.0 + 2 * to.1;
        }
        self.get((4 * (lfe + data) + 5 * coupled) as usize)?;
        self.1 = self.1.next_multiple_of(8);
        let comment = self.get(8).unwrap_or(0);
        self.get(8 * comment as usize);
        let [front, side, back] = found;
        let bits = (|| {
            Some(
                match front { (0, 0) => 0, (1, 0) => 0x4, (0, 1) => 0x3, (1, 1) => 0x7, (1, 2) => 0xc7, _ => return None }
                    | match side { (0, 0) => 0, (0, 1) => 0x600, _ => return None }
                    | match back { (0, 0) => 0, (1, 0) => 0x100, (0, 1) => 0x30, (1, 1) => 0x130, _ => return None }
                    | match lfe { 0 => 0, 1 => 0x8, _ => return None },
            )
        })();
        Some(((all + lfe) as u16, bits.unwrap_or(0)))
    }
}

/// Core Audio's channel layout, as a speaker's number for each channel; AIFF files have it, too. Empty: none, or an unknown one.
pub(crate) fn chan(d: &[u8]) -> Vec<i32> {
    match be32(d, 0) {
        Some(0x10000) => crate::speakers::positions(long_of(d, 4).into()).collect(),
        Some(0) => {
            let labels: Vec<u32> = d.get(12..).unwrap_or_default().chunks_exact(20).take(long_of(d, 8) as usize).map(|c| long_of(c, 0)).collect();
            // Beside surrounds at the rear the plain ones are those at the sides.
            let rear = labels.iter().any(|l| matches!(l, 33 | 34));
            listed(labels.iter().map(|l| match *l {
                5 if rear => Some(9),
                6 if rear => Some(10),
                // The labels of WAV's speakers are their numbers, from 1 on.
                l @ 1..=18 => Some(l as i32 - 1),
                33 => Some(4),
                34 => Some(5),
                35 => Some(6),
                36 => Some(7),
                _ => None,
            }))
        }
        Some(tag) => match tag >> 16 {
            100 => vec![2],
            101 => vec![0, 1],
            113 => vec![0, 1, 2],
            114 => vec![2, 0, 1],
            115 => vec![0, 1, 2, 8],
            116 => vec![2, 0, 1, 8],
            117 => vec![0, 1, 2, 4, 5],
            118 => vec![0, 1, 9, 10, 2],
            119 => vec![0, 2, 1, 9, 10],
            120 => vec![2, 0, 1, 9, 10],
            121 => vec![0, 1, 2, 3, 4, 5],
            122 => vec![0, 1, 9, 10, 2, 3],
            123 => vec![0, 2, 1, 9, 10, 3],
            124 => vec![2, 0, 1, 9, 10, 3],
            125 => vec![0, 1, 2, 3, 4, 5, 8],
            126 => vec![0, 1, 2, 3, 4, 5, 6, 7],
            127 => vec![2, 6, 7, 0, 1, 9, 10, 3],
            128 => vec![0, 1, 2, 3, 9, 10, 4, 5],
            _ => Vec::new(),
        },
        None => Vec::new(),
    }
}

/// ISO's (14496-12, 12.2.4), with the speakers' numbers of 23001-8.
fn chnl(d: &[u8]) -> Vec<i32> {
    const SPEAKERS: [Option<i32>; 13] = [Some(0), Some(1), Some(2), Some(3), Some(9), Some(10), Some(6), Some(7), Some(4), Some(5), Some(8), None, None];
    match d {
        // The numbered layouts have the centre first, unlike what decoders make of AAC's.
        [0, _, _, _, structure, layout, rest @ ..] if structure & 1 == 1 => match layout {
            0 => listed(rest.iter().map(|s| SPEAKERS.get(usize::from(*s)).copied().flatten())),
            1 => vec![2],
            2 => vec![0, 1],
            3 => vec![2, 0, 1],
            4 => vec![2, 0, 1, 8],
            5 => vec![2, 0, 1, 9, 10],
            6 => vec![2, 0, 1, 9, 10, 3],
            7 => vec![2, 6, 7, 0, 1, 9, 10, 3],
            9 => vec![0, 1, 8],
            10 => vec![0, 1, 9, 10],
            11 => vec![2, 0, 1, 9, 10, 8, 3],
            12 => vec![2, 0, 1, 9, 10, 4, 5, 3],
            14 => vec![2, 0, 1, 9, 10, 3, 12, 14],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// The channels' speakers, if all are known and none comes twice.
fn listed(all: impl Iterator<Item = Option<i32>>) -> Vec<i32> {
    let mut found = Vec::new();
    for speaker in all {
        match speaker {
            Some(s) if !found.contains(&s) => found.push(s),
            _ => return Vec::new(),
        }
    }
    found
}

/// Channels as a set of speakers, if they are in its order; else 0.
pub(crate) fn set(order: &[i32]) -> u64 {
    if order.windows(2).all(|w| w[0] < w[1]) { order.iter().fold(0, |m, s| m | 1u64 << *s) } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_configurations() {
        let told = |d: &[u8]| Config::parse(d).map(|a| (a.rate, a.channels, a.mask, a.hides));
        assert_eq!(told(&[0x12, 0x10]), Some((44_100, 2, 3, false)));
        assert_eq!(told(&[0x11, 0xb0]), Some((48_000, 6, 0x3f, false)));
        // HE-AAC: told in front, told behind, and not at all.
        assert_eq!(told(&[0x2b, 0x92, 0x08, 0x00]), Some((44_100, 2, 3, false)));
        assert_eq!(told(&[0x13, 0x90, 0x56, 0xe5, 0xa0]), Some((44_100, 2, 3, false)));
        assert_eq!(told(&[0x13, 0x90]), Some((22_050, 2, 3, true)));
        // Version 2, whose one channel becomes two.
        assert_eq!(told(&[0xeb, 0x8a, 0x08, 0x00]), Some((44_100, 2, 3, false)));
        assert_eq!((told(&[]), told(&[0x12])), (None, None));
    }

    #[test]
    fn layouts() {
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_be_bytes()).collect::<Vec<_>>();
        assert_eq!(chan(&words(&[0x10000, 0x3f, 0])), [0, 1, 2, 3, 4, 5]);
        assert_eq!(chan(&words(&[121 << 16 | 6, 0, 0])), [0, 1, 2, 3, 4, 5]);
        assert_eq!(chan(&words(&[128 << 16 | 8, 0, 0])), [0, 1, 2, 3, 9, 10, 4, 5]);
        let labels = |all: &[u32]| chan(&[words(&[0, 0, all.len() as u32]), all.iter().flat_map(|l| words(&[*l, 0, 0, 0, 0])).collect()].concat());
        assert_eq!((labels(&[1, 2]), labels(&[2, 1]), labels(&[1, 1])), (vec![0, 1], vec![1, 0], vec![]));
        assert_eq!((labels(&[1, 3, 2, 5, 6, 4]), labels(&[5, 6, 33, 34])), (vec![0, 2, 1, 4, 5, 3], vec![9, 10, 4, 5]));
        assert_eq!((chnl(&[0, 0, 0, 0, 1, 0, 0, 1, 2, 3, 4, 5]), chnl(&[0, 0, 0, 0, 1, 2])), (vec![0, 1, 2, 3, 9, 10], vec![0, 1]));
        assert_eq!((chnl(&[0, 0, 0, 0, 1, 6]), chnl(&[0, 0, 0, 0, 1, 0, 2, 0, 1])), (vec![2, 0, 1, 9, 10, 3], vec![2, 0, 1]));
        assert_eq!((set(&[0, 1, 2, 9, 10]), set(&[2, 0, 1]), set(&[])), (0x607, 0, 0));
    }

    #[test]
    fn nonsense_is_an_error() {
        let mut d = vec![0xff; 200];
        for kind in [b"mp4a", b"alac", b"fLaC", b"Opus", b"twos", b"lpcm", b"ipcm", b"xxxx"] {
            for len in 0..200 {
                for version in 0..3 {
                    d[8..10].copy_from_slice(&[0, version]);
                    let _ = entry(*kind, &d[..len], false, 48_000);
                }
            }
        }
        // Half a float: nothing decodes that.
        d[..40].copy_from_slice(&[&[0; 17][..], &[2, 0, 16], &[0; 20]].concat());
        d[40..54].copy_from_slice(&[0, 0, 0, 14, b'p', b'c', b'm', b'C', 0, 0, 0, 0, 1, 16]);
        assert!(entry(*b"fpcm", &[&d[..28], &d[40..54]].concat(), false, 48_000).unwrap_err().to_string().contains("16 bits"));
        // An esds with ALS: its type is 32 and 4 more.
        d[28..63].copy_from_slice(&[&[0, 0, 0, 35][..], b"esds", &[0; 4], &[4, 21, 0x40], &[0; 12], &[5, 6, 0xf8, 0x88], &[0; 4]].concat());
        assert!(entry(*b"mp4a", &d[..63], false, 48_000).unwrap_err().to_string().contains("type 36"));
        assert!(entry(*b"enca", &[0; 40], false, 1).unwrap_err().to_string().contains("encrypted"));
    }
}
