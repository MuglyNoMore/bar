//! WAV, RF64, BW64 and RIFX, as far as `pcm` leaves them: compressed sound of all kinds, DTS and AC-3 that go as PCM, and PCM whose
//! header `pcm` doesn't take. RIFF and WAVE are described by Microsoft and IBM, the codecs' numbers are in mmreg.h, and EBU Tech 3285
//! and 3306 describe bext and RF64.

pub(super) mod blocks;
pub(super) mod disc;

use super::bare::Run;
use super::names::{self, Tags};
use super::{other, Codec, Demux, Info, Length, Params, Pcm, PcmKind, Reader, Stream, Want};
use anyhow::{bail, Result};

/// A chunk with tags or a picture that is larger than this is passed over.
const LARGE: u64 = 64 << 20;
/// After so many chunks whose names are none there is only damage, or gigabytes of zeros.
pub(super) const ODD: u32 = 4096;

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let mut tags = names::id3v2(&mut r, want)?;
    let head: [u8; 12] = r.array()?;
    let big = head.starts_with(b"RIFX");
    if &head[8..] != b"WAVE" {
        bail!("not a WAV file");
    }
    let mut own = Tags::default();
    let (mut params, mut sound, mut large, mut count) = (None, None, None, None);
    let mut odd = 0;
    while r.left() >= 8 && odd < ODD {
        let name: [u8; 4] = r.array()?;
        // So many tags are damage as well.
        odd += u32::from(!is_name(&name) || matches!(&name, b"LIST" | b"bext" | b"id3 " | b"ID3 "));
        let size = if big { r.be32()? } else { r.le32()? };
        let at = r.at();
        let len = match (&name, size) {
            // Without a length: as far as the file goes. RF64 has it elsewhere.
            (b"data", 0 | u32::MAX) => large.filter(|n| *n > 0).unwrap_or(u64::MAX),
            _ => size.into(),
        };
        let end = at.saturating_add(len).min(r.len());
        let len = end - at;
        match &name {
            b"ds64" if len >= 24 => {
                r.skip(8)?;
                (large, count) = (Some(r.le64()?), Some(r.le64()?).filter(|n| *n > 0));
            }
            b"fmt " if params.is_none() => params = Some(format(&r.bytes(len.min(1 << 16))?, big)?),
            b"fact" if len >= 4 && count.is_none() => count = Some(if big { r.be32()? } else { r.le32()? }.into()).filter(|n| *n != 0xffff_ffff),
            b"data" if sound.is_none() => sound = Some((at, end)),
            b"LIST" | b"bext" | b"id3 " | b"ID3 " if want > Want::Audio && len <= LARGE => tagged(&name, &r.bytes(len)?, want, &mut own),
            _ => {}
        }
        if want == Want::Audio && sound.is_some() && params.is_some() {
            break;
        }
        r.seek(end)?;
        // Behind an odd length there is a byte more, which some programs leave out.
        if len & 1 == 1 && !(is_name(r.peek(4)?) && !is_name(r.peek(5)?.get(1..).unwrap_or_default())) {
            r.skip(1)?;
        }
    }
    let (Some(params), Some((from, to))) = (params, sound) else { bail!("a WAV file without sound") };
    own.add(std::mem::take(&mut tags));
    open_sound(r, params, from, to, count, want, own)
}

pub(super) fn is_name(b: &[u8]) -> bool {
    b.len() == 4 && b.iter().all(|c| (b' '..=b'~').contains(c))
}

/// Takes the tags out of one of the chunks that have some.
pub(super) fn tagged(name: &[u8; 4], b: &[u8], want: Want, to: &mut Tags) {
    match name {
        b"LIST" => {
            let Some(mut b) = b.strip_prefix(b"INFO") else { return };
            let mut tags = Tags::default();
            while let (Some((key, rest)), true) = (b.split_first_chunk::<4>(), tags.fields.len() < names::MOST) {
                let Some((size, rest)) = rest.split_first_chunk::<4>() else { break };
                let size = u32::from_le_bytes(*size) as usize;
                let value = text(&rest[..size.min(rest.len())]);
                if is_name(key) && !value.is_empty() {
                    tags.fields.push((names::riff(key).map_or_else(|| String::from_utf8_lossy(key).into_owned(), str::to_owned), value));
                }
                b = rest.get(size.saturating_add(size & 1)..).unwrap_or_default();
            }
            to.add(tags);
        }
        // Its description is the comment, its originator who made the file.
        b"bext" => {
            let mut put = |key: &str, value: String| if !value.is_empty() {
                to.add(Tags { fields: vec![(key.into(), value)], ..Default::default() });
            };
            let mut at = 0;
            for (key, len) in [("comment", 256), ("encoded_by", 32), ("originator_reference", 32), ("date", 10), ("creation_time", 8)] {
                put(key, text(b.get(at..at + len).unwrap_or_default()));
                at += len;
            }
            // Samples since midnight.
            if let Some(n) = b.get(at..).and_then(|b| b.first_chunk()) {
                put("time_reference", u64::from_le_bytes(*n).to_string());
            }
            // Since version 1; the short form leaves the second half empty.
            if let Some(id) = b.get(348..412).filter(|id| b[346..348] != [0, 0] && id.iter().any(|b| *b != 0)) {
                let id = if id[32..] == [0; 32] { &id[..32] } else { id };
                put("umid", "0x".to_string() + &id.iter().map(|b| format!("{b:02X}")).collect::<String>());
            }
            put("coding_history", text(b.get(602..).unwrap_or_default()));
        }
        _ => to.add(names::id3v2_in(b, want)),
    }
}

/// Up to the first 0, as UTF-8, or else as Latin-1, which old programs wrote.
pub(super) fn text(b: &[u8]) -> String {
    let b = b.split(|c| *c == 0).next().unwrap_or_default();
    std::str::from_utf8(b).map_or_else(|_| b.iter().map(|c| *c as char).collect::<String>(), str::to_owned).trim_end().to_owned()
}

/// What a WAVEFORMATEX says, as WAV, W64, ASF and Matroska have it. `big`: with the high byte first.
pub(super) fn format(b: &[u8], big: bool) -> Result<Params> {
    let word = |i: usize| b.get(i..i + 2).map_or(0, |b| if big { u16::from_be_bytes([b[0], b[1]]) } else { u16::from_le_bytes([b[0], b[1]]) });
    let long = |i: usize| if big { u32::from(word(i)) << 16 | u32::from(word(i + 2)) } else { u32::from(word(i + 2)) << 16 | u32::from(word(i)) };
    if b.len() < 14 {
        bail!("a sound format that is cut short");
    }
    let (mut tag, channels, block, stored) = (u32::from(word(0)), word(2), word(12), word(14));
    let mut extra = b.get(18..).unwrap_or_default();
    extra = &extra[..extra.len().min(word(16).into())];
    let mut p = Params { rate: long(4), channels, bit_rate: long(8).saturating_mul(8), block: block.into(), bits: stored.min(255) as u8, ..Default::default() };
    if tag == 0xfffe && extra.len() >= 22 {
        if (1..=stored).contains(&word(18)) {
            p.bits = word(18).min(255) as u8;
        }
        // Speakers for other channels than there are say nothing.
        p.mask = Some(u64::from(long(20))).filter(|m| m.count_ones() == u32::from(channels)).unwrap_or(0);
        tag = guid(extra[6..22].try_into()?);
        extra = &extra[22..];
    }
    if channels == 0 || channels > 64 || p.rate == 0 || p.rate > 1_536_000 {
        bail!("{channels} channels at {} Hz", p.rate);
    }
    if tag == 0x1610 {
        // What Windows' own form of AAC says of the packets, before the configuration.
        extra = extra.get(12..).unwrap_or_default();
    }
    (p.tag, p.extra) = (tag, extra.to_vec());
    p.codec = Some(match tag {
        1 | 3 => {
            // A sample may take more room than its bits need.
            let bytes = match block / channels {
                n @ (1..=4 | 8) if block % channels == 0 && n >= stored.div_ceil(8) => n,
                _ => stored.div_ceil(8),
            };
            let kind = match (tag, bytes) {
                (1, 1) => PcmKind::Unsigned,
                (1, 2..=4 | 8) => PcmKind::Signed,
                (3, 4 | 8) => PcmKind::Float,
                _ => bail!("PCM of {stored} bits"),
            };
            p.extra.clear();
            Codec::Pcm(Pcm { bits: 8 * bytes as u8, kind, big })
        }
        0x50 => Codec::Mp2,
        0x55 | 0x5000_0055 => Codec::Mp3,
        0xff | 0x1600 | 0x1601 | 0x1610 | 0x706d | 0x4143 | 0xa106 => Codec::Aac,
        0x92 | 0x2000 => Codec::Ac3,
        0x2001 | 0x8 => Codec::Dts,
        EAC3 => Codec::Eac3,
        0x160 => Codec::Wma1,
        0x161 => Codec::Wma2,
        0x162 => Codec::WmaPro,
        0x163 => Codec::WmaLossless,
        _ => match NUMBERS.iter().find(|(t, _)| *t == tag) {
            Some((_, codec)) => *codec,
            None => bail!("sound of kind {tag:#06x}, which barfoo can't play"),
        },
    });
    Ok(p)
}

/// Made up, as E-AC-3 and ATRAC3plus only have a GUID.
const EAC3: u32 = 0x1_0000;
const ATRAC3P: u32 = 0x1_0001;

/// Numbers of formats that libavcodec decodes.
const NUMBERS: [(u32, Codec); 39] = [
    (0x02, other("adpcm_ms")), (0x06, other("pcm_alaw")), (0x07, other("pcm_mulaw")), (0x0a, other("wmavoice")), (0x11, other("adpcm_ima_wav")), (0x14, other("adpcm_g726")), (0x20, other("adpcm_yamaha")), (0x22, other("truespeech")),
    (0x31, other("gsm_ms")), (0x32, other("gsm_ms")), (0x38, other("amr_nb")), (0x40, other("adpcm_g726")), (0x42, other("g723_1")), (0x45, other("adpcm_g726")), (0x57, other("amr_nb")), (0x58, other("amr_wb")), (0x61, other("adpcm_ima_dk4")),
    (0x62, other("adpcm_ima_dk3")), (0x64, other("adpcm_g726")), (0x65, other("adpcm_g722")), (0x69, other("adpcm_ima_xbox")), (0x75, other("metasound")), (0x83, other("g729")), (0x111, other("g723_1")), (0x200, other("adpcm_ct")),
    (0x270, other("atrac3")), (0x28e, other("msnsiren")), (0x28f, other("adpcm_g722")), (0x401, other("imc")), (0x402, other("iac")), (0x500, other("avc")), (0x501, other("avc")), (ATRAC3P, other("atrac3p")),
    (0x1500, other("gsm_ms")), (0x1501, other("truespeech")), (0x2222, other("g729")), (0x6c75, other("pcm_mulaw")), (0x729a, other("g729")), (0xa100, other("g723_1")),
];

/// The number that a GUID of WAVEFORMATEXTENSIBLE stands for.
fn guid(b: [u8; 16]) -> u32 {
    let (head, tail) = b.split_first_chunk::<4>().unwrap();
    match (u32::from_le_bytes(*head), tail) {
        // Any number of WAVEFORMATEX, and those of ambisonic sound.
        (n @ 0..=0xffff, [0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71] | [0x21, 7, 0xd3, 0x11, 0x86, 0x44, 0xc8, 0xc1, 0xca, 0, 0, 0]) => n,
        (0xe06d_802c, _) => 0x2000,
        (0xe06d_802b, _) => 0x50,
        (0xa7fb_87af, _) => EAC3,
        (0xe923_aabf, _) => ATRAC3P,
        // None of the numbers there are.
        _ => 0xffff,
    }
}

/// The reader for the sound that is in these bytes of the file. `count`: how many samples there are, if the file says.
pub(super) fn open_sound(mut r: Reader, params: Params, from: u64, to: u64, count: Option<u64>, want: Want, tags: Tags) -> Result<Box<dyn Demux>> {
    let mut codec = params.codec;
    // DTS is known in either order of the bytes, bursts only as WAV has them.
    if let (Some(Codec::Pcm(Pcm { bits: 16, kind: PcmKind::Signed, .. })), 2) = (codec, params.channels) {
        match disc::find(&mut r, from, to)? {
            disc::Found::Paced(start) => return Ok(disc::Disc::open(r, from, to, start, |s| told(s, want, tags))?),
            disc::Found::Packed => codec = Some(Codec::Dts),
            disc::Found::Nothing => {}
        }
    }
    let Some(codec @ (Codec::Mp2 | Codec::Mp3 | Codec::Aac | Codec::Ac3 | Codec::Eac3 | Codec::Dts)) = codec else {
        return Ok(Box::new(blocks::Blocks::open(r, params, from, to, count, |s| told(s, want, tags))?));
    };
    let mut run = Run::new(r, codec, from, to);
    let params = run.begin()?;
    let mut length = run.measure(match (want, count) {
        (Want::Audio, None) => 0,
        // Enough to tell whether the file's number is about this.
        (Want::Audio, _) => 3,
        _ => 16,
    })?;
    // The file's own number, unless it is about something else.
    if let (Some(n), Some(l)) = (count.and_then(|n| i64::try_from(n).ok()), length.ticks()) {
        if n.abs_diff(l) <= l as u64 / 16 {
            length = Length::Given(n);
        }
    }
    Ok(run.done(params, length, want, tags))
}

fn told(s: Stream, want: Want, tags: Tags) -> Info {
    let tags = if want > Want::Audio { tags } else { Tags::default() };
    Info { streams: vec![s], tags: tags.fields, pictures: tags.pictures, picture_count: tags.picture_count }
}

#[cfg(test)]
pub mod tests;
