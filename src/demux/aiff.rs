//! AIFF and AIFF-C, as far as `pcm` leaves them: also those of CDs with DTS. Apple describes both, and the types of compression with
//! QuickTime.

use super::names::{id3v2_in, Tags};
use super::riff::{is_name, open_sound, text, ODD};
use super::{other, Codec, Demux, Params, Pcm, PcmKind, Reader, Want};
use anyhow::{bail, Result};

/// A chunk with tags or a picture that is larger is passed over.
const LARGE: u64 = 64 << 20;

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let mut tags = super::names::id3v2(&mut r, want)?;
    let head: [u8; 12] = r.array()?;
    let compressed = &head[8..] == b"AIFC";
    if !head.starts_with(b"FORM") || !compressed && &head[8..] != b"AIFF" {
        bail!("not an AIFF file");
    }
    let mut own = Tags::default();
    let (mut format, mut sound, mut speakers, mut header) = (None, None, None, None);
    let mut odd = 0;
    while r.left() >= 8 && odd < ODD {
        let name: [u8; 4] = r.array()?;
        // So many tags are damage as well.
        odd += u32::from(!is_name(&name) || matches!(&name, b"NAME" | b"AUTH" | b"ANNO" | b"(c) " | b"ID3 "));
        let size = u64::from(r.be32()?);
        let at = r.at();
        let end = (at + size).min(r.len());
        let len = end - at;
        match &name {
            b"COMM" if format.is_none() => format = Some(common(&r.bytes(len.min(1 << 16))?, compressed)?),
            b"SSND" if len >= 8 && sound.is_none() => {
                // Bytes to pass over, and the size of blocks on a disk, which nobody uses.
                let from = r.at() + 8 + u64::from(r.be32()?);
                sound = Some((from.min(end), end));
            }
            b"CHAN" if speakers.is_none() => speakers = Some(super::mp4::chan(&r.bytes(len.min(1 << 12))?)),
            b"wave" if header.is_none() => header = Some(r.bytes(len.min(1 << 16))?),
            b"NAME" | b"AUTH" | b"ANNO" | b"(c) " if want > Want::Audio && len <= LARGE => {
                let key = match &name {
                    b"NAME" => "title",
                    b"AUTH" => "author",
                    b"ANNO" => "comment",
                    _ => "copyright",
                };
                let value = text(&r.bytes(len)?);
                if !value.is_empty() && own.fields.len() < super::names::MOST {
                    own.fields.push((key.into(), value));
                }
            }
            b"ID3 " if want > Want::Audio && len <= LARGE => own.add(id3v2_in(&r.bytes(len)?, want)),
            _ => {}
        }
        // Whatever names the speakers may lie behind the sound.
        if want == Want::Audio && sound.is_some() && format.as_ref().is_some_and(|(p, _): &(Params, u32)| p.block > 0 && (p.channels <= 2 || speakers.is_some())) {
            break;
        }
        r.seek(end + (len & 1))?;
    }
    let (Some((mut params, count)), Some((from, to))) = (format, sound) else { bail!("an AIFF file without sound") };
    params.order = speakers.filter(|s| s.len() == usize::from(params.channels)).unwrap_or_default();
    params.mask = super::mp4::set(&params.order);
    let mut samples = None;
    if matches!(params.codec, Some(Codec::Other("qdm2" | "qdmc"))) {
        // The decoder's header, with a block's samples and bytes.
        let Some(h) = header.filter(|h: &Vec<u8>| h.len() >= 48) else { bail!("QDesign's sound without its header") };
        let long = |i: usize| u64::from(u32::from_be_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]]));
        let (each, block) = (long(36).max(1), long(44));
        params.block = block as u32;
        params.bit_rate = (8 * block * u64::from(params.rate) / each).min(u32::MAX.into()) as u32;
        samples = Some(u64::from(count).saturating_mul(each));
        params.extra = h;
    }
    own.add(std::mem::take(&mut tags));
    // There may be more in the chunk than the sound.
    let to = if count > 0 && params.block > 0 { to.min(from.saturating_add(u64::from(count) * u64::from(params.block))) } else { to };
    open_sound(r, params, from, to, samples, want, own)
}

/// The `COMM` chunk: what the sound is, and how many blocks of it there are.
fn common(b: &[u8], compressed: bool) -> Result<(Params, u32)> {
    let Some(head) = b.first_chunk::<18>() else { bail!("an AIFF format that is cut short") };
    let word = |i: usize| u16::from_be_bytes([head[i], head[i + 1]]);
    let (channels, count, bits) = (word(0), u32::from(word(2)) << 16 | u32::from(word(4)), word(6));
    // Extended precision: 15 bits of exponent, 64 of fraction with the leading one.
    let fraction = u64::from_be_bytes(*head.last_chunk().unwrap());
    let rate = match (word(8) & 0x7fff).checked_sub(16383) {
        Some(n @ 0..=30) => ((fraction >> (62 - n)) + 1 >> 1) as u32,
        _ => 0,
    };
    if channels == 0 || channels > 64 || rate == 0 || rate > 1_536_000 {
        bail!("{channels} channels at {rate} Hz");
    }
    let code = match b.get(18..22) {
        Some(c) if compressed => c,
        _ => b"NONE",
    };
    let bytes = bits.div_ceil(8);
    let pcm = |kind, bytes: u16, big| Ok((Codec::Pcm(Pcm { bits: 8 * bytes as u8, kind, big }), bytes));
    let known = match (code, bytes) {
        (b"NONE" | b"twos", 1..=4) => pcm(PcmKind::Signed, bytes, true),
        (b"sowt", 1..=4) => pcm(PcmKind::Signed, bytes, false),
        (b"raw ", 0..=1) => pcm(PcmKind::Unsigned, 1, true),
        (b"in24", _) => pcm(PcmKind::Signed, 3, true),
        (b"in32", _) => pcm(PcmKind::Signed, 4, true),
        (b"42ni", _) => pcm(PcmKind::Signed, 3, false),
        (b"23ni", _) => pcm(PcmKind::Signed, 4, false),
        (b"fl32" | b"FL32", _) => pcm(PcmKind::Float, 4, true),
        (b"fl64" | b"FL64", _) => pcm(PcmKind::Float, 8, true),
        (b"ulaw" | b"ULAW", _) => Ok((const { other("pcm_mulaw") }, 1)),
        (b"alaw" | b"ALAW", _) => Ok((const { other("pcm_alaw") }, 1)),
        (b"ima4", _) => Ok((const { other("adpcm_ima_qt") }, 34)),
        (b"MAC3", _) => Ok((const { other("mace3") }, 2)),
        (b"MAC6", _) => Ok((const { other("mace6") }, 1)),
        (b"SDX2", _) => Ok((const { other("sdx2_dpcm") }, 1)),
        // A block is a sample of both here, too, though a byte has two.
        (b"G722", _) => Ok((const { other("adpcm_g722") }, 1)),
        // Another chunk says how large their blocks are.
        (b"QDM2", _) => Ok((const { other("qdm2") }, 0)),
        (b"QDMC", _) => Ok((const { other("qdmc") }, 0)),
        (b"GSM ", _) if channels == 1 => Ok((const { other("gsm") }, 33)),
        _ => Err(()),
    };
    let Ok((codec, each)) = known else {
        bail!("AIFF sound of kind {:?} with {bits} bits, which barfoo can't play", String::from_utf8_lossy(code));
    };
    let block = u32::from(each) * u32::from(channels);
    let bits = match codec {
        Codec::Pcm(s) if bits == 0 => s.bits.into(),
        Codec::Pcm(s) => bits.min(s.bits.into()),
        Codec::Other("adpcm_ima_qt" | "adpcm_g722") => 4,
        Codec::Other("pcm_mulaw" | "pcm_alaw" | "sdx2_dpcm") => 8,
        _ => bits,
    };
    Ok((Params { codec: Some(codec), rate, channels, bits: bits.min(64) as u8, block, bit_rate: 0, ..Default::default() }, count))
}
