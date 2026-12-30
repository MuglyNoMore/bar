//! MP3 and MP2 files: tags, a frame that says how long it is, and frames.

use super::bare::Run;
use super::frames::mpeg::Header;
use super::names::{self, Tags};
use super::{Codec, Demux, Length, Reader, Want};
use anyhow::Result;

/// What a decoder of layer III is behind.
const DECODER: i64 = 529;

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    // How much silence iTunes put around the sound stands in a tag.
    let mut tags = names::id3v2(&mut r, want.max(Want::Tags))?;
    let from = r.at();
    let behind = names::behind(&mut r, from, want)?;
    let mut run = Run::new(r, Codec::Mp3, from, behind.end);
    let (first, at) = run.first()?;
    let told = Header::parse(&first.data).filter(|h| h.layer == 3).and_then(|h| Told::parse(&first.data, &h));
    if told.is_some() {
        let next = at + first.data.len() as u64;
        run.begin_at(0, next)?;
    }
    let size = behind.end - at;
    let params = run.begin()?;
    let spf = i64::from(if params.rate < 32_000 { 576 } else { 1152 });
    // With many more bytes than it counts it is the first of several files that were put together.
    let told = told.unwrap_or_default();
    let single = told.bytes == 0 || size <= told.bytes + told.bytes / 16;
    let whole = Some(i64::from(told.frames) * spf).filter(|w| single && *w > 0);
    let silence = told.silence.map(|(before, after)| (before + DECODER, whole.map(|w| (w - before - after).min(w - before - DECODER))));
    let silence = silence.or_else(|| {
        let (before, sound, after) = itunes(&tags)?;
        (before <= 16_384 && sound > 0 && whole.is_none_or(|w| w == before + sound + after)).then_some((before, Some(sound).filter(|_| single)))
    });
    let (lead, length) = silence.unwrap_or((0, None));
    let next = run.place();
    run.begin_at(-lead, next)?;
    let length = match (length, whole) {
        // More than two frames that it doesn't count are heard, too.
        (Some(l), _) if told.bytes == 0 || size <= told.bytes + 2 * 1441 => Length::Exact(l.max(0)),
        (_, Some(w)) => Length::Given(w - lead),
        _ => run.measure(if want == Want::Audio { 0 } else { 16 })?,
    };
    tags.add(behind.ape.unwrap_or_default());
    tags.add(behind.id3v1.unwrap_or_default());
    Ok(run.done(params, length, want, tags))
}

/// What the first frame says of the others instead of being one of them.
#[derive(Default)]
struct Told {
    /// Without itself; 0 where it doesn't say.
    frames: u32,
    /// With itself.
    bytes: u64,
    /// Samples that an encoder put before the sound and behind it.
    silence: Option<(i64, i64)>,
}

impl Told {
    fn parse(frame: &[u8], h: &Header) -> Option<Told> {
        let be = |at: usize, n: usize| Some(frame.get(at..at + n)?.iter().fold(0u32, |v, b| v << 8 | u32::from(*b)));
        if frame.get(36..40) == Some(b"VBRI") {
            // Its version, a delay that isn't one and the quality come first.
            return Some(Told { bytes: be(46, 4).unwrap_or(0).into(), frames: be(50, 4).unwrap_or(0), silence: None });
        }
        let mut at = h.xing();
        if !matches!(frame.get(at..at + 4), Some(b"Xing" | b"Info")) {
            return None;
        }
        let flags = be(at + 4, 4)?;
        at += 8;
        let mut field = |bit: u32, size: usize| {
            let v = be(at, 4).filter(|_| flags & bit != 0);
            at += if flags & bit != 0 { size } else { 0 };
            v.unwrap_or(0)
        };
        let (frames, bytes) = (field(1, 4), field(2, 4));
        // A table to seek by, and the quality.
        let _ = (field(4, 100), field(8, 4));
        let silence = frame.get(at..at + 4).filter(|e| [&b"LAME"[..], b"Lavf", b"Lavc"].contains(e)).and_then(|_| be(at + 21, 3));
        Some(Told { frames, bytes: bytes.into(), silence: silence.map(|v| (i64::from(v >> 12), i64::from(v & 0xfff))) })
    }
}

/// iTunes' numbers: samples before the sound, those of a decoder included, of the sound, and behind it.
fn itunes(tags: &Tags) -> Option<(i64, i64, i64)> {
    let value = tags.fields.iter().find(|(n, _)| n.to_ascii_lowercase().trim_start_matches("comment-").starts_with("itunsmpb"))?;
    let mut n = value.1.split_ascii_whitespace().skip(1).map(|v| i64::from_str_radix(v, 16).ok());
    let (before, after, sound) = (n.next()??, n.next()??, n.next()??);
    ((0..1 << 40).contains(&sound) && (0..1 << 32).contains(&after) && before >= 0).then_some((before, sound, after))
}
