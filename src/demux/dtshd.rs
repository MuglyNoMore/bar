//! The files DTS's own encoder writes: chunks, one of which is the stream and one says how long it is to be heard.

use super::bare::Run;
use super::names::Tags;
use super::{Codec, Demux, Length, Reader, Want};
use anyhow::{Context, Result};

pub fn open(mut r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    let (mut told, mut stream) = (None, None);
    // The real ones have five.
    for _ in 0..1000 {
        if r.left() < 16 {
            break;
        }
        let (name, size) = (r.array::<8>()?, r.be64()?);
        let at = r.at();
        match &name {
            b"AUPR-HDR" if (21..=r.left()).contains(&size) => {
                r.skip(3)?;
                let rate = i64::from(r.be24()?);
                // Frames, and samples in each.
                r.skip(4 + 2)?;
                let sound = i64::from(r.u8()?) << 32 | i64::from(r.be32()?);
                r.skip(2)?;
                told = Some((rate, sound, i64::from(r.be16()?)));
            }
            b"STRMDATA" if stream.is_none() => stream = Some((at, at.saturating_add(size).min(r.len()))),
            _ => {}
        }
        match at.checked_add(size).filter(|to| size >= 4 && *to < r.len()) {
            Some(to) => r.seek(to)?,
            None => break,
        }
    }
    let (from, to) = stream.context("a DTS-HD file without its sound")?;
    let mut run = Run::new(r, Codec::Dts, from, to);
    let params = run.begin()?;
    let length = match told.filter(|(rate, sound, _)| *rate > 0 && *sound > 0) {
        Some((rate, sound, delay)) => {
            let ticks = |n: i64| n * i64::from(params.rate) / rate;
            let first = run.place();
            run.begin_at(-ticks(delay), first)?;
            Length::Exact(ticks(sound))
        }
        None => run.measure(if want == Want::Audio { 0 } else { 16 })?,
    };
    Ok(run.done(params, length, want, Tags::default()))
}
