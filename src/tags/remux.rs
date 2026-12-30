//! Copy compressed packets with libavformat. Only a completed file replaces the original.
use super::{edit, ext, replace};
use anyhow::{bail, ensure, Context, Result};
use ffmpeg_next as ff;
use std::path::Path;

pub(super) enum Edit {
    FastStart,
    RemoveAll,
    /// Only these tags, in FFmpeg's names.
    Only(Vec<(String, String)>),
}

pub(super) fn remux(path: &str, edit: Edit) -> Result<()> {
    if super::mp4::change(path, matches!(edit, Edit::RemoveAll))? { return Ok(()); }
    let format = match ext(path).as_str() {
        "m4a" => "ipod",
        _ => "mp4",
    };
    replace(path, |from, to| {
        copy(&crate::vfs::plain(from.to_owned()), &crate::vfs::plain(to.to_owned()), format, &edit)?;
        edit::restore_mp4(from, to, !matches!(edit, Edit::RemoveAll))
    })
}

/// Put a FLAC file's audio into a Matroska file, with `tags` (as `ffmpeg_pairs` gives them).
pub fn flac_to_mka(from: &Path, to: &Path, tags: &[(String, String)]) -> Result<()> {
    copy(&crate::vfs::plain(from.to_owned()), &crate::vfs::plain(to.to_owned()), "matroska", &Edit::Only(tags.to_vec()))
}

fn copy(from: &Path, to: &Path, format: &str, edit: &Edit) -> Result<()> {
    use ff::media::Type;
    ensure!(from.to_str().is_some() && to.to_str().is_some(), "invalid file name");
    let mut input = ff::format::input(from).context("read streams")?;
    let mut output = ff::format::output_as(to, format).context("open output")?;
    let keep = matches!(edit, Edit::FastStart);
    if let Edit::Only(tags) = edit {
        let mut all = ff::Dictionary::new();
        tags.iter().filter(|(_, v)| !v.is_empty()).for_each(|(k, v)| all.set(k, v));
        output.set_metadata(all);
    }
    if keep {
        output.set_metadata(input.metadata().to_owned());
        for c in input.chapters() {
            let title = c.metadata().get("title").unwrap_or("").to_string();
            output.add_chapter(c.id(), c.time_base(), c.start(), c.end(), title)?;
        }
    }

    let mut streams = vec![None; input.nb_streams() as usize];
    let mut audio = None;
    for src in input.streams() {
        let kind = src.parameters().medium();
        let picture = src.disposition().contains(ff::format::stream::Disposition::ATTACHED_PIC);
        // MP4 artwork comes back with the original atoms. The muxer recreates the chapter track.
        let chapter = kind == Type::Data && input.nb_chapters() > 0
            && unsafe { (*src.parameters().as_ptr()).codec_tag } == u32::from_le_bytes(*b"text");
        if chapter || picture {
            continue;
        }
        let mut dst = output.add_stream(ff::encoder::find(ff::codec::Id::None))?;
        dst.set_parameters(src.parameters());
        dst.set_time_base(src.time_base());
        // SAFETY: both streams belong to live contexts. Let the output muxer choose its own fourcc.
        unsafe {
            (*dst.parameters().as_mut_ptr()).codec_tag = 0;
            (*dst.as_mut_ptr()).disposition = (*src.as_ptr()).disposition;
        }
        if keep {
            dst.set_metadata(src.metadata().to_owned());
        }
        if kind == Type::Audio {
            audio.get_or_insert(src.index());
        }
        streams[src.index()] = Some(dst.index());
    }
    let audio = audio.context("no audio stream")?;
    let mut options = ff::Dictionary::new();
    if matches!(edit, Edit::FastStart) {
        options.set("movflags", "+faststart");
    }
    output.write_header_with(options).context("write header")?;

    // The muxer may change time bases when it writes the header. Read explicitly so an
    // I/O error can't be mistaken for end of file by the packet iterator.
    let mut heard = false;
    loop {
        let mut packet = ff::Packet::empty();
        match packet.read(&mut input) {
            Ok(()) => {}
            Err(ff::Error::Eof) => break,
            Err(e) => bail!("read packet: {e}"),
        }
        let i = packet.stream();
        let Some(&target) = streams.get(i) else { bail!("new stream while copying") };
        let Some(j) = target else { continue };
        ensure!(!packet.is_corrupt(), "corrupt packet");
        heard |= i == audio;
        packet.rescale_ts(input.stream(i).unwrap().time_base(), output.stream(j).unwrap().time_base());
        packet.set_position(-1);
        packet.set_stream(j);
        packet.write_interleaved(&mut output).context("copy packet")?;
    }
    ensure!(heard, "no audio packets");
    output.write_trailer().context("finish output")?;
    // A full disk can surface only at close. avio_closep clears pb so Drop won't close it twice.
    // SAFETY: both file contexts and their AVIO buffers are still live.
    unsafe {
        for io in [(*input.as_ptr()).pb, (*output.as_ptr()).pb] {
            if !io.is_null() && (*io).error < 0 {
                bail!("file I/O: {}", ff::Error::from((*io).error));
            }
        }
        let closed = ff::ffi::avio_closep(&mut (*output.as_mut_ptr()).pb);
        if closed < 0 {
            bail!("close output: {}", ff::Error::from(closed));
        }
    }
    Ok(())
}
