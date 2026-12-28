//! Copy compressed packets with libavformat. Only a completed file replaces the original.
use super::{edit, ext, ffmpeg_pairs, replace, vorbis_changes, with_partners, Fields};
use anyhow::{bail, ensure, Context, Result};
use ffmpeg_next as ff;
use std::path::Path;

pub(super) enum Edit<'a> {
    FastStart,
    RemoveAll,
    RemovePictures,
    Rewrite,
    Update(&'a Fields, &'a Fields),
}

pub(super) fn remux(path: &str, edit: Edit<'_>) -> Result<()> {
    let format = match ext(path).as_str() {
        "m4a" => "ipod",
        "mp4" => "mp4",
        _ => "ogg",
    };
    replace(path, |from, to| {
        copy(&crate::vfs::plain(from.to_owned()), &crate::vfs::plain(to.to_owned()), format, &edit)?;
        if format != "ogg" {
            // Restore even the atoms the muxer doesn't know. On removal keep only gapless timing.
            edit::restore_mp4(from, to, !matches!(edit, Edit::RemoveAll))?;
        }
        Ok(())
    })
}

/// Ogg comments belong to the audio stream. Remove aliases before setting the new values.
fn updated(original: ff::DictionaryRef<'_>, current: &Fields, changes: &Fields) -> Result<ff::Dictionary<'static>> {
    let (remove, _) = vorbis_changes(changes);
    let pairs = ffmpeg_pairs(&with_partners(current, changes));
    let mut tags: ff::Dictionary = original.iter().filter(|(k, _)| {
        !remove.iter().any(|r| r.eq_ignore_ascii_case(k)) && !pairs.iter().any(|(r, _)| r.eq_ignore_ascii_case(k))
    }).collect();
    for (key, value) in pairs {
        if !value.is_empty() {
            ensure!(!key.contains('\0'), "invalid tag name");
            tags.set(&key, &value);
        }
    }
    Ok(tags)
}

/// The Ogg reader turns METADATA_BLOCK_PICTURE comments into attached streams. The
/// writer only accepts them as comments. Restore the type, description and image bytes.
fn ogg_pictures(input: &ff::format::context::Input, dst: &mut ff::StreamMut<'_>) -> Result<()> {
    use lofty::picture::{Picture, PictureInformation, PictureType};
    // libavformat exposes the ID3/FLAC picture type as a name in the stream's comment.
    let kinds = [
        "Other", "32x32 pixels 'file icon'", "Other file icon", "Cover (front)", "Cover (back)",
        "Leaflet page", "Media (e.g. label side of CD)", "Lead artist/lead performer/soloist",
        "Artist/performer", "Conductor", "Band/Orchestra", "Composer", "Lyricist/text writer",
        "Recording Location", "During recording", "During performance", "Movie/video screen capture",
        "A bright coloured fish", "Illustration", "Band/artist logotype", "Publisher/Studio logotype",
    ];
    for stream in input.streams().filter(|s| s.disposition().contains(ff::format::stream::Disposition::ATTACHED_PIC)) {
        let tags = stream.metadata();
        let kind = tags.get("comment").and_then(|v| kinds.iter().position(|&name| name == v)).unwrap_or(0);
        // SAFETY: the packet's bytes belong to the open input and are copied by from_reader.
        let packet = unsafe { &(*stream.as_ptr()).attached_pic };
        ensure!(!packet.data.is_null() && packet.size > 0, "empty picture");
        let mut data = unsafe { std::slice::from_raw_parts(packet.data, packet.size as usize) };
        let mut picture = Picture::from_reader(&mut data).context("read Ogg picture")?;
        picture.set_pic_type(PictureType::from_u8(kind as u8));
        picture.set_description(tags.get("title").map(String::from));
        let info = PictureInformation::from_picture(&picture).unwrap_or_default();
        let encoded = std::ffi::CString::new(picture.as_flac_bytes(info, true))?;
        // Keep multiple pictures under the same key. av_dict_set copies the string.
        let r = unsafe {
            ff::ffi::av_dict_set(&mut (*dst.as_mut_ptr()).metadata, c"METADATA_BLOCK_PICTURE".as_ptr(),
                encoded.as_ptr(), ff::ffi::AV_DICT_MULTIKEY as i32)
        };
        if r < 0 {
            bail!("copy Ogg picture: {}", ff::Error::from(r));
        }
    }
    Ok(())
}

fn copy(from: &Path, to: &Path, format: &str, edit: &Edit<'_>) -> Result<()> {
    use ff::media::Type;
    ensure!(from.to_str().is_some() && to.to_str().is_some(), "invalid file name");
    let mut input = ff::format::input(from).context("read streams")?;
    let mut output = ff::format::output_as(to, format).context("open output")?;
    let keep = !matches!(edit, Edit::RemoveAll);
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
            let metadata = match edit {
                Edit::Update(current, changes) if kind == Type::Audio && audio.is_none() => updated(src.metadata(), current, changes)?,
                _ => src.metadata().to_owned(),
            };
            dst.set_metadata(metadata);
            if format == "ogg" && kind == Type::Audio && audio.is_none() && !matches!(edit, Edit::RemovePictures) {
                ogg_pictures(&input, &mut dst)?;
            }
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
