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

/// Put the audio of any file into a Matroska file as it is, with `tags`.
pub fn audio_to_mka(from: &Path, to: &Path, tags: &[(String, String)]) -> Result<()> {
    flac_to_mka(from, to, tags)
}

/// A Matroska file of one audio track, made from packets.
pub struct Mka {
    output: ff::format::context::Output,
    /// Of the file, in seconds.
    base: f64,
}

impl Mka {
    /// For a stream of this codec, rate and these speakers (FFmpeg's channel ids).
    pub fn create(to: &Path, tags: &[(String, String)], id: ff::codec::Id, rate: u32, chmap: &[i32]) -> Result<Self> {
        let mut par = ff::codec::Parameters::new();
        let known = chmap.iter().all(|c| (0..18).contains(c));
        let mask = if known { chmap.iter().fold(0u64, |m, c| m | 1 << c) } else { 0 };
        // SAFETY: the parameters are ours, and the layout is copied into them.
        unsafe {
            let p = par.as_mut_ptr();
            (*p).codec_type = ff::ffi::AVMediaType::AVMEDIA_TYPE_AUDIO;
            (*p).codec_id = id.into();
            (*p).sample_rate = rate as i32;
            if mask.count_ones() as usize != chmap.len() || ff::ffi::av_channel_layout_from_mask(&mut (*p).ch_layout, mask) < 0 {
                ff::ffi::av_channel_layout_default(&mut (*p).ch_layout, chmap.len() as i32);
            }
        }
        Self::with(to, tags, par)
    }

    /// For a stream as it is in another file.
    pub fn with(to: &Path, tags: &[(String, String)], par: ff::codec::Parameters) -> Result<Self> {
        let to = crate::vfs::plain(to.to_owned());
        ensure!(to.to_str().is_some(), "invalid file name");
        let mut output = ff::format::output_as(&to, "matroska").context("open output")?;
        output.set_metadata(dictionary(tags));
        let mut st = output.add_stream(ff::encoder::find(ff::codec::Id::None))?;
        st.set_parameters(par);
        // SAFETY: the stream belongs to a live context.
        unsafe { (*st.parameters().as_mut_ptr()).codec_tag = 0 };
        output.write_header().context("Matroska can't hold this audio")?;
        let base = f64::from(output.stream(0).unwrap().time_base());
        Ok(Mka { output, base })
    }

    /// Add a packet that starts at `at` and lasts `length`, in seconds. `key`: playing can begin with it.
    pub fn write(&mut self, data: &[u8], at: f64, length: f64, key: bool) -> Result<()> {
        let mut packet = ff::Packet::copy(data);
        let at = (at / self.base).round() as i64;
        packet.set_pts(Some(at));
        packet.set_dts(Some(at));
        packet.set_duration((length / self.base).round() as i64);
        packet.set_stream(0);
        if key {
            packet.set_flags(ff::packet::Flags::KEY);
        }
        packet.write_interleaved(&mut self.output).context("write the file")?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.output.write_trailer().context("finish output")?;
        close(&mut self.output)
    }
}

/// A full disk can surface only at close. avio_closep clears pb so Drop won't close it twice.
fn close(output: &mut ff::format::context::Output) -> Result<()> {
    // SAFETY: the file context and its AVIO buffer are still live.
    unsafe {
        let io = (*output.as_ptr()).pb;
        if !io.is_null() && (*io).error < 0 {
            bail!("file I/O: {}", ff::Error::from((*io).error));
        }
        let closed = ff::ffi::avio_closep(&mut (*output.as_mut_ptr()).pb);
        if closed < 0 {
            bail!("close output: {}", ff::Error::from(closed));
        }
    }
    Ok(())
}

fn dictionary(tags: &[(String, String)]) -> ff::Dictionary<'static> {
    let mut all = ff::Dictionary::new();
    tags.iter().filter(|(_, v)| !v.is_empty()).for_each(|(k, v)| all.set(k, v));
    all
}

fn copy(from: &Path, to: &Path, format: &str, edit: &Edit) -> Result<()> {
    use ff::media::Type;
    ensure!(from.to_str().is_some() && to.to_str().is_some(), "invalid file name");
    let mut input = ff::format::input(from).context("read streams")?;
    let mut output = ff::format::output_as(to, format).context("open output")?;
    let keep = matches!(edit, Edit::FastStart);
    if let Edit::Only(tags) = edit {
        output.set_metadata(dictionary(tags));
    }
    if keep {
        output.set_metadata(input.metadata().to_owned());
        for c in input.chapters() {
            let title = c.metadata().get("title").unwrap_or("").to_string();
            output.add_chapter(c.id(), c.time_base(), c.start(), c.end(), title)?;
        }
    }

    // Of a file with several, the audio track that is played.
    let only = matches!(edit, Edit::Only(_)).then(|| input.streams().best(Type::Audio).map(|s| s.index()));
    let mut streams = vec![None; input.nb_streams() as usize];
    let mut audio = None;
    for src in input.streams() {
        let kind = src.parameters().medium();
        let picture = src.disposition().contains(ff::format::stream::Disposition::ATTACHED_PIC);
        // MP4 artwork comes back with the original atoms. The muxer recreates the chapter track.
        let chapter = kind == Type::Data && input.nb_chapters() > 0
            && unsafe { (*src.parameters().as_ptr()).codec_tag } == u32::from_le_bytes(*b"text");
        if chapter || picture || only.is_some_and(|i| i != Some(src.index())) {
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
    // SAFETY: the context and its AVIO buffer are still live.
    unsafe {
        let io = (*input.as_ptr()).pb;
        if !io.is_null() && (*io).error < 0 {
            bail!("file I/O: {}", ff::Error::from((*io).error));
        }
    }
    close(&mut output)
}
