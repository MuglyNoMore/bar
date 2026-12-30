//! MP3 and AAC encoding through libavcodec: LAME as its `libmp3lame` encoder, and FFmpeg's own AAC
//! encoder. A file is written by `mux` (ID3v2 and the Xing/LAME header for MP3, an M4A container
//! for AAC); a stream gets the encoder's frames as they come.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::avcodec::check;
use crate::mux::{self, Begin};
use crate::speakers::{codec_layout, codec_order};
use anyhow::{bail, Context, Result};
use ffmpeg_sys_next as ffi;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::ptr::{null, null_mut};

/// What to encode as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spec {
    /// LAME at a constant bitrate, in kbps.
    Mp3Cbr(u32),
    /// LAME's VBR, `-V` 0 (best) to 9.
    Mp3Vbr(u32),
    /// FFmpeg's AAC encoder at a bitrate for the whole stream, in kbps.
    Aac(u32),
}

impl Spec {
    fn encoder(self) -> &'static std::ffi::CStr {
        match self {
            Spec::Mp3Cbr(_) | Spec::Mp3Vbr(_) => c"libmp3lame",
            Spec::Aac(_) => c"aac",
        }
    }

    /// The sample rates the format has.
    pub fn rates(self) -> &'static [u32] {
        match self {
            Spec::Mp3Cbr(_) | Spec::Mp3Vbr(_) => &[8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000],
            Spec::Aac(_) => &[7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000],
        }
    }
}

/// Where the encoder's frames go.
enum Out<'a> {
    Stream(&'a mut dyn Write),
    Mp3(mux::mp3::Writer<BufWriter<File>>),
    Mp4(mux::mp4::Writer<BufWriter<File>>),
}

/// An encoder taking interleaved samples left-justified in i32, as the converter's pump gives them.
pub struct Encoder<'a> {
    ctx: *mut ffi::AVCodecContext,
    /// Only used when the encoder needs a different speaker layout.
    remix: Option<Vec<Vec<f64>>>,
    frame: *mut ffi::AVFrame,
    pkt: *mut ffi::AVPacket,
    /// None until the encoder is open.
    out: Option<Out<'a>>,
    channels: usize,
    /// Frames per encoder frame.
    size: usize,
    /// Samples waiting for a whole frame.
    pending: Vec<i32>,
    /// Frames given to the encoder so far.
    sent: i64,
}

impl Encoder<'static> {
    /// Encode into the file `path`, with `tags` (FFmpeg's names, as `tags::ffmpeg_pairs` gives them).
    pub fn to_file(spec: Spec, channels: usize, mask: u32, rate: u32, tags: &[(String, String)], pictures: &[crate::demux::Picture], path: &Path) -> Result<Self> {
        let mut e = Encoder::empty(channels);
        // SAFETY: once open, the context is there and its configuration is as long as it says.
        let (priming, config, version) = unsafe {
            e.open(spec, mask, rate, matches!(spec, Spec::Aac(_)))?;
            let c = &*e.ctx;
            let config = if c.extradata.is_null() { &[][..] } else { std::slice::from_raw_parts(c.extradata, c.extradata_size.max(0) as usize) };
            (c.initial_padding.max(0) as u32, config, ffi::avcodec_version())
        };
        let encoder = format!("Lavc{}.{}.{} {}", version >> 16, version >> 8 & 255, version & 255, spec.encoder().to_string_lossy());
        let begin = Begin { rate, channels: channels as u16, frame: e.size as u32, priming, vbr: matches!(spec, Spec::Mp3Vbr(_)), config, encoder: &encoder, tags, pictures };
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let file = BufWriter::with_capacity(1 << 18, file);
        let out = match spec {
            Spec::Mp3Cbr(_) | Spec::Mp3Vbr(_) => mux::mp3::Writer::new(file, &begin).map(Out::Mp3),
            Spec::Aac(_) => mux::mp4::Writer::new(file, &begin).map(Out::Mp4),
        };
        e.out = Some(out.context("write the file's header")?);
        Ok(e)
    }
}

impl<'a> Encoder<'a> {
    /// Encode into `out` as the bare stream of frames, each written when it is made.
    pub fn to_stream(spec: Spec, channels: usize, mask: u32, rate: u32, out: &'a mut dyn Write) -> Result<Self> {
        let mut e = Encoder::empty(channels);
        // SAFETY: nothing is open yet.
        unsafe { e.open(spec, mask, rate, false)? };
        e.out = Some(Out::Stream(out));
        Ok(e)
    }

    fn empty(channels: usize) -> Self {
        Encoder {
            ctx: null_mut(), remix: None, frame: null_mut(), pkt: null_mut(), out: None, channels,
            size: 0, pending: Vec::new(), sent: 0,
        }
    }

    /// Open the encoder and what turns the pump's samples into its frames.
    unsafe fn open(&mut self, spec: Spec, mask: u32, rate: u32, global_header: bool) -> Result<()> {
        let codec = ffi::avcodec_find_encoder_by_name(spec.encoder().as_ptr());
        if codec.is_null() {
            bail!("the FFmpeg installed here has no {} encoder", spec.encoder().to_string_lossy());
        }
        let given = codec_layout(self.channels, mask);
        let usual = codec_layout(self.channels, 0);
        // The channels as they are; an encoder that hasn't that layout gets FFmpeg's usual one
        // for the count, and the audio is remixed to it.
        let mut failure = 0;
        for layout in [given, usual] {
            let ctx = ffi::avcodec_alloc_context3(codec);
            if ctx.is_null() {
                bail!("FFmpeg: out of memory");
            }
            (*ctx).sample_rate = rate as i32;
            (*ctx).time_base = ffi::AVRational { num: 1, den: rate as i32 };
            // Both candidates contain only a mask, with no owned map.
            (*ctx).ch_layout = layout;
            match spec {
                Spec::Mp3Cbr(kbps) => {
                    (*ctx).sample_fmt = ffi::AVSampleFormat::AV_SAMPLE_FMT_S32P;
                    (*ctx).bit_rate = kbps as i64 * 1000;
                }
                Spec::Mp3Vbr(v) => {
                    (*ctx).sample_fmt = ffi::AVSampleFormat::AV_SAMPLE_FMT_S32P;
                    (*ctx).flags |= ffi::AV_CODEC_FLAG_QSCALE as i32;
                    (*ctx).global_quality = v as i32 * ffi::FF_QP2LAMBDA as i32;
                }
                Spec::Aac(kbps) => {
                    (*ctx).sample_fmt = ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP;
                    (*ctx).bit_rate = kbps as i64 * 1000;
                }
            }
            if global_header {
                (*ctx).flags |= ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
            }
            failure = ffi::avcodec_open2(ctx, codec, null_mut());
            if failure >= 0 {
                self.ctx = ctx;
                break;
            }
            let mut ctx = ctx;
            ffi::avcodec_free_context(&mut ctx);
        }
        if self.ctx.is_null() {
            check(failure, &format!("start the {} encoder", spec.encoder().to_string_lossy()))?;
        }
        let ctx = self.ctx;
        use ffi::AVSampleFormat::{AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S32P};
        if !matches!((*ctx).sample_fmt, AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_FLTP) {
            bail!("unsupported encoder sample format");
        }
        self.remix = encoder_mix(&given, &(*ctx).ch_layout, self.channels)?;
        self.size = if (*ctx).frame_size > 0 { (*ctx).frame_size as usize } else { 1152 };
        self.frame = ffi::av_frame_alloc();
        self.pkt = ffi::av_packet_alloc();
        if self.frame.is_null() || self.pkt.is_null() {
            bail!("FFmpeg: out of memory");
        }
        (*self.frame).format = (*ctx).sample_fmt as i32;
        (*self.frame).sample_rate = rate as i32;
        (*self.frame).nb_samples = self.size as i32;
        check(ffi::av_channel_layout_copy(&mut (*self.frame).ch_layout, &(*ctx).ch_layout), "copy encoder layout")?;
        check(ffi::av_frame_get_buffer(self.frame, 0), "FFmpeg: out of memory")?;
        Ok(())
    }

    /// Take interleaved samples, left-justified in i32.
    pub fn write(&mut self, samples: &[i32]) -> Result<()> {
        let per = self.size * self.channels;
        let mut rest = samples;
        // Fill up what was left over, then whole frames straight from the input.
        if !self.pending.is_empty() {
            let take = (per - self.pending.len()).min(rest.len());
            self.pending.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pending.len() < per {
                return Ok(());
            }
            let whole = std::mem::take(&mut self.pending);
            self.encode(&whole)?;
            self.pending = whole;
            self.pending.clear();
        }
        let mut frames = rest.chunks_exact(per);
        for f in &mut frames {
            self.encode(f)?;
        }
        self.pending.extend_from_slice(frames.remainder());
        Ok(())
    }

    /// Give the encoder one frame's samples (fewer only at the end) and pass on what it has made.
    fn encode(&mut self, samples: &[i32]) -> Result<()> {
        if samples.len() % self.channels != 0 || samples.len() / self.channels > self.size {
            bail!("invalid encoder input frame length");
        }
        let n = (samples.len() / self.channels) as i32;
        unsafe {
            // The encoder may still hold the last frame's samples.
            check(ffi::av_frame_make_writable(self.frame), "FFmpeg: out of memory")?;
            (*self.frame).nb_samples = n;
            (*self.frame).pts = self.sent;
            self.prepare(samples)?;
            self.sent += n as i64;
            check(ffi::avcodec_send_frame(self.ctx, self.frame), "encode")?;
            self.drain()
        }
    }

    /// Fill the writable frame allocated by open, with at most self.size frames.
    unsafe fn prepare(&mut self, samples: &[i32]) -> Result<()> {
        let planes = (*self.frame).extended_data;
        let mut mixed;
        let samples = if let Some(weights) = &self.remix {
            mixed = samples.to_vec();
            crate::mlpsrc::remix(&mut mixed, 0, self.channels, weights);
            &mixed[..]
        } else {
            samples
        };
        // SAFETY: open checked the planar format and channel count. The frame
        // has room for self.size elements in each aligned plane.
        match (*self.ctx).sample_fmt {
            ffi::AVSampleFormat::AV_SAMPLE_FMT_S32P => planar(samples, self.channels, planes, |v| v),
            ffi::AVSampleFormat::AV_SAMPLE_FMT_FLTP => planar(samples, self.channels, planes, |v| v as f32 / 2147483648.0),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Write the packets the encoder has ready.
    unsafe fn drain(&mut self) -> Result<()> {
        loop {
            let r = ffi::avcodec_receive_packet(self.ctx, self.pkt);
            if r == ffi::AVERROR(ffi::EAGAIN) || r == ffi::AVERROR_EOF {
                return Ok(());
            }
            check(r, "encode")?;
            // One may hold nothing but notes on the stream.
            let len = if (*self.pkt).data.is_null() { 0 } else { (*self.pkt).size.max(0) as usize };
            let data = if len > 0 { std::slice::from_raw_parts((*self.pkt).data, len) } else { &[] };
            let wrote = match self.out.as_mut().filter(|_| len > 0) {
                Some(Out::Stream(to)) => to.write_all(data).map_err(Into::into),
                Some(Out::Mp3(to)) => to.write(data).context("write the file"),
                Some(Out::Mp4(to)) => to.write(data).context("write the file"),
                _ => Ok(()),
            };
            ffi::av_packet_unref(self.pkt);
            wrote?;
        }
    }

    /// Encode what is left and finish the file or stream.
    pub fn finish(mut self) -> Result<()> {
        let last = std::mem::take(&mut self.pending);
        if !last.is_empty() {
            self.encode(&last)?;
        }
        // SAFETY: no frame means that there are no more.
        unsafe {
            check(ffi::avcodec_send_frame(self.ctx, null()), "encode")?;
            self.drain()?;
        }
        let samples = self.sent as u64;
        let file = match self.out.take() {
            Some(Out::Stream(to)) => return Ok(to.flush()?),
            Some(Out::Mp3(to)) => to.finish(samples),
            Some(Out::Mp4(to)) => to.finish(samples),
            None => return Ok(()),
        };
        // A full disc may show only here.
        file.and_then(|mut f| Ok(f.flush()?)).context("finish the file")
    }
}

/// Use the same speaker mapping as the converter if an encoder only accepts
/// the standard layout for this channel count.
/// Both layouts must be live, including any custom channel maps.
unsafe fn encoder_mix(input: &ffi::AVChannelLayout, output: &ffi::AVChannelLayout, channels: usize) -> Result<Option<Vec<Vec<f64>>>> {
    if channels == 0 || input.nb_channels as usize != channels || output.nb_channels as usize != channels {
        bail!("unexpected encoder channel count");
    }
    if input.order == ffi::AVChannelOrder::AV_CHANNEL_ORDER_NATIVE && output.order == input.order && input.u.mask == output.u.mask {
        return Ok(None);
    }
    let (source, target) = (codec_order(input), codec_order(output));
    Ok((source != target).then(|| crate::convert::matrix(&source, &target)))
}

/// Each channel needs one writable, aligned plane with room for samples.len() / channels elements.
unsafe fn planar<T: Copy>(samples: &[i32], channels: usize, planes: *mut *mut u8, convert: impl Fn(i32) -> T) {
    /// With the number known, the compiler makes vectors of it.
    unsafe fn apart<T: Copy, const N: usize>(samples: &[i32], planes: *mut *mut u8, convert: impl Fn(i32) -> T) {
        for ch in 0..N {
            let dst = (*planes.add(ch)).cast::<T>();
            for (i, frame) in samples.as_chunks::<N>().0.iter().enumerate() {
                dst.add(i).write(convert(frame[ch]));
            }
        }
    }
    match channels {
        1 => apart::<T, 1>(samples, planes, convert),
        2 => apart::<T, 2>(samples, planes, convert),
        6 => apart::<T, 6>(samples, planes, convert),
        8 => apart::<T, 8>(samples, planes, convert),
        _ => for ch in 0..channels {
            let dst = (*planes.add(ch)).cast::<T>();
            for (i, frame) in samples.chunks_exact(channels).enumerate() {
                dst.add(i).write(convert(frame[ch]));
            }
        }
    }
}

impl Drop for Encoder<'_> {
    fn drop(&mut self) {
        unsafe {
            ffi::av_frame_free(&mut self.frame);
            ffi::av_packet_free(&mut self.pkt);
            ffi::avcodec_free_context(&mut self.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_encoder_layout_maps_sides_to_backs() {
        let sides = codec_layout(6, 0x60f);
        let backs = codec_layout(6, 0x3f);
        // SAFETY: the layouts have no external storage.
        let weights = unsafe {
            assert!(encoder_mix(&sides, &sides, 6).unwrap().is_none());
            assert!(encoder_mix(&sides, &backs, 2).is_err());
            encoder_mix(&sides, &backs, 6).unwrap().unwrap()
        };
        let mut samples = vec![1, 2, 3, 4, 5, 6];
        crate::mlpsrc::remix(&mut samples, 0, 6, &weights);
        assert_eq!(samples, [1, 2, 3, 4, 5, 6]);
    }
}
