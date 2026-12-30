//! libavcodec, for the lossy codecs barfoo doesn't decode itself. The only place that knows its types.
//!
//! It gets no skip counts and gives its frames whole (`AV_CODEC_FLAG2_SKIP_MANUAL`): what is before time 0 or past the end is
//! taken off here, by the times of the packets.

use crate::demux::{Codec, Length, Packet, Params, Stream};
use anyhow::{anyhow, bail, Result};
use ffmpeg_sys_next as ff;
use std::ffi::{CStr, CString};
use std::ptr::null_mut;

/// What a frame's samples are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample {
    U8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

pub struct Decoder {
    ctx: *mut ff::AVCodecContext,
    frame: *mut ff::AVFrame,
    packet: *mut ff::AVPacket,
    codec: Option<Codec>,
    clock: u32,
    length: Option<i64>,
    /// The end the last packet named.
    end: Option<i64>,
    /// Where the next frame falls, in its own samples, unless it says otherwise.
    at: Option<i64>,
    /// The first packet's time since the start or a seek: WMA Pro's decoder tells none.
    first: Option<i64>,
    /// Samples still to be dropped because the decoder asked: it may want more than a frame has.
    drop: i64,
    /// What is heard of the frame received last.
    now: Option<Heard>,
    /// To open it again with, for codecs that `reset` does so for.
    again: Option<Box<Params>>,
}
// SAFETY: nothing in them belongs to a thread.
unsafe impl Send for Decoder {}

#[derive(Clone, Copy)]
struct Heard {
    sample: Sample,
    planar: bool,
    from: usize,
    len: usize,
    at: Option<i64>,
}

/// What came of asking for a frame.
pub enum Got<'a> {
    Frame(Audio<'a>),
    /// It wants another packet first.
    More,
    End,
    /// Damaged data: it can be asked again.
    Failed(String),
}

/// A frame, or what of it is to be heard.
pub struct Audio<'a> {
    f: &'a ff::AVFrame,
    pub sample: Sample,
    pub planar: bool,
    pub channels: usize,
    pub rate: u32,
    from: usize,
    pub len: usize,
    /// The bits of the source, where the decoder says (0: it doesn't).
    pub raw_bits: u16,
    /// The first sample's place in the stream, counted in samples from what is heard first; None where no time ever came.
    pub at: Option<i64>,
    /// The same in seconds by the packet's own time, where it has one: not rounded to a whole sample.
    pub secs: Option<f64>,
}

fn text(e: i32) -> String {
    let mut b = [0; 128];
    // SAFETY: `b` is as long as it says, and ends in 0 afterwards.
    unsafe {
        ff::av_strerror(e, b.as_mut_ptr(), b.len());
        CStr::from_ptr(b.as_ptr()).to_string_lossy().into_owned()
    }
}

/// An error of libavcodec's as one of ours.
pub fn check(e: i32, what: &str) -> Result<i32> {
    if e < 0 { bail!("{what}: {}", text(e)) } else { Ok(e) }
}

/// Only errors, on standard error. Call it once, before anything else.
pub fn init() {
    // SAFETY: sets a number.
    unsafe { ff::av_log_set_level(ff::AV_LOG_ERROR) }
}

/// libavcodec's number for a codec, by its name.
fn id(codec: Codec) -> Result<ff::AVCodecID> {
    let name = CString::new(codec.name())?;
    // SAFETY: the name ends in 0; what comes back is a constant.
    unsafe { ff::avcodec_descriptor_get_by_name(name.as_ptr()).as_ref() }.map(|d| d.id).ok_or_else(|| anyhow!("FFmpeg doesn't know {}", codec.name()))
}

/// What libavcodec calls the decoder that it takes for a codec: for Opus there are two, whose sound isn't the same to the last bit.
#[cfg(test)]
pub fn decoder_name(codec: Codec) -> Option<String> {
    // SAFETY: what comes back is a constant, and so is its name.
    unsafe { ff::avcodec_find_decoder(id(codec).ok()?).as_ref().map(|d| std::ffi::CStr::from_ptr(d.name).to_str().unwrap().into()) }
}

impl Decoder {
    pub fn new(s: &Stream) -> Result<Self> {
        Self::open(&s.params, s.clock, if let Length::Exact(l) = s.length { Some(l) } else { None })
    }

    /// `clock`: the ticks a second of the packets' times. `length`: what is after it isn't heard.
    pub fn open(p: &Params, clock: u32, length: Option<i64>) -> Result<Self> {
        let codec = p.codec.ok_or_else(|| anyhow!("no codec given"))?;
        let id = id(codec)?;
        // SAFETY: all are allocated here and checked; `d` frees them whatever happens from there on.
        unsafe {
            let decoder = ff::avcodec_find_decoder(id);
            if decoder.is_null() {
                bail!("the FFmpeg installed here has no {} decoder", codec.name());
            }
            let d = Decoder { ctx: ff::avcodec_alloc_context3(decoder), frame: ff::av_frame_alloc(), packet: ff::av_packet_alloc(), codec: Some(codec), clock: clock.max(1), length, end: None, at: None, first: None, drop: 0, now: None, again: (codec == Codec::Musepack7).then(|| Box::new(p.clone())) };
            let mut par = ff::avcodec_parameters_alloc();
            if d.ctx.is_null() || d.frame.is_null() || d.packet.is_null() || par.is_null() {
                bail!("out of memory");
            }
            let q = &mut *par;
            q.codec_type = ff::AVMediaType::AVMEDIA_TYPE_AUDIO;
            q.codec_id = id;
            q.codec_tag = p.tag;
            q.sample_rate = p.rate as i32;
            q.bit_rate = p.bit_rate.into();
            q.block_align = p.block as i32;
            q.bits_per_coded_sample = p.bits.into();
            q.ch_layout = crate::speakers::codec_layout(p.channels.into(), p.mask.try_into().unwrap_or(0));
            if !p.extra.is_empty() {
                // av_malloc's memory with zeros behind it, which `avcodec_parameters_free` frees.
                q.extradata = ff::av_mallocz(p.extra.len() + ff::AV_INPUT_BUFFER_PADDING_SIZE as usize).cast();
                if !q.extradata.is_null() {
                    q.extradata.copy_from_nonoverlapping(p.extra.as_ptr(), p.extra.len());
                    q.extradata_size = p.extra.len() as i32;
                }
            }
            let set = ff::avcodec_parameters_to_context(d.ctx, par);
            ff::avcodec_parameters_free(&mut par);
            check(set, "set up the decoder")?;
            let c = &mut *d.ctx;
            c.pkt_timebase = ff::AVRational { num: 1, den: clock.max(1) as i32 };
            c.flags2 |= ff::AV_CODEC_FLAG2_SKIP_MANUAL as i32;
            c.thread_count = 1;
            if codec == Codec::Opus {
                // libopus gives 16 bits unless asked.
                c.request_sample_fmt = ff::AVSampleFormat::AV_SAMPLE_FMT_FLT;
            }
            check(ff::avcodec_open2(d.ctx, decoder, null_mut()), &format!("start the {} decoder", codec.name()))?;
            Ok(d)
        }
    }

    pub fn send(&mut self, p: &Packet) -> bool {
        self.end = p.end;
        self.send_data(&p.data, p.time)
    }

    /// False: it won't have the packet, which is damaged. Everything `receive` has must be taken before.
    pub fn send_data(&mut self, data: &[u8], time: Option<i64>) -> bool {
        if data.is_empty() {
            return true;
        }
        // SAFETY: a packet with no buffer of its own is copied, zeros behind it, before the call returns.
        unsafe {
            ff::av_packet_unref(self.packet);
            self.first = self.first.or(time);
            let p = &mut *self.packet;
            p.data = data.as_ptr().cast_mut();
            p.size = data.len() as i32;
            p.pts = time.unwrap_or(ff::AV_NOPTS_VALUE);
            p.dts = p.pts;
            let e = ff::avcodec_send_packet(self.ctx, p);
            (p.data, p.size) = (null_mut(), 0);
            e >= 0 || e == ff::AVERROR(ff::EAGAIN) || e == ff::AVERROR_EOF
        }
    }

    /// No more packets: `receive` gives what the decoder still holds.
    pub fn finish(&mut self) {
        // SAFETY: a null packet means just that.
        unsafe { ff::avcodec_send_packet(self.ctx, std::ptr::null()) };
    }

    /// For a seek.
    pub fn reset(&mut self) {
        // After a flush the decoder of Musepack 7 drops 32 frames, a new one none. Those before the place wanted are taken off elsewhere.
        let new = self.again.as_ref().and_then(|p| Self::open(p, self.clock, self.length).ok());
        if let Some(new) = new {
            *self = new;
            return;
        }
        // SAFETY: the context is open.
        unsafe { ff::avcodec_flush_buffers(self.ctx) };
        (self.at, self.first, self.drop, self.end, self.now) = (None, None, 0, None, None);
    }

    /// The frame that `receive` gave last, until it is asked again.
    pub fn frame(&self) -> Option<Audio<'_>> {
        let Heard { sample, planar, from, len, at } = self.now?;
        // SAFETY: the frame that `now` was made from is still there.
        let f = unsafe { &*self.frame };
        let rate = f.sample_rate.max(1) as u32;
        let secs = (f.pts != ff::AV_NOPTS_VALUE).then(|| f.pts as f64 / f64::from(self.clock) + from as f64 / f64::from(rate));
        Some(Audio { f, sample, planar, raw_bits: self.raw_bits() as u16, rate, channels: f.ch_layout.nb_channels.max(0) as usize, from, len, at, secs })
    }

    pub fn receive(&mut self) -> Got<'_> {
        self.now = None;
        self.now = Some(loop {
            // SAFETY: both are ours; the frame's fields are read as the call left them.
            let f = unsafe {
                match ff::avcodec_receive_frame(self.ctx, self.frame) {
                    0 => &*self.frame,
                    e if e == ff::AVERROR(ff::EAGAIN) => return Got::More,
                    e if e == ff::AVERROR_EOF => return Got::End,
                    e => return Got::Failed(text(e)),
                }
            };
            use ff::AVSampleFormat::*;
            // SAFETY: made from a format libavcodec gave.
            let (sample, planar) = match unsafe { std::mem::transmute::<i32, ff::AVSampleFormat>(f.format) } {
                AV_SAMPLE_FMT_U8 => (Sample::U8, false),
                AV_SAMPLE_FMT_U8P => (Sample::U8, true),
                AV_SAMPLE_FMT_S16 => (Sample::I16, false),
                AV_SAMPLE_FMT_S16P => (Sample::I16, true),
                AV_SAMPLE_FMT_S32 => (Sample::I32, false),
                AV_SAMPLE_FMT_S32P => (Sample::I32, true),
                AV_SAMPLE_FMT_S64 => (Sample::I64, false),
                AV_SAMPLE_FMT_S64P => (Sample::I64, true),
                AV_SAMPLE_FMT_FLT => (Sample::F32, false),
                AV_SAMPLE_FMT_FLTP => (Sample::F32, true),
                AV_SAMPLE_FMT_DBL => (Sample::F64, false),
                AV_SAMPLE_FMT_DBLP => (Sample::F64, true),
                _ => return Got::Failed("samples of an unknown kind".into()),
            };
            let (rate, frames) = (i64::from(f.sample_rate.max(1)), f.nb_samples.max(0) as i64);
            // Rounded, so that a time in samples stays what it is.
            let samples = |t: i64| ((i128::from(t) * i128::from(rate) * 2 + i128::from(self.clock)).div_euclid(i128::from(self.clock) * 2)) as i64;
            let begin = if f.pts != ff::AV_NOPTS_VALUE { Some(samples(f.pts)) } else { self.at.or(self.first.map(samples)) };
            // What the decoder itself wants dropped, as it is only finding its feet. Opus counts its pre-skip there, which the
            // times have already.
            // WMA's wish is twice what Matroska says of its beginning: there the times are right.
            if self.codec != Some(Codec::Opus) && !(matches!(self.codec, Some(Codec::Wma1 | Codec::Wma2)) && begin.is_some_and(|b| b < 0)) {
                self.drop = self.drop.max(asked(f));
            }
            let mut skip = self.drop.min(frames);
            self.drop -= skip;
            let mut end = frames;
            if let Some(b) = begin {
                skip = skip.max(b.saturating_neg());
                // An Opus file that follows another begins before that one's end, by its pre-skip. That isn't heard, either.
                let over = self.at.map_or(0, |at| at.saturating_sub(b));
                if self.codec == Some(Codec::Opus) && (1..=5760).contains(&over) {
                    skip = skip.max(over);
                }
                for l in [self.length, self.end].into_iter().flatten() {
                    end = end.min(samples(l).saturating_sub(b));
                }
            }
            self.at = begin.map(|b| b.saturating_add(end.max(0)));
            if skip >= end {
                continue;
            }
            let skip = skip.max(0);
            break Heard { sample, planar, from: skip as usize, len: (end - skip) as usize, at: begin.map(|b| b + skip) };
        });
        self.frame().map_or(Got::More, Got::Frame)
    }

    /// The bits of the source, where the decoder says (0: it doesn't).
    pub fn raw_bits(&self) -> i32 {
        // SAFETY: the context is open.
        unsafe { (*self.ctx).bits_per_raw_sample }
    }

    /// In bits a second, as far as the decoder knows it.
    pub fn bit_rate(&self) -> i64 {
        // SAFETY: the context is open.
        unsafe { (*self.ctx).bit_rate }
    }
}

#[cfg(test)]
impl Decoder {
    /// Whatever it is asked fails from now on.
    pub fn spoil(&mut self) {
        // SAFETY: the old context is freed once; the new one was never opened.
        unsafe {
            ff::avcodec_free_context(&mut self.ctx);
            self.ctx = ff::avcodec_alloc_context3(std::ptr::null());
        }
    }
}

/// How many samples a decoder wants dropped from the front of a frame.
fn asked(f: &ff::AVFrame) -> i64 {
    // SAFETY: the data is as long as its size says.
    unsafe {
        let side = ff::av_frame_get_side_data(f, ff::AVFrameSideDataType::AV_FRAME_DATA_SKIP_SAMPLES);
        side.as_ref().filter(|s| s.size >= 10).map_or(0, |s| u32::from_le_bytes(*s.data.cast::<[u8; 4]>()).into())
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: each is freed once; null is allowed.
        unsafe {
            ff::av_packet_free(&mut self.packet);
            ff::av_frame_free(&mut self.frame);
            ff::avcodec_free_context(&mut self.ctx);
        }
    }
}

impl Audio<'_> {
    /// The speakers as a set, where the channels are in its order; else 0.
    pub fn mask(&self) -> u64 {
        // SAFETY: that order has a mask and no map.
        unsafe { if self.f.ch_layout.order == ff::AVChannelOrder::AV_CHANNEL_ORDER_NATIVE { self.f.ch_layout.u.mask } else { 0 } }
    }

    /// The samples of a plane from the first that is heard: a channel's, or everybody's when they aren't planar.
    ///
    /// # Safety
    /// `T` must be what `sample` says.
    unsafe fn plane<T>(&self, plane: usize) -> &[T] {
        let step = if self.planar { 1 } else { self.channels };
        let p = (*self.f.extended_data.add(plane)).cast::<T>();
        std::slice::from_raw_parts(p.add(self.from * step), self.len * step)
    }

    /// Without its first `n` samples.
    pub fn after(mut self, n: usize) -> Self {
        let n = n.min(self.len);
        self.from += n;
        self.len -= n;
        self.at = self.at.map(|a| a + n as i64);
        self.secs = self.secs.map(|s| s + n as f64 / f64::from(self.rate));
        self
    }

    /// Where the samples of each plane begin: `len` of a channel, or as many of all channels where they aren't planar.
    pub fn planes(&self) -> Vec<*const u8> {
        let bytes = match self.sample {
            Sample::U8 => 1,
            Sample::I16 => 2,
            Sample::I32 | Sample::F32 => 4,
            Sample::I64 | Sample::F64 => 8,
        };
        let (planes, step) = if self.planar { (self.channels, bytes) } else { (1, bytes * self.channels) };
        // SAFETY: the frame has so many planes, each with `from + len` such steps.
        (0..planes).map(|p| unsafe { (*self.f.extended_data.add(p)).cast_const().add(self.from * step) }).collect()
    }

    /// What a frame of a disc's stream is, for `fit`: with the channels in the order they come in.
    pub fn kind(&self) -> crate::fit::Kind {
        let bits = match self.sample {
            Sample::U8 | Sample::I16 => 16,
            Sample::I32 if self.raw_bits > 0 => (self.raw_bits.div_ceil(8) * 8).clamp(16, 32),
            _ => 32,
        };
        crate::fit::Kind { rate: self.rate, bits, chmap: self.chmap() }
    }

    /// Its speakers by FFmpeg's ids; -1 is one that isn't known.
    pub fn chmap(&self) -> Vec<i32> {
        // SAFETY: a live frame's layout.
        unsafe { crate::speakers::codec_order(&self.f.ch_layout) }
    }

    /// Adds the samples to `out`, interleaved and left-justified, for so many channels (missing ones are silent).
    #[cfg(test)]
    pub fn interleave(&self, out: &mut Vec<i32>, channels: usize) {
        self.interleave_by(out, channels, 1.0);
    }

    /// The same, `gain` times as loud. Floats are so before they become whole numbers, which end at full scale.
    pub fn interleave_by(&self, out: &mut Vec<i32>, channels: usize, gain: f64) {
        if self.len == 0 || channels == 0 {
            // All of it is from before the place that was sought.
            return;
        }
        let start = out.len();
        out.resize(start + self.len * channels, 0);
        let out = &mut out[start..];
        if self.sample == Sample::F32 && channels == self.channels && channels > 0 {
            // Most lossy codecs. What is interleaved already is one plane.
            // SAFETY: they are floats.
            let planes: Vec<&[f32]> = (0..if self.planar { channels } else { 1 }).map(|c| unsafe { self.plane(c) }).collect();
            if gain != 1.0 {
                let turned: Vec<Vec<f32>> = planes.iter().map(|p| p.iter().map(|v| v * gain as f32).collect()).collect();
                return crate::decode::floats::weave(&turned.iter().map(|p| &p[..]).collect::<Vec<_>>(), out);
            }
            return crate::decode::floats::weave(&planes, out);
        }
        macro_rules! fill {
            ($t:ty, $convert:expr) => {
                for c in 0..self.channels.min(channels) {
                    // SAFETY: the type is the one the format names.
                    let from = unsafe { self.plane::<$t>(if self.planar { c } else { 0 }) };
                    let (first, step) = if self.planar { (0, 1) } else { (c, self.channels) };
                    for (to, v) in out[c..].iter_mut().step_by(channels).zip(from[first..].iter().step_by(step)) {
                        *to = $convert(*v);
                    }
                }
            };
        }
        match self.sample {
            Sample::U8 => fill!(u8, |v: u8| (i32::from(v) - 128) << 24),
            Sample::I16 => fill!(i16, |v: i16| i32::from(v) << 16),
            Sample::I32 => fill!(i32, |v: i32| v),
            Sample::I64 => fill!(i64, |v: i64| (v >> 32) as i32),
            Sample::F32 => return fill!(f32, |v: f32| (f64::from(v) * gain * 2147483648.0) as i32),
            Sample::F64 => return fill!(f64, |v: f64| (v * gain * 2147483648.0) as i32),
        }
        if gain != 1.0 {
            out.iter_mut().for_each(|v| *v = (f64::from(*v) * gain) as i32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demux::OTHERS;

    /// The FFmpeg of the packages for Windows and Android has a decoder for all that the readers find and barfoo doesn't decode itself, and
    /// none besides.
    #[test]
    fn packages_have_every_decoder() {
        // A new codec doesn't compile until it is in the `match` below. If it is lossy it belongs here, too.
        let lossy = [
            Codec::Dts, Codec::Mp2, Codec::Mp3, Codec::Aac, Codec::Ac3, Codec::Eac3, Codec::Vorbis, Codec::Opus, Codec::Speex, Codec::Musepack7, Codec::Musepack8, Codec::Wma1, Codec::Wma2,
            Codec::WmaPro,
        ];
        // By the names that configure has for them, some of which are others than the codecs'.
        let decoder = |codec: Codec| match codec {
            Codec::Mp3 => "mp3float",
            Codec::Opus => "libopus",
            Codec::Musepack7 => "mpc7",
            Codec::Musepack8 => "mpc8",
            Codec::Dts => "dca",
            Codec::Other("amr_nb") => "amrnb",
            Codec::Other("amr_wb") => "amrwb",
            Codec::Other("avc") => "on2avc",
            Codec::Mp2 | Codec::Aac | Codec::Ac3 | Codec::Eac3 | Codec::Vorbis | Codec::Speex | Codec::Wma1 | Codec::Wma2 | Codec::WmaPro | Codec::Other(_) => codec.name(),
            Codec::Flac | Codec::Alac | Codec::WavPack | Codec::Tta | Codec::Tak | Codec::Ape | Codec::WmaLossless | Codec::Mlp | Codec::TrueHd | Codec::Pcm(_)
            | Codec::BlurayPcm => unreachable!("barfoo decodes {}", codec.name()),
        };
        let mut wanted: Vec<_> = lossy.into_iter().chain(OTHERS.map(Codec::Other)).map(decoder).collect();
        wanted.sort();
        let mut there: Vec<_> = include_str!("../tools/ffmpeg-audio.txt").split_whitespace().collect();
        there.sort();
        assert_eq!(wanted, there);
    }
}
