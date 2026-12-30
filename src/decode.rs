//! Decoding: PCM and all lossless formats with barfoo's own decoders, everything else with libavcodec (`avcodec`). Integer PCM is
//! passed through untouched (left-justified in i32); only float-output codecs (lossy formats, DSD) are converted, and PCM above a
//! rate limit (for DLNA). `demux` takes files apart.

mod av;
pub(crate) mod floats;
mod packets;

use av::{Av, Holes};
use packets::Packets;
use crate::metabase::is_iso;
use crate::avcodec::{self, Got, Sample};
use crate::demux::{self, Codec, Length, Params, Want};
use crate::dsdpcm::{DsdPcm, Layout};
use crate::dvd;
use crate::dvda;
use crate::dvdv;
use crate::flacsrc::Flac;
use crate::quantise::{self, Dither};
use crate::sacd::{self, At, TrackFrames};
use crate::soxr::Input;
use crate::speakers;
use crate::track::{fmt_time, Track};
use anyhow::{anyhow, bail, ensure, Context, Result};
use std::collections::{HashMap, VecDeque};

pub fn init() {
    avcodec::init();
}

#[derive(Clone, Debug, PartialEq)]
pub struct PcmFormat {
    pub rate: u32,
    pub channels: u16,
    /// Valid bits per sample: 16, 24 or 32.
    pub bits: u8,
    /// Speaker mask bit positions in stream order (FL=0, FR=1, FC=2, LFE=3, BL=4, BR=5, ... SL=9, SR=10).
    pub chmap: Vec<i32>,
    /// The samples are an IEC 61937 bitstream of this codec (as `output::passthrough_codecs` names
    /// them), not audio: the device must be opened non-audio.
    pub spdif: Option<&'static str>,
}

impl PcmFormat {
    /// An id for each channel in stream order: its speaker position (FFmpeg's id), or 1000 plus
    /// its place when the layout isn't known. Volume trims are kept under these.
    pub fn channel_ids(&self) -> Vec<i32> {
        if self.chmap.len() == self.channels as usize { self.chmap.clone() } else { (0..self.channels as i32).map(|i| 1000 + i).collect() }
    }
}

/// Local playback or an explicit conversion from DSD. Other consumers use the defaults.
#[derive(Clone, Copy, Default)]
struct Output {
    pcm: crate::config::Resampling,
    dsd_rate: u32,
    /// With all 32 bits, not 24.
    whole: bool,
    /// How many times as loud floating-point sound is made before it becomes whole numbers.
    gain: Option<f64>,
}

pub struct Chunk {
    /// Interleaved samples, left-justified in i32.
    pub data: Vec<i32>,
    /// Start time of this chunk in seconds.
    pub pos: f64,
}

/// DSD-derived float PCM (352.8 kHz and up) is decimated to this family of rates.
fn dsd_pcm_rate(rate: u32) -> u32 {
    if rate % 48000 == 0 { crate::config::DSD_PCM_RATE / 147 * 160 } else { crate::config::DSD_PCM_RATE }
}

enum Engine {
    Float(crate::soxr::Stream<f32>),
    Double(crate::soxr::Stream<f64>),
}

/// Sample-rate reducer producing 24-bit samples in i32.
pub struct Resampler {
    engine: Engine,
    /// Feed interleaved i32 after checking buffered PCM for a DTS bitstream.
    buffered_pcm: bool,
    /// What goes in, and whether each channel is in a plane of its own.
    format: (Sample, bool),
    ch: usize,
    /// Linear gain (1.0 except for the optional DSD level adjustment).
    gain: f64,
    /// How many times as loud floating-point input is made, while there is room above full scale.
    before: f64,
    /// TPDF dither for the 24-bit output (PCM rate reduction only).
    dither: Option<Box<Dither>>,
    /// All 32 bits are kept, not 24, for the converter to reduce with dither at the end.
    pub whole: bool,
}

impl Resampler {
    /// SoX linear phase at the requested precision.
    fn new(fmt: (Sample, bool), channels: u16, rate: u32, out_rate: u32, gain: f64, dither: bool, precision: u8) -> Result<Self> {
        let ch = usize::from(channels);
        let engine = match fmt.0 {
            Sample::F64 | Sample::I64 => Engine::Double(crate::soxr::Stream::double(ch, rate, out_rate, precision)?),
            _ => Engine::Float(crate::soxr::Stream::float(ch, rate, out_rate, precision)?),
        };
        Ok(Self { engine, buffered_pcm: false, format: fmt, ch, gain, before: 1.0, dither: dither.then(|| Box::new(Dither::new())), whole: false })
    }

    pub(crate) fn pcm(channels: u16, rate: u32, out_rate: u32, dither: bool, precision: u8) -> Result<Self> {
        Self::new((Sample::I32, false), channels, rate, out_rate, 1.0, dither, precision)
    }

    /// Start afresh after a seek, including the dither sequence.
    pub(crate) fn reset(&mut self) -> Result<()> {
        match &mut self.engine {
            Engine::Float(s) => s.reset()?,
            Engine::Double(s) => s.reset()?,
        }
        if let Some(dither) = &mut self.dither {
            **dither = Dither::new();
        }
        Ok(())
    }

    pub(crate) fn drain(&mut self) -> Result<Vec<i32>> {
        // SAFETY: a null plane array with no input flushes the filter.
        unsafe { self.run_planes(std::ptr::null(), 0) }
    }

    /// What libavcodec gave.
    fn run_audio(&mut self, a: &avcodec::Audio) -> Result<Vec<i32>> {
        ensure!(a.channels == self.ch && (a.sample, a.planar) == self.format, "resampler input format changed");
        // SAFETY: a live frame's planes, of the kind that was just compared.
        unsafe { self.run_planes(a.planes().as_ptr(), a.len) }
    }

    /// So many samples of silence.
    fn silence(&mut self, n: usize) -> Result<Vec<i32>> {
        // Of up to 8 bytes each. Unsigned ones are silent in their middle.
        let zeros = vec![if self.format.0 == Sample::U8 { [0x80; 8] } else { [0; 8] }; n * if self.format.1 { 1 } else { self.ch }];
        // SAFETY: each plane has room for `n` samples of the widest kind.
        unsafe { self.run_planes(vec![zeros.as_ptr().cast(); self.ch].as_ptr(), n) }
    }

    /// Native decoders already supply packed i32, without an AVFrame.
    pub(crate) fn run_pcm(&mut self, samples: &[i32]) -> Result<Vec<i32>> {
        ensure!(self.format == (Sample::I32, false) && self.ch != 0 && samples.len() % self.ch == 0, "expected packed i32");
        // SAFETY: interleaved i32 in one plane with complete frames.
        unsafe { self.run_planes(&samples.as_ptr().cast(), samples.len() / self.ch) }
    }

    pub(crate) fn run_float(&mut self, bytes: &[u8], bits: u8) -> Result<Vec<i32>> {
        ensure!(matches!((bits, self.format), (32, (Sample::F32, false)) | (64, (Sample::F64, false))), "invalid float format");
        let stride = self.ch * usize::from(bits / 8);
        ensure!(stride != 0 && bytes.len() % stride == 0, "incomplete float frame");
        // SAFETY: run_planes accepts unaligned, native-endian packed samples.
        unsafe { self.run_planes(&bytes.as_ptr(), bytes.len() / stride) }
    }

    /// `input`: `n` frames in the format given at construction, one plane if they are packed; none at the end.
    unsafe fn run_planes(&mut self, input: *const *const u8, n: usize) -> Result<Vec<i32>> {
        if n == 0 && !input.is_null() { return Ok(Vec::new()); }
        let ch = self.ch;
        let (sample, planar) = self.format;
        if self.before != 1.0 && !input.is_null() {
            let planes = std::slice::from_raw_parts(input, if planar { ch } else { 1 });
            let each = if planar { n } else { n * ch };
            // SAFETY: as above: so many samples of that kind in each plane, wherever they lie.
            let (gain, pointers) = (self.before, |all: &[*const u8]| all.as_ptr());
            match sample {
                Sample::F32 => {
                    let louder: Vec<Vec<f32>> = planes.iter().map(|p| (0..each).map(|i| p.cast::<f32>().add(i).read_unaligned() * gain as f32).collect()).collect();
                    return self.run_as_they_are(pointers(&louder.iter().map(|p| p.as_ptr().cast()).collect::<Vec<_>>()), n);
                }
                Sample::F64 => {
                    let louder: Vec<Vec<f64>> = planes.iter().map(|p| (0..each).map(|i| p.cast::<f64>().add(i).read_unaligned() * gain).collect()).collect();
                    return self.run_as_they_are(pointers(&louder.iter().map(|p| p.as_ptr().cast()).collect::<Vec<_>>()), n);
                }
                _ => {}
            }
        }
        self.run_as_they_are(input, n)
    }

    /// `run_planes`, without `before`.
    unsafe fn run_as_they_are(&mut self, input: *const *const u8, n: usize) -> Result<Vec<i32>> {
        let ch = self.ch;
        // SAFETY: as above.
        unsafe fn samples<'a, T>(p: *const *const u8, ch: usize, planar: bool) -> Input<'a, T> {
            if ch == 1 || !planar { Input::Frames((*p).cast()) } else { Input::Planes(std::slice::from_raw_parts(p.cast(), ch)) }
        }
        let (sample, planar) = self.format;
        // Integers and f32 go by way of f32, as with libswresample; f64 and i64 by f64.
        let mut out: Vec<i32> = match &mut self.engine {
            Engine::Float(s) if input.is_null() => s.finish()?,
            Engine::Float(s) => match sample {
                Sample::F32 => s.convert(samples::<f32>(input, ch, planar), n)?,
                Sample::I32 => s.convert(samples::<i32>(input, ch, planar), n)?,
                Sample::I16 => s.convert(samples::<i16>(input, ch, planar), n)?,
                Sample::U8 => s.convert(samples::<u8>(input, ch, planar), n)?,
                _ => unreachable!(),
            },
            Engine::Double(s) if input.is_null() => s.finish()?,
            Engine::Double(s) => match sample {
                Sample::F64 => s.convert(samples::<f64>(input, ch, planar), n)?,
                Sample::I64 => s.convert(samples::<i64>(input, ch, planar), n)?,
                _ => unreachable!(),
            },
        };
        match &mut self.dither {
            _ if self.whole && self.gain == 1.0 => {}
            Some(dither) => dither.run(&mut out),
            None if self.gain == 1.0 => quantise::round(&mut out),
            None => quantise::amplify(&mut out, self.gain),
        }
        Ok(out)
    }
}

enum DvdReader {
    Audio { reader: dvda::Reader, first_pts: u32, duration: f64 },
    Video(dvdv::Reader),
}

struct DvdPcm {
    reader: DvdReader,
    fmt: PcmFormat,
    data: Vec<i32>,
    pts: Option<i64>,
}

impl DvdPcm {
    fn read(&mut self) -> Result<bool> {
        match &mut self.reader {
            DvdReader::Audio { reader, .. } => reader.pcm(&mut self.data),
            DvdReader::Video(reader) => {
                let time = reader.pcm(&mut self.data)?;
                self.pts = time.flatten();
                Ok(time.is_some())
            }
        }
    }
}

enum Source {
    /// Nothing any more.
    None,
    /// A file whose sound is one for libavcodec.
    File(Box<demux::Input>),
    /// ALAC, TTA, Monkey's Audio, TAK, WMA Lossless, and PCM and WavPack from other containers.
    Packets(Box<Packets>),
    /// Whatever a Blu-ray's clips hold.
    Bluray(Box<crate::bdsrc::Disc>),
    DsdFile { reader: Box<crate::dsdfile::Reader>, own_dst: Option<OwnDst> },
    Sacd(Box<Sacd>),
    DvdPcm(Box<DvdPcm>),
    Dvdv(Box<dvdv::Reader>),
    /// MLP or TrueHD from a disc or a file, decoded by barfoo itself.
    Mlp(Box<crate::mlpsrc::Mlp>),
    /// DTS-HD Master Audio, the same way.
    Dts(Box<crate::dtssrc::Dts>),
    /// FLAC, in whatever container.
    Flac(Flac),
    Pcm(Box<crate::pcm::Reader>),
    WavPack(Box<crate::wavpack::Decoder>),
    /// DSD in WavPack: barfoo's decoder gives the filter plain DSD, as for an SACD.
    WavPackDsd(Box<crate::wavpack::Decoder>),
    DtsPcm(Box<DtsPcm>),
}

/// An SACD's track. Its frames have times on their area's clock.
struct Sacd {
    frames: TrackFrames,
    track: sacd::SacdTrack,
    /// Bytes in a frame of plain DSD.
    whole: usize,
    /// The frame that is read next, and the one that is given out next: DST is unpacked ahead.
    read: u32,
    given: u32,
    /// Nothing before this one is heard.
    heard: u32,
    /// For a disc whose DSD is packed as DST.
    dst: Option<OwnDst>,
}

impl Sacd {
    /// The next frame as it is stored, and whether some of it is lost; an empty one where it can't be read.
    fn next(&mut self) -> Result<Option<(Vec<u8>, bool)>> {
        let got = match self.frames.frame_at(self.read)? {
            At::Frame { data, cut } => (data, cut),
            At::Missing => (Vec::new(), true),
            At::End => return Ok(None),
        };
        self.read += 1;
        Ok(Some(got))
    }

    /// Notes that the next frame is given out. Returns its time in the track when it is `lost`, and would be heard.
    fn give(&mut self, lost: bool) -> Option<f64> {
        let at = self.given;
        self.given += 1;
        let heard = self.heard..self.track.start + self.track.frames;
        (lost && heard.contains(&at)).then(|| (at - self.track.start) as f64 / sacd::FRAMES_PER_SEC as f64)
    }
}

/// A DTS stream stored as 16-bit stereo PCM (DTS-CD rips). A DTS frame lasts as long as the PCM that holds it.
struct DtsPcm {
    /// Gives the PCM.
    inner: Decoder,
    buf: Vec<u8>,
    /// Where `buf` begins, in PCM frames. None after a seek, until something is read.
    at: Option<u64>,
    /// Bytes from one DTS frame to the next.
    spacing: usize,
    /// The next DTS frame begins where the last one ended.
    follows: bool,
    /// Samples a second by the DTS frames, of which PCM of any rate has as many.
    clock: u32,
    /// How long the PCM is, in frames, once its end was reached.
    end: Option<u64>,
    /// How many bytes may be passed over to find one, before that counts as the end.
    patience: usize,
}

impl DtsPcm {
    fn drop_front(&mut self, bytes: usize) {
        self.buf.drain(..bytes);
        if let Some(at) = &mut self.at {
            *at += bytes as u64 / 4;
        }
    }

    /// The next DTS frame and its place in the PCM.
    fn next(&mut self) -> Result<Option<(Vec<u8>, u64)>> {
        let mut ended = false;
        loop {
            let (here, spacing) = (self.buf.len(), self.spacing);
            // What follows no other must have another one behind it: the pattern may turn up within a frame.
            let whole = spacing + if self.follows { 0 } else { 6 };
            match dts_head(&self.buf) {
                Some(0) if here >= whole || ended => {
                    if here >= whole && !self.follows && !is_dts_sync(&self.buf[spacing..spacing + 6]) {
                        self.pass_over(4)?;
                        continue;
                    }
                    let n = spacing.min(here);
                    if n < 16 {
                        return Ok(None);
                    }
                    let (frame, at) = (self.buf[..n].to_vec(), self.at.unwrap_or(0));
                    self.drop_front(n);
                    self.follows = true;
                    return Ok(Some((frame, at)));
                }
                Some(n) if n > 0 => {
                    self.follows = false;
                    self.pass_over(n)?;
                    continue;
                }
                None if here > 8 => {
                    self.follows = false;
                    self.pass_over((here - 5) / 4 * 4)?;
                }
                _ => {}
            }
            if ended {
                return Ok(None);
            }
            match self.inner.next_inner()? {
                Some(c) => {
                    if self.buf.is_empty() {
                        self.at = Some((c.pos * self.inner.fmt.rate as f64).round() as u64);
                    }
                    pcm16_bytes(&c.data, &mut self.buf);
                }
                None => {
                    self.inner.check_end();
                    self.end = Some((self.inner.pos * f64::from(self.inner.fmt.rate)).round() as u64);
                    ended = true;
                }
            }
        }
    }

    fn pass_over(&mut self, bytes: usize) -> Result<()> {
        self.drop_front(bytes);
        self.patience = self.patience.saturating_sub(bytes);
        ensure!(self.patience > 0, "no DTS frame");
        Ok(())
    }
}

impl Source {
    fn dst(&mut self) -> Option<&mut OwnDst> {
        match self {
            Source::Sacd(s) => s.dst.as_mut(),
            Source::DsdFile { own_dst, .. } => own_dst.as_mut(),
            _ => None,
        }
    }
}

/// barfoo's DST decoder, which does several frames at a time, and those not yet used.
struct OwnDst {
    frames: crate::dst::DstFrames,
    ahead: std::collections::VecDeque<Result<Vec<u8>>>,
}

impl OwnDst {
    /// `rate`: bytes a second for each channel.
    fn new(channels: usize, rate: u32) -> Self {
        OwnDst { frames: crate::dst::DstFrames::new(channels, (rate / sacd::FRAMES_PER_SEC) as usize), ahead: Default::default() }
    }

    /// The next frame as plain DSD, or why it won't unpack. `read` gives the packed ones.
    fn next(&mut self, mut read: impl FnMut() -> Result<Option<Vec<u8>>>) -> Result<Option<Result<Vec<u8>>>> {
        if self.ahead.is_empty() {
            let mut packed = Vec::with_capacity(self.frames.at_once());
            while packed.len() < self.frames.at_once() {
                match read() {
                    Ok(Some(f)) => packed.push(f),
                    Ok(None) => break,
                    Err(e) if packed.is_empty() => return Err(e),
                    // What was read before comes first.
                    Err(_) => break,
                }
            }
            self.ahead.extend(self.frames.decode(&packed));
        }
        Ok(self.ahead.pop_front())
    }
}

/// Whether six bytes begin with a DTS core sync word (14-bit or 16-bit, as little-endian PCM).
fn is_dts_sync(w: &[u8]) -> bool {
    (w[0] == 0xff && w[1] == 0x1f && w[2] == 0x00 && w[3] == 0xe8 && w[4] & 0xf0 == 0xf0 && w[5] == 0x07)
        || (w[0] == 0xfe && w[1] == 0x7f && w[2] == 0x01 && w[3] == 0x80)
}

/// Offset of a DTS core sync word.
pub(crate) fn dts_sync(b: &[u8]) -> Option<usize> {
    b.windows(6).position(is_dts_sync)
}

/// The same in 16-bit stereo PCM that begins with a whole frame: DTS frames begin with one too.
fn dts_head(b: &[u8]) -> Option<usize> {
    b.windows(6).step_by(4).position(is_dts_sync).map(|n| n * 4)
}

/// Where 16-bit stereo PCM holds a DTS frame that another one follows, and how many bytes there are from one to the
/// next: as many as the PCM of the time that the frame lasts has. Ordinary music can hold the sync word, too.
pub(crate) fn dts_in_pcm(b: &[u8]) -> Option<(usize, usize)> {
    let mut at = 0;
    while let Some(n) = dts_head(&b[at..]) {
        at += n;
        let head = b.get(at..at + 16)?;
        let word = |i: usize| u16::from_le_bytes([head[2 * i], head[2 * i + 1]]) as u64;
        // The header's bits 32 to 63: of these 1, 5 and 1 are passed over, then come 7 for the number of
        // blocks of 32 samples. The frame's length in bytes, which follows, is wrong on some CDs.
        let bits = if head[0] == 0xff { ((2..5).fold(0, |v, i| v << 14 | word(i) & 0x3fff) << 10) & 0xffff_ffff_ffff } else { word(2) << 32 | word(3) << 16 | word(4) };
        let spacing = ((bits >> 34 & 0x7f) as usize + 1) * 32 * 4;
        if b.get(at + spacing..at + spacing + 6).is_some_and(is_dts_sync) {
            return Some((at, spacing));
        }
        at += 4;
    }
    None
}

fn pcm16_bytes(samples: &[i32], out: &mut Vec<u8>) {
    for v in samples {
        out.extend_from_slice(&((*v >> 16) as i16).to_le_bytes());
    }
}

/// Frames decoded ahead of an SACD track start to settle the conversion filters.
const SACD_PREROLL: u32 = 8;
/// What a resampler gets from before the place where it is to begin, in seconds: it would take that for silence.
pub(crate) const LEAD: f64 = 0.05;
/// Added to the times of a DVD-Video's packets, in seconds: some are before the picture begins, and are cut like everything else there.
const EARLY: i64 = 1000;
/// How many samples before the place that is sought DTS in PCM is decoded from: its bands may be predicted from what came long before
/// (see `demux::preroll`).
const DTS_PREROLL: f64 = 20.0 * 1024.0;
/// How much of DTS in PCM is looked through for the first frame, in bytes.
const DTS_SEARCHED: usize = 1 << 18;

/// Less than this is no gap before a track's sound: times on discs are whole numbers of 1/90000 s.
const GAP: f64 = 3.0 / 90_000.0;
/// More isn't believed where the track doesn't say how long it is.
const LONG_GAP: f64 = 10.0;
/// Times on a DVD that are further than this from where the samples before them ended, in seconds, go on after a break.
const BREAK: f64 = 0.001;

/// How many times in a row, with no good frame between, the decoder may fail to give a frame
/// before the track is given up. Damaged data fails a frame here and there; a decoder that
/// can't go on fails every time it is asked.
const FAILURES_IN_A_ROW: u32 = 1000;

/// What a decoder notices going wrong, for the decode-problem log (see `errlog`).
#[derive(Default)]
struct Diag {
    /// The track. Its name in the log is worked out when something is reported: that asks for
    /// the file, which on a share is a round trip.
    path: String,
    subtrack: u32,
    /// Damaged frames or packets passed over, and where the first was.
    bad: u64,
    first_bad: Option<f64>,
    /// Where the audio should end (file time), when the source says.
    expected: Option<f64>,
    /// An early end was already reported.
    ended: bool,
    /// Just after a seek, until the first good frame: a decoder dropped into the middle of a
    /// stream rejects the partial packet it lands on, which is normal, not damage.
    settling: bool,
}

impl Diag {
    fn new(path: &str, subtrack: u32) -> Self {
        Diag { path: path.to_string(), subtrack, ..Default::default() }
    }

    fn report(&self, what: &str) {
        crate::errlog::report(&crate::errlog::source(&self.path, self.subtrack), what);
    }

    fn damaged(&mut self, at: f64) {
        if !self.settling {
            self.bad += 1;
            self.first_bad.get_or_insert(at);
        }
    }
}

pub struct Decoder {
    src: Source,
    diag: Diag,
    /// For what libavcodec decodes.
    av: Option<Box<Av>>,
    /// What makes PCM of DSD.
    dsd: Option<Box<DsdPcm>>,
    /// Why no more could be read, for when what came before it has been delivered.
    failed: Option<anyhow::Error>,
    resampler: Option<Resampler>,
    /// The rate it gets, and the precision asked for.
    source_rate: u32,
    precision: u8,
    /// Where the resampler is to begin, in seconds of the file: what comes earlier isn't for it.
    feed: Option<f64>,
    /// Frames of silence to deliver before anything else.
    silent: u64,
    /// Audio decoded but not yet delivered.
    pending: VecDeque<Vec<i32>>,
    eof_sent: bool,
    flushed: bool,
    resync: bool,
    pos: f64,
    /// Output frames still to drop, and (when bounded) output frames still to deliver.
    skip: u64,
    remain: Option<u64>,
    /// Cue-sheet range: where the track starts in the file, and how long it is.
    range_start: f64,
    range_len: Option<f64>,
    /// File time the next delivered sample must have; earlier decoded samples are dropped.
    trim_to: Option<f64>,
    pub fmt: PcmFormat,
    pub codec: String,
    /// The PCM is really a DTS stream, delivered untouched: changing a sample would destroy it.
    pub raw_dts: bool,
    /// How many times as loud floating-point PCM is made, where nothing resamples it. `av` has its own.
    gain: f64,
}

/// Where a resampler has to begin for what comes out to be right from `secs` on: `LEAD` earlier, at a time that is
/// a whole frame in both rates. So what comes out is the same wherever it begins.
pub(crate) fn lead_in(secs: f64, from: u32, to: u32) -> f64 {
    let (mut step, mut rest) = (from, to);
    while rest != 0 {
        (step, rest) = (rest, step % rest);
    }
    ((secs - LEAD) * step as f64).floor().max(0.0) / step.max(1) as f64
}

/// The frame of an SACD that has this place in it. One that was made of a frame's number gives that again.
fn sacd_frame(secs: f64) -> u32 {
    (secs * sacd::FRAMES_PER_SEC as f64 + 1e-6) as u32
}

/// A sample rate divided by the smallest whole number that brings it to `max` or below.
fn under(rate: u32, max: u32) -> u32 {
    if rate > max { rate / rate.div_ceil(max) } else { rate }
}

impl PcmFormat {
    /// The format `open_limited` gives for a source that `open` gives in this one.
    pub fn limited(&self, max_rate: u32) -> PcmFormat {
        let rate = under(self.rate, max_rate);
        PcmFormat { rate, bits: if rate == self.rate { self.bits } else { 24 }, ..self.clone() }
    }
}

fn round_bits(b: i32) -> u8 {
    match b {
        1..=16 => 16,
        17..=24 => 24,
        _ => 32,
    }
}

impl Decoder {
    // Playback uses at least 16 bits. A lossless conversion can preserve the
    // original 8-bit WavPack storage without requantising those samples.
    pub fn is_wavpack_8bit(&self) -> bool {
        matches!(&self.src, Source::WavPack(w) if w.storage == 1)
    }

    pub fn open(path: &str, subtrack: u32) -> Result<Self> {
        Self::open_limited(path, subtrack, None)
    }

    /// PCM at its own rate, also floating-point above 192 kHz: the converter changes the rate itself. `precision` counts where the
    /// decoder does so, for DSD. With a `gain` it makes floating-point sound so many times as loud while there is room above full
    /// scale, but not every source: `has_gain` tells.
    pub fn open_for_conversion(path: &str, subtrack: u32, precision: u8, gain: Option<f64>) -> Result<Self> {
        let pcm = crate::config::Resampling { rate: u32::MAX, keep_lower: true, precision };
        let output = Output { pcm, gain, ..Default::default() };
        let mut d = Self::open_from(path, subtrack, None, Some(output), true, crate::pcm::Reader::playback(path), None)?;
        if let Some(gain) = gain {
            d.floats_by(gain);
        }
        Ok(d)
    }

    /// Makes floating-point PCM, which barfoo decodes itself, `gain` times as loud from its beginning on.
    fn floats_by(&mut self, gain: f64) {
        let floats = match &self.src {
            Source::Pcm(p) => p.float_bits().is_some(),
            Source::WavPack(w) => w.is_float,
            Source::Packets(p) => p.float_bits().is_some(),
            _ => false,
        };
        if !floats {
            return;
        }
        let mut set = |gain| match &mut self.resampler {
            Some(r) => r.before = gain,
            None => self.gain = gain,
        };
        set(gain);
        // What was decoded already is made again.
        if self.seek_inner(0.0).is_err() {
            match &mut self.resampler {
                Some(r) => r.before = 1.0,
                None => self.gain = 1.0,
            }
        }
    }

    /// Was the gain that it was opened with applied?
    pub fn has_gain(&self) -> bool {
        self.gain != 1.0
            || self.av.as_ref().is_some_and(|a| a.gain != 1.0)
            || self.resampler.as_ref().is_some_and(|r| r.before != 1.0)
            || matches!(&self.src, Source::Bluray(b) if b.gain != 1.0)
    }

    /// Like `open`, for DSD: resampled only once, from the rate of the DSD filter (352.8 kHz for DSD64) to
    /// `rate`, and with 32 bits.
    pub fn open_dsd_at(path: &str, subtrack: u32, rate: u32, precision: u8) -> Result<Self> {
        let pcm = crate::config::Resampling { precision, ..Default::default() };
        Self::open_plain(path, subtrack, None, Some(Output { dsd_rate: rate, whole: true, pcm, gain: None }), None)
            .inspect_err(|e| crate::errlog::report(&crate::errlog::source(path, subtrack), &format!("can't be played: {e:#}")))
    }

    /// Whether it makes PCM of DSD, at a rate that `open_dsd_at` can choose.
    pub fn is_from_dsd(&self) -> bool {
        self.dsd.is_some()
    }

    /// Like `open`, but PCM above `max_rate` is divided down by a whole number to fit under it
    /// (352.8 kHz becomes 176.4 kHz). Used for DLNA, where the renderer is silent above 192 kHz;
    /// HDMI playback never passes a limit.
    pub fn open_limited(path: &str, subtrack: u32, max_rate: Option<u32>) -> Result<Self> {
        Self::open_opts(path, subtrack, max_rate, true)
    }

    /// `unwrap_dts`: when a 16-bit stereo PCM file really carries a DTS stream, decode that
    /// stream. With false the PCM is delivered untouched (a receiver fed bit-perfect PCM over
    /// HDMI can decode the DTS itself, and checksums need the raw samples).
    pub fn open_opts(path: &str, subtrack: u32, max_rate: Option<u32>, unwrap_dts: bool) -> Result<Self> {
        Self::open_from(path, subtrack, max_rate, None, unwrap_dts, crate::pcm::Reader::playback(path), None)
    }

    /// The file may already be open from checking whether the sink takes its bitstream.
    fn open_from(path: &str, subtrack: u32, max_rate: Option<u32>, output: Option<Output>, unwrap_dts: bool,
                 pcm: Option<crate::pcm::Reader>, input: Option<crate::demux::Input>) -> Result<Self> {
        let gain = output.and_then(|o| o.gain);
        // A WAV that holds DTS is one of these too, where that isn't to be decoded. Else it is taken apart.
        let pcm = pcm.or_else(|| if unwrap_dts { None } else { crate::pcm::Reader::with_dts(path) });
        let decoder = match pcm {
            Some(p) => Self::open_native_with(path, subtrack, max_rate, Source::Pcm(Box::new(p)), output.unwrap_or_default().pcm),
            None => Self::open_plain(path, subtrack, max_rate, output, input),
        };
        decoder
            .and_then(|d| Self::check_dts(d, path, subtrack, unwrap_dts, gain))
            .inspect_err(|e| crate::errlog::report(&crate::errlog::source(path, subtrack), &format!("can't be played: {e:#}")))
    }

    fn check_dts(mut d: Self, path: &str, subtrack: u32, unwrap_dts: bool, gain: Option<f64>) -> Result<Self> {
        let candidate = matches!(d.src, Source::Packets(_) | Source::Pcm(_) | Source::Flac(_) | Source::WavPack(_))
            && d.resampler.is_none()
            && d.fmt.bits == 16
            && d.fmt.channels == 2
            && matches!(d.fmt.rate, 44100 | 48000);
        if !candidate {
            return Ok(d);
        }
        // Cheap common case: the first chunk has audio in it and no sync word.
        let mut bytes = Vec::new();
        if let Some(first) = d.pending.front() {
            if first.iter().any(|v| *v != 0) {
                pcm16_bytes(first, &mut bytes);
                if dts_head(&bytes).is_none() {
                    return Ok(d);
                }
                bytes.clear();
            }
        }
        // Otherwise read on (past any silent lead-in) and look for two frames in a row.
        let limit = d.fmt.rate as usize * 4 * 5;
        let (mut total, mut found) = (0usize, None);
        // How many frames of silence are before `bytes`.
        let mut before = 0;
        let (from, mut heard) = (d.pos, VecDeque::new());
        loop {
            let chunk = match d.next_inner() {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(e) => {
                    // What came before is delivered first.
                    d.failed = Some(e);
                    break;
                }
            };
            total += chunk.data.len() * 2;
            let silent = bytes.is_empty() && chunk.data.iter().all(|v| *v == 0);
            if silent {
                before += chunk.data.len() / 2;
            } else {
                pcm16_bytes(&chunk.data, &mut bytes);
            }
            heard.push_back(chunk.data);
            if silent {
                if total > limit {
                    break;
                }
                continue;
            }
            found = dts_in_pcm(&bytes);
            if found.is_some() || bytes.len() > 65536 {
                break;
            }
        }
        if found.is_none() || !unwrap_dts {
            // Not DTS, or not to be decoded: what was read while looking is delivered first.
            d.pending = heard;
            d.pos = from;
            d.raw_dts = found.is_some();
            return Ok(d);
        }
        let (at, spacing) = found.context("no DTS")?;
        bytes.drain(..at);
        let first = before + at / 4;
        let clock = demux::frames::dts::clock(&bytes).unwrap_or(d.fmt.rate);
        let dec = avcodec::Decoder::open(&Params { codec: Some(Codec::Dts), ..Default::default() }, clock, None)?;
        let precision = d.precision;
        // By the clock of the DTS, as its times are.
        let expected = d.diag.expected.map(|e| e * f64::from(d.fmt.rate) / f64::from(clock));
        let dts = DtsPcm { inner: d, buf: bytes, at: Some(first as u64), spacing, follows: true, clock, end: None, patience: DTS_SEARCHED };
        let mut w = Self::empty(Source::DtsPcm(Box::new(dts)), "dts", path, subtrack);
        // A track of a cue sheet counts from the start of the PCM.
        w.av = Some(Box::new(Av::new(dec, Holes::Exact, precision)));
        w.precision = precision;
        w.diag.expected = expected;
        w.resync = false;
        if !w.pull().unwrap_or(false) {
            // It only looked like DTS.
            let Source::DtsPcm(mut dts) = std::mem::replace(&mut w.src, Source::None) else { bail!("no DTS") };
            dts.inner.seek_inner(0.0)?;
            return Ok(dts.inner);
        }
        if let Source::DtsPcm(dts) = &mut w.src {
            dts.patience = usize::MAX;
        }
        w.fmt = w.av.as_ref().and_then(|a| a.format()).context("no DTS")?.0;
        if let Some(av) = &mut w.av {
            av.gain = gain.unwrap_or(1.0);
        }
        let first = w.produce()?;
        w.pending.push_back(first);
        Ok(w)
    }

    /// One that has read nothing yet.
    fn empty(src: Source, codec: &str, path: &str, subtrack: u32) -> Self {
        Decoder {
            src,
            diag: Diag::new(path, subtrack),
            av: None,
            dsd: None,
            failed: None,
            resampler: None,
            source_rate: 0,
            precision: 28,
            feed: None,
            silent: 0,
            pending: VecDeque::new(),
            eof_sent: false,
            flushed: false,
            resync: true,
            pos: 0.0,
            skip: 0,
            remain: None,
            range_start: 0.0,
            range_len: None,
            trim_to: None,
            fmt: PcmFormat { rate: 0, channels: 0, bits: 0, chmap: vec![], spdif: None },
            codec: codec.to_string(),
            raw_dts: false,
            gain: 1.0,
        }
    }

    fn open_plain(path: &str, subtrack: u32, max_rate: Option<u32>, output: Option<Output>, input: Option<demux::Input>) -> Result<Self> {
        let output = output.unwrap_or_default();
        if let Some(input) = input {
            return Self::open_demuxed(path, subtrack, max_rate, output, input);
        }
        if crate::flacsrc::is_flac(path) {
            if let Some(f) = Flac::open(path)? {
                return Self::open_native(path, subtrack, max_rate, Source::Flac(f));
            }
        }
        let mut packed_dsd = None;
        if path.to_ascii_lowercase().ends_with(".wv") {
            match crate::wavpack::Decoder::open(path)? {
                Some(w) if w.is_dsd => packed_dsd = Some(Box::new(w)),
                Some(w) => return Self::open_native_with(path, subtrack, max_rate, Source::WavPack(Box::new(w)), output.pcm),
                None => {}
            }
        }
        // DSD's conversion, at a rate in bytes a second.
        let from_dsd = |layout: Layout, rate: u32, channels: usize| -> Result<Box<DsdPcm>> {
            let limited = |rate: u32| max_rate.map_or(rate, |m| under(rate, m));
            let out = if output.dsd_rate != 0 { output.dsd_rate } else { limited(if rate >= 352800 { dsd_pcm_rate(rate) } else { rate }) };
            Ok(Box::new(DsdPcm::new(layout, channels, rate, out, 10f64.powf(crate::config::DSD_GAIN_DB / 20.0), output.whole, output.pcm.precision)?))
        };
        let kind = if crate::bluray::is_folder_disc(path) { Some(dvd::Kind::Bluray) } else if is_iso(path) { crate::dvd::kind(path).ok() } else { None };
        let sacd = if kind == Some(dvd::Kind::Sacd) { sacd::Image::open(path).ok() } else { None };
        // `expected`: where the audio should end, for spotting data that runs out.
        let (src, dsd, chmap, expected, codec) = if let Some(f) = crate::dsdfile::Reader::file(path)? {
            let channels = f.chmap.len();
            let dsd = from_dsd(f.layout, f.rate, channels)?;
            let (chmap, expected, codec) = (f.chmap.clone(), f.declared(), f.codec());
            let own_dst = f.packed().then(|| OwnDst::new(channels, f.rate));
            (Source::DsdFile { reader: Box::new(f), own_dst }, dsd, chmap, Some(expected), codec)
        } else if let Some(w) = packed_dsd {
            let dsd = from_dsd(Layout::PLAIN, w.fmt.rate, w.fmt.channels as usize)?;
            let (chmap, expected) = (w.fmt.chmap.clone(), w.duration());
            (Source::WavPackDsd(w), dsd, chmap, expected, "wavpack")
        } else if let Some(mut image) = sacd {
            let disc = image.disc()?;
            let (area, track) = disc.locate(subtrack)?;
            let dst = area.dst.then(|| OwnDst::new(area.channels as usize, area.dsd_rate / 8));
            let dsd = from_dsd(Layout::PLAIN, area.dsd_rate / 8, area.channels as usize)?;
            let expected = track.frames as f64 / sacd::FRAMES_PER_SEC as f64;
            let whole = (area.dsd_rate / 8 / sacd::FRAMES_PER_SEC) as usize * area.channels as usize;
            let src = Source::Sacd(Box::new(Sacd { frames: TrackFrames::new(path, area, track)?, track: track.clone(), whole, read: 0, given: 0, heard: 0, dst }));
            let chmap = match area.channels {
                3 => vec![0, 1, 2],
                4 => vec![0, 1, 4, 5],
                5 => vec![0, 1, 2, 4, 5],
                6 => vec![0, 1, 2, 3, 4, 5],
                n => (0..n as i32).collect(),
            };
            (src, dsd, chmap, Some(expected), if area.dst { "dst" } else { "dsd" })
        } else if let Some((number, si, chapter)) = dvdv::locate(subtrack).filter(|_| kind == Some(dvd::Kind::Video)) {
            let title = dvdv::open_title(path, number)?;
            let coding = title.audio.get(si).ok_or_else(|| anyhow!("audio stream {si} missing"))?.coding;
            let (from, len) = *title.songs().get(chapter.wrapping_sub(1)).ok_or_else(|| anyhow!("chapter {chapter} missing"))?;
            let mut reader = dvdv::Reader::new(path, &title, si)?;
            // A resampler gets a little of what follows.
            reader.until(from + len, LEAD);
            reader.jump(from)?;
            let Some(codec) = coding.codec() else {
                let f = reader.lpcm()?.context("missing DVD-Video LPCM stream")?;
                let channels = usize::from(f.channels);
                let chmap = speakers::order(speakers::default_mask(channels), channels);
                let fmt = PcmFormat { rate: f.rate, channels: f.channels, bits: round_bits(f.bits.into()), chmap, spdif: None };
                let src = Source::DvdPcm(Box::new(DvdPcm { reader: DvdReader::Video(reader), fmt, data: Vec::new(), pts: None }));
                let mut d = Self::open_native_with(path, subtrack, max_rate, src, output.pcm)?;
                d.dvd_chapter(from, from + len)?;
                return Ok(d);
            };
            let dec = avcodec::Decoder::open(&Params { codec: Some(codec), ..Default::default() }, 90_000, None)?;
            let mut d = Self::empty(Source::Dvdv(Box::new(reader)), coding.names().0, path, subtrack);
            d.range_start = from;
            d.begin_av(Av::new(dec, Holes::Leave, output.pcm.precision), max_rate, output)?;
            d.dvd_chapter(from, from + len)?;
            return Ok(d);
        } else if kind == Some(dvd::Kind::Bluray) {
            let (disc, song) = crate::bdsrc::open(path, subtrack, output.gain.unwrap_or(1.0))?;
            return Self::open_song(path, subtrack, max_rate, disc, song, output.pcm);
        } else if is_iso(path) {
            let disc = dvda::open_disc(path)?;
            let (ts, tn, track) = (subtrack / 10000, subtrack / 100 % 100, (subtrack % 100) as usize);
            let title = disc
                .titles
                .iter()
                .find(|t| t.titleset == ts && t.title == tn)
                .ok_or_else(|| anyhow!("title missing"))?;
            let info = title.tracks.get(track.wrapping_sub(1)).ok_or_else(|| anyhow!("track missing"))?;
            if info.format.mlp {
                return Self::open_native(path, subtrack, max_rate, Source::Mlp(Box::new(crate::mlpsrc::Mlp::disc(path, title, track - 1)?)));
            }
            let reader = dvda::Reader::new(path, title, track - 1)?;
            let f = reader.format;
            let fmt = PcmFormat {
                rate: f.rate, channels: f.channels(), bits: round_bits(f.bits.into()),
                chmap: dvda::channel_order(f.assignment).to_vec(), spdif: None,
            };
            let reader = DvdReader::Audio { reader, first_pts: info.first_pts, duration: info.pts_len as f64 / 90000.0 };
            let src = Source::DvdPcm(Box::new(DvdPcm { reader, fmt, data: Vec::new(), pts: None }));
            return Self::open_native_with(path, subtrack, max_rate, src, output.pcm);
        } else {
            let failed = match demux::open(path, Want::Audio) {
                Ok(input) => return Self::open_demuxed(path, subtrack, max_rate, output, input),
                Err(e) => e,
            };
            // Under another name, or with something else before it.
            return match own_kind(path) {
                Some(demux::sniff::Kind::Flac) => Self::open_native(path, subtrack, max_rate, Source::Flac(Flac::open_bare(path)?)),
                Some(demux::sniff::Kind::WavPack) => match crate::wavpack::Decoder::open(path)?.filter(|w| !w.is_dsd) {
                    Some(w) => Self::open_native_with(path, subtrack, max_rate, Source::WavPack(Box::new(w)), output.pcm),
                    None => Err(failed),
                },
                _ => Err(failed),
            };
        };
        let mut d = Self::empty(src, codec, path, subtrack);
        d.diag.expected = expected;
        d.precision = output.pcm.precision;
        let bits = if dsd.out_rate == dsd.rate || output.whole { 32 } else { 24 };
        d.fmt = PcmFormat { rate: dsd.out_rate, channels: dsd.channels() as u16, bits, chmap, spdif: None };
        d.dsd = Some(dsd);
        d.sacd_seek(0)?;
        if !d.pull()? {
            return Err(anyhow!("no decodable audio in {path}"));
        }
        let first = d.produce()?;
        d.pending.push_back(first);
        Ok(d)
    }

    /// A Blu-ray's song, which begins at `from` on the playlist and is `len` long. The disc was opened there.
    fn open_song(path: &str, subtrack: u32, max_rate: Option<u32>, disc: crate::bdsrc::Disc, (from, len): (f64, f64), pcm: crate::config::Resampling) -> Result<Self> {
        let mut d = Self::open_native_with(path, subtrack, max_rate, Source::Bluray(Box::new(disc)), pcm)?;
        (d.range_start, d.range_len) = (from, Some(len));
        d.remain = Some(d.frames_between(from, from + len));
        if d.resampler.is_some() {
            d.lead_in()?;
        }
        Ok(d)
    }

    /// Where a track begins within what a resampler was only just put behind: gives that the sound before it.
    fn lead_in(&mut self) -> Result<()> {
        if self.range_start > 0.0 { self.seek_inner(0.0) } else { Ok(()) }
    }

    /// What `demux` took apart, by what decodes it.
    fn open_demuxed(path: &str, subtrack: u32, max_rate: Option<u32>, output: Output, input: demux::Input) -> Result<Self> {
        let params = &input.stream().params;
        let codec = params.codec.with_context(|| format!("{path} doesn't say how its sound is coded"))?;
        let native = |src| Self::open_native(path, subtrack, max_rate, src);
        let input = match codec {
            Codec::Flac => return native(Source::Flac(Flac::demuxed(input)?)),
            Codec::Mlp | Codec::TrueHd => return native(Source::Mlp(Box::new(crate::mlpsrc::Mlp::file(input)?))),
            Codec::Alac | Codec::Tta | Codec::Ape | Codec::Tak | Codec::WmaLossless | Codec::WavPack | Codec::Pcm(_) | Codec::BlurayPcm => {
                return Self::open_native_with(path, subtrack, max_rate, Source::Packets(Box::new(Packets::open(input)?)), output.pcm);
            }
            Codec::Dts if params.dts == demux::Dts::Lossless => match crate::dtssrc::Dts::file(input)? {
                Ok(dts) => return native(Source::Dts(Box::new(dts))),
                Err(input) => input,
            },
            _ => input,
        };
        let dec = avcodec::Decoder::new(input.stream())?;
        let holes = if input.paced { Holes::Exact } else { Holes::Fill };
        let expected = input.declared();
        let mut d = Self::empty(Source::File(Box::new(input)), codec.name(), path, subtrack);
        d.diag.expected = expected;
        d.begin_av(Av::new(dec, holes, output.pcm.precision), max_rate, output)?;
        Ok(d)
    }

    /// Takes the output's format from the first frame that libavcodec gives: what a container says isn't reliable.
    fn begin_av(&mut self, av: Av, max_rate: Option<u32>, output: Output) -> Result<()> {
        self.av = Some(Box::new(av));
        self.precision = output.pcm.precision;
        if !self.pull()? {
            bail!("no decodable audio in {}", self.diag.path);
        }
        let chapter = matches!(self.src, Source::Dvdv(_));
        if chapter {
            self.find_chapter();
        }
        let (fmt, sample, planar) = self.av.as_ref().and_then(|a| a.format()).context("no frame")?;
        self.fmt = fmt;
        let (own, float) = (self.fmt.rate, matches!(sample, Sample::F32 | Sample::F64));
        let rate = max_rate.map_or(own, |m| under(own, m));
        // Floating-point samples stay as they are until after the filter.
        let rate = if float { output.pcm.output_rate(rate) } else { rate };
        if rate != own {
            let mut r = Resampler::new((sample, planar), self.fmt.channels, own, rate, 1.0, true, output.pcm.precision)?;
            r.before = output.gain.filter(|_| float).unwrap_or(1.0);
            self.resampler = Some(r);
            self.source_rate = own;
            // Resampled audio is 24-bit, whatever the source was.
            (self.fmt.rate, self.fmt.bits) = (rate, 24);
        } else if let (Some(av), Some(gain), true) = (&mut self.av, output.gain, float) {
            av.gain = gain;
        }
        // A chapter is sought before it is played.
        if !chapter {
            let first = self.produce()?;
            self.pending.push_back(first);
        }
        Ok(())
    }

    /// Takes the track's format from the first frame that begins within a DVD's chapter: the reader begins earlier, where the sound may
    /// have other channels.
    fn find_chapter(&mut self) {
        let damage = (self.diag.bad, self.diag.first_bad);
        let mut at = self.range_start;
        while let Some(block) = self.av.as_mut().and_then(|av| av.next()) {
            at = block.at.map_or(at, |t| t - EARLY as f64);
            if at >= self.range_start - 0.0001 {
                break;
            }
            at += block.frames as f64 / f64::from(block.rate.max(1));
            // What can't be read is told when it is played.
            if !self.pull().unwrap_or(false) {
                break;
            }
        }
        if let Some(av) = &mut self.av {
            av.adopt();
        }
        // It isn't the chapter's.
        (self.diag.bad, self.diag.first_bad) = damage;
    }

    fn dvd_chapter(&mut self, from: f64, to: f64) -> Result<()> {
        self.set_range(from, to)?;
        // A DVD's sound may begin a little before its picture: cut there too.
        if from == 0.0 {
            self.seek(0.0)?;
        }
        Ok(())
    }

    /// Use this many threads for what is heavy: DSD, and unpacking it. What comes out stays the same.
    pub fn spread(&mut self, threads: usize) {
        if let Some(dsd) = self.dsd.as_mut() {
            dsd.spread(threads);
        }
        if let Some(dst) = self.src.dst() {
            dst.frames.spread(threads);
        } else if let Source::WavPackDsd(w) = &mut self.src {
            w.spread(threads);
        }
    }

    /// As `spread`, but for DST in the converter: with the threads that it lends just now. Unpacking takes
    /// most of the time, and goes on while what came before is converted.
    fn use_lent(&mut self, dsd: &mut DsdPcm) {
        let Some(threads) = crate::spread::lent() else { return };
        let Some(dst) = self.src.dst() else { return };
        let converting = if threads > 1 { (threads / 2).clamp(2, dsd.channels().max(2)) } else { 1 };
        dsd.spread(converting);
        dst.frames.share(if threads > 1 { threads.saturating_sub(converting).max(1) } else { 1 });
    }

    /// How many bytes of DSD to read and convert at once.
    fn dsd_at_once(&mut self, dsd: &DsdPcm) -> usize {
        match self.src.dst() {
            // All that is unpacked at once, so that unpacking and converting always go on together.
            Some(dst) if dsd.is_spread() && crate::spread::lent().is_some() => {
                dsd.at_once().max(dst.frames.at_once() * dst.frames.frame_bytes())
            }
            _ => dsd.at_once(),
        }
    }

    /// The native decoders deliver interleaved, left-justified PCM.
    fn open_native(path: &str, subtrack: u32, max_rate: Option<u32>, src: Source) -> Result<Self> {
        Self::open_native_with(path, subtrack, max_rate, src, Default::default())
    }

    fn open_native_with(path: &str, subtrack: u32, max_rate: Option<u32>, src: Source, pcm: crate::config::Resampling) -> Result<Self> {
        let (codec, fmt) = match &src {
            Source::DvdPcm(p) => ("pcm", p.fmt.clone()),
            Source::Pcm(p) => (p.codec(), p.fmt.clone()),
            Source::Flac(f) => ("flac", f.fmt.clone()),
            Source::WavPack(w) => ("wavpack", w.fmt.clone()),
            Source::Packets(p) => (p.codec(), p.fmt.clone()),
            // Known after the first unit.
            Source::Mlp(m) => ("", m.fmt.clone()),
            Source::Dts(s) => ("dts", s.fmt.clone()),
            Source::Bluray(b) => ("", b.fmt.clone()),
            _ => unreachable!(),
        };
        let mut d = Self::empty(src, codec, path, subtrack);
        (d.fmt, d.precision) = (fmt, pcm.precision);
        if !d.pull()? {
            return Err(anyhow!("no decodable audio in {path}"));
        }
        // The real format is only certain after the first block.
        let (source, duration) = match &d.src {
            Source::DvdPcm(p) => (p.fmt.clone(), match &p.reader {
                DvdReader::Audio { duration, .. } => Some(*duration),
                DvdReader::Video(_) => None,
            }),
            Source::Pcm(p) => (p.fmt.clone(), Some(p.declared())),
            Source::Flac(f) => (f.fmt.clone(), f.duration()),
            Source::WavPack(w) => (w.fmt.clone(), w.duration()),
            Source::Packets(p) => (p.fmt.clone(), p.declared()),
            Source::Mlp(m) => (m.fmt.clone(), m.duration()),
            Source::Dts(s) => (s.fmt.clone(), s.duration()),
            Source::Bluray(b) => (b.fmt.clone(), None),
            _ => unreachable!(),
        };
        d.diag.expected = duration;
        if let Source::Mlp(m) = &d.src {
            d.codec = m.codec().to_string();
        }
        if let Source::Bluray(b) = &d.src {
            d.codec = b.codec.clone();
        }
        d.fmt = max_rate.map_or(source.clone(), |m| source.limited(m));
        let floating = match &d.src {
            Source::Pcm(p) => p.float_bits(),
            Source::WavPack(w) if w.is_float => Some(32),
            Source::Packets(p) => p.float_bits(),
            _ => None,
        };
        let high = floating.is_some() && source.rate >= 352800 && pcm.rate == 0;
        if high {
            let rate = dsd_pcm_rate(source.rate);
            d.fmt.rate = max_rate.map_or(rate, |max| under(rate, max));
        } else if floating.is_some() {
            d.fmt.rate = pcm.output_rate(d.fmt.rate);
        }
        if d.fmt.rate != source.rate {
            d.fmt.bits = 24;
            let format = match floating {
                Some(64) => Sample::F64,
                Some(_) => Sample::F32,
                None => Sample::I32,
            };
            let gain = if high { 10f64.powf(crate::config::DSD_GAIN_DB / 20.0) } else { 1.0 };
            d.resampler = Some(Resampler::new((format, false), source.channels, source.rate, d.fmt.rate, gain, !high, pcm.precision)?);
            d.source_rate = source.rate;
        }
        if matches!(d.src, Source::Mlp(_) | Source::Dts(_)) {
            // Units have times of their own: nothing before the beginning is heard, and what can't be decoded there is silence.
            d.trim_to = Some(0.0);
        }
        let first = d.produce()?;
        d.pending.push_back(first);
        Ok(d)
    }

    /// Position the SACD reader `offset` frames (1/75 s) into the track, with pre-roll.
    fn sacd_seek(&mut self, offset: u32) -> Result<()> {
        let Source::Sacd(s) = &mut self.src else { return Ok(()) };
        let offset = offset.min(s.track.frames);
        let target = s.track.start + offset;
        // An area may have nothing before its first track.
        let from = s.frames.first_from(target.saturating_sub(SACD_PREROLL))?.map_or(target, |first| first.min(target));
        (s.read, s.given, s.heard) = (from, from, target);
        if let Some(dst) = &mut s.dst {
            dst.ahead.clear();
        }
        let per_frame = (self.fmt.rate / sacd::FRAMES_PER_SEC) as u64;
        self.skip = (target - from) as u64 * per_frame;
        self.remain = Some((s.track.frames - offset) as u64 * per_frame);
        self.pos = offset as f64 / sacd::FRAMES_PER_SEC as f64;
        self.resync = false;
        Ok(())
    }

    /// Read a native block or receive a frame from libavcodec. Returns false at end of stream.
    fn pull(&mut self) -> Result<bool> {
        if self.dsd.is_none() {
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
        }
        // barfoo's own decoders: read the next block, noting any damage passed over on the way.
        macro_rules! native {
            ($($kind:ident),*) => {
                match &mut self.src {
                    $(Source::$kind(s) => {
                        let got = s.read();
                        for at in s.damage() {
                            self.diag.damaged(at);
                        }
                        self.diag.settling = false;
                        return got;
                    })*
                    _ => {}
                }
            };
        }
        if let Source::Pcm(p) = &mut self.src {
            return p.read();
        }
        if let Source::DvdPcm(p) = &mut self.src {
            self.diag.settling = false;
            return p.read();
        }
        native!(Flac, WavPack, Packets, Mlp, Dts, Bluray);
        let Some(av) = self.av.as_mut() else {
            let Some(mut dsd) = self.dsd.take() else { return Ok(false) };
            let got = self.pull_dsd(&mut dsd);
            self.dsd = Some(dsd);
            return got;
        };
        if av.waits() {
            return Ok(true);
        }
        // Times the decoder failed to give a frame since the last good one.
        let mut failures = 0u32;
        loop {
            let failed = match av.dec.receive() {
                Got::Frame(_) => None,
                Got::More if !self.eof_sent => Some(None),
                Got::More | Got::End => {
                    // Silence that is only known by the length.
                    let end = match &self.src {
                        Source::File(i) => if let Length::Exact(l) = i.stream().length { Some(i.stream().seconds(l)) } else { None },
                        Source::DtsPcm(d) => d.end.map(|e| e as f64 / f64::from(d.clock)),
                        _ => None,
                    };
                    return Ok(av.ended(end, self.pos));
                }
                Got::Failed(why) => Some(Some(why)),
            };
            match failed {
                None => {
                    self.diag.settling = false;
                    failures = 0;
                    if av.arrived() {
                        return Ok(true);
                    }
                    continue;
                }
                Some(Some(why)) => {
                    failures += 1;
                    if failures >= FAILURES_IN_A_ROW {
                        // The decoder can't go on: the track ends here and the log gives this
                        // as the reason, so the failures counted as damage before it come off.
                        if !self.diag.settling {
                            self.diag.bad = self.diag.bad.saturating_sub(u64::from(failures - 1));
                        }
                        bail!("the decoder failed {failures} times in a row: {why}");
                    }
                    // A damaged frame: passed over, and counted for the log.
                    self.diag.damaged(self.pos);
                    continue;
                }
                Some(None) => {}
            }
            let taken = match &mut self.src {
                Source::File(input) => {
                    let more = input.read(&mut av.packet)?;
                    for at in input.damage() {
                        self.diag.damaged(at);
                    }
                    more.then(|| av.dec.send(&av.packet))
                }
                Source::DtsPcm(dts) => dts.next()?.map(|(frame, at)| av.dec.send_data(&frame, Some(at as i64))),
                Source::Dvdv(reader) => reader.read(&mut av.packet)?.then(|| av.dec.send_data(&av.packet.data, av.packet.time.map(|t| t + EARLY * 90_000))),
                _ => return Ok(false),
            };
            match taken {
                Some(true) => {}
                Some(false) => self.diag.damaged(self.pos),
                None => {
                    av.dec.finish();
                    self.eof_sent = true;
                }
            }
        }
    }

    /// Reads as much DSD as it is best to convert at once. Returns false at the end.
    fn pull_dsd(&mut self, dsd: &mut DsdPcm) -> Result<bool> {
        self.use_lent(dsd);
        // It may have been read while what came before was converted.
        if dsd.packets.is_empty() {
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
            let at_once = self.dsd_at_once(dsd);
            dsd.packets = self.read_dsd(at_once, dsd.bytes_per_second(), self.pos)?;
        }
        Ok(!dsd.packets.is_empty())
    }

    /// Converts what `pull_dsd` read. Where that is shared out over threads, the next stretch is unpacked
    /// meanwhile: neither can use all of them all the time.
    fn convert_dsd(&mut self, dsd: &mut DsdPcm) -> Result<Vec<i32>> {
        let unpacks = matches!(self.src, Source::WavPackDsd(_)) || self.src.dst().is_some();
        if !unpacks || !dsd.is_spread() {
            return dsd.convert();
        }
        let (at_once, rate) = (self.dsd_at_once(dsd), dsd.bytes_per_second());
        let next = self.pos + dsd.packets.iter().map(Vec::len).sum::<usize>() as f64 / rate;
        let (done, read) = std::thread::scope(|s| {
            let converting = std::thread::Builder::new().name("converting".into()).spawn_scoped(s, || dsd.convert());
            let read = converting.is_ok().then(|| self.read_dsd(at_once, rate, next));
            (converting.ok().map(|c| c.join().unwrap_or_else(|e| std::panic::resume_unwind(e))), read)
        });
        match read {
            Some(Ok(packets)) => dsd.packets = packets,
            Some(Err(e)) => self.failed = Some(e),
            None => {}
        }
        // There may have been no thread for it.
        done.unwrap_or_else(|| dsd.convert())
    }

    /// Packets of DSD with `at_once` bytes or more, or what is left. `rate`: in bytes a second. `pos`: where
    /// the first one falls, for the log.
    fn read_dsd(&mut self, at_once: usize, rate: f64, pos: f64) -> Result<Vec<Vec<u8>>> {
        let (mut packets, mut bytes) = (Vec::new(), 0);
        while !self.eof_sent && (bytes == 0 || bytes < at_once) {
            let at = pos + bytes as f64 / rate;
            match self.dsd_packet(at) {
                Ok(Some(packet)) => {
                    (self.diag.settling, self.resync) = (false, false);
                    bytes += packet.len();
                    packets.push(packet);
                }
                Ok(None) => self.eof_sent = true,
                Err(e) if bytes == 0 => return Err(e),
                Err(e) => {
                    self.failed = Some(e);
                    break;
                }
            }
        }
        Ok(packets)
    }

    /// The next packet of plain DSD. `at`: where it falls, for the log.
    fn dsd_packet(&mut self, at: f64) -> Result<Option<Vec<u8>>> {
        /// DSD that won't unpack is silence, and counted.
        fn or_silence(unpacked: Result<Vec<u8>>, dst: &OwnDst, diag: &mut Diag, at: f64) -> Vec<u8> {
            unpacked.unwrap_or_else(|_| {
                diag.damaged(at);
                vec![crate::wavpack::DSD_SILENCE; dst.frames.frame_bytes()]
            })
        }
        match &mut self.src {
            Source::DsdFile { reader, own_dst } => {
                let Some(dst) = own_dst else { return reader.read() };
                let unpacked = dst.next(|| reader.read())?;
                Ok(unpacked.map(|u| or_silence(u, dst, &mut self.diag, at)))
            }
            Source::Sacd(s) => {
                let got = if let Some(mut dst) = s.dst.take() {
                    // An empty frame won't unpack.
                    let unpacked = dst.next(|| Ok(s.next()?.map(|(data, _)| data)));
                    s.dst = Some(dst);
                    unpacked?.map(|u| u.map_or((Vec::new(), true), |data| (data, false)))
                } else {
                    s.next()?
                };
                let Some((mut data, lost)) = got else { return Ok(None) };
                if data.is_empty() {
                    data = vec![crate::wavpack::DSD_SILENCE; s.whole];
                }
                if let Some(at) = s.give(lost) {
                    self.diag.damaged(at);
                }
                Ok(Some(data))
            }
            Source::WavPackDsd(w) => {
                let got = w.read();
                for at in w.damage() {
                    self.diag.damaged(at);
                }
                Ok(got?.then(|| w.dsd.clone()))
            }
            _ => Ok(None),
        }
    }

    /// Turn the current block into interleaved output samples.
    fn produce(&mut self) -> Result<Vec<i32>> {
        let gain = self.gain;
        let dvd = matches!(self.src, Source::DvdPcm(_));
        let native = match &mut self.src {
            Source::Pcm(p) => {
                if let Some(r) = self.resampler.as_mut().filter(|_| p.float_bits().is_some()) {
                    // A seek there is to the sample.
                    self.feed = None;
                    if std::mem::take(&mut self.resync) { self.pos = p.at(); }
                    return p.filtered(r);
                }
                if gain == 1.0 { p.unpack() } else { p.unpack_by(gain) }
                Some((p.at(), &mut p.data))
            }
            Source::DvdPcm(p) => Some((p.pts.map_or(self.pos, |pts| pts as f64 / 90000.0), &mut p.data)),
            Source::Flac(f) => Some((f.at(), &mut f.data)),
            Source::WavPack(w) => {
                if w.is_float {
                    if let Some(r) = self.resampler.as_mut() {
                        self.feed = None;
                        if std::mem::take(&mut self.resync) { self.pos = w.at(); }
                        return r.run_float(bytes_of(&w.data), 32);
                    }
                    whole_numbers(&mut w.data, 32, gain);
                }
                Some((w.at(), &mut w.data))
            }
            Source::Packets(p) => {
                if let Some(bits) = p.float_bits() {
                    if let Some(r) = self.resampler.as_mut() {
                        self.feed = None;
                        if std::mem::take(&mut self.resync) { self.pos = p.at(); }
                        return r.run_float(bytes_of(&p.data), bits);
                    }
                    whole_numbers(&mut p.data, bits, gain);
                }
                Some((p.at(), &mut p.data))
            }
            Source::Mlp(m) => Some((m.at(), &mut m.data)),
            Source::Dts(s) => Some((s.at(), &mut s.data)),
            Source::Bluray(b) => Some((b.at(), &mut b.data)),
            _ => None,
        };
        if let Some((at, samples)) = native {
            let mut data = std::mem::take(samples);
            // On every one until the target is reached, as a disc's clips may not follow each other exactly.
            if self.feed.is_some() {
                let ch = self.fmt.channels.max(1) as usize;
                let early = self.not_for_resampler(at, data.len() / ch, self.source_rate);
                data.drain(..early * ch);
            } else if std::mem::take(&mut self.resync) || self.trim_to.is_some() && self.resampler.is_none() {
                self.pos = at;
            } else if dvd {
                self.after_break(at);
            }
            return match self.resampler.as_mut() {
                Some(r) => r.run_pcm(&data),
                None => Ok(data),
            };
        }
        let Some(av) = &mut self.av else {
            let mut dsd = self.dsd.take().context("missing DSD converter")?;
            let samples = self.convert_dsd(&mut dsd);
            self.dsd = Some(dsd);
            return samples;
        };
        // Position from the frame's own timestamp after a seek, and on every frame until the
        // seek target is reached: a decoder finding its feet after a jump can drop or hold
        // frames, so counted samples alone drift. Not so with a resampler, whose output comes
        // later than its input.
        let block = av.next().context("nothing was decoded")?;
        let at = block.at.map(|t| if matches!(self.src, Source::Dvdv(_)) { t - EARLY as f64 } else { t });
        let mut early = 0;
        if self.feed.is_some() {
            early = self.not_for_resampler(at.unwrap_or(self.pos), block.frames, block.rate);
        } else if self.resync || self.trim_to.is_some() && !self.resamples() {
            self.pos = at.unwrap_or(self.pos);
            self.resync = false;
        } else if let Some(at) = at.filter(|_| matches!(self.src, Source::Dvdv(_))) {
            self.after_break(at);
        }
        let Some(av) = &mut self.av else { bail!("no decoder") };
        av.make(&block, early, self.resampler.as_mut(), &self.fmt)
    }

    /// Sound of a DVD-Video that begins at `at`. Where that isn't where the samples before it ended, as after a break between two
    /// cells, the chapter goes on and ends by the times from there on, as the next one begins by them.
    fn after_break(&mut self, at: f64) {
        let Some(len) = self.range_len.filter(|_| self.resampler.is_none()) else { return };
        if (at - self.pos).abs() > BREAK {
            self.remain = Some(((self.range_start + len - at) * f64::from(self.fmt.rate)).round().max(0.0) as u64);
            self.pos = at;
        }
    }

    /// How many frames at the start of a block are from before the place where the resampler is to begin. `at`: the
    /// block's time; `rate`: its own, as a stream can change that.
    fn not_for_resampler(&mut self, at: f64, frames: usize, rate: u32) -> usize {
        let Some(from) = self.feed else { return 0 };
        let rate = if rate > 0 { rate } else { self.source_rate } as f64;
        let early = ((from - at) * rate).round();
        if early < frames as f64 {
            // Exactly on a whole frame of the output, unless the sound begins later.
            self.pos = if early < 0.0 { at } else { from };
            self.feed = None;
            self.resync = false;
        } else {
            // Where the next one begins, if it doesn't say so itself.
            self.pos = at + frames as f64 / rate;
        }
        early.clamp(0.0, frames as f64) as usize
    }

    /// Whether what comes out now has gone through a resampler.
    fn resamples(&self) -> bool {
        match &self.av {
            Some(av) if av.odd() => av.rate() != self.fmt.rate,
            _ => self.resampler.is_some(),
        }
    }

    /// Apply the local rate only after DTS detection, including the packets read
    /// ahead during detection. Never filter a bitstream or resample DSD twice.
    fn resample_pcm(&mut self, options: crate::config::Resampling) -> Result<()> {
        let target = options.output_rate(self.fmt.rate);
        if target == self.fmt.rate || self.raw_dts || self.dsd.is_some() || self.resampler.is_some() {
            return Ok(());
        }
        let mut r = Resampler::pcm(self.fmt.channels, self.fmt.rate, target, true, options.precision)?;
        r.buffered_pcm = true;
        (self.source_rate, self.precision) = (self.fmt.rate, options.precision);
        for packet in &mut self.pending {
            *packet = r.run_pcm(packet)?;
        }
        self.resampler = Some(r);
        self.fmt.rate = target;
        self.fmt.bits = 24;
        if let Some(len) = self.range_len {
            self.remain = Some(self.frames_between(self.range_start, self.range_start + len));
            self.lead_in()?;
        }
        Ok(())
    }

    pub fn next(&mut self) -> Result<Option<Chunk>> {
        match self.next_inner() {
            Ok(None) => {
                self.check_end();
                Ok(None)
            }
            Err(e) => {
                let at = fmt_time((self.pos - self.range_start).max(0.0));
                self.diag.report(&format!("decoding stopped at {at}: {e:#}"));
                Err(e)
            }
            ok => ok,
        }
    }

    /// How many frames the track has, where its file tells for sure. If need be its packets are counted, unless the file is large.
    pub fn frames(&self) -> Option<u64> {
        // What is there: `diag.expected` is what the header of a file that was cut off says.
        // (A renderer waits for it.)
        let count = || counted(&self.diag.path, 128 << 20);
        let there = match &self.src {
            Source::DsdFile { reader, .. } => Some(reader.duration()),
            Source::Pcm(p) => Some(p.duration()),
            // One that was cut off ends with the last frame that is there.
            Source::Flac(f) if f.is_file() => at_most(f.duration(), f.ends(&self.diag.path), f.fmt.rate),
            Source::WavPack(w) => at_most(w.duration(), w.ends(&self.diag.path), w.fmt.rate),
            _ if self.range_len.is_some() => None,
            Source::File(input) => input.sure_length().or_else(count),
            Source::Packets(p) => p.sure_length().or_else(count),
            Source::Mlp(_) | Source::Dts(_) => self.diag.expected.or_else(count),
            // The DTS has a sample for each of the PCM it lies in.
            Source::DtsPcm(d) => d.inner.frames().map(|n| n as f64 / f64::from(d.clock)),
            _ => self.diag.expected,
        };
        let end = match (self.range_len.map(|l| self.range_start + l), there) {
            (Some(asked), Some(there)) => asked.min(there),
            (asked, there) => asked.or(there)?,
        };
        Some(self.frames_between(self.range_start, end)).filter(|n| *n > 0)
    }

    /// At the end of the audio: if it ended more than a second before the source said it
    /// would (a damaged or incomplete file or disc image), report it.
    fn check_end(&mut self) {
        if std::mem::replace(&mut self.diag.ended, true) || self.remain == Some(0) {
            return;
        }
        let expected = self.range_len.map(|l| self.range_start + l).or(self.diag.expected);
        if let Some(exp) = expected.filter(|e| self.pos + 1.0 < *e) {
            self.diag.report(&crate::errlog::early_end(self.pos, exp, self.range_start));
        }
    }

    fn next_inner(&mut self) -> Result<Option<Chunk>> {
        let ch = self.fmt.channels.max(1) as usize;
        loop {
            if self.remain == Some(0) {
                return Ok(None);
            }
            let mut data = if self.silent > 0 {
                let n = self.silent.min(4096);
                self.silent -= n;
                vec![0; n as usize * ch]
            } else if let Some(d) = self.pending.pop_front() {
                d
            } else if self.pull()? {
                self.produce()?
            } else if let (false, Some(dsd)) = (self.flushed, self.dsd.as_mut()) {
                self.flushed = true;
                dsd.rest()?
            } else if !self.flushed && (self.resampler.is_some() || self.av.as_ref().is_some_and(|a| a.fitted())) {
                self.flushed = true;
                match (&mut self.av, &mut self.resampler) {
                    (Some(av), _) if av.fitted() => av.rest(&self.fmt)?,
                    (_, Some(r)) => r.drain()?,
                    _ => Vec::new(),
                }
            } else {
                return Ok(None);
            };
            if let Some(t) = self.trim_to {
                let frames = data.len() / ch;
                let rate = self.fmt.rate.max(1) as f64;
                // The sound begins later than what is wanted: silence before it, so that everything keeps its time.
                let sure = self.remain.is_some() || self.av.as_ref().is_some_and(|a| a.exact());
                if frames > 0 && self.pos - t > GAP && (sure || self.pos - t < LONG_GAP) {
                    let late = ((self.pos - t) * rate).round() as u64;
                    self.silent = self.remain.map_or(late, |r| late.min(r));
                    self.pending.push_front(data);
                    (self.pos, self.trim_to) = (t, None);
                    continue;
                }
                // What a resampler gives begins on a whole frame.
                let over = if self.resampler.is_some() { (t * rate).round() - (self.pos * rate).round() } else { ((t - self.pos) * rate).round() };
                let cut = (over.max(0.0) as usize).min(frames);
                data.drain(..cut * ch);
                self.pos += cut as f64 / rate;
                if cut < frames {
                    self.trim_to = None;
                }
            }
            let drop = self.skip.min((data.len() / ch) as u64);
            self.skip -= drop;
            data.drain(..drop as usize * ch);
            if let Some(r) = self.remain.as_mut() {
                let keep = (*r).min((data.len() / ch) as u64);
                data.truncate(keep as usize * ch);
                *r -= keep;
            }
            if data.is_empty() {
                continue;
            }
            let pos = (self.pos - self.range_start).max(0.0);
            self.pos += (data.len() / ch) as f64 / self.fmt.rate.max(1) as f64;
            return Ok(Some(Chunk { data, pos }));
        }
    }

    /// Output frames from `from` to `to`, each rounded to a whole frame of the file, so tracks
    /// that meet share the frame between them exactly.
    fn frames_between(&self, from: f64, to: f64) -> u64 {
        let rate = self.fmt.rate as f64;
        ((to * rate).round() - (from * rate).round()).max(0.0) as u64
    }

    /// Confine playback to [start, end) seconds of the file (cue-sheet tracks, Blu-ray chapters).
    pub fn set_range(&mut self, start: f64, end: f64) -> Result<()> {
        if end <= start {
            return Ok(());
        }
        self.range_start = start;
        self.range_len = Some(end - start);
        if start > 0.0 {
            return self.seek(0.0);
        }
        self.remain = Some(self.frames_between(start, end));
        self.trim_to = Some(start);
        Ok(())
    }

    /// For a resampler to `rate` that takes what this gives: goes to `rel` seconds from the start of the track, or
    /// rather `LEAD` earlier, and lets it end as much later. Returns how many of the resampled frames come before that
    /// place, and how many the track has from there on.
    pub fn widen(&mut self, rel: f64, rate: u32) -> Result<(u64, u64)> {
        let frames = |secs: f64| (secs * rate as f64).round() as u64;
        let (start, end) = (self.range_start + rel, self.range_len.map(|len| self.range_start + len));
        let mut from = lead_in(start, self.fmt.rate, rate);
        if matches!(self.src, Source::Sacd(_)) {
            // It is sought by whole frames.
            from = sacd_frame(from) as f64 / sacd::FRAMES_PER_SEC as f64;
        }
        self.range_start = from;
        self.range_len = end.map(|end| end + LEAD - from);
        if start > 0.0 {
            self.seek(0.0)?;
            // A packet begins earlier. Not for an SACD, which has skipped to its frame.
            if !matches!(self.src, Source::Sacd(_)) {
                self.trim_to = Some(from);
            }
        } else if let Some(len) = self.range_len {
            // Without one an SACD's track still ends where it did.
            self.remain = Some(self.frames_between(from, from + len));
        }
        Ok((frames(start) - frames(from), end.map_or(u64::MAX, |end| frames(end).saturating_sub(frames(start)))))
    }

    /// Seek to `rel` seconds from the start of the track.
    pub fn seek(&mut self, rel: f64) -> Result<()> {
        self.seek_inner(rel).inspect_err(|e| self.diag.report(&format!("can't go to {}: {e:#}", fmt_time(rel.max(0.0)))))
    }

    fn seek_inner(&mut self, rel: f64) -> Result<()> {
        let before = (self.remain, self.trim_to, self.skip, self.pos, self.resync, self.feed);
        let done = self.go_to(rel);
        if done.is_err() {
            // It goes on from where it was. A disc's reader finds a place by reading here and there, so it has to go back.
            if matches!(self.src, Source::DvdPcm(_) | Source::Dvdv(_) | Source::Mlp(_)) {
                // There it cuts what lies before that place, or before the one that it was still on its way to.
                if self.go_to(before.1.unwrap_or(before.3) - self.range_start).is_ok() {
                    return done;
                }
            }
            (self.remain, self.trim_to, self.skip, self.pos, self.resync, self.feed) = before;
        }
        done
    }

    fn go_to(&mut self, rel: f64) -> Result<()> {
        // Not into the track before.
        let secs = rel.max(0.0) + self.range_start;
        if let Some(len) = self.range_len {
            self.remain = Some(self.frames_between(secs, self.range_start + len));
            self.trim_to = Some(secs);
        }
        let mut from = secs;
        if self.resampler.is_some() && !matches!(self.src, Source::Sacd(_)) {
            from = lead_in(secs, self.source_rate, self.fmt.rate);
            self.trim_to = Some(secs);
            self.feed = Some(from);
        }
        match &mut self.src {
            Source::Bluray(b) => {
                // Exactly there.
                b.seek(from)?;
                self.pos = from;
                if self.resampler.is_none() {
                    self.trim_to = None;
                }
                self.resync = true;
            }
            Source::File(input) => {
                input.seek(from)?;
                input.damage();
                self.pos = from;
                // It goes on with an earlier packet, as the decoder has to find its feet.
                self.trim_to = Some(secs);
                self.resync = true;
            }
            Source::Packets(p) => {
                p.seek(from)?;
                self.pos = from;
                self.resync = true;
            }
            Source::Dvdv(reader) => {
                reader.jump(from)?;
                self.pos = from;
                self.resync = true;
            }
            Source::Pcm(p) => {
                p.seek(from)?;
                self.pos = from;
                self.resync = true;
            }
            Source::WavPack(w) => {
                w.seek(from)?;
                self.pos = from;
                self.resync = true;
            }
            Source::WavPackDsd(_) | Source::DsdFile { .. } => {
                // From a little before, for the conversion's filters, and on a whole 1/75 s, so
                // that the PCM's samples fall where they do without a jump.
                let unit = sacd::FRAMES_PER_SEC as f64;
                let from = ((secs * unit).floor() - SACD_PREROLL as f64).max(0.0) / unit;
                self.pos = match &mut self.src {
                    Source::DsdFile { reader, own_dst } => {
                        let at = reader.seek(from)?;
                        if let Some(dst) = own_dst { dst.ahead.clear(); }
                        at
                    }
                    Source::WavPackDsd(w) => { w.seek(from)?; from }
                    _ => unreachable!(),
                };
                self.trim_to = Some(secs);
                self.resync = false;
            }
            Source::Flac(flac) => {
                flac.seek(from)?;
                self.pos = from;
                // In another container the block that holds the target comes whole.
                self.trim_to = Some(secs);
                self.resync = true;
            }
            Source::Sacd(_) => self.sacd_seek(sacd_frame(secs))?,
            Source::DtsPcm(dts) => {
                // Some frames earlier, as each is decoded with what is left of those before it.
                let rate = f64::from(dts.inner.fmt.rate);
                dts.inner.seek_inner((from * f64::from(dts.clock) - DTS_PREROLL).max(0.0) / rate)?;
                dts.buf.clear();
                (dts.at, dts.follows) = (None, false);
                self.pos = from;
                self.trim_to = Some(secs);
                self.resync = true;
            }
            Source::DvdPcm(p) => match &mut p.reader {
                DvdReader::Audio { reader, first_pts, duration } => {
                    // It lands near the place it is told: a little earlier, and what is too much is cut.
                    self.pos = reader.seek((from - 0.4).max(0.0), *first_pts, *duration)?;
                    if self.resampler.is_none() {
                        self.trim_to = (self.pos <= secs).then_some(secs);
                    }
                    self.resync = false;
                }
                DvdReader::Video(reader) => {
                    reader.jump(from)?;
                    self.pos = from;
                    self.resync = true;
                }
            },
            Source::None => {}
            Source::Mlp(m) => {
                m.seek(from)?;
                self.pos = from;
                // It begins at a sync point, usually before the target.
                self.trim_to = Some(secs);
                self.resync = true;
            }
            Source::Dts(s) => {
                s.seek(from)?;
                self.pos = from;
                // It begins earlier, so that nothing of the start is heard.
                self.trim_to = Some(secs);
                self.resync = true;
            }
        }
        if let Some(av) = self.av.as_mut() {
            av.reset();
        }
        if let Some(dsd) = self.dsd.as_mut() {
            dsd.reset()?;
        }
        self.failed = None;
        // An SACD's frames are found by their time.
        self.diag.settling = !matches!(self.src, Source::Sacd(_));
        self.silent = 0;
        self.pending.clear();
        self.eof_sent = false;
        self.flushed = false;
        if let Some(r) = self.resampler.as_mut() {
            // Fresh filter state; SACD pre-roll (or a few ms for files) settles it.
            r.reset()?;
        }
        Ok(())
    }
}

impl Drop for Decoder {
    /// Damaged frames are summed up once per track rather than reported one by one.
    fn drop(&mut self) {
        if self.diag.bad > 0 {
            let first = fmt_time((self.diag.first_bad.unwrap_or(0.0) - self.range_start).max(0.0));
            let n = self.diag.bad;
            self.diag.report(
                &format!("{n} damaged frame{} passed over (heard as a gap or a click), the first at {first}", if n == 1 { "" } else { "s" }),
            );
        }
    }
}

/// A length in seconds, or that of so many samples where they are fewer.
fn at_most(secs: Option<f64>, samples: Option<u64>, rate: u32) -> Option<f64> {
    let there = samples.map(|n| n as f64 / f64::from(rate.max(1)));
    match (secs, there) {
        (Some(secs), Some(there)) => Some(secs.min(there)),
        _ => secs.or(there),
    }
}

/// A native decoder's floats: IEEE samples as they lie in memory.
fn bytes_of(samples: &[i32]) -> &[u8] {
    // SAFETY: each i32 is four bytes.
    unsafe { std::slice::from_raw_parts(samples.as_ptr().cast(), samples.len() * 4) }
}

/// Makes whole numbers of floats with so many bits, of which those with 64 take two places, `gain` times as loud.
fn whole_numbers(samples: &mut Vec<i32>, bits: u8, gain: f64) {
    let full = gain * 2147483648.0;
    if bits == 32 {
        return samples.iter_mut().for_each(|v| *v = (f64::from(f32::from_bits(*v as u32)) * full) as i32);
    }
    let n = samples.len() / 2;
    for i in 0..n {
        let [a, b, c, d] = samples[2 * i].to_ne_bytes();
        let [e, f, g, h] = samples[2 * i + 1].to_ne_bytes();
        samples[i] = (f64::from_ne_bytes([a, b, c, d, e, f, g, h]) * full) as i32;
    }
    samples.truncate(n);
}

/// What the engine plays: decoded PCM, or an untouched bitstream when the sink accepts it.
pub enum Stream {
    Pcm(Decoder),
    Spdif(crate::spdif::Spdif),
}

impl Stream {
    /// `sink` lists the compressed formats the output accepts (empty = always decode).
    #[cfg(test)]
    pub fn open(track: &Track, sink: &[String]) -> Result<Self> {
        Self::open_with(track, sink, None)
    }

    /// The same. With a `gain` lossy and floating-point sound is so many times as loud while there is room above full scale, if
    /// `has_gain` says so.
    pub fn open_with(track: &Track, sink: &[String], gain: Option<f64>) -> Result<Self> {
        let settings = crate::config::settings();
        Self::open_local(track, sink, Output { pcm: settings.resampling, dsd_rate: settings.dsd_rate, whole: false, gain })
    }

    fn open_local(track: &Track, sink: &[String], output: Output) -> Result<Self> {
        let (path, subtrack) = (track.path.as_str(), track.subtrack);
        // Compressed WAVs still get their usual passthrough opportunity.
        let pcm = crate::pcm::Reader::playback(path);
        let passthrough = if pcm.is_some() || crate::dsdfile::candidate(path) || crate::flacsrc::is_flac(path) || path.to_ascii_lowercase().ends_with(".wv") {
            // Never a bitstream a receiver takes: no need to open it to see.
            Ok(crate::spdif::Tried::No(None))
        } else if subtrack == 0 && !is_iso(path) {
            crate::spdif::Spdif::try_open(path, sink)
        } else if crate::bluray::is_bluray(path) {
            crate::spdif::Spdif::try_open_bluray(path, subtrack, sink)
        } else {
            Ok(crate::spdif::Tried::No(None))
        };
        let input = match passthrough {
            Ok(crate::spdif::Tried::Yes(s)) => return Ok(Stream::Spdif(s)),
            Ok(crate::spdif::Tried::No(input)) => input,
            Err(e) => {
                crate::errlog::report(&crate::errlog::source(path, subtrack), &format!("can't be played: {e:#}"));
                return Err(e);
            }
        };
        // A sink that decodes DTS gets DTS-CD rips as untouched PCM and unwraps them itself.
        let sink_does_dts = sink.iter().any(|c| c == "dts");
        let mut d = Decoder::open_from(path, subtrack, None, Some(output), !sink_does_dts, pcm, input)?;
        if let Some(gain) = output.gain {
            d.floats_by(gain);
        }
        d.resample_pcm(output.pcm)?;
        d.set_range(track.start, track.end)?;
        Ok(Stream::Pcm(d))
    }
    pub fn fmt(&self) -> &PcmFormat {
        match self {
            Stream::Pcm(d) => &d.fmt,
            Stream::Spdif(s) => &s.fmt,
        }
    }
    pub fn codec(&self) -> &str {
        match self {
            Stream::Pcm(d) => &d.codec,
            Stream::Spdif(s) => &s.codec,
        }
    }
    /// See `Decoder::has_gain`.
    pub fn has_gain(&self) -> bool {
        matches!(self, Stream::Pcm(d) if d.has_gain())
    }
    /// See `Decoder::raw_dts`.
    pub fn raw_dts(&self) -> bool {
        matches!(self, Stream::Pcm(d) if d.raw_dts)
    }
    /// See `Decoder::spread`.
    pub fn spread(&mut self, threads: usize) {
        if let Stream::Pcm(d) = self {
            d.spread(threads);
        }
    }
    pub fn next(&mut self) -> Result<Option<Chunk>> {
        match self {
            Stream::Pcm(d) => d.next(),
            Stream::Spdif(s) => s.next(),
        }
    }
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        match self {
            Stream::Pcm(d) => d.seek(secs),
            Stream::Spdif(s) => s.seek(secs).inspect_err(|e| crate::errlog::report(&s.label, &format!("can't go to {}: {e:#}", fmt_time(secs.max(0.0))))),
        }
    }
}

/// Read a file again for entries already in a playlist: a disc image lists every version of
/// its music, not only those ISO Track Loading would add, so each entry finds its own.
#[cfg(feature = "gui")]
pub fn probe_every(path: &str) -> Result<Vec<Track>> {
    // It was changed, or a refresh was asked for: adding it later reads it afresh too.
    crate::filecache::forget(path);
    crate::isoformat::every(|| probe(path))
}

/// `probe_every`, with what the disc's versions are: for asking which ones to add.
pub fn probe_versions(path: &str) -> Result<(Vec<Track>, Vec<crate::isoformat::Version>)> {
    crate::isoformat::take_offer();
    // The disc itself is read, not what `metabase` keeps of it: only that tells its versions.
    let tracks = crate::isoformat::every(|| if is_iso(path) { probe_iso(path, probe_disc(path)?) } else { probe(path) })?;
    Ok((tracks, crate::isoformat::take_offer()))
}

/// Read metadata and stream parameters without decoding. A disc image lists the versions
/// ISO Track Loading picks: this is for adding to a playlist (see `probe_every`).
pub fn probe(path: &str) -> Result<Vec<Track>> {
    if path.to_ascii_lowercase().ends_with(".cue") {
        return crate::cue::tracks(path);
    }
    if is_iso(path) {
        // Read again with every version, what the disc says is the same each time: kept a while. That has
        // the lossy copies on Blu-rays too, which Load all tracks leaves out unless asked for them.
        return probe_iso(path, if crate::isoformat::reading_every() { crate::metabase::disc_tracks(path)? } else { probe_disc(path)? });
    }
    let mut tracks = probe_file(path)?;
    // Tags edited in barfoo for a file it can't tag inside live in the folder's barfoo.xml.
    if crate::metabase::sidecar(path) {
        crate::metabase::overlay(path, &mut tracks);
    }
    Ok(tracks)
}

/// A disc's tracks as they are listed, from what the disc itself says of them.
fn probe_iso(path: &str, mut tracks: Vec<Track>) -> Result<Vec<Track>> {
    // Titles and tags edited in barfoo or foobar2000 live in the XML beside the image.
    crate::metabase::overlay(path, &mut tracks);
    for t in tracks.iter_mut().filter(|t| t.bitrate == 0) {
        // Uncompressed rate, and this track's share of the image.
        t.bitrate = (t.rate as u64 * t.bits.max(1) as u64 * t.channels as u64 / 1000) as u32;
        t.size = (t.bitrate as f64 * 125.0 * t.duration) as u64;
    }
    Ok(tracks)
}

/// What a file is that `demux` doesn't take apart. FLAC that was cut from a longer stream has nothing but its name at the beginning.
fn own_kind(path: &str) -> Option<demux::sniff::Kind> {
    demux::kind(path).or_else(|| crate::flacsrc::is_flac(path).then_some(demux::sniff::Kind::Flac))
}

/// Files that are read without `demux`.
enum Bare {
    WavPack(crate::wavpack::Decoder),
    Flac(Flac),
}

/// How many seconds a file has, by reading all its packets, if it doesn't tell for sure and has no more than `most` bytes. The
/// latest results are kept, as a renderer asks for a track several times.
pub fn counted(path: &str, most: u64) -> Option<f64> {
    type Stamp = (u64, Option<std::time::SystemTime>);
    static KNOWN: std::sync::Mutex<VecDeque<(String, Stamp, f64)>> = std::sync::Mutex::new(VecDeque::new());
    let stamp = crate::vfs::stamp(path)?;
    if let Some(known) = KNOWN.lock().unwrap().iter().find(|k| k.0 == path && k.1 == stamp) {
        return Some(known.2);
    }
    let mut input = demux::open(path, Want::Audio).ok().filter(|i| i.sure_length().is_none() && stamp.0 <= most)?;
    let secs = input.count().ok()?;
    let mut known = KNOWN.lock().unwrap();
    known.truncate(15);
    known.push_front((path.into(), stamp, secs));
    Some(secs)
}

/// An audio file's details and its own tags (no barfoo.xml).
pub fn probe_file(path: &str) -> Result<Vec<Track>> {
    let size = crate::vfs::size(path);
    let mut tags: HashMap<String, String> = HashMap::new();
    // Of ID3v2 comments in several languages the first in the file.
    let spoken = |t: &[(String, String)]| t.iter().find(|(k, v)| crate::tags::field_name(k) == "comment" && !v.trim().is_empty()).map(|(_, v)| v.clone());
    let mut comment = None;
    let flac = if crate::flacsrc::is_flac(path) { crate::flacsrc::info(path, false)? } else { None };
    let pcm = crate::pcm::Reader::probe(path);
    let dsd = crate::tags::dsd_info(path, false);
    let wv = crate::tags::wavpack_info(path);
    let input = if flac.is_none() && pcm.is_none() && dsd.is_none() && wv.is_none() { Some(demux::open(path, Want::Tags)) } else { None };
    // What the names or the first look didn't tell: damaged files, those with something else before the sound, and rare kinds of WavPack.
    let own = match &input {
        Some(Err(_)) => match own_kind(path) {
            Some(demux::sniff::Kind::WavPack) => crate::wavpack::Decoder::open(path)?.map(Bare::WavPack),
            Some(demux::sniff::Kind::Flac) => Some(Bare::Flac(Flac::open_bare(path)?)),
            _ => None,
        },
        _ => None,
    };
    // Whole microseconds, as playlists have them.
    let timing = |seconds: f64| {
        let duration = (seconds * 1e6).round() / 1e6;
        let kbps = if duration > 0.0 { size as f64 * 8.0 / duration / 1000.0 } else { 0.0 };
        (duration, kbps as u32)
    };
    let (codec, rate, channels, bits, duration, bitrate) = if let Some((f, d)) = dsd {
        for (k, v) in d.text.into_iter().filter(|t| !t.1.is_empty()) {
            tags.entry(k).or_insert(v);
        }
        let (duration, kbps) = timing(f.container_duration());
        (f.codec().to_string(), f.rate, f.chmap.len() as u16, if f.packed() { 0 } else { 8 }, duration, kbps)
    } else if let Some(p) = pcm {
        let (duration, kbps) = timing(p.duration());
        let codec = p.codec().to_string();
        comment = spoken(&p.tags);
        tags.extend(p.tags);
        (codec, p.fmt.rate, p.fmt.channels, p.bits, duration, kbps)
    } else if let Some(w) = wv {
        tags.extend(w.text(false));
        let (duration, kbps) = timing(w.duration);
        ("wavpack".to_string(), w.fmt.rate, w.fmt.channels, w.fmt.bits, duration, kbps)
    } else if let Some(bare) = own {
        let (codec, fmt, duration) = match bare {
            Bare::WavPack(w) => {
                tags = crate::tags::wavpack_items(path)?;
                ("wavpack", w.fmt.clone(), w.duration())
            }
            Bare::Flac(f) => {
                tags.extend(crate::flacsrc::info(path, false).ok().flatten().map(|i| i.tags).unwrap_or_default());
                ("flac", f.fmt.clone(), f.duration())
            }
        };
        let (duration, kbps) = timing(duration.unwrap_or(0.0));
        (codec.to_string(), fmt.rate, fmt.channels, fmt.bits, duration, kbps)
    } else if let Some(f) = flac {
        tags.extend(f.tags);
        let kbps = if f.duration > 0.0 { size as f64 * 8.0 / f.duration / 1000.0 } else { 0.0 };
        ("flac".to_string(), f.rate, f.channels, f.bits, f.duration, kbps as u32)
    } else {
        let input = input.context("open")??;
        for (k, v) in input.stream().tags.iter().chain(&input.info().tags) {
            tags.insert(k.to_lowercase(), v.clone());
        }
        comment = spoken(&input.info().tags).or_else(|| spoken(&input.stream().tags));
        let (p, length) = (input.stream().params.clone(), input.length());
        let (mut rate, mut channels, mut bits) = (p.rate, p.channels, p.bits);
        if rate == 0 || channels == 0 || bits == 0 && matches!(p.codec, Some(Codec::WavPack | Codec::Tak)) {
            // Only the sound itself tells.
            let mut d = Decoder::open_demuxed(path, 0, None, Output::default(), input)?;
            d.diag = Diag::default();
            (rate, channels) = (d.fmt.rate, d.fmt.channels);
            if d.av.is_none() {
                bits = d.fmt.bits;
            }
        }
        let (duration, kbps) = timing(length.unwrap_or(0.0));
        let kbps = if duration > 0.0 { kbps } else { p.bit_rate / 1000 };
        (p.codec.map_or("", |c| c.name()).to_string(), rate, channels, bits, duration, kbps)
    };
    let tag = |keys: &[&str]| keys.iter().find_map(|k| tags.get(*k).cloned()).unwrap_or_default();
    Ok(vec![Track {
        id: 0,
        start: 0.0,
        end: 0.0,
        subtrack: 0,
        path: path.to_string(),
        title: tag(&["title"]),
        artist: tag(&["artist", "album_artist"]),
        album: tag(&["album"]),
        track_no: tag(&["track"]),
        year: tag(&["date", "year"]),
        disc: tag(&["disc", "discnumber"]).split('/').next().unwrap_or("").trim().to_string(),
        album_artist: tag(&["album_artist", "albumartist", "album artist"]),
        duration,
        codec,
        rate,
        bits,
        channels,
        genre: tag(&["genre"]),
        composer: tag(&["composer"]),
        comment: match tag(&["comment", "description"]) {
            c if !c.is_empty() => c,
            // An ID3v2 comment comes with its language: "comment-eng".
            _ => comment.unwrap_or_default(),
        },
        bitrate,
        size,
        track_gain: tag(&["replaygain_track_gain"]),
        track_peak: tag(&["replaygain_track_peak"]),
        album_gain: tag(&["replaygain_album_gain"]),
        album_peak: tag(&["replaygain_album_peak"]),
    }])
}

/// A disc image's tracks as the disc itself describes them (its own text, no metabase XML).
pub fn probe_disc(path: &str) -> Result<Vec<Track>> {
    if crate::bluray::is_folder_disc(path) {
        return probe_bluray(path);
    }
    match crate::dvd::kind(path)? {
        dvd::Kind::Sacd => probe_sacd(path),
        dvd::Kind::Bluray => probe_bluray(path),
        dvd::Kind::Video => probe_dvdv(path),
        dvd::Kind::Audio => probe_dvda(path),
    }
}

/// A Blu-ray disc's songs: each chapter of each playlist worth listing, in the audio streams
/// ISO Track Loading picks (from the lossless ones, when there are any: a TrueHD or DTS-HD
/// stream's lossy twin, or a Dolby Digital copy, is left out). Read by `probe_every`, the
/// copies are listed too: they can be picked by hand when the disc is added.
fn probe_bluray(path: &str) -> Result<Vec<Track>> {
    let disc = crate::bluray::open_disc(path)?;
    let name = if !disc.name.is_empty() {
        disc.name.clone()
    } else if crate::bluray::is_folder_disc(path) {
        // The folder's name, or the image's.
        let root = crate::bluray::root(path);
        std::path::Path::new(&root).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    } else {
        std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    };
    struct Version {
        si: usize,
        codec: String,
        rate: u32,
        bits: u8,
        channels: u16,
        kbps: u32,
        format: crate::isoformat::Format,
        lang: String,
        /// A lossy stream beside lossless ones.
        copy: bool,
    }
    let every = crate::isoformat::reading_every();
    let copies = crate::isoformat::listing_copies();
    // Each playlist worth listing, with its songs and the versions of them in its streams.
    let mut programmes: Vec<(&crate::bluray::Title, Vec<(f64, f64)>, Vec<Version>)> = Vec::new();
    for title in &disc.titles {
        let lossless = title.audio.iter().any(|a| a.lossless());
        // The playlist's audio streams (the lossless ones, when there are any) as versions,
        // with what their first sound is.
        let mut versions = Vec::new();
        for (si, a) in title.audio.iter().enumerate() {
            let copy = lossless && !a.lossless();
            if si > 39 || (copy && !copies) {
                continue;
            }
            // One that can't be decoded isn't listed.
            let Ok(d) = crate::bdsrc::details(path, title.playlist, si) else { continue };
            let (rate, channels, bits) = (d.rate, d.channels, d.bits);
            let (codec, name) = match a.coding {
                0x80 => ("pcm".to_string(), "PCM"),
                0x81 => (d.codec, "AC-3"),
                0x82 => (d.codec, "DTS"),
                0x83 => ("truehd".to_string(), "TrueHD"),
                0x84 => (d.codec, "E-AC-3"),
                0x85 => ("dts-hd hra".to_string(), "DTS-HD HRA"),
                0x86 => ("dts-hd ma".to_string(), "DTS-HD MA"),
                _ => (d.codec, ""),
            };
            let name = if name.is_empty() { codec.to_uppercase() } else { name.to_string() };
            let (main, lfe) = (channels.saturating_sub(d.lfe as u16).min(255) as u8, d.lfe as u8);
            let lossy = !a.lossless();
            // Lossless streams report no rate: their uncompressed rate stands in.
            let kbps = if d.bit_rate > 0 { (d.bit_rate / 1000) as u32 } else { rate * bits.max(16) as u32 * channels as u32 / 1000 };
            let format = crate::isoformat::Format { codec: name, bits: if lossy { 0 } else { bits }, rate, main, lfe };
            versions.push(Version { si, codec, rate, bits, channels, kbps, format, lang: a.lang.clone(), copy });
        }
        if !versions.is_empty() {
            programmes.push((title, title.songs(), versions));
        }
    }
    // Playlists listed but none could be opened: copy protection, most likely (a ripped disc
    // that was never decrypted keeps its AACS folder and key file).
    if programmes.is_empty() && !disc.titles.is_empty() && crate::bluray::read_files(path, &["AACS/Unit_Key_RO.inf".to_string()]).is_ok() {
        bail!("{}", crate::bluray::encryption(path));
    }
    let total = |songs: &[(f64, f64)]| songs.iter().map(|s| s.1).sum::<f64>();
    let mut all: Vec<(usize, usize)> = programmes.iter().enumerate().flat_map(|(p, (_, _, vs))| (0..vs.len()).map(move |v| (p, v))).collect();
    // Longest playlists first, so a tie goes to the longest.
    all.sort_by(|a, b| total(&programmes[b.0].1).total_cmp(&total(&programmes[a.0].1)).then(a.cmp(b)));
    // The choices are among the lossless streams, where there are any.
    let listed = all.clone();
    all.retain(|&(p, v)| !programmes[p].2[v].copy);
    let formats: Vec<crate::isoformat::Format> = all.iter().map(|&(p, v)| programmes[p].2[v].format.clone()).collect();
    crate::isoformat::note(&formats);
    // One choice for the whole disc, each version from one playlist. A disc may keep each mix in a playlist
    // of its own (a 5.1 and a 7.1 one, a separate stereo mix), and the same format in more than one; of those, the longest.
    let picked: Vec<(usize, usize)> =
        crate::isoformat::main_titles(&formats, |k| total(&programmes[all[k].0].1)).iter().filter_map(|of_kind| of_kind.first().map(|&k| all[k])).collect();
    if every {
        let version = |&(p, v): &(usize, usize)| {
            let (title, songs, versions) = &programmes[p];
            crate::isoformat::Version {
                first: crate::bluray::subtrack(title.playlist, versions[v].si, 1),
                count: songs.len() as u32,
                seconds: total(songs),
                format: versions[v].format.clone(),
                lang: versions[v].lang.clone(),
                programme: p + 1,
                picked: picked.contains(&(p, v)),
            }
        };
        crate::isoformat::offer(listed.iter().map(version).collect());
    }
    let chosen = if copies { listed } else if crate::isoformat::listing_every() { all } else { picked };
    let mut out = Vec::new();
    for (p, vi) in chosen {
        let (title, songs, versions) = &programmes[p];
        let v = &versions[vi];
        for (ci, (_, len)) in songs.iter().enumerate() {
            out.push(Track {
                subtrack: crate::bluray::subtrack(title.playlist, v.si, ci + 1),
                path: path.to_string(),
                title: format!("Track {}", ci + 1),
                album: name.clone(),
                track_no: (ci + 1).to_string(),
                duration: *len,
                codec: v.codec.clone(),
                rate: v.rate,
                bits: v.bits,
                channels: v.channels,
                bitrate: v.kbps,
                size: (v.kbps as f64 * 125.0 * len) as u64,
                ..Default::default()
            });
        }
    }
    if out.is_empty() {
        bail!("no music found on {path}");
    }
    Ok(out)
}

fn probe_sacd(path: &str) -> Result<Vec<Track>> {
    let disc = sacd::open_disc(path)?;
    // The areas as versions of the album, listed by ISO Track Loading's choices.
    let areas: Vec<(&sacd::Area, u32)> = [(disc.multi.as_ref(), 1000), (disc.stereo.as_ref(), 0)].into_iter().filter_map(|(a, b)| a.map(|a| (a, b))).collect();
    let formats: Vec<crate::isoformat::Format> = areas.iter().map(|(a, _)| sacd_format(a)).collect();
    crate::isoformat::note(&formats);
    if crate::isoformat::reading_every() {
        let picked = crate::isoformat::choose_with(&crate::isoformat::prefs(), &formats);
        let version = |(i, (area, base)): (usize, &(&sacd::Area, u32))| crate::isoformat::Version {
            first: base + 1,
            count: area.tracks.len() as u32,
            seconds: area.tracks.iter().map(|t| t.frames as f64 / sacd::FRAMES_PER_SEC as f64).sum(),
            format: formats[i].clone(),
            lang: String::new(),
            programme: 1,
            picked: picked.contains(&i),
        };
        crate::isoformat::offer(areas.iter().enumerate().map(version).collect());
    }
    let mut out = Vec::new();
    for i in crate::isoformat::choose(&formats) {
        let (area, base) = areas[i];
        out.extend(sacd_tracks(path, &disc, area, base));
    }
    Ok(out)
}

/// An SACD area's format: DST (compressed) or DSD, 1 bit, its DSD rate, its layout.
fn sacd_format(area: &sacd::Area) -> crate::isoformat::Format {
    let (main, lfe) = crate::isoformat::Format::layout_of(area.channels);
    crate::isoformat::Format { codec: if area.dst { "DST" } else { "DSD" }.to_string(), bits: 1, rate: area.dsd_rate, main, lfe }
}

fn sacd_tracks(path: &str, disc: &sacd::Disc, area: &sacd::Area, base: u32) -> Vec<Track> {
    area
        .tracks
        .iter()
        .enumerate()
        .map(|(i, t)| Track {
            id: 0,
            start: 0.0,
            end: 0.0,
            subtrack: base + i as u32 + 1,
            path: path.to_string(),
            title: if t.title.is_empty() { format!("Track {}", i + 1) } else { t.title.clone() },
            artist: if t.performer.is_empty() { disc.artist.clone() } else { t.performer.clone() },
            album: disc.album.clone(),
            track_no: (i + 1).to_string(),
            year: disc.year.clone(),
            disc: String::new(),
            album_artist: disc.artist.clone(),
            duration: t.frames as f64 / sacd::FRAMES_PER_SEC as f64,
            codec: if area.dst { "dst" } else { "dsd" }.to_string(),
            rate: area.dsd_rate,
            bits: 1,
            channels: area.channels,
            ..Default::default()
        })
        .collect()
}

/// A DVD-Video disc's songs: each chapter of each title worth listing. ISO Track Loading picks
/// one multichannel format and, when wanted (or when there is no multichannel one), one stereo
/// format, among the main titles (at least half as long as the longest of that kind); every main
/// title with the format is listed, with the first of its streams in it.
fn probe_dvdv(path: &str) -> Result<Vec<Track>> {
    struct Version {
        title: usize,
        si: usize,
        rate: u32,
        bits: u8,
        channels: u16,
        kbps: u32,
        format: crate::isoformat::Format,
    }
    let disc = dvdv::open_disc(path)?;
    note_left_out(path, &disc.left_out);
    let titles = &disc.titles;
    let mut versions: Vec<Version> = Vec::new();
    let mut failed: Option<anyhow::Error> = None;
    let mut unread = Vec::new();
    for (title, t) in titles.iter().enumerate() {
        for (si, a) in t.audio.iter().enumerate() {
            // What the disc says of a stream is often wrong: decode a frame.
            let mut d = match Decoder::open_plain(path, dvdv::subtrack(t.number, si, 1), None, None, None) {
                Ok(d) => d,
                Err(e) => {
                    // Not one that the disc only names.
                    if e.is::<std::io::Error>() {
                        unread.push(format!("stream {} of title {} can't be read: {e:#}", si + 1, t.number));
                    }
                    failed.get_or_insert(e);
                    continue;
                }
            };
            d.diag = Diag::default();
            let f = &d.fmt;
            let bits = if a.coding == dvdv::Coding::Lpcm { f.bits } else { 0 };
            let bit_rate = d.av.as_ref().map_or(0, |a| a.dec.bit_rate());
            let kbps = if bits > 0 || bit_rate <= 0 { f.rate * bits as u32 * f.channels as u32 / 1000 } else { (bit_rate / 1000) as u32 };
            let lfe = f.chmap.contains(&3) as u8;
            let format = crate::isoformat::Format { codec: a.coding.names().1.to_string(), bits, rate: f.rate, main: f.channels as u8 - lfe, lfe };
            versions.push(Version { title, si, rate: f.rate, bits, channels: f.channels, kbps, format });
        }
    }
    if let (true, Some(e)) = (versions.is_empty(), failed) {
        return Err(e);
    }
    note_left_out(path, &unread);
    let formats: Vec<crate::isoformat::Format> = versions.iter().map(|v| v.format.clone()).collect();
    crate::isoformat::note(&formats);
    let mut picked: Vec<usize> = Vec::new();
    for i in crate::isoformat::main_titles(&formats, |i| titles[versions[i].title].duration()).concat() {
        // A title may have a format more than once, in several languages.
        if !picked.iter().any(|&k| versions[k].title == versions[i].title && formats[k] == formats[i]) {
            picked.push(i);
        }
    }
    picked.sort();
    if crate::isoformat::reading_every() {
        let version = |(i, v): (usize, &Version)| {
            let t = &titles[v.title];
            crate::isoformat::Version {
                first: dvdv::subtrack(t.number, v.si, 1),
                count: t.songs().len() as u32,
                seconds: t.duration(),
                format: v.format.clone(),
                lang: t.audio[v.si].lang.clone(),
                programme: t.number as usize,
                picked: picked.contains(&i),
            }
        };
        crate::isoformat::offer(versions.iter().enumerate().map(version).collect());
    }
    let chosen: Vec<&Version> = if crate::isoformat::listing_every() { versions.iter().collect() } else { picked.iter().map(|&i| &versions[i]).collect() };
    let album = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // Songs are named and counted within their title, whichever are listed: read again for a refresh, all are.
    let many = titles.len() > 1;
    let mut out = Vec::new();
    for v in chosen {
        let t = &titles[v.title];
        for (i, (_, len)) in t.songs().iter().enumerate() {
            out.push(Track {
                subtrack: dvdv::subtrack(t.number, v.si, i + 1),
                path: path.to_string(),
                title: if many { format!("Title {} Track {}", t.number, i + 1) } else { format!("Track {}", i + 1) },
                album: album.clone(),
                track_no: (i + 1).to_string(),
                duration: *len,
                codec: t.audio[v.si].coding.names().0.to_string(),
                rate: v.rate,
                bits: v.bits,
                channels: v.channels,
                bitrate: v.kbps,
                size: (v.kbps as f64 * 125.0 * len) as u64,
                ..Default::default()
            });
        }
    }
    Ok(out)
}

/// Say in the log what isn't listed of a disc, as it couldn't be read. A listing that something was reported of isn't kept
/// (`filecache`), so it is all there once the disc can be read.
fn note_left_out(path: &str, left_out: &[String]) {
    left_out.iter().for_each(|what| crate::errlog::report(path, what));
}

fn probe_dvda(path: &str) -> Result<Vec<Track>> {
    let disc = dvda::open_disc(path)?;
    note_left_out(path, &disc.left_out);
    let titles = &disc.titles;
    // Every main title in a chosen format is listed: an album may be split across titles. A title whose songs are as long as
    // one already taken is the same music stored twice. One or two songs may be nearly as long as others by chance.
    let formats: Vec<crate::isoformat::Format> = titles.iter().map(|t| t.format()).collect();
    crate::isoformat::note(&formats);
    let lengths = |i: usize| titles[i].tracks.iter().map(|x| x.pts_len as f64 / 90000.0).collect::<Vec<f64>>();
    let mut picked: Vec<usize> = Vec::new();
    for i in crate::isoformat::main_titles(&formats, |i| titles[i].duration()).concat() {
        let mine = lengths(i);
        let apart = if mine.len() < 3 { 1e-6 } else { 1.0 };
        let copy = |k: &usize| formats[*k] == formats[i] && lengths(*k).len() == mine.len() && lengths(*k).iter().zip(&mine).all(|(a, b)| (a - b).abs() < apart);
        if !picked.iter().any(copy) {
            picked.push(i);
        }
    }
    picked.sort();
    if crate::isoformat::reading_every() {
        let version = |(i, t): (usize, &dvda::Title)| crate::isoformat::Version {
            first: t.titleset * 10000 + t.title * 100 + 1,
            count: t.tracks.len() as u32,
            seconds: t.duration(),
            format: formats[i].clone(),
            lang: String::new(),
            programme: i + 1,
            picked: picked.contains(&i),
        };
        crate::isoformat::offer(titles.iter().enumerate().map(version).collect());
    }
    let chosen: Vec<&dvda::Title> = if crate::isoformat::listing_every() { titles.iter().collect() } else { picked.iter().map(|&i| &titles[i]).collect() };
    let album = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let many = chosen.len() > 1;
    let mut out = Vec::new();
    for t in chosen {
        for (i, tr) in t.tracks.iter().enumerate() {
            let n = out.len() + 1;
            out.push(Track {
                id: 0,
                start: 0.0,
                end: 0.0,
                subtrack: t.titleset * 10000 + t.title * 100 + i as u32 + 1,
                path: path.to_string(),
                title: if many { format!("Title {}.{} Track {}", t.titleset, t.title, i + 1) } else { format!("Track {}", i + 1) },
                artist: String::new(),
                album: album.clone(),
                track_no: n.to_string(),
                year: String::new(),
                disc: String::new(),
                album_artist: String::new(),
                duration: tr.pts_len as f64 / 90000.0,
                codec: if tr.format.mlp { "mlp" } else { "pcm" }.to_string(),
                rate: tr.format.rate,
                bits: tr.format.bits,
                channels: tr.format.channels(),
                ..Default::default()
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod problem_cases {
    /// Plays cases through `Stream` (as the engine does) and prints the problems reported.
    /// BARFOO_CASES="path|subtrack|seconds into the track|passthrough codecs;..."
    /// cargo test problem_cases -- --ignored --nocapture
    #[test]
    #[ignore]
    fn report_problems() {
        super::init();
        // Cases from BARFOO_CASES, or one per line in BARFOO_CASES_FILE; BARFOO_CASE_SECS plays
        // only that many seconds of each.
        let cases = match std::env::var("BARFOO_CASES_FILE") {
            Ok(f) => std::fs::read_to_string(f).unwrap().lines().map(str::to_string).collect::<Vec<_>>(),
            Err(_) => std::env::var("BARFOO_CASES").unwrap().split(';').map(str::to_string).collect(),
        };
        let secs: Option<f64> = std::env::var("BARFOO_CASE_SECS").ok().and_then(|s| s.parse().ok());
        let mut listings: std::collections::HashMap<String, Vec<super::Track>> = Default::default();
        for case in cases.iter().filter(|c| !c.trim().is_empty()) {
            let f: Vec<&str> = case.split('|').collect();
            // The tracks as barfoo lists them (a cue sheet's point into its audio file).
            let listed = listings.entry(f[0].to_string()).or_insert_with(|| super::probe(f[0]).unwrap_or_default()).clone();
            let tracks: Vec<super::Track> = if f[1] == "all" {
                listed.clone()
            } else {
                let sub: u32 = f[1].parse().unwrap();
                vec![listed.iter().find(|t| t.subtrack == sub).cloned().unwrap_or(super::Track { path: f[0].to_string(), subtrack: sub, ..Default::default() })]
            };
            for track in tracks {
            let mut at: f64 = f[2].parse().unwrap();
            if at < 0.0 {
                // Seconds before the end of the track.
                at = (track.duration + at).max(0.0);
            }
            let sink: Vec<String> = f[3].split(',').filter(|s| !s.is_empty()).map(str::to_string).collect();
            let name = std::path::Path::new(&track.path).file_name().unwrap().to_string_lossy().into_owned();
            let mut frames = 0usize;
            let r = (|| -> anyhow::Result<()> {
                let mut s = super::Stream::open(&track, &sink)?;
                if at > 0.0 {
                    s.seek(at)?;
                }
                let ch = s.fmt().channels.max(1) as usize;
                let limit = secs.map(|x| (x * s.fmt().rate as f64) as usize).unwrap_or(usize::MAX);
                while frames < limit {
                    let Some(c) = s.next()? else { break };
                    frames += c.data.len() / ch;
                }
                Ok(())
            })();
            println!("== {name} #{} track {} {} from {at}s {}: {} frames{}", track.subtrack, track.track_no, track.codec, if sink.is_empty() { "decoded" } else { "passthrough" }, frames,
                r.err().map(|e| format!(", error: {e:#}")).unwrap_or_default());
            for p in crate::errlog::take_new() {
                println!("     REPORTED [{}] {}", p.source.rsplit(" · ").next().unwrap_or(""), p.what);
            }
            }
        }
    }
}

#[cfg(test)]
mod bd_titles {
    /// Each playlist barfoo lists on a Blu-ray, with its length, songs and audio streams:
    /// BARFOO_DISC=<iso or index.bdmv> cargo test bd_titles -- --ignored --nocapture
    #[test]
    #[ignore]
    fn show() {
        super::init();
        let path = std::env::var("BARFOO_DISC").unwrap();
        for t in crate::bluray::open_disc(&path).unwrap().titles {
            let codings: Vec<String> = t.audio.iter().map(|a| format!("{:#x}", a.coding)).collect();
            let clips: Vec<&str> = t.clips.iter().map(|c| c.id.as_str()).collect();
            println!("playlist {:05}: {:.1}s, {} songs, clips {:?}, audio {:?}", t.playlist, t.duration, t.songs().len(), clips, codings);
        }
        for tr in crate::isoformat::every(|| super::probe_disc(&path)).unwrap().iter().filter(|t| t.track_no == "1") {
            let (pl, si, _) = crate::bluray::locate(tr.subtrack);
            println!("  version: playlist {pl:05} stream {si}: {} {}bit {}Hz {}ch", tr.codec, tr.bits, tr.rate, tr.channels);
        }
    }
}

#[cfg(test)]
mod times;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_i64_matches_normalised_double() {
        init();
        let input: Vec<_> = (0..8192i64).map(|n| n.wrapping_mul(0x1234_5678_9012_3456)).collect();
        let normalised: Vec<_> = input.iter().map(|&x| x as f64 / 9223372036854775808.).collect();
        let convert = |sample, plane: *const u8| {
            let mut r = Resampler::new((sample, false), 2, 96000, 48000, 1.0, true, 28).unwrap();
            // SAFETY: each input holds 4096 packed stereo frames of the declared type.
            let mut data = unsafe { r.run_planes(&plane, 4096).unwrap() };
            data.extend(r.drain().unwrap());
            data
        };
        let pcm = convert(Sample::I64, input.as_ptr().cast());
        assert_eq!(pcm.len(), 4096);
        assert_eq!(pcm, convert(Sample::F64, normalised.as_ptr().cast()));
    }

    /// Playback turns sound down while there is room above full scale, with a resampler and without. `Ahead` says that it was done.
    #[test]
    fn turned_down_with_room_above_full_scale() {
        // A slow sine wave of one and a half times full scale, as floating point.
        let size = |n: u32| n.to_le_bytes();
        let fmt = [3, 0, 2, 0, 0x80, 0xbb, 0, 0, 0, 0xdc, 5, 0, 8, 0, 32, 0];
        let mut data = [&b"RIFF"[..], &size(36 + 48_000 * 8), b"WAVEfmt ", &size(16), &fmt, b"data", &size(48_000 * 8)].concat();
        let wave = |i: usize| (i as f32 * 0.005).sin() * 1.5;
        data.extend((0..48_000).flat_map(|i| [wave(i).to_le_bytes(), wave(i).to_le_bytes()].concat()));
        let f = crate::testing::Temp::new("above.wav", &data);
        let track = Track { path: f.path().into(), ..Default::default() };
        for rate in [0, 44_100] {
            let pcm = crate::config::Resampling { rate, keep_lower: false, ..Default::default() };
            let read = |gain| {
                let mut s = Stream::open_local(&track, &[], Output { pcm, gain, ..Default::default() }).unwrap();
                assert_eq!(s.has_gain(), gain.is_some());
                let mut all = Vec::new();
                while let Some(c) = s.next().unwrap() {
                    all.extend(c.data);
                }
                all
            };
            let (whole, half) = (read(None), read(Some(0.5)));
            assert_eq!(whole.len(), half.len());
            let top = half.iter().map(|v| f64::from(*v) / 2147483648.0).fold(0.0, f64::max);
            assert!((top - 0.75).abs() < 0.001, "{top} at {rate}");
            assert!(whole.iter().zip(&half).filter(|(w, _)| w.unsigned_abs() < 1 << 30).all(|(w, h)| (w / 2).abs_diff(*h) < 4096));
        }
        let ahead = |path: &str, gain: f64| {
            let mut opening = crate::ahead::Ahead::begin(&std::sync::Arc::new(Track { path: path.into(), ..Default::default() }), &[], Some(move |_: &_| gain)).unwrap();
            opening.within(std::time::Duration::from_secs(60)).unwrap().unwrap().turned
        };
        assert_eq!([ahead(f.path(), 0.5), ahead(f.path(), 2.0)], [0.5, 1.0]);
        // What has no room above full scale is the engine's to turn down.
        let flac = crate::testing::Temp(crate::testing::path("within.flac"));
        crate::testing::flac(flac.path(), &[1 << 20; 9_000], 48_000, 2, 24);
        assert_eq!(ahead(flac.path(), 0.5), 1.0);
    }

    /// A file's packets are counted once, until it changes. Only a file over 1 MB needs it.
    #[test]
    fn packets_are_counted_once() {
        let f = crate::testing::Temp(crate::testing::path("counted.ac3"));
        crate::testing::ffmpeg(&["-f", "lavfi", "-i", "sine=d=20:r=48000", "-ac", "2", "-b:a", "640k", f.path()]);
        let (data, when) = (std::fs::read(f.path()).unwrap(), std::fs::metadata(f.path()).unwrap().modified().unwrap());
        // Nothing in it, but the same size and date.
        let hidden = |b: &[u8]| {
            std::fs::write(f.path(), b).unwrap();
            std::fs::File::options().write(true).open(f.path()).unwrap().set_modified(when).unwrap();
        };
        hidden(&data);
        let secs = counted(f.path(), 128 << 20);
        assert!(secs.is_some_and(|s| (s - 20.0).abs() < 0.1), "{secs:?}");
        hidden(&vec![0; data.len()]);
        assert_eq!(counted(f.path(), 128 << 20), secs);
        hidden(&data[..data.len() / 2]);
        assert_ne!(counted(f.path(), 128 << 20), secs);
    }

    /// Read to the end of a track that is resampled (96 kHz read at 48 kHz at most), then seek
    /// back into it: the resampler starts afresh with nothing left of the last frame.
    #[test]
    fn seek_after_the_end_of_a_resampled_track() {
        let dir = std::env::temp_dir().join(format!("barfoo-decode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("hi.wav");
        let (rate, frames) = (96_000u32, 2 * 96_000u32);
        let mut w = b"RIFF".to_vec();
        w.extend((36 + frames * 4).to_le_bytes());
        w.extend(b"WAVEfmt ");
        for v in [16u32, 1 | 2 << 16, rate, rate * 4, 4 | 16 << 16] {
            w.extend(v.to_le_bytes());
        }
        w.extend(b"data");
        w.extend((frames * 4).to_le_bytes());
        for i in 0..frames {
            let v = ((i % 200) as i16 - 100) * 100;
            w.extend(v.to_le_bytes());
            w.extend(v.to_le_bytes());
        }
        std::fs::write(&p, w).unwrap();
        let mut d = Decoder::open_limited(&p.to_string_lossy(), 0, Some(48_000)).unwrap();
        assert_eq!(d.fmt.rate, 48_000);
        while d.next().unwrap().is_some() {}
        d.seek(1.0).unwrap();
        let c = d.next().unwrap().expect("audio after the seek");
        // Windows deletes no file that is still open.
        drop(d);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!((c.pos - 1.0).abs() < 0.1, "position after the seek: {}", c.pos);
    }

    /// DTS inside PCM is known when it is left for the amp to decode, and every sample stays as it is.
    #[test]
    fn dts_left_in_pcm_is_told_apart() {
        let music: Vec<i32> = (0..100_000i32).map(|i| (i * 7919 % 20_000 - 10_000) << 16).collect();
        let mut dts = music.clone();
        // A sync word every 2048 bytes, after some silence.
        dts[..30_000].fill(0);
        for frame in dts[30_000..].chunks_mut(1024) {
            frame[..2].copy_from_slice(&[0x7ffe << 16, (0x8001u32 << 16) as i32]);
        }
        for (name, samples, is_dts) in [("music", music, false), ("dts", dts, true)] {
            let p = std::env::temp_dir().join(format!("barfoo-raw-{name}-{}.flac", std::process::id()));
            crate::testing::flac(&p, &samples, 44_100, 2, 16);
            let track = Track { path: p.to_string_lossy().into_owned(), ..Default::default() };
            let mut output = Output::default();
            if is_dts {
                output.pcm.rate = 96000;
                output.pcm.keep_lower = false;
            }
            let mut s = Stream::open_local(&track, &["dts".to_string()], output).unwrap();
            let raw = s.raw_dts();
            let mut all = Vec::new();
            while let Some(c) = s.next().unwrap() {
                all.extend(c.data);
            }
            std::fs::remove_file(&p).unwrap();
            assert_eq!(raw, is_dts, "{name}");
            assert!(all == samples, "{name}: the samples changed");
        }
    }

    /// A decoder that fails every time it is asked ends the track with an error instead of being
    /// asked for ever. The one here isn't open, which libavcodec answers with EINVAL each time.
    #[test]
    fn a_decoder_that_keeps_failing_ends_the_track() {
        init();
        let dir = std::env::temp_dir().join(format!("barfoo-decode-failing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("made.dts");
        // DTS, which is libavcodec's.
        std::fs::write(&p, crate::dts::made::for_a_file(5, 50).concat()).unwrap();
        let path = p.to_string_lossy().into_owned();
        // Decoded on a thread of its own, so that a decoder asked for ever fails the test
        // instead of hanging it.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut d = Decoder::open(&path, 0).unwrap();
            d.av.as_mut().unwrap().dec.spoil();
            d.pending.clear();
            let r = d.next().map(|c| c.is_some()).map_err(|e| format!("{e:#}"));
            let _ = tx.send((r, d.diag.bad));
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(20));
        std::fs::remove_dir_all(&dir).unwrap();
        let (r, bad) = got.expect("the failing decoder was still being asked after 20 s");
        let e = r.expect_err("the track ends with an error");
        assert!(e.contains("times in a row"), "{e}");
        // Said once, as the reason decoding stopped, and not also as damage passed over.
        assert_eq!(bad, 0);
    }

    /// A 16-bit WAV of `samples` in the temporary folder.
    fn wav(name: &str, rate: u32, channels: u32, samples: &[i16]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("barfoo-{name}-{}.wav", std::process::id()));
        let size = samples.len() as u32 * 2;
        let mut w = b"RIFF".to_vec();
        w.extend((36 + size).to_le_bytes());
        w.extend(b"WAVEfmt ");
        for v in [16u32, 1 | channels << 16, rate, rate * channels * 2, channels * 2 | 16 << 16] {
            w.extend(v.to_le_bytes());
        }
        w.extend(b"data");
        w.extend(size.to_le_bytes());
        samples.iter().for_each(|v| w.extend(v.to_le_bytes()));
        std::fs::write(&p, w).unwrap();
        p
    }

    #[test]
    fn both_readers_of_pcm_resample_alike_after_rewind() {
        init();
        for channels in [1, 2, 6] {
            let samples: Vec<_> = (0..48_000 * channels).map(|i| (i as i16).wrapping_mul(137)).collect();
            let p = wav(&format!("resample-{channels}"), 96_000, channels, &samples);
            let path = p.to_string_lossy();
            let mut native = Decoder::open_limited(&path, 0, Some(48_000)).unwrap();
            let mut reference = Decoder::open_plain(&path, 0, Some(48_000), None, None).unwrap();
            assert!(matches!(native.src, Source::Pcm(_)) && matches!(reference.src, Source::Packets(_)));
            assert_eq!(native.fmt, reference.fmt);
            let expected = rest(&mut reference);
            assert_eq!(expected.len(), samples.len() / 2);
            assert!(rest(&mut native) == expected);
            native.seek(0.0).unwrap();
            assert!(rest(&mut native) == expected);
            drop((native, reference));
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn wav_pcm_uses_native_reader_with_or_without_passthrough() {
        let samples: Vec<i16> = (0..80_000).map(|i| i as i16).collect();
        let p = wav("native", 48_000, 2, &samples);
        let path = p.to_string_lossy();
        let track = probe_file(&path).unwrap().remove(0);
        let mut reference = Decoder::open_plain(&path, 0, None, None, None).unwrap();
        let expected = rest(&mut reference);
        for sink in [vec![], vec!["dts".into()]] {
            let Stream::Pcm(mut d) = Stream::open(&track, &sink).unwrap() else { panic!("expected PCM") };
            assert!(matches!(d.src, Source::Pcm(_)) && d.av.is_none());
            assert_eq!(d.fmt, reference.fmt);
            assert_eq!(rest(&mut d), expected);
            for frame in [16_383, 16_384, 39_999, 40_000, 0] {
                d.seek(frame as f64 / 48_000.0).unwrap();
                assert_eq!(rest(&mut d), expected[frame * 2..]);
            }
        }
        drop(reference);
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn aiff_skips_sound_offset_and_reads_padded_trailing_tags() {
        let p = std::env::temp_dir().join(format!("barfoo-offset-{}.aif", std::process::id()));
        let mut bytes = b"FORM\0\0\0\0AIFFCOMM\0\0\0\x12".to_vec();
        bytes.extend([0, 1, 0, 0, 0, 2, 0, 24, 0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]);
        bytes.extend(b"SSND\0\0\0\x0f\0\0\0\x01\0\0\0\0");
        bytes.extend([99, 0x80, 0, 0, 0x7f, 0xff, 0xff, 0]);
        bytes.extend(b"NAME\0\0\0\x03One\0ANNO\0\0\0\x04Note");
        let len = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&len.to_be_bytes());
        std::fs::write(&p, &bytes).unwrap();
        let path = p.to_string_lossy();
        let track = probe_file(&path).unwrap().remove(0);
        assert_eq!((track.title.as_str(), track.comment.as_str(), track.rate), ("One", "Note", 44_100));
        let mut d = Decoder::open(&path, 0).unwrap();
        assert!(matches!(d.src, Source::Pcm(_)));
        assert_eq!(rest(&mut d), [i32::MIN, 0x7fffff00]);
        d.seek(1.0 / 44_100.0).unwrap();
        assert_eq!(rest(&mut d), [0x7fffff00]);
        drop(d);
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn wav_falls_back_for_encoded_bursts_and_unknown_metadata() {
        let p = wav("bursts", 48_000, 2, &[0, 0, 0xf872u16 as i16, 0x4e1f]);
        assert!(crate::pcm::Reader::playback(&p.to_string_lossy()).is_none());
        std::fs::remove_file(p).unwrap();
        let p = wav("tagged", 48_000, 2, &[1, 2, 3, 4]);
        let mut bytes = crate::vfs::read(&p.to_string_lossy()).unwrap();
        bytes.extend(b"ID3 \0\0\0\0");
        let len = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&len.to_le_bytes());
        std::fs::write(&p, bytes).unwrap();
        assert!(crate::pcm::Reader::probe(&p.to_string_lossy()).is_none());
        assert!(crate::pcm::Reader::playback(&p.to_string_lossy()).is_some());
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn wav_with_dts_is_left_to_the_demuxer() {
        // DTS at once and after silence, across blocks; music after silence is played whole.
        for (silence, sync) in [(0, true), (40_000, true), (32_767, true), (200_000, true), (0, false), (40_000, false), (200_000, false)] {
            let mut samples = vec![0i16; silence];
            for i in 0..60_000i32 {
                samples.push((i * 7919 % 20_000 - 10_000) as i16);
            }
            if sync {
                for frame in samples[silence..].chunks_mut(1024) {
                    frame[..2].copy_from_slice(&[0x7ffe, 0x8001u16 as i16]);
                }
            }
            let p = wav(&format!("dts-{silence}-{sync}"), 44_100, 2, &samples);
            let path = p.to_string_lossy();
            assert_eq!(crate::pcm::Reader::probe(&path).is_none(), sync, "{silence}");
            assert_eq!(crate::pcm::Reader::playback(&path).is_none(), sync, "{silence}");
            if !sync {
                let mut d = Decoder::open(&path, 0).unwrap();
                assert!(rest(&mut d).iter().map(|v| (v >> 16) as i16).eq(samples), "{silence}");
            }
            std::fs::remove_file(p).unwrap();
        }
    }

    #[test]
    fn audio_searched_for_dts_is_all_delivered() {
        // CD audio that opens with silence is read on into, to see whether it is really DTS:
        // music soon after, silence past the end of the search, and nothing but silence.
        for (n, silent, total) in [(0, 30_000usize, 80_000usize), (1, 600_000, 700_000), (2, 20_000, 20_000)] {
            let samples: Vec<i16> = (0..total * 2).map(|i| if i < silent * 2 { 0 } else { (i % 251) as i16 * 50 + 1 }).collect();
            let p = wav(&format!("silence{n}"), 44_100, 2, &samples);
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            let (mut got, mut at) = (Vec::new(), 0.0);
            while let Some(c) = d.next().unwrap() {
                assert!((c.pos - at).abs() < 1e-6, "a chunk at {} where {at} was next", c.pos);
                at += c.data.len() as f64 / 2.0 / 44_100.0;
                got.extend(c.data.iter().map(|v| (v >> 16) as i16));
            }
            d.seek(0.1).unwrap();
            let c = d.next().unwrap().unwrap();
            let _ = std::fs::remove_file(&p);
            assert!(got == samples, "case {n}: {} samples of {}", got.len(), samples.len());
            assert!(c.pos >= 0.0 && c.pos <= 0.11, "a seek leaves nothing of what was held: {}", c.pos);
        }
    }

    #[test]
    fn local_pcm_target_and_lower_rate_bypass() {
        init();
        // The silent start makes DTS detection buffer several packets.
        let samples: Vec<_> = (0..96000).map(|i| if i < 40000 { 0 } else { i as i16 }).collect();
        let p = wav("local-target", 48000, 2, &samples);
        let track = Track { path: p.to_string_lossy().into_owned(), ..Default::default() };
        for (rate, keep_lower, expected) in [(0, false, 48000), (48000, false, 48000), (96000, true, 48000),
                                              (96000, false, 96000), (44100, true, 44100), (44100, false, 44100)] {
            let pcm = crate::config::Resampling { rate, keep_lower, precision: 24 };
            let Stream::Pcm(mut d) = Stream::open_local(&track, &[], Output { pcm, ..Default::default() }).unwrap() else { panic!() };
            assert_eq!(d.fmt.rate, expected);
            let data = rest(&mut d);
            assert_eq!(data.len(), expected as usize * 2);
            if expected == 48000 {
                assert_eq!(d.fmt.bits, 16);
                assert!(data.iter().zip(&samples).all(|(&x, &s)| x == (s as i32) << 16));
            } else {
                assert_eq!(d.fmt.bits, 24);
                assert!(data.iter().any(|v| v.abs_diff(0) > 65536));
            }
            d.seek(0.5).unwrap();
            assert_eq!(rest(&mut d).len(), expected as usize);
        }
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn aifc_double_is_filtered_before_clipping() {
        init();
        let p = std::env::temp_dir().join(format!("barfoo-filter-{}.aifc", std::process::id()));
        let mut bytes = b"FORM\0\0\0\0AIFCCOMM\0\0\0\x18".to_vec();
        bytes.extend([0, 1, 0, 0, 0x40, 0, 0, 64, 0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]);
        bytes.extend(b"fl64\0\0SSND\0\x02\0\x08");
        bytes.extend([0; 8]);
        // Alternating samples above full scale average to 0.5, or 0.25 if clipped first.
        for _ in 0..8192 {
            bytes.extend(1.5f64.to_be_bytes());
            bytes.extend((-0.5f64).to_be_bytes());
        }
        let len = (bytes.len() - 8) as u32;
        bytes[4..8].copy_from_slice(&len.to_be_bytes());
        std::fs::write(&p, bytes).unwrap();
        let mut d = Decoder::open_limited(&p.to_string_lossy(), 0, Some(22050)).unwrap();
        assert!(matches!(d.src, Source::Pcm(_)));
        let data = rest(&mut d);
        assert_eq!(data.len(), 8192);
        assert!(data[4096].abs_diff(1 << 30) < 2048);
        drop(d);
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn local_float_pcm_filters_before_integer_conversion() {
        init();
        let p = std::env::temp_dir().join(format!("barfoo-local-float-{}.wav", std::process::id()));
        let track = Track { path: p.to_string_lossy().into_owned(), ..Default::default() };
        for (rate, target) in [(48000u32, 96000u32), (352800, 192000)] {
            let frames = rate / 10;
            let mut wav = b"RIFF".to_vec();
            wav.extend((36 + frames * 4).to_le_bytes());
            wav.extend(b"WAVEfmt ");
            for v in [16u32, 3 | 1 << 16, rate, rate * 4, 4 | 32 << 16] {
                wav.extend(v.to_le_bytes());
            }
            wav.extend(b"data");
            wav.extend((frames * 4).to_le_bytes());
            for i in 0..frames {
                wav.extend(((i % 100) as f32 / 100.).to_le_bytes());
            }
            std::fs::write(&p, wav).unwrap();
            // The converter gets it as it is.
            let whole = Decoder::open_for_conversion(&track.path, 0, 28, None).unwrap();
            assert_eq!((whole.fmt.rate, whole.fmt.bits, whole.resampler.is_none()), (rate, 32, true));
            drop(whole);
            let pcm = crate::config::Resampling { rate: target, keep_lower: false, precision: 32 };
            let Stream::Pcm(mut d) = Stream::open_local(&track, &[], Output { pcm, ..Default::default() }).unwrap() else { panic!() };
            assert_eq!(d.fmt.rate, target);
            assert!(matches!(d.src, Source::Pcm(_)));
            assert!(matches!(d.resampler.as_ref().unwrap().format, (Sample::F32, false)));
            assert_eq!(rest(&mut d).len(), target as usize / 10);
        }
        std::fs::remove_file(p).unwrap();
    }

    #[test]
    fn a_limited_format_is_what_the_decoder_gives() {
        for rate in [44_100, 96_000, 192_000] {
            let p = wav(&format!("limited{rate}"), rate, 2, &vec![100; rate as usize]);
            let path = p.to_string_lossy();
            let source = Decoder::open(&path, 0).unwrap().fmt.clone();
            for max in [48_000, 96_000] {
                assert_eq!(source.limited(max), Decoder::open_limited(&path, 0, Some(max)).unwrap().fmt, "{rate} under {max}");
            }
            let _ = std::fs::remove_file(&p);
        }
    }

    /// Noise-like 16-bit audio as a FLAC file, by barfoo's own encoder.
    fn flac(name: &str, rate: u32, channels: usize, frames: usize) -> (std::path::PathBuf, Vec<i32>) {
        let mut x = 0x1234_5678u32;
        let samples: Vec<i32> = (0..frames * channels)
            .map(|i| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((((i / channels) % 300) as i32 - 150) * 80 + (x >> 24) as i32) << 16
            })
            .collect();
        let p = std::env::temp_dir().join(format!("barfoo-{name}-{}.flac", std::process::id()));
        crate::testing::flac(&p, &samples, rate, channels as u32, 16);
        (p, samples)
    }

    fn rest(d: &mut Decoder) -> Vec<i32> {
        let mut out = Vec::new();
        while let Some(c) = d.next().unwrap() {
            out.extend(c.data);
        }
        out
    }

    #[test]
    fn flac_is_decoded_by_barfoo_and_sought_exactly() {
        let (p, samples) = flac("own", 44_100, 2, 100_000);
        let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
        assert!(d.av.is_none(), "FFmpeg has no part in it");
        assert_eq!((d.codec.as_str(), d.fmt.bits, d.fmt.chmap.as_slice()), ("flac", 16, &[0, 1][..]));
        assert!(rest(&mut d) == samples);
        for at in [50_001usize, 3, 99_999] {
            d.seek(at as f64 / 44_100.0).unwrap();
            assert!(rest(&mut d) == samples[at * 2..], "from {at}");
        }
        // Past the end is the end, and there is a way back.
        d.seek(60.0).unwrap();
        assert!(d.next().unwrap().is_none());
        d.seek(0.0).unwrap();
        assert!(rest(&mut d) == samples);
        // Two cue-sheet tracks share the file with nothing lost or repeated between them.
        let mut both = Vec::new();
        for (from, to) in [(0.0, 1.0001), (1.0001, 100_000.0 / 44_100.0)] {
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            d.set_range(from, to).unwrap();
            both.extend(rest(&mut d));
        }
        let _ = std::fs::remove_file(&p);
        assert!(both == samples);
    }

    /// The first stream of a file, in a transport stream as Blu-rays have it or another container.
    fn in_container(from: &std::path::Path, to: &std::path::Path, container: &str) {
        let done = crate::config::tool("ffmpeg").args(["-v", "error", "-y", "-i"]).arg(from).args(["-c", "copy", "-f", container]).arg(to).output().unwrap();
        assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    }

    /// A `.mlp` or `.thd` file, whole and from anywhere in it, and TrueHD in a transport stream;
    /// with a damaged unit it keeps its length.
    #[test]
    fn mlp_is_decoded_by_barfoo_and_sought_exactly() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        init();
        // 7.1 in three substreams, and with objects in a fourth.
        let truehd = |substreams| Kind { truehd: true, six: 0xf, eight: 0x4f, substreams, ..MLP };
        for (rate_code, kind) in [(8, MLP), (1, MLP), (0, truehd(3)), (1, truehd(4))] {
            let (name, channels) = if kind.truehd { ("truehd", 8) } else { ("mlp", 6) };
            let rate = [48_000.0, 96_000.0][rate_code as usize & 1] * if rate_code & 8 != 0 { 0.91875 } else { 1.0 };
            let units = random_stream(&mut Rng(4711), Plan { rate_code, assignment: 12, units: 4000, spare: 0, loud: false, kind });
            let mut samples = Vec::new();
            let mut decoder = crate::mlp::Decoder::new();
            for u in &units {
                decoder.decode(u, &mut samples).unwrap();
            }
            let p = std::env::temp_dir().join(format!("barfoo-{name}-{rate_code}-{}.{}", std::process::id(), if kind.truehd { "thd" } else { "mlp" }));
            std::fs::write(&p, units.concat()).unwrap();
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            assert!(d.av.is_none(), "FFmpeg has no part in it");
            assert_eq!((d.codec.as_str(), d.fmt.rate, d.fmt.channels, d.fmt.bits), (name, rate as u32, channels, 24));
            assert!(rest(&mut d) == samples);
            let channels = channels as usize;
            let frames = samples.len() / channels;
            for at in [frames / 2 + 1, 3, frames - 5, 0] {
                d.seek(at as f64 / rate).unwrap();
                assert!(rest(&mut d) == samples[at * channels..], "{name} from {at}");
            }
            if kind.truehd {
                let ts = p.with_extension("m2ts");
                in_container(&p, &ts, "mpegts");
                let mut d = Decoder::open(&ts.to_string_lossy(), 0).unwrap();
                assert!(rest(&mut d) == samples);
                for at in (1..12).map(|n| n * frames / 13 + n).chain([0]) {
                    d.seek(at as f64 / rate).unwrap();
                    assert!(rest(&mut d) == samples[at * channels..], "transport stream from {at}");
                }
                let _ = std::fs::remove_file(&ts);
            }
            let mut units = units;
            // One byte near the middle of a unit: silence until the next sync point.
            let hit = units[1000].len() / 2;
            units[1000][hit] ^= 0x55;
            std::fs::write(&p, units.concat()).unwrap();
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            let got = rest(&mut d);
            let _ = std::fs::remove_file(&p);
            assert_eq!(got.len(), samples.len());
            let unit = samples.len() / 4000;
            assert!(got[..1000 * unit] == samples[..1000 * unit] && got[1020 * unit..] == samples[1020 * unit..]);
        }
    }

    /// What FFmpeg's parser throws away with a unit whose header is wrong is silence, and reported, as what barfoo's decoder can't decode.
    #[test]
    fn truehd_with_wrong_headers_keeps_its_length() {
        use crate::mlp::{has_sync, made::{random_stream, Kind, Plan, Rng, MLP}};
        init();
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let spoilt = |unit: &[u8], byte: usize| -> Vec<u8> {
            let mut bad = unit.to_vec();
            bad[byte] ^= if byte == 1 { 1 } else { 0x10 };
            bad
        };
        // A stream with checksums.
        let units = (31..).map(|seed| random_stream(&mut Rng(seed), Plan { rate_code: 0, assignment: 0, units: 2000, spare: 0, loud: false, kind }))
            .find(|units| crate::mlp::Decoder::new().decode(&spoilt(&units[0], units[0].len() / 2), &mut Vec::new()).is_err()).unwrap();
        let p = std::env::temp_dir().join(format!("barfoo-headers-{}.thd", std::process::id()));
        let play = |units: &[Vec<u8>]| {
            std::fs::write(&p, units.concat()).unwrap();
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            let first = d.next().unwrap().unwrap();
            let mut all = first.data;
            all.extend(rest(&mut d));
            (first.pos, all, std::mem::take(&mut d.diag.bad))
        };
        let next_sync = |from: usize| (from..units.len()).find(|u| has_sync(&units[*u])).unwrap();
        // The made-up checks at restarts don't fit, which counts as damage.
        let (_, samples, usual) = play(&units);
        assert_eq!(samples.len(), 2000 * 40 * 6);
        let plain = (1000..).find(|u| !has_sync(&units[*u])).unwrap();
        let sync = next_sync(1200);
        let middle = units[0].len() / 2;
        for (unit, byte) in [(plain, 0), (plain, 1), (plain, 4), (sync, 0), (sync, 6), (sync, 9), (0, middle)] {
            let mut bad = units.clone();
            bad[unit] = spoilt(&units[unit], byte);
            let (pos, got, damage) = play(&bad);
            let whole = next_sync(unit + 1) * 240;
            assert_eq!((pos, got.len()), (0.0, samples.len()), "unit {unit}, byte {byte}");
            let differs = (0..samples.len()).filter(|i| got[*i] != samples[*i] && !(unit * 240..whole).contains(i)).collect::<Vec<_>>();
            assert!(differs.is_empty(), "unit {unit}, byte {byte}: {} from {} to {}", differs.len(), differs[0] / 240, differs[differs.len() - 1] / 240);
            assert!(got[unit * 240..whole].iter().all(|v| *v == 0), "unit {unit}, byte {byte}");
            assert!(damage > usual - usual.min(3), "unit {unit}, byte {byte}: {damage}, {usual} without");
        }
        // A file cut between two syncs is silent up to the first, which isn't damage.
        let from = plain.max(1);
        let cut = &units[from..];
        let (pos, got, damage) = play(cut);
        let whole = (next_sync(from) - from) * 240;
        assert_eq!(pos, 0.0);
        assert!(got.len() <= cut.len() * 240 && got[got.len() - (cut.len() * 240 - whole)..] == samples[next_sync(from) * 240..]);
        assert!(damage < usual);
        let _ = std::fs::remove_file(&p);
    }

    /// Sound that begins after its track, or before it: the track keeps its length and its place, and has nothing of what follows.
    #[test]
    fn sound_that_begins_late_or_early() {
        use crate::bluray::stream::tests::{clip, disc};
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let units = random_stream(&mut Rng(12), Plan { rate_code: 0, assignment: 0, units: 2400, spare: 0, loud: false, kind });
        let (mut decoder, mut samples) = (crate::mlp::Decoder::new(), Vec::new());
        units.iter().for_each(|u| assert!(decoder.decode(u, &mut samples).is_ok()));
        let open = |first: f64| {
            let units = units.iter().enumerate().map(|(i, u)| (600.0 + first + i as f64 / 1200.0, u.clone())).collect();
            let mut run = disc(&[clip(600.0, 9.0, crate::bluray::units::TRUEHD, units)], |_| 0.0);
            run.seek(0.0).unwrap();
            Decoder::open_native("", 0, None, Source::Mlp(Box::new(crate::mlpsrc::Mlp::run(run, String::new())))).unwrap()
        };
        let play = |d: &mut Decoder| {
            let mut all: Vec<i32> = Vec::new();
            while let Some(c) = d.next().unwrap() {
                assert!((c.pos - all.len() as f64 / 288_000.0).abs() < 3e-5, "{} at {}", c.pos, all.len());
                all.extend(c.data);
            }
            all
        };
        let silence = vec![0; 24_000 * 6];
        let mut d = open(0.5);
        d.set_range(0.0, 1.25).unwrap();
        let got = play(&mut d);
        assert!(got.len() == 60_000 * 6 && got[..silence.len()] == silence && got[silence.len()..] == samples[..36_000 * 6]);
        // All of it is late.
        let mut d = open(0.5);
        d.set_range(0.0, 0.25).unwrap();
        assert!(play(&mut d) == silence[..12_000 * 6]);
        // Without an end.
        let got = play(&mut open(0.5));
        assert!(got[..silence.len()] == silence && got[silence.len()..] == samples);
        // Two ticks aren't a gap.
        assert!(play(&mut open(2.0 / 90_000.0)) == samples);
        // What comes before the beginning is cut off.
        assert!(play(&mut open(-0.05)) == samples[2400 * 6..]);
    }

    /// A stream that changes to other channels, as discs with a stereo track after those in 5.1 have:
    /// they go where they belong in the first ones, as they are.
    #[test]
    fn truehd_that_changes_its_channels_plays_on() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        init();
        let wide = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let stereo = Kind { six: 1, eight: 1, substreams: 1, ..wide };
        let mut units = Vec::new();
        let mut samples = Vec::new();
        for (seed, kind) in [(5, wide), (6, stereo), (7, wide)] {
            let part = random_stream(&mut Rng(seed), Plan { rate_code: 0, assignment: 0, units: 1000, spare: 0, loud: false, kind });
            let (mut decoder, mut plain) = (crate::mlp::Decoder::new(), Vec::new());
            part.iter().for_each(|u| assert!(decoder.decode(u, &mut plain).is_ok()));
            if kind == stereo {
                samples.extend(plain.chunks_exact(2).flat_map(|v| [v[0], v[1], 0, 0, 0, 0]));
            } else {
                samples.append(&mut plain);
            }
            units.extend(part);
        }
        let p = std::env::temp_dir().join(format!("barfoo-changing-{}.thd", std::process::id()));
        std::fs::write(&p, units.concat()).unwrap();
        let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
        assert_eq!((d.fmt.channels, &d.fmt.chmap[..]), (6, &[0, 1, 2, 3, 9, 10][..]));
        assert!(rest(&mut d) == samples);
        // From before, in and behind the stereo part, and back.
        for unit in [900, 1500, 2500, 1100, 0] {
            let at = unit * 40 + 7;
            d.seek(at as f64 / 48_000.0).unwrap();
            assert!(rest(&mut d) == samples[at * 6..], "from {at}");
        }
        let _ = std::fs::remove_file(&p);
    }

    /// Atmos through the whole decoder: rendered when it is asked for, as long as the ordinary channels
    /// and sought as exactly; not for a stream without objects.
    #[test]
    fn atmos_is_rendered_when_wanted() {
        use crate::mlp::made::*;
        init();
        for (name, rate_code) in [("7.1.4", 0), ("headphones", 1), ("2.0", 0)] {
            let kind = Kind::atmos(&mut Rng(rate_code as u64 + 7));
            let units = random_stream(&mut Rng(99), Plan { rate_code, assignment: 0, units: 3000, spare: 0, loud: false, kind });
            let p = std::env::temp_dir().join(format!("barfoo-atmos-{name}-{}.thd", std::process::id()));
            std::fs::write(&p, units.concat()).unwrap();
            let path = p.to_string_lossy();
            let plain = crate::config::with_atmos("", || Decoder::open(&path, 0)).unwrap().fmt.clone();
            crate::config::with_atmos(name, || {
                let mut d = Decoder::open(&path, 0).unwrap();
                let channels = if name == "7.1.4" { 12 } else { 2 };
                assert_eq!((d.fmt.channels, d.fmt.bits, d.fmt.chmap.len(), d.fmt.rate), (channels, 24, channels as usize, plain.rate));
                let (channels, frames) = (channels as usize, 3000 * 40 << rate_code);
                let all = rest(&mut d);
                assert_eq!(all.len(), frames * channels);
                assert!(all.iter().any(|v| *v != 0) && all.iter().all(|v| v & 0xff == 0));
                for at in [frames / 2 + 1, 3, frames - 5, 0] {
                    d.seek(at as f64 / d.fmt.rate as f64).unwrap();
                    let got = rest(&mut d);
                    assert_eq!(got.len(), (frames - at) * channels, "{name} from {at}");
                    assert!(at > 0 || got == all);
                }
            });
            std::fs::write(&p, random_stream(&mut Rng(3), Plan { rate_code, assignment: 0, units: 200, spare: 0, loud: false, kind: Kind { objects: 0, substreams: 3, ..kind } }).concat()).unwrap();
            let [a, b] = ["", name].map(|n| crate::config::with_atmos(n, || rest(&mut Decoder::open(&path, 0).unwrap())));
            assert!(a == b && !a.is_empty());
            let _ = std::fs::remove_file(&p);
        }
    }

    /// DTS-HD Master Audio by itself, in Matroska and in a transport stream: whole, from anywhere
    /// in it, and with a damaged packet.
    #[test]
    fn dts_is_decoded_by_barfoo_and_sought_exactly() {
        init();
        const PACKETS: usize = 400;
        std::thread::scope(|s| {
            for seed in 1..=4 {
                s.spawn(move || {
                    let mut packets = crate::dts::made::for_a_file(seed, PACKETS);
                    let mut decoder = crate::dts::Decoder::new();
                    let mut samples = Vec::new();
                    for p in &packets {
                        decoder.decode(p, &mut samples).unwrap();
                    }
                    let format = decoder.format().unwrap().clone();
                    let (rate, channels) = (format.rate as f64, format.channels());
                    let frames = samples.len() / channels;
                    let p = std::env::temp_dir().join(format!("barfoo-dts-{seed}-{}.dts", std::process::id()));
                    std::fs::write(&p, packets.concat()).unwrap();
                    for (extension, container) in [("dts", ""), ("mka", "matroska"), ("m2ts", "mpegts")] {
                        let file = p.with_extension(extension);
                        if !container.is_empty() {
                            in_container(&p, &file, container);
                        }
                        let mut d = Decoder::open(&file.to_string_lossy(), 0).unwrap();
                        assert!(d.av.is_none(), "FFmpeg has no part in it");
                        assert_eq!((d.codec.as_str(), d.fmt.rate, &d.fmt.chmap), ("dts", format.rate, &format.chmap()));
                        assert!(rest(&mut d) == samples, "{seed}, {extension}");
                        for at in [frames / 2 + 1, 3, frames - 5, 0].into_iter().chain((1..8).map(|n| n * frames / 9 + n)) {
                            d.seek(at as f64 / rate).unwrap();
                            assert!(rest(&mut d) == samples[at * channels..], "{seed}, {extension} from {at}");
                        }
                        if !container.is_empty() {
                            let _ = std::fs::remove_file(&file);
                        }
                    }
                    let hit = packets[200].len() / 2;
                    packets[200][hit] ^= 0x55;
                    std::fs::write(&p, packets.concat()).unwrap();
                    let got = rest(&mut Decoder::open(&p.to_string_lossy(), 0).unwrap());
                    let _ = std::fs::remove_file(&p);
                    assert_eq!(got.len(), samples.len());
                    let unit = samples.len() / PACKETS;
                    assert!(got[..199 * unit] == samples[..199 * unit] && got[210 * unit..] == samples[210 * unit..], "{seed}, damaged");
                });
            }
        });
    }

    /// A lossless stream with something barfoo doesn't decode is FFmpeg's, from its beginning.
    #[test]
    fn dts_of_other_kinds_is_left_to_ffmpeg() {
        init();
        let packets = crate::dts::made::for_a_file(5, 50);
        let p = std::env::temp_dir().join(format!("barfoo-dts-other-{}.dts", std::process::id()));
        std::fs::write(&p, packets.concat()).unwrap();
        let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
        let _ = std::fs::remove_file(&p);
        assert!(d.av.is_some());
        assert_eq!(rest(&mut d).len(), 50 * 512 * d.fmt.channels as usize);
    }

    /// A stream cut from a longer one keeps that one's frame numbers. It starts at 0 all the
    /// same and seeks to the sample, without a header and behind one that gives no length.
    #[test]
    fn a_cut_flac_starts_at_nought_and_seeks() {
        let (p, samples) = flac("cut", 44_100, 2, 100_000);
        let whole = std::fs::read(&p).unwrap();
        let audio = crate::flac::metadata_edit::Metadata::read(&mut std::io::Cursor::new(&whole)).unwrap().audio_offset() as usize;
        // Frame 5, by its header: the sync code, two bytes of format, the number.
        let start = &whole[audio..audio + 4];
        let at = audio + whole[audio..].windows(5).position(|w| w[..4] == *start && w[4] == 5).unwrap();
        let rest_of = &samples[5 * 4096 * 2..];
        let mut header = whole[..42].to_vec();
        header[4] = 0x80;
        // The low 36 bits of these are the length; then comes the MD5.
        header[21] &= 0xf0;
        header[22..42].fill(0);
        for head in [&[][..], &header] {
            std::fs::write(&p, [head, &whole[at..]].concat()).unwrap();
            let mut d = Decoder::open(&p.to_string_lossy(), 0).unwrap();
            let first = d.next().unwrap().unwrap();
            assert_eq!(first.pos, 0.0);
            assert!(first.data == rest_of[..first.data.len()]);
            let n = rest_of.len() / 2;
            for to in [n - 1, 0, n / 2, 3, n - 5000, 4096] {
                d.seek(to as f64 / 44_100.0).unwrap();
                assert!(rest(&mut d) == rest_of[to * 2..], "from {to} of {n}, header of {}", head.len());
            }
        }
        let _ = std::fs::remove_file(&p);
    }
}
