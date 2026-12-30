//! Takes audio files apart: what streams, tags and pictures are in them, and their packets.
//!
//! **Time.** A stream's times are whole ticks of `1 / Stream::clock` seconds. Time 0 is the first sample that is to be heard,
//! `Length::Exact` and `Packet::end` the first that isn't any more. A packet's time is where the first sample falls that its
//! decoder makes of it: an encoder's priming lies before 0. Whoever decodes drops what is outside, at the start, at the end
//! and after a seek alike, so nothing else says how much to skip. Only `ts::Ts`, for Blu-rays, gives a stream's stamps as they are.

pub mod aac;
pub mod aiff;
pub mod ape;
pub mod asf;
pub mod bare;
pub mod decoder;
pub mod dtshd;
pub mod frames;
pub mod inflate;
pub mod io;
pub mod mkv;
pub mod mp3;
pub mod mp4;
pub mod mpc;
pub mod names;
pub mod ogg;
#[cfg(test)]
pub mod played;
pub mod riff;
pub mod samples;
pub mod sniff;
pub mod tak;
pub mod ts;
pub mod tta;
pub mod w64;

pub use decoder::{decoder, PacketDecoder};
pub use io::Reader;

use anyhow::{bail, ensure, Context, Result};

/// PCM as it is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pcm {
    /// Of a whole sample as stored: 8, 16, 24, 32 or 64.
    pub bits: u8,
    pub kind: PcmKind,
    pub big: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PcmKind {
    Signed,
    Unsigned,
    Float,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    // Decoded by barfoo.
    Flac,
    Alac,
    WavPack,
    Tta,
    Tak,
    Ape,
    WmaLossless,
    Mlp,
    TrueHd,
    Pcm(Pcm),
    /// PCM packets of a Blu-ray, with their four bytes in front.
    BlurayPcm,
    /// With a lossless part by barfoo, else by libavcodec: `Params::dts` tells.
    Dts,
    // Decoded by libavcodec.
    Mp2,
    Mp3,
    Aac,
    Ac3,
    Eac3,
    Vorbis,
    Opus,
    Speex,
    Musepack7,
    Musepack8,
    Wma1,
    Wma2,
    WmaPro,
    /// All others, by FFmpeg's name. Readers make it with `other`.
    Other(&'static str),
}

/// All that `Codec::Other` can be. libavcodec needs a decoder for each: tools/ffmpeg-audio.txt says which ones the packages have.
pub const OTHERS: [&str; 34] = [
    "adpcm_ct", "adpcm_g722", "adpcm_g726", "adpcm_ima_dk3", "adpcm_ima_dk4", "adpcm_ima_qt", "adpcm_ima_wav", "adpcm_ima_xbox", "adpcm_ms", "adpcm_yamaha", "amr_nb", "amr_wb",
    "atrac3", "atrac3p", "avc", "g723_1", "g729", "gsm", "gsm_ms", "iac", "imc", "mace3", "mace6", "metasound", "mp1", "msnsiren", "pcm_alaw", "pcm_mulaw", "qdm2", "qdmc", "s302m",
    "sdx2_dpcm", "truespeech", "wmavoice",
];

/// `Codec::Other`, for a name from the list. In a `const`, so that any other name doesn't compile.
pub const fn other(name: &'static str) -> Codec {
    let mut i = 0;
    while i < OTHERS.len() {
        let (a, b) = (OTHERS[i].as_bytes(), name.as_bytes());
        let mut n = 0;
        while n < a.len() && n < b.len() && a[n] == b[n] {
            n += 1;
        }
        if n == a.len() && n == b.len() {
            return Codec::Other(name);
        }
        i += 1;
    }
    panic!("a codec that isn't in OTHERS")
}

impl Codec {
    /// FFmpeg's name, which libraries and playlists are full of. libavcodec is asked by it, too.
    pub fn name(self) -> &'static str {
        use PcmKind::*;
        match self {
            Codec::Flac => "flac",
            Codec::Alac => "alac",
            Codec::WavPack => "wavpack",
            Codec::Tta => "tta",
            Codec::Tak => "tak",
            Codec::Ape => "ape",
            Codec::WmaLossless => "wmalossless",
            Codec::Mlp => "mlp",
            Codec::TrueHd => "truehd",
            Codec::Pcm(Pcm { bits, kind, big }) => match (kind, bits, big) {
                (Signed, 8, _) => "pcm_s8",
                (Unsigned, 8, _) => "pcm_u8",
                (Signed, 16, false) => "pcm_s16le",
                (Signed, 16, true) => "pcm_s16be",
                (Signed, 24, false) => "pcm_s24le",
                (Signed, 24, true) => "pcm_s24be",
                (Signed, 32, false) => "pcm_s32le",
                (Signed, 32, true) => "pcm_s32be",
                (Signed, 64, false) => "pcm_s64le",
                (Signed, 64, true) => "pcm_s64be",
                (Unsigned, 16, false) => "pcm_u16le",
                (Unsigned, 16, true) => "pcm_u16be",
                (Unsigned, 24, false) => "pcm_u24le",
                (Unsigned, 24, true) => "pcm_u24be",
                (Unsigned, 32, false) => "pcm_u32le",
                (Unsigned, 32, true) => "pcm_u32be",
                (Float, 32, false) => "pcm_f32le",
                (Float, 32, true) => "pcm_f32be",
                (Float, 64, false) => "pcm_f64le",
                (Float, 64, true) => "pcm_f64be",
                _ => "pcm",
            },
            Codec::BlurayPcm => "pcm_bluray",
            Codec::Dts => "dts",
            Codec::Mp2 => "mp2",
            Codec::Mp3 => "mp3",
            Codec::Aac => "aac",
            Codec::Ac3 => "ac3",
            Codec::Eac3 => "eac3",
            Codec::Vorbis => "vorbis",
            Codec::Opus => "opus",
            Codec::Speex => "speex",
            Codec::Musepack7 => "musepack7",
            Codec::Musepack8 => "musepack8",
            Codec::Wma1 => "wmav1",
            Codec::Wma2 => "wmav2",
            Codec::WmaPro => "wmapro",
            Codec::Other(name) => name,
        }
    }
}

/// What a DTS stream has beside or in place of its core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dts {
    /// Core only, also DTS-ES and 96/24: goes out as "dts".
    #[default]
    Core,
    /// More channels or a higher rate, but lossy: "dtshd" from here on.
    HighRes,
    /// With a lossless part: for barfoo's decoder.
    Lossless,
    /// DTS Express, which has no core.
    Express,
}

/// What a decoder has to be told. 0, or nothing, is what isn't known.
#[derive(Clone, Debug, Default)]
pub struct Params {
    pub codec: Option<Codec>,
    pub rate: u32,
    pub channels: u16,
    /// WAVEFORMATEXTENSIBLE's bits; FFmpeg's channel ids are their numbers.
    pub mask: u64,
    /// PCM's speakers, a number for each channel, where the container names them one by one. Empty: they are in the mask's order.
    pub order: Vec<i32>,
    /// Valid bits of a sample. For lossy streams what the container says, as FFmpeg shows it (16 in MP4 and ASF).
    pub bits: u8,
    pub bit_rate: u32,
    /// Bytes in a packet of ADPCM, WMA and the like.
    pub block: u32,
    /// The container's number for the codec, which some decoders ask for.
    pub tag: u32,
    pub dts: Dts,
    /// The codec's configuration, in the form in "Extradata" below.
    pub extra: Vec<u8>,
}

/// How much of a stream is to be heard, in ticks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Length {
    #[default]
    Unknown,
    /// Worked out from the bitrate or a part of the file: too rough to tell a damaged file by.
    Estimated(i64),
    /// As the container says, rounded or without its trimming: what is decoded beyond it is heard.
    Given(i64),
    /// To the sample: nothing after it is heard.
    Exact(i64),
}

impl Length {
    pub fn ticks(self) -> Option<i64> {
        match self {
            Length::Unknown => None,
            Length::Estimated(l) | Length::Given(l) | Length::Exact(l) => Some(l).filter(|l| *l > 0),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stream {
    pub params: Params,
    /// Ticks a second.
    pub clock: u32,
    pub length: Length,
    pub default: bool,
    pub tags: Vec<(String, String)>,
}

impl Stream {
    pub fn seconds(&self, ticks: i64) -> f64 {
        ticks as f64 / f64::from(self.clock)
    }
    /// At or before `secs`; a time that came from `seconds` gives the same tick.
    pub fn ticks(&self, secs: f64) -> i64 {
        (secs * f64::from(self.clock) + 1e-3).floor() as i64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// ID3v2's number: 3 is the front cover.
    pub kind: u8,
    pub mime: String,
    pub description: String,
    pub data: Vec<u8>,
}

/// What is known once a container's beginning, and where needed its end, has been read.
#[derive(Clone, Debug, Default)]
pub struct Info {
    /// Audio streams only.
    pub streams: Vec<Stream>,
    /// Under FFmpeg's names, in the file's order.
    pub tags: Vec<(String, String)>,
    pub pictures: Vec<Picture>,
    /// How many there are, also where they weren't asked for.
    pub picture_count: usize,
}

/// How much to read when opening. The later ones have all that the earlier ones have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Want {
    Audio,
    Tags,
    Pictures,
}

/// A packet for a decoder: always whole frames of the codec, where it has any.
#[derive(Clone, Debug, Default)]
pub struct Packet {
    pub data: Vec<u8>,
    /// None where the container doesn't say: it follows the packet before.
    pub time: Option<i64>,
    /// Samples of each channel in it, where they can be told without decoding.
    pub frames: u32,
    /// Where within this packet the sound ends, when the container only says so here (Matroska's DiscardPadding).
    pub end: Option<i64>,
}

/// A container being read. `read` gives the packets of the stream `select` named last, the first at the beginning.
pub trait Demux: Send {
    fn info(&self) -> &Info;

    /// Only files with several streams have anything to do.
    fn select(&mut self, _stream: usize) {}

    /// The next packet into `to`, whose memory is used again; false at the end. Damage is passed over and noted: an
    /// error means that the source can't be read (`io::Error` in its chain), or nothing more can come.
    fn read(&mut self, to: &mut Packet) -> Result<bool>;

    /// Goes on with a packet from which all from `to` on can be decoded: before it by as much as the codec needs to find
    /// its feet (`preroll`), or the first one. The packet's time says where that is.
    fn seek(&mut self, to: i64) -> Result<()>;

    /// Where data was passed over since the last call, in ticks.
    fn damage(&mut self) -> Vec<i64> {
        Vec::new()
    }

    /// How long the file says the selected stream is, in ticks, where it was cut off and `Length` is only of what there is.
    fn cut(&self) -> Option<i64> {
        None
    }
}

/// How many samples before the place wanted a decoder has to begin. With these what follows is the same to the bit as when
/// played from the start, but for AC-3, whose dither is random, and codecs with noise of their own.
pub fn preroll(p: &Params, frames: u32) -> i64 {
    let frames = i64::from(frames);
    match p.codec {
        // Up to 511 bytes from earlier frames, and the overlap.
        Some(Codec::Mp3) => 10 * frames,
        Some(Codec::Aac | Codec::Mp2 | Codec::Vorbis | Codec::Speex) => 2 * frames,
        Some(Codec::Ac3 | Codec::Eac3) => frames,
        // Bands may be predicted from their past through many frames. On two real CDs all is the same after 16 of 1024 samples,
        // where one leaves differences of -30 dB. The core has at most 48 kHz.
        Some(Codec::Dts) => 20 * 1024 * i64::from(p.rate / 48_000).max(1),
        // RFC 7845 asks for 80 ms, where the difference is still at -20 dB. After 0.6 s there is none.
        Some(Codec::Opus) => 28_800,
        Some(Codec::Musepack7 | Codec::Musepack8) => 32 * 1152,
        // The decoder drops two frames after a reset.
        Some(Codec::Wma1 | Codec::Wma2 | Codec::WmaPro) => 3 * frames,
        _ => 0,
    }
}

/// An opened file and the stream of it that is played.
pub struct Input {
    demux: Box<dyn Demux>,
    pub stream: usize,
    /// A bitstream that goes as PCM. A packet's place there is its time, so between packets that don't meet there is silence.
    pub paced: bool,
}

impl Input {
    pub fn new(mut demux: Box<dyn Demux>, stream: usize) -> Self {
        demux.select(stream);
        Input { demux, stream, paced: false }
    }

    pub fn info(&self) -> &Info {
        self.demux.info()
    }

    pub fn stream(&self) -> &Stream {
        &self.demux.info().streams[self.stream]
    }

    pub fn read(&mut self, to: &mut Packet) -> Result<bool> {
        to.data.clear();
        (to.time, to.frames, to.end) = (None, 0, None);
        self.demux.read(to)
    }

    /// To `secs` of what is heard, or somewhat before.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        let to = self.stream().ticks(secs.max(0.0));
        self.demux.seek(to)
    }

    pub fn damage(&mut self) -> Vec<f64> {
        let at = self.demux.damage();
        at.into_iter().map(|t| self.stream().seconds(t)).collect()
    }

    /// In seconds, for showing it.
    pub fn length(&self) -> Option<f64> {
        self.stream().length.ticks().map(|l| self.stream().seconds(l))
    }

    /// In seconds, by reading all packets. An error where one doesn't tell how much is in it.
    pub fn count(&mut self) -> Result<f64> {
        let (mut p, mut end) = (Packet::default(), 0i64);
        while self.read(&mut p)? {
            ensure!(p.frames > 0, "packets of unknown length");
            end = p.time.unwrap_or(end).saturating_add(p.frames.into());
        }
        Ok(self.stream().seconds(end))
    }

    /// In seconds, unless it is only estimated: a file that ends much earlier is damaged.
    pub fn sure_length(&self) -> Option<f64> {
        self.length().filter(|_| !matches!(self.stream().length, Length::Estimated(_)))
    }

    /// How long it should be, in seconds, if that is known: longer than `length` where the file was cut off.
    pub fn declared(&self) -> Option<f64> {
        self.demux.cut().map(|l| self.stream().seconds(l)).or_else(|| self.sure_length())
    }
}

/// The stream a player picks: the one marked as default, then the one with the highest bitrate, then the first.
pub fn best(streams: &[Stream]) -> Option<usize> {
    (0..streams.len())
        .filter(|&i| streams[i].params.codec.is_some())
        // What says nothing of its rate or channels comes last.
        .max_by_key(|&i| (streams[i].params.channels > 0 && streams[i].params.rate > 0, streams[i].default, streams[i].params.bit_rate, std::cmp::Reverse(i)))
}

/// Opens `path` whatever it is called: its contents count, its name only where they leave it open.
pub fn open(path: &str, want: Want) -> Result<Input> {
    let mut r = Reader::open(path)?;
    let ext = extension(path);
    let kind = sniff::sniff(&mut r, ext)?;
    let demux = open_kind(r, kind, want).with_context(|| format!("open {path}"))?;
    let Some(stream) = best(&demux.info().streams) else { bail!("no audio stream in {path}") };
    let mut input = Input::new(demux, stream);
    let s = input.stream();
    let framed = matches!(s.params.codec, Some(Codec::Dts | Codec::Ac3 | Codec::Eac3 | Codec::Mp2 | Codec::Mp3 | Codec::Aac));
    input.paced = matches!(kind, Some(sniff::Kind::Riff | sniff::Kind::W64 | sniff::Kind::Aiff)) && framed && matches!(s.length, Length::Exact(_));
    Ok(input)
}

fn extension(path: &str) -> &str {
    path.rsplit_once('.').map_or("", |p| p.1)
}

/// What a file is by its contents, for those that have readers of their own.
pub fn kind(path: &str) -> Option<sniff::Kind> {
    sniff::sniff(&mut Reader::open(path).ok()?, extension(path)).ok()?
}

#[cfg(test)]
pub fn open_reader(mut r: Reader, ext: &str, want: Want) -> Result<Box<dyn Demux>> {
    let kind = sniff::sniff(&mut r, ext)?;
    open_kind(r, kind, want)
}

fn open_kind(mut r: Reader, kind: Option<sniff::Kind>, want: Want) -> Result<Box<dyn Demux>> {
    use sniff::Kind;
    r.seek(0)?;
    match kind {
        Some(Kind::Mp3) => mp3::open(r, want),
        Some(Kind::Adts) => aac::open(r, want),
        Some(Kind::Ac3) => bare::open(r, Codec::Ac3, want),
        Some(Kind::Dts) => bare::open(r, Codec::Dts, want),
        Some(Kind::Mlp) => bare::open(r, Codec::Mlp, want),
        Some(Kind::DtsHd) => dtshd::open(r, want),
        Some(Kind::Mp4) => mp4::open(r, want),
        Some(Kind::Matroska) => mkv::open(r, want),
        Some(Kind::Ogg) => ogg::open(r, want),
        Some(Kind::Ts) => ts::open(r, want),
        Some(Kind::Asf) => asf::open(r, want),
        Some(Kind::Riff) => riff::open(r, want),
        Some(Kind::W64) => w64::open(r, want),
        Some(Kind::Aiff) => aiff::open(r, want),
        Some(Kind::Mpc) => mpc::open(r, want),
        Some(Kind::Ape) => ape::open(r, want),
        Some(Kind::Tta) => tta::open(r, want),
        Some(Kind::Tak) => tak::open(r, want),
        // These have readers of their own.
        Some(Kind::Flac) => bail!("damaged FLAC"),
        Some(Kind::WavPack) => bail!("damaged WavPack, or a kind barfoo can't read"),
        Some(Kind::Dsf | Kind::Dff) => bail!("damaged DSD, a kind barfoo can't read, or not named .dsf or .dff"),
        None => bail!("not a format barfoo knows"),
    }
}

/// Goes on counting samples where a container only gives rounded times.
#[derive(Clone, Copy, Debug)]
pub struct Count {
    at: Option<i64>,
    /// How far from the count a stamp may be and still mean the same.
    slack: i64,
}

impl Count {
    pub fn new(slack: i64) -> Self {
        Count { at: None, slack }
    }

    pub fn reset(&mut self) {
        self.at = None;
    }

    /// The time of a packet with this `stamp` and so many samples (0: not known).
    pub fn time(&mut self, stamp: Option<i64>, frames: u32) -> Option<i64> {
        let time = match (self.at, stamp) {
            (Some(at), Some(s)) if at.abs_diff(s) > self.slack as u64 => Some(s),
            (Some(at), _) => Some(at),
            (None, s) => s,
        };
        self.at = time.filter(|_| frames > 0).and_then(|t| t.checked_add(frames.into()));
        time
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod thrown;
