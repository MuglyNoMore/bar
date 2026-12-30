//! FFmpeg's program as a check from outside, for the tests of all lossless codecs: its decoders on made-up streams, and its encoders.
//! Many streams go in one run, as starting it takes the most time. Without the program nothing is compared.

use crate::demux::{self, Packet, Want};
use crate::speakers::positions;
use crate::testing::Folder;
use std::collections::BTreeMap;
use std::ops::Range;
use std::process::Command;

/// What it made of a stream.
#[derive(Debug, Default)]
pub struct Theirs {
    pub rate: u32,
    /// The channels' speakers. A layout that only the program guessed is here too.
    pub chmap: Vec<i32>,
    /// Interleaved and left-justified.
    pub samples: Vec<i32>,
    /// Where in them those of each packet are, which only `packets` knows. What it can't decode has none.
    parts: BTreeMap<usize, Range<usize>>,
}

impl Theirs {
    pub fn packet(&self, n: usize) -> Option<&[i32]> {
        self.parts.get(&n).map(|r| &self.samples[r.clone()])
    }
}

/// A stream whose packets need a container.
pub struct Track<'a> {
    /// Matroska's name of the codec, and what it keeps beside the packets.
    pub codec: &'static str,
    pub private: Vec<u8>,
    pub rate: u32,
    pub channels: usize,
    pub packets: &'a [Vec<u8>],
}

/// Sound for an encoder, interleaved and left-justified.
pub struct Sound {
    pub bits: u32,
    pub rate: u32,
    pub mask: u32,
    pub samples: Vec<i32>,
}

/// Files in one run, and tracks in one file, whose numbers take a byte.
const FILES: usize = 40;
const TRACKS: usize = 126;

/// A run of the program in a folder of its own.
struct Run {
    dir: Folder,
    command: Command,
}

impl Run {
    /// None where there is no program.
    fn new() -> Option<Self> {
        static THERE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tool = || crate::config::tool("ffmpeg");
        if !THERE.get_or_init(|| tool().arg("-version").output().is_ok_and(|o| o.status.success())) {
            eprintln!("not compared with FFmpeg: there is no ffmpeg to run");
            return None;
        }
        let dir = Folder::new("ffmpeg");
        let mut command = tool();
        // Short names, as a command has room for 32,767 characters only on Windows.
        command.current_dir(&dir).args(["-nostdin", "-v", "error", "-y"]);
        Some(Run { dir, command })
    }

    fn input(&mut self, n: usize, options: &[&str], kind: &str, data: &[u8]) {
        let name = format!("{n}.in");
        std::fs::write(self.dir.join(&name), data).unwrap();
        self.command.args(options).args(["-f", kind, "-i", &name]);
    }

    /// What it complains about.
    fn go(&mut self) -> String {
        let made = self.command.output().unwrap();
        let said = String::from_utf8_lossy(&made.stderr).into_owned();
        assert!(made.status.success(), "FFmpeg: {said}");
        said
    }

    /// Decodes a stream of its inputs for each of `maps`.
    fn decoded(&mut self, maps: impl Iterator<Item = String>) -> (Vec<Theirs>, String) {
        let mut names = vec![];
        for (n, map) in maps.enumerate() {
            names.push(format!("{n}.wav"));
            // Without the filter it mixes DTS in stereo by the matrix that the stream has for more channels.
            self.command.args(["-map", &map, "-af", "asidedata=delete", "-c:a", "pcm_s32le", "-f", "wav", &names[n]]);
        }
        let said = self.go();
        (names.iter().map(|n| wave(&std::fs::read(self.dir.join(n)).unwrap())).collect(), said)
    }
}

/// What is in a WAV file of its own, of 32 bits.
fn wave(b: &[u8]) -> Theirs {
    let long = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let (mut t, mut at) = (Theirs::default(), 12);
    while at < b.len() {
        let (name, len) = (&b[at..at + 4], long(at + 4) as usize);
        at += 8;
        match name {
            b"fmt " => (t.rate, t.chmap) = (long(at + 4), positions(long(at + 20).into()).collect()),
            b"data" => t.samples = b[at..at + len].as_chunks().0.iter().map(|s| i32::from_le_bytes(*s)).collect(),
            _ => {}
        }
        at += len.next_multiple_of(2);
    }
    t
}

/// What it makes of whole files. `kind` is its name of their format, and `options` are for each.
pub fn files(kind: &str, options: &[&str], files: &[Vec<u8>]) -> Option<Vec<Theirs>> {
    let mut all = vec![];
    for some in files.chunks(FILES) {
        let mut run = Run::new()?;
        some.iter().enumerate().for_each(|(n, data)| run.input(n, options, kind, data));
        let (theirs, said) = run.decoded((0..some.len()).map(|n| format!("{n}:a:0")));
        assert!(said.is_empty(), "FFmpeg: {said}");
        all.extend(theirs);
    }
    Some(all)
}

/// What it makes of packets, each decoded for itself or not at all.
pub fn packets(options: &[&str], tracks: &[Track]) -> Option<Vec<Theirs>> {
    let mut all = vec![];
    for some in tracks.chunks(TRACKS) {
        let mut run = Run::new()?;
        run.command.args(["-max_error_rate", "1"]);
        run.input(0, options, "matroska", &matroska(some));
        // A list of all that it decodes, too: track, two times, length, size, checksum.
        run.command.args(["-map", "0", "-c:a", "pcm_s32le", "-f", "framecrc", "list"]);
        let (mut theirs, _) = run.decoded((0..some.len()).map(|n| format!("0:a:{n}")));
        for l in std::fs::read_to_string(run.dir.join("list")).unwrap().lines().filter(|l| !l.starts_with('#')) {
            let [track, _, time, len] = std::array::from_fn(|i| l.split(',').nth(i).unwrap().trim().parse::<usize>().unwrap());
            let t = &mut theirs[track];
            let from = t.parts.last_entry().map_or(0, |e| e.get().end);
            // A packet may have more frames than one, or end one of those before.
            t.parts.entry(time / (100 * t.rate as usize)).or_insert(from..from).end += len * t.chmap.len();
        }
        assert!(theirs.iter().all(|t| t.parts.last_key_value().map_or(0, |l| l.1.end) == t.samples.len()));
        all.extend(theirs);
    }
    Some(all)
}

fn element(id: u32, body: &[u8]) -> Vec<u8> {
    let id = id.to_be_bytes();
    let from = id.iter().position(|b| *b != 0).unwrap();
    [&id[from..], &(1 << 56 | body.len() as u64).to_be_bytes(), body].concat()
}

/// The packets of a stream are 100 s apart, which is longer than what any holds.
fn matroska(tracks: &[Track]) -> Vec<u8> {
    let e = element;
    let entries: Vec<Vec<u8>> = tracks
        .iter()
        .zip(1..)
        .map(|(t, n)| {
            let sound = [e(0xb5, &f64::from(t.rate).to_be_bytes()), e(0x9f, &[t.channels as u8])].concat();
            e(0xae, &[e(0xd7, &[n]), e(0x73c5, &[n]), e(0x83, &[2]), e(0x86, t.codec.as_bytes()), e(0x63a2, &t.private), e(0xe1, &sound)].concat())
        })
        .collect();
    let clusters = (0..tracks.iter().map(|t| t.packets.len()).max().unwrap_or(0)).map(|n| {
        let mut body = e(0xe7, &(100 * n as u32).to_be_bytes());
        for (t, number) in tracks.iter().zip(1..) {
            if let Some(p) = t.packets.get(n) {
                body.extend(e(0xa3, &[&[0x80 | number, 0, 0, 0x80], &p[..]].concat()));
            }
        }
        e(0x1f43_b675, &body)
    });
    // Its times are in seconds.
    let mut segment = e(0x1549_a966, &e(0x2a_d7b1, &1_000_000_000u32.to_be_bytes()));
    segment.extend(e(0x1654_ae6b, &entries.concat()));
    clusters.for_each(|c| segment.extend(c));
    [e(0x1a45_dfa3, &e(0x4282, b"matroska")), e(0x1853_8067, &segment)].concat()
}

/// What its encoder `codec` makes of each: the configuration and the packets, out of a file of the kind `kind`.
pub fn encoded(codec: &str, kind: &str, sounds: &[Sound]) -> Option<Vec<(Vec<u8>, Vec<Vec<u8>>)>> {
    let mut all = vec![];
    for some in sounds.chunks(FILES) {
        let mut run = Run::new()?;
        some.iter().enumerate().for_each(|(n, s)| run.input(n, &[], "wav", &to_wave(s)));
        for n in 0..some.len() {
            run.command.args(["-map", &format!("{n}:a"), "-c:a", codec, "-f", kind, &format!("{n}.out")]);
        }
        let said = run.go();
        assert!(said.is_empty(), "FFmpeg: {said}");
        all.extend((0..some.len()).map(|n| {
            let mut input = demux::open(run.dir.join(format!("{n}.out")).to_str().unwrap(), Want::Audio).unwrap();
            let (mut p, mut packets) = (Packet::default(), vec![]);
            while input.read(&mut p).unwrap() {
                packets.push(p.data.clone());
            }
            (input.stream().params.extra.clone(), packets)
        }));
    }
    Some(all)
}

fn to_wave(s: &Sound) -> Vec<u8> {
    let (channels, bytes) = (s.mask.count_ones() as u16, s.bits as usize / 8);
    let block = channels * bytes as u16;
    let mut b = b"RIFF\0\0\0\0WAVEfmt \x28\0\0\0\xfe\xff".to_vec();
    b.extend(channels.to_le_bytes());
    [s.rate, s.rate * u32::from(block)].iter().for_each(|v| b.extend(v.to_le_bytes()));
    [block, s.bits as u16, 22, s.bits as u16].iter().for_each(|v| b.extend(v.to_le_bytes()));
    b.extend(s.mask.to_le_bytes());
    b.extend(*b"\x01\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71data");
    b.extend(((s.samples.len() * bytes) as u32).to_le_bytes());
    // Eight bits have no sign there.
    let odd = if bytes == 1 { i32::MIN } else { 0 };
    s.samples.iter().for_each(|v| b.extend(&(v ^ odd).to_le_bytes()[4 - bytes..]));
    b
}
