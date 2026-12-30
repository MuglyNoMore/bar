//! Native IEC 61937 bursts for non-audio HDMI. `demux` supplies a file's compressed packets, `bluray::stream`
//! a disc's, clip by clip.
mod burst;
use burst::Mux;
use crate::bluray::stream::Run;
use crate::bluray::{units, Title};
use crate::decode::{Chunk, PcmFormat};
use crate::demux::frames::ac3;
use crate::demux::{self, Codec, Dts, Input, Packet, Params, Want};
use crate::mlpsrc::first_unit;
use anyhow::{anyhow, Result};
use std::collections::VecDeque;

/// Packets refused in a row that end the passthrough. TrueHD has up to 128 units from one major
/// sync to the next, and a seek may land just after one.
const REFUSED: u32 = 32;
const REFUSED_TRUEHD: u32 = 256;

/// TrueHD units before the place asked for, from the last major sync on: the receiver can only
/// begin there, and would otherwise lose up to a tenth of a second of the track.
#[derive(Default)]
struct Lead(Vec<Vec<u8>>);

impl Lead {
    /// A unit before the place asked for.
    fn hold(&mut self, unit: &[u8]) {
        if burst::has_sync(unit) {
            self.0.clear();
        } else if self.0.is_empty() || self.0.len() >= REFUSED_TRUEHD as usize {
            self.0.clear();
            return;
        }
        self.0.push(unit.to_vec());
    }

    /// What goes before the first unit from that place on.
    fn before(&mut self, first: &[u8]) -> Vec<Vec<u8>> {
        let units = std::mem::take(&mut self.0);
        if burst::has_sync(first) { Vec::new() } else { units }
    }

    /// The bursts that makes.
    fn send(&mut self, first: &[u8], mux: &mut Mux) -> Vec<u8> {
        self.before(first).iter().filter_map(|u| mux.write(u).ok()).flatten().collect()
    }
}

/// The length of what a burst takes of a packet: a container may have several of TrueHD's units or AC-3's frames in one.
fn first_frame(codec: &str, packet: &[u8]) -> usize {
    match codec {
        "truehd" => first_unit(packet),
        "ac3" => ac3::Header::parse(packet).map(|h| h.len).filter(|l| packet.get(*l..).and_then(ac3::Header::parse).is_some()).unwrap_or(packet.len()),
        _ => packet.len(),
    }
}

/// How a codec goes over HDMI: the name the sink must advertise, and the carrier's rate and channels. `hd`: DTS
/// with more than a core.
fn carrier(codec: &str, hd: bool, rate: u32) -> Option<(&'static str, u32, u16)> {
    let fast = if rate % 44100 == 0 { 176400 } else { 192000 };
    let how = match codec {
        "ac3" => ("ac3", rate, 2),
        "eac3" => ("eac3", rate * 4, 2),
        "dts" if hd => ("dtshd", fast, 8),
        // Of DTS at more than 48 kHz only the core goes out, which has half the rate.
        "dts" => ("dts", if rate > 48_000 { rate / 2 } else { rate }, 2),
        "truehd" => ("truehd", fast, 8),
        _ => return None,
    };
    (rate > 0).then_some(how)
}

/// The same for a file's stream. None for DTS Express, too, which has no core for a receiver.
fn carrier_for(p: &Params) -> Option<(&'static str, u32, u16)> {
    let hd = match (p.codec?, p.dts) {
        (Codec::Dts, Dts::Express) => return None,
        (Codec::Dts, dts) => dts != Dts::Core,
        _ => false,
    };
    carrier(p.codec?.name(), hd, p.rate)
}

/// The same for a disc's coding. All sound on Blu-rays is of the 48 kHz family, and goes out at one rate.
fn carrier_of(coding: u8) -> Option<(&'static str, u32, u16)> {
    let (codec, hd) = match coding {
        units::AC3 => ("ac3", false),
        units::EAC3 => ("eac3", false),
        units::DTS => ("dts", false),
        units::DTS_HRA | units::DTS_MA => ("dts", true),
        units::TRUEHD => ("truehd", false),
        _ => return None,
    };
    carrier(codec, hd, 48_000)
}

/// DTS-HD's bursts go at four times the carrier rate (eight channels): 768 kHz, or 705.6 for the 44.1 kHz
/// family. The muxer works out the burst period from it, and refuses a rate that gives the stream no valid one.
fn dtshd_rate(key: &str, carrier: u32) -> Option<u32> {
    (key == "dtshd").then_some(carrier * 4)
}

/// The size of a burst, as they mostly are, for silence.
fn burst_size(key: &str) -> usize {
    match key {
        "ac3" => 6144,
        "eac3" => 24576,
        "dts" => 2048,
        "dtshd" => 32768,
        _ => 61440,
    }
}

/// So much of a song may have something else that can't go out so, and is silence then. With more it is decoded.
const OTHER: f64 = 2.0;
/// A unit that begins as little before a song still belongs to it, if most of it lies in the song: TrueHD's are shorter.
const NEAR: f64 = 0.001;
/// So long before a song's end TrueHD has a major sync at the latest, in seconds.
const TO_SYNC: f64 = 0.15;

/// How many seconds of the song don't go out in this way, by the disc's tables.
fn not_passed(title: &Title, si: usize, key: &str, from: f64, to: f64) -> f64 {
    (0..title.clips.len())
        .filter(|c| title.stream_in(*c, si).and_then(|a| carrier_of(a.coding)).is_none_or(|k| k.0 != key))
        .map(|c| (title.end_of(c).min(to) - title.clips[c].start.max(from)).max(0.0))
        .sum()
}

/// A Blu-ray's song.
struct Song {
    run: Run,
    /// Its place on the playlist.
    from: f64,
    to: f64,
    /// Units before this are passed over after a seek.
    skip_to: f64,
    /// Up to where the playlist was sent, and silence still to be sent, in bytes.
    sent: f64,
    silence: usize,
    /// Up to where there was something else.
    other: f64,
}

enum Packets {
    /// `packet`: the last one, whose memory the next one gets.
    File { input: Box<Input>, packet: Packet },
    Disc(Box<Song>),
}

pub struct Spdif {
    packets: Packets,
    /// Packets that were taken to see whether the muxer takes them.
    ahead: VecDeque<Packet>,
    mux: Mux,
    /// Packets the muxer refused in a row.
    refused: u32,
    pos: f64,
    lead: Lead,
    /// TrueHD units from the last major sync before a song's end on. Where the next song begins before another sync it sends them itself.
    tail: Vec<Vec<u8>>,
    /// For the decode-problem log: the track's name there, where its audio should end (file
    /// time, when the file says), and whether an early end was already reported.
    pub label: String,
    expected: Option<f64>,
    ended: bool,
    pub fmt: PcmFormat,
    pub codec: String,
}

/// Whether a track goes out untouched.
pub enum Tried {
    Yes(Spdif),
    /// Decode it instead: from this input, at its beginning, when it is already open.
    No(Option<Input>),
}

impl Spdif {
    /// Open `path` for passthrough if its codec is one the sink accepts (names as produced by
    /// `output::passthrough_codecs`: ac3, eac3, dts, dtshd, truehd). `No` means "decode instead".
    pub fn try_open(path: &str, sink: &[String]) -> Result<Tried> {
        if sink.is_empty() {
            return Ok(Tried::No(None));
        }
        let input = match demux::open(path, Want::Audio) {
            Ok(input) => input,
            // What can't be read can't be decoded either.
            Err(e) if e.chain().any(|c| c.is::<std::io::Error>()) && !demux::io::cut_off(&e) => return Err(e),
            // Another kind of file, for which there are other readers.
            Err(_) => return Ok(Tried::No(None)),
        };
        let mut s = match Self::from_input(input, sink)? {
            Ok(s) => s,
            Err(input) => return Ok(Tried::No(Some(input))),
        };
        s.label = crate::errlog::source(path, 0);
        Ok(Tried::Yes(s))
    }

    /// A Blu-ray track for passthrough (see `try_open`).
    pub fn try_open_bluray(path: &str, subtrack: u32, sink: &[String]) -> Result<Tried> {
        if sink.is_empty() {
            return Ok(Tried::No(None));
        }
        let (playlist, si, chapter) = crate::bluray::locate(subtrack);
        let run = crate::bluray::open_stream(path, playlist, si, |coding| if coding == units::TRUEHD { 0.15 } else { 0.0 })?;
        let songs = run.title().map(|t| t.songs()).unwrap_or_default();
        let (from, len) = *songs.get(chapter.wrapping_sub(1)).ok_or_else(|| anyhow!("chapter {chapter} missing"))?;
        let Some(mut s) = Self::song(run, si, from, len, sink)? else { return Ok(Tried::No(None)) };
        s.label = crate::errlog::source(path, subtrack);
        Ok(Tried::Yes(s))
    }

    /// None if the song is to be decoded.
    fn song(mut run: Run, si: usize, from: f64, len: f64, sink: &[String]) -> Result<Option<Self>> {
        run.seek(from)?;
        // What is there counts, not what the tables say.
        let Some((key, rate, channels)) = run.peek()?.and_then(|u| carrier_of(u.coding)) else { return Ok(None) };
        if !sink.iter().any(|c| c == key) || run.title().is_none_or(|t| not_passed(t, si, key, from, from + len) > OTHER) {
            return Ok(None);
        }
        let song = Song { run, from, to: from + len, skip_to: from, sent: from, silence: 0, other: 0.0 };
        let mut s = Self::new(Packets::Disc(Box::new(song)), key, rate, channels);
        s.expected = Some(from + len);
        if !s.is_taken()? {
            return Ok(None);
        }
        s.seek(0.0)?;
        Ok(Some(s))
    }

    fn new(packets: Packets, key: &'static str, carrier: u32, channels: u16) -> Self {
        Spdif {
            packets,
            ahead: VecDeque::new(),
            mux: Mux::new(key, dtshd_rate(key, carrier)),
            refused: 0,
            pos: 0.0,
            lead: Lead::default(),
            tail: Vec::new(),
            label: String::new(),
            expected: None,
            ended: false,
            fmt: PcmFormat { rate: carrier, channels, bits: 16, chmap: Vec::new(), spdif: Some(key) },
            codec: key.to_string(),
        }
    }

    /// DTS may have no core, which a receiver needs: does the muxer take one of the first packets? Of a file
    /// they are kept.
    fn is_taken(&mut self) -> Result<bool> {
        if !self.codec.starts_with("dts") {
            return Ok(true);
        }
        let mut trial = Mux::new(&self.codec, dtshd_rate(&self.codec, self.fmt.rate));
        for _ in 0..REFUSED {
            let taken = match &mut self.packets {
                Packets::File { input, .. } => {
                    let mut packet = Packet::default();
                    if !input.read(&mut packet)? {
                        return Ok(false);
                    }
                    let taken = trial.write(&packet.data).is_ok();
                    self.ahead.push_back(packet);
                    taken
                }
                Packets::Disc(song) => match song.run.next()? {
                    Some(u) => trial.write(&u.data).is_ok(),
                    None => return Ok(false),
                },
            };
            if taken {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The input comes back, at its beginning, when it isn't one to pass through.
    fn from_input(input: Input, sink: &[String]) -> Result<std::result::Result<Self, Input>> {
        let how = carrier_for(&input.stream().params).filter(|how| sink.iter().any(|c| c == how.0));
        let Some((key, rate, channels)) = how else { return Ok(Err(input)) };
        let expected = input.declared();
        let mut s = Self::new(Packets::File { input: Box::new(input), packet: Packet::default() }, key, rate, channels);
        s.expected = expected;
        // What can't be read further on is told where it is decoded, after what comes before it.
        if !s.is_taken().unwrap_or(false) {
            if let Packets::File { mut input, .. } = s.packets {
                input.seek(0.0)?;
                // It is found again.
                input.damage();
                return Ok(Err(*input));
            }
            unreachable!()
        }
        Ok(Ok(s))
    }

    /// Raw IEC 61937 bytes (little-endian 16-bit words) for the next complete burst(s).
    pub fn next_bytes(&mut self) -> Result<Option<Vec<u8>>> {
        let got = if matches!(self.packets, Packets::Disc(_)) { self.next_of_song() } else { self.next_of_file() };
        got.inspect_err(|e| {
            let at = crate::track::fmt_time(self.track_pos());
            crate::errlog::report(&self.label, &format!("passthrough stopped at {at}: {e:#}"));
        })
    }

    fn next_of_file(&mut self) -> Result<Option<Vec<u8>>> {
        loop {
            let Packets::File { input, packet } = &mut self.packets else { return Ok(None) };
            let there = match self.ahead.pop_front() {
                Some(p) => {
                    *packet = p;
                    true
                }
                None => input.read(packet)?,
            };
            if !there {
                self.check_end();
                return Ok(Some(self.mux.finish()).filter(|b| !b.is_empty()));
            }
            self.pos = packet.time.map_or(self.pos, |t| input.stream().seconds(t).max(0.0));
            let data = std::mem::take(&mut packet.data);
            let mut bytes = Vec::new();
            let mut left = &data[..];
            while !left.is_empty() {
                let (unit, more) = left.split_at(first_frame(&self.codec, left));
                let got = self.write(unit)?;
                if bytes.is_empty() { bytes = got } else { bytes.extend(got) }
                left = more;
            }
            if let Packets::File { packet, .. } = &mut self.packets {
                packet.data = data;
            }
            if !bytes.is_empty() {
                return Ok(Some(bytes));
            }
        }
    }

    /// The bursts a packet completes.
    fn write(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        match self.mux.write(data) {
            Ok(bytes) => {
                self.refused = 0;
                Ok(bytes)
            }
            // A damaged packet is passed over; one refused after another means the muxer
            // won't take the stream, which would otherwise play as nothing at all.
            Err(e) => {
                self.refused += 1;
                if self.refused >= if self.codec == "truehd" { REFUSED_TRUEHD } else { REFUSED } {
                    return Err(e);
                }
                Ok(Vec::new())
            }
        }
    }

    /// The bursts of the units that waited for the song's end.
    fn send_tail(&mut self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for unit in std::mem::take(&mut self.tail) {
            bytes.extend(self.write(&unit)?);
        }
        Ok(bytes)
    }

    /// Follows a disc's clips, each of which has times of its own and may have been encoded by itself.
    fn next_of_song(&mut self) -> Result<Option<Vec<u8>>> {
        let size = burst_size(&self.codec);
        let second = self.fmt.rate as f64 * self.fmt.channels as f64 * 2.0;
        loop {
            let Packets::Disc(song) = &mut self.packets else { return Ok(None) };
            if song.silence > 0 {
                song.silence -= size;
                song.sent += size as f64 / second;
                self.pos = song.sent;
                return Ok(Some(vec![0; size]));
            }
            if self.ended {
                return Ok(None);
            }
            let Some(unit) = song.run.next()? else {
                // What was begun is filled up, as what follows was encoded by itself.
                let more = song.run.follow()?.is_some();
                if !more {
                    // The disc has nothing more. A song without anything is silence, and what is something else.
                    let to = if self.pos <= song.from && song.sent <= song.skip_to { song.to } else { song.other.min(song.to) };
                    if to > song.sent {
                        song.silence = ((to - song.sent) * second) as usize / size * size;
                        self.ended = true;
                    } else {
                        self.check_end();
                    }
                }
                let mut bytes = self.send_tail()?;
                bytes.extend(self.mux.finish());
                self.mux = Mux::new(&self.codec, dtshd_rate(&self.codec, self.fmt.rate));
                (self.lead, self.refused) = (Lead::default(), 0);
                if bytes.is_empty() {
                    continue;
                }
                return Ok(Some(bytes));
            };
            let time = unit.time + unit.lasts.map_or(NEAR, |l| NEAR.min(l / 2.0));
            if time >= song.to {
                // The rest of the song may have had nothing that goes out so.
                song.silence = ((song.to - song.sent).max(0.0) * second) as usize / size * size;
                self.ended = true;
                if !burst::has_sync(&unit.data) {
                    self.tail.clear();
                }
                let mut bytes = self.send_tail()?;
                bytes.extend(self.mux.finish());
                if bytes.is_empty() {
                    continue;
                }
                return Ok(Some(bytes));
            }
            let begins = song.run.title().and_then(|t| t.clips.get(unit.clip)).map_or(0.0, |c| c.start).max(song.skip_to);
            if time < begins {
                if self.codec == "truehd" {
                    self.lead.hold(&unit.data);
                }
                continue;
            }
            // Another codec is silence.
            if carrier_of(unit.coding).is_none_or(|k| k.0 != self.codec) {
                song.other = unit.time + unit.lasts.unwrap_or(0.0);
                continue;
            }
            let gap = ((unit.time - song.sent).max(0.0) * second) as usize / size * size;
            if gap > 0 {
                song.silence = gap;
                song.run.back(std::iter::once(unit));
                let mut bytes = self.send_tail()?;
                bytes.extend(self.mux.finish());
                self.mux = Mux::new(&self.codec, dtshd_rate(&self.codec, self.fmt.rate));
                if bytes.is_empty() {
                    continue;
                }
                return Ok(Some(bytes));
            }
            self.pos = unit.time;
            song.sent += unit.lasts.unwrap_or(0.0);
            // The title's last song has none after it.
            let ending = unit.time > song.to - TO_SYNC && song.run.title().is_some_and(|t| song.to + NEAR < t.duration);
            let mut bytes = Vec::new();
            if self.codec == "truehd" && (ending || !self.tail.is_empty()) {
                let mut units = self.lead.before(&unit.data);
                units.push(unit.data);
                for data in units {
                    if burst::has_sync(&data) {
                        bytes.extend(self.send_tail()?);
                    } else if self.tail.is_empty() {
                        bytes.extend(self.write(&data)?);
                        continue;
                    }
                    self.tail.push(data);
                }
            } else {
                bytes.extend(self.lead.send(&unit.data, &mut self.mux));
                bytes.extend(self.write(&unit.data)?);
            }
            if !bytes.is_empty() {
                return Ok(Some(bytes));
            }
        }
    }

    /// Where the track begins on its timeline.
    fn from(&self) -> f64 {
        if let Packets::Disc(song) = &self.packets { song.from } else { 0.0 }
    }

    /// Where in the track the stream is.
    fn track_pos(&self) -> f64 {
        (self.pos - self.from()).max(0.0)
    }

    /// The data ran out: if more than a second before the track should end, report it.
    fn check_end(&mut self) {
        if std::mem::replace(&mut self.ended, true) {
            return;
        }
        let start = self.from();
        if let Some(exp) = self.expected.filter(|e| self.pos + 1.0 < *e) {
            crate::errlog::report(&self.label, &crate::errlog::early_end(self.pos.max(start), exp, start));
        }
    }

    pub fn next(&mut self) -> Result<Option<Chunk>> {
        let pos = self.track_pos();
        Ok(self.next_bytes()?.map(|b| Chunk {
            data: b.chunks_exact(2).map(|w| (i16::from_le_bytes([w[0], w[1]]) as i32) << 16).collect(),
            pos,
        }))
    }

    /// Go to a place in the track. Where a disc can't be read there it goes on from where it was: its run does, and the rest only changes after that.
    pub fn seek(&mut self, secs: f64) -> Result<()> {
        match &mut self.packets {
            Packets::Disc(song) => {
                let at = song.from + secs;
                song.run.seek(at)?;
                (song.skip_to, song.sent, song.silence, song.other) = (at, at, 0, 0.0);
                self.ended = false;
            }
            Packets::File { input, .. } => {
                input.seek(secs)?;
                self.ahead.clear();
                // The input begins earlier, for a decoder. A receiver only needs that for TrueHD, which begins with a major sync.
                if self.codec != "truehd" {
                    let (to, mut next) = (input.stream().ticks(secs), Packet::default());
                    // On to the last packet that begins at or before the place.
                    while input.read(&mut next)? {
                        let goes_on = next.time.is_some_and(|t| t <= to);
                        if goes_on {
                            self.ahead.clear();
                        }
                        self.ahead.push_back(std::mem::take(&mut next));
                        if !goes_on {
                            break;
                        }
                    }
                }
            }
        }
        // A fresh muxer drops any half-assembled burst.
        self.mux = Mux::new(&self.codec, dtshd_rate(&self.codec, self.fmt.rate));
        self.lead = Lead::default();
        self.tail.clear();
        self.refused = 0;
        self.pos = self.from() + secs;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DTS-HD bursts at 705.6 kHz for a 44.1 kHz stream: 768 kHz gives it no valid burst
    /// period, and the muxer refuses every packet. A DTS core stream made by FFmpeg's encoder
    /// stands in for DTS-HD, which HD mode wraps the same way.
    #[test]
    fn dts_hd_rate_at_44k1() {
        let dir = crate::testing::Folder::new("spdif");
        let p = dir.join("a.dts");
        let made = crate::config::tool("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=44100"])
            .args(["-ac", "2", "-c:a", "dca", "-strict", "-2", "-y"])
            .arg(&p)
            .status();
        if !made.is_ok_and(|s| s.success()) {
            eprintln!("ffmpeg can't make a DTS file here: not tested");
            return;
        }
        let bursts = |rate: u32| -> Result<usize> {
            let mut input = demux::open(&p.to_string_lossy(), Want::Audio).unwrap();
            let mut mux = Mux::new("dtshd", Some(rate));
            let (mut n, mut packet) = (0, Packet::default());
            while input.read(&mut packet).unwrap() {
                n += mux.write(&packet.data)?.len();
            }
            Ok(n)
        };
        let (fits, too_fast) = (bursts(705_600), bursts(768_000));
        assert!(fits.unwrap() > 0);
        assert!(too_fast.is_err());
    }

    /// Wherever a chapter begins between two major syncs, the bursts are those from the sync before.
    #[test]
    fn truehd_begins_at_the_sync_before() {
        // Only the headers count: a unit's time, and a sync in every 128th.
        let units: Vec<Vec<u8>> = (0..600u16).map(|i| {
            let mut unit = vec![i as u8; 400];
            unit[2..4].copy_from_slice(&(i * 40).to_be_bytes());
            unit[4..9].copy_from_slice(if i % 128 == 0 { &[0xf8, 0x72, 0x6f, 0xba, 0] } else { &[0; 5] });
            unit
        }).collect();
        let bursts = |units: &[Vec<u8>], mux: &mut Mux| -> Vec<u8> { units.iter().flat_map(|u| mux.write(u).unwrap()).collect() };
        for start in 0..=256 {
            let (mut lead, mut mux) = (Lead::default(), Mux::new("truehd", None));
            units[..start].iter().for_each(|u| lead.hold(u));
            let mut sent = lead.send(&units[start], &mut mux);
            sent.extend(bursts(&units[start..], &mut mux));
            let expected = bursts(&units[start / 128 * 128..], &mut Mux::new("truehd", None));
            assert!(!expected.is_empty() && sent == expected, "from unit {start}");
        }
        // Nothing to go back to: the units held must not begin without a sync.
        let mut lead = Lead::default();
        units[5..90].iter().for_each(|u| lead.hold(u));
        assert!(lead.0.is_empty());
    }

    /// DTS 96/24 goes out as its core does, and a disc's stream whose rate nobody told as all of them.
    #[test]
    fn carriers() {
        for (codec, hd, rate, want) in [
            ("ac3", false, 48_000, Some(("ac3", 48_000, 2))), ("eac3", false, 48_000, Some(("eac3", 192_000, 2))),
            ("dts", false, 48_000, Some(("dts", 48_000, 2))), ("dts", false, 44_100, Some(("dts", 44_100, 2))), ("dts", false, 96_000, Some(("dts", 48_000, 2))),
            ("dts", true, 96_000, Some(("dtshd", 192_000, 8))), ("dts", true, 88_200, Some(("dtshd", 176_400, 8))),
            ("truehd", false, 96_000, Some(("truehd", 192_000, 8))), ("truehd", false, 176_400, Some(("truehd", 176_400, 8))),
            ("truehd", false, 0, None), ("flac", false, 48_000, None),
        ] {
            assert_eq!(carrier(codec, hd, rate), want, "{codec} {rate}");
        }
        assert_eq!([units::TRUEHD, units::DTS_MA, units::DTS, units::PCM].map(carrier_of), [Some(("truehd", 192_000, 8)), Some(("dtshd", 192_000, 8)), Some(("dts", 48_000, 2)), None]);
    }

    fn rest(s: &mut Spdif) -> Vec<u8> {
        let mut all = Vec::new();
        while let Some(b) = s.next_bytes().unwrap() {
            all.extend(b);
        }
        all
    }

    /// Lossless DTS without a core can't go out: it is decoded, from the beginning. With one it goes out whole.
    #[test]
    fn dts_without_a_core_is_decoded() {
        let sink = ["dtshd".to_string()];
        let p = std::env::temp_dir().join(format!("barfoo-nocore-{}.dts", std::process::id()));
        std::fs::write(&p, crate::dts::made::without_core(100).concat()).unwrap();
        let Ok(Tried::No(Some(input))) = Spdif::try_open(&p.to_string_lossy(), &sink) else { panic!("not given back") };
        let mut d = crate::dtssrc::Dts::file(input).unwrap().ok().unwrap();
        let mut n = 0;
        while d.read().unwrap() {
            n += d.data.len();
        }
        assert_eq!(n, 100 * 512 * 6);
        std::fs::write(&p, crate::dts::made::for_a_file(1, 100).concat()).unwrap();
        let Ok(Tried::Yes(mut s)) = Spdif::try_open(&p.to_string_lossy(), &sink) else { panic!("refused") };
        let got = rest(&mut s);
        // What was read to see that is sent, too.
        assert!(got.len() >= 99 * 32_768 && got.len() % 32_768 == 0);
        s.seek(0.0).unwrap();
        assert!(rest(&mut s) == got);
        let _ = std::fs::remove_file(&p);
    }

    use crate::mlpsrc::tests::{held, held_by, in_memory};

    fn stream(codec: Codec, dts: Dts) -> Params {
        Params { codec: Some(codec), rate: 48_000, channels: 2, dts, ..Default::default() }
    }

    /// What a receiver doesn't take, or what can't go out, comes back with its first packet still to come.
    #[test]
    fn what_comes_back_is_at_its_beginning() {
        let packets = |data: &[Vec<u8>], codec, dts| held(stream(codec, dts), data.to_vec(), 512, 0, demux::Length::Unknown, |_| true);
        let bare = crate::dts::made::without_core(60);
        let other = vec![vec![1u8; 100]; 60];
        for (data, codec, dts, sink) in [
            (&bare, Codec::Dts, Dts::Lossless, "dtshd"), (&bare, Codec::Dts, Dts::Core, "dts"), (&other, Codec::Dts, Dts::Express, "dtshd"),
            (&other, Codec::Ac3, Dts::Core, "eac3"), (&other, Codec::Flac, Dts::Core, "ac3"), (&other, Codec::TrueHd, Dts::Core, "dtshd"),
        ] {
            let Err(mut back) = Spdif::from_input(packets(data, codec, dts), &[sink.to_string()]).unwrap() else { panic!("{codec:?} taken") };
            let (mut p, mut n) = (Packet::default(), 0);
            assert!(back.damage().is_empty());
            while back.read(&mut p).unwrap() {
                assert!(p.data == data[n] && p.time == Some(512 * n as i64));
                n += 1;
            }
            assert_eq!(n, 60, "{codec:?}");
        }
        // Nor is it lost with it when no more can be read: what there is may be heard.
        struct Stops(demux::Info, usize);
        impl demux::Demux for Stops {
            fn info(&self) -> &demux::Info {
                &self.0
            }
            fn read(&mut self, to: &mut Packet) -> Result<bool> {
                anyhow::ensure!(self.1 < 5, "the share is gone");
                to.data = vec![self.1 as u8; 100];
                self.1 += 1;
                Ok(true)
            }
            fn seek(&mut self, _: i64) -> Result<()> {
                self.1 = 0;
                Ok(())
            }
        }
        let streams = vec![demux::Stream { clock: 48_000, params: stream(Codec::Dts, Dts::Lossless), ..Default::default() }];
        let input = Input::new(Box::new(Stops(demux::Info { streams, ..Default::default() }, 0)), 0);
        let Err(mut back) = Spdif::from_input(input, &["dtshd".to_string()]).unwrap() else { panic!("taken") };
        let mut p = Packet::default();
        assert!((0..5).all(|n| back.read(&mut p).unwrap() && p.data[0] == n) && back.read(&mut p).is_err());
        // Files of other kinds have readers of their own.
        let there = crate::testing::Temp::new("other.bin", &[7; 5000]);
        assert!(matches!(Spdif::try_open(there.path(), &["ac3".to_string()]), Ok(Tried::No(None))));
        assert!(Spdif::try_open(&crate::testing::path("missing.bin"), &["ac3".to_string()]).is_err());
    }

    /// After a seek a file goes on with the packet that holds the place; TrueHD with the major sync before it, also where a packet has
    /// several units.
    #[test]
    fn files_go_on_where_they_are_sought() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let packets = crate::dts::made::for_a_file(1, 200);
        let bursts = |codec: &str, all: &[Vec<u8>]| -> Vec<u8> {
            let mut mux = Mux::new(codec, dtshd_rate(codec, 192_000));
            let mut out: Vec<u8> = all.iter().flat_map(|p| mux.write(p).unwrap()).collect();
            out.extend(mux.finish());
            out
        };
        let mut s = Spdif::from_input(in_memory(packets.concat(), "dts"), &["dtshd".to_string()]).unwrap().ok().unwrap();
        assert_eq!((s.codec.as_str(), s.fmt.rate, s.fmt.channels), ("dtshd", 192_000, 8));
        assert!(rest(&mut s) == bursts("dtshd", &packets));
        for (secs, from) in [(1.0, 93), (0.0, 0), (512.0 / 48_000.0 * 150.0, 150), (0.02, 1)] {
            s.seek(secs).unwrap();
            assert!(s.next_bytes().unwrap().unwrap() == bursts("dtshd", &packets[from..=from]), "{secs}");
            assert!((s.track_pos() - from as f64 * 512.0 / 48_000.0).abs() < 1e-9);
            assert!(rest(&mut s) == bursts("dtshd", &packets[from + 1..]), "{secs}");
        }
        // MP4's clock may be any, and `frames` counts samples.
        for (clock, ticks) in [(90_000, 960), (6_000, 64)] {
            let input = held_by(clock, ticks, stream(Codec::Dts, Dts::Lossless), packets.clone(), 512);
            let mut s = Spdif::from_input(input, &["dtshd".to_string()]).unwrap().ok().unwrap();
            for (secs, from) in [(1.0, 93), (0.0, 0), (512.0 / 48_000.0 * 150.0, 150), (0.02, 1), (5.0, 199)] {
                s.seek(secs).unwrap();
                assert!(rest(&mut s) == bursts("dtshd", &packets[from..]), "{secs} at {clock}");
            }
        }
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let units = random_stream(&mut Rng(3), Plan { rate_code: 0, assignment: 0, units: 1200, spare: 0, loud: false, kind });
        for several in [1, 3] {
            let input = held(stream(Codec::TrueHd, Dts::Core), units.chunks(several).map(|u| u.concat()).collect(), 40 * several as u32, 0, demux::Length::Unknown, burst::has_sync);
            let mut s = Spdif::from_input(input, &["truehd".to_string()]).unwrap().ok().unwrap();
            assert!(rest(&mut s) == bursts("truehd", &units), "{several}");
            s.seek(0.5).unwrap();
            let from = (0..=600).rev().find(|i| i % several == 0 && burst::has_sync(&units[*i])).unwrap();
            assert!(rest(&mut s) == bursts("truehd", &units[from..]), "{several}, sought");
        }
    }

    /// Each of AC-3's frames has a burst of its own, also where a packet has several.
    #[test]
    fn frames_of_ac3_go_out_one_by_one() {
        // 32 kbps at 48 kHz: 128 bytes.
        let frames: Vec<Vec<u8>> = (0..6u8).map(|i| [&[0x0b, 0x77, i, i, 0, 8 << 3, 2 << 5][..], &[i; 121]].concat()).collect();
        let all: Vec<Vec<u8>> = [1, 2, 3].map(|several| {
            let input = held(stream(Codec::Ac3, Dts::Core), frames.chunks(several).map(|f| f.concat()).collect(), 1536 * several as u32, 0, demux::Length::Unknown, |_| true);
            rest(&mut Spdif::from_input(input, &["ac3".to_string()]).unwrap().ok().unwrap())
        }).into();
        assert!(all[0].len() == 6 * 6144 && all[1] == all[0] && all[2] == all[0]);
        // What isn't a frame stays with the one before it.
        let odd = [&frames[0][..], &[1, 2, 3]].concat();
        assert_eq!((first_frame("ac3", &odd), first_frame("ac3", &frames.concat())), (131, 128));
    }

    use crate::bluray::stream::tests::{clip, disc, pcm, Made};

    fn song(clips: &[Made], from: f64, len: f64, key: &str) -> Option<Spdif> {
        let run = disc(clips, |coding| if coding == units::TRUEHD { 0.15 } else { 0.0 });
        Spdif::song(run, 0, from, len, &[key.to_string()]).unwrap()
    }

    /// Packets of 512 samples, one to a burst.
    fn dts(seed: u64, at: f64, n: usize) -> Vec<(f64, Vec<u8>)> {
        crate::dts::made::for_a_file(seed, n).into_iter().enumerate().map(|(i, p)| (at + i as f64 * 512.0 / 48_000.0, p)).collect()
    }

    /// Whatever times the clips have, a song has its own packets and no others: not more where the next clip begins with
    /// the same times, and not less where its times lie elsewhere.
    #[test]
    fn songs_have_their_own_packets() {
        const N: usize = 282;
        let lasts = 512.0 / 48_000.0;
        for (first, second) in [(600.0, 600.0), (600.0, 4200.0), (4200.0, 600.0), (600.0, 600.0 + N as f64 * lasts)] {
            let length = N as f64 * lasts;
            let clips = [clip(first, length, units::DTS_MA, dts(1, first, N)), clip(second, length, units::DTS_MA, dts(3, second, N))];
            let all: Vec<&Vec<u8>> = clips.iter().flat_map(|c| c.units.iter().map(|u| &u.1)).collect();
            let bursts = |from: usize, to: usize| -> Vec<u8> {
                let mut mux = Mux::new("dtshd", dtshd_rate("dtshd", 192_000));
                all[from..to].iter().flat_map(|p| mux.write(p).unwrap()).collect()
            };
            for (from, to) in [(0, N), (N, 2 * N), (N / 2, N + 100), (N + 7, N + 9), (0, 2 * N)] {
                let mut s = song(&clips, from as f64 * lasts, (to - from) as f64 * lasts, "dtshd").unwrap();
                assert_eq!((s.codec.as_str(), s.fmt.rate, s.fmt.channels), ("dtshd", 192_000, 8));
                assert!(rest(&mut s) == bursts(from, to), "{first} {second}: {from} to {to}");
                if to - from > 50 {
                    s.seek(33.0 * lasts).unwrap();
                    assert!(rest(&mut s) == bursts(from + 33, to), "{first} {second}: {from} to {to}, sought");
                }
            }
        }
    }

    /// Where nothing is there to send is silence, so that what follows keeps its time: sound that ends early or begins late, and
    /// a clip in something else. With much of that the song is decoded.
    #[test]
    fn gaps_are_silence() {
        let second = 192_000.0 * 16.0;
        let secs = |b: &[u8]| b.len() as f64 / second;
        let clips = [clip(600.0, 3.0, units::DTS_MA, dts(1, 600.0, 256)), clip(600.0, 3.0, units::DTS_MA, dts(3, 602.0, 90))];
        let got = rest(&mut song(&clips, 0.0, 3.0, "dtshd").unwrap());
        assert!((secs(&got) - 3.0).abs() < 0.011, "{}", secs(&got));
        assert!(got[256 * 32_768..].iter().all(|b| *b == 0) && got[255 * 32_768] != 0);
        let got = rest(&mut song(&clips, 3.0, 3.0, "dtshd").unwrap());
        assert!((secs(&got) - 2.96).abs() < 0.011, "{}", secs(&got));
        let quiet = got.iter().position(|b| *b != 0).unwrap();
        assert!((quiet as f64 / second - 2.0).abs() < 0.011, "{quiet}");
        // Something else in the middle, which the tables tell.
        let with = |length: f64| [
            clip(600.0, 1.0, units::DTS_MA, dts(1, 600.0, 94)),
            clip(600.0, length, units::PCM, pcm(0, 1, 600.0, (length * 200.0) as usize)),
            clip(600.0, 1.0, units::DTS_MA, dts(3, 600.0, 94)),
        ];
        let got = rest(&mut song(&with(1.5), 0.0, 3.5, "dtshd").unwrap());
        assert!((secs(&got) - 3.5).abs() < 0.022, "{}", secs(&got));
        assert!(got[95 * 32_768..234 * 32_768].iter().all(|b| *b == 0) && got[236 * 32_768..237 * 32_768].iter().any(|b| *b != 0));
        // At the disc's end, too.
        let got = rest(&mut song(&with(1.5)[..2], 0.0, 2.5, "dtshd").unwrap());
        assert!((secs(&got) - 2.5).abs() < 0.022, "{}", secs(&got));
        assert!(song(&with(2.5), 0.0, 4.5, "dtshd").is_none());
        assert!(song(&with(1.5), 1.0, 2.5, "dtshd").is_none(), "it begins with PCM");
        assert!(song(&with(1.5), 0.0, 3.5, "truehd").is_none(), "the receiver doesn't take it");
        // Lossless DTS without a core.
        let bare: Vec<_> = crate::dts::made::without_core(200).into_iter().enumerate().map(|(i, p)| (600.0 + i as f64 * 512.0 / 48_000.0, p)).collect();
        assert!(song(&[clip(600.0, 2.0, units::DTS_MA, bare)], 0.0, 2.0, "dtshd").is_none());
    }

    /// Two TrueHD streams one after the other: all units of both go out, and nothing of one is mixed into the other.
    #[test]
    fn truehd_from_clip_to_clip() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let made = |seed| -> Vec<(f64, Vec<u8>)> {
            let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
            random_stream(&mut Rng(seed), Plan { rate_code: 0, assignment: 0, units: 1210, spare: 0, loud: false, kind }).into_iter().enumerate().map(|(i, u)| (600.0 + i as f64 / 1200.0, u)).collect()
        };
        let length = 1210.0 / 1200.0;
        let clips = [clip(600.0, length, units::TRUEHD, made(1)), clip(600.0, length, units::TRUEHD, made(2))];
        let bursts = |clip: usize| -> Vec<u8> {
            let mut mux = Mux::new("truehd", None);
            let mut all: Vec<u8> = clips[clip].units.iter().flat_map(|u| mux.write(&u.1).unwrap()).collect();
            all.extend(mux.finish());
            all
        };
        let (a, b) = (bursts(0), bursts(1));
        assert_eq!((a.len(), b.len()), (51 * 61_440, 51 * 61_440));
        let got = rest(&mut song(&clips, 0.0, length, "truehd").unwrap());
        assert_eq!((got.len(), got.iter().zip(&a).position(|(a, b)| a != b)), (a.len(), None));
        assert!(rest(&mut song(&clips, length, length, "truehd").unwrap()) == b);
        assert!(rest(&mut song(&clips, 0.0, 2.0 * length, "truehd").unwrap()) == [a, b].concat());
    }

    /// Chapters of one clip that are played one after the other: every unit goes out once, wherever the border lies between two syncs.
    #[test]
    fn truehd_from_chapter_to_chapter() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let units = random_stream(&mut Rng(3), Plan { rate_code: 0, assignment: 0, units: 1200, spare: 0, loud: false, kind });
        let bursts = |from: usize, to: usize| -> Vec<u8> {
            let mut mux = Mux::new("truehd", None);
            let mut all: Vec<u8> = units[from..to].iter().flat_map(|u| mux.write(u).unwrap()).collect();
            all.extend(mux.finish());
            all
        };
        let clips = [clip(600.0, 1.0, units::TRUEHD, units.iter().enumerate().map(|(i, u)| (600.0 + i as f64 / 1200.0, u.clone())).collect())];
        let sync_before = |unit: usize| (0..=unit).rev().find(|i| burst::has_sync(&units[*i])).unwrap();
        let sync = sync_before(700);
        for border in [sync - 1, sync, sync + 1, 700, 750] {
            let (at, shared) = (border as f64 / 1200.0, sync_before(border));
            let mut first = song(&clips, 0.0, at, "truehd").unwrap();
            assert!(rest(&mut first) == bursts(0, shared), "up to {border}");
            assert!(rest(&mut song(&clips, at, 1.0 - at, "truehd").unwrap()) == bursts(shared, 1200), "from {border}");
            // From a place shortly before the border, too.
            first.seek(at - 0.02).unwrap();
            assert!(rest(&mut first) == bursts(sync_before(border - 24).min(shared), shared), "{border}, sought");
        }
    }

    /// A seek to what can't be read changes nothing of what is sent: no unit is missing, and none comes twice.
    #[test]
    fn a_failed_seek_plays_on() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
        let truehd = random_stream(&mut Rng(1), Plan { rate_code: 0, assignment: 0, units: 1200, spare: 0, loud: false, kind });
        let truehd: Vec<(f64, Vec<u8>)> = truehd.into_iter().enumerate().map(|(i, u)| (600.0 + i as f64 / 1200.0, u)).collect();
        for (coding, key, made) in [(units::DTS_MA, "dtshd", dts(1, 600.0, 96)), (units::TRUEHD, "truehd", truehd)] {
            let whole = clip(600.0, 1.0, coding, made);
            let clips = [whole.clone(), Made { hidden: true, ..whole }];
            let mut s = song(&clips, 0.0, 0.9, key).unwrap();
            let want = rest(&mut s);
            s.seek(0.0).unwrap();
            assert!(s.seek(1.25).is_err());
            let (mut got, mut n) = (Vec::new(), 0);
            while let Some(b) = s.next_bytes().unwrap() {
                got.extend(b);
                n += 1;
                if n % 8 == 0 {
                    assert!(s.seek(1.25).is_err());
                }
            }
            assert!(n > 20 && got == want, "{key}");
        }
    }

    /// The bursts of made-up streams are those of FFmpeg 9.1's spdif muxer, whose lengths and checksums stand here. Where the ffmpeg
    /// program has that muxer it is asked, too: after a change of a stream it says what belongs here.
    #[test]
    fn hdmi_bursts_match_ffmpeg() {
        use crate::mlp::made::{random_stream, Kind, Plan, Rng, MLP};
        use md5::{Digest, Md5};
        // A header and noise, with the checksum at the end that FFmpeg looks at.
        let noise = |seed: usize, head: &[u8], len: usize| -> Vec<u8> {
            let mut d: Vec<u8> = head.iter().copied().chain((head.len()..len - 2).map(|i| ((i * 73 + seed * 151) >> 3) as u8 & 0x7f)).collect();
            let crc = d[2..].iter().fold(0u16, |crc, b| (0..8).fold(crc ^ u16::from(*b) << 8, |c, _| c << 1 ^ if c & 0x8000 != 0 { 0x8005 } else { 0 }));
            d.extend(crc.to_be_bytes());
            d
        };
        // 448 kbit/s in 48 kHz, with something for the bitstream's mode; two blocks a frame, and all six.
        let ac3 = (0..12).map(|i| noise(i, &[11, 119, 0, 0, 30, 8 << 3 | i as u8 % 8, 2 << 5], 1792)).collect();
        let short = (0..12).map(|i| noise(i, &[11, 119, 1, 0x7f, 1 << 4 | 2 << 1, 16 << 3], 768)).collect();
        let long = (0..6).map(|i| noise(i, &[11, 119, 3, 0xff, 3 << 4 | 7 << 1 | 1, 16 << 3], 2048)).collect();
        let hd = || crate::dts::made::for_a_file(1, 40);
        let truehd = |rate_code| {
            let kind = Kind { truehd: true, six: 0xf, eight: 0xf, substreams: 2, ..MLP };
            random_stream(&mut Rng(61), Plan { rate_code, assignment: 0, units: 300, spare: 0, loud: false, kind })
        };
        let streams: [(&str, Option<u32>, &str, Vec<Vec<u8>>); 8] = [
            ("ac3", None, "ac3", ac3),
            ("eac3", None, "eac3", short),
            ("eac3", None, "eac3", long),
            ("dts", None, "dts", hd()),
            ("dtshd", Some(768_000), "dts", hd()),
            // Too much for the carrier: the core alone.
            ("dtshd", Some(192_000), "dts", hd()),
            ("truehd", None, "truehd", truehd(0)),
            ("truehd", None, "truehd", truehd(1)),
        ];
        let sums = [
            (73728, "6469b0d4315f43c4e5f2687d3e172c0e"),
            (98304, "1fa97ab845edee8f192570984c364ac2"),
            (147456, "e69462154f294df2e00255436af952da"),
            (81920, "90d05f5be1d86d2f172fe58df231f4a6"),
            (1310720, "fe5871e0c449450cb5bfab323669e37e"),
            (327680, "72b43faaa7ad71d251007e8e782c06e5"),
            (737280, "6b284aeebb1b227b087bfe3ddc4d06a5"),
            (737280, "85095f3d34bd935e4986fdba856e3fce"),
        ];
        let program = |args: &[&str]| crate::config::tool("ffmpeg").args(args).output().ok().filter(|o| o.status.success()).map(|o| o.stdout);
        let has = program(&["-v", "error", "-muxers"]).is_some_and(|o| String::from_utf8_lossy(&o).contains(" spdif "));
        let file = crate::testing::Temp(crate::testing::path("hdmi"));
        let made: Vec<(usize, String)> = streams.into_iter().enumerate().map(|(n, (name, rate, format, packets))| {
            let mut mux = Mux::new(name, rate);
            let got: Vec<u8> = packets.iter().flat_map(|p| mux.write(p).unwrap()).collect();
            if has {
                std::fs::write(file.path(), packets.concat()).unwrap();
                let rate = rate.unwrap_or(0).to_string();
                // Without its decoders, which don't take noise.
                let theirs = program(&["-v", "error", "-codec_whitelist", "none", "-f", format, "-i", file.path(), "-c:a", "copy", "-dtshd_rate", &rate, "-f", "spdif", "pipe:1"]).unwrap();
                assert_eq!((got.len(), got.iter().zip(&theirs).position(|(a, b)| a != b)), (theirs.len(), None), "stream {n}, {name}");
            }
            (got.len(), Md5::digest(&got).iter().map(|b| format!("{b:02x}")).collect())
        }).collect();
        assert_eq!(made.iter().map(|(n, s)| (*n, s.as_str())).collect::<Vec<_>>(), sums);
    }
}
