//! Native IEC 61937 bursts for non-audio HDMI. FFmpeg supplies compressed packets.
mod burst;
use burst::Mux;
use crate::decode::{open_input, Chunk, PcmFormat};
use anyhow::{anyhow, Result};
use ffmpeg_next as ff;

const DTS_PROFILE_HD_HRA: i32 = 50;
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

    /// The first unit from that place on: what goes before it, and the bursts that makes.
    fn send(&mut self, first: &[u8], mux: &mut Mux) -> Vec<u8> {
        let units = std::mem::take(&mut self.0);
        if burst::has_sync(first) {
            return Vec::new();
        }
        units.iter().filter_map(|u| mux.write(u).ok()).flatten().collect()
    }
}

pub struct Spdif {
    ictx: ff::format::context::Input,
    stream: usize,
    tb: f64,
    start: f64,
    mux: Mux,
    /// DTS-HD's IEC 60958 rate, for the muxer.
    dtshd_rate: Option<u32>,
    /// Packets the muxer refused in a row.
    refused: u32,
    pos: f64,
    /// Blu-ray: the playlist's seeker, and the chapter's (start, length) on its timeline.
    bd: Option<(Box<crate::bluray::Seeker>, f64, f64)>,
    /// Packets before this time (on the playlist) are passed over after a seek.
    skip_to: f64,
    lead: Lead,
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
    /// Decode it instead: from this input (and audio stream), when it is already open.
    No(Option<(ff::format::context::Input, usize)>),
}

impl Spdif {
    /// Open `path` for passthrough if its codec is one the sink accepts (names as produced by
    /// `output::passthrough_codecs`: ac3, eac3, dts, dtshd, truehd). `No` means "decode instead".
    pub fn try_open(path: &str, sink: &[String]) -> Result<Tried> {
        if sink.is_empty() {
            return Ok(Tried::No(None));
        }
        let (ictx, stream) = open_input(path)?;
        let expected = crate::decode::length_of(&ictx);
        Ok(match Self::from_input(ictx, stream, sink) {
            Ok(mut s) => {
                s.label = crate::errlog::source(path, 0);
                s.expected = expected;
                Tried::Yes(s)
            }
            Err(input) => Tried::No(Some(input)),
        })
    }

    /// A Blu-ray track for passthrough (see `try_open`).
    pub fn try_open_bluray(path: &str, subtrack: u32, sink: &[String]) -> Result<Tried> {
        if sink.is_empty() {
            return Ok(Tried::No(None));
        }
        let (playlist, si, chapter) = crate::bluray::locate(subtrack);
        let seeker = crate::bluray::Seeker::new(path, playlist)?;
        let pid = seeker.title.audio.get(si).ok_or_else(|| anyhow!("audio stream {si} missing"))?.pid;
        let (from, len) = *seeker.title.songs().get(chapter.wrapping_sub(1)).ok_or_else(|| anyhow!("chapter {chapter} missing"))?;
        let (ictx, stream) = crate::bluray::open_input(path, playlist, pid)?;
        let Ok(mut s) = Self::from_input(ictx, stream, sink) else { return Ok(Tried::No(None)) };
        s.label = crate::errlog::source(path, subtrack);
        s.expected = Some(from + len);
        s.start = seeker.title.offset_at(0.0);
        s.bd = Some((Box::new(seeker), from, len));
        s.seek(0.0)?;
        if s.codec.starts_with("dts") {
            // The clip may have PCM instead, which is for the decoder.
            let mut pkt = ff::Packet::empty();
            while pkt.read(&mut s.ictx).is_ok() {
                if pkt.stream() == s.stream {
                    if pkt.data().is_some_and(crate::dtssrc::is_lpcm) {
                        return Ok(Tried::No(None));
                    }
                    break;
                }
            }
            s.seek(0.0)?;
        }
        Ok(Tried::Yes(s))
    }

    /// The input comes back, as it was given, when its codec isn't one to pass through.
    fn from_input(ictx: ff::format::context::Input, stream: usize, sink: &[String]) -> Result<Self, (ff::format::context::Input, usize)> {
        let st = ictx.stream(stream).unwrap();
        let par = st.parameters();
        let (rate, profile) = unsafe { ((*par.as_ptr()).sample_rate as u32, (*par.as_ptr()).profile) };
        let name = par.id().name();
        let dts_hd = name == "dts" && profile >= DTS_PROFILE_HD_HRA;
        // (name the sink must advertise, carrier rate, carrier channels)
        let (key, carrier, channels) = match name {
            "ac3" => ("ac3", rate, 2),
            "eac3" => ("eac3", rate * 4, 2),
            "dts" if dts_hd => ("dtshd", if rate % 44100 == 0 { 176400 } else { 192000 }, 8),
            "dts" => ("dts", rate, 2),
            "truehd" => ("truehd", if rate % 44100 == 0 { 176400 } else { 192000 }, 8),
            _ => return Err((ictx, stream)),
        };
        if rate == 0 || !sink.iter().any(|c| c == key) {
            return Err((ictx, stream));
        }
        // DTS-HD's bursts go at four times the carrier rate (eight channels): 768 kHz, or 705.6
        // for the 44.1 kHz family. The muxer works out the burst period from it, and refuses a
        // rate that gives the stream no valid one.
        let dtshd_rate = dts_hd.then_some(carrier * 4);
        let mux = Mux::new(key, dtshd_rate);
        let tb = f64::from(st.time_base());
        let start = crate::decode::start_of(&st);
        Ok(Spdif {
            ictx,
            stream,
            tb,
            start,
            mux,
            dtshd_rate,
            refused: 0,
            pos: 0.0,
            bd: None,
            skip_to: 0.0,
            lead: Lead::default(),
            label: String::new(),
            expected: None,
            ended: false,
            fmt: PcmFormat { rate: carrier, channels, bits: 16, chmap: Vec::new(), spdif: Some(key) },
            codec: key.to_string(),
        })
    }

    /// Raw IEC 61937 bytes (little-endian 16-bit words) for the next complete burst(s).
    pub fn next_bytes(&mut self) -> Result<Option<Vec<u8>>> {
        let mut pkt = ff::Packet::empty();
        loop {
            match pkt.read(&mut self.ictx) {
                Ok(()) => {}
                Err(ff::Error::Eof) => {
                    self.check_end();
                    return Ok(None);
                }
                Err(e) => {
                    let at = crate::track::fmt_time(self.track_pos());
                    crate::errlog::report(&self.label, &format!("reading stopped at {at}: {e}"));
                    return Err(e.into());
                }
            }
            if pkt.stream() != self.stream {
                continue;
            }
            if let Some(pts) = pkt.pts() {
                self.pos = (pts as f64 * self.tb - self.start).max(0.0);
                if let Some((_, from, len)) = &self.bd {
                    // On the playlist's timeline: before the chapter (or the seek target), or
                    // past its end.
                    if self.pos + 0.001 < self.skip_to {
                        if self.codec == "truehd" {
                            self.lead.hold(pkt.data().unwrap_or_default());
                        }
                        continue;
                    }
                    if self.pos >= from + len {
                        return Ok(None);
                    }
                }
            }
            let data = pkt.data().unwrap_or_default();
            let mut before = self.lead.send(data, &mut self.mux);
            match self.mux.write(data) {
                Ok(mut bytes) => {
                    self.refused = 0;
                    if !before.is_empty() {
                        before.append(&mut bytes);
                        bytes = before;
                    }
                    if !bytes.is_empty() {
                        return Ok(Some(bytes));
                    }
                }
                // A damaged packet is passed over; one refused after another means the muxer
                // won't take the stream, which would otherwise play as nothing at all.
                Err(e) => {
                    self.refused += 1;
                    if self.refused >= if self.codec == "truehd" { REFUSED_TRUEHD } else { REFUSED } {
                        let at = crate::track::fmt_time(self.track_pos());
                        crate::errlog::report(&self.label, &format!("passthrough stopped at {at}: {e}"));
                        return Err(anyhow!("passthrough: {e}"));
                    }
                }
            }
        }
    }

    /// Where in the track the stream is.
    fn track_pos(&self) -> f64 {
        (self.pos - self.bd.as_ref().map(|b| b.1).unwrap_or(0.0)).max(0.0)
    }

    /// The data ran out: if more than a second before the track should end, report it.
    fn check_end(&mut self) {
        if std::mem::replace(&mut self.ended, true) {
            return;
        }
        let start = self.bd.as_ref().map(|b| b.1).unwrap_or(0.0);
        if let Some(exp) = self.expected.filter(|e| self.pos + 1.0 < *e) {
            crate::errlog::report(&self.label, &crate::errlog::early_end(self.pos.max(start), exp, start));
        }
    }

    pub fn next(&mut self) -> Result<Option<Chunk>> {
        let pos = self.pos;
        let pos = match &self.bd {
            Some((_, from, _)) => (pos - from).max(0.0),
            None => pos,
        };
        Ok(self.next_bytes()?.map(|b| Chunk {
            data: b.chunks_exact(2).map(|w| (i16::from_le_bytes([w[0], w[1]]) as i32) << 16).collect(),
            pos,
        }))
    }

    pub fn seek(&mut self, secs: f64) -> Result<()> {
        if let Some((bd, from, _)) = &mut self.bd {
            let at = *from + secs;
            self.start = bd.seek(&mut self.ictx, at)?;
            self.skip_to = at;
        } else {
            let ts = ((secs + self.start) * ff::ffi::AV_TIME_BASE as f64) as i64;
            self.ictx.seek(ts, ..ts + 1)?;
        }
        // A fresh muxer drops any half-assembled burst.
        self.mux = Mux::new(&self.codec, self.dtshd_rate);
        self.lead = Lead::default();
        self.refused = 0;
        self.pos = self.bd.as_ref().map(|b| b.1).unwrap_or(0.0) + secs;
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
        let dir = std::env::temp_dir().join(format!("barfoo-spdif-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
            let (mut ictx, _) = open_input(&p.to_string_lossy()).unwrap();
            let mut mux = Mux::new("dtshd", Some(rate));
            let (mut n, mut pkt) = (0, ff::Packet::empty());
            while pkt.read(&mut ictx).is_ok() {
                n += mux.write(pkt.data().unwrap_or_default())?.len();
            }
            Ok(n)
        };
        let (fits, too_fast) = (bursts(705_600), bursts(768_000));
        std::fs::remove_dir_all(&dir).unwrap();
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

    #[test]
    fn hdmi_bursts_match_ffmpeg() {
        crate::decode::init();
        let dir = std::env::temp_dir().join(format!("barfoo-hdmi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (codec, ext, hd) in [("ac3", "ac3", false), ("eac3", "eac3", false),
                                  ("dca", "dts", false), ("dca", "dts", true), ("truehd", "thd", false)] {
            let file = dir.join(format!("noise.{ext}"));
            let made = crate::config::tool("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i",
                "anoisesrc=duration=1.6:sample_rate=48000:seed=61", "-ac", "2", "-c:a", codec, "-strict", "-2", "-y"])
                .arg(&file).status();
            if !made.is_ok_and(|s| s.success()) {
                eprintln!("No {codec} fixture generator available");
                continue;
            }
            let mut reference = crate::config::tool("ffmpeg");
            reference.args(["-v", "error", "-i"]).arg(&file).args(["-c:a", "copy", "-f", "spdif"]);
            if hd { reference.args(["-dtshd_rate", "768000"]); }
            let expected = reference.arg("pipe:1").output().unwrap();
            assert!(expected.status.success() && !expected.stdout.is_empty());
            let (mut input, stream) = open_input(&file.to_string_lossy()).unwrap();
            let name = if hd { "dtshd" } else { input.stream(stream).unwrap().parameters().id().name() };
            let mut mux = Mux::new(name, hd.then_some(768000));
            let mut result = Vec::new();
            for (st, packet) in input.packets() {
                if st.index() == stream { result.extend(mux.write(packet.data().unwrap()).unwrap()); }
            }
            assert_eq!(result.len(), expected.stdout.len(), "{name}");
            let mismatch = result.iter().zip(&expected.stdout).position(|(a, b)| a != b);
            assert_eq!(mismatch, None, "{name}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
