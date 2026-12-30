//! IEC 61937 over little-endian 16-bit HDMI words. Based on the packet
//! formats and MAT timing in FFmpeg 9.1 libavformat/spdifenc.c (COPYING.DTS).
use anyhow::{bail, ensure, Result};

pub(super) enum Mux {
    Ac3,
    Eac3 { frames: usize, data: Vec<u8> },
    Dts { hd_rate: Option<u32>, core_only: usize },
    TrueHd(Mat),
}

impl Mux {
    pub fn new(codec: &str, hd_rate: Option<u32>) -> Self {
        match codec {
            "ac3" => Self::Ac3,
            "eac3" => Self::Eac3 { frames: 0, data: Vec::new() },
            "dts" | "dtshd" => Self::Dts { hd_rate, core_only: 0 },
            "truehd" => Self::TrueHd(Mat::default()),
            _ => unreachable!(),
        }
    }

    pub fn write(&mut self, packet: &[u8]) -> Result<Vec<u8>> {
        match self {
            Self::Ac3 => {
                ensure!(packet.starts_with(&[11, 119]) && (6..=6136).contains(&packet.len()), "invalid AC-3 header");
                burst(1 | u16::from(packet[5] & 7) << 8, packet.len().next_multiple_of(2) * 8, 6144, packet, false)
            }
            Self::Eac3 { frames, data } => {
                if !packet.starts_with(&[11, 119]) || packet.len() < 6 || packet.len() > 24568 - data.len() {
                    *frames = 0;
                    data.clear();
                    bail!("invalid E-AC-3 burst");
                }
                // Six blocks per burst. Half-rate frames always have six.
                let repeat = if packet[5] >> 3 > 10 && packet[4] >> 6 != 3 {
                    [6, 3, 2, 1][usize::from(packet[4] >> 4 & 3)]
                } else { 1 };
                data.extend_from_slice(packet);
                *frames += 1;
                if *frames < repeat { return Ok(Vec::new()); }
                *frames = 0;
                let ready = burst(0x15, data.len(), 24576, data, false);
                data.clear();
                ready
            }
            Self::Dts { hd_rate, core_only } => dts(packet, *hd_rate, core_only),
            Self::TrueHd(mat) => mat.push(packet),
        }
    }

    /// Nothing more follows: the bursts that are left, the last filled up with nothing. Of AC-3 and DTS
    /// each packet has its own.
    pub fn finish(&mut self) -> Vec<u8> {
        match self {
            Self::TrueHd(mat) => mat.finish(),
            Self::Eac3 { frames, data } if *frames > 0 => {
                *frames = 0;
                burst(0x15, data.len(), 24576, &std::mem::take(data), false).unwrap_or_default()
            }
            _ => Vec::new(),
        }
    }
}

// The length word counts bits for AC-3 and core DTS, bytes for the HD formats.
fn burst(kind: u16, length: usize, size: usize, payload: &[u8], little: bool) -> Result<Vec<u8>> {
    let preamble = payload.len() != size;
    let start = if preamble { 8 } else { 0 };
    ensure!(payload.len() <= size - start, "bitrate too high for HDMI burst");
    let mut out = vec![0; size];
    if preamble {
        for (word, v) in out[..8].chunks_exact_mut(2).zip([0xf872, 0x4e1f, kind, length.try_into()?]) {
            word.copy_from_slice(&v.to_le_bytes());
        }
    }
    let (pairs, odd) = payload.as_chunks::<2>();
    for (dst, pair) in out[start..].chunks_exact_mut(2).zip(pairs) {
        dst.copy_from_slice(&if little { *pair } else { [pair[1], pair[0]] });
    }
    if let [last] = odd { out[start + payload.len()] = *last; }
    Ok(out)
}

fn dts(data: &[u8], hd: Option<u32>, core_only: &mut usize) -> Result<Vec<u8>> {
    ensure!(data.len() >= 9, "short DTS header");
    let sync = u32::from_be_bytes(data[..4].try_into()?);
    let (n, little) = match sync {
        0x7ffe8001 => (u16::from_be_bytes([data[4], data[5]]) >> 2, false),
        0xfe7f0180 => (u16::from_le_bytes([data[4], data[5]]) >> 2, true),
        0x1fffe800 => (u16::from((data[5] & 7) << 4 | (data[6] & 63) >> 2), false),
        0xff1f00e8 => (u16::from((data[4] & 7) << 4 | (data[7] & 63) >> 2), true),
        _ => bail!("missing DTS core"),
    };
    let samples = (usize::from(n & 127) + 1) * 32;
    let core = if sync == 0x7ffe8001 {
        1 + ((usize::from(data[5] & 3) << 12) | (usize::from(data[6]) << 4) | usize::from(data[7] >> 4))
    } else { data.len() };
    ensure!((9..=data.len()).contains(&core), "invalid DTS core length");
    if let Some(rate) = hd {
        ensure!(sync == 0x7ffe8001, "unsupported DTS-HD core");
        let hz = [0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 96000, 192000]
            [usize::from(data[8] >> 2 & 15)];
        ensure!(hz != 0, "unknown DTS core rate");
        let period = rate as usize * samples / hz;
        ensure!(period.is_power_of_two() && (512..=16384).contains(&period), "unsupported DTS-HD burst period");
        let kind = 0x11 | ((period.ilog2() - 9) as u16) << 8;
        // If the extension overflows the carrier, transmit core only for a minute.
        if data.len() > period * 4 - 20 { *core_only = hz * 60 / samples; }
        let packet = if *core_only > 0 { *core_only -= 1; &data[..core] } else { data };
        let mut body = vec![1, 0, 0, 0, 0, 0, 0, 0, 254, 254];
        body.extend(u16::try_from(packet.len())?.to_be_bytes());
        body.extend(packet);
        return burst(kind, (body.len() + 8).next_multiple_of(16) - 8, period * 4, &body, false);
    }
    let kind = match samples { 512 => 11, 1024 => 12, 2048 => 13, _ => bail!("unsupported DTS frame size") };
    let length = if core < data.len() { core } else { core.next_multiple_of(2) };
    burst(kind, length * 8, samples * 4, &data[..core], little)
}

// Dolby MAT carries 24 nominal access units in each 61,440-byte burst.
// The three markers and the gap between bursts count towards their spacing.
const START: &[u8] = &[7, 0x9e, 0, 3, 0x84, 1, 1, 1, 0x80, 0, 0x56, 0xa5, 0x3b, 0xf4, 0x81, 0x83, 0x49, 0x80, 0x77, 0xe0];
const MIDDLE: &[u8] = &[0xc3, 0xc1, 0x42, 0x49, 0x3b, 0xfa, 0x82, 0x83, 0x49, 0x80, 0x77, 0xe0];
const END: &[u8] = &[0xc3, 0xc2, 0xc0, 0xc4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x97, 0x11];

#[derive(Default)]
pub(super) struct Mat {
    data: Vec<u8>,
    ready: std::collections::VecDeque<Vec<u8>>,
    samples: u16,
    previous: u16,
    size: i32,
    output: Option<u16>,
    delta: i16,
}

/// Whether a TrueHD unit has a major sync, where alone a decoder can begin.
pub(super) fn has_sync(packet: &[u8]) -> bool {
    packet.get(4..7) == Some(&[0xf8, 0x72, 0x6f])
}

// The first substream may start with a restart header giving an explicit
// output timestamp. Skip variable-length major sync and substream headers.
fn restart(sync: &[u8]) -> Option<u16> {
    let streams = sync.get(16)? >> 4;
    if streams == 0 { return None; }
    let mut pos = 28;
    if sync[3] == 0xba && sync.get(25)? & 1 != 0 {
        pos += 2 + 2 * usize::from(sync.get(26)? >> 4);
    }
    for _ in 0..streams { pos += if sync.get(pos)? & 128 == 0 { 2 } else { 4 }; }
    let word = u16::from_be_bytes(sync.get(pos..pos+2)?.try_into().ok()?);
    if word & 0xfffe != 0xf1ea { return None; }
    Some(u16::from_be_bytes(sync.get(pos+2..pos+4)?.try_into().ok()?))
}

impl Mat {
    fn finish(&mut self) -> Vec<u8> {
        let mut mat = std::mem::take(self);
        let mut out: Vec<u8> = mat.ready.drain(..).flatten().collect();
        // Only the marks: without a unit there is nothing to hear.
        if mat.data.len() > START.len() {
            if mat.data.len() < 30708 {
                mat.data.resize(30708, 0);
            }
            if mat.data.len() == 30708 {
                mat.data.extend(MIDDLE);
            }
            mat.data.resize(61408, 0);
            mat.data.extend(END);
            out.extend(burst(0x16, 61424, 61440, &mat.data, false).unwrap_or_default());
        }
        out
    }

    fn push(&mut self, mut packet: &[u8]) -> Result<Vec<u8>> {
        ensure!((10..=8190).contains(&packet.len()), "invalid TrueHD unit size");
        let input = u16::from_be_bytes([packet[2], packet[3]]);
        let sync = &packet[4..];
        let restart = if has_sync(packet) {
            let rate = match sync[3] { 0xba => sync[4], 0xbb => sync[5], _ => bail!("unknown TrueHD sync") };
            self.samples = 40 << (rate >> 4 & 3);
            restart(sync)
        } else { None };
        ensure!(self.samples != 0, "waiting for TrueHD major sync");
        let expected = self.output.map(|t| t.wrapping_add(self.samples));
        self.output = restart.or(expected);
        let mut pad = if self.size == 0 { 0 } else {
            i32::from(input.wrapping_sub(self.previous)) * 2560 / i32::from(self.samples) - self.size
        };
        if let Some(t) = self.output {
            let delta = t.wrapping_sub(self.samples).wrapping_sub(input) as i16;
            if expected.is_some_and(|old| old != t) {
                pad = 2560 - self.size + (i32::from(self.delta) - i32::from(delta)) * (2560 / i32::from(self.samples));
            }
            self.delta = delta;
        }
        let mut pad = if (0..=122848).contains(&pad) { pad as usize } else { 0 };
        self.previous = input;
        self.size = packet.len() as i32;
        loop {
            let pos = self.data.len();
            let marker = match pos { 0 => START, 30708 => MIDDLE, 61408 => END, _ => &[] };
            if !marker.is_empty() {
                self.data.extend(marker);
                let mut cost = marker.len();
                if pos == 61408 {
                    if self.ready.len() >= 5 {
                        *self = Self::default();
                        bail!("TrueHD timing overflow");
                    }
                    self.ready.push_back(burst(0x16, 61424, 61440, &self.data, false)?);
                    self.data.clear();
                    cost += 16;
                }
                self.size += cost.saturating_sub(pad) as i32;
                pad = pad.saturating_sub(cost);
                continue;
            }
            let room = if pos < 30708 { 30708 - pos } else { 61408 - pos };
            if pad > 0 {
                let n = room.min(pad);
                self.data.resize(pos + n, 0);
                pad -= n;
            } else if !packet.is_empty() {
                let n = room.min(packet.len());
                self.data.extend_from_slice(&packet[..n]);
                packet = &packet[n..];
            } else { break; }
        }
        Ok(self.ready.pop_front().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a burst has after its preamble, in the order of the packets.
    fn payload(burst: &[u8], from: usize) -> Vec<u8> {
        burst[from..].chunks_exact(2).flat_map(|w| [w[1], w[0]]).collect()
    }

    /// All units of a TrueHD stream leave, wherever it ends, and the bursts before the last don't change.
    #[test]
    fn truehd_ends_with_its_last_unit() {
        // Only the headers count: a unit's time, and a sync in the first.
        let units: Vec<Vec<u8>> = (0..1205u16).map(|i| {
            let mut unit: Vec<u8> = (0..400u32).map(|k| (i as u32 * 31 + k * 7) as u8 | 1).collect();
            unit[2..4].copy_from_slice(&i.wrapping_mul(40).to_be_bytes());
            unit[4..9].copy_from_slice(if i == 0 { &[0xf8, 0x72, 0x6f, 0xba, 0] } else { &[1; 5] });
            unit
        }).collect();
        for n in [0, 1, 11, 12, 13, 23, 24, 25, 48, 1205] {
            let mut mux = Mux::new("truehd", None);
            let sent: Vec<u8> = units[..n].iter().flat_map(|u| mux.write(u).unwrap()).collect();
            let last = mux.finish();
            assert_eq!((sent.len() + last.len(), last.len() % 61440), (n.div_ceil(24) * 61440, 0), "{n} units");
            assert!(mux.finish().is_empty());
            let mut left: Vec<u8> = Vec::new();
            for burst in [sent, last].concat().chunks_exact(61440) {
                assert_eq!(burst[..8], [0x72, 0xf8, 0x1f, 0x4e, 0x16, 0, 0xf0, 0xef]);
                let data = payload(burst, 8);
                assert!(data.starts_with(START) && data[30708..].starts_with(MIDDLE) && data[61408..].starts_with(END));
                left.extend([&data[START.len()..30708], &data[30708 + MIDDLE.len()..61408]].concat());
            }
            // Each unit begins at its time.
            let mut at = 0;
            for (i, unit) in units[..n].iter().enumerate() {
                let found = left[at..].windows(unit.len()).position(|w| w == unit);
                at += found.unwrap_or_else(|| panic!("unit {i} of {n} is missing")) + unit.len();
            }
        }
    }

    /// Frames of E-AC-3 with fewer than six blocks go out together, also the last ones, which may be too few.
    #[test]
    fn eac3_ends_with_its_last_frame() {
        // Two blocks a frame: three for a burst.
        let frame = |i: u8| [vec![11, 119, 0, 0x7f, 0x14, 0x80, i], vec![i; 121]].concat();
        for n in 1..8u8 {
            let mut mux = Mux::new("eac3", None);
            let mut all: Vec<u8> = (0..n).flat_map(|i| mux.write(&frame(i)).unwrap()).collect();
            all.extend(mux.finish());
            assert!(mux.finish().is_empty());
            assert_eq!(all.len(), n.div_ceil(3) as usize * 24576);
            let got: Vec<u8> = all.chunks_exact(24576).flat_map(|b| payload(&b[..8 + u16::from_le_bytes([b[6], b[7]]) as usize], 8)).collect();
            assert!(got == (0..n).flat_map(frame).collect::<Vec<_>>(), "{n} frames");
        }
    }
}
