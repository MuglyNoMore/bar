//! PCM as Blu-rays store it: packets with a header of four bytes.

use crate::dvd::Lpcm;
use crate::fit::Kind;

/// A Blu-ray's PCM packet: what it holds, and its samples, a frame's channels in the order they are
/// stored in. With an odd number of channels a silent one follows. None if it isn't one.
pub fn read(packet: &[u8]) -> Option<(Kind, &'static [usize], &[u8])> {
    let (head, samples) = packet.split_at_checked(4)?;
    if u16::from_be_bytes([head[0], head[1]]) as usize != samples.len() || samples.is_empty() {
        return None;
    }
    // FFmpeg's ids in the output's order, and which of them each stored channel is.
    let (chmap, order): (&[i32], &'static [usize]) = match head[2] >> 4 {
        1 => (&[2], &[0]),
        3 => (&[0, 1], &[0, 1]),
        4 => (&[0, 1, 2], &[0, 1, 2]),
        5 => (&[0, 1, 8], &[0, 1, 2]),
        6 => (&[0, 1, 2, 8], &[0, 1, 2, 3]),
        7 => (&[0, 1, 9, 10], &[0, 1, 2, 3]),
        8 => (&[0, 1, 2, 9, 10], &[0, 1, 2, 3, 4]),
        9 => (&[0, 1, 2, 3, 9, 10], &[0, 1, 2, 4, 5, 3]),
        10 => (&[0, 1, 2, 4, 5, 9, 10], &[0, 1, 2, 5, 3, 4, 6]),
        11 => (&[0, 1, 2, 3, 4, 5, 9, 10], &[0, 1, 2, 6, 4, 5, 7, 3]),
        _ => return None,
    };
    let rate = match head[2] & 15 {
        1 => 48_000,
        4 => 96_000,
        5 => 192_000,
        _ => return None,
    };
    let bits = match head[3] >> 6 {
        1 => 16,
        2 => 20,
        3 => 24,
        _ => return None,
    };
    let frame = chmap.len().next_multiple_of(2) * if bits == 16 { 2 } else { 3 };
    (samples.len() % frame == 0).then(|| (Kind { rate, bits, chmap: chmap.to_vec() }, order, samples))
}

/// How many samples of each channel these are.
pub fn frames(kind: &Kind, samples: &[u8]) -> usize {
    samples.len() / kind.chmap.len().next_multiple_of(2) / if kind.bits == 16 { 2 } else { 3 }
}

/// What unpacks such packets, of which most have the same form as the one before.
#[derive(Default)]
pub struct Unpacker(Option<([u8; 2], Lpcm)>);

impl Unpacker {
    /// Add a packet's samples to `out`, left-justified. Says what it holds; None if it isn't one.
    pub fn unpack(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Option<Kind> {
        let (kind, order, samples) = read(packet)?;
        let form = [packet[2], packet[3]];
        if self.0.as_ref().is_none_or(|u| u.0 != form) {
            self.0 = Some((form, Lpcm::whole(kind.bits, kind.chmap.len().next_multiple_of(2), order)));
        }
        self.0.as_ref()?.1.unpack(samples, out);
        Some(kind)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Blu-ray PCM packets of `frames` frames; `at` says what is stored, by frame and place in it.
    pub fn packet(assignment: u8, rate: u8, bits: u8, places: usize, frames: usize, at: impl Fn(usize, usize) -> i32) -> Vec<u8> {
        let width = if bits == 1 { 2 } else { 3 };
        let mut p = ((frames * places * width) as u16).to_be_bytes().to_vec();
        p.extend([assignment << 4 | rate, bits << 6]);
        for f in 0..frames {
            (0..places).for_each(|c| p.extend(&at(f, c).to_be_bytes()[..width]));
        }
        p
    }

    /// All layouts and depths, in packets long and short, as one sample after the other gives them.
    #[test]
    fn packets_of_all_forms() {
        let mut all = Unpacker::default();
        for frames in [1, 2, 3, 5, 40, 240, 243] {
            for assignment in 0..16 {
                for bits in 1..4 {
                    let places = [0, 2, 0, 2, 4, 4, 4, 4, 6, 6, 8, 8, 0, 0, 0, 0][assignment as usize];
                    let mut x = 1u32;
                    let noise = (0..frames * 8).map(|_| { x = x.wrapping_mul(1664525).wrapping_add(1013904223); x as i32 }).collect::<Vec<_>>();
                    let p = packet(assignment, 1, bits, places.max(1), frames, |f, c| noise[f * 8 + c]);
                    let mut out = vec![7];
                    let kind = all.unpack(&p, &mut out);
                    assert_eq!(kind.is_some(), places > 0, "{assignment}");
                    let Some((kind, order, samples)) = read(&p) else { continue };
                    let (ch, width) = (kind.chmap.len(), if kind.bits == 16 { 2 } else { 3 });
                    let mut want = vec![0; frames * ch];
                    for (to, from) in want.chunks_exact_mut(ch).zip(samples.chunks_exact(places * width)) {
                        for (&c, v) in order.iter().zip(from.chunks_exact(width)) {
                            to[c] = i32::from_be_bytes([v[0], v[1], if width == 3 { v[2] } else { 0 }, 0]);
                        }
                    }
                    assert!(out[0] == 7 && out[1..] == want, "{assignment}, {bits}, {frames}");
                }
            }
        }
    }

    #[test]
    fn pcm_channels_go_where_they_belong() {
        let value = |f: usize, c: usize| ((f as i32 + 1) << 20) + ((c as i32 + 1) << 16);
        // How many places a frame has, and the place each channel comes from.
        let layouts: [(u8, usize, &[usize]); 5] =
            [(1, 2, &[0]), (3, 2, &[0, 1]), (8, 6, &[0, 1, 2, 3, 4]), (9, 6, &[0, 1, 2, 5, 3, 4]), (11, 8, &[0, 1, 2, 7, 4, 5, 3, 6])];
        for (assignment, places, from) in layouts {
            for bits in [1, 3] {
                let p = packet(assignment, 4, bits, places, 5, value);
                let mut out = Vec::new();
                let kind = Unpacker::default().unpack(&p, &mut out).unwrap();
                assert_eq!((kind.rate, kind.bits, kind.chmap.len()), (96_000, if bits == 1 { 16 } else { 24 }, from.len()));
                let want: Vec<i32> = (0..5).flat_map(|f| from.iter().map(move |c| value(f, *c))).collect();
                assert_eq!(out, want, "{assignment}");
                assert!(read(&p[..p.len() - 1]).is_none());
            }
        }
        assert!(crate::dts::made::for_a_file(1, 3).iter().all(|p| read(p).is_none()));
        assert!(read(&[]).is_none() && read(&[0, 0, 0x34, 0xc0]).is_none());
    }
}
