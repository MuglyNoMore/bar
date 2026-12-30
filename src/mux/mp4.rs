//! AAC in MP4, as iTunes writes it (ISO 14496-12 and 14496-14). An edit list says what isn't heard of the first and the last
//! frame, and iTunes' own tag for players that don't look at that.

use super::{Begin, Out};
use anyhow::{ensure, Result};
use std::io::SeekFrom;

pub struct Writer<W> {
    to: W,
    rate: u32,
    channels: u16,
    frame: u32,
    priming: u32,
    config: Vec<u8>,
    encoder: String,
    tags: Vec<(String, String)>,
    pictures: Vec<crate::demux::Picture>,
    /// Where `mdat` begins, with an empty atom of 8 bytes in front, for a length of 64 bits.
    media: u64,
    at: u64,
    sizes: Vec<u32>,
    /// Frames in a chunk, about half a second, and where the chunks begin.
    each: usize,
    chunks: Vec<u64>,
}

/// An atom with what `fill` puts into it.
fn atom(to: &mut Vec<u8>, kind: &[u8; 4], fill: impl FnOnce(&mut Vec<u8>)) {
    let at = to.len();
    to.extend([0; 4]);
    to.extend(kind);
    fill(to);
    let len = (to.len() - at) as u32;
    to[at..at + 4].copy_from_slice(&len.to_be_bytes());
}

fn words(to: &mut Vec<u8>, words: &[u32]) {
    to.extend(words.iter().flat_map(|w| w.to_be_bytes()));
}

/// A descriptor of 14496-1, whose length iTunes writes in four bytes.
fn descriptor(to: &mut Vec<u8>, tag: u8, contents: &[u8]) {
    let n = contents.len();
    to.extend([tag, 0x80 | (n >> 21) as u8, 0x80 | (n >> 14) as u8, 0x80 | (n >> 7) as u8, n as u8 & 0x7f]);
    to.extend(contents);
}

/// Of `mvhd` and `tkhd`: nothing is turned.
const MATRIX: [u32; 9] = [0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000];

impl<W: Out> Writer<W> {
    pub fn new(mut to: W, b: &Begin) -> Result<Self> {
        ensure!(b.rate > 0 && b.frame > 0, "no rate, or frames of no length");
        let mut head = Vec::new();
        atom(&mut head, b"ftyp", |d| d.extend(b"M4A \0\0\x02\0M4A isomiso2"));
        atom(&mut head, b"free", |_| {});
        let start = to.stream_position()?;
        let media = start + head.len() as u64;
        atom(&mut head, b"mdat", |_| {});
        to.write_all(&head)?;
        Ok(Writer {
            to, rate: b.rate, channels: b.channels, frame: b.frame, priming: b.priming, config: b.config.to_vec(), encoder: b.encoder.into(), tags: b.tags.to_vec(), pictures: b.pictures.to_vec(),
            media, at: start + head.len() as u64, sizes: Vec::new(), each: (b.rate / 2 / b.frame).max(1) as usize, chunks: Vec::new(),
        })
    }

    /// One frame, as the encoder gives it.
    pub fn write(&mut self, frame: &[u8]) -> Result<()> {
        if self.sizes.len() % self.each == 0 {
            self.chunks.push(self.at);
        }
        self.sizes.push(frame.len() as u32);
        self.at += frame.len() as u64;
        self.to.write_all(frame)?;
        Ok(())
    }

    /// `samples` of each channel were given to the encoder. Fills in what is only known now, and gives the file back.
    pub fn finish(mut self, samples: u64) -> Result<W> {
        let movie = self.movie(samples)?;
        self.to.write_all(&movie)?;
        let end = self.to.stream_position()?;
        let len = self.at - self.media;
        match u32::try_from(len) {
            Ok(len) => {
                self.to.seek(SeekFrom::Start(self.media))?;
                self.to.write_all(&len.to_be_bytes())?;
            }
            Err(_) => {
                // Over the empty atom in front.
                self.to.seek(SeekFrom::Start(self.media - 8))?;
                self.to.write_all(&[0, 0, 0, 1, b'm', b'd', b'a', b't'])?;
                self.to.write_all(&(len + 8).to_be_bytes())?;
            }
        }
        self.to.seek(SeekFrom::Start(end))?;
        Ok(self.to)
    }

    fn movie(&self, samples: u64) -> Result<Vec<u8>> {
        let count = self.sizes.len() as u32;
        let all = u64::from(count) * u64::from(self.frame);
        let heard = samples.min(all.saturating_sub(self.priming.into()));
        let padding = all.saturating_sub(u64::from(self.priming) + heard);
        let smpb = format!(" 00000000 {:08X} {padding:08X} {heard:016X}{}", self.priming, " 00000000".repeat(8));
        let ilst = crate::tags::new_ilst(&self.tags, &self.pictures, &self.encoder, &smpb)?;
        // Times have 64 bits where 32 are too few: after half a day.
        let wide = all > u64::from(u32::MAX);
        let version = u32::from(wide) << 24;
        let time = |d: &mut Vec<u8>, t: u64| if wide { d.extend(t.to_be_bytes()) } else { words(d, &[t as u32]) };
        let mut to = Vec::with_capacity(self.sizes.len() * 4 + ilst.len() + 4096);
        atom(&mut to, b"moov", |d| {
            atom(d, b"mvhd", |d| {
                words(d, &[version]);
                (time(d, 0), time(d, 0));
                // The rate is the movie's clock, too: so the edit's length is exact.
                words(d, &[self.rate]);
                time(d, heard);
                words(d, &[0x1_0000, 0x100_0000, 0, 0]);
                words(d, &MATRIX);
                words(d, &[0, 0, 0, 0, 0, 0, 2]);
            });
            atom(d, b"trak", |d| {
                atom(d, b"tkhd", |d| {
                    // Enabled, and part of the movie.
                    words(d, &[version | 3]);
                    (time(d, 0), time(d, 0));
                    words(d, &[1, 0]);
                    time(d, heard);
                    words(d, &[0, 0, 0, 0x100_0000]);
                    words(d, &MATRIX);
                    words(d, &[0, 0]);
                });
                atom(d, b"edts", |d| {
                    atom(d, b"elst", |d| {
                        words(d, &[version, 1]);
                        time(d, heard);
                        time(d, self.priming.into());
                        words(d, &[0x1_0000]);
                    });
                });
                atom(d, b"mdia", |d| {
                    atom(d, b"mdhd", |d| {
                        words(d, &[version]);
                        (time(d, 0), time(d, 0));
                        words(d, &[self.rate]);
                        time(d, all);
                        // "und": no language.
                        words(d, &[0x55c4_0000]);
                    });
                    atom(d, b"hdlr", |d| {
                        words(d, &[0, 0]);
                        d.extend(b"soun");
                        words(d, &[0, 0, 0]);
                        d.extend(b"SoundHandler\0");
                    });
                    atom(d, b"minf", |d| {
                        atom(d, b"smhd", |d| words(d, &[0, 0]));
                        atom(d, b"dinf", |d| {
                            atom(d, b"dref", |d| {
                                words(d, &[0, 1]);
                                // In this file.
                                atom(d, b"url ", |d| words(d, &[1]));
                            });
                        });
                        atom(d, b"stbl", |d| self.table(d, count));
                    });
                });
            });
            atom(d, b"udta", |d| {
                atom(d, b"meta", |d| {
                    words(d, &[0]);
                    atom(d, b"hdlr", |d| {
                        words(d, &[0, 0]);
                        d.extend(b"mdirappl");
                        d.extend([0; 9]);
                    });
                    d.extend(&ilst);
                });
            });
        });
        Ok(to)
    }

    fn table(&self, d: &mut Vec<u8>, count: u32) {
        atom(d, b"stsd", |d| {
            words(d, &[0, 1]);
            atom(d, b"mp4a", |d| {
                words(d, &[0, 1, 0, 0, u32::from(self.channels) << 16 | 16, 0]);
                // Sixteen bits are all there are for the rate.
                words(d, &[u16::try_from(self.rate).map_or(0, |r| u32::from(r) << 16)]);
                atom(d, b"esds", |d| {
                    words(d, &[0]);
                    let (largest, highest, mean) = self.rates();
                    let mut decoder = vec![0x40, 0x15, (largest >> 16) as u8, (largest >> 8) as u8, largest as u8];
                    words(&mut decoder, &[highest, mean]);
                    descriptor(&mut decoder, 5, &self.config);
                    let mut stream = vec![0, 1, 0];
                    descriptor(&mut stream, 4, &decoder);
                    descriptor(&mut stream, 6, &[2]);
                    descriptor(d, 3, &stream);
                });
            });
        });
        // Of nothing the tables are empty.
        let any = u32::from(count > 0);
        atom(d, b"stts", |d| words(d, &[0, any, count, self.frame][..if count > 0 { 4 } else { 2 }]));
        atom(d, b"stsc", |d| {
            let (each, last) = (self.each as u32, count % self.each as u32);
            let chunks = self.chunks.len() as u32;
            if count == 0 {
                words(d, &[0, 0]);
            } else if last == 0 || chunks < 2 {
                words(d, &[0, 1, 1, if last == 0 { each } else { last }, 1]);
            } else {
                words(d, &[0, 2, 1, each, 1, chunks, last, 1]);
            }
        });
        atom(d, b"stsz", |d| {
            words(d, &[0, 0, count]);
            words(d, &self.sizes);
        });
        if self.chunks.last().is_some_and(|c| *c > u64::from(u32::MAX)) {
            atom(d, b"co64", |d| {
                words(d, &[0, self.chunks.len() as u32]);
                d.extend(self.chunks.iter().flat_map(|c| c.to_be_bytes()));
            });
        } else {
            atom(d, b"stco", |d| {
                words(d, &[0, self.chunks.len() as u32]);
                d.extend(self.chunks.iter().flat_map(|c| (*c as u32).to_be_bytes()));
            });
        }
        // A decoder that begins anywhere needs the frame before.
        atom(d, b"sgpd", |d| {
            words(d, &[0x100_0000]);
            d.extend(b"roll");
            words(d, &[2, 1]);
            d.extend([0xff, 0xff]);
        });
        atom(d, b"sbgp", |d| {
            words(d, &[0]);
            d.extend(b"roll");
            words(d, &[any, count, 1][..if count > 0 { 3 } else { 1 }]);
        });
    }

    /// The largest frame, and the bits a second: the most in any one second, and on the whole.
    fn rates(&self) -> (u32, u32, u32) {
        let second = (self.rate / self.frame).max(1) as usize;
        let (mut now, mut most, mut total) = (0u64, 0, 0u64);
        for (n, size) in self.sizes.iter().enumerate() {
            now += u64::from(*size);
            total += u64::from(*size);
            if n >= second {
                now -= u64::from(self.sizes[n - second]);
            }
            most = most.max(now);
        }
        let frames = |bytes: u64, n: usize| (bytes as f64 * 8.0 * f64::from(self.rate) / (n.max(1) as f64 * f64::from(self.frame))).round() as u32;
        (self.sizes.iter().copied().max().unwrap_or(0), frames(most, second.min(self.sizes.len())), frames(total, self.sizes.len()))
    }
}
