//! What libbluray reads an image through. By itself it asks for 6 KB at a time, and on a share each is a round trip.

use std::ffi::{c_int, c_void};
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

const BLOCK: usize = 2048;
/// What is read at once for less: the disc's directory and its small files lie close together.
const PIECE: usize = 128 << 10;
/// How many of those are kept.
const KEPT: usize = 64;

/// An image, and the pieces of it that were read last.
pub struct Image<F> {
    file: F,
    /// Which piece it is, and what it holds. The one used last is at the end.
    pieces: Vec<(u64, Vec<u8>)>,
}

impl<F: Read + Seek> Image<F> {
    pub fn new(file: F) -> Self {
        Image { file, pieces: Vec::new() }
    }

    /// As much of `to` as there is.
    fn fetch(&mut self, at: u64, to: &mut [u8]) -> usize {
        if self.file.seek(SeekFrom::Start(at)).is_err() {
            return 0;
        }
        crate::vfs::read_most(&mut self.file, to)
    }

    pub fn read(&mut self, at: u64, to: &mut [u8]) -> usize {
        if to.len() >= PIECE {
            return self.fetch(at, to);
        }
        let mut done = 0;
        while done < to.len() {
            let from = at + done as u64;
            let (piece, skip) = (from / PIECE as u64, (from % PIECE as u64) as usize);
            match self.pieces.iter().rposition(|p| p.0 == piece) {
                Some(i) => self.pieces[i..].rotate_left(1),
                None => {
                    let mut data = if self.pieces.len() < KEPT { Vec::new() } else { self.pieces.remove(0).1 };
                    data.resize(PIECE, 0);
                    let got = self.fetch(piece * PIECE as u64, &mut data);
                    data.truncate(got);
                    self.pieces.push((piece, data));
                }
            }
            let held = self.pieces.last().and_then(|p| p.1.get(skip..)).unwrap_or_default();
            let n = held.len().min(to.len() - done);
            if n == 0 {
                // Beyond a bad spot, or the end: only what was asked for, then.
                self.pieces.pop();
                return done + self.fetch(from, &mut to[done..]);
            }
            to[done..done + n].copy_from_slice(&held[..n]);
            done += n;
        }
        done
    }
}

/// For `bd_open_stream`, whose `handle` is a `Mutex<Image<vfs::File>>`: `n` blocks from block `lba` on. Says how many it got.
pub unsafe extern "C" fn read_blocks(handle: *mut c_void, buf: *mut c_void, lba: c_int, n: c_int) -> c_int {
    // SAFETY: the image lives as long as the disc that was opened with it, and libbluray gives room for `n` blocks.
    let (image, to) = unsafe {
        (&*(handle as *const Mutex<Image<crate::vfs::File>>), std::slice::from_raw_parts_mut(buf as *mut u8, n.max(0) as usize * BLOCK))
    };
    let Ok(mut image) = image.lock() else { return 0 };
    (image.read(lba.max(0) as u64 * BLOCK as u64, to) / BLOCK) as c_int
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A file whose bytes at some places can't be read.
    pub struct Scratched {
        pub data: std::io::Cursor<Vec<u8>>,
        pub bad: Vec<std::ops::Range<u64>>,
        pub reads: usize,
    }

    impl Read for Scratched {
        fn read(&mut self, to: &mut [u8]) -> std::io::Result<usize> {
            self.reads += 1;
            let at = self.data.position();
            let good = self.bad.iter().filter(|b| b.end > at).map(|b| b.start.saturating_sub(at)).min().unwrap_or(u64::MAX);
            if good == 0 && !to.is_empty() {
                return Err(std::io::Error::other("a scratch"));
            }
            let n = (to.len() as u64).min(good) as usize;
            self.data.read(&mut to[..n])
        }
    }

    impl Seek for Scratched {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.data.seek(to)
        }
    }

    #[test]
    fn pieces_are_the_image() {
        let data: Vec<u8> = (0..3 * PIECE + 5000).map(|i| (i * 7919 >> 8) as u8).collect();
        let bad = vec![(PIECE as u64 + 4096)..(PIECE as u64 + 6144)];
        let mut image = Image::new(Scratched { data: std::io::Cursor::new(data.clone()), bad: bad.clone(), reads: 0 });
        let mut to = vec![0; 2 * PIECE];
        for (at, n) in [(0, 2048), (2048, 6144), (PIECE - 100, 200), (PIECE + 6144, 2048), (2 * PIECE, 100), (3 * PIECE + 4000, 6000), (3 * PIECE - 7, 50), (5 * PIECE, 10)] {
            let got = image.read(at as u64, &mut to[..n]);
            assert_eq!(got, n.min(data.len().saturating_sub(at)), "{at}");
            assert!(to[..got] == data[at.min(data.len())..][..got], "{at}");
        }
        // Up to the bad spot, and nothing of it.
        assert_eq!(image.read(PIECE as u64 + 2048, &mut to[..4096]), 2048);
        assert_eq!(image.read(PIECE as u64 + 4096, &mut to[..2048]), 0);
        // What is asked for again is there.
        let before = image.file.reads;
        for at in (0..PIECE).step_by(6144) {
            image.read(at as u64, &mut to[..2048]);
        }
        assert_eq!(image.file.reads, before);
        assert_eq!(image.read(0, &mut to), 2 * PIECE - (PIECE - 4096));
    }
}
