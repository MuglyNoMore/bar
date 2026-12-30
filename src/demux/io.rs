//! What the containers are read with: numbers, runs of bytes and places in a file, buffered.

use anyhow::{bail, Context, Result};
use std::io::{Error, ErrorKind, Read, Seek, SeekFrom};

/// What a container is in: a file, here or on a share, or a Blu-ray playlist.
pub trait Io: Read + Seek + Send {}
impl<T: Read + Seek + Send> Io for T {}

const BUFFER: usize = 64 << 10;

pub struct Reader {
    io: Box<dyn Io>,
    buf: Vec<u8>,
    /// What of `buf` is still to come, and where in the file the byte after it is.
    from: usize,
    to: usize,
    next: u64,
    /// `buf`, `to` and `next` from before the last long way. Most files are looked at by turns at their start and their end.
    before: (Vec<u8>, usize, u64),
    len: u64,
}

/// Did reading fail only because the file ends? Any other failure is the disk's or the server's.
pub fn cut_off(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<Error>().is_some_and(|e| e.kind() == ErrorKind::UnexpectedEof))
}

macro_rules! numbers {
    ($($name:ident $be:ident $le:ident $n:literal $t:ty,)*) => {$(
        pub fn $be(&mut self) -> Result<$t> {
            Ok(self.array::<$n>()?.iter().fold(0, |v, b| v << 7 << 1 | <$t>::from(*b)))
        }
        pub fn $le(&mut self) -> Result<$t> {
            Ok(self.array::<$n>()?.iter().rev().fold(0, |v, b| v << 7 << 1 | <$t>::from(*b)))
        }
    )*};
}

impl Reader {
    pub fn open(path: &str) -> Result<Self> {
        Self::new(crate::vfs::File::open(path).with_context(|| format!("open {path}"))?)
    }

    pub fn new(mut io: impl Io + 'static) -> Result<Self> {
        let len = io.seek(SeekFrom::End(0))?;
        io.seek(SeekFrom::Start(0))?;
        Ok(Reader { io: Box::new(io), buf: vec![0; BUFFER], from: 0, to: 0, next: 0, before: (Vec::new(), 0, 0), len })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn at(&self) -> u64 {
        self.next - (self.to - self.from) as u64
    }

    pub fn left(&self) -> u64 {
        self.len.saturating_sub(self.at())
    }

    /// Past the end is allowed: nothing can be read there.
    pub fn seek(&mut self, to: u64) -> Result<()> {
        let begin = self.next - self.to as u64;
        if (begin..=self.next).contains(&to) {
            self.from = (to - begin) as usize;
            return Ok(());
        }
        let (buf, end, next) = &mut self.before;
        std::mem::swap(&mut self.buf, buf);
        std::mem::swap(&mut self.to, end);
        std::mem::swap(&mut self.next, next);
        let begin = self.next - self.to as u64;
        // Going on there must begin where that ended.
        if (begin..self.next).contains(&to) && self.io.seek(SeekFrom::Start(self.next))? == self.next {
            self.from = (to - begin) as usize;
        } else {
            self.buf.resize(BUFFER, 0);
            (self.from, self.to) = (0, 0);
            self.next = self.io.seek(SeekFrom::Start(to))?;
        }
        Ok(())
    }

    pub fn skip(&mut self, n: u64) -> Result<()> {
        self.seek(self.at().saturating_add(n))
    }

    /// Always asks the source, which may go to a place before `to`, as a Blu-ray does. Says where it is.
    pub fn jump(&mut self, to: u64) -> Result<u64> {
        (self.from, self.to, self.before.1) = (0, 0, 0);
        self.next = self.io.seek(SeekFrom::Start(to))?;
        Ok(self.next)
    }

    fn read_io(io: &mut dyn Io, to: &mut [u8]) -> Result<usize> {
        loop {
            match io.read(to) {
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                r => return Ok(r?),
            }
        }
    }

    /// What was read already of what comes next.
    pub fn held(&self) -> &[u8] {
        &self.buf[self.from..self.to]
    }

    /// The next `n` bytes, or fewer where the file ends; they stay unread. At most `BUFFER`.
    pub fn peek(&mut self, n: usize) -> Result<&[u8]> {
        let n = n.min(BUFFER);
        // At the file's end there is no more, and what is held is kept.
        if self.to - self.from < n && self.next != self.len {
            self.buf.copy_within(self.from..self.to, 0);
            (self.to, self.from) = (self.to - self.from, 0);
            while self.to < n {
                let got = Self::read_io(&mut *self.io, &mut self.buf[self.to..])?;
                if got == 0 {
                    break;
                }
                self.to += got;
                self.next += got as u64;
            }
        }
        Ok(&self.buf[self.from..self.to.min(self.from + n)])
    }

    /// Fills `to`, or less of it where the file ends.
    pub fn read(&mut self, to: &mut [u8]) -> Result<usize> {
        let held = (self.to - self.from).min(to.len());
        to[..held].copy_from_slice(&self.buf[self.from..self.from + held]);
        self.from += held;
        let mut done = held;
        while done < to.len() {
            // What is long goes past the buffer.
            if to.len() - done >= BUFFER {
                let got = Self::read_io(&mut *self.io, &mut to[done..])?;
                self.next += got as u64;
                (self.from, self.to) = (0, 0);
                if got == 0 {
                    break;
                }
                done += got;
            } else {
                let n = to.len() - done;
                let held = self.peek(n)?;
                let got = held.len();
                to[done..done + got].copy_from_slice(held);
                self.from += got;
                return Ok(done + got);
            }
        }
        Ok(done)
    }

    pub fn exact(&mut self, to: &mut [u8]) -> Result<()> {
        if self.read(to)? < to.len() {
            bail!(Error::from(ErrorKind::UnexpectedEof));
        }
        Ok(())
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0; N];
        self.exact(&mut a)?;
        Ok(a)
    }

    /// `n` bytes. More than the file has is an error before anything is allocated.
    pub fn bytes(&mut self, n: u64) -> Result<Vec<u8>> {
        if n > self.left() {
            bail!(Error::from(ErrorKind::UnexpectedEof));
        }
        let mut v = vec![0; n as usize];
        self.exact(&mut v)?;
        Ok(v)
    }

    /// Adds `n` bytes to `out`, or what there is before the end.
    pub fn append(&mut self, out: &mut Vec<u8>, n: usize) -> Result<usize> {
        let n = (n as u64).min(self.left()) as usize;
        let start = out.len();
        out.resize(start + n, 0);
        let got = self.read(&mut out[start..])?;
        out.truncate(start + got);
        Ok(got)
    }

    numbers! {
        u16 be16 le16 2 u16,
        u24 be24 le24 3 u32,
        u32 be32 le32 4 u32,
        u64 be64 le64 8 u64,
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
}
