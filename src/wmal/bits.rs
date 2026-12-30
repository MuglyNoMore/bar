// Ported from FFmpeg's WMA Lossless decoder (libavcodec/wmalosslessdec.c).
//
// Copyright 2007 Baptiste Coudurier, Benjamin Larsson, Ulion
// Copyright 2008 - 2011 Sascha Sommer, Benjamin Larsson
// Copyright 2011 Andreas Öman
// Copyright 2011 - 2012 Mashiat Sarker Shakkhar
//
// Licensed under the GNU Lesser General Public License, version 2.1 or later: see COPYING.DTS at
// the root of this repository for the full text.

//! Bits, the highest first, and the store in which frames that run over several packets are put together.

/// Zeros after the data, so that eight bytes can be loaded anywhere in it.
const PAD: usize = 16;

/// A reader of bits. After the end come zeros, and `over` says so.
#[derive(Clone)]
pub struct Bits<'a> {
    /// With `PAD` bytes after `end`.
    data: &'a [u8],
    pub at: usize,
    end: usize,
}

impl<'a> Bits<'a> {
    /// The next bits, at least 57 of them.
    #[inline(always)]
    pub fn window(&self) -> u64 {
        match self.data.get(self.at >> 3..).and_then(|d| d.first_chunk()) {
            Some(d) => u64::from_be_bytes(*d) << (self.at & 7),
            None => 0,
        }
    }

    /// Up to 32 bits.
    #[inline(always)]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = (self.window() >> 1 >> (63 - n)) as u32;
        self.at += n as usize;
        v
    }

    /// 1 to 32 bits with a sign.
    #[inline(always)]
    pub fn signed(&mut self, n: u32) -> i32 {
        let v = (self.window() as i64 >> (64 - n)) as i32;
        self.at += n as usize;
        v
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.get(1) != 0
    }

    pub fn over(&self) -> bool {
        self.at > self.end
    }

    /// How many bits are left.
    pub fn left(&self) -> usize {
        self.end.saturating_sub(self.at)
    }

    /// Whether nothing but zeros is left.
    pub fn blank(&self) -> bool {
        let mut b = self.clone();
        while b.at < b.end {
            let n = (b.end - b.at).min(32) as u32;
            if b.get(n) != 0 {
                return false;
            }
        }
        true
    }

    /// The bytes from the one with the next bit on, and zeros after the end.
    pub fn rest(&self) -> &'a [u8] {
        self.data.get(self.at >> 3..).unwrap_or(&[])
    }
}

/// What packets leave over: bits that belong to frames which end in a later one.
#[derive(Default)]
pub struct Store {
    data: Vec<u8>,
    from: usize,
    to: usize,
}

impl Store {
    pub fn clear(&mut self) {
        (self.from, self.to) = (0, 0);
    }

    pub fn is_empty(&self) -> bool {
        self.from == self.to
    }

    pub fn len(&self) -> usize {
        self.to - self.from
    }

    /// `n` bits of `packet`, from its bit `from` on.
    pub fn add(&mut self, packet: &[u8], from: usize, n: usize) {
        if n == 0 {
            return;
        }
        let (first, last) = (from / 8, (from + n).div_ceil(8));
        if self.is_empty() {
            // Whole bytes, so that nothing has to be shifted.
            self.data.clear();
            self.data.extend_from_slice(&packet[first..last]);
            (self.from, self.to) = (from & 7, (from & 7) + n);
        } else {
            self.data.truncate(self.to.div_ceil(8));
            if self.to & 7 == from & 7 {
                let rest = 0xffu8 >> (from & 7);
                if from & 7 == 0 {
                    self.data.extend_from_slice(&packet[first..last]);
                } else {
                    let l = self.data.len() - 1;
                    self.data[l] = self.data[l] & !rest | packet[first] & rest;
                    self.data.extend_from_slice(&packet[first + 1..last]);
                }
            } else {
                // The last byte is begun again, together with what comes after it.
                let done = self.to & 7;
                let mut byte = if done == 0 { 0 } else { self.data.pop().unwrap() & !(0xff >> done) };
                let mut b = Bits { data: packet, at: from, end: from + n };
                let mut left = n;
                if done > 0 {
                    let some = left.min(8 - done);
                    byte |= (b.next_slow(some) << (8 - done - some)) as u8;
                    left -= some;
                    self.data.push(byte);
                }
                let shift = b.at & 7;
                let source = &packet[b.at / 8..];
                let whole = (left / 64).min(source.len().saturating_sub(8) / 8);
                let at = self.data.len();
                self.data.resize(at + whole * 8, 0);
                for (i, to) in self.data[at..].chunks_exact_mut(8).enumerate() {
                    let v = u64::from_be_bytes(*source[i * 8..].first_chunk().unwrap()) << shift | (source[i * 8 + 8] as u64) << shift >> 8;
                    to.copy_from_slice(&v.to_be_bytes());
                }
                b.at += whole * 64;
                left -= whole * 64;
                while left > 0 {
                    let some = left.min(8);
                    self.data.push((b.next_slow(some) << (8 - some)) as u8);
                    left -= some;
                }
            }
            self.to += n;
        }
    }

    /// What is in store.
    pub fn bits(&mut self) -> Bits<'_> {
        let bytes = self.to.div_ceil(8);
        self.data.truncate(bytes);
        if self.to & 7 != 0 {
            self.data[bytes - 1] &= !(0xff >> (self.to & 7));
        }
        self.data.resize(bytes + PAD, 0);
        Bits { data: &self.data, at: self.from, end: self.to }
    }
}

impl Bits<'_> {
    /// Up to 8 bits, also where there are no bytes to spare after them.
    fn next_slow(&mut self, n: usize) -> u32 {
        let at = self.at / 8;
        let two = (self.data[at] as u32) << 8 | self.data.get(at + 1).copied().unwrap_or(0) as u32;
        let v = two << (self.at & 7) & 0xffff;
        self.at += n;
        v >> (16 - n)
    }
}
