/*
 * TAK decoder
 * Copyright (c) 2012 Paul B Mahol
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

// Written for barfoo's port of that decoder. See COPYING.DTS for the LGPL text.

//! Bits from the lowest of each byte to the highest. Past the end there are zeros.

#[derive(Clone)]
pub struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    pub fn at_byte(data: &'a [u8], byte: usize) -> Self {
        Self { data, at: 8 * byte }
    }

    #[cfg(target_arch = "x86_64")]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// How many bits have been read.
    pub fn at(&self) -> usize {
        self.at
    }

    #[cfg(target_arch = "x86_64")]
    pub fn go_to(&mut self, at: usize) {
        self.at = at;
    }

    /// Whether more was read than there is.
    pub fn over(&self) -> bool {
        self.at > 8 * self.data.len()
    }

    /// At least 57 bits to come, the next one lowest.
    #[inline(always)]
    pub fn peek(&self) -> u64 {
        let rest = self.data.get(self.at / 8..).unwrap_or_default();
        let word = match rest.first_chunk() {
            Some(b) => u64::from_le_bytes(*b),
            None => {
                let mut b = [0; 8];
                b[..rest.len()].copy_from_slice(rest);
                u64::from_le_bytes(b)
            }
        };
        word >> (self.at % 8)
    }

    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.at += n as usize;
    }

    /// Up to 32 bits.
    #[inline(always)]
    pub fn take(&mut self, n: u32) -> u32 {
        let v = self.peek() & ((1 << n) - 1);
        self.skip(n);
        v as u32
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.take(1) == 1
    }

    /// Up to 32 bits, the highest of them the sign.
    #[inline(always)]
    pub fn signed(&mut self, n: u32) -> i32 {
        let up = 32 - n;
        ((self.take(n) << up) as i32) >> up
    }

    /// How many zeros come before a one, which is read too, but no more than `most`.
    #[inline(always)]
    pub fn zeros(&mut self, most: u32) -> u32 {
        let n = self.peek().trailing_zeros().min(most);
        self.skip((n + 1).min(most));
        n
    }

    /// On to the next whole byte.
    pub fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }
}
