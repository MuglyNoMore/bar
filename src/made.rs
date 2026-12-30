//! What the makers of streams share, which the tests and `barfoo bench` use.

/// xorshift64*: the same streams every time.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// One of `from` to `to`.
    pub fn from(&mut self, from: usize, to: usize) -> usize {
        from + ((self.next() >> 16) % (to - from + 1) as u64) as usize
    }

    pub fn one_in(&mut self, n: usize) -> bool {
        self.from(1, n) == 1
    }

    pub fn of<T: Clone>(&mut self, all: &[T]) -> T {
        all[self.from(0, all.len() - 1)].clone()
    }
}

/// Bits, the highest of each byte first.
#[derive(Default)]
pub struct Writer {
    pub data: Vec<u8>,
    /// How many there are.
    pub len: usize,
}

impl Writer {
    pub fn put(&mut self, n: u32, v: u32) {
        for bit in (0..n).rev() {
            if self.len % 8 == 0 {
                self.data.push(0);
            }
            self.data[self.len / 8] |= ((v >> bit & 1) as u8) << (7 - self.len % 8);
            self.len += 1;
        }
    }

    /// Returns it, as what it says often follows.
    pub fn flag(&mut self, v: bool) -> bool {
        self.put(1, v as u32);
        v
    }
}
