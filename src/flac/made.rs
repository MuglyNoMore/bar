//! Numbers for the tests of this and other formats, the same ones every time.

/// From a multiplication and an addition: the upper bits are the better ones.
pub struct Lcg(pub u64);

impl Lcg {
    fn step(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// 31 bits.
    pub fn next(&mut self) -> u32 {
        (self.step() >> 33) as u32
    }

    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }

    /// A value of `bits` bits, signed.
    pub fn signed(&mut self, bits: u32) -> i32 {
        (self.step() >> 32) as i32 >> (32 - bits)
    }
}

/// From shifts, which leave no bit worse than another.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value of `bits` bits, signed: now and then one of the two extremes.
    pub fn sample(&mut self, bits: u32) -> i32 {
        let r = self.next();
        match r % 13 {
            0 => i32::MIN >> (32 - bits),
            1 => i32::MAX >> (32 - bits),
            _ => ((r >> 8) as i32) >> (32 - bits),
        }
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Samples of `bits` bits.
pub fn noise(n: usize, bits: u32, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed | 1);
    (0..n).map(|_| rng.next() as i32 >> (32 - bits)).collect()
}
