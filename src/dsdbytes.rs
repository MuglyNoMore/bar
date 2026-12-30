//! DSD's bytes turned round: the first sample from the highest bit to the lowest or back, and channels
//! apart or together.

use crate::vectors::vectors;

vectors! {
    pub fn reverse(data: &mut [u8]) {
        data.iter_mut().for_each(|b| *b = b.reverse_bits());
    }
}

vectors! {
    /// Channel `c` of `N`, each byte reversed.
    fn take<const N: usize>(data: &[u8], c: usize, out: &mut [u8]) {
        for (to, from) in out.iter_mut().zip(data.chunks_exact(N)) {
            *to = from[c].reverse_bits();
        }
    }
}

/// The bytes of channel `c` of `channels`, each reversed.
pub fn channel(data: &[u8], channels: usize, c: usize, out: &mut [u8]) {
    match channels {
        1 => take::<1>(data, c, out),
        2 => take::<2>(data, c, out),
        3 => take::<3>(data, c, out),
        4 => take::<4>(data, c, out),
        5 => take::<5>(data, c, out),
        6 => take::<6>(data, c, out),
        n => out.iter_mut().zip(data.chunks_exact(n)).for_each(|(to, from)| *to = from[c].reverse_bits()),
    }
}

vectors! {
    fn join<const N: usize>(planes: &[u8], len: usize, out: &mut [u8]) {
        for (i, to) in out.chunks_exact_mut(N).enumerate().take(len) {
            for (c, to) in to.iter_mut().enumerate() {
                *to = planes[c * len + i];
            }
        }
    }
}

/// Channels that follow each other, sample by sample.
pub fn together(planes: &[u8], channels: usize, out: &mut [u8]) {
    let len = planes.len() / channels;
    match channels {
        2 => join::<2>(planes, len, out),
        5 => join::<5>(planes, len, out),
        6 => join::<6>(planes, len, out),
        n => out.chunks_exact_mut(n).enumerate().for_each(|(i, to)| to.iter_mut().enumerate().for_each(|(c, to)| *to = planes[c * len + i])),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn as_byte_by_byte() {
        for channels in 1..=8 {
            for len in [0, 1, 31, 32, 100, 4704] {
                let data: Vec<u8> = (0..len * channels).map(|i| (i * 31 >> 3) as u8).collect();
                let mut planes = Vec::new();
                for c in 0..channels {
                    let mut out = vec![0; len];
                    super::channel(&data, channels, c, &mut out);
                    assert!((0..len).all(|i| out[i] == data[i * channels + c].reverse_bits()));
                    planes.extend(out);
                }
                let mut back = vec![0; data.len()];
                super::together(&planes, channels, &mut back);
                super::reverse(&mut back);
                assert!(back == data, "{channels} channels of {len}");
            }
        }
    }
}
