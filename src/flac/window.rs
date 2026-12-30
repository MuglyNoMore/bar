// Ported from libFLAC (src/libFLAC/window.c).
//
// Copyright (C) 2006-2009  Josh Coalson
// Copyright (C) 2011-2025  Xiph.Org Foundation
//
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the conditions of the Xiph.Org BSD-style licence are met: see
// COPYING.Xiph at the root of this repository for the full text and the disclaimer.

//! The apodization window the encoder multiplies a block by before linear prediction.
//!
//! The encoder's choices depend on the exact values, so every expression here is the C
//! expression with its implicit conversions written out: `FLAC__real` is `f32`, `M_PI` is a
//! double, an `int` next to a `float` becomes a `float`, a `float` next to a `double` becomes a
//! `double`, and `cosf` takes its argument narrowed to `f32`. The C expression is given above
//! each one. Do not simplify them.

use std::f64::consts::PI;

/// `FLAC__window_tukey`, over the whole slice. `p`, between 0 and 1, is how much of it the two ends take.
pub fn tukey(window: &mut [f32], p: f32) {
    let l = window.len() as i32;
    // const FLAC__int32 Np = (FLAC__int32)(p / 2.0f * L) - 1;
    let np = (p / 2.0f32 * l as f32) as i32 - 1;
    // start with rectangle...
    window.fill(1.0f32);
    // ...replace ends with hann
    if np > 0 {
        for n in 0..=np {
            window[n as usize] = hann_edge(n, np);
            window[(l - np - 1 + n) as usize] = hann_edge(n + np, np);
        }
    }
}

fn hann_edge(n: i32, np: i32) -> f32 {
    // (FLAC__real)(0.5f - 0.5f * cosf(M_PI * n / Np))
    0.5f32 - 0.5f32 * (((PI * f64::from(n)) / f64::from(np)) as f32).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(values: &[f32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in values {
            for b in v.to_bits().to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    fn shapes() {
        let mut w = vec![0f32; 4096];
        tukey(&mut w, 0.5);
        assert_eq!(w[0], 0.0);
        assert_eq!(w[2048], 1.0);
        assert!(w[4095].abs() < 1e-6);
        // Np = (int)(0.25 * 4096) - 1 = 1023: the taper covers samples 0..=1023 at each end
        assert!(w[1022] < 1.0 && w[1023] == 1.0 && w[1024] == 1.0);
        assert!(w[4096 - 1024] == 1.0 && w[4096 - 1023] < 1.0);
        for l in 1..40 {
            tukey(&mut w[..l], 0.5);
        }
    }

    /// The hash is that of libFLAC's windows with glibc on x86-64. A change means that a window
    /// no longer matches libFLAC, or that the C library's `cosf` gives other results,
    /// which is why other platforms only print it.
    #[test]
    fn hashes_are_stable() {
        let mut combined = 0u64;
        for l in [16usize, 111, 1152, 4096, 4608] {
            for p in [0.5f32, 0.25, 0.5 / 3.0] {
                let mut w = vec![0f32; l];
                tukey(&mut w, p);
                combined = combined.rotate_left(5) ^ fnv(&w);
            }
        }
        // Printed so that a mismatch can be told apart from a changed list of windows.
        println!("window hash: {combined:#018x}");
        if cfg!(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")) {
            assert_eq!(combined, EXPECTED_WINDOW_HASH, "the windows differ from those of the reference host");
        }
    }

    const EXPECTED_WINDOW_HASH: u64 = 0x14aa_958d_e2d7_1c6e;
}
