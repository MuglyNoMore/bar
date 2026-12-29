/*
 * DSD to PCM conversion
 * based on BSD licensed dsd2pcm by Sebastian Gesemann
 * Copyright (c) 2009, 2011 Sebastian Gesemann. All rights reserved.
 * Copyright (c) 2014 Peter Ross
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

// Rust implementation for Barfoo using FFmpeg 9.1's libswresample/dsd2pcm.c
// coefficients. See COPYING.DTS for the LGPL text.

// Centre to edge of the symmetric 96-tap low-pass filter. A set bit is +1,
// a clear bit -1. Each byte advances the filter by eight samples.
const HALF: [f64; 48] = [
     0.09950731974056658,    0.09562845727714668,    0.08819647126516944,
     0.07782552527068175,    0.06534876523171299,    0.05172629311427257,
     0.0379429484910187,     0.02490921351762261,    0.0133774746265897,
     0.003883043418804416,  -0.003284703416210726,  -0.008080250212687497,
    -0.01067241812471033,   -0.01139427235000863,   -0.0106813877974587,
    -0.009007905078766049,  -0.006828859761015335,  -0.004535184322001496,
    -0.002425035959059578,  -0.0006922187080790708,  0.0005700762133516592,
     0.001353838005269448,   0.001713709169690937,   0.001742046839472948,
     0.001545601648013235,   0.001226696225277855,   0.0008704322683580222,
     0.0005381636200535649,  0.000266446345425276,   7.002968738383528e-05,
    -5.279407053811266e-05, -0.0001140625650874684, -0.0001304796361231895,
    -0.0001189970287491285, -9.396247155265073e-05, -6.577634378272832e-05,
    -4.07492895872535e-05,  -2.17407957554587e-05,  -9.163058931391722e-06,
    -2.017460145032201e-06,  1.249721855219005e-06,  2.166655190537392e-06,
     1.930520892991082e-06,  1.319400334374195e-06,  7.410039764949091e-07,
     3.423230509967409e-07,  1.244182214744588e-07,  3.130441005359396e-08
];

// Precompute both orientations so that neither half needs bit reversal
// in the convolution. Each row indexes one byte, oldest to newest.
static WEIGHTS: [[f64; 256]; 12] = {
    let mut table = [[0.0; 256]; 12];
    let mut byte = 0u8;
    loop {
        let mut group = 0;
        while group < 6 {
            let mut sum = 0.0;
            let mut bit = 0;
            while bit < 8 {
                let tap = HALF[group * 8 + bit];
                sum += if byte & (128 >> bit) == 0 { -tap } else { tap };
                bit += 1;
            }
            table[6 + group][byte as usize] = sum;
            table[5 - group][byte.reverse_bits() as usize] = sum;
            group += 1;
        }
        if byte == 255 { break; }
        byte += 1;
    }
    table
};

// The reference starts with 0x69 silence in both halves. Its oldest
// five bytes are already in reversed order when the first byte arrives.
const INITIAL: [u8; 11] = [0x96, 0x96, 0x96, 0x96, 0x96, 0x69, 0x69, 0x69, 0x69, 0x69, 0x69];

pub(super) struct Filter {
    bytes: Vec<u8>,
    samples: Vec<f32>,
}

impl Filter {
    pub fn new() -> Self {
        Self { bytes: INITIAL.to_vec(), samples: Vec::new() }
    }

    pub fn reset(&mut self) {
        self.bytes.copy_from_slice(&INITIAL);
    }

    /// One channel, starting at its first byte of this packet.
    pub fn run(&mut self, input: &[u8], stride: usize, lsb: bool) -> &[f32] {
        let len = input.len().div_ceil(stride);
        if stride == 1 {
            self.bytes.extend_from_slice(input);
        } else {
            self.bytes.extend(input.iter().step_by(stride));
        }
        if lsb {
            for b in &mut self.bytes[INITIAL.len()..] {
                *b = b.reverse_bits();
            }
        }

        self.samples.clear();
        self.samples.extend(self.bytes.array_windows::<12>().map(|w| {
            // Add symmetric pairs from the edges inwards before rounding to float.
            let mut sum = 0.0;
            for i in 0..6 {
                sum += WEIGHTS[i][w[i] as usize] + WEIGHTS[11-i][w[11-i] as usize];
            }
            sum as f32
        }));
        self.bytes.copy_within(len.., 0);
        self.bytes.truncate(INITIAL.len());
        &self.samples
    }
}
