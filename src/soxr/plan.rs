/* SoX Resampler Library      Copyright (c) 2007-18 robs@users.sourceforge.net
 *
 * This library is free software; you can redistribute it and/or modify it
 * under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or (at
 * your option) any later version.
 *
 * This library is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser
 * General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this library; if not, see <https://www.gnu.org/licenses/>.
 */

// Ported to Rust for barfoo from libsoxr 0.1.3's cr.c, cr-core.c, half-coefs.h and soxr.c. See COPYING.soxr.

//! Which stages a change of rate takes, and their filters: `_soxr_init` for linear phase.

use super::design::{inv_f_resp, linear_to_db, to_3db, Lpf, Taps};
use anyhow::{ensure, Result};

/// 2 to the power of 32: positions between samples are counted in this many parts.
pub const MULT32: f64 = 65536. * 65536.;

pub struct Plan {
    /// Input rate divided by output rate.
    pub io_ratio: f64,
    /// Work in f64, not f32.
    pub double: bool,
    pub stages: Vec<Stage>,
}

pub struct Stage {
    /// Zeros that go in before the first sample.
    pub preload: usize,
    pub kind: Kind,
}

pub enum Kind {
    /// Halves the rate with a half-band filter, given by one half of its odd coefficients.
    Half(&'static [f64]),
    Dft(Dft),
    Poly(Poly),
}

/// A filter applied by multiplying spectra, with overlapping blocks.
pub struct Dft {
    /// The filter's coefficients, symmetric, with the gain for its rate change. Their number is odd.
    pub coefs: Vec<f64>,
    pub length: usize,
    /// Up by `l`, down by `m`.
    pub l: usize,
    pub m: usize,
    /// Go down by leaving out the upper part of the spectrum. Otherwise samples are left out.
    pub drop: bool,
}

/// A filter with a set of coefficients for each place between two samples.
pub struct Poly {
    /// A multiple of four: the first `zeros` of them are 0.
    pub taps: usize,
    pub zeros: usize,
    pub phases: usize,
    /// For each phase, tap and power of the distance to the phase (`order` + 1 of them, the constant first) a coefficient.
    pub coefs: Vec<f64>,
    pub order: usize,
    /// Where the first sample is, and how far it is to the next. For `order` 0 in phases, else in parts of `MULT32`.
    pub at: u64,
    pub step: u64,
}

fn is_power_of_2(x: usize) -> bool {
    x >= 2 && x.is_power_of_two()
}

/// Set to 4 x nearest power of 2 or half of that if danger of causing too many cache misses. `min`: that of the smallest.
fn dft_length(taps: usize, min: i32) -> usize {
    let large = 17;
    let d = (taps as f64).ln() / 2f64.ln();
    1 << ((d + 2.77) as i32).max(min).min(((d + 1.77) as i32).max(large))
}

fn dft_stage(fp: f64, fs: f64, fnyq: f64, att: f64, l: usize, m: usize, double: bool) -> Stage {
    let modulo = if is_power_of_2(l) && fnyq == l as f64 { l << 1 } else { 4 };
    let mut coefs = Lpf::new(fp, fs, fnyq, att, Taps::After(modulo), -1.).make();
    let drop = (m == 2 || m == 4) && fs <= 1.;
    // Blocks of 4096 are the fastest where half of the spectrum is left out, as long as they are in the cache.
    let (taps, length) = (coefs.len(), dft_length(coefs.len(), if drop && !double { 12 } else { 10 }));
    coefs.iter_mut().for_each(|h| *h *= l as f64);
    Stage { preload: taps / 2 / l, kind: Kind::Dft(Dft { coefs, length, l, m, drop }) }
}

/// How many phases (as a power of 2) to interpolate between linearly or by a parabola (at the higher precisions by a
/// parabola or a cubic), for precisions from 16 bits up in steps of 4.
const POLY_BITS: [[[f32; 2]; 5]; 3] = [
    // Down, with a filter before.
    [[9.4, 6.7], [12.4, 7.8], [13.6, 9.3], [10.5, 8.4], [11.85, 9.0]],
    // Down, with a filter after.
    [[8.6, 5.7], [10.6, 6.75], [12.6, 8.6], [9.6, 7.6], [11.4, 8.65]],
    // Up.
    [[9., 6.], [11., 7.], [13., 8.], [10., 8.], [12., 9.]],
];

/// `(num_coefs + 3) & ~3`, as the vectorised cores have it.
fn whole_vectors(taps: usize) -> usize {
    taps.next_multiple_of(4)
}

fn poly_coefs(coefs: &[f64], taps: usize, phases: usize, order: usize) -> Vec<f64> {
    let taps4 = whole_vectors(taps);
    let mut result = vec![0.; taps4 * phases * (order + 1)];
    let (mut fm1, mut f1, mut f2) = (coefs[0], 0., 0.);
    for i in (0..taps).rev() {
        for j in (0..phases).rev() {
            let f0 = fm1;
            let pos = i * phases + j;
            fm1 = if pos > 1 { coefs[pos - 2] } else { 0. };
            let (mut b, mut c, mut d) = (0., 0., 0.);
            match order {
                1 => b = f1 - f0,
                2 => {
                    b = f1 - (0.5 * (f2 + f0) - f1) - f0;
                    c = 0.5 * (f2 + f0) - f1;
                }
                3 => {
                    c = 0.5 * (f1 + fm1) - f0;
                    d = (1. / 6.) * (f2 - f1 + fm1 - f0 - 4. * c);
                    b = f1 - f0 - d - c;
                }
                _ => {}
            }
            let at = (j * taps4 + taps4 - 1 - i) * (order + 1);
            result[at..=at + order].copy_from_slice(&[f0, b, c, d][..=order]);
            (f2, f1) = (f1, f0);
        }
    }
    result
}

impl Plan {
    /// `bits`: the precision, one of 16, 20, 24, 28 and 32.
    pub fn new(from: u32, to: u32, bits: u8) -> Result<Plan> {
        ensure!(matches!(bits, 16 | 20 | 24 | 28 | 32), "unsupported SoX precision: {bits}");
        let double = bits > 20;
        let size_of_real = if double { 8 } else { 4 };
        let io_ratio = from as f64 / to as f64;
        let mode = (usize::from(bits) - 6) / 4;
        // Pass-band end and stop-band start.
        let (fp0, fs0) = (1. - 0.05 / to_3db(bits as f64 * linear_to_db(2.)), 1.);
        let mut att = (bits as f64 + 1.) * linear_to_db(2.); // +1: pass+stop

        // Determine stages. The arbitrary ratio is `arb_l` / `arb_m`.
        let (mut arb_m, mut arb_l) = (io_ratio, 1usize);
        let (mut pre_l, mut pre_m, mut post_m, mut shr);
        let mut post_l = 1usize;
        let (mut upsample, mut rational);
        loop {
            upsample = arb_m < 1.;
            shr = 0;
            let mut i = (0.5 * arb_m) as u32 >> 1;
            while i != 0 {
                arb_m *= 0.5;
                shr += 1;
                i >>= 1;
            }
            pre_m = usize::from(upsample || (arb_m > 1.5 && arb_m < 2.));
            post_m = 1 + usize::from(arb_m > 1. && pre_m != 0);
            arb_m /= post_m as f64;
            pre_l = 1 + usize::from(pre_m == 0 && arb_m < 2.) + usize::from(upsample);
            arb_m *= pre_l as f64;
            let frac = arb_m - arb_m.trunc();
            let epsilon = if frac != 0. { ((frac * MULT32 + 0.5).floor() / (frac * MULT32) - 1.).abs() } else { 0. };
            rational = frac == 0.;
            let mut i = 1;
            while i <= 2048 && !rational {
                let d = frac * i as f64;
                let near = (d + 0.5) as usize;
                rational = (near as f64 / d - 1.).abs() <= epsilon;
                if rational {
                    if near == i {
                        arb_m = arb_m.ceil();
                        let x = usize::from(arb_m > 3.);
                        shr += x;
                        arb_m /= 1. + x as f64;
                    } else {
                        arb_m = (i * arb_m as usize + near) as f64;
                        arb_l = i;
                    }
                }
                i += 1;
            }
            let (mut l, mut m) = (pre_l * arb_l, (arb_m * post_m as f64) as usize);
            if (l | m) & 1 == 0 {
                (l, m) = (l >> 1, m >> 1);
            }
            let d = (pre_l * arb_l) as f64 / arb_m;
            if post_l == 1 && d > 4. && d != 5. {
                post_l = 4;
                let mut i = (d / 16.) as u32 >> 1;
                while i != 0 && post_l < 256 {
                    post_l <<= 1;
                    i >>= 1;
                }
                arb_m = arb_m * post_l as f64 / arb_l as f64 / pre_l as f64;
                arb_l = 1;
                continue;
            } else if rational && (l.max(m) < 5 || l * m < 6) {
                (pre_l, pre_m) = (l, m);
                (arb_m, arb_l, post_m) = (1., 1, 1);
            }
            break;
        }
        let have_pre = pre_m * pre_l != 1;
        let have_arb = arb_m * arb_l as f64 != 1.;
        let have_post = post_m * post_l != 1;
        let alpha = post_m as f64 / (io_ratio * post_l as f64);

        // Attenuation budget.
        let mut att_arb = att;
        let mut n = shr + usize::from(have_pre) + usize::from(have_arb) + usize::from(have_post);
        ensure!(n > 0, "no stage for this change of rate");
        if n > 1 {
            if have_arb {
                att += linear_to_db(2.);
                att_arb = att;
                n -= 1;
            }
            att += linear_to_db(n as f64);
        }

        let mut stages = Vec::new();
        for _ in 0..shr {
            let firs = if double { HALF_FIRS } else { &HALF_FIRS[..2] };
            let (coefs, _) = firs.iter().find(|(_, max)| att <= f64::from(*max)).unwrap_or(&firs[firs.len() - 1]);
            stages.push(Stage { preload: 2 * coefs.len(), kind: Kind::Half(coefs) });
        }

        let (mut fp1, mut fs1) = (fp0, fs0);
        if have_pre {
            let fn1 = if pre_m != 0 { pre_l.max(pre_m) as f64 } else { arb_m / arb_l as f64 };
            stages.push(dft_stage(fp1, fs1, fn1, att, pre_l, pre_m.max(1), double));
            fp1 /= fn1;
            fs1 /= fn1;
        }

        if have_arb {
            let bits = &POLY_BITS[usize::from(upsample) + usize::from(pre_m != 0)][mode - 2];
            let mult = if upsample { 1. } else { arb_m / arb_l as f64 };
            let (fnyq, fs) = if !upsample && pre_m != 0 {
                (2. * mult, 3. + (fs1 - 1.).abs())
            } else {
                (1., 2. - (fp1 + (fs1 - fp1) * 0.7))
            };
            let fp = fs - (fs - fp1) / (1. - inv_f_resp(f64::from(-0.01f32), att_arb));
            let mut i = usize::from(!rational);
            let (mut taps, mut phases, mut phase_bits, mut order);
            loop {
                if i > 0 {
                    arb_m /= arb_l as f64;
                    arb_l = 1;
                    rational = false;
                }
                let scalar = if i > 0 { f64::from(bits[i - 1]) } else { 0. };
                phase_bits = (scalar - mult.ln() / 2f64.ln()).ceil().max(0.) as u32;
                phases = if rational { arb_l } else { 1 << phase_bits };
                let phases0 = phases.max(19);
                taps = Lpf::new(fp, fs, fnyq, att_arb, Taps::Phases(phases0), -1.).taps / phases0 + 1;
                taps += usize::from(taps & 1 != 0 && pre_m == 0);
                if taps & 1 != 0 && rational && arb_l & 1 != 0 {
                    phases <<= 1;
                    arb_l <<= 1;
                    arb_m *= 2.;
                }
                order = i + usize::from(i > 0 && mode > 4);
                let size = whole_vectors(taps) * phases * (order + 1) * size_of_real;
                if i >= 2 || size / 1000 <= 400 {
                    break;
                }
                i += 1;
            }
            let at = arb_l as f64 * 0.5 * (taps & 1) as f64;
            let coefs = Lpf::new(fp, fs, fnyq, att_arb, Taps::Exactly(taps * phases - 1, phases), -1.).make();
            let fixed = |x: f64| (x * MULT32 + 0.5) as u64;
            let (at, step) = if order == 0 { (fixed(at) >> 32, fixed(arb_m) >> 32) } else { (fixed(at), fixed(arb_m)) };
            ensure!(step > 0, "this change of rate is too large");
            let taps4 = whole_vectors(taps);
            let kind = Kind::Poly(Poly { taps: taps4, zeros: taps4 - taps, phases, coefs: poly_coefs(&coefs, taps, phases, order), order, at, step });
            stages.push(Stage { preload: ((taps - 1) >> 1) + taps4 - taps, kind });
        }

        if have_post {
            let (fp, fs) = if upsample { (fp0 / alpha, (2. - fs0 / alpha).max(1.)) } else { (fp0, fs0) };
            stages.push(dft_stage(fp, fs, post_l.max(post_m) as f64, att, post_l, post_m, double));
        }
        Ok(Plan { io_ratio, double, stages })
    }
}

/// Half-band filters and the attenuation in dB that each is good for.
#[rustfmt::skip]
static HALF_FIRS: &[(&[f64], f32)] = &[
    (&[
        3.1154652365332069e-01, -8.7344917685739543e-02, 3.6814458353637280e-02, -1.5189204581464479e-02,
        5.4540855610738801e-03, -1.5643862626630416e-03, 3.1816575906323303e-04, -3.4799449225005688e-05,
    ], 136.51),
    (&[
        3.1227034755311189e-01, -8.9221517147969526e-02, 3.9139704015071934e-02, -1.7250558515852023e-02,
        6.8589440230476112e-03, -2.3045049636430419e-03, 6.0963740543348963e-04, -1.1323803957431231e-04,
        1.1197769991000046e-05,
    ], 152.32),
    (&[
        3.1285456012000523e-01, -9.0756740799292787e-02, 4.1096398104193160e-02, -1.9066319572525220e-02,
        8.1840569787684902e-03, -3.0766876176359834e-03, 9.6396524429277980e-04, -2.3585679989922018e-04,
        4.0252189026627833e-05, -3.6298196342497932e-06,
    ], 168.08),
    (&[
        3.1333588822574199e-01, -9.2035898673019811e-02, 4.2765169698406408e-02, -2.0673580894964429e-02,
        9.4225426824512421e-03, -3.8563379950013192e-03, 1.3634742159642453e-03, -3.9874150714431009e-04,
        9.0586723632664806e-05, -1.4285617244076783e-05, 1.1834642946400529e-06,
    ], 183.79),
    (&[
        3.1373928463345568e-01, -9.3118180335301962e-02, 4.4205005881659098e-02, -2.2103860986973051e-02,
        1.0574689371162864e-02, -4.6276428065385065e-03, 1.7936153397572132e-03, -5.9617527051353237e-04,
        1.6314517495669067e-04, -3.4555126770115446e-05, 5.0617615610782593e-06, -3.8768958592971409e-07,
    ], 199.46),
    (&[
        3.1408224847888910e-01, -9.4045836332667387e-02, 4.5459878763259978e-02, -2.3383369012219993e-02,
        1.1644273044890753e-02, -5.3806714579057013e-03, 2.2429072878264022e-03, -8.2204347506606424e-04,
        2.5724946477840893e-04, -6.6072709864248668e-05, 1.3099163296288644e-05, -1.7907147069136000e-06,
        1.2750825595240592e-07,
    ], 215.12),
];
