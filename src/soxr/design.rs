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

// Ported to Rust for barfoo from libsoxr 0.1.3's filter.c and dbesi0.c. See COPYING.soxr.

//! The design of the low-pass filters: a sinc under a Kaiser window.

use std::f64::consts::{LN_10, PI};

pub fn linear_to_db(x: f64) -> f64 {
    x.log10() * 20.
}

fn db_to_linear(x: f64) -> f64 {
    (x * (LN_10 * 0.05)).exp()
}

fn kaiser_beta(att: f64, tr_bw: f64) -> f64 {
    if att >= 60. {
        const COEFS: [[f64; 4]; 10] = [
            [-6.784957e-10, 1.02856e-05, 0.1087556, -0.8988365 + 0.001],
            [-6.897885e-10, 1.027433e-05, 0.10876, -0.8994658 + 0.002],
            [-1.000683e-09, 1.030092e-05, 0.1087677, -0.9007898 + 0.003],
            [-3.654474e-10, 1.040631e-05, 0.1087085, -0.8977766 + 0.006],
            [8.106988e-09, 6.983091e-06, 0.1091387, -0.9172048 + 0.015],
            [9.519571e-09, 7.272678e-06, 0.1090068, -0.9140768 + 0.025],
            [-5.626821e-09, 1.342186e-05, 0.1083999, -0.9065452 + 0.05],
            [-9.965946e-08, 5.073548e-05, 0.1040967, -0.7672778 + 0.085],
            [1.604808e-07, -5.856462e-05, 0.1185998, -1.34824 + 0.1],
            [-1.511964e-07, 6.363034e-05, 0.1064627, -0.9876665 + 0.18],
        ];
        let realm = (tr_bw / 0.0005).ln() / 2f64.ln();
        let beta = |i: i32| {
            let c = COEFS[i.clamp(0, 9) as usize];
            ((c[0] * att + c[1]) * att + c[2]) * att + c[3]
        };
        // Towards zero, as C converts it.
        let whole = realm as i32;
        let (b0, b1) = (beta(whole), beta(whole + 1));
        return b0 + (b1 - b0) * (realm - whole as f64);
    }
    if att > 50. {
        0.1102 * (att - 8.7)
    } else if att > 20.96 {
        0.58417 * (att - 20.96).powf(0.4) + 0.07886 * (att - 20.96)
    } else {
        0.
    }
}

/// `taps` coefficients, symmetric about the middle.
fn make_lpf(taps: usize, fc: f64, beta: f64, rho: f64, scale: f64) -> Vec<f64> {
    let m = taps - 1;
    let mut h = vec![0.; taps];
    let (mult, mult1) = (scale / bessel_i0(beta), 1. / (0.5 * m as f64 + rho));
    for i in 0..=m / 2 {
        let z = i as f64 - 0.5 * m as f64;
        // libsoxr's `y = z * mult1`, and `x` for the sinc.
        let (x, y) = (z * PI, z * mult1);
        let v = if x != 0. { (fc * x).sin() / x } else { fc };
        h[i] = v * bessel_i0(beta * (1. - y * y).sqrt()) * mult;
        h[m - i] = h[i];
    }
    h
}

/// How long a filter `design_lpf` makes.
#[derive(Clone, Copy)]
pub enum Taps {
    /// As many as the attenuation takes, one more than a multiple of this.
    After(usize),
    /// As many as it takes, for this many phases.
    Phases(usize),
    /// So many, for this many phases.
    Exactly(usize, usize),
}

/// `fp`: the end of the pass-band, `fs`: the start of the stop-band, `fnyq`: the Nyquist frequency, `att`: the stop-band's
/// attenuation in dB, `beta`: the window's, or less than 0 for it to be estimated. The filter's length, window, cut-off and scale.
pub struct Lpf {
    pub taps: usize,
    fc: f64,
    beta: f64,
    rho: f64,
    phases: usize,
}

impl Lpf {
    pub fn new(fp: f64, fs: f64, fnyq: f64, att: f64, taps: Taps, beta: f64) -> Lpf {
        let phases = match taps {
            Taps::After(_) => 1,
            Taps::Phases(n) | Taps::Exactly(_, n) => n.max(1),
        };
        let rho = if phases == 1 { 0.5 } else if att < 120. { 0.63 } else { 0.75 };
        let (fp, mut fs) = (fp / fnyq, fs / fnyq); // Normalise to a Nyquist frequency of 1.
        let mut tr_bw = 0.5 * (fs - fp); // Transition band-width: 6 dB to stop points.
        tr_bw /= phases as f64;
        fs /= phases as f64;
        tr_bw = tr_bw.min(0.5 * fs);
        let fc = fs - tr_bw;
        let beta = if beta < 0. { kaiser_beta(att, tr_bw * 0.5 / fc) } else { beta };
        let width = if att < 60. {
            (att - 7.95) / (2.285 * PI * 2.)
        } else {
            ((0.0007528358 - 1.577737e-05 * beta) * beta + 0.6248022) * beta + 0.06186902
        };
        let needed = (width / tr_bw + 1.).ceil() as usize;
        let taps = match taps {
            Taps::Exactly(n, _) => n,
            _ if phases > 1 => needed / phases * phases + phases - 1,
            Taps::After(modulo) => (needed + modulo - 2) / modulo * modulo + 1,
            Taps::Phases(_) => needed,
        };
        Lpf { taps, fc, beta, rho, phases }
    }

    pub fn make(&self) -> Vec<f64> {
        make_lpf(self.taps, self.fc, self.beta, self.rho, self.phases as f64)
    }
}

fn sine_phi(x: f64) -> f64 {
    ((2.0517e-07 * x - 1.1303e-04) * x + 0.023154) * x + 0.55924
}

fn sine_pow(x: f64) -> f64 {
    0.5f64.ln() / (x * 0.5).sin().ln()
}

/// Where in the transition band the response is down by so many dB: 0 is its beginning, 1 its end.
pub fn inv_f_resp(drop: f64, a: f64) -> f64 {
    let x = sine_phi(a);
    let drop = db_to_linear(drop);
    let s = if drop > 0.5 { 1. - drop } else { drop };
    let x = s.powf(1. / sine_pow(x)).asin() / x;
    if drop > 0.5 { x } else { 1. - x }
}

pub fn to_3db(a: f64) -> f64 {
    1. - inv_f_resp(-3., a)
}

/// The modified Bessel function I0. Copyright (C) 1996 Takuya Ooura: "You may use, copy, modify this code for any purpose
/// and without fee." http://www.kurims.kyoto-u.ac.jp/~ooura/bessel.html
fn bessel_i0(x: f64) -> f64 {
    let poly = |c: &[f64], t: f64| c[1..].iter().fold(c[0], |y, c| y * t + c);
    let w = x.abs();
    if w < 8.5 {
        let t = w * w * 0.0625;
        poly(&I0_SMALL[t as usize], t)
    } else if w < 12.5 {
        let k = w as usize;
        poly(&I0_MIDDLE[k - 8], w - k as f64)
    } else {
        let t = 60. / w;
        poly(&I0_LARGE[t as usize], t) * t.sqrt() * w.exp()
    }
}

#[rustfmt::skip]
static I0_SMALL: [[f64; 13]; 5] = [
    [
        8.5246820682016865877e-11, 2.5966600546497407288e-9, 7.9689994568640180274e-8, 1.9906710409667748239e-6,
        4.0312469446528002532e-5, 6.4499871606224265421e-4, 0.0079012345761930579108, 0.071111111109207045212,
        0.444444444444724909, 1.7777777777777532045, 4.0000000000000011182, 3.99999999999999998,
        1.0000000000000000001,
    ],
    [
        1.1520919130377195927e-10, 2.2287613013610985225e-9, 8.1903951930694585113e-8, 1.9821560631611544984e-6,
        4.0335461940910133184e-5, 6.4495330974432203401e-4, 0.0079013012611467520626, 0.071111038160875566622,
        0.44444450319062699316, 1.7777777439146450067, 4.0000000132337935071, 3.9999999968569015366,
        1.0000000003426703174,
    ],
    [
        1.5476870780515238488e-10, 1.2685004214732975355e-9, 9.2776861851114223267e-8, 1.9063070109379044378e-6,
        4.0698004389917945832e-5, 6.4370447244298070713e-4, 0.0079044749458444976958, 0.071105052411749363882,
        0.44445280640924755082, 1.7777694934432109713, 4.0000055808824003386, 3.9999977081165740932,
        1.0000004333949319118,
    ],
    [
        2.0675200625006793075e-10, -6.1689554705125681442e-10, 1.2436765915401571654e-7, 1.5830429403520613423e-6,
        4.2947227560776583326e-5, 6.3249861665073441312e-4, 0.0079454472840953930811, 0.070994327785661860575,
        0.44467219586283000332, 1.7774588182255374745, 4.0003038986252717972, 3.9998233869142057195,
        1.0000472932961288324,
    ],
    [
        2.7475684794982708655e-10, -3.8991472076521332023e-9, 1.9730170483976049388e-7, 5.9651531561967674521e-7,
        5.1992971474748995357e-5, 5.7327338675433770752e-4, 0.0082293143836530412024, 0.069990934858728039037,
        0.44726764292723985087, 1.7726685170014087784, 4.0062907863712704432, 3.9952750700487845355,
        1.0016354346654179322,
    ],
];

#[rustfmt::skip]
static I0_MIDDLE: [[f64; 14]; 5] = [
    [
        6.7852367144945531383e-8, 4.6266061382821826854e-7, 6.9703135812354071774e-6, 7.6637663462953234134e-5,
        7.9113515222612691636e-4, 0.0073401204731103808981, 0.060677114958668837046, 0.43994941411651569622,
        2.7420017097661750609, 14.289661921740860534, 59.820609640320710779, 188.78998681199150629,
        399.8731367825601118, 427.56411572180478514,
    ],
    [
        1.8042097874891098754e-7, 1.2277164312044637357e-6, 1.8484393221474274861e-5, 2.0293995900091309208e-4,
        0.0020918539850246207459, 0.019375315654033949297, 0.15985869016767185908, 1.1565260527420641724,
        7.1896341224206072113, 37.354773811947484532, 155.80993164266268457, 489.5211371158540918,
        1030.9147225169564806, 1093.5883545113746958,
    ],
    [
        4.8017305613187493564e-7, 3.261317843912380074e-6, 4.9073137508166159639e-5, 5.3806506676487583755e-4,
        0.0055387918291051866561, 0.051223717488786549025, 0.42190298621367914765, 3.0463625987357355872,
        18.895299447327733204, 97.915189029455461554, 407.13940115493494659, 1274.3088990480582632,
        2670.9883037012547506, 2815.7166284662544712,
    ],
    [
        1.2789926338424623394e-6, 8.6718263067604918916e-6, 1.3041508821299929489e-4, 0.001428224737372747892,
        0.014684070635768789378, 0.13561403190404185755, 1.1152592585977393953, 8.0387088559465389038,
        49.761318895895479206, 257.2684232313529138, 1066.8543146269566231, 3328.3874581009636362,
        6948.8586598121634874, 7288.4893398212481055,
    ],
    [
        3.409350368197032893e-6, 2.3079025203103376076e-5, 3.4691373283901830239e-4, 0.003794994977222908545,
        0.038974209677945602145, 0.3594948380414878371, 2.9522878893539528226, 21.246564609514287056,
        131.28727387146173141, 677.38107093296675421, 2802.3724744545046518, 8718.5731420798254081,
        18141.348781638832286, 18948.925349296308859,
    ],
];

#[rustfmt::skip]
static I0_LARGE: [[f64; 9]; 5] = [
    [
        2.5568678676452702768e-15, 3.0393953792305924324e-14, 6.3343751991094840009e-13, 1.5041298011833009649e-11,
        4.4569436918556541414e-10, 1.746393051427167951e-8, 1.0059224011079852317e-6, 1.0729838945088577089e-4,
        0.05150322693642527738,
    ],
    [
        5.2527963991711562216e-15, 7.202118481421005641e-15, 7.2561421229904797156e-13, 1.482312146673104251e-11,
        4.4602670450376245434e-10, 1.7463600061788679671e-8, 1.005922609132234756e-6, 1.0729838937545111487e-4,
        0.051503226936437300716,
    ],
    [
        1.3365917359358069908e-14, -1.2932643065888544835e-13, 1.7450199447905602915e-12, 1.0419051209056979788e-11,
        4.58047881980598326e-10, 1.7442405450073548966e-8, 1.0059461453281292278e-6, 1.0729837434500161228e-4,
        0.051503226940658446941,
    ],
    [
        5.3771611477352308649e-14, -1.1396193006413731702e-12, 1.2858641335221653409e-11, -5.9802086004570057703e-11,
        7.3666894305929510222e-10, 1.6731837150730356448e-8, 1.0070831435812128922e-6, 1.0729733111203704813e-4,
        0.051503227360726294675,
    ],
    [
        3.7819492084858931093e-14, -4.8600496888588034879e-13, 1.6898350504817224909e-12, 4.5884624327524255865e-11,
        1.2521615963377513729e-10, 1.8959658437754727957e-8, 1.0020716710561353622e-6, 1.073037119856927559e-4,
        0.05150322383300230775,
    ],
];
