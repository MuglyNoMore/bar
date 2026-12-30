// The form of the streams is that which the Rust crate truehd 0.9.0 (https://github.com/truehdd/truehdd)
// reads, as in mod.rs; this encoder is barfoo's own.
//
// Copyright 2025-2026 Rainbaby
//
// Licensed under the Apache License, Version 2.0: see COPYING.truehd at the root of this
// repository for the full text.

//! Samples as MLP or TrueHD, nothing lost, in the way of the encoders that discs were made with: restart
//! headers a few units apart in MLP and many in TrueHD, a stereo mix in the first substream where
//! there are several, matrices with noise that take it apart again, predictors of both kinds, and
//! whole units as blocks, but for the first eight rows after a restart header.
//!
//! It is only here to have streams like those for the tests and `barfoo bench`: it is made for neither
//! the smallest files nor speed.

use super::*;

/// Units from one restart header to the next, and the units a predictor is for.
const fn apart(truehd: bool) -> (usize, usize) {
    if truehd { (128, 16) } else { (8, 8) }
}

/// A substream while it is made.
struct Part {
    /// What a decoder has of it, to make the same noise and the checks.
    s: Substream,
    /// The check of the samples before the last restart header.
    check: u32,
    coders: [Coder; MAX_CHANNELS],
}

/// How a channel's samples are predicted and its residuals stored.
#[derive(Clone, Copy, Default)]
struct Coder {
    filter: Filter,
    /// Past samples and errors, the newest first.
    outputs: [i32; 8],
    errors: [i32; 4],
    code: Code,
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Filter {
    a: [i32; 8],
    b: [i32; 4],
    orders: [usize; 2],
    shift: u32,
}

/// The number of bits below the Huffman code, its kind, and what is added to every residual.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Code {
    kind: usize,
    low: u32,
    offset: i32,
}

/// Encode `samples` as access units. They are as the decoder gives them: interleaved in the order of FFmpeg's channel
/// ids, left-justified, with nothing below their `bits`. `kind` says how many substreams there are, one or two for MLP,
/// which has its channels from `assignment`; TrueHD has them from `kind`. The last unit is filled up, and says so.
pub fn encoded(kind: Kind, assignment: u8, rate_code: u8, bits: u32, samples: &[i32]) -> Vec<Vec<u8>> {
    let unit = 40usize << (rate_code & 7);
    let ranges = if kind.truehd {
        kind.ranges()
    } else {
        let last = crate::dvda::channel_order(assignment).len() - 1;
        if kind.substreams == 2 { vec![(0, 1), (2, last)] } else { vec![(0, last)] }
    };
    let top = ranges.len() - 1;
    let channels = ranges[top].1 + 1;
    let sync = if kind.truehd { kind.write_sync(&mut Rng(1), rate_code) } else { write_sync(assignment, rate_code, bits, channels, ranges.len()) };
    let format = Sync::read(&sync).ok().flatten().and_then(|s| s.format(channels - 1, false).ok()).expect("a format of ours");
    let order = &format.order[..channels];
    let slots: Vec<usize> = order.iter().map(|id| order.iter().filter(|other| *other < id).count()).collect();

    // TrueHD's samples are shifted to the right as far as they can be, MLP's have zeros at the end.
    let zeros = 24 - bits;
    let shift = if kind.truehd { zeros.min(7) } else { 0 };
    let noise = |n: usize| if top == 0 { None } else { Some(kind.truehd && n > 0) };
    let mut parts: Vec<Part> = ranges.iter().map(|_| Part { s: Substream::default(), check: 0, coders: Default::default() }).collect();
    let mut units = Vec::new();
    let (restart, same) = apart(kind.truehd);
    let frames = samples.len() / channels;
    for (group, some) in samples.chunks(restart * unit * channels).enumerate() {
        let mut rows: Vec<[i32; ROW]> = vec![[0; ROW]; some.len().div_ceil(unit * channels) * unit];
        for (row, from) in rows.iter_mut().zip(some.chunks_exact(channels)) {
            for (to, slot) in row.iter_mut().zip(&slots) {
                *to = from[*slot] >> 8 >> shift;
            }
        }
        // From the samples to what is stored, and with each step from which substream on it is undone.
        let mut steps = steps(&mut rows.clone(), &ranges, kind.truehd);
        let mut quantiser = [zeros - shift; MAX_CHANNELS];
        if top == 0 && zeros == 0 {
            // The lowest bits past everything, for some channels, as discs with one substream have them.
            for (step, _) in steps.iter_mut().step_by(2) {
                step.bit = 0;
                quantiser[step.dest] = 1;
            }
        }
        for (n, (part, range)) in parts.iter_mut().zip(&ranges).enumerate() {
            let s = &mut part.s;
            let folded = s.check ^ s.check >> 16;
            part.check = (folded ^ folded >> 8) & 0xff;
            s.restart(&Restart {
                min: range.0,
                max: range.1,
                last: range.1,
                second: noise(n) == Some(true),
                time: (group * restart * unit) as u16,
                seed: 0x2_4681 ^ group as u32 * 97,
                places: std::array::from_fn(|i| i),
                ..Default::default()
            });
            s.quantiser = quantiser;
            // A mix may be twice as loud.
            s.output_shift = [shift as i32 - (n < top) as i32; MAX_CHANNELS];
            // The last step is undone first.
            for (m, _) in steps.iter().rev().filter(|s| s.1 <= n) {
                let mut m = *m;
                // A little noise in the mix, as it was to be heard in stereo.
                let from = match noise(n) {
                    Some(second) if m.dest < 2 && n == top => s.last + 1..s.last + if second { 2 } else { 3 },
                    _ => 0..0,
                };
                for from in from {
                    (m.from[m.terms], m.coeffs[m.terms]) = (from as u8, 1 << 11);
                    m.terms += 1;
                    m.dithered = s.second;
                    s.noisy = true;
                }
                s.bypass += (m.bit != NO_BIT) as u32;
                s.matrices[s.matrix_count] = m;
                s.matrix_count += 1;
            }
            let mut left = s.bypass;
            for m in s.matrices[..s.matrix_count].iter_mut().filter(|m| m.bit != NO_BIT) {
                left -= 1;
                m.bit = left;
            }
            part.coders = Default::default();
        }

        // What each substream stores, unit by unit as the noise wants it.
        let mut bypassed = vec![0u16; rows.len()];
        let mut s = parts[top].s.clone();
        for (n, (rows, bypassed)) in rows.chunks_mut(unit).zip(bypassed.chunks_mut(unit)).enumerate() {
            if n > 0 {
                s.next_unit(unit);
            }
            undo(&mut s, rows, bypassed);
        }

        for (n, block) in (0..rows.len()).step_by(unit).enumerate() {
            let number = group * restart + n;
            let last = (number + 1) * unit >= frames;
            let spare = if last { (number + 1) * unit - frames } else { 0 };
            let mut segments = Vec::new();
            for (i, part) in parts.iter_mut().enumerate() {
                let Part { s, check, coders } = part;
                if n > 0 {
                    s.next_unit(unit);
                }
                let rows = &rows[block..];
                let bits = if s.bypass > 0 { &bypassed[block..][..unit] } else { &[0; MAX_UNIT][..unit] };
                let mut w = Writer::default();
                // The first eight rows without a filter, as there is no past.
                let blocks: &[(usize, usize)] = if n == 0 { &[(0, 8), (8, unit)] } else { &[(0, unit)] };
                for (from, to) in blocks.iter().copied() {
                    let mut news: [News; MAX_CHANNELS] = Default::default();
                    for c in s.min..=s.max {
                        let q = s.quantiser[c];
                        let coder = &mut coders[c];
                        let first = n == 0 && from == 0;
                        // Two blocks may not both change it in one unit, and the first has none.
                        if !first && (from > 0 || n % same == 0) {
                            let ahead: Vec<i32> = rows[from..(same * unit).min(rows.len())].iter().map(|r| r[c]).collect();
                            let filter = coder.best_filter(&ahead, q);
                            news[c].filter = (filter != coder.filter).then_some(filter);
                            coder.filter = filter;
                        }
                        let stored = coder.predict(rows[from..to].iter().map(|r| r[c]), q);
                        news[c].residuals = stored.map(|v| v >> q).collect();
                        let (code, size) = Code::best(&news[c].residuals);
                        if first || coder.code.size(&news[c].residuals).is_none_or(|now| now > size + 30) || news[c].filter.is_some() {
                            news[c].code = Some((code, code.offset != coder.code.offset));
                            coder.code = code;
                        }
                    }
                    let first = n == 0 && from == 0;
                    let size = (s.block != to - from).then_some(to - from);
                    let changed = first || size.is_some() || news.iter().any(|n| n.code.is_some());
                    w.put(1, changed as u32);
                    if changed {
                        w.put(1, first as u32);
                        if first {
                            write_restart_header(&mut w, s, *check);
                        }
                        write_parameters(&mut w, s, first, size, &news);
                        s.block = to - from;
                    }
                    for row in from..to {
                        w.put(s.bypass, bits[row] as u32);
                        for c in s.min..=s.max {
                            coders[c].code.write(&mut w, news[c].residuals[row - from]);
                        }
                    }
                    w.put(1, (to == unit) as u32);
                }
                w.align16();
                if last {
                    w.put(18, 0x348d3);
                    w.put(14, if spare > 0 { 0x2000 | spare as u32 } else { 0x1234 });
                }
                let (parity, crc) = sums(&w.data);
                w.data.extend([parity ^ 0xa9, crc]);
                segments.push(w.data);

                // What a decoder of this substream's channels makes of it, for the check.
                let mut made = rows[..unit].to_vec();
                let (mut dither, mut out) = ([0; 256], vec![0; unit * (s.last + 1)]);
                s.rematrix(&mut made, bits, 0, unit, &mut dither);
                s.deliver(&made, &mut out, &std::array::from_fn(|i| i)).expect("a mix that isn't too loud");
                if i == top {
                    let of_it = &samples[(number * unit * channels).min(samples.len())..];
                    let right = of_it.chunks_exact(channels).zip(out.chunks_exact(channels)).all(|(a, b)| slots.iter().zip(b).all(|(s, b)| a[*s] == *b));
                    assert!(right, "unit {number} doesn't come back");
                }
            }
            let mut directory = Vec::new();
            let mut end = 0;
            for s in &segments {
                end += s.len() / 2;
                directory.extend((((n > 0) as u16) << 14 | 1 << 13 | end as u16).to_be_bytes());
            }
            units.push(access_unit((number * unit) as u16, if n == 0 { &sync } else { &[] }, &directory, &segments.concat()));
        }
    }
    units
}

/// What is new for a channel in a block.
#[derive(Default)]
struct News {
    filter: Option<Filter>,
    /// The other one tells whether the offset is new.
    code: Option<(Code, bool)>,
    residuals: Vec<i64>,
}

/// Steps from the samples in `rows` to what is stored, in order, each as the matrix that undoes it, and beside it the first
/// substream that has to. The rows are changed by them.
fn steps(rows: &mut [[i32; ROW]], ranges: &[(usize, usize)], truehd: bool) -> Vec<(Matrix, usize)> {
    let top = ranges.len() - 1;
    // As many as decoders have to be ready for.
    let most = if truehd { 8 } else { 6 };
    let mut steps: Vec<(Matrix, usize)> = Vec::new();
    // `dest` loses so much of the others.
    let mut add = |rows: &mut [[i32; ROW]], level: usize, dest: usize, by: &[(usize, i32)]| {
        let mut m = Matrix { dest, bit: NO_BIT, terms: 1, ..Default::default() };
        (m.from[0], m.coeffs[0]) = (dest as u8, 1 << 14);
        for (c, by) in by.iter().filter(|b| b.1 != 0) {
            (m.from[m.terms], m.coeffs[m.terms]) = (*c as u8, *by);
            m.terms += 1;
        }
        for row in rows.iter_mut() {
            row[dest] -= m.others(row, -1);
        }
        steps.push((m, level));
        steps.len()
    };
    // The mixes: each substream's channels but the first's go into two of those below.
    for n in (1..=top).rev() {
        let (first, last) = ranges[n];
        let below = if ranges[n - 1].1 >= 4 { ranges[n - 1].1 - 1 } else { 0 };
        for side in 0..2 {
            let some: Vec<_> = (first..=last).filter(|c| last == first || (c - first) % 2 == side || last - first > 2 && c - first < 2).map(|c| (c, -5793)).collect();
            add(rows, n, below + side, &some);
        }
    }
    // Then what each channel has in common with others, the lower ones first.
    let mut count = 2 * top;
    for (n, (first, last)) in ranges.iter().enumerate() {
        // Some are left for the substreams above.
        let room = most - 2 * (top - n);
        for dest in (*first).max(1)..=*last {
            if count >= room {
                break;
            }
            let from: Vec<usize> = (0..dest).collect();
            if let Some(by) = common(rows, dest, &from) {
                count = add(rows, n, dest, &by);
            }
        }
    }
    steps
}

/// How much of the channels `from` there is in another one, going by the changes from row to row. None if that is little.
fn common(rows: &[[i32; ROW]], dest: usize, from: &[usize]) -> Option<Vec<(usize, i32)>> {
    let change = |c: usize| rows.windows(2).map(move |r| (r[1][c] - r[0][c]) as f64);
    let columns: Vec<Vec<f64>> = from.iter().map(|c| change(*c).collect()).collect();
    let own: Vec<f64> = change(dest).collect();
    let by = least_squares(&columns, &own)?;
    // The others may count up to twice, all together.
    let sum: f64 = by.iter().map(|b| b.abs()).sum();
    let scale = 16384.0 * if sum > 1.5 { 1.5 / sum } else { 1.0 };
    let before: f64 = own.iter().map(|v| v * v).sum();
    let after: f64 = own.iter().enumerate().map(|(i, v)| (v - columns.iter().zip(&by).map(|(c, b)| c[i] * b).sum::<f64>()).powi(2)).sum();
    (after < 0.97 * before).then(|| from.iter().zip(&by).map(|(c, b)| (*c, (b * scale).round() as i32)).collect())
}

/// The numbers by which `columns` add up to what is closest to `to`. None for silence.
fn least_squares(columns: &[Vec<f64>], to: &[f64]) -> Option<Vec<f64>> {
    let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let n = columns.len();
    let mut m: Vec<Vec<f64>> = columns.iter().map(|a| columns.iter().map(|b| product(a, b)).chain([product(a, to)]).collect()).collect();
    for i in 0..n {
        m[i][i] += 1e-9 * m[i][i] + 1.0;
    }
    if product(to, to) == 0.0 {
        return None;
    }
    // The matrix is symmetric and positive: no need to look for pivots.
    for i in 0..n {
        let (above, below) = m.split_at_mut(i + 1);
        let row = &above[i];
        for other in below {
            let by = other[i] / row[i];
            other[i..].iter_mut().zip(&row[i..]).for_each(|(v, r)| *v -= by * r);
        }
    }
    let mut found = vec![0.0; n];
    for i in (0..n).rev() {
        found[i] = (m[i][n] - (i + 1..n).map(|k| m[i][k] * found[k]).sum::<f64>()) / m[i][i];
    }
    found.iter().all(|v| v.is_finite()).then_some(found)
}

impl Matrix {
    /// What all terms but the channel's own add to it, before its bit.
    fn others(&self, row: &[i32; ROW], mask: i32) -> i32 {
        let sum: i64 = self.from.iter().zip(&self.coeffs).take(self.terms).filter(|(c, _)| **c as usize != self.dest).map(|(c, by)| row[*c as usize] as i64 * *by as i64).sum();
        (sum >> 14) as i32 & mask
    }
}

/// The opposite of `Substream::rematrix` on a unit: from the channels to what is stored of them.
fn undo(s: &mut Substream, rows: &mut [[i32; ROW]], bypassed: &mut [u16]) {
    let (unit, mut dither) = (rows.len(), [0; 256]);
    if s.second {
        s.draw(unit, &mut dither);
    } else if s.noisy {
        let mut noise = [0; MAX_UNIT + 16];
        s.make_noise(unit, &mut noise);
        for (row, v) in rows.iter_mut().zip(&noise) {
            row[s.last + 1] = (*v as i32 >> 8) << s.noise_shift;
            row[s.last + 2] = (*v as i8 as i32) << s.noise_shift;
        }
    }
    for (n, m) in s.matrices[..s.matrix_count].iter().enumerate().rev() {
        if m.dithered {
            for (row, v) in rows.iter_mut().zip(dithered(&dither, s.matrix_count - n, 0, unit)) {
                row[s.last + 1] = v;
            }
        }
        for (row, bypassed) in rows.iter_mut().zip(&mut *bypassed) {
            if m.bit != NO_BIT {
                *bypassed |= (row[m.dest] as u16 & 1) << m.bit;
                row[m.dest] &= -2;
            }
            row[m.dest] -= m.others(row, -1 << s.quantiser[m.dest]);
        }
    }
}

impl Coder {
    /// The filter that leaves the least of `samples`, which come next.
    fn best_filter(&self, samples: &[i32], quantiser: u32) -> Filter {
        let x: Vec<f64> = self.outputs.iter().rev().chain(samples).map(|v| *v as f64).collect();
        // Behind each number the one so many before it, from the eighth on.
        let behind = |of: &[f64], by: usize| of[8 - by..of.len() - by].to_vec();
        let to = &x[8..];
        let past: Vec<Vec<f64>> = (1..=8).map(|by| behind(&x, by)).collect();
        let Some(long) = least_squares(&past, to) else { return Filter::default() };
        let mut errors = vec![0.0; 8];
        errors.extend(to.iter().enumerate().map(|(i, v)| v - past.iter().zip(&long).map(|(p, a)| p[i] * a).sum::<f64>()));
        let errors: Vec<Vec<f64>> = (1..=4).map(|by| behind(&errors, by)).collect();
        let mut best = (f64::MAX, Filter::default());
        for (a, b) in [(8, 0), (6, 2), (7, 1), (4, 4), (5, 3), (0, 0)] {
            let columns: Vec<Vec<f64>> = past[..a].iter().chain(&errors[..b]).cloned().collect();
            let Some(filter) = least_squares(&columns, to).and_then(|c| Filter::rounded(&c, a)) else { continue };
            let left: f64 = Coder { filter, ..*self }.predict(samples.iter().copied(), quantiser).map(|v| (v.unsigned_abs() as f64 + 1.0).log2()).sum();
            if left < best.0 {
                best = (left, filter);
            }
        }
        best.1
    }

    /// The residuals of samples, one by one.
    fn predict<'a>(&'a mut self, samples: impl Iterator<Item = i32> + 'a, quantiser: u32) -> impl Iterator<Item = i64> + 'a {
        let f = self.filter;
        samples.map(move |v| {
            let sum: i64 = f.a.iter().zip(&self.outputs).chain(f.b.iter().zip(&self.errors)).map(|(by, v)| *by as i64 * *v as i64).sum();
            let predicted = sum >> f.shift;
            self.outputs.rotate_right(1);
            self.errors.rotate_right(1);
            (self.outputs[0], self.errors[0]) = (v, (v as i64 - predicted) as i32);
            v as i64 - (predicted & (-1 << quantiser))
        })
    }
}

impl Filter {
    /// `a` numbers for past samples and the others for past errors, as whole ones.
    fn rounded(by: &[f64], a: usize) -> Option<Filter> {
        let most = by.iter().fold(0f64, |m, v| m.max(v.abs()));
        let shift = (8..=14).rev().find(|s| most * (1 << s) as f64 <= 32766.0)?;
        let mut f = Filter { orders: [a, by.len() - a], shift, ..Default::default() };
        let whole = |v: &f64| (v * (1 << shift) as f64).round() as i32;
        f.a.iter_mut().zip(&by[..a]).for_each(|(to, v)| *to = whole(v));
        f.b.iter_mut().zip(&by[a..]).for_each(|(to, v)| *to = whole(v));
        Some(f)
    }
}

impl Code {
    /// The number to look up for a residual, and what is below it.
    fn split(&self, residual: i64) -> (i64, i64) {
        let middle = if self.kind == 0 { 1i64 << self.low >> 1 } else { 4 << self.low >> self.kind };
        let v = residual - self.offset as i64 + middle;
        (v >> self.low, v & ((1 << self.low) - 1))
    }

    /// The bits these residuals take. None if one has no code.
    fn size(&self, residuals: &[i64]) -> Option<usize> {
        let sizes = residuals.iter().map(|v| codes(self.kind, self.split(*v).0).map(|c| c.0 + self.low));
        sizes.sum::<Option<u32>>().map(|s| s as usize)
    }

    /// The best one for some residuals, and the bits they take.
    fn best(residuals: &[i64]) -> (Code, usize) {
        let count = residuals.len() as f64;
        let mean = residuals.iter().sum::<i64>() as f64 / count;
        let away = residuals.iter().map(|v| (*v as f64 - mean).abs()).sum::<f64>() / count;
        // Often there is none on discs either.
        let offset = if mean.abs() > away / 4.0 { mean.clamp(-16384.0, 16383.0).round() as i32 } else { 0 };
        let mut best = (Code::default(), usize::MAX);
        for kind in 0..4 {
            let from = if kind == 0 { 0 } else { (away + 1.0).log2() as u32 };
            let mut some = (from.saturating_sub(2)..=24).filter_map(|low| {
                let code = Code { kind, low, offset };
                Some((code, code.size(residuals)?))
            });
            // From the first that can hold them all, some are longer and one is the best.
            for (code, size) in some.by_ref().take(3) {
                if size < best.1 {
                    best = (code, size);
                }
            }
        }
        assert!(best.1 < usize::MAX, "a residual no code can hold");
        best
    }

    fn write(&self, w: &mut Writer, residual: i64) {
        let (number, low) = self.split(residual);
        let (len, code) = codes(self.kind, number).expect("a code for it");
        w.put(len, code);
        w.put(self.low, low as u32);
    }
}

/// The length and bits of a number's code of some kind. None if it has none.
fn codes(kind: usize, number: i64) -> Option<(u32, u32)> {
    static CODES: std::sync::LazyLock<[[Option<(u32, u32)>; 32]; 4]> = std::sync::LazyLock::new(|| {
        let mut all = [[None; 32]; 4];
        for (kind, codes) in all.iter_mut().enumerate() {
            for (bits, entry) in bits::table(kind).iter().enumerate() {
                let len = *entry as u32 & 63;
                // The longest end with a 1, which the table doesn't ask for.
                codes[((*entry >> 8) + 16) as usize] = Some((len, bits as u32 >> (9 - len) | (len == 9) as u32));
            }
        }
        all
    });
    *usize::try_from(number + 16).ok().and_then(|n| CODES[kind].get(n))?
}

/// The restart header a substream was set up by.
fn write_restart_header(w: &mut Writer, s: &Substream, check: u32) {
    let start = w.len;
    w.put(14, 0x31ea + s.second as u32);
    w.put(16, s.time as u32);
    for v in [s.min, s.max, s.last] {
        w.put(4, v as u32);
    }
    w.put(4, s.noise_shift);
    w.put(23, s.seed);
    w.put(4, s.output_shift[0].max(0) as u32);
    w.put(5, 24);
    w.put(10, 24 << 5 | 24);
    w.put(1, 0);
    w.put(8, check);
    w.put(16, 0);
    (0..=s.last).for_each(|c| w.put(6, c as u32));
    let crc = crc8_bits(&Bits::new(&w.data), start, w.len);
    w.put(8, crc as u32);
}

/// A block's parameters: all there are in the `first` one after a restart header, which has no filters.
fn write_parameters(w: &mut Writer, s: &Substream, first: bool, size: Option<usize>, news: &[News; MAX_CHANNELS]) {
    // What may change stays as it is after a restart header: everything.
    w.put(1, 0);
    w.put(1, size.is_some() as u32);
    size.into_iter().for_each(|size| w.put(9, size as u32));
    w.put(1, first as u32);
    if first {
        w.put(4, s.matrix_count as u32);
        for m in &s.matrices[..s.matrix_count] {
            w.put(4, m.dest as u32);
            w.put(4, 14);
            w.put(1, (m.bit != NO_BIT) as u32);
            for c in 0..s.last + if s.second { 1 } else { 3 } {
                let by = m.from[..m.terms].iter().zip(&m.coeffs).find(|(from, _)| **from as usize == c).map_or(0, |t| *t.1);
                w.put(1, (by != 0) as u32);
                if by != 0 {
                    w.put(16, by as u32 & 0xffff);
                }
            }
            if s.second {
                w.put(4, if m.dithered { m.coeffs[m.terms - 1].ilog2() - 7 } else { 0 });
            }
        }
    }
    let shifted = first && s.output_shift[0] != 0;
    w.put(1, shifted as u32);
    for v in s.output_shift.iter().take(if shifted { s.last + 1 } else { 0 }) {
        w.put(4, *v as u32 & 15);
    }
    let coarse = first && s.quantiser.iter().any(|q| *q != 0);
    w.put(1, coarse as u32);
    for q in s.quantiser.iter().take(if coarse { s.max + 1 } else { 0 }) {
        w.put(4, *q);
    }
    for (new, q) in news[s.min..=s.max].iter().zip(&s.quantiser[s.min..]) {
        w.put(1, new.code.is_some() as u32);
        let Some((code, moved)) = new.code else { continue };
        for (n, by) in [(0, new.filter.as_ref().map(|f| &f.a[..])), (1, new.filter.as_ref().map(|f| &f.b[..]))] {
            w.put(1, by.is_some() as u32);
            let (Some(by), Some(f)) = (by, &new.filter) else { continue };
            w.put(4, f.orders[n] as u32);
            if f.orders[n] == 0 {
                continue;
            }
            let by = &by[..f.orders[n]];
            let width = by.iter().map(|v| 33 - (*v ^ *v >> 31).leading_zeros()).max().unwrap_or(1);
            w.put(4, f.shift);
            w.put(5, width);
            w.put(3, 0);
            by.iter().for_each(|v| w.put(width, *v as u32 & ((1 << width) - 1)));
            // No past errors but its own.
            w.put(1, 0);
        }
        w.put(1, moved as u32);
        if moved {
            w.put(15, code.offset as u32 & 0x7fff);
        }
        w.put(2, code.kind as u32);
        w.put(5, code.low + q);
    }
}
