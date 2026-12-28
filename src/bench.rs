//! Times every codec on one thread, on made-up music held in memory (WavPack's in temporary files):
//!
//! `cargo test --release bench::codecs -- --ignored --nocapture --test-threads 1`
//!
//! `BARFOO_BENCH=wavpack` runs only the lines with that in their name. The figures are the best of
//! several runs, in multiples of real time; `BARFOO_BENCH_SECONDS` is how long each line goes on, and
//! `BARFOO_BENCH_CORE` where (on Windows). `BARFOO_DST` and the like (see CLAUDE.md) set to `plain`
//! give the portable code's.

use std::time::Instant;

/// Keep to one core, so that a move to another isn't timed.
fn pin() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // Not the first core, where Windows handles most interrupts.
        // Safety: they only take numbers. If one fails the figures are less steady, no more.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), 1 << setting("BARFOO_BENCH_CORE", 4.0) as usize);
            SetThreadPriority(GetCurrentThread(), 2);
        }
    }
}

fn setting(name: &str, usual: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(usual)
}

/// Time `run`, which does `seconds` of music, and print it, if its name is wanted.
fn time(name: &str, seconds: f64, mut run: impl FnMut()) {
    let (mut best, mut runs, begun) = (f64::MAX, 0, Instant::now());
    while runs < 5 || begun.elapsed().as_secs_f64() < setting("BARFOO_BENCH_SECONDS", 0.4) {
        let t = Instant::now();
        run();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    println!("{name:44} {:9.1}", seconds / best);
}

fn wanted(name: &str) -> bool {
    std::env::var("BARFOO_BENCH").map_or(true, |w| w.split(',').any(|w| name.contains(w)))
}

/// Notes with overtones that fade, over a little noise, left-justified. The channels are alike, not the same.
pub fn music(frames: usize, channels: usize, bits: u32, rate: u32) -> Vec<i32> {
    let mut out = Vec::with_capacity(frames * channels);
    let mut x = 1u32;
    let beat = rate as usize / 4;
    let mut phases = [[0f64; 6]; 3];
    for i in 0..frames {
        let mut parts = [0f64; 3];
        for (v, (part, phases)) in parts.iter_mut().zip(&mut phases).enumerate() {
            let at = i + v * beat / 3;
            let note = [0, 7, 3, 10, 5, 12, 2, 8][(at / beat * (v + 1)) % 8] as f64;
            let step = std::f64::consts::TAU * 110.0 * (1 << v) as f64 * 2f64.powf(note / 12.0) / rate as f64;
            let fade = (-3.0 * (at % beat) as f64 / beat as f64).exp();
            for (h, p) in phases.iter_mut().enumerate() {
                *p += step * (h + 1) as f64;
                *part += p.sin() * fade.powi(h as i32 + 1) / (h + 1) as f64;
            }
        }
        for c in 0..channels {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((x >> 8) as f64 / (1 << 23) as f64 - 1.0) * 0.002;
            let at = c as f64 / channels as f64;
            let v = parts[0] * 0.15 + parts[1] * (0.2 - 0.1 * at) + parts[2] * (0.08 + 0.1 * at) + noise;
            out.push(((v * (1u32 << (bits - 1)) as f64) as i32) << (32 - bits));
        }
    }
    out
}

#[test]
#[ignore]
fn codecs() {
    pin();
    crate::decode::init();
    flac();
    wavpack();
    dsd();
    dst();
    mlp();
    dts();
}

fn flac() {
    use crate::flac::{decoder, encoder};
    use std::io::Cursor;
    for (bits, rate) in [(16u32, 44_100u32), (24, 96_000)] {
        let secs = 10;
        let samples = music(rate as usize * secs, 2, bits, rate);
        for level in [0, 5, 8] {
            for portable in [false, true] {
                let name = |what: &str| format!("flac {what} {bits}/{} level {level}{}", rate / 1000, if portable { " plain" } else { "" });
                if !wanted(&name("encode")) && !wanted(&name("decode")) {
                    continue;
                }
                let encode = || {
                    let mut c = encoder::Config::new(rate, 2, bits);
                    (c.level, c.portable_code_only) = (level, portable);
                    let mut e = encoder::Encoder::new_seekable(Cursor::new(Vec::with_capacity(1 << 24)), c).unwrap();
                    samples.chunks(8192).for_each(|s| e.write_interleaved_left_justified(s).unwrap());
                    e.finish().unwrap().into_inner()
                };
                let file = encode();
                if wanted(&name("encode")) {
                    time(&name("encode"), secs as f64, || drop(encode()));
                }
                if wanted(&name("decode")) {
                    let mut out = Vec::new();
                    time(&name("decode"), secs as f64, || {
                        let o = decoder::Options { verify_md5: true, portable_code_only: portable, ..Default::default() };
                        let mut d = decoder::Decoder::with_options(&file[..], o).unwrap();
                        while d.read_interleaved(&mut out, decoder::Justify::Left).unwrap().is_some() {
                            out.clear();
                        }
                        assert_eq!(d.md5_matches(), Some(true));
                    });
                }
            }
        }
    }
}

/// Files that go when this does.
struct Temporary(String);
impl Temporary {
    fn new() -> Self {
        Temporary(std::env::temp_dir().join(format!("barfoo-bench-{}.wv", std::process::id())).to_str().unwrap().into())
    }
    fn create(&self) -> std::fs::File {
        std::fs::File::create(&self.0).unwrap()
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(crate::wavpack::correction(&self.0));
    }
}

fn wavpack() {
    use crate::wavpack::{correction, Decoder, Encoder};
    let file = Temporary::new();
    let decode = |name: &str, secs: usize| {
        if wanted(name) {
            time(name, secs as f64, || {
                let mut d = Decoder::open(&file.0).unwrap().unwrap();
                while d.read().unwrap() {
                    d.data.clear();
                }
            });
        }
    };
    let modes = ["fast", "normal", "high", "very high", "extra"];
    for (bits, rate, kbps) in [(16u32, 44_100u32, 320), (24, 96_000, 900)] {
        let secs = 10;
        let samples = music(rate as usize * secs, 2, bits, rate);
        // Lossless, hybrid, and hybrid with a correction file.
        for (kind, hybrid, exact) in [("wavpack", false, false), ("wavpack hybrid", true, false), ("wavpack hybrid+wvc", true, true)] {
            for (quality, mode) in modes.iter().enumerate().take(if hybrid { 4 } else { 5 }) {
                let name = |what: &str| format!("{kind} {what} {bits}/{} {mode}", rate / 1000);
                if !wanted(&name("encode")) && !wanted(&name("decode")) {
                    continue;
                }
                let secs = if quality == 4 { 2 } else { secs };
                let samples = &samples[..secs * rate as usize * 2];
                let encode = || {
                    let mut e = Encoder::new(file.create(), &[0, 1], 3, bits as u8, rate, quality).unwrap();
                    if hybrid {
                        e = e.hybrid(kbps, exact.then(|| std::fs::File::create(correction(&file.0)).unwrap()));
                    }
                    samples.chunks(8192).for_each(|s| e.write(s).unwrap());
                    e.finish().unwrap();
                };
                encode();
                decode(&name("decode"), secs);
                if wanted(&name("encode")) {
                    time(&name("encode"), secs as f64, encode);
                }
                let _ = std::fs::remove_file(correction(&file.0));
            }
        }
    }
}

fn dsd() {
    use crate::wavpack::{Decoder, DsdEncoder};
    let file = Temporary::new();
    let secs = 4;
    let bytes = crate::wavpack::tests::dsd(352_800 * secs, 2);
    for (high, mode) in [(false, "fast"), (true, "high")] {
        let name = |what: &str| format!("wavpack dsd64 {what} {mode}");
        if !wanted(&name("encode")) && !wanted(&name("decode")) {
            continue;
        }
        let encode = || {
            let mut e = DsdEncoder::new(file.create(), &[0, 1], 3, 352_800, high).unwrap();
            bytes.chunks(8192).for_each(|b| e.write(b).unwrap());
            e.finish().unwrap();
        };
        encode();
        if wanted(&name("decode")) {
            time(&name("decode"), secs as f64, || {
                let mut d = Decoder::open(&file.0).unwrap().unwrap();
                while d.read().unwrap() {
                    d.dsd.clear();
                }
            });
        }
        if wanted(&name("encode")) {
            time(&name("encode"), secs as f64, encode);
        }
    }
}

fn dst() {
    use crate::dst::{tests::frames, DstDecoder, DstFrames};
    for channels in [2, 6] {
        let count = 120;
        let frames = frames(channels, count);
        let name = format!("dst dsd64 {channels} ch, frame by frame");
        if wanted(&name) {
            let mut d = DstDecoder::new(channels, 4704);
            let mut out = vec![0; d.frame_bytes()];
            time(&name, count as f64 / 75.0, || frames.iter().for_each(|f| drop(d.decode(f, &mut out))));
        }
        let name = format!("dst dsd64 {channels} ch, together");
        if wanted(&name) {
            let mut d = DstFrames::new(channels, 4704);
            time(&name, count as f64 / 75.0, || frames.chunks(d.at_once()).for_each(|f| drop(d.decode(f))));
        }
    }
}

fn mlp() {
    use crate::mlp::{tests::*, Decoder};
    use ffmpeg_next::ChannelLayout;
    let decode = |name: &str, units: &[Vec<u8>], objects: bool| {
        let mut out = Vec::new();
        let mut run = || {
            let mut d = if objects { Decoder::with_objects() } else { Decoder::new() };
            let mut samples = 0;
            for u in units {
                samples += d.decode(u, &mut out).unwrap();
                out.clear();
            }
            samples as f64 / d.format().unwrap().rate as f64
        };
        let secs = run();
        time(name, secs, || {
            run();
        });
    };
    for (name, truehd, rate, layout, wide) in [
        ("mlp encoded 2.0 16/44", false, 44_100, ChannelLayout::STEREO, false),
        ("mlp encoded 5.1 24/96", false, 96_000, ChannelLayout::_5POINT1, true),
        ("truehd encoded 5.1 24/48", true, 48_000, ChannelLayout::_5POINT1, true),
    ] {
        if wanted(name) {
            match encoded(truehd, rate, layout, wide, rate as usize * 5) {
                Some((units, _)) => decode(name, &units, false),
                None => println!("{name}: FFmpeg can't"),
            }
        }
    }
    for (name, rate_code, assignment) in [("mlp disc-like 2.0 48", 0, 1), ("mlp disc-like 5.1 96", 1, 12)] {
        if wanted(name) {
            let units = random_stream(&mut Rng(7), Plan { rate_code, assignment, units: 3000, spare: 0, loud: false, kind: MLP });
            decode(name, &units, false);
        }
    }
    let mut rng = Rng(7);
    let kind = loop {
        let k = Kind::atmos(&mut rng);
        if k.objects == 16 && !k.alone {
            break k;
        }
    };
    if wanted("truehd") || wanted("atmos") {
        let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 3000, spare: 0, loud: false, kind });
        decode("truehd without its objects", &units, false);
        decode("atmos objects only", &units, true);
        for layout in ["2.0", "7.1.4", "headphones"] {
            let mut out = Vec::new();
            time(&format!("atmos {layout}"), 3000.0 / 1200.0, || {
                let mut d = Decoder::with_objects();
                let mut r = crate::atmos::Renderer::new(layout, 48_000).unwrap();
                for u in &units {
                    let n = d.decode(u, &mut out).unwrap();
                    out.clear();
                    let (f, o) = (d.format().unwrap(), d.objects().unwrap());
                    r.render(&o.samples[..f.channels()], f.objects.unwrap(), &o.metadata, f.unit(), n, &mut out);
                    out.clear();
                }
            });
        }
    }
}

fn dts() {
    use crate::dts::{tests::for_a_file, Decoder};
    for (name, seed) in [("dts-hd 7.1 24/48", 1), ("dts-hd 7.1 24/96", 2), ("dts-hd 7.1 24/96 two bands", 4)] {
        if !wanted(name) {
            continue;
        }
        let packets = for_a_file(seed, 300);
        let mut out = Vec::new();
        let mut run = || {
            let (mut d, mut samples) = (Decoder::new(), 0);
            for p in &packets {
                samples += d.decode(p, &mut out).unwrap().samples;
                out.clear();
            }
            samples as f64 / d.format().unwrap().rate as f64
        };
        let secs = run();
        time(name, secs, || {
            run();
        });
    }
}
