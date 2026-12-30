//! `barfoo bench`: times every codec on one thread, on made-up music held in memory (WavPack's in
//! temporary files). The figures are the best of several runs, in multiples of real time.

use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::collections::HashMap;
use std::time::Instant;

pub const USAGE: &str = "bench [names...] [--seconds n] [--core n] [--plain]";

/// What makes each codec take its portable code.
const PLAIN: [&str; 12] = ["BARFOO_DST", "BARFOO_WAVPACK", "BARFOO_MLP", "BARFOO_DTS", "BARFOO_RENDER", "BARFOO_SOXR", "BARFOO_DSD", "BARFOO_ALAC", "BARFOO_TTA", "BARFOO_APE", "BARFOO_TAK", "BARFOO_WMAL"];
/// Set for the process that times the portable code. FLAC's is chosen by the caller.
const PLAIN_ONLY: &str = "BARFOO_BENCH_PLAIN";

struct Bench {
    /// Only lines with one of these in their name, when there are any.
    names: Vec<String>,
    /// How long each line goes on at least, and for how many runs.
    seconds: f64,
    runs: usize,
    plain: bool,
    /// The portable code's figures, where they are asked for.
    beside: Option<HashMap<String, f64>>,
    /// Whether any line was wanted.
    found: Cell<bool>,
}

/// `args`: names, or parts of them, and options as in `USAGE`.
pub fn run(args: &[String]) -> Result<()> {
    let plain = std::env::var_os(PLAIN_ONLY).is_some();
    let mut b = Bench { names: vec![], seconds: 0.4, runs: 5, plain, beside: None, found: Cell::new(false) };
    let (mut core, mut both) = (None, false);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let mut number = || args.next().with_context(|| format!("{a} needs a number"));
        match a.as_str() {
            "--seconds" => b.seconds = number()?.parse().context("--seconds")?,
            "--core" => core = Some(number()?.parse().context("--core")?),
            "--plain" => both = true,
            _ if a.starts_with('-') => bail!("barfoo {USAGE}"),
            _ => b.names.push(a.clone()),
        }
    }
    let core = pin(core)?;
    if !plain {
        println!("{}, {}, {}", processor(core), core.map_or("not kept to one core".into(), |c| format!("core {c}")), paths());
    }
    if both {
        eprintln!("The portable code first...");
        b.beside = Some(portable(&b, core)?);
    }
    if !plain {
        println!("{:44} {:>9}{}", "", "x real time", if both { "   portable" } else { "" });
    }
    b.all();
    // (Not every line has portable code, so for that alone it is no mistake.)
    if !plain && !b.found.get() {
        bail!("no codec's line has {} in its name; barfoo bench without names shows them all", b.names.join(" or "));
    }
    Ok(())
}

/// The portable code's figures. Each codec asks only once which code to take, so another process has to.
fn portable(b: &Bench, core: Option<usize>) -> Result<HashMap<String, f64>> {
    let mut c = std::process::Command::new(std::env::current_exe()?);
    c.arg("bench").args(&b.names).args(["--seconds", &b.seconds.to_string()]).env(PLAIN_ONLY, "1").envs(PLAIN.map(|p| (p, "plain")));
    if let Some(core) = core {
        c.args(["--core", &core.to_string()]);
    }
    let out = c.stderr(std::process::Stdio::inherit()).output()?;
    if !out.status.success() {
        bail!("the portable code: {}", out.status);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text.lines().filter_map(|l| l.rsplit_once(' ')).filter_map(|(name, v)| Some((name.trim().to_string(), v.parse().ok()?))).collect())
}

/// Keep to one core, so that a move to another isn't timed: `wanted`, or else the one it is on. Which.
fn pin(wanted: Option<usize>) -> Result<Option<usize>> {
    #[cfg(windows)]
    let (now, done) = {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn GetCurrentProcessorNumber() -> u32;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // SAFETY: they only take and give numbers.
        unsafe {
            // Not the first core of its own accord: Windows handles most interrupts there.
            let now = wanted.unwrap_or(match GetCurrentProcessorNumber() {
                0 | 1 => 2,
                n => n as usize,
            });
            SetThreadPriority(GetCurrentThread(), 2);
            (now, now < usize::BITS as usize && SetThreadAffinityMask(GetCurrentThread(), 1 << now) != 0)
        }
    };
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let (now, done) = {
        // SAFETY: the kernel writes one number and reads a set of the size given.
        unsafe {
            let mut on: libc::c_uint = 0;
            libc::syscall(libc::SYS_getcpu, &mut on, std::ptr::null_mut::<libc::c_void>(), std::ptr::null_mut::<libc::c_void>());
            let now = wanted.unwrap_or(on as usize);
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let fits = now < libc::CPU_SETSIZE as usize;
            if fits {
                libc::CPU_SET(now, &mut set);
            }
            (now, fits && libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) == 0)
        }
    };
    #[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
    let (now, done) = (wanted.unwrap_or(0), false);
    match wanted {
        Some(core) if !done => bail!("can't run on core {core}"),
        _ => Ok(done.then_some(now)),
    }
}

#[cfg(target_arch = "x86_64")]
fn processor(_: Option<usize>) -> String {
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return "x86-64".into();
    }
    let name: Vec<u8> = (0x8000_0002..=0x8000_0004).map(|n| __cpuid(n)).flat_map(|r| [r.eax, r.ebx, r.ecx, r.edx]).flat_map(u32::to_le_bytes).collect();
    String::from_utf8_lossy(&name).trim_matches(['\0', ' ']).to_string()
}

/// ARM's cores have only numbers, which `/proc/cpuinfo` gives for each.
#[cfg(not(target_arch = "x86_64"))]
fn processor(core: Option<usize>) -> String {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (mut at, mut found) = (None, String::new());
    for (key, value) in info.lines().filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim(), v.trim())) {
        match key {
            "processor" => at = value.parse().ok(),
            "CPU implementer" | "CPU part" if core.is_some() && at == core => found += &format!(" {value}"),
            _ => {}
        }
    }
    format!("{}{found}", std::env::consts::ARCH)
}

/// Which code this processor gets.
#[cfg(target_arch = "x86_64")]
fn paths() -> String {
    use std::is_x86_feature_detected as has;
    let vectors = match (has!("avx2"), has!("avx512f") && has!("avx512vl")) {
        (_, true) => "AVX-512",
        (true, _) => "AVX2",
        _ => "no AVX2",
    };
    format!("{vectors}{}", if crate::flac::slow_vpmulld() { ", with Intel's own code" } else { "" })
}

#[cfg(target_arch = "aarch64")]
fn paths() -> String {
    if crate::flac::in_order() { "NEON for small cores" } else { "NEON for large cores" }.into()
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn paths() -> String {
    if cfg!(target_arch = "arm") { "NEON, 32-bit" } else { "portable code" }.into()
}

impl Bench {
    fn all(&self) {
        flac(self);
        wavpack(self);
        alac(self);
        tta(self);
        ape(self);
        tak(self);
        wmal(self);
        dsd(self);
        dsd_to_pcm(self);
        dst(self);
        mlp(self);
        dts(self);
        soxr(self);
    }

    /// Time `run`, which does `seconds` of music, and print it, if its name is wanted.
    fn time(&self, name: &str, seconds: f64, mut run: impl FnMut()) {
        if !self.wanted(name) {
            return;
        }
        let (mut best, mut runs, begun) = (f64::MAX, 0, Instant::now());
        while runs < self.runs || begun.elapsed().as_secs_f64() < self.seconds {
            let t = Instant::now();
            run();
            best = best.min(t.elapsed().as_secs_f64());
            runs += 1;
        }
        let beside = self.beside.as_ref().and_then(|b| b.get(name)).map_or(String::new(), |v| format!(" {v:12.1}"));
        println!("{name:44} {:9.1}{beside}", seconds / best);
    }

    fn wanted(&self, name: &str) -> bool {
        let wanted = self.names.is_empty() || self.names.iter().any(|w| name.contains(w.as_str()));
        self.found.set(self.found.get() || wanted);
        wanted
    }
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

/// Something like music as DSD: a slow wave through a one-bit modulator, `ch` channels in turn.
pub fn made_dsd(len: usize, ch: usize) -> Vec<u8> {
    let mut x = 1u32;
    let mut state = vec![[0i64; 3]; ch];
    let mut out = Vec::with_capacity(len * ch);
    for _ in 0..len {
        for (c, s) in state.iter_mut().enumerate() {
            let mut byte = 0;
            for _ in 0..8 {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                // A resonator by integers only, so that every machine makes the same.
                s[0] += s[1] >> 9;
                s[1] -= (s[0] >> 9) + if s[0] == 0 && s[1] == 0 { 200_000 + c as i64 } else { 0 };
                let bit = s[2] + s[0] + (x >> 20) as i64 >= 0;
                s[2] += s[0] - if bit { 1 << 20 } else { -(1 << 20) };
                byte = byte << 1 | bit as u8;
            }
            out.push(byte);
        }
    }
    out
}

fn flac(b: &Bench) {
    use crate::flac::{decoder, encoder};
    use std::io::Cursor;
    for (bits, rate) in [(16u32, 44_100u32), (24, 96_000)] {
        let secs = 10;
        let samples = music(rate as usize * secs, 2, bits, rate);
        for level in [0, 5, 8] {
            let name = |what: &str| format!("flac {what} {bits}/{} level {level}", rate / 1000);
            if !b.wanted(&name("encode")) && !b.wanted(&name("decode")) {
                continue;
            }
            let encode = || {
                let mut c = encoder::Config::new(rate, 2, bits);
                (c.level, c.portable_code_only) = (level, b.plain);
                let mut e = encoder::Encoder::new_seekable(Cursor::new(Vec::with_capacity(1 << 24)), c).unwrap();
                samples.chunks(8192).for_each(|s| e.write_interleaved_left_justified(s).unwrap());
                e.finish().unwrap().into_inner()
            };
            let file = encode();
            if b.wanted(&name("encode")) {
                b.time(&name("encode"), secs as f64, || drop(encode()));
            }
            if b.wanted(&name("decode")) {
                let mut out = Vec::new();
                b.time(&name("decode"), secs as f64, || {
                    let o = decoder::Options { verify_md5: true, portable_code_only: b.plain, ..Default::default() };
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

fn wavpack(b: &Bench) {
    use crate::wavpack::{correction, Decoder, Encoder};
    let file = Temporary::new();
    let decode = |name: &str, secs: usize| {
        if b.wanted(name) {
            b.time(name, secs as f64, || {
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
                if !b.wanted(&name("encode")) && !b.wanted(&name("decode")) {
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
                if b.wanted(&name("encode")) {
                    b.time(&name("encode"), secs as f64, encode);
                }
                let _ = std::fs::remove_file(correction(&file.0));
            }
        }
    }
}

const PACKETS: [(u32, usize, u32); 3] = [(16, 2, 44_100), (24, 2, 96_000), (24, 6, 48_000)];

/// What a container says of a stream, and its packets.
type Packets = (crate::demux::Params, Vec<Vec<u8>>);

fn params(codec: crate::demux::Codec, bits: u32, channels: usize, rate: u32, extra: Vec<u8>) -> crate::demux::Params {
    crate::demux::Params { codec: Some(codec), rate, channels: channels as u16, bits: bits as u8, extra, ..Default::default() }
}

/// One of the codecs that all have the same shape: packet by packet, and as many together as it takes at once, where it does.
fn packets(b: &Bench, name: &str, secs: f64, make: impl FnOnce() -> Packets) {
    let names = [name.to_string(), format!("{name}, together")];
    if !names.iter().any(|n| b.wanted(n)) {
        return;
    }
    let (params, packets) = make();
    let packets: Vec<&[u8]> = packets.iter().map(|p| &p[..]).collect();
    let mut d = crate::demux::decoder(&params).unwrap();
    let (mut out, mut done, at_once) = (Vec::new(), Vec::new(), d.at_once());
    let mut frames = 0;
    b.time(&names[0], secs, || {
        d.reset();
        frames = 0;
        for p in &packets {
            out.clear();
            frames += d.decode(p, &mut out).unwrap();
        }
        frames += d.finish(&mut out).unwrap();
    });
    assert!(!b.wanted(&names[0]) || (frames as f64 / f64::from(params.rate) - secs).abs() < 1e-3, "{name}");
    if at_once > 1 {
        b.time(&names[1], secs, || {
            for p in packets.chunks(at_once) {
                out.clear();
                d.decode_many(p, &mut out, &mut done);
                done.drain(..).for_each(|n| assert!(n.is_ok()));
            }
        });
    }
}

fn alac(b: &Bench) {
    use crate::alac::made;
    for (bits, channels, rate) in PACKETS {
        packets(b, &format!("alac {bits}/{} {channels} ch", rate / 1000), 10.0, || {
            let samples = music(rate as usize * 10, channels, bits, rate);
            let (config, all) = made::stream(&made::Shape::usual(8, bits), bits, channels, rate, &samples);
            (params(crate::demux::Codec::Alac, bits, channels, rate, config), all)
        });
    }
}

fn tta(b: &Bench) {
    for (bits, channels, rate) in PACKETS {
        // Eight frames.
        let rows = rate as usize * 256 / 245 * 8;
        packets(b, &format!("tta {bits}/{} {channels} ch", rate / 1000), rows as f64 / rate as f64, || {
            let (head, all) = crate::tta::made::stream(bits, channels, rate, &music(rows, channels, bits, rate));
            (params(crate::demux::Codec::Tta, bits, channels, rate, head), all)
        });
    }
}

fn ape(b: &Bench) {
    use crate::ape::made;
    // As many frames as are decoded together.
    const FRAMES: usize = 1 << 15;
    for (name, version, level, bits, rate) in [
        ("ape fast 2.0 16/44", 3990, 1000, 16, 44_100),
        ("ape normal 2.0 16/44", 3990, 2000, 16, 44_100),
        ("ape normal 2.0 24/96", 3990, 2000, 24, 96_000),
        ("ape high 2.0 16/44", 3990, 3000, 16, 44_100),
        ("ape extra high 2.0 16/44", 3990, 4000, 16, 44_100),
        ("ape insane 2.0 16/44", 3990, 5000, 16, 44_100),
        ("ape 3.97 high 2.0 16/44", 3970, 3000, 16, 44_100),
    ] {
        packets(b, name, FRAMES as f64 * 8.0 / rate as f64, || {
            let plan = made::Plan { version, level, depth: bits, channels: 2, wide: false };
            let samples: Vec<i32> = music(FRAMES * 8, 2, bits, rate).into_iter().map(|v| v >> (32 - bits)).collect();
            let all = samples.chunks(FRAMES * 2).map(|s| made::packet(plan, 0, s)).collect();
            (params(crate::demux::Codec::Ape, bits, 2, rate, plan.config().to_vec()), all)
        });
    }
}

fn tak(b: &Bench) {
    use crate::tak::made::*;
    for (name, bits, rate, channels, taps) in [
        ("tak 2.0 16/44, 12 taps", 16, 44_100, 2, 12),
        ("tak 2.0 16/44, 32 taps", 16, 44_100, 2, 32),
        ("tak 2.0 16/44, 80 taps", 16, 44_100, 2, 80),
        ("tak 2.0 16/44, 160 taps", 16, 44_100, 2, 160),
        ("tak 2.0 16/44, 256 taps", 16, 44_100, 2, 256),
        ("tak 2.0 24/96, 32 taps", 24, 96_000, 2, 32),
        ("tak 2.0 24/96, 160 taps", 24, 96_000, 2, 160),
        ("tak 5.1 24/48, 32 taps", 24, 48_000, 6, 32),
    ] {
        packets(b, name, 5.0, || {
            let s = encode(&music(rate as usize * 5, channels, bits, rate), channels, bits, rate, Way { taps, parts: 2 });
            (params(crate::demux::Codec::Tak, bits, channels, rate, s.config), s.frames)
        });
    }
}

/// With the predictors that Windows' encoder uses at its fastest and at its slowest.
fn wmal(b: &Bench) {
    use crate::wmal::made;
    type Line = (&'static str, u32, usize, u32, &'static [(usize, u32)], bool);
    let lines: [Line; 5] = [
        ("wma lossless 2.0 16/44.1", 44_100, 2, 16, &[(16, 12)], false),
        ("wma lossless 2.0 16/44.1 slowest", 44_100, 2, 16, &[(64, 12), (16, 11)], true),
        ("wma lossless 2.0 24/96", 96_000, 2, 24, &[(8, 12)], false),
        ("wma lossless 2.0 24/96 slowest", 96_000, 2, 24, &[(16, 12), (8, 11)], true),
        ("wma lossless 5.1 24/96", 96_000, 6, 24, &[(8, 12)], false),
    ];
    for (name, rate, channels, bits, predictors, joint) in lines {
        packets(b, name, 3.0, || {
            let shape = made::Shape { rate, channels, bits, mask: [3, 0x3f][(channels == 6) as usize], flags: 0x1a1, block: 12288 };
            let all = made::as_windows(&music(3 * rate as usize, channels, bits, rate), shape.clone(), predictors, joint);
            let config = params(crate::demux::Codec::WmaLossless, bits, channels, rate, shape.extra());
            (crate::demux::Params { block: shape.block as u32, ..config }, all.into_iter().map(|p| p.data).collect())
        });
    }
}

fn dsd(b: &Bench) {
    // `BARFOO_WAVPACK` leaves DSD alone.
    if b.plain {
        return;
    }
    use crate::wavpack::{Decoder, DsdEncoder};
    let file = Temporary::new();
    let secs = 4;
    let bytes = self::made_dsd(352_800 * secs, 2);
    for (high, mode) in [(false, "fast"), (true, "high")] {
        let name = |what: &str| format!("wavpack dsd64 {what} {mode}");
        if !b.wanted(&name("encode")) && !b.wanted(&name("decode")) {
            continue;
        }
        let encode = || {
            let mut e = DsdEncoder::new(file.create(), &[0, 1], 3, 352_800, high).unwrap();
            bytes.chunks(8192).for_each(|b| e.write(b).unwrap());
            e.finish().unwrap();
        };
        encode();
        if b.wanted(&name("decode")) {
            b.time(&name("decode"), secs as f64, || {
                let mut d = Decoder::open(&file.0).unwrap().unwrap();
                while d.read().unwrap() {
                    d.dsd.clear();
                }
            });
        }
        if b.wanted(&name("encode")) {
            b.time(&name("encode"), secs as f64, encode);
        }
    }
}

/// `music` as DSD64 from a second-order modulator, `ch` channels in turn: the noise is that of a real one, which counts
/// where samples are rounded.
fn modulated(seconds: usize, ch: usize) -> Vec<u8> {
    const ONE: i64 = 1 << 31;
    let mut state = vec![[0i64; 2]; ch];
    music(352_800 * seconds, ch, 24, 352_800)
        .chunks_exact(ch)
        .flat_map(|frame| {
            frame.iter().zip(&mut state).map(|(&v, [a, b])| {
                (0..8).fold(0, |byte, _| {
                    let bit = *b >= 0;
                    let out = if bit { ONE } else { -ONE };
                    *a += v as i64 - out;
                    *b += *a - out / 2;
                    byte << 1 | bit as u8
                })
            }).collect::<Vec<_>>()
        })
        .collect()
}

fn dsd_to_pcm(b: &Bench) {
    use crate::dsdpcm::{DsdPcm, Layout};
    let secs = 2;
    for channels in [2, 6] {
        let name = |khz: &str| format!("dsd64 {channels} ch to pcm {khz}");
        let lines = [(352_800, name("352.8")), (176_400, name("176.4, 28 bits"))];
        if !lines.iter().any(|(_, name)| b.wanted(name)) {
            continue;
        }
        // As a disc has it: 75 frames a second.
        let bytes = modulated(secs, channels);
        for (rate, name) in lines {
            let mut d = DsdPcm::new(Layout::PLAIN, channels, 352_800, rate, 1.0, true, 28).unwrap();
            b.time(&name, secs as f64, || {
                d.reset().unwrap();
                for frame in bytes.chunks(4704 * channels) {
                    d.packets.push(frame.to_vec());
                    d.convert().unwrap();
                }
                d.rest().unwrap();
            });
        }
    }
}

fn dst(b: &Bench) {
    use crate::dst::{made::frames, DstDecoder, DstFrames};
    for channels in [2, 6] {
        let count = 120;
        let frames = frames(channels, count);
        let name = format!("dst dsd64 {channels} ch, frame by frame");
        if b.wanted(&name) {
            let mut d = DstDecoder::new(channels, 4704);
            let mut out = vec![0; d.frame_bytes()];
            b.time(&name, count as f64 / 75.0, || frames.iter().for_each(|f| drop(d.decode(f, &mut out))));
        }
        let name = format!("dst dsd64 {channels} ch, together");
        if b.wanted(&name) {
            let mut d = DstFrames::new(channels, 4704);
            b.time(&name, count as f64 / 75.0, || frames.chunks(d.at_once()).for_each(|f| drop(d.decode(f))));
        }
    }
}

fn mlp(b: &Bench) {
    use crate::mlp::{made::*, Decoder};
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
        b.time(name, secs, || {
            run();
        });
    };
    let truehd = |eight, substreams| Kind { truehd: true, six: 0xf, eight, substreams, ..MLP };
    for (name, kind, rate_code, assignment, channels, bits) in [
        ("mlp encoded 2.0 16/44", Kind { substreams: 1, ..MLP }, 8, 1, 2, 16),
        ("mlp encoded 5.1 24/96", Kind { substreams: 2, ..MLP }, 1, 12, 6, 24),
        ("truehd encoded 5.1 24/48", truehd(0xf, 2), 0, 0, 6, 24),
        ("truehd encoded 7.1 24/48", truehd(0x4f, 3), 0, 0, 8, 24),
    ] {
        if b.wanted(name) {
            let rate = if rate_code == 8 { 44_100 } else { 48_000 << rate_code };
            decode(name, &encoded(kind, assignment, rate_code, bits, &music(rate * 5, channels, bits, rate as u32)), false);
        }
    }
    for (name, rate_code, assignment) in [("mlp disc-like 2.0 48", 0, 1), ("mlp disc-like 5.1 96", 1, 12)] {
        if b.wanted(name) {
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
    let layouts = ["2.0", "7.1.4", "headphones"];
    if ["truehd without its objects", "atmos objects only"].iter().any(|n| b.wanted(n)) || layouts.iter().any(|l| b.wanted(&format!("atmos {l}"))) {
        let units = random_stream(&mut rng, Plan { rate_code: 0, assignment: 0, units: 3000, spare: 0, loud: false, kind });
        decode("truehd without its objects", &units, false);
        decode("atmos objects only", &units, true);
        for layout in layouts {
            let mut out = Vec::new();
            b.time(&format!("atmos {layout}"), 3000.0 / 1200.0, || {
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

fn dts(b: &Bench) {
    use crate::dts::{made::for_a_file, Decoder};
    for (name, seed) in [("dts-hd 7.1 24/48", 1), ("dts-hd 7.1 24/96", 2), ("dts-hd 7.1 24/96 two bands", 4)] {
        if !b.wanted(name) {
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
        b.time(name, secs, || {
            run();
        });
    }
}

/// Changes of rate alone, in packets as a decoder gives. One channel of 352.8 kHz is the DSD path's.
fn soxr(b: &Bench) {
    use crate::soxr::Stream;
    let secs = 2;
    for (from, to) in [(96_000, 48_000), (96_000, 44_100), (44_100, 96_000), (48_000, 44_100), (192_000, 96_000), (352_800, 176_400), (352_800, 44_100)] {
        let khz = |rate: u32| f64::from(rate) / 1000.;
        for channels in [1, 2] {
            let lines = [20, 28, 32].map(|bits| (bits, format!("soxr {} to {}, {channels} ch, {bits} bits", khz(from), khz(to))));
            if !lines.iter().any(|(_, name)| b.wanted(name)) {
                continue;
            }
            let samples: Vec<f32> = music(from as usize * secs, channels, 24, from).iter().map(|x| *x as f32 / 2147483648.).collect();
            for (bits, name) in lines {
                let mut s = Stream::float(channels, from, to, bits).unwrap();
                b.time(&name, secs as f64, || {
                    s.reset().unwrap();
                    for packet in samples.chunks(4096 * channels) {
                        s.run(Some(packet)).unwrap();
                    }
                    s.run(None).unwrap();
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    /// Every line runs, and what is decoded is right where the codec can tell.
    #[test]
    fn all_codecs_can_be_timed() {
        for plain in [false, true] {
            super::Bench { names: vec![], seconds: 0.0, runs: 1, plain, beside: None, found: Default::default() }.all();
        }
    }
}
