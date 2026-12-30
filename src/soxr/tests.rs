use super::*;
use std::f64::consts::TAU;

const RATES: [u32; 8] = [44100, 48000, 88200, 96000, 176400, 192000, 352800, 48001];
const PRECISIONS: [u8; 5] = [16, 20, 24, 28, 32];

fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = crate::flac::made::Rng(seed);
    (0..n).map(|_| rng.next() as i64 as f64 / 9223372036854775808. * 0.5).collect()
}

fn all<T: Real + Into<f64> + Goes<T> + Comes<T>>(s: &mut Stream<T>, input: &[T], mut packet: impl FnMut() -> usize) -> Vec<T> {
    let (mut out, mut left) = (Vec::new(), input);
    while !left.is_empty() {
        let (now, later) = left.split_at((packet() * s.channels).min(left.len()));
        out.extend(s.run(Some(now)).unwrap());
        left = later;
    }
    out.extend(s.run(None).unwrap());
    out
}

fn new(channels: usize, from: u32, to: u32, precision: u8, wide: bool) -> Stream<f64> {
    Stream::new(channels, from, to, precision, wide).unwrap()
}

/// Both the portable code and that for vectors, where the processor has them.
fn each_way(run: impl Fn(bool)) {
    run(false);
    if wide() {
        run(true);
    }
}

fn pairs() -> impl Iterator<Item = (u32, u32)> {
    RATES.iter().flat_map(|f| RATES.iter().map(move |t| (*f, *t))).filter(|(f, t)| f != t).chain([(8000, 192000), (11025, 48000), (192000, 8000), (47999, 48000), (3, 2), (1, 7)])
}

#[test]
fn packets_change_nothing() {
    each_way(|wide| {
        for (from, to) in pairs() {
            for precision in [20, 28] {
                let input = noise(12000, 5);
                let mut s = new(1, from, to, precision, wide);
                let whole = all(&mut s, &input, || usize::MAX >> 1);
                assert_eq!(whole.len(), (12000. / (from as f64 / to as f64) + 0.5) as usize, "{from} to {to}");
                let mut sizes = [1, 7, 333, 0, 2000, 64, 5000].into_iter().cycle();
                s.reset().unwrap();
                assert!(all(&mut s, &input, || sizes.next().unwrap()) == whole, "{from} to {to}, {precision} bits, vectors: {wide}");
            }
        }
    });
}

#[test]
fn channels_together_as_one_by_one() {
    each_way(|wide| {
        for (from, to, precision) in [(96000, 48000, 28), (44100, 96000, 20), (352800, 176400, 28), (48000, 44100, 24), (44100, 48001, 32)] {
            let alone: Vec<Vec<f64>> = (0..8).map(|c| noise(9000, 11 + c)).collect();
            let made: Vec<Vec<f64>> = alone.iter().map(|x| all(&mut new(1, from, to, precision, wide), x, || 4096)).collect();
            for ch in [2, 3, 6, 8] {
                let input: Vec<f64> = (0..9000 * ch).map(|i| alone[i % ch][i / ch]).collect();
                let out = all(&mut new(ch, from, to, precision, wide), &input, || 1500);
                assert!(out.len() == made[0].len() * ch && out.iter().enumerate().all(|(i, x)| *x == made[i % ch][i / ch]), "{ch} channels, {from} to {to}");
            }
        }
    });
}

/// The portable code and that for vectors, up to rounding.
#[test]
fn vectors_as_the_plain_code() {
    if !wide() {
        return;
    }
    let input = noise(20000, 3);
    for (from, to) in pairs() {
        for precision in PRECISIONS {
            let (plain, fast) = (all(&mut new(1, from, to, precision, false), &input, || 4096), all(&mut new(1, from, to, precision, true), &input, || 4096));
            let most = plain.iter().zip(&fast).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
            assert!(plain.len() == fast.len() && most < if precision > 20 { 2e-15 } else { 1e-6 }, "{from} to {to}, {precision} bits: {most:e}");
        }
    }
}

#[test]
fn ends_and_beginnings() {
    each_way(|wide| {
        for (from, to) in [(96000, 44100), (44100, 192000), (192000, 48000)] {
            // Nothing, and very little.
            assert!(new(2, from, to, 28, wide).run(None).unwrap().is_empty());
            for n in [1, 2, 3, 50] {
                let mut s = new(2, from, to, 28, wide);
                assert_eq!(all(&mut s, &vec![0.25; 2 * n], || 1).len(), 2 * (n as f64 / (from as f64 / to as f64) + 0.5) as usize);
                // Over is over, until it begins again.
                assert!(s.run(None).unwrap().is_empty() && s.run(Some(&[])).unwrap().is_empty());
                assert!(s.run(Some(&[0., 0.])).is_err());
                s.reset().unwrap();
                assert!(s.run(Some(&[0., 0.])).is_ok());
            }
            // Silence stays silence, beside a channel that isn't.
            let input: Vec<f64> = noise(5000, 9).into_iter().flat_map(|x| [x, 0.]).collect();
            assert!(all(&mut new(2, from, to, 20, wide), &input, || 777).chunks_exact(2).all(|f| f[1] == 0.));
        }
    });
    for (ch, from, to, precision) in [(0, 96000, 48000, 28), (2, 0, 48000, 28), (2, 96000, 0, 28), (2, 48000, 48000, 28), (2, 96000, 48000, 27), (2, 96000, 48000, 0)] {
        assert!(Stream::float(ch, from, to, precision).is_err());
    }
    assert!(Stream::float(2, 96000, 48000, 28).unwrap().run(Some(&[0.; 3])).is_err());
}

/// Rates that nobody has, as a damaged file may.
#[test]
fn extreme_rates() {
    each_way(|wide| {
        for (from, to) in [(1, 192000), (192000, 1), (u32::MAX, 44100), (u32::MAX - 1, u32::MAX), (44100, 1 << 24)] {
            for precision in [16, 32] {
                let Ok(mut s) = Stream::<f64>::new(1, from, to, precision, wide) else { continue };
                let out = s.run(Some(&[0.5; 100])).unwrap();
                assert!(out.iter().all(|x| x.is_finite()));
            }
        }
    });
}

#[test]
fn far_too_much_is_refused() {
    assert!(Stream::<f64>::double(1, 1, 192000, 28).is_err() && Stream::<f32>::float(2, 187, 192000, 20).is_err());
    assert!(Stream::<f32>::float(1, 188, 192000, 20).is_ok());
}

#[test]
fn a_thread_takes_on_any_stream() {
    let input: Vec<f32> = noise(3000, 5).iter().map(|x| *x as f32).collect();
    let mut room = Scratch::default();
    // Some need more room than those before them.
    for (from, to, precision) in [(96000, 48000, 28), (44100, 96000, 28), (352800, 44100, 28), (96000, 48000, 20), (44100, 352800, 20)] {
        let mut s = Stream::float(1, from, to, precision).unwrap();
        s.lanes(input.len()).unwrap().iter_mut().for_each(|l| {
            l.fill(input.len(), &mut room, |at, to| match to {
                Room::Float(to) => to.iter_mut().zip(&input[at..]).for_each(|(to, x)| *to = *x),
                Room::Double(to) => to.iter_mut().zip(&input[at..]).for_each(|(to, x)| *to = f64::from(*x)),
            })
        });
        let got: Vec<f32> = s.made().unwrap();
        assert_eq!(got, Stream::float(1, from, to, precision).unwrap().run(Some(&input)).unwrap(), "{from} to {to}");
    }
}

#[test]
fn designs_are_shared() {
    let (a, b, c) = (new(1, 96000, 32000, 28, false), new(6, 96000, 32000, 28, false), new(1, 96000, 32000, 32, false));
    let design = |s: &Stream<f64>| match &s.engine {
        Engine::Double(e) => Arc::as_ptr(&e.design),
        _ => panic!("28 bits in f32"),
    };
    assert!(design(&a) == design(&b) && design(&a) != design(&c));
}

#[test]
fn pcm_rounding_and_saturation() {
    let step = 1. / 2147483648.;
    let mut input = vec![f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1., 1., 1. - step, 1.2, -1.2, -1. - step / 2., 0., -0., 0.125, -0.25];
    input.extend((-9..9).flat_map(|i| [i as f64 * step / 2., i as f64 * step / 2. + 1e-13, 0.5 + i as f64 * step / 2., -1. - i as f64 * step / 2.]));
    input.extend(noise(1000, 2).iter().map(|x| x * 2.2));
    for x in input {
        assert_eq!(<i32 as Comes<f64>>::of(x), (x * 2147483648.).round_ties_even() as i32, "{x:e}");
        let x = x as f32;
        assert_eq!(<i32 as Comes<f32>>::of(x), (x * 2147483648.).round_ties_even() as i32, "{x:e}");
    }
}

/// Samples of any kind, together or in planes, at any address, as the same in `f64`.
#[test]
fn all_kinds_of_samples() {
    fn compare<T: Real + Into<f64> + Goes<T> + Comes<T>, I: Goes<T>>(ch: usize, wide: bool, input: &[I])
    where
        i32: Comes<T>,
    {
        let frames = input.len() / ch;
        let stream = || Stream::<T>::new(ch, 44100, 48000, 28, wide).unwrap();
        // All 32 bits of whole numbers count, whatever the stream's own kind.
        let own: Vec<f64> = input.iter().map(|x| x.level()).collect();
        let expected: Vec<i32> = all(&mut new(ch, 44100, 48000, 28, wide), &own, || usize::MAX >> 5).into_iter().map(<i32 as Comes<f64>>::of).collect();
        // One byte further than any alignment.
        let bytes = |x: &[I]| {
            let mut b = vec![0u8; size_of_val(x) + 1];
            // SAFETY: as many bytes as they have.
            unsafe { std::ptr::copy_nonoverlapping(x.as_ptr().cast(), b.as_mut_ptr().add(1), b.len() - 1) };
            b
        };
        let packed = bytes(input);
        let planes: Vec<Vec<u8>> = (0..ch).map(|c| bytes(&(0..frames).map(|i| input[i * ch + c]).collect::<Vec<_>>())).collect();
        let planes: Vec<*const I> = planes.iter().map(|p| p[1..].as_ptr().cast()).collect();
        for source in [Input::Frames(packed[1..].as_ptr().cast()), Input::Planes(&planes)] {
            let mut s = stream();
            // SAFETY: all have so many frames.
            let mut out: Vec<i32> = unsafe { s.convert(source, frames).unwrap() };
            out.extend(s.finish::<i32>().unwrap());
            assert!(out == expected);
        }
    }
    each_way(|wide| {
        for ch in [1, 2, 6] {
            let x: Vec<i64> = noise(3000 * ch, 21).iter().map(|x| (x * 1.8e19) as i64).collect();
            compare::<f64, i64>(ch, wide, &x);
            compare::<f64, f64>(ch, wide, &x.iter().map(|x| x.level::<f64>()).collect::<Vec<_>>());
            compare::<f32, i32>(ch, wide, &x.iter().map(|x| (x >> 32) as i32).collect::<Vec<_>>());
            compare::<f32, i16>(ch, wide, &x.iter().map(|x| (x >> 48) as i16).collect::<Vec<_>>());
            compare::<f32, u8>(ch, wide, &x.iter().map(|x| (x >> 56) as u8).collect::<Vec<_>>());
            compare::<f32, f32>(ch, wide, &x.iter().map(|x| *x as f32 / 4e18).collect::<Vec<_>>());
        }
    });
}

/// Vectors for few samples, any step and any number of channels, and for what is no sample at all.
#[test]
fn vectors_at_the_edges() {
    if !wide() {
        return;
    }
    let whole: Vec<i32> = [i32::MIN, i32::MAX, 0, -1, 1].into_iter().chain(noise(200, 4).iter().map(|x| (x * 4e9) as i32)).collect();
    for (step, n) in (1..8usize).flat_map(|step| (0..21usize).map(move |n| (step, n))) {
        let from = whole[..(n * step).saturating_sub(step - 1)].to_vec();
        let (mut doubles, mut floats) = (vec![f64::NAN; n], vec![f32::NAN; n]);
        // SAFETY: there are so many, and the processor has what this takes.
        unsafe {
            samples::take::<i32, f32, f64>(from.as_ptr(), step, n, doubles.as_mut_ptr(), true);
            samples::take::<i32, f32, f32>(from.as_ptr(), step, n, floats.as_mut_ptr(), true);
        }
        let own = || from.iter().step_by(step);
        assert!(own().map(|x| f64::from(*x) / 2147483648.).eq(doubles) && own().map(|x| *x as f32 / 2147483648.).eq(floats), "{n} samples, {step} apart");
    }
    let step = 1. / 2147483648.;
    let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1., -1., 1.3, -1.3, 1. - step, 1. - step / 2., -1. - step, step / 2., 1.5 * step, -step / 2., -1.5 * step, 0., -0., 1e300, -1e300, 0.7, -0.3];
    let odd: Vec<f64> = odd.into_iter().chain(noise(80, 8)).collect();
    let single: Vec<f32> = odd.iter().map(|x| *x as f32).collect();
    fn compare<T, S: Real + Into<f64>>(all: &[S], ch: usize, frames: usize)
    where
        i32: Comes<T>,
    {
        let from: Vec<*const S> = (0..ch).map(|c| all[7 * c..7 * c + frames].as_ptr()).collect();
        let mut to = vec![77; ch * frames];
        // SAFETY: as above.
        let done = unsafe { <i32 as Comes<T>>::rows(&from, frames, to.as_mut_ptr()) };
        assert!(done == frames / 4 * 4 && to[ch * done..].iter().all(|x| *x == 77));
        assert!(to[..ch * done].iter().enumerate().all(|(i, x)| *x == <i32 as Comes<T>>::of(all[7 * (i % ch) + i / ch])), "{ch} channels, {frames} frames");
    }
    for (ch, frames) in (1..12).flat_map(|ch| (0..23).map(move |frames| (ch, frames))) {
        compare::<f64, f64>(&odd, ch, frames);
        compare::<f32, f32>(&single, ch, frames);
        compare::<f32, f64>(&odd, ch, frames);
    }
}

/// Whole numbers of 32 bits lose nothing but by the last rounding.
#[test]
fn rounded_only_at_the_end() {
    for (from, to, precision) in [(44100, 48000, 28), (192000, 96000, 32), (96000, 44100, 24)] {
        let input: Vec<i32> = noise(30000, 33).iter().map(|x| (x * 2147483648.) as i32).collect();
        let exact = all(&mut Stream::double(1, from, to, precision).unwrap(), &input.iter().map(|x| f64::from(*x) / 2147483648.).collect::<Vec<_>>(), || 4096);
        let mut s = Stream::float(1, from, to, precision).unwrap();
        // SAFETY: there are so many.
        let mut got: Vec<i32> = unsafe { s.convert(Input::Frames(input.as_ptr()), input.len()).unwrap() };
        got.extend(s.finish::<i32>().unwrap());
        let floats = all(&mut Stream::float(1, from, to, precision).unwrap(), &input.iter().map(|x| *x as f32 / 2147483648.).collect::<Vec<_>>(), || 4096);
        assert!(got.len() == exact.len() && floats.len() == exact.len());
        // Of full scale.
        let level = |x: &dyn Fn(usize) -> f64| 10. * ((0..exact.len()).map(|i| (x(i) - exact[i]).powi(2)).sum::<f64>() / exact.len() as f64).log10();
        let (now, floats) = (level(&|i| f64::from(got[i]) / 2147483648.), level(&|i| f64::from(floats[i])));
        println!("{from} to {to}, {precision} bits: noise {now:.1} dB, by way of f32 {floats:.1} dB");
        assert!(now < -195. && now < floats, "{from} to {to}, {precision} bits: {now} dB, by way of f32 {floats} dB");
    }
}

fn sine(hz: f64, rate: u32, n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.9 * (hz / rate as f64 * i as f64 % 1. * TAU).sin()).collect()
}

/// Tones that stay come out as they went in, at the same time, and those above half the new rate are gone. Not the ends, where the tones
/// aren't whole.
#[test]
fn sines_stay_and_go() {
    each_way(|wide| {
        for (from, to) in [(96000, 48000), (96000, 44100), (44100, 96000), (48000, 44100), (44100, 192000), (192000, 96000), (352800, 176400), (352800, 44100)] {
            // The ripple allowed, which libsoxr's filters have, and the noise below the tone in dB.
            for (precision, ripple, floor) in [(16, 1e-3, -100.), (20, 1e-3, -125.), (24, 1e-3, -155.), (28, 1e-3, -180.), (32, 1e-3, -200.)] {
                let n = from as usize / 4;
                let half = from.min(to) as f64 / 2.;
                let middle = |y: &[f64]| y.len() / 4..y.len() * 3 / 4;
                for part in [0.02, 0.4, 0.9] {
                    let hz = half * part;
                    let y = all(&mut new(1, from, to, precision, wide), &sine(hz, from, n), || 4096);
                    // The part that is the tone, and what is left without it.
                    let (mut with, mut square, mut left) = (0., 0., 0.);
                    let tone = sine(hz, to, y.len());
                    for i in middle(&y) {
                        with += y[i] * tone[i];
                        square += tone[i] * tone[i];
                    }
                    let gain: f64 = with / square;
                    middle(&y).for_each(|i| left += (y[i] - gain * tone[i]).powi(2));
                    let db = 10. * (left / square).log10();
                    assert!((gain - 1.).abs() < ripple && db < floor, "{from} to {to}, {precision} bits, {hz} Hz: gain {gain}, noise {db} dB");
                }
                for part in [1.0, 1.3, 1.9, 3.7] {
                    let hz = half * part;
                    if hz < from as f64 / 2. {
                        let y = all(&mut new(1, from, to, precision, wide), &sine(hz, from, n), || 4096);
                        let db = 10. * (middle(&y).map(|i| y[i] * y[i]).sum::<f64>() / middle(&y).len() as f64 / 0.405).log10();
                        assert!(db < floor - 8., "{from} to {to}, {precision} bits: {hz} Hz are left with {db} dB");
                    }
                }
            }
        }
    });
}

/// libsoxr itself, if it is there: `BARFOO_SOXR_LIBRARY` names it, else it is looked for as programs are.
#[cfg(any(windows, target_os = "linux"))]
mod reference {
    use super::*;
    use std::ffi::*;

    #[repr(C)]
    struct Io(c_int, c_int, f64, *mut c_void, c_ulong);
    #[repr(C)]
    struct Quality(f64, f64, f64, f64, *mut c_void, c_ulong);
    type Error = *const c_char;
    #[derive(Clone, Copy)]
    struct Library {
        io: unsafe extern "C" fn(c_int, c_int) -> Io,
        quality: unsafe extern "C" fn(c_ulong, c_ulong) -> Quality,
        create: unsafe extern "C" fn(f64, f64, c_uint, *mut Error, *const Io, *const Quality, *const c_void) -> *mut c_void,
        process: unsafe extern "C" fn(*mut c_void, *const f64, usize, *mut usize, *mut f64, usize, *mut usize) -> Error,
        delete: unsafe extern "C" fn(*mut c_void),
    }

    #[cfg(windows)]
    unsafe fn open(name: &CStr) -> *mut c_void {
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        }
        LoadLibraryA(name.as_ptr())
    }
    #[cfg(windows)]
    unsafe fn find(library: *mut c_void, name: &CStr) -> *mut c_void {
        extern "system" {
            fn GetProcAddress(library: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        GetProcAddress(library, name.as_ptr())
    }
    #[cfg(not(windows))]
    unsafe fn open(name: &CStr) -> *mut c_void {
        libc::dlopen(name.as_ptr(), libc::RTLD_NOW)
    }
    #[cfg(not(windows))]
    unsafe fn find(library: *mut c_void, name: &CStr) -> *mut c_void {
        libc::dlsym(library, name.as_ptr())
    }

    impl Library {
        fn new() -> Option<Self> {
            let named = std::env::var("BARFOO_SOXR_LIBRARY").ok().and_then(|n| CString::new(n).ok());
            let name = named.unwrap_or(if cfg!(windows) { c"soxr.dll" } else { c"libsoxr.so.0" }.into());
            // SAFETY: the types are those of soxr.h, version 0.1.
            unsafe {
                let library = open(&name);
                let find = |name| Some(find(library, name)).filter(|f| !f.is_null());
                if library.is_null() {
                    return None;
                }
                Some(Library {
                    io: std::mem::transmute::<*mut c_void, _>(find(c"soxr_io_spec")?),
                    quality: std::mem::transmute::<*mut c_void, _>(find(c"soxr_quality_spec")?),
                    create: std::mem::transmute::<*mut c_void, _>(find(c"soxr_create")?),
                    process: std::mem::transmute::<*mut c_void, _>(find(c"soxr_process")?),
                    delete: std::mem::transmute::<*mut c_void, _>(find(c"soxr_delete")?),
                })
            }
        }

        fn all(&self, from: u32, to: u32, precision: u8, input: &[f64]) -> Vec<f64> {
            let mut out = vec![0.; (input.len() as f64 * to as f64 / from as f64) as usize + 1000];
            // SAFETY: one channel of f64, both buffers as long as said.
            unsafe {
                let (io, quality) = ((self.io)(1, 1), (self.quality)(u32::from(precision / 4 - 1) as c_ulong, 0));
                let stream = (self.create)(from.into(), to.into(), 1, std::ptr::null_mut(), &io, &quality, std::ptr::null());
                assert!(!stream.is_null());
                let (mut a, mut b) = (0, 0);
                assert!((self.process)(stream, input.as_ptr(), input.len(), std::ptr::null_mut(), out.as_mut_ptr(), out.len(), &mut a).is_null());
                assert!((self.process)(stream, std::ptr::null(), 0, std::ptr::null_mut(), out[a..].as_mut_ptr(), out.len() - a, &mut b).is_null());
                (self.delete)(stream);
                out.truncate(a + b);
            }
            out
        }
    }

    #[test]
    fn as_libsoxr() {
        let Some(library) = Library::new() else { return eprintln!("no libsoxr to compare with") };
        let input = noise(20000, 77);
        each_way(|wide| {
            for (from, to) in pairs() {
                for precision in PRECISIONS {
                    let theirs = library.all(from, to, precision, &input);
                    let ours = all(&mut new(1, from, to, precision, wide), &input, || 4096);
                    assert_eq!(ours.len(), theirs.len(), "{from} to {to}, {precision} bits");
                    let most = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
                    assert!(most < if precision > 20 { 2e-15 } else { 1e-6 }, "{from} to {to}, {precision} bits, vectors: {wide}: {most:e}");
                }
            }
        });
    }
}
