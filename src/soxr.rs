//! Rate changes use libsoxr. Linux loads it on demand. Windows ships
//! the DLL alongside Barfoo and Android links it statically.
use anyhow::{ensure, Context, Result};
use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr};
use std::ptr::{null, null_mut, NonNull};
use std::sync::OnceLock;

type Handle = *mut c_void;
type Error = *const c_char;

// libsoxr's public soxr.h ABI. Use the library's constructors for its defaults.
#[repr(C)]
struct Io {
    input: c_int,
    output: c_int,
    scale: f64,
    reserved: *mut c_void,
    flags: c_ulong,
}

#[repr(C)]
struct Quality {
    precision: f64,
    phase: f64,
    passband: f64,
    stopband: f64,
    reserved: *mut c_void,
    flags: c_ulong,
}

macro_rules! api {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {
        struct Api {
            $($name: unsafe extern "C" fn($($ty),*) -> $ret,)+
            #[cfg(not(any(windows, target_os = "android")))]
            _library: libloading::Library,
        }

        #[cfg(any(windows, target_os = "android"))]
        fn load() -> Option<Api> {
            #[cfg_attr(windows, link(name = "soxr"))]
            #[cfg_attr(target_os = "android", link(name = "soxr", kind = "static"))]
            extern "C" { $(fn $name($($arg: $ty),*) -> $ret;)+ }
            Some(Api { $($name,)+ })
        }

        #[cfg(not(any(windows, target_os = "android")))]
        fn load() -> Option<Api> {
            // SAFETY: retain the library for the lifetime of all the function pointers.
            unsafe {
                let library = libloading::Library::new("libsoxr.so.0").ok()?;
                Some(Api {
                    $($name: *library.get(stringify!($name).as_bytes()).ok()?,)+
                    _library: library,
                })
            }
        }
    };
}

api! {
    soxr_io_spec(input: c_int, output: c_int) -> Io;
    soxr_quality_spec(recipe: c_ulong, flags: c_ulong) -> Quality;
    soxr_create(from: f64, to: f64, channels: c_uint, error: *mut Error, io: *const Io, quality: *const Quality, runtime: *const c_void) -> Handle;
    soxr_process(ctx: Handle, input: *const c_void, frames: usize, used: *mut usize, output: *mut c_void, capacity: usize, written: *mut usize) -> Error;
    soxr_delay(ctx: Handle) -> f64;
    soxr_clear(ctx: Handle) -> Error;
    soxr_delete(ctx: Handle) -> ();
}

pub(crate) struct Stream<T> {
    api: &'static Api,
    ctx: NonNull<c_void>,
    channels: usize,
    ratio: f64,
    /// The channels one after another, going in and coming out. Kept for its memory.
    planes: Vec<T>,
}

// Each stream has exclusive ownership of its filter state.
unsafe impl<T: Send> Send for Stream<T> {}

impl Stream<f32> {
    pub fn float(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::create(channels, from, to, precision, 4) // SOXR_FLOAT32_S
    }
}

impl Stream<f64> {
    pub fn double(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::create(channels, from, to, precision, 5) // SOXR_FLOAT64_S
    }
}

fn check(error: Error) -> Result<()> {
    // SAFETY: libsoxr returns a null pointer or a NUL-terminated diagnostic.
    ensure!(error.is_null(), "SoX resampling failed: {}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    Ok(())
}

/// Interleaved samples to one plane after another.
fn split<T: Copy>(from: &[T], ch: usize, to: &mut [T]) {
    let frames = from.len() / ch;
    if frames == 0 {
        return;
    }
    if ch == 2 {
        let (left, right) = to.split_at_mut(frames);
        for ((f, l), r) in from.chunks_exact(2).zip(left).zip(right) {
            (*l, *r) = (f[0], f[1]);
        }
        return;
    }
    for (c, plane) in to.chunks_exact_mut(frames).enumerate() {
        for (f, t) in from.chunks_exact(ch).zip(plane) {
            *t = f[c];
        }
    }
}

/// Planes that begin `stride` samples apart to interleaved ones, as many as `to` holds.
fn join<T: Copy>(from: &[T], stride: usize, ch: usize, to: &mut [T]) {
    if ch == 2 {
        for ((t, l), r) in to.chunks_exact_mut(2).zip(from).zip(&from[stride..]) {
            (t[0], t[1]) = (*l, *r);
        }
        return;
    }
    for c in 0..ch {
        for (t, f) in to.chunks_exact_mut(ch).zip(&from[c * stride..]) {
            t[c] = *f;
        }
    }
}

impl<T: Copy + Default> Stream<T> {
    fn create(channels: usize, from: u32, to: u32, precision: u8, format: c_int) -> Result<Self> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        ensure!(channels > 0 && from > 0 && to > 0 && from != to, "invalid resampling parameters");
        let api = API.get_or_init(load).as_ref().context("sample rate conversion requires libsoxr, which could not be loaded")?;
        let mut error = null();
        // SAFETY: the two typed constructors select matching sample formats, a plane for each channel.
        let ctx = unsafe {
            let io = (api.soxr_io_spec)(format, format);
            // SOXR_16_BITQ through SOXR_32_BITQ, linear phase.
            let recipe = match precision { 16 => 3, 20 => 4, 24 => 5, 28 => 6, 32 => 7, _ => anyhow::bail!("unsupported SoX precision: {precision}") };
            let quality = (api.soxr_quality_spec)(recipe, 0);
            (api.soxr_create)(from.into(), to.into(), channels.try_into()?, &mut error, &io, &quality, null())
        };
        check(error)?;
        Ok(Self { api, ctx: NonNull::new(ctx).context("cannot create SoX resampler")?, channels, ratio: to as f64 / from as f64, planes: Vec::new() })
    }

    pub fn reset(&mut self) -> Result<()> {
        // SAFETY: exclusive access to a live stream.
        check(unsafe { (self.api.soxr_clear)(self.ctx.as_ptr()) })
    }

    /// A missing input ends the stream. A zero-length packet does not.
    pub fn run(&mut self, data: Option<&[T]>) -> Result<Vec<T>> {
        let input = data.unwrap_or_default();
        ensure!(input.len() % self.channels == 0, "incomplete PCM frame");
        if data.is_some() && input.is_empty() {
            return Ok(Vec::new());
        }
        let frames = input.len() / self.channels;
        let ctx = self.ctx.as_ptr();
        // SAFETY: this is our own live handle. Delay counts output frames.
        let delay = unsafe { (self.api.soxr_delay)(ctx) };
        let cap = (frames as f64 * self.ratio + delay + 1.5) as usize;
        let ch = self.channels;
        let count = cap.checked_mul(ch).context("resampler output too large")?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)?;
        // Mono needs no planes of its own. libsoxr takes interleaved channels too, but is slower with them.
        let (source, target) = if ch == 1 {
            out.resize(count, T::default());
            (input, &mut out[..])
        } else {
            let total = input.len().checked_add(count).context("resampler output too large")?;
            if self.planes.len() < total {
                self.planes.try_reserve(total - self.planes.len())?;
                self.planes.resize(total, T::default());
            }
            let (source, target) = self.planes[..total].split_at_mut(input.len());
            split(input, ch, source);
            (&*source, target)
        };
        let from: Vec<*const T> = (0..ch).map(|c| source[c * frames..].as_ptr()).collect();
        let to: Vec<*mut T> = target.chunks_exact_mut(cap).map(|plane| plane.as_mut_ptr()).collect();
        let mut written = 0;
        let ptr = data.map_or(null(), |_| from.as_ptr().cast());
        // SAFETY: there is a plane for each channel, of `frames` samples going in and room for `cap` coming out.
        // A null input count pointer asks libsoxr to accept the entire packet.
        check(unsafe {
            (self.api.soxr_process)(ctx, ptr, frames, null_mut(), to.as_ptr().cast_mut().cast(), cap, &mut written)
        })?;
        if ch == 1 {
            out.truncate(written);
        } else {
            out.resize(written * ch, T::default());
            join(&self.planes[input.len()..], cap, ch, &mut out);
        }
        Ok(out)
    }
}

impl<T> Drop for Stream<T> {
    fn drop(&mut self) {
        // SAFETY: this is the owning handle, released exactly once.
        unsafe { (self.api.soxr_delete)(self.ctx.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_together_as_one_by_one() {
        for ch in [2usize, 3, 6, 8] {
            let input: Vec<f32> = (0..ch * 20_000).map(|i| (i as i32).wrapping_mul(897_321_123) as f32 / 4294967296.).collect();
            let run = |data: &[f32], ch: usize| {
                let mut s = Stream::float(ch, 96_000, 44_100, 28).unwrap();
                let mut all = Vec::new();
                // Packets of different lengths, one of them empty.
                let mut at = 0;
                for n in [1, 5000, 0, 7, 4096, 9000, 20_000] {
                    let end = (at + n).min(20_000);
                    all.extend(s.run(Some(&data[at * ch..end * ch])).unwrap());
                    at = end;
                }
                all.extend(s.run(None).unwrap());
                all
            };
            let together = run(&input, ch);
            for c in 0..ch {
                let one: Vec<f32> = input.iter().skip(c).step_by(ch).copied().collect();
                assert!(together.iter().skip(c).step_by(ch).copied().eq(run(&one, 1)), "channel {c} of {ch}");
            }
        }
    }
}
