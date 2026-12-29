//! Rate changes use libsoxr. Load it on demand on desktop, so playback at
//! the source rate still works without it. Android links it statically.
use anyhow::{ensure, Context, Result};
use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr};
use std::marker::PhantomData;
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
            #[cfg(not(target_os = "android"))]
            _library: libloading::Library,
        }

        #[cfg(target_os = "android")]
        fn load() -> Option<Api> {
            #[link(name = "soxr", kind = "static")]
            extern "C" { $(fn $name($($arg: $ty),*) -> $ret;)+ }
            Some(Api { $($name,)+ })
        }

        #[cfg(not(target_os = "android"))]
        fn load() -> Option<Api> {
            #[cfg(windows)]
            let path = std::env::current_exe().ok()?;
            // windows/build.ps1 test runs in Cargo's deps folder before DLLs
            // are staged beside the release executable.
            #[cfg(all(windows, test))]
            let path = std::env::var_os("FFMPEG_DIR")
                .map(|dir| std::path::PathBuf::from(dir).join("bin/barfoo.exe")).unwrap_or(path);
            #[cfg(windows)]
            let names = ["soxr.dll", "libsoxr.dll", "libsoxr-0.dll", "soxr-0.dll"].map(|n| path.with_file_name(n));
            #[cfg(not(windows))]
            let names = ["libsoxr.so.0"];
            // SAFETY: use the system ABI or a DLL beside the executable. Retain the
            // library for the lifetime of all the function pointers.
            unsafe {
                let library = names.iter().find_map(|n| libloading::Library::new(n).ok())?;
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
    sample: PhantomData<T>,
}

// Each stream has exclusive ownership of its filter state.
unsafe impl<T: Send> Send for Stream<T> {}

impl Stream<f32> {
    pub fn float(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::create(channels, from, to, precision, 0) // SOXR_FLOAT32_I
    }
}

impl Stream<f64> {
    pub fn double(channels: usize, from: u32, to: u32, precision: u8) -> Result<Self> {
        Self::create(channels, from, to, precision, 1) // SOXR_FLOAT64_I
    }
}

fn check(error: Error) -> Result<()> {
    // SAFETY: libsoxr returns a null pointer or a NUL-terminated diagnostic.
    ensure!(error.is_null(), "SoX resampling failed: {}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    Ok(())
}

impl<T: Copy + Default> Stream<T> {
    fn create(channels: usize, from: u32, to: u32, precision: u8, format: c_int) -> Result<Self> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        ensure!(channels > 0 && from > 0 && to > 0 && from != to, "invalid resampling parameters");
        let api = API.get_or_init(load).as_ref().context("sample rate conversion requires libsoxr, which could not be loaded")?;
        let mut error = null();
        // SAFETY: the two typed constructors select matching interleaved sample formats.
        let ctx = unsafe {
            let io = (api.soxr_io_spec)(format, format);
            // SOXR_16_BITQ through SOXR_32_BITQ, linear phase.
            let recipe = match precision { 16 => 3, 20 => 4, 24 => 5, 28 => 6, 32 => 7, _ => anyhow::bail!("unsupported SoX precision: {precision}") };
            let quality = (api.soxr_quality_spec)(recipe, 0);
            (api.soxr_create)(from.into(), to.into(), channels.try_into()?, &mut error, &io, &quality, null())
        };
        check(error)?;
        Ok(Self { api, ctx: NonNull::new(ctx).context("cannot create SoX resampler")?, channels, ratio: to as f64 / from as f64, sample: PhantomData })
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
        let count = cap.checked_mul(self.channels).context("resampler output too large")?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)?;
        out.resize(count, T::default());
        let mut written = 0;
        let ptr = data.map_or(null(), |d| d.as_ptr().cast());
        // SAFETY: both buffers contain the declared number of whole interleaved frames.
        // A null input count pointer asks libsoxr to accept the entire packet.
        check(unsafe {
            (self.api.soxr_process)(ctx, ptr, frames, null_mut(), out.as_mut_ptr().cast(), cap, &mut written)
        })?;
        out.truncate(written * self.channels);
        Ok(out)
    }
}

impl<T> Drop for Stream<T> {
    fn drop(&mut self) {
        // SAFETY: this is the owning handle, released exactly once.
        unsafe { (self.api.soxr_delete)(self.ctx.as_ptr()) }
    }
}
