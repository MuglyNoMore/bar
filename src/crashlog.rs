//! What barfoo was doing when it had to close, for whoever is to find out why: `crash.log` beside `barfoo.db`.

use std::io::Write;
use std::sync::Mutex;

/// The tracks being converted, a line for each.
static DOING: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Names a piece of work for the log, for as long as it is kept.
pub struct Doing(String);

impl Doing {
    pub fn new(what: String) -> Self {
        if let Ok(mut d) = DOING.lock() {
            d.push(what.clone());
        }
        Doing(what)
    }
}

impl Drop for Doing {
    fn drop(&mut self) {
        if let Ok(mut d) = DOING.lock() {
            if let Some(i) = d.iter().position(|w| *w == self.0) {
                d.swap_remove(i);
            }
        }
    }
}

fn write(what: &str) {
    let path = crate::config::data_dir().join("crash.log");
    // Only what is recent is of use.
    let old = std::fs::metadata(&path).is_ok_and(|m| m.len() > 200_000);
    let Ok(mut f) = std::fs::File::options().create(true).append(!old).write(true).truncate(old).open(path) else { return };
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let _ = writeln!(f, "barfoo {} at {time}: {what}", env!("CARGO_PKG_VERSION"));
    // Not waited for: whoever has it may be what went wrong.
    if let Ok(d) = DOING.try_lock() {
        for d in d.iter() {
            let _ = writeln!(f, "  while at work on {d}");
        }
    }
}

/// From here on faults are written down.
pub fn start() {
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        write(&format!("{info}"));
        usual(info);
    }));
    #[cfg(windows)]
    windows::start();
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[repr(C)]
    struct Record {
        code: u32,
        flags: u32,
        next: *const Record,
        address: *const c_void,
        count: u32,
        details: [usize; 15],
    }

    #[repr(C)]
    struct Pointers {
        record: *const Record,
        context: *const c_void,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(f: Option<unsafe extern "system" fn(*const Pointers) -> i32>) -> *const c_void;
        fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, size: u32) -> u32;
        fn RtlCaptureStackBackTrace(skip: u32, count: u32, frames: *mut *const c_void, hash: *mut u32) -> u16;
    }

    /// "avcodec-63.dll+0x1234" for an address.
    fn place(address: *const c_void) -> String {
        let mut module = std::ptr::null_mut();
        let mut name = [0u16; 512];
        // SAFETY: only asks which module the address is in (4), without keeping it loaded (2).
        let n = unsafe {
            if GetModuleHandleExW(6, address, &mut module) == 0 {
                return format!("{address:?}");
            }
            GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32)
        };
        let name = String::from_utf16_lossy(&name[..n as usize]);
        format!("{}+{:#x}", name.rsplit('\\').next().unwrap_or_default(), address as usize - module as usize)
    }

    fn stack() -> String {
        let mut frames = [std::ptr::null(); 40];
        // SAFETY: there is room for as many.
        let n = unsafe { RtlCaptureStackBackTrace(1, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) };
        frames[..n as usize].iter().map(|f| place(*f)).collect::<Vec<_>>().join(" < ")
    }

    static TOLD: AtomicBool = AtomicBool::new(false);

    unsafe extern "system" fn fault(p: *const Pointers) -> i32 {
        if !TOLD.swap(true, Ordering::SeqCst) {
            // SAFETY: Windows gives the record of the fault.
            let r = unsafe { &*(*p).record };
            super::write(&format!("fault {:#x} ({:x?}) in {}\n  {}", r.code, &r.details[..(r.count as usize).min(3)], place(r.address), stack()));
        }
        // On to what Windows does.
        0
    }

    extern "C" fn aborted(_: i32) {
        if !TOLD.swap(true, Ordering::SeqCst) {
            super::write(&format!("a library gave up\n  {}", stack()));
        }
    }

    pub fn start() {
        const SIGABRT: i32 = 22;
        // SAFETY: the handlers live as long as the program.
        unsafe {
            SetUnhandledExceptionFilter(Some(fault));
            libc::signal(SIGABRT, aborted as extern "C" fn(i32) as usize);
        }
    }
}
