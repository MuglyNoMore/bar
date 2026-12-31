//! The terminal barfoo was started from, on Windows. There barfoo.exe is a program with a window: Windows gives it no console, which
//! would show, and stay until every DLL is loaded. So for a command its output has to be connected to the terminal it was typed in.

use windows::core::w;
use windows::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE, HANDLE};
use windows::Win32::Storage::FileSystem::{CreateFileW, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING};
use windows::Win32::System::Console::{AttachConsole, GetStdHandle, SetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE};

/// Use the terminal of the program that started this one, if it has one. What was redirected to a file or a pipe stays so.
pub fn attach() {
    let missing = |h: windows::core::Result<HANDLE>| h.is_err() || h.is_ok_and(|h| h.is_invalid());
    unsafe {
        let ways = [(STD_INPUT_HANDLE, w!("CONIN$")), (STD_OUTPUT_HANDLE, w!("CONOUT$")), (STD_ERROR_HANDLE, w!("CONOUT$"))]
            .map(|(which, name)| (which, name, missing(GetStdHandle(which))));
        if ways.iter().all(|w| !w.2) || AttachConsole(ATTACH_PARENT_PROCESS).is_err() {
            return;
        }
        for (which, name, _) in ways.into_iter().filter(|w| w.2) {
            let access = (GENERIC_READ | GENERIC_WRITE).0;
            if let Ok(h) = CreateFileW(name, access, FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, FILE_FLAGS_AND_ATTRIBUTES(0), None) {
                let _ = SetStdHandle(which, h);
            }
        }
    }
}
