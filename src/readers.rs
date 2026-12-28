//! How many files to read at once when adding or refreshing: a guess from the kind of drive to
//! begin with, then tuned by how many files a second come out of it.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Most files read at once.
pub const MAX: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Drive {
    /// Nothing moves: many files at once are quickest.
    #[cfg(windows)]
    Solid,
    /// One arm: many files at once make it jump about.
    #[cfg(windows)]
    Spinning,
    Network,
    Unknown,
}

impl Drive {
    fn start(self) -> usize {
        match self {
            #[cfg(windows)]
            Drive::Solid => 8,
            #[cfg(windows)]
            Drive::Spinning => 2,
            Drive::Network | Drive::Unknown => 4,
        }
    }
}

/// How many files to start with for these (the most careful guess, when they are on several drives).
pub fn start<'a>(files: impl Iterator<Item = &'a str>) -> usize {
    let mut seen: Vec<String> = Vec::new();
    let mut fewest = None;
    for f in files {
        let root = root(f);
        if seen.contains(&root) {
            continue;
        }
        let n = if crate::vfs::is_remote(f) { Drive::Network } else { drive(f) }.start();
        fewest = Some(fewest.map_or(n, |m: usize| m.min(n)));
        seen.push(root);
        if seen.len() > 16 {
            break;
        }
    }
    fewest.unwrap_or(Drive::Unknown.start())
}

/// The drive or share in a path ("D:", "\\server\share"); elsewhere, all of it is one.
fn root(path: &str) -> String {
    match Path::new(path).components().next() {
        Some(std::path::Component::Prefix(p)) => p.as_os_str().to_string_lossy().to_uppercase(),
        _ => String::new(),
    }
}

#[cfg(not(windows))]
fn drive(_: &str) -> Drive {
    Drive::Unknown
}

/// Ask Windows whether the drive has a seek penalty. This needs no rights and reads nothing from it.
#[cfg(windows)]
fn drive(path: &str) -> Drive {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, GetDriveTypeW, GetVolumeNameForVolumeMountPointW, GetVolumePathNameW, FILE_FLAGS_AND_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows::Win32::System::Ioctl::{PropertyStandardQuery, StorageDeviceSeekPenaltyProperty, DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, STORAGE_PROPERTY_QUERY};
    use windows::Win32::System::IO::DeviceIoControl;
    const REMOTE: u32 = 4;
    const CDROM: u32 = 5;
    if path.starts_with(r"\\") && !path.starts_with(r"\\?\") {
        return Drive::Network;
    }
    unsafe {
        // The folder the volume is mounted on ("D:\"), then its device ("\\?\Volume{…}").
        let mut at = [0u16; 1024];
        if GetVolumePathNameW(&HSTRING::from(path), &mut at).is_err() {
            return Drive::Unknown;
        }
        let at = HSTRING::from_wide(&at[..at.iter().position(|c| *c == 0).unwrap_or(0)]);
        match GetDriveTypeW(&at) {
            REMOTE => return Drive::Network,
            CDROM => return Drive::Spinning,
            _ => {}
        }
        let mut device = [0u16; 64];
        if GetVolumeNameForVolumeMountPointW(&at, &mut device).is_err() {
            return Drive::Unknown;
        }
        let len = device.iter().position(|c| *c == 0).unwrap_or(0);
        // Without the last backslash, which would name its top folder.
        let device = HSTRING::from_wide(&device[..len.saturating_sub(1)]);
        let Ok(h) = CreateFileW(&device, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, FILE_FLAGS_AND_ATTRIBUTES(0), None) else { return Drive::Unknown };
        let ask = STORAGE_PROPERTY_QUERY { PropertyId: StorageDeviceSeekPenaltyProperty, QueryType: PropertyStandardQuery, ..Default::default() };
        let mut answer = DEVICE_SEEK_PENALTY_DESCRIPTOR::default();
        let mut got = 0u32;
        let r = DeviceIoControl(
            h,
            IOCTL_STORAGE_QUERY_PROPERTY,
            Some(&ask as *const _ as *const _),
            std::mem::size_of_val(&ask) as u32,
            Some(&mut answer as *mut _ as *mut _),
            std::mem::size_of_val(&answer) as u32,
            Some(&mut got),
            None,
        );
        let _ = CloseHandle(h);
        match r {
            Ok(()) if got as usize >= std::mem::size_of_val(&answer) => if answer.IncursSeekPenalty != 0 { Drive::Spinning } else { Drive::Solid },
            _ => Drive::Unknown,
        }
    }
}

/// Tunes the number of readers: half as many again each second while that makes it clearly
/// faster, then one more or fewer every few seconds.
pub struct Tuner {
    since: Instant,
    from: usize,
    last_rate: f64,
    /// While growing: the number before the last step up.
    growing: Option<usize>,
    step: i32,
}

impl Tuner {
    pub fn new() -> Self {
        Tuner { since: Instant::now(), from: 0, last_rate: 0.0, growing: Some(0), step: 1 }
    }

    /// Call often, with the files read so far. Sets `active`; returns the files per second when it
    /// has measured them anew.
    pub fn update(&mut self, read: usize, active: &AtomicUsize) -> Option<f64> {
        self.at(Instant::now(), read, active)
    }

    fn at(&mut self, now: Instant, read: usize, active: &AtomicUsize) -> Option<f64> {
        let took = now.duration_since(self.since);
        if took < Duration::from_secs(if self.growing.is_some() { 1 } else { 4 }) {
            return None;
        }
        let n = active.load(Ordering::Relaxed);
        let files = read - self.from;
        // Too few to judge by (big disc images, or nothing left to read).
        if files < n && took < Duration::from_secs(12) {
            return None;
        }
        let rate = files as f64 / took.as_secs_f64();
        let next = match self.growing {
            // The first count, or a step that helped: another.
            Some(_) if rate > self.last_rate * 1.1 && n < MAX => {
                self.growing = Some(n);
                self.last_rate = rate;
                n + (n / 2).max(1)
            }
            Some(before) => {
                self.growing = None;
                // It didn't: back to where it was.
                if before > 0 && rate < self.last_rate {
                    before
                } else {
                    self.last_rate = rate;
                    n
                }
            }
            None => {
                // Keep going the same way while it helps, turn round when it doesn't.
                if self.last_rate > 0.0 && rate < self.last_rate * 0.97 {
                    self.step = -self.step;
                }
                self.last_rate = rate;
                (n as i32 + self.step).max(1) as usize
            }
        };
        active.store(next.clamp(1, MAX), Ordering::Relaxed);
        self.since = now;
        self.from = read;
        Some(rate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read `secs` seconds from a drive that gives `speed(readers)` files a second.
    fn run(begin: usize, secs: usize, speed: impl Fn(usize) -> f64) -> (usize, f64) {
        let (mut t, active) = (Tuner::new(), AtomicUsize::new(begin));
        let zero = t.since;
        let mut read = 0.0;
        for tick in 1..=secs * 10 {
            read += speed(active.load(Ordering::Relaxed)) / 10.0;
            t.at(zero + Duration::from_millis(tick as u64 * 100), read as usize, &active);
        }
        (active.into_inner(), read)
    }

    #[test]
    fn grows_where_it_helps() {
        let ssd = |n: usize| 100.0 * n.min(16) as f64;
        let (n, read) = run(8, 10, ssd);
        assert!((12..=MAX).contains(&n), "{n}");
        // What it did before: 2 readers, one more every 4 seconds.
        let before: f64 = (0..10).map(|s| ssd(2 + s / 4)).sum();
        assert!(read > before * 4.0, "{read} {before}");
    }

    #[test]
    fn stays_low_where_it_hurts() {
        let disk = |n: usize| 60.0 / (1.0 + 0.3 * (n as f64 - 2.0).abs());
        let (n, read) = run(2, 60, disk);
        assert!(n <= 4, "{n}");
        assert!(read > 60.0 * 60.0 * 0.75, "{read}");
        // Even from too many.
        assert!(run(8, 120, disk).0 <= 5);
    }

    #[test]
    fn waits_for_big_files() {
        let (n, _) = run(4, 8, |_| 0.3);
        assert_eq!(n, 4);
        assert_eq!(start(std::iter::empty()), 4);
    }
}
