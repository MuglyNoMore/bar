//! The files of a Blu-ray image that has only an ISO 9660 filesystem, as some programs write them. libbluray reads
//! images by their UDF; where there is none it asks here for each file and folder.

use super::image::Image;
use super::BdFile;
use crate::dvd::{Entry, Sectors};
use crate::vfs::File;
use anyhow::Result;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::io::{Read, Seek};
use std::sync::{Arc, Mutex};

const SECTOR: u64 = 2048;

pub struct Files {
    /// Where folders are read from, those that were, by their first sectors, and the root.
    folders: Mutex<(Sectors, HashMap<u64, Arc<Vec<Entry>>>)>,
    root: Arc<Vec<Entry>>,
    image: Mutex<Image<File>>,
}

impl Files {
    /// None: there is no such filesystem, or no Blu-ray's folder in it.
    pub fn open(path: &str) -> Option<Self> {
        let mut src = Sectors::open(path).ok()?;
        let root = src.root(path).ok()?;
        if !root.iter().any(|e| e.folder && e.name == "BDMV") {
            return None;
        }
        let image = Image::new(File::open(path).ok()?);
        Some(Files { folders: Mutex::new((src, HashMap::new())), root: Arc::new(root), image: Mutex::new(image) })
    }

    fn folder(&self, e: &Entry) -> Result<Arc<Vec<Entry>>> {
        let mut held = self.folders.lock().unwrap_or_else(|e| e.into_inner());
        let at = e.parts[0].0;
        if let Some(there) = held.1.get(&at) {
            return Ok(there.clone());
        }
        let made = Arc::new(held.0.inside(e)?);
        held.1.insert(at, made.clone());
        Ok(made)
    }

    /// What is at a path, whose names may be in capitals or not: the folder it is in, and which entry there.
    fn find(&self, path: &str) -> Option<(Arc<Vec<Entry>>, usize)> {
        let mut within = self.root.clone();
        let mut names = path.split(['/', '\\']).filter(|n| !n.is_empty()).peekable();
        loop {
            let name = names.next()?;
            let i = within.iter().position(|e| e.name.eq_ignore_ascii_case(name))?;
            if names.peek().is_none() {
                return Some((within, i));
            }
            within = self.folder(within.get(i).filter(|e| e.folder)?).ok()?;
        }
    }
}

/// `to.len()` bytes from `at` on of a file in several parts, or as many as can be read.
fn read_parts<F: Read + Seek>(image: &mut Image<F>, parts: &[(u64, u32)], mut at: u64, to: &mut [u8]) -> usize {
    let mut done = 0;
    for &(first, count) in parts {
        let len = count as u64 * SECTOR;
        if at >= len {
            at -= len;
            continue;
        }
        let n = (len - at).min((to.len() - done) as u64) as usize;
        let got = image.read(first * SECTOR + at, &mut to[done..done + n]);
        (at, done) = (0, done + got);
        if got < n || done == to.len() {
            break;
        }
    }
    done
}

/// An open file, and how far it was read.
struct Open {
    files: *const Files,
    parts: Vec<(u64, u32)>,
    size: u64,
    at: u64,
}

unsafe extern "C" fn file_close(f: *mut BdFile) {
    // SAFETY: both were made by `open_file`, and libbluray closes a file once.
    unsafe { drop(Box::from_raw((*Box::from_raw(f)).internal as *mut Open)) }
}

unsafe extern "C" fn file_seek(f: *mut BdFile, to: i64, from: c_int) -> i64 {
    // SAFETY: a file has one user at a time.
    let o = unsafe { &mut *((*f).internal as *mut Open) };
    let base = match from {
        libc::SEEK_SET => 0,
        libc::SEEK_CUR => o.at,
        libc::SEEK_END => o.size,
        _ => return -1,
    };
    match base.checked_add_signed(to).filter(|&at| at <= i64::MAX as u64) {
        Some(at) => {
            o.at = at;
            at as i64
        }
        None => -1,
    }
}

unsafe extern "C" fn file_tell(f: *mut BdFile) -> i64 {
    // SAFETY: as above.
    unsafe { (*((*f).internal as *const Open)).at as i64 }
}

unsafe extern "C" fn file_eof(f: *mut BdFile) -> c_int {
    // SAFETY: as above.
    let o = unsafe { &*((*f).internal as *const Open) };
    (o.at >= o.size) as c_int
}

unsafe extern "C" fn file_read(f: *mut BdFile, to: *mut u8, n: i64) -> i64 {
    // SAFETY: as above; the files live as long as the disc, and libbluray gives room for `n` bytes.
    let o = unsafe { &mut *((*f).internal as *mut Open) };
    let n = (n.max(0) as u64).min(o.size.saturating_sub(o.at)) as usize;
    if n == 0 {
        return 0;
    }
    let (files, to) = unsafe { (&*o.files, std::slice::from_raw_parts_mut(to, n)) };
    let mut image = files.image.lock().unwrap_or_else(|e| e.into_inner());
    match read_parts(&mut image, &o.parts, o.at, to) {
        0 => -1,
        got => {
            o.at += got as u64;
            got as i64
        }
    }
}

/// For `bd_open_files`, whose `handle` is a `Files`.
pub unsafe extern "C" fn open_file(handle: *mut c_void, path: *const c_char) -> *mut BdFile {
    // SAFETY: the files live as long as the disc that was opened with them.
    let (files, path) = unsafe { (handle as *const Files, CStr::from_ptr(path).to_string_lossy()) };
    let Some((folder, i)) = unsafe { &*files }.find(&path) else { return std::ptr::null_mut() };
    let e = &folder[i];
    if e.folder {
        return std::ptr::null_mut();
    }
    let open = Box::new(Open { files, parts: e.parts.clone(), size: e.size, at: 0 });
    Box::into_raw(Box::new(BdFile {
        internal: Box::into_raw(open) as *mut c_void,
        close: file_close,
        seek: file_seek,
        tell: file_tell,
        eof: Some(file_eof),
        read: file_read,
        write: None,
    }))
}

/// libbluray's open folder (`struct bd_dir_s` in filesystem.h).
#[repr(C)]
pub struct BdDir {
    internal: *mut c_void,
    close: unsafe extern "C" fn(*mut BdDir),
    read: unsafe extern "C" fn(*mut BdDir, *mut [u8; 256]) -> c_int,
}

type Listing = (Arc<Vec<Entry>>, usize);

unsafe extern "C" fn dir_close(d: *mut BdDir) {
    // SAFETY: both were made by `open_dir`, and libbluray closes a folder once.
    unsafe { drop(Box::from_raw((*Box::from_raw(d)).internal as *mut Listing)) }
}

/// The next name, in small letters: libbluray looks for languages in them.
unsafe extern "C" fn dir_read(d: *mut BdDir, name: *mut [u8; 256]) -> c_int {
    // SAFETY: a folder has one user at a time, who gives room for a name.
    let (listing, to) = unsafe { (&mut *((*d).internal as *mut Listing), &mut *name) };
    let Some(e) = listing.0.get(listing.1) else { return 1 };
    listing.1 += 1;
    to.fill(0);
    to.iter_mut().take(255).zip(e.name.bytes()).for_each(|(t, b)| *t = b.to_ascii_lowercase());
    0
}

/// For `bd_open_files`, as `open_file`.
pub unsafe extern "C" fn open_dir(handle: *mut c_void, path: *const c_char) -> *mut BdDir {
    // SAFETY: as there.
    let (files, path) = unsafe { (&*(handle as *const Files), CStr::from_ptr(path).to_string_lossy()) };
    let Some((within, i)) = files.find(&path) else { return std::ptr::null_mut() };
    let Some(folder) = within.get(i).filter(|e| e.folder).and_then(|e| files.folder(e).ok()) else { return std::ptr::null_mut() };
    let listing: Box<Listing> = Box::new((folder, 0));
    Box::into_raw(Box::new(BdDir { internal: Box::into_raw(listing) as *mut c_void, close: dir_close, read: dir_read }))
}

#[cfg(test)]
mod tests {
    use super::super::image::tests::Scratched;
    use super::*;

    #[test]
    fn files_in_parts() {
        let data: Vec<u8> = (0..400 * SECTOR as u32).map(|i| (i * 7919 >> 8) as u8).collect();
        let parts = [(300, 2), (10, 200), (5, 1)];
        let whole: Vec<u8> = parts.iter().flat_map(|&(first, count)| data[first as usize * 2048..][..count as usize * 2048].to_vec()).collect();
        let mut image = Image::new(Scratched { data: std::io::Cursor::new(data), bad: vec![100 * SECTOR..101 * SECTOR], reads: 0 });
        let bad = (2 + 90) * 2048;
        for (at, n) in [(0, 10), (0, 4096), (4000, 200), (4096, 180_000), (100, 188_416 - 100), (bad + 2048, 5000), (202 * 2048 - 7, 2000), (203 * 2048, 0)] {
            let mut to = vec![0; n];
            assert_eq!(read_parts(&mut image, &parts, at as u64, &mut to), n, "{at}");
            assert!(to == whole[at..at + n], "{at}");
        }
        // Up to the scratch and no further, and nothing past the end.
        let mut to = vec![0; 300_000];
        assert_eq!(read_parts(&mut image, &parts, 5000, &mut to), bad - 5000);
        assert!(to[..bad - 5000] == whole[5000..bad]);
        assert_eq!(read_parts(&mut image, &parts, 202 * SECTOR, &mut to), 2048);
        assert_eq!(read_parts(&mut image, &parts, 203 * SECTOR, &mut to), 0);
    }
}
