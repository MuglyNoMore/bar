//! What the tests of several modules use.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A place among the temporary files, another one each time, as tests run beside each other.
pub fn path(name: &str) -> String {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("barfoo-test-{}-{n}-{name}", std::process::id())).to_str().unwrap().into()
}

/// A temporary file that goes when this does.
pub struct Temp(pub String);

impl Temp {
    pub fn new(name: &str, data: &[u8]) -> Self {
        let path = path(name);
        std::fs::write(&path, data).unwrap();
        Temp(path)
    }

    pub fn path(&self) -> &str {
        &self.0
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A temporary folder that goes with all that is in it when this does.
pub struct Folder(std::path::PathBuf);

impl Folder {
    pub fn new(name: &str) -> Self {
        let dir = path(name).into();
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }
}

impl std::ops::Deref for Folder {
    type Target = std::path::Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<std::path::Path> for Folder {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs FFmpeg's program, which has to succeed.
pub fn ffmpeg(args: &[&str]) {
    let o = crate::config::tool("ffmpeg").args(["-nostdin", "-v", "error", "-y"]).args(args).output().unwrap();
    assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
}

/// What it writes with `args` behind the input `from`: to a file, as not every build of it can write to a pipe.
pub fn told(from: &str, args: &[&str]) -> Vec<u8> {
    let to = Temp(path("told"));
    ffmpeg(&[&["-i", from], args, &[to.path()]].concat());
    std::fs::read(to.path()).unwrap()
}

/// The samples that it makes of a file's sound with this number, left-justified.
pub fn floats(from: &str, stream: usize) -> Vec<i32> {
    let to = Temp(path("floats"));
    // Opus by the decoder that barfoo has: the program may prefer the other one.
    let file = std::fs::read(from).unwrap();
    let opus = file.windows(8).any(|w| w == b"OpusHead" || &w[..4] == b"dOps").then(|| crate::avcodec::decoder_name(crate::demux::Codec::Opus)).flatten();
    let by = format!("-c:a:{stream}");
    let mut args = opus.as_ref().map_or(vec![], |name| vec![&by[..], name]);
    let map = format!("0:a:{stream}");
    // libopus gives 16 bits unless asked.
    args.extend(["-request_sample_fmt", "flt", "-i", from, "-map", &map, "-f", "f32le", to.path()]);
    ffmpeg(&args);
    let data = std::fs::read(to.path()).unwrap();
    data.as_chunks::<4>().0.iter().map(|b| (f64::from(f32::from_le_bytes(*b)) * 2147483648.0) as i32).collect()
}

/// Its sum of a packet: Adler's, but from 0 and not from 1.
pub fn sum(data: &[u8]) -> u32 {
    let (a, b) = data.iter().fold((0u32, 0u32), |(a, b), v| {
        let a = (a + u32::from(*v)) % 65_521;
        (a, (a + b) % 65_521)
    });
    b << 16 | a
}

/// A PNG: one red dot.
pub const DOT: [u8; 69] = [
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 0, 3, 1, 1, 0, 201, 254,
    146, 239, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

/// Writes left-justified samples to a FLAC file.
pub fn flac(path: impl AsRef<std::path::Path>, samples: &[i32], rate: u32, channels: u32, bits: u32) {
    use crate::flac::encoder::{Config, Encoder};
    let mut e = Encoder::new_seekable(std::fs::File::create(path).unwrap(), Config::new(rate, channels, bits)).unwrap();
    e.write_interleaved_left_justified(samples).unwrap();
    e.finish().unwrap();
}
