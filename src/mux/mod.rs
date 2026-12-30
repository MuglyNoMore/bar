//! Writes the files `lossy` makes, MP3 and AAC in MP4, and Matroska files of FLAC or of packets as they are.

pub mod mka;
pub mod mp3;
pub mod mp4;

use std::io::{Seek, Write};

/// What a file is begun with.
pub struct Begin<'a> {
    pub rate: u32,
    pub channels: u16,
    /// Samples in a frame, and those the encoder puts before the music (libavcodec's `initial_padding`).
    pub frame: u32,
    pub priming: u32,
    /// The bitrate changes from frame to frame.
    pub vbr: bool,
    /// AAC's AudioSpecificConfig.
    pub config: &'a [u8],
    /// The encoder's name and version.
    pub encoder: &'a str,
    /// Under FFmpeg's names, as `tags::ffmpeg_pairs` gives them.
    pub tags: &'a [(String, String)],
    pub pictures: &'a [crate::demux::Picture],
}

pub trait Out: Write + Seek + Send {}
impl<T: Write + Seek + Send> Out for T {}

#[cfg(test)]
mod tests;
