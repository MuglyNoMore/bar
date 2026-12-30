//! A fast FLAC decoder and encoder, ported from libFLAC.
//!
//! Decoding: [`decoder::Decoder`] reads a native FLAC stream from any `Read` (and seeks when the
//! reader is also `Seek`), and gives the audio as blocks of interleaved `i32` samples.
//!
//! Encoding: [`encoder::Encoder`] takes interleaved `i32` samples and writes a FLAC stream with
//! the same compression decisions as libFLAC at levels 0 to 8.
//!
//! Modules here refer to each other with `super::`, never `crate::`.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod cores;
pub(crate) mod crc;
mod error;
pub mod format;
mod md5;
pub(crate) mod pack;
#[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
pub(crate) mod neon;

// Decoder side.
mod bitreader;
#[cfg(target_arch = "arm")]
#[path = "rice32.rs"]
pub(crate) mod rice;
#[cfg(target_arch = "aarch64")]
#[path = "rice64.rs"]
pub(crate) mod rice;
pub mod decoder;
pub(crate) mod metadata_read;

// Encoder side.
mod bitwriter;
pub mod encoder;
mod fixed;
mod lpc;
mod metadata_write;
mod window;

pub mod metadata_edit;

#[cfg(test)]
pub(crate) mod made;

pub use error::Error;
pub use format::{MetadataBlock, Picture, StreamInfo};
/// Whether this is `NAME=value` as a file's tags can hold it.
pub fn tag_is_legal(tag: &str) -> bool {
    metadata_write::vorbiscomment_entry_is_legal(tag.as_bytes())
}

/// The MD5 hasher the decoder and the encoder use for the audio, for a caller that checks
/// audio of its own against a stream's.
pub use md5::{update_all, Md5, ABREAST};
#[cfg(target_arch = "x86_64")]
pub(crate) use md5::groups as md5_groups;
#[cfg(target_arch = "aarch64")]
pub(crate) use cores::{core, core_lately, in_order, Core};
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) use cores::on_all_cores;
/// On ARM runs a test with the code for each kind of core, all of which any can run.
#[cfg(all(test, not(target_arch = "aarch64")))]
pub(crate) fn on_all_cores(test: impl Fn()) {
    test()
}
#[cfg(target_arch = "x86_64")]
pub(crate) use cores::slow_vpmulld;
#[cfg(target_arch = "aarch64")]
pub(crate) use cores::{straight, woven, woven_two};
pub(crate) use md5::Deferred;
