//! AAC in ADTS frames, with ID3 tags before, between and behind them. ADIF and LOAS aren't supported.

use super::{bare, Codec, Demux, Reader, Want};
use anyhow::Result;

/// Rate and channels are the core's: with HE-AAC only decoding tells the others. How much the encoder put before the sound isn't
/// said anywhere, so all is heard.
pub fn open(r: Reader, want: Want) -> Result<Box<dyn Demux>> {
    bare::open(r, Codec::Aac, want)
}
