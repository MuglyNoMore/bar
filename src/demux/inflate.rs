//! zlib's format (RFC 1950 and 1951), for Matroska's compressed tracks, ID3v2's compressed frames and MP4's `cmov`.

use anyhow::{bail, Result};
use std::io::Read;

/// What `data` unpacks to, which may not be longer than `most`.
pub fn inflate(data: &[u8], most: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(data).take(most as u64 + 1).read_to_end(&mut out)?;
    if out.len() > most {
        bail!("more than {most} bytes when unpacked");
    }
    Ok(out)
}

#[test]
fn unpacks_and_stops() {
    use std::io::Write;
    let from: Vec<u8> = (0..5000u32).map(|i| (i / 7) as u8).collect();
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    e.write_all(&from).unwrap();
    let mut packed = e.finish().unwrap();
    assert_eq!(inflate(&packed, 5000).unwrap(), from);
    assert!(inflate(&packed, 4999).is_err());
    assert!(inflate(&packed[..packed.len() / 2], 5000).is_err());
    packed[0] ^= 1;
    assert!(inflate(&packed, 5000).is_err());
}
