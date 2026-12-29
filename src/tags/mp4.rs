//! Progressive MP4: move the movie index as a unit. Only chunk offsets into
//! the displaced region change. Stream the media instead of remuxing packets.
use super::{edit, replace};
use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

fn number(data: &[u8]) -> u32 {
    u32::from_be_bytes(data[..4].try_into().unwrap())
}

struct Movie {
    media: u64,
    start: u64,
    end: u64,
    strip: bool,
    audio: bool,
    chunks: bool,
}

impl Movie {
    // False leaves unusual offset tables, fragmented files and chapter
    // track removal to the existing remuxer. Never install a partial edit.
    fn visit(&mut self, mut data: &mut [u8], depth: usize) -> Result<bool> {
        ensure!(depth < 12, "MP4 nesting too deep");
        while !data.is_empty() {
            ensure!(data.len() >= 8, "short MP4 atom");
            let len = number(data) as usize;
            if len < 8 { return Ok(false); }
            let (atom, tail) = data.split_at_mut_checked(len).context("truncated MP4 atom")?;
            data = tail;
            let (head, body) = atom.split_at_mut(8);
            match &head[4..] {
                b"trak" | b"mdia" | b"minf" | b"stbl" => {
                    if !self.visit(body, depth + 1)? { return Ok(false); }
                }
                b"hdlr" if body.get(8..12) == Some(b"soun") => self.audio = true,
                b"mvex" | b"cmov" | b"saio" | b"iloc" => return Ok(false),
                b"tref" if self.strip => return Ok(false),
                b"udta" | b"meta" if self.strip => {
                    // Clear the contents as well as removing the atom from view.
                    head[4..].copy_from_slice(b"free");
                    body.fill(0);
                }
                b"stco" | b"co64" => {
                    let width = if &head[4..] == b"stco" { 4 } else { 8 };
                    ensure!(body.len() >= 8 && (body.len() - 8) % width == 0 &&
                            (body.len() - 8) / width == number(&body[4..]) as usize, "invalid MP4 offsets");
                    for entry in body[8..].chunks_exact_mut(width) {
                        let pos = if width == 4 { u64::from(number(entry)) } else { u64::from_be_bytes((&*entry).try_into()?) };
                        self.chunks = true;
                        if (self.media..self.start).contains(&pos) && !self.strip {
                            let moved = pos + (self.end - self.start);
                            if width == 4 && moved > u32::MAX as u64 { return Ok(false); }
                            entry.copy_from_slice(&moved.to_be_bytes()[8-width..]);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(true)
    }
}

fn copy(src: &mut File, dst: &mut File, start: u64, end: u64) -> Result<()> {
    src.seek(SeekFrom::Start(start))?;
    let n = end - start;
    ensure!(std::io::copy(&mut src.take(n), dst)? == n, "MP4 truncated while copying");
    Ok(())
}

pub(super) fn change(path: &str, strip: bool) -> Result<bool> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let (mut at, mut media, mut movie) = (0, None, None);
    while at < size {
        file.seek(SeekFrom::Start(at))?;
        let mut header = [0; 8];
        file.read_exact(&mut header)?;
        let (len, prefix) = match number(&header) {
            0 => (size - at, 8),
            1 => {
                let mut n = [0; 8];
                file.read_exact(&mut n)?;
                (u64::from_be_bytes(n), 16)
            }
            n => (u64::from(n), 8),
        };
        ensure!(len >= prefix && len <= size - at, "invalid MP4 atom length");
        match &header[4..] {
            b"mdat" => { media.get_or_insert(at); }
            b"moov" if movie.is_none() && len <= 128 << 20 && number(&header) != 0 => movie = Some((at, len, prefix)),
            b"ftyp" | b"free" | b"skip" | b"wide" => {}
            _ => return Ok(false),
        }
        at += len;
    }
    let media = media.context("missing MP4 media")?;
    let (start, len, prefix) = movie.context("missing MP4 movie")?;
    let end = start + len;
    let mut bytes = vec![0; len as usize];
    file.seek(SeekFrom::Start(start))?;
    file.read_exact(&mut bytes)?;
    let mut info = Movie { media, start, end, strip, audio: false, chunks: false };
    if !info.visit(&mut bytes[prefix as usize..], 0)? || !info.audio || !info.chunks { return Ok(false); }
    if !strip && start < media { return Ok(true); }
    let insert = if strip { start } else { media };
    replace(path, move |from, to| {
        let mut dst = File::create(to)?;
        copy(&mut file, &mut dst, 0, insert)?;
        dst.write_all(&bytes)?;
        copy(&mut file, &mut dst, insert, start)?;
        copy(&mut file, &mut dst, end, size)?;
        drop(dst);
        drop(file);
        if strip { edit::restore_mp4(from, to, false)?; }
        Ok(())
    })?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relocate_only_displaced_chunks() {
        for width in [4, 8] {
            let mut atom = (16u32 + 3 * width as u32).to_be_bytes().to_vec();
            atom.extend(if width == 4 { b"stco" } else { b"co64" });
            atom.extend([0, 0, 0, 0, 0, 0, 0, 3]);
            for pos in [101u64, 200, 901] { atom.extend(&pos.to_be_bytes()[8-width..]); }
            let mut movie = Movie { media: 150, start: 500, end: 600, strip: false, audio: false, chunks: false };
            assert!(movie.visit(&mut atom, 0).unwrap());
            for (bytes, pos) in atom[16..].chunks_exact(width).zip([101u64, 300, 901]) {
                assert_eq!(bytes, &pos.to_be_bytes()[8-width..]);
            }
        }
    }
}
