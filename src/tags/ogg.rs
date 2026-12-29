//! Ogg FLAC carries a FLAC metadata block per header packet. Reuse the
//! standalone editor, preserving the audio pages and their granule positions.
use super::{replace, vorbis_changes, Fields, Metadata};
use anyhow::{ensure, Context, Result};
use ogg_pager::Page;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};

fn checked(input: &mut BufReader<std::fs::File>) -> Result<Page> {
    let mut page = Page::read(input)?;
    let crc = page.header().checksum();
    page.gen_crc();
    ensure!(page.header().checksum() == crc, "bad Ogg page checksum");
    Ok(page)
}

pub(super) fn flac(path: &str, changes: Option<&Fields>, pictures: bool) -> Result<()> {
    replace(path, |from, to| {
        let mut input = BufReader::new(std::fs::File::open(from)?);
        let first = checked(&mut input)?;
        let head = first.content();
        ensure!(head.len() == 51 && head.starts_with(b"\x7fFLAC\x01\0") && &head[9..13] == b"fLaC", "unsupported Ogg stream");
        let serial = first.header().stream_serial;
        let mut seq = first.header().sequence_number.wrapping_add(1);
        let mut headers = head[9..].to_vec();
        let mut continued = false;
        let mut last = false;
        let mut offset = headers.len();
        while !last {
            let page = checked(&mut input)?;
            let h = page.header();
            ensure!(h.stream_serial == serial && h.sequence_number == seq && h.header_type_flag() == u8::from(continued),
                    "unexpected Ogg FLAC header sequence");
            seq = seq.wrapping_add(1);
            let bytes = page.as_bytes();
            let count = bytes[26] as usize;
            ensure!(count > 0 && headers.len() + page.content().len() <= 64 << 20, "invalid Ogg header length");
            headers.extend_from_slice(page.content());
            let mut end = headers.len() - page.content().len();
            for &size in &bytes[27..27 + count] {
                ensure!(!last, "audio shares an Ogg metadata page");
                end += size as usize;
                continued = size == 255;
                if !continued {
                    ensure!(end >= offset + 4, "short FLAC header");
                    let block = u32::from_be_bytes(headers[offset..offset + 4].try_into()?);
                    ensure!(end - offset - 4 == (block & 0xffffff) as usize, "wrong FLAC packet length");
                    last = block >> 31 != 0;
                    offset = end;
                }
            }
        }
        let mut file = Cursor::new(headers);
        let mut meta = Metadata::read(&mut file)?;
        ensure!(meta.blocks.get(1).is_some_and(|b| b.block_type() == 4), "missing FLAC comments");
        if let Some(changes) = changes {
            let (remove, add) = vorbis_changes(changes);
            let mut remove: Vec<_> = remove.iter().map(String::as_str).collect();
            if !pictures { remove.extend(["METADATA_BLOCK_PICTURE", "COVERART", "COVERARTMIME"]); }
            let add: Vec<_> = add.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            meta.replace_tags(&remove, &add)?;
        } else {
            meta.clear_comments()?;
        }
        if !pictures { meta.remove_type(6); }
        let mut out = BufWriter::new(std::fs::File::create(to)?);
        let mut next = first.header().sequence_number;
        let mut write = |mut page: Page| -> Result<()> {
            page.header_mut().sequence_number = next;
            next = next.wrapping_add(1);
            page.gen_crc();
            out.write_all(&page.as_bytes())?;
            Ok(())
        };
        let mut id = head.to_vec();
        let count = u16::try_from(meta.blocks.len() - 1)?;
        id[7..9].copy_from_slice(&count.to_be_bytes());
        for page in ogg_pager::paginate([id.as_slice()], serial, 0, 2)? { write(page)?; }
        for (i, block) in meta.blocks.iter().enumerate().skip(1) {
            let body = block.read_body(&mut file)?;
            let mut packet = (body.len() as u32).to_be_bytes().to_vec();
            packet[0] = block.block_type() | if i == usize::from(count) { 128 } else { 0 };
            packet.extend(body);
            for page in ogg_pager::paginate([packet.as_slice()], serial, 0, 0)? { write(page)?; }
        }
        let mut eos = false;
        while !input.fill_buf()?.is_empty() {
            let page = checked(&mut input)?;
            let h = page.header();
            ensure!(!eos && h.stream_serial == serial && h.sequence_number == seq, "unexpected Ogg audio sequence");
            seq = seq.wrapping_add(1);
            eos = h.header_type_flag() & 4 != 0;
            write(page)?;
        }
        ensure!(eos, "truncated Ogg audio");
        out.flush().context("write Ogg FLAC")
    })
}
