//! Ogg Vorbis, Opus, Speex and FLAC metadata. Ogg FLAC carries one FLAC
//! block per header packet. Edits preserve the audio pages and granule positions.
use super::{replace, vorbis_changes, Fields, Metadata};
use crate::flac::format::{BLOCK_PICTURE, BLOCK_VORBIS_COMMENT};
use anyhow::{ensure, Context, Result};
use ogg_pager::Page;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Seek, Write};

fn checked(input: &mut (impl Read + Seek)) -> Result<Page> {
    let mut page = Page::read(input)?;
    let crc = page.header().checksum();
    page.gen_crc();
    ensure!(page.header().checksum() == crc, "bad Ogg page checksum");
    Ok(page)
}

/// Walk complete header packets. Vorbis can put the setup packet on the
/// comment page. The FLAC editor must preserve the next page intact.
fn headers(
    input: &mut (impl Read + Seek), first: &Page, editing: bool,
    mut packet: impl FnMut(&[u8]) -> Result<bool>,
) -> Result<u32> {
    let serial = first.header().stream_serial;
    let mut seq = first.header().sequence_number.wrapping_add(1);
    let mut buf = Vec::new();
    let mut total = 0;
    loop {
        let page = checked(input)?;
        let h = page.header();
        ensure!(h.stream_serial == serial && h.sequence_number == seq && h.header_type_flag() == u8::from(!buf.is_empty()),
                "unexpected Ogg header sequence");
        seq = seq.wrapping_add(1);
        total += page.content().len() + 27;
        ensure!(total <= 64 << 20, "invalid Ogg header length");
        let bytes = page.as_bytes();
        let count = bytes[26] as usize;
        let mut offset = 0;
        for (i, &size) in bytes[27..27 + count].iter().enumerate() {
            let end = offset + size as usize;
            buf.extend_from_slice(&page.content()[offset..end]);
            offset = end;
            if size < 255 {
                if packet(&buf)? {
                    ensure!(!editing || i + 1 == count, "audio shares an Ogg metadata page");
                    return Ok(seq);
                }
                buf.clear();
            }
        }
    }
}

fn flac_id(head: &[u8]) -> bool {
    head.len() == 51 && head.starts_with(b"\x7fFLAC\x01\0") && &head[9..13] == b"fLaC"
}

fn block(packet: &[u8]) -> Result<(u8, &[u8], bool)> {
    let (header, body) = packet.split_first_chunk::<4>().context("short FLAC header")?;
    ensure!(body.len() == (u32::from_be_bytes(*header) & 0xffffff) as usize, "wrong FLAC packet length");
    Ok((header[0] & 127, body, header[0] & 128 != 0))
}

pub(super) fn info(path: &str, pictures: bool) -> Result<super::TagInfo> {
    let mut input = BufReader::new(crate::vfs::File::open(path)?);
    read(&mut input, pictures)
}

fn read(input: &mut (impl Read + Seek), pictures: bool) -> Result<super::TagInfo> {
    use lofty::{config::ParsingMode, picture::Picture};
    let first = checked(input)?;
    let bytes = first.as_bytes();
    let lacing = &bytes[27..27 + bytes[26] as usize];
    ensure!(first.header().header_type_flag() == 2 && lacing.iter().position(|&n| n < 255) == Some(lacing.len() - 1),
            "expected a single Ogg identification packet");
    let head = first.content();
    let flac = flac_id(head);
    let vorbis = head.starts_with(b"\x01vorbis");
    let opus = head.starts_with(b"OpusHead");
    ensure!(flac || vorbis || opus || head.starts_with(b"Speex   "), "unknown Ogg stream");
    let mut text = None;
    let mut art = Vec::new();
    headers(input, &first, false, |packet| {
        let (kind, body, last) = if flac {
            block(packet)?
        } else {
            let body = if vorbis {
                packet.strip_prefix(b"\x03vorbis").context("missing Vorbis comments")?
            } else if opus {
                packet.strip_prefix(b"OpusTags").context("missing Opus comments")?
            } else {
                packet
            };
            (BLOCK_VORBIS_COMMENT, body, true)
        };
        if kind == BLOCK_PICTURE && pictures {
            art.push(Picture::from_flac_bytes(body, false, ParsingMode::Strict)?.0);
        } else if kind == BLOCK_VORBIS_COMMENT {
            ensure!(text.is_none(), "duplicate Ogg comments");
            // Limit the index of borrowed fields independently of the packet
            // size. A length of zero still takes a slot in that index.
            let (_, fields, tail) = crate::flac::metadata_edit::comment_fields(body, 4096)?;
            let mut comments = Vec::new();
            // Lofty pads Vorbis and Speex tags to page boundaries. Opus
            // permits arbitrary trailing data. FLAC has an exact block size.
            let tail = if vorbis { tail.strip_prefix(&[1]).context("missing Vorbis framing bit")? } else { tail };
            ensure!(opus || tail.is_empty() || !flac && tail.iter().all(|&b| b == 0), "bad Ogg comment padding");
            for field in fields {
                let text = std::str::from_utf8(field)?;
                let Some((key, value)) = text.split_once('=') else { continue };
                if key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") {
                    if pictures {
                        art.push(Picture::from_flac_bytes(value.as_bytes(), true, ParsingMode::Strict)?.0);
                    }
                } else if key.eq_ignore_ascii_case("COVERART") {
                    if pictures {
                        art.push(Picture::unchecked(data_encoding::BASE64.decode(value.as_bytes())?).build());
                    }
                } else if !key.eq_ignore_ascii_case("COVERARTMIME") {
                    comments.push(text);
                }
            }
            text = Some(crate::flacsrc::named(&comments));
        }
        Ok(last)
    })?;
    Ok(super::TagInfo { text: text.context("missing Ogg comments")?, pictures: art })
}

pub(super) fn flac(path: &str, changes: Option<&Fields>, pictures: bool) -> Result<()> {
    replace(path, |from, to| {
        let mut input = BufReader::new(std::fs::File::open(from)?);
        let first = checked(&mut input)?;
        let head = first.content();
        ensure!(flac_id(head), "unsupported Ogg stream");
        let serial = first.header().stream_serial;
        let mut data = head[9..].to_vec();
        let mut seq = headers(&mut input, &first, true, |packet| {
            let (_, _, last) = block(packet)?;
            data.extend_from_slice(packet);
            Ok(last)
        })?;
        let mut file = Cursor::new(data);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(packets: &[&[u8]]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut seq = 0;
        for &packet in packets {
            for mut page in ogg_pager::paginate([packet], 11, 0, if seq == 0 { 2 } else { 0 }).unwrap() {
                page.header_mut().sequence_number = seq;
                seq += 1;
                page.gen_crc();
                bytes.extend(page.as_bytes());
            }
        }
        bytes
    }

    fn fields(items: &[&str]) -> Vec<u8> {
        let mut bytes = vec![0; 4];
        bytes.extend((items.len() as u32).to_le_bytes());
        for item in items {
            bytes.extend((item.len() as u32).to_le_bytes());
            bytes.extend(item.as_bytes());
        }
        bytes
    }

    #[test]
    fn continued_comments_and_legacy_cover() {
        let mut tags = b"OpusTags".to_vec();
        let title = "x".repeat(90_000);
        tags.extend(fields(&[&format!("TITLE={title}"), "artist=A", "ARTIST=B", "COVERART=/9j/2Q==", "COVERARTMIME=image/jpeg"]));
        tags.extend([0; 12]); // Opus padding
        let mut data = pages(&[b"OpusHead\x01\x02\0\0\0\0\0\0\0\0\0", &tags]);
        let info = read(&mut Cursor::new(&data), true).unwrap();
        assert_eq!(info.text, [("title".into(), title), ("artist".into(), "A;B".into())]);
        assert_eq!(info.pictures[0].data(), &[255, 216, 255, 217]);
        assert!(read(&mut Cursor::new(&data), false).unwrap().pictures.is_empty());
        *data.last_mut().unwrap() ^= 1;
        assert!(read(&mut Cursor::new(&data), true).is_err());
        data.pop();
        assert!(read(&mut Cursor::new(&data), true).is_err());
    }

    #[test]
    fn identification_and_comments_must_belong_to_one_stream() {
        let mut tags = b"\x03vorbis".to_vec();
        tags.extend(fields(&["ARTIST=A"]));
        let id = b"\x01vorbis";
        assert!(read(&mut Cursor::new(pages(&[id, &tags])), false).is_err());
        tags.extend([1, 0, 0]);
        let bytes = pages(&[id, &tags]);
        let mut input = Cursor::new(bytes);
        let first = checked(&mut input).unwrap();
        let mut second = checked(&mut input).unwrap();
        second.header_mut().stream_serial += 1;
        second.gen_crc();
        let mixed = [first.as_bytes(), second.as_bytes()].concat();
        assert!(read(&mut Cursor::new(mixed), false).is_err());
    }

    #[test]
    fn flac_picture_packet_and_comment_lengths() {
        let mut id = b"\x7fFLAC\x01\0\0\x02fLaC\0\0\0\x22".to_vec();
        id.resize(51, 0);
        let mut comments = vec![4, 0, 0, 8];
        comments.extend(fields(&[]));
        let image = lofty::picture::Picture::unchecked(vec![137, 80, 78, 71]).build();
        let body = image.as_flac_bytes(Default::default(), false);
        let mut picture = (body.len() as u32).to_be_bytes().to_vec();
        picture[0] = 0x86;
        picture.extend(body);
        let data = pages(&[&id, &comments, &picture]);
        assert_eq!(read(&mut Cursor::new(&data), true).unwrap().pictures[0].data(), image.data());
        comments[8] = 1; // Claims a comment without even a length.
        assert!(read(&mut Cursor::new(pages(&[&id, &comments, &picture])), false).is_err());
    }
}
