//! Tags of Vorbis, Opus, Speex and FLAC in Ogg. An edit writes the pages of the comment packet again (with FLAC those of the pictures, too, when they
//! go) and leaves everything behind them as it is, other streams included. New pages take the numbers of the old ones; only where there are
//! more or fewer are the stream's later pages numbered again, and then one that is damaged stops the edit.
use super::{edit, latin_or_utf8, Fields, Picture, TagInfo};
use crate::crc::crc32;
use crate::flac::format::{BLOCK_PICTURE, BLOCK_VORBIS_COMMENT};
use anyhow::{ensure, Context, Result};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

const CONTINUED: u8 = 1;
const FIRST: u8 = 2;
const LAST: u8 = 4;

/// A whole page as it is in the file.
struct Page(Vec<u8>);

impl Page {
    /// None at the end of the file.
    fn read(r: &mut impl Read) -> Result<Option<Page>> {
        let mut b = Vec::with_capacity(4096);
        r.by_ref().take(27).read_to_end(&mut b)?;
        if b.is_empty() {
            return Ok(None);
        }
        ensure!(b.len() == 27 && b.starts_with(b"OggS\0"), "no Ogg page where one should be");
        r.by_ref().take(u64::from(b[26])).read_to_end(&mut b)?;
        let size = b[27..].iter().map(|&n| u64::from(n)).sum::<u64>();
        ensure!(b.len() == 27 + b[26] as usize, "Ogg page cut short");
        r.by_ref().take(size).read_to_end(&mut b)?;
        ensure!(b.len() as u64 == 27 + u64::from(b[26]) + size, "Ogg page cut short");
        let page = Page(b);
        ensure!(page.sum() == page.word(22), "bad Ogg page checksum");
        Ok(Some(page))
    }

    fn new(flags: u8, position: u64, serial: u32, number: u32, lacing: &[&[u8]], content: &[&[u8]]) -> Page {
        let mut b = b"OggS\0".to_vec();
        b.push(flags);
        b.extend(position.to_le_bytes());
        b.extend(serial.to_le_bytes());
        b.extend(number.to_le_bytes());
        b.extend([0; 4]);
        b.push(lacing.iter().map(|l| l.len()).sum::<usize>() as u8);
        lacing.iter().chain(content).for_each(|p| b.extend(*p));
        let mut page = Page(b);
        page.seal();
        page
    }

    fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.0[at..at + 4].try_into().unwrap())
    }

    fn sum(&self) -> u32 {
        crc32(crc32(crc32(0, &self.0[..22]), &[0; 4]), &self.0[26..])
    }

    fn seal(&mut self) {
        let sum = self.sum();
        self.0[22..26].copy_from_slice(&sum.to_le_bytes());
    }

    fn renumber(&mut self, number: u32) {
        self.0[18..22].copy_from_slice(&number.to_le_bytes());
        self.seal();
    }

    fn flags(&self) -> u8 {
        self.0[5]
    }

    fn position(&self) -> u64 {
        u64::from_le_bytes(self.0[6..14].try_into().unwrap())
    }

    fn serial(&self) -> u32 {
        self.word(14)
    }

    fn number(&self) -> u32 {
        self.word(18)
    }

    fn lacing(&self) -> &[u8] {
        &self.0[27..27 + self.0[26] as usize]
    }

    fn content(&self) -> &[u8] {
        &self.0[27 + self.0[26] as usize..]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Vorbis,
    Opus,
    Speex,
    Flac,
}

fn kind_of(page: &Page) -> Option<Kind> {
    let head = page.content();
    // The first page holds the first packet and nothing else.
    if page.flags() & (FIRST | CONTINUED) != FIRST || page.lacing().iter().position(|&n| n < 255)? + 1 != page.lacing().len() {
        return None;
    }
    match head {
        _ if head.starts_with(b"\x01vorbis") => Some(Kind::Vorbis),
        _ if head.starts_with(b"OpusHead") => Some(Kind::Opus),
        _ if head.starts_with(b"Speex   ") => Some(Kind::Speex),
        _ if head.len() == 51 && head.starts_with(b"\x7fFLAC\x01\0") && &head[9..13] == b"fLaC" => Some(Kind::Flac),
        _ => None,
    }
}

/// What a file begins with, as far as the last packet that was asked for.
struct Head {
    kind: Kind,
    /// All pages, also those of other streams.
    pages: Vec<Page>,
    /// The stream's first page among them.
    first: usize,
    /// The packets after the first one.
    packets: Vec<Vec<u8>>,
    /// Where on the last page the last of them ends: how much of its lacing and content that takes.
    end: (usize, usize),
}

impl Head {
    /// `enough`: is this the last packet that is wanted?
    fn read(r: &mut impl Read, mut enough: impl FnMut(Kind, &[u8]) -> Result<bool>) -> Result<Head> {
        let mut pages = Vec::new();
        let mut found = None;
        let (mut packets, mut packet) = (Vec::new(), Vec::new());
        let (mut open, mut number, mut total) = (false, 0, 0);
        loop {
            let page = Page::read(r)?.context("the Ogg stream ends before its audio")?;
            // Even a page of 27 bytes takes this much memory.
            total += page.0.len().max(4096) + 64;
            ensure!(total <= 256 << 20 && packets.len() < 1000, "too much before the audio of an Ogg stream");
            let Some((kind, first, serial)) = found else {
                ensure!(page.flags() & FIRST != 0, "unknown Ogg stream");
                if let Some(kind) = kind_of(&page) {
                    found = Some((kind, pages.len(), page.serial()));
                    number = page.number();
                }
                pages.push(page);
                continue;
            };
            if page.serial() != serial {
                pages.push(page);
                continue;
            }
            number = number.wrapping_add(1);
            ensure!(page.number() == number && page.flags() & (FIRST | CONTINUED) == u8::from(open), "unexpected Ogg header sequence");
            let mut at = 0;
            for (i, &size) in page.lacing().iter().enumerate() {
                let to = at + size as usize;
                packet.extend_from_slice(&page.content()[at..to]);
                at = to;
                open = size == 255;
                if !open {
                    let last = enough(kind, &packet)?;
                    packets.push(std::mem::take(&mut packet));
                    if last {
                        pages.push(page);
                        return Ok(Head { kind, pages, first, packets, end: (i + 1, at) });
                    }
                }
            }
            pages.push(page);
        }
    }
}

/// The comments in this packet, which stand behind a name in Vorbis and Opus, and behind a block's header in FLAC.
fn comments(kind: Kind, packet: &[u8]) -> Result<(usize, &[u8])> {
    let name: &[u8] = match kind {
        Kind::Vorbis => b"\x03vorbis",
        Kind::Opus => b"OpusTags",
        Kind::Speex => b"",
        Kind::Flac => return Ok((4, block(packet)?.1)),
    };
    Ok((name.len(), packet.strip_prefix(name).context("missing Ogg comments")?))
}

/// A FLAC metadata block: its type, its body, and is it the last?
fn block(packet: &[u8]) -> Result<(u8, &[u8], bool)> {
    let (header, body) = packet.split_first_chunk::<4>().context("short FLAC header")?;
    ensure!(body.len() == (u32::from_be_bytes(*header) & 0xffffff) as usize, "wrong FLAC packet length");
    Ok((header[0] & 127, body, header[0] & 128 != 0))
}

/// The body of a FLAC picture block.
fn picture(mut b: &[u8]) -> Option<Picture> {
    let mut take = |n: usize| {
        let (head, rest) = b.split_at_checked(n)?;
        b = rest;
        Some(head)
    };
    let mut length = || Some(u32::from_be_bytes(take(4)?.try_into().ok()?) as usize);
    let kind = length()?.min(255) as u8;
    let n = length()?;
    let mime = latin_or_utf8(take(n)?);
    let n = u32::from_be_bytes(take(4)?.try_into().ok()?) as usize;
    let description = latin_or_utf8(take(n)?);
    take(16)?;
    let n = u32::from_be_bytes(take(4)?.try_into().ok()?) as usize;
    let data = take(n)?.to_vec();
    Some(Picture { kind, mime, description, data })
}

const PICTURES: [&str; 3] = ["METADATA_BLOCK_PICTURE", "COVERART", "COVERARTMIME"];

pub(super) fn info(path: &str, pictures: bool) -> Result<TagInfo> {
    read(&mut BufReader::with_capacity(64 << 10, crate::vfs::File::open(path)?), pictures)
}

fn read(input: &mut impl Read, pictures: bool) -> Result<TagInfo> {
    let mut art = Vec::new();
    let mut text = None;
    let head = Head::read(input, |kind, packet| {
        if kind != Kind::Flac {
            return Ok(true);
        }
        let (kind, body, last) = block(packet)?;
        match kind {
            BLOCK_PICTURE if pictures => art.extend(picture(body)),
            BLOCK_VORBIS_COMMENT => {
                ensure!(text.replace(body.to_vec()).is_none(), "duplicate Ogg comments");
                return Ok(last || !pictures);
            }
            _ => {}
        }
        Ok(last)
    })?;
    let body = match text {
        Some(t) => t,
        None => comments(head.kind, head.packets.last().context("missing Ogg comments")?)?.1.to_vec(),
    };
    ensure!(head.kind != Kind::Flac || head.packets.iter().any(|p| p[0] & 127 == BLOCK_VORBIS_COMMENT), "missing Ogg comments");
    let (_, fields, tail) = crate::flac::metadata_edit::comment_fields(&body, 1 << 16)?;
    ensure!(head.kind != Kind::Vorbis || tail.first().is_some_and(|b| b & 1 == 1), "missing Vorbis framing bit");
    let mut all = Vec::new();
    for field in fields {
        let field = latin_or_utf8(field);
        let Some((key, value)) = field.split_once('=') else { continue };
        let own = PICTURES.iter().position(|p| key.eq_ignore_ascii_case(p));
        let decoded = || data_encoding::BASE64.decode(value.trim().as_bytes()).ok();
        match own {
            None => all.push(field),
            // One that can't be made out isn't shown.
            Some(0) if pictures => art.extend(decoded().and_then(|b| picture(&b))),
            Some(1) if pictures => art.extend(decoded().map(|data| Picture { kind: 0, mime: String::new(), description: String::new(), data })),
            _ => {}
        }
    }
    // Each is compared with those before it.
    all.truncate(10 * crate::demux::names::MOST);
    Ok(TagInfo { text: crate::flacsrc::named(&all), pictures: art })
}

/// A packet on pages of its own, up to `behind` (lacing and content), which shared the last page with the end of the old one and does so again.
/// Where it can be, as many pages as the old one took.
fn paginate(old: &[&Page], number: u32, packet: &[u8], behind: (&[u8], &[u8])) -> Vec<Page> {
    let last = old[old.len() - 1];
    let mut lacing = vec![255; packet.len() / 255];
    lacing.push((packet.len() % 255) as u8);
    let room = 255 - behind.0.len();
    let need = 1 + lacing.len().saturating_sub(room).div_ceil(255);
    let count = if (need..=lacing.len()).contains(&old.len()) { old.len() } else { need };
    let (mut lacing, mut packet) = (&lacing[..], packet);
    (0..count).map(|i| {
        let more = count - 1 - i;
        let (l, rest) = lacing.split_at(if more == 0 { lacing.len() } else { (lacing.len() - more).min(255) });
        let (p, left) = packet.split_at(packet.len().min(l.len() * 255));
        (lacing, packet) = (rest, left);
        let flags = u8::from(i > 0);
        let number = number.wrapping_add(i as u32);
        if more == 0 {
            Page::new(flags | last.flags() & LAST, last.position(), last.serial(), number, &[l, behind.0], &[p, behind.1])
        } else {
            // No packet ends here.
            Page::new(flags, u64::MAX, last.serial(), number, &[l], &[p])
        }
    }).collect()
}

/// Change a file's comments; None clears them all. Without `pictures` they go.
pub(super) fn edit(path: &str, changes: Option<&Fields>, pictures: bool) -> Result<()> {
    let _held = edit::hold(&std::fs::canonicalize(path).with_context(|| format!("open {path}"))?);
    edit::replace(path, |from, to| {
        let mut input = BufReader::with_capacity(256 << 10, std::fs::File::open(from)?);
        let mut out = BufWriter::with_capacity(256 << 10, std::fs::File::create(to)?);
        rewrite(&mut input, &mut out, changes, pictures)?;
        Ok(out.flush()?)
    })
}

fn rewrite(input: &mut (impl Read + Seek), out: &mut impl Write, changes: Option<&Fields>, pictures: bool) -> Result<()> {
    // FLAC's pictures are packets of their own.
    let mut art = false;
    if !pictures {
        Head::read(input, |kind, packet| {
            if kind != Kind::Flac {
                return Ok(true);
            }
            let (kind, _, last) = block(packet)?;
            art |= kind == BLOCK_PICTURE;
            Ok(last)
        })?;
        input.seek(SeekFrom::Start(0))?;
    }
    let mut head = Head::read(input, |_, packet| Ok(!art || block(packet)?.2))?;
    let kind = head.kind;

    let packet = &head.packets[0];
    ensure!(kind != Kind::Flac || block(packet)?.0 == BLOCK_VORBIS_COMMENT, "missing FLAC comments");
    let (start, body) = comments(kind, packet)?;
    let (vendor, all, tail) = crate::flac::metadata_edit::comment_fields(body, usize::MAX)?;
    ensure!(kind != Kind::Vorbis || tail.first().is_some_and(|b| b & 1 == 1), "missing Vorbis framing bit");
    let mut all: Vec<Vec<u8>> = all.into_iter().map(<[u8]>::to_vec).collect();
    if !pictures {
        let named = |c: &[u8], p: &str| c.get(p.len()) == Some(&b'=') && c[..p.len()].eq_ignore_ascii_case(p.as_bytes());
        all.retain(|c| !PICTURES.iter().any(|p| named(c, p)));
    }
    let all = changes.map_or(Ok(Vec::new()), |c| super::change_comments(all, c))?;
    let mut new = packet[..start].to_vec();
    let length = |n: usize| u32::try_from(n).map(u32::to_le_bytes);
    new.extend(length(vendor.len())?);
    new.extend(vendor);
    new.extend(length(all.len())?);
    for c in &all {
        new.extend(length(c.len())?);
        new.extend(c);
    }
    new.extend(tail);
    if kind == Kind::Flac {
        let size = u32::try_from(new.len() - 4).ok().filter(|&n| n < 1 << 24).context("too much for FLAC's comments")?;
        new[1..4].copy_from_slice(&size.to_be_bytes()[1..]);
    }
    head.packets[0] = new;

    let first = &head.pages[head.first];
    let (serial, mut number) = (first.serial(), first.number().wrapping_add(1));
    let mine = |p: &&Page| p.serial() == serial;
    let old: Vec<&Page> = head.pages[head.first + 1..].iter().filter(mine).collect();
    let last = old[old.len() - 1];
    let behind = (&last.lacing()[head.end.0..], &last.content()[head.end.1..]);
    let mut made = Vec::new();
    let mut id = None;
    if art {
        let n = head.packets.len();
        head.packets.retain(|p| p[0] & 127 != BLOCK_PICTURE);
        let gone = n - head.packets.len();
        let count = head.packets.len();
        for (i, p) in head.packets.iter_mut().enumerate() {
            p[0] = p[0] & 127 | u8::from(i + 1 == count) << 7;
            let pages = if i + 1 == count {
                paginate(&[last], number, p, behind)
            } else {
                paginate(&[&Page::new(0, 0, serial, 0, &[], &[])], number, p, (&[], &[]))
            };
            number = number.wrapping_add(pages.len() as u32);
            made.extend(pages);
        }
        // The first packet says how many follow; 0 is for not known.
        let mut page = Page(first.0.clone());
        let at = 27 + page.lacing().len() + 7;
        let said = u16::from_be_bytes([page.0[at], page.0[at + 1]]);
        page.0[at..at + 2].copy_from_slice(&said.saturating_sub(gone as u16).to_be_bytes());
        page.seal();
        id = Some(page);
    } else {
        made = paginate(&old, number, &head.packets[0], behind);
    }

    // Other streams' pages keep their order; those between the old ones come after the new ones.
    for (i, page) in head.pages[..=head.first].iter().enumerate() {
        out.write_all(&id.as_ref().filter(|_| i == head.first).unwrap_or(page).0)?;
    }
    let rest = &head.pages[head.first + 1..];
    let before = rest.iter().position(|p| p.serial() == serial).unwrap_or(0);
    rest[..before].iter().try_for_each(|p| out.write_all(&p.0))?;
    made.iter().try_for_each(|p| out.write_all(&p.0))?;
    rest[before..].iter().filter(|p| p.serial() != serial).try_for_each(|p| out.write_all(&p.0))?;

    let moved = (made.len() as u32).wrapping_sub(old.len() as u32);
    // Up to the stream's end, or where others begin: one of them may have the same serial number.
    let mut open = moved != 0 && last.flags() & LAST == 0;
    let mut at = head.pages.iter().map(|p| p.0.len() as u64).sum::<u64>();
    while open {
        let page = Page::read(input).with_context(|| format!("the pages of this Ogg file would have to be numbered again, but at byte {at} it is damaged"))?;
        let Some(mut page) = page else { break };
        at += page.0.len() as u64;
        if page.flags() & FIRST != 0 {
            open = false;
        } else if page.serial() == serial {
            open = page.flags() & LAST == 0;
            page.renumber(page.number().wrapping_add(moved));
        }
        out.write_all(&page.0)?;
    }
    std::io::copy(input, out)?;
    Ok(())
}

/// FLAC in Ogg, a page for each frame: these are the bytes of a FLAC stream and where its frames of 4096 samples begin.
#[cfg(test)]
pub(super) fn from_flac(flac: &[u8], frames: &[usize]) -> Vec<u8> {
    let mut packets = Vec::new();
    let mut at = 4;
    while at < frames[0] {
        let len = 4 + u32::from_be_bytes([0, flac[at + 1], flac[at + 2], flac[at + 3]]) as usize;
        packets.push(flac[at..at + len].to_vec());
        at += len;
    }
    let count = packets.len() as u16 - 1;
    packets[0].splice(0..0, [&b"\x7fFLAC\x01\0"[..], &count.to_be_bytes(), b"fLaC"].concat());
    let head = packets.len();
    packets.extend(frames.iter().enumerate().map(|(i, &at)| flac[at..frames.get(i + 1).map_or(flac.len(), |n| *n)].to_vec()));
    let mut out = Vec::new();
    let mut n = 0;
    for (i, p) in packets.iter().enumerate() {
        let position = (i + 1).saturating_sub(head) as u64 * 4096;
        let flags = if i == 0 { FIRST } else if i + 1 == packets.len() { LAST } else { 0 };
        for page in paginate(&[&Page::new(flags, position, 3, 0, &[], &[])], n, p, (&[], &[])) {
            n += 1;
            out.extend(if i == 0 { Page::new(FIRST, 0, 3, 0, &[page.lacing()], &[page.content()]).0 } else { page.0 });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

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
        assert_eq!(info.pictures[0].data, [255, 216, 255, 217]);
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
        let first = Page::read(&mut input).unwrap().unwrap();
        let mut second = Page::read(&mut input).unwrap().unwrap();
        second.0[14] += 1;
        second.seal();
        let mixed = [first.0, second.0].concat();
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
        assert_eq!(read(&mut Cursor::new(&data), true).unwrap().pictures[0].data, image.data());
        comments[8] = 1; // Claims a comment without even a length.
        assert!(read(&mut Cursor::new(pages(&[&id, &comments, &picture])), false).is_err());
    }

    fn edited(data: &[u8], title: Option<&str>, pictures: bool) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let changes = title.map(|t| Fields::from([("title".to_string(), t.to_string())]));
        rewrite(&mut Cursor::new(data), &mut out, changes.as_ref(), pictures).map(|_| out)
    }

    /// An Opus stream with this serial number, and where its sound begins.
    fn opus(serial: u32) -> (Vec<u8>, usize) {
        let tags = [b"OpusTags".to_vec(), fields(&["TITLE=Old", "ARTIST=A"])].concat();
        let page = |flags, position, number, content: &[u8]| {
            let mut lacing = vec![255; content.len() / 255];
            lacing.push((content.len() % 255) as u8);
            Page::new(flags, position, serial, number, &[&lacing], &[content]).0
        };
        let head = [page(FIRST, 0, 0, b"OpusHead\x01\x02\0\0\0\0\0\0\0\0\0"), page(0, 0, 1, &tags)].concat();
        let sound: Vec<u8> = (2..8).flat_map(|n| page(if n == 7 { LAST } else { 0 }, n as u64 * 960, n, &[n as u8; 3000])).collect();
        ([&head[..], &sound].concat(), head.len())
    }

    /// Everything behind the comments stays, sound or not. Where more pages are needed all that follow get other numbers, and damage among them
    /// stops the edit.
    #[test]
    fn junk_and_ends_stay() {
        let (good, start) = opus(5);
        let (page, junk) = ((good.len() - start) / 6, [9; 700]);
        let middle = start + 3 * page;
        let long = "x".repeat(70_000);
        let title = |d: &[u8]| read(&mut Cursor::new(d), false).unwrap().text[1].1.clone();
        for (name, data, whole) in [
            ("good", good.clone(), true),
            ("junk in the middle", [&good[..middle], &junk, &good[middle..]].concat(), false),
            ("cut", good[..good.len() - 100].to_vec(), false),
            ("two streams", [good.clone(), opus(6).0].concat(), true),
            ("two streams of one number", [good.clone(), good.clone()].concat(), true),
            ("junk at the end", [&good[..], &junk].concat(), true),
        ] {
            let new = edited(&data, Some("Other"), true).unwrap();
            assert_eq!(title(&new), "Other", "{name}");
            assert!(new.ends_with(&data[start..]), "{name}");
            let new = edited(&data, Some(&long), true);
            if !whole {
                assert!(new.is_err(), "{name}");
                continue;
            }
            let new = new.unwrap();
            assert_eq!(title(&new), long);
            let mut r = Cursor::new(&new[..]);
            let mut old = Cursor::new(&data[start..]);
            let mut number = 0;
            while number < 9 {
                let p = Page::read(&mut r).unwrap().unwrap();
                assert_eq!(p.number(), number, "{name}");
                number += 1;
                if p.position() > 0 && p.position() < u64::MAX {
                    let was = Page::read(&mut old).unwrap().unwrap();
                    assert!((p.position(), p.flags(), p.lacing(), p.content()) == (was.position(), was.flags(), was.lacing(), was.content()));
                }
            }
            // What comes behind the stream's end is as it was.
            assert!(new[r.position() as usize..] == data[start + old.position() as usize..], "{name}");
        }
    }

    /// Comments that weren't asked for keep their bytes and their order, whatever they are, and so does what shares their page.
    #[test]
    fn other_comments_stay() {
        let odd: [&[u8]; 7] = [b"no sign", b"caf\xe9=\xff\xfe", b"Album Artist= X ", b"=x", b"ARTIST=A", b"artist=B", b"WAVEFORMATEXTENSIBLE_CHANNEL_MASK=0x3"];
        let list = |all: &[&[u8]]| {
            let mut b = [&4u32.to_le_bytes()[..], b"\xffven", &(all.len() as u32).to_le_bytes()].concat();
            all.iter().for_each(|c| b.extend([&(c.len() as u32).to_le_bytes()[..], c].concat()));
            [&b"\x03vorbis"[..], &b, &[1]].concat()
        };
        let setup = [3u8; 400];
        let with = |comments: &[u8]| {
            let lacing = [&vec![255; comments.len() / 255][..], &[(comments.len() % 255) as u8, 255, 145]].concat();
            [Page::new(FIRST, 0, 1, 0, &[&[7]], &[b"\x01vorbis"]).0, Page::new(0, 0, 1, 1, &[&lacing], &[comments, &setup]).0, Page::new(LAST, 9, 1, 2, &[&[4]], &[b"beep"]).0].concat()
        };
        let mut before = odd.to_vec();
        before.insert(2, b"Title=Old");
        let new = edited(&with(&list(&before)), Some("New"), true).unwrap();
        let mut after = odd.to_vec();
        after.push(b"Title=New");
        assert!(new == with(&list(&after)));
        // Without any.
        let bare = edited(&new, None, false).unwrap();
        assert!(bare == with(&list(&[])));
    }

    /// FLAC's pictures are packets of their own: they go with their pages, and the first page says how many are left.
    #[test]
    fn flac_pictures_go() {
        let mut id = b"\x7fFLAC\x01\0\0\x03fLaC\0\0\0\x22".to_vec();
        id.resize(51, 0);
        let part = |kind: u8, body: &[u8]| [&[kind][..], &(body.len() as u32).to_be_bytes()[1..], body].concat();
        let (tags, application, picture) = (part(4, &fields(&["TITLE=Old"])), part(2, b"testing"), part(0x86, &[1; 3000]));
        let sound = [255, 0xf8, 1, 2, 3];
        let data = pages(&[&id, &tags, &application, &picture, &sound]);
        let new = edited(&data, Some("New"), false).unwrap();
        id[8] = 2;
        assert!(new == pages(&[&id, &part(4, &fields(&["TITLE=New"])), &part(0x82, b"testing"), &sound]));
    }
}
