//! A track's DSD as it is, not turned into PCM: from SACD images, DSF, DFF and WavPack files, with
//! DST unpacked. The converter reads it to keep DSD as DSD.
use crate::dst::DstFrames;
use crate::sacd::{self, At, TrackFrames};
use crate::track::Track;
use anyhow::{Context, Result};
use std::collections::VecDeque;

enum Source {
    /// `ended`: the area has no more, though the track should go on.
    Sacd { frames: TrackFrames, next: u32, start: u32, end: u32, ended: bool },
    File(Box<crate::dsdfile::Reader>),
    WavPack(Box<crate::wavpack::Decoder>),
}

/// A piece of the source.
enum Piece {
    Dsd(Vec<u8>),
    Dst(Vec<u8>),
    /// It should be there, and can't be read.
    Missing,
}

// Normalise the source to interleaved, most-significant bit first DSD.
fn plain(mut data: Vec<u8>, channels: usize, lsb: bool, planar: bool) -> Piece {
    let frames = data.len() / channels;
    data.truncate(frames * channels);
    if planar {
        let mut out = vec![0; data.len()];
        crate::dsdbytes::together(&data, channels, &mut out);
        data = out;
    }
    if lsb { crate::dsdbytes::reverse(&mut data); }
    Piece::Dsd(data)
}

pub struct Dsd {
    src: Source,
    dst: Option<DstFrames>,
    /// Unpacked and not given out yet; None for a frame that won't unpack.
    ahead: VecDeque<Option<Vec<u8>>>,
    /// Bytes a second for each channel: an eighth of the DSD rate.
    pub rate: u32,
    pub channels: usize,
    /// Speakers by the numbers of their bits in WAV's mask.
    pub chmap: Vec<i32>,
    /// Bytes of each channel still to pass over, and to give.
    skip: u64,
    left: Option<u64>,
    /// For the decode-problem log.
    label: String,
    bad: u64,
    /// Bytes of each channel read so far.
    read: u64,
    /// Where the track begins, counted the same way.
    from: u64,
    /// How many a file says it has.
    length: Option<u64>,
}

impl Dsd {
    /// None when the track isn't DSD. An error says why DSD can't be read.
    pub fn open(t: &Track) -> Result<Option<Self>> {
        let path = t.path.as_str();
        let lower = path.to_ascii_lowercase();
        let (mut src, dst, rate, mut chmap) = if lower.ends_with(".iso") {
            let Ok(disc) = sacd::open_disc(path) else { return Ok(None) };
            let (area, track) = disc.locate(t.subtrack)?;
            let ch = area.channels as usize;
            let Some(chmap) = sacd::speakers(area.channels) else { return Ok(None) };
            let rate = area.dsd_rate / 8;
            let dst = area.dst.then(|| DstFrames::new(ch, (rate / sacd::FRAMES_PER_SEC) as usize));
            let src = Source::Sacd { frames: TrackFrames::new(path, area, track)?, next: track.start, start: track.start, end: track.start + track.frames, ended: false };
            (src, dst, rate, chmap.to_vec())
        } else if lower.ends_with(".wv") {
            match crate::wavpack::Decoder::open(path)? {
                Some(w) if w.is_dsd => {
                    let (rate, chmap) = (w.fmt.rate, w.fmt.chmap.clone());
                    (Source::WavPack(Box::new(w)), None, rate, chmap)
                }
                _ => return Ok(None),
            }
        } else if let Some(f) = crate::dsdfile::Reader::file(path).with_context(|| format!("can't read {path}"))? {
            let dst = f.packed().then(|| DstFrames::new(f.chmap.len(), (f.rate / sacd::FRAMES_PER_SEC) as usize));
            let (rate, chmap) = (f.rate, f.chmap.clone());
            (Source::File(Box::new(f)), dst, rate, chmap)
        } else {
            return Ok(None);
        };
        // DSD's surround speakers are the back ones, as an SACD's are here; a DFF's are read as the side ones.
        if matches!(src, Source::File(_)) && !chmap.contains(&4) && !chmap.contains(&5) {
            for id in &mut chmap {
                *id = match *id {
                    9 => 4,
                    10 => 5,
                    id => id,
                };
            }
        }
        // Rounded to whole bytes, so that tracks that meet share none.
        let at = |seconds: f64| (seconds * rate as f64).round() as u64;
        let left = (t.end > t.start).then(|| at(t.end) - at(t.start));
        let label = crate::errlog::source(path, t.subtrack);
        let length = match &src {
            Source::File(f) => Some(at(f.declared())),
            _ => None,
        };
        let from = at(t.start);
        let read = match &mut src {
            Source::File(f) if from > 0 => at(f.seek(t.start)?),
            // To the byte itself.
            Source::WavPack(w) if from > 0 => {
                w.seek(from as f64 / rate as f64)?;
                from
            }
            _ => 0,
        };
        Ok(Some(Self { src, dst, ahead: VecDeque::new(), rate, channels: chmap.len(), chmap, skip: from - read, left, label, bad: 0, read, from, length }))
    }

    fn piece(&mut self) -> Result<Option<Piece>> {
        Ok(Some(match &mut self.src {
            Source::Sacd { next, end, .. } if *next >= *end => return Ok(None),
            Source::Sacd { frames, next, start, end, ended } => {
                let at = *next;
                *next += 1;
                let whole = (self.rate / sacd::FRAMES_PER_SEC) as usize * self.channels;
                match if *ended { At::End } else { frames.frame_at(at)? } {
                    At::Frame { data, .. } if self.dst.is_some() => Piece::Dst(data),
                    At::Frame { data, cut } => {
                        self.bad += cut as u64;
                        Piece::Dsd(data)
                    }
                    At::Missing => Piece::Missing,
                    At::End => {
                        let left = *end - at;
                        if !std::mem::replace(ended, true) {
                            let secs = |frames: u32| frames as f64 / sacd::FRAMES_PER_SEC as f64;
                            if left > sacd::FRAMES_PER_SEC {
                                crate::errlog::report(&self.label, &crate::errlog::early_end(secs(at - *start), secs(*end - *start), 0.0));
                            } else if left > 1 {
                                // Some discs count one more than they have: nothing is lost then.
                                self.bad += left as u64;
                            }
                        }
                        Piece::Dsd(vec![crate::wavpack::DSD_SILENCE; whole])
                    }
                }
            }
            Source::WavPack(w) => {
                let more = w.read()?;
                self.bad += w.damage().len() as u64;
                if !more {
                    return Ok(None);
                }
                Piece::Dsd(std::mem::take(&mut w.dsd))
            }
            Source::File(f) => {
                let Some(data) = f.read()? else { return Ok(None) };
                if f.packed() { Piece::Dst(data) } else { plain(data, self.channels, f.layout.lsb, f.layout.planar) }
            }
        }))
    }

    /// The file has no more: tell the log when it should have had.
    fn check_end(&mut self) {
        if let Some(length) = self.length.take().map(|l| self.left.map_or(l, |left| l.min(self.read + left))) {
            let secs = |n: u64| n as f64 / self.rate as f64;
            if self.read + (self.rate as u64) < length {
                crate::errlog::report(&self.label, &crate::errlog::early_end(secs(self.read), secs(length), secs(self.from)));
            }
        }
    }

    /// The next stretch: bytes of the channels in turn, the first sample in the highest bit.
    pub fn next(&mut self) -> Result<Option<Vec<u8>>> {
        loop {
            if self.left == Some(0) {
                return Ok(None);
            }
            if self.ahead.is_empty() {
                if let (Some(dst), Some(threads)) = (self.dst.as_mut(), crate::spread::lent()) {
                    dst.share(threads);
                }
                // Several DST frames at once are faster.
                let mut pieces = Vec::new();
                let most = self.dst.as_ref().map_or(1, |d| d.at_once());
                while pieces.len() < most {
                    let Some(piece) = self.piece()? else { break };
                    // Those to be passed over needn't be unpacked.
                    let frame = self.dst.as_ref().map_or(0, |d| d.frame_bytes() / self.channels) as u64;
                    if frame > 0 && self.skip >= frame {
                        self.skip -= frame;
                        self.read += frame;
                        continue;
                    }
                    pieces.push(piece);
                }
                if pieces.is_empty() {
                    self.check_end();
                    return Ok(None);
                }
                let packed: Vec<&[u8]> = pieces.iter().filter_map(|p| if let Piece::Dst(d) = p { Some(&d[..]) } else { None }).collect();
                let mut unpacked = self.dst.as_mut().map(|d| d.decode(&packed)).unwrap_or_default().into_iter();
                self.ahead.extend(pieces.into_iter().map(|p| match p {
                    Piece::Dsd(data) => Some(data),
                    Piece::Dst(_) => unpacked.next().and_then(|u| u.ok()),
                    Piece::Missing => None,
                }));
            }
            let Some(piece) = self.ahead.pop_front() else { return Ok(None) };
            let mut data = piece.unwrap_or_else(|| {
                self.bad += 1;
                vec![crate::wavpack::DSD_SILENCE; (self.rate / sacd::FRAMES_PER_SEC) as usize * self.channels]
            });
            let frames = (data.len() / self.channels) as u64;
            self.read += frames;
            let skip = self.skip.min(frames);
            self.skip -= skip;
            let keep = self.left.map_or(frames - skip, |l| l.min(frames - skip));
            if let Some(left) = &mut self.left {
                *left -= keep;
            }
            data.truncate((skip + keep) as usize * self.channels);
            data.drain(..skip as usize * self.channels);
            if !data.is_empty() {
                return Ok(Some(data));
            }
        }
    }
}

impl Drop for Dsd {
    fn drop(&mut self) {
        if self.bad > 0 {
            let s = if self.bad == 1 { "" } else { "s" };
            crate::errlog::report(&self.label, &format!("{} damaged part{s} of the DSD couldn't be read or unpacked and became silence", self.bad));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsdfile::made;
    use crate::testing::Temp;

    impl Temp {
        /// All its DSD between two times (0 and 0: the whole), and the reader.
        fn read(&self, start: f64, end: f64) -> (Dsd, Vec<u8>) {
            crate::decode::init();
            let t = Track { path: self.0.clone(), start, end, ..Default::default() };
            let mut d = Dsd::open(&t).unwrap().expect("DSD");
            let mut all = Vec::new();
            while let Some(data) = d.next().unwrap() {
                all.extend(data);
            }
            (d, all)
        }
    }
    const RATE: u32 = 352_800;
    const FRAME: usize = 4704;

    fn noise(len: usize) -> Vec<u8> {
        (0..len as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect()
    }
    fn dff(channels: &[&[u8; 4]], compression: &[u8; 4], sound: &[u8]) -> Vec<u8> {
        let chunk = |id: &[u8; 4], body: &[u8]| {
            let mut c = [&id[..], &(body.len() as u64).to_be_bytes(), body].concat();
            c.resize(c.len().next_multiple_of(2), 0);
            c
        };
        let ids = [&(channels.len() as u16).to_be_bytes()[..], &channels.iter().map(|c| &c[..]).collect::<Vec<_>>().concat()].concat();
        let prop = [
            &b"SND "[..],
            &chunk(b"FS  ", &(RATE * 8).to_be_bytes()),
            &chunk(b"CHNL", &ids),
            &chunk(b"CMPR", &[&compression[..], b"\x03DSD"].concat()),
        ]
        .concat();
        chunk(b"FRM8", &[&b"DSD "[..], &chunk(b"FVER", &[1, 5, 0, 0]), &chunk(b"PROP", &prop), sound].concat())
    }
    fn plain(data: &[u8]) -> Vec<u8> {
        let mut c = [&b"DSD "[..], &(data.len() as u64).to_be_bytes(), data].concat();
        c.resize(c.len().next_multiple_of(2), 0);
        c
    }

    #[test]
    fn dff_and_parts_of_it() {
        let data = noise(100_001 * 2);
        let file = Temp::new("plain.dff", &dff(&[b"SLFT", b"SRGT"], b"DSD ", &plain(&data)));
        let (d, all) = file.read(0.0, 0.0);
        assert_eq!((d.rate, &d.chmap[..]), (RATE, &[0, 1][..]));
        assert!(all == data);
        // Tracks of a cue sheet: together they are the whole, each byte once.
        let cuts = [0.0, 0.07, 0.123_456, 0.2, 0.0];
        let mut joined = Vec::new();
        for (i, w) in cuts.windows(2).enumerate() {
            let end = if i == 3 { 1.0 } else { w[1] };
            joined.extend(file.read(w[0], end).1);
        }
        assert!(joined == data);
        // Surrounds are the back ones.
        let data = noise(30_000 * 5);
        let ids = [b"MLFT", b"MRGT", b"C   ", b"LS  ", b"RS  "];
        let (d, all) = Temp::new("five.dff", &dff(&ids, b"DSD ", &plain(&data))).read(0.0, 0.0);
        assert_eq!(d.chmap, [0, 1, 2, 4, 5]);
        assert!(all == data);
    }

    /// Tracks of a cue sheet begin at a block near them, and are, one after the other, the whole file.
    #[test]
    fn wavpack_and_parts_of_it() {
        let data = noise(400_003 * 2);
        let file = Temp::new("whole.wv", b"");
        let mut e = crate::wavpack::DsdEncoder::new(std::fs::File::create(&file.0).unwrap(), &[0, 1], 3, RATE, false).unwrap();
        e.write(&data).unwrap();
        e.finish().unwrap();
        assert!(file.read(0.0, 0.0).1 == data);
        let cuts = [0.0, 0.3, 0.654_321, 0.9, 1.1, 0.0];
        let mut joined = Vec::new();
        for w in cuts.windows(2) {
            let end = if w[1] == 0.0 { 9.0 } else { w[1] };
            joined.extend(file.read(w[0], end).1);
        }
        assert!(joined == data);
        // What is before a track isn't decoded.
        let t = Track { path: file.path().into(), start: 0.9, end: 1.0, ..Default::default() };
        let mut d = Dsd::open(&t).unwrap().unwrap();
        assert_eq!((d.skip, d.read), (0, 317_520));
        d.next().unwrap();
        assert!(d.read < 400_003);
        assert!(file.read(2.0, 0.0).1.is_empty());
    }

    // One-pixel PNGs so both readers see real images, with the back cover first.
    const BACK: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00:~\x9bU\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82";
    const FRONT: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x00\x00\x00\x00:~\x9bU\x00\x00\x00\nIDATx\x9cc\xf8\x0f\x00\x01\x01\x01\x00\xb18\xf6\x14\x00\x00\x00\x00IEND\xaeB`\x82";

    fn id3(version: u8) -> Vec<u8> {
        fn size(n: usize) -> [u8; 4] {
            [21, 14, 7, 0].map(|shift| ((n >> shift) & 127) as u8)
        }
        let mut body = Vec::new();
        let mut frame = |id: &[u8; 4], data: &[u8]| {
            body.extend(id);
            body.extend(if version == 4 { size(data.len()) } else { (data.len() as u32).to_be_bytes() });
            body.extend([0, 0]);
            body.extend(data);
        };
        frame(b"TIT2", b"\0Caf\xe9");
        frame(b"TPE1", b"\0Artist");
        frame(b"TPE2", b"\0Various");
        frame(b"TRCK", b"\x003/12");
        frame(b"TPOS", b"\x002/4");
        frame(b"TCON", b"\0Jazz");
        frame(if version == 3 { b"TYER" } else { b"TDRC" }, b"\x002024");
        frame(b"COMM", b"\0eng\0Notes");
        frame(b"TXXX", b"\0LABEL\0Example");
        frame(b"TXXX", b"\0REPLAYGAIN_TRACK_GAIN\0-2.5 dB");
        frame(b"APIC", &[&b"\0image/png\0\x04back\0"[..], BACK].concat());
        frame(b"APIC", &[&b"\0image/png\0\x03front\0"[..], FRONT].concat());
        // Exceed the old limit for a DFF property chunk.
        body.resize(70001, 0);
        [&b"ID3"[..], &[version, 0, 0], &size(body.len()), &body].concat()
    }

    fn check_id3(file: &Temp) {
        crate::decode::init();
        let path = file.path();
        let (reader, _) = crate::tags::dsd_info(path, false).unwrap();
        let track = crate::decode::probe_file(path).unwrap().remove(0);
        assert_eq!(track.title, "Café");
        assert_eq!(track.artist, "Artist");
        assert_eq!(track.album_artist, "Various");
        assert_eq!(track.track_no, "3/12");
        assert_eq!(track.disc, "2");
        assert_eq!(track.year, "2024");
        assert_eq!(track.comment, "Notes");
        assert_eq!(track.genre, "Jazz");
        assert_eq!(track.track_gain, "-2.5 dB");
        let (fields, pictures) = crate::tags::read_with_pictures(path).unwrap();
        assert_eq!(fields["tracknumber"], "3");
        assert_eq!(fields["totaltracks"], "12");
        assert_eq!(fields["totaldiscs"], "4");
        let properties = crate::tags::read_t(&track).unwrap();
        assert_eq!(properties["label"], "Example");
        assert_eq!(properties["totaltracks"], "12");
        assert_eq!(fields, crate::tags::read(path).unwrap());
        assert_eq!(pictures, 2);
        assert!(crate::tags::has_picture(path));
        let (cover, ext) = crate::tags::embedded_cover(path).unwrap().unwrap();
        assert_eq!(ext, "png");
        assert_eq!(cover, FRONT);
        assert_eq!(track.rate, reader.rate);
    }

    /// No tag, but sound all the same.
    fn check_bad_id3(name: &str, bytes: &[u8], data: &[u8]) {
        let file = Temp::new(name, bytes);
        let (_, tags) = crate::tags::dsd_info(file.path(), false).unwrap();
        assert!(tags.text.is_empty());
        assert!(file.read(0.0, 0.0).1 == data);
    }

    #[test]
    fn dff_id3_in_properties_or_after_audio() {
        let data = noise(47040);
        let raw = dff(&[b"SLFT", b"SRGT"], b"DSD ", &plain(&data));
        for nested in [true, false] {
            let mut bytes = raw.clone();
            let tag = id3(if nested { 3 } else { 4 });
            let mut chunk = [&b"ID3 "[..], &(tag.len() as u64).to_be_bytes(), &tag].concat();
            chunk.resize(chunk.len().next_multiple_of(2), 0);
            if nested {
                let at = bytes.windows(4).position(|w| w == b"PROP").unwrap() + 4;
                let len = u64::from_be_bytes(bytes[at..at+8].try_into().unwrap());
                bytes[at..at+8].copy_from_slice(&(len + chunk.len() as u64).to_be_bytes());
                let end = at + 8 + len as usize;
                bytes.splice(end..end, chunk);
            } else {
                bytes.extend(chunk);
            }
            let size = (bytes.len() - 12) as u64;
            bytes[4..12].copy_from_slice(&size.to_be_bytes());
            let file = Temp::new("id3.dff", &bytes);
            check_id3(&file);
            assert!(file.read(0.0, 0.0).1 == data);
            let pos = bytes.windows(4).position(|w| w == b"ID3 ").unwrap() + 12;
            bytes[pos + 6] = 0x7f;
            check_bad_id3("bad-id3.dff", &bytes, &data);
        }
    }

    #[test]
    fn dsf_without_its_padding() {
        let (data, len) = (noise(10_001 * 2), 10_001usize);
        let mut f = made::dsf(2, 2, len as u64 * 8, &made::blocks(&data, 2));
        let file = Temp::new("plain.dsf", &f);
        let (d, all) = file.read(0.0, 0.0);
        for at in [15, 4095, 4096, 4097, 9001, len, len + 100] {
            let (_, tail) = file.read(at as f64 / RATE as f64, 0.0);
            assert_eq!(tail, data[at.min(len) * 2..]);
        }
        let end = f.len() as u64;
        f[20..28].copy_from_slice(&end.to_le_bytes());
        f.extend(id3(4));
        let size = f.len() as u64;
        f[12..20].copy_from_slice(&size.to_le_bytes());
        let tagged = Temp::new("tagged.dsf", &f);
        check_id3(&tagged);
        assert!(tagged.read(0.0, 0.0).1 == data);
        f[20..28].copy_from_slice(&(end - 1).to_le_bytes());
        check_bad_id3("bad-id3.dsf", &f, &data);
        assert_eq!((d.rate, &d.chmap[..]), (RATE, &[0, 1][..]));
        assert!(all == data, "{} {}", all.len(), data.len());
    }

    #[test]
    fn dst_is_unpacked() {
        // Frames stored as they are, which DST allows, and one that is damaged.
        let data = noise(20 * FRAME * 2);
        let mut sound = [&b"FRTE"[..], &6u64.to_be_bytes(), &20u32.to_be_bytes(), &75u16.to_be_bytes()].concat();
        for (i, frame) in data.chunks(FRAME * 2).enumerate() {
            let body = if i == 11 { vec![0xff; 9] } else { [&[0][..], frame].concat() };
            sound.extend([&b"DSTF"[..], &(body.len() as u64).to_be_bytes(), &body].concat());
            sound.resize(sound.len().next_multiple_of(2), 0);
        }
        let sound = [&b"DST "[..], &(sound.len() as u64).to_be_bytes(), &sound].concat();
        let file = Temp::new("packed.dff", &dff(&[b"SLFT", b"SRGT"], b"DST ", &sound));
        let mut expected = data.clone();
        expected[11 * FRAME * 2..12 * FRAME * 2].fill(crate::wavpack::DSD_SILENCE);
        let (d, all) = file.read(0.0, 0.0);
        assert_eq!(d.bad, 1);
        assert!(all == expected, "{}", all.len());
        let (_, part) = file.read(0.1, 0.21);
        assert!(part == expected[35_280 * 2..74_088 * 2]);
    }

    #[test]
    fn pcm_is_left_alone() {
        let t = Track { path: "/nowhere/x.flac".into(), ..Default::default() };
        assert!(Dsd::open(&t).unwrap().is_none());
    }

    /// A DFF holding these DST frames.
    fn dst_file(ids: &[&[u8; 4]], freq: u32, frames: &[Vec<u8>]) -> Vec<u8> {
        let mut sound = [&b"FRTE"[..], &6u64.to_be_bytes(), &(frames.len() as u32).to_be_bytes(), &75u16.to_be_bytes()].concat();
        for body in frames {
            sound.extend([&b"DSTF"[..], &(body.len() as u64).to_be_bytes(), body, &[0][..body.len() % 2]].concat());
        }
        let sound = [&b"DST "[..], &(sound.len() as u64).to_be_bytes(), &sound].concat();
        let mut f = dff(ids, b"DST ", &sound);
        let at = f.windows(4).position(|w| w == b"FS  ").unwrap() + 12;
        f[at..at + 4].copy_from_slice(&freq.to_be_bytes());
        f
    }

    #[test]
    fn dst_index_and_unindexed_seeks_agree() {
        let frames: Vec<_> = (0..12).map(|i| vec![i; 7 + i as usize]).collect();
        let raw = dst_file(&[b"SLFT", b"SRGT"], RATE * 8, &frames);
        for kind in ["absent", "valid", "invalid"] {
            let mut bytes = raw.clone();
            if kind != "absent" {
                bytes.extend(b"DSTI");
                bytes.extend((12 * frames.len() as u64).to_be_bytes());
                for (i, frame) in frames.iter().enumerate() {
                    let offset = raw.windows(4).enumerate().filter(|(_, id)| *id == b"DSTF").nth(i).unwrap().0 + 12;
                    bytes.extend(if kind == "valid" { offset as u64 } else { u64::MAX }.to_be_bytes());
                    bytes.extend((frame.len() as u32).to_be_bytes());
                }
                let length = (bytes.len() - 12) as u64;
                bytes[4..12].copy_from_slice(&length.to_be_bytes());
            }
            let file = Temp::new(&format!("{kind}.dff"), &bytes);
            let (mut reader, _) = crate::dsdfile::Reader::probe(file.path()).unwrap();
            for i in [9, 2, 11, 0] {
                reader.seek(i as f64 / 75.0).unwrap();
                assert_eq!(reader.read().unwrap().unwrap(), frames[i]);
            }
        }
    }

    #[test]
    fn reject_inconsistent_dff_chunks() {
        let mut bytes = dff(&[b"SLFT", b"SRGT"], b"DSD ", &plain(&noise(128)));
        let pos = bytes.windows(4).position(|id| id == b"CHNL").unwrap();
        bytes[pos+4..pos+12].copy_from_slice(&u64::MAX.to_be_bytes());
        let file = Temp::new("malformed.dff", &bytes);
        assert!(crate::dsdfile::Reader::open(file.path()).is_none());
    }

    /// DST in a DFF plays as the same DSD does in a plain one, from the start and after a seek.
    #[test]
    fn dst_files_play_as_plain_ones() {
        crate::decode::init();
        let ids = [b"SLFT", b"SRGT"];
        let frames = crate::dst::made::frames(2, 40);
        let mut dst = DstFrames::new(2, FRAME);
        let bits: Vec<u8> = dst.decode(&frames).into_iter().flat_map(|f| f.unwrap_or_else(|_| vec![crate::wavpack::DSD_SILENCE; 2 * FRAME])).collect();
        let packed = Temp::new("dst-packed.dff", &dst_file(&ids, RATE * 8, &frames));
        let plain = Temp::new("dst-plain.dff", &dff(&ids, b"DSD ", &plain(&bits)));
        let play = |f: &Temp, from: f64| {
            let mut d = crate::decode::Decoder::open(f.path(), 0).unwrap();
            if from > 0.0 {
                d.seek(from).unwrap();
            }
            let mut all = Vec::new();
            while let Some(c) = d.next().unwrap() {
                all.extend(c.data);
            }
            all
        };
        let whole = play(&packed, 0.0);
        assert!(whole.iter().any(|v| *v != 0) && whole == play(&plain, 0.0));
        // The end is the whole's, but for the conversion's filters: they start anew, and round a
        // little differently.
        for (file, name) in [(&packed, "DST"), (&plain, "plain")] {
            let end = play(file, 0.2);
            let same = &whole[whole.len() - end.len()..];
            assert!(end.len().abs_diff(whole.len() * 5 / 8) <= 2 * FRAME, "{name}: {}", end.len());
            let most = end.iter().zip(same).skip(4000).map(|(a, b)| a.abs_diff(*b) >> 8).max();
            assert!(most <= Some(1), "{name}: {most:?}");
        }
    }

    /// Any number of threads plays the same, from the start and after a seek. One frame is damaged.
    #[test]
    fn threads_change_nothing() {
        crate::decode::init();
        let ids = [b"MLFT", b"MRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "];
        let mut frames = crate::dst::made::frames(6, 30);
        frames[13] = vec![0xff; 9];
        let packed = Temp::new("dst-threads.dff", &dst_file(&ids, RATE * 8, &frames));
        let plain = Temp::new("dsd-threads.dff", &dff(&ids, b"DSD ", &plain(&noise(30 * FRAME * 6))));
        let five = Temp::new("dsd-threads-5.dff", &dff(&[ids[0], ids[1], ids[2], ids[4], ids[5]], b"DSD ", &self::plain(&noise(30 * FRAME * 5))));
        for file in [&packed, &plain, &five] {
            let play = |threads: usize| {
                let mut d = crate::decode::Decoder::open(file.path(), 0).unwrap();
                d.spread(threads);
                let mut all = Vec::new();
                for from in [None, Some(0.25), Some(0.1)] {
                    if let Some(secs) = from {
                        d.seek(secs).unwrap();
                    }
                    while let Some(c) = d.next().unwrap() {
                        all.extend(c.data);
                    }
                }
                all
            };
            let one = play(1);
            assert!(one.iter().any(|v| *v != 0));
            for threads in 2..=5 {
                assert!(play(threads) == one, "{threads} threads");
            }
        }
        // The unpacking alone: vector code or not, the threads give what one decoder does.
        let mut alone = crate::dst::DstDecoder::new(6, FRAME);
        let mut spread = DstFrames::new(6, FRAME);
        spread.spread(4);
        for (frame, got) in frames.iter().zip(spread.decode(&frames)) {
            let mut out = vec![0; alone.frame_bytes()];
            let ok = alone.decode(frame, &mut out).is_ok();
            assert_eq!(ok, got.is_ok());
            assert!(!ok || got.unwrap() == out);
        }
    }

    /// More channels than DST has, or a rate too low for it, is refused, and why is said.
    #[test]
    fn impossible_dst_files() {
        let frames = vec![[&[0x80][..], &[0x55; 9]].concat(); 20];
        let seven = [b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  ", b"X   "];
        for (ids, freq, why) in [(&seven[..], RATE * 8, "DST with 7 channels"), (&seven[..2], 48_000, "DSD at 48000 Hz"), (&seven[..2], 2_048_000, "DST at 2048000 Hz")] {
            let file = Temp::new("dst-impossible.dff", &dst_file(ids, freq, &frames));
            let t = Track { path: file.path().into(), ..Default::default() };
            let e = Dsd::open(&t).err().unwrap();
            assert!(format!("{e:#}").ends_with(why), "{e:#}");
        }
    }

    /// What isn't DSD by its contents, whatever its name, is for others.
    #[test]
    fn other_files_called_dsf() {
        let wav = Temp::new("wave.dsf", &[&b"RIFF\x24\0\0\0WAVEfmt "[..], &[0; 30]].concat());
        let t = Track { path: wav.path().into(), ..Default::default() };
        assert!(Dsd::open(&t).unwrap().is_none());
        let t = Track { path: "/nowhere/x.dsf".into(), ..Default::default() };
        assert!(Dsd::open(&t).is_err());
    }
}
