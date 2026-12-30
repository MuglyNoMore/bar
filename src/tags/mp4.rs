//! MP4 and M4A: iTunes' tags, and the place of the index. Atoms that an edit doesn't concern stay byte for byte, known or not. Tags that fit into the
//! room of the old ones are written over them; else a copy is made, in which everything that says where in the file something is gets corrected:
//! `stco` and `co64`, `saio`, `iloc`, fragments' `tfhd` and the `tfra` that lists them. `sidx` counts from its own end, and nothing changes behind that.

use super::{edit, field_name, latin_or_utf8, split_values, with_partners, Fields, Picture};
use anyhow::{bail, ensure, Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;

/// The iTunes text atoms and their fields, as FFmpeg names them. The first of a field is the one that is written.
const ATOMS: &[([u8; 4], &str)] = &[
    (*b"\xa9nam", "title"),
    (*b"\xa9ART", "artist"),
    (*b"\xa9aut", "artist"),
    (*b"aART", "album artist"),
    (*b"\xa9alb", "album"),
    (*b"\xa9day", "date"),
    (*b"\xa9gen", "genre"),
    (*b"\xa9wrt", "composer"),
    (*b"\xa9com", "composer"),
    (*b"\xa9cmt", "comment"),
    (*b"\xa9inf", "comment"),
    (*b"cprt", "copyright"),
    (*b"\xa9cpy", "copyright"),
    (*b"\xa9grp", "grouping"),
    (*b"\xa9lyr", "lyrics"),
    (*b"desc", "description"),
    (*b"ldes", "synopsis"),
    (*b"keyw", "keywords"),
    (*b"catg", "category"),
    (*b"apID", "account_id"),
    (*b"purd", "purchase_date"),
    (*b"sonm", "sort_name"),
    (*b"soar", "sort_artist"),
    (*b"soaa", "sort_album_artist"),
    (*b"soal", "sort_album"),
    (*b"soco", "sort_composer"),
    (*b"sosn", "sort_show"),
    (*b"tvsh", "show"),
    (*b"tvnn", "network"),
    (*b"tven", "episode_id"),
    (*b"\xa9PRD", "producer"),
    (*b"\xa9prd", "producer"),
    (*b"\xa9dir", "director"),
    (*b"\xa9ope", "original_artist"),
    (*b"\xa9st3", "subtitle"),
    (*b"\xa9trk", "tracknumber"),
    (*b"trkn", "tracknumber"),
    (*b"disk", "discnumber"),
    (*b"gnre", "genre"),
];

/// Those that hold a number, and in how many bytes.
const NUMBERS: &[([u8; 4], &str, usize)] = &[
    (*b"cpil", "compilation", 1),
    (*b"pgap", "gapless_playback", 1),
    (*b"rtng", "rating", 1),
    (*b"stik", "media_type", 1),
    (*b"hdvd", "hd_video", 1),
    (*b"pcst", "podcast", 1),
    (*b"akID", "account_type", 1),
    (*b"egid", "episode_uid", 1),
    (*b"tves", "episode_sort", 4),
    (*b"tvsn", "season_number", 4),
];

/// Text that is read, too, but under a name of its own (`----`) unless the file has such an item.
const OTHERS: &[([u8; 4], &str)] = &[
    (*b"\xa9prf", "performers"),
    (*b"\xa9mak", "make"),
    (*b"manu", "make"),
    (*b"\xa9mod", "model"),
    (*b"modl", "model"),
    (*b"name", "name"),
    (*b"\xa9chp", "chapter"),
    (*b"\xa9dis", "disclaimer"),
    (*b"\xa9ed1", "edit_date"),
    (*b"\xa9fmt", "original_format"),
    (*b"\xa9hst", "host_computer"),
    (*b"\xa9req", "playback_requirements"),
    (*b"\xa9src", "original_source"),
    (*b"\xa9url", "url"),
    (*b"\xa9wrn", "warning"),
    (*b"\xa9xyz", "location"),
];

/// The largest index that is taken into memory.
const LARGEST: u64 = 128 << 20;
/// Left empty behind tags that needed a new copy of the file, so that the next edit fits.
const PADDING: usize = 2048;
/// More than this isn't left empty by an edit.
const SLACK: usize = 64 << 10;

fn number(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn long(b: &[u8]) -> u64 {
    u64::from(number(b)) << 32 | u64::from(number(&b[4..]))
}

/// An atom of the file itself.
#[derive(Clone, Copy, Debug)]
struct Top {
    kind: [u8; 4],
    at: u64,
    head: u64,
    len: u64,
}

fn tops(file: &mut (impl Read + Seek)) -> Result<Vec<Top>> {
    let size = file.seek(SeekFrom::End(0))?;
    let mut all: Vec<Top> = Vec::new();
    let mut at = 0;
    let mut whole = false;
    while at < size {
        file.seek(SeekFrom::Start(at))?;
        let mut b = Vec::with_capacity(16);
        file.take(16).read_to_end(&mut b)?;
        let left = size - at;
        let (len, head) = match b.len() {
            0..8 => (left + 1, 8),
            _ => match (number(&b), b.len()) {
                (0, _) => (left, 8),
                (1, 16) => (long(&b[8..]), 16),
                (n, _) => (u64::from(n), 8),
            },
        };
        let mut kind = b.get(4..8).map_or([0; 4], |k| [k[0], k[1], k[2], k[3]]);
        let len = if (head..=left).contains(&len) {
            len
        } else {
            // Sound that is cut short, or what isn't an atom any more: it stays as it is, up to the end.
            ensure!(whole && &kind != b"moov", "damaged MP4 file: an atom ends outside it");
            if !matches!(&kind, b"mdat" | b"moof") {
                kind = [0; 4];
            }
            left
        };
        whole |= &kind == b"moov";
        all.push(Top { kind, at, head: head.min(len), len });
        ensure!(all.len() < 1 << 20, "too many MP4 atoms");
        at += len;
    }
    Ok(all)
}

/// An atom within another: where in that one's content it is, and where its own content begins.
#[derive(Clone, Debug)]
struct Part {
    kind: [u8; 4],
    all: Range<usize>,
    body: usize,
}

impl Part {
    fn inner(&self) -> Range<usize> {
        self.body..self.all.end
    }
}

/// The atoms in this content. Up to seven bytes behind the last one belong to none, as QuickTime ends some lists with a zero.
fn parts(data: &[u8]) -> Result<Vec<Part>> {
    let mut all = Vec::new();
    let mut at = 0;
    while data.len() - at >= 8 {
        let d = &data[at..];
        let (len, head) = match number(d) {
            0 if d[4..8] == [0; 4] && d.iter().all(|&b| b == 0) => break,
            0 => (d.len() as u64, 8),
            1 if d.len() >= 16 => (long(&d[8..]), 16),
            n => (u64::from(n), 8),
        };
        ensure!((head..=d.len() as u64).contains(&len), "damaged MP4 atom");
        let end = at + len as usize;
        all.push(Part { kind: [d[4], d[5], d[6], d[7]], all: at..end, body: at + head as usize });
        at = end;
    }
    Ok(all)
}

fn find(data: &[u8], kind: &[u8; 4]) -> Result<Option<Part>> {
    Ok(parts(data)?.into_iter().find(|p| &p.kind == kind))
}

fn atom(kind: &[u8; 4], content: &[&[u8]]) -> Vec<u8> {
    let len = 8 + content.iter().map(|c| c.len()).sum::<usize>();
    let mut out = Vec::with_capacity(len);
    out.extend((len as u32).to_be_bytes());
    out.extend(kind);
    content.iter().for_each(|c| out.extend(*c));
    out
}

/// Where the atoms begin in a `meta`: QuickTime's has no version before them.
fn meta_start(content: &[u8]) -> usize {
    if content.get(4..8) == Some(b"hdlr") { 0 } else { 4.min(content.len()) }
}

/// The field that an item of `ilst` is shown as; those without an atom of their own are named: `----`, "com.apple.iTunes", NAME.
fn field_of(item: &[u8]) -> String {
    let kind = &item[4..8];
    if kind == b"----" {
        return freeform(item).map(|(_, name)| field_name(&latin_or_utf8(&name))).unwrap_or_default();
    }
    let text = ATOMS.iter().chain(OTHERS).find(|(k, _)| k == kind).map(|(_, f)| *f);
    text.or_else(|| NUMBERS.iter().find(|(k, ..)| k == kind).map(|(_, f, _)| *f)).unwrap_or_default().to_string()
}

/// Who gave a named item its name, and the name.
fn freeform(item: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let d = item.get(8..)?;
    let part = |kind| Some(d.get(find(d, kind).ok()??.inner())?.get(4..)?.to_vec());
    Some((part(b"mean")?, part(b"name")?))
}

/// The item with this value, of the type 0 for bytes, 1 for text and 21 for a number.
fn item(kind: &[u8; 4], of_type: u32, value: &[u8]) -> Vec<u8> {
    atom(kind, &[&atom(b"data", &[&of_type.to_be_bytes(), &[0; 4], value])])
}

fn named(mean: &[u8], name: &[u8], value: &str) -> Vec<u8> {
    let data = atom(b"data", &[&1u32.to_be_bytes(), &[0; 4], value.as_bytes()]);
    atom(b"----", &[&atom(b"mean", &[&[0; 4], mean]), &atom(b"name", &[&[0; 4], name]), &data])
}

/// An item for a field that has no atom, by its name.
fn own(field: &str, value: &str) -> Vec<u8> {
    // foobar2000 writes ReplayGain names in lower case, everything else in upper case.
    let name = if field.starts_with("replaygain_") { field.to_string() } else { field.to_uppercase() };
    named(b"com.apple.iTunes", name.as_bytes(), value)
}

/// The items after an edit.
fn change(items: &mut Vec<Vec<u8>>, current: &Fields, changes: &Fields) -> Result<()> {
    let merged = with_partners(current, changes);
    let half = |k: &str| match merged.get(k).map(|v| v.trim()) {
        None | Some("") => Ok(None),
        Some(v) => v.parse::<u16>().map(Some).map_err(|_| anyhow::anyhow!("MP4 files hold only numbers as {k}, not \"{v}\"")),
    };
    for (field, value) in &merged {
        let pair = match field.as_str() {
            "tracknumber" | "totaltracks" => Some((b"trkn", "tracknumber", "totaltracks")),
            "discnumber" | "totaldiscs" => Some((b"disk", "discnumber", "totaldiscs")),
            _ => None,
        };
        let ours = |i: &[u8]| {
            let f = field_of(i);
            f == *field || pair.is_some_and(|(_, a, b)| f == a || f == b)
        };
        let at = items.iter().position(|i| ours(i)).unwrap_or(items.len());
        let old = items.iter().find(|i| ours(i) && &i[4..8] == b"----").and_then(|i| freeform(i));
        let there = |kind: &[u8; 4]| items.iter().any(|i| i[4..8] == kind[..]);
        let other = OTHERS.iter().find(|(k, f)| f == field && there(k));
        // What has a name of its own keeps it. So does a new rating, which is mostly a listener's: iTunes' own says what isn't for children.
        let number = NUMBERS.iter().find(|(k, f, _)| f == field && (there(k) || old.is_none() && field != "rating"));
        items.retain(|i| !ours(i));
        let new = if let Some((kind, a, b)) = pair {
            match (half(a)?, half(b)?) {
                (None, None) => None,
                // A total alone would be shown as number 0.
                (None, Some(total)) => Some(own(b, &total.to_string())),
                (Some(n), total) => {
                    let mut v = [[0, 0], n.to_be_bytes(), total.unwrap_or(0).to_be_bytes()].concat();
                    v.resize(if kind == b"trkn" { 8 } else { 6 }, 0);
                    Some(item(kind, 0, &v))
                }
            }
        } else if value.is_empty() {
            None
        } else if let Some((kind, _, size)) = number {
            let n = value.trim().parse::<u8>().map_err(|_| anyhow::anyhow!("MP4 files hold only small numbers as {field}, not \"{value}\""))?;
            Some(item(kind, 21, &u32::from(n).to_be_bytes()[4 - size..]))
        } else {
            let value = split_values(field, value).join("; ");
            Some(match (ATOMS.iter().find(|(_, f)| f == field).or(other), old) {
                (Some((kind, _)), _) => item(kind, 1, value.as_bytes()),
                (None, Some((mean, name))) => named(&mean, &name, &value),
                (None, None) => own(field, &value),
            })
        };
        items.splice(at..at, new);
    }
    Ok(())
}

/// A new MP4's `ilst` with `tags`, which have FFmpeg's names, the encoder's and iTunes' count of samples.
pub(crate) fn new_ilst(tags: &[(String, String)], pictures: &[Picture], encoder: &str, smpb: &str) -> Result<Vec<u8>> {
    let (mut fields, mut items, mut others) = (Fields::new(), Vec::new(), Vec::new());
    let whole = |v: &str| v.trim().parse::<u16>().is_ok();
    for (k, v) in tags.iter().filter(|t| !t.1.trim().is_empty()) {
        // There is no place for the language of lyrics.
        let field = Some(field_name(k)).filter(|f| f.strip_prefix("lyrics-").is_none_or(|l| l.len() != 3)).unwrap_or("lyrics".into());
        let v = v.replace('\0', "; ");
        let total = match field.as_str() {
            "tracknumber" => "totaltracks",
            "discnumber" => "totaldiscs",
            _ => "",
        };
        let large = NUMBERS.iter().any(|(_, f, _)| *f == field) && v.trim().parse::<u8>().is_err();
        match v.split_once('/').filter(|_| !total.is_empty()) {
            Some((n, of)) if whole(n) && whole(of) => {
                fields.insert(field, n.trim().into());
                fields.insert(total.into(), of.trim().into());
            }
            // What isn't a number, as "A1", stays under a name of its own.
            _ if large || (!total.is_empty() || field.starts_with("total")) && !whole(&v) => others.push(own(&field, &v)),
            _ => drop(fields.entry(field).or_insert(v)),
        }
    }
    change(&mut items, &Fields::new(), &fields)?;
    items.append(&mut others);
    items.push(item(b"\xa9too", 1, encoder.as_bytes()));
    items.push(named(b"com.apple.iTunes", b"iTunSMPB", smpb));
    if !pictures.is_empty() {
        // Which of them is the front cover only their order tells.
        let mut all: Vec<&Picture> = pictures.iter().collect();
        all.sort_by_key(|p| p.kind != 3);
        let kind = |p: &Picture| match &p.mime[..] {
            "image/jpeg" => 13u32,
            "image/png" => 14,
            "image/bmp" => 27,
            _ => 0,
        };
        let all: Vec<Vec<u8>> = all.into_iter().map(|p| atom(b"data", &[&kind(p).to_be_bytes(), &[0; 4], &p.data])).collect();
        items.push(atom(b"covr", &all.iter().map(|d| &d[..]).collect::<Vec<_>>()));
    }
    let items: Vec<&[u8]> = items.iter().map(|i| &i[..]).collect();
    Ok(atom(b"ilst", &items))
}

pub(super) enum Task<'a> {
    Change(&'a Fields),
    NoPictures,
    /// All tags, pictures and chapters go. What says how much silence the encoder added stays.
    RemoveAll,
    /// The index before the sound.
    Front,
}

/// Where the tags are in the index.
struct Place {
    /// Of `udta` and its `meta`, in the content of what they are in.
    udta: Option<Part>,
    meta: Option<Part>,
    /// `ilst` and the free room right behind it.
    ilst: Option<Range<usize>>,
    items: Vec<Vec<u8>>,
}

impl Place {
    fn find(movie: &[u8]) -> Result<Place> {
        let mut place = Place { udta: None, meta: None, ilst: None, items: Vec::new() };
        for udta in parts(movie)?.into_iter().filter(|p| &p.kind == b"udta") {
            let inside = &movie[udta.inner()];
            let meta = find(inside, b"meta")?;
            if meta.is_none() {
                place.udta.get_or_insert(udta);
                continue;
            }
            let content = &inside[meta.as_ref().map(Part::inner).unwrap_or_default()];
            let start = meta_start(content);
            let all = parts(&content[start..])?;
            ensure!(!all.iter().any(|p| &p.kind == b"keys"), "MP4 tags of a kind that barfoo can't change");
            if let Some(i) = all.iter().position(|p| &p.kind == b"ilst") {
                let list = &content[start..][all[i].inner()];
                place.items = parts(list)?.into_iter().map(|p| {
                    // With a size of four bytes, whatever it had.
                    atom(&p.kind, &[&list[p.inner()]])
                }).collect();
                let free = all[i + 1..].iter().take_while(|p| matches!(&p.kind, b"free" | b"skip")).last();
                place.ilst = Some(start + all[i].all.start..start + free.unwrap_or(&all[i]).all.end);
            }
            (place.udta, place.meta) = (Some(udta), meta);
            break;
        }
        // What something is added to.
        let inside = place.udta.as_ref().map_or(movie, |u| &movie[u.inner()]);
        let list = match &place.meta {
            Some(m) => &inside[m.inner()][meta_start(&inside[m.inner()])..],
            None => inside,
        };
        let open = |p: &Part| number(&list[p.all.start..]) == 0;
        ensure!(place.ilst.is_some() || !parts(list)?.last().is_some_and(open), "damaged MP4 file: an atom without a size leaves no room for tags");
        Ok(place)
    }

    /// The index's content with these items in place of the old ones, and `padding` behind them.
    fn put(&self, movie: &[u8], items: &[Vec<u8>], padding: usize) -> Vec<u8> {
        let items: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
        let mut list = atom(b"ilst", &items);
        if padding >= 8 {
            list.extend(atom(b"free", &[&vec![0; padding - 8]]));
        }
        let replace = |old: &[u8], at: Range<usize>, new: &[u8]| [&old[..at.start], new, &old[at.end..]].concat();
        let inside = self.udta.as_ref().map_or(&[][..], |u| &movie[u.inner()]);
        // Before the zero that may end the list.
        let end = |d: &[u8]| parts(d).ok().and_then(|p| p.last().map(|p| p.all.end)).unwrap_or(0);
        let handler = atom(b"hdlr", &[&[0; 8], b"mdirappl", &[0; 9]]);
        let meta = match &self.meta {
            Some(m) => {
                let content = &inside[m.inner()];
                let start = meta_start(content);
                let at = start + end(&content[start..]);
                let mut new = replace(content, self.ilst.clone().unwrap_or(at..at), &list);
                // Without a handler nobody reads what is in there.
                if !matches!(find(&content[start..], b"hdlr"), Ok(Some(_))) {
                    new.splice(start..start, handler);
                }
                atom(b"meta", &[&new])
            }
            None => atom(b"meta", &[&[0; 4], &handler, &list]),
        };
        let at = self.meta.as_ref().map_or(end(inside)..end(inside), |m| m.all.clone());
        let udta = atom(b"udta", &[&replace(inside, at, &meta)]);
        let at = self.udta.as_ref().map_or(end(movie)..end(movie), |u| u.all.clone());
        replace(movie, at, &udta)
    }
}

/// The index without QuickTime's own strings for these fields, which are read, too, and would keep the old text. None where it has none.
fn without_strings(movie: &[u8], fields: &Fields) -> Result<Option<Vec<u8>>> {
    let mut out: Vec<u8> = Vec::with_capacity(movie.len());
    let mut last = 0;
    for p in parts(movie)? {
        last = p.all.end;
        if &p.kind != b"udta" {
            out.extend(&movie[p.all]);
            continue;
        }
        let inside = &movie[p.inner()];
        let mut kept: Vec<u8> = Vec::with_capacity(inside.len());
        let mut end = 0;
        for q in parts(inside)? {
            end = q.all.end;
            let part = &inside[q.all];
            if matches!(&q.kind, b"meta" | b"----") || !fields.contains_key(&field_of(part)) {
                kept.extend(part);
            }
        }
        kept.extend(&inside[end..]);
        out.extend(atom(b"udta", &[&kept]));
    }
    out.extend(&movie[last..]);
    Ok((out.len() != movie.len()).then_some(out))
}

/// Change an MP4's tags or the place of its index. `current`: the tags as read, for the other half of a number.
pub(super) fn edit(path: &str, current: &Fields, task: Task) -> Result<()> {
    let real = std::fs::canonicalize(path).with_context(|| format!("open {path}"))?;
    let _held = edit::hold(&real);
    let (mut file, writable) = edit::open(&real).with_context(|| format!("open {path}"))?;
    let tops = tops(&mut file).with_context(|| format!("read {path}"))?;
    let index = tops.iter().position(|t| &t.kind == b"moov").with_context(|| format!("{path} has no index"))?;
    ensure!(tops.iter().filter(|t| &t.kind == b"moov").count() == 1, "{path} has more than one index");
    let sound = tops.iter().position(|t| matches!(&t.kind, b"mdat" | b"moof")).with_context(|| format!("{path} holds no sound"))?;
    let top = tops[index];
    ensure!(top.len <= LARGEST, "the index of {path} is larger than barfoo changes ({} MB)", top.len >> 20);
    let mut movie = vec![0; (top.len - top.head) as usize];
    file.seek(SeekFrom::Start(top.at + top.head))?;
    file.read_exact(&mut movie)?;
    let packed = find(&movie, b"cmov")?;
    if let Some(p) = &packed {
        movie = unpack(&movie[p.inner()])?;
    }
    let mut blank = Vec::new();

    let new = match task {
        Task::Front if index < sound && packed.is_none() => return Ok(()),
        Task::Front => movie.clone(),
        Task::RemoveAll => {
            let left = Place::find(&movie).map(|p| p.items).unwrap_or_default().into_iter().filter(|i| field_of(i) == "itunsmpb").collect::<Vec<_>>();
            let bare;
            (bare, blank) = strip(&movie)?;
            if left.is_empty() { bare } else { Place::find(&bare)?.put(&bare, &left, 0) }
        }
        Task::Change(_) | Task::NoPictures => {
            let mut shorter = false;
            if let Task::Change(changes) = task {
                if let Ok(Some(less)) = without_strings(&movie, &with_partners(current, changes)) {
                    (movie, shorter) = (less, true);
                }
            }
            let place = Place::find(&movie).with_context(|| format!("read the tags of {path}"))?;
            let mut items = place.items.clone();
            let old = items.iter().map(Vec::len).sum::<usize>();
            match task {
                Task::Change(changes) => change(&mut items, current, changes)?,
                _ => items.retain(|i| &i[4..8] != b"covr"),
            }
            let size = 8 + items.iter().map(Vec::len).sum::<usize>();
            let room = place.ilst.as_ref().map_or(0, |r| r.len());
            let fits = (size == room || size + 8 <= room) && old.saturating_sub(size) <= SLACK;
            let new = place.put(&movie, &items, if fits { room - size } else { PADDING });
            // Of another size where a header around the tags had 64 bits for its own.
            if fits && packed.is_none() && !shorter && new.len() == movie.len() {
                // Only the bytes that differ, all of them within the tags.
                let Some(first) = new.iter().zip(&movie).position(|(a, b)| a != b) else { return Ok(()) };
                let last = new.iter().zip(&movie).rposition(|(a, b)| a != b).unwrap_or(first);
                writable.with_context(|| format!("open {path} for writing"))?;
                let end = file.metadata()?.len();
                return edit::patch(&mut file, top.at + top.head + first as u64, &new[first..=last], end).with_context(|| format!("write the tags of {path}"));
            }
            new
        }
    };
    let front = matches!(task, Task::Front) && index > sound;
    edit::replace(path, |_, to| {
        let plan = Plan::new(&mut file, &tops, index, if front { sound } else { index }, new)?;
        let mut out = BufWriter::with_capacity(1 << 20, File::create(to)?);
        plan.write(&mut file, &mut out, &blank)?;
        out.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        plan.check(&mut file, &mut File::open(to)?, &blank)?;
        // Windows won't replace a file that is still open.
        drop(file);
        Ok(())
    })
}

/// QuickTime's compressed index.
fn unpack(content: &[u8]) -> Result<Vec<u8>> {
    let method = find(content, b"dcom")?.context("compressed index without its method")?;
    ensure!(content[method.inner()].starts_with(b"zlib"), "the index is compressed in a way barfoo doesn't know");
    let data = find(content, b"cmvd")?.context("compressed index without data")?;
    let data = content[data.inner()].get(4..).context("compressed index without data")?;
    let all = crate::demux::inflate::inflate(data, LARGEST as usize).context("unpack the index")?;
    let movie = find(&all, b"moov")?.context("no index in the compressed one")?;
    Ok(all[movie.inner()].to_vec())
}

/// Content without its tags and without chapters, and the places in the file that held those.
fn strip(movie: &[u8]) -> Result<(Vec<u8>, Vec<Range<u64>>)> {
    // The tracks that others name as their chapters. One with sound is no list of chapters.
    let tracks: Vec<Track> = parts(movie)?.iter().filter(|p| &p.kind == b"trak").map(|p| Track::read(&movie[p.inner()])).collect::<Result<_>>()?;
    let named: HashSet<u32> = tracks.iter().flat_map(|t| &t.chapters).copied().collect();
    let gone: HashSet<u32> = tracks.iter().filter(|t| !t.sound && named.contains(&t.id)).map(|t| t.id).collect();
    let mut out = Vec::with_capacity(movie.len());
    let mut n = 0;
    for p in parts(movie)? {
        match &p.kind {
            b"udta" | b"meta" => {}
            b"trak" => {
                if !gone.contains(&tracks[n].id) {
                    let content = &movie[p.inner()];
                    let mut kept = Vec::new();
                    for q in parts(content)? {
                        match &q.kind {
                            b"udta" | b"meta" => {}
                            b"tref" => {
                                let refs = references(&content[q.inner()], &gone)?;
                                if !refs.is_empty() {
                                    kept.extend(atom(b"tref", &[&refs]));
                                }
                            }
                            _ => kept.extend(&content[q.all]),
                        }
                    }
                    out.extend(atom(b"trak", &[&kept]));
                }
                n += 1;
            }
            _ => out.extend(&movie[p.all]),
        }
    }
    let (away, stay): (Vec<_>, Vec<_>) = tracks.into_iter().filter(|t| !t.elsewhere).partition(|t| gone.contains(&t.id));
    let mut kept: Vec<Range<u64>> = stay.into_iter().flat_map(|t| t.chunks).collect();
    kept.sort_by_key(|r| r.start);
    // Never what another track uses, too. `reach`: the end of the furthest chunk so far.
    let reach: Vec<u64> = kept.iter().scan(0, |far, k| {
        *far = k.end.max(*far);
        Some(*far)
    }).collect();
    let shared = |r: &Range<u64>| {
        let before = kept.partition_point(|k| k.start < r.end);
        before > 0 && reach[before - 1] > r.start
    };
    let mut blank: Vec<Range<u64>> = away.into_iter().flat_map(|t| t.chunks).filter(|r| !shared(r)).collect();
    blank.sort_by_key(|r| r.start);
    Ok((out, blank))
}

/// What `tref` says, without references to these tracks.
fn references(tref: &[u8], gone: &HashSet<u32>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for p in parts(tref)? {
        let ids: Vec<u8> = tref[p.inner()].chunks_exact(4).filter(|id| !gone.contains(&number(id))).flatten().copied().collect();
        if !ids.is_empty() {
            out.extend(atom(&p.kind, &[&ids]));
        }
    }
    Ok(out)
}

#[derive(Default)]
struct Track {
    id: u32,
    sound: bool,
    chapters: Vec<u32>,
    /// Where its samples are in the file, or, if they are elsewhere, in another one.
    chunks: Vec<Range<u64>>,
    elsewhere: bool,
}

impl Track {
    fn read(trak: &[u8]) -> Result<Track> {
        let mut t = Track::default();
        for p in parts(trak)? {
            let d = &trak[p.inner()];
            match &p.kind {
                b"tkhd" => {
                    let at = if d.first() == Some(&1) { 20 } else { 12 };
                    t.id = number(d.get(at..at + 4).context("short track header")?);
                }
                b"tref" => {
                    if let Some(c) = find(d, b"chap")? {
                        t.chapters = d[c.inner()].chunks_exact(4).map(number).collect();
                    }
                }
                b"mdia" => {
                    if let Some(h) = find(d, b"hdlr")? {
                        t.sound = d[h.inner()].get(8..12) == Some(b"soun");
                    }
                    let Some(minf) = find(d, b"minf")? else { continue };
                    let minf = &d[minf.inner()];
                    t.elsewhere = elsewhere(minf)?;
                    if let Some(stbl) = find(minf, b"stbl")? {
                        t.chunks = chunks(&minf[stbl.inner()])?;
                    }
                }
                _ => {}
            }
        }
        Ok(t)
    }
}

/// The entries of a table that begins with a version and their number.
fn entries(d: &[u8], width: usize) -> Result<std::slice::ChunksExact<'_, u8>> {
    ensure!(d.len() >= 8, "short MP4 table");
    let n = (number(&d[4..]) as usize).checked_mul(width).context("damaged MP4 table")?;
    Ok(d[8..].get(..n).context("MP4 table cut short")?.chunks_exact(width))
}

/// Where a track's chunks are.
fn chunks(stbl: &[u8]) -> Result<Vec<Range<u64>>> {
    let get = |kind| -> Result<Option<&[u8]>> { Ok(find(stbl, kind)?.map(|p| &stbl[p.inner()])) };
    let starts: Vec<u64> = match (get(b"stco")?, get(b"co64")?) {
        (Some(d), _) => entries(d, 4)?.map(|e| u64::from(number(e))).collect(),
        (_, Some(d)) => entries(d, 8)?.map(long).collect(),
        _ => return Ok(Vec::new()),
    };
    let (Some(sizes), Some(runs)) = (get(b"stsz")?, get(b"stsc")?) else { return Ok(Vec::new()) };
    ensure!(sizes.len() >= 12, "short MP4 table");
    let same = u64::from(number(&sizes[4..]));
    let mut each = sizes[12..].chunks_exact(4).take(number(&sizes[8..]) as usize).map(|s| u64::from(number(s)));
    let runs: Vec<(usize, u64)> = entries(runs, 12)?.map(|e| (number(e) as usize, u64::from(number(&e[4..])))).collect();
    let mut run = 0;
    let mut out = Vec::with_capacity(starts.len());
    for (i, start) in starts.into_iter().enumerate() {
        while runs.get(run + 1).is_some_and(|r| r.0 <= i + 1) {
            run += 1;
        }
        let n = runs.get(run).map_or(0, |r| r.1);
        let len = if same > 0 { same.saturating_mul(n) } else { each.by_ref().take(n as usize).sum() };
        out.push(start..start.saturating_add(len));
    }
    Ok(out)
}

/// Where everything goes in the new file.
struct Plan {
    tops: Vec<Top>,
    index: usize,
    /// The index's atoms, its header included, and what stays free behind it.
    movie: Vec<u8>,
    /// The parts of the new file in order: an old atom with its content, or that with changed bytes. None is the index.
    order: Vec<(Option<usize>, Option<Vec<u8>>)>,
    /// Where each old atom begins now. That of the index is its new place, that of a free one that was used up has none.
    now: Vec<Option<u64>>,
}

/// A table of 32 bits has to say something above that.
struct TooFar;

impl Plan {
    /// The index with this content comes before the atom `to`.
    fn new(file: &mut File, tops: &[Top], index: usize, to: usize, mut content: Vec<u8>) -> Result<Plan> {
        let mut free = 0;
        for _ in 0..3 {
            let mut movie = atom(b"moov", &[&content]);
            ensure!(movie.len() as u64 <= LARGEST + (1 << 20), "the index would become too large");
            let mut order: Vec<(Option<usize>, Option<Vec<u8>>)> = (0..tops.len()).map(|i| (Some(i), None)).collect();
            order.remove(index);
            order.insert(to, (None, None));
            // With free atoms the sound stays where it is, unless too much would be left empty.
            if to == index {
                let behind = tops[index + 1..].iter().take_while(|t| matches!(&t.kind, b"free" | b"skip")).count();
                let room = tops[index..=index + behind].iter().map(|t| t.len).sum::<u64>() as usize;
                if (movie.len()..=2 * LARGEST as usize).contains(&room) && (room == movie.len() || room - movie.len() >= 8) && room - movie.len() <= SLACK + tops[index + 1..=index + behind].iter().map(|t| t.len).sum::<u64>() as usize {
                    order.drain(to + 1..=to + behind);
                    free = room - movie.len();
                }
            }
            if free > 0 {
                movie.extend((free as u32).to_be_bytes());
                movie.extend(b"free");
                movie.resize(movie.len() + free - 8, 0);
            }
            let mut now = vec![None; tops.len()];
            let mut at = 0;
            for (i, _) in &order {
                now[i.unwrap_or(index)] = Some(at);
                at += i.map_or(movie.len() as u64, |i| tops[i].len);
            }
            let plan = Plan { tops: tops.to_vec(), index, movie, order, now };
            match plan.correct(file, content.len())? {
                Ok(plan) => return Ok(plan),
                Err(TooFar) => content = widen(&content)?,
            }
            free = 0;
        }
        bail!("the places in the index don't settle")
    }

    /// Where a byte of the old file is in the new one. Places outside all atoms are as wrong as before.
    fn map(&self, at: u64) -> u64 {
        let i = self.tops.partition_point(|t| t.at + t.len <= at);
        match (self.tops.get(i), self.now.get(i)) {
            (Some(t), Some(Some(now))) if at >= t.at => at - t.at + now,
            _ => at,
        }
    }

    fn moves(&self) -> bool {
        self.tops.iter().zip(&self.now).enumerate().any(|(i, (t, n))| i != self.index && n.is_some_and(|n| n != t.at))
    }

    /// Correct everything that names a place in the file.
    fn correct(mut self, file: &mut File, content: usize) -> Result<std::result::Result<Plan, TooFar>> {
        if !self.moves() {
            return Ok(Ok(self));
        }
        let mut movie = std::mem::take(&mut self.movie);
        if self.places(&mut movie[8..8 + content], 0, false)?.is_err() {
            return Ok(Err(TooFar));
        }
        self.movie = movie;
        for n in 0..self.order.len() {
            let Some(top) = self.order[n].0.map(|i| self.tops[i]) else { continue };
            if !matches!(&top.kind, b"moof" | b"mfra" | b"meta") {
                continue;
            }
            ensure!(top.len <= LARGEST, "an MP4 atom is larger than barfoo changes");
            let mut data = vec![0; top.len as usize];
            file.seek(SeekFrom::Start(top.at))?;
            file.read_exact(&mut data)?;
            let body = &mut data[top.head as usize..];
            let start = if &top.kind == b"meta" { meta_start(body) } else { 0 };
            ensure!(self.places(&mut body[start..], 0, &top.kind == b"moof")?.is_ok(), "a place in the file no longer fits into 32 bits");
            self.order[n].1 = Some(data);
        }
        Ok(Ok(self))
    }

    fn places(&self, data: &mut [u8], depth: usize, fragment: bool) -> Result<std::result::Result<(), TooFar>> {
        ensure!(depth < 12, "MP4 atoms nested too deep");
        for p in parts(data)? {
            let d = &mut data[p.inner()];
            let done = match &p.kind {
                b"trak" | b"mdia" | b"stbl" | b"udta" | b"traf" => self.places(d, depth + 1, fragment)?,
                b"minf" => {
                    // Samples in other files are at their places there.
                    if elsewhere(d)? { Ok(()) } else { self.places(d, depth + 1, fragment)? }
                }
                b"meta" => {
                    let start = meta_start(d);
                    self.places(&mut d[start..], depth + 1, fragment)?
                }
                b"stco" => {
                    let _ = entries(d, 4)?;
                    let n = number(&d[4..]) as usize;
                    self.table(&mut d[8..8 + n * 4], 4, 4)
                }
                b"co64" => {
                    let _ = entries(d, 8)?;
                    let n = number(&d[4..]) as usize;
                    self.table(&mut d[8..8 + n * 8], 8, 8)
                }
                // In a fragment these count from the place that `tfhd` names.
                b"saio" if !fragment => {
                    ensure!(d.len() >= 8, "short MP4 table");
                    let at = if d[3] & 1 != 0 { 12 } else { 4 };
                    let width = if d[0] == 0 { 4 } else { 8 };
                    let n = number(d.get(at..at + 4).context("short MP4 table")?) as usize;
                    let table = n.checked_mul(width).and_then(|n| d.get_mut(at + 4..)?.get_mut(..n)).context("MP4 table cut short")?;
                    ensure!(self.table(table, width, width).is_ok(), "a place in the file no longer fits into 32 bits");
                    Ok(())
                }
                b"tfhd" if d.get(3).is_some_and(|f| f & 1 != 0) => self.table(d.get_mut(8..16).context("short fragment header")?, 8, 8),
                b"tfra" => {
                    ensure!(d.len() >= 16, "short table of fragments");
                    let width = if d[0] == 0 { 4 } else { 8 };
                    let sizes = d[11];
                    let more = [sizes >> 4 & 3, sizes >> 2 & 3, sizes & 3].iter().map(|n| usize::from(*n) + 1).sum::<usize>();
                    let (n, step) = (number(&d[12..]) as usize, 2 * width + more);
                    let table = n.checked_mul(step).and_then(|n| d.get_mut(16..)?.get_mut(..n)).context("table of fragments cut short")?;
                    // The time comes first.
                    if n == 0 { Ok(()) } else { self.table(&mut table[width..], width, step) }
                }
                b"iloc" => {
                    self.items(d)?;
                    Ok(())
                }
                _ => Ok(()),
            };
            if done.is_err() {
                return Ok(done);
            }
        }
        Ok(Ok(()))
    }

    /// Places of `width` bytes, `step` apart.
    fn table(&self, d: &mut [u8], width: usize, step: usize) -> std::result::Result<(), TooFar> {
        for e in d.chunks_mut(step).filter(|e| e.len() >= width) {
            let e = &mut e[..width];
            if width == 4 {
                let to = u32::try_from(self.map(u64::from(number(e)))).map_err(|_| TooFar)?;
                e.copy_from_slice(&to.to_be_bytes());
            } else {
                e.copy_from_slice(&self.map(long(e)).to_be_bytes());
            }
        }
        Ok(())
    }

    /// `iloc`: items in pieces, each at the sum of the item's place and its own.
    fn items(&self, d: &mut [u8]) -> Result<()> {
        const SHORT: &str = "short MP4 item table";
        let version = *d.first().context(SHORT)?;
        ensure!(version <= 2 && d.len() >= 8, "MP4 item table of a kind barfoo doesn't know");
        let [place, length, base, index] = [d[4] >> 4, d[4] & 15, d[5] >> 4, if version > 0 { d[5] & 15 } else { 0 }].map(usize::from);
        ensure!([place, length, base, index].iter().all(|n| matches!(n, 0 | 4 | 8)), "damaged MP4 item table");
        let get = |d: &[u8], at: usize, n: usize| -> Result<u64> { Ok(d.get(at..at + n).context(SHORT)?.iter().fold(0, |v, &b| v << 8 | u64::from(b))) };
        let put = |d: &mut [u8], at: usize, n: usize, v: u64| -> Result<()> {
            ensure!(n == 8 || n == 4 && v <= u64::from(u32::MAX), "a place in the file no longer fits into 32 bits");
            d[at..at + n].copy_from_slice(&v.to_be_bytes()[8 - n..]);
            Ok(())
        };
        let wide = if version == 2 { 4 } else { 2 };
        let count = get(d, 6, wide)?;
        let mut at = 6 + wide;
        for _ in 0..count {
            at += wide;
            // Counted from elsewhere than the start of the file.
            let within = version > 0 && get(d, at, 2)? & 15 != 0;
            at += if version > 0 { 4 } else { 2 };
            let (base_at, from) = (at, get(d, at, base)?);
            at += base;
            let n = get(d, at, 2)? as usize;
            at += 2;
            let step = index + place + length;
            let places: Vec<usize> = (0..n).map(|i| at + i * step + index).collect();
            at += n * step;
            ensure!(at <= d.len(), SHORT);
            if within {
                continue;
            }
            let old: Vec<u64> = places.iter().map(|p| Ok(from.wrapping_add(get(d, *p, place)?))).collect::<Result<_>>()?;
            let Some(&first) = old.first() else { continue };
            let moved = self.map(first).wrapping_sub(first);
            if old.iter().all(|&o| self.map(o).wrapping_sub(o) == moved) && base > 0 && from.checked_add_signed(moved as i64).is_some() {
                put(d, base_at, base, from.wrapping_add(moved))?;
                continue;
            }
            for (p, o) in places.iter().zip(old) {
                let to = self.map(o);
                ensure!(to == o || place > 0 && to >= from, "the places in an MP4 item table can't be changed");
                if to != o {
                    put(d, *p, place, to - from)?;
                }
            }
        }
        Ok(())
    }

    fn write(&self, file: &mut File, out: &mut impl Write, blank: &[Range<u64>]) -> Result<()> {
        for (i, changed) in &self.order {
            match (i.map(|i| self.tops[i]), changed) {
                (None, _) => out.write_all(&self.movie)?,
                (_, Some(data)) => out.write_all(data)?,
                (Some(t), _) => {
                    let mut at = t.at;
                    let end = t.at + t.len;
                    for r in blank.iter().filter(|r| &t.kind == b"mdat" && r.start >= t.at + t.head && r.end <= end) {
                        if r.start < at {
                            continue;
                        }
                        edit::copy(file, out, at, r.start)?;
                        std::io::copy(&mut std::io::repeat(0).take(r.end - r.start), out)?;
                        at = r.end;
                    }
                    edit::copy(file, out, at, end)?;
                }
            }
        }
        Ok(())
    }

    /// Compare the finished file with the old one: every byte that wasn't meant to change, and where each track's samples are.
    fn check(&self, old: &mut File, new: &mut File, blank: &[Range<u64>]) -> Result<()> {
        const WRONG: &str = "the finished copy isn't what it should be";
        let made = tops(new)?;
        let index = made.iter().find(|t| &t.kind == b"moov").context(WRONG)?;
        let read = |f: &mut File, t: &Top| -> Result<Vec<u8>> {
            let mut d = vec![0; (t.len - t.head) as usize];
            f.seek(SeekFrom::Start(t.at + t.head))?;
            f.read_exact(&mut d)?;
            Ok(match find(&d, b"cmov")? {
                Some(p) => unpack(&d[p.inner()])?,
                None => d,
            })
        };
        let tracks = |movie: &[u8]| -> Result<Vec<Track>> { parts(movie)?.iter().filter(|p| &p.kind == b"trak").map(|p| Track::read(&movie[p.inner()])).collect() };
        let (before, after) = (tracks(&read(old, &self.tops[self.index])?)?, tracks(&read(new, index)?)?);
        for t in &after {
            let was = before.iter().find(|b| b.id == t.id).context(WRONG)?;
            let same = |a: &Range<u64>, b: &Range<u64>| b.start == if was.elsewhere { a.start } else { self.map(a.start) } && b.end - b.start == a.end - a.start;
            ensure!(t.chunks.len() == was.chunks.len() && was.chunks.iter().zip(&t.chunks).all(|(a, b)| same(a, b)), WRONG);
        }
        let mut at = 0;
        old.seek(SeekFrom::Start(0))?;
        new.seek(SeekFrom::Start(0))?;
        let (mut a, mut b) = (BufReader::with_capacity(1 << 20, old), BufReader::with_capacity(1 << 20, new));
        let (mut a_at, mut b_at) = (0, 0);
        let (mut x, mut y) = (vec![0; 1 << 16], vec![0; 1 << 16]);
        for (i, changed) in &self.order {
            let Some(t) = i.map(|i| self.tops[i]) else {
                at += self.movie.len() as u64;
                continue;
            };
            if changed.is_none() {
                // What is in the buffers already isn't read again.
                a.seek_relative(t.at as i64 - a_at as i64)?;
                b.seek_relative(at as i64 - b_at as i64)?;
                (a_at, b_at) = (t.at + t.len, at + t.len);
                let mut from = t.at;
                while from < t.at + t.len {
                    let n = (t.at + t.len - from).min(1 << 16) as usize;
                    a.read_exact(&mut x[..n])?;
                    b.read_exact(&mut y[..n])?;
                    if x[..n] != y[..n] {
                        let meant = |p: u64| blank.iter().any(|r| r.contains(&p));
                        ensure!((0..n).all(|i| x[i] == y[i] || y[i] == 0 && meant(from + i as u64)), WRONG);
                    }
                    from += n as u64;
                }
            }
            at += t.len;
        }
        ensure!(b.seek(SeekFrom::End(0))? == at, WRONG);
        Ok(())
    }
}

/// Are the samples of this `minf` in other files?
fn elsewhere(minf: &[u8]) -> Result<bool> {
    let Some(dinf) = find(minf, b"dinf")? else { return Ok(false) };
    let dinf = &minf[dinf.inner()];
    let Some(dref) = find(dinf, b"dref")? else { return Ok(false) };
    let Some(list) = dinf[dref.inner()].get(8..) else { return Ok(false) };
    let own: Vec<bool> = parts(list)?.iter().map(|p| list[p.inner()].get(3).is_none_or(|f| f & 1 != 0)).collect();
    ensure!(own.iter().all(|o| *o == own[0]), "an MP4 track with sound in several files");
    Ok(own.first() == Some(&false))
}

/// The index with `co64` in place of every `stco`.
fn widen(content: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(content.len());
    let mut end = 0;
    for p in parts(content)? {
        let d = &content[p.inner()];
        match &p.kind {
            b"trak" | b"mdia" | b"minf" | b"stbl" => out.extend(atom(&p.kind, &[&widen(d)?])),
            b"stco" => {
                let wide: Vec<u8> = entries(d, 4)?.flat_map(|e| u64::from(number(e)).to_be_bytes()).collect();
                out.extend(atom(b"co64", &[&d[..8], &wide]));
            }
            _ => out.extend(&content[p.all.clone()]),
        }
        end = p.all.end;
    }
    out.extend(&content[end..]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{read, remove_all, write};
    use super::*;

    fn top(kind: &[u8; 4], at: u64, len: u64) -> Top {
        Top { kind: *kind, at, head: 8, len }
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    fn trak(table: &[u8]) -> Vec<u8> {
        let sizes = atom(b"stsz", &[&words(&[0, 3, 2])]);
        let runs = atom(b"stsc", &[&words(&[0, 1, 1, 1, 1])]);
        let minf = atom(b"minf", &[&atom(b"stbl", &[table, &sizes, &runs])]);
        atom(b"trak", &[&atom(b"tkhd", &[&words(&[0, 0, 0, 1])]), &atom(b"mdia", &[&atom(b"hdlr", &[&words(&[0, 0]), b"soun"]), &minf])])
    }

    fn temporary(name: &str, data: &[u8]) -> String {
        let path = std::env::temp_dir().join(format!("barfoo-mp4-{}-{name}.m4a", std::process::id()));
        std::fs::write(&path, data).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// The places in the index follow what moves, and nothing else; those that no longer fit into 32 bits get 64.
    #[test]
    fn places_of_chunks() {
        let path = temporary("empty", b"");
        let mut file = File::open(&path).unwrap();
        // To the front.
        let movie = trak(&atom(b"stco", &[&words(&[0, 3, 28, 500, 5000])]));
        let size = movie.len() as u64 + 8;
        let tops = [top(b"ftyp", 0, 20), top(b"mdat", 20, 1000), top(b"moov", 1020, size)];
        let plan = Plan::new(&mut file, &tops, 2, 1, movie).unwrap();
        let want = trak(&atom(b"stco", &[&words(&[0, 3, 28 + size as u32, 500 + size as u32, 5000])]));
        assert!(plan.movie[8..] == want);
        // Longer, before more than 4 GB of sound.
        let far = u32::MAX - 100;
        let movie = |table: &[u8], more: usize| [trak(table), atom(b"free", &[&vec![0; more]])].concat();
        let old = movie(&atom(b"stco", &[&words(&[0, 2, 2000, far])]), 0);
        let size = old.len() as u64 + 8;
        let tops = [top(b"ftyp", 0, 20), top(b"moov", 20, size), top(b"mdat", 20 + size, 5 << 30)];
        let new = movie(&atom(b"stco", &[&words(&[0, 2, 2000, far])]), 3000);
        let plan = Plan::new(&mut file, &tops, 1, 1, new).unwrap();
        let shift = plan.movie.len() as u64 - size;
        assert_eq!(shift, 3008);
        let table = [words(&[0, 2]), (2000 + shift).to_be_bytes().to_vec(), (u64::from(far) + shift).to_be_bytes().to_vec()].concat();
        assert!(plan.movie[8..] == movie(&atom(b"co64", &[&table]), 3000));
        std::fs::remove_file(path).unwrap();
    }

    /// The other tables that name places in the file.
    #[test]
    fn places_elsewhere() {
        let plan = Plan { tops: vec![top(b"moov", 0, 100), top(b"mdat", 100, 9900)], index: 0, movie: Vec::new(), order: Vec::new(), now: vec![Some(0), Some(150)] };
        let fixed = |mut d: Vec<u8>, fragment| {
            assert!(plan.places(&mut d, 0, fragment).unwrap().is_ok());
            d
        };
        let tfhd = |base: u32, flags| atom(b"traf", &[&atom(b"tfhd", &[&words(&[flags, 1, 0, base, 7])])]);
        assert!(fixed(tfhd(200, 1), true) == tfhd(250, 1));
        assert!(fixed(tfhd(200, 2), true) == tfhd(200, 2), "without a place");
        let tfra = |a: u32, b: u32| atom(b"tfra", &[&words(&[0, 1, 0, 2, 9000, a]), &[1, 1, 1], &words(&[9500, b]), &[2, 1, 1]]);
        assert!(fixed(tfra(300, 400), false) == tfra(350, 450));
        let saio = |a: u32| atom(b"trak", &[&atom(b"mdia", &[&atom(b"minf", &[&atom(b"stbl", &[&atom(b"saio", &[&words(&[0, 1, a])])])])])]);
        assert!(fixed(saio(100), false) == saio(150));
        // Items with a base of their own, and with one that is 0.
        let iloc = |base: u32, a: u32, b: u32| atom(b"iloc", &[&words(&[0]), &[0x44, 0x40, 0, 1, 0, 1, 0, 0], &words(&[base]), &[0, 2], &words(&[a, 10, b, 10])]);
        assert!(fixed(iloc(200, 0, 50), false) == iloc(250, 0, 50));
        // Both pieces move by the same: the base takes it up.
        assert!(fixed(iloc(0, 200, 300), false) == iloc(50, 200, 300));
        assert!(fixed(iloc(0, 20, 300), false) == iloc(0, 20, 350), "one of them stays");
        assert!(plan.places(&mut atom(b"tfra", &[&words(&[0, 1, 0, 900, 1])]), 0, false).is_err());
    }

    /// A file and its index, whose two chunks must lie where these parts of the sound are.
    fn two_chunks(path: &str, sound: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let d = std::fs::read(path).unwrap();
        let all = tops(&mut File::open(path).unwrap()).unwrap();
        let m = all.iter().find(|t| &t.kind == b"moov").unwrap();
        let movie = d[(m.at + m.head) as usize..(m.at + m.len) as usize].to_vec();
        let trak = find(&movie, b"trak").unwrap().unwrap();
        let chunks = Track::read(&movie[trak.inner()]).unwrap().chunks;
        assert_eq!(chunks.len(), 2);
        for (c, from) in chunks.iter().zip([0, 1000]) {
            assert!(d[c.start as usize..c.end as usize] == sound[from..from + 3]);
        }
        (d, movie)
    }

    /// QuickTime's compressed index behind sound with a size of 64 bits: it is unpacked by an edit, and can go to the front.
    #[test]
    fn packed_index() {
        let sound: Vec<u8> = (0..3000).map(|i| (i * 7) as u8).collect();
        let ftyp = atom(b"ftyp", &[b"qt  \0\0\0\0"]);
        let start = ftyp.len() as u32 + 16;
        let mdat = [&[0, 0, 0, 1][..], b"mdat", &3016u64.to_be_bytes(), &sound].concat();
        let movie = atom(b"moov", &[&atom(b"mvhd", &[&[5; 100]]), &trak(&atom(b"stco", &[&words(&[0, 2, start, start + 1000])]))]);
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(&movie).unwrap();
        let packed = atom(b"cmov", &[&atom(b"dcom", &[b"zlib"]), &atom(b"cmvd", &[&(movie.len() as u32).to_be_bytes(), &e.finish().unwrap()])]);
        let path = temporary("packed", &[&ftyp[..], &mdat, &atom(b"moov", &[&packed])].concat());
        let title = Fields::from([("title".to_string(), "New".to_string())]);
        for task in [Task::Change(&title), Task::Front] {
            edit(&path, &Fields::new(), task).unwrap();
            let (d, movie) = two_chunks(&path, &sound);
            assert!(d.windows(mdat.len()).any(|w| w == mdat));
            assert_eq!(Place::find(&movie).unwrap().items, [item(b"\xa9nam", 1, b"New")]);
        }
        assert_eq!(&std::fs::read(&path).unwrap()[ftyp.len() + 4..][..4], b"moov");
        std::fs::remove_file(path).unwrap();
    }

    /// Items that only a few programs write are changed as what they are; without one the field has a name of its own.
    #[test]
    fn rare_items() {
        let set = |items: &mut Vec<Vec<u8>>, v: &str| change(items, &Fields::new(), &Fields::from([("performers".to_string(), v.to_string())])).unwrap();
        let mut items = vec![item(b"\xa9nam", 1, b"Song"), item(b"\xa9prf", 1, b"A")];
        set(&mut items, "B");
        assert_eq!(items, [item(b"\xa9nam", 1, b"Song"), item(b"\xa9prf", 1, b"B")]);
        set(&mut items, "");
        assert_eq!(items.len(), 1);
        set(&mut items, "C");
        assert_eq!(items[1], named(b"com.apple.iTunes", b"PERFORMERS", "C"));
    }

    /// A listener's rating and iTunes' advice share a field: each stays what it is.
    #[test]
    fn ratings() {
        let set = |items: &mut Vec<Vec<u8>>, v: &str| change(items, &Fields::new(), &Fields::from([("rating".to_string(), v.to_string())]));
        let mut items = vec![named(b"org.player", b"Rating", "3")];
        set(&mut items, "4.5").unwrap();
        assert_eq!(items, [named(b"org.player", b"Rating", "4.5")]);
        items = Vec::new();
        set(&mut items, "5").unwrap();
        assert_eq!(items, [named(b"com.apple.iTunes", b"RATING", "5")]);
        items = vec![item(b"rtng", 21, &[4])];
        set(&mut items, "2").unwrap();
        assert_eq!(items, [item(b"rtng", 21, &[2])]);
        assert!(set(&mut items, "4.5").is_err());
    }

    /// Text that the reader calls otherwise than the item, or that is outside iTunes' list, goes when its field changes.
    #[test]
    fn nothing_old_stays() {
        let none = Fields::from([(field_name("disc_subtitle"), String::new()), ("title".to_string(), String::new())]);
        let mut items = vec![named(b"com.apple.iTunes", b"DISCSUBTITLE", "Live"), named(b"com.apple.iTunes", b"MOOD", "calm")];
        change(&mut items, &Fields::new(), &none).unwrap();
        assert_eq!(items, [named(b"com.apple.iTunes", b"MOOD", "calm")]);
        let string = |kind: &[u8; 4], v: &[u8]| atom(kind, &[&(v.len() as u16).to_be_bytes(), &[0x55, 0xc4], v]);
        let movie = |strings: &[u8]| [atom(b"mvhd", &[&[0; 4]]), atom(b"udta", &[strings, &[0; 4]])].concat();
        let (title, album) = (string(b"\xa9nam", b"Old"), string(b"\xa9alb", b"A"));
        let all = movie(&[&title[..], &album].concat());
        assert_eq!(without_strings(&all, &none).unwrap(), Some(movie(&album)));
        assert_eq!(without_strings(&movie(&album), &none).unwrap(), None);
    }

    /// Chapters go, and their text with them, but nothing that a track with sound uses as well, and nothing outside `mdat`.
    #[test]
    fn chapters_go() {
        let table = |at: &[u32]| atom(b"stco", &[&words(&[0, at.len() as u32]), &words(at)]);
        let mut text = trak(&table(&[40, 52]));
        // Track 2, of another kind.
        let id = text.windows(4).position(|w| w == b"tkhd").unwrap() + 4 + 15;
        text[id] = 2;
        let kind = text.windows(4).position(|w| w == b"soun").unwrap();
        text[kind..kind + 4].copy_from_slice(b"text");
        let mut sound = trak(&table(&[50, 60]));
        let chap = atom(b"tref", &[&atom(b"chap", &[&words(&[2])])]);
        sound.extend(&chap);
        let size = (sound.len() as u32).to_be_bytes();
        sound[..4].copy_from_slice(&size);
        let (left, blank) = strip(&[sound.clone(), text].concat()).unwrap();
        sound.truncate(sound.len() - chap.len());
        let size = (sound.len() as u32).to_be_bytes();
        sound[..4].copy_from_slice(&size);
        assert!(left == sound);
        // The sound's pieces are 50 to 53 and 60 to 62: of the text's, 40 to 43 goes and 52 to 54 stays.
        assert_eq!(blank, [40..43]);
    }

    /// Where the tags' own atoms are damaged new ones are written so that they are found, or not at all.
    #[test]
    fn tags_in_place_of_damaged_ones() {
        let movie = atom(b"udta", &[&atom(b"meta", &[&[0; 60]])]);
        let new = Place::find(&movie).unwrap().put(&movie, &[item(b"\xa9nam", 1, b"x")], 0);
        let place = Place::find(&new).unwrap();
        assert_eq!((place.items.len(), &new[20..28], &new[36..40]), (1, &b"\0\0\0\x21hdlr"[..], &b"mdir"[..]));
        assert_eq!(place.put(&new, &place.items, 0), new);
        let mut open = atom(b"abcd", &[&[1; 20]]);
        open[..4].fill(0);
        assert!(Place::find(&atom(b"udta", &[&open])).is_err() && Place::find(&open).is_err());
    }

    /// A file with what barfoo knows nothing of, and sound that goes on to its end.
    #[test]
    fn unknown_atoms_stay() {
        let sound: Vec<u8> = (0..3000).map(|i| (i * 7) as u8).collect();
        let ftyp = atom(b"ftyp", &[b"M4A \0\0\0\0"]);
        let uuid = atom(b"uuid", &[&[9; 60]]);
        let own = item(b"zzzz", 0, b"what?");
        let cover = item(b"covr", 13, b"\xff\xd8\xff\xd9");
        let movie = |at: u32| {
            let list = atom(b"ilst", &[&item(b"\xa9nam", 1, b"Old"), &own, &cover, &item(b"trkn", 0, &[0, 0, 0, 3, 0, 12, 0, 0])]);
            let meta = atom(b"meta", &[&[0; 4], &atom(b"hdlr", &[&[0; 24]]), &list]);
            let table = atom(b"stco", &[&words(&[0, 2, at, at + 1000])]);
            atom(b"moov", &[&atom(b"mvhd", &[&[5; 100]]), &trak(&table), &atom(b"odd ", &[b"stays"]), &atom(b"udta", &[&meta, &[0; 4]])])
        };
        let start = ftyp.len() + movie(0).len() + uuid.len() + 8;
        let data = [&ftyp[..], &movie(start as u32), &uuid, &[0; 4], b"mdat", &sound].concat();
        let path = temporary("odd", &data);
        let get = |k: &str| read(&path).ok().and_then(|f| f.get(k).cloned());
        // FFmpeg may refuse such a file; what is in it is told by its own bytes.
        let look = || {
            let (d, movie) = two_chunks(&path, &sound);
            assert!(d.ends_with(&sound) && d.windows(uuid.len()).any(|w| w == uuid));
            assert!(d.windows(13).any(|w| w == b"\0\0\0\x0dodd stays"));
            let items = Place::find(&movie).unwrap().items;
            (d.len(), items)
        };
        let named = |items: &[Vec<u8>], f: &str| items.iter().filter(|i| field_of(i) == f).cloned().collect::<Vec<_>>();
        let current: Fields = [("tracknumber", "3"), ("totaltracks", "12")].map(|(a, b)| (a.to_string(), b.to_string())).into();
        let set = |k: &str, v: &str| write(&path, &current, &Fields::from([(k.to_string(), v.to_string())]));
        assert_eq!(look().0, data.len());
        set("title", "A longer title than before").unwrap();
        let (len, items) = look();
        assert!(len > data.len() && items.contains(&own) && items.contains(&cover));
        // From now on there is room.
        set("title", "Another").unwrap();
        set("replaygain_track_gain", "-3.00 dB").unwrap();
        set("totaltracks", "20").unwrap();
        let (now, items) = look();
        assert_eq!(now, len);
        assert_eq!(named(&items, "title"), [item(b"\xa9nam", 1, b"Another")]);
        assert_eq!(named(&items, "tracknumber"), [item(b"trkn", 0, &[0, 0, 0, 3, 0, 20, 0, 0])]);
        assert_eq!(named(&items, "replaygain_track_gain").len(), 1);
        if let Some(title) = get("title") {
            assert_eq!((title.as_str(), get("totaltracks").as_deref()), ("Another", Some("20")));
        }
        // A total alone has a name of its own.
        set("tracknumber", "").unwrap();
        assert_eq!((named(&look().1, "tracknumber").len(), named(&look().1, "totaltracks").len()), (0, 1));
        let before = std::fs::read(&path).unwrap();
        assert!(set("tracknumber", "A1").is_err() && set("compilation", "yes").is_err());
        assert!(std::fs::read(&path).unwrap() == before);
        remove_all(&path).unwrap();
        assert!(look().1.is_empty());
        // Cut within its index, or with atoms that don't fit into each other: refused.
        for bad in [data[..ftyp.len() + 200].to_vec(), { let mut d = data.clone(); d[ftyp.len() + 8] = 1; d }] {
            std::fs::write(&path, &bad).unwrap();
            assert!(set("title", "New").is_err());
            assert!(std::fs::read(&path).unwrap() == bad);
        }
        std::fs::remove_file(&path).unwrap();
    }
}
