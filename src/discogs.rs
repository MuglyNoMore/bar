//! Album tagging from Discogs, as a second source beside MusicBrainz. Releases are turned into
//! the same types, so matching, preview and writing are shared.
//!
//! Discogs wants a personal access token for searching, a User-Agent, and at most 60 requests
//! a minute.

use crate::musicbrainz::{Candidate, MbTrack, Medium, Release};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::io::Write;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::{Duration, Instant};

const API: &str = "https://api.discogs.com";

/// Settings key the token is kept under.
pub const TOKEN_SETTING: &str = "discogs.token";

static TOKEN: Mutex<String> = Mutex::new(String::new());
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

pub fn set_token(token: &str) {
    *TOKEN.lock().unwrap() = token.trim().to_string();
}

fn fetch(url: &str) -> Result<(u16, Vec<u8>)> {
    let token = TOKEN.lock().unwrap().clone();
    if token.is_empty() {
        bail!("Discogs needs a personal access token: fill it in at the top");
    }
    {
        let mut last = LAST.lock().unwrap();
        if let Some(t) = *last {
            std::thread::sleep(Duration::from_millis(1100).saturating_sub(t.elapsed()));
        }
        *last = Some(Instant::now());
    }
    let ua = format!("barfoo/{}", env!("CARGO_PKG_VERSION"));
    // The token goes through standard input: every user can read a program's arguments.
    let mut curl = crate::config::tool("curl")
        .args(["-sS", "-L", "--max-time", "30", "--max-filesize", "67108864", "-w", "\n%{http_code}"])
        .args(["-A", &ua, "-H", "@-", "--", url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("could not run curl")?;
    // If curl has ended already, what it says tells why.
    let _ = curl.stdin.take().unwrap().write_all(format!("Authorization: Discogs token={token}\n").as_bytes());
    let out = curl.wait_with_output().context("could not run curl")?;
    if !out.status.success() {
        bail!("could not reach Discogs: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    let mut body = out.stdout;
    let cut = body.iter().rposition(|&b| b == b'\n').context("curl sent no status")?;
    let status = std::str::from_utf8(&body[cut + 1..]).ok().and_then(|s| s.trim().parse().ok()).context("curl sent no status")?;
    body.truncate(cut);
    Ok((status, body))
}

fn get(url: &str) -> Result<Value> {
    for attempt in 0..3 {
        let (status, body) = fetch(url)?;
        match status {
            200 => return serde_json::from_slice(&body).context("Discogs sent something that isn't JSON"),
            429 | 502 | 503 if attempt < 2 => std::thread::sleep(Duration::from_secs(10)),
            401 => bail!("Discogs refused the token"),
            404 => bail!("Discogs has no such release"),
            st => bail!("Discogs answered {st}"),
        }
    }
    bail!("Discogs is busy; try again in a minute")
}

fn encode(text: &str) -> String {
    text.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

fn s(v: &Value) -> String {
    v.as_str().unwrap_or_default().trim().to_string()
}

fn list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}

/// Discogs tells namesakes apart with "Name (2)": drop that.
fn clean(name: &str) -> String {
    let name = name.trim();
    if let Some((head, tail)) = name.rsplit_once(" (") {
        if tail.strip_suffix(')').is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
            return head.to_string();
        }
    }
    if name == "Various" { "Various Artists".into() } else { name.to_string() }
}

fn credit(v: &Value) -> String {
    let artists = list(v);
    let mut out = String::new();
    for (i, a) in artists.iter().enumerate() {
        let anv = s(&a["anv"]);
        out.push_str(&clean(&if anv.is_empty() { s(&a["name"]) } else { anv }));
        if i + 1 < artists.len() {
            match s(&a["join"]).as_str() {
                "" | "," => out.push_str(", "),
                j => out.push_str(&format!(" {j} ")),
            }
        }
    }
    out
}

/// "3:45" or "1:02:03" in seconds.
fn seconds(text: &str) -> Option<f64> {
    if text.is_empty() {
        return None;
    }
    text.split(':').try_fold(0.0, |t, p| p.trim().parse::<u32>().ok().map(|n| t * 60.0 + n as f64))
}

/// The disc a position such as "2-05", "CD2-5" or "1.03" names. Vinyl sides ("A1") name none.
/// `dotted`: the highest disc one with a dot can name, as "3.1" may be a part of track 3 too.
fn disc_of(position: &str, dotted: u32) -> Option<u32> {
    let at = position.find(['-', '.'])?;
    let (disc, track) = (&position[..at], &position[at + 1..]);
    let most = if position[at..].starts_with('.') { dotted } else { MOST_DISCS };
    if !track.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let digits = disc.trim_start_matches(|c: char| c.is_ascii_alphabetic() || c == ' ');
    // "12.a" style sub-tracks have no disc; nor do absurdly large numbers.
    digits.parse().ok().filter(|d| (1..=most).contains(d))
}

const MOST_DISCS: u32 = 50;

/// The search address for whichever of the three are given.
fn search_url(artist: &str, album: &str, catno: &str) -> String {
    let mut url = format!("{API}/database/search?type=release&per_page=50");
    if !album.is_empty() {
        url.push_str(&format!("&release_title={}", encode(album)));
    }
    if !artist.is_empty() && !artist.eq_ignore_ascii_case("various artists") {
        url.push_str(&format!("&artist={}", encode(artist)));
    }
    if !catno.is_empty() {
        url.push_str(&format!("&catno={}", encode(catno)));
    }
    url
}

/// Releases named `album` (by `artist`, when given) with the catalog number `catno` (when
/// given; the album may then be left out). When nothing fits all of them, the catalog number is
/// looked for alone: the files' artist and album may be spelt differently on Discogs. Search
/// results don't say how many tracks a release has; that is learnt when it is read.
pub fn search(artist: &str, album: &str, catno: &str) -> Result<Vec<Candidate>> {
    let (artist, album, catno) = (artist.trim(), album.trim(), catno.trim());
    if album.is_empty() && catno.is_empty() {
        bail!("Give an album title or a catalog number to look for");
    }
    let full = search_url(artist, album, catno);
    let found = candidates(&get(&full)?);
    let alone = search_url("", "", catno);
    if found.is_empty() && !catno.is_empty() && alone != full {
        return Ok(candidates(&get(&alone)?));
    }
    Ok(found)
}

fn candidates(v: &Value) -> Vec<Candidate> {
    list(&v["results"])
        .iter()
        .map(|r| {
            let full = s(&r["title"]);
            let (a, t) = full.split_once(" - ").unwrap_or(("", &full));
            Candidate {
                id: r["id"].as_u64().unwrap_or(0).to_string(),
                title: t.to_string(),
                artist: clean(a),
                date: r["year"].as_str().map(str::to_string).unwrap_or_default(),
                country: s(&r["country"]),
                format: list(&r["format"]).iter().map(s).collect::<Vec<_>>().join(", "),
                label: s(&r["label"][0]),
                catno: s(&r["catno"]),
                ..Default::default()
            }
        })
        .collect()
}

fn parse_release(r: &Value) -> Release {
    let artist = credit(&r["artists"]);
    // Index tracks hold their parts in sub_tracks; headings aren't tracks.
    // With each, the highest disc a dot in its position can name: none for the parts.
    let discs: u32 = list(&r["formats"]).iter().filter_map(|f| s(&f["qty"]).parse::<u32>().ok()).fold(0, u32::saturating_add);
    let discs = if discs == 0 { MOST_DISCS } else { discs.min(MOST_DISCS) };
    let mut entries: Vec<(&Value, u32)> = Vec::new();
    for t in list(&r["tracklist"]) {
        let subs = list(&t["sub_tracks"]);
        if !subs.is_empty() {
            entries.extend(subs.iter().map(|t| (t, 0)));
        } else if t["type_"].as_str().unwrap_or("track") == "track" {
            entries.push((t, discs));
        }
    }
    let format = s(&r["formats"][0]["name"]);
    let mut media: Vec<Medium> = Vec::new();
    for (t, dotted) in entries {
        let disc = disc_of(&s(&t["position"]), dotted).unwrap_or_else(|| media.last().map_or(1, |m| m.position));
        if media.last().is_none_or(|m| m.position != disc) {
            media.push(Medium { position: disc, format: format.clone(), ..Default::default() });
        }
        let m = media.last_mut().unwrap();
        let own = credit(&t["artists"]);
        m.tracks.push(MbTrack {
            position: m.tracks.len() as u32 + 1,
            title: s(&t["title"]),
            artist: if own.is_empty() { artist.clone() } else { own },
            length: seconds(&s(&t["duration"])),
            ..Default::default()
        });
    }
    let images = list(&r["images"]);
    let cover = images.iter().find(|i| i["type"] == "primary").or(images.first()).map(|i| s(&i["uri"])).unwrap_or_default();
    let joined = |v: &Value| list(v).iter().map(s).collect::<Vec<_>>().join("; ");
    let released = s(&r["released"]).trim_end_matches("-00").trim_end_matches("-00").to_string();
    let date = if released.is_empty() { r["year"].as_u64().filter(|y| *y > 0).map(|y| y.to_string()).unwrap_or_default() } else { released };
    Release {
        id: r["id"].as_u64().unwrap_or(0).to_string(),
        title: s(&r["title"]),
        artist,
        date,
        country: s(&r["country"]),
        barcode: list(&r["identifiers"]).iter().find(|i| i["type"] == "Barcode").map(|i| s(&i["value"]).replace(' ', "")).unwrap_or_default(),
        label: clean(&s(&r["labels"][0]["name"])),
        catno: s(&r["labels"][0]["catno"]),
        group_id: r["master_id"].as_u64().filter(|m| *m > 0).map(|m| m.to_string()).unwrap_or_default(),
        has_front: !cover.is_empty(),
        media,
        discogs: true,
        genre: joined(&r["genres"]),
        style: joined(&r["styles"]),
        cover_url: cover,
        ..Default::default()
    }
}

/// One release with its tracks, and its master's year as the original date.
pub fn release(id: &str) -> Result<Release> {
    let mut r = parse_release(&get(&format!("{API}/releases/{id}"))?);
    if r.media.is_empty() {
        bail!("Discogs sent no tracks for this release");
    }
    if !r.group_id.is_empty() {
        // Extra information only: the release is still usable without it.
        if let Ok(m) = get(&format!("{API}/masters/{}", r.group_id)) {
            r.original_date = m["year"].as_u64().filter(|y| *y > 0).map(|y| y.to_string()).unwrap_or_default();
        }
    }
    Ok(r)
}

/// A release id in pasted text: a number, "[r123]" or a discogs.com/…release/123-… link.
pub fn parse_id(text: &str) -> Option<String> {
    let text = text.trim();
    let rest = if let Some(i) = text.find("/release/") {
        &text[i + 9..]
    } else if text.contains('/') {
        return None;
    } else {
        text.trim_start_matches('[').trim_start_matches('r').trim_end_matches(']')
    };
    let id: String = rest.chars().take_while(char::is_ascii_digit).collect();
    let tail = &rest[id.len()..];
    (!id.is_empty() && (tail.is_empty() || tail.starts_with(['-', '?', '#']))).then_some(id)
}

/// The front cover of a release already read, with its file extension.
pub fn front_cover(url: &str) -> Result<Option<(Vec<u8>, &'static str)>> {
    let (status, data) = fetch(url)?;
    match status {
        200 if data.starts_with(b"\x89PNG") => Ok(Some((data, "png"))),
        200 if data.starts_with(&[0xff, 0xd8]) => Ok(Some((data, "jpg"))),
        200 => Err(anyhow!("the cover is neither JPEG nor PNG")),
        404 => Ok(None),
        st => bail!("Discogs answered {st} for the cover"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_release() {
        let v = serde_json::json!({
            "id": 5, "title": "Set", "year": 1999, "released": "1999-03-00", "master_id": 7,
            "artists": [{"name": "Band (2)", "join": ""}], "genres": ["Rock"],
            "formats": [{"name": "CD"}],
            "tracklist": [
                {"type_": "heading", "position": "", "title": "One"},
                {"type_": "track", "position": "1-1", "title": "A", "duration": "3:05"},
                {"type_": "track", "position": "2-1", "title": "B", "duration": ""}
            ]
        });
        let r = parse_release(&v);
        assert_eq!((r.artist.as_str(), r.date.as_str(), r.media.len()), ("Band", "1999-03", 2));
        assert_eq!(r.media[0].tracks[0].length, Some(185.0));
        assert_eq!(r.media[1].position, 2);
    }

    /// Parts of a track ("3.1") name no disc, and no other does that the release hasn't got.
    #[test]
    fn parts_of_a_track_are_no_discs() {
        let discs = |formats: Value, tracks: Value| -> Vec<(u32, usize)> {
            parse_release(&serde_json::json!({"formats": formats, "tracklist": tracks})).media.iter().map(|m| (m.position, m.tracks.len())).collect()
        };
        let t = |p: &str| serde_json::json!({"type_": "track", "position": p, "title": "x"});
        let index = serde_json::json!({"type_": "index", "position": "", "title": "x", "sub_tracks": [t("3.1"), t("3.2")]});
        let cd = |n: &str| serde_json::json!([{"name": "CD", "qty": n}]);
        assert_eq!(discs(cd("1"), serde_json::json!([t("1"), t("2"), index, t("4")])), [(1, 5)]);
        assert_eq!(discs(cd("3"), serde_json::json!([t("1"), t("2"), index, t("4")])), [(1, 5)]);
        assert_eq!(discs(cd("1"), serde_json::json!([t("1"), t("2.1"), t("2.2"), t("3")])), [(1, 4)]);
        assert_eq!(discs(cd("2"), serde_json::json!([t("1.01"), t("1.02"), t("2.01")])), [(1, 2), (2, 1)]);
        let parts = serde_json::json!({"type_": "index", "title": "x", "sub_tracks": [t("2-1.1"), t("2-1.2")]});
        assert_eq!(discs(cd("2"), serde_json::json!([t("1-1"), parts])), [(1, 1), (2, 2)]);
    }

    /// The token gets there, and not by curl's arguments, which every user can read.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_token_stays_private() {
        use std::io::{Read, Write};
        if crate::config::tool("curl").arg("--version").output().is_err() {
            return;
        }
        let token = format!("made-up-{}", std::process::id());
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/", server.local_addr().unwrap());
        set_token(&token);
        let client = std::thread::spawn(move || fetch(&url));
        let (mut c, _) = server.accept().unwrap();
        let (mut request, mut b) = (Vec::new(), [0; 1024]);
        while !request.ends_with(b"\r\n\r\n") {
            let n = c.read(&mut b).unwrap();
            assert!(n > 0);
            request.extend_from_slice(&b[..n]);
        }
        // curl waits for its answer meanwhile.
        let seen = std::fs::read_dir("/proc").unwrap().flatten().any(|p| {
            std::fs::read(p.path().join("cmdline")).is_ok_and(|a| a.windows(token.len()).any(|w| w == token.as_bytes()))
        });
        c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();
        drop(c);
        assert_eq!(client.join().unwrap().unwrap(), (200, b"{}".to_vec()));
        set_token("");
        assert!(String::from_utf8_lossy(&request).contains(&format!("Authorization: Discogs token={token}\r\n")));
        assert!(!seen, "the token is among a program's arguments");
    }

    #[test]
    fn search_addresses() {
        let base = format!("{API}/database/search?type=release&per_page=50");
        assert_eq!(search_url("A B", "C", ""), format!("{base}&release_title=C&artist=A%20B"));
        assert_eq!(search_url("Various Artists", "C", "XX 1/2"), format!("{base}&release_title=C&catno=XX%201%2F2"));
        assert_eq!(search_url("", "", "XX-1"), format!("{base}&catno=XX-1"));
        assert!(search("Band", " ", " ").is_err());
    }

    #[test]
    fn reads_search_results() {
        let v = serde_json::json!({"results": [
            {"id": 5, "title": "Band (2) - Set", "year": "1999", "country": "UK", "format": ["CD", "Album"], "label": ["Lbl"], "catno": "XX-1"}
        ]});
        let c = candidates(&v);
        assert_eq!((c[0].id.as_str(), c[0].artist.as_str(), c[0].title.as_str(), c[0].catno.as_str()), ("5", "Band", "Set", "XX-1"));
        assert!(candidates(&serde_json::json!({"results": []})).is_empty());
    }

    #[test]
    fn ids_and_positions() {
        assert_eq!(parse_id("https://www.discogs.com/release/249504-Rick-Astley").as_deref(), Some("249504"));
        assert_eq!(parse_id("[r249504]").as_deref(), Some("249504"));
        assert_eq!(parse_id("https://www.discogs.com/master/96559"), None);
        assert_eq!((disc_of("CD2-05", 2), disc_of("A1", 2), disc_of("7", 2)), (Some(2), None, None));
    }
}
