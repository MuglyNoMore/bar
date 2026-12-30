//! A subset of foobar2000's title formatting, for naming converted and moved files.
//!
//! `%field%` is a tag (missing: "?"), `[...]` is dropped when a field inside it is missing,
//! `'...'` is literal text (`''` is a quote), and `$func(a,b,...)` calls one of the functions
//! below. A '/' in the result separates folders.

use std::borrow::Cow;
use std::collections::BTreeMap;

/// Tag values by lower-case foobar2000 field name (`artist`, `album artist`, `tracknumber`, ...).
pub type Fields = BTreeMap<String, String>;

/// Evaluate `pattern`. Field values have '/' replaced so they cannot create folders.
pub fn format(pattern: &str, fields: &Fields) -> String {
    let mut out = String::with_capacity(128);
    Parser { rest: pattern, fields }.seq(b"", &mut out);
    out
}

/// `format`, or None when a field outside `[...]` is missing.
pub fn complete(pattern: &str, fields: &Fields) -> Option<String> {
    let mut text = String::new();
    let (_, missing) = Parser { rest: pattern, fields }.seq(b"", &mut text);
    (!missing && !text.trim().is_empty()).then_some(text)
}

struct Parser<'a> {
    rest: &'a str,
    fields: &'a Fields,
}

impl<'a> Parser<'a> {
    /// Evaluate until one of `stop` (not consumed) or the end, onto `out`. Returns whether a field was found and whether one
    /// was missing.
    fn seq(&mut self, stop: &[u8], out: &mut String) -> (bool, bool) {
        let (mut found, mut missing) = (false, false);
        loop {
            let plain = self.rest.bytes().position(|b| matches!(b, b'%' | b'[' | b'\'' | b'$') || stop.contains(&b));
            out.push_str(self.take(plain.unwrap_or(self.rest.len())));
            let Some(c) = self.rest.bytes().next().filter(|c| !stop.contains(c)) else { return (found, missing) };
            self.take(1);
            match c {
                b'%' => {
                    let name = self.until('%');
                    let field = self.field(&lower(name));
                    found |= field.is_some();
                    missing |= field.is_none();
                    for (i, part) in field.as_deref().unwrap_or("?").split('/').enumerate() {
                        out.push_str(if i > 0 { "-" } else { "" });
                        out.push_str(part);
                    }
                }
                b'[' => {
                    let from = out.len();
                    let (f, m) = self.seq(b"]", out);
                    self.take(1);
                    if m {
                        out.truncate(from);
                    }
                    found |= f && !m;
                }
                b'\'' => {
                    if self.rest.starts_with('\'') {
                        out.push_str(self.take(1));
                    } else {
                        out.push_str(self.until('\''));
                    }
                }
                _ => {
                    let end = self.rest.find(|c: char| !(c.is_alphanumeric() || c == '_'));
                    let name = self.take(end.unwrap_or(self.rest.len()));
                    if !self.rest.starts_with('(') {
                        out.push('$');
                        out.push_str(name);
                        continue;
                    }
                    self.take(1);
                    let mut args = Vec::new();
                    let mut more = true;
                    while more {
                        let mut text = String::new();
                        let (found, _) = self.seq(b",)", &mut text);
                        args.push((text, found));
                        more = self.take(1) == ",";
                    }
                    let (text, f) = call(&lower(name), &args);
                    out.push_str(&text);
                    found |= f;
                }
            }
        }
    }

    /// The next `n` bytes, or as many as there are.
    fn take(&mut self, n: usize) -> &'a str {
        let (now, rest) = self.rest.split_at(n.min(self.rest.len()));
        self.rest = rest;
        now
    }

    fn until(&mut self, end: char) -> &'a str {
        let (now, rest) = self.rest.split_once(end).unwrap_or((self.rest, ""));
        self.rest = rest;
        now
    }

    fn field(&self, name: &str) -> Option<Cow<'a, str>> {
        let get = |k: &str| self.fields.get(k).map(String::as_str).filter(|v| !v.is_empty());
        let first = |names: &[&str]| names.iter().find_map(|k| get(k));
        let before_slash = |v: &'a str| v.split('/').next().unwrap_or("").trim();
        let found = match name {
            "artist" => first(&["artist", "album artist", "composer", "performer"]),
            "album artist" => first(&["album artist", "artist", "composer"]),
            "track artist" => get("artist").filter(|a| get("album artist").is_some_and(|b| *a != b)),
            "title" => first(&["title", "filename"]),
            "tracknumber" => match before_slash(get(name)?) {
                n if n.len() == 1 => return Some(format!("0{n}").into()),
                n => Some(n),
            },
            "discnumber" => get(name).map(before_slash),
            _ => get(name),
        };
        found.map(Cow::Borrowed)
    }
}

fn lower(name: &str) -> Cow<'_, str> {
    if name.bytes().all(|b| b.is_ascii() && !b.is_ascii_uppercase()) { name.into() } else { name.to_lowercase().into() }
}

/// A function's text, and whether a field was found in its arguments, which each say that of themselves.
fn call(name: &str, args: &[(String, bool)]) -> (String, bool) {
    let arg = |n: usize| args.get(n).map_or("", |a| &a.0);
    let truth = |n: usize| args.get(n).is_some_and(|a| a.1);
    let num = |n: usize| arg(n).trim().parse::<i64>().unwrap_or(0);
    // A width for format!, cut to u16::MAX: format! panics on a larger one.
    let width = |n: usize| num(n).clamp(0, u16::MAX as i64) as usize;
    let text = match name {
        "if" => arg(if truth(0) { 1 } else { 2 }).into(),
        "if2" => arg(if truth(0) { 0 } else { 1 }).into(),
        "if3" => args.iter().find(|a| a.1).or(args.last()).map(|a| a.0.clone()).unwrap_or_default(),
        "ifgreater" => arg(if num(0) > num(1) { 2 } else { 3 }).into(),
        "ifequal" => arg(if num(0) == num(1) { 2 } else { 3 }).into(),
        "strcmp" => return (String::new(), arg(0) == arg(1)),
        "stricmp" => return (String::new(), arg(0).to_lowercase() == arg(1).to_lowercase()),
        "left" | "cut" => first_chars(arg(0), num(1)).into(),
        "right" => arg(0)[first_chars(arg(0), (arg(0).chars().count() as i64).saturating_sub(num(1).max(0))).len()..].to_string(),
        "trim" => arg(0).trim().into(),
        "year" => first_chars(arg(0), 4).into(),
        "num" => {
            let digits = arg(0).bytes().take_while(u8::is_ascii_digit).count();
            format!("{:0width$}", arg(0)[..digits].parse::<i64>().unwrap_or(0), width = width(1))
        }
        "pad" => format!("{:<width$}", arg(0), width = width(1)),
        "lower" => arg(0).to_lowercase(),
        "upper" => arg(0).to_uppercase(),
        "caps" => arg(0)
            .split(' ')
            .map(|w| {
                let mut c = w.chars();
                c.next().map(|f| f.to_uppercase().chain(c.flat_map(char::to_lowercase)).collect()).unwrap_or_default()
            })
            .collect::<Vec<String>>()
            .join(" "),
        "replace" => {
            let mut s = arg(0).to_string();
            for pair in args[1..].chunks(2) {
                if pair.len() == 2 && !pair[0].0.is_empty() {
                    s = s.replace(&pair[0].0, &pair[1].0);
                }
            }
            s
        }
        "len" => arg(0).chars().count().to_string(),
        _ => format!("[unknown function {name}]"),
    };
    (text, args.iter().any(|a| a.1))
}

/// The first `n` characters of a text.
fn first_chars(text: &str, n: i64) -> &str {
    text.char_indices().nth(n.max(0) as usize).map_or(text, |(at, _)| &text[..at])
}

/// Names that are devices on Windows, whatever extension follows.
fn is_device(name: &str) -> bool {
    let name = name.split('.').next().unwrap_or("").trim_end().to_ascii_uppercase();
    let port = name.strip_prefix("COM").or(name.strip_prefix("LPT"));
    matches!(name.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
        || port.is_some_and(|n| matches!(n, "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "\u{b9}" | "\u{b2}" | "\u{b3}"))
}

/// Make a formatted name safe as a relative path: no empty, "." or ".." parts, no NUL, and
/// no part longer than the file system allows. On Windows, also none of the characters it
/// doesn't allow in names, and no names of devices.
pub fn sanitize(path: &str) -> String {
    path.split('/')
        .map(|p| {
            let odd = |c: char| cfg!(windows) && (c < ' ' || r#"<>:"\|?*"#.contains(c));
            let p: String = p.chars().filter(|c| *c != '\0').map(|c| if odd(c) { '-' } else { c }).collect();
            let p = p.trim();
            let mut cut = p.len().min(200);
            while !p.is_char_boundary(cut) {
                cut -= 1;
            }
            // Trailing dots go before the check: a part of dots only (".", "..", "...") is then
            // empty. Windows takes a space off a folder's name, too, and then doesn't find the folder.
            let p = p[..cut].trim_end_matches(|c| c == '.' || cfg!(windows) && c == ' ');
            if p.is_empty() {
                "_".to_string()
            } else if cfg!(windows) && is_device(p) {
                format!("_{p}")
            } else {
                p.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        let mut f = Fields::new();
        f.insert("artist".into(), "AC/DC".into());
        f.insert("album".into(), "Back in Black".into());
        f.insert("tracknumber".into(), "3/10".into());
        f.insert("title".into(), "Hells Bells".into());
        assert_eq!(format("%artist%/%album%/%tracknumber%. %title%", &f), "AC-DC/Back in Black/03. Hells Bells");
        assert_eq!(format("[%discnumber%.]%tracknumber%", &f), "03");
        assert_eq!(format("%album%[ '('%date%')']", &f), "Back in Black");
        f.insert("date".into(), "1980-07-25".into());
        assert_eq!(format("%album%[ '('$year(%date%)')']", &f), "Back in Black (1980)");
        assert_eq!(format("$num(%tracknumber%,3) $upper(%title%)", &f), "003 HELLS BELLS");
        assert_eq!(format("$if(%genre%,yes,no) %genre%", &f), "no ?");
        assert_eq!(format("it''s $if2(%genre%,%album%)", &f), "it's Back in Black");
        assert_eq!(sanitize(" a/../b./"), "a/_/b/_");
        assert_eq!(sanitize("Wait . . ./1"), if cfg!(windows) { "Wait/1" } else { "Wait . . /1" });
        let odd = if cfg!(windows) { "A- B-/C-D" } else { "A: B?/C\\D" };
        assert_eq!(sanitize("A: B?/C\\D"), odd);
    }

    /// What Windows takes in no name, or only for a device.
    #[test]
    fn names_windows_refuses() {
        assert!(["con", "Aux", "NUL.txt", "com1", "LPT9.a.b", "Prn .x", "COM\u{b2}"].iter().all(|n| is_device(n)));
        assert!(!["cone", "a.con", "com", "com10", "comet", "lptx", "", "aux-", "COM\u{b4}"].iter().any(|n| is_device(n)));
        let safe = if cfg!(windows) { "_Con/_aux.b/Line one--two" } else { "Con/aux.b/Line one\r\ntwo" };
        assert_eq!(sanitize("Con/aux.b/Line one\r\ntwo"), safe);
        #[cfg(windows)]
        {
            let dir = crate::testing::Folder::new("devices");
            for name in ["NUL", "Aux", "com1", "a\tb", "x\u{1}", "CON", "\u{7f}"] {
                let made = dir.join(sanitize(&format!("{name}/{name}")));
                std::fs::create_dir_all(made.parent().unwrap()).unwrap();
                std::fs::write(&made, name).unwrap();
                assert_eq!(std::fs::read(&made).unwrap(), name.as_bytes(), "{name:?}");
            }
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 7);
        }
    }

    #[test]
    fn dots_only_parts() {
        assert_eq!(sanitize("..."), "_");
        assert_eq!(sanitize("Band/..../ . /."), "Band/_/_/_");
        assert_eq!(sanitize(&".".repeat(300)), "_");
        // An album and a title of dots, named as the converter and the file mover name files.
        let f = Fields::from([("album".to_string(), "...".to_string()), ("title".to_string(), "...".to_string())]);
        assert_eq!(sanitize(&format("%album%/%title%", &f)), "_/_");
        assert_eq!(sanitize("...And Justice/Vol. 2..."), "...And Justice/Vol. 2");
    }

    #[test]
    fn widths_beyond_format() {
        // A width above u16::MAX, which format! refuses with a panic, counts as u16::MAX.
        let f = Fields::from([("title".to_string(), "Hells Bells".to_string()), ("tracknumber".to_string(), "3".to_string())]);
        assert_eq!(format("$pad(%title%,70000)", &f).len(), 65535);
        assert_eq!(format("$num(%title%,70000)", &f).len(), 65535);
        assert_eq!(format("$num(%tracknumber%,9223372036854775807)", &f).len(), 65535);
        // As the converter and the file mover name files.
        assert_eq!(sanitize(&format("%tracknumber%. $pad(%title%,70000)", &f)), "03. Hells Bells");
        // Other widths are used as given.
        assert_eq!(format("$pad(%title%,13)|$num(%tracknumber%,4)|$pad(x,-5)|$num(7,-1)", &f), "Hells Bells  |0003|x|7");
        assert_eq!(format("$pad(x,65535)", &f).len(), 65535);
    }
}
