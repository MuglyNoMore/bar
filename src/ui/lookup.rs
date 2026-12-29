//! Tagging > Look up tags (MusicBrainz, Discogs or an XML file): find the selected album's release, preview how its tracks
//! line up with the files, then write the tags (and save the front cover when the folder has no
//! picture).

use super::actions::{batch_noted, taggable};
use super::Ui;
use crate::discogs as dg;
use crate::fileops::{self, Step};
use crate::musicbrainz::{self as mb, Candidate, FileInfo, Mapping, Release};
use crate::tags;
use crate::track::{fmt_time, Track};
use crate::xmltags as xt;
use gtk::prelude::*;
use gtk::{gio, glib};
use gtk4 as gtk;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{channel, TryRecvError};
use std::time::Duration;

/// Settings key for the source last chosen.
const SOURCE_SETTING: &str = "lookup.source";
/// Settings key for the XML file last chosen.
const XML_SETTING: &str = "lookup.xml";
/// Settings keys for naming files from an XML file: whether to, and the patterns for files and for
/// disc images.
const RENAME_SETTING: &str = "lookup.rename";
const NAME_SETTING: &str = "lookup.rename.file";
const DISC_NAME_SETTING: &str = "lookup.rename.disc";

/// How many of the best-fitting search results are read in full to compare track lengths.
const CHECK: usize = 6;

/// Run `work` on a thread and `done` with its result back on the main loop.
fn background<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static, done: impl FnOnce(T) + 'static) {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let _ = tx.send(work());
    });
    let mut done = Some(done);
    glib::timeout_add_local(Duration::from_millis(50), move || match rx.try_recv() {
        Ok(v) => {
            if let Some(d) = done.take() {
                d(v);
            }
            glib::ControlFlow::Break
        }
        Err(TryRecvError::Empty) => glib::ControlFlow::Continue,
        Err(TryRecvError::Disconnected) => glib::ControlFlow::Break,
    });
}

/// The most common non-empty value.
fn most_common<'a>(values: impl Iterator<Item = &'a str>) -> String {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for v in values.filter(|v| !v.trim().is_empty()) {
        *counts.entry(v).or_default() += 1;
    }
    counts.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(a.0))).map(|(v, _)| v.to_string()).unwrap_or_default()
}

fn file_name(t: &Track) -> String {
    if t.subtrack > 0 {
        return format!("{} {}", t.track_no, t.display_title());
    }
    Path::new(&t.path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Which song each track is, counted from 0 in the order given. A disc's versions of the same song
/// (its stereo and surround streams, or playlists as long with as many songs) count as one.
fn songs_of(tracks: &[Track]) -> Vec<usize> {
    songs_with(tracks, crate::dvdv::is_dvd_video)
}

/// `songs_of`, with what tells whether a disc is a DVD-Video: some Blu-ray playlists' numbers are like its.
fn songs_with(tracks: &[Track], is_dvd: impl Fn(&str) -> bool) -> Vec<usize> {
    let mut dvds: HashMap<&str, bool> = HashMap::new();
    for t in tracks.iter().filter(|t| crate::dvdv::locate(t.subtrack).is_some()) {
        dvds.entry(&t.path).or_insert_with(|| is_dvd(&t.path));
    }
    let on_dvd = |t: &Track| crate::dvdv::locate(t.subtrack).filter(|_| dvds[t.path.as_str()]);
    let part = |t: &Track| crate::bluray::locate(t.subtrack);
    // Per disc and playlist, how many of one version's songs are selected and how long they are.
    let mut lists: HashMap<(&str, u32), HashMap<usize, f64>> = HashMap::new();
    for t in tracks.iter().filter(|t| t.subtrack > 0) {
        let (playlist, _, chapter) = part(t);
        lists.entry((t.path.as_str(), playlist)).or_default().insert(chapter, t.duration);
    }
    let alike = |path: &str, a: u32, b: u32| {
        let (x, y) = (&lists[&(path, a)], &lists[&(path, b)]);
        let (p, q) = (x.values().sum::<f64>(), y.values().sum::<f64>());
        a == b || (x.len() > 1 && x.len() == y.len() && (p - q).abs() <= p * 0.02)
    };
    let mut firsts: Vec<&Track> = Vec::new();
    tracks
        .iter()
        .map(|t| {
            let same = |f: &&Track| {
                if let (Some((a, sa, ca)), Some((b, sb, cb))) = (on_dvd(f), on_dvd(t)) {
                    return f.path == t.path && (a, ca) == (b, cb) && sa != sb;
                }
                let ((a, sa, ca), (b, sb, cb)) = (part(f), part(t));
                f.subtrack > 0
                    && t.subtrack > 0
                    && f.path == t.path
                    && !t.track_no.trim().is_empty()
                    && f.track_no == t.track_no
                    && ca == cb
                    && (a, sa) != (b, sb)
                    && alike(&t.path, a, b)
            };
            firsts.iter().position(same).unwrap_or_else(|| {
                firsts.push(t);
                firsts.len() - 1
            })
        })
        .collect()
}

/// Cut or pad to `w` characters.
fn cell(text: &str, w: usize) -> String {
    let n = text.chars().count();
    if n > w {
        text.chars().take(w - 1).chain(std::iter::once('…')).collect()
    } else {
        format!("{text}{}", " ".repeat(w - n))
    }
}

/// A drop-down for picking one track, wide enough to tell titles apart.
fn track_list() -> gtk::DropDown {
    let d = gtk::DropDown::builder().hexpand(true).enable_search(true).build();
    d.set_expression(Some(gtk::PropertyExpression::new(gtk::StringObject::static_type(), gtk::Expression::NONE, "string")));
    d.set_search_match_mode(gtk::StringFilterMatchMode::Substring);
    d
}

fn names(items: impl Iterator<Item = String>) -> gtk::StringList {
    let list = gtk::StringList::new(&[]);
    items.for_each(|t| list.append(&cell(&t, 40).trim_end().to_string()));
    list
}

struct Lookup {
    ui: Rc<Ui>,
    win: gtk::Window,
    tracks: Vec<Track>,
    files: Vec<FileInfo>,
    /// Which song each track is, counted from 0: a disc's stereo and surround versions share one.
    songs: Vec<usize>,
    candidates: RefCell<Vec<Candidate>>,
    labels: RefCell<Vec<gtk::Label>>,
    releases: RefCell<HashMap<String, (Release, Mapping)>>,
    /// The release in the preview.
    shown: RefCell<Option<String>>,
    /// Bumped by each search, so the results of an older one are dropped.
    generation: Cell<u32>,
    /// Searching Discogs rather than MusicBrainz.
    discogs: Cell<bool>,
    /// Reading an existing XML file.
    xml: Cell<bool>,
    /// The user clicked a release: don't move the selection for them.
    picked: Cell<bool>,
    /// Selecting a row from code, not a click.
    selecting: Cell<bool>,
    /// Match by order rather than by title and length, and where that starts: which selected
    /// track, and which release track it gets.
    in_order: gtk::CheckButton,
    first_file: gtk::DropDown,
    first_track: gtk::DropDown,
    order_row: gtk::Box,
    /// The matching controls are being set from code for a release, not by the user.
    arranging: Cell<bool>,
    list: gtk::ListBox,
    status: gtk::Label,
    preview: gtk::TextView,
    /// Name the files from an XML file's tags too, and how. The pattern is for disc images when
    /// nothing else is selected.
    rename: gtk::CheckButton,
    pattern: gtk::Entry,
    discs: bool,
    cover: gtk::CheckButton,
    cover_text: String,
    write: gtk::Button,
    /// Folders of the selection with no picture of their own.
    bare_dirs: Vec<String>,
}

pub fn open(ui: &Rc<Ui>) {
    let mut tracks = taggable(ui);
    if tracks.is_empty() {
        return gtk::AlertDialog::builder().message("None of the selected files can be tagged.").modal(true).build().show(Some(&ui.win));
    }
    // In disc and track order where every track is numbered, else as the playlist has them.
    if tracks.iter().all(|t| !t.track_no.trim().is_empty()) {
        let key = |t: &Track| {
            let n = |s: &str| s.trim().split('/').next().and_then(|x| x.parse::<u32>().ok()).unwrap_or(0);
            (n(&t.disc), n(&t.track_no))
        };
        tracks.sort_by_key(key);
    }
    let files: Vec<FileInfo> = tracks.iter().map(|t| FileInfo::new(&t.disc, &t.track_no, &t.title, t.duration)).collect();
    let songs = songs_of(&tracks);
    let artist = most_common(tracks.iter().map(|t| if t.album_artist.is_empty() { t.artist.as_str() } else { t.album_artist.as_str() }));
    let album = most_common(tracks.iter().map(|t| t.album.as_str()));
    let dirs: BTreeSet<String> = tracks.iter().map(|t| crate::art::folder_of(&t.path)).collect();
    let bare_dirs: Vec<String> = dirs.into_iter().filter(|d| crate::art::default_image(&crate::art::images(d)).is_none()).collect();

    let win = gtk::Window::builder()
        .title(format!("Look up tags ({} track{})", tracks.len(), if tracks.len() == 1 { "" } else { "s" }))
        .transient_for(&ui.win)
        .modal(true)
        .default_width(980)
        .default_height(680)
        .build();
    let root = gtk::Box::new(gtk::Orientation::Vertical, 8);
    for m in [gtk::Box::set_margin_top, gtk::Box::set_margin_bottom, gtk::Box::set_margin_start, gtk::Box::set_margin_end] {
        m(&root, 14);
    }
    let grid = gtk::Grid::builder().row_spacing(8).column_spacing(12).build();
    let label = |text: &str| {
        let l = gtk::Label::new(Some(text));
        l.set_xalign(0.0);
        l
    };
    let saved_contact = ui.db.borrow().setting(mb::CONTACT_SETTING).unwrap_or_default();
    let saved_token = ui.db.borrow().setting(dg::TOKEN_SETTING).unwrap_or_default();
    let mode: u32 = match ui.db.borrow().setting(SOURCE_SETTING).as_deref() {
        Some("discogs") => 1,
        Some("xml") => 2,
        _ => 0,
    };
    let (discogs, xml) = (mode == 1, mode == 2);
    let source = gtk::DropDown::from_strings(&["MusicBrainz", "Discogs", "XML file"]);
    source.set_selected(mode);
    let saved_xml = ui.db.borrow().setting(XML_SETTING).unwrap_or_default();
    let xml_e = gtk::Entry::builder().text(&saved_xml).placeholder_text("A metabase XML file, such as Album.xml").hexpand(true).build();
    let choose_b = gtk::Button::with_label("Choose…");
    let token_e = gtk::PasswordEntry::builder()
        .show_peek_icon(true)
        .placeholder_text("Personal access token from discogs.com > Settings > Developers")
        .hexpand(true)
        .build();
    token_e.set_text(&saved_token);
    let contact_e = gtk::Entry::builder()
        .text(&saved_contact)
        .placeholder_text("Your email address: MusicBrainz answers no one without a contact")
        .hexpand(true)
        .build();
    let artist_e = gtk::Entry::builder().text(&artist).hexpand(true).build();
    let album_e = gtk::Entry::builder().text(&album).hexpand(true).build();
    let catno_e = gtk::Entry::builder().placeholder_text("Optional: as printed on the spine or label").hexpand(true).build();
    let id_e = gtk::Entry::builder().placeholder_text("https://musicbrainz.org/release/…").hexpand(true).build();
    let search_b = gtk::Button::with_label("Search");
    let id_b = gtk::Button::with_label("Look up");
    let contact_l = label("Contact");
    let token_l = label("Token");
    let catno_l = label("Catalog number");
    let xml_l = label("XML file");
    let artist_l = label("Artist");
    let album_l = label("Album");
    let id_l = label("Release link or ID");
    grid.attach(&label("Source"), 0, 0, 1, 1);
    grid.attach(&source, 1, 0, 1, 1);
    grid.attach(&contact_l, 0, 1, 1, 1);
    grid.attach(&contact_e, 1, 1, 1, 1);
    grid.attach(&token_l, 0, 1, 1, 1);
    grid.attach(&token_e, 1, 1, 1, 1);
    grid.attach(&xml_l, 0, 1, 1, 1);
    grid.attach(&xml_e, 1, 1, 1, 1);
    grid.attach(&choose_b, 2, 1, 1, 1);
    grid.attach(&artist_l, 0, 2, 1, 1);
    grid.attach(&artist_e, 1, 2, 1, 1);
    grid.attach(&album_l, 0, 3, 1, 1);
    grid.attach(&album_e, 1, 3, 1, 1);
    grid.attach(&search_b, 2, 3, 1, 1);
    grid.attach(&catno_l, 0, 4, 1, 1);
    grid.attach(&catno_e, 1, 4, 1, 1);
    grid.attach(&id_l, 0, 5, 1, 1);
    grid.attach(&id_e, 1, 5, 1, 1);
    grid.attach(&id_b, 2, 5, 1, 1);
    // Only the chosen source's rows show: its sign-in, or for an XML file the file to read.
    let rename_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let show_source = {
        let rename_row = rename_row.clone();
        let (cl, ce, tl, te, id) = (contact_l.clone(), contact_e.clone(), token_l.clone(), token_e.clone(), id_e.clone());
        let (xl, xe, xb) = (xml_l.clone(), xml_e.clone(), choose_b.clone());
        let (nl, ne) = (catno_l.clone(), catno_e.clone());
        let search_rows: Vec<gtk::Widget> = vec![
            artist_l.clone().upcast(),
            artist_e.clone().upcast(),
            album_l.clone().upcast(),
            album_e.clone().upcast(),
            search_b.clone().upcast(),
            id_l.clone().upcast(),
            id_e.clone().upcast(),
            id_b.clone().upcast(),
        ];
        move |mode: u32| {
            let (mb, dg, x) = (mode == 0, mode == 1, mode == 2);
            cl.set_visible(mb);
            ce.set_visible(mb);
            tl.set_visible(dg);
            te.set_visible(dg);
            nl.set_visible(dg);
            ne.set_visible(dg);
            xl.set_visible(x);
            xe.set_visible(x);
            xb.set_visible(x);
            rename_row.set_visible(x);
            search_rows.iter().for_each(|w| w.set_visible(!x));
            id.set_placeholder_text(Some(if dg { "https://www.discogs.com/release/…" } else { "https://musicbrainz.org/release/…" }));
        }
    };
    show_source(mode);
    root.append(&grid);

    let status = label("");
    root.append(&status);
    let list = gtk::ListBox::builder().selection_mode(gtk::SelectionMode::Single).build();
    let list_scroll = gtk::ScrolledWindow::builder().child(&list).min_content_height(170).vexpand(true).build();
    list_scroll.add_css_class("frame");
    root.append(&list_scroll);
    // How the selected tracks line up with the release's.
    let order_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let in_order = gtk::CheckButton::with_label("Match in order, even if not exact");
    in_order.set_tooltip_text(Some("Give the selected tracks the release's songs one after another, whatever their titles, lengths and number"));
    let first_file = track_list();
    first_file.set_model(Some(&names(tracks.iter().enumerate().map(|(i, t)| format!("{}. {}", i + 1, file_name(t))))));
    let first_track = track_list();
    order_row.append(&in_order);
    order_row.append(&label("starting with"));
    order_row.append(&first_file);
    order_row.append(&label("as"));
    order_row.append(&first_track);
    order_row.set_sensitive(false);
    root.append(&order_row);
    let preview = gtk::TextView::builder().editable(false).cursor_visible(false).monospace(true).wrap_mode(gtk::WrapMode::None).build();
    let prev_scroll = gtk::ScrolledWindow::builder().child(&preview).min_content_height(240).vexpand(true).build();
    prev_scroll.add_css_class("frame");
    root.append(&prev_scroll);

    // Naming the files, from an XML file only. A disc image is one file, named after its album.
    let nameable = tracks.iter().any(fileops::nameable);
    let discs = nameable && tracks.iter().filter(|t| fileops::nameable(t)).all(fileops::on_image);
    let rename = gtk::CheckButton::with_label(match (nameable, discs) {
        (false, _) => "Rename the files too (cue sheets and disc folders can't be)",
        (_, true) => "Rename the disc image too, from the XML's tags:",
        _ => "Rename the files too, from the XML's tags:",
    });
    rename.set_tooltip_text(Some("The new names are shown in the preview. The file type stays, and a disc's tag XML is renamed with it."));
    rename.set_sensitive(nameable);
    rename.set_active(nameable && ui.db.borrow().setting(RENAME_SETTING).as_deref() == Some("1"));
    let (key, usual) = if discs { (DISC_NAME_SETTING, fileops::DEFAULT_DISC) } else { (NAME_SETTING, fileops::DEFAULT_RENAME) };
    let pattern = gtk::Entry::builder().text(ui.db.borrow().setting(key).filter(|p| !p.trim().is_empty()).as_deref().unwrap_or(usual)).hexpand(true).build();
    pattern.set_tooltip_text(Some("%title%, %tracknumber%, %artist%, %album artist%, %album%, %date%... A part in [ ] is left out when its tag is missing."));
    pattern.set_sensitive(rename.is_active());
    pattern.set_visible(nameable);
    rename_row.append(&rename);
    rename_row.append(&pattern);
    root.append(&rename_row);

    let cover_text = match bare_dirs.len() {
        0 => "Save the front cover (every folder already has a picture)".to_string(),
        1 => "Save the front cover as folder.jpg (the folder has no picture)".to_string(),
        n => format!("Save the front cover as folder.jpg in the {n} folders with no picture"),
    };
    let cover = gtk::CheckButton::with_label(&cover_text);
    cover.set_active(!bare_dirs.is_empty());
    cover.set_sensitive(false);
    root.append(&cover);
    let bbox = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    bbox.set_halign(gtk::Align::End);
    let cancel = gtk::Button::with_label("Cancel");
    let write = gtk::Button::with_label("Write tags");
    write.add_css_class("suggested-action");
    write.set_sensitive(false);
    bbox.append(&cancel);
    bbox.append(&write);
    root.append(&bbox);
    win.set_child(Some(&root));

    let lk = Rc::new(Lookup {
        ui: ui.clone(),
        win: win.clone(),
        tracks,
        files,
        songs,
        candidates: RefCell::default(),
        labels: RefCell::default(),
        releases: RefCell::default(),
        shown: RefCell::default(),
        generation: Cell::new(0),
        discogs: Cell::new(discogs),
        xml: Cell::new(xml),
        picked: Cell::new(false),
        selecting: Cell::new(false),
        in_order,
        first_file,
        first_track,
        order_row,
        arranging: Cell::new(false),
        list,
        status,
        preview,
        rename,
        pattern,
        discs,
        cover,
        cover_text,
        write,
        bare_dirs,
    });
    {
        let w = win.clone();
        cancel.connect_clicked(move |_| w.close());
    }
    // The contact or token as typed, remembered for next time; false (with a hint) while empty.
    let contact_ok = {
        let (lk, c_e, t_e) = (lk.clone(), contact_e.clone(), token_e.clone());
        Rc::new(move || {
            let discogs = lk.discogs.get();
            let (value, key) = if discogs { (t_e.text(), dg::TOKEN_SETTING) } else { (c_e.text(), mb::CONTACT_SETTING) };
            let c = value.trim().to_string();
            if discogs {
                dg::set_token(&c);
            } else {
                mb::set_contact(&c);
            }
            if c.is_empty() {
                if discogs {
                    lk.status.set_text("Fill in Token first: Discogs needs a personal access token.");
                    t_e.grab_focus();
                } else {
                    lk.status.set_text("Fill in Contact first: MusicBrainz only answers programs that give one.");
                    c_e.grab_focus();
                }
                return false;
            }
            let db = lk.ui.db.borrow();
            if db.setting(key).as_deref() != Some(c.as_str()) {
                db.set_setting(key, &c);
            }
            true
        })
    };
    let do_search = {
        let (lk, a, b, n, ok) = (lk.clone(), artist_e.clone(), album_e.clone(), catno_e.clone(), contact_ok.clone());
        Rc::new(move || {
            if ok() {
                lk.search(a.text().to_string(), b.text().to_string(), n.text().to_string())
            }
        })
    };
    {
        let s = do_search.clone();
        token_e.connect_activate(move |_| s());
    }
    for e in [&contact_e, &artist_e, &album_e, &catno_e] {
        let s = do_search.clone();
        e.connect_activate(move |_| s());
    }
    {
        let s = do_search.clone();
        search_b.connect_clicked(move |_| s());
    }
    let do_id = {
        let (lk, e, ok) = (lk.clone(), id_e.clone(), contact_ok.clone());
        Rc::new(move || match if lk.discogs.get() { dg::parse_id(&e.text()) } else { mb::parse_id(&e.text()) } {
            Some(id) => {
                if ok() {
                    lk.lookup_id(id)
                }
            }
            None => lk.status.set_text("That isn't a release link or ID for the chosen source."),
        })
    };
    {
        let d = do_id.clone();
        id_e.connect_activate(move |_| d());
    }
    id_b.connect_clicked(move |_| do_id());
    {
        let lk2 = lk.clone();
        lk.list.connect_row_selected(move |_, row| {
            let Some(row) = row else { return };
            if !lk2.selecting.get() {
                lk2.picked.set(true);
            }
            lk2.select(row.index() as usize);
        });
    }
    {
        let lk2 = lk.clone();
        lk.in_order.connect_toggled(move |_| lk2.rearranged());
    }
    {
        let lk2 = lk.clone();
        lk.rename.connect_toggled(move |c| {
            lk2.ui.db.borrow().set_setting(RENAME_SETTING, if c.is_active() { "1" } else { "0" });
            lk2.pattern.set_sensitive(c.is_active());
            lk2.rearranged();
        });
    }
    {
        let lk2 = lk.clone();
        lk.pattern.connect_changed(move |_| lk2.rearranged());
    }
    for d in [&lk.first_file, &lk.first_track] {
        let lk2 = lk.clone();
        // Choosing where to start means wanting them in order.
        d.connect_selected_notify(move |_| {
            if !lk2.arranging.replace(true) {
                lk2.in_order.set_active(true);
                lk2.arranging.set(false);
                lk2.rearranged();
            }
        });
    }
    {
        let lk2 = lk.clone();
        lk.write.connect_clicked(move |_| lk2.write_tags());
    }
    {
        let lk2 = lk.clone();
        source.connect_selected_notify(move |d| {
            let mode = d.selected();
            lk2.discogs.set(mode == 1);
            lk2.xml.set(mode == 2);
            lk2.ui.db.borrow().set_setting(SOURCE_SETTING, ["musicbrainz", "discogs", "xml"][mode.min(2) as usize]);
            show_source(mode);
            // Results from the other source no longer apply.
            lk2.reset();
            lk2.fill(Vec::new());
            lk2.releases.borrow_mut().clear();
            lk2.status.set_text(if mode == 2 { "Choose the XML file whose tags to use." } else { "Press Search." });
        });
    }
    // An XML file: read it, and match its tracks to the selected ones by disc track number.
    let do_xml = {
        let (lk, e) = (lk.clone(), xml_e.clone());
        Rc::new(move || {
            let path = e.text().trim().to_string();
            if path.is_empty() {
                return lk.status.set_text("Choose an XML file first.");
            }
            lk.ui.db.borrow().set_setting(XML_SETTING, &path);
            lk.lookup_id(path)
        })
    };
    {
        let d = do_xml.clone();
        xml_e.connect_activate(move |_| d());
    }
    {
        let (parent, e, d) = (win.clone(), xml_e.clone(), do_xml.clone());
        choose_b.connect_clicked(move |_| {
            let filter = gtk::FileFilter::new();
            filter.add_pattern("*.xml");
            filter.add_pattern("*.XML");
            filter.set_name(Some("XML files"));
            let filters = gio::ListStore::new::<gtk::FileFilter>();
            filters.append(&filter);
            let dialog = gtk::FileDialog::builder().title("Choose an XML file").modal(true).filters(&filters).build();
            let (e, d) = (e.clone(), d.clone());
            dialog.open(Some(&parent), gio::Cancellable::NONE, move |r| {
                if let Some(p) = r.ok().and_then(|f| f.path()) {
                    e.set_text(&p.to_string_lossy());
                    d();
                }
            });
        });
    }
    win.present();
    if xml {
        lk.status.set_text("Choose the XML file whose tags to use.");
        choose_b.grab_focus();
    } else if discogs && saved_token.is_empty() {
        lk.status.set_text("Fill in Token: a personal access token from your Discogs developer settings. It is remembered.");
        token_e.grab_focus();
    } else if !discogs && saved_contact.is_empty() {
        lk.status.set_text("Fill in Contact (your email address): MusicBrainz needs one. It is remembered for next time.");
        contact_e.grab_focus();
    } else if !album.is_empty() {
        do_search();
    } else {
        lk.status.set_text("Type the album's title (and artist) and press Search.");
        album_e.grab_focus();
    }
}

impl Lookup {
    fn alive(&self, gen: u32) -> bool {
        self.generation.get() == gen && self.win.is_visible()
    }

    fn row_text(&self, c: &Candidate) -> String {
        let n = self.files.len();
        let tracks: usize = c.media.iter().sum();
        let fit = match self.releases.borrow().get(&c.id) {
            Some((_, m)) => format!("{:>3.0}%", m.score * 100.0),
            None if c.media.is_empty() || mb::rank(c, n).0 < 2 => "   ·".into(),
            None => "   –".into(),
        };
        let count = if c.media.is_empty() { String::new() } else { format!("{tracks} tracks") };
        let mut parts = vec![c.date.clone(), c.country.clone(), c.format.clone(), count];
        let label = [c.label.as_str(), c.catno.as_str()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(" ");
        parts.push(label);
        parts.retain(|p| !p.is_empty());
        format!("{fit}   {} — {}   ·   {}", c.title, c.artist, parts.join("  ·  "))
    }

    fn refresh_row(&self, i: usize) {
        let text = self.row_text(&self.candidates.borrow()[i]);
        if let Some(l) = self.labels.borrow().get(i) {
            l.set_text(&text);
        }
    }

    fn fill(&self, list: Vec<Candidate>) {
        while let Some(row) = self.list.row_at_index(0) {
            self.list.remove(&row);
        }
        *self.candidates.borrow_mut() = list;
        let labels: Vec<gtk::Label> = self
            .candidates
            .borrow()
            .iter()
            .map(|c| {
                let l = gtk::Label::new(Some(&self.row_text(c)));
                l.set_xalign(0.0);
                l.set_margin_top(3);
                l.set_margin_bottom(3);
                l.set_margin_start(6);
                l.set_ellipsize(gtk::pango::EllipsizeMode::End);
                self.list.append(&l);
                l
            })
            .collect();
        *self.labels.borrow_mut() = labels;
    }

    fn reset(&self) -> u32 {
        let gen = self.generation.get() + 1;
        self.generation.set(gen);
        self.picked.set(false);
        *self.shown.borrow_mut() = None;
        self.preview.buffer().set_text("");
        self.write.set_sensitive(false);
        self.cover.set_sensitive(false);
        self.order_row.set_sensitive(false);
        gen
    }

    fn search(self: &Rc<Self>, artist: String, album: String, catno: String) {
        let gen = self.reset();
        self.fill(Vec::new());
        let discogs = self.discogs.get();
        let name = if discogs { "Discogs" } else { "MusicBrainz" };
        self.status.set_text(&format!("Searching {name}…"));
        let lk = self.clone();
        let n = self.files.len();
        background(
            move || if discogs { dg::search(&artist, &album, &catno) } else { mb::search(&artist, &album, n) },
            move |r| {
                if !lk.alive(gen) {
                    return;
                }
                match r {
                    Err(e) => lk.status.set_text(&format!("{e:#}")),
                    Ok(list) if list.is_empty() => lk.status.set_text(&format!("{name} found nothing. Try fewer words, or paste the release's link.")),
                    Ok(mut list) => {
                        let n = lk.files.len();
                        // Releases with as many tracks first, then editions with more.
                        // Discogs gives no track counts: keep its order and read the first few.
                        if !discogs {
                            list.sort_by_key(|c| (mb::rank(c, n), std::cmp::Reverse(c.score)));
                        }
                        let check: Vec<String> = list.iter().filter(|c| discogs || mb::rank(c, n).0 < 2).take(CHECK).map(|c| c.id.clone()).collect();
                        let found = list.len();
                        lk.fill(list);
                        if check.is_empty() {
                            lk.status.set_text(&format!(
                                "{found} releases found, all with fewer than {n} tracks. Pick one to see how the tracks line up."
                            ));
                        } else {
                            lk.check(gen, check, 0);
                        }
                    }
                }
            },
        );
    }

    /// Read the releases in `ids` one after another, scoring each, then pick the best.
    fn check(self: &Rc<Self>, gen: u32, ids: Vec<String>, i: usize) {
        if i == ids.len() {
            self.status.set_text("Percentages: how well the track lengths match. · Not read yet (pick it to see). – Fewer tracks than selected.");
            if !self.picked.get() {
                let best = self
                    .candidates
                    .borrow()
                    .iter()
                    .enumerate()
                    .filter_map(|(j, c)| self.releases.borrow().get(&c.id).map(|(_, m)| (j, m.score)))
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
                if let Some((j, _)) = best {
                    self.select_row(j);
                }
            }
            return;
        }
        self.status.set_text(&format!("Comparing track lengths: release {} of {}…", i + 1, ids.len()));
        let lk = self.clone();
        let id = ids[i].clone();
        self.fetch(gen, id, move |_| lk.check(gen, ids, i + 1));
    }

    /// Read a release (once), score it, update its row, then `then` with whether it worked.
    fn fetch(self: &Rc<Self>, gen: u32, id: String, then: impl FnOnce(bool) + 'static) {
        if self.releases.borrow().contains_key(&id) {
            return then(true);
        }
        let lk = self.clone();
        let (discogs, xml) = (self.discogs.get(), self.xml.get());
        let tracks = if xml { self.tracks.clone() } else { Vec::new() };
        background(
            move || -> anyhow::Result<(Release, Option<Mapping>)> {
                if xml {
                    let r = xt::read(&id)?;
                    let m = xt::map(&tracks, &r);
                    Ok((r, m))
                } else if discogs {
                    Ok((dg::release(&id)?, None))
                } else {
                    Ok((mb::release(&id)?, None))
                }
            },
            move |r| {
                if !lk.alive(gen) {
                    return;
                }
                match r {
                    Ok((rel, m)) => {
                        let m = m.unwrap_or_else(|| mb::map(&lk.files, &rel));
                        let id = rel.id.clone();
                        let counts: Vec<usize> = rel.media.iter().map(|m| m.tracks.len()).collect();
                        lk.releases.borrow_mut().insert(id.clone(), (rel, m));
                        if let Some(c) = lk.candidates.borrow_mut().iter_mut().find(|c| c.id == id) {
                            c.media = counts;
                        }
                        let idx = lk.candidates.borrow().iter().position(|c| c.id == id);
                        if let Some(i) = idx {
                            lk.refresh_row(i);
                        }
                        then(true);
                    }
                    Err(e) => {
                        lk.status.set_text(&format!("{e:#}"));
                        then(false);
                    }
                }
            },
        );
    }

    fn lookup_id(self: &Rc<Self>, id: String) {
        let gen = self.reset();
        self.fill(Vec::new());
        self.status.set_text("Reading the release…");
        let lk = self.clone();
        self.fetch(gen, id.clone(), move |ok| {
            if !ok {
                return;
            }
            let c = {
                let rel = lk.releases.borrow();
                let r = &rel[&id].0;
                Candidate {
                    id: r.id.clone(),
                    // An XML file may name neither album nor artist: show the file instead.
                    title: if r.xml.is_empty() || !r.title.is_empty() {
                        r.title.clone()
                    } else {
                        Path::new(&r.id).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                    },
                    artist: if r.xml.is_empty() || !r.artist.is_empty() { r.artist.clone() } else { "XML file".to_string() },
                    date: r.date.clone(),
                    country: r.country.clone(),
                    format: r.format(),
                    media: r.media.iter().map(|m| m.tracks.len()).collect(),
                    label: r.label.clone(),
                    catno: r.catno.clone(),
                    score: 100,
                }
            };
            lk.fill(vec![c]);
            lk.status.set_text("");
            lk.select_row(0);
        });
    }

    fn select_row(&self, i: usize) {
        if let Some(row) = self.list.row_at_index(i as i32) {
            self.selecting.set(true);
            self.list.select_row(Some(&row));
            self.selecting.set(false);
        }
    }

    /// A release was selected: show it, reading it first if need be.
    fn select(self: &Rc<Self>, i: usize) {
        let Some(id) = self.candidates.borrow().get(i).map(|c| c.id.clone()) else { return };
        *self.shown.borrow_mut() = Some(id.clone());
        if self.releases.borrow().contains_key(&id) {
            return self.arrange(&id);
        }
        self.write.set_sensitive(false);
        self.order_row.set_sensitive(false);
        self.preview.buffer().set_text("Reading the release…");
        let lk = self.clone();
        let gen = self.generation.get();
        self.fetch(gen, id.clone(), move |ok| {
            if ok && lk.shown.borrow().as_deref() == Some(id.as_str()) {
                lk.arrange(&id);
            }
        });
    }

    /// Set the matching controls up for a release and show it. In order from the first track is
    /// chosen when nothing matches otherwise: a disc's "Chapter 1" is like no song's title.
    fn arrange(&self, id: &str) {
        {
            let rel = self.releases.borrow();
            let Some((r, m)) = rel.get(id) else { return };
            self.arranging.set(true);
            let several = r.media.len() > 1;
            let titles = r.media.iter().flat_map(|med| {
                med.tracks.iter().map(move |t| if several { format!("{}.{:02} {}", med.position, t.position, t.title) } else { format!("{}. {}", t.position, t.title) })
            });
            self.first_track.set_model(Some(&names(titles)));
            self.first_file.set_selected(0);
            self.first_track.set_selected(0);
            self.in_order.set_active(m.pairs.iter().all(Option::is_none));
            self.order_row.set_sensitive(true);
            self.arranging.set(false);
        }
        self.show(id);
    }

    /// The user changed how the tracks are matched.
    fn rearranged(&self) {
        if self.arranging.get() {
            return;
        }
        let id = self.shown.borrow().clone();
        if let Some(id) = id {
            self.show(&id);
        }
    }

    /// The matching to use for a release: in order if so chosen, else the automatic one.
    fn mapping(&self, r: &Release, auto: &Mapping) -> Mapping {
        if self.in_order.is_active() {
            mb::in_order(&self.files, &self.songs, r, self.first_file.selected() as usize, self.first_track.selected() as usize)
        } else {
            auto.clone()
        }
    }

    /// The names the matched tracks' files get; empty unless that is wanted.
    fn renames(&self, r: &Release, m: &Mapping) -> Vec<Step> {
        if r.xml.is_empty() || !self.rename.is_active() {
            return Vec::new();
        }
        // The disc is named by all of the XML's songs, whichever tracks are selected.
        let songs: Vec<_> = r.media.iter().enumerate().flat_map(|(mi, med)| (0..med.tracks.len()).map(move |ti| mb::tags(r, mi, ti))).collect();
        let disc = fileops::shared(&songs);
        let fields = |t: &Track, mi, ti| if fileops::on_image(t) { disc.clone() } else { mb::tags(r, mi, ti) };
        let items: Vec<_> = self.tracks.iter().zip(&m.pairs).filter_map(|(t, p)| p.map(|(mi, ti)| (t.clone(), fields(t, mi, ti)))).collect();
        let typed = self.pattern.text();
        fileops::plan_names(&items, if self.discs { fileops::DEFAULT_RENAME } else { &typed }, if self.discs { &typed } else { fileops::DEFAULT_DISC })
    }

    fn show(&self, id: &str) {
        let rel = self.releases.borrow();
        let Some((r, auto)) = rel.get(id) else { return };
        let m = self.mapping(r, auto);
        let mut text = String::new();
        let mut line = |k: &str, v: &str| {
            if !v.is_empty() {
                text.push_str(&format!("{:<14}{v}\n", k));
            }
        };
        if !r.xml.is_empty() {
            line("Source", &format!("XML file {}", Path::new(&r.id).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()));
        }
        line("Album", &r.title);
        line("Album artist", &r.artist);
        let date = match (r.date.get(..4).unwrap_or(&r.date), r.original_date.as_str()) {
            (d, o) if !o.is_empty() && !o.starts_with(d) => format!("{d} (first released {o})"),
            (d, _) => d.to_string(),
        };
        line("Date", &date);
        line("Label", &[r.label.as_str(), r.catno.as_str()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join("  "));
        line("Media", &format!("{}{}", r.format(), if r.country.is_empty() { String::new() } else { format!(", {}", r.country) }));
        text.push('\n');
        let mut unmatched = 0;
        for (t, p) in self.tracks.iter().zip(&m.pairs) {
            let left = format!("{} {}", cell(&file_name(t), 42), fmt_time(t.duration));
            match p {
                Some((mi, ti)) => {
                    let tr = &r.media[*mi].tracks[*ti];
                    let num = if r.media.len() > 1 { format!("{}.{:02}", r.media[*mi].position, tr.position) } else { format!("{:02}", tr.position) };
                    let len = tr.length.map(fmt_time).unwrap_or_else(|| "?".into());
                    let warn = match tr.length {
                        Some(l) if (l - t.duration).abs() > 5.0 => "  ← length differs",
                        _ => "",
                    };
                    let artist = if tr.artist != r.artist { format!("  [{}]", tr.artist) } else { String::new() };
                    text.push_str(&format!("{left}  →  {num}  {} {len}{artist}{warn}\n", cell(&tr.title, 44)));
                }
                None => {
                    unmatched += 1;
                    text.push_str(&format!("{left}  →  (no match: left as it is)\n"));
                }
            }
        }
        let matched = self.tracks.len() - unmatched;
        if self.tracks.len() != r.track_count() {
            text.push_str(&format!("\nThe release has {} tracks; {} selected.\n", r.track_count(), self.tracks.len()));
        }
        if self.in_order.is_active() {
            text.push_str("Matched in order, not by title: check the songs above before writing.\n");
        } else if unmatched > 0 {
            text.push_str("Tick \"Match in order, even if not exact\" to name the others too.\n");
        }
        let steps = self.renames(r, &m);
        let named = steps.iter().filter(|s| s.dst.is_ok()).count();
        if !steps.is_empty() {
            text.push_str("\nNew file names\n");
        }
        for s in &steps {
            let old = Path::new(&s.src).file_name().unwrap_or_default().to_string_lossy();
            match &s.dst {
                Ok(d) => text.push_str(&format!("{old}  →  {}\n", d.file_name().unwrap_or_default().to_string_lossy())),
                Err(e) => text.push_str(&format!("{old}  →  (keeps its name: {e})\n")),
            }
        }
        self.preview.buffer().set_text(&text);
        self.write.set_sensitive(matched > 0);
        let s = |n: usize| if n == 1 { "" } else { "s" };
        let and = if named > 0 { format!(" and rename {named} file{}", s(named)) } else { String::new() };
        self.write.set_label(&format!("Write tags to {matched} track{}{and}", s(matched)));
        self.cover.set_sensitive(r.has_front && !self.bare_dirs.is_empty());
        let none = "Save the front cover (there is none for this release)";
        self.cover.set_label(Some(if r.has_front { &self.cover_text } else { none }));
    }

    fn write_tags(self: &Rc<Self>) {
        let Some(id) = self.shown.borrow().clone() else { return };
        let Some((r, auto)) = self.releases.borrow().get(&id).cloned() else { return };
        let m = self.mapping(&r, &auto);
        let mut todo = Vec::new();
        let mut new_tags = Vec::new();
        for (t, p) in self.tracks.iter().zip(&m.pairs) {
            if let Some((mi, ti)) = p {
                todo.push(t.clone());
                new_tags.push(mb::tags(&r, *mi, *ti));
            }
        }
        let want_cover = self.cover.is_sensitive() && self.cover.is_active();
        let steps = self.renames(&r, &m);
        if !steps.is_empty() {
            self.ui.db.borrow().set_setting(if self.discs { DISC_NAME_SETTING } else { NAME_SETTING }, self.pattern.text().trim());
        }
        self.win.close();
        if want_cover {
            let (ui, dirs, rid) = (self.ui.clone(), self.bare_dirs.clone(), r.id.clone());
            let (discogs, url) = (r.discogs, r.cover_url.clone());
            background(
                move || -> anyhow::Result<Vec<String>> {
                    let found = if discogs { dg::front_cover(&url)? } else { mb::front_cover(&rid)? };
                    let Some((data, ext)) = found else { return Ok(Vec::new()) };
                    let mut saved = Vec::new();
                    for d in dirs {
                        // Another picture may have appeared meanwhile; never replace one.
                        if crate::art::default_image(&crate::art::images(&d)).is_none() {
                            std::fs::write(Path::new(&d).join(format!("folder.{ext}")), &data)?;
                            saved.push(d);
                        }
                    }
                    Ok(saved)
                },
                move |r| match r {
                    Ok(dirs) => dirs.iter().for_each(|d| ui.art_refresh(d)),
                    Err(e) => gtk::AlertDialog::builder()
                        .message("The front cover could not be saved")
                        .detail(format!("{e:#}"))
                        .modal(true)
                        .build()
                        .show(Some(&ui.win)),
                },
            );
        }
        // Renamed first, so that the tags go to the file (or the XML) under its new name.
        let ui = self.ui.clone();
        let title = if !r.xml.is_empty() { "Writing tags from XML" } else if r.discogs { "Writing Discogs tags" } else { "Writing MusicBrainz tags" };
        let write = move |mut todo: Vec<Track>, renamed: Vec<(String, Result<PathBuf, String>)>| {
            let mut notes: HashMap<usize, String> = HashMap::new();
            for (src, result) in renamed {
                let Some(first) = todo.iter().position(|t| t.path == src) else { continue };
                let note = match result {
                    Ok(dst) => {
                        let dst = dst.to_string_lossy().into_owned();
                        let _ = ui.db.borrow().move_path(&src, &dst);
                        ui.update_tracks(|t| (t.path == src).then(|| Track { path: dst.clone(), ..t.clone() }));
                        todo.iter_mut().filter(|t| t.path == src).for_each(|t| t.path = dst.clone());
                        format!("renamed from {}", Path::new(&src).file_name().unwrap_or_default().to_string_lossy())
                    }
                    Err(e) => format!("not renamed: {e}"),
                };
                notes.insert(first, note);
            }
            batch_noted(&ui, title, todo, move |i, t| {
                let cur = tags::read_t(t)?;
                let changes = new_tags[i].iter().filter(|(k, v)| cur.get(*k) != Some(*v)).map(|(k, v)| (k.clone(), v.clone())).collect();
                tags::write_t(t, &cur, &changes)?;
                Ok(notes.get(&i).cloned())
            });
        };
        if steps.is_empty() {
            return write(todo, Vec::new());
        }
        background(move || steps.iter().map(|s| (s.src.clone(), fileops::rename_tagged(s))).collect::<Vec<_>>(), move |done| write(todo, done));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(subtrack: u32, no: u32, duration: f64) -> Track {
        Track { path: "/d.iso".into(), subtrack, track_no: no.to_string(), duration, ..Default::default() }
    }

    #[test]
    fn versions_share_a_song() {
        let sub = crate::bluray::subtrack;
        // Two streams of one playlist, in track order.
        let t = [track(sub(1, 0, 1), 1, 100.0), track(sub(1, 1, 1), 1, 100.0), track(sub(1, 0, 2), 2, 90.0), track(sub(1, 1, 2), 2, 90.0)];
        assert_eq!(songs_of(&t), vec![0, 0, 1, 1]);
        // Stereo and surround in playlists of their own; then a playlist for each song.
        let t = [track(sub(1, 0, 1), 1, 100.0), track(sub(2, 0, 1), 1, 100.5), track(sub(1, 0, 2), 2, 90.0), track(sub(2, 0, 2), 2, 90.0)];
        assert_eq!(songs_of(&t), vec![0, 0, 1, 1]);
        let t = [track(sub(1, 0, 1), 1, 100.0), track(sub(2, 0, 1), 1, 100.0), track(sub(3, 0, 1), 1, 95.0)];
        assert_eq!(songs_of(&t), vec![0, 1, 2]);
        // A DVD-Video title's streams, and another title.
        let dvd = crate::dvdv::subtrack;
        let t = [track(dvd(1, 0, 1), 1, 60.0), track(dvd(1, 1, 1), 1, 60.0), track(dvd(1, 0, 2), 2, 60.0), track(dvd(2, 0, 1), 1, 60.0)];
        assert_eq!(songs_with(&t, |_| true), vec![0, 0, 1, 2]);
        // Blu-ray playlists whose numbers a DVD-Video could have too.
        let t = [track(sub(250, 0, 1), 1, 100.0), track(sub(251, 0, 1), 1, 100.5), track(sub(250, 0, 2), 2, 90.0), track(sub(251, 0, 2), 2, 90.0)];
        assert!(t.iter().all(|t| crate::dvdv::locate(t.subtrack).is_some()));
        assert_eq!(songs_with(&t, |_| false), vec![0, 0, 1, 1]);
        // An SACD's stereo and multichannel areas, and plain files.
        assert_eq!(songs_of(&[track(1, 1, 60.0), track(1001, 1, 60.0), track(2, 2, 60.0)]), vec![0, 0, 1]);
        assert_eq!(songs_of(&[track(0, 1, 60.0), track(0, 1, 60.0)]), vec![0, 1]);
    }
}
