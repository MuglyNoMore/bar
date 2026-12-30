//! The Converter, Properties and File Operations dialogs, laid out after foobar2000's.

use super::actions::{each, read_first, selected, SHOW_EVERY};
use super::parts::{background, button_row, closes, drop_down, label, margins, message, note, plural, rate_names, stops, text_view, window};
use super::Ui;
use crate::convert::{self, Codec, InputGain, OutputScan, Progress, Settings};
use crate::fileops::{self, Op};
use crate::tags;
use crate::titlefmt::Fields;
use crate::track::{file_name, fmt_time, Track};
use gtk::prelude::*;
use gtk::{gio, glib};
use gtk4 as gtk;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn grid() -> gtk::Grid {
    let g = gtk::Grid::builder().row_spacing(8).column_spacing(12).build();
    margins(&g, 14);
    g
}

fn row(g: &gtk::Grid, r: i32, name: &str, w: &impl IsA<gtk::Widget>) {
    g.attach(&label(name), 0, r, 1, 1);
    w.set_hexpand(true);
    g.attach(w, 1, r, 2, 1);
}

/// A folder to type or choose, which is `text` to begin with.
fn folder_row(g: &gtk::Grid, r: i32, name: &str, win: &gtk::Window, text: &str) -> (gtk::Entry, gtk::Button) {
    let entry = gtk::Entry::builder().text(text).hexpand(true).build();
    let choose = gtk::Button::with_label("Choose…");
    g.attach(&label(name), 0, r, 1, 1);
    g.attach(&entry, 1, r, 1, 1);
    g.attach(&choose, 2, r, 1, 1);
    let (win, e) = (win.clone(), entry.clone());
    choose.connect_clicked(move |_| {
        let d = gtk::FileDialog::builder().title("Choose folder").modal(true).build();
        if let Ok(cur) = PathBuf::from(e.text().as_str()).canonicalize() {
            d.set_initial_folder(Some(&gio::File::for_path(cur)));
        }
        let e = e.clone();
        d.select_folder(Some(&win), gio::Cancellable::NONE, move |r| {
            if let Some(p) = r.ok().and_then(|f| f.path()) {
                e.set_text(&p.to_string_lossy());
            }
        });
    });
    (entry, choose)
}

/// Remembered dialog choices.
struct Remember<'a>(&'a Ui, &'static str);

impl Remember<'_> {
    fn get(&self, key: &str) -> Option<String> {
        self.0.db.borrow().setting(&format!("{}.{key}", self.1))
    }
    fn num(&self, key: &str, default: u32) -> u32 {
        self.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
    }
    /// The folder last chosen, or this one in the home folder.
    fn folder(&self, default: &str) -> String {
        self.get("folder").unwrap_or_else(|| crate::config::home().join(default).to_string_lossy().into_owned())
    }
    /// A list with the row last chosen.
    fn list(&self, key: &str, names: &[impl AsRef<str>]) -> gtk::DropDown {
        let d = drop_down(names);
        d.set_selected(self.num(key, 0).min(names.len() as u32 - 1));
        d
    }
    fn set(&self, key: &str, value: impl ToString) {
        self.0.db.borrow().set_setting(&format!("{}.{key}", self.1), &value.to_string());
    }
}

/// Open a window at the size it was last left at.
fn remember_size(ui: &Rc<Ui>, win: &gtk::Window, name: &'static str) {
    let mem = Remember(ui, name);
    win.set_default_size(mem.num("width", win.default_width() as u32) as i32, mem.num("height", win.default_height() as u32) as i32);
    let ui = ui.clone();
    win.connect_close_request(move |w| {
        if w.width() > 0 && w.height() > 0 && !w.is_maximized() {
            let mem = Remember(&ui, name);
            mem.set("width", w.width());
            mem.set("height", w.height());
        }
        glib::Propagation::Proceed
    });
}

// ---------------------------------------------------------------------------------------
// Converter

/// The converter dialog.
pub fn convert(ui: &Rc<Ui>) {
    let tracks = selected(ui);
    if tracks.is_empty() {
        return message(ui, "Select the tracks to convert first.");
    }
    let mem = Remember(ui, "convert");
    let win = window(&ui.win, &format!("Convert {} track{}", tracks.len(), plural(tracks.len())), 760, 760);
    remember_size(ui, &win, "convert");
    let g = grid();

    let codec_names: Vec<&str> = convert::CODECS.iter().map(|c| c.1).collect();
    let codec = mem.list("codec", &codec_names);
    let quality = gtk::DropDown::from_strings(&[]);
    let set_qualities = {
        let (quality, mem_q) = (quality.clone(), Rc::new(RefCell::new(BTreeMap::<u32, u32>::new())));
        let mem = Remember(ui, "convert");
        for i in 0..convert::CODECS.len() as u32 {
            if let Some(v) = mem.get(&format!("qual{i}")).and_then(|v| v.parse().ok()) {
                mem_q.borrow_mut().insert(i, v);
            }
        }
        move |c: u32| {
            // A codec beyond the list (none chosen) counts as the first, as `settings` takes it.
            let (names, default) = convert::CODECS.get(c as usize).unwrap_or(&convert::CODECS[0]).0.qualities();
            quality.set_model(Some(&gtk::StringList::new(names)));
            quality.set_selected(mem_q.borrow().get(&c).copied().unwrap_or(default as u32).min(names.len() as u32 - 1));
        }
    };
    set_qualities(codec.selected());

    // WavPack only: hidden for the others.
    let mut hybrid_names = vec!["Off (lossless)".to_string()];
    hybrid_names.extend(convert::HYBRID_KBPS.iter().map(|k| format!("{k} kbps per stereo pair")));
    let hybrid = mem.list("hybrid", &hybrid_names);
    hybrid.set_tooltip_text(Some("A lossy WavPack file of about this bitrate, which plays by itself."));
    let correction = gtk::CheckButton::with_label("Correction file (.wvc): with it beside the .wv it is lossless");
    correction.set_active(mem.num("correction", 1) == 1);

    let mut bit_names = vec!["As source".to_string()];
    bit_names.extend(convert::BITS.iter().map(|b| format!("{b}-bit")));
    let bits = mem.list("bits", &bit_names);
    let rate = mem.list("rate", &rate_names("As source"));
    let precision = super::settings::precision_dropdown(mem.get("precision").and_then(|v| v.parse().ok()).unwrap_or(28));
    precision.set_tooltip_text(Some("Filter precision when changing sample rate, including DSD to PCM. Output bit depth is set separately."));
    let mut layout_names = vec!["As source"];
    layout_names.extend(convert::LAYOUTS.iter().map(|l| l.0));
    let layout = mem.list("layout", &layout_names);

    let downmix = mem.list("downmix", &["Normalised, no clipping (ITU coefficients)", "foobar2000 (unnormalised, LFE mixed in)"]);
    downmix.set_tooltip_text(Some("How 5.1 and 7.1 fold down to stereo or mono. foobar2000's table can clip on loud material."));
    let in_gain = mem.list("in_gain", &["Off", "Apply track gain", "Apply album gain"]);
    in_gain.set_tooltip_text(Some(
        "Sets the level of the audio going to the encoder from the source's ReplayGain tags (album gain falls back to \
         track gain). The output then gets no ReplayGain tags from the source, as they no longer apply.",
    ));
    let clip = gtk::CheckButton::with_label("Prevent clipping (hold the gain down so the peak fits)");
    clip.set_active(mem.num("clip", 1) == 1);
    let scan = mem.list("scan", &["Off", "Track gain", "Track and album gain (albums by tags)"]);
    scan.set_tooltip_text(Some(
        "After converting, measure the new files and write ReplayGain tags into them, as the ReplayGain scan does.",
    ));
    let most = crate::crew::logical().max(1);
    let mut thread_names = vec!["Automatic".to_string()];
    thread_names.extend((1..=most).map(|n| n.to_string()));
    let threads = mem.list("threads", &thread_names);
    threads.set_tooltip_text(Some(&format!(
        "How many tracks are converted at once. Automatic begins with one for each of the {} cores, and measures \
         while converting whether more threads (Hyper-Threading, SMT) are faster here. Either way it also measures \
         whether keeping each thread to one core helps.",
        crate::crew::cores()
    )));
    let dest_kind = mem.list("dest", &["Specify folder", "Source track folder"]);
    let pattern = gtk::Entry::new();
    pattern.set_text(&mem.get("pattern").unwrap_or_else(|| convert::DEFAULT_PATTERN.into()));
    // Every output file, one per line, in a list that grows with the window.
    let (preview_scroll, preview) = text_view(gtk::WrapMode::None, 90);
    preview.buffer().set_text("Reading tags…");
    let exists = mem.list("overwrite", &["Skip existing files", "Overwrite existing files"]);

    row(&g, 0, "Output format", &codec);
    row(&g, 1, "Quality", &quality);
    row(&g, 2, "Hybrid (lossy)", &hybrid);
    let hybrid_label = g.child_at(0, 2);
    g.attach(&correction, 1, 3, 2, 1);
    row(&g, 4, "Output bit depth", &bits);
    row(&g, 5, "Sample rate", &rate);
    row(&g, 6, "SoX precision", &precision);
    row(&g, 7, "Channels", &layout);
    row(&g, 8, "Downmix", &downmix);
    let downmix_label = g.child_at(0, 8);
    row(&g, 9, "ReplayGain on input", &in_gain);
    g.attach(&clip, 1, 10, 2, 1);
    row(&g, 11, "ReplayGain scan of output", &scan);
    row(&g, 12, "Threads", &threads);
    g.attach(&gtk::Separator::new(gtk::Orientation::Horizontal), 0, 13, 3, 1);
    row(&g, 14, "Output path", &dest_kind);
    let (folder, choose) = folder_row(&g, 15, "Folder", &win, &mem.folder("Music/Converted"));
    row(&g, 16, "File name", &pattern);
    g.attach(&label("Output files"), 0, 17, 1, 1);
    g.attach(&preview_scroll, 1, 17, 2, 1);
    row(&g, 18, "If a file exists", &exists);
    let about = note("Changed audio is worked on in 64-bit float and dithered (TPDF) when the bit depth goes down. \
                      MP3 and AAC take 24-bit input; MP3 is limited to stereo at 48 kHz, AAC to 96 kHz. \
                      MKA holds the same lossless audio as FLAC, or the \
                      source's own compressed track as it is, with Dolby Atmos or DTS:X.");
    g.attach(&about, 0, 19, 3, 1);
    let (bbox, [cancel, go]) = button_row(["Cancel", "Convert"]);
    // Keep the actions reachable on short screens, including with WavPack's extra rows.
    let root = gtk::Box::new(gtk::Orientation::Vertical, 0);
    let scroll = gtk::ScrolledWindow::builder().child(&g).hscrollbar_policy(gtk::PolicyType::Never).vexpand(true).build();
    root.append(&scroll);
    bbox.set_margin_top(8);
    bbox.set_margin_end(14);
    bbox.set_margin_bottom(14);
    root.append(&bbox);
    win.set_child(Some(&root));

    // What is kept for next time.
    let lists = [
        ("codec", &codec), ("hybrid", &hybrid), ("bits", &bits), ("rate", &rate), ("layout", &layout), ("downmix", &downmix), ("in_gain", &in_gain),
        ("scan", &scan), ("threads", &threads), ("dest", &dest_kind), ("overwrite", &exists),
    ]
    .map(|(key, d)| (key, d.clone()));
    let ticks = [("correction", &correction), ("clip", &clip)].map(|(key, b)| (key, b.clone()));

    // Tags of every track, read in the background (they can be many, on the NAS).
    let all_fields: Rc<RefCell<Option<Vec<Fields>>>> = Rc::default();
    let settings = {
        let (codec, quality, bits, layout, downmix, dest_kind, folder) =
            (codec.clone(), quality.clone(), bits.clone(), layout.clone(), downmix.clone(), dest_kind.clone(), folder.clone());
        let (pattern, in_gain, clip, hybrid, correction) = (pattern.clone(), in_gain.clone(), clip.clone(), hybrid.clone(), correction.clone());
        // A codec, bit depth, rate or layout beyond its list (none chosen) counts as the
        // list's first entry: FLAC, or "As source".
        Rc::new(move || Settings {
            codec: convert::CODECS.get(codec.selected() as usize).unwrap_or(&convert::CODECS[0]).0,
            quality: quality.selected() as usize,
            hybrid: (hybrid.selected() as usize)
                .checked_sub(1)
                .and_then(|i| convert::HYBRID_KBPS.get(i))
                .map(|&kbps| convert::Hybrid { kbps, correction: correction.is_active() }),
            bits: (bits.selected() as usize).checked_sub(1).and_then(|i| convert::BITS.get(i).copied()),
            precision: super::settings::selected_precision(&precision),
            rate: (rate.selected() as usize).checked_sub(1).and_then(|i| convert::RATES.get(i).copied()),
            layout: (layout.selected() as usize).checked_sub(1).filter(|i| *i < convert::LAYOUTS.len()),
            foobar_downmix: downmix.selected() == 1,
            folder: (dest_kind.selected() == 0).then(|| PathBuf::from(folder.text().as_str())),
            pattern: pattern.text().to_string(),
            overwrite: exists.selected() == 1,
            input_gain: [InputGain::Off, InputGain::Track, InputGain::Album][in_gain.selected().min(2) as usize],
            prevent_clipping: clip.is_active(),
            scan_output: [OutputScan::Off, OutputScan::Tracks, OutputScan::Albums][scan.selected().min(2) as usize],
            threads: Some(threads.selected() as usize).filter(|n| (1..=most).contains(n)),
        })
    };
    let refresh = {
        let (settings, preview, folder, choose, bits, tracks, ff) = (settings.clone(), preview.clone(), folder.clone(), choose.clone(), bits.clone(), tracks.clone(), all_fields.clone());
        let (downmix, downmix_label) = (downmix.clone(), downmix_label.clone());
        let (hybrid, hybrid_label, correction) = (hybrid.clone(), hybrid_label.clone(), correction.clone());
        // The rows with what can be done to the audio, and their labels.
        let audio_rows: Vec<gtk::Widget> = [1, 4, 5, 6, 7, 9, 10].iter().flat_map(|r| [g.child_at(0, *r), g.child_at(1, *r)]).flatten().collect();
        Rc::new(move || {
            let s = settings();
            // The downmix choice matters whenever some track loses channels: a smaller
            // layout picked, or MP3 (stereo at most) given a surround track.
            let target = match (s.layout, s.codec) {
                (Some(i), Codec::Mp3) => convert::LAYOUTS[i].1.len().min(2),
                (Some(i), _) => convert::LAYOUTS[i].1.len(),
                (None, Codec::Mp3) => 2,
                (None, _) => usize::MAX,
            };
            let folds = tracks.iter().any(|t| t.channels as usize > target);
            downmix.set_visible(folds);
            if let Some(l) = &downmix_label {
                l.set_visible(folds);
            }
            let wavpack = s.codec == Codec::WavPack;
            hybrid.set_visible(wavpack);
            if let Some(l) = &hybrid_label {
                l.set_visible(wavpack);
            }
            correction.set_visible(wavpack && s.hybrid.is_some());
            folder.set_sensitive(s.folder.is_some());
            choose.set_sensitive(s.folder.is_some());
            bits.set_sensitive(!s.codec.lossy());
            // Nothing is changed in an original track.
            for row in &audio_rows {
                row.set_visible(s.codec != Codec::Original);
            }
            if s.codec == Codec::Original {
                downmix.set_visible(false);
                if let Some(l) = &downmix_label {
                    l.set_visible(false);
                }
            }
            if let Some(fields) = ff.borrow().as_ref() {
                let shown = tracks.iter().zip(fields).take(PREVIEWED);
                let mut text: Vec<String> = shown.map(|(t, f)| convert::output_path(t, f, &s).to_string_lossy().into_owned()).collect();
                text.extend(and_more(tracks.len()));
                preview.buffer().set_text(&text.join("\n"));
            }
        })
    };
    {
        let (list, r) = (tracks.clone(), refresh.clone());
        background(move || list.iter().map(tags::fields).collect(), move |f| {
            *all_fields.borrow_mut() = Some(f);
            r();
        });
    }
    {
        let (r, sq) = (refresh.clone(), set_qualities);
        codec.connect_selected_notify(move |d| {
            sq(d.selected());
            r();
        });
    }
    for d in [&dest_kind, &layout, &hybrid] {
        let r = refresh.clone();
        d.connect_selected_notify(move |_| r());
    }
    // Clipping only matters when a gain is applied.
    clip.set_sensitive(in_gain.selected() > 0);
    {
        let clip = clip.clone();
        in_gain.connect_selected_notify(move |d| clip.set_sensitive(d.selected() > 0));
    }
    for e in [&folder, &pattern] {
        let r = refresh.clone();
        e.connect_changed(move |_| r());
    }
    refresh();
    closes(&cancel, &win);
    {
        let (ui, w) = (ui.clone(), win.clone());
        go.connect_clicked(move |_| {
            let s = settings();
            if s.pattern.trim().is_empty() {
                return message(&ui, "The file name pattern is empty.");
            }
            if s.folder.as_ref().is_some_and(|f| f.as_os_str().is_empty()) {
                return message(&ui, "No output folder is chosen.");
            }
            let mem = Remember(&ui, "convert");
            for (key, d) in &lists {
                mem.set(key, d.selected());
            }
            for (key, b) in &ticks {
                mem.set(key, b.is_active() as u32);
            }
            mem.set(&format!("qual{}", codec.selected()), quality.selected());
            mem.set("precision", s.precision);
            mem.set("folder", folder.text());
            mem.set("pattern", &s.pattern);
            w.close();
            run_conversion(&ui, tracks.clone(), s);
        });
    }
    win.present();
}

/// Names shown in a preview at most: it is made again with every letter typed.
const PREVIEWED: usize = 1000;

/// What a preview of `n` files ends with, where it doesn't show them all.
fn and_more(n: usize) -> Option<String> {
    n.checked_sub(PREVIEWED).filter(|more| *more > 0).map(|more| format!("…and {more} more"))
}

/// The time of day in `seconds` from now, with the weekday when that isn't today.
fn clock_in(seconds: f64) -> Option<String> {
    let now = glib::DateTime::now_local().ok()?;
    let then = now.add_seconds(seconds).ok()?;
    let format = if now.ymd() == then.ymd() { "%H:%M" } else { "%a %H:%M" };
    then.format(format).ok().map(|s| s.to_string())
}

fn run_conversion(ui: &Rc<Ui>, tracks: Vec<Track>, s: Settings) {
    let n = tracks.len();
    let win = window(&ui.win, "Converting", 680, 420);
    win.set_modal(false);
    let g = grid();
    let status = label(&format!("Converting {n} track{}…", plural(n)));
    let bar = gtk::ProgressBar::new();
    bar.set_show_text(true);
    let times = label("Elapsed 0:00");
    let (scroll, log) = text_view(gtk::WrapMode::WordChar, 120);
    let (bbox, [to_playlist, open, stop]) = button_row(["Add to new playlist", "Open folder", "Cancel"]);
    stop.remove_css_class("suggested-action");
    to_playlist.set_visible(false);
    open.set_visible(false);
    g.attach(&status, 0, 0, 1, 1);
    g.attach(&bar, 0, 1, 1, 1);
    g.attach(&times, 0, 2, 1, 1);
    g.attach(&scroll, 0, 3, 1, 1);
    g.attach(&bbox, 0, 4, 1, 1);
    win.set_child(Some(&g));
    win.present();

    let (cancel, finished) = stops(&stop, &win);
    let started = Instant::now();
    let rx = convert::spawn(tracks.clone(), s.clone(), cancel.clone());
    let job = ui.begin_job(&cancel);
    if let Some(folder) = s.folder.clone() {
        open.connect_clicked(move |_| {
            super::actions::show_folder(&folder);
        });
    }
    // Converted files in the order of the source tracks, for "Add to new playlist".
    let outputs: Rc<RefCell<Vec<Option<PathBuf>>>> = Rc::new(RefCell::new(vec![None; n]));
    {
        let (ui, outputs, s) = (ui.clone(), outputs.clone(), s.clone());
        to_playlist.connect_clicked(move |b| {
            let paths: Vec<PathBuf> = outputs.borrow().iter().flatten().cloned().collect();
            if paths.is_empty() {
                return;
            }
            let name = match &s.folder {
                Some(f) => format!("Converted: {}", file_name(f)),
                None => "Converted".to_string(),
            };
            match ui.add_playlist(&name) {
                Ok(id) => {
                    ui.notebook.set_current_page(Some(ui.notebook.n_pages() - 1));
                    ui.scans.borrow_mut().push(crate::scan::spawn(paths, id, ui.scan_tx.clone(), None));
                    b.set_sensitive(false);
                    b.set_label("Added");
                }
                Err(e) => message(&ui, &format!("Could not create the playlist: {e:#}")),
            }
        });
    }
    let mut at = vec![0.0f64; n];
    let (mut ok, mut failed) = (0, 0);
    // The ReplayGain scan of the converted files, once it has started: how far.
    let mut scanning: Option<f64> = None;
    let mut scan_started: Option<Instant> = None;
    // About how long converting still takes, and when that was said.
    let mut left_then: Option<(f64, Instant)> = None;
    // The progress bar, and the seconds after which it was last moved.
    let (mut bar_at, mut bar_moved) = (0.0f64, None::<f64>);
    let mut threads = 0;
    // How long the converting itself took, once it is over.
    let mut converted: Option<Duration> = None;
    // How many times as fast as playing: the audio converted so far over the time taken.
    let lengths: Vec<f64> = tracks.iter().map(|t| crate::crew::seconds(t).max(0.0)).collect();
    let mut bad = vec![false; n];
    let speed = move |at: &[f64], bad: &[bool], took: Duration| {
        let audio: f64 = lengths.iter().zip(at).zip(bad).filter(|(_, bad)| !**bad).map(|((l, f), _)| l * f).sum();
        format!("{:.2}x", audio / took.as_secs_f64().max(0.001))
    };
    // The second that the times were last shown for.
    let mut shown = 0;
    let append = {
        let log = log.clone();
        move |text: &str| {
            let buf = log.buffer();
            let mut end = buf.end_iter();
            buf.insert(&mut end, text);
            buf.insert(&mut end, "\n");
        }
    };
    glib::timeout_add_local(Duration::from_millis(100), move || {
        let _job = &job;
        loop {
            let p = match rx.try_recv() {
                Ok(p) => p,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                // A fault ended the conversion before it could say so.
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Progress::Finished,
            };
            match p {
                Progress::At(i, f) => at[i] = f,
                Progress::Done(i, r) => {
                    at[i] = 1.0;
                    let name = tracks[i].display_title();
                    match r {
                        Ok((path, note)) => {
                            outputs.borrow_mut()[i] = Some(path.clone());
                            ok += 1;
                            let note = if note.is_empty() { String::new() } else { format!("  ({note})") };
                            append(&format!("✓ {}{note}", path.display()));
                        }
                        Err(e) => {
                            failed += 1;
                            bad[i] = true;
                            append(&format!("✗ {name}: {e}"));
                        }
                    }
                }
                Progress::Threads(n, note) => {
                    threads = n;
                    if let Some(note) = note {
                        append(&note);
                    }
                }
                Progress::Left(s) => left_then = Some((s, Instant::now())),
                Progress::Scanning(f) => scanning = Some(f),
                Progress::Scanned(i, r) => {
                    scanning.get_or_insert(0.0);
                    let name = outputs.borrow()[i]
                        .as_ref()
                        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                        .unwrap_or_else(|| tracks[i].display_title());
                    match r {
                        Ok(what) => append(&format!("  {name}: {what}")),
                        Err(e) => append(&format!("✗ {name}: {e}")),
                    }
                }
                Progress::Finished => {
                    finished.set(true);
                    let cancelled = cancel.load(Ordering::Relaxed);
                    status.set_text(&format!(
                        "{}: {ok} converted, {failed} failed{}",
                        if cancelled { "Cancelled" } else { "Done" },
                        if ok + failed < n { format!(", {} not started", n - ok - failed) } else { String::new() }
                    ));
                    let took = started.elapsed();
                    let speed = speed(&at, &bad, converted.unwrap_or(took));
                    times.set_text(&format!("Took {}  ·  Converted at {speed} real time", fmt_time(took.as_secs_f64())));
                    bar.set_fraction(1.0);
                    stop.set_label("Close");
                    open.set_visible(s.folder.is_some() && ok > 0);
                    to_playlist.set_visible(ok > 0);
                    return glib::ControlFlow::Break;
                }
            }
        }
        if let Some(f) = scanning {
            status.set_text("Scanning the converted files for ReplayGain…");
            bar.set_fraction(f);
            bar.set_text(Some(&format!("ReplayGain scan {:.0}%", f * 100.0)));
        } else {
            // By time, not by tracks: those differ in length and speed, and the last ones leave threads
            // idle. Each step is the part of what is left that has gone by, so the bar never goes back
            // when the estimate changes, and still arrives at the end in time.
            let now = started.elapsed().as_secs_f64();
            if let Some(left) = left_then.map(|(s, then)| s - then.elapsed().as_secs_f64()).filter(|_| now >= 3.0) {
                let gone = now - bar_moved.unwrap_or(0.0);
                bar_at += (1.0 - bar_at) * gone / (gone + left.max(1.0));
                bar_moved = Some(now);
            }
            bar.set_fraction(bar_at.min(1.0));
            bar.set_text(Some(&format!("{} of {n} done", ok + failed)));
        }
        if converted.is_none() && (scanning.is_some() || ok + failed == n) {
            converted = Some(started.elapsed());
        }
        let elapsed = started.elapsed();
        if elapsed.as_secs() != shown {
            shown = elapsed.as_secs();
            // Not in the first seconds, when it would only be a wild guess.
            let left = match scanning {
                Some(f) => {
                    let gone = scan_started.get_or_insert_with(Instant::now).elapsed().as_secs_f64();
                    (gone >= 3.0 && f > 0.0).then(|| gone * (1.0 - f) / f)
                }
                None if shown >= 5 => left_then.map(|(s, then)| (s - then.elapsed().as_secs_f64()).max(0.0)),
                None => None,
            };
            let speed = speed(&at, &bad, converted.unwrap_or(elapsed));
            let mut text = format!("Elapsed {}  ·  {speed} real time", fmt_time(elapsed.as_secs_f64()));
            if scanning.is_none() {
                text += &format!("  ·  {threads} thread{}", plural(threads));
            }
            if cancel.load(Ordering::Relaxed) {
                text += "  ·  Stopping…";
            } else if let Some(left) = left {
                text += &format!("  ·  About {} left", fmt_time(left));
                if let Some(clock) = clock_in(left) {
                    text += &format!(", until {clock}");
                }
                if scanning.is_none() && s.scan_output != OutputScan::Off {
                    text += ", then the ReplayGain scan";
                }
            } else {
                text += "  ·  Estimating the time left…";
            }
            times.set_text(&text);
        }
        glib::ControlFlow::Continue
    });
}

// ---------------------------------------------------------------------------------------
// Properties

const MULTIPLE: &str = "<multiple values>";
const CLEARED: &str = "<cleared>";

/// A field on the Metadata page.
struct Field {
    name: String,
    entry: gtk::Entry,
    /// What it showed at first; None where the files differ.
    was: Option<String>,
    /// It is to be emptied in all files, though they differ.
    cleared: Rc<Cell<bool>>,
}

pub fn properties(ui: &Rc<Ui>) {
    let all = ui.selected();
    if all.is_empty() {
        return message(ui, "Select the tracks to edit first.");
    }
    let tracks: Vec<Track> = all.iter().filter(|t| tags::taggable(t)).map(|t| (**t).clone()).collect();
    let skipped = all.len() - tracks.len();
    if tracks.is_empty() {
        return message(ui, "Tracks of a cue sheet over a FLAC, MP3, M4A, WavPack or Ogg file can't be tagged here.");
    }
    let read = move |cancel: &AtomicBool| {
        let (mut known, mut current, mut bad) = (Vec::new(), Vec::new(), Vec::new());
        for (t, r) in each(&tracks, cancel, |t| (t.clone(), tags::read_t(t))) {
            match r {
                Ok(f) => {
                    known.push(t);
                    current.push(f);
                }
                Err(e) => bad.push(format!("{}: {e:#}", t.path)),
            }
        }
        let size = fileops::total_size(known.iter().map(|t| t.path.as_str()));
        (known, current, bad, size)
    };
    read_first(ui, "Reading tags", read, move |ui, (tracks, current, bad, size)| {
        if tracks.is_empty() {
            return message(ui, &format!("The tags could not be read:\n\n{}", some(&bad)));
        }
        properties_window(ui, tracks, skipped, &bad, current, size)
    });
}

/// The first lines of many.
fn some(lines: &[String]) -> String {
    let more = lines.len().saturating_sub(10);
    lines[..lines.len() - more].join("\n") + &if more > 0 { format!("\n…and {more} more") } else { String::new() }
}

/// `current`: each track's tags; `size`: all their files' bytes; `bad`: the files left out as they couldn't be read, and why.
fn properties_window(ui: &Rc<Ui>, tracks: Vec<Track>, skipped: usize, bad: &[String], current: Vec<Fields>, size: u64) {
    let title = if tracks.len() == 1 { tracks[0].display_title() } else { format!("{} items", tracks.len()) };
    let read_only = ui.read_only.get();
    let win = window(&ui.win, &format!("Properties - {title}{}", if read_only { " (read only)" } else { "" }), 640, 600);
    remember_size(ui, &win, "properties");
    let notebook = gtk::Notebook::new();

    // Metadata: the standard fields always, then whatever else the files carry.
    let mut names: Vec<(String, String)> = tags::STANDARD.iter().map(|(l, f)| (l.to_string(), f.to_string())).collect();
    for f in &current {
        for k in f.keys() {
            if !names.iter().any(|(_, n)| n == k) {
                names.push((k.to_uppercase(), k.clone()));
            }
        }
    }
    let g = gtk::Grid::builder().row_spacing(6).column_spacing(12).margin_top(12).margin_bottom(12).margin_start(14).margin_end(14).build();
    let entries: Rc<RefCell<Vec<Field>>> = Rc::default();
    let add_row = {
        let (g, entries, current) = (g.clone(), entries.clone(), current.clone());
        Rc::new(move |label_text: &str, field: &str| {
            let values: Vec<Option<&String>> = current.iter().map(|f| f.get(field)).collect();
            let entry = gtk::Entry::new();
            entry.set_hexpand(true);
            let cleared = Rc::new(Cell::new(false));
            // What the entry makes of the text, should it change it.
            let was = if values.iter().all(|v| *v == values[0]) {
                entry.set_text(values[0].map(String::as_str).unwrap_or(""));
                Some(entry.text().to_string())
            } else {
                entry.set_placeholder_text(Some(MULTIPLE));
                None
            };
            if was.is_none() && !read_only {
                // Typing something and taking it out again leaves the files as they are: to empty them all there is a button, which
                // takes that back when it is pressed again.
                entry.set_icon_from_icon_name(gtk::EntryIconPosition::Secondary, Some("edit-clear-symbolic"));
                entry.set_icon_tooltip_text(gtk::EntryIconPosition::Secondary, Some("Clear this field in all of the files"));
                let c = cleared.clone();
                entry.connect_icon_release(move |e, _| {
                    c.set(!c.get() || !e.text().is_empty());
                    e.set_text("");
                    e.set_placeholder_text(Some(if c.get() { CLEARED } else { MULTIPLE }));
                });
            }
            entry.set_editable(!read_only);
            let r = entries.borrow().len() as i32;
            g.attach(&label(label_text), 0, r, 1, 1);
            g.attach(&entry, 1, r, 1, 1);
            entries.borrow_mut().push(Field { name: field.to_string(), entry, was, cleared });
        })
    };
    for (l, f) in &names {
        add_row(l, f);
    }
    let meta = gtk::Box::new(gtk::Orientation::Vertical, 0);
    meta.append(&gtk::ScrolledWindow::builder().child(&g).vexpand(true).build());
    let add_bar = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    add_bar.set_margin_start(14);
    add_bar.set_margin_end(14);
    add_bar.set_margin_bottom(8);
    let new_name = gtk::Entry::builder().placeholder_text("New field name").hexpand(true).build();
    let add = gtk::Button::with_label("Add field");
    add_bar.append(&new_name);
    add_bar.append(&add);
    if !read_only {
        meta.append(&add_bar);
    }
    {
        let (add_row, entries, new_name) = (add_row.clone(), entries.clone(), new_name.clone());
        add.connect_clicked(move |_| {
            let field = new_name.text().trim().to_lowercase();
            if field.is_empty() || tags::TECHNICAL.contains(&field.as_str()) || entries.borrow().iter().any(|f| f.name == field) {
                return;
            }
            add_row(&field.to_uppercase(), &field);
            if let Some(f) = entries.borrow().last() {
                f.entry.grab_focus();
            }
            new_name.set_text("");
        });
    }
    notebook.append_page(&meta, Some(&gtk::Label::new(Some("Metadata"))));

    // Info: technical properties, read-only.
    let info = gtk::Grid::builder().row_spacing(6).column_spacing(12).margin_top(12).margin_start(14).margin_end(14).build();
    let one = |f: &dyn Fn(&Track) -> String| {
        let v: Vec<String> = tracks.iter().map(f).collect();
        if v.iter().all(|x| *x == v[0]) { v[0].clone() } else { MULTIPLE.into() }
    };
    let total: f64 = tracks.iter().map(|t| t.duration).sum();
    let rows: Vec<(&str, String)> = vec![
        ("Items", tracks.len().to_string()),
        ("Location", one(&|t| t.path.clone())),
        ("Codec", one(&|t| t.codec.to_uppercase())),
        ("Sample rate", one(&|t| format!("{} Hz", t.rate))),
        ("Bits per sample", one(&|t| t.bits.to_string())),
        ("Channels", one(&|t| t.channels.to_string())),
        ("Length", fmt_time(total)),
        ("File size", format!("{:.1} MB", size as f64 / 1e6)),
    ];
    for (r, (k, v)) in rows.iter().enumerate() {
        info.attach(&label(k), 0, r as i32, 1, 1);
        let l = label(v);
        l.set_selectable(true);
        l.set_wrap(true);
        l.set_hexpand(true);
        info.attach(&l, 1, r as i32, 1, 1);
    }
    // Scrolled like the Metadata page, so a long path can't make the window taller than it is.
    let info_scroll = gtk::ScrolledWindow::builder().child(&info).vexpand(true).hscrollbar_policy(gtk::PolicyType::Never).build();
    notebook.append_page(&info_scroll, Some(&gtk::Label::new(Some("Info"))));

    let root = gtk::Box::new(gtk::Orientation::Vertical, 8);
    root.append(&notebook);
    if skipped > 0 {
        let l = note(&format!("{skipped} selected track{} can't be tagged (cue sheets over files with tags of their own) and {} left alone.",
            plural(skipped), if skipped == 1 { "is" } else { "are" }));
        l.set_margin_start(14);
        root.append(&l);
    }
    if !bad.is_empty() {
        let l = label(&format!("Left out, as the tags could not be read:\n{}", some(bad)));
        l.set_wrap(true);
        l.set_margin_start(14);
        l.set_selectable(true);
        root.append(&l);
    }
    let status = label("");
    status.set_margin_start(14);
    root.append(&status);
    let (bbox, [cancel, ok]) = button_row(["Cancel", "OK"]);
    if read_only {
        // Playlist mode is read only: look, don't touch.
        ok.set_visible(false);
        cancel.set_label("Close");
    }
    bbox.set_margin_end(14);
    bbox.set_margin_bottom(14);
    root.append(&bbox);
    win.set_child(Some(&root));
    closes(&cancel, &win);
    {
        let (ui, w) = (ui.clone(), win.clone());
        ok.connect_clicked(move |b| {
            // Only fields the user touched are written; the rest keep each file's own value.
            let mut changes = Fields::new();
            for f in entries.borrow().iter() {
                if let Some(text) = tags::typed(f.was.as_deref(), &f.entry.text(), f.cleared.get()) {
                    changes.insert(f.name.clone(), text);
                }
            }
            if changes.is_empty() {
                return w.close();
            }
            b.set_sensitive(false);
            status.set_text("Writing tags…");
            let (tracks, current) = (tracks.clone(), current.clone());
            let (tx, rx) = channel();
            let stop = Arc::new(AtomicBool::new(false));
            let job = ui.begin_job(&stop);
            std::thread::spawn(move || {
                for (t, cur) in tracks.iter().zip(&current) {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let r = tags::write_t(t, cur, &changes).and_then(|_| crate::decode::probe_every(&t.path));
                    let _ = tx.send((t.path.clone(), r.map_err(|e| format!("{e:#}"))));
                }
            });
            let (ui, w, status) = (ui.clone(), w.clone(), status.clone());
            let mut errors = Vec::new();
            let (mut fresh_files, mut shown_at) = (HashMap::new(), std::time::Instant::now());
            glib::timeout_add_local(Duration::from_millis(50), move || loop {
                let _job = &job;
                let got = rx.try_recv();
                if shown_at.elapsed() >= SHOW_EVERY || matches!(got, Err(std::sync::mpsc::TryRecvError::Disconnected)) {
                    ui.apply_reprobe(&std::mem::take(&mut fresh_files));
                    shown_at = std::time::Instant::now();
                }
                match got {
                    // Every row of that file or image, each matched by its track (a disc
                    // edit can also change the linked track in the other area).
                    Ok((path, Ok(fresh))) => {
                        fresh_files.insert(path, fresh);
                    }
                    Ok((path, Err(e))) => errors.push(format!("{path}: {e}")),
                    Err(std::sync::mpsc::TryRecvError::Empty) => return glib::ControlFlow::Continue,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        if errors.is_empty() {
                            w.close();
                        } else {
                            status.set_text("Some files could not be updated.");
                            message(&ui, &format!("Tag update error:\n\n{}", errors.join("\n")));
                        }
                        return glib::ControlFlow::Break;
                    }
                }
            });
        });
    }
    win.present();
}

// ---------------------------------------------------------------------------------------
// File operations

pub fn file_ops(ui: &Rc<Ui>, preset: Option<Op>) {
    let tracks = selected(ui);
    if tracks.is_empty() {
        return message(ui, "Select the files first.");
    }
    read_first(ui, "Reading tags", move |cancel| each(&tracks, cancel, |t| (t.clone(), tags::fields(t))), move |ui, items| {
        file_ops_window(ui, preset, Arc::new(items))
    });
}

fn file_ops_window(ui: &Rc<Ui>, preset: Option<Op>, items: Arc<Vec<(Track, Fields)>>) {
    let mem = Remember(ui, "fileops");
    let win = window(&ui.win, match preset {
        Some(Op::Move) => "Move files",
        Some(Op::Copy) => "Copy files",
        Some(Op::Rename) => "Rename files",
        None => "File operations",
    }, 760, 600);
    let g = grid();
    let op = gtk::DropDown::from_strings(&fileops::OPS.iter().map(|o| o.1).collect::<Vec<_>>());
    let preset_index = preset.and_then(|p| fileops::OPS.iter().position(|o| o.0 == p)).map(|i| i as u32);
    op.set_selected(preset_index.unwrap_or_else(|| mem.num("op", 0).min(fileops::OPS.len() as u32 - 1)));
    let pattern = gtk::Entry::new();
    let pattern_for = |o: u32| match fileops::OPS[o as usize].0 {
        Op::Rename => Remember(ui, "fileops").get("pattern_rename").unwrap_or_else(|| fileops::DEFAULT_RENAME.into()),
        _ => Remember(ui, "fileops").get("pattern").unwrap_or_else(|| fileops::DEFAULT_MOVE.into()),
    };
    pattern.set_text(&pattern_for(op.selected()));
    let prune = gtk::CheckButton::with_label("Remove empty source folders");
    prune.set_active(mem.get("prune").as_deref() != Some("0"));
    let (scroll, preview) = text_view(gtk::WrapMode::WordChar, 120);

    row(&g, 0, "Operation", &op);
    let (folder, choose) = folder_row(&g, 1, "Destination folder", &win, &mem.folder("Music"));
    row(&g, 2, "File name pattern", &pattern);
    g.attach(&prune, 1, 3, 2, 1);
    g.attach(&label("Preview"), 0, 4, 3, 1);
    g.attach(&scroll, 0, 5, 3, 1);
    let (bbox, [cancel, go]) = button_row(["Cancel", "Run"]);
    g.attach(&bbox, 0, 6, 3, 1);
    win.set_child(Some(&g));

    let steps: Rc<RefCell<Vec<fileops::Step>>> = Rc::default();
    // Set while files are being moved or copied: no other plan is made meanwhile, nor another run begun beside it.
    let running = Rc::new(Cell::new(false));
    let usable = {
        let (op, folder, choose, pattern, prune, running) = (op.clone(), folder.clone(), choose.clone(), pattern.clone(), prune.clone(), running.clone());
        Rc::new(move || {
            let (o, idle) = (fileops::OPS[op.selected() as usize].0, !running.get());
            op.set_sensitive(idle);
            pattern.set_sensitive(idle);
            folder.set_sensitive(idle && o != Op::Rename);
            choose.set_sensitive(idle && o != Op::Rename);
            prune.set_sensitive(idle && matches!(o, Op::Move | Op::Rename));
        })
    };
    let refresh = {
        let (op, folder, pattern, preview, steps, items, go) =
            (op.clone(), folder.clone(), pattern.clone(), preview.clone(), steps.clone(), items.clone(), go.clone());
        let (running, usable) = (running.clone(), usable.clone());
        // Which files are there already is asked on a thread, after a pause in typing: on a share that takes a while. Until the answer
        // to what is typed now has come nothing can be run.
        let latest = Rc::new(Cell::new(0u32));
        Rc::new(move || {
            if running.get() {
                return;
            }
            let o = fileops::OPS[op.selected() as usize].0;
            usable();
            go.set_sensitive(false);
            let mine = latest.get().wrapping_add(1);
            latest.set(mine);
            let (latest, items, preview, steps, go) = (latest.clone(), items.clone(), preview.clone(), steps.clone(), go.clone());
            let (dest, pattern) = (PathBuf::from(folder.text().as_str()), pattern.text().to_string());
            glib::timeout_add_local_once(Duration::from_millis(if mine == 1 { 0 } else { 250 }), move || {
                if latest.get() != mine {
                    return;
                }
                let work = move || {
                    let plan = fileops::plan(&items, o, (o != Op::Rename).then_some(dest.as_path()), &pattern);
                    let mut text = String::new();
                    for s in plan.iter().take(PREVIEWED) {
                        match &s.dst {
                            Ok(d) => text.push_str(&format!("{}\n  → {}\n", s.src, d.display())),
                            Err(e) => text.push_str(&format!("{}\n  ✗ {e}\n", s.src)),
                        }
                    }
                    text.extend(and_more(plan.len()));
                    (plan, text)
                };
                background(work, move |(plan, text)| {
                    if latest.get() == mine {
                        go.set_sensitive(plan.iter().any(|s| s.dst.is_ok()));
                        preview.buffer().set_text(&text);
                        *steps.borrow_mut() = plan;
                    }
                });
            });
        })
    };
    {
        let (r, pattern) = (refresh.clone(), pattern.clone());
        let mem_patterns = (pattern_for(0), pattern_for(2));
        op.connect_selected_notify(move |d| {
            let o = fileops::OPS[d.selected() as usize].0;
            pattern.set_text(if o == Op::Rename { &mem_patterns.1 } else { &mem_patterns.0 });
            r();
        });
    }
    for e in [&folder, &pattern] {
        let r = refresh.clone();
        e.connect_changed(move |_| r());
    }
    refresh();
    closes(&cancel, &win);
    {
        let (ui, w) = (ui.clone(), win.clone());
        go.connect_clicked(move |b| {
            let o = fileops::OPS[op.selected() as usize].0;
            let mem = Remember(&ui, "fileops");
            mem.set("op", op.selected());
            mem.set(if o == Op::Rename { "pattern_rename" } else { "pattern" }, pattern.text());
            if o != Op::Rename {
                mem.set("folder", folder.text());
            }
            mem.set("prune", if prune.is_active() { 1 } else { 0 });
            b.set_sensitive(false);
            running.set(true);
            usable();
            let todo: Vec<fileops::Step> = steps.borrow().iter().filter(|s| s.dst.is_ok()).cloned().collect();
            let prune = prune.is_active() && matches!(o, Op::Move | Op::Rename);
            let (tx, rx) = channel();
            let stop = Arc::new(AtomicBool::new(false));
            let job = ui.begin_job(&stop);
            std::thread::spawn(move || {
                for s in todo {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let r = fileops::run(&s, o);
                    if r.is_ok() && prune {
                        fileops::remove_empty_folders(std::path::Path::new(&s.src));
                    }
                    let _ = tx.send((s.src.clone(), r));
                }
            });
            let (ui, w, preview) = (ui.clone(), w.clone(), preview.clone());
            let (running, usable) = (running.clone(), usable.clone());
            let mut log = String::new();
            let mut failed = false;
            let (mut moved, mut shown_at) = (HashMap::<String, String>::new(), std::time::Instant::now());
            glib::timeout_add_local(Duration::from_millis(50), move || loop {
                let _job = &job;
                let got = rx.try_recv();
                if !moved.is_empty() && (shown_at.elapsed() >= SHOW_EVERY || matches!(got, Err(std::sync::mpsc::TryRecvError::Disconnected))) {
                    ui.update_tracks(|t| moved.get(&t.path).map(|to| Track { path: to.clone(), ..t.clone() }));
                    moved.clear();
                    shown_at = std::time::Instant::now();
                }
                match got {
                    Ok((src, Ok((dst, note)))) => {
                        let dst = dst.to_string_lossy().into_owned();
                        if matches!(o, Op::Move | Op::Rename) {
                            let _ = ui.db.borrow().move_path(&src, &dst);
                            moved.insert(src, dst.clone());
                        }
                        match note {
                            // The file went, but not everything with it: left on screen to read.
                            Some(n) => {
                                failed = true;
                                log.push_str(&format!("✓ {dst}, but {n}\n"));
                            }
                            None => log.push_str(&format!("✓ {dst}\n")),
                        }
                    }
                    Ok((src, Err(e))) => {
                        failed = true;
                        log.push_str(&format!("✗ {src}: {e}\n"));
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => return glib::ControlFlow::Continue,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        running.set(false);
                        usable();
                        if failed {
                            preview.buffer().set_text(&log);
                        } else {
                            w.close();
                        }
                        return glib::ControlFlow::Break;
                    }
                }
            });
        });
    }
    win.present();
}

