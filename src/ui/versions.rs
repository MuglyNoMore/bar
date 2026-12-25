//! Which versions of a disc to add: a disc being added that has its music in several formats or
//! channel layouts (stereo, 5.1, 7.1...) lists them here to tick.

use super::Ui;
use crate::isoformat::Version;
use crate::scan::{Answer, Offer};
use crate::track::fmt_time;
use gtk::prelude::*;
use gtk4 as gtk;
use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// "eng" (or a DVD's "en") as "English"; a code without a name here as it is.
fn language(code: &str) -> &str {
    match code {
        "eng" | "en" => "English",
        "jpn" | "ja" => "Japanese",
        "deu" | "ger" | "de" => "German",
        "fra" | "fre" | "fr" => "French",
        "spa" | "es" => "Spanish",
        "ita" | "it" => "Italian",
        "und" => "",
        c => c,
    }
}

fn length(v: &Version) -> String {
    format!("{} song{}, {}", v.count, if v.count == 1 { "" } else { "s" }, fmt_time(v.seconds))
}

/// "5.1 surround   TrueHD, 24bit, 96kHz".
fn describe(v: &Version, with_language: bool) -> String {
    let f = &v.format;
    let layout = match (f.main, f.lfe) {
        (1, 0) => "1.0 mono".to_string(),
        (2, 0) => "2.0 stereo".to_string(),
        (0, 0) => "Channels unknown".to_string(),
        (m, l) => format!("{m}.{l} surround"),
    };
    let mut parts = vec![f.codec.clone()];
    if f.unknown() {
        parts.push("details unknown".into());
    } else {
        parts.push(if f.bits > 0 { format!("{}bit", f.bits) } else { "lossy".into() });
        parts.push(crate::isoformat::rate_text(f.rate));
    }
    if with_language && !language(&v.lang).is_empty() {
        parts.push(language(&v.lang).to_string());
    }
    format!("{layout}   {}", parts.join(", "))
}

/// Show the offer; the add goes on when it is answered (closing the window leaves the disc out).
pub fn ask(ui: &Ui, offer: Offer) {
    let Offer { path, versions, more, reply } = offer;
    let name = if crate::bluray::is_folder_disc(&path) { crate::bluray::root(&path) } else { path };
    let name = Path::new(&name).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(name);
    let win = gtk::Window::builder().title("Choose versions").transient_for(&ui.win).modal(true).default_width(560).build();
    let root = gtk::Box::new(gtk::Orientation::Vertical, 8);
    for m in [gtk::Box::set_margin_top, gtk::Box::set_margin_bottom, gtk::Box::set_margin_start, gtk::Box::set_margin_end] {
        m(&root, 14);
    }
    let label = |text: &str| {
        let l = gtk::Label::new(Some(text));
        l.set_xalign(0.0);
        l.set_wrap(true);
        l.set_wrap_mode(gtk::pango::WrapMode::WordChar);
        l
    };
    let heading = label(&name);
    heading.add_css_class("heading");
    root.append(&heading);
    root.append(&label("This disc has more than one version of its music. Which should be added?"));

    // The programmes as the disc lists them; a heading for each when there are several.
    let mut programmes: Vec<usize> = Vec::new();
    for v in &versions {
        if !programmes.contains(&v.programme) {
            programmes.push(v.programme);
        }
    }
    let languages = versions.iter().any(|v| v.lang != versions[0].lang);
    let rows = gtk::Box::new(gtk::Orientation::Vertical, 4);
    let mut ticks: Vec<Option<gtk::CheckButton>> = vec![None; versions.len()];
    for (n, p) in programmes.iter().enumerate() {
        let of: Vec<usize> = (0..versions.len()).filter(|&i| versions[i].programme == *p).collect();
        let text = length(&versions[of[0]]);
        let title = label(&if programmes.len() > 1 { format!("Title {}: {text}", n + 1) } else { text });
        title.add_css_class("dim-label");
        title.set_margin_top(6);
        rows.append(&title);
        for i in of {
            let t = gtk::CheckButton::with_label(&describe(&versions[i], languages));
            t.set_active(versions[i].picked);
            rows.append(&t);
            ticks[i] = Some(t);
        }
    }
    let ticks: Rc<Vec<gtk::CheckButton>> = Rc::new(ticks.into_iter().flatten().collect());
    root.append(&gtk::ScrolledWindow::builder().child(&rows).propagate_natural_height(true).max_content_height(420).hscrollbar_policy(gtk::PolicyType::Never).vexpand(true).build());

    let same = gtk::CheckButton::with_label("Do the same for the other discs being added");
    same.set_tooltip_text(Some("The same formats, or where a disc lacks one, its best version with the same channels."));
    same.set_visible(more);
    root.append(&same);
    let hint = label("To stop being asked: Settings > ISO Track Loading.");
    hint.add_css_class("dim-label");
    root.append(&hint);
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    buttons.set_halign(gtk::Align::End);
    let skip = gtk::Button::with_label("Don't add");
    let add = gtk::Button::with_label("Add");
    add.add_css_class("suggested-action");
    buttons.append(&skip);
    buttons.append(&add);
    root.append(&buttons);
    win.set_child(Some(&root));
    win.set_default_widget(Some(&add));

    let check = {
        let (ticks, add) = (ticks.clone(), add.clone());
        move || add.set_sensitive(ticks.iter().any(|t| t.is_active()))
    };
    check();
    for t in ticks.iter() {
        let check = check.clone();
        t.connect_toggled(move |_| check());
    }
    // Answered once: by Add, or by the window going away.
    let reply = Rc::new(RefCell::new(Some(reply)));
    {
        let (win, reply) = (win.clone(), reply.clone());
        add.connect_clicked(move |_| {
            if let Some(r) = reply.borrow_mut().take() {
                let chosen = (0..ticks.len()).filter(|&i| ticks[i].is_active()).collect();
                let _ = r.send(Answer { chosen, same: same.is_active() });
            }
            win.close();
        });
    }
    {
        let win = win.clone();
        skip.connect_clicked(move |_| win.close());
    }
    win.connect_close_request(move |_| {
        if let Some(r) = reply.borrow_mut().take() {
            let _ = r.send(Answer { chosen: Vec::new(), same: false });
        }
        gtk::glib::Propagation::Proceed
    });
    win.present();
    add.grab_focus();
}
