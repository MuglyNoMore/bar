//! What the windows are built of: labels, columns, rows of buttons, lists of choices, questions and messages.

use super::Ui;
use gtk::prelude::*;
use gtk::{gio, glib};
use gtk4 as gtk;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

/// The end of a word that is counted: "1 track", "2 tracks".
pub fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

pub fn label(text: &str) -> gtk::Label {
    let l = gtk::Label::new(Some(text));
    l.set_xalign(0.0);
    l
}

/// A window that `parent` waits for. Without a height (-1) it is as high as what is in it.
pub fn window(parent: &impl IsA<gtk::Window>, title: &str, width: i32, height: i32) -> gtk::Window {
    gtk::Window::builder().title(title).transient_for(parent).modal(true).default_width(width).default_height(height).build()
}

pub fn margins(w: &impl IsA<gtk::Widget>, n: i32) {
    w.set_margin_top(n);
    w.set_margin_bottom(n);
    w.set_margin_start(n);
    w.set_margin_end(n);
}

/// A column with a margin around it, as windows and tabs have.
pub fn padded(spacing: i32) -> gtk::Box {
    let b = gtk::Box::new(gtk::Orientation::Vertical, spacing);
    margins(&b, 14);
    b
}

/// The buttons at the foot of a window, the last one the usual choice.
pub fn button_row<const N: usize>(labels: [&str; N]) -> (gtk::Box, [gtk::Button; N]) {
    let b = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    b.set_halign(gtk::Align::End);
    let buttons = labels.map(gtk::Button::with_label);
    for x in &buttons {
        b.append(x);
    }
    buttons[N - 1].add_css_class("suggested-action");
    (b, buttons)
}

pub fn closes(button: &gtk::Button, win: &gtk::Window) {
    let w = win.clone();
    button.connect_clicked(move |_| w.close());
}

/// Closing the window sets `cancel`.
pub fn cancels(win: &gtk::Window, cancel: &Arc<AtomicBool>) {
    let c = cancel.clone();
    win.connect_close_request(move |_| {
        c.store(true, Ordering::Relaxed);
        glib::Propagation::Proceed
    });
}

/// The button of a window that shows work under way: it stops the work, as closing the window does, and closes the window once the
/// work is finished. Gives back what says each.
pub fn stops(button: &gtk::Button, win: &gtk::Window) -> (Arc<AtomicBool>, Rc<Cell<bool>>) {
    let (cancel, finished) = (Arc::new(AtomicBool::new(false)), Rc::new(Cell::new(false)));
    let (c, f, w) = (cancel.clone(), finished.clone(), win.clone());
    button.connect_clicked(move |_| {
        if f.get() {
            w.close();
        } else {
            c.store(true, Ordering::Relaxed);
        }
    });
    cancels(win, &cancel);
    (cancel, finished)
}

pub fn heading(text: &str) -> gtk::Label {
    let l = label(text);
    l.add_css_class("heading");
    l
}

/// An explanation: dim, on as many lines as it takes.
pub fn note(text: &str) -> gtk::Label {
    let l = label(text);
    l.add_css_class("dim-label");
    l.set_wrap(true);
    l
}

/// Text to read in a fixed-width font, `height` high at least.
pub fn text_view(wrap: gtk::WrapMode, height: i32) -> (gtk::ScrolledWindow, gtk::TextView) {
    let v = gtk::TextView::builder().editable(false).cursor_visible(false).monospace(true).wrap_mode(wrap).build();
    let s = gtk::ScrolledWindow::builder().child(&v).vexpand(true).hexpand(true).min_content_height(height).build();
    (s, v)
}

pub fn drop_down(names: &[impl AsRef<str>]) -> gtk::DropDown {
    gtk::DropDown::from_strings(&names.iter().map(AsRef::as_ref).collect::<Vec<_>>())
}

/// `first`, then the sample rates of `convert::RATES`.
pub fn rate_names(first: &str) -> Vec<String> {
    std::iter::once(first.to_string()).chain(crate::convert::RATES.iter().map(|r| format!("{} kHz", *r as f64 / 1000.0))).collect()
}

/// An entry for a name and its button, side by side. Enter does as the button once that is the window's default widget.
pub fn name_row(text: &str) -> (gtk::Box, gtk::Entry, gtk::Button) {
    let entry = gtk::Entry::builder().text(text).activates_default(true).hexpand(true).build();
    let ok = gtk::Button::with_label("Rename");
    ok.add_css_class("suggested-action");
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    row.append(&entry);
    row.append(&ok);
    (row, entry, ok)
}

pub fn alert(win: &impl IsA<gtk::Window>, text: &str, detail: Option<&str>) {
    let d = gtk::AlertDialog::builder().message(text).modal(true).build();
    if let Some(detail) = detail {
        d.set_detail(detail);
    }
    d.show(Some(win));
}

pub fn message(ui: &Ui, text: &str) {
    alert(&ui.win, text, None);
}

/// Ask a yes/no question; `then` runs on yes.
pub fn confirm(win: &impl IsA<gtk::Window>, text: &str, detail: &str, yes: &str, then: impl FnOnce() + 'static) {
    let d = gtk::AlertDialog::builder().message(text).detail(detail).buttons(["Cancel", yes]).cancel_button(0).default_button(1).modal(true).build();
    d.choose(Some(win), gio::Cancellable::NONE, move |r| {
        if r == Ok(1) {
            then();
        }
    });
}

/// Run `work` on a thread and `done` with its result back on the main loop.
pub fn background<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static, done: impl FnOnce(T) + 'static) {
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
