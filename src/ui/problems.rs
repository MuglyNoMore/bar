//! Decode problems in the window: a warning button in the status bar while there are new
//! ones, and the Settings tab with the log (decode-errors.log, beside the playlist database).

use gtk::prelude::*;
use gtk4 as gtk;

/// The status-bar button: hidden until a problem comes in.
pub struct Indicator {
    pub button: gtk::Button,
    label: gtk::Label,
    count: std::cell::Cell<usize>,
}

impl Indicator {
    pub fn new() -> Self {
        let label = gtk::Label::new(None);
        label.set_ellipsize(gtk::pango::EllipsizeMode::End);
        label.set_max_width_chars(70);
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        row.append(&gtk::Image::from_icon_name("dialog-warning-symbolic"));
        row.append(&label);
        let button = gtk::Button::builder().child(&row).has_frame(false).visible(false).action_name("app.decode-log").build();
        Indicator { button, label, count: std::cell::Cell::new(0) }
    }

    /// Show problems that just came in.
    pub fn add(&self, new: &[crate::errlog::Problem]) {
        let Some(last) = new.last() else { return };
        let n = self.count.get() + new.len();
        self.count.set(n);
        let name = std::path::Path::new(last.source.split(" · ").next().unwrap_or(&last.source))
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        let track = last.source.split_once(" · ").map(|(_, t)| format!(" {t}")).unwrap_or_default();
        self.label.set_text(&format!("{n} decode problem{}: {name}{track}: {}", if n == 1 { "" } else { "s" }, last.what));
        self.button.set_tooltip_text(Some(&format!("{}\n{}\n\nClick to see the log.", last.source, last.what)));
        self.button.set_visible(true);
    }

    /// The log is on show: hide the button until the next problem.
    pub fn seen(&self) {
        self.count.set(0);
        self.button.set_visible(false);
    }
}

/// The log, as a tab of the Settings window.
#[derive(Clone)]
pub struct Tab {
    pub root: gtk::Box,
    view: gtk::TextView,
    /// On the folders in the log, which open when clicked.
    link: gtk::TextTag,
}

impl Tab {
    pub fn new(win: &gtk::Window) -> Self {
        let root = super::settings::page(8);
        let where_ = gtk::Label::new(Some(&format!("Logged in {}", crate::errlog::log_path().display())));
        where_.set_xalign(0.0);
        where_.set_selectable(true);
        where_.set_ellipsize(gtk::pango::EllipsizeMode::Middle);
        where_.add_css_class("dim-label");
        root.append(&where_);
        let view = gtk::TextView::builder().editable(false).cursor_visible(false).monospace(true).wrap_mode(gtk::WrapMode::WordChar).build();
        let scroll = gtk::ScrolledWindow::builder().child(&view).vexpand(true).hexpand(true).build();
        scroll.add_css_class("frame");
        root.append(&scroll);
        let clear = gtk::Button::with_label("Clear log…");
        clear.set_halign(gtk::Align::Start);
        root.append(&clear);
        let link = gtk::TextTag::builder().underline(gtk::pango::Underline::Single).build();
        view.buffer().tag_table().add(&link);
        let tab = Tab { root, view, link };
        tab.follow_links(win);
        let (me, w) = (tab.clone(), win.clone());
        clear.connect_clicked(move |_| me.clear(&w));
        tab
    }

    /// Show the log as it is now.
    pub fn fill(&self) {
        let text = crate::errlog::read_log();
        let text = if text.is_empty() { "No decode problems logged.".to_string() } else { text };
        let buf = self.view.buffer();
        buf.set_text(&text);
        // A blue that can be read on the theme's background, told by its text.
        let c = self.view.color();
        let dark = c.red() + c.green() + c.blue() > 1.5;
        self.link.set_foreground(Some(if dark { "#78aeed" } else { "#1b6acb" }));
        // The buffer counts in characters.
        let mut at = 0;
        for line in text.split_inclusive('\n') {
            if let Some(r) = crate::errlog::folder_in(line) {
                let from = at + line[..r.start].chars().count() as i32;
                let to = from + line[r].chars().count() as i32;
                buf.apply_tag(&self.link, &buf.iter_at_offset(from), &buf.iter_at_offset(to));
            }
            at += line.chars().count() as i32;
        }
        // Newest at the bottom: show it. (By a mark, which waits for the text to be laid out.)
        let end = buf.create_mark(None, &buf.end_iter(), false);
        self.view.scroll_to_mark(&end, 0.0, false, 0.0, 1.0);
    }

    /// The folder at a place in the view, if there is one.
    fn folder_at(&self, x: f64, y: f64) -> Option<String> {
        let (x, y) = self.view.window_to_buffer_coords(gtk::TextWindowType::Widget, x as i32, y as i32);
        let at = self.view.iter_at_location(x, y)?;
        if !at.has_tag(&self.link) {
            return None;
        }
        let (mut from, mut to) = (at, at);
        if !from.starts_tag(Some(&self.link)) {
            from.backward_to_tag_toggle(Some(&self.link));
        }
        to.forward_to_tag_toggle(Some(&self.link));
        Some(self.view.buffer().text(&from, &to, true).to_string())
    }

    /// Open a folder that is clicked, and show a hand over it.
    fn follow_links(&self, win: &gtk::Window) {
        let click = gtk::GestureClick::builder().button(gtk::gdk::BUTTON_PRIMARY).build();
        let (me, w) = (self.clone(), win.clone());
        click.connect_released(move |_, _, x, y| {
            // Marking text to copy isn't a click.
            if me.view.buffer().has_selection() {
                return;
            }
            let Some(folder) = me.folder_at(x, y) else { return };
            let w = w.clone();
            // Looked for on another thread: a network drive that is off takes long to say so.
            gtk::glib::spawn_future_local(async move {
                let f = folder.clone();
                if gtk::gio::spawn_blocking(move || crate::vfs::is_dir(&f)).await.unwrap_or(false) {
                    super::actions::show_folder(std::path::Path::new(&folder));
                } else {
                    gtk::AlertDialog::builder().message("The folder can't be opened").detail(format!("{folder} isn't there now.")).modal(true).build().show(Some(&w));
                }
            });
        });
        self.view.add_controller(click);
        let motion = gtk::EventControllerMotion::new();
        let me = self.clone();
        motion.connect_motion(move |_, x, y| {
            me.view.set_cursor_from_name(Some(if me.folder_at(x, y).is_some() { "pointer" } else { "text" }));
        });
        self.view.add_controller(motion);
    }

    fn clear(&self, win: &gtk::Window) {
        let d = gtk::AlertDialog::builder()
            .message("Clear the decode problem log?")
            .detail("Everything logged so far is deleted.")
            .buttons(["Cancel", "Clear log"])
            .cancel_button(0)
            .default_button(1)
            .modal(true)
            .build();
        let (me, w) = (self.clone(), win.clone());
        d.choose(Some(win), gtk::gio::Cancellable::NONE, move |r| {
            if r == Ok(1) {
                if let Err(e) = crate::errlog::clear_log() {
                    gtk::AlertDialog::builder().message("The log could not be cleared").detail(e.to_string()).modal(true).build().show(Some(&w));
                }
                me.fill();
            }
        });
    }
}
