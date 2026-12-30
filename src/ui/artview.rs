//! The Album Art column: pictures loaded on a background thread (through the database cache
//! for folder/cover/front images) and a right-click menu to pick another picture from the
//! folder.
//!
//! Each album's picture is drawn once, from its first row down, each row painting its slice,
//! so rows keep their normal height. The picture fits the column's width and the album's
//! rows, its shape kept: a short album gets a smaller picture rather than a cut-off one.

use super::{track_of, Ui};
use gtk::prelude::*;
use gtk::gdk::prelude::GdkCairoContextExt;
use gtk::{gdk, gdk_pixbuf::Pixbuf, gio, glib};
use gtk4 as gtk;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

pub struct Art {
    /// Loaded pictures by folder (None: the folder has none).
    textures: RefCell<HashMap<String, Option<Pixbuf>>>,
    pending: RefCell<HashSet<String>>,
    /// Folders that couldn't be read, and when to try them again (they are `pending` until then).
    again: RefCell<Vec<(Instant, String)>>,
    /// Every cell made, to redraw them when pictures arrive or the column is resized.
    pictures: RefCell<Vec<glib::WeakRef<gtk::DrawingArea>>>,
    /// Column width in pixels.
    size: Cell<i32>,
    /// Counts the menus asked for: only the last one is shown.
    menus: Cell<u32>,
    tx: Sender<(String, Option<String>)>,
    rx: Receiver<(String, Loaded)>,
}

/// A folder's picture, if it has one; Err when that couldn't be found out.
type Loaded = Result<Option<Vec<u8>>, ()>;

/// How long a folder that couldn't be read is left alone: its drive may be waking up.
const AGAIN: Duration = Duration::from_secs(8);

impl Art {
    pub fn new() -> Self {
        let (tx, jobs) = channel::<(String, Option<String>)>();
        let (done, rx) = channel();
        std::thread::Builder::new()
            .name("album art".into())
            .spawn(move || {
                let Ok(db) = rusqlite::Connection::open(crate::config::data_dir().join("barfoo.db")) else { return };
                let _ = db.execute_batch("PRAGMA busy_timeout=2000;");
                while let Ok((dir, chosen)) = jobs.recv() {
                    let png = crate::art::load(&db, &dir, chosen.as_deref()).map_err(drop);
                    if done.send((dir, png)).is_err() {
                        return;
                    }
                }
            })
            .expect("spawn album art thread");
        Art {
            textures: RefCell::default(),
            pending: RefCell::default(),
            again: RefCell::default(),
            pictures: RefCell::default(),
            size: Cell::new(120),
            menus: Cell::new(0),
            tx,
            rx,
        }
    }
}

fn dir_of(pic: &gtk::DrawingArea) -> Option<String> {
    unsafe { pic.data::<String>("dir").map(|p| p.as_ref().clone()) }
}

/// Rows of one album share a picture: same folder, same album.
fn group_key(store: &gio::ListStore, i: u32) -> Option<(String, String)> {
    let t = track_of(&store.item(i)?);
    Some((crate::art::folder_of(&t.path), t.album.clone()))
}

/// Where row `pos` sits in its album: (rows above it, rows in the album). Looks at most a
/// few hundred rows either way.
fn place_in_album(store: &gio::ListStore, pos: u32) -> (u32, u32) {
    let Some(key) = group_key(store, pos) else { return (0, 1) };
    let mut first = pos;
    while first > 0 && pos - first < 500 && group_key(store, first - 1).as_ref() == Some(&key) {
        first -= 1;
    }
    let mut last = pos;
    let n = store.n_items();
    while last + 1 < n && last - pos < 500 && group_key(store, last + 1).as_ref() == Some(&key) {
        last += 1;
    }
    (pos - first, last - first + 1)
}

impl Ui {
    fn art_choice(&self, dir: &str) -> Option<String> {
        self.db.borrow().setting(&format!("art.{dir}")).filter(|v| !v.is_empty())
    }

    /// Ask for a folder's picture unless it is loaded or on its way.
    fn art_request(&self, dir: &str) {
        if self.art.textures.borrow().contains_key(dir) || !self.art.pending.borrow_mut().insert(dir.to_string()) {
            return;
        }
        let _ = self.art.tx.send((dir.to_string(), self.art_choice(dir)));
    }

    /// Put arrived pictures into the widgets showing their folder. Called from the tick.
    pub(super) fn art_poll(&self) {
        let now = Instant::now();
        if self.art.again.borrow().iter().any(|(at, _)| *at <= now) {
            let (due, later) = self.art.again.take().into_iter().partition(|(at, _)| *at <= now);
            *self.art.again.borrow_mut() = later;
            let due: Vec<(Instant, String)> = due;
            for (_, dir) in due {
                self.art.pending.borrow_mut().remove(&dir);
                // One that isn't on screen any more is asked for when it is shown again.
                let shown = self.art.pictures.borrow().iter().filter_map(|w| w.upgrade()).any(|a| a.is_mapped() && dir_of(&a).as_deref() == Some(dir.as_str()));
                if shown {
                    self.art_request(&dir);
                }
            }
        }
        while let Ok((dir, png)) = self.art.rx.try_recv() {
            let Ok(png) = png else {
                self.art.again.borrow_mut().push((now + AGAIN, dir));
                continue;
            };
            let pix = png.and_then(|b| {
                let stream = gio::MemoryInputStream::from_bytes(&glib::Bytes::from_owned(b));
                Pixbuf::from_stream(&stream, gio::Cancellable::NONE).ok()
            });
            self.art.pending.borrow_mut().remove(&dir);
            self.art.textures.borrow_mut().insert(dir.clone(), pix);
            self.art.pictures.borrow_mut().retain(|w| w.upgrade().is_some());
            for area in self.art.pictures.borrow().iter().filter_map(|w| w.upgrade()) {
                if dir_of(&area).as_deref() == Some(dir.as_str()) {
                    area.queue_draw();
                }
            }
        }
    }

    /// The Album Art column for a playlist.
    pub(super) fn art_column(self: &Rc<Self>, store: &gio::ListStore) -> gtk::ColumnViewColumn {
        let fac = gtk::SignalListItemFactory::new();
        let weak = Rc::downgrade(self);
        let store_weak = store.downgrade();
        fac.connect_setup(move |_, item| {
            let Some(ui) = weak.upgrade() else { return };
            let item = item.downcast_ref::<gtk::ListItem>().unwrap();
            let area = gtk::DrawingArea::new();
            area.set_hexpand(true);
            area.set_vexpand(true);
            // Each row paints its slice of the album's picture.
            let (w, it, st) = (Rc::downgrade(&ui), item.downgrade(), store_weak.clone());
            area.set_draw_func(move |area, cr, width, height| {
                let (Some(ui), Some(item), Some(store)) = (w.upgrade(), it.upgrade(), st.upgrade()) else { return };
                let Some(dir) = dir_of(area) else { return };
                let Some(Some(pix)) = ui.art.textures.borrow().get(&dir).cloned() else { return };
                let (above, rows) = place_in_album(&store, item.position());
                let (bw, bh) = (width as f64, (rows as f64 * height as f64).max(1.0));
                let (pw, ph) = (pix.width() as f64, pix.height() as f64);
                let scale = (bw / pw).min(bh / ph);
                let x0 = (bw - pw * scale) / 2.0;
                cr.translate(x0, -(above as f64) * height as f64);
                cr.scale(scale, scale);
                cr.set_source_pixbuf(&pix, 0.0, 0.0);
                let _ = cr.paint();
            });
            let click = gtk::GestureClick::builder().button(gdk::BUTTON_SECONDARY).build();
            let (w, a) = (Rc::downgrade(&ui), area.downgrade());
            click.connect_pressed(move |g, _, x, y| {
                let (Some(ui), Some(area)) = (w.upgrade(), a.upgrade()) else { return };
                g.set_state(gtk::EventSequenceState::Claimed);
                if let Some(dir) = dir_of(&area) {
                    ui.art_menu(dir, &area, x, y);
                }
            });
            area.add_controller(click);
            ui.art.pictures.borrow_mut().push(area.downgrade());
            item.set_child(Some(&area));
        });
        let weak = Rc::downgrade(self);
        fac.connect_bind(move |_, item| {
            let Some(ui) = weak.upgrade() else { return };
            let item = item.downcast_ref::<gtk::ListItem>().unwrap();
            let (Some(obj), Some(child)) = (item.item(), item.child()) else { return };
            let area = child.downcast::<gtk::DrawingArea>().unwrap();
            let dir = crate::art::folder_of(&track_of(&obj).path);
            unsafe { area.set_data("dir", dir.clone()) };
            if !ui.art.textures.borrow().contains_key(&dir) {
                ui.art_request(&dir);
            }
            area.queue_draw();
        });
        // Neighbouring rows change their slices when rows are added, removed or moved.
        let weak = Rc::downgrade(self);
        store.connect_items_changed(move |_, _, _, _| {
            if let Some(ui) = weak.upgrade() {
                ui.art_redraw();
            }
        });
        let c = gtk::ColumnViewColumn::new(Some("Album Art"), Some(fac));
        c.set_resizable(true);
        c.set_sorter(Some(&gtk::CustomSorter::new(|_, _| gtk::Ordering::Equal)));
        let width = self.db.borrow().setting("ui.art_width").and_then(|v| v.parse().ok()).unwrap_or(120);
        c.set_fixed_width(width);
        self.art.size.set(width);
        // Resizing the column redraws the pictures at the new size (and is remembered).
        let weak = Rc::downgrade(self);
        c.connect_fixed_width_notify(move |c| {
            let Some(ui) = weak.upgrade() else { return };
            if c.fixed_width() == ui.art.size.get() {
                return;
            }
            ui.art.size.set(c.fixed_width());
            ui.db.borrow().set_setting("ui.art_width", &c.fixed_width().to_string());
            ui.art_redraw();
        });
        c
    }

    fn art_redraw(&self) {
        self.art.pictures.borrow_mut().retain(|w| w.upgrade().is_some());
        for area in self.art.pictures.borrow().iter().filter_map(|w| w.upgrade()) {
            area.queue_draw();
        }
    }

    /// Right-click on a picture: the folder's other images to choose from. They are listed on a thread, as a share may take a while.
    fn art_menu(self: &Rc<Self>, dir: String, area: &gtk::DrawingArea, x: f64, y: f64) {
        let mine = self.art.menus.get().wrapping_add(1);
        self.art.menus.set(mine);
        let (ui, area) = (self.clone(), area.clone());
        glib::spawn_future_local(async move {
            let folder = dir.clone();
            let Ok(names) = gio::spawn_blocking(move || crate::art::images(&folder)).await else { return };
            // Not where the cell is gone or shows another folder by now.
            if ui.art.menus.get() == mine && area.is_mapped() && dir_of(&area).as_ref() == Some(&dir) {
                ui.art_menu_of(&dir, names, area.upcast_ref(), x, y);
            }
        });
    }

    fn art_menu_of(&self, dir: &str, names: std::io::Result<Vec<String>>, widget: &gtk::Widget, x: f64, y: f64) {
        let read = names.is_ok();
        let names = names.unwrap_or_default();
        let chosen = self.art_choice(dir);
        let default = crate::art::default_image(&names);
        let menu = gio::Menu::new();
        let first = gio::Menu::new();
        let label = match &default {
            Some(d) => format!("Default ({d})"),
            None if read => "Default (none found)".to_string(),
            None => "Default".to_string(),
        };
        let mark = |on: bool, text: &str| if on { format!("✓  {text}") } else { format!("     {text}") };
        let item = gio::MenuItem::new(Some(&mark(chosen.is_none(), &label)), None);
        item.set_action_and_target_value(Some("app.art-choose"), Some(&format!("{dir}\u{1f}").to_variant()));
        first.append_item(&item);
        menu.append_section(None, &first);
        let others = gio::Menu::new();
        for n in &names {
            let item = gio::MenuItem::new(Some(&mark(chosen.as_deref() == Some(n.as_str()), n)), None);
            item.set_action_and_target_value(Some("app.art-choose"), Some(&format!("{dir}\u{1f}{n}").to_variant()));
            others.append_item(&item);
        }
        if names.is_empty() {
            others.append(Some(if read { "No images in this folder" } else { "This folder can't be read right now" }), None);
        }
        menu.append_section(None, &others);
        let pop = gtk::PopoverMenu::from_model_full(&menu, gtk::PopoverMenuFlags::NESTED);
        self.popup_at(&pop, widget, x, y);
    }

    /// A picture was picked for a folder ("" = back to the default).
    pub(super) fn art_choose(&self, target: &str) {
        let Some((dir, name)) = target.split_once('\u{1f}') else { return };
        self.db.borrow().set_setting(&format!("art.{dir}"), name);
        self.art_refresh(dir);
    }

    /// Load a folder's picture again (after one was added or changed).
    pub(super) fn art_refresh(&self, dir: &str) {
        self.art.textures.borrow_mut().remove(dir);
        self.art.pending.borrow_mut().remove(dir);
        self.art.again.borrow_mut().retain(|(_, d)| d != dir);
        self.art_request(dir);
    }
}
