//! ISO Track Loading: the Settings tab where the formats of SACD, DVD-Audio and Blu-ray discs are
//! put in priority order (see `isoformat`), for discs added to a playlist from then on.

use super::Ui;
use crate::isoformat::{self, Prefs};
use gtk::prelude::*;
use gtk4 as gtk;
use gtk4::gdk;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// How far the pointer moves with the button down before it drags.
const DRAG_FROM: f64 = 6.0;

/// One priority list: its formats in order, and the widget showing them.
struct Ranking {
    items: RefCell<Vec<String>>,
    view: gtk::ListBox,
    /// The row Shift extends a selection from.
    anchor: Cell<usize>,
}

/// A press on a list: the row and height it began at, the keys held, and whether it drags yet.
#[derive(Clone, Copy)]
struct Press {
    row: usize,
    y: f64,
    keys: gdk::ModifierType,
    dragging: bool,
}

impl Ranking {
    fn new(items: Vec<String>) -> Rc<Self> {
        let view = gtk::ListBox::builder().selection_mode(gtk::SelectionMode::Multiple).build();
        let r = Rc::new(Ranking { items: RefCell::new(items), view, anchor: Cell::new(0) });
        r.fill();
        // Press a row and let go elsewhere to move it there, with all others selected if it is one
        // of them; a press that barely moves selects. The gesture takes every press on the list (a
        // pointer drag within the list rather than drag-and-drop, so it works on any display, and
        // the list's own click handling can't cancel it part-way).
        let drag = gtk::GestureDrag::new();
        drag.set_propagation_phase(gtk::PropagationPhase::Capture);
        let press: Rc<Cell<Option<Press>>> = Rc::default();
        {
            let (me, press) = (Rc::downgrade(&r), press.clone());
            drag.connect_drag_begin(move |g, _, y| {
                let Some(me) = me.upgrade() else { return };
                let row = me.view.row_at_y(y as i32).filter(|_| !me.items.borrow().is_empty());
                press.set(row.map(|row| Press { row: row.index() as usize, y, keys: g.current_event_state(), dragging: false }));
                if press.get().is_some() {
                    g.set_state(gtk::EventSequenceState::Claimed);
                }
            });
        }
        {
            let (me, press) = (Rc::downgrade(&r), press.clone());
            drag.connect_drag_update(move |_, _, dy| {
                let (Some(me), Some(mut p)) = (me.upgrade(), press.get()) else { return };
                if !p.dragging {
                    if dy.abs() <= DRAG_FROM {
                        return;
                    }
                    p.dragging = true;
                    press.set(Some(p));
                    me.begin(p);
                }
                me.show_gap(p.y + dy);
            });
        }
        {
            let (me, press) = (Rc::downgrade(&r), press.clone());
            drag.connect_drag_end(move |_, _, dy| {
                let (Some(me), Some(p)) = (me.upgrade(), press.take()) else { return };
                if p.dragging {
                    me.unmark();
                    me.arrange(|items, picked| move_to(items, picked, me.gap_at(p.y + dy)));
                } else {
                    me.click(p);
                }
            });
        }
        {
            let me = Rc::downgrade(&r);
            drag.connect_cancel(move |_, _| {
                press.set(None);
                if let Some(me) = me.upgrade() {
                    me.unmark();
                }
            });
        }
        r.view.add_controller(drag);
        r
    }

    fn rows(&self) -> impl Iterator<Item = gtk::ListBoxRow> + '_ {
        (0..self.items.borrow().len() as i32).map_while(|i| self.view.row_at_index(i))
    }

    /// The selected rows, from the top.
    fn selected(&self) -> Vec<usize> {
        self.rows().enumerate().filter(|(_, row)| row.is_selected()).map(|(i, _)| i).collect()
    }

    /// A click on a row: it alone, with Ctrl it too (or no longer), with Shift all up to it.
    fn click(&self, p: Press) {
        let Some(row) = self.view.row_at_index(p.row as i32) else { return };
        row.grab_focus();
        let (ctrl, shift) = (p.keys.contains(gdk::ModifierType::CONTROL_MASK), p.keys.contains(gdk::ModifierType::SHIFT_MASK));
        if ctrl && !shift && row.is_selected() {
            self.view.unselect_row(&row);
            self.anchor.set(p.row);
            return;
        }
        if !ctrl {
            self.view.unselect_all();
        }
        if !shift {
            self.anchor.set(p.row);
        }
        let from = self.anchor.get();
        for row in self.rows().skip(from.min(p.row)).take(from.abs_diff(p.row) + 1) {
            self.view.select_row(Some(&row));
        }
    }

    /// A drag begins: of the selected rows, or of the one pressed when it isn't one of them.
    fn begin(&self, p: Press) {
        if let Some(row) = self.view.row_at_index(p.row as i32).filter(|row| !row.is_selected()) {
            if !p.keys.contains(gdk::ModifierType::CONTROL_MASK) {
                self.view.unselect_all();
            }
            self.view.select_row(Some(&row));
            self.anchor.set(p.row);
        }
        self.view.set_cursor_from_name(Some("grabbing"));
        for row in self.rows().filter(|row| row.is_selected()) {
            row.add_css_class("dragging");
        }
    }

    /// The gap between rows nearest to a height in the list: the number of rows above it.
    fn gap_at(&self, y: f64) -> usize {
        self.rows().filter_map(|row| row.compute_bounds(&self.view)).filter(|b| f64::from(b.y() + b.height() / 2.0) < y).count()
    }

    /// Draw the line where the dragged rows would land, and scroll there.
    fn show_gap(&self, y: f64) {
        let gap = self.gap_at(y);
        let rows: Vec<_> = self.rows().collect();
        for (i, row) in rows.iter().enumerate() {
            row.remove_css_class("drop-above");
            row.remove_css_class("drop-below");
            // At the top of the row after the gap; below the last row there is none.
            if i == gap {
                row.add_css_class("drop-above");
            } else if i + 1 == gap && gap == rows.len() {
                row.add_css_class("drop-below");
            }
        }
        if let Some(adj) = self.view.adjustment() {
            let y = y.clamp(adj.lower(), adj.upper());
            adj.clamp_page((y - 24.0).max(adj.lower()), (y + 24.0).min(adj.upper()));
        }
    }

    /// A drag is over: no line, no dimmed rows.
    fn unmark(&self) {
        self.view.set_cursor_from_name(None);
        for row in self.rows() {
            for c in ["drop-above", "drop-below", "dragging"] {
                row.remove_css_class(c);
            }
        }
    }

    /// Make the rows.
    fn fill(&self) {
        let items = self.items.borrow().clone();
        if items.is_empty() {
            let l = gtk::Label::new(Some("No formats seen yet"));
            l.add_css_class("dim-label");
            l.set_margin_top(8);
            l.set_margin_bottom(8);
            self.view.append(&l);
            return;
        }
        for (i, label) in items.iter().enumerate() {
            let row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
            row.set_margin_top(4);
            row.set_margin_bottom(4);
            row.set_margin_start(8);
            row.set_margin_end(8);
            let rank = gtk::Label::new(Some(&format!("{}.", i + 1)));
            rank.add_css_class("dim-label");
            rank.set_width_chars(3);
            rank.set_xalign(1.0);
            row.append(&rank);
            let name = gtk::Label::new(Some(label));
            name.set_xalign(0.0);
            name.set_hexpand(true);
            row.append(&name);
            // A plain grip (the drag-handle icon isn't in every icon theme).
            let grip = gtk::Label::new(Some("≡"));
            grip.add_css_class("dim-label");
            grip.set_tooltip_text(Some("Drag to reorder"));
            row.append(&grip);
            let lbr = gtk::ListBoxRow::builder().child(&row).build();
            self.view.append(&lbr);
        }
    }

    /// Show the items as they are now, those in `select` selected. The rows stay and only their names
    /// change: GTK selects a single row by itself when the one with the focus is taken away.
    fn show(&self, select: &[usize]) {
        for (i, (row, label)) in self.rows().zip(self.items.borrow().iter()).enumerate() {
            let name = row.child().and_then(|b| b.first_child()).and_then(|rank| rank.next_sibling()).and_downcast::<gtk::Label>();
            if let Some(name) = name {
                name.set_text(label);
            }
            if select.contains(&i) {
                self.view.select_row(Some(&row));
            } else {
                self.view.unselect_row(&row);
            }
        }
        // The keyboard goes on from the first of them, if it was in the list.
        if let Some(row) = select.first().filter(|_| self.view.focus_child().is_some()).and_then(|&i| self.view.row_at_index(i as i32)) {
            row.grab_focus();
        }
    }

    /// Put the list in the order `change` makes of it and of the selected rows. It returns where
    /// those are then.
    fn arrange(&self, change: impl FnOnce(&mut Vec<String>, &[usize]) -> Vec<usize>) {
        let before = self.items.borrow().clone();
        let mut items = before.clone();
        let picked = change(&mut items, &self.selected());
        if items != before {
            self.anchor.set(picked.first().copied().unwrap_or(0));
            self.items.replace(items);
            self.show(&picked);
        }
    }

    /// Back to barfoo's own order.
    fn reset(&self) {
        self.arrange(|items, _| {
            *items = isoformat::default_order(items);
            Vec::new()
        });
    }

    /// The list with its title, and up/down buttons beside it.
    fn panel(self: &Rc<Self>, title: &str) -> gtk::Box {
        let col = gtk::Box::new(gtk::Orientation::Vertical, 6);
        col.set_hexpand(true);
        let head = gtk::Label::new(Some(title));
        head.set_xalign(0.0);
        head.add_css_class("heading");
        col.append(&head);
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        let scroll = gtk::ScrolledWindow::builder().child(&self.view).vexpand(true).hexpand(true).min_content_height(260).build();
        scroll.add_css_class("frame");
        row.append(&scroll);
        let buttons = gtk::Box::new(gtk::Orientation::Vertical, 6);
        buttons.set_valign(gtk::Align::Center);
        for (icon, tip, up) in [("go-up-symbolic", "Move up (higher priority)", true), ("go-down-symbolic", "Move down (lower priority)", false)] {
            let b = gtk::Button::from_icon_name(icon);
            b.set_tooltip_text(Some(tip));
            let me = self.clone();
            b.connect_clicked(move |_| me.arrange(|items, picked| step(items, picked, up)));
            buttons.append(&b);
        }
        row.append(&buttons);
        col.append(&row);
        col
    }
}

/// Move the items at `picked` (ascending) together to the gap that has `gap` items above it, in the
/// order they have. Returns where they are then.
fn move_to(items: &mut Vec<String>, picked: &[usize], gap: usize) -> Vec<usize> {
    let to = gap - picked.iter().filter(|&&i| i < gap).count();
    let mut moved = Vec::new();
    for &i in picked.iter().rev() {
        moved.push(items.remove(i));
    }
    items.splice(to..to, moved.into_iter().rev());
    (to..to + picked.len()).collect()
}

/// Move each of the items at `picked` (ascending) one place up or down; those at the end stay.
/// Returns where they are then.
fn step(items: &mut [String], picked: &[usize], up: bool) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    // The first to move is the one nearest to that end; one that stays holds up those next to it.
    let picked: Vec<usize> = if up { picked.to_vec() } else { picked.iter().rev().copied().collect() };
    for i in picked {
        let next = if up { i.checked_sub(1) } else { Some(i + 1).filter(|&to| to < items.len()) };
        let to = next.filter(|to| !out.contains(to)).unwrap_or(i);
        items.swap(i, to);
        out.push(to);
    }
    out.sort();
    out
}

/// The tab, and the choices in it.
pub struct Tab {
    pub root: gtk::Box,
    ask: gtk::CheckButton,
    all: gtk::CheckButton,
    lossy: gtk::CheckButton,
    both: gtk::CheckButton,
    multi: Rc<Ranking>,
    stereo: Rc<Ranking>,
}

impl Tab {
    pub fn new() -> Self {
        let p = isoformat::prefs();
        let known = isoformat::known();
        let multi = Ranking::new(isoformat::ordered(&p.multi, &known, true));
        let stereo = Ranking::new(isoformat::ordered(&p.stereo, &known, false));

        let root = super::settings::page(10);
        let about = gtk::Label::new(Some(
            "Which version of an SACD, DVD or Blu-ray disc is loaded when it is added to a playlist: the format \
             highest in the list that the disc has. Discs already in a playlist stay as they are. Drag formats, or \
             select them and use the arrows, to change the order. Ctrl or Shift and a click select several.",
        ));
        about.set_wrap(true);
        about.set_xalign(0.0);
        about.set_max_width_chars(110);
        root.append(&about);
        let ask = gtk::CheckButton::with_label("Ask which versions to add");
        ask.set_active(isoformat::ask());
        ask.set_tooltip_text(Some(
            "Ticked: a disc with more than one version (stereo, 5.1, 7.1...) shows them all when it is added, to choose from. \
             The choices below are ticked to begin with. Unticked: they are added without asking.",
        ));
        root.append(&ask);
        let all = gtk::CheckButton::with_label("Load all tracks");
        all.set_active(p.all);
        all.set_tooltip_text(Some("Ticked: a disc added to a playlist lists every version on it (every SACD area, DVD-Audio title, and DVD-Video or Blu-ray audio stream), and the lists below are not used."));
        root.append(&all);
        let lossy = gtk::CheckButton::with_label("Including Lossy Tracks");
        lossy.set_active(p.lossy);
        lossy.set_visible(p.all);
        lossy.set_margin_start(24);
        lossy.set_tooltip_text(Some(
            "Ticked: the lossy copies (Dolby Digital, DTS) that a Blu-ray has of its lossless sound are listed too. \
             Unticked: they are left out. Discs whose sound is only lossy are listed either way.",
        ));
        root.append(&lossy);
        let both = gtk::CheckButton::with_label("Multi-channel and Stereo?");
        both.set_active(p.both);
        both.set_tooltip_text(Some(
            "Ticked: load the top multi-channel format and the top stereo format. Unticked: only the top multi-channel \
             format (a disc with no multi-channel version still gets its stereo one).",
        ));
        root.append(&both);
        let lists = gtk::Box::new(gtk::Orientation::Horizontal, 18);
        lists.set_homogeneous(true);
        lists.set_vexpand(true);
        lists.append(&multi.panel("Multi-channel"));
        let stereo_panel = stereo.panel("Stereo");
        stereo_panel.set_visible(p.both);
        lists.append(&stereo_panel);
        root.append(&lists);
        let reset = gtk::Button::with_label("Default order");
        reset.set_halign(gtk::Align::Start);
        reset.set_tooltip_text(Some(
            "Put both lists in barfoo's own order: 192 kHz first, then 24-bit above 16-bit, more channels, higher rates, \
             PCM before other codecs of the same format, and lossy formats last.",
        ));
        {
            let (multi, stereo) = (multi.clone(), stereo.clone());
            reset.connect_clicked(move |_| {
                multi.reset();
                stereo.reset();
            });
        }
        root.append(&reset);
        {
            let sp = stereo_panel.clone();
            both.connect_toggled(move |b| sp.set_visible(b.is_active()));
        }
        // With every version loaded the choices below don't apply: shown greyed out.
        let follow = {
            let (ask, lossy, both, lists, reset) = (ask.clone(), lossy.clone(), both.clone(), lists.clone(), reset.clone());
            move |on: bool| {
                ask.set_sensitive(!on);
                lossy.set_visible(on);
                both.set_sensitive(!on);
                lists.set_sensitive(!on);
                reset.set_sensitive(!on);
            }
        };
        follow(p.all);
        all.connect_toggled(move |a| follow(a.is_active()));
        Tab { root, ask, all, lossy, both, multi, stereo }
    }

    /// Keep the choices, for discs added from now on.
    pub fn save(&self, _ui: &Ui) {
        isoformat::save_ask(self.ask.is_active());
        isoformat::save(Prefs {
            all: self.all.is_active(),
            lossy: self.lossy.is_active(),
            both: self.both.is_active(),
            multi: self.multi.items.borrow().clone(),
            stereo: self.stereo.items.borrow().clone(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(change: impl FnOnce(&mut Vec<String>) -> Vec<usize>) -> (String, Vec<usize>) {
        let mut items: Vec<String> = "abcdef".chars().map(String::from).collect();
        let picked = change(&mut items);
        (items.concat(), picked)
    }

    #[test]
    fn several_move_together() {
        assert_eq!(after(|l| move_to(l, &[1, 3], 0)), ("bdacef".into(), vec![0, 1]));
        assert_eq!(after(|l| move_to(l, &[1, 3], 6)), ("acefbd".into(), vec![4, 5]));
        assert_eq!(after(|l| move_to(l, &[0, 4], 3)), ("bcaedf".into(), vec![2, 3]));
        assert_eq!(after(|l| move_to(l, &[2], 2)), ("abcdef".into(), vec![2]));
        assert_eq!(after(|l| move_to(l, &[2], 3)), ("abcdef".into(), vec![2]));
        assert_eq!(after(|l| step(l, &[1, 2, 4], true)), ("bcaedf".into(), vec![0, 1, 3]));
        assert_eq!(after(|l| step(l, &[0, 1, 3], true)), ("abdcef".into(), vec![0, 1, 2]));
        assert_eq!(after(|l| step(l, &[1, 4, 5], false)), ("acbdef".into(), vec![2, 4, 5]));
        assert_eq!(after(|l| step(l, &[], true)), ("abcdef".into(), vec![]));
    }
}
