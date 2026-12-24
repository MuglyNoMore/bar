//! The toolbar's volume per channel: a speaker button whose panel holds one slider for each
//! channel of the track playing (two for stereo, six for 5.1...), in dB. Every slider at 0 dB
//! leaves the samples as they are, so playback stays bit-perfect until one is moved. The trims
//! belong to the speaker positions, not to the track, and are kept between runs.
//!
//! They apply to local PCM output (HDMI and System). A bitstream sent to an amplifier, or a
//! DLNA renderer or phone that plays the file itself, can't be changed, and the button says so.

use crate::engine::Cmd;
use gtk::prelude::*;
use gtk4 as gtk;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::mpsc::Sender;

/// Settings key the trims are kept under: "id=dB;id=dB", only channels not at 0 dB.
pub const SETTING: &str = "channels.gain";

/// The slider's range in dB: cut a loud speaker, or lift a quiet one a little.
const MIN: f64 = -30.0;
const MAX: f64 = 6.0;

/// A speaker position's name (FFmpeg's channel ids), or "Channel n" when the layout isn't known.
pub fn channel_name(id: i32) -> String {
    match id {
        0 => "Front left",
        1 => "Front right",
        2 => "Center",
        3 => "LFE (subwoofer)",
        4 => "Back left",
        5 => "Back right",
        6 => "Front left of center",
        7 => "Front right of center",
        8 => "Back center",
        9 => "Side left",
        10 => "Side right",
        11 => "Top center",
        12 => "Top front left",
        13 => "Top front center",
        14 => "Top front right",
        15 => "Top back left",
        16 => "Top back center",
        17 => "Top back right",
        i if i >= 1000 => return format!("Channel {}", i - 999),
        i => return format!("Channel ({i})"),
    }
    .to_string()
}

fn parse(text: &str) -> BTreeMap<i32, f64> {
    let mut out = BTreeMap::new();
    for part in text.split(';') {
        let Some((id, db)) = part.split_once('=') else { continue };
        let (Ok(id), Ok(db)) = (id.trim().parse::<i32>(), db.trim().parse::<f64>()) else { continue };
        if db != 0.0 && db.is_finite() {
            out.insert(id, db.clamp(MIN, MAX));
        }
    }
    out
}

fn format(trims: &BTreeMap<i32, f64>) -> String {
    trims.iter().map(|(id, db)| format!("{id}={db}")).collect::<Vec<_>>().join(";")
}

pub struct Channels {
    pub button: gtk::MenuButton,
    body: gtk::Box,
    tx: Sender<Cmd>,
    /// Trim in dB per channel id; channels at 0 dB have no entry.
    trims: Rc<RefCell<BTreeMap<i32, f64>>>,
    /// The channels the sliders are for now.
    shown: RefCell<Vec<i32>>,
    scales: Rc<RefCell<Vec<gtk::Scale>>>,
}

impl Channels {
    pub fn new(tx: Sender<Cmd>, saved: &str) -> Rc<Self> {
        let button = gtk::MenuButton::new();
        button.set_icon_name("audio-speakers-symbolic");
        button.set_has_frame(false);
        button.set_valign(gtk::Align::Center);
        let body = gtk::Box::new(gtk::Orientation::Vertical, 6);
        body.set_margin_top(10);
        body.set_margin_bottom(10);
        body.set_margin_start(12);
        body.set_margin_end(12);
        let popover = gtk::Popover::new();
        popover.set_child(Some(&body));
        button.set_popover(Some(&popover));
        let c = Rc::new(Channels {
            button,
            body,
            tx,
            trims: Rc::new(RefCell::new(parse(saved))),
            shown: RefCell::default(),
            scales: Rc::default(),
        });
        c.show(Vec::new());
        c
    }

    /// The trims kept from last time, to hand to the player at start.
    pub fn initial(&self) -> Vec<(i32, f64)> {
        self.trims.borrow().iter().map(|(a, b)| (*a, *b)).collect()
    }

    /// The trims as kept in the settings.
    pub fn saved(&self) -> String {
        format(&self.trims.borrow())
    }

    /// Whether the chosen output plays PCM that can be trimmed.
    pub fn set_available(&self, on: bool) {
        self.button.set_sensitive(on);
        if !on {
            self.button.set_tooltip_text(Some("Volume per channel (not available: this output plays the file itself)"));
        }
    }

    fn clear(&self) {
        while let Some(c) = self.body.first_child() {
            self.body.remove(&c);
        }
        self.scales.borrow_mut().clear();
        self.shown.borrow_mut().clear();
    }

    fn message(&self, text: &str) {
        self.clear();
        let l = gtk::Label::new(Some(text));
        l.set_wrap(true);
        l.set_max_width_chars(40);
        l.set_xalign(0.0);
        self.body.append(&l);
    }

    /// The channels of the track that started (with the trims the player holds for them), or none
    /// when nothing can be trimmed.
    pub fn show(&self, list: Vec<(i32, f64)>) {
        let ids: Vec<i32> = list.iter().map(|(id, _)| *id).collect();
        if ids.is_empty() {
            self.message("Start a track to see its channels. Streams that are sent to the device untouched (a bitstream) can't be adjusted.");
            self.button.set_tooltip_text(Some("Volume per channel"));
            return;
        }
        if *self.shown.borrow() == ids {
            return;
        }
        self.clear();
        self.button.set_tooltip_text(Some(&format!("Volume per channel ({} channels)", ids.len())));
        let title = gtk::Label::new(Some(&format!("Volume per channel: {} channel{}", ids.len(), if ids.len() == 1 { "" } else { "s" })));
        title.set_xalign(0.0);
        title.add_css_class("heading");
        self.body.append(&title);
        let grid = gtk::Grid::new();
        grid.set_row_spacing(6);
        grid.set_column_spacing(10);
        for (row, (id, db)) in list.into_iter().enumerate() {
            let name = gtk::Label::new(Some(&channel_name(id)));
            name.set_xalign(0.0);
            let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, MIN, MAX, 0.5);
            scale.set_width_request(260);
            scale.set_hexpand(true);
            scale.set_digits(1);
            scale.set_draw_value(true);
            scale.set_value_pos(gtk::PositionType::Right);
            scale.set_format_value_func(|_, v| if v.abs() < 0.05 { "0 dB".to_string() } else { format!("{v:+.1} dB") });
            scale.add_mark(0.0, gtk::PositionType::Bottom, None);
            scale.set_tooltip_text(Some("Double-click to go back to 0 dB"));
            scale.set_value(db);
            {
                let (tx, trims) = (self.tx.clone(), self.trims.clone());
                scale.connect_value_changed(move |s| {
                    let db = (s.value() * 2.0).round() / 2.0;
                    if db == 0.0 {
                        trims.borrow_mut().remove(&id);
                    } else {
                        trims.borrow_mut().insert(id, db);
                    }
                    let _ = tx.send(Cmd::ChannelGain(vec![(id, db)]));
                });
            }
            {
                let weak = scale.downgrade();
                let click = gtk::GestureClick::new();
                click.connect_pressed(move |g, n, _, _| {
                    if n == 2 {
                        if let Some(s) = weak.upgrade() {
                            s.set_value(0.0);
                        }
                        g.set_state(gtk::EventSequenceState::Claimed);
                    }
                });
                scale.add_controller(click);
            }
            grid.attach(&name, 0, row as i32, 1, 1);
            grid.attach(&scale, 1, row as i32, 1, 1);
            self.scales.borrow_mut().push(scale);
        }
        self.body.append(&grid);
        let reset = gtk::Button::with_label("Reset all to 0 dB");
        reset.set_halign(gtk::Align::End);
        {
            let scales = self.scales.clone();
            reset.connect_clicked(move |_| scales.borrow().iter().for_each(|s| s.set_value(0.0)));
        }
        self.body.append(&reset);
        *self.shown.borrow_mut() = ids;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_round_trip() {
        let t = parse("0=-3;1=-3.5;3=2;4=0;x=1;5=abc;9=-99");
        assert_eq!(t.get(&0), Some(&-3.0));
        assert_eq!(t.get(&1), Some(&-3.5));
        assert_eq!(t.get(&3), Some(&2.0));
        // 0 dB is no trim, junk is skipped, the range is kept.
        assert_eq!((t.get(&4), t.get(&5), t.get(&9)), (None, None, Some(&-30.0)));
        assert_eq!(parse(&format(&t)), t);
    }

    #[test]
    fn names() {
        assert_eq!((channel_name(0).as_str(), channel_name(3).as_str(), channel_name(1002).as_str()), ("Front left", "LFE (subwoofer)", "Channel 3"));
    }
}
