//! The running format test (profile.rs), shared by everyone who shows it: the Settings window and
//! the companion app see the same question, and either can answer. The test goes on when the
//! window is closed or the phone sleeps, and waits at a question until someone answers it.
#![cfg_attr(not(feature = "gui"), allow(dead_code))]

use crate::profile::{self, Answer, Options, Step, Verdict};
use serde_json::{json, Value};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    /// No test since barfoo started.
    #[default]
    Idle,
    /// Looking for the renderer.
    Finding,
    /// Going through the music for its formats.
    Survey,
    Playing,
    /// Waiting for `answer`.
    Asking,
    /// Told to stop, and not there yet.
    Stopping,
    /// Over: `View::summary` says how it went.
    Ended,
}

impl Stage {
    pub fn key(self) -> &'static str {
        match self {
            Stage::Idle => "idle",
            Stage::Finding => "finding",
            Stage::Survey => "survey",
            Stage::Playing => "playing",
            Stage::Asking => "asking",
            Stage::Stopping => "stopping",
            Stage::Ended => "ended",
        }
    }

    pub fn running(self) -> bool {
        !matches!(self, Stage::Idle | Stage::Ended)
    }
}

/// What there is to show.
#[derive(Clone, Debug, Default)]
pub struct View {
    pub stage: Stage,
    pub device: String,
    /// Tracks looked at so far.
    pub surveyed: usize,
    /// Format number (0: the first check) out of `total`.
    pub n: usize,
    pub total: usize,
    pub label: String,
    pub sending: String,
    /// Why this is tried, when that needs saying.
    pub note: String,
    /// Name of the file playing.
    pub file: String,
    /// Number of the question. An answer names it, so that a late or doubled one can't be taken
    /// for the answer to the next.
    pub question: u64,
    /// In the order they were found.
    pub results: Vec<(String, Verdict)>,
    pub summary: String,
}

impl View {
    fn apply(&mut self, step: Step) {
        // A test told to stop may still have something to say first.
        let stage = match step {
            Step::Survey(n) => {
                self.surveyed = n;
                Stage::Survey
            }
            Step::Start(device, n) => {
                (self.device, self.total) = (device, n);
                self.stage
            }
            Step::Testing { n, label, sending, track, note } => {
                let name = std::path::Path::new(&track).file_name().map(|f| f.to_string_lossy().into_owned());
                (self.n, self.label, self.sending, self.file, self.note) = (n, label, sending, name.unwrap_or(track), note);
                Stage::Playing
            }
            Step::Ask => {
                self.question += 1;
                Stage::Asking
            }
            Step::Result(label, found) => {
                self.results.push((label, found.verdict));
                self.stage
            }
            Step::Done(s) | Step::Failed(s) => {
                self.summary = s;
                Stage::Ended
            }
        };
        if self.stage != Stage::Stopping || stage == Stage::Ended {
            self.stage = stage;
        }
    }

    pub fn json(&self) -> Value {
        json!({
            "stage": self.stage.key(), "running": self.stage.running(), "device": self.device, "surveyed": self.surveyed,
            "n": self.n, "total": self.total, "label": self.label, "sending": self.sending, "note": self.note, "file": self.file,
            "question": self.question, "summary": self.summary,
            "results": self.results.iter().map(|(l, v)| json!({ "label": l, "result": v.key() })).collect::<Vec<_>>(),
        })
    }
}

struct Session {
    view: View,
    answers: Option<Sender<Answer>>,
}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Session) -> T) -> T {
    f(SESSION.lock().unwrap().get_or_insert_with(|| Session { view: View::default(), answers: None }))
}

pub fn view() -> View {
    with(|s| s.view.clone())
}

pub fn running() -> bool {
    with(|s| s.view.stage.running())
}

/// Start a test in the background, unless one is running.
pub fn start(options: Options) -> Result<(), String> {
    let (tx, steps) = channel();
    let (answers, waiting) = channel();
    let device = options.device.as_ref().map(|d| d.label()).unwrap_or_default();
    with(|s| {
        if s.view.stage.running() {
            return Err("a format test is already running".to_string());
        }
        // Question numbers carry on, so an answer to the last test can't fit this one.
        s.view = View { stage: Stage::Finding, device, question: s.view.question, ..Default::default() };
        s.answers = Some(answers);
        Ok(())
    })?;
    std::thread::spawn(move || profile::run(options, tx, waiting));
    std::thread::spawn(move || listen(steps));
    Ok(())
}

/// Show what a test tells, up to its last step. That is noticed under the lock under which it is applied, as another test may
/// begin right after it.
fn listen(steps: Receiver<Step>) {
    let apply = |step| {
        with(|s| {
            s.view.apply(step);
            let over = !s.view.stage.running();
            if over {
                s.answers = None;
            }
            over
        })
    };
    if !steps.into_iter().any(apply) {
        apply(Step::Failed("the test stopped unexpectedly".into()));
    }
}

/// Answer question number `question`.
pub fn answer(question: u64, a: Answer) -> Result<(), String> {
    with(|s| {
        if s.view.stage != Stage::Asking || s.view.question != question {
            return Err("that question has been answered already".to_string());
        }
        s.view.stage = Stage::Playing;
        s.answers.as_ref().and_then(|t| t.send(a).ok()).ok_or_else(|| "the test has ended".to_string())
    })
}

/// Ask the running test to stop. It keeps what it has found.
pub fn stop() {
    with(|s| {
        if s.view.stage.running() {
            s.view.stage = Stage::Stopping;
            if let Some(t) = &s.answers {
                let _ = t.send(Answer::Stop);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests that use the one session take turns.
    static TURN: Mutex<()> = Mutex::new(());

    fn session(stage: Stage, question: u64) -> std::sync::mpsc::Receiver<Answer> {
        let (tx, rx) = channel();
        with(|s| *s = Session { view: View { stage, question, ..Default::default() }, answers: Some(tx) });
        rx
    }

    /// A test begun right after another has ended isn't touched by what is left of that.
    #[test]
    fn an_old_test_leaves_the_next_alone() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, steps) = channel();
        let _old = session(Stage::Finding, 0);
        let old = std::thread::spawn(move || listen(steps));
        tx.send(Step::Done("Done".into())).unwrap();
        while running() {
            std::thread::yield_now();
        }
        assert!(with(|s| s.answers.is_none()));
        let answers = session(Stage::Finding, 0);
        let _ = tx.send(Step::Survey(3));
        drop(tx);
        old.join().unwrap();
        assert_eq!((view().stage, view().surveyed, view().summary.as_str()), (Stage::Finding, 0, ""));
        stop();
        assert_eq!(answers.try_iter().collect::<Vec<_>>(), [Answer::Stop]);
        with(|s| *s = Session { view: View::default(), answers: None });
    }

    #[test]
    fn a_test_without_a_last_step_has_failed() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, steps) = channel();
        let _answers = session(Stage::Finding, 0);
        tx.send(Step::Survey(3)).unwrap();
        drop(tx);
        listen(steps);
        assert_eq!((view().stage, view().surveyed, view().summary.as_str()), (Stage::Ended, 3, "the test stopped unexpectedly"));
        assert!(with(|s| s.answers.is_none()));
        with(|s| *s = Session { view: View::default(), answers: None });
    }

    #[test]
    fn steps_make_the_view() {
        let mut v = View { stage: Stage::Finding, ..Default::default() };
        v.apply(Step::Survey(12));
        assert_eq!((v.stage, v.surveyed), (Stage::Survey, 12));
        v.apply(Step::Start("Amp".into(), 3));
        v.apply(Step::Testing { n: 1, label: "FLAC".into(), sending: "the original file".into(), track: "/a/b.flac".into(), note: String::new() });
        assert_eq!((v.stage, v.file.as_str(), v.total), (Stage::Playing, "b.flac", 3));
        v.apply(Step::Ask);
        assert_eq!((v.stage, v.question), (Stage::Asking, 1));
        // Stopping lasts until the test says that it has ended.
        v.stage = Stage::Stopping;
        v.apply(Step::Ask);
        assert_eq!(v.stage, Stage::Stopping);
        v.apply(Step::Done("Stopped".into()));
        assert_eq!((v.stage, v.summary.as_str()), (Stage::Ended, "Stopped"));
    }

    #[test]
    fn late_answers_are_refused() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let rx = session(Stage::Asking, 5);
        assert!(answer(4, Answer::Plays).is_err());
        assert!(answer(5, Answer::Silent).is_ok());
        assert!(answer(5, Answer::Plays).is_err());
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [Answer::Silent]);
        with(|s| *s = Session { view: View::default(), answers: None });
    }
}
