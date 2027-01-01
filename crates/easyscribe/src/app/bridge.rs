//! How the workers talk to the window.

use std::sync::mpsc;

use easyscribe_core::diarizer::{Speaker, SpeakerNaming};
use easyscribe_core::{Error, Reporter};

use super::*;

/// A worker's way to the window: every event wakes it.
#[derive(Clone)]
pub struct Outbox {
    tx: Sender<Event>,
    waker: Option<Waker>,
}

impl Outbox {
    pub fn new(tx: Sender<Event>, waker: Option<Waker>) -> Self {
        Self { tx, waker }
    }

    pub fn send(&self, event: Event) {
        // This fails only when the window has closed: nobody is left to tell.
        let _ = self.tx.send(event);
        if let Some(waker) = &self.waker {
            waker();
        }
    }
}

impl Reporter for Outbox {
    fn status(&self, status: Status) {
        self.send(Event::Status(status));
    }

    fn progress(&self, fraction: f64) {
        self.send(Event::Progress(fraction));
    }

    fn log(&self, line: &str) {
        // The time it happened, not the time the window drew it.
        let line = if line.is_empty() || line.starts_with('─') {
            line.to_owned()
        } else {
            format!("{}  {line}", chrono::Local::now().format("%H:%M:%S"))
        };
        self.send(Event::Log(line));
    }
}

impl SpeakerNaming for Outbox {
    fn ask(&self, speakers: Vec<Speaker>) -> easyscribe_core::Result<HashMap<String, String>> {
        let (reply, names) = mpsc::sync_channel(1);
        self.send(Event::AskNames(speakers, reply));
        // The window drops `reply` when the job is stopped.
        names.recv().map_err(|_| Error::Cancelled)
    }
}
