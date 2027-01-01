//! How the workers talk to the window.

use std::sync::mpsc;

use easyscribe_core::diarizer::{SpeakerNaming, SpeakerPreview};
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

/// The worker-side half of the embedded naming panel.
impl SpeakerNaming for Outbox {
    fn ask(&self, preview: &mut SpeakerPreview) -> easyscribe_core::Result<()> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(Event::AskNames(preview.clone(), reply_tx));
        // The window answers, or drops `reply_tx` when it will not.
        match reply_rx.recv() {
            Ok(NamingReply::Save(map)) => {
                preview.speaker_map = map;
                Ok(())
            }
            Ok(NamingReply::Skip) => Ok(()),
            Ok(NamingReply::Cancel) | Err(_) => Err(Error::Cancelled),
        }
    }
}
