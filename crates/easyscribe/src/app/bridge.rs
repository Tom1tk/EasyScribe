//! How the workers talk to the window.

use std::sync::mpsc;
use std::time::Duration;

use easyscribe_core::diarizer::{SpeakerNaming, SpeakerPreview};
use easyscribe_core::{Error, Reporter};

use super::*;

/// Reports worker progress back to the UI thread.
pub struct UiReporter {
    pub tx: Sender<Event>,
    pub waker: Option<Waker>,
}

impl UiReporter {
    fn wake(&self) {
        if let Some(waker) = &self.waker {
            waker();
        }
    }
}

impl Reporter for UiReporter {
    fn status(&self, status: Status) {
        let _ = self.tx.send(Event::Status(status));
        self.wake();
    }

    fn progress(&self, fraction: f64) {
        let _ = self.tx.send(Event::Progress(fraction));
        self.wake();
    }

    fn log(&self, line: &str) {
        // The time it happened, not the time the window drew it.
        let line = if line.is_empty() || line.starts_with('─') {
            line.to_owned()
        } else {
            format!("{}  {line}", chrono::Local::now().format("%H:%M:%S"))
        };
        let _ = self.tx.send(Event::Log(line));
        self.wake();
    }
}

/// The worker-side half of the embedded naming panel.
pub struct UiNaming {
    pub tx: Sender<Event>,
    pub waker: Option<Waker>,
    pub cancel: CancelToken,
}

impl SpeakerNaming for UiNaming {
    fn ask(&self, preview: &mut SpeakerPreview) -> easyscribe_core::Result<()> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if self
            .tx
            .send(Event::AskNames(preview.clone(), reply_tx))
            .is_err()
        {
            return Err(Error::Cancelled);
        }
        if let Some(waker) = &self.waker {
            waker();
        }
        loop {
            match reply_rx.recv_timeout(Duration::from_millis(200)) {
                Ok(NamingReply::Save(map)) => {
                    preview.speaker_map = map;
                    return Ok(());
                }
                Ok(NamingReply::Skip) => return Ok(()),
                Ok(NamingReply::Cancel) => return Err(Error::Cancelled),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if self.cancel.is_cancelled() {
                        return Err(Error::Cancelled);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Error::Cancelled),
            }
        }
    }
}
