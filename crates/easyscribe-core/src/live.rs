//! Live microphone transcription with TinyASR: one thread takes audio from the
//! microphone queue and sends out finished sentences and the words still open.

use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::Duration;

use tinyasr::{Event, Models, Options, Session, Word};

use crate::mic::AudioQueue;
use crate::report::CancelToken;
use crate::{Error, Paths, Result};

const LANGUAGE: &str = "en";

#[derive(Debug, Clone, PartialEq)]
pub enum LiveEvent {
    /// A finished sentence. It never changes.
    Text(String),
    /// The words after the last finished sentence; replaces the previous ones.
    Open(String),
}

pub fn load_models(paths: &Paths) -> Result<Models> {
    for file in [&paths.live_model, &paths.live_vad] {
        if !file.is_file() {
            return Err(Error::ModelNotFound(file.display().to_string()));
        }
    }
    let mut models = Models::load_file(&paths.live_model, &paths.live_vad)
        .map_err(|e| Error::Transcription(format!("Could not load the live words model: {e}")))?;
    models.set_threads(crate::config::num_threads().min(4));
    Ok(models)
}

/// Transcribe `mic_queue` until `cancel`, then finish what is still queued.
/// The queue holds at most a minute of audio, so joining the thread is bounded.
pub fn start(
    models: Models,
    mic_queue: Arc<AudioQueue>,
    cancel: CancelToken,
    events: Sender<LiveEvent>,
) -> Result<std::thread::JoinHandle<()>> {
    Ok(std::thread::Builder::new()
        .name("LiveWords".into())
        .spawn(move || run(&models, &mic_queue, &cancel, &events))?)
}

fn run(models: &Models, queue: &AudioQueue, cancel: &CancelToken, events: &Sender<LiveEvent>) {
    let mut session = match Session::new(models, LANGUAGE, Options::default()) {
        Ok(session) => session,
        Err(e) => {
            log::error!("Live words could not start: {e}");
            return;
        }
    };
    while !cancel.is_cancelled() {
        if let Some(chunk) = queue.pop_timeout(Duration::from_millis(100)) {
            send(session.push(&chunk), events);
        }
    }
    while let Some(chunk) = queue.try_pop() {
        send(session.push(&chunk), events);
    }
    send(session.finish(), events);
}

fn send(changes: Vec<Event>, events: &Sender<LiveEvent>) {
    for change in changes {
        let event = match change {
            Event::Commit(words) => LiveEvent::Text(join(&words)),
            Event::Partial { open, tail } => LiveEvent::Open(join(open.iter().chain(&tail))),
            // Replace needs the paragraph model, which is not loaded.
            Event::Replace(_) | Event::Eou { .. } => continue,
        };
        let _ = events.send(event);
    }
}

fn join<'a>(words: impl IntoIterator<Item = &'a Word>) -> String {
    let mut out = String::new();
    for word in words {
        if !word.join && !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_words_follow_each_other_and_stay_apart_from_finished_text() {
        let word = |text: &str, join| Word {
            text: text.into(),
            start: 0.0,
            end: 0.0,
            join,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        send(
            vec![
                Event::Commit(vec![word("Good", false), word("morning.", false)]),
                Event::Partial {
                    open: vec![word("We", false)],
                    tail: vec![word("start", false), word("ed", true)],
                },
            ],
            &tx,
        );
        assert_eq!(rx.recv().unwrap(), LiveEvent::Text("Good morning.".into()));
        assert_eq!(rx.recv().unwrap(), LiveEvent::Open("We started".into()));
    }
}
