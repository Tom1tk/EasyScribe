//! What happens when a job ends, and what the result screens offer.

use std::path::{Path, PathBuf};

use easyscribe_core::diarizer;
use easyscribe_core::{audio, outputs, rename, transcriber};
use rune::TextEdit;

use super::*;
use crate::workers::{BatchEnd, FindEnd, RecordEnd};

pub const NOT_READABLE: &str = "The file may be damaged or have no sound. Open the log to see why.";

impl AppState {
    /// What the window shows. The middle, the bottom bar and the tabs all follow it.
    pub fn phase(&self) -> Phase {
        if self.naming.is_some() {
            return Phase::Naming;
        }
        match (self.ui, &self.activity) {
            (UiState::Running, _) => Phase::Working,
            (UiState::Recording, _) => Phase::Recording,
            (UiState::Idle, None) => Phase::SetUp,
            (UiState::Idle, Some(activity)) => Phase::Finished(activity.outcome),
        }
    }

    /// The files the user chose, when they are what the current job is about.
    pub fn shows_file_rows(&self) -> bool {
        self.job == Job::Files && self.files.len() > 1
    }

    pub fn count(&self, state: FileState) -> usize {
        self.files.iter().filter(|f| f.state == state).count()
    }

    fn recording_exists(&self) -> bool {
        self.last_recording.as_ref().is_some_and(|p| p.is_file())
    }

    /// "Try again" has something to do. A missing program file cannot be retried.
    pub fn can_retry(&self) -> bool {
        match self.phase() {
            Phase::Finished(Outcome::Partial | Outcome::Stopped | Outcome::Failed) => {
                matches!(self.job, Job::Files | Job::Record) || self.recording_exists()
            }
            _ => false,
        }
    }

    pub fn retry(&mut self) {
        if !self.can_retry() {
            return;
        }
        match self.job {
            Job::Files => self.start(),
            Job::Record => self.toggle_recording(),
            Job::FindSpeakers => self.start_find_speakers(),
            Job::BestQuality => self.start_best_quality(),
        }
    }

    /// A finished live recording can still get the slower, better transcript.
    pub fn offers_best_quality(&self) -> bool {
        self.job == Job::Record && self.phase() == Phase::Finished(Outcome::Done)
    }

    fn end_job(&mut self, title: &str, tone: Tone, outcome: Outcome) -> &mut Activity {
        self.changed_at = Instant::now();
        self.ui = UiState::Idle;
        self.cancel = None;
        self.rename_visible = false;
        self.find_card = None;
        self.activity.insert(Activity {
            title: title.into(),
            tone,
            outcome,
            ..Activity::default()
        })
    }

    pub(super) fn finish_batch(&mut self, done: workers::BatchDone) {
        let (saved, failed) = if self.job == Job::Files {
            // Counted over every file, so a second try adds to the first.
            let saved = self.files.iter().filter(|f| f.state == FileState::Done);
            (
                saved
                    .filter_map(|f| self.outputs.get(&f.path).cloned())
                    .collect(),
                self.count(FileState::Failed),
            )
        } else {
            (done.saved, done.failed.len())
        };
        if let Some(segments) = done.recording_segments {
            self.last_segments = segments;
        }
        if self.job == Job::Files || !saved.is_empty() {
            // A failed best-quality run leaves the live transcript in place.
            self.last_transcript = (saved.len() == 1).then(|| saved[0].clone());
        }
        if let Some(folder) = saved.last().and_then(|p| p.parent()) {
            self.last_output_folder = Some(folder.to_path_buf());
        }

        let transcripts = outputs::plural(saved.len(), "transcript");
        match done.end {
            BatchEnd::Fatal(error) => {
                let activity = self.end_job(
                    "EasyScribe could not continue",
                    Tone::Crimson,
                    Outcome::Fatal,
                );
                activity.detail =
                    "A program file is missing. Please download EasyScribe again.".into();
                activity.message = Some((error, MessageKind::Error));
            }
            BatchEnd::Stopped => {
                self.end_job("Stopped", Tone::Muted, Outcome::Stopped)
                    .detail = if saved.is_empty() {
                    "No transcript was saved.".into()
                } else {
                    format!("{transcripts} saved before you stopped.")
                };
            }
            BatchEnd::Finished if saved.is_empty() => {
                let rows = self.shows_file_rows();
                let activity = self.end_job("Transcription failed", Tone::Crimson, Outcome::Failed);
                if !rows {
                    activity.message = Some((NOT_READABLE.into(), MessageKind::Error));
                }
            }
            BatchEnd::Finished if failed > 0 => {
                self.end_job(
                    &format!("{transcripts} ready, {failed} failed"),
                    Tone::Ink,
                    Outcome::Partial,
                )
                .detail = saved_in(&saved);
            }
            BatchEnd::Finished => {
                let title = if saved.len() == 1 {
                    "Transcript ready".into()
                } else {
                    format!("{transcripts} ready")
                };
                self.end_job(&title, Tone::Green, Outcome::Done).detail = saved_in(&saved);
                if self.job == Job::BestQuality {
                    self.offer_find_speakers();
                }
            }
        }
        self.prepare_rename();
    }

    pub(super) fn finish_recording(&mut self, end: RecordEnd) {
        self.record_capturing = false;
        self.record_paused = false;
        if let Some(pause) = self.record_pause.take() {
            pause.resume();
        }
        self.level = 0.0;
        self.live_open.clear();

        let (audio, transcript, transcript_error) = match end {
            RecordEnd::Saved {
                audio,
                transcript,
                transcript_error,
            } => (audio, transcript, transcript_error),
            RecordEnd::Cancelled => {
                self.end_job("Recording cancelled", Tone::Muted, Outcome::Stopped)
                    .detail = "Nothing was saved.".into();
                return;
            }
            RecordEnd::Failed { error } => {
                self.end_job("Could not record", Tone::Crimson, Outcome::Failed)
                    .message = Some((error, MessageKind::Error));
                return;
            }
        };

        self.last_output_folder = audio.parent().map(Path::to_path_buf);
        self.last_recording = Some(audio);
        self.last_transcript = transcript;
        if self.record_mode == RecordMode::Best {
            // The recording result is not shown: run the accurate pipeline now.
            self.ui = UiState::Idle;
            self.start_best_quality();
            return;
        }

        let folder = self.folder_text();
        let live = self.last_transcript.is_some();
        let activity = self.end_job("Recording saved", Tone::Green, Outcome::Done);
        activity.detail = if live {
            format!("The audio and the live transcript are in {folder}")
        } else {
            format!("No speech was heard, so there is no live transcript. The audio is in {folder}")
        };
        activity.message = transcript_error.map(|error| (error, MessageKind::Error));
        self.prepare_rename();
    }

    fn folder_text(&self) -> String {
        let folder = self.last_output_folder.as_deref().unwrap_or(Path::new(""));
        outputs::shorten(&folder.display().to_string(), 90)
    }

    pub(super) fn finish_find(&mut self, end: FindEnd, took: f64) {
        match end {
            FindEnd::Saved(output) => {
                let name = outputs::shorten(&file_name(&output), 70);
                self.last_output_folder = output.parent().map(Path::to_path_buf);
                self.last_transcript = Some(output);
                let activity = self.end_job("Speakers added", Tone::Green, Outcome::Done);
                activity.detail = format!("{name} · took {}", outputs::fmt_took(took));
                activity.message = Some((
                    "The first transcript without names is kept too.".into(),
                    MessageKind::Info,
                ));
            }
            FindEnd::Cancelled => {
                self.end_job("Stopped", Tone::Muted, Outcome::Stopped)
                    .detail = "No names were added. Your transcript is unchanged.".into();
            }
            FindEnd::Failed(error) => {
                let activity = self.end_job(
                    "Could not find the speakers",
                    Tone::Crimson,
                    Outcome::Failed,
                );
                activity.detail = "Your transcript is unchanged.".into();
                activity.message = Some((
                    format!("{error}\nOpen the log to see why."),
                    MessageKind::Error,
                ));
            }
        }
        self.prepare_rename();
    }

    pub fn prepare_rename(&mut self) {
        self.rename_visible = false;
        self.rename_targets.clear();
        let recording = self
            .last_recording
            .clone()
            .filter(|_| self.job != Job::Files)
            .map(|audio| (rename::recording_set(&audio), audio))
            .filter(|(targets, _)| !targets.is_empty());
        let (targets, named, note) = if let Some((targets, audio)) = recording {
            let note = if targets.len() > 1 {
                "Renames the recording and its transcripts together."
            } else {
                "Renames the recording."
            };
            (targets, audio, note)
        } else if let Some(transcript) = self.last_transcript.clone().filter(|p| p.exists()) {
            (
                vec![transcript.clone()],
                transcript,
                "Renames the transcript. Your original file is not changed.",
            )
        } else {
            return;
        };
        let stem = named
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        self.rename_edit = TextEdit::new(stem.clone());
        self.rename_old_stem = stem;
        self.rename_note = note.into();
        self.rename_note_tone = Tone::Muted;
        self.rename_targets = targets;
        self.rename_visible = true;
    }

    pub fn commit_rename(&mut self) {
        if !self.idle() || self.rename_targets.is_empty() {
            return;
        }
        let name = self.rename_edit.text.trim().to_owned();
        let problem = rename::check_name(&name);
        if !problem.is_empty() {
            self.rename_note = problem.into();
            self.rename_note_tone = Tone::Crimson;
            return;
        }
        match rename::rename_all(&self.rename_targets, &self.rename_old_stem, &name) {
            Ok(map) => {
                let known = self
                    .last_recording
                    .iter_mut()
                    .chain(&mut self.last_transcript)
                    .chain(self.outputs.values_mut());
                for path in known {
                    if let Some(new) = map.get(path) {
                        *path = new.clone();
                    }
                }
                self.push_log(format!(
                    "[Rename] {} -> {name} ({} files)",
                    self.rename_old_stem,
                    map.len()
                ));
                self.rename_note = format!("✓ Renamed to {name}");
                self.rename_note_tone = Tone::Green;
                self.rename_old_stem = name;
                self.rename_targets = map.values().cloned().collect();
                self.rename_targets.sort();
            }
            Err(rename::RenameError::Exists(file)) => {
                self.rename_note = format!(
                    "\"{file}\" already exists in that folder. Please choose another name."
                );
                self.rename_note_tone = Tone::Crimson;
            }
            Err(rename::RenameError::Invalid(_)) | Err(rename::RenameError::Io(_)) => {
                self.rename_note = "Could not rename. If the file is open in another program, close it and try again.".into();
                self.rename_note_tone = Tone::Crimson;
            }
        }
    }

    pub fn offer_find_speakers(&mut self) {
        self.find_card = self.find_speakers_estimate();
    }

    fn find_speakers_estimate(&self) -> Option<FindCard> {
        let transcript = self.last_transcript.as_ref()?;
        if !self.diarization_available || self.last_segments.is_empty() || !transcript.exists() {
            return None;
        }
        let duration = audio::wav_duration(self.last_recording.as_ref()?).ok()?;
        let speech = transcriber::transcript_speech_seconds(&self.last_segments).min(duration);
        let estimate = outputs::capitalize_first(&diarizer::fmt_estimate(
            diarizer::estimate_seconds(&self.paths, duration, Some(speech)),
        ));
        let basis = format!(
            "Based on {} of audio, with {} of speech. You can keep using your computer and stop at any time.",
            outputs::fmt_minutes(duration),
            outputs::fmt_minutes(speech)
        );
        Some(FindCard { estimate, basis })
    }

    pub fn open_transcript(&mut self) {
        match self.last_transcript.clone() {
            Some(path) => self.open_file(&path),
            None => self.open_folder(),
        }
    }

    /// Open a transcript, or its folder when the file was moved.
    pub fn open_file(&mut self, path: &Path) {
        if path.exists() {
            open_or_explain(path);
        } else {
            self.open_folder();
        }
    }

    pub fn open_folder(&mut self) {
        let folder = self
            .last_output_folder
            .clone()
            .or_else(|| self.output_folder.clone())
            .unwrap_or_else(|| self.effective_recordings_dir());
        if folder.exists() {
            open_or_explain(&folder);
        } else {
            dialogs::info("No folder yet", "There is no folder to open yet.");
        }
    }

    pub fn open_logs_folder(&mut self) {
        open_or_explain(&self.paths.logs_dir);
    }
}

fn open_or_explain(path: &Path) {
    if let Err(error) = crate::platform::open_path(path) {
        dialogs::error(
            "Could not open",
            &format!("Could not open:\n{}\n\n{error}", path.display()),
        );
    }
}

/// Where the transcripts are: one folder, or beside each of the recordings.
fn saved_in(saved: &[PathBuf]) -> String {
    let folder = saved[0].parent();
    if saved.iter().any(|p| p.parent() != folder) {
        return "Saved next to each recording".into();
    }
    let folder = folder.unwrap_or(Path::new("")).display().to_string();
    format!("Saved in {}", outputs::shorten(&folder, 90))
}
