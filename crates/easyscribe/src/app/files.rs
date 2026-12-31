//! Choosing recordings and running the transcription jobs.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use easyscribe_core::outputs;

use super::*;

impl AppState {
    pub fn add_files(&mut self, paths: Vec<PathBuf>) {
        if self.ui != UiState::Idle || self.mode != Mode::Files {
            return;
        }
        let mut skipped: Vec<PathBuf> = Vec::new();
        let mut accepted: Vec<PathBuf> = Vec::new();
        for path in paths {
            if path.is_file() && outputs::is_supported_media(&path) {
                accepted.push(path);
            } else {
                skipped.push(path);
            }
        }
        if !accepted.is_empty() {
            self.start_over();
            let mut existing: HashSet<PathBuf> =
                self.files.iter().map(|f| f.path.clone()).collect();
            for path in accepted {
                if existing.insert(path.clone()) {
                    self.files.push(FileEntry::new(path));
                }
            }
        }
        if skipped.is_empty() {
            if !self.files.is_empty() {
                self.drop_note = None;
            }
        } else {
            let refs: Vec<&Path> = skipped.iter().map(PathBuf::as_path).collect();
            self.drop_note = Some(format!(
                "Skipped {}. EasyScribe reads audio and video files: {}.",
                outputs::names_summary(&refs),
                outputs::supported_extensions_display()
            ));
        }
    }

    pub fn remove_file(&mut self, index: usize) {
        if self.ui != UiState::Idle {
            return;
        }
        if index < self.files.len() {
            self.files.remove(index);
        }
    }

    pub fn clear_files(&mut self) {
        if self.ui != UiState::Idle {
            return;
        }
        self.files.clear();
        self.start_over();
    }

    pub fn choose_files(&mut self) {
        if self.ui != UiState::Idle || self.mode != Mode::Files {
            return;
        }
        let files = dialogs::pick_files();
        if !files.is_empty() {
            self.add_files(files);
        }
    }

    pub fn choose_output_folder(&mut self) {
        if self.ui != UiState::Idle {
            return;
        }
        if let Some(folder) = dialogs::pick_folder("Choose where to save transcripts", None) {
            self.output_folder = Some(folder);
        }
    }

    pub fn start(&mut self) {
        if !self.idle() {
            return;
        }
        self.mic_menu_open = false;
        // Finished files are left alone, so "Try again" only repeats the rest.
        let files: Vec<PathBuf> = self
            .files
            .iter()
            .filter(|f| f.state != FileState::Done)
            .map(|f| f.path.clone())
            .collect();
        let Some(first) = files.first() else {
            return;
        };
        let free_at = self.output_folder.as_deref().or_else(|| first.parent());
        if let Some(free) = free_at.and_then(outputs::free_space)
            && free < easyscribe_core::config::MIN_FREE_DISK_BYTES
        {
            let mb = free / (1024 * 1024);
            let text = format!(
                "Only {mb} MB of disk space is free.\nTranscription may fail. Continue anyway?"
            );
            if !dialogs::confirm("Low disk space", &text) {
                return;
            }
        }
        let request = workers::BatchRequest {
            taken: self
                .outputs
                .iter()
                .filter(|(input, _)| !files.contains(input))
                .map(|(_, output)| output.clone())
                .collect(),
            files,
            output_folder: self.output_folder.clone(),
            timestamps: self.timestamps,
            diarize: self.name_speakers && self.diarization_available,
            best_quality: false,
        };
        self.start_batch(Job::Files, request);
    }

    fn start_batch(&mut self, job: Job, request: workers::BatchRequest) {
        if !self.idle() {
            return;
        }
        for file in &mut self.files {
            if request.files.contains(&file.path) {
                file.state = FileState::Waiting;
            }
        }
        let cancel = self.begin(job, UiState::Running, Status::ExtractingAudio);
        workers::spawn_batch(
            self.paths.clone(),
            request,
            cancel,
            self.tx.clone(),
            self.waker.clone(),
        );
        self.wake();
    }

    /// Clear the last result and log, and show `status` for a new job.
    pub(super) fn begin(&mut self, job: Job, ui: UiState, status: Status) -> CancelToken {
        self.job = job;
        self.ui = ui;
        self.changed_at = Instant::now();
        self.log.clear();
        self.rename_visible = false;
        self.find_card = None;
        let mut activity = Activity::default();
        activity.apply_status(status);
        self.activity = Some(activity);
        let cancel = CancelToken::new();
        self.cancel = Some(cancel.clone());
        cancel
    }

    /// Back to the set-up screen: finished files go, the options stay.
    pub fn start_over(&mut self) {
        if !self.idle() {
            return;
        }
        self.activity = None;
        self.rename_visible = false;
        self.find_card = None;
        self.drop_note = None;
        self.live.clear();
        self.files.retain(|f| f.state != FileState::Done);
        for file in &mut self.files {
            file.state = FileState::Waiting;
        }
    }

    /// Run the accurate engine over the last recording, beside any live transcript.
    pub fn start_best_quality(&mut self) {
        let Some(audio) = self.recording_or_explain() else {
            return;
        };
        let request = workers::BatchRequest {
            files: vec![audio],
            output_folder: None,
            timestamps: true,
            diarize: false,
            best_quality: true,
            taken: HashSet::new(),
        };
        self.start_batch(Job::BestQuality, request);
    }

    /// The last recording, or a message on the result screen when it is gone.
    pub(super) fn recording_or_explain(&mut self) -> Option<PathBuf> {
        let audio = self.last_recording.clone()?;
        if audio.is_file() {
            return Some(audio);
        }
        if let Some(activity) = &mut self.activity {
            activity.message = Some((
                "The recording was moved or deleted.".into(),
                MessageKind::Error,
            ));
        }
        None
    }

    pub fn cancel_job(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.cancel();
        }
        self.cancel_naming();
        if let Some(activity) = &mut self.activity {
            activity.apply_status(Status::Cancelling);
        }
    }
}
