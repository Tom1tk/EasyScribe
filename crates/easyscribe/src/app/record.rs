//! Recording, live words and finding the speakers in a recording.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::mpsc::SyncSender;

use easyscribe_core::diarizer::{SpeakerNaming, SpeakerPreview};
use easyscribe_core::{PauseToken, mic, outputs};
use rune::TextEdit;

use super::*;

/// The microphones to choose from, starting with the Windows default.
pub(super) fn list_microphones() -> Vec<MicChoice> {
    let mut seen = HashSet::new();
    let devices = mic::list_input_devices().into_iter().filter_map(|device| {
        let label = outputs::shorten(device.name.trim(), 48);
        (!label.is_empty() && seen.insert(label.clone())).then_some(MicChoice {
            label,
            device: Some(device.name),
        })
    });
    std::iter::once(MicChoice::default_device())
        .chain(devices)
        .collect()
}

impl AppState {
    pub fn effective_recordings_dir(&self) -> PathBuf {
        self.recordings_dir
            .clone()
            .unwrap_or_else(|| self.paths.default_recordings_dir.clone())
    }

    pub fn selected_mic_device(&self) -> Option<String> {
        self.mic_choices
            .get(self.selected_mic)
            .and_then(|m| m.device.clone())
    }

    pub fn choose_recordings_folder(&mut self) {
        if self.ui != UiState::Idle {
            return;
        }
        let current = self.effective_recordings_dir();
        if let Some(folder) =
            dialogs::pick_folder("Choose where to save recordings", Some(current.as_path()))
            && self.settings.save_recordings_dir(Some(&folder)).is_ok()
        {
            self.recordings_dir = Some(folder);
        }
    }

    pub fn reset_recordings_folder(&mut self) {
        if self.ui != UiState::Idle {
            return;
        }
        if self.settings.save_recordings_dir(None).is_ok() {
            self.recordings_dir = None;
        }
    }

    pub fn toggle_recording(&mut self) {
        match self.ui {
            UiState::Idle => self.start_recording(),
            UiState::Recording if !self.stopping() => self.stop_recording(),
            _ => {}
        }
    }

    /// Pause or resume the microphone without ending the session. Paused time
    /// is left out of the timer, the WAV and any live transcript.
    pub fn toggle_pause(&mut self) {
        if self.ui != UiState::Recording || !self.record_capturing || self.stopping() {
            return;
        }
        let Some(pause) = self.record_pause.clone() else {
            return;
        };
        self.record_paused = !self.record_paused;
        if self.record_paused {
            pause.pause();
            self.level = 0.0;
            if let Some(activity) = &mut self.activity {
                activity.status = Status::Recording;
                activity.title = "Recording paused".into();
                activity.tone = Tone::Amber;
                activity.bar = BarMode::Idle;
                activity.message = Some((
                    "Recording is paused. Select Resume to continue, or Stop recording to save what you have."
                        .into(),
                    MessageKind::Info,
                ));
            }
            self.push_log("[Record] Paused".into());
        } else {
            pause.resume();
            if let Some(activity) = &mut self.activity {
                activity.apply_status(Status::Recording);
            }
            self.push_log("[Record] Resumed".into());
        }
    }

    fn start_recording(&mut self) {
        if !self.idle() {
            return;
        }
        self.mic_menu_open = false;
        self.timer_seconds = 0.0;
        self.level = 0.0;
        self.record_capturing = false;
        self.record_paused = false;
        self.live.clear();
        self.live_open.clear();
        self.last_transcript = None;
        self.last_segments.clear();
        self.last_recording = None;
        let stop = self.begin(Job::Record, UiState::Recording, Status::LoadingModel);
        let pause = PauseToken::new();
        self.record_pause = Some(pause.clone());
        let request = workers::RecordRequest {
            mic: self.selected_mic_device(),
            mode: self.record_mode,
            dest_dir: self.effective_recordings_dir(),
            pause,
        };
        workers::spawn_recording(
            self.paths.clone(),
            request,
            stop,
            self.tx.clone(),
            self.waker.clone(),
        );
        self.wake();
    }

    fn stop_recording(&mut self) {
        if let Some(stop) = &self.cancel {
            stop.cancel();
        }
        if let Some(activity) = &mut self.activity {
            let status = if self.record_mode == RecordMode::Live {
                Status::Finishing
            } else {
                Status::SavingRecording
            };
            activity.apply_status(status);
        }
    }

    pub fn start_find_speakers(&mut self) {
        if !self.idle() {
            return;
        }
        let (Some(audio), Some(transcript)) =
            (self.recording_or_explain(), self.last_transcript.clone())
        else {
            return;
        };
        let output = outputs::speakers_output(&transcript);
        let cancel = self.begin(
            Job::FindSpeakers,
            UiState::Running,
            Status::IdentifyingSpeakers,
        );
        let naming: Option<Arc<dyn SpeakerNaming>> = if self.diarization_available {
            Some(Arc::new(UiNaming {
                tx: self.tx.clone(),
                waker: self.waker.clone(),
                cancel: cancel.clone(),
            }))
        } else {
            None
        };
        workers::spawn_find_speakers(
            self.paths.clone(),
            audio,
            self.last_segments.clone(),
            output,
            cancel,
            self.tx.clone(),
            self.waker.clone(),
            naming,
        );
        self.wake();
    }

    pub(super) fn show_naming(&mut self, preview: SpeakerPreview, reply: SyncSender<NamingReply>) {
        let mut raw_keys: Vec<String> = preview.speaker_map.keys().cloned().collect();
        raw_keys.sort();
        let rows = raw_keys
            .into_iter()
            .enumerate()
            .map(|(index, raw)| {
                let default_name = preview
                    .speaker_map
                    .get(&raw)
                    .cloned()
                    .unwrap_or_else(|| raw.clone());
                let mut edit = TextEdit::new("");
                edit.focused = index == 0;
                NamingRow {
                    share: preview.shares.get(&raw).copied(),
                    clip: preview.clips.get(&raw).cloned(),
                    edit,
                    raw,
                    default_name,
                }
            })
            .collect();
        self.naming = Some(NamingState {
            rows,
            reply: Some(reply),
        });
        self.ui = UiState::Running;
        self.changed_at = Instant::now();
        self.log_open = false;
        if let Some(activity) = &mut self.activity {
            activity.apply_status(Status::NamingSpeakers);
        }
    }

    pub fn save_naming(&mut self) {
        self.changed_at = Instant::now();
        crate::platform::stop_playback();
        let Some(mut naming) = self.naming.take() else {
            return;
        };
        let mut map = HashMap::new();
        for row in &naming.rows {
            let typed = row.edit.text.trim();
            map.insert(
                row.raw.clone(),
                if typed.is_empty() {
                    row.default_name.clone()
                } else {
                    typed.to_owned()
                },
            );
        }
        if let Some(reply) = naming.reply.take() {
            let _ = reply.send(NamingReply::Save(map));
        }
    }

    pub fn skip_naming(&mut self) {
        self.changed_at = Instant::now();
        crate::platform::stop_playback();
        if let Some(mut naming) = self.naming.take()
            && let Some(reply) = naming.reply.take()
        {
            let _ = reply.send(NamingReply::Skip);
        }
    }

    pub fn cancel_naming(&mut self) {
        crate::platform::stop_playback();
        if let Some(mut naming) = self.naming.take()
            && let Some(reply) = naming.reply.take()
        {
            let _ = reply.send(NamingReply::Cancel);
        }
    }

    pub fn play_clip(&self, clip: Option<&PathBuf>) {
        if let Some(clip) = clip {
            crate::platform::play_wav(clip);
        }
    }
}
