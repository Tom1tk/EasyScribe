//! Recording, live words and finding the speakers in a recording.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::SyncSender;

use easyscribe_core::diarizer::Speaker;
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
        if !self.idle() {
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
        if !self.idle() {
            return;
        }
        if self.settings.save_recordings_dir(None).is_ok() {
            self.recordings_dir = None;
        }
    }

    pub fn toggle_recording(&mut self) {
        if self.idle() {
            self.start_recording();
        } else if self.job == Job::Record && !self.stopping() {
            self.stop_recording();
        }
    }

    /// Pause or resume the microphone without ending the session. Paused time
    /// is left out of the timer, the WAV and any live transcript.
    pub fn toggle_pause(&mut self) {
        if self.phase() != Phase::Recording || !self.record_capturing || self.stopping() {
            return;
        }
        let Some(pause) = self.record_pause.clone() else {
            return;
        };
        if pause.is_paused() {
            pause.resume();
            if let Some(activity) = &mut self.activity {
                activity.apply_status(Status::Recording);
            }
            self.push_log("[Record] Resumed".into());
        } else {
            pause.pause();
            self.level = 0.0;
            if let Some(activity) = &mut self.activity {
                activity.status = Status::Recording;
                activity.title = "Recording paused".into();
                activity.bar = BarMode::Idle;
                activity.message = Some((
                    "Recording is paused. Select Resume to continue, or Stop recording to save what you have."
                        .into(),
                    MessageKind::Info,
                ));
            }
            self.push_log("[Record] Paused".into());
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
        self.live.clear();
        self.live_open.clear();
        self.last_transcript = None;
        self.last_segments.clear();
        self.last_recording = None;
        let stop = self.begin(Job::Record, Status::LoadingModel);
        let pause = PauseToken::new();
        self.record_pause = Some(pause.clone());
        let request = workers::RecordRequest {
            mic: self.selected_mic_device(),
            mode: self.record_mode,
            dest_dir: self.effective_recordings_dir(),
            pause,
        };
        workers::spawn_recording(self.paths.clone(), request, stop, &self.outbox());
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
        let cancel = self.begin(Job::FindSpeakers, Status::IdentifyingSpeakers);
        workers::spawn_find_speakers(
            self.paths.clone(),
            audio,
            self.last_segments.clone(),
            output,
            cancel,
            &self.outbox(),
        );
        self.wake();
    }

    pub(super) fn show_naming(
        &mut self,
        speakers: Vec<Speaker>,
        reply: SyncSender<HashMap<String, String>>,
    ) {
        let mut rows: Vec<NamingRow> = speakers
            .into_iter()
            .map(|speaker| NamingRow {
                speaker,
                edit: TextEdit::new(""),
            })
            .collect();
        if let Some(first) = rows.first_mut() {
            first.edit.focused = true;
        }
        self.naming = Some(NamingState { rows, reply });
        self.changed_at = Instant::now();
        self.log_open = false;
        if let Some(activity) = &mut self.activity {
            activity.apply_status(Status::NamingSpeakers);
        }
    }

    /// Use the typed names. An empty box keeps "Speaker 1" and so on.
    pub fn save_naming(&mut self) {
        self.answer_naming(|row| match row.edit.text.trim() {
            "" => row.speaker.name.clone(),
            typed => typed.to_owned(),
        });
    }

    pub fn skip_naming(&mut self) {
        self.answer_naming(|row| row.speaker.name.clone());
    }

    fn answer_naming(&mut self, name: impl Fn(&NamingRow) -> String) {
        self.changed_at = Instant::now();
        crate::platform::stop_playback();
        if let Some(naming) = self.naming.take() {
            let names = naming
                .rows
                .iter()
                .map(|row| (row.speaker.id.clone(), name(row)));
            // This fails only when the worker has ended: nobody is left to tell.
            let _ = naming.reply.send(names.collect());
        }
    }

    pub fn cancel_naming(&mut self) {
        crate::platform::stop_playback();
        self.naming = None;
    }

    pub fn play_clip(&self, clip: Option<&PathBuf>) {
        if let Some(clip) = clip {
            crate::platform::play_wav(clip);
        }
    }
}
