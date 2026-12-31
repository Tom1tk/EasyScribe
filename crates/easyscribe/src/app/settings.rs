//! The Settings window, the copy for AI apps, and the first-start unpacking.

use easyscribe_core::{Paths, agent_copy, gpu, payload, settings::Settings};

use super::*;

/// This program's own path: the agent server command when there is no agent
/// copy (Mac, Linux, a development build, or a copy that could not be made).
pub(super) fn this_exe() -> PathBuf {
    // A running AppImage is mounted in a temporary folder. This names the file.
    if let Some(image) = std::env::var_os("APPIMAGE") {
        return image.into();
    }
    std::env::current_exe().unwrap_or_else(|_| PathBuf::from("EasyScribe.exe"))
}

/// With agent access on, bring the agent copy (`agent_copy`) up to date on
/// a background thread, so an AI app's setup keeps working after an update.
pub fn spawn_agent_copy(paths: &Paths) {
    if !Settings::load(paths.settings_file.clone()).load_agent_access() {
        return;
    }
    let data_dir = paths.data_dir.clone();
    let runtime_dir = paths.base_dir.clone();
    let _ = std::thread::Builder::new()
        .name("AgentCopy".into())
        .spawn(move || refresh_agent_copy(&data_dir, &runtime_dir));
}

fn refresh_agent_copy(data_dir: &Path, runtime_dir: &Path) -> Option<PathBuf> {
    match agent_copy::refresh(data_dir, runtime_dir) {
        Ok(copy) => copy,
        Err(error) => {
            log::warn!("Could not update the copy of EasyScribe for AI apps: {error}");
            None
        }
    }
}

impl AppState {
    /// Unpack and verify the single-exe payload on a worker thread. Progress
    /// updates wake the splash; completion swaps in the real paths.
    pub fn begin_prepare(&mut self) {
        if self.preparing.is_none() {
            return;
        }
        if let Some(preparing) = &mut self.preparing {
            preparing.error = None;
            preparing.progress = 0.0;
            preparing.stage = "Preparing EasyScribe".into();
        }
        let tx = self.tx.clone();
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            let mut last = -1.0_f32;
            let result = payload::prepare_with_progress(|stage, progress| {
                if progress - last >= 0.003 || progress >= 1.0 {
                    last = progress;
                    let _ = tx.send(Event::Preparing {
                        stage: stage.to_owned(),
                        progress,
                    });
                    if let Some(wake) = &waker {
                        wake();
                    }
                }
            });
            let _ = match result {
                Ok(prepared) => tx.send(Event::Prepared(prepared)),
                Err(error) => tx.send(Event::PrepareFailed(error.to_string())),
            };
            if let Some(wake) = &waker {
                wake();
            }
        });
    }

    /// Swap the provisional paths for the extracted runtime, then run the
    /// checks that need it.
    pub(super) fn adopt_prepared(&mut self, prepared: payload::Prepared) {
        let paths = match Paths::for_runtime(prepared.runtime_dir, prepared.data_dir) {
            Ok(paths) => paths,
            Err(error) => {
                self.fail_preparing(error.to_string());
                return;
            }
        };

        log::info!(
            "startup: paths ready in {:.3}s, payload prepare {:.3}s",
            crate::startup_elapsed(),
            payload::last_prepare_seconds()
        );
        startup(&paths);
        payload::spawn_cleanup(paths.data_dir.clone(), paths.base_dir.clone());
        spawn_agent_copy(&paths);
        log::info!(
            "startup: prepared in {:.3}s",
            payload::last_prepare_seconds()
        );
        recover_before_ui(&paths);
        if let Some(message) = startup_error(&paths) {
            dialogs::error("EasyScribe cannot start", &message);
            std::process::exit(1);
        }
        if let Some(problem) = crate::platform::processor_problem() {
            dialogs::error("EasyScribe cannot start", &problem);
            std::process::exit(1);
        }

        self.paths = paths;
        self.settings = Settings::load(self.paths.settings_file.clone());
        self.recordings_dir = self.settings.load_recordings_dir();
        self.diarization_available = self.paths.diarization_available();
        self.mic_menu_open = false;
        self.selected_mic = 0;
        self.mic_choices = record::list_microphones();
        self.preparing = None;
    }

    pub(super) fn fail_preparing(&mut self, message: String) {
        if let Some(preparing) = &mut self.preparing {
            preparing.stage = "EasyScribe could not prepare its files".into();
            preparing.error = Some(message);
        }
    }

    /// Escape closes the Settings window or the microphone menu; every other key goes to the focus system.
    pub fn handle_key(&mut self, key: &rune::KeyEvent) -> bool {
        if key.key != rune::Key::Escape {
            return false;
        }
        if self.settings_open {
            self.close_settings();
            return true;
        }
        std::mem::take(&mut self.mic_menu_open)
    }

    /// Open Settings on the first tab, with the values read from disk, because
    /// another window could have changed them.
    pub fn open_settings(&mut self) {
        let saved = Settings::load(self.paths.settings_file.clone());
        self.agent_access = saved.load_agent_access();
        self.speech_device = saved.load_speech_device();
        self.find_cards();
        self.agent_copy = agent_copy::current(&self.paths.data_dir, &self.paths.base_dir);
        self.mic_menu_open = false;
        self.settings_open = true;
        self.settings_tab = SettingsTab::Speech;
        self.settings_copied = false;
        self.settings_note = None;
    }

    pub fn close_settings(&mut self) {
        self.settings_open = false;
        self.settings_copied = false;
        self.settings_note = None;
    }

    pub fn set_settings_tab(&mut self, tab: SettingsTab) {
        self.settings_tab = tab;
        self.settings_copied = false;
        self.settings_note = None;
    }

    /// Read the names of the graphics cards, away from the window's thread: a
    /// sleeping card takes a moment to answer.
    fn find_cards(&self) {
        if self.cards.is_some() {
            return;
        }
        let (paths, tx, waker) = (self.paths.clone(), self.tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            let _ = tx.send(Event::Cards(gpu::cards(&paths).to_vec()));
            if let Some(waker) = waker {
                waker();
            }
        });
    }

    /// Save what transcribes files. On failure the old choice stays.
    pub fn choose_speech_device(&mut self, device: SpeechDevice) {
        match self.settings.save_speech_device(&device) {
            Ok(()) => {
                log::info!("Speech device set to {device:?}");
                self.speech_device = device;
                self.settings_note = None;
            }
            Err(error) => {
                log::error!("Could not save the speech device: {error}");
                self.settings_note = Some(format!("Could not save this setting: {error}"));
            }
        }
    }

    /// Save the flipped agent access. On failure the old value stays.
    pub fn toggle_agent_access(&mut self) {
        let enabled = !self.agent_access;
        match self.settings.save_agent_access(enabled) {
            Ok(()) => {
                self.agent_access = enabled;
                self.settings_note = None;
                log::info!("Agent access turned {}", if enabled { "on" } else { "off" });
                if enabled {
                    self.agent_copy =
                        refresh_agent_copy(&self.paths.data_dir, &self.paths.base_dir);
                }
            }
            Err(error) => {
                log::error!("Could not save agent access: {error}");
                self.settings_note = Some(format!("Could not save this setting: {error}"));
            }
        }
    }

    /// The exe an AI app runs: the agent copy, whose path stays the same
    /// across updates, or else this program.
    pub fn agent_exe(&self) -> PathBuf {
        self.agent_copy.clone().unwrap_or_else(this_exe)
    }

    /// The command an AI app runs to start the agent server.
    pub fn agent_command(&self) -> String {
        format!("\"{}\" --mcp", self.agent_exe().display())
    }

    /// The MCP config block that "Copy setup" puts on the clipboard.
    pub fn agent_config(&self) -> String {
        let config = serde_json::json!({
            "mcpServers": {
                "easyscribe": {
                    "command": self.agent_exe().display().to_string(),
                    "args": ["--mcp"],
                }
            }
        });
        serde_json::to_string_pretty(&config).unwrap_or_default()
    }
}
