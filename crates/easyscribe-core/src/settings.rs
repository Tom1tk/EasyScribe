//! Remembered choices, stored as JSON in `recordings/settings.json`.
//! A missing or broken file means "use the defaults"; unknown keys survive a
//! save.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::gpu::SpeechDevice;
use crate::{Error, Result};

const RECORDINGS_DIR_KEY: &str = "recordings_dir";
const SPEAKER_SPEED_KEY: &str = "speaker_speed_factor";
const AGENT_ACCESS_KEY: &str = "agent_access_enabled";
/// Missing for Auto, `processor`, or `card:` and the card's name.
const SPEECH_DEVICE_KEY: &str = "speech_device";
const PROCESSOR: &str = "processor";
const CARD_PREFIX: &str = "card:";

#[derive(Debug, Clone)]
pub struct Settings {
    path: PathBuf,
    data: Map<String, Value>,
}

impl Settings {
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let data = match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(Value::Object(map)) => map,
                Ok(_) => {
                    backup_broken(&path, &text);
                    Map::new()
                }
                Err(e) => {
                    log::warn!("Could not read settings, using defaults: {e}");
                    backup_broken(&path, &text);
                    Map::new()
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Map::new(),
            Err(e) => {
                log::warn!("Could not read settings, using defaults: {e}");
                Map::new()
            }
        };
        Self { path, data }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The chosen recordings folder, or `None` when unset/missing.
    pub fn load_recordings_dir(&self) -> Option<PathBuf> {
        let value = self.data.get(RECORDINGS_DIR_KEY)?.as_str()?;
        if value.is_empty() {
            return None;
        }
        let folder = PathBuf::from(value);
        if folder.is_dir() {
            Some(folder)
        } else {
            log::warn!(
                "Chosen recordings folder is missing, using the default: {}",
                folder.display()
            );
            None
        }
    }

    pub fn save_recordings_dir(&mut self, folder: Option<&Path>) -> Result<()> {
        self.save(
            RECORDINGS_DIR_KEY,
            folder.map(|f| Value::String(f.display().to_string())),
        )
    }

    /// How much slower (>1) or faster (<1) than expected this PC found speakers.
    pub fn load_speaker_speed(&self) -> Option<f64> {
        self.data
            .get(SPEAKER_SPEED_KEY)?
            .as_f64()
            .filter(|v| *v > 0.0)
    }

    pub fn save_speaker_speed(&mut self, factor: f64) -> Result<()> {
        let rounded = (factor * 1000.0).round_ties_even() / 1000.0;
        self.save(SPEAKER_SPEED_KEY, Some(Value::from(rounded)))
    }

    /// Whether the user lets AI agents use EasyScribe (`--mcp`). Off unless
    /// the user turned it on in Settings; agents cannot change it.
    pub fn load_agent_access(&self) -> bool {
        self.data
            .get(AGENT_ACCESS_KEY)
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    pub fn save_agent_access(&mut self, enabled: bool) -> Result<()> {
        self.save(AGENT_ACCESS_KEY, Some(Value::Bool(enabled)))
    }

    pub fn load_speech_device(&self) -> SpeechDevice {
        match self.data.get(SPEECH_DEVICE_KEY).and_then(Value::as_str) {
            Some(PROCESSOR) => SpeechDevice::Processor,
            Some(text) => text
                .strip_prefix(CARD_PREFIX)
                .map_or(SpeechDevice::Auto, |name| SpeechDevice::Card(name.into())),
            None => SpeechDevice::Auto,
        }
    }

    pub fn save_speech_device(&mut self, device: &SpeechDevice) -> Result<()> {
        let text = match device {
            SpeechDevice::Auto => None,
            SpeechDevice::Processor => Some(PROCESSOR.to_owned()),
            SpeechDevice::Card(name) => Some(format!("{CARD_PREFIX}{name}")),
        };
        self.save(SPEECH_DEVICE_KEY, text.map(Value::String))
    }

    fn save(&mut self, key: &str, value: Option<Value>) -> Result<()> {
        // Workers write other keys through their own `Settings` instance
        // (speaker speed). Reload before merging so a folder change cannot
        // clobber those values.
        let mut data = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| match value {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .unwrap_or_default();
        data.remove(key);
        if let Some(value) = value {
            data.insert(key.to_string(), value);
        }
        self.data = data.clone();
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(&Value::Object(data))?;
        let temp = self
            .path
            .with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4().simple()));
        let write = (|| -> std::io::Result<()> {
            use std::io::Write;
            let mut file = std::fs::File::create(&temp)?;
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&temp, &self.path)
        })();
        if let Err(e) = write {
            let _ = std::fs::remove_file(&temp);
            log::warn!("Could not save settings: {e}");
            return Err(Error::Io(e));
        }
        Ok(())
    }
}

/// Keep a malformed settings file beside the original before defaults are
/// written over it. The audit's "settings recovery" improvement.
fn backup_broken(path: &Path, _text: &str) {
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S");
    let backup = path.with_file_name(format!(
        "{}.broken-{stamp}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("settings.json")
    ));
    match std::fs::rename(path, &backup) {
        Ok(()) => log::warn!("Moved unreadable settings to {}", backup.display()),
        Err(e) => log::warn!("Could not back up unreadable settings: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_means_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let s = Settings::load(dir.path().join("settings.json"));
        assert_eq!(s.load_recordings_dir(), None);
        assert_eq!(s.load_speaker_speed(), None);
    }

    #[test]
    fn round_trips_recordings_and_speaker_speed() {
        let dir = tempfile::tempdir().unwrap();
        let chosen = dir.path().join("Recordings");
        std::fs::create_dir_all(&chosen).unwrap();
        let path = dir.path().join("settings.json");
        let mut s = Settings::load(&path);
        s.save_recordings_dir(Some(&chosen)).unwrap();
        s.save_speaker_speed(1.23456).unwrap();

        let s2 = Settings::load(&path);
        assert_eq!(s2.load_recordings_dir().as_deref(), Some(chosen.as_path()));
        assert_eq!(s2.load_speaker_speed(), Some(1.235));
    }

    #[test]
    fn round_trips_the_speech_device() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        for device in [
            SpeechDevice::Processor,
            SpeechDevice::Card("Radeon: 7600".into()),
            SpeechDevice::Auto,
        ] {
            Settings::load(&path).save_speech_device(&device).unwrap();
            assert_eq!(Settings::load(&path).load_speech_device(), device);
        }
        std::fs::write(&path, r#"{"speech_device":7}"#).unwrap();
        assert_eq!(
            Settings::load(&path).load_speech_device(),
            SpeechDevice::Auto
        );
    }

    #[test]
    fn missing_chosen_folder_falls_back_to_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, r#"{"recordings_dir":"/definitely/not/here"}"#).unwrap();
        assert_eq!(Settings::load(&path).load_recordings_dir(), None);
    }

    #[test]
    fn a_stale_instance_does_not_clobber_worker_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        let mut stale = Settings::load(&path);
        let mut worker = Settings::load(&path);
        worker.save_speaker_speed(1.5).unwrap();
        stale.save_recordings_dir(None).unwrap();
        assert_eq!(Settings::load(&path).load_speaker_speed(), Some(1.5));
    }

    #[test]
    fn agent_access_is_off_by_default_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        assert!(!Settings::load(&path).load_agent_access());
        std::fs::write(&path, r#"{"agent_access_enabled": "yes"}"#).unwrap();
        assert!(!Settings::load(&path).load_agent_access());
        let mut s = Settings::load(&path);
        s.save_agent_access(true).unwrap();
        let mut other = Settings::load(&path);
        other.save_speaker_speed(1.1).unwrap();
        assert!(Settings::load(&path).load_agent_access());
        s.save_agent_access(false).unwrap();
        assert!(!Settings::load(&path).load_agent_access());
    }

    #[test]
    fn preserves_unknown_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, r#"{"other": 7, "recordings_dir": null}"#).unwrap();
        let mut s = Settings::load(&path);
        s.save_speaker_speed(2.0).unwrap();
        let value: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(value["other"], 7);
    }

    /// The file version 4 wrote must keep working.
    #[test]
    fn reads_a_version_4_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        let chosen = dir.path().join("Chosen");
        std::fs::create_dir(&chosen).unwrap();
        let text = serde_json::json!({
            "agent_access_enabled": true,
            "recordings_dir": chosen,
            "speaker_speed_factor": 0.871,
        });
        std::fs::write(&path, text.to_string()).unwrap();
        let s = Settings::load(&path);
        assert!(s.load_agent_access());
        assert_eq!(s.load_recordings_dir(), Some(chosen));
        assert_eq!(s.load_speaker_speed(), Some(0.871));
        assert_eq!(s.load_speech_device(), SpeechDevice::Auto);
    }

    #[test]
    fn a_broken_file_is_kept_beside_the_new_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        for broken in [&b"{not json"[..], b"[1]", b"\xff\xfe"] {
            std::fs::write(&path, broken).unwrap();
            let mut s = Settings::load(&path);
            s.save_agent_access(true).unwrap();
            assert!(Settings::load(&path).load_agent_access());
            let backup = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .find(|p| p.to_string_lossy().contains(".broken-"))
                .unwrap();
            assert_eq!(std::fs::read(&backup).unwrap(), broken);
            std::fs::remove_file(backup).unwrap();
        }
    }
}
