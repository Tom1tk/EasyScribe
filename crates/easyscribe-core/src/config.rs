//! Application paths and constants.
//!
//! Release builds run from an extracted payload directory; development builds
//! run from the repository root. `EASYSCRIBE_BASE_DIR` overrides both, which
//! tests and the headless renderer use.

use std::path::{Path, PathBuf};

use crate::Result;

pub const APP_NAME: &str = "EasyScribe";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

pub const VAD_SAMPLE_RATE: u32 = 16_000;
pub const VAD_CHUNK_SAMPLES: usize = 512;

pub const MIN_FREE_DISK_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_LOG_FILES: usize = 10;

pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "avi", "webm", "mp3", "wav", "m4a", "flac", "ogg", "opus", "aac",
];

/// One thread per physical core, clamped to 4..=8.
pub fn num_threads() -> usize {
    // A hidden diarization worker receives the parent's thread count. Honor it
    // so the child uses the same budget as the process that spawned it.
    let inherited = std::env::var("EASYSCRIBE_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|threads| *threads > 0);
    if let Some(threads) = inherited {
        return threads.min(64);
    }
    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    (logical / 2).clamp(4, 8)
}

/// Resolve the application's data directories.
#[derive(Debug, Clone)]
pub struct Paths {
    pub base_dir: PathBuf,
    pub vad_model: PathBuf,
    pub live_model: PathBuf,
    pub live_vad: PathBuf,
    pub separator_model: PathBuf,
    pub embedding_model: PathBuf,
    pub ffmpeg_bin: PathBuf,
    pub ffprobe_bin: PathBuf,
    pub openasr_bin: PathBuf,
    pub openasr_model: PathBuf,
    pub data_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub temp_dir: PathBuf,
    pub recordings_work_dir: PathBuf,
    pub settings_file: PathBuf,
    pub default_recordings_dir: PathBuf,
    pub assets_dir: PathBuf,
}

impl Paths {
    /// Resolve paths for the running app and create the runtime directories.
    pub fn discover() -> Result<Self> {
        if let Some(base) = std::env::var_os("EASYSCRIBE_BASE_DIR") {
            let base = resolve_env_path(base);
            // Worker processes inherit both so they read the same extracted
            // runtime while writing settings/temp files to the parent's data
            // directory instead of a second copy beside the models.
            let data = std::env::var_os("EASYSCRIBE_DATA_DIR")
                .map_or_else(|| base.clone(), resolve_env_path);
            return Self::for_runtime(base, data);
        }
        let prepared = crate::payload::prepare()?;
        Self::for_runtime(prepared.runtime_dir, prepared.data_dir)
    }

    /// Resolve paths rooted at an explicit directory, with user data in the
    /// same directory (development and tests).
    pub fn at(base: PathBuf) -> Result<Self> {
        Self::for_runtime(base.clone(), base)
    }

    /// Resolve an extracted runtime directory, with user data elsewhere.
    pub fn for_runtime(base: PathBuf, data_dir: PathBuf) -> Result<Self> {
        let models = base.join("models");
        let speakers = models.join("diarization");
        let live = models.join("live");
        let openasr = base.join("openasr");
        let tools = base.join("ffmpeg");
        let assets_dir = base.join("assets");
        let exe = std::env::consts::EXE_SUFFIX;
        let bundled_ffmpeg = tools.join(format!("ffmpeg{exe}"));
        // Development builds may use a system ffmpeg. An installed runtime
        // must use the bundled copy: a missing bundled tool is a startup error,
        // never a silent PATH fallback.
        let (ffmpeg_bin, ffprobe_bin) = if base == data_dir && !bundled_ffmpeg.is_file() {
            ("ffmpeg".into(), "ffprobe".into())
        } else {
            (bundled_ffmpeg, tools.join(format!("ffprobe{exe}")))
        };
        let logs_dir = data_dir.join("logs");
        let temp_dir = data_dir.join("temp");
        let recordings_work_dir = data_dir.join("recordings");
        std::fs::create_dir_all(&logs_dir)?;
        std::fs::create_dir_all(&temp_dir)?;
        std::fs::create_dir_all(&recordings_work_dir)?;

        Ok(Self {
            vad_model: models.join("silero_vad.onnx"),
            live_model: live.join("en-ru-uk.tzf"),
            live_vad: live.join("silero_vad.onnx"),
            separator_model: speakers.join("segmentation.onnx"),
            embedding_model: speakers.join("embedding.onnx"),
            ffmpeg_bin,
            ffprobe_bin,
            openasr_bin: openasr.join(format!("openasr{exe}")),
            openasr_model: openasr.join("cohere-transcribe-2.0-nano-q8_0.oasr"),
            logs_dir,
            temp_dir,
            settings_file: recordings_work_dir.join("settings.json"),
            recordings_work_dir,
            data_dir,
            default_recordings_dir: default_recordings_dir(),
            assets_dir,
            base_dir: base,
        })
    }

    /// Speaker models are present, so the Name the speakers option is enabled.
    pub fn diarization_available(&self) -> bool {
        self.separator_model.is_file() && self.embedding_model.is_file()
    }

    /// Plain lines naming each file transcription cannot do without. The speaker
    /// models are not here: the app works without them.
    pub fn validate_models(&self) -> Vec<String> {
        [
            &self.vad_model,
            &self.openasr_bin,
            &self.openasr_model,
            &self.live_model,
            &self.live_vad,
        ]
        .into_iter()
        .filter(|path| !path.is_file())
        .map(|path| format!("Missing: {}", path.display()))
        .collect()
    }

    /// A unique temporary WAV path.
    pub fn temp_wav(&self) -> PathBuf {
        self.temp_dir
            .join(format!("{}.wav", uuid::Uuid::new_v4().simple()))
    }
}

/// Where a development build reads models and tools from: beside the program
/// if they are there, else the repository root. `Paths::discover` handles
/// `EASYSCRIBE_BASE_DIR` before this is reached.
pub fn dev_base_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && (dir.join("models").is_dir() || dir.join("assets").is_dir())
    {
        return dir.to_path_buf();
    }
    // `crates/easyscribe-core` → repository root.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf()
}

/// Resolve an environment-provided directory. Relative paths are anchored to
/// the executable, never to a shortcut's working directory (often System32).
/// Joining leaves an absolute path as it is.
pub(crate) fn resolve_env_path(value: std::ffi::OsString) -> PathBuf {
    let path = PathBuf::from(value);
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join(&path)))
        .unwrap_or(path)
}

/// The user's Documents folder, or a fallback.
pub fn default_recordings_dir() -> PathBuf {
    let documents = dirs::document_dir()
        .filter(|p| p.is_dir())
        .or_else(|| dirs::home_dir().filter(|p| p.is_dir()))
        .unwrap_or_else(|| PathBuf::from("."));
    documents.join(APP_NAME)
}
