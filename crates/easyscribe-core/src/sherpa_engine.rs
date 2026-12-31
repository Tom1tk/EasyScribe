//! The speech detector (Silero VAD through sherpa-onnx).

use std::path::Path;

use sherpa_rs::silero_vad::{SileroVad, SileroVadConfig};

use crate::config::VAD_SAMPLE_RATE;
use crate::{Error, Paths, Result};

const MAX_SPEECH_SECONDS: f32 = 20.0;

pub fn build_vad_with(
    paths: &Paths,
    buffer_seconds: f32,
    threshold: f32,
    min_speech_duration: f32,
    min_silence_duration: f32,
) -> Result<SileroVad> {
    if !paths.vad_model.is_file() {
        return Err(Error::ModelNotFound(format!(
            "Missing: {}",
            paths.vad_model.display()
        )));
    }
    let config = SileroVadConfig {
        model: model_path(&paths.vad_model, "VAD model")?,
        min_silence_duration,
        min_speech_duration,
        max_speech_duration: MAX_SPEECH_SECONDS,
        threshold,
        sample_rate: VAD_SAMPLE_RATE,
        window_size: 512,
        provider: Some("cpu".into()),
        num_threads: Some(1),
        debug: false,
    };
    SileroVad::new(config, buffer_seconds)
        .map_err(|e| Error::Transcription(format!("Could not create VAD: {e}")))
}

/// Convert a model path without silently replacing invalid UTF-8. A lossy
/// path would make sherpa-onnx open a different (usually missing) file.
fn model_path(path: &Path, label: &str) -> Result<String> {
    path.to_str().map(str::to_owned).ok_or_else(|| {
        Error::ModelNotFound(format!(
            "The {label} path is not valid UTF-8: {}",
            path.display()
        ))
    })
}

pub(crate) fn drain_vad(detector: &mut SileroVad, bounds: &mut Vec<(usize, usize)>) {
    while !detector.is_empty() {
        let segment = detector.front();
        let start = segment.start.max(0) as usize;
        let end = start + segment.samples.len();
        bounds.push((start, end));
        detector.pop();
    }
}
