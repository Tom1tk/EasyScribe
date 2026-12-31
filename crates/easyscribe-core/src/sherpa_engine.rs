//! sherpa-onnx wrappers: the Whisper ONNX recognizer, Silero VAD, and
//! speaker diarization. These use `sherpa-rs`, which pins sherpa-onnx and
//! downloads/builds its native library.

use std::path::Path;
use std::sync::Mutex;

use sherpa_rs::silero_vad::{SileroVad, SileroVadConfig};
use sherpa_rs::whisper::{WhisperConfig, WhisperRecognizer};

use crate::config::VAD_SAMPLE_RATE;
use crate::report::CancelToken;
use crate::vad::{
    VAD_MAX_SPEECH_SEC, VAD_MIN_SILENCE_SEC, VAD_MIN_SPEECH_SEC, VAD_PAD_SEC, VAD_THRESHOLD,
};
use crate::{Error, Paths, Reporter, Result};

/// Lazy-loading Whisper ONNX recognizer (sherpa-onnx fallback and live mode).
pub struct TranscriptionEngine {
    paths: Paths,
    recognizer: Mutex<Option<WhisperRecognizer>>,
}

impl TranscriptionEngine {
    pub fn new(paths: Paths) -> Self {
        Self {
            paths,
            recognizer: Mutex::new(None),
        }
    }

    pub fn paths(&self) -> &Paths {
        &self.paths
    }

    /// Validate and load the model once. Concurrent callers block on the lock.
    pub fn ensure_loaded(&self, reporter: &dyn Reporter) -> Result<()> {
        let mut guard = self.recognizer.lock().expect("recognizer mutex poisoned");
        if guard.is_some() {
            return Ok(());
        }
        let missing = self.paths.validate_models();
        if !missing.is_empty() {
            return Err(Error::ModelNotFound(format!(
                "Model validation failed:\n{}",
                missing.join("\n")
            )));
        }
        reporter.status(crate::Status::LoadingModel);
        log::info!("Loading model, provider=cpu");
        let config = WhisperConfig {
            encoder: model_path(&self.paths.whisper_encoder, "Whisper encoder")?,
            decoder: model_path(&self.paths.whisper_decoder, "Whisper decoder")?,
            tokens: model_path(&self.paths.whisper_tokens, "Whisper tokens")?,
            language: "en".into(),
            bpe_vocab: None,
            tail_paddings: None,
            provider: Some("cpu".into()),
            num_threads: Some(crate::config::num_threads() as i32),
            debug: false,
        };
        let recognizer = WhisperRecognizer::new(config)
            .map_err(|e| Error::ModelNotFound(format!("Could not load model: {e}")))?;
        *guard = Some(recognizer);
        log::info!("Model loaded: provider=cpu");
        Ok(())
    }

    /// Decode one chunk of 16 kHz mono audio. The engine must be loaded.
    pub fn recognize(&self, samples: &[f32]) -> Result<String> {
        let mut guard = self.recognizer.lock().expect("recognizer mutex poisoned");
        let recognizer = guard
            .as_mut()
            .ok_or_else(|| Error::ModelNotFound("speech model is not loaded".into()))?;
        let texts: Vec<String> = split_long(samples)
            .into_iter()
            .map(|part| {
                let result = recognizer.transcribe(VAD_SAMPLE_RATE, part);
                result.text.trim().to_owned()
            })
            .filter(|text| !text.is_empty())
            .collect();
        Ok(texts.join(" "))
    }

    /// Build a file-mode VAD detector.
    pub fn file_vad(&self) -> Result<SileroVad> {
        build_vad(&self.paths, 60.0)
    }
}

/// Cut audio at its quietest moments into parts Whisper can take: sherpa-onnx
/// silently drops everything after 30 s, and the VAD can exceed its own limit
/// when a speaker does not pause.
fn split_long(mut samples: &[f32]) -> Vec<&[f32]> {
    const RATE: usize = VAD_SAMPLE_RATE as usize;
    const MAX: usize = 29 * RATE;
    const SEARCH_FROM: usize = 20 * RATE;
    const WINDOW: usize = RATE / 10;
    let mut parts = Vec::new();
    while samples.len() > MAX {
        let energy = |window: &[f32]| window.iter().map(|s| s * s).sum::<f32>();
        let quietest = samples[SEARCH_FROM..MAX]
            .as_chunks::<WINDOW>()
            .0
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| energy(*a).total_cmp(&energy(*b)))
            .map_or(0, |(index, _)| index);
        let (part, rest) = samples.split_at(SEARCH_FROM + quietest * WINDOW + WINDOW / 2);
        parts.push(part);
        samples = rest;
    }
    parts.push(samples);
    parts
}

/// Build a Silero VAD detector with the shared tuning.
pub fn build_vad(paths: &Paths, buffer_seconds: f32) -> Result<SileroVad> {
    build_vad_with(
        paths,
        buffer_seconds,
        VAD_THRESHOLD,
        VAD_MIN_SPEECH_SEC,
        VAD_MIN_SILENCE_SEC,
    )
}

/// Build a VAD detector with explicit tuning. The pre-whisper speech gate uses
/// a slightly more sensitive threshold so quiet leading words are not trimmed.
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
        max_speech_duration: VAD_MAX_SPEECH_SEC,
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

/// Streaming speech gate. Feed arbitrary mono `f32` blocks and stop as soon
/// as speech is confirmed; only a partial 512-sample VAD window is retained,
/// so the caller can check a long file without loading it into memory.
pub struct SpeechScanner<'a> {
    detector: &'a mut SileroVad,
    gate: SpeechGate,
    pending: Vec<f32>,
    window: usize,
}

impl<'a> SpeechScanner<'a> {
    pub fn new(detector: &'a mut SileroVad) -> Self {
        let window = crate::config::VAD_CHUNK_SAMPLES;
        Self {
            detector,
            gate: SpeechGate::new((VAD_MIN_SPEECH_SEC * VAD_SAMPLE_RATE as f32) as usize),
            pending: Vec::new(),
            window,
        }
    }

    /// Feed one block. Returns true once speech is confirmed.
    pub fn push(&mut self, mut samples: &[f32], cancel: &CancelToken) -> Result<bool> {
        cancel.check()?;
        if !self.pending.is_empty() {
            let needed = self.window - self.pending.len();
            let take = needed.min(samples.len());
            self.pending.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.pending.len() == self.window {
                let chunk = std::mem::take(&mut self.pending);
                if self.feed(&chunk)? {
                    return Ok(true);
                }
            }
        }
        while samples.len() >= self.window {
            let (chunk, rest) = samples.split_at(self.window);
            samples = rest;
            if self.feed(chunk)? {
                return Ok(true);
            }
        }
        self.pending.extend_from_slice(samples);
        Ok(false)
    }

    fn feed(&mut self, chunk: &[f32]) -> Result<bool> {
        self.detector.accept_waveform(chunk.to_vec());
        Ok(!self.detector.is_empty() || self.gate.feed(self.detector.is_speech(), chunk.len()))
    }

    /// Flush the final partial window. Call after the last block.
    pub fn finish(&mut self) -> bool {
        if !self.pending.is_empty() {
            let mut chunk = std::mem::take(&mut self.pending);
            let fed = chunk.len();
            chunk.resize(self.window, 0.0);
            self.detector.accept_waveform(chunk);
            if !self.detector.is_empty() || self.gate.feed(self.detector.is_speech(), fed) {
                return true;
            }
        }
        self.detector.flush();
        !self.detector.is_empty()
    }
}

/// True as soon as the VAD has confirmed speech. This is the cheap gate for
/// whisper-cli: a normal file exits after the first speech segment instead of
/// running the detector over the whole recording. Silence still costs the
/// full pass, which is unavoidable without a different signal.
pub fn has_speech(detector: &mut SileroVad, samples: &[f32], cancel: &CancelToken) -> Result<bool> {
    let mut scanner = SpeechScanner::new(detector);
    const BLOCK: usize = 16_384;
    for block in samples.chunks(BLOCK) {
        if scanner.push(block, cancel)? {
            return Ok(true);
        }
    }
    Ok(scanner.finish())
}

/// The early-exit rule for [`has_speech`], extracted so it can be tested
/// without loading the Silero model.
pub(crate) struct SpeechGate {
    min_run: usize,
    run: usize,
}

impl SpeechGate {
    pub(crate) fn new(min_run: usize) -> Self {
        Self {
            min_run: min_run.max(1),
            run: 0,
        }
    }

    /// Feed one VAD decision. Returns true once speech has lasted long enough
    /// to be more than a click.
    pub(crate) fn feed(&mut self, is_speech: bool, samples: usize) -> bool {
        if is_speech {
            self.run += samples;
            self.run >= self.min_run
        } else {
            self.run = 0;
            false
        }
    }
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

/// Feed the whole file through the VAD in 512-sample windows and return
/// `(start_sample, end_sample)` for every speech segment.
pub fn file_segments(
    detector: &mut SileroVad,
    samples: &[f32],
    cancel: &CancelToken,
) -> Result<Vec<(usize, usize)>> {
    let window = crate::config::VAD_CHUNK_SAMPLES;
    let mut bounds = Vec::new();
    let mut pos = 0;
    while pos < samples.len() {
        cancel.check()?;
        let end = (pos + window).min(samples.len());
        let mut chunk = samples[pos..end].to_vec();
        if chunk.len() < window {
            chunk.resize(window, 0.0);
        }
        detector.accept_waveform(chunk);
        pos = end;
        drain_vad(detector, &mut bounds);
    }
    detector.flush();
    drain_vad(detector, &mut bounds);
    Ok(bounds)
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

/// Padding is applied separately, in `vad::pad_and_clamp`.
#[allow(dead_code)]
pub const PAD_SECONDS: f32 = VAD_PAD_SEC;

#[cfg(test)]
mod tests {
    use super::{SpeechGate, split_long};

    #[test]
    fn long_speech_is_cut_at_the_quiet_moment_without_losing_audio() {
        let mut audio = vec![0.5_f32; 70 * 16_000];
        audio[24 * 16_000..24 * 16_000 + 1_600].fill(0.0);
        let parts = split_long(&audio);
        assert_eq!(parts[0].len(), 24 * 16_000 + 800);
        assert!(parts.iter().all(|part| part.len() <= 29 * 16_000));
        assert_eq!(parts.concat(), audio);
        assert_eq!(split_long(&audio[..16_000]).len(), 1);
    }

    #[test]
    fn silence_never_opens_the_gate() {
        let mut gate = SpeechGate::new(1600);
        for _ in 0..100 {
            assert!(!gate.feed(false, 512));
        }
    }

    #[test]
    fn short_clicks_do_not_open_the_gate_but_sustained_speech_does() {
        let mut gate = SpeechGate::new(1600);
        // 512 samples of speech, then silence: below the 160 ms minimum.
        assert!(!gate.feed(true, 512));
        assert!(!gate.feed(false, 512));
        assert!(!gate.feed(true, 512));
        // Four consecutive windows of speech (2048) cross the threshold.
        assert!(!gate.feed(true, 512));
        assert!(!gate.feed(true, 512));
        assert!(gate.feed(true, 512));
    }
}
