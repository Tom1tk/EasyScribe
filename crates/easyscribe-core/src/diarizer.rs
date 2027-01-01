//! Speaker diarization and its time estimate.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::audio::{load_wav_float32, wav_duration};
use crate::child::{self, Line};
use crate::ffmpeg::fmt_duration;
use crate::local_diarize::{Config as DiarizeConfig, LocalDiarizer};
use crate::model::{Segment, Turn};
use crate::report::CancelToken;
use crate::settings::Settings;
use crate::transcript::speech_seconds;
use crate::{Error, Paths, Reporter, Result};

// Re-fit these only from a real-PC run of a fixed 10+ minute file, not from
// the 23 s CI fixture.
pub const SEC_PER_AUDIO_SEC: f64 = 0.045;
pub const SEC_PER_SPEECH_SEC: f64 = 0.165;
pub const START_SECONDS: f64 = 3.0;

/// Rough time to find the speakers, adjusted by this PC's measured speed.
pub fn estimate_seconds(paths: &Paths, audio_sec: f64, speech_sec: Option<f64>) -> f64 {
    let settings = Settings::load(&paths.settings_file);
    model_seconds(audio_sec, speech_sec) * settings.load_speaker_speed().unwrap_or(1.0)
}

/// Learn this PC's speed from a finished run (moving average).
pub fn save_measured_speed(paths: &Paths, audio_path: &Path, segments: &[Segment], took_sec: f64) {
    let Ok(duration) = wav_duration(audio_path) else {
        return;
    };
    let expected = model_seconds(duration, Some(speech_seconds(segments)));
    let factor = (took_sec / expected).clamp(0.2, 5.0);
    let mut settings = Settings::load(&paths.settings_file);
    let value = settings
        .load_speaker_speed()
        .map_or(factor, |previous| (previous + factor) / 2.0);
    if let Err(error) = settings.save_speaker_speed(value) {
        log::warn!("Could not save the speaker speed: {error}");
    }
}

/// Find the turns in a 16 kHz mono WAV, and the seconds the engine took. Only
/// the worker process calls this.
fn diarize(
    paths: &Paths,
    audio_path: &Path,
    reporter: Arc<dyn Reporter>,
) -> Result<(Vec<Turn>, f64)> {
    if !paths.diarization_available() {
        return Err(Error::Diarization("The speaker models are missing.".into()));
    }
    let unreadable = |e| Error::Diarization(format!("Could not load audio for diarization: {e}"));
    let duration = wav_duration(audio_path).map_err(unreadable)?;
    reporter.log(&format!(
        "[Diarize] Estimated wait: {} for {} of audio (rough estimate). Please wait…",
        fmt_estimate(estimate_seconds(paths, duration, None)),
        fmt_duration(duration)
    ));
    reporter.log("[Diarize] Finding the parts with speech…");
    let (samples, _) = load_wav_float32(audio_path).map_err(unreadable)?;
    let config = DiarizeConfig {
        num_clusters: -1,
        threshold: 0.5,
        min_duration_on: 0.3,
        min_duration_off: 0.5,
        provider: "cpu".into(),
        num_threads: crate::config::num_threads() as i32,
    };
    let mut engine = LocalDiarizer::new(&paths.separator_model, &paths.embedding_model, config)?;

    let progress_reporter = reporter.clone();
    let progress = Box::new(move |done: i32, total: i32| -> i32 {
        if total > 0 {
            let percent = 100 * done / total;
            progress_reporter.progress(f64::from(percent) / 100.0);
            if done * 10 / total != (done - 1) * 10 / total {
                progress_reporter.log(&format!("[Diarize] Progress: {percent}%"));
            }
        }
        0
    });
    let started = Instant::now();
    let found = engine.compute(samples, Some(progress));
    let took_sec = started.elapsed().as_secs_f64();
    // The engine can be slow or crash while it closes, which would lose the
    // result. The worker exits right after this, so it is never closed.
    std::mem::forget(engine);

    let turns: Vec<Turn> = match found {
        Ok(segments) => segments
            .into_iter()
            .map(|s| {
                let speaker = format!("SPEAKER_{:02}", s.speaker);
                Turn::new(s.start.into(), s.end.into(), speaker)
            })
            .collect(),
        Err(e) if e.to_string().contains("No segments") => Vec::new(),
        Err(e) => {
            return Err(Error::Diarization(format!(
                "Speaker diarization failed: {e}"
            )));
        }
    };
    let speakers: std::collections::BTreeSet<&str> =
        turns.iter().map(|turn| turn.speaker.as_str()).collect();
    reporter.log(&format!(
        "[Diarize] Found {} speaker(s) across {} turn(s)",
        speakers.len(),
        turns.len()
    ));
    reporter.log(&format!("[Diarize] Native compute took {took_sec:.1}s"));
    Ok((turns, took_sec))
}

/// Run diarization in a child process of the same executable. A crash or a
/// Stop cannot take the UI down, and the child's memory is reclaimed when it
/// exits. The worker protocol is newline-delimited JSON on stdout.
pub fn diarize_in_child(
    paths: &Paths,
    audio_path: &Path,
    cancel: &CancelToken,
    reporter: Arc<dyn Reporter>,
) -> Result<(Vec<Turn>, f64)> {
    let child = child::command(&std::env::current_exe()?)
        .args(["--worker", "diarize", "--wav"])
        .arg(audio_path)
        .env("EASYSCRIBE_BASE_DIR", &paths.base_dir)
        .env("EASYSCRIBE_DATA_DIR", &paths.data_dir)
        .spawn()
        .map_err(|e| Error::Diarization(format!("Could not start the diarization worker: {e}")))?;
    let deadline = std::env::var("EASYSCRIBE_DIARIZE_TIMEOUT_SEC")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&seconds| seconds > 0)
        .map(|seconds| Instant::now() + Duration::from_secs(seconds));

    let mut answer = None;
    let end = child::wait(child, cancel, |line| {
        match line {
            Some(Line::Err(line)) => reporter.log(&line),
            Some(Line::Out(line)) => match serde_json::from_str(&line) {
                Ok(Message::Progress(fraction)) => reporter.progress(fraction.clamp(0.0, 1.0)),
                Ok(Message::Turns { turns, took_sec }) => {
                    // Do not wait for the exit: a crash or a hang while the
                    // engine closes must not lose a finished result.
                    answer = Some((turns, took_sec));
                    return Err(Error::Cancelled);
                }
                Ok(Message::Error(message)) => return Err(Error::Diarization(message)),
                Err(error) => {
                    return Err(Error::Diarization(format!(
                        "The diarization worker sent invalid JSON ({error}): {line}"
                    )));
                }
            },
            None => {}
        }
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(Error::Diarization(
                "The diarization worker took too long and was stopped.".into(),
            ));
        }
        Ok(())
    });
    if let Some(answer) = answer {
        return Ok(answer);
    }
    let code = end?.code().map_or_else(
        || "terminated by a signal".to_owned(),
        |code| code.to_string(),
    );
    Err(Error::Diarization(format!(
        "The diarization worker stopped with exit code {code}."
    )))
}

/// What the worker prints on stdout, one JSON value a line.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Message {
    Progress(f64),
    Turns { turns: Vec<Turn>, took_sec: f64 },
    Error(String),
}

/// The hidden worker entry point (`easyscribe.exe --worker diarize --wav …`).
/// It writes only JSON lines to stdout; diagnostics go to stderr.
pub fn run_diarize_worker(paths: &Paths, wav: &Path) -> i32 {
    struct JsonReporter;
    impl Reporter for JsonReporter {
        fn progress(&self, fraction: f64) {
            write_worker_line(&Message::Progress(fraction));
        }
        fn log(&self, line: &str) {
            eprintln!("{line}");
        }
    }

    let (message, code) = match diarize(paths, wav, Arc::new(JsonReporter)) {
        Ok((turns, took_sec)) => (Message::Turns { turns, took_sec }, 0),
        Err(error) => (Message::Error(error.to_string()), 1),
    };
    write_worker_line(&message);
    code
}

fn write_worker_line(message: &Message) {
    let mut stdout = std::io::stdout().lock();
    let written = serde_json::to_writer(&mut stdout, message)
        .map_err(std::io::Error::from)
        .and_then(|()| stdout.write_all(b"\n"))
        .and_then(|()| stdout.flush());
    if let Err(error) = written {
        eprintln!("[Diarize] Could not send a result: {error}");
    }
}

fn model_seconds(audio_sec: f64, speech_sec: Option<f64>) -> f64 {
    let speech = speech_sec.map_or(audio_sec, |speech| speech.min(audio_sec));
    START_SECONDS + SEC_PER_AUDIO_SEC * audio_sec + SEC_PER_SPEECH_SEC * speech
}

/// "About 4 minutes" style estimate, rounded the way a person would say it.
pub fn fmt_estimate(seconds: f64) -> String {
    if seconds < 50.0 {
        return "less than a minute".into();
    }
    let minutes = (seconds / 60.0).round_ties_even() as i64;
    if minutes <= 1 {
        return "about 1 minute".into();
    }
    if minutes < 60 {
        return format!("about {minutes} minutes");
    }
    // To the nearest five minutes.
    let rounded = 5 * (minutes as f64 / 5.0).round_ties_even() as i64;
    let (hours, rest) = (rounded / 60, rounded % 60);
    let plural = if hours == 1 { "" } else { "s" };
    if rest == 0 {
        format!("about {hours} hour{plural}")
    } else {
        format!("about {hours} hour{plural} {rest} minutes")
    }
}

/// The labels/clips/shares delivered to the speaker naming panel.
#[derive(Debug, Clone)]
pub struct SpeakerPreview {
    pub speaker_map: std::collections::HashMap<String, String>,
    pub clips: std::collections::HashMap<String, PathBuf>,
    pub shares: std::collections::HashMap<String, f64>,
}

/// A blocking callback implemented by the UI: show the panel, wait for names.
pub trait SpeakerNaming: Send + Sync {
    fn ask(&self, preview: &mut SpeakerPreview) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn bench_diarization_thread_counts() {
        let wav = std::env::var("EASYSCRIBE_BENCH_WAV").unwrap();
        let paths = Paths::discover().unwrap();
        let mut reference: Option<Vec<Turn>> = None;
        for threads in ["1", "4", "8"] {
            // SAFETY: this ignored benchmark is run alone.
            unsafe { std::env::set_var("EASYSCRIBE_NUM_THREADS", threads) };
            let (turns, seconds) = diarize(
                &paths,
                Path::new(&wav),
                Arc::new(crate::report::SilentReporter),
            )
            .unwrap();
            println!(
                "threads={threads} compute={seconds:.2}s turns={}",
                turns.len()
            );
            if let Some(reference) = &reference {
                assert_eq!(reference, &turns, "turn output changed with thread count");
            } else {
                reference = Some(turns);
            }
        }
        // SAFETY: see above.
        unsafe { std::env::remove_var("EASYSCRIBE_NUM_THREADS") };
    }

    #[test]
    fn estimates_read_like_sentences() {
        assert_eq!(fmt_estimate(10.0), "less than a minute");
        assert_eq!(fmt_estimate(60.0), "about 1 minute");
        assert_eq!(fmt_estimate(4.0 * 60.0), "about 4 minutes");
        assert_eq!(fmt_estimate(60.0 * 60.0), "about 1 hour");
        assert_eq!(fmt_estimate(65.0 * 60.0), "about 1 hour 5 minutes");
    }
}
