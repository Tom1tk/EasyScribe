//! `--selftest`: load every native model once and decode a short local WAV. The release
//! workflow runs this on the packed executable; `--check-start` alone never touches a
//! speech model.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use easyscribe_core::live::{self, LiveEvent};
use easyscribe_core::mic::AudioQueue;
use easyscribe_core::{
    CancelToken, Paths, Reporter, Segment, SilentReporter, audio, config, diarizer, openasr,
    transcript,
};

/// Run every check, write `logs/selftest.txt` and return the exit code.
pub fn run(paths: &Paths) -> i32 {
    let mut log = SelftestLog::new(&paths.logs_dir);
    let code = match checks(paths, &mut log) {
        Ok(()) => log.summary(),
        Err(problem) => {
            log.line(format_args!("{problem}"));
            1
        }
    };
    log.save();
    code
}

/// `Err` means the checks could not start. A failed step is kept in `log` and the next runs.
fn checks(paths: &Paths, log: &mut SelftestLog) -> Result<(), String> {
    let budget = std::env::var("EASYSCRIBE_SELFTEST_BUDGET_SEC")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| *value > 0.0)
        .unwrap_or(180.0);
    let logical = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    log.line(format_args!(
        "info: {logical} logical CPU(s), the speech model uses {} thread(s)",
        config::num_threads()
    ));
    log.failures.extend(paths.validate_models());

    let wav = speech_fixture(paths)?;
    let seconds = audio::wav_duration(&wav).unwrap_or(0.0);
    log.line(format_args!(
        "info: selftest speech: {} ({seconds:.1}s)",
        wav.display()
    ));
    let golden = std::env::var_os("EASYSCRIBE_SELFTEST_TEXT").map_or_else(
        || paths.assets_dir.join("selftest_speech.txt"),
        PathBuf::from,
    );
    let expected = std::fs::read_to_string(golden)
        .map_err(|_| "FAILED: the selftest golden transcript is missing or unreadable")?;

    log.step("speech model", Some(budget), || {
        check_speech(paths, &wav, &expected)
    });
    log.step("speech after 30 s of silence", None, || {
        check_speech_after_silence(paths, &wav, &expected)
    });
    log.step("live words", None, || check_live_words(paths, &wav));
    log.step("speaker diarization", None, || check_speakers(paths, &wav));
    log.step("silence produces no speech", None, || check_silence(paths));
    Ok(())
}

/// `EASYSCRIBE_SELFTEST_WAV`, or the recording shipped with the program.
fn speech_fixture(paths: &Paths) -> Result<PathBuf, String> {
    let (path, complaint) = match std::env::var_os("EASYSCRIBE_SELFTEST_WAV") {
        Some(value) => (
            PathBuf::from(value),
            "FAILED: EASYSCRIBE_SELFTEST_WAV is not a file",
        ),
        None => (
            paths.assets_dir.join("selftest_speech.wav"),
            "FAILED: the selftest speech fixture is missing",
        ),
    };
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!("{complaint}: {}", path.display()))
    }
}

/// The selftest writes the same lines to stdout and to `logs/selftest.txt`.
/// The release exe is a Windows GUI process, so stdout is not visible there;
/// without the file copy the step timings from a packed run are lost.
struct SelftestLog {
    path: PathBuf,
    lines: Vec<String>,
    failures: Vec<String>,
}

impl SelftestLog {
    fn new(logs_dir: &Path) -> Self {
        Self {
            path: logs_dir.join("selftest.txt"),
            lines: Vec::new(),
            failures: Vec::new(),
        }
    }

    fn line(&mut self, args: std::fmt::Arguments<'_>) {
        let line = args.to_string();
        println!("{line}");
        self.lines.push(line);
    }

    /// Run one step and log how it went. `budget` is the most seconds it may take.
    fn step(&mut self, name: &str, budget: Option<f64>, run: impl FnOnce() -> Result<(), String>) {
        let started = Instant::now();
        let result = run();
        let seconds = started.elapsed().as_secs_f64();
        match result {
            Ok(()) => {
                self.line(format_args!("ok: {name} ({seconds:.1}s)"));
                if let Some(budget) = budget
                    && seconds > budget
                {
                    let message =
                        format!("{name} took {seconds:.1}s, over the {budget:.0}s budget");
                    self.line(format_args!("FAILED: {message}"));
                    self.failures.push(message);
                }
            }
            Err(error) => {
                self.line(format_args!("FAILED: {name} ({seconds:.1}s): {error}"));
                self.failures.push(format!("{name}: {error}"));
            }
        }
    }

    /// List what failed and return the exit code.
    fn summary(&mut self) -> i32 {
        if self.failures.is_empty() {
            self.line(format_args!("EasyScribe selftest passed"));
            return 0;
        }
        self.line(format_args!("EasyScribe selftest failed:"));
        for failure in std::mem::take(&mut self.failures) {
            self.line(format_args!("  {failure}"));
        }
        1
    }

    fn save(&self) {
        let mut text = self.lines.join("\n");
        text.push('\n');
        if let Err(error) = std::fs::write(&self.path, text) {
            log::error!(
                "Could not write the selftest log to {}: {error}",
                self.path.display()
            );
        }
    }
}

#[derive(Default)]
struct CaptureReporter(Mutex<Vec<String>>);

impl Reporter for CaptureReporter {
    fn log(&self, line: &str) {
        if let Ok(mut logs) = self.0.lock() {
            logs.push(line.to_owned());
        }
    }
}

fn transcribe(
    paths: &Paths,
    wav: &Path,
    reporter: Arc<dyn Reporter>,
) -> Result<Vec<Segment>, String> {
    openasr::transcribe_file(paths, wav, &CancelToken::new(), &reporter).map_err(|e| e.to_string())
}

/// The graphics card and the processor may write a word or a comma
/// differently, so compare words and allow a few to differ.
fn check_speech(paths: &Paths, wav: &Path, expected: &str) -> Result<(), String> {
    const MOST_WRONG: f64 = 0.15;
    let segments = transcribe(paths, wav, Arc::new(SilentReporter))?;
    let actual = transcript::build_plain_transcript(&segments, false);
    let (want, got) = (words(expected), words(&actual));
    let wrong = word_errors(&want, &got) as f64 / want.len().max(1) as f64;
    if wrong > MOST_WRONG {
        return Err(format!(
            "{:.0}% of the words are wrong\n--- expected ---\n{}\n--- actual ---\n{}",
            wrong * 100.0,
            expected.trim_end(),
            actual.trim_end()
        ));
    }
    Ok(())
}

fn check_speech_after_silence(paths: &Paths, wav: &Path, expected: &str) -> Result<(), String> {
    let (samples, rate) = audio::load_wav_float32(wav).map_err(|e| e.to_string())?;
    let pcm: Vec<i16> = std::iter::repeat_n(0.0, 30 * rate as usize)
        .chain(samples)
        .map(|sample: f32| (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
        .collect();
    let path = paths.temp_dir.join("selftest_silence_then_speech.wav");
    audio::write_mono_i16(&path, rate, &pcm).map_err(|e| e.to_string())?;
    let result = check_speech(paths, &path, expected);
    let _ = std::fs::remove_file(&path);
    result
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// Words added, left out or changed.
fn word_errors(want: &[String], got: &[String]) -> usize {
    let mut row: Vec<usize> = (0..=got.len()).collect();
    for (i, w) in want.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, g) in got.iter().enumerate() {
            let changed = diagonal + usize::from(w != g);
            diagonal = row[j + 1];
            row[j + 1] = changed.min(row[j] + 1).min(diagonal + 1);
        }
    }
    row[got.len()]
}

/// The live model must load and hear some words. It reads this clip poorly,
/// so the words are not compared.
fn check_live_words(paths: &Paths, wav: &Path) -> Result<(), String> {
    let (samples, _) = audio::load_wav_float32(wav).map_err(|e| e.to_string())?;
    let queue = Arc::new(AudioQueue::new(samples.len() / 1600 + 1));
    for chunk in samples.chunks(1600) {
        queue.push_drop_newest(chunk.to_vec());
    }
    let cancel = CancelToken::new();
    cancel.cancel();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = live::load_models(paths)
        .and_then(|models| live::start(models, queue, cancel, tx))
        .map_err(|e| e.to_string())?;
    let heard: usize = rx
        .iter()
        .map(|event| match event {
            LiveEvent::Text(text) => words(&text).len(),
            LiveEvent::Open(_) => 0,
        })
        .sum();
    if worker.join().is_err() || heard < 5 {
        return Err(format!("live words heard only {heard} word(s)"));
    }
    Ok(())
}

/// Find the speakers in the child process, as a real job does.
fn check_speakers(paths: &Paths, wav: &Path) -> Result<(), String> {
    // SAFETY: the selftest runs before the Rune window and its threads exist.
    // The child inherits this deadline, so a hung diarization fails the gate
    // instead of waiting for the CI job timeout.
    unsafe { std::env::set_var("EASYSCRIBE_DIARIZE_TIMEOUT_SEC", "180") };
    let result =
        diarizer::diarize_in_child(paths, wav, &CancelToken::new(), Arc::new(SilentReporter));
    // SAFETY: as above, no other thread uses the environment.
    unsafe { std::env::remove_var("EASYSCRIBE_DIARIZE_TIMEOUT_SEC") };
    let (turns, _) = result.map_err(|e| e.to_string())?;
    if turns.is_empty() {
        return Err("no speaker segments were found".into());
    }
    Ok(())
}

/// Silence must produce an empty transcript and the clear "No speech
/// found" log, never a hallucinated "Thank you." and a long decode.
fn check_silence(paths: &Paths) -> Result<(), String> {
    let path = paths.temp_dir.join("selftest_silence.wav");
    let capture = Arc::new(CaptureReporter::default());
    let result = audio::write_mono_i16(&path, 16_000, &vec![0; 5 * 16_000])
        .map_err(|e| e.to_string())
        .and_then(|()| transcribe(paths, &path, capture.clone()));
    let _ = std::fs::remove_file(&path);
    let segments = result?;
    if !segments.is_empty() {
        return Err(format!("silence produced {} segment(s)", segments.len()));
    }
    let logged = capture
        .0
        .lock()
        .is_ok_and(|lines| lines.iter().any(|line| line.contains("No speech found")));
    if !logged {
        return Err("silence did not log \"No speech found\"".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SelftestLog, word_errors, words};

    #[test]
    fn word_errors_counts_added_missing_and_changed_words() {
        let count = |want: &str, got: &str| word_errors(&words(want), &words(got));
        assert_eq!(count("Up 15%, overall.", "up 15 overall"), 0);
        assert_eq!(count("the north was up", "the south was"), 2);
        assert_eq!(count("", "thank you"), 2);
        assert_eq!(count("hello there", ""), 2);
    }

    #[test]
    fn selftest_log_keeps_step_lines_in_the_file() {
        let dir = std::env::temp_dir().join(format!("easyscribe-selftest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut log = SelftestLog::new(&dir);
        log.line(format_args!("ok: first step (1.2s)"));
        log.line(format_args!("FAILED: second step"));
        log.save();
        let text = std::fs::read_to_string(dir.join("selftest.txt")).unwrap();
        assert!(text.contains("ok: first step (1.2s)"));
        assert!(text.contains("FAILED: second step"));
        assert!(text.ends_with('\n'));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
