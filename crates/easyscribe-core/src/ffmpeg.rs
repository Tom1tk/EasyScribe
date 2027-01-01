//! Audio extraction through ffmpeg. The `-protocol_whitelist file` restriction
//! is part of the offline guarantee.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::child::{self, Line};
use crate::{CancelToken, Error, Paths, Reporter, Result};

/// Offline/GDPR: let ffmpeg read local files only. Must come before `-i`.
const LOCAL_FILES_ONLY: [&str; 2] = ["-protocol_whitelist", "file"];

/// The user-facing duration format used in logs: `4m 05s`, `1h 02m 03s`.
pub fn fmt_duration(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (h, m, s) = (total / 3600, total % 3600 / 60, total % 60);
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else {
        format!("{m}m {s:02}s")
    }
}

/// Seconds from the `HH:MM:SS.ss` that follows `label`.
fn clock_after(label: &str, line: &str) -> Option<f64> {
    let (_, rest) = line.split_once(label)?;
    let clock = rest.trim_start().split([' ', ',']).next()?;
    clock.split(':').try_fold(0.0, |seconds, part| {
        Some(seconds * 60.0 + part.parse::<f64>().ok()?)
    })
}

/// Convert `input` to a temporary mono 16 kHz PCM WAV.
pub fn extract_audio(
    paths: &Paths,
    input: &Path,
    cancel: &CancelToken,
    reporter: &dyn Reporter,
) -> Result<PathBuf> {
    cancel.check()?;
    validate_ffmpeg(paths)?;
    let log = |message: String| {
        log::info!("{message}");
        reporter.log(&message);
    };
    let temp = paths.temp_wav();
    let result = if is_ready_wav(input) {
        log(format!(
            "[ffmpeg] Already mono 16 kHz PCM WAV — copying directly: {}",
            filename(input)
        ));
        std::fs::copy(input, &temp).map(|_| ()).map_err(Error::from)
    } else {
        convert(paths, input, &temp, cancel, &log)
    };
    match result {
        Ok(()) => Ok(temp),
        Err(error) => {
            remove_temp(&temp);
            Err(error)
        }
    }
}

/// Audio that needs no conversion.
fn is_ready_wav(input: &Path) -> bool {
    hound::WavReader::open(input).is_ok_and(|wav| {
        let wanted = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        wav.spec() == wanted
    })
}

fn convert(
    paths: &Paths,
    input: &Path,
    temp: &Path,
    cancel: &CancelToken,
    log: &impl Fn(String),
) -> Result<()> {
    log(format!(
        "[ffmpeg] Extracting audio → mono 16 kHz PCM WAV: {}",
        filename(input)
    ));
    log(format!("[ffmpeg] Temp file: {}", filename(temp)));
    let child = child::command(&paths.ffmpeg_bin)
        .arg("-y")
        .args(LOCAL_FILES_ONLY)
        .arg("-i")
        .arg(input)
        .args(["-ac", "1", "-ar", "16000", "-vn"])
        .args(["-acodec", "pcm_s16le", "-stats"])
        .arg(temp)
        .spawn()
        .map_err(|e| Error::FfmpegExtraction(format!("Could not start ffmpeg: {e}")))?;

    let mut lines = Vec::new();
    let mut total = None;
    let mut last_progress: Option<(Instant, String)> = None;
    let status = child::wait(child, cancel, |line| {
        let Some(Line::Err(line)) = line else {
            return Ok(());
        };
        if total.is_none() {
            total = clock_after("Duration:", &line);
            if let Some(total) = total {
                log(format!("[ffmpeg] Media duration: {}", fmt_duration(total)));
            }
        }
        if let Some(position) = clock_after("time=", &line) {
            let due = last_progress
                .as_ref()
                .is_none_or(|(at, _)| at.elapsed() >= Duration::from_secs(1));
            if let Some(total) = total.filter(|&total| total > 0.0 && due) {
                let message = format!(
                    "[ffmpeg] Extracting… {} / {}  ({:.0}%)",
                    fmt_duration(position),
                    fmt_duration(total),
                    (position / total * 100.0).min(100.0)
                );
                if last_progress
                    .as_ref()
                    .is_none_or(|(_, last)| *last != message)
                {
                    log(message.clone());
                }
                last_progress = Some((Instant::now(), message));
            }
        } else if is_worth_logging(&line) {
            log(format!("[ffmpeg] {line}"));
        }
        lines.push(line);
        Ok(())
    })?;
    if !status.success() {
        return Err(Error::FfmpegExtraction(format!(
            "ffmpeg exited with code {}.\n\n{}",
            status.code().unwrap_or(-1),
            last_chars(&lines.join("\n"), 800).trim()
        )));
    }
    let size_kb = std::fs::metadata(temp)?.len() / 1024;
    log(format!(
        "[ffmpeg] Extraction complete — {size_kb} KB written to {}",
        filename(temp)
    ));
    Ok(())
}

fn is_worth_logging(line: &str) -> bool {
    let line = line.to_ascii_lowercase();
    !line.starts_with("ffmpeg version")
        && !line.contains("encoder")
        && ["error", "warn", "invalid", "no such", "stream #"]
            .iter()
            .any(|word| line.contains(word))
}

fn last_chars(text: &str, count: usize) -> &str {
    let start = text.char_indices().rev().nth(count - 1);
    start.map_or(text, |(start, _)| &text[start..])
}

/// Temporary audio is private, so a file that stays behind is worth a warning.
pub fn remove_temp(path: &Path) {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            log::warn!("Could not remove a temporary file: {error}");
        }
        _ => {}
    }
}

pub fn validate_ffmpeg(paths: &Paths) -> Result<()> {
    // A bare "ffmpeg" (development fallback) is resolved from PATH.
    if paths.ffmpeg_bin.components().count() == 1 || paths.ffmpeg_bin.is_file() {
        return Ok(());
    }
    Err(Error::FfmpegNotFound(format!(
        "ffmpeg not found at: {}",
        paths.ffmpeg_bin.display()
    )))
}

fn filename(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("?")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_clock_in_ffmpeg_lines() {
        for (label, line, expected) in [
            (
                "Duration:",
                "  Duration: 00:04:05.67, start: 0.000000",
                Some(245.67),
            ),
            ("time=", "size=1kB time=00:00:02.50 bitrate=...", Some(2.5)),
            (
                "time=",
                "size=1kB time=01:02:03.00 bitrate=...",
                Some(3723.0),
            ),
            ("time=", "size=1kB time=N/A bitrate=N/A", None),
            ("Duration:", "  Duration: N/A, start: 0.000000", None),
            ("Duration:", "nope", None),
        ] {
            assert_eq!(clock_after(label, line), expected, "{line}");
        }
    }

    #[test]
    fn formats_durations_like_the_logs() {
        assert_eq!(fmt_duration(245.0), "4m 05s");
        assert_eq!(fmt_duration(3723.0), "1h 02m 03s");
    }

    #[test]
    fn the_last_characters_are_cut_between_letters() {
        assert_eq!(last_chars("añb", 2), "ñb");
        assert_eq!(last_chars("ab", 5), "ab");
    }
}
