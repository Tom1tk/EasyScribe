//! File transcription through the bundled `openasr` child process (Cohere
//! Transcribe 2.0 Nano).
//!
//! The model returns text without times and is most accurate on short clips,
//! so the recording is cut at its pauses. Each piece's text is then split where
//! a sentence ends at a pause, which keeps two voices in separate segments.
//! A child process means a crash cannot take the app down and Stop is a process
//! kill.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::child::{self, Line};
use crate::config::{VAD_CHUNK_SAMPLES as WINDOW, VAD_SAMPLE_RATE};
use crate::gpu::{self, SpeechDevice};
use crate::model::Segment;
use crate::report::CancelToken;
use crate::settings::Settings;
use crate::{Error, Paths, Reporter, Result};

const RATE: usize = VAD_SAMPLE_RATE as usize;
/// Speech shorter than this is joined to what follows: the model mishears short
/// remarks without context.
const MIN_PIECE: usize = 7 * RATE;
const MAX_PIECE: usize = 12 * RATE;
/// Pauses up to this length stay in the audio; the middle of longer ones is skipped.
const LONG_PAUSE: usize = 2 * RATE;
/// Below this peak a recording is digital silence, where the model invents text.
const SILENCE_PEAK: f32 = 0.01;
/// A graphics driver can hang for ever instead of failing. Decoding one piece takes
/// a second or so on any card that is used, and loading the model a few more.
const GRAPHICS_STALL: Duration = Duration::from_secs(90);
/// Work folders start with this, so a crash's leftovers are found at startup.
pub(crate) const WORK_PREFIX: &str = "speech-";

pub const ENGINE_LABEL: &str = "Cohere Transcribe 2.0 Nano";

/// A start and end, in samples.
type Span = (usize, usize);

/// One stretch of audio to decode, and the speech between its pauses.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Piece {
    audio: Span,
    speech: Vec<Span>,
}

/// Holds private audio and text, so it goes on success, failure and Stop.
struct WorkDir(PathBuf);

impl Drop for WorkDir {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.0) {
            log::warn!("Could not remove the speech work folder: {error}");
        }
    }
}

impl WorkDir {
    fn new(paths: &Paths) -> Result<Self> {
        let work = Self(
            paths
                .temp_dir
                .join(format!("{WORK_PREFIX}{}", uuid::Uuid::new_v4().simple())),
        );
        for name in ["in", "out", "home"] {
            std::fs::create_dir_all(work.0.join(name))?;
        }
        Ok(work)
    }
}

static WARMING_UP: AtomicBool = AtomicBool::new(false);

/// Start the speech program once in the background. Its first start on a Mac
/// compiles the graphics code, 22 to 37 s when measured. macOS keeps the
/// result, and the next start takes 0.1 s.
pub fn warm_up(paths: Paths) {
    WARMING_UP.store(true, Ordering::Relaxed);
    std::thread::spawn(move || {
        let started = Instant::now();
        let result = WorkDir::new(&paths).and_then(|work| {
            command(&paths, &work.0)
                .arg("doctor")
                .spawn()
                .map_err(could_not_start)
                .and_then(|child| {
                    child::wait(child, &CancelToken::new(), |_| {
                        stop_after(GRAPHICS_STALL, started)
                    })
                })
        });
        WARMING_UP.store(false, Ordering::Relaxed);
        let seconds = started.elapsed().as_secs_f64();
        match result {
            Ok(status) => log::info!("Speech program warmed up in {seconds:.1}s ({status})"),
            Err(error) => log::warn!("Speech program warm-up failed: {error}"),
        }
    });
}

/// A second start during the warm-up would compile everything again.
fn wait_for_warm_up(cancel: &CancelToken, reporter: &Arc<dyn Reporter>) -> Result<()> {
    if WARMING_UP.load(Ordering::Relaxed) {
        reporter.log("[Transcribe] Preparing the graphics card. Only the first time takes long…");
    }
    let started = Instant::now();
    while WARMING_UP.load(Ordering::Relaxed) && started.elapsed() < GRAPHICS_STALL {
        cancel.check()?;
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

pub fn transcribe_file(
    paths: &Paths,
    audio_path: &Path,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
) -> Result<Vec<Segment>> {
    cancel.check()?;
    check_input(paths, audio_path)?;
    reporter.log("[Transcribe] Checking for speech…");
    let pieces = find_pieces(paths, audio_path, cancel)?;
    if pieces.is_empty() {
        reporter.progress(1.0);
        reporter.log("[Transcribe] No speech found. Nothing to transcribe.");
        return Ok(Vec::new());
    }

    let work = WorkDir::new(paths)?;
    write_pieces(audio_path, &pieces, &work.0.join("in"), cancel)?;
    wait_for_warm_up(cancel, reporter)?;
    let device = choose_device(paths, &work.0, cancel, reporter)?;
    reporter.log(&format!("[Transcribe] {ENGINE_LABEL} on {device}"));
    match run(paths, &work.0, &pieces, &device, cancel, reporter) {
        Err(error) if device != Device::Processor && !matches!(error, Error::Cancelled) => {
            log::warn!("The graphics card failed: {error}");
            reporter.log("[Transcribe] The graphics card failed. Using the processor…");
            let out = work.0.join("out");
            std::fs::remove_dir_all(&out)?;
            std::fs::create_dir(&out)?;
            run(
                paths,
                &work.0,
                &pieces,
                &Device::Processor,
                cancel,
                reporter,
            )?;
        }
        result => result?,
    }
    read_segments(&work.0.join("out"), &pieces)
}

fn check_input(paths: &Paths, audio_path: &Path) -> Result<()> {
    let missing = paths.validate_models();
    if !missing.is_empty() {
        return Err(Error::ModelNotFound(missing.join("\n")));
    }
    let rate = crate::audio::wav_sample_rate(audio_path)
        .map_err(|e| Error::Transcription(format!("Could not load audio: {e}")))?;
    if rate != VAD_SAMPLE_RATE {
        return Err(Error::Transcription(format!(
            "The speech model needs 16 kHz audio, got {rate} Hz"
        )));
    }
    // The pieces are a second copy of the audio.
    let needed = std::fs::metadata(audio_path)?.len();
    if crate::outputs::free_space(&paths.temp_dir).is_some_and(|free| free < needed) {
        return Err(Error::Transcription(format!(
            "Not enough disk space for temporary files: {} MB needed",
            needed.div_ceil(1024 * 1024)
        )));
    }
    Ok(())
}

/// The text of every piece, in order.
fn read_segments(out: &Path, pieces: &[Piece]) -> Result<Vec<Segment>> {
    let mut segments = Vec::new();
    for (index, piece) in pieces.iter().enumerate() {
        let text = std::fs::read_to_string(text_file(out, index)).map_err(|e| {
            Error::Transcription(format!(
                "The speech model returned nothing for the part at {}: {e}",
                crate::ffmpeg::fmt_duration(piece.audio.0 as f64 / RATE as f64)
            ))
        })?;
        segments.extend(split_at_pauses(text.trim(), &piece.speech));
    }
    Ok(add_opening_quotes(segments))
}

/// Where the speech program writes the text of `in/<index>.wav`.
fn text_file(out: &Path, index: usize) -> PathBuf {
    out.join(format!("{index:06}.wav.txt"))
}

/// The model sometimes writes only the closing mark of a quotation. The opening
/// one goes where that sentence starts, unless the place is unclear.
fn add_opening_quotes(segments: Vec<Segment>) -> Vec<Segment> {
    let mut open = false;
    segments
        .into_iter()
        .map(|segment| {
            let mut text = String::with_capacity(segment.text.len() + 1);
            for c in segment.text.chars() {
                if c == '"' {
                    let opens = text.chars().next_back().is_none_or(|p| " (".contains(p));
                    // 6" is a size, not the end of a quotation.
                    let size = text.ends_with(|p: char| p.is_ascii_digit());
                    if !opens && !open && !size {
                        let start = sentence_start(&text);
                        if !text[start..].contains('"') {
                            text.insert(start, '"');
                        }
                    }
                    open = opens;
                }
                text.push(c);
            }
            Segment { text, ..segment }
        })
        .collect()
}

fn sentence_start(text: &str) -> usize {
    const TITLES: [&str; 5] = ["Mr.", "Mrs.", "Ms.", "Dr.", "St."];
    text.match_indices(' ')
        .map(|(space, _)| space)
        .rfind(|&space| {
            let before = &text[..space];
            before.trim_end_matches('"').ends_with(['.', '?', '!'])
                && !TITLES.iter().any(|title| before.ends_with(title))
        })
        .map_or(0, |space| space + 1)
}

/// Start a new segment where a sentence ends close to a pause. The model gives
/// no times, so a sentence's end is estimated from its share of the text.
fn split_at_pauses(text: &str, speech: &[Span]) -> Vec<Segment> {
    const TOLERANCE: f64 = RATE as f64;
    if text.is_empty() || speech.is_empty() {
        return Vec::new();
    }
    let seconds = |sample: usize| sample as f64 / RATE as f64;
    let spoken: usize = speech.iter().map(|(start, end)| end - start).sum();
    let (mut segments, mut from, mut first) = (Vec::new(), 0, 0);
    let sentence_ends = text
        .match_indices(['.', '?', '!'])
        .map(|(index, _)| index + 1)
        .filter(|&end| text[end..].starts_with(' '));
    for end in sentence_ends {
        let estimate = spoken as f64 * end as f64 / text.len() as f64;
        let mut heard = 0;
        let nearest = speech[..speech.len() - 1]
            .iter()
            .enumerate()
            .map(|(index, (start, end))| {
                heard += end - start;
                (index, (heard as f64 - estimate).abs())
            })
            .filter(|&(index, distance)| index >= first && distance <= TOLERANCE)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((last, _)) = nearest {
            segments.push(Segment::new(
                seconds(speech[first].0),
                seconds(speech[last].1),
                text[from..end].trim(),
            ));
            (from, first) = (end, last + 1);
        }
    }
    segments.push(Segment::new(
        seconds(speech[first].0),
        seconds(speech[speech.len() - 1].1),
        text[from..].trim(),
    ));
    segments
}

/// Find the speech and choose where to cut, reading the file in small blocks.
fn find_pieces(paths: &Paths, audio_path: &Path, cancel: &CancelToken) -> Result<Vec<Piece>> {
    let mut detector = crate::sherpa_engine::build_vad_with(paths, 60.0, 0.4, 0.16, 0.25)?;
    let mut speech = Vec::new();
    let mut levels = Vec::new();
    let mut peak = 0.0_f32;
    let mut total = 0;
    crate::audio::for_each_wav_block(audio_path, WINDOW, |block| {
        cancel.check()?;
        total += block.len();
        peak = block.iter().fold(peak, |peak, s| peak.max(s.abs()));
        levels.push(block.iter().map(|s| s * s).sum::<f32>());
        let mut window = block.to_vec();
        window.resize(WINDOW, 0.0);
        detector.accept_waveform(window);
        crate::sherpa_engine::drain_vad(&mut detector, &mut speech);
        Ok(true)
    })?;
    detector.flush();
    crate::sherpa_engine::drain_vad(&mut detector, &mut speech);
    if speech.is_empty() && peak >= SILENCE_PEAK {
        // The detector can miss quiet speech. Decode everything rather than
        // hand back an empty transcript.
        log::warn!("No speech detected, but the audio is not silent; decoding all of it");
        speech.push((0, total));
    }
    Ok(plan(&speech, &levels, total))
}

/// Turn detected speech into pieces of at most [`MAX_PIECE`], cut in pauses
/// where there is one and at the quietest moment where there is not.
/// `levels` is the energy of each [`WINDOW`] samples.
fn plan(speech: &[Span], levels: &[f32], total: usize) -> Vec<Piece> {
    let mut joined: Vec<Vec<Span>> = Vec::new();
    for &(start, end) in speech {
        let end = end.min(total);
        match joined.last_mut() {
            Some(group)
                if group[group.len() - 1].1 - group[0].0 < MIN_PIECE
                    && start.saturating_sub(group[group.len() - 1].1) < LONG_PAUSE
                    && end - group[0].0 <= MAX_PIECE =>
            {
                group.push((start, end));
            }
            _ => joined.push(vec![(start.min(end), end)]),
        }
    }

    let mut pieces = Vec::new();
    let mut before = 0;
    for (index, group) in joined.iter().enumerate() {
        let (start, end) = (group[0].0, group[group.len() - 1].1);
        let after = joined.get(index + 1).map_or(total, |next| next[0].0);
        let pad = LONG_PAUSE / 2;
        let mut from = start - (start.saturating_sub(before) / 2).min(pad);
        let to = end + (after.saturating_sub(end) / 2).min(pad);
        before = end;
        while from < to {
            let cut = if to - from > MAX_PIECE {
                quietest(levels, from + MAX_PIECE / 2, from + MAX_PIECE)
            } else {
                to
            };
            pieces.push(Piece {
                audio: (from, cut),
                speech: group
                    .iter()
                    .map(|&(start, end)| (start.max(from), end.min(cut)))
                    .filter(|(start, end)| start < end)
                    .collect(),
            });
            from = cut;
        }
    }
    pieces
}

/// The middle of the quietest 0.1 s or so between two sample positions.
fn quietest(levels: &[f32], from: usize, to: usize) -> usize {
    (from.div_ceil(WINDOW) + 1..(to / WINDOW).min(levels.len()) - 1)
        .min_by(|&a, &b| {
            let around = |i: usize| levels[i - 1..=i + 1].iter().sum::<f32>();
            around(a).total_cmp(&around(b))
        })
        .map_or(to, |window| window * WINDOW + WINDOW / 2)
}

fn write_pieces(audio: &Path, pieces: &[Piece], dir: &Path, cancel: &CancelToken) -> Result<()> {
    let (mut next, mut position, mut samples) = (0, 0, Vec::new());
    crate::audio::for_each_wav_block(audio, RATE, |block| {
        cancel.check()?;
        let end = position + block.len();
        while let Some(piece) = pieces.get(next) {
            let (from, to) = (piece.audio.0.max(position), piece.audio.1.min(end));
            if from < to {
                samples.extend(
                    block[from - position..to - position]
                        .iter()
                        .map(|s| (s * 32768.0) as i16),
                );
            }
            if piece.audio.1 > end {
                break;
            }
            crate::audio::write_mono_i16(
                &dir.join(format!("{next:06}.wav")),
                VAD_SAMPLE_RATE,
                &samples,
            )?;
            samples.clear();
            next += 1;
        }
        position = end;
        Ok(next < pieces.len())
    })
}

fn command(paths: &Paths, work: &Path) -> Command {
    let mut command = child::command(&paths.openasr_bin);
    command
        .env("OPENASR_OFFLINE", "1")
        .env("OPENASR_HOME", work.join("home"));
    command
}

/// Where one decode runs.
#[derive(Debug, PartialEq, Eq)]
enum Device {
    Processor,
    /// The card the speech program picks: a separate one comes first.
    AnyCard,
    Card(gpu::Card),
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Processor => write!(f, "the processor"),
            Device::AnyCard => write!(f, "the graphics card"),
            Device::Card(card) => write!(f, "{}", card.name),
        }
    }
}

/// The device chosen in Settings, or the best one.
fn choose_device(
    paths: &Paths,
    work: &Path,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
) -> Result<Device> {
    match Settings::load(&paths.settings_file).load_speech_device() {
        SpeechDevice::Processor => return Ok(Device::Processor),
        SpeechDevice::Card(name) => {
            if let Some(card) = gpu::cards(paths).iter().find(|card| card.name == name) {
                return Ok(Device::Card(card.clone()));
            }
            reporter.log(&format!(
                "[Transcribe] {name} was not found. Choosing automatically."
            ));
        }
        SpeechDevice::Auto => {}
    }
    // Every Mac this runs on has a fast one, and asking means a second slow start.
    Ok(
        if cfg!(target_os = "macos") || has_graphics_card(paths, work, cancel)? {
            Device::AnyCard
        } else {
            Device::Processor
        },
    )
}

/// Graphics built into the processor is slower than the processor itself, so
/// only a separate card counts. `doctor` lists one as `Vulkan0 (gpu, ...)`.
fn has_graphics_card(paths: &Paths, work: &Path, cancel: &CancelToken) -> Result<bool> {
    let child = command(paths, work)
        .arg("doctor")
        .spawn()
        .map_err(could_not_start)?;
    let started = Instant::now();
    let mut found = false;
    let result = child::wait(child, cancel, |line| {
        found |= matches!(line, Some(Line::Out(line)) if line.contains(" (gpu, "));
        stop_after(Duration::from_secs(30), started)
    });
    match result {
        Ok(_) => Ok(found),
        Err(Error::Cancelled) => Err(Error::Cancelled),
        Err(error) => {
            log::warn!("Could not list the graphics cards: {error}");
            Ok(false)
        }
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "map_err passes the error itself"
)]
fn could_not_start(error: std::io::Error) -> Error {
    Error::Transcription(format!("The speech model could not start: {error}"))
}

fn stop_after(limit: Duration, since: Instant) -> Result<()> {
    if since.elapsed() > limit {
        return Err(Error::Transcription(
            "The speech model stopped responding.".into(),
        ));
    }
    Ok(())
}

/// Decode every piece in `work/in` into `work/out`.
fn run(
    paths: &Paths,
    work: &Path,
    pieces: &[Piece],
    device: &Device,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
) -> Result<()> {
    let out = work.join("out");
    let mut command = command(paths, work);
    if let Device::Card(card) = device {
        command.env("GGML_VK_VISIBLE_DEVICES", card.index.to_string());
    }
    let backend = match device {
        Device::Processor => "cpu",
        // These fail without the card, where "auto" would use the processor unsaid.
        Device::Card(_) => "vulkan",
        Device::AnyCard if cfg!(target_os = "macos") => "metal",
        Device::AnyCard => "auto",
    };
    let child = command
        .args(["transcribe", "--offline", "-l", "en", "-f", "text"])
        .args(["--jobs", "1", "--model-pack"])
        .arg(&paths.openasr_model)
        .arg("--output")
        .arg(&out)
        .arg(work.join("in"))
        .env("OPENASR_GGML_BACKEND", backend)
        .env(
            "OPENASR_GGML_CPU_THREADS",
            crate::config::num_threads().to_string(),
        )
        .spawn()
        .map_err(could_not_start)?;

    let last = pieces.last().map_or(1, |piece| piece.audio.1).max(1);
    let mut done = 0;
    let mut moved = Instant::now();
    let mut lines = Vec::new();
    let mut skipped_card = false;
    let status = child::wait(child, cancel, |line| {
        if let Some(Line::Err(line)) = line {
            // "auto" falls back without an error; every piece reports its device.
            if *device != Device::Processor && !skipped_card && line.contains(" backend=cpu ") {
                skipped_card = true;
                reporter.log(
                    "[Transcribe] The graphics card could not be used. Running on the processor",
                );
            }
            lines.push(line);
        }
        // Pieces are decoded in order, one text file each.
        while done < pieces.len() && text_file(&out, done).is_file() {
            done += 1;
            if done == 1 {
                reporter.log("[Transcribe] First part done");
            }
            moved = Instant::now();
            reporter.progress(pieces[done - 1].audio.1 as f64 / last as f64);
        }
        match device {
            Device::Processor => Ok(()),
            Device::AnyCard | Device::Card(_) => stop_after(GRAPHICS_STALL, moved),
        }
    })?;
    if status.success() {
        reporter.progress(1.0);
        return Ok(());
    }
    Err(Error::Transcription(format!(
        "The speech model stopped with code {:?}.\n\n{}",
        status.code(),
        lines[lines.len().saturating_sub(20)..].join("\n")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: usize = RATE;

    #[test]
    fn a_job_waits_for_the_warm_up_and_stop_still_works() {
        let reporter: Arc<dyn Reporter> = Arc::new(crate::report::SilentReporter);
        WARMING_UP.store(true, Ordering::Relaxed);
        let stopped = CancelToken::default();
        stopped.cancel();
        assert!(matches!(
            wait_for_warm_up(&stopped, &reporter),
            Err(Error::Cancelled)
        ));
        let warm_up = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(250));
            WARMING_UP.store(false, Ordering::Relaxed);
        });
        let started = Instant::now();
        wait_for_warm_up(&CancelToken::default(), &reporter).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(200));
        warm_up.join().unwrap();
    }

    #[test]
    fn pieces_keep_short_pauses_skip_long_ones_and_stay_under_the_limit() {
        let total = 100 * S;
        let mut levels = vec![1.0; total / WINDOW];
        levels[60 * S / WINDOW - 1..=60 * S / WINDOW + 1].fill(0.0);
        // A short remark joins its neighbour; 30 s of speech without a pause follows a long one.
        let speech = [
            (S, 2 * S),
            (3 * S, 8 * S),
            (9 * S, 15 * S),
            (50 * S, 80 * S),
        ];
        let pieces = plan(&speech, &levels, total);

        assert_eq!(pieces[0].audio, (S / 2, 8 * S + S / 2));
        assert_eq!(pieces[0].speech, [(S, 2 * S), (3 * S, 8 * S)]);
        assert_eq!(pieces[1].audio, (8 * S + S / 2, 16 * S));
        assert_eq!(pieces[2].audio.0, 49 * S);
        assert_eq!(pieces[2].speech[0].0, 50 * S);
        assert!(pieces[2].audio.1.abs_diff(60 * S) < WINDOW);
        assert_eq!(pieces.last().unwrap().audio.1, 81 * S);
        assert!(pieces.iter().all(|p| p.audio.1 - p.audio.0 <= MAX_PIECE));
        assert!(pieces[2..].windows(2).all(|p| p[0].audio.1 == p[1].audio.0));
        assert!(plan(&[], &levels, total).is_empty());
    }

    #[test]
    fn text_splits_only_where_a_sentence_ends_at_a_pause() {
        let text = "Can you do it? Of course. It is up, by a lot.";
        // Pauses after the question and inside the last sentence.
        let speech = [(S, 3 * S), (4 * S, 7 * S + S / 2), (8 * S, 9 * S)];
        let split = split_at_pauses(text, &speech);
        let read: Vec<_> = split.iter().map(|s| (s.start, s.end, &*s.text)).collect();
        assert_eq!(
            read,
            [
                (1.0, 3.0, "Can you do it?"),
                (4.0, 9.0, "Of course. It is up, by a lot.")
            ]
        );
        assert!(split_at_pauses("", &speech).is_empty());
    }

    #[test]
    fn a_missing_opening_quote_goes_where_its_sentence_starts() {
        let fixed = |texts: &[&str]| -> Vec<String> {
            let segments = texts.iter().map(|t| Segment::new(0.0, 1.0, *t)).collect();
            let fixed = add_opening_quotes(segments);
            fixed.into_iter().map(|s| s.text).collect()
        };
        assert_eq!(
            fixed(&[
                "How many have you had?\" said I, \"to wear them so.\"",
                "He smiled. Just one,\" said he.",
                "Mr. Smith is here,\" she said.",
            ]),
            [
                "\"How many have you had?\" said I, \"to wear them so.\"",
                "He smiled. \"Just one,\" said he.",
                "\"Mr. Smith is here,\" she said.",
            ]
        );
        // Complete, continued in the next segment, a size, and an unclear place.
        let kept = [
            "\"Yes,\" he said. \"No.\"",
            "\"I went home.",
            "Then I slept,\" he said.",
            "A 6\" pipe.",
            "\"Yes,\" he said, no.\"",
        ];
        assert_eq!(fixed(&kept), kept);
    }

    #[test]
    fn written_pieces_hold_exactly_their_own_audio() {
        let dir = std::env::temp_dir().join(format!("es-pieces-{}", uuid::Uuid::new_v4()));
        let audio: Vec<i16> = (0..3 * S).map(|i| (i % 30_000) as i16).collect();
        let source = dir.join("source.wav");
        crate::audio::write_mono_i16(&source, S as u32, &audio).unwrap();
        let ranges = [(100, 900), (900, S + 50), (2 * S, 3 * S)];
        let pieces = ranges.map(|audio| Piece {
            audio,
            speech: vec![audio],
        });
        write_pieces(&source, &pieces, &dir, &CancelToken::new()).unwrap();
        for (index, (from, to)) in ranges.into_iter().enumerate() {
            let mut wav = hound::WavReader::open(dir.join(format!("{index:06}.wav"))).unwrap();
            let read: Vec<i16> = wav.samples().map(|s| s.unwrap()).collect();
            assert_eq!(read, audio[from..to]);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
