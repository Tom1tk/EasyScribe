#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

//! EasyScribe 4.0.3 — Rune single-window app.
//!
//! Startup resolves the single-exe payload (or a development runtime), imports
//! v3 settings, runs crash recovery and dependency checks, then hands the
//! window to [`views::view`]. The app is fully offline.

mod app;
mod dialogs;
mod legacy;
mod mcp;
mod platform;
mod settings_view;
mod theme;
mod views;
mod widgets;
mod workers;

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use easyscribe_core::{Paths, Status, payload};
use rune::{AppSpec, Cx, El, Tx, Waker};

use app::{AppState, FileEntry, FileState, Init, UiState};

static PATHS: OnceLock<Paths> = OnceLock::new();
/// Set before `rune::run`; `AppSpec::init` is a plain function pointer.
static FIRST_RUN: AtomicBool = AtomicBool::new(false);
/// Process start time, shared with the UI thread so a first launch can log the
/// same startup timings as a cached launch.
pub(crate) static PROCESS_START: OnceLock<Instant> = OnceLock::new();
/// The real window height in points. Layout decisions (file rows, short-window
/// naming, page scroll) must use the same value the window was created with.
static WINDOW_HEIGHT_BITS: AtomicU32 = AtomicU32::new(0);

/// Seconds since the process started, for startup timing lines.
pub(crate) fn startup_elapsed() -> f64 {
    PROCESS_START
        .get()
        .map(|start| start.elapsed().as_secs_f64())
        .unwrap_or(0.0)
}

fn main() {
    let process_start = Instant::now();
    PROCESS_START.set(process_start).ok();
    easyscribe_core::offline::install();
    if let Some(code) = worker_mode() {
        std::process::exit(code);
    }
    if mcp::requested() {
        std::process::exit(mcp::run());
    }
    let headless = std::env::args().any(|a| {
        matches!(
            a.as_str(),
            "--snap" | "--scene" | "--list-scenes" | "--script" | "--desktop" | "--selftest"
        )
    }) || std::env::var_os("EASYSCRIBE_HEADLESS").is_some();

    // One GUI instance per user. Without this, a second launch deletes the
    // first one's temp files, offers to recover its live recording, and can
    // extract over the runtime it is using.
    let _instance_lock = if headless {
        None
    } else {
        match payload::acquire_instance_lock() {
            Ok(file) => Some(file),
            Err(error) => {
                dialogs::error("EasyScribe is already running", &error.to_string());
                std::process::exit(0);
            }
        }
    };

    platform::set_app_identity();

    // Start file logging before the payload check. A first launch creates its
    // splash window and unpacks the runtime before `app::startup` runs, so
    // without this the splash, prepare and first-window timings never reach
    // the log. `logger::setup` is idempotent.
    if !headless {
        let logs_dir = payload::data_root_before_prepare().join("logs");
        if let Err(error) = easyscribe_core::logger::setup(&logs_dir) {
            eprintln!("EasyScribe: could not start file logging: {error}");
        }
    }

    // A first launch shows its unpacking progress in the window. Cached
    // launches, development builds and headless snapshots take the direct path
    // and behave exactly as before.
    let first_run = !headless && payload::needs_prepare().unwrap_or(false);
    let paths = if first_run {
        match Paths::at(payload::data_root()) {
            Ok(paths) => paths,
            Err(error) => {
                dialogs::error(
                    "EasyScribe cannot start",
                    &format!("EasyScribe could not prepare its program files:\n\n{error}"),
                );
                std::process::exit(1);
            }
        }
    } else {
        match Paths::discover() {
            Ok(paths) => paths,
            Err(error) => {
                let text = format!("EasyScribe could not prepare its program files:\n\n{error}");
                if headless {
                    eprintln!("{text}");
                } else {
                    dialogs::error("EasyScribe cannot start", &text);
                }
                std::process::exit(1);
            }
        }
    };

    if !headless && !first_run {
        app::startup(&paths);
        log::info!(
            "startup: paths ready in {:.3}s, payload prepare {:.3}s",
            process_start.elapsed().as_secs_f64(),
            payload::last_prepare_seconds()
        );
        app::recover_before_ui(&paths);
        if let Some(message) = app::startup_error(&paths) {
            dialogs::error("EasyScribe cannot start", &message);
            std::process::exit(1);
        }
        if let Some(problem) = platform::processor_problem() {
            dialogs::error("EasyScribe cannot start", &problem);
            std::process::exit(1);
        }
    }

    if std::env::args().any(|arg| arg == "--selftest") {
        std::process::exit(run_selftest(&paths));
    }

    let cleanup_data = paths.data_dir.clone();
    let cleanup_paths = paths.clone();
    let cleanup_base = paths.base_dir.clone();
    let _ = PATHS.set(paths);
    FIRST_RUN.store(first_run, Ordering::Relaxed);

    let height = initial_height();
    WINDOW_HEIGHT_BITS.store(height.to_bits(), Ordering::Relaxed);
    let spec = AppSpec {
        title: concat!("EasyScribe ", env!("CARGO_PKG_VERSION")).into(),
        size: (900.0, height),
        min_size: Some((760.0, 600.0)),
        init,
        view,
        scenes: SCENES,
        fonts: &[
            include_bytes!("../../../assets/fonts/AtkinsonHyperlegibleNext.ttf"),
            include_bytes!("../../../assets/fonts/AtkinsonHyperlegibleMono.ttf"),
        ],
        families: ("Atkinson Hyperlegible Next", "Atkinson Hyperlegible Mono"),
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
    };
    rune::App::new(spec)
        .on_window(move |window| {
            platform::set_window_icon(window);
            log::info!(
                "startup: first window after {:.3}s",
                process_start.elapsed().as_secs_f64()
            );
            // Start the old-runtime cleanup only once the window exists, so
            // deleting a previous ~1.9 GB runtime never delays the first frame.
            // A first launch cleans up after its own extraction via
            // `adopt_prepared`, so do not queue a second thread before then.
            static CLEANUP: std::sync::Once = std::sync::Once::new();
            if !first_run {
                CLEANUP.call_once(|| {
                    payload::spawn_cleanup(cleanup_data.clone(), cleanup_base.clone());
                    app::spawn_agent_copy(&cleanup_paths);
                });
            }
        })
        .on_close(on_close)
        .run();
}

/// Hidden child-process entry points. The main window is never created.
fn worker_mode() -> Option<i32> {
    // args_os keeps a non-Unicode recording path usable. The old args()
    // iterator panicked before the worker could report an error.
    let mut args = std::env::args_os().skip(1);
    let mut worker = false;
    let mut mode = None;
    let mut wav = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--worker") => {
                worker = true;
                mode = args.next();
            }
            Some("--wav") => wav = args.next(),
            _ => {}
        }
    }
    if !worker {
        return None;
    }
    let Some(mode) = mode else {
        eprintln!("--worker needs a mode");
        return Some(2);
    };
    if mode.to_str() != Some("diarize") {
        eprintln!("Unknown worker mode: {}", mode.to_string_lossy());
        return Some(2);
    }
    let Some(wav) = wav else {
        eprintln!("--worker diarize needs --wav <path>");
        return Some(2);
    };
    let paths = match Paths::discover() {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("The diarization worker could not prepare its files: {error}");
            return Some(1);
        }
    };
    Some(easyscribe_core::diarizer::run_diarize_worker(
        &paths,
        std::path::Path::new(&wav),
    ))
}

/// Load every native model once and decode a short local WAV. The release
/// workflow runs this on the packed executable; `--list-scenes` alone never
/// touches a speech model.
fn run_selftest(paths: &Paths) -> i32 {
    use easyscribe_core::diarizer::DiarizationEngine;
    use easyscribe_core::{CancelToken, SilentReporter, openasr};
    use std::sync::Arc;

    let budget = std::env::var("EASYSCRIBE_SELFTEST_BUDGET_SEC")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| *value > 0.0)
        .unwrap_or(180.0);

    let mut failures: Vec<String> = Vec::new();
    let mut log = SelftestLog::new(&paths.logs_dir);
    macro_rules! note {
        ($($arg:tt)*) => {{
            log.line(format_args!($($arg)*));
        }};
    }
    note!(
        "info: {} logical CPU(s), the speech model uses {} thread(s)",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(0),
        easyscribe_core::config::num_threads()
    );
    for line in paths.validate_models() {
        failures.push(line);
    }

    let fixture = match std::env::var_os("EASYSCRIBE_SELFTEST_WAV") {
        Some(value) => {
            let path = PathBuf::from(value);
            if !path.is_file() {
                note!(
                    "FAILED: EASYSCRIBE_SELFTEST_WAV is not a file: {}",
                    path.display()
                );
                log.save();
                return 1;
            }
            path
        }
        None => {
            let path = paths.assets_dir.join("selftest_speech.wav");
            if !path.is_file() {
                note!(
                    "FAILED: the selftest speech fixture is missing: {}",
                    path.display()
                );
                log.save();
                return 1;
            }
            path
        }
    };
    let seconds = wav_seconds(&fixture).unwrap_or(0.0);
    note!(
        "info: selftest speech: {} ({seconds:.1}s)",
        fixture.display()
    );
    let Some(expected) = expected_transcript(paths) else {
        note!("FAILED: the selftest golden transcript is missing or unreadable");
        log.save();
        return 1;
    };
    let wav = fixture;

    let started = std::time::Instant::now();
    let reporter: Arc<dyn easyscribe_core::Reporter> = Arc::new(SilentReporter);
    let result = openasr::transcribe_file(paths, &wav, &CancelToken::new(), &reporter)
        .and_then(|segments| check_transcript(&segments, &expected));
    report_step(
        &mut log,
        &mut failures,
        "speech model",
        started,
        Some(budget),
        result,
    );

    let started = std::time::Instant::now();
    let result = (|| -> easyscribe_core::Result<()> {
        let (samples, rate) = easyscribe_core::audio::load_wav_float32(&wav)?;
        let mut padded = vec![0.0_f32; 30 * rate as usize];
        padded.extend_from_slice(&samples);
        let pcm: Vec<i16> = padded
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
            .collect();
        let path = paths.temp_dir.join("selftest_silence_then_speech.wav");
        easyscribe_core::audio::write_mono_i16(&path, rate, &pcm)?;
        let segments = openasr::transcribe_file(paths, &path, &CancelToken::new(), &reporter);
        let _ = std::fs::remove_file(&path);
        check_transcript(&segments?, &expected)
    })();
    report_step(
        &mut log,
        &mut failures,
        "speech after 30 s of silence",
        started,
        None,
        result,
    );

    let started = std::time::Instant::now();
    let result = check_live_words(paths, &wav);
    report_step(&mut log, &mut failures, "live words", started, None, result);

    let started = std::time::Instant::now();
    let engine = DiarizationEngine::new(paths.clone());
    let result = require_turns(engine.diarize(&wav, &CancelToken::new(), Arc::new(SilentReporter)));
    report_step(
        &mut log,
        &mut failures,
        "speaker diarization (in-process)",
        started,
        None,
        result,
    );

    let started = std::time::Instant::now();
    // SAFETY: the selftest runs before the Rune window and its threads exist.
    // The child inherits this deadline, so a hung diarization fails the gate
    // instead of waiting for the CI job timeout.
    unsafe { std::env::set_var("EASYSCRIBE_DIARIZE_TIMEOUT_SEC", "180") };
    let result = require_turns(
        easyscribe_core::diarizer::diarize_in_child(
            paths,
            &wav,
            &CancelToken::new(),
            Arc::new(SilentReporter),
        )
        .map(|(turns, _)| turns),
    );
    unsafe { std::env::remove_var("EASYSCRIBE_DIARIZE_TIMEOUT_SEC") };
    report_step(
        &mut log,
        &mut failures,
        "speaker diarization (child process)",
        started,
        None,
        result,
    );

    // Silence must produce an empty transcript and the clear "No speech
    // found" log, never a hallucinated "Thank you." and a long decode.
    let silence = paths.temp_dir.join("selftest_silence.wav");
    let started = std::time::Instant::now();
    let result = write_silence(&silence, 5).and_then(|()| {
        let logs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let capture: Arc<dyn easyscribe_core::Reporter> =
            std::sync::Arc::new(CaptureReporter { logs: logs.clone() });
        let segments = openasr::transcribe_file(paths, &silence, &CancelToken::new(), &capture)?;
        let found = logs
            .lock()
            .map(|lines| lines.iter().any(|line| line.contains("No speech found")))
            .unwrap_or(false);
        if !segments.is_empty() {
            return Err(easyscribe_core::Error::Transcription(format!(
                "silence produced {} segment(s)",
                segments.len()
            )));
        }
        if !found {
            return Err(easyscribe_core::Error::Transcription(
                "silence did not log \"No speech found\"".into(),
            ));
        }
        Ok(())
    });
    let _ = std::fs::remove_file(&silence);
    report_step(
        &mut log,
        &mut failures,
        "silence produces no speech",
        started,
        None,
        result,
    );

    if failures.is_empty() {
        note!("EasyScribe selftest passed");
    } else {
        note!("EasyScribe selftest failed:");
        for failure in &failures {
            note!("  {failure}");
        }
    }
    log.save();
    if failures.is_empty() { 0 } else { 1 }
}

/// The selftest writes the same lines to stdout and to `logs/selftest.txt`.
/// The release exe is a Windows GUI process, so stdout is not visible there;
/// without the file copy the step timings from a packed run are lost.
struct SelftestLog {
    path: PathBuf,
    lines: Vec<String>,
}

impl SelftestLog {
    fn new(logs_dir: &std::path::Path) -> Self {
        Self {
            path: logs_dir.join("selftest.txt"),
            lines: Vec::new(),
        }
    }

    fn line(&mut self, args: std::fmt::Arguments<'_>) {
        let line = args.to_string();
        println!("{line}");
        self.lines.push(line);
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

struct CaptureReporter {
    logs: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl easyscribe_core::Reporter for CaptureReporter {
    fn log(&self, line: &str) {
        if let Ok(mut logs) = self.logs.lock() {
            logs.push(line.to_owned());
        }
    }
}

fn expected_transcript(paths: &Paths) -> Option<String> {
    std::env::var_os("EASYSCRIBE_SELFTEST_TEXT")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let path = paths.assets_dir.join("selftest_speech.txt");
            path.is_file().then_some(path)
        })
        .and_then(|path| std::fs::read_to_string(path).ok())
}

/// The graphics card and the processor may write a word or a comma
/// differently, so compare words and allow a few to differ.
fn check_transcript(
    segments: &[easyscribe_core::Segment],
    expected: &str,
) -> easyscribe_core::Result<()> {
    const MOST_WRONG: f64 = 0.15;
    let actual = easyscribe_core::transcript::build_plain_transcript(segments, false);
    let (want, got) = (words(expected), words(&actual));
    let wrong = word_errors(&want, &got) as f64 / want.len().max(1) as f64;
    if wrong > MOST_WRONG {
        return Err(easyscribe_core::Error::Transcription(format!(
            "{:.0}% of the words are wrong\n--- expected ---\n{}\n--- actual ---\n{}",
            wrong * 100.0,
            expected.trim_end(),
            actual.trim_end()
        )));
    }
    Ok(())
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
fn check_live_words(paths: &Paths, wav: &std::path::Path) -> easyscribe_core::Result<()> {
    use easyscribe_core::live::{self, LiveEvent};
    let (samples, _) = easyscribe_core::audio::load_wav_float32(wav)?;
    let queue = std::sync::Arc::new(easyscribe_core::mic::AudioQueue::new(
        samples.len() / 1600 + 1,
    ));
    for chunk in samples.chunks(1600) {
        queue.push_drop_newest(chunk.to_vec());
    }
    let cancel = easyscribe_core::CancelToken::new();
    cancel.cancel();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = live::start(live::load_models(paths)?, queue, cancel, tx)?;
    let heard: usize = rx
        .iter()
        .map(|event| match event {
            LiveEvent::Text(text) => words(&text).len(),
            LiveEvent::Open(_) => 0,
        })
        .sum();
    if worker.join().is_err() || heard < 5 {
        return Err(easyscribe_core::Error::Transcription(format!(
            "live words heard only {heard} word(s)"
        )));
    }
    Ok(())
}

fn require_turns(
    result: easyscribe_core::Result<Vec<easyscribe_core::Turn>>,
) -> easyscribe_core::Result<()> {
    result.and_then(|turns| {
        if turns.is_empty() {
            Err(easyscribe_core::Error::Diarization(
                "no speaker segments were found".into(),
            ))
        } else {
            Ok(())
        }
    })
}

fn report_step(
    log: &mut SelftestLog,
    failures: &mut Vec<String>,
    name: &str,
    started: std::time::Instant,
    budget: Option<f64>,
    result: easyscribe_core::Result<()>,
) {
    let seconds = started.elapsed().as_secs_f64();
    match result {
        Ok(()) => {
            log.line(format_args!("ok: {name} ({seconds:.1}s)"));
            if let Some(budget) = budget
                && seconds > budget
            {
                let message = format!("{name} took {seconds:.1}s, over the {budget:.0}s budget");
                log.line(format_args!("FAILED: {message}"));
                failures.push(message);
            }
        }
        Err(error) => {
            log.line(format_args!("FAILED: {name} ({seconds:.1}s): {error}"));
            failures.push(format!("{name}: {error}"));
        }
    }
}

fn write_silence(path: &std::path::Path, seconds: u32) -> easyscribe_core::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| easyscribe_core::Error::Transcription(e.to_string()))?;
    for _ in 0..seconds * 16_000 {
        writer
            .write_sample(0_i16)
            .map_err(|e| easyscribe_core::Error::Transcription(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| easyscribe_core::Error::Transcription(e.to_string()))
}

fn wav_seconds(path: &std::path::Path) -> Option<f64> {
    let reader = hound::WavReader::open(path).ok()?;
    let spec = reader.spec();
    let frames = reader.duration() as f64;
    Some(frames / spec.sample_rate as f64)
}

fn init() -> AppState {
    let preparing = FIRST_RUN.load(Ordering::Relaxed);
    let paths = PATHS
        .get()
        .cloned()
        .unwrap_or_else(|| Paths::discover().expect("EasyScribe paths"));
    let bits = WINDOW_HEIGHT_BITS.load(Ordering::Relaxed);
    let window_height = if bits == 0 {
        scene_height()
    } else {
        f32::from_bits(bits)
    };
    AppState::new(Init {
        paths,
        window_height,
        preparing,
    })
}

fn scene_height() -> f32 {
    std::env::var("EASYSCRIBE_WINDOW_HEIGHT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(820.0)
}

fn view(s: &AppState, cx: &mut Cx<AppState>) -> El {
    views::view(s, cx)
}

fn setup(s: &mut AppState, waker: Waker) {
    s.set_waker(waker);
    if FIRST_RUN.load(Ordering::Relaxed) {
        s.begin_prepare();
    }
}

fn poll(s: &mut AppState, _now: f64, _tx: &mut Tx) -> bool {
    s.poll()
}

fn on_key(s: &mut AppState, event: &rune::KeyEvent, _tx: &mut Tx) -> bool {
    s.handle_key(event)
}

/// Python's `atexit` cleanup: temporary WAVs and decoder JSON never outlive a
/// session. Interrupted recordings live in `recordings/` and are handled by
/// the recovery prompt instead.
fn on_close(s: &mut AppState, _tx: &mut Tx) {
    if let Some(cancel) = &s.record_stop {
        cancel.cancel();
    }
    if let Some(cancel) = &s.cancel {
        cancel.cancel();
    }
    easyscribe_core::logger::clean_temp_files(&s.paths.temp_dir);
}

/// The window fits the work area like the Python app: 820 pt at 1080p, 678 pt
/// on a scaled 1366×768 laptop, never below 600.
fn initial_height() -> f32 {
    // Headless scene renders and visual QA use an explicit height even on
    // Windows, where the real screen would otherwise win.
    if let Some(height) = std::env::var("EASYSCRIBE_WINDOW_HEIGHT")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
    {
        return height.clamp(600.0, 820.0);
    }
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetSystemMetrics(index: i32) -> i32;
            fn GetDpiForSystem() -> u32;
        }
        const SM_CYSCREEN: i32 = 1;
        unsafe {
            let screen = GetSystemMetrics(SM_CYSCREEN) as f32;
            let dpi = GetDpiForSystem() as f32;
            let logical = if dpi > 0.0 {
                screen * 96.0 / dpi
            } else {
                screen
            };
            return (logical - 90.0).clamp(600.0, 820.0);
        }
    }
    #[cfg(not(windows))]
    {
        scene_height()
    }
}

// ---------------------------------------------------------------------------
// Visual QA scenes (`cargo run -p easyscribe -- --snap out.png --scene files`)
// ---------------------------------------------------------------------------

type Scene = (&'static str, fn(&mut AppState));

const SCENES: &[Scene] = &[
    ("files-empty", scene_files_empty),
    ("files", scene_files),
    ("running", scene_running),
    ("done", scene_done),
    ("error", scene_error),
    ("record", scene_record),
    ("record-paused", scene_record_paused),
    ("record-details", scene_record_details),
    ("record-live-details", scene_record_live_details),
    ("recording-details", scene_recording_details),
    ("record-mic-menu", scene_record_mic_menu),
    ("recording", scene_recording),
    ("live", scene_live),
    ("naming", scene_naming),
    ("find", scene_find),
    ("settings-agents", scene_settings_agents),
    ("settings-privacy", scene_settings_privacy),
    ("details", scene_details),
    ("preparing", scene_preparing),
];

fn sample_files(s: &mut AppState) {
    s.files = vec![
        file_entry(
            "Team meeting 2026-09-14.m4a",
            29_569_024,
            "/home/user/demo",
            FileState::Done,
        ),
        file_entry(
            "Interview with Sam.mp3",
            12_845_056,
            "/home/user/demo",
            FileState::Done,
        ),
        file_entry(
            "Conference keynote.mp4",
            145_000_000,
            "/home/user/demo",
            FileState::Waiting,
        ),
    ];
}

fn file_entry(name: &str, size: u64, parent: &str, state: FileState) -> FileEntry {
    let mut entry = FileEntry::new(PathBuf::from(parent).join(name));
    entry.state = state;
    entry.display_name = Some(name.to_owned());
    entry.display_size = Some(size);
    entry
}

fn scene_files_empty(s: &mut AppState) {
    s.mode = app::Mode::Files;
    s.ui = UiState::Idle;
    s.activity = None;
    s.files.clear();
}

fn scene_files(s: &mut AppState) {
    scene_files_empty(s);
    sample_files(s);
}

fn scene_running(s: &mut AppState) {
    scene_files_empty(s);
    sample_files(s);
    s.files[0].state = FileState::Done;
    s.files[1].state = FileState::Working;
    s.files[2].state = FileState::Waiting;
    s.ui = UiState::Running;
    let mut activity = app::Activity::new(&s.theme);
    activity.apply_status(Status::Transcribing, &s.theme, true);
    activity.detail = "File 2 of 3: Interview with Sam.mp3".into();
    activity.bar = app::BarMode::Determinate;
    activity.progress = 0.42;
    activity.stop_visible = true;
    activity.stop_enabled = true;
    s.activity = Some(activity);
}

fn scene_done(s: &mut AppState) {
    scene_files_empty(s);
    sample_files(s);
    s.files[2].state = FileState::Done;
    let mut activity = app::Activity::new(&s.theme);
    activity.title = "Transcript ready".into();
    activity.tone = app::Tone::Green;
    activity.bar = app::BarMode::Determinate;
    activity.progress = 1.0;
    activity.bar_color = s.theme.green;
    activity.detail = "Saved in /home/user/demo".into();
    activity.open_transcript = true;
    activity.open_folder = true;
    s.activity = Some(activity);
    s.last_output_folder = Some(PathBuf::from("/home/user/demo"));
    s.last_transcript = Some(PathBuf::from("/home/user/demo/Team meeting 2026-09-14.txt"));
    s.rename_visible = true;
    s.rename_edit = rune::TextEdit::new("Team meeting 2026-09-14");
    s.rename_note = "Renames the transcript. Your original file is not changed.".into();
}

fn scene_error(s: &mut AppState) {
    scene_files_empty(s);
    s.files = vec![file_entry(
        "Damaged recording.wav",
        2_400_000,
        "/home/user/demo",
        FileState::Failed,
    )];
    let mut activity = app::Activity::new(&s.theme);
    activity.title = "Transcription failed".into();
    activity.tone = app::Tone::Crimson;
    activity.bar_color = s.theme.crimson;
    activity.message = Some((
        "Could not transcribe Damaged recording.wav. The file may be damaged or have no sound. Select \"Show details\" to see why.".into(),
        app::MessageKind::Error,
    ));
    activity.try_again = true;
    s.activity = Some(activity);
}

fn scene_record(s: &mut AppState) {
    s.mode = app::Mode::Record;
    s.ui = UiState::Idle;
    s.activity = None;
    s.record_mode = app::RecordMode::Best;
    s.timer_seconds = 0.0;
}

fn scene_recording(s: &mut AppState) {
    scene_record(s);
    s.ui = UiState::Recording;
    s.record_capturing = true;
    s.timer_seconds = 83.0;
    s.level = 0.62;
    s.live_text = app::LISTENING.into();
    let mut activity = app::Activity::new(&s.theme);
    activity.apply_status(Status::Recording, &s.theme, false);
    activity.stop_visible = false;
    activity.bar_color = s.theme.coral;
    s.activity = Some(activity);
}

fn scene_record_paused(s: &mut AppState) {
    scene_recording(s);
    s.record_paused = true;
    s.level = 0.0;
    s.timer_seconds = 47.0;
    if let Some(activity) = &mut s.activity {
        activity.status = Status::Recording;
        activity.title = "Recording paused".into();
        activity.tone = app::Tone::Amber;
        activity.bar = app::BarMode::Idle;
        activity.bar_color = s.theme.amber;
        activity.message = Some((
            "Recording is paused. Select Resume to continue, or Stop recording to save what you have."
                .into(),
            app::MessageKind::Info,
        ));
    }
}

fn scene_live(s: &mut AppState) {
    scene_record(s);
    s.record_mode = app::RecordMode::Live;
    s.ui = UiState::Recording;
    s.record_capturing = true;
    s.timer_seconds = 41.0;
    s.level = 0.35;
    s.live_has_text = true;
    s.live_text = "Welcome everyone. Thanks for joining the quarterly review.\nWe will start with the revenue numbers for the north region.\nThat is excellent news. Can you break down the figures by region?".into();
    let mut activity = app::Activity::new(&s.theme);
    activity.apply_status(Status::Recording, &s.theme, false);
    activity.bar_color = s.theme.coral;
    s.activity = Some(activity);
}

fn scene_find(s: &mut AppState) {
    scene_record(s);
    s.last_recording = Some(PathBuf::from(
        "/home/user/demo/recording_20261021_143207.wav",
    ));
    s.last_transcript = Some(PathBuf::from(
        "/home/user/demo/recording_20261021_143207.txt",
    ));
    s.last_output_folder = Some(PathBuf::from("/home/user/demo"));
    s.last_segments = vec![
        easyscribe_core::Segment::new(0.0, 4.2, "Hello and welcome."),
        easyscribe_core::Segment::new(4.6, 9.1, "Thanks for joining."),
    ];
    let mut activity = app::Activity::new(&s.theme);
    activity.title = "Transcript ready".into();
    activity.tone = app::Tone::Green;
    activity.bar = app::BarMode::Determinate;
    activity.progress = 1.0;
    activity.bar_color = s.theme.green;
    activity.detail = "Saved in /home/user/demo".into();
    activity.open_transcript = true;
    activity.open_folder = true;
    s.activity = Some(activity);
    s.find_card = Some(app::FindCard {
        estimate: "About 6 minutes".into(),
        basis: "Based on 27 min of audio, with 19 min of speech. You can keep using your computer and stop at any time."
            .into(),
    });
    s.rename_visible = true;
    s.rename_edit = rune::TextEdit::new("recording_20261021_143207");
    s.rename_note = "Renames the recording and its transcripts together.".into();
}

fn scene_naming(s: &mut AppState) {
    scene_files_empty(s);
    sample_files(s);
    s.ui = UiState::Running;
    let mut activity = app::Activity::new(&s.theme);
    activity.apply_status(Status::NamingSpeakers, &s.theme, true);
    activity.detail = "Team meeting 2026-09-14.m4a".into();
    s.activity = Some(activity);
    let rows = vec![
        app::NamingRow {
            raw: "SPEAKER_00".into(),
            default_name: "Speaker 1".into(),
            share: Some(0.42),
            clip: Some(PathBuf::from("/tmp/clip0.wav")),
            edit: rune::TextEdit::new(""),
        },
        app::NamingRow {
            raw: "SPEAKER_01".into(),
            default_name: "Speaker 2".into(),
            share: Some(0.31),
            clip: Some(PathBuf::from("/tmp/clip1.wav")),
            edit: rune::TextEdit::new(""),
        },
        app::NamingRow {
            raw: "SPEAKER_02".into(),
            default_name: "Speaker 3".into(),
            share: Some(0.27),
            clip: None,
            edit: rune::TextEdit::new(""),
        },
    ];
    s.naming = Some(app::NamingState { rows, reply: None });
}

fn scene_settings_agents(s: &mut AppState) {
    scene_files(s);
    s.open_settings();
}

fn scene_settings_privacy(s: &mut AppState) {
    scene_settings_agents(s);
    s.set_settings_tab(app::SettingsTab::Privacy);
}

fn scene_preparing(s: &mut AppState) {
    s.mode = app::Mode::Files;
    s.ui = UiState::Idle;
    s.activity = None;
    s.preparing = Some(app::PreparingState {
        stage: "Unpacking the app files".into(),
        progress: 0.43,
        error: None,
    });
}

fn sample_details_log(s: &mut AppState) {
    s.log = vec![
        "".into(),
        "──────────────────────────────────────────────────".into(),
        "[File 1/3] Team meeting 2026-09-14.m4a".into(),
        "[ffmpeg] Extracting audio to 16 kHz mono WAV".into(),
        "[Transcribe] Loading Cohere Transcribe 2.0 Nano".into(),
        "[Transcribe] Using the graphics card".into(),
        "[Transcribe] Transcribed 412 segments".into(),
        "[Output] Writing transcript to: /home/user/demo/Team meeting 2026-09-14.txt".into(),
        "[Done] Saved: /home/user/demo/Team meeting 2026-09-14.txt  (28 KB)".into(),
        "".into(),
        "──────────────────────────────────────────────────".into(),
        "[File 2/3] Interview with Sam.mp3".into(),
        "[ffmpeg] Extracting audio to 16 kHz mono WAV".into(),
    ];
}

fn scene_details(s: &mut AppState) {
    scene_done(s);
    s.details_open = true;
    sample_details_log(s);
}

fn scene_record_details(s: &mut AppState) {
    scene_record(s);
    s.details_open = true;
    sample_details_log(s);
}

fn scene_record_live_details(s: &mut AppState) {
    scene_live(s);
    s.details_open = true;
    sample_details_log(s);
}

fn scene_recording_details(s: &mut AppState) {
    scene_recording(s);
    s.details_open = true;
    sample_details_log(s);
}

fn scene_record_mic_menu(s: &mut AppState) {
    scene_record(s);
    s.mic_menu_open = true;
}

#[cfg(test)]
mod tests {
    use super::SelftestLog;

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
