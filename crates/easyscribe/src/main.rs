#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

//! EasyScribe 5 — Rune single-window app.
//!
//! Startup resolves the single-exe payload (or a development runtime), imports
//! v3 settings, runs crash recovery and dependency checks, then hands the
//! window to [`views::view`]. The app is fully offline.

mod app;
mod dialogs;
mod legacy;
mod mcp;
mod platform;
#[cfg(feature = "snap")]
mod scenes;
mod selftest;
mod settings_view;
mod theme;
mod views;
mod widgets;
mod workers;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use easyscribe_core::{Paths, payload};
use rune::{AppSpec, Cx, El, Tx, Waker};

use app::{AppState, Init};

static PATHS: OnceLock<Paths> = OnceLock::new();
/// Set before `rune::run`; `AppSpec::init` is a plain function pointer.
static FIRST_RUN: AtomicBool = AtomicBool::new(false);
/// Process start time, shared with the UI thread so a first launch can log the
/// same startup timings as a cached launch.
pub(crate) static PROCESS_START: OnceLock<Instant> = OnceLock::new();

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
        matches!(a.as_str(), "--selftest" | "--check-start")
            || cfg!(feature = "snap")
                && matches!(
                    a.as_str(),
                    "--snap" | "--scene" | "--list-scenes" | "--script" | "--desktop"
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
        std::process::exit(selftest::run(&paths));
    }
    // The program files are in place, and nothing more is asked for.
    if std::env::args().any(|arg| arg == "--check-start") {
        return;
    }

    let cleanup_data = paths.data_dir.clone();
    let cleanup_paths = paths.clone();
    let cleanup_base = paths.base_dir.clone();
    let _ = PATHS.set(paths);
    FIRST_RUN.store(first_run, Ordering::Relaxed);

    let height = initial_height();
    let spec = AppSpec {
        title: concat!("EasyScribe ", env!("CARGO_PKG_VERSION")).into(),
        size: (900.0, height),
        min_size: Some((760.0, 600.0)),
        init,
        view,
        #[cfg(feature = "snap")]
        scenes: scenes::SCENES,
        #[cfg(not(feature = "snap"))]
        scenes: &[],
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
        // Mac: a normal title bar. By default the window buttons lie on the tabs.
        .chrome(rune::Chrome {
            full_size_content: false,
            ..rune::Chrome::DEFAULT
        })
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
                    if cfg!(target_os = "macos") {
                        easyscribe_core::openasr::warm_up(cleanup_paths.clone());
                    }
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

fn init() -> AppState {
    let preparing = FIRST_RUN.load(Ordering::Relaxed);
    let paths = PATHS
        .get()
        .cloned()
        .unwrap_or_else(|| Paths::discover().expect("EasyScribe paths"));
    AppState::new(Init { paths, preparing })
}

fn view(s: &AppState, _cx: &mut Cx<AppState>) -> El {
    views::view(s)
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

/// Temporary files never outlive a session. Interrupted recordings live in `recordings/` and are handled by
/// the recovery prompt instead.
fn on_close(s: &mut AppState, _tx: &mut Tx) {
    if let Some(cancel) = &s.cancel {
        cancel.cancel();
    }
    easyscribe_core::logger::clean_temp_files(&s.paths.temp_dir);
}

/// The window fits the screen: 820 pt at 1080p, 678 pt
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
            (logical - 90.0).clamp(600.0, 820.0)
        }
    }
    #[cfg(not(windows))]
    {
        // Fits a small laptop under a menu bar and a dock.
        720.0
    }
}
