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

use std::ffi::OsString;
use std::path::Path;
use std::process::exit;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use easyscribe_core::{Paths, diarizer, logger, payload};
use rune::{AppSpec, Tx};

use app::{AppState, Init};

/// Arguments that make `rune` render without opening a window (`snap` builds only).
const SCREENSHOT_FLAGS: [&str; 5] = [
    "--snap",
    "--scene",
    "--list-scenes",
    "--script",
    "--desktop",
];

/// Set before the window opens; the window's `setup` is a plain function pointer.
static FIRST_RUN: AtomicBool = AtomicBool::new(false);
/// Process start time, shared with the UI thread so a first launch can log the
/// same startup timings as a cached launch.
static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Seconds since the process started, for startup timing lines.
pub(crate) fn startup_elapsed() -> f64 {
    PROCESS_START.elapsed().as_secs_f64()
}

/// What this process was started to do. Only [`Launch::Window`] opens the window.
enum Launch {
    /// `--worker diarize --wav <path>`: the child process that finds speakers.
    FindSpeakers { wav: OsString },
    /// `--mcp`
    AgentServer,
    /// `--selftest`
    SelfTest,
    /// `--check-start`
    CheckStart,
    /// `headless` is for screenshot tools: no instance lock, log file or startup dialogs.
    Window { headless: bool },
}

impl Launch {
    /// `Err` says what is wrong with a worker command line.
    fn parse(args: &[OsString]) -> Result<Self, String> {
        // `OsString` keeps a non-Unicode recording path usable.
        let mut rest = args.iter();
        let (mut worker, mut wav) = (None, None);
        while let Some(arg) = rest.next() {
            match arg.to_str() {
                Some("--worker") => worker = Some(rest.next()),
                Some("--wav") => wav = rest.next(),
                _ => {}
            }
        }
        if let Some(mode) = worker {
            let mode = mode.ok_or("--worker needs a mode")?;
            if mode != "diarize" {
                return Err(format!("Unknown worker mode: {}", mode.to_string_lossy()));
            }
            let wav = wav.ok_or("--worker diarize needs --wav <path>")?.clone();
            return Ok(Self::FindSpeakers { wav });
        }
        let has = |flag: &str| args.iter().any(|arg| arg == flag);
        Ok(if has("--mcp") {
            Self::AgentServer
        } else if has("--selftest") {
            Self::SelfTest
        } else if has("--check-start") {
            Self::CheckStart
        } else {
            let screenshot_tool = cfg!(feature = "snap") && SCREENSHOT_FLAGS.into_iter().any(has);
            let headless = screenshot_tool || std::env::var_os("EASYSCRIBE_HEADLESS").is_some();
            Self::Window { headless }
        })
    }
}

fn main() {
    LazyLock::force(&PROCESS_START);
    easyscribe_core::offline::install();
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    match Launch::parse(&args) {
        Ok(Launch::FindSpeakers { wav }) => exit(find_speakers(Path::new(&wav))),
        Ok(Launch::AgentServer) => exit(mcp::run()),
        Ok(Launch::SelfTest) => exit(selftest::run(&tool_paths())),
        // The program files are in place, and nothing more is asked for.
        Ok(Launch::CheckStart) => {
            tool_paths();
        }
        Ok(Launch::Window { headless }) => open_window(headless),
        Err(problem) => {
            eprintln!("{problem}");
            exit(2);
        }
    }
}

fn find_speakers(wav: &Path) -> i32 {
    match Paths::discover() {
        Ok(paths) => diarizer::run_diarize_worker(&paths, wav),
        Err(error) => {
            eprintln!("The diarization worker could not prepare its files: {error}");
            1
        }
    }
}

/// What `--selftest` and `--check-start` need before they run. Never a dialog.
fn tool_paths() -> Paths {
    platform::set_app_identity();
    paths_or_exit(Paths::discover(), true)
}

fn paths_or_exit(paths: easyscribe_core::Result<Paths>, headless: bool) -> Paths {
    paths.unwrap_or_else(|error| {
        let text = format!("EasyScribe could not prepare its program files:\n\n{error}");
        if headless {
            eprintln!("{text}");
        } else {
            dialogs::error("EasyScribe cannot start", &text);
        }
        exit(1)
    })
}

/// Take the instance lock, do what must happen before the window, and show it.
fn open_window(headless: bool) {
    // One GUI instance per user. Without this, a second launch deletes the
    // first one's temp files, offers to recover its live recording, and can
    // extract over the runtime it is using.
    let _instance_lock = (!headless).then(|| {
        payload::acquire_instance_lock().unwrap_or_else(|error| {
            dialogs::error("EasyScribe is already running", &error.to_string());
            exit(0)
        })
    });
    platform::set_app_identity();
    // Start file logging before the payload check. A first launch creates its
    // splash window and unpacks the runtime before `app::startup` runs, so
    // without this the splash, prepare and first-window timings never reach
    // the log. `logger::setup` is idempotent.
    if !headless
        && let Err(error) = logger::setup(&payload::data_root_before_prepare().join("logs"))
    {
        eprintln!("EasyScribe: could not start file logging: {error}");
    }
    // A first launch shows its unpacking progress in the window. Cached
    // launches, development builds and headless snapshots take the direct path.
    let first_run = !headless && payload::needs_prepare().unwrap_or(false);
    let paths = if first_run {
        Paths::at(payload::data_root())
    } else {
        Paths::discover()
    };
    let paths = paths_or_exit(paths, headless);
    if !headless && !first_run {
        app::startup(&paths);
        log::info!(
            "startup: paths ready in {:.3}s, payload prepare {:.3}s",
            startup_elapsed(),
            payload::last_prepare_seconds()
        );
        app::recover_before_ui(&paths);
    }
    FIRST_RUN.store(first_run, Ordering::Relaxed);
    run_window(paths, first_run);
}

fn run_window(paths: Paths, first_run: bool) {
    let cleanup = paths.clone();
    rune::App::new(window_spec())
        .init(move || {
            AppState::new(Init {
                paths,
                preparing: first_run,
            })
        })
        // Mac: a normal title bar. By default the window buttons lie on the tabs.
        .chrome(rune::Chrome {
            full_size_content: false,
            ..rune::Chrome::DEFAULT
        })
        .on_window(move |window| {
            platform::set_window_icon(window);
            log::info!("startup: first window after {:.3}s", startup_elapsed());
            // Start the old-runtime cleanup only once the window exists, so
            // deleting a previous ~1.9 GB runtime never delays the first frame.
            // A first launch cleans up after its own extraction via
            // `adopt_prepared`, so do not queue a second thread before then.
            static CLEANUP: std::sync::Once = std::sync::Once::new();
            if !first_run {
                CLEANUP.call_once(|| {
                    payload::spawn_cleanup(cleanup.data_dir.clone(), cleanup.base_dir.clone());
                    app::spawn_agent_copy(&cleanup);
                    if cfg!(target_os = "macos") {
                        easyscribe_core::openasr::warm_up(cleanup.clone());
                    }
                });
            }
        })
        .on_close(on_close)
        .run();
}

fn window_spec() -> AppSpec<AppState> {
    AppSpec {
        min_size: Some((760.0, 600.0)),
        #[cfg(feature = "snap")]
        scenes: scenes::SCENES,
        fonts: &[
            include_bytes!("../../../assets/fonts/AtkinsonHyperlegibleNext.ttf"),
            include_bytes!("../../../assets/fonts/AtkinsonHyperlegibleMono.ttf"),
        ],
        families: ("Atkinson Hyperlegible Next", "Atkinson Hyperlegible Mono"),
        setup: Some(|s, waker| {
            s.set_waker(waker);
            if FIRST_RUN.load(Ordering::Relaxed) {
                s.begin_prepare();
            }
        }),
        poll: Some(|s, _, _| s.poll()),
        on_key: Some(|s, event, _| s.handle_key(event)),
        ..AppSpec::without_init(
            concat!("EasyScribe ", env!("CARGO_PKG_VERSION")),
            (900.0, initial_height()),
            |s, _| views::view(s),
        )
    }
}

/// Temporary files never outlive a session. Interrupted recordings live in `recordings/` and are handled by
/// the recovery prompt instead.
fn on_close(s: &mut AppState, _tx: &mut Tx) {
    if let Some(cancel) = &s.cancel {
        cancel.cancel();
    }
    logger::clean_temp_files(&s.paths.temp_dir);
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
        // SAFETY: both calls only read numbers from the system.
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
