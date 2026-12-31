//! The agent server: `EasyScribe.exe --mcp` speaks the Model Context Protocol
//! over stdin/stdout so AI apps on this computer can use EasyScribe like a
//! person does. Nothing here opens a network connection (Rule 13).
//!
//! See `docs/AGENT_API.md`.

mod jobs;
mod protocol;
mod tools;
mod workspace;

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub use jobs::{JobSpec, Pipeline};
pub use protocol::serve;
pub use workspace::Workspace;

use crate::report::{CancelToken, Reporter};
use crate::settings::Settings;
use crate::{Paths, Result, TranscriptionEngine};

/// What the app hands the server once its program files are ready.
pub struct Prepared {
    pub paths: Paths,
    /// A reason EasyScribe cannot transcribe on this PC (missing files, an
    /// unsupported processor), shown by `get_status` and to every job.
    pub problem: Option<String>,
    pub pipeline: Arc<dyn Pipeline>,
    /// Kept alive while the server runs; removed when it stops.
    pub workspace: Option<Workspace>,
}

/// Runs the real extract → transcribe steps, the same as the window.
pub struct MediaPipeline {
    paths: Paths,
    engine: TranscriptionEngine,
}

impl MediaPipeline {
    pub fn new(paths: Paths) -> Self {
        Self {
            engine: TranscriptionEngine::new(paths.clone()),
            paths,
        }
    }
}

impl Pipeline for MediaPipeline {
    fn run(&self, spec: &JobSpec, cancel: &CancelToken, reporter: Arc<dyn Reporter>) -> Result<()> {
        crate::transcriber::transcribe_media(
            &self.paths,
            &self.engine,
            &spec.input,
            &spec.output,
            spec.timestamps,
            spec.find_speakers,
            cancel,
            &reporter,
        )
        .map(|_| ())
    }
}

/// Everything the tools need once EasyScribe is ready. Fields drop in order:
/// the queue stops its worker before the temp folder is removed.
pub(crate) struct Runtime {
    pub paths: Paths,
    pub problem: Option<String>,
    pub queue: jobs::JobQueue,
    pub speakers_available: bool,
    pub engine: String,
    _workspace: Option<Workspace>,
}

impl Runtime {
    fn new(prepared: Prepared) -> Self {
        let settings_file = prepared.paths.settings_file.clone();
        let access: jobs::AccessCheck =
            Arc::new(move || Settings::load(&settings_file).load_agent_access());
        let paths = prepared.paths;
        let engine = if crate::openasr::is_available(&paths) {
            crate::openasr::ENGINE_LABEL.to_string()
        } else if crate::whispercpp::is_available(&paths) {
            format!("whisper.cpp ({})", crate::whispercpp::engine_label(&paths))
        } else {
            "sherpa-onnx (CPU)".to_string()
        };
        Self {
            speakers_available: paths.diarization_available(),
            engine,
            problem: prepared.problem,
            queue: jobs::JobQueue::start(prepared.pipeline, access),
            paths,
            _workspace: prepared.workspace,
        }
    }

    pub fn access_enabled(&self) -> bool {
        Settings::load(&self.paths.settings_file).load_agent_access()
    }

    pub fn settings(&self) -> Settings {
        Settings::load(&self.paths.settings_file)
    }
}

enum Readiness {
    Preparing,
    Ready(Arc<Runtime>),
    Failed(String),
}

/// Shared server state. The handshake is answered at once; the program files
/// are made ready on a background thread (a first run unpacks them).
pub(crate) struct Context {
    state: Mutex<Readiness>,
    changed: Condvar,
}

impl Context {
    pub fn preparing() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(Readiness::Preparing),
            changed: Condvar::new(),
        })
    }

    #[cfg(test)]
    pub fn ready(prepared: Prepared) -> Arc<Self> {
        let context = Self::preparing();
        context.finish(Ok(prepared));
        context
    }

    pub fn finish(&self, result: std::result::Result<Prepared, String>) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !matches!(*state, Readiness::Preparing) {
            // The agent left while EasyScribe was getting ready.
            return;
        }
        *state = match result {
            Ok(prepared) => Readiness::Ready(Arc::new(Runtime::new(prepared))),
            Err(error) => {
                log::error!("Agent server could not prepare EasyScribe: {error}");
                Readiness::Failed(error)
            }
        };
        drop(state);
        self.changed.notify_all();
    }

    /// The runtime, waiting up to `wait` while EasyScribe gets ready.
    pub fn runtime(&self, wait: Duration) -> std::result::Result<Arc<Runtime>, String> {
        let deadline = Instant::now() + wait;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            match &*state {
                Readiness::Ready(runtime) => return Ok(runtime.clone()),
                Readiness::Failed(error) => {
                    return Err(format!("EasyScribe could not start: {error}"));
                }
                Readiness::Preparing => {}
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(tools::STILL_PREPARING.to_string());
            }
            state = self
                .changed
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Stop the job worker, cancelling its jobs. Calls already received still
    /// get their answers; the temp folder goes with the last runtime handle.
    pub fn shutdown(&self) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let runtime = match &*state {
            Readiness::Ready(runtime) => Some(runtime.clone()),
            Readiness::Preparing => {
                *state = Readiness::Failed("EasyScribe's agent server is stopping.".into());
                None
            }
            Readiness::Failed(_) => None,
        };
        drop(state);
        self.changed.notify_all();
        if let Some(runtime) = runtime {
            runtime.queue.shutdown();
        }
    }
}
