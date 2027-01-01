//! The agent server: `EasyScribe.exe --mcp` speaks the Model Context Protocol
//! over stdin/stdout so AI apps on this computer can use EasyScribe like a
//! person does. Nothing here opens a network connection (Rule 1).
//!
//! See `docs/AGENT_API.md`.

mod jobs;
mod protocol;
mod tools;
mod workspace;

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::Value;

pub use jobs::{JobSpec, Pipeline};
pub use protocol::serve;
pub use workspace::Workspace;

use crate::Paths;
use crate::report::{CancelToken, Reporter};
use crate::settings::Settings;

/// What the app hands the server once its program files are ready.
pub struct Prepared {
    pub paths: Paths,
    /// A reason EasyScribe cannot transcribe on this PC (missing files, an
    /// unsupported processor), shown by `get_status` and to every job.
    pub problem: Option<String>,
    pub pipeline: Pipeline,
    /// Kept alive while the server runs; removed when it stops.
    pub workspace: Option<Workspace>,
}

/// Runs the real extract → transcribe steps, the same as the window.
pub fn media_pipeline(paths: Paths) -> Pipeline {
    Arc::new(
        move |spec: &JobSpec, cancel: &CancelToken, reporter: Arc<dyn Reporter>| {
            crate::transcriber::transcribe_media(
                &paths,
                &spec.input,
                &spec.output,
                spec.timestamps,
                spec.find_speakers,
                cancel,
                &reporter,
            )
            .map(|_| ())
        },
    )
}

/// Everything the tools need once EasyScribe is ready. Fields drop in order:
/// the queue stops its worker before the temp folder is removed.
pub(crate) struct Runtime {
    pub paths: Paths,
    pub problem: Option<String>,
    pub queue: jobs::JobQueue,
    /// Whether the user lets agents use EasyScribe, read from the settings file.
    pub access: jobs::AccessCheck,
    pub speakers_available: bool,
    _workspace: Option<Workspace>,
}

impl Runtime {
    fn new(prepared: Prepared) -> Self {
        let paths = prepared.paths;
        let settings_file = paths.settings_file.clone();
        let access: jobs::AccessCheck =
            Arc::new(move || Settings::load(&settings_file).load_agent_access());
        Self {
            speakers_available: paths.diarization_available(),
            problem: prepared.problem,
            queue: jobs::JobQueue::start(prepared.pipeline, access.clone()),
            access,
            paths,
            _workspace: prepared.workspace,
        }
    }

    pub fn settings(&self) -> Settings {
        Settings::load(&self.paths.settings_file)
    }
}

/// Shared server state. The handshake is answered at once; the program files
/// are made ready on a background thread (a first run unpacks them).
pub(crate) struct Context {
    /// `None` while EasyScribe is getting ready.
    state: Mutex<Option<Result<Arc<Runtime>, String>>>,
    changed: Condvar,
}

impl Context {
    pub fn preparing() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(None),
            changed: Condvar::new(),
        })
    }

    #[cfg(test)]
    pub fn ready(prepared: Prepared) -> Arc<Self> {
        let context = Self::preparing();
        context.finish(Ok(prepared));
        context
    }

    pub fn finish(&self, result: Result<Prepared, String>) {
        let mut state = lock(&self.state);
        if state.is_some() {
            // The agent left while EasyScribe was getting ready.
            return;
        }
        *state = Some(
            result
                .map(|prepared| Arc::new(Runtime::new(prepared)))
                .inspect_err(|error| {
                    log::error!("Agent server could not prepare EasyScribe: {error}");
                }),
        );
        drop(state);
        self.changed.notify_all();
    }

    /// The runtime, waiting up to `wait` while EasyScribe gets ready. `None`
    /// if it is still getting ready after that.
    pub fn runtime(&self, wait: Duration) -> Option<Result<Arc<Runtime>, String>> {
        let state = self
            .changed
            .wait_timeout_while(lock(&self.state), wait, |state| state.is_none())
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .clone()?;
        Some(state.map_err(|error| format!("EasyScribe could not start: {error}")))
    }

    /// Stop the job worker, cancelling its jobs. Calls already received still
    /// get their answers; the temp folder goes with the last runtime handle.
    pub fn shutdown(&self) {
        let state = lock(&self.state)
            .get_or_insert_with(|| Err("EasyScribe's agent server is stopping.".into()))
            .clone();
        self.changed.notify_all();
        if let Ok(runtime) = state {
            runtime.queue.shutdown();
        }
    }
}

/// Add a key to a JSON object. (`object["key"] = …` panics on anything else.)
fn add(object: &mut Value, key: &str, value: Value) {
    if let Some(fields) = object.as_object_mut() {
        fields.insert(key.into(), value);
    }
}

/// Lock, carrying on if another thread panicked while it held the lock.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
