//! Transcription jobs started by agents.
//!
//! Jobs run one at a time, in the order they were asked for, on one worker
//! thread: the GPU is shared, so running two at once only makes both slower.
//! Each job keeps the same activity lines a person sees in the log view
//! in memory. Those lines include transcript text, so they are never written
//! to the log file (Rule 2).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::{add, lock};
use crate::model::Status;
use crate::report::{CancelToken, Reporter};
use crate::{Error, Result};

/// The most activity lines one job keeps. Later lines are counted, not kept.
const MAX_LOG_LINES: usize = 50_000;
/// The most transcript text `get_job` returns, in bytes.
const MAX_TRANSCRIPT_BYTES: usize = 2 * 1024 * 1024;

/// What a job asks the pipeline to do.
#[derive(Debug, Clone)]
pub struct JobSpec {
    pub input: PathBuf,
    pub output: PathBuf,
    pub timestamps: bool,
    pub find_speakers: bool,
}

/// The work behind a job. The real one extracts and transcribes; tests use a
/// fake so they run without models.
pub type Pipeline =
    Arc<dyn Fn(&JobSpec, &CancelToken, Arc<dyn Reporter>) -> Result<()> + Send + Sync>;

/// Tells the worker whether agents may still run jobs. Re-read before each
/// job, so turning access off in the window stops jobs that were waiting.
pub type AccessCheck = Arc<dyn Fn() -> bool + Send + Sync>;

enum JobState {
    Queued,
    Running {
        status: Status,
        progress: f64,
        started: Instant,
    },
    Done {
        took: f64,
    },
    Failed {
        error: String,
        progress: f64,
        took: f64,
    },
    Cancelled {
        progress: f64,
        took: Option<f64>,
    },
}

/// A job cancelled while it was still waiting.
const NEVER_STARTED: JobState = JobState::Cancelled {
    progress: 0.0,
    took: None,
};

impl JobState {
    fn name(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running { .. } => "running",
            JobState::Done { .. } => "done",
            JobState::Failed { .. } => "failed",
            JobState::Cancelled { .. } => "cancelled",
        }
    }

    fn is_finished(&self) -> bool {
        !matches!(self, JobState::Queued | JobState::Running { .. })
    }

    /// Status text, progress (0–1), error and seconds taken, as agents see them.
    fn view(&self) -> (&'static str, f64, Option<&str>, Option<f64>) {
        match self {
            JobState::Queued => ("Waiting", 0.0, None, None),
            JobState::Running {
                status, progress, ..
            } => (status.title(), *progress, None, None),
            JobState::Done { took } => (Status::Done.title(), 1.0, None, Some(*took)),
            JobState::Failed {
                error,
                progress,
                took,
            } => (Status::Failed.title(), *progress, Some(error), Some(*took)),
            JobState::Cancelled { progress, took } => {
                (Status::Cancelled.title(), *progress, None, *took)
            }
        }
    }
}

struct Job {
    id: String,
    spec: JobSpec,
    state: JobState,
    log: Vec<String>,
    log_dropped: usize,
    cancel: CancelToken,
}

impl Job {
    fn summary(&self) -> Value {
        let (status, progress, error, took) = self.state.view();
        json!({
            "job_id": self.id,
            "state": self.state.name(),
            "status": status,
            "progress": (progress * 1000.0).round() / 1000.0,
            "input": self.spec.input.display().to_string(),
            "output": self.spec.output.display().to_string(),
            "options": {
                "timestamps": self.spec.timestamps,
                "find_speakers": self.spec.find_speakers,
            },
            "error": error,
            "took_seconds": took.map(|t| (t * 10.0).round() / 10.0),
        })
    }

    fn finish(&mut self, result: Result<()>) {
        let JobState::Running {
            progress, started, ..
        } = self.state
        else {
            return;
        };
        let took = started.elapsed().as_secs_f64();
        self.state = match result {
            Ok(()) => JobState::Done { took },
            Err(Error::Cancelled) => JobState::Cancelled {
                progress,
                took: Some(took),
            },
            Err(error) => JobState::Failed {
                error: error.to_string(),
                progress,
                took,
            },
        };
        if let JobState::Failed { error, .. } = &self.state {
            log::warn!("Agent job {} failed: {error}", self.id);
        } else {
            log::info!("Agent job {} {}", self.id, self.state.name());
        }
    }
}

#[derive(Default)]
struct QueueState {
    jobs: Vec<Job>,
    shutdown: bool,
}

impl QueueState {
    fn job(&self, id: &str) -> Option<&Job> {
        self.jobs.iter().find(|job| job.id == id)
    }

    fn planned_outputs(&self) -> HashSet<PathBuf> {
        self.jobs
            .iter()
            .filter(|job| !job.state.is_finished())
            .map(|job| job.spec.output.clone())
            .collect()
    }

    fn next_queued(&self) -> Option<usize> {
        self.jobs
            .iter()
            .position(|job| matches!(job.state, JobState::Queued))
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<QueueState>,
    changed: Condvar,
}

impl Shared {
    fn update(&self, index: usize, change: impl FnOnce(&mut Job)) {
        if let Some(job) = lock(&self.state).jobs.get_mut(index) {
            change(job);
        }
        self.changed.notify_all();
    }

    /// Wait for the next job and mark it running. `None` once shut down.
    fn start_next(&self) -> Option<(usize, String, JobSpec, CancelToken)> {
        let mut state = self
            .changed
            .wait_while(lock(&self.state), |state| {
                !state.shutdown && state.next_queued().is_none()
            })
            .unwrap_or_else(PoisonError::into_inner);
        if state.shutdown {
            return None;
        }
        let index = state.next_queued()?;
        let planned = state.planned_outputs();
        let job = state.jobs.get_mut(index)?;
        // Something may have created the planned file while the job waited.
        // Never write over it.
        if job.spec.output.exists() {
            job.spec.output = free_output_path(job.spec.output.clone(), &planned);
        }
        job.state = JobState::Running {
            status: Status::LoadingModel,
            progress: 0.0,
            started: Instant::now(),
        };
        let next = (index, job.id.clone(), job.spec.clone(), job.cancel.clone());
        drop(state);
        self.changed.notify_all();
        Some(next)
    }
}

/// The job queue and its worker thread.
pub struct JobQueue {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl JobQueue {
    pub fn start(pipeline: Pipeline, access: AccessCheck) -> Self {
        let shared = Arc::<Shared>::default();
        let worker_shared = shared.clone();
        let worker = std::thread::Builder::new()
            .name("AgentJobs".into())
            .spawn(move || worker_loop(&worker_shared, &pipeline, &access))
            .map_err(|error| log::error!("Could not start the agent job worker: {error}"))
            .ok();
        Self {
            shared,
            worker: Mutex::new(worker),
        }
    }

    /// Outputs of jobs that have not finished yet, so a new job never plans
    /// the same transcript path as one still waiting to be written.
    pub fn planned_outputs(&self) -> HashSet<PathBuf> {
        lock(&self.shared.state).planned_outputs()
    }

    /// Queue a job and return its summary.
    pub fn submit(&self, spec: JobSpec) -> Value {
        let mut state = lock(&self.shared.state);
        let id = format!("job-{}", state.jobs.len() + 1);
        log::info!(
            "Agent job {id} queued: {} (timestamps: {}, speakers: {})",
            file_name(&spec.input),
            spec.timestamps,
            spec.find_speakers
        );
        let job = Job {
            id,
            spec,
            // Once the agent has gone, nothing will run a new job.
            state: if state.shutdown {
                NEVER_STARTED
            } else {
                JobState::Queued
            },
            log: Vec::new(),
            log_dropped: 0,
            cancel: CancelToken::new(),
        };
        let summary = job.summary();
        state.jobs.push(job);
        drop(state);
        self.shared.changed.notify_all();
        summary
    }

    /// Counts of running and waiting jobs.
    pub fn counts(&self) -> (usize, usize) {
        let state = lock(&self.shared.state);
        let running = state
            .jobs
            .iter()
            .filter(|job| matches!(job.state, JobState::Running { .. }))
            .count();
        let queued = state
            .jobs
            .iter()
            .filter(|job| matches!(job.state, JobState::Queued))
            .count();
        (running, queued)
    }

    pub fn list(&self) -> Vec<Value> {
        let state = lock(&self.shared.state);
        state.jobs.iter().map(Job::summary).collect()
    }

    /// Wait until the job finishes or `wait` passes, calling `on_change` with
    /// the progress (0–1) and status each time the queue changes. Returns the
    /// job with its activity lines from `log_from`, or `None` for an unknown id.
    pub fn wait(
        &self,
        id: &str,
        wait: Duration,
        log_from: usize,
        on_change: &mut dyn FnMut(f64, &str),
    ) -> Option<Value> {
        let (state, _) = self
            .shared
            .changed
            .wait_timeout_while(lock(&self.shared.state), wait, |state| {
                let Some(job) = state.job(id) else {
                    return false;
                };
                let (status, progress, ..) = job.state.view();
                on_change(progress, status);
                !job.state.is_finished() && !state.shutdown
            })
            .unwrap_or_else(PoisonError::into_inner);
        state.job(id).map(|job| full_view(job, log_from))
    }

    /// Cancel a waiting or running job. Returns `None` for an unknown id.
    pub fn cancel(&self, id: &str) -> Option<Value> {
        let mut state = lock(&self.shared.state);
        let job = state.jobs.iter_mut().find(|job| job.id == id)?;
        match &mut job.state {
            JobState::Queued => {
                job.state = NEVER_STARTED;
                log::info!("Agent job {id} cancelled before it started");
            }
            JobState::Running { status, .. } => {
                job.cancel.cancel();
                *status = Status::Cancelling;
                log::info!("Agent job {id} cancel requested");
            }
            JobState::Done { .. } | JobState::Failed { .. } | JobState::Cancelled { .. } => {}
        }
        let summary = job.summary();
        drop(state);
        self.shared.changed.notify_all();
        Some(summary)
    }

    /// Cancel everything and wait for the worker to stop. Called when the
    /// agent disconnects.
    pub fn shutdown(&self) {
        let mut state = lock(&self.shared.state);
        state.shutdown = true;
        for job in &mut state.jobs {
            match job.state {
                JobState::Queued => job.state = NEVER_STARTED,
                JobState::Running { .. } => job.cancel.cancel(),
                JobState::Done { .. } | JobState::Failed { .. } | JobState::Cancelled { .. } => {}
            }
        }
        drop(state);
        self.shared.changed.notify_all();
        let worker = lock(&self.worker).take();
        if let Some(worker) = worker {
            // A panic in the worker leaves nothing more to stop.
            drop(worker.join());
        }
    }
}

impl Drop for JobQueue {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn full_view(job: &Job, log_from: usize) -> Value {
    let mut view = job.summary();
    let log = job.log.get(log_from..).unwrap_or_default();
    add(&mut view, "log", json!(log));
    add(&mut view, "next_log_from", json!(job.log.len()));
    if job.log_dropped > 0 {
        add(&mut view, "log_lines_not_kept", json!(job.log_dropped));
    }
    if matches!(job.state, JobState::Done { .. }) {
        let transcript = read_transcript(&job.spec.output)
            .unwrap_or_else(|error| format!("(Could not read the transcript: {error})"));
        add(&mut view, "transcript", json!(transcript));
    }
    view
}

fn read_transcript(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    let kept = bytes.get(..MAX_TRANSCRIPT_BYTES).unwrap_or(&bytes);
    let mut text = String::from_utf8_lossy(kept).into_owned();
    if kept.len() < bytes.len() {
        text.push_str("\n\n[Transcript cut short here. Read the output file for the rest.]");
    }
    Ok(text)
}

fn worker_loop(shared: &Arc<Shared>, pipeline: &Pipeline, access: &AccessCheck) {
    while let Some((index, id, spec, cancel)) = shared.start_next() {
        let result = if access() {
            log::info!("Agent job {id} started: {}", file_name(&spec.input));
            let reporter = Arc::new(JobReporter {
                shared: shared.clone(),
                index,
            });
            pipeline(&spec, &cancel, reporter)
        } else {
            Err(Error::Settings(
                "Agent access was turned off in EasyScribe before this job started.".into(),
            ))
        };
        shared.update(index, |job| job.finish(result));
    }
}

/// Collects a running job's reports in memory only.
struct JobReporter {
    shared: Arc<Shared>,
    index: usize,
}

impl Reporter for JobReporter {
    fn status(&self, next: Status) {
        self.shared.update(self.index, |job| {
            let JobState::Running {
                status, progress, ..
            } = &mut job.state
            else {
                return;
            };
            if !job.cancel.is_cancelled() {
                *status = next;
            }
            // Each step reports its own 0..1, so a new step starts from 0
            // rather than showing the last step's 100%.
            if matches!(
                next,
                Status::ExtractingAudio
                    | Status::Transcribing
                    | Status::IdentifyingSpeakers
                    | Status::WritingTranscript
            ) {
                *progress = 0.0;
            }
        });
    }

    fn progress(&self, fraction: f64) {
        self.shared.update(self.index, |job| {
            if let JobState::Running { progress, .. } = &mut job.state {
                *progress = fraction.clamp(0.0, 1.0);
            }
        });
    }

    fn log(&self, line: &str) {
        self.shared.update(self.index, |job| {
            if job.log.len() < MAX_LOG_LINES {
                job.log.push(line.to_string());
            } else {
                job.log_dropped += 1;
            }
        });
    }
}

/// `path`, or `name (2).txt`, `name (3).txt`, … — the first that is neither
/// planned by another job nor already on disk. Agents never overwrite a file.
pub fn free_output_path(path: PathBuf, planned: &HashSet<PathBuf>) -> PathBuf {
    let mut taken = planned.clone();
    loop {
        let candidate = crate::outputs::unique_output_path(path.clone(), &taken);
        if !candidate.exists() || taken.contains(&candidate) {
            return candidate;
        }
        taken.insert(candidate);
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "?".into())
}

#[cfg(test)]
pub(crate) mod tests;
