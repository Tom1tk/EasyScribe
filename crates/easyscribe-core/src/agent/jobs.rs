//! Transcription jobs started by agents.
//!
//! Jobs run one at a time, in the order they were asked for, on one worker
//! thread: the GPU is shared, so running two at once only makes both slower.
//! Each job keeps the same activity lines a person sees in the log view
//! in memory. Those lines include transcript text, so they are never written
//! to the log file (Rule 13).

use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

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
pub trait Pipeline: Send + Sync + 'static {
    fn run(&self, spec: &JobSpec, cancel: &CancelToken, reporter: Arc<dyn Reporter>) -> Result<()>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn name(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Done => "done",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }

    pub fn is_finished(self) -> bool {
        matches!(
            self,
            JobState::Done | JobState::Failed | JobState::Cancelled
        )
    }
}

struct Job {
    id: String,
    spec: JobSpec,
    state: JobState,
    status: String,
    progress: f64,
    log: Vec<String>,
    log_dropped: usize,
    error: Option<String>,
    started: Option<Instant>,
    took: Option<f64>,
    cancel: CancelToken,
    /// Bumped on every change, so waiters can tell something happened.
    revision: u64,
}

impl Job {
    fn touch(&mut self) {
        self.revision += 1;
    }

    fn summary(&self) -> Value {
        json!({
            "job_id": self.id,
            "state": self.state.name(),
            "status": self.status,
            "progress": (self.progress * 1000.0).round() / 1000.0,
            "input": self.spec.input.display().to_string(),
            "output": self.spec.output.display().to_string(),
            "options": {
                "timestamps": self.spec.timestamps,
                "find_speakers": self.spec.find_speakers,
            },
            "error": self.error,
            "took_seconds": self.took.map(|t| (t * 10.0).round() / 10.0),
        })
    }
}

#[derive(Default)]
struct QueueState {
    jobs: Vec<Job>,
    pending: VecDeque<String>,
    next_id: u64,
    shutdown: bool,
}

impl QueueState {
    fn job_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|job| job.id == id)
    }

    fn job(&self, id: &str) -> Option<&Job> {
        self.jobs.iter().find(|job| job.id == id)
    }
}

struct Shared {
    state: Mutex<QueueState>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn update(&self, id: &str, change: impl FnOnce(&mut Job)) {
        let mut state = self.lock();
        if let Some(job) = state.job_mut(id) {
            change(job);
            job.touch();
        }
        drop(state);
        self.changed.notify_all();
    }
}

/// Tells the worker whether agents may still run jobs. Re-read before each
/// job, so turning access off in the window stops jobs that were waiting.
pub type AccessCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// The job queue and its worker thread.
pub struct JobQueue {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl JobQueue {
    pub fn start(pipeline: Arc<dyn Pipeline>, access: AccessCheck) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(QueueState::default()),
            changed: Condvar::new(),
        });
        let worker_shared = shared.clone();
        let worker = std::thread::Builder::new()
            .name("AgentJobs".into())
            .spawn(move || worker_loop(&worker_shared, pipeline.as_ref(), &access))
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
        self.shared
            .lock()
            .jobs
            .iter()
            .filter(|job| !job.state.is_finished())
            .map(|job| job.spec.output.clone())
            .collect()
    }

    /// Queue a job and return its summary.
    pub fn submit(&self, spec: JobSpec) -> Value {
        let mut state = self.shared.lock();
        state.next_id += 1;
        let id = format!("job-{}", state.next_id);
        log::info!(
            "Agent job {id} queued: {} (timestamps: {}, speakers: {})",
            file_name(&spec.input),
            spec.timestamps,
            spec.find_speakers
        );
        let job = Job {
            id: id.clone(),
            spec,
            state: JobState::Queued,
            status: "Waiting".into(),
            progress: 0.0,
            log: Vec::new(),
            log_dropped: 0,
            error: None,
            started: None,
            took: None,
            cancel: CancelToken::new(),
            revision: 0,
        };
        let mut job = job;
        if state.shutdown {
            // The agent has gone; nothing will run this job.
            job.state = JobState::Cancelled;
            job.status = Status::Cancelled.title().into();
        }
        let summary = job.summary();
        let queued = !state.shutdown;
        state.jobs.push(job);
        if queued {
            state.pending.push_back(id);
        }
        drop(state);
        self.shared.changed.notify_all();
        summary
    }

    /// Counts of running and waiting jobs.
    pub fn counts(&self) -> (usize, usize) {
        let state = self.shared.lock();
        let running = state
            .jobs
            .iter()
            .filter(|job| job.state == JobState::Running)
            .count();
        (running, state.pending.len())
    }

    pub fn list(&self) -> Vec<Value> {
        self.shared.lock().jobs.iter().map(Job::summary).collect()
    }

    /// Wait until the job finishes or `wait` passes, calling `on_change` with
    /// the progress (0–1) and status each time the job changes. Returns the
    /// job with its activity lines from `log_from`, or `None` for an unknown id.
    pub fn wait(
        &self,
        id: &str,
        wait: Duration,
        log_from: usize,
        on_change: &mut dyn FnMut(f64, &str),
    ) -> Option<Value> {
        let deadline = Instant::now() + wait;
        let mut state = self.shared.lock();
        let mut seen = None;
        loop {
            let job = state.job(id)?;
            if seen != Some(job.revision) {
                seen = Some(job.revision);
                on_change(job.progress, &job.status);
            }
            let now = Instant::now();
            if job.state.is_finished() || now >= deadline || state.shutdown {
                return Some(full_view(job, log_from));
            }
            state = self
                .shared
                .changed
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|poison| poison.into_inner())
                .0;
        }
    }

    /// Cancel a waiting or running job. Returns `None` for an unknown id.
    pub fn cancel(&self, id: &str) -> Option<Value> {
        let mut state = self.shared.lock();
        let job = state.job_mut(id)?;
        match job.state {
            JobState::Queued => {
                job.state = JobState::Cancelled;
                job.status = Status::Cancelled.title().into();
                job.touch();
                state.pending.retain(|pending| pending != id);
                log::info!("Agent job {id} cancelled before it started");
            }
            JobState::Running => {
                job.cancel.cancel();
                job.status = Status::Cancelling.title().into();
                job.touch();
                log::info!("Agent job {id} cancel requested");
            }
            _ => {}
        }
        let summary = state.job(id).map(Job::summary);
        drop(state);
        self.shared.changed.notify_all();
        summary
    }

    /// Cancel everything and wait for the worker to stop. Called when the
    /// agent disconnects.
    pub fn shutdown(&self) {
        {
            let mut state = self.shared.lock();
            state.shutdown = true;
            let pending: Vec<String> = state.pending.drain(..).collect();
            for job in &mut state.jobs {
                if pending.contains(&job.id) {
                    job.state = JobState::Cancelled;
                    job.status = Status::Cancelled.title().into();
                } else if job.state == JobState::Running {
                    job.cancel.cancel();
                }
                job.touch();
            }
        }
        self.shared.changed.notify_all();
        let handle = self
            .worker
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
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
    let start = log_from.min(job.log.len());
    view["log"] = json!(job.log[start..]);
    view["next_log_from"] = json!(job.log.len());
    if job.log_dropped > 0 {
        view["log_lines_not_kept"] = json!(job.log_dropped);
    }
    if job.state == JobState::Done {
        view["transcript"] = match read_transcript(&job.spec.output) {
            Ok(text) => json!(text),
            Err(error) => json!(format!("(Could not read the transcript: {error})")),
        };
    }
    view
}

fn read_transcript(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    if bytes.len() <= MAX_TRANSCRIPT_BYTES {
        return Ok(String::from_utf8_lossy(&bytes).into_owned());
    }
    let mut text = String::from_utf8_lossy(&bytes[..MAX_TRANSCRIPT_BYTES]).into_owned();
    text.push_str("\n\n[Transcript cut short here. Read the output file for the rest.]");
    Ok(text)
}

fn worker_loop(shared: &Arc<Shared>, pipeline: &dyn Pipeline, access: &AccessCheck) {
    loop {
        let (id, spec, cancel) = {
            let mut state = shared.lock();
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(id) = state.pending.pop_front() {
                    // Something may have created the planned file while the
                    // job waited. Never write over it.
                    let others: HashSet<PathBuf> = state
                        .jobs
                        .iter()
                        .filter(|job| job.id != id && !job.state.is_finished())
                        .map(|job| job.spec.output.clone())
                        .collect();
                    let Some(job) = state.job_mut(&id) else {
                        continue;
                    };
                    if job.spec.output.exists() {
                        job.spec.output = free_output_path(job.spec.output.clone(), &others);
                    }
                    job.state = JobState::Running;
                    job.status = Status::LoadingModel.title().into();
                    job.started = Some(Instant::now());
                    job.touch();
                    let taken = (id.clone(), job.spec.clone(), job.cancel.clone());
                    break taken;
                }
                state = shared
                    .changed
                    .wait(state)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        };
        shared.changed.notify_all();
        run_one(shared, pipeline, access, &id, &spec, &cancel);
    }
}

fn run_one(
    shared: &Arc<Shared>,
    pipeline: &dyn Pipeline,
    access: &AccessCheck,
    id: &str,
    spec: &JobSpec,
    cancel: &CancelToken,
) {
    let result = if access() {
        log::info!("Agent job {id} started: {}", file_name(&spec.input));
        let reporter: Arc<dyn Reporter> = Arc::new(JobReporter {
            shared: shared.clone(),
            id: id.to_string(),
        });
        pipeline.run(spec, cancel, reporter)
    } else {
        Err(Error::Settings(
            "Agent access was turned off in EasyScribe before this job started.".into(),
        ))
    };
    let (state, status, error) = match result {
        Ok(()) => (JobState::Done, Status::Done, None),
        Err(Error::Cancelled) => (JobState::Cancelled, Status::Cancelled, None),
        Err(error) => (JobState::Failed, Status::Failed, Some(error.to_string())),
    };
    match &error {
        Some(error) => log::warn!("Agent job {id} failed: {error}"),
        None => log::info!("Agent job {id} {}", state.name()),
    }
    shared.update(id, |job| {
        job.state = state;
        job.status = status.title().into();
        job.error = error;
        if state == JobState::Done {
            job.progress = 1.0;
        }
        job.took = job.started.map(|started| started.elapsed().as_secs_f64());
    });
}

/// Collects a running job's reports in memory only.
struct JobReporter {
    shared: Arc<Shared>,
    id: String,
}

impl Reporter for JobReporter {
    fn status(&self, status: Status) {
        self.shared.update(&self.id, |job| {
            if !job.cancel.is_cancelled() {
                job.status = status.title().into();
            }
            // Each step reports its own 0..1, so a new step starts from 0
            // rather than showing the last step's 100%.
            if matches!(
                status,
                Status::ExtractingAudio
                    | Status::Transcribing
                    | Status::IdentifyingSpeakers
                    | Status::WritingTranscript
            ) {
                job.progress = 0.0;
            }
        });
    }

    fn progress(&self, fraction: f64) {
        let fraction = fraction.clamp(0.0, 1.0);
        self.shared.update(&self.id, |job| job.progress = fraction);
    }

    fn log(&self, line: &str) {
        self.shared.update(&self.id, |job| {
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
