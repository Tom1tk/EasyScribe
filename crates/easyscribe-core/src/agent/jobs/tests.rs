use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Writes "hello" to the output after logging a line; waits on `gate`
/// first when one is given, so tests can hold a job in `running`.
pub(crate) struct FakePipeline {
    pub gate: Option<Arc<AtomicBool>>,
    pub fail: bool,
}

impl Pipeline for FakePipeline {
    fn run(&self, spec: &JobSpec, cancel: &CancelToken, reporter: Arc<dyn Reporter>) -> Result<()> {
        reporter.status(Status::Transcribing);
        reporter.log("[Transcribe] Starting");
        reporter.log("hello");
        if let Some(gate) = &self.gate {
            while !gate.load(Ordering::SeqCst) {
                cancel.check()?;
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        cancel.check()?;
        if self.fail {
            return Err(Error::Transcription("broken audio".into()));
        }
        reporter.progress(0.5);
        std::fs::write(&spec.output, "hello")?;
        Ok(())
    }
}

pub(crate) fn always() -> AccessCheck {
    Arc::new(|| true)
}

fn spec(dir: &Path, name: &str) -> JobSpec {
    JobSpec {
        input: dir.join(format!("{name}.wav")),
        output: dir.join(format!("{name}.txt")),
        timestamps: false,
        find_speakers: false,
    }
}

fn wait_done(queue: &JobQueue, id: &str) -> Value {
    queue
        .wait(id, Duration::from_secs(10), 0, &mut |_, _| {})
        .unwrap()
}

#[test]
fn runs_a_job_to_done_with_log_and_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: None,
            fail: false,
        }),
        always(),
    );
    let submitted = queue.submit(spec(dir.path(), "a"));
    assert_eq!(submitted["state"], "queued");
    let id = submitted["job_id"].as_str().unwrap().to_string();
    let done = wait_done(&queue, &id);
    assert_eq!(done["state"], "done");
    assert_eq!(done["status"], "Done");
    assert_eq!(done["progress"], 1.0);
    assert_eq!(done["transcript"], "hello");
    assert_eq!(done["log"], json!(["[Transcribe] Starting", "hello"]));
    assert_eq!(done["next_log_from"], 2);

    let paged = queue.wait(&id, Duration::ZERO, 1, &mut |_, _| {}).unwrap();
    assert_eq!(paged["log"], json!(["hello"]));
}

#[test]
fn free_output_path_skips_existing_and_planned_files() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("talk.txt");
    assert_eq!(free_output_path(base.clone(), &HashSet::new()), base);
    std::fs::write(&base, "mine").unwrap();
    let planned: HashSet<PathBuf> = [dir.path().join("talk (2).txt")].into();
    assert_eq!(
        free_output_path(base.clone(), &planned),
        dir.path().join("talk (3).txt")
    );
}

#[test]
fn a_job_never_writes_over_a_file_made_while_it_waited() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(AtomicBool::new(false));
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: Some(gate.clone()),
            fail: false,
        }),
        always(),
    );
    let first = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let second = queue.submit(spec(dir.path(), "b"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    std::fs::write(dir.path().join("b.txt"), "the user's file").unwrap();
    gate.store(true, Ordering::SeqCst);
    wait_done(&queue, &first);
    let done = wait_done(&queue, &second);
    assert_eq!(
        done["output"],
        dir.path().join("b (2).txt").display().to_string()
    );
    assert_eq!(
        std::fs::read_to_string(dir.path().join("b.txt")).unwrap(),
        "the user's file"
    );
}

#[test]
fn a_failed_job_reports_its_error() {
    let dir = tempfile::tempdir().unwrap();
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: None,
            fail: true,
        }),
        always(),
    );
    let id = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let failed = wait_done(&queue, &id);
    assert_eq!(failed["state"], "failed");
    assert!(failed["error"].as_str().unwrap().contains("broken audio"));
    assert!(failed.get("transcript").is_none());
}

#[test]
fn jobs_run_in_order_and_queued_ones_can_be_cancelled() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(AtomicBool::new(false));
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: Some(gate.clone()),
            fail: false,
        }),
        always(),
    );
    let first = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let second = queue.submit(spec(dir.path(), "b"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let third = queue.submit(spec(dir.path(), "c"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Wait for the first to start; the others must still be queued.
    let deadline = Instant::now() + Duration::from_secs(5);
    while queue.counts().0 == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(queue.counts(), (1, 2));
    assert_eq!(queue.cancel(&second).unwrap()["state"], "cancelled");
    assert_eq!(queue.counts(), (1, 1));
    assert!(queue.planned_outputs().contains(&dir.path().join("c.txt")));
    assert!(!queue.planned_outputs().contains(&dir.path().join("b.txt")));

    gate.store(true, Ordering::SeqCst);
    assert_eq!(wait_done(&queue, &first)["state"], "done");
    assert_eq!(wait_done(&queue, &third)["state"], "done");
    assert!(!dir.path().join("b.txt").exists());
    assert!(queue.cancel("job-99").is_none());
}

#[test]
fn a_running_job_can_be_cancelled() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(AtomicBool::new(false));
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: Some(gate),
            fail: false,
        }),
        always(),
    );
    let id = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let deadline = Instant::now() + Duration::from_secs(5);
    while queue.counts().0 == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(queue.cancel(&id).unwrap()["status"], "Stopping…");
    let stopped = wait_done(&queue, &id);
    assert_eq!(stopped["state"], "cancelled");
    assert_eq!(stopped["status"], "Stopped");
}

#[test]
fn wait_returns_early_and_reports_changes() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(AtomicBool::new(false));
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: Some(gate),
            fail: false,
        }),
        always(),
    );
    let id = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let started = Instant::now();
    let mut changes = 0;
    let view = queue
        .wait(&id, Duration::from_millis(200), 0, &mut |_, _| changes += 1)
        .unwrap();
    assert!(started.elapsed() >= Duration::from_millis(190));
    assert_eq!(view["state"], "running");
    assert!(changes >= 1);
    assert!(
        queue
            .wait("nope", Duration::ZERO, 0, &mut |_, _| {})
            .is_none()
    );
}

#[test]
fn jobs_wait_for_access() {
    let dir = tempfile::tempdir().unwrap();
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: None,
            fail: false,
        }),
        Arc::new(|| false),
    );
    let id = queue.submit(spec(dir.path(), "a"))["job_id"]
        .as_str()
        .unwrap()
        .to_string();
    let view = wait_done(&queue, &id);
    assert_eq!(view["state"], "failed");
    assert!(view["error"].as_str().unwrap().contains("turned off"));
    assert!(!dir.path().join("a.txt").exists());
}

#[test]
fn shutdown_stops_a_running_job() {
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(AtomicBool::new(false));
    let queue = JobQueue::start(
        Arc::new(FakePipeline {
            gate: Some(gate),
            fail: false,
        }),
        always(),
    );
    queue.submit(spec(dir.path(), "a"));
    queue.submit(spec(dir.path(), "b"));
    queue.shutdown();
    let states: Vec<String> = queue
        .list()
        .iter()
        .map(|job| job["state"].as_str().unwrap().to_string())
        .collect();
    assert!(states.iter().all(|s| s == "cancelled"), "{states:?}");
}
