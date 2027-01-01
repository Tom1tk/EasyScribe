use super::*;

#[test]
fn queue_drops_newest_when_full() {
    let q = AudioQueue::new(1);
    q.push_drop_newest(vec![1.0]);
    assert!(!q.dropped());
    q.push_drop_newest(vec![2.0]);
    assert!(q.dropped());
    assert_eq!(q.try_pop(), Some(vec![1.0]));
    assert_eq!(q.try_pop(), None);
}

#[test]
fn stop_writes_the_recording_to_the_chosen_folder() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path().join("work");
    let dest = dir.path().join("dest");
    std::fs::create_dir_all(&work).unwrap();
    let stem = "recording_20260101_000000";
    let pcm_path = work.join(format!("{stem}.pcm"));
    let json_path = work.join(format!("{stem}.json"));
    let samples: Vec<i16> = (0..1600).map(|i| (i % 100) as i16).collect();
    let mut raw = Vec::with_capacity(samples.len() * 2);
    for sample in &samples {
        raw.extend_from_slice(&sample.to_le_bytes());
    }
    std::fs::write(&pcm_path, raw).unwrap();
    std::fs::write(
        &json_path,
        serde_json::to_string(&RecordingMetadata {
            sample_rate: PCM_SAMPLE_RATE,
            channels: 1,
            bit_depth: 16,
            samples_written: samples.len() as u64,
        })
        .unwrap(),
    )
    .unwrap();

    let mut recorder = MicRecorder::new();
    recorder.pcm_path = Some(pcm_path.clone());
    recorder.json_path = Some(json_path.clone());
    recorder.samples_written = Arc::new(AtomicU64::new(samples.len() as u64));
    recorder.session_stem = Some(stem.into());

    // This also guards the Windows-only `sync_all` failure: the WAV must
    // be reopened for writing before FlushFileBuffers.
    let wav = recorder
        .stop(true, Some(&dest))
        .unwrap()
        .expect("the recording should be converted");
    assert_eq!(wav.parent(), Some(dest.as_path()));
    assert!(!pcm_path.exists());
    assert!(!json_path.exists());
    let reader = hound::WavReader::open(&wav).unwrap();
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.spec().sample_rate, PCM_SAMPLE_RATE);
    assert_eq!(reader.duration() as usize, samples.len());
}

#[test]
fn stop_before_any_audio_discards_the_empty_pair() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path().join("work");
    let dest = dir.path().join("dest");
    std::fs::create_dir_all(&work).unwrap();
    let stem = "recording_20260101_000000";
    let pcm_path = work.join(format!("{stem}.pcm"));
    let json_path = work.join(format!("{stem}.json"));
    std::fs::write(&pcm_path, []).unwrap();
    std::fs::write(
        &json_path,
        serde_json::to_string(&RecordingMetadata {
            sample_rate: PCM_SAMPLE_RATE,
            channels: 1,
            bit_depth: 16,
            samples_written: 0,
        })
        .unwrap(),
    )
    .unwrap();

    let mut recorder = MicRecorder::new();
    recorder.pcm_path = Some(pcm_path.clone());
    recorder.json_path = Some(json_path.clone());
    recorder.samples_written = Arc::new(AtomicU64::new(0));
    recorder.session_stem = Some(stem.into());
    let result = recorder.stop(true, Some(&dest)).unwrap();
    assert!(result.is_none());
    assert!(!pcm_path.exists());
    assert!(!json_path.exists());
    assert!(!dest.exists());
}

struct WriterRun {
    pcm_path: PathBuf,
    json_path: PathBuf,
    samples: u64,
    error: Option<String>,
    ready: std::result::Result<(), String>,
}

/// Run the writer on its own, without a microphone.
fn run_writer(dir: &Path, chunks: Vec<Vec<i16>>) -> WriterRun {
    let pcm_path = dir.join("recording_a.pcm");
    let json_path = dir.join("recording_a.json");
    let samples = Arc::new(AtomicU64::new(0));
    let error = Arc::new(std::sync::Mutex::new(None));
    let (tx, rx) = mpsc::sync_channel(256);
    let (ready_tx, ready_rx) = mpsc::sync_channel(1);
    for chunk in chunks {
        tx.send(chunk).unwrap();
    }
    drop(tx);
    writer_loop(
        rx,
        pcm_path.clone(),
        json_path.clone(),
        samples.clone(),
        Arc::new(AtomicBool::new(false)),
        error.clone(),
        ready_tx,
    );
    WriterRun {
        pcm_path,
        json_path,
        samples: samples.load(Ordering::SeqCst),
        error: error.lock().unwrap().take(),
        ready: ready_rx.recv().unwrap(),
    }
}

#[test]
fn writer_keeps_every_sample_and_describes_them() {
    let dir = tempfile::tempdir().unwrap();
    // More blocks than one sync interval.
    let chunks: Vec<Vec<i16>> = (0..FSYNC_EVERY as i16 + 3).map(|i| vec![i, -i]).collect();
    let run = run_writer(dir.path(), chunks.clone());
    assert_eq!(run.ready, Ok(()));
    assert_eq!(run.error, None);
    let expected: Vec<u8> = chunks
        .concat()
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    assert_eq!(std::fs::read(&run.pcm_path).unwrap(), expected);
    assert_eq!(run.samples as usize, expected.len() / 2);
    assert_eq!(
        std::fs::read_to_string(&run.json_path).unwrap(),
        format!(
            r#"{{"sample_rate":16000,"channels":1,"bit_depth":16,"samples_written":{}}}"#,
            run.samples
        )
    );
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn writer_reports_a_file_it_cannot_create() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(&dir.path().join("missing"), vec![vec![1]]);
    assert!(run.ready.is_err());
    assert!(run.error.is_some());
    assert_eq!(run.samples, 0);
}

#[test]
fn stop_falls_back_to_the_folder_of_the_raw_audio() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    // A file where the folder should be makes the folder unusable.
    let blocked = dir.path().join("blocked");
    std::fs::write(&blocked, "x").unwrap();
    let mut recorder = stopped_recorder(&run);
    let wav = recorder.stop(true, Some(&blocked)).unwrap().unwrap();
    assert_eq!(wav, dir.path().join("recording_a.wav"));
    assert!(!run.pcm_path.exists() && !run.json_path.exists());
}

#[test]
fn a_writer_error_keeps_what_was_recorded_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    let mut recorder = stopped_recorder(&run);
    *recorder.writer_error.lock().unwrap() = Some("disk full".into());
    let wav = recorder.stop(true, None).unwrap().unwrap();
    assert_eq!(hound::WavReader::open(wav).unwrap().duration(), 800);
}

#[test]
fn a_failed_conversion_keeps_the_raw_audio() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    let blocked = dir.path().join("recording_a.wav");
    std::fs::create_dir(&blocked).unwrap();
    let error = stopped_recorder(&run).stop(true, None).unwrap_err();
    assert!(error.to_string().contains("The raw audio is kept in"));
    assert!(run.pcm_path.exists() && run.json_path.exists());
}

fn stopped_recorder(run: &WriterRun) -> MicRecorder {
    let mut recorder = MicRecorder::new();
    recorder.pcm_path = Some(run.pcm_path.clone());
    recorder.json_path = Some(run.json_path.clone());
    recorder.samples_written = Arc::new(AtomicU64::new(run.samples));
    recorder
}

/// The formulas each sample format used before cpal's own conversion did all
/// of them: quiet, middle and full scale must give the same value.
#[test]
fn sample_formats_convert_to_the_same_scale() {
    use cpal::Sample as _;
    fn same<T: cpal::Sample + Copy>(values: &[T], old: impl Fn(T) -> f32)
    where
        f32: cpal::FromSample<T>,
    {
        for value in values {
            let (new, old) = (f32::from_sample(*value), old(*value));
            assert!((new - old).abs() < 1e-6, "{new} {old}");
        }
    }
    same(&[i8::MIN, -1, 0, 1, i8::MAX], |v| v as f32 / 128.0);
    same(&[0_u8, 127, 128, u8::MAX], |v| (v as f32 - 128.0) / 128.0);
    same(&[i16::MIN, -1, 0, 1, i16::MAX], |v| v as f32 / 32768.0);
    same(&[0_u16, 32768, u16::MAX], |v| {
        (v as f32 - 32768.0) / 32768.0
    });
    same(&[i32::MIN, -1, 0, i32::MAX], |v| v as f32 / 2_147_483_648.0);
    same(&[0_u32, 1 << 31, u32::MAX], |v| {
        ((v as f64 - 2_147_483_648.0) / 2_147_483_648.0) as f32
    });
    same(&[i64::MIN, 0, i64::MAX], |v| {
        v as f32 / 9_223_372_036_854_775_808.0
    });
    same(&[0_u64, 1 << 63, u64::MAX], |v| {
        ((v as f64 - 9_223_372_036_854_775_808.0) / 9_223_372_036_854_775_808.0) as f32
    });
    same(&[-1.0_f64, 0.0, 1.0], |v| v as f32);
}

/// Needs a microphone: `cargo test -p easyscribe-core real_microphone -- --ignored`.
/// Checks lengths only; the audio is deleted with its folder.
#[test]
#[ignore = "records from the default microphone"]
fn real_microphone_pauses_resumes_and_starts_again() {
    let dir = tempfile::tempdir().unwrap();
    let wait = |ms| std::thread::sleep(Duration::from_millis(ms));
    let pause = PauseToken::default();
    let mut recorder = MicRecorder::new();
    recorder
        .start(None, dir.path(), true, pause.clone())
        .unwrap();
    assert!(recorder.vad_queue().is_some());
    wait(2000);
    pause.pause();
    wait(300);
    let paused_at = recorder.recorded_seconds();
    wait(1500);
    assert_eq!(recorder.recorded_seconds(), paused_at);
    pause.resume();
    wait(2000);
    let first = recorder.stop(true, None).unwrap().unwrap();
    let seconds =
        |path: &Path| hound::WavReader::open(path).unwrap().duration() as f64 / 16_000.0;
    assert!((3.0..4.6).contains(&seconds(&first)), "{}", seconds(&first));

    recorder
        .start(None, dir.path(), false, PauseToken::default())
        .unwrap();
    assert!(recorder.vad_queue().is_none());
    wait(1000);
    let second = recorder.stop(true, None).unwrap().unwrap();
    assert!((0.5..1.4).contains(&seconds(&second)), "{}", seconds(&second));
    assert_ne!(first, second);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}
