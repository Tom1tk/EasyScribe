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

struct WriterRun {
    raw: RawAudio,
    samples: u64,
    result: std::io::Result<()>,
}

/// Run the writer on its own, without a microphone.
fn run_writer(dir: &Path, chunks: Vec<Vec<i16>>) -> WriterRun {
    let raw = RawAudio::new(dir, "recording_a");
    let file = raw.create().unwrap();
    let meters = Meters::default();
    let (tx, rx) = mpsc::sync_channel(PCM_QUEUE_CHUNKS);
    for chunk in chunks {
        tx.send(chunk).unwrap();
    }
    drop(tx);
    let result = write_pcm(file, &rx, &raw, &meters);
    WriterRun {
        raw,
        samples: meters.samples_written.load(Ordering::SeqCst),
        result,
    }
}

#[test]
fn writer_keeps_every_sample_and_describes_them() {
    let dir = tempfile::tempdir().unwrap();
    // More blocks than one sync interval.
    let chunks: Vec<Vec<i16>> = (0..FSYNC_EVERY as i16 + 3).map(|i| vec![i, -i]).collect();
    let run = run_writer(dir.path(), chunks.clone());
    assert!(run.result.is_ok());
    let expected: Vec<u8> = chunks
        .concat()
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    assert_eq!(std::fs::read(&run.raw.pcm).unwrap(), expected);
    assert_eq!(run.samples as usize, expected.len() / 2);
    assert_eq!(
        std::fs::read_to_string(&run.raw.json).unwrap(),
        format!(
            r#"{{"sample_rate":16000,"channels":1,"bit_depth":16,"samples_written":{}}}"#,
            run.samples
        )
    );
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}

/// Some drivers may keep the callback, and with it the sender, after the
/// stream is closed.
#[test]
fn writer_ends_on_stop_while_the_sender_is_still_alive() {
    let dir = tempfile::tempdir().unwrap();
    let raw = RawAudio::new(dir.path(), "recording_a");
    let file = raw.create().unwrap();
    let meters = Meters::default();
    let (tx, rx) = mpsc::sync_channel(4);
    tx.send(vec![1, 2, 3]).unwrap();
    meters.stop.store(true, Ordering::SeqCst);
    write_pcm(file, &rx, &raw, &meters).unwrap();
    assert_eq!(meters.samples_written.load(Ordering::SeqCst), 3);
    drop(tx);
}

#[test]
fn raw_audio_in_a_missing_folder_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let raw = RawAudio::new(&dir.path().join("missing"), "recording_a");
    assert!(raw.create().is_err());
}

#[test]
fn save_writes_the_recording_to_the_chosen_folder() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    let dest = dir.path().join("dest");
    // This also guards the Windows-only `sync_all` failure: the WAV must
    // be reopened for writing before FlushFileBuffers.
    let wav = run.raw.save(Ok(()), run.samples, Some(&dest));
    let wav = wav.unwrap().unwrap();
    assert_eq!(wav, dest.join("recording_a.wav"));
    assert!(!run.raw.pcm.exists() && !run.raw.json.exists());
    let reader = hound::WavReader::open(&wav).unwrap();
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.spec().sample_rate, PCM_SAMPLE_RATE);
    assert_eq!(reader.duration(), 800);
}

#[test]
fn save_before_any_audio_discards_the_empty_pair() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), Vec::new());
    let dest = dir.path().join("dest");
    assert_eq!(run.raw.save(Ok(()), 0, Some(&dest)).unwrap(), None);
    assert!(!run.raw.pcm.exists() && !run.raw.json.exists());
    assert!(!dest.exists());
}

#[test]
fn save_falls_back_to_the_folder_of_the_raw_audio() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    // A file where the folder should be makes the folder unusable.
    let blocked = dir.path().join("blocked");
    std::fs::write(&blocked, "x").unwrap();
    let wav = run.raw.save(Ok(()), run.samples, Some(&blocked));
    assert_eq!(wav.unwrap(), Some(dir.path().join("recording_a.wav")));
    assert!(!run.raw.pcm.exists() && !run.raw.json.exists());
}

#[test]
fn a_writer_error_keeps_what_was_recorded_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    let full = || Err(std::io::Error::other("disk full"));
    let wav = run.raw.save(full(), run.samples, None).unwrap().unwrap();
    assert_eq!(hound::WavReader::open(wav).unwrap().duration(), 800);
    let error = run.raw.save(full(), 0, None).unwrap_err();
    assert!(error.to_string().contains("disk full"));
}

#[test]
fn a_failed_conversion_keeps_the_raw_audio() {
    let dir = tempfile::tempdir().unwrap();
    let run = run_writer(dir.path(), vec![vec![5; 800]]);
    std::fs::create_dir(dir.path().join("recording_a.wav")).unwrap();
    let error = run.raw.save(Ok(()), run.samples, None).unwrap_err();
    assert!(error.to_string().contains("The raw audio is kept in"));
    assert!(run.raw.pcm.exists() && run.raw.json.exists());
}

/// The formulas each sample format used before cpal's own conversion did all
/// of them: quiet, middle and full scale must give the same value.
#[test]
fn sample_formats_convert_to_the_same_scale() {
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
    let seconds = |path: &Path| hound::WavReader::open(path).unwrap().duration() as f64 / 16_000.0;
    assert!((3.0..4.6).contains(&seconds(&first)), "{}", seconds(&first));

    recorder
        .start(None, dir.path(), false, PauseToken::default())
        .unwrap();
    assert!(recorder.vad_queue().is_none());
    wait(1000);
    let second = recorder.stop(true, None).unwrap().unwrap();
    assert!(
        (0.5..1.4).contains(&seconds(&second)),
        "{}",
        seconds(&second)
    );
    assert_ne!(first, second);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
}
