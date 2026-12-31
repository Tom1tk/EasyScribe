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
