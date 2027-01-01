use super::*;
use crate::workers::BatchEnd;
use easyscribe_core::Reporter as _;

fn test_state() -> AppState {
    let dir = tempfile::tempdir().expect("temp dir");
    let paths = Paths::at(dir.path().to_path_buf()).expect("paths");
    // Leak the temp dir for the duration of the test process; the path must
    // outlive the state and its workers.
    std::mem::forget(dir);
    AppState::new(Init {
        paths,
        preparing: false,
    })
}

/// A recording that is running, without a worker or a microphone.
fn recording_job() -> AppState {
    let mut state = test_state();
    state.job = Job::Record;
    state.cancel = Some(CancelToken::new());
    state.activity = Some(Activity::default());
    state
}

#[test]
fn start_without_files_does_nothing() {
    let mut state = test_state();
    state.start();
    assert_eq!(state.phase(), Phase::SetUp);
}

#[test]
fn pause_freezes_and_resumes_a_recording() {
    let mut state = recording_job();
    state.record_capturing = true;
    let pause = PauseToken::new();
    state.record_pause = Some(pause.clone());
    state.timer_seconds = 12.0;

    state.toggle_pause();
    assert!(state.record_paused());
    assert!(pause.is_paused());
    let activity = state.activity.as_ref().expect("activity");
    assert_eq!(activity.title, "Recording paused");
    assert_eq!(state.level, 0.0);

    state.toggle_pause();
    assert!(!state.record_paused());
    assert!(!pause.is_paused());
    assert_eq!(
        state.activity.as_ref().expect("activity").title,
        "Recording"
    );

    // Stop has already begun: Pause must not change the session.
    state.cancel = Some(CancelToken::new());
    state.cancel.as_ref().unwrap().cancel();
    state.toggle_pause();
    assert!(!state.record_paused());
}

#[test]
fn finished_recording_clears_pause_state() {
    let mut state = recording_job();
    state.record_capturing = true;
    let pause = PauseToken::new();
    pause.pause();
    state.record_pause = Some(pause.clone());
    state.finish_recording(workers::RecordEnd::Cancelled);
    assert!(!state.record_paused());
    assert!(!state.record_capturing);
    assert!(state.record_pause.is_none());
    assert!(!pause.is_paused());
}

#[test]
fn cancelled_recording_before_capture_is_not_an_error() {
    let mut state = recording_job();
    state.cancel.as_ref().unwrap().cancel();
    state.finish_recording(workers::RecordEnd::Cancelled);
    assert!(state.idle());
    let activity = state.activity.expect("activity");
    assert_eq!(activity.title, "Recording cancelled");
    assert!(activity.message.is_none());
}

#[test]
fn the_best_quality_run_after_a_recording_starts_from_idle() {
    let mut state = recording_job();
    // No such file, so the next job ends at its first check and starts no worker.
    state.finish_recording(workers::RecordEnd::Saved {
        audio: state.paths.temp_dir.join("missing.wav"),
        transcript: None,
        transcript_error: None,
    });
    assert!(state.idle());
}

#[test]
fn mode_switch_is_blocked_while_running() {
    let mut state = test_state();
    state.cancel = Some(CancelToken::new());
    state.switch_mode(Mode::Record);
    assert_eq!(state.mode, Mode::Files);
    state.cancel = None;
    state.switch_mode(Mode::Record);
    assert_eq!(state.mode, Mode::Record);
}

#[test]
fn naming_panel_focuses_the_first_speaker() {
    let mut state = test_state();
    let mut speaker_map = HashMap::new();
    speaker_map.insert("SPEAKER_00".to_owned(), "Speaker 1".to_owned());
    speaker_map.insert("SPEAKER_01".to_owned(), "Speaker 2".to_owned());
    let preview = SpeakerPreview {
        speaker_map,
        clips: HashMap::new(),
        shares: HashMap::new(),
    };
    let (tx, _rx) = std::sync::mpsc::sync_channel(1);
    state.show_naming(preview, tx);
    let naming = state.naming.as_ref().expect("naming panel");
    assert!(naming.rows[0].edit.focused);
    assert!(!naming.rows[1].edit.focused);

    // Stop takes the place of "Save with names": a double click must not hit it.
    state.changed_at = Instant::now() - SETTLE;
    assert!(state.settled());
    state.save_naming();
    assert!(!state.settled());
}

#[test]
fn agent_access_toggle_is_saved_and_read_back() {
    let mut state = test_state();
    state.open_settings();
    assert!(!state.agent_access);
    state.toggle_agent_access();
    assert!(state.agent_access);
    assert!(state.settings_note.is_none());
    state.close_settings();
    state.agent_access = false;
    state.open_settings();
    assert!(state.agent_access);
    assert_eq!(state.settings_tab, SettingsTab::Speech);
}

#[test]
fn a_failed_save_keeps_agent_access_off_and_says_why() {
    let mut state = test_state();
    let dir = tempfile::tempdir().unwrap();
    // A folder where the settings file should be: the save cannot replace it.
    state.settings = Settings::load(dir.path().to_path_buf());
    state.open_settings();
    state.toggle_agent_access();
    assert!(!state.agent_access);
    let note = state.settings_note.clone().unwrap_or_default();
    assert!(note.starts_with("Could not save this setting: "), "{note}");
}

#[test]
fn copy_setup_names_this_program_with_the_mcp_flag() {
    let state = test_state();
    let config: serde_json::Value = serde_json::from_str(&state.agent_config()).unwrap();
    let server = &config["mcpServers"]["easyscribe"];
    assert_eq!(server["args"], serde_json::json!(["--mcp"]));
    assert_eq!(
        server["command"],
        settings::this_exe().display().to_string()
    );
    assert!(state.agent_command().ends_with("\" --mcp"));
}

#[test]
fn escape_closes_settings_and_the_microphone_menu() {
    let mut state = test_state();
    let escape = rune::KeyEvent {
        key: rune::Key::Escape,
        mods: rune::Mods::default(),
    };
    assert!(!state.handle_key(&escape));
    state.open_settings();
    assert!(state.handle_key(&escape));
    assert!(!state.settings_open);
    state.mic_menu_open = true;
    assert!(state.handle_key(&escape));
    assert!(!state.mic_menu_open);
}

/// A Files job over `names`, ready for the events of a worker.
fn running_job(names: &[&str]) -> AppState {
    let mut state = test_state();
    state.files = names.iter().map(|n| FileEntry::new(n.into())).collect();
    state.job = Job::Files;
    state.cancel = Some(CancelToken::new());
    state.activity = Some(Activity::default());
    state
}

fn save(state: &mut AppState, index: usize, output: PathBuf) {
    let input = state.files[index].path.clone();
    state.apply(Event::FileState(input.clone(), FileState::Done));
    state.apply(Event::FileSaved { input, output });
}

fn finish(state: &mut AppState, end: BatchEnd) {
    state.apply(Event::BatchDone(workers::BatchDone {
        saved: Vec::new(),
        failed: Vec::new(),
        recording_segments: None,
        end,
    }));
}

#[test]
fn files_result_offers_the_rename_row_for_one_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("Team meeting.txt");
    std::fs::write(&transcript, "text").unwrap();
    let mut state = running_job(&["Team meeting.m4a"]);
    assert_eq!(state.phase(), Phase::Working);
    save(&mut state, 0, transcript.clone());
    finish(&mut state, BatchEnd::Finished);
    assert!(state.idle());
    assert_eq!(state.phase(), Phase::Finished(Outcome::Done));
    assert_eq!(state.activity.as_ref().unwrap().title, "Transcript ready");
    assert!(state.rename_visible());
    assert_eq!(state.last_transcript.as_deref(), Some(transcript.as_path()));
}

#[test]
fn a_second_try_adds_to_the_first_result() {
    let mut state = running_job(&["a.wav", "b.wav"]);
    save(&mut state, 0, "a.txt".into());
    state.files[1].state = FileState::Failed;
    finish(&mut state, BatchEnd::Finished);
    assert_eq!(state.phase(), Phase::Finished(Outcome::Partial));
    assert!(state.can_retry());

    state.cancel = Some(CancelToken::new());
    save(&mut state, 1, "b.txt".into());
    finish(&mut state, BatchEnd::Finished);
    assert_eq!(state.phase(), Phase::Finished(Outcome::Done));
    assert_eq!(
        state.activity.as_ref().unwrap().title,
        "2 transcripts ready"
    );
}

#[test]
fn stopped_and_fatal_jobs_have_their_own_outcome() {
    let mut state = running_job(&["a.wav"]);
    finish(&mut state, BatchEnd::Stopped);
    assert_eq!(state.phase(), Phase::Finished(Outcome::Stopped));

    let mut state = running_job(&["a.wav"]);
    finish(&mut state, BatchEnd::Fatal("missing".into()));
    assert_eq!(state.phase(), Phase::Finished(Outcome::Fatal));
    assert!(!state.can_retry());
}

#[test]
fn starting_over_or_changing_tab_drops_finished_files_only() {
    for leave in [AppState::start_over, |s: &mut AppState| {
        s.switch_mode(Mode::Record)
    }] {
        let mut state = running_job(&["a.wav", "b.wav"]);
        save(&mut state, 0, "a.txt".into());
        state.files[1].state = FileState::Failed;
        finish(&mut state, BatchEnd::Finished);
        leave(&mut state);
        assert_eq!(state.phase(), Phase::SetUp);
        assert_eq!(state.files.len(), 1);
        assert_eq!(state.files[0].state, FileState::Waiting);
    }
}

#[test]
fn speaker_names_close_the_log() {
    let mut state = running_job(&["a.wav"]);
    state.log_open = true;
    let preview = SpeakerPreview {
        speaker_map: HashMap::from([("SPEAKER_00".into(), "Speaker 1".into())]),
        clips: HashMap::new(),
        shares: HashMap::new(),
    };
    state.apply(Event::AskNames(preview, std::sync::mpsc::sync_channel(1).0));
    assert_eq!(state.phase(), Phase::Naming);
    assert!(!state.log_open);
}

#[test]
fn a_question_for_names_after_stop_is_dropped() {
    let mut state = running_job(&["a.wav"]);
    let stop = CancelToken::new();
    stop.cancel();
    state.cancel = Some(stop);
    let preview = SpeakerPreview {
        speaker_map: HashMap::new(),
        clips: HashMap::new(),
        shares: HashMap::new(),
    };
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    state.apply(Event::AskNames(preview, reply));
    assert!(state.naming.is_none());
    assert!(answer.recv().is_err());
}

#[test]
fn live_words_never_reach_the_log() {
    let mut state = test_state();
    state.apply(Event::Live(LiveEvent::Text("secret words".into())));
    state.apply(Event::Live(LiveEvent::Open("more secrets".into())));
    assert_eq!(state.live, ["secret words"]);
    assert!(!state.log.iter().any(|line| line.contains("secret")));
}

#[test]
fn rename_commits_all_targets_and_reports_success() {
    let mut state = test_state();
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("recording_1.wav");
    let transcript = dir.path().join("recording_1.txt");
    std::fs::write(&audio, "wav").unwrap();
    std::fs::write(&transcript, "text").unwrap();
    state.mode = Mode::Record;
    state.job = Job::Record;
    state.last_recording = Some(audio.clone());
    state.last_transcript = Some(transcript.clone());
    state.prepare_rename();
    assert!(state.rename_visible());
    state.rename_edit.text = "Team meeting".into();
    state.commit_rename();
    assert!(dir.path().join("Team meeting.wav").exists());
    assert!(dir.path().join("Team meeting.txt").exists());
    assert_eq!(state.rename_note_tone, Tone::Green);
    assert_eq!(
        state.last_recording,
        Some(dir.path().join("Team meeting.wav"))
    );

    // A second rename in the same panel must use the new stem, not the
    // recording's original name.
    state.rename_edit.text = "Team meeting final".into();
    state.commit_rename();
    assert_eq!(state.rename_note_tone, Tone::Green);
    assert!(dir.path().join("Team meeting final.wav").exists());
    assert!(dir.path().join("Team meeting final.txt").exists());
    assert_eq!(
        state.last_recording,
        Some(dir.path().join("Team meeting final.wav"))
    );
}

#[test]
fn the_speech_device_is_saved_and_the_cards_arrive() {
    let mut state = test_state();
    state.open_settings();
    assert_eq!(state.speech_device, SpeechDevice::Auto);
    let cards = state.rx.recv_timeout(Duration::from_secs(20)).unwrap();
    state.apply(cards);
    assert!(state.cards.is_some());

    let gone = SpeechDevice::Card("A card that was removed".into());
    state.choose_speech_device(gone.clone());
    state.speech_device = SpeechDevice::Auto;
    state.open_settings();
    assert_eq!(state.speech_device, gone);
}

#[test]
fn log_lines_start_with_the_time() {
    let (tx, rx) = mpsc::channel();
    let reporter = Outbox::new(tx, None);
    for line in ["[Done] Saved", "", "───"] {
        reporter.log(line);
    }
    let lines: Vec<String> = rx
        .try_iter()
        .filter_map(|event| match event {
            Event::Log(line) => Some(line),
            _ => None,
        })
        .collect();
    let (time, words) = lines[0].split_once("  ").unwrap();
    assert!(chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").is_ok());
    assert_eq!(words, "[Done] Saved");
    assert_eq!(lines[1..], ["", "───"]);
}
