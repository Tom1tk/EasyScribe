//! Every state of the window with sample data, for renders and key tests:
//! `easyscribe --scene done --snap out.png` (needs the `snap` feature).
//! Results are made by the same events a real job sends.

use std::collections::HashMap;
use std::path::PathBuf;

use easyscribe_core::diarizer::SpeakerPreview;
use easyscribe_core::gpu::{Card, SpeechDevice};
use easyscribe_core::{Segment, Status};

use crate::app::{
    Activity, AppState, Event, FileEntry, FileState, FindCard, Job, Mode, PreparingState,
    RecordMode, SettingsTab, UiState,
};
use crate::workers::{BatchDone, FindDone, RecordDone};

type Scene = (&'static str, fn(&mut AppState));

pub const SCENES: &[Scene] = &[
    ("files-empty", files_empty),
    ("files", files),
    ("files-many", files_many),
    ("getting-ready", getting_ready),
    ("running", running),
    ("stopping", stopping),
    ("done", done),
    ("done-many", done_many),
    ("partial", partial),
    ("stopped", stopped),
    ("error", error),
    ("fatal", fatal),
    ("naming", naming),
    ("naming-log", naming_log),
    ("record", record),
    ("record-mic-menu", record_mic_menu),
    ("recording", recording),
    ("record-paused", record_paused),
    ("live", live),
    ("saving", saving),
    ("live-done", live_done),
    ("find", find),
    ("finding", finding),
    ("find-failed", find_failed),
    ("log", log),
    ("recording-log", recording_log),
    ("settings-speech", settings_speech),
    ("settings-agents", settings_agents),
    ("settings-privacy", settings_privacy),
    ("preparing", preparing),
];

const FOLDER: &str = "/home/user/demo";
const NAMES: [(&str, u64); 3] = [
    ("Team meeting 2026-09-14.m4a", 29_569_024),
    ("Interview with Sam.mp3", 12_845_056),
    ("Conference keynote.mp4", 145_000_000),
];

fn at(name: &str) -> PathBuf {
    PathBuf::from(FOLDER).join(name)
}

fn add(s: &mut AppState, count: usize) {
    s.mode = Mode::Files;
    s.files = NAMES[..count]
        .iter()
        .map(|(name, size)| FileEntry {
            size: Some(*size),
            ..FileEntry::new(at(name))
        })
        .collect();
}

fn work(s: &mut AppState, job: Job, status: Status) {
    s.job = job;
    s.ui = UiState::Running;
    s.activity = Some(Activity::default());
    s.apply(Event::Status(status));
}

fn save(s: &mut AppState, index: usize) {
    let input = s.files[index].path.clone();
    let output = input.with_extension("txt");
    s.apply(Event::FileState(input.clone(), FileState::Done));
    s.apply(Event::FileSaved { input, output });
}

fn finish(s: &mut AppState, cancelled: bool, fatal: Option<&str>) {
    let paths = |state| {
        let files = s.files.iter().filter(move |f| f.state == state);
        files.map(|f| f.path.clone()).collect()
    };
    let done = BatchDone {
        saved: paths(FileState::Done),
        failed: paths(FileState::Failed),
        cancelled,
        fatal: fatal.map(str::to_owned),
        recording_segments: None,
    };
    s.apply(Event::BatchDone(done));
}

fn show_rename(s: &mut AppState, stem: &str, note: &str) {
    // The sample files do not exist, so the app itself hides this row.
    s.rename_visible = true;
    s.rename_edit = rune::TextEdit::new(stem);
    s.rename_note = note.into();
}

fn files_empty(s: &mut AppState) {
    add(s, 0);
}

fn files(s: &mut AppState) {
    add(s, 3);
}

fn files_many(s: &mut AppState) {
    s.files = (1..=40)
        .map(|i| FileEntry {
            size: Some(i * 1_300_000),
            ..FileEntry::new(at(&format!("Interview {i}.mp3")))
        })
        .collect();
}

fn getting_ready(s: &mut AppState) {
    add(s, 1);
    work(s, Job::Files, Status::LoadingModel);
}

fn running(s: &mut AppState) {
    add(s, 3);
    work(s, Job::Files, Status::Transcribing);
    save(s, 0);
    let second = s.files[1].path.clone();
    s.apply(Event::FileState(second, FileState::Working));
    s.apply(Event::Progress(0.42));
}

fn stopping(s: &mut AppState) {
    running(s);
    s.cancel = Some(easyscribe_core::CancelToken::new());
    s.cancel_job();
}

fn done(s: &mut AppState) {
    add(s, 1);
    work(s, Job::Files, Status::Transcribing);
    save(s, 0);
    finish(s, false, None);
    show_rename(
        s,
        "Team meeting 2026-09-14",
        "Renames the transcript. Your original file is not changed.",
    );
}

fn done_many(s: &mut AppState) {
    add(s, 3);
    work(s, Job::Files, Status::Transcribing);
    (0..3).for_each(|i| save(s, i));
    finish(s, false, None);
}

fn partial(s: &mut AppState) {
    add(s, 2);
    work(s, Job::Files, Status::Transcribing);
    save(s, 0);
    s.files[1].state = FileState::Failed;
    finish(s, false, None);
}

fn stopped(s: &mut AppState) {
    add(s, 3);
    work(s, Job::Files, Status::Transcribing);
    save(s, 0);
    s.files[1].state = FileState::Stopped;
    s.files[2].state = FileState::Stopped;
    finish(s, true, None);
}

fn error(s: &mut AppState) {
    add(s, 1);
    work(s, Job::Files, Status::Transcribing);
    s.files[0].state = FileState::Failed;
    finish(s, false, None);
}

fn fatal(s: &mut AppState) {
    add(s, 1);
    work(s, Job::Files, Status::Transcribing);
    finish(s, false, Some("The speech engine was not found."));
}

fn naming(s: &mut AppState) {
    add(s, 1);
    work(s, Job::Files, Status::Transcribing);
    s.files[0].state = FileState::Working;
    s.apply(Event::Status(Status::NamingSpeakers));
    let ids = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"];
    let preview = SpeakerPreview {
        speaker_map: (1..)
            .zip(ids)
            .map(|(n, id)| (id.into(), format!("Speaker {n}")))
            .collect(),
        shares: ids
            .map(String::from)
            .into_iter()
            .zip([0.42, 0.31, 0.27])
            .collect(),
        clips: HashMap::from([
            (ids[0].into(), at("clip0.wav")),
            (ids[1].into(), at("clip1.wav")),
        ]),
    };
    s.apply(Event::AskNames(preview, std::sync::mpsc::sync_channel(1).0));
}

fn naming_log(s: &mut AppState) {
    sample_log(s);
    s.log_open = true;
    naming(s);
}

fn record(s: &mut AppState) {
    s.mode = Mode::Record;
}

fn record_mic_menu(s: &mut AppState) {
    record(s);
    s.mic_menu_open = true;
}

fn recording(s: &mut AppState) {
    record(s);
    s.record_mode = RecordMode::Best;
    work(s, Job::Record, Status::Recording);
    s.ui = UiState::Recording;
    s.apply(Event::RecordStarted);
    s.timer_seconds = 83.0;
    s.level = 0.62;
}

fn record_paused(s: &mut AppState) {
    recording(s);
    s.record_pause = Some(easyscribe_core::PauseToken::new());
    s.toggle_pause();
}

fn live(s: &mut AppState) {
    recording(s);
    s.record_mode = RecordMode::Live;
    s.live = [
        "Welcome everyone. Thanks for joining the quarterly review.",
        "We will start with the revenue numbers for the north region.",
        "Sales in the north grew by twelve percent this quarter.",
    ]
    .map(String::from)
    .to_vec();
    s.live_open = "That is excellent news. Can you break down the".into();
}

fn saving(s: &mut AppState) {
    live(s);
    s.cancel = Some(easyscribe_core::CancelToken::new());
    s.toggle_recording();
}

fn live_done(s: &mut AppState) {
    live(s);
    s.apply(Event::RecordDone(RecordDone {
        audio: Some(at("recording_20261021_143207.wav")),
        transcript: Some(at("recording_20261021_143207.txt")),
        error: None,
        mic_error: false,
        model_error: false,
        cancelled: false,
    }));
    show_rename(
        s,
        "recording_20261021_143207",
        "Renames the recording and its transcripts together.",
    );
}

fn find(s: &mut AppState) {
    record(s);
    s.last_recording = Some(at("recording_20261021_143207.wav"));
    s.last_segments = vec![Segment::new(0.0, 4.2, "Hello and welcome.")];
    work(s, Job::BestQuality, Status::Transcribing);
    s.apply(Event::BatchDone(BatchDone {
        saved: vec![at("recording_20261021_143207.txt")],
        failed: Vec::new(),
        cancelled: false,
        fatal: None,
        recording_segments: None,
    }));
    s.find_card = Some(FindCard {
        estimate: "About 6 minutes".into(),
        basis: "Based on 27 min of audio, with 19 min of speech. You can keep using your computer and stop at any time."
            .into(),
    });
    show_rename(
        s,
        "recording_20261021_143207",
        "Renames the recording and its transcripts together.",
    );
}

fn finding(s: &mut AppState) {
    find(s);
    s.rename_visible = false;
    work(s, Job::FindSpeakers, Status::IdentifyingSpeakers);
}

fn find_failed(s: &mut AppState) {
    finding(s);
    s.apply(Event::FindDone(FindDone {
        output: None,
        cancelled: false,
        error: Some("No speech was found.".into()),
        took: 12.0,
    }));
}

fn sample_log(s: &mut AppState) {
    s.log = [
        "14:02:10  [File 1/3] Team meeting 2026-09-14.m4a",
        "14:02:10  [ffmpeg] Extracting audio to 16 kHz mono WAV",
        "14:02:12  [Transcribe] Cohere Transcribe 2.0 Nano on the graphics card",
        "14:03:41  [Output] Writing transcript to: /home/user/demo/Team meeting 2026-09-14.txt",
        "14:03:41  [Done] Saved: /home/user/demo/Team meeting 2026-09-14.txt  (28 KB)",
        "14:03:41  [File 2/3] Interview with Sam.mp3",
        "14:03:42  [ffmpeg] Extracting audio to 16 kHz mono WAV",
    ]
    .map(String::from)
    .to_vec();
}

fn log(s: &mut AppState) {
    running(s);
    sample_log(s);
    s.log_open = true;
}

fn recording_log(s: &mut AppState) {
    recording(s);
    sample_log(s);
    s.log_open = true;
}

fn settings_speech(s: &mut AppState) {
    files(s);
    let card = |index, name: &str, integrated| Card {
        index,
        name: name.into(),
        integrated,
    };
    s.cards = Some(vec![
        card(0, "Example Graphics 9000", false),
        card(1, "Example Built-in Graphics", true),
    ]);
    s.open_settings();
    s.speech_device = SpeechDevice::Auto;
}

fn settings_agents(s: &mut AppState) {
    settings_speech(s);
    s.set_settings_tab(SettingsTab::Agents);
}

fn settings_privacy(s: &mut AppState) {
    settings_agents(s);
    s.set_settings_tab(SettingsTab::Privacy);
}

fn preparing(s: &mut AppState) {
    s.preparing = Some(PreparingState {
        stage: "Unpacking the app files".into(),
        progress: 0.43,
        error: None,
    });
}
