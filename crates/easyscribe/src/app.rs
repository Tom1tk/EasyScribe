//! Application state, event flow and the user-action handlers.
//!
//! The Rune view is a pure function of this state. Background workers send
//! [`Event`] values over an `mpsc` channel; `poll` applies them on the UI thread.
//! No worker ever touches the view or the state directly.

mod bridge;
mod files;
mod record;
mod results;
mod settings;
mod startup;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::time::{Duration, Instant};

use easyscribe_core::diarizer::SpeakerPreview;
use easyscribe_core::gpu::{Card, SpeechDevice};
use easyscribe_core::live::LiveEvent;
use easyscribe_core::{
    CancelToken, Paths, PauseToken, Segment, Status, payload, settings::Settings,
};
use rune::{TextEdit, Waker};

use crate::theme::Theme;
use crate::{dialogs, workers};

pub use bridge::Outbox;
pub use results::NOT_READABLE;
pub use settings::spawn_agent_copy;
pub use startup::{recover_before_ui, startup, startup_error};

/// A new screen ignores its bottom buttons for this long, so the second click
/// of a double click does not press the button that took its place.
const SETTLE: Duration = Duration::from_millis(400);

/// The tabs of the Settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    Speech,
    Agents,
    Privacy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Files,
    Record,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiState {
    Idle,
    Running,
    Recording,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileState {
    Waiting,
    Working,
    Done,
    Failed,
    Stopped,
}

/// The work that is running, or that ended last. It decides what "Try again" does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    Files,
    BestQuality,
    FindSpeakers,
    Record,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Outcome {
    #[default]
    Done,
    /// Some files are done and some failed.
    Partial,
    Stopped,
    Failed,
    /// A program file is missing: trying again cannot help.
    Fatal,
}

/// The screen to show. See `AppState::phase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    SetUp,
    Working,
    Naming,
    Recording,
    Finished(Outcome),
}

#[derive(Clone, Debug)]
pub struct FileEntry {
    pub path: PathBuf,
    pub state: FileState,
    /// `None` when the file was not there when it was added.
    pub size: Option<u64>,
}

impl FileEntry {
    pub fn new(path: PathBuf) -> Self {
        // Read once when the file is added, not on every redraw.
        let size = std::fs::metadata(&path).ok().map(|metadata| metadata.len());
        Self {
            path,
            state: FileState::Waiting,
            size,
        }
    }

    pub fn name(&self) -> String {
        file_name(&self.path)
    }
}

/// The last part of a path, for the screen.
pub fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordMode {
    Best,
    Live,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Muted,
    Ink,
    Teal,
    Amber,
    Coral,
    Green,
    Crimson,
}

impl Tone {
    pub fn color(self, t: &Theme) -> rune::Color {
        match self {
            Self::Muted => t.muted,
            Self::Ink => t.ink,
            Self::Teal => t.teal_ink,
            Self::Amber => t.amber_ink,
            Self::Coral => t.coral_ink,
            Self::Green => t.green_ink,
            Self::Crimson => t.crimson,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarMode {
    Idle,
    Determinate,
    Busy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageKind {
    Info,
    Error,
}

#[derive(Clone, Debug)]
pub struct Activity {
    pub status: Status,
    pub title: String,
    pub tone: Tone,
    pub detail: String,
    pub bar: BarMode,
    pub progress: f32,
    pub message: Option<(String, MessageKind)>,
    /// How the job ended. Only read when nothing is running.
    pub outcome: Outcome,
}

impl Default for Activity {
    fn default() -> Self {
        Self {
            status: Status::Ready,
            title: String::new(),
            tone: Tone::Muted,
            detail: String::new(),
            bar: BarMode::Idle,
            progress: 0.0,
            message: None,
            outcome: Outcome::default(),
        }
    }
}

impl Activity {
    pub fn apply_status(&mut self, status: Status) {
        self.status = status;
        (self.tone, self.bar) = match status {
            Status::Ready | Status::Cancelled => (Tone::Muted, BarMode::Idle),
            Status::LoadingModel | Status::ExtractingAudio => (Tone::Ink, BarMode::Busy),
            Status::Transcribing | Status::WritingTranscript => (Tone::Teal, BarMode::Determinate),
            Status::IdentifyingSpeakers => (Tone::Amber, BarMode::Busy),
            Status::NamingSpeakers => (Tone::Amber, BarMode::Idle),
            Status::Recording | Status::Finishing | Status::SavingRecording => {
                (Tone::Coral, BarMode::Busy)
            }
            Status::Cancelling => (Tone::Muted, BarMode::Busy),
            Status::Done => (Tone::Green, BarMode::Idle),
            Status::Failed => (Tone::Crimson, BarMode::Idle),
        };
        self.title = status.title().into();
        self.progress = 0.0;
        self.message = (status == Status::IdentifyingSpeakers).then(|| {
            (
                "This step can take a while for long recordings.".into(),
                MessageKind::Info,
            )
        });
    }
}

#[derive(Clone, Debug)]
pub struct FindCard {
    pub estimate: String,
    pub basis: String,
}

#[derive(Clone, Debug)]
pub struct MicChoice {
    pub label: String,
    pub device: Option<String>,
}

impl MicChoice {
    pub fn default_device() -> Self {
        Self {
            label: "Default microphone".into(),
            device: None,
        }
    }
}

pub struct NamingRow {
    pub raw: String,
    pub default_name: String,
    pub share: Option<f64>,
    pub clip: Option<PathBuf>,
    pub edit: TextEdit,
}

pub struct NamingState {
    pub rows: Vec<NamingRow>,
    pub reply: Option<SyncSender<NamingReply>>,
}

#[derive(Debug)]
pub enum NamingReply {
    Save(HashMap<String, String>),
    Skip,
    Cancel,
}

#[derive(Debug)]
pub enum Event {
    Status(Status),
    Progress(f64),
    Log(String),
    FileState(PathBuf, FileState),
    FileSaved { input: PathBuf, output: PathBuf },
    BatchDone(workers::BatchDone),
    RecordStarted,
    RecordTick { seconds: f64, level: f32 },
    RecordDone(workers::RecordEnd),
    Live(LiveEvent),
    LiveOverflow,
    AskNames(SpeakerPreview, SyncSender<NamingReply>),
    FindDone { end: workers::FindEnd, took: f64 },
    Cards(Vec<Card>),
    Preparing { stage: String, progress: f32 },
    Prepared(payload::Prepared),
    PrepareFailed(String),
}

/// First-launch progress, shown in place of the app until the runtime cache is
/// complete. Cached launches never see it.
#[derive(Clone, Debug)]
pub struct PreparingState {
    pub stage: String,
    pub progress: f32,
    pub error: Option<String>,
}

pub struct AppState {
    pub paths: Paths,
    pub theme: Theme,
    pub mode: Mode,
    pub ui: UiState,
    pub job: Job,
    /// When the screen last changed. See `SETTLE`.
    changed_at: Instant,
    pub files: Vec<FileEntry>,
    /// Every transcript this session made, by the file it was made from. A
    /// second try must not write over one of them.
    pub outputs: HashMap<PathBuf, PathBuf>,
    pub output_folder: Option<PathBuf>,
    pub timestamps: bool,
    pub name_speakers: bool,
    pub diarization_available: bool,
    pub drop_note: Option<String>,
    pub files_over: bool,

    pub mic_choices: Vec<MicChoice>,
    pub selected_mic: usize,
    pub mic_menu_open: bool,
    pub record_mode: RecordMode,
    pub recordings_dir: Option<PathBuf>,

    pub timer_seconds: f64,
    pub level: f32,
    /// The microphone is open and samples are arriving (Pause can act).
    pub record_capturing: bool,
    pub record_paused: bool,
    pub record_pause: Option<PauseToken>,
    /// What was said so far, one entry for each stretch of speech.
    pub live: Vec<String>,
    /// Words that may still change, shown after `live`, never saved.
    pub live_open: String,

    pub activity: Option<Activity>,
    pub log: Vec<String>,
    pub log_open: bool,
    pub settings_open: bool,
    pub settings_tab: SettingsTab,
    /// "Copy setup" shows "Copied" until the tab or the window changes.
    pub settings_copied: bool,
    /// A setting that could not be saved.
    pub settings_note: Option<String>,
    /// Agent access as last read from or saved to settings.json.
    pub agent_access: bool,
    /// What transcribes files, as last read from or saved to settings.json.
    pub speech_device: SpeechDevice,
    /// This computer's graphics cards; none until they have been read.
    pub cards: Option<Vec<Card>>,
    /// The agent copy AI apps should run, when it is current.
    pub agent_copy: Option<PathBuf>,

    pub last_output_folder: Option<PathBuf>,
    pub last_transcript: Option<PathBuf>,
    pub last_recording: Option<PathBuf>,
    pub last_segments: Vec<Segment>,

    pub rename_visible: bool,
    pub rename_edit: TextEdit,
    pub rename_note: String,
    pub rename_note_tone: Tone,
    pub rename_targets: Vec<PathBuf>,
    pub rename_old_stem: String,

    pub naming: Option<NamingState>,
    pub find_card: Option<FindCard>,

    pub tx: Sender<Event>,
    pub rx: Receiver<Event>,
    pub waker: Option<Waker>,
    pub cancel: Option<CancelToken>,
    pub settings: Settings,
    pub preparing: Option<PreparingState>,
}

pub struct Init {
    pub paths: Paths,
    /// Resolve the single-exe payload in `setup`, showing a splash meanwhile.
    pub preparing: bool,
}

impl AppState {
    pub fn new(init: Init) -> Self {
        let settings = Settings::load(init.paths.settings_file.clone());
        let (tx, rx) = mpsc::channel();
        Self {
            diarization_available: init.paths.diarization_available(),
            paths: init.paths,
            theme: Theme::default(),
            mode: Mode::Files,
            ui: UiState::Idle,
            job: Job::Files,
            changed_at: Instant::now(),
            files: Vec::new(),
            outputs: HashMap::new(),
            output_folder: None,
            timestamps: false,
            name_speakers: false,
            drop_note: None,
            files_over: false,
            mic_choices: record::list_microphones(),
            selected_mic: 0,
            mic_menu_open: false,
            record_mode: RecordMode::Best,
            recordings_dir: settings.load_recordings_dir(),
            timer_seconds: 0.0,
            level: 0.0,
            record_capturing: false,
            record_paused: false,
            record_pause: None,
            live: Vec::new(),
            live_open: String::new(),
            activity: None,
            log: Vec::new(),
            log_open: false,
            settings_open: false,
            settings_tab: SettingsTab::Speech,
            settings_copied: false,
            settings_note: None,
            agent_access: false,
            speech_device: SpeechDevice::Auto,
            cards: None,
            agent_copy: None,
            last_output_folder: None,
            last_transcript: None,
            last_recording: None,
            last_segments: Vec::new(),
            rename_visible: false,
            rename_edit: TextEdit::new(""),
            rename_note: String::new(),
            rename_note_tone: Tone::Muted,
            rename_targets: Vec::new(),
            rename_old_stem: String::new(),
            naming: None,
            find_card: None,
            tx,
            rx,
            waker: None,
            cancel: None,
            settings,
            preparing: init.preparing.then(|| PreparingState {
                stage: "Preparing EasyScribe".into(),
                progress: 0.0,
                error: None,
            }),
        }
    }

    pub fn set_waker(&mut self, waker: Waker) {
        self.waker = Some(waker);
    }

    fn outbox(&self) -> Outbox {
        Outbox::new(self.tx.clone(), self.waker.clone())
    }

    pub fn idle(&self) -> bool {
        self.ui == UiState::Idle
    }

    /// Stop was pressed and the worker has not ended yet.
    pub fn stopping(&self) -> bool {
        !self.idle() && self.cancel.as_ref().is_some_and(CancelToken::is_cancelled)
    }

    /// The screen has been up long enough for a click to be meant for it.
    pub fn settled(&self) -> bool {
        self.changed_at.elapsed() >= SETTLE
    }

    /// The other tab. It keeps its own set-up, and a finished result is put away.
    pub fn switch_mode(&mut self, mode: Mode) {
        if self.idle() && self.mode != mode {
            self.start_over();
            self.mic_menu_open = false;
            self.files_over = false;
            self.mode = mode;
        }
    }

    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(event) = self.rx.try_recv() {
            changed = true;
            self.apply(event);
        }
        changed
    }

    /// Keep the details view bounded. A long file or a live session can
    /// otherwise grow this vector for hours and make every redraw pay for it.
    fn push_log(&mut self, line: String) {
        const MAX_LOG_LINES: usize = 2_000;
        self.log.push(line);
        if self.log.len() > MAX_LOG_LINES {
            let excess = self.log.len() - MAX_LOG_LINES;
            self.log.drain(..excess);
        }
    }

    pub fn apply(&mut self, event: Event) {
        match event {
            // Stopping stays on screen until the worker has ended.
            Event::Status(_) if self.stopping() => {}
            Event::Status(status) => {
                if let Some(activity) = &mut self.activity {
                    activity.apply_status(status);
                }
            }
            Event::Progress(value) => {
                if let Some(activity) = &mut self.activity {
                    activity.progress = value.clamp(0.0, 1.0) as f32;
                    // The first report is 0: keep the moving bar until there is progress.
                    if activity.bar != BarMode::Idle && value > 0.0 {
                        activity.bar = BarMode::Determinate;
                    }
                }
            }
            Event::Log(line) => self.push_log(line),
            Event::FileState(path, state) => {
                if let Some(file) = self.files.iter_mut().find(|f| f.path == path) {
                    file.state = state;
                }
            }
            Event::FileSaved { input, output } => {
                if let Some(file) = self.files.iter_mut().find(|f| f.path == input) {
                    file.state = FileState::Done;
                }
                self.outputs.insert(input, output);
            }
            Event::BatchDone(done) => self.finish_batch(done),
            Event::Preparing { stage, progress } => {
                if let Some(preparing) = &mut self.preparing {
                    preparing.stage = stage;
                    preparing.progress = progress.clamp(0.0, 1.0);
                }
            }
            Event::Prepared(prepared) => self.adopt_prepared(prepared),
            Event::PrepareFailed(error) => self.fail_preparing(error),
            Event::RecordStarted => {
                self.ui = UiState::Recording;
                self.record_capturing = true;
                self.record_paused = false;
                self.timer_seconds = 0.0;
                if let Some(pause) = &self.record_pause {
                    pause.resume();
                }
                if !self.stopping()
                    && let Some(activity) = &mut self.activity
                {
                    activity.apply_status(Status::Recording);
                }
            }
            Event::RecordTick { seconds, level } => {
                self.timer_seconds = seconds;
                self.level = level;
            }
            Event::RecordDone(end) => self.finish_recording(end),
            Event::Live(LiveEvent::Open(words)) => self.live_open = words,
            Event::Live(LiveEvent::Text(text)) => {
                self.live_open.clear();
                self.live.push(text);
            }
            Event::LiveOverflow => {
                self.push_log("[Warning] transcription falling behind. Some audio was skipped in the live view; the full recording is still saved".into());
            }
            // Stop came first: dropping `reply` tells the worker.
            Event::AskNames(_, reply) if self.stopping() => drop(reply),
            Event::AskNames(preview, reply) => self.show_naming(preview, reply),
            Event::FindDone { end, took } => self.finish_find(end, took),
            Event::Cards(cards) => self.cards = Some(cards),
        }
    }

    pub fn wake(&self) {
        if let Some(waker) = &self.waker {
            waker();
        }
    }
}
