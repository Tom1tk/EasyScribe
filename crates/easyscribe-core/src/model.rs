//! Shared value types used across the core.

/// One timed line produced by a transcription engine.
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

impl Segment {
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Self {
        Self {
            start,
            end,
            text: text.into(),
        }
    }
}

/// A transcript line after speaker diarization.
#[derive(Debug, Clone, PartialEq)]
pub struct AssignedSegment {
    pub speaker: String,
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// One diarization turn.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
}

impl Turn {
    pub fn new(start: f64, end: f64, speaker: impl Into<String>) -> Self {
        Self {
            start,
            end,
            speaker: speaker.into(),
        }
    }
}

/// How much of the talking one speaker did, in `0.0..=1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerShare {
    pub speaker: String,
    pub share: f64,
}

/// What a job is doing. The UI maps these to plain-language titles and colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ready,
    LoadingModel,
    ExtractingAudio,
    Transcribing,
    IdentifyingSpeakers,
    NamingSpeakers,
    WritingTranscript,
    Recording,
    Finishing,
    SavingRecording,
    Cancelling,
    Done,
    Cancelled,
    Failed,
}

impl Status {
    /// The name used by logs and agents.
    pub fn name(self) -> &'static str {
        self.words().0
    }

    /// The plain-language title the window shows for this status. Agents
    /// get the same words through `get_job`.
    pub fn title(self) -> &'static str {
        self.words().1
    }

    /// (name, title)
    fn words(self) -> (&'static str, &'static str) {
        match self {
            Status::Ready => ("Ready", "Ready"),
            Status::LoadingModel => ("Loading Model", "Getting ready"),
            Status::ExtractingAudio => ("Extracting Audio", "Reading the audio"),
            Status::Transcribing => ("Transcribing", "Transcribing"),
            Status::IdentifyingSpeakers => ("Identifying Speakers", "Finding the speakers"),
            Status::NamingSpeakers => ("Naming Speakers", "Waiting for speaker names"),
            Status::WritingTranscript => ("Writing Transcript", "Saving the transcript"),
            Status::Recording => ("Recording", "Recording"),
            Status::Finishing => ("Finishing", "Finishing the last words"),
            Status::SavingRecording => ("Saving Recording", "Saving the recording"),
            Status::Cancelling => ("Cancelling…", "Stopping…"),
            Status::Done => ("Done", "Done"),
            Status::Cancelled => ("Cancelled", "Stopped"),
            Status::Failed => ("Failed", "Something went wrong"),
        }
    }
}
