//! Background workers. They own every long-running operation and communicate
//! with the UI only through [`Event`] values.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use easyscribe_core::live::{self, LiveEvent};
use easyscribe_core::mic::{AudioQueue, MicRecorder};
use easyscribe_core::{
    CancelToken, Error, Paths, PauseToken, Reporter, Segment, ffmpeg, outputs, transcriber,
};

use crate::app::{Event, FileState, Outbox, RecordMode};

/// Where the system lets people turn the microphone on for apps.
const MIC_PERMISSION: &str = if cfg!(windows) {
    "Windows allows apps to use it (Settings, Privacy, Microphone)"
} else if cfg!(target_os = "macos") {
    "EasyScribe may use it (System Settings, Privacy & Security, Microphone)"
} else {
    "it is turned on in your sound settings"
};

#[derive(Clone, Debug)]
pub struct BatchRequest {
    pub files: Vec<PathBuf>,
    pub output_folder: Option<PathBuf>,
    pub timestamps: bool,
    pub diarize: bool,
    /// The file is a finished recording: keep its live transcript.
    pub best_quality: bool,
    /// Transcripts of other files from this session, never written over.
    pub taken: HashSet<PathBuf>,
}

#[derive(Debug, Default)]
pub struct BatchDone {
    pub saved: Vec<PathBuf>,
    pub failed: Vec<PathBuf>,
    pub recording_segments: Option<Vec<Segment>>,
    pub end: BatchEnd,
}

#[derive(Debug, Default)]
pub enum BatchEnd {
    #[default]
    Finished,
    Stopped,
    /// A program file is missing; the remaining files were not tried.
    Fatal(String),
}

#[derive(Clone, Debug)]
pub struct RecordRequest {
    pub mic: Option<String>,
    pub mode: RecordMode,
    pub dest_dir: PathBuf,
    pub pause: PauseToken,
}

#[derive(Debug)]
pub enum RecordEnd {
    Saved {
        audio: PathBuf,
        transcript: Option<PathBuf>,
        transcript_error: Option<String>,
    },
    /// Stop was pressed before anything was captured.
    Cancelled,
    Failed {
        error: String,
    },
}

#[derive(Debug)]
pub enum FindEnd {
    Saved(PathBuf),
    Cancelled,
    Failed(String),
}

/// Run `work` on a named thread and send the event it ends with. `failed`
/// makes that event when the thread cannot start.
fn spawn(
    name: &str,
    outbox: &Outbox,
    failed: impl FnOnce(String) -> Event,
    work: impl FnOnce() -> Event + Send + 'static,
) {
    let done = outbox.clone();
    let thread = std::thread::Builder::new()
        .name(name.into())
        .spawn(move || done.send(work()));
    if let Err(error) = thread {
        outbox.send(failed(error.to_string()));
    }
}

pub fn spawn_batch(paths: Paths, request: BatchRequest, cancel: CancelToken, outbox: Outbox) {
    let files = request.files.clone();
    let reports = outbox.clone();
    spawn(
        "TranscriptionWorker",
        &outbox,
        |error| {
            Event::BatchDone(BatchDone {
                failed: files,
                end: BatchEnd::Fatal(format!("Could not start transcription: {error}")),
                ..BatchDone::default()
            })
        },
        move || Event::BatchDone(batch(&paths, request, &cancel, &reports)),
    );
}

fn batch(paths: &Paths, request: BatchRequest, cancel: &CancelToken, outbox: &Outbox) -> BatchDone {
    let total = request.files.len();
    let mut done = BatchDone::default();
    // Two inputs with the same stem (interview.mp3 and interview.wav,
    // or same-named files from different folders) must not overwrite
    // each other's transcript.
    let mut planned = request.taken.clone();

    for (index, input) in request.files.iter().enumerate() {
        if cancel.is_cancelled() {
            done.end = BatchEnd::Stopped;
            break;
        }
        outbox.send(Event::FileState(input.clone(), FileState::Working));
        let name = input.file_name().and_then(|n| n.to_str()).unwrap_or("?");
        outbox.log("");
        outbox.log(&"─".repeat(50));
        outbox.log(&format!("[File {}/{total}] {name}", index + 1));
        match transcribe_file(paths, &request, input, &mut planned, cancel, outbox) {
            Ok((output, segments)) => {
                done.saved.push(output.clone());
                done.recording_segments = request.best_quality.then_some(segments);
                let input = input.clone();
                outbox.send(Event::FileSaved { input, output });
                continue;
            }
            Err(Error::Cancelled) => {
                outbox.log("[Cancelled] Operation stopped by user");
                outbox.send(Event::FileState(input.clone(), FileState::Stopped));
                done.end = BatchEnd::Stopped;
                break;
            }
            Err(error @ (Error::FfmpegNotFound(_) | Error::ModelNotFound(_))) => {
                outbox.log(&format!("[Fatal] {error}"));
                done.end = BatchEnd::Fatal(error.to_string());
            }
            Err(
                error @ (Error::FfmpegExtraction(_)
                | Error::Transcription(_)
                | Error::WriteTranscript(_)),
            ) => outbox.log(&format!("[Error] {name}: {error}")),
            Err(error) => outbox.log(&format!("[Unexpected Error] {name}: {error}")),
        }
        outbox.send(Event::FileState(input.clone(), FileState::Failed));
        done.failed.push(input.clone());
        if matches!(done.end, BatchEnd::Fatal(_)) {
            break;
        }
    }
    let failed = done.failed.len();
    if matches!(done.end, BatchEnd::Finished) && (1..total).contains(&failed) {
        outbox.log("");
        outbox.log(&format!(
            "[Summary] Completed with {failed} error(s) out of {total} file(s)"
        ));
    }
    done
}

/// One file: extract its audio, transcribe it and save the transcript.
fn transcribe_file(
    paths: &Paths,
    request: &BatchRequest,
    input: &Path,
    planned: &mut HashSet<PathBuf>,
    cancel: &CancelToken,
    outbox: &Outbox,
) -> Result<(PathBuf, Vec<Segment>), Error> {
    let reporter: Arc<dyn Reporter> = Arc::new(outbox.clone());
    reporter.status(easyscribe_core::Status::ExtractingAudio);
    reporter.progress(0.0);
    let temp = ffmpeg::extract_audio(paths, input, cancel, reporter.as_ref()).map_err(|error| {
        // A disk error here is a failed extraction, not an unexpected one.
        if let Error::Io(io) = error {
            Error::FfmpegExtraction(io.to_string())
        } else {
            error
        }
    })?;

    let output = if request.best_quality {
        outputs::best_quality_output(input)
    } else {
        outputs::transcript_output(input, request.output_folder.as_deref())
    };
    let output = outputs::unique_output_path(output, |path| planned.contains(path));
    planned.insert(output.clone());
    let transcribe = transcriber::TranscribeRequest {
        audio_path: &temp,
        output_path: &output,
        add_timestamps: request.timestamps,
        diarize: request.diarize,
    };
    let result = transcriber::transcribe(paths, &transcribe, cancel, &reporter, Some(outbox));
    let _ = std::fs::remove_file(&temp);
    Ok((output, result?))
}

pub fn spawn_recording(paths: Paths, request: RecordRequest, stop: CancelToken, outbox: Outbox) {
    let reports = outbox.clone();
    spawn(
        "RecordingWorker",
        &outbox,
        |error| {
            Event::RecordDone(RecordEnd::Failed {
                error: format!("Could not start recording: {error}"),
            })
        },
        move || {
            let end = record(&paths, &request, &stop, &reports);
            Event::RecordDone(end.unwrap_or_else(|error| RecordEnd::Failed { error }))
        },
    );
}

/// Record until `stop`, then save. An `Err` says why there is no recording.
fn record(
    paths: &Paths,
    request: &RecordRequest,
    stop: &CancelToken,
    outbox: &Outbox,
) -> Result<RecordEnd, String> {
    let models = match request.mode {
        RecordMode::Live => {
            outbox.status(easyscribe_core::Status::LoadingModel);
            Some(live::load_models(paths).map_err(|error| {
                format!(
                    "A program file is missing or damaged. Please download EasyScribe again.\n{error}"
                )
            })?)
        }
        RecordMode::Best => None,
    };

    // Stop pressed while "Getting ready": do not open the microphone
    // for a session that is already cancelled, and do not turn that
    // into a "recording was not saved" error.
    if stop.is_cancelled() {
        return Ok(RecordEnd::Cancelled);
    }

    let mut recorder = open_microphone(paths, request, outbox)?;
    // From here to `save_recording` nothing may return early: the audio is not saved yet.
    let mut live = models
        .zip(recorder.vad_queue())
        .and_then(|(models, queue)| {
            let (sender, events) = std::sync::mpsc::channel();
            let cancel = CancelToken::new();
            match live::start(models, queue.clone(), cancel.clone(), sender) {
                Ok(thread) => {
                    outbox.log("[Record] Listening. Select Stop recording when done");
                    Some(LiveWords {
                        thread,
                        cancel,
                        events,
                        queue,
                        lines: Vec::new(),
                    })
                }
                Err(error) => {
                    outbox.log(&format!("[Error] Live transcription failed: {error}"));
                    None
                }
            }
        });
    listen(&recorder, live.as_mut(), stop, outbox);
    if request.mode == RecordMode::Live {
        outbox.status(easyscribe_core::Status::Finishing);
    }
    let lines = live.map(|live| live.finish(outbox)).unwrap_or_default();
    save_recording(&mut recorder, request, &lines, outbox)
}

fn open_microphone(
    paths: &Paths,
    request: &RecordRequest,
    outbox: &Outbox,
) -> Result<MicRecorder, String> {
    let live = request.mode == RecordMode::Live;
    let mut recorder = MicRecorder::new();
    recorder
        .start(
            request.mic.as_deref(),
            &paths.recordings_work_dir,
            live,
            request.pause.clone(),
        )
        .map_err(|error| {
            format!(
                "Could not record: {error}\nCheck that a microphone is connected, and that {}.",
                MIC_PERMISSION
            )
        })?;
    outbox.send(Event::RecordStarted);
    outbox.status(easyscribe_core::Status::Recording);
    outbox.log(if live {
        "[Record] Starting live recording…"
    } else {
        "[Record] Starting recording (best quality transcript after the stop)…"
    });
    Ok(recorder)
}

/// The live transcript of a recording in progress.
struct LiveWords {
    thread: JoinHandle<()>,
    cancel: CancelToken,
    events: Receiver<LiveEvent>,
    queue: Arc<AudioQueue>,
    /// The finished sentences, which are saved after the stop.
    lines: Vec<String>,
}

impl LiveWords {
    /// Pass on what the live thread has sent.
    fn forward(events: &Receiver<LiveEvent>, lines: &mut Vec<String>, outbox: &Outbox) {
        for event in events.try_iter() {
            if let LiveEvent::Text(text) = &event {
                lines.push(text.clone());
            }
            outbox.send(Event::Live(event));
        }
    }

    /// Let the thread work through the queued audio and return all the sentences.
    /// Those already received are kept even when the thread died.
    fn finish(mut self, outbox: &Outbox) -> Vec<String> {
        self.cancel.cancel();
        if self.thread.join().is_err() {
            outbox.log("[Error] The live transcript stopped early. The full recording is saved");
        }
        Self::forward(&self.events, &mut self.lines, outbox);
        self.lines
    }
}

/// Keep the window up to date until `stop`.
fn listen(
    recorder: &MicRecorder,
    mut live: Option<&mut LiveWords>,
    stop: &CancelToken,
    outbox: &Outbox,
) {
    let mut overflowed = false;
    let mut last_level = Instant::now();
    while !stop.is_cancelled() {
        if let Some(live) = &mut live {
            LiveWords::forward(&live.events, &mut live.lines, outbox);
            if live.queue.dropped() && !overflowed {
                overflowed = true;
                outbox.send(Event::LiveOverflow);
            }
        }
        if last_level.elapsed() >= Duration::from_millis(100) {
            last_level = Instant::now();
            outbox.send(Event::RecordTick {
                // The sample count excludes paused time, so the timer
                // freezes on Pause and matches the WAV duration.
                seconds: recorder.recorded_seconds(),
                level: recorder.get_level(),
            });
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Save the audio, and beside it the live sentences when there are any.
fn save_recording(
    recorder: &mut MicRecorder,
    request: &RecordRequest,
    lines: &[String],
    outbox: &Outbox,
) -> Result<RecordEnd, String> {
    outbox.status(easyscribe_core::Status::SavingRecording);
    let saved = recorder
        .stop(true, Some(&request.dest_dir))
        .map_err(|error| format!("Could not save the recording: {error}"))?;
    // Stopped before any samples were kept (for example paused at
    // 00:00). `stop` removed the empty pair; this is a cancel, not
    // a save failure.
    let Some(wav) = saved else {
        return Ok(RecordEnd::Cancelled);
    };
    if wav.parent() != Some(request.dest_dir.as_path()) {
        outbox.log(&format!(
            "[Warning] Could not save to {}. The recording is in {}",
            request.dest_dir.display(),
            wav.parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        ));
    }
    outbox.log(&format!("[Done] Audio saved: {}", wav.display()));
    let mut transcript = None;
    let mut transcript_error = None;
    if !lines.is_empty() {
        let target = outputs::transcript_output(&wav, None);
        match std::fs::write(&target, format!("{}\n", lines.join("\n"))) {
            Ok(()) => {
                outbox.log(&format!("[Done] Transcript saved: {}", target.display()));
                transcript = Some(target);
            }
            Err(write_error) => {
                transcript_error = Some(format!("Could not save the transcript: {write_error}"));
                outbox.log(&format!(
                    "[Error] Could not write transcript: {write_error}"
                ));
            }
        }
    }
    Ok(RecordEnd::Saved {
        audio: wav,
        transcript,
        transcript_error,
    })
}

pub fn spawn_find_speakers(
    paths: Paths,
    audio: PathBuf,
    segments: Vec<Segment>,
    output: PathBuf,
    cancel: CancelToken,
    outbox: Outbox,
) {
    let reports = outbox.clone();
    spawn(
        "SpeakersWorker",
        &outbox,
        |error| Event::FindDone {
            end: FindEnd::Failed(format!("Could not start finding speakers: {error}")),
            took: 0.0,
        },
        move || {
            let started = Instant::now();
            let end = find_speakers(&paths, &audio, &segments, output, &cancel, &reports);
            Event::FindDone {
                end,
                took: started.elapsed().as_secs_f64(),
            }
        },
    );
}

fn find_speakers(
    paths: &Paths,
    audio: &Path,
    segments: &[Segment],
    output: PathBuf,
    cancel: &CancelToken,
    outbox: &Outbox,
) -> FindEnd {
    let reporter: Arc<dyn Reporter> = Arc::new(outbox.clone());
    let result = transcriber::add_speakers_to_file(
        paths,
        audio,
        segments,
        &output,
        cancel,
        &reporter,
        Some(outbox),
    );
    match result {
        Ok(()) => FindEnd::Saved(output),
        Err(Error::Cancelled) => {
            reporter.log("[Cancelled] Operation stopped by user");
            FindEnd::Cancelled
        }
        Err(error) => {
            reporter.log(&format!("[Error] {error}"));
            FindEnd::Failed(error.to_string())
        }
    }
}
