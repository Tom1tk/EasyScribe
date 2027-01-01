//! Background workers. They own every long-running operation and communicate
//! with the UI only through [`Event`] values.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use easyscribe_core::live::{self, LiveEvent};
use easyscribe_core::mic::MicRecorder;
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

#[derive(Debug)]
pub struct BatchDone {
    pub saved: Vec<PathBuf>,
    pub failed: Vec<PathBuf>,
    pub recording_segments: Option<Vec<Segment>>,
    pub end: BatchEnd,
}

#[derive(Debug)]
pub enum BatchEnd {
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
                saved: Vec::new(),
                failed: files,
                recording_segments: None,
                end: BatchEnd::Fatal(format!("Could not start transcription: {error}")),
            })
        },
        move || Event::BatchDone(batch(&paths, request, &cancel, &reports)),
    );
}

fn batch(paths: &Paths, request: BatchRequest, cancel: &CancelToken, outbox: &Outbox) -> BatchDone {
    let reporter: Arc<dyn Reporter> = Arc::new(outbox.clone());
    let total = request.files.len();
    let mut saved = Vec::new();
    let mut failed = Vec::new();
    let mut recording_segments = None;
    let mut end = BatchEnd::Finished;
    // Two inputs with the same stem (interview.mp3 and interview.wav,
    // or same-named files from different folders) must not overwrite
    // each other's transcript.
    let mut planned: HashSet<PathBuf> = request.taken;

    for (index, input) in request.files.iter().enumerate() {
        if cancel.is_cancelled() {
            end = BatchEnd::Stopped;
            break;
        }
        outbox.send(Event::FileState(input.clone(), FileState::Working));
        reporter.log("");
        reporter.log(&"─".repeat(50));
        reporter.log(&format!(
            "[File {}/{}] {}",
            index + 1,
            total,
            input.file_name().and_then(|n| n.to_str()).unwrap_or("?")
        ));

        reporter.status(easyscribe_core::Status::ExtractingAudio);
        reporter.progress(0.0);
        let temp = match ffmpeg::extract_audio(paths, input, cancel, reporter.as_ref()) {
            Ok(temp) => temp,
            Err(Error::Cancelled) => {
                reporter.log("[Cancelled] Operation stopped by user");
                outbox.send(Event::FileState(input.clone(), FileState::Stopped));
                end = BatchEnd::Stopped;
                break;
            }
            Err(error @ (Error::FfmpegNotFound(_) | Error::ModelNotFound(_))) => {
                reporter.log(&format!("[Fatal] {error}"));
                outbox.send(Event::FileState(input.clone(), FileState::Failed));
                failed.push(input.clone());
                end = BatchEnd::Fatal(error.to_string());
                break;
            }
            Err(error) => {
                reporter.log(&format!(
                    "[Error] {}: {error}",
                    input.file_name().and_then(|n| n.to_str()).unwrap_or("?")
                ));
                outbox.send(Event::FileState(input.clone(), FileState::Failed));
                failed.push(input.clone());
                continue;
            }
        };

        let output = if request.best_quality {
            outputs::best_quality_output(input)
        } else {
            outputs::transcript_output(input, request.output_folder.as_deref())
        };
        let output = outputs::unique_output_path(output, &planned);
        planned.insert(output.clone());
        let transcribe = transcriber::TranscribeRequest {
            audio_path: &temp,
            output_path: &output,
            add_timestamps: request.timestamps,
            diarize: request.diarize,
        };
        let result = transcriber::transcribe(paths, &transcribe, cancel, &reporter, Some(outbox));
        let _ = std::fs::remove_file(&temp);
        match result {
            Ok(segments) => {
                saved.push(output.clone());
                if request.best_quality {
                    recording_segments = Some(segments);
                }
                outbox.send(Event::FileSaved {
                    input: input.clone(),
                    output,
                });
            }
            Err(Error::Cancelled) => {
                reporter.log("[Cancelled] Operation stopped by user");
                outbox.send(Event::FileState(input.clone(), FileState::Stopped));
                end = BatchEnd::Stopped;
                break;
            }
            Err(error @ (Error::FfmpegNotFound(_) | Error::ModelNotFound(_))) => {
                reporter.log(&format!("[Fatal] {error}"));
                outbox.send(Event::FileState(input.clone(), FileState::Failed));
                failed.push(input.clone());
                end = BatchEnd::Fatal(error.to_string());
                break;
            }
            Err(
                error @ (Error::FfmpegExtraction(_)
                | Error::Transcription(_)
                | Error::WriteTranscript(_)),
            ) => {
                reporter.log(&format!(
                    "[Error] {}: {error}",
                    input.file_name().and_then(|n| n.to_str()).unwrap_or("?")
                ));
                outbox.send(Event::FileState(input.clone(), FileState::Failed));
                failed.push(input.clone());
            }
            Err(error) => {
                reporter.log(&format!(
                    "[Unexpected Error] {}: {error}",
                    input.file_name().and_then(|n| n.to_str()).unwrap_or("?")
                ));
                outbox.send(Event::FileState(input.clone(), FileState::Failed));
                failed.push(input.clone());
            }
        }
    }
    if !failed.is_empty() && matches!(end, BatchEnd::Finished) && failed.len() < total {
        reporter.log("");
        reporter.log(&format!(
            "[Summary] Completed with {} error(s) out of {total} file(s)",
            failed.len()
        ));
    }
    BatchDone {
        saved,
        failed,
        recording_segments,
        end,
    }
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
        move || Event::RecordDone(record(&paths, &request, &stop, &reports)),
    );
}

fn record(
    paths: &Paths,
    request: &RecordRequest,
    stop: &CancelToken,
    outbox: &Outbox,
) -> RecordEnd {
    let reporter: Arc<dyn Reporter> = Arc::new(outbox.clone());
    let mut recorder = MicRecorder::new();
    let live_mode = request.mode == RecordMode::Live;
    let mut live_models = None;
    if live_mode {
        reporter.status(easyscribe_core::Status::LoadingModel);
        match live::load_models(paths) {
            Ok(models) => live_models = Some(models),
            Err(error) => {
                return RecordEnd::Failed {
                    error: format!(
                        "A program file is missing or damaged. Please download EasyScribe again.\n{error}"
                    ),
                };
            }
        }
    }

    // Stop pressed while "Getting ready": do not open the microphone
    // for a session that is already cancelled, and do not turn that
    // into a "recording was not saved" error.
    if stop.is_cancelled() {
        return RecordEnd::Cancelled;
    }

    if let Err(error) = recorder.start(
        request.mic.as_deref(),
        &paths.recordings_work_dir,
        live_mode,
        request.pause.clone(),
    ) {
        return RecordEnd::Failed {
            error: format!(
                "Could not record: {error}\nCheck that a microphone is connected, and that {}.",
                MIC_PERMISSION
            ),
        };
    }
    outbox.send(Event::RecordStarted);
    reporter.status(easyscribe_core::Status::Recording);
    reporter.log(if live_mode {
        "[Record] Starting live recording…"
    } else {
        "[Record] Starting recording (best quality transcript after the stop)…"
    });

    let mut live = None;
    let live_cancel = CancelToken::new();
    let mut lines: Vec<String> = Vec::new();
    if let (Some(models), Some(queue)) = (live_models, recorder.vad_queue()) {
        let (live_tx, rx) = std::sync::mpsc::channel();
        match live::start(models, queue.clone(), live_cancel.clone(), live_tx) {
            Ok(thread) => {
                live = Some((thread, rx, queue));
                reporter.log("[Record] Listening. Select Stop recording when done");
            }
            Err(error) => {
                reporter.log(&format!("[Error] Live transcription failed: {error}"));
            }
        }
    }
    let show = |event: LiveEvent, lines: &mut Vec<String>| {
        if let LiveEvent::Text(text) = &event {
            lines.push(text.clone());
        }
        outbox.send(Event::Live(event));
    };
    let mut overflowed = false;

    let mut last_level = Instant::now();
    while !stop.is_cancelled() {
        if let Some((_, rx, queue)) = &live {
            for event in rx.try_iter() {
                show(event, &mut lines);
            }
            if queue.dropped() && !overflowed {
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

    if live_mode {
        reporter.status(easyscribe_core::Status::Finishing);
        live_cancel.cancel();
        if let Some((thread, rx, _)) = live {
            if thread.join().is_err() {
                reporter
                    .log("[Error] The live transcript stopped early. The full recording is saved");
            }
            for event in rx.try_iter() {
                show(event, &mut lines);
            }
        }
    }
    reporter.status(easyscribe_core::Status::SavingRecording);
    let wav = match recorder.stop(true, Some(&request.dest_dir)) {
        Ok(Some(wav)) => wav,
        // Stopped before any samples were kept (for example paused at
        // 00:00). `stop` removed the empty pair; this is a cancel, not
        // a save failure.
        Ok(None) => return RecordEnd::Cancelled,
        Err(error) => {
            return RecordEnd::Failed {
                error: format!("Could not save the recording: {error}"),
            };
        }
    };
    if wav.parent() != Some(request.dest_dir.as_path()) {
        reporter.log(&format!(
            "[Warning] Could not save to {}. The recording is in {}",
            request.dest_dir.display(),
            wav.parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        ));
    }
    reporter.log(&format!("[Done] Audio saved: {}", wav.display()));
    let mut transcript = None;
    let mut transcript_error = None;
    if live_mode && !lines.is_empty() {
        let target = outputs::transcript_output(&wav, None);
        let text = format!("{}\n", lines.join("\n"));
        match std::fs::write(&target, text) {
            Ok(()) => {
                reporter.log(&format!("[Done] Transcript saved: {}", target.display()));
                transcript = Some(target);
            }
            Err(write_error) => {
                transcript_error = Some(format!("Could not save the transcript: {write_error}"));
                reporter.log(&format!(
                    "[Error] Could not write transcript: {write_error}"
                ));
            }
        }
    }
    RecordEnd::Saved {
        audio: wav,
        transcript,
        transcript_error,
    }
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
