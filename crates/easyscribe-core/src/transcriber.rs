//! File transcription: speech model, speakers, transcript writing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::audio::wav_duration;
use crate::diarizer::{Speaker, SpeakerNaming, diarize_in_child, save_measured_speed};
use crate::ffmpeg::fmt_duration;
use crate::model::{Segment, Status, Turn};
use crate::outputs::file_name;
use crate::report::CancelToken;
use crate::transcript::{
    assign_speakers, build_diarized_transcript, build_plain_transcript, extract_speaker_clip,
    write_transcript,
};
use crate::{Error, Paths, Reporter, Result, openasr};

/// One media file to transcribe.
#[derive(Debug, Clone)]
pub struct TranscribeRequest {
    pub input: PathBuf,
    pub output: PathBuf,
    pub timestamps: bool,
    pub find_speakers: bool,
}

/// Transcribe a media file through a temporary WAV, which is always removed.
/// Returns the timed lines.
pub fn transcribe_media(
    paths: &Paths,
    request: &TranscribeRequest,
    cancel: &CancelToken,
    reporter: &dyn Reporter,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<Vec<Segment>> {
    reporter.status(Status::ExtractingAudio);
    reporter.progress(0.0);
    let temp = crate::ffmpeg::extract_audio(paths, &request.input, cancel, reporter)?;
    let result = transcribe(paths, &temp, request, cancel, reporter, naming);
    let _ = std::fs::remove_file(&temp);
    result
}

fn transcribe(
    paths: &Paths,
    audio_path: &Path,
    request: &TranscribeRequest,
    cancel: &CancelToken,
    reporter: &dyn Reporter,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<Vec<Segment>> {
    cancel.check()?;
    reporter.status(Status::Transcribing);
    log::info!(
        "Transcribing: {} → {}",
        audio_path.display(),
        request.output.display()
    );
    reporter.log(&format!("[Transcribe] Starting: {}", file_name(audio_path)));
    let duration = wav_duration(audio_path)
        .map_err(|e| Error::Transcription(format!("Could not load audio: {e}")))?;
    reporter.log(&format!(
        "[Transcribe] Audio duration: {}",
        fmt_duration(duration)
    ));

    let started = Instant::now();
    reporter.log(&format!(
        "[Transcribe] timestamps: {}, speakers: {}",
        on_off(request.timestamps),
        on_off(request.find_speakers)
    ));
    let raw_segments = openasr::transcribe_file(paths, audio_path, cancel, reporter)?;
    for segment in &raw_segments {
        reporter.log(&segment.text);
    }

    let word_count: usize = raw_segments
        .iter()
        .map(|s| s.text.split_whitespace().count())
        .sum();
    reporter.log(&format!(
        "[Transcribe] Complete — {} segments, {} words in {}",
        raw_segments.len(),
        word_count,
        fmt_duration(started.elapsed().as_secs_f64())
    ));

    let mut labelled = None;
    if request.find_speakers && !raw_segments.is_empty() {
        match speaker_transcript(
            paths,
            audio_path,
            &raw_segments,
            request.timestamps,
            cancel,
            reporter,
            naming,
        ) {
            Ok(text) => labelled = Some(text),
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(e) => {
                log::warn!("Diarization failed, falling back to plain: {e}");
                reporter.log(&format!(
                    "[Diarize] Warning: {e}. Writing the transcript without speaker names."
                ));
            }
        }
    }
    let text =
        labelled.unwrap_or_else(|| build_plain_transcript(&raw_segments, request.timestamps));

    save(&request.output, &text, reporter)?;
    let size_kb = std::fs::metadata(&request.output).map_or(0, |m| m.len().div_ceil(1024));
    reporter.log(&format!(
        "[Done] Saved: {}  ({} KB)",
        request.output.display(),
        size_kb
    ));
    Ok(raw_segments)
}

/// Add speakers to an existing transcript and write it to `output_path`.
pub fn add_speakers_to_file(
    paths: &Paths,
    audio_path: &Path,
    raw_segments: &[Segment],
    output_path: &Path,
    cancel: &CancelToken,
    reporter: &dyn Reporter,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<()> {
    if raw_segments.is_empty() {
        return Err(Error::Transcription(
            "The transcript has no text to add speakers to.".into(),
        ));
    }
    let text = speaker_transcript(
        paths,
        audio_path,
        raw_segments,
        true,
        cancel,
        reporter,
        naming,
    )?;
    save(output_path, &text, reporter)?;
    reporter.log(&format!("[Done] Saved: {}", output_path.display()));
    Ok(())
}

/// Find speakers and build the speaker-labelled text. If `naming` is provided,
/// it is called after diarization with clips and shares.
fn speaker_transcript(
    paths: &Paths,
    audio_path: &Path,
    raw_segments: &[Segment],
    add_timestamps: bool,
    cancel: &CancelToken,
    reporter: &dyn Reporter,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<String> {
    reporter.status(Status::IdentifyingSpeakers);
    let (turns, compute_seconds) = diarize_in_child(paths, audio_path, cancel, reporter)?;
    // An empty result is a valid "one unnamed speaker" case:
    // assign_speakers falls back to SPEAKER_00 and the labelled
    // transcript is still written. Do not fail Find Speakers here.
    // Only the native compute time feeds the speed estimate. Process start,
    // model loading and WAV decoding are fixed costs the estimate models
    // separately via START_SECONDS.
    save_measured_speed(paths, audio_path, raw_segments, compute_seconds);
    let assigned = assign_speakers(raw_segments, &turns);

    // "Speaker 1", "Speaker 2", … in order of first appearance.
    let mut names = HashMap::new();
    for turn in &turns {
        let number = names.len() + 1;
        names
            .entry(turn.speaker.clone())
            .or_insert_with(|| format!("Speaker {number}"));
    }
    if let Some(naming) = naming
        && !names.is_empty()
    {
        reporter.status(Status::NamingSpeakers);
        names = ask_for_names(paths, audio_path, &turns, names, cancel, naming)?;
    }

    Ok(build_diarized_transcript(&assigned, &names, add_timestamps))
}

/// Show each speaker with a short clip and their share of the talking, and
/// return the names that came back.
fn ask_for_names(
    paths: &Paths,
    audio_path: &Path,
    turns: &[Turn],
    names: HashMap<String, String>,
    cancel: &CancelToken,
    naming: &dyn SpeakerNaming,
) -> Result<HashMap<String, String>> {
    let talking = |turn: &Turn| (turn.end - turn.start).max(0.0);
    let total = turns
        .iter()
        .map(talking)
        .sum::<f64>()
        .max(f64::MIN_POSITIVE);
    let mut speakers: Vec<Speaker> = names
        .into_iter()
        .map(|(id, name)| {
            let clip = paths.temp_dir.join(format!("spk_clip_{id}.wav"));
            let share = turns.iter().filter(|turn| turn.speaker == id).map(talking);
            Speaker {
                share: share.sum::<f64>() / total,
                clip: extract_speaker_clip(audio_path, turns, &id, &clip, 5.0).then_some(clip),
                id,
                name,
            }
        })
        .collect();
    speakers.sort_by(|a, b| a.id.cmp(&b.id));
    let clips: Vec<PathBuf> = speakers.iter().filter_map(|s| s.clip.clone()).collect();
    let result = naming.ask(speakers);
    for clip in clips {
        let _ = std::fs::remove_file(clip);
    }
    cancel.check()?;
    result
}

fn save(output_path: &Path, text: &str, reporter: &dyn Reporter) -> Result<()> {
    reporter.status(Status::WritingTranscript);
    reporter.log(&format!(
        "[Output] Writing transcript to: {}",
        output_path.display()
    ));
    write_transcript(output_path, text)?;
    reporter.progress(1.0);
    Ok(())
}

fn on_off(value: bool) -> &'static str {
    if value { "on" } else { "off" }
}
