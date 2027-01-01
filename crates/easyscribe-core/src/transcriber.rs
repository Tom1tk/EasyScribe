//! File transcription: speech model, speakers, transcript writing.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::audio::wav_duration;
use crate::diarizer::{DiarizationEngine, SpeakerNaming, SpeakerPreview, diarize_in_child};
use crate::ffmpeg::fmt_duration;
use crate::model::{Segment, Status, Turn};
use crate::outputs::file_name;
use crate::report::CancelToken;
use crate::transcript::{
    assign_speakers, build_diarized_transcript, build_plain_transcript, extract_speaker_clip,
    write_transcript,
};
use crate::{Error, Paths, Reporter, Result, openasr};

/// Seconds covered by the raw transcript lines (used by the time estimate).
pub use crate::transcript::speech_seconds as transcript_speech_seconds;

#[derive(Debug, Clone)]
pub struct TranscribeRequest<'a> {
    pub audio_path: &'a Path,
    pub output_path: &'a Path,
    pub add_timestamps: bool,
    pub diarize: bool,
}

/// Transcribe `audio_path` into `output_path`; returns the timed lines.
pub fn transcribe(
    paths: &Paths,
    request: &TranscribeRequest<'_>,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<Vec<Segment>> {
    cancel.check()?;
    reporter.status(Status::Transcribing);
    log::info!(
        "Transcribing: {} → {}",
        request.audio_path.display(),
        request.output_path.display()
    );
    reporter.log(&format!(
        "[Transcribe] Starting: {}",
        file_name(request.audio_path)
    ));
    let duration = wav_duration(request.audio_path)
        .map_err(|e| Error::Transcription(format!("Could not load audio: {e}")))?;
    reporter.log(&format!(
        "[Transcribe] Audio duration: {}",
        fmt_duration(duration)
    ));

    let started = Instant::now();
    reporter.log(&format!(
        "[Transcribe] timestamps: {}, speakers: {}",
        on_off(request.add_timestamps),
        on_off(request.diarize)
    ));
    let raw_segments = openasr::transcribe_file(paths, request.audio_path, cancel, reporter)?;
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
    if request.diarize && !raw_segments.is_empty() {
        match speaker_transcript(
            paths,
            request.audio_path,
            &raw_segments,
            request.add_timestamps,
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
        labelled.unwrap_or_else(|| build_plain_transcript(&raw_segments, request.add_timestamps));

    save(request.output_path, &text, reporter.as_ref())?;
    let size_kb = std::fs::metadata(request.output_path).map_or(0, |m| m.len().div_ceil(1024));
    reporter.log(&format!(
        "[Done] Saved: {}  ({} KB)",
        request.output_path.display(),
        size_kb
    ));
    Ok(raw_segments)
}

/// Extract `input`'s audio to a temporary WAV, transcribe it into `output`,
/// and always remove the temporary file. The agent server uses this; the
/// window's batch worker runs the same steps inline so it can report each
/// file's state.
pub fn transcribe_media(
    paths: &Paths,
    input: &Path,
    output: &Path,
    add_timestamps: bool,
    diarize: bool,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
) -> Result<Vec<Segment>> {
    reporter.status(Status::ExtractingAudio);
    reporter.progress(0.0);
    let temp = crate::ffmpeg::extract_audio(paths, input, cancel, reporter.as_ref())?;
    let request = TranscribeRequest {
        audio_path: &temp,
        output_path: output,
        add_timestamps,
        diarize,
    };
    let result = transcribe(paths, &request, cancel, reporter, None);
    let _ = std::fs::remove_file(&temp);
    result
}

/// Add speakers to an existing transcript and write it to `output_path`.
pub fn add_speakers_to_file(
    paths: &Paths,
    audio_path: &Path,
    raw_segments: &[Segment],
    output_path: &Path,
    cancel: &CancelToken,
    reporter: &Arc<dyn Reporter>,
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
    save(output_path, &text, reporter.as_ref())?;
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
    reporter: &Arc<dyn Reporter>,
    naming: Option<&dyn SpeakerNaming>,
) -> Result<String> {
    reporter.status(Status::IdentifyingSpeakers);
    let engine = DiarizationEngine::new(paths.clone());
    let (turns, compute_seconds) = diarize_in_child(paths, audio_path, cancel, reporter.clone())?;
    // An empty result is a valid "one unnamed speaker" case:
    // assign_speakers falls back to SPEAKER_00 and the labelled
    // transcript is still written. Do not fail Find Speakers here.
    // Only the native compute time feeds the speed estimate. Process start,
    // model loading and WAV decoding are fixed costs the estimate models
    // separately via START_SECONDS.
    engine.save_measured_speed(audio_path, raw_segments, compute_seconds);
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
    let mut shares = HashMap::new();
    for turn in turns {
        *shares.entry(turn.speaker.clone()).or_insert(0.0) += (turn.end - turn.start).max(0.0);
    }
    let total = shares.values().sum::<f64>().max(f64::MIN_POSITIVE);
    shares.values_mut().for_each(|share| *share /= total);
    let clips: HashMap<_, _> = names
        .keys()
        .filter_map(|speaker| {
            let clip = paths.temp_dir.join(format!("spk_clip_{speaker}.wav"));
            extract_speaker_clip(audio_path, turns, speaker, &clip, 5.0)
                .then(|| (speaker.clone(), clip))
        })
        .collect();
    let mut preview = SpeakerPreview {
        speaker_map: names,
        clips: clips.clone(),
        shares,
    };
    let result = naming.ask(&mut preview);
    for clip in clips.values() {
        let _ = std::fs::remove_file(clip);
    }
    cancel.check()?;
    result.map(|()| preview.speaker_map)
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
