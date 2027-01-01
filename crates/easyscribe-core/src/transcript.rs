//! Transcript formatting and speaker assignment.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use crate::model::{AssignedSegment, Segment, Turn};
use crate::{Error, Result};

const BLOCK_GAP_SEC: f64 = 2.0;

/// `HH:MM:SS`, as used in transcript timestamps.
fn format_hms(seconds: f64) -> String {
    let total = seconds.max(0.0) as u64;
    let (h, m, s) = (total / 3600, (total % 3600) / 60, total % 60);
    format!("{h:02}:{m:02}:{s:02}")
}

#[derive(Clone, Copy)]
enum Style<'a> {
    Plain,
    /// Speaker-labelled, with the name to show for each speaker id.
    Speakers(&'a HashMap<String, String>),
}

/// Group `(speaker id, text, start, end)` lines into blocks separated by a
/// blank line. A new block starts when the speaker shown changes and, with
/// timestamps, when the silence before a line is at least 2.0 s.
fn build<'a>(
    lines: impl Iterator<Item = (&'a str, &'a str, f64, f64)>,
    style: Style<'a>,
    add_timestamps: bool,
) -> String {
    let mut blocks: Vec<(Option<&str>, f64, Vec<&str>)> = Vec::new();
    let mut prev_end = 0.0;
    for (id, text, start, end) in lines {
        let name = match style {
            Style::Plain => None,
            Style::Speakers(names) => Some(names.get(id).map_or(id, String::as_str)),
        };
        let after_silence = add_timestamps && start - prev_end >= BLOCK_GAP_SEC;
        match blocks.last_mut() {
            Some((speaker, _, texts)) if *speaker == name && !after_silence => texts.push(text),
            _ => blocks.push((name, start, vec![text])),
        }
        prev_end = end;
    }
    blocks
        .into_iter()
        .map(|(speaker, start, texts)| {
            let text = texts.join(" ");
            match (add_timestamps, speaker) {
                (false, None) => text,
                (false, Some(name)) => format!("[{name}]\n{text}"),
                (true, None) => format!("[{}]\n{text}", format_hms(start)),
                (true, Some(name)) => format!("[{}] [{name}]\n{text}", format_hms(start)),
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Join raw segments into the plain transcript.
pub fn build_plain_transcript(segments: &[Segment], add_timestamps: bool) -> String {
    let lines = segments
        .iter()
        .map(|s| ("", s.text.as_str(), s.start, s.end));
    build(lines, Style::Plain, add_timestamps)
}

/// Join diarized segments into a speaker-labelled transcript.
pub fn build_diarized_transcript(
    assigned: &[AssignedSegment],
    speaker_map: &HashMap<String, String>,
    add_timestamps: bool,
) -> String {
    let lines = assigned
        .iter()
        .map(|s| (s.speaker.as_str(), s.text.as_str(), s.start, s.end));
    build(lines, Style::Speakers(speaker_map), add_timestamps)
}

/// Assign each transcript segment to the speaker whose turn overlaps it most.
/// No overlap at all falls back to `SPEAKER_00`, exactly as before.
pub fn assign_speakers(segments: &[Segment], turns: &[Turn]) -> Vec<AssignedSegment> {
    segments
        .iter()
        .map(|seg| {
            let mut best = ("SPEAKER_00", 0.0_f64);
            for turn in turns {
                let overlap = seg.end.min(turn.end) - seg.start.max(turn.start);
                if overlap > best.1 {
                    best = (turn.speaker.as_str(), overlap);
                }
            }
            AssignedSegment {
                speaker: best.0.to_owned(),
                text: seg.text.clone(),
                start: seg.start,
                end: seg.end,
            }
        })
        .collect()
}

/// Seconds covered by the transcript lines, overlaps counted once.
pub fn speech_seconds(segments: &[Segment]) -> f64 {
    let mut sorted: Vec<&Segment> = segments.iter().collect();
    sorted.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut total = 0.0;
    let mut reach = 0.0;
    for seg in sorted {
        let start = seg.start.max(reach);
        if seg.end > start {
            total += seg.end - start;
            reach = seg.end;
        }
    }
    total
}

/// Write a transcript with a single trailing newline. Write to a temporary
/// file, flush it to disk, then rename, so a full disk cannot destroy an older
/// good transcript at the same path.
pub fn write_transcript(output_path: &Path, text: &str) -> Result<()> {
    let write = || -> std::io::Result<()> {
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let extension = output_path.extension().and_then(|e| e.to_str());
        let tmp = output_path.with_extension(format!(
            "{}.tmp-{}",
            extension.unwrap_or("txt"),
            std::process::id()
        ));
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(format!("{text}\n").as_bytes())?;
        file.sync_all()?;
        drop(file);
        let _ = std::fs::remove_file(output_path);
        std::fs::rename(&tmp, output_path)
    };
    write().map_err(|e| {
        let path = output_path.display();
        Error::WriteTranscript(if e.kind() == std::io::ErrorKind::PermissionDenied {
            format!(
                "Cannot write to output file.\nThe file may be open in another program: {path}\n\n{e}"
            )
        } else {
            format!("Failed to write transcript: {path}\n\n{e}")
        })
    })
}

/// Extract up to `max_duration` seconds of a speaker's longest turn from a WAV
/// file. Returns `false` if the speaker has no turn or the WAV cannot be read.
pub fn extract_speaker_clip(
    audio_path: &Path,
    turns: &[Turn],
    speaker: &str,
    out_path: &Path,
    max_duration: f64,
) -> bool {
    let longest = turns
        .iter()
        .filter(|t| t.speaker == speaker)
        .max_by(|a, b| (a.end - a.start).total_cmp(&(b.end - b.start)));
    let Some(turn) = longest else {
        return false;
    };
    let clip_end = turn.end.min(turn.start + max_duration);
    write_wav_slice(audio_path, turn.start, clip_end, out_path)
        .inspect_err(|e| log::warn!("Could not extract speaker clip for {speaker}: {e}"))
        .is_ok()
}

/// Copy a time range of an existing WAV verbatim (keeping channels, width and
/// rate). Stream the requested
/// frames instead of loading the whole recording into memory.
fn write_wav_slice(input: &Path, start: f64, end: f64, output: &Path) -> Result<()> {
    let mut reader = hound::WavReader::open(input)?;
    let spec = reader.spec();
    let sr = spec.sample_rate as f64;
    let start_frame = (start.max(0.0) * sr) as u64;
    let frames = ((end - start) * sr).max(0.0) as u64;
    let channels = spec.channels as u64;
    let offset = usize::try_from(start_frame.saturating_mul(channels)).unwrap_or(usize::MAX);
    let count = usize::try_from(frames.saturating_mul(channels)).unwrap_or(usize::MAX);
    let mut writer = hound::WavWriter::create(output, spec)?;

    match spec.sample_format {
        hound::SampleFormat::Int if spec.bits_per_sample <= 16 => {
            copy_samples::<i16>(&mut reader, &mut writer, offset, count)
        }
        hound::SampleFormat::Int => copy_samples::<i32>(&mut reader, &mut writer, offset, count),
        hound::SampleFormat::Float => copy_samples::<f32>(&mut reader, &mut writer, offset, count),
    }?;
    writer.finalize()?;
    Ok(())
}

fn copy_samples<S: hound::Sample>(
    reader: &mut hound::WavReader<impl std::io::Read>,
    writer: &mut hound::WavWriter<impl Write + std::io::Seek>,
    offset: usize,
    count: usize,
) -> hound::Result<()> {
    for sample in reader.samples::<S>().skip(offset).take(count) {
        writer.write_sample(sample?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: f64, end: f64, text: &str) -> Segment {
        Segment::new(start, end, text)
    }

    #[test]
    fn plain_empty() {
        assert_eq!(build_plain_transcript(&[], false), "");
        assert_eq!(build_plain_transcript(&[], true), "");
    }

    #[test]
    fn plain_no_timestamps_joins_with_space() {
        let segs = [seg(0.0, 1.0, "Hello"), seg(1.0, 2.0, "world.")];
        assert_eq!(build_plain_transcript(&segs, false), "Hello world.");
    }

    #[test]
    fn plain_timestamps_single_block() {
        let segs = [seg(0.0, 1.0, "Hello"), seg(1.5, 2.5, "world.")];
        assert_eq!(
            build_plain_transcript(&segs, true),
            "[00:00:00]\nHello world."
        );
    }

    #[test]
    fn plain_timestamps_splits_on_gap() {
        let segs = [seg(0.0, 1.0, "Hello."), seg(10.0, 11.0, "Goodbye.")];
        assert_eq!(
            build_plain_transcript(&segs, true),
            "[00:00:00]\nHello.\n\n[00:00:10]\nGoodbye."
        );
    }

    #[test]
    fn diarized_groups_consecutive_speakers() {
        let assigned = vec![
            AssignedSegment {
                speaker: "SPEAKER_00".into(),
                text: "Hello,".into(),
                start: 0.0,
                end: 1.0,
            },
            AssignedSegment {
                speaker: "SPEAKER_00".into(),
                text: "how are you?".into(),
                start: 1.0,
                end: 2.0,
            },
            AssignedSegment {
                speaker: "SPEAKER_01".into(),
                text: "Fine, thanks.".into(),
                start: 2.0,
                end: 3.0,
            },
        ];
        let map = HashMap::from([
            ("SPEAKER_00".to_string(), "Speaker 1".to_string()),
            ("SPEAKER_01".to_string(), "Speaker 2".to_string()),
        ]);
        assert_eq!(
            build_diarized_transcript(&assigned, &map, false),
            "[Speaker 1]\nHello, how are you?\n\n[Speaker 2]\nFine, thanks."
        );
    }

    #[test]
    fn diarized_timestamps_split_on_speaker_and_gap() {
        let assigned = vec![
            AssignedSegment {
                speaker: "SPEAKER_00".into(),
                text: "Hello.".into(),
                start: 0.0,
                end: 1.0,
            },
            AssignedSegment {
                speaker: "SPEAKER_00".into(),
                text: "Still talking.".into(),
                start: 1.2,
                end: 2.0,
            },
            AssignedSegment {
                speaker: "SPEAKER_01".into(),
                text: "Reply.".into(),
                start: 2.0,
                end: 3.0,
            },
            AssignedSegment {
                speaker: "SPEAKER_01".into(),
                text: "More.".into(),
                start: 10.0,
                end: 11.0,
            },
        ];
        let map = HashMap::from([
            ("SPEAKER_00".to_string(), "Speaker 1".to_string()),
            ("SPEAKER_01".to_string(), "Speaker 2".to_string()),
        ]);
        assert_eq!(
            build_diarized_transcript(&assigned, &map, true),
            "[00:00:00] [Speaker 1]\nHello. Still talking.\n\n\
             [00:00:02] [Speaker 2]\nReply.\n\n\
             [00:00:10] [Speaker 2]\nMore."
        );
    }

    #[test]
    fn diarized_unmapped_speaker_keeps_raw_label() {
        let assigned = vec![AssignedSegment {
            speaker: "SPEAKER_05".into(),
            text: "Hi.".into(),
            start: 0.0,
            end: 1.0,
        }];
        assert_eq!(
            build_diarized_transcript(&assigned, &HashMap::new(), false),
            "[SPEAKER_05]\nHi."
        );
    }

    #[test]
    fn assign_picks_max_overlap() {
        let segs = [seg(0.0, 2.0, "Hello"), seg(5.0, 7.0, "world")];
        let turns = [
            Turn::new(0.0, 1.5, "SPEAKER_00"),
            Turn::new(1.5, 4.0, "SPEAKER_01"),
            Turn::new(4.5, 8.0, "SPEAKER_02"),
        ];
        let assigned = assign_speakers(&segs, &turns);
        assert_eq!(assigned[0].speaker, "SPEAKER_00");
        assert_eq!(assigned[1].speaker, "SPEAKER_02");
    }

    #[test]
    fn assign_without_overlap_defaults_to_first_speaker() {
        let assigned = assign_speakers(
            &[seg(100.0, 101.0, "lonely")],
            &[Turn::new(0.0, 1.0, "SPEAKER_03")],
        );
        assert_eq!(assigned[0].speaker, "SPEAKER_00");
    }

    #[test]
    fn hms_rounds_down_and_counts_hours() {
        assert_eq!(format_hms(0.0), "00:00:00");
        assert_eq!(format_hms(3661.9), "01:01:01");
    }
}
