//! Crash recovery for raw microphone recordings.
//!
//! The recorder writes int16 PCM plus a JSON sidecar (`samples_written` lets
//! recovery drop a torn final write). Declining recovery keeps both files;
//! accepting converts them to WAV and removes the pair only on success.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::outputs::file_name;
use crate::{Error, Result};

/// Fields an older sidecar does not have take the recorder's defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordingMetadata {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u16,
    pub samples_written: u64,
}

impl Default for RecordingMetadata {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            channels: 1,
            bit_depth: 16,
            samples_written: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Orphan {
    pub pcm_path: PathBuf,
    pub json_path: PathBuf,
    pub metadata: RecordingMetadata,
}

impl Orphan {
    pub fn duration_seconds(&self) -> f64 {
        match self.metadata.sample_rate {
            0 => 0.0,
            rate => self.metadata.samples_written as f64 / f64::from(rate),
        }
    }
}

/// Find `recording_*.pcm` + `.json` pairs, sorted by PCM filename.
pub fn scan_for_orphans(output_dir: &Path) -> Vec<Orphan> {
    let Ok(entries) = std::fs::read_dir(output_dir) else {
        return Vec::new();
    };
    let mut pcm_paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pcm"))
                && file_name(p).starts_with("recording_")
        })
        .collect();
    pcm_paths.sort();

    pcm_paths
        .into_iter()
        .filter_map(|pcm_path| {
            let json_path = pcm_path.with_extension("json");
            if !json_path.exists() {
                return None;
            }
            let metadata = std::fs::read_to_string(&json_path)
                .map_err(Error::from)
                .and_then(|text| serde_json::from_str(&text).map_err(Error::from))
                .inspect_err(|e| log::warn!("Could not read {}: {e}", json_path.display()))
                .ok()?;
            Some(Orphan {
                pcm_path,
                json_path,
                metadata,
            })
        })
        .collect()
}

/// Convert raw int16 PCM to WAV, keeping only `samples_written` samples.
pub fn recover_pcm_to_wav(
    pcm_path: &Path,
    metadata: &RecordingMetadata,
    wav_path: &Path,
) -> Result<()> {
    if metadata.sample_rate == 0 || metadata.channels == 0 || metadata.bit_depth != 16 {
        return Err(Error::Recovery(format!(
            "The recording metadata is invalid (rate {}, {} channel(s), {} bit).",
            metadata.sample_rate, metadata.channels, metadata.bit_depth
        )));
    }
    if metadata.samples_written == 0 {
        return Err(Error::Recovery(
            "The recording contains no saved audio.".into(),
        ));
    }
    let byte_count = (metadata.samples_written as usize).saturating_mul(2);
    let raw = std::fs::read(pcm_path)?;
    let raw = raw.get(..byte_count).unwrap_or(&raw);
    let spec = hound::WavSpec {
        channels: metadata.channels,
        sample_rate: metadata.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let tmp = wav_path.with_extension(format!("wav.tmp-{}", std::process::id()));
    let write = || -> Result<()> {
        let mut writer = hound::WavWriter::create(&tmp, spec)?;
        for chunk in raw.as_chunks::<2>().0 {
            writer.write_sample(i16::from_le_bytes(*chunk))?;
        }
        writer.finalize()?;
        // Reopen for writing: Windows `FlushFileBuffers` (Rust's `sync_all`)
        // fails with access denied on a read-only handle, which made every
        // recording fail to save on Windows.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&tmp)?
            .sync_all()?;
        let _ = std::fs::remove_file(wav_path);
        std::fs::rename(&tmp, wav_path)?;
        Ok(())
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    log::info!(
        "Recovered {} → {} ({} bytes)",
        file_name(pcm_path),
        file_name(wav_path),
        raw.len()
    );
    Ok(())
}

/// Apply the user's choice. `recover == false` deliberately leaves both files
/// alone so the prompt reappears next launch. Returns the WAV path on success.
pub fn handle_orphan(
    pcm_path: &Path,
    json_path: &Path,
    metadata: &RecordingMetadata,
    recover: bool,
    dest_dir: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if !recover {
        return Ok(None);
    }
    let beside = pcm_path.with_extension("wav");
    let in_dest = dest_dir.and_then(|dest| {
        if let Err(e) = std::fs::create_dir_all(dest) {
            log::error!(
                "Could not create {}; recovering next to the raw file: {e}",
                dest.display()
            );
            return None;
        }
        let candidate = dest.join(beside.file_name().unwrap_or_default());
        recover_pcm_to_wav(pcm_path, metadata, &candidate)
            .inspect_err(|e| {
                log::error!(
                    "Could not recover into {}, keeping it next to the raw file: {e}",
                    dest.display()
                );
            })
            .ok()
            .map(|()| candidate)
    });
    let wav_path = match in_dest {
        Some(path) => path,
        None => {
            recover_pcm_to_wav(pcm_path, metadata, &beside)?;
            beside
        }
    };
    // Delete the audio first: if that fails, the sidecar still describes the
    // pair so the next start can try again. "Already gone" is success.
    match std::fs::remove_file(pcm_path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => log::warn!(
            "Recovered {} but could not remove the raw file: {e}",
            pcm_path.display()
        ),
        _ => {
            let _ = std::fs::remove_file(json_path);
        }
    }
    Ok(Some(wav_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_orphan(dir: &Path, samples_written: u64, extra: usize) -> (PathBuf, PathBuf) {
        let pcm = dir.join("recording_20260101_000000.pcm");
        let json = dir.join("recording_20260101_000000.json");
        let total = samples_written as usize + extra;
        let mut raw = Vec::with_capacity(total * 2);
        for _ in 0..total {
            raw.extend_from_slice(&[0x01, 0x02]);
        }
        std::fs::write(&pcm, raw).unwrap();
        std::fs::write(
            &json,
            serde_json::to_string(&RecordingMetadata {
                sample_rate: 16_000,
                channels: 1,
                bit_depth: 16,
                samples_written,
            })
            .unwrap(),
        )
        .unwrap();
        (pcm, json)
    }

    #[test]
    fn recovery_truncates_to_samples_written() {
        let dir = tempfile::tempdir().unwrap();
        let (pcm, _) = write_orphan(dir.path(), 1000, 200);
        let wav = dir.path().join("recording_20260101_000000.wav");
        let metadata = RecordingMetadata {
            samples_written: 1000,
            ..Default::default()
        };
        recover_pcm_to_wav(&pcm, &metadata, &wav).unwrap();
        let reader = hound::WavReader::open(&wav).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().bits_per_sample, 16);
        assert_eq!(reader.duration() as u64, 1000);
    }

    #[test]
    fn declining_keeps_both_files() {
        let dir = tempfile::tempdir().unwrap();
        let (pcm, json) = write_orphan(dir.path(), 100, 0);
        let meta = RecordingMetadata {
            samples_written: 100,
            ..Default::default()
        };
        assert_eq!(
            handle_orphan(&pcm, &json, &meta, false, None).unwrap(),
            None
        );
        assert!(pcm.exists());
        assert!(json.exists());
    }

    #[test]
    fn accepting_recovers_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let (pcm, json) = write_orphan(dir.path(), 100, 0);
        let meta = RecordingMetadata {
            samples_written: 100,
            ..Default::default()
        };
        let wav = handle_orphan(&pcm, &json, &meta, true, None)
            .unwrap()
            .unwrap();
        assert!(wav.exists());
        assert!(!pcm.exists());
        assert!(!json.exists());
        assert_eq!(hound::WavReader::open(&wav).unwrap().duration(), 100);
    }

    #[test]
    fn scan_finds_pairs_and_skips_missing_json() {
        let dir = tempfile::tempdir().unwrap();
        write_orphan(dir.path(), 10, 0);
        std::fs::write(dir.path().join("recording_20260101_000001.pcm"), b"x").unwrap();
        let found = scan_for_orphans(dir.path());
        assert_eq!(found.len(), 1);
    }
}
