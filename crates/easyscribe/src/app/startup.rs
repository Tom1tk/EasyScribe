//! What runs before the window: logging, clean-up and crash recovery.

use std::collections::HashSet;

use easyscribe_core::{ffmpeg, logger, recovery};

use super::*;

/// Startup cleanup and legacy import (audit finding 6).
pub fn startup(paths: &Paths) {
    if let Err(error) = logger::setup(&paths.logs_dir) {
        eprintln!("EasyScribe: could not start file logging: {error}");
    }
    logger::clean_temp_files(&paths.temp_dir);
    if let Err(error) = crate::legacy::import(paths) {
        log::warn!("Legacy data import failed: {error}");
    }
}

/// Ask for crash recovery once per orphan, before the main window.
pub fn recover_before_ui(paths: &Paths) {
    let mut dirs = vec![paths.recordings_work_dir.clone()];
    dirs.extend(crate::legacy::recordings_dirs(paths));
    let mut seen = HashSet::new();
    for dir in dirs {
        if !seen.insert(dir.clone()) {
            continue;
        }
        for orphan in recovery::scan_for_orphans(&dir) {
            let duration = orphan.duration_seconds();
            let name = orphan
                .pcm_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("recording");
            let text = format!(
                "An unfinished recording was found:\n\n  File: {name}\n  Duration: {}m {}s\n\nRecover it as a .wav file now?\n(Choosing No keeps the raw recording for next time.)",
                (duration as u64) / 60,
                (duration as u64) % 60
            );
            if !dialogs::confirm("Unfinished Recording Found", &text) {
                continue;
            }
            let dest = Settings::load(paths.settings_file.clone())
                .load_recordings_dir()
                .unwrap_or_else(|| paths.default_recordings_dir.clone());
            match recovery::handle_orphan(
                &orphan.pcm_path,
                &orphan.json_path,
                &orphan.metadata,
                true,
                Some(&dest),
            ) {
                Ok(Some(wav)) => {
                    dialogs::info(
                        "Recovery Complete",
                        &format!("Saved to:\n{}", wav.display()),
                    );
                }
                Ok(None) => {}
                Err(error) => {
                    dialogs::error(
                        "Recovery Failed",
                        &format!("Could not recover {name}:\n{error}"),
                    );
                }
            }
        }
    }
}

/// Startup dependency check from `main.py`: missing ffmpeg/model files abort before the GUI.
pub fn startup_error(paths: &Paths) -> Option<String> {
    let mut errors: Vec<String> = Vec::new();
    if ffmpeg::validate_ffmpeg(paths).is_err() {
        if !paths.ffmpeg_bin.is_file() {
            errors.push(format!(
                "ffmpeg.exe not found.\nExpected at: {}\n\nThe bundled ffmpeg folder may be missing.",
                paths.ffmpeg_bin.display()
            ));
        }
        if !paths.ffprobe_bin.is_file() {
            errors.push(format!(
                "ffprobe.exe not found.\nExpected at: {}",
                paths.ffprobe_bin.display()
            ));
        }
    }
    let missing = paths.validate_models();
    if !missing.is_empty() {
        let mut block = String::from("Model files missing or incomplete:\n");
        for line in missing {
            block.push_str(&format!("  • {line}\n"));
        }
        errors.push(block.trim_end().to_owned());
    }
    if errors.is_empty() {
        None
    } else {
        Some(format!(
            "Some program files are missing. Please download EasyScribe again.\n\n{}",
            errors.join("\n\n")
        ))
    }
}
