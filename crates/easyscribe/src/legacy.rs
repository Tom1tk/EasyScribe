//! Import settings and find crash-recovery files from a v3 install.
//!
//! The Python app kept `recordings/settings.json`, its crash-safe PCM work
//! folder and `logs/` beside the executable. The Rust app keeps user data in
//! `%LOCALAPPDATA%\EasyScribe`, so a first run must look for those old files
//! without moving or deleting them.

use std::path::{Path, PathBuf};

use easyscribe_core::{Paths, Result};

/// Folders of v3 installs on this computer, sorted by path.
fn candidates(paths: &Paths) -> Vec<PathBuf> {
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_deref().and_then(Path::parent);
    let places = [
        exe_dir.map(Path::to_path_buf),
        exe_dir.map(|dir| dir.join("EasyScribe")),
        dirs::data_local_dir().map(|dir| dir.join("Programs").join("EasyScribe")),
        dirs::home_dir().map(|dir| dir.join("EasyScribe")),
    ];
    let looks_like_v3 = |dir: &PathBuf| {
        dir.join("recordings").is_dir()
            || dir.join("logs").is_dir()
            || dir.join("EasyScribe.exe").is_file()
    };
    let mut out: Vec<PathBuf> = places
        .into_iter()
        .flatten()
        .filter(|dir| looks_like_v3(dir) && *dir != paths.base_dir)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Copy a legacy `recordings/settings.json` into the new data root when the
/// user has not chosen anything yet.
pub fn import(paths: &Paths) -> Result<()> {
    if paths.settings_file.exists() {
        return Ok(());
    }
    let found = candidates(paths)
        .into_iter()
        .map(|dir| dir.join("recordings").join("settings.json"))
        .find(|file| file.is_file());
    let Some(legacy) = found else {
        return Ok(());
    };
    if let Some(parent) = paths.settings_file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::copy(&legacy, &paths.settings_file)?;
    log::info!("Imported v3 settings from {}", legacy.display());
    Ok(())
}

/// Folders that may hold crash-safe `recording_*.pcm` + `.json`: ours first, then
/// those of v3 installs.
pub fn recordings_dirs(paths: &Paths) -> Vec<PathBuf> {
    let work = &paths.recordings_work_dir;
    let mut out: Vec<PathBuf> = candidates(paths)
        .into_iter()
        .map(|dir| dir.join("recordings"))
        .filter(|dir| dir.is_dir() && dir != work)
        .collect();
    out.sort();
    out.insert(0, work.clone());
    out
}
