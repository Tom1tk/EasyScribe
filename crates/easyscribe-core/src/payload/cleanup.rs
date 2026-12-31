//! Removing runtimes and staging folders that earlier launches left behind.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{CacheLock, RUNTIME_MARKER, runtime_root};

/// Clean stale staging folders and old runtimes on a background thread. Not
/// before the window: deleting an old runtime takes a while.
pub fn spawn_cleanup(data_dir: PathBuf, active_runtime: PathBuf) {
    let _ = std::thread::Builder::new()
        .name("PayloadCleanup".into())
        .spawn(move || {
            let root = runtime_root(&data_dir);
            if !root.is_dir() {
                return;
            }
            // Do not race another instance that is unpacking into staging.
            let Ok(_lock) = CacheLock::acquire(&root.join(".lock")) else {
                return;
            };
            cleanup_stale_staging(&root);
            if active_runtime.starts_with(&root) {
                cleanup_old_runtimes(&root, &active_runtime);
            }
        });
}

fn runtime_created(path: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(path.join(RUNTIME_MARKER)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value.get("created")?.as_u64()
}

/// Remove extracted runtimes from earlier versions after a successful launch
/// of the current one. Windows keeps files of a running older copy locked, so a
/// failed removal is harmless and retried on the next launch. Never remove a
/// runtime newer than the one we are running: an older exe must not delete a
/// cache created by an update.
pub(super) fn cleanup_old_runtimes(runtime_root: &Path, keep: &Path) {
    let keep_marker = keep.join(RUNTIME_MARKER);
    let Ok(keep_time) = std::fs::metadata(&keep_marker).and_then(|m| m.modified()) else {
        return;
    };
    let keep_created = runtime_created(keep);
    let Ok(entries) = std::fs::read_dir(runtime_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep || !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("v1-") {
            continue;
        }
        let marker = path.join(RUNTIME_MARKER);
        if !marker.is_file() {
            continue;
        }
        let older = match (keep_created, runtime_created(&path)) {
            (Some(keep_created), Some(other_created)) => other_created < keep_created,
            _ => {
                let Ok(other_time) = std::fs::metadata(&marker).and_then(|m| m.modified()) else {
                    continue;
                };
                other_time < keep_time
            }
        };
        if !older {
            continue;
        }
        // Rename first so a partial removal cannot leave a cache that looks
        // complete but is missing files. A failed rename is retried next launch.
        let quarantine = runtime_root.join(format!(
            "{}.tmp-delete-{}",
            name,
            uuid::Uuid::new_v4().simple()
        ));
        if std::fs::rename(&path, &quarantine).is_err() {
            continue;
        }
        if std::fs::remove_dir_all(&quarantine).is_ok() {
            log::info!("Removed old EasyScribe runtime {}", path.display());
        }
    }
}

/// Remove half-written staging folders left by a crashed or killed first run.
/// The caller holds the extraction lock, so every existing `.tmp-` folder is
/// stale. They never contain a complete runtime, so deleting them is safe.
pub(super) fn cleanup_stale_staging(runtime_root: &Path) {
    let Ok(entries) = std::fs::read_dir(runtime_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with("v1-") && name.contains(".tmp-") && path.is_dir() {
            // A cached launch has no extraction lock; only remove a staging
            // folder that is old enough not to belong to a live extraction.
            let stale = std::fs::metadata(&path)
                .and_then(|metadata| metadata.modified())
                .ok()
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age > Duration::from_secs(3600));
            if stale {
                let _ = std::fs::remove_dir_all(&path);
            }
        }
    }
}
