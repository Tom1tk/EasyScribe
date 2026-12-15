//! The agent server's own temporary folder.
//!
//! The window deletes every `.wav` and `.json` directly inside `temp/` when it
//! starts and closes. An agent server can run while the window is open, so it
//! keeps its files one level down, in `temp/agent-<pid>/`, which that cleanup
//! never reaches. A locked `.lock` file marks the folder as in use; a folder
//! whose lock is free was left by a server that crashed, and is removed.

use std::fs::File;
use std::path::{Path, PathBuf};

use fs2::FileExt;

use crate::Result;

const PREFIX: &str = "agent-";
const LOCK_NAME: &str = ".lock";

/// A per-process folder that is removed when this value is dropped.
#[derive(Debug)]
pub struct Workspace {
    dir: PathBuf,
    lock: Option<File>,
}

impl Workspace {
    /// Remove stale agent folders under `temp_root`, then create and lock this
    /// process's own folder.
    pub fn create(temp_root: &Path) -> Result<Self> {
        std::fs::create_dir_all(temp_root)?;
        remove_stale(temp_root);
        let dir = temp_root.join(format!("{PREFIX}{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let lock = File::create(dir.join(LOCK_NAME))?;
        lock.try_lock_exclusive()?;
        Ok(Self {
            dir,
            lock: Some(lock),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if let Some(lock) = self.lock.take() {
            let _ = FileExt::unlock(&lock);
            drop(lock);
        }
        if let Err(error) = std::fs::remove_dir_all(&self.dir) {
            log::warn!("Could not remove the agent temp folder: {error}");
        }
    }
}

/// Remove `agent-*` folders whose lock nobody holds.
fn remove_stale(temp_root: &Path) {
    let Ok(entries) = std::fs::read_dir(temp_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let is_agent_dir = path.is_dir()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(PREFIX));
        if !is_agent_dir || in_use(&path) {
            continue;
        }
        match std::fs::remove_dir_all(&path) {
            Ok(()) => log::info!("Removed a stale agent temp folder"),
            Err(error) => log::warn!("Could not remove a stale agent temp folder: {error}"),
        }
    }
}

fn in_use(dir: &Path) -> bool {
    let Ok(file) = File::open(dir.join(LOCK_NAME)) else {
        return false;
    };
    match file.try_lock_exclusive() {
        Ok(()) => {
            let _ = FileExt::unlock(&file);
            false
        }
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_a_locked_folder_and_removes_it_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let workspace = Workspace::create(root.path()).unwrap();
        let dir = workspace.dir().to_path_buf();
        assert!(dir.is_dir());
        assert!(dir.starts_with(root.path()));
        std::fs::write(dir.join("a.wav"), b"x").unwrap();
        drop(workspace);
        assert!(!dir.exists());
    }

    #[test]
    fn removes_stale_folders_and_keeps_locked_ones() {
        let root = tempfile::tempdir().unwrap();
        let stale = root.path().join("agent-999999991");
        std::fs::create_dir_all(&stale).unwrap();
        std::fs::write(stale.join(LOCK_NAME), b"").unwrap();
        std::fs::write(stale.join("old.wav"), b"x").unwrap();

        let busy = root.path().join("agent-999999992");
        std::fs::create_dir_all(&busy).unwrap();
        let held = File::create(busy.join(LOCK_NAME)).unwrap();
        held.try_lock_exclusive().unwrap();

        let unrelated = root.path().join("keep-me");
        std::fs::create_dir_all(&unrelated).unwrap();

        let workspace = Workspace::create(root.path()).unwrap();
        assert!(!stale.exists());
        assert!(busy.exists());
        assert!(unrelated.exists());
        drop(workspace);
        drop(held);
    }
}
