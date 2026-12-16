//! A path for AI apps that stays the same across updates:
//! `<data root>\agent\EasyScribe.exe`.
//!
//! The downloaded exe has the version in its name (`EasyScribe-v4.0.3.exe`),
//! so an AI app set up with that path stops working after an update or a move.
//! Instead the app keeps a copy of its own program code here, without the
//! appended payload (about 40 MB), and a `runtime.json` that names the runtime
//! the running version unpacked. A launch with agent access on refreshes both.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::payload::{self, RUNTIME_MARKER};
use crate::{Error, Result};

pub const AGENT_DIR: &str = "agent";
pub const AGENT_EXE: &str = "EasyScribe.exe";
const LINK_FILE: &str = "runtime.json";
const STAGED_EXE: &str = "EasyScribe.exe.new";
const STAGED_LINK: &str = "runtime.json.new";
const RETIRED_PREFIX: &str = "EasyScribe.exe.old-";

/// What `runtime.json` records: the runtime the copy runs with, and which
/// build the copy came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Link {
    runtime_dir: PathBuf,
    app_version: String,
    build_id: String,
}

/// Where the agent copy lives for `data_dir`.
pub fn agent_exe(data_dir: &Path) -> PathBuf {
    data_dir.join(AGENT_DIR).join(AGENT_EXE)
}

/// The data root of an agent copy at `exe`, or `None` when `exe` is not one.
pub(crate) fn data_root_of(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    if dir.file_name()? != AGENT_DIR || !dir.join(LINK_FILE).is_file() {
        return None;
    }
    dir.parent().map(Path::to_path_buf)
}

/// The runtime an agent copy at `exe` runs with, or `None` when `exe` is not
/// an agent copy. An error means the runtime it names has been removed.
pub(crate) fn linked_runtime(exe: &Path) -> Result<Option<PathBuf>> {
    if data_root_of(exe).is_none() {
        return Ok(None);
    }
    let Some(dir) = exe.parent() else {
        return Ok(None);
    };
    let missing = || {
        Error::Payload(
            "The EasyScribe program files this connection uses are missing. \
             Open EasyScribe once to set them up again."
                .into(),
        )
    };
    let link = read_link(dir).ok_or_else(missing)?;
    let runtime = link.runtime_dir;
    if !runtime.join(RUNTIME_MARKER).is_file() || !payload::required_files_present(&runtime) {
        return Err(missing());
    }
    Ok(Some(runtime))
}

/// The agent copy for `data_dir`, if it is set up for `runtime_dir`.
pub fn current(data_dir: &Path, runtime_dir: &Path) -> Option<PathBuf> {
    let exe = agent_exe(data_dir);
    let link = read_link(exe.parent()?)?;
    (link.runtime_dir == runtime_dir && exe.is_file()).then_some(exe)
}

/// Make the agent copy match the running exe and `runtime_dir`. Returns its
/// path, or `None` for a development build (no payload, nothing to copy).
pub fn refresh(data_dir: &Path, runtime_dir: &Path) -> Result<Option<PathBuf>> {
    let source = std::env::current_exe().map_err(Error::Io)?;
    refresh_from(&source, data_dir, runtime_dir)
}

fn refresh_from(source: &Path, data_dir: &Path, runtime_dir: &Path) -> Result<Option<PathBuf>> {
    let target = agent_exe(data_dir);
    if data_root_of(source).is_some() {
        // Running from an agent copy: it cannot copy itself.
        return Ok(Some(target));
    }
    let Some(footer) = payload::read_footer(source)? else {
        return Ok(None);
    };
    let dir = data_dir.join(AGENT_DIR);
    let link = Link {
        runtime_dir: runtime_dir.to_path_buf(),
        app_version: footer.app_version.clone(),
        build_id: footer.build_id.clone(),
    };
    let copy_len = footer.payload_offset;
    let up_to_date = read_link(&dir).as_ref() == Some(&link)
        && std::fs::metadata(&target).is_ok_and(|meta| meta.len() == copy_len);
    if up_to_date {
        return Ok(Some(target));
    }

    std::fs::create_dir_all(&dir)?;
    remove_leftovers(&dir);
    let staged = dir.join(STAGED_EXE);
    copy_prefix(source, &staged, copy_len)?;
    replace(&staged, &target)?;
    let staged_link = dir.join(STAGED_LINK);
    let json = serde_json::to_vec_pretty(&link)
        .map_err(|error| Error::Payload(format!("could not write {LINK_FILE}: {error}")))?;
    std::fs::write(&staged_link, json)?;
    std::fs::rename(&staged_link, dir.join(LINK_FILE))?;
    log::info!(
        "Agent copy updated for EasyScribe {} at {}",
        footer.app_version,
        target.display()
    );
    Ok(Some(target))
}

fn read_link(dir: &Path) -> Option<Link> {
    let text = std::fs::read_to_string(dir.join(LINK_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}

/// Copy the first `len` bytes of `source` (the program, without its payload).
fn copy_prefix(source: &Path, staged: &Path, len: u64) -> Result<()> {
    let mut reader = File::open(source)?.take(len);
    let mut writer = File::create(staged)?;
    let copied = std::io::copy(&mut reader, &mut writer)?;
    if copied != len {
        return Err(Error::Payload(format!(
            "could not copy EasyScribe for AI apps: read {copied} of {len} bytes"
        )));
    }
    writer.flush()?;
    writer.sync_all()?;
    Ok(())
}

/// Move `staged` over `target`. An AI app may be running the old copy, which
/// Windows will not overwrite but will rename, so retire it first.
fn replace(staged: &Path, target: &Path) -> Result<()> {
    if std::fs::rename(staged, target).is_ok() {
        return Ok(());
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    let retired = target.with_file_name(format!("{RETIRED_PREFIX}{stamp}"));
    std::fs::rename(target, &retired)?;
    if let Err(error) = std::fs::rename(staged, target) {
        let _ = std::fs::rename(&retired, target);
        return Err(Error::Io(error));
    }
    Ok(())
}

/// Delete retired copies no longer running, and staging files a crash left.
fn remove_leftovers(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(RETIRED_PREFIX) || name == STAGED_EXE || name == STAGED_LINK {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::payload::tests::{pack_and_unpack, write_payload};

    struct Setup {
        _root: tempfile::TempDir,
        data: PathBuf,
        exe: PathBuf,
        runtime: PathBuf,
        code_len: u64,
    }

    fn setup() -> Setup {
        let root = tempfile::tempdir().unwrap();
        let data = root.path().join("data");
        let payload = write_payload(root.path(), "a");
        let runtime_root = data.join("runtime");
        let (footer, runtime) =
            pack_and_unpack(root.path(), &runtime_root, &payload, "4.0.3", false).unwrap();
        let exe = root.path().join("EasyScribe-4.0.3-full.exe");
        Setup {
            data,
            exe,
            runtime,
            code_len: footer.payload_offset,
            _root: root,
        }
    }

    #[test]
    fn refresh_copies_only_the_program_and_links_the_runtime() {
        let s = setup();
        let copy = refresh_from(&s.exe, &s.data, &s.runtime).unwrap().unwrap();
        assert_eq!(copy, agent_exe(&s.data));
        let original = std::fs::read(&s.exe).unwrap();
        let copied = std::fs::read(&copy).unwrap();
        assert_eq!(copied.len() as u64, s.code_len);
        assert_eq!(copied, original[..s.code_len as usize]);
        assert_eq!(current(&s.data, &s.runtime), Some(copy.clone()));
        assert_eq!(data_root_of(&copy), Some(s.data.clone()));
        assert_eq!(linked_runtime(&copy).unwrap(), Some(s.runtime.clone()));
    }

    #[test]
    fn a_second_refresh_leaves_a_current_copy_alone() {
        let s = setup();
        let copy = refresh_from(&s.exe, &s.data, &s.runtime).unwrap().unwrap();
        // A copy in use cannot be replaced, so a current one must not be touched.
        std::fs::write(&copy, vec![0_u8; s.code_len as usize]).unwrap();
        refresh_from(&s.exe, &s.data, &s.runtime).unwrap();
        assert!(std::fs::read(&copy).unwrap().iter().all(|b| *b == 0));
    }

    #[test]
    fn a_new_runtime_replaces_the_copy_and_link() {
        let s = setup();
        let copy = refresh_from(&s.exe, &s.data, &s.runtime).unwrap().unwrap();
        let other = s.data.join("runtime").join("v1-other");
        refresh_from(&s.exe, &s.data, &other).unwrap();
        assert_eq!(current(&s.data, &s.runtime), None);
        assert_eq!(current(&s.data, &other), Some(copy));
    }

    #[test]
    fn a_removed_runtime_is_reported() {
        let s = setup();
        let copy = refresh_from(&s.exe, &s.data, &s.runtime).unwrap().unwrap();
        std::fs::remove_dir_all(&s.runtime).unwrap();
        let error = linked_runtime(&copy).unwrap_err().to_string();
        assert!(error.contains("Open EasyScribe once"), "{error}");
    }

    #[test]
    fn exes_without_a_payload_or_link_are_left_alone() {
        let s = setup();
        let plain = s.data.join("plain.exe");
        std::fs::create_dir_all(&s.data).unwrap();
        std::fs::write(&plain, b"fake windows app").unwrap();
        assert_eq!(refresh_from(&plain, &s.data, &s.runtime).unwrap(), None);
        assert!(!agent_exe(&s.data).exists());
        assert_eq!(data_root_of(&s.exe), None);
        assert_eq!(linked_runtime(&s.exe).unwrap(), None);
    }

    #[test]
    fn leftovers_from_an_earlier_refresh_are_removed() {
        let s = setup();
        let dir = s.data.join(AGENT_DIR);
        std::fs::create_dir_all(&dir).unwrap();
        let retired = dir.join(format!("{RETIRED_PREFIX}1"));
        std::fs::write(&retired, b"old").unwrap();
        std::fs::write(dir.join(STAGED_EXE), b"half").unwrap();
        refresh_from(&s.exe, &s.data, &s.runtime).unwrap();
        assert!(!retired.exists());
        assert!(!dir.join(STAGED_EXE).exists());
    }
}
