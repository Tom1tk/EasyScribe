//! The single-exe payload: a compressed archive appended to the executable,
//! extracted once into a per-user runtime cache.
//!
//! There is no installer. The exe is a normal program plus an overlay; Windows
//! ignores the overlay, the app reads its own footer and reuses the extracted
//! runtime on every later launch.

mod cleanup;
mod pack;
pub use cleanup::spawn_cleanup;
pub use pack::pack;

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Error, Result};

pub const FOOTER_MAGIC: &[u8; 8] = b"ESCFTR01";
pub const TRAILER_MAGIC: &[u8; 8] = b"ESCEOF01";
pub const FOOTER_SIZE: usize = 128;
pub const CONTAINER_VERSION: u16 = 1;
pub const RUNTIME_MARKER: &str = ".complete";

/// Footer flag: this exe is the small update. Its archive lists every runtime
/// file, but leaves out the large downloaded ones ([`UPDATE_KEEP`]), which are
/// reused from an earlier runtime on this computer.
pub const FLAG_UPDATE: u16 = 1;

/// Runtime paths the small update leaves out. Only large downloaded files
/// belong here: their bytes stay the same between releases (CI pins each one
/// by SHA-256). Files built in CI (the app, openasr) can
/// change on every build, so they always ship. The small models (VAD and
/// diarization, about 33 MB) ship too, so an upstream change to one of them
/// cannot stop the update from installing.
pub const UPDATE_KEEP: &[&str] = &[
    "models/live/",
    "ffmpeg/",
    "openasr/cohere-transcribe-2.0-nano-q8_0.oasr",
];

/// The files every shipped runtime must contain.
const RUNTIME_FILES: &[&str] = &[
    "manifest.json",
    "models/silero_vad.onnx",
    "models/diarization/segmentation.onnx",
    "models/diarization/embedding.onnx",
    "models/live/en-ru-uk.tzf",
    "models/live/silero_vad.onnx",
    "openasr/cohere-transcribe-2.0-nano-q8_0.oasr",
    "openasr/openasr.exe",
    "openasr/vulkan-1.dll",
    "openasr/vcruntime140.dll",
    "openasr/vcruntime140_1.dll",
    "openasr/msvcp140.dll",
    "openasr/vcomp140.dll",
    "ffmpeg/ffmpeg.exe",
    "ffmpeg/ffprobe.exe",
    "assets/EasyScribe.ico",
    "assets/EasyScribe.png",
    "assets/selftest_speech.wav",
    "assets/selftest_speech.txt",
    "licenses/THIRD-PARTY-NOTICES.txt",
    "licenses/Vulkan-Loader-Apache-2.0.txt",
    "licenses/Microsoft-VC-Redistributable.txt",
    "LICENSE",
];

/// Whether the small update leaves `path` out of its archive.
pub fn is_update_kept(path: &str) -> bool {
    UPDATE_KEEP.iter().any(|keep| {
        if keep.ends_with('/') {
            path.starts_with(keep)
        } else {
            path == *keep
        }
    })
}

/// Wall time spent in `prepare`, recorded so the main process can log it after
/// the file logger is initialised. Stored as f64 bits in an atomic.
static LAST_PREPARE_SECONDS: AtomicU64 = AtomicU64::new(0);

/// Seconds spent resolving/verifying/extracting the payload on this launch.
pub fn last_prepare_seconds() -> f64 {
    f64::from_bits(LAST_PREPARE_SECONDS.load(Ordering::Relaxed))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Footer {
    pub version: u16,
    pub flags: u16,
    pub payload_offset: u64,
    pub payload_size: u64,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub payload_sha256: [u8; 32],
    pub app_version: String,
    pub build_id: String,
}

impl Footer {
    pub fn to_bytes(&self) -> [u8; FOOTER_SIZE] {
        let mut bytes = [0_u8; FOOTER_SIZE];
        bytes[0..8].copy_from_slice(FOOTER_MAGIC);
        bytes[8..10].copy_from_slice(&self.version.to_le_bytes());
        bytes[10..12].copy_from_slice(&self.flags.to_le_bytes());
        bytes[12..16].copy_from_slice(&(FOOTER_SIZE as u32).to_le_bytes());
        bytes[16..24].copy_from_slice(&self.payload_offset.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.payload_size.to_le_bytes());
        bytes[32..40].copy_from_slice(&self.manifest_offset.to_le_bytes());
        bytes[40..48].copy_from_slice(&self.manifest_size.to_le_bytes());
        bytes[48..80].copy_from_slice(&self.payload_sha256);
        copy_padded(&mut bytes[80..96], self.app_version.as_bytes());
        copy_padded(&mut bytes[96..112], self.build_id.as_bytes());
        let crc = crc32fast::hash(&bytes[0..112]);
        bytes[112..116].copy_from_slice(&crc.to_le_bytes());
        bytes[120..128].copy_from_slice(TRAILER_MAGIC);
        bytes
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != FOOTER_SIZE
            || &bytes[0..8] != FOOTER_MAGIC
            || &bytes[120..128] != TRAILER_MAGIC
        {
            return Err(Error::Payload("not an EasyScribe payload".into()));
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        let footer_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if footer_size != FOOTER_SIZE {
            return Err(Error::Payload("unsupported payload footer size".into()));
        }
        if version != CONTAINER_VERSION {
            return Err(Error::Payload(format!(
                "unsupported payload format version {version}"
            )));
        }
        let crc = u32::from_le_bytes(bytes[112..116].try_into().unwrap());
        if crc != crc32fast::hash(&bytes[0..112]) {
            return Err(Error::Payload("payload footer is damaged".into()));
        }
        let payload_offset = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let payload_size = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let manifest_offset = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let manifest_size = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
        if payload_size == 0 || manifest_size == 0 {
            return Err(Error::Payload("payload footer has empty sizes".into()));
        }
        if manifest_offset
            .checked_add(manifest_size)
            .is_none_or(|end| end > payload_size)
        {
            return Err(Error::Payload(
                "payload manifest is outside the archive".into(),
            ));
        }
        let mut hash = [0_u8; 32];
        hash.copy_from_slice(&bytes[48..80]);
        let app_version = read_padded(&bytes[80..96]);
        let build_id = read_padded(&bytes[96..112]);
        Ok(Self {
            version,
            flags,
            payload_offset,
            payload_size,
            manifest_offset,
            manifest_size,
            payload_sha256: hash,
            app_version,
            build_id,
        })
    }

    pub fn is_update(&self) -> bool {
        self.flags & FLAG_UPDATE != 0
    }

    pub fn cache_key(&self) -> String {
        let digest = self
            .payload_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        format!("v1-{}", &digest[..32])
    }
}

fn copy_padded(target: &mut [u8], text: &[u8]) {
    let len = target.len().min(text.len());
    target[..len].copy_from_slice(&text[..len]);
}

fn read_padded(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Largest signed overlay we search for a footer. Authenticode certificates
/// are normally well under a megabyte.
const SIGNATURE_SCAN: u64 = 1024 * 1024;

/// Read the footer at the end of `exe`, if there is one. A code-signed
/// executable has its certificate appended after the footer, so the footer is
/// not necessarily the final 128 bytes.
pub fn read_footer(exe: &Path) -> Result<Option<Footer>> {
    let mut file = match File::open(exe) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::Io(e)),
    };
    let len = file.metadata()?.len();
    if len < FOOTER_SIZE as u64 {
        return Ok(None);
    }
    let tail_len = len.min(SIGNATURE_SCAN);
    let tail_start = len - tail_len;
    file.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0_u8; tail_len as usize];
    file.read_exact(&mut tail)?;

    let mut found_magic = false;
    for pos in (0..=tail.len().saturating_sub(FOOTER_SIZE)).rev() {
        if &tail[pos..pos + 8] != FOOTER_MAGIC {
            continue;
        }
        found_magic = true;
        let footer_end = tail_start + (pos + FOOTER_SIZE) as u64;
        let footer = match Footer::from_bytes(&tail[pos..pos + FOOTER_SIZE]) {
            Ok(footer) => footer,
            Err(_) => continue,
        };
        let expected_end = footer
            .payload_offset
            .checked_add(footer.payload_size)
            .and_then(|end| end.checked_add(FOOTER_SIZE as u64));
        if expected_end == Some(footer_end) {
            return Ok(Some(footer));
        }
    }
    if found_magic {
        return Err(Error::Payload(
            "This EasyScribe file is damaged or incomplete. Download it again.".into(),
        ));
    }
    Ok(None)
}

#[derive(Debug, Clone)]
pub struct Prepared {
    pub runtime_dir: PathBuf,
    pub data_dir: PathBuf,
}

/// Whether this launch will have to unpack the appended payload. Cached
/// launches and development builds return `false` so they go straight to the
/// main window without a splash.
pub fn needs_prepare() -> Result<bool> {
    if std::env::var_os("EASYSCRIBE_PAYLOAD_DIR").is_some() {
        return Ok(false);
    }
    let exe = std::env::current_exe().map_err(Error::Io)?;
    let Some(footer) = read_footer(&exe)? else {
        return Ok(false);
    };
    let data_dir = data_root();
    let runtime = runtime_root(&data_dir).join(footer.cache_key());
    Ok(!cache_complete(&runtime, &footer))
}

/// Resolve the runtime and data directories, extracting the appended payload
/// on first launch. Development can bypass the payload with
/// `EASYSCRIBE_PAYLOAD_DIR`.
pub fn prepare() -> Result<Prepared> {
    prepare_with_progress(|_, _| {})
}

/// [`prepare`] with a coarse progress callback `(stage, fraction)` for a
/// first-run splash. `fraction` is 0..1 across verification and extraction.
pub fn prepare_with_progress<F: FnMut(&str, f32)>(progress: F) -> Result<Prepared> {
    let started = Instant::now();
    let result = prepare_with_progress_inner(progress);
    LAST_PREPARE_SECONDS.store(started.elapsed().as_secs_f64().to_bits(), Ordering::Relaxed);
    result
}

fn prepare_with_progress_inner<F: FnMut(&str, f32)>(mut progress: F) -> Result<Prepared> {
    let data_dir = data_root();
    if let Some(dir) = std::env::var_os("EASYSCRIBE_PAYLOAD_DIR") {
        return Ok(Prepared {
            runtime_dir: crate::config::resolve_env_path(dir),
            data_dir,
        });
    }
    let exe = std::env::current_exe().map_err(Error::Io)?;
    let Some(footer) = read_footer(&exe)? else {
        // The copy AI apps run (`agent_copy`) has no payload of its own.
        if let Some(runtime_dir) = crate::agent_copy::linked_runtime(&exe)? {
            return Ok(Prepared {
                runtime_dir,
                data_dir,
            });
        }
        if let Some(runtime_dir) = installed_runtime(&exe) {
            return Ok(Prepared {
                runtime_dir,
                data_dir,
            });
        }
        if cfg!(debug_assertions) {
            // Development checkout: models/assets live beside the Cargo project.
            return Ok(Prepared {
                runtime_dir: crate::config::dev_base_dir(),
                data_dir,
            });
        }
        return Err(Error::Payload(
            "This EasyScribe file is damaged or incomplete. Download it again.".into(),
        ));
    };

    let runtime_root = runtime_root(&data_dir);
    let runtime = runtime_root.join(footer.cache_key());
    if cache_complete(&runtime, &footer) {
        return Ok(Prepared {
            runtime_dir: runtime,
            data_dir,
        });
    }
    std::fs::create_dir_all(&runtime_root)?;
    progress("Preparing EasyScribe", 0.0);
    let _lock = CacheLock::acquire(&runtime_root.join(".lock"))?;
    if cache_complete(&runtime, &footer) {
        return Ok(Prepared {
            runtime_dir: runtime,
            data_dir,
        });
    }
    cleanup::cleanup_stale_staging(&runtime_root);
    extract_to_with_progress(&exe, &footer, &runtime_root, &runtime, &mut progress)?;
    progress("Ready", 1.0);
    Ok(Prepared {
        runtime_dir: runtime,
        data_dir,
    })
}

/// The data directory `Paths::discover` will use, resolved without preparing
/// the payload. Startup uses this to begin file logging before a first launch
/// unpacks the runtime, so the splash and prepare timings reach the log.
pub fn data_root_before_prepare() -> PathBuf {
    if let Some(base) = std::env::var_os("EASYSCRIBE_BASE_DIR") {
        if let Some(data) = std::env::var_os("EASYSCRIBE_DATA_DIR") {
            return crate::config::resolve_env_path(data);
        }
        // `Paths::discover` uses the base directory as the data directory in
        // development when no separate data directory is set.
        return crate::config::resolve_env_path(base);
    }
    data_root()
}

/// Mac and Linux packages install the models and tools as plain files, where
/// `rune bundle` puts a package's resources.
fn installed_runtime(exe: &Path) -> Option<PathBuf> {
    let from_program = if cfg!(target_os = "macos") {
        "Resources/runtime"
    } else {
        "share/easyscribe/runtime"
    };
    // `/usr/bin/easyscribe` can be reached through a link.
    let exe = exe.canonicalize().ok()?;
    let runtime = exe.parent()?.parent()?.join(from_program);
    runtime.join("models").is_dir().then_some(runtime)
}

/// `%LOCALAPPDATA%\EasyScribe`, or a portable `EasyScribe-data` folder when
/// an `EasyScribe.portable` marker sits next to the exe. The copy AI apps run
/// lives inside its data root (`agent_copy`).
pub fn data_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("EASYSCRIBE_DATA_DIR") {
        return crate::config::resolve_env_path(dir);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(root) = crate::agent_copy::data_root_of(&exe)
    {
        return root;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
        && dir.join("EasyScribe.portable").exists()
    {
        return dir.join("EasyScribe-data");
    }
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(crate::APP_NAME)
}

/// The per-user runtime cache root.
pub fn runtime_root(data_dir: &Path) -> PathBuf {
    std::env::var_os("EASYSCRIBE_RUNTIME_DIR")
        .map(crate::config::resolve_env_path)
        .unwrap_or_else(|| data_dir.join("runtime"))
}

/// Take a per-user lock so two EasyScribe windows cannot share (and clean) the
/// same temporary folder or recover each other's live recording. The file stays
/// open for the process lifetime; Windows releases it when the process exits.
pub fn acquire_instance_lock() -> Result<std::fs::File> {
    let dir = data_root();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(".instance.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)?;
    match fs2::FileExt::try_lock_exclusive(&file) {
        Ok(()) => Ok(file),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Err(Error::Payload(
            "EasyScribe is already running. Close the other window and try again.".into(),
        )),
        Err(error) => Err(Error::Io(error)),
    }
}

fn cache_complete(runtime: &Path, footer: &Footer) -> bool {
    let marker = runtime.join(RUNTIME_MARKER);
    let Ok(text) = std::fs::read_to_string(&marker) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let expected = footer.cache_key();
    if value.get("payload_sha256").and_then(|v| v.as_str())
        != Some(expected.trim_start_matches("v1-"))
        || value.get("app_version").and_then(|v| v.as_str()) != Some(&footer.app_version)
        || value.get("payload_format").and_then(|v| v.as_u64()) != Some(footer.version as u64)
    {
        return false;
    }
    required_files_present(runtime)
}

/// Whether every [`RUNTIME_FILES`] entry is there. Used both for a cache hit and
/// for a freshly extracted staging tree, so an incomplete archive is never
/// marked complete and re-extracted forever.
pub(crate) fn required_files_present(runtime: &Path) -> bool {
    RUNTIME_FILES.iter().all(|rel| {
        std::fs::metadata(runtime.join(rel))
            .map(|metadata| metadata.is_file() && metadata.len() > 0)
            .unwrap_or(false)
    })
}

fn extract_to_with_progress<F: FnMut(&str, f32)>(
    exe: &Path,
    footer: &Footer,
    runtime_root: &Path,
    runtime: &Path,
    progress: &mut F,
) -> Result<()> {
    // The exe is already on disk; unpacking needs roughly its payload size
    // again in staging, plus room for the old runtime during an update. Check
    // before writing anything so a low-disk PC gets a clear message instead of
    // a half-extracted runtime that fails on the next launch.
    let free = fs2::available_space(runtime_root).unwrap_or(u64::MAX);
    let needed = footer
        .payload_size
        .saturating_add(footer.payload_size / 5)
        .saturating_add(crate::config::MIN_FREE_DISK_BYTES);
    if free < needed {
        return Err(Error::Payload(format!(
            "Not enough free disk space. EasyScribe needs about {:.1} GB free to unpack its app files; only {:.1} GB is available. Free some space and start EasyScribe again.",
            needed as f64 / 1_000_000_000.0,
            free as f64 / 1_000_000_000.0
        )));
    }
    let staging = runtime_root.join(format!(
        "{}.tmp-{}-{}",
        runtime
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("runtime"),
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    if staging.exists() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    std::fs::create_dir_all(&staging)?;
    let result = (|| -> Result<()> {
        progress("Checking the app files", 0.02);
        let mut file = File::open(exe)?;
        file.seek(SeekFrom::Start(footer.payload_offset))?;
        // Hash the payload while it is unpacked instead of reading the whole
        // ~1.9 GB archive once for SHA-256 and a second time for extraction.
        // A mismatch deletes staging before the completion marker is written.
        let mut hashing = HashingReader::new(file.take(footer.payload_size));
        progress("Unpacking the app files", 0.05);
        // The small update unpacks little; most of its time goes on checking
        // the reused files, so its unpack takes a smaller share of the bar.
        let unpack_end = if footer.is_update() { 0.25 } else { 0.95 };
        extract_zip_with_progress(
            &mut hashing,
            footer.payload_size,
            &staging,
            (0.05, unpack_end),
            progress,
        )?;
        if hashing.finish().as_slice() != footer.payload_sha256 {
            return Err(Error::Payload(
                "The app files could not be verified. Download EasyScribe again.".into(),
            ));
        }
        if footer.is_update() {
            link_kept_files(runtime_root, &staging, footer, (unpack_end, 0.95), progress)?;
        }
        if !required_files_present(&staging) {
            return Err(Error::Payload(
                "The app files are incomplete. Download EasyScribe again.".into(),
            ));
        }
        let marker = serde_json::json!({
            "payload_sha256": footer.cache_key().trim_start_matches("v1-"),
            "app_version": footer.app_version,
            "payload_format": footer.version,
            "build_id": footer.build_id,
            "created": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        });
        let temp_marker = staging.join(".complete.tmp");
        let mut marker_file = File::create(&temp_marker)?;
        marker_file.write_all(serde_json::to_string_pretty(&marker)?.as_bytes())?;
        marker_file.sync_all()?;
        drop(marker_file);
        std::fs::rename(&temp_marker, staging.join(RUNTIME_MARKER))?;
        Ok(())
    })();

    if result.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
        return result;
    }
    if runtime.exists() {
        // `cache_complete` was false, so this is a partial or corrupted cache
        // (for example a marker from an interrupted older build). Never throw
        // away the freshly extracted staging copy in its favour.
        if let Err(e) = std::fs::remove_dir_all(runtime) {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(Error::Payload(format!(
                "The old EasyScribe runtime could not be replaced. Close any other EasyScribe windows and try again. {e}"
            )));
        }
    }
    std::fs::rename(&staging, runtime)?;
    Ok(())
}

/// Read-through SHA-256 wrapper. Every byte the zip reader consumes is fed to
/// the hash exactly once, in file order.
struct HashingReader<R> {
    inner: R,
    hasher: Sha256,
    bytes: u64,
}

impl<R> HashingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes: 0,
        }
    }
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buffer)?;
        self.hasher.update(&buffer[..read]);
        self.bytes += read as u64;
        Ok(read)
    }
}

impl<R> HashingReader<R> {
    /// Finish the hash. Any unread bytes before this call are not included, so
    /// callers must drain the reader first (extraction does).
    fn finish(self) -> sha2::digest::Output<Sha256> {
        self.hasher.finalize()
    }
}

/// Extract a zip from a forward-only stream. The payload is produced by our
/// own packer, so local headers carry real sizes; we do not need the central
/// directory's random access. Progress follows bytes consumed, which also
/// covers the compressed data as entries are copied out.
fn extract_zip_with_progress<R: Read, F: FnMut(&str, f32)>(
    reader: &mut HashingReader<R>,
    payload_size: u64,
    dest: &Path,
    (start, end): (f32, f32),
    progress: &mut F,
) -> Result<()> {
    loop {
        let consumed = {
            let Some(mut entry) = zip::read::read_zipfile_from_stream(&mut *reader)
                .map_err(|e| Error::Payload(format!("The app files are damaged: {e}")))?
            else {
                break;
            };
            let Some(path) = entry.enclosed_name() else {
                return Err(Error::Payload(
                    "The app files contain an unsafe path.".into(),
                ));
            };
            let path = sanitize_relative(&path)?;
            let out = dest.join(&path);
            if entry.is_dir() {
                std::fs::create_dir_all(&out)?;
            } else {
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut file = File::create(&out)?;
                std::io::copy(&mut entry, &mut file)?;
            }
            drop(entry);
            reader.bytes
        };
        let fraction = (consumed as f32 / payload_size.max(1) as f32).clamp(0.0, 1.0);
        progress("Unpacking the app files", start + (end - start) * fraction);
    }
    // The streaming reader stops at the central-directory signature. Drain
    // the rest (central directory and end record) so the hash covers the
    // whole payload.
    std::io::copy(reader, &mut std::io::sink())?;
    progress("Checking the app files", end);
    Ok(())
}

/// Shown when the small update finds no earlier runtime with the files it
/// leaves out (a new computer, a cleared cache, or a release with new models).
fn update_needs_full_exe(version: &str) -> Error {
    Error::Payload(format!(
        "This is the small EasyScribe update. It reuses the speech models from an earlier EasyScribe 5 on this computer, and they were not found. Download the full EasyScribe-v{version}.exe instead."
    ))
}

/// Put every file the small update left out into `staging`, reusing an
/// earlier runtime's copy. Each candidate is matched by the SHA-256 in that
/// runtime's manifest and hashed again before use, so a changed or damaged
/// file is never reused. Hard links cost no disk space and survive the old
/// runtime's removal; a copy is the fallback where links are not possible.
/// The caller holds the cache lock, so cleanup cannot remove a source.
fn link_kept_files<F: FnMut(&str, f32)>(
    runtime_root: &Path,
    staging: &Path,
    footer: &Footer,
    (start, end): (f32, f32),
    progress: &mut F,
) -> Result<()> {
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(staging.join("manifest.json"))?)?;
    let kept: Vec<&ManifestFile> = manifest.files.iter().filter(|f| f.kept).collect();
    if kept.is_empty() {
        return Ok(());
    }
    let sources = earlier_runtime_files(runtime_root);
    let total: u64 = kept.iter().map(|f| f.size).sum::<u64>().max(1);
    let mut done = 0_u64;
    for file in kept {
        let target = staging.join(sanitize_relative(Path::new(&file.path))?);
        let source = sources
            .iter()
            .filter(|(sha, size, _)| *sha == file.sha256 && *size == file.size)
            .map(|(_, _, path)| path)
            .find(|path| {
                std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == file.size)
                    && pack::sha256_hex(path).is_ok_and(|sha| sha == file.sha256)
            })
            .ok_or_else(|| update_needs_full_exe(&footer.app_version))?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if std::fs::hard_link(source, &target).is_err() {
            std::fs::copy(source, &target)?;
        }
        done += file.size;
        let fraction = done as f32 / total as f32;
        progress(
            "Reusing the speech models",
            start + (end - start) * fraction,
        );
    }
    Ok(())
}

/// `(sha256, size, absolute path)` for every file listed in the manifest of
/// each complete earlier runtime under `runtime_root`.
fn earlier_runtime_files(runtime_root: &Path) -> Vec<(String, u64, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(runtime_root) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("v1-") || name.contains(".tmp-") || !dir.join(RUNTIME_MARKER).is_file()
        {
            continue;
        }
        let Ok(bytes) = std::fs::read(dir.join("manifest.json")) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_slice::<Manifest>(&bytes) else {
            continue;
        };
        // A runtime made by an earlier update holds its kept files as well
        // (linked in), so every listed file is a candidate; the size and
        // hash checks reject one that is missing or changed.
        for file in manifest.files {
            if let Ok(relative) = sanitize_relative(Path::new(&file.path)) {
                files.push((file.sha256, file.size, dir.join(relative)));
            }
        }
    }
    files
}

fn sanitize_relative(path: &Path) -> Result<PathBuf> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            _ => {
                return Err(Error::Payload(
                    "The app files contain an unsafe path.".into(),
                ));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(Error::Payload(
            "The app files contain an empty path.".into(),
        ));
    }
    Ok(out)
}

struct CacheLock {
    /// Holding the open file holds the OS lock. `fs2` releases it when the
    /// process exits, so a crash never leaves a stale lock behind.
    _file: File,
}

impl CacheLock {
    fn acquire(path: &Path) -> Result<Self> {
        use fs2::FileExt;

        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        let deadline = Instant::now() + Duration::from_secs(300);
        loop {
            match file.try_lock_exclusive() {
                Ok(()) => return Ok(Self { _file: file }),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(Error::Payload(
                            "EasyScribe is already getting ready in another window.".into(),
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                Err(e) => return Err(Error::Io(e)),
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    schema: u32,
    app: String,
    app_version: String,
    payload_format: u16,
    target: String,
    built_utc: String,
    build_id: String,
    total_uncompressed: u64,
    files: Vec<ManifestFile>,
}

#[derive(Serialize, Deserialize)]
struct ManifestFile {
    path: String,
    size: u64,
    method: String,
    sha256: String,
    /// Small update only: listed, but not in the archive. Reused from an
    /// earlier runtime instead.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    kept: bool,
}

#[cfg(test)]
pub(crate) mod tests;
