//! Writing the single exe: a copy of the program, the payload archive, then
//! the footer. Used by `easyscribe-pack` and by the tests.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

use super::{CONTAINER_VERSION, FLAG_UPDATE, Footer, Manifest, ManifestFile, is_update_kept};
use crate::error::{Error, Result};

/// Larger files (models, programs) are stored as they are: they barely
/// compress, and storing them makes the first launch faster.
const STORE_ABOVE: u64 = 8 * 1024 * 1024;

fn zip_error(error: zip::result::ZipError) -> Error {
    Error::Payload(error.to_string())
}

/// Write `out`: `binary` with the files of `payload_dir` attached. With
/// `update` it is the small update exe: the same manifest, but the
/// [`super::UPDATE_KEEP`] files are listed and left out.
///
/// The archive goes through a temporary file beside `out`, so memory use
/// stays flat however large the payload is.
pub fn pack(
    binary: &Path,
    payload_dir: &Path,
    out: &Path,
    app_version: &str,
    build_id: &str,
    update: bool,
) -> Result<Footer> {
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temp = out.with_file_name(format!(
        ".easyscribe-payload-{}.tmp",
        uuid::Uuid::new_v4().simple()
    ));
    let result = (|| -> Result<Footer> {
        write_container(&temp, payload_dir, app_version, build_id, update)?;
        let payload_size = std::fs::metadata(&temp)?.len();
        let payload_sha256 = sha256_file(&temp)?;
        let (manifest_offset, manifest_size) = find_manifest(&temp)?;

        std::fs::copy(binary, out)?;
        let payload_offset = std::fs::metadata(out)?.len();
        let mut output = OpenOptions::new().append(true).open(out)?;
        std::io::copy(&mut File::open(&temp)?, &mut output)?;
        let footer = Footer {
            version: CONTAINER_VERSION,
            flags: if update { FLAG_UPDATE } else { 0 },
            payload_offset,
            payload_size,
            // Counted from the start of the archive, not of the exe.
            manifest_offset,
            manifest_size,
            payload_sha256,
            app_version: app_version.into(),
            build_id: build_id.into(),
        };
        output.write_all(&footer.to_bytes())?;
        output.flush()?;
        Ok(footer)
    })();
    let _ = std::fs::remove_file(&temp);
    result
}

/// Write the archive: `manifest.json` first, then every file it does not
/// mark as kept.
pub(super) fn write_container(
    path: &Path,
    payload_dir: &Path,
    app_version: &str,
    build_id: &str,
    update: bool,
) -> Result<()> {
    let files = manifest_files(payload_dir, update)?;
    let manifest = Manifest {
        schema: 1,
        app: crate::APP_NAME.into(),
        app_version: app_version.into(),
        payload_format: CONTAINER_VERSION,
        target: "windows-x86_64".into(),
        built_utc: chrono::Utc::now().to_rfc3339(),
        build_id: build_id.into(),
        total_uncompressed: files.iter().map(|file| file.size).sum(),
        files,
    };
    let stored = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Stored)
        .large_file(true);
    let deflated = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(3))
        .large_file(true);

    let mut zip = zip::ZipWriter::new(File::create(path)?);
    zip.start_file("manifest.json", stored).map_err(zip_error)?;
    zip.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
    for file in manifest.files.iter().filter(|file| !file.kept) {
        let options = if file.size > STORE_ABOVE {
            stored
        } else {
            deflated
        };
        zip.start_file(file.path.as_str(), options)
            .map_err(zip_error)?;
        std::io::copy(&mut File::open(payload_dir.join(&file.path))?, &mut zip)?;
    }
    zip.finish().map_err(zip_error)?;
    Ok(())
}

fn manifest_files(payload_dir: &Path, update: bool) -> Result<Vec<ManifestFile>> {
    let mut paths = Vec::new();
    collect_files(payload_dir, &mut paths)?;
    paths.sort();
    if paths.is_empty() {
        return Err(Error::Payload("the payload directory is empty".into()));
    }
    paths
        .iter()
        .map(|path| {
            let relative = path
                .strip_prefix(payload_dir)
                .map_err(|_| Error::Payload("bad payload path".into()))?
                .to_string_lossy()
                .replace('\\', "/");
            let size = std::fs::metadata(path)?.len();
            let kept = update && is_update_kept(&relative);
            let method = match (kept, size > STORE_ABOVE) {
                (true, _) => "kept",
                (false, true) => "store",
                (false, false) => "deflate",
            };
            Ok(ManifestFile {
                path: relative,
                size,
                method: method.into(),
                sha256: sha256_hex(path)?,
                kept,
            })
        })
        .collect()
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name.ends_with(".tmp") || name.ends_with(".pdb") {
            continue;
        }
        let metadata = std::fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() {
            return Err(Error::Payload(format!(
                "payload contains a symlink: {}",
                path.display()
            )));
        }
        if metadata.is_dir() {
            collect_files(&path, out)?;
        } else if metadata.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Where `manifest.json` starts inside the archive, and its size.
fn find_manifest(path: &Path) -> Result<(u64, u64)> {
    let mut archive = zip::ZipArchive::new(File::open(path)?).map_err(zip_error)?;
    let entry = archive.by_name("manifest.json").map_err(zip_error)?;
    Ok((entry.data_start(), entry.size()))
}

pub(super) fn sha256_hex(path: &Path) -> Result<String> {
    let hash = sha256_file(path)?;
    Ok(hash.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize().into())
}
