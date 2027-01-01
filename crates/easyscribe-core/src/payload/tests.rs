use super::*;

/// The archive for `payload`, as bytes.
fn container(payload: &Path) -> Vec<u8> {
    let path = payload.with_extension("zip");
    pack::write_container(&path, payload, "3.2.3", "test", false).unwrap();
    std::fs::read(path).unwrap()
}

#[test]
fn footer_round_trip() {
    let footer = Footer {
        version: 1,
        flags: 0,
        payload_offset: 1234,
        payload_size: 5678,
        manifest_offset: 12,
        manifest_size: 34,
        payload_sha256: [7; 32],
        app_version: "3.2.3".into(),
        build_id: "abc".into(),
    };
    let bytes = footer.to_bytes();
    let parsed = Footer::from_bytes(&bytes).unwrap();
    assert_eq!(parsed.payload_size, 5678);
    assert_eq!(parsed.app_version, "3.2.3");
    assert_eq!(parsed.cache_key().len(), 35);
}

#[test]
fn old_runtimes_are_removed_but_current_survives() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let current = root.join("v1-current");
    let old = root.join("v1-old");
    let unrelated = root.join("notes");
    std::fs::create_dir_all(&current).unwrap();
    std::fs::create_dir_all(&old).unwrap();
    std::fs::create_dir_all(&unrelated).unwrap();
    std::fs::write(current.join(RUNTIME_MARKER), r#"{"created":2}"#).unwrap();
    std::fs::write(old.join(RUNTIME_MARKER), r#"{"created":1}"#).unwrap();
    cleanup::cleanup_old_runtimes(root, &current);
    assert!(current.exists());
    assert!(!old.exists());
    assert!(unrelated.exists());
}

#[test]
fn streaming_pack_appends_a_verifiable_container() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("payload");
    std::fs::create_dir_all(payload.join("models")).unwrap();
    std::fs::write(payload.join("models/a.txt"), b"hello").unwrap();
    std::fs::write(payload.join("run.bin"), vec![3_u8; 5000]).unwrap();
    // Files over 8 MB take the stored (no compression level) path.
    std::fs::write(payload.join("big.bin"), vec![7_u8; 9 * 1024 * 1024]).unwrap();
    let binary = dir.path().join("EasyScribe.exe");
    std::fs::write(&binary, b"fake windows launcher").unwrap();
    let out = dir.path().join("out.exe");
    let footer = pack(&binary, &payload, &out, "3.2.3", "test", false).unwrap();
    assert_eq!(
        footer.payload_size,
        std::fs::metadata(&out).unwrap().len() - 128 - std::fs::metadata(&binary).unwrap().len()
    );
    let parsed = read_footer(&out).unwrap().unwrap();
    assert_eq!(parsed.payload_sha256, footer.payload_sha256);
    let bytes = std::fs::read(&out).unwrap();
    assert_eq!(
        &bytes[footer.payload_offset as usize..footer.payload_offset as usize + 2],
        b"PK"
    );
    // The footer stores the manifest data position relative to the payload.
    let manifest = footer.payload_offset as usize + footer.manifest_offset as usize;
    assert!(manifest as u64 + footer.manifest_size <= footer.payload_offset + footer.payload_size);
    let data = &bytes[manifest..manifest + footer.manifest_size as usize];
    let value: serde_json::Value = serde_json::from_slice(data).unwrap();
    assert_eq!(value["app_version"], "3.2.3");
}

#[test]
fn cache_requires_every_runtime_file_to_be_present_and_non_empty() {
    let footer = Footer {
        version: CONTAINER_VERSION,
        flags: 0,
        payload_offset: 0,
        payload_size: 1,
        manifest_offset: 0,
        manifest_size: 1,
        payload_sha256: [9; 32],
        app_version: "3.2.3".into(),
        build_id: "test".into(),
    };
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("runtime");
    for rel in RUNTIME_FILES {
        let path = runtime.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }
    let marker = serde_json::json!({
        "payload_sha256": footer.cache_key().trim_start_matches("v1-"),
        "app_version": "3.2.3",
        "payload_format": 1,
    });
    std::fs::write(runtime.join(RUNTIME_MARKER), marker.to_string()).unwrap();
    assert!(cache_complete(&runtime, &footer));

    let model = runtime.join("openasr/cohere-transcribe-2.0-nano-q8_0.oasr");
    std::fs::remove_file(&model).unwrap();
    assert!(!cache_complete(&runtime, &footer));

    std::fs::write(&model, b"").unwrap();
    assert!(!cache_complete(&runtime, &footer));
    std::fs::write(&model, b"x").unwrap();

    let wrong_version = serde_json::json!({
        "payload_sha256": footer.cache_key().trim_start_matches("v1-"),
        "app_version": "3.2.2",
        "payload_format": 1,
    });
    std::fs::write(runtime.join(RUNTIME_MARKER), wrong_version.to_string()).unwrap();
    assert!(!cache_complete(&runtime, &footer));
}

#[test]
fn read_footer_allows_an_appended_signature() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("payload");
    std::fs::create_dir_all(&payload).unwrap();
    std::fs::write(payload.join("a.txt"), b"hello").unwrap();
    let binary = dir.path().join("EasyScribe.exe");
    std::fs::write(&binary, b"fake windows launcher").unwrap();
    let out = dir.path().join("out.exe");
    let footer = pack(&binary, &payload, &out, "3.2.3", "signed", false).unwrap();
    let mut bytes = std::fs::read(&out).unwrap();
    // Authenticode appends a WIN_CERTIFICATE table after the footer.
    bytes.extend_from_slice(&[0xAA; 4096]);
    std::fs::write(&out, bytes).unwrap();
    let parsed = read_footer(&out).unwrap().unwrap();
    assert_eq!(parsed.payload_sha256, footer.payload_sha256);
}

#[test]
fn streaming_extract_hashes_the_whole_payload_in_one_pass() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("payload");
    std::fs::create_dir_all(payload.join("models")).unwrap();
    std::fs::write(payload.join("models/a.txt"), b"hello").unwrap();
    std::fs::write(payload.join("run.bin"), vec![5_u8; 4000]).unwrap();
    let container = container(&payload);
    let expected = Sha256::digest(&container);

    let dest = dir.path().join("extracted");
    std::fs::create_dir_all(&dest).unwrap();
    let mut reader = HashingReader::new(std::io::Cursor::new(container.as_slice()));
    let mut stages = Vec::new();
    extract_zip_with_progress(
        &mut reader,
        container.len() as u64,
        &dest,
        (0.05, 0.95),
        &mut |stage, fraction| {
            stages.push((stage.to_owned(), fraction));
        },
    )
    .unwrap();
    assert_eq!(reader.finish().as_slice(), expected.as_slice());
    assert_eq!(std::fs::read(dest.join("models/a.txt")).unwrap(), b"hello");
    assert_eq!(std::fs::read(dest.join("run.bin")).unwrap().len(), 4000);
    assert!(
        stages
            .iter()
            .any(|(_, fraction)| *fraction > 0.5 && *fraction < 0.96),
        "progress never advanced through the entries: {stages:?}"
    );

    let mut corrupt = container.clone();
    let middle = corrupt.len() / 2;
    corrupt[middle] ^= 0xFF;
    let dest = dir.path().join("corrupt");
    std::fs::create_dir_all(&dest).unwrap();
    let mut reader = HashingReader::new(std::io::Cursor::new(corrupt.as_slice()));
    // A flipped byte either fails the zip reader or produces a hash that
    // does not match the footer. Both are handled by the caller.
    let _ = extract_zip_with_progress(
        &mut reader,
        corrupt.len() as u64,
        &dest,
        (0.05, 0.95),
        &mut |_, _| {},
    );
    assert_ne!(reader.finish().as_slice(), expected.as_slice());
}

/// A payload folder with every required runtime file. `build` changes
/// the bytes of the files CI builds, as a new release would.
pub(crate) fn write_payload(root: &Path, build: &str) -> PathBuf {
    let payload = root.join(format!("payload-{build}"));
    for rel in RUNTIME_FILES.iter().filter(|rel| **rel != "manifest.json") {
        let path = payload.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let body = if is_update_kept(rel) {
            format!("downloaded {rel}").repeat(200)
        } else {
            format!("{build} {rel}")
        };
        std::fs::write(path, body).unwrap();
    }
    payload
}

/// Pack `payload` and unpack it into `runtime_root` the way a launch does.
pub(crate) fn pack_and_unpack(
    root: &Path,
    runtime_root: &Path,
    payload: &Path,
    version: &str,
    update: bool,
) -> Result<(Footer, PathBuf)> {
    let binary = root.join("app.exe");
    std::fs::write(&binary, b"fake windows app").unwrap();
    let kind = if update { "update" } else { "full" };
    let exe = root.join(format!("EasyScribe-{version}-{kind}.exe"));
    let footer = pack(&binary, payload, &exe, version, version, update)?;
    std::fs::create_dir_all(runtime_root).unwrap();
    let runtime = runtime_root.join(footer.cache_key());
    extract_to_with_progress(&exe, &footer, runtime_root, &runtime, &mut |_, _| {})?;
    Ok((footer, runtime))
}

#[test]
fn update_reuses_the_downloaded_files_of_an_earlier_runtime() {
    let dir = tempfile::tempdir().unwrap();
    let runtime_root = dir.path().join("runtime");
    let old = write_payload(dir.path(), "4.0.3");
    let (_, old_runtime) =
        pack_and_unpack(dir.path(), &runtime_root, &old, "4.0.3", false).unwrap();

    let new = write_payload(dir.path(), "4.0.4");
    let (footer, runtime) =
        pack_and_unpack(dir.path(), &runtime_root, &new, "4.0.4", true).unwrap();
    assert!(footer.is_update());
    assert!(cache_complete(&runtime, &footer));
    for rel in RUNTIME_FILES.iter().filter(|rel| **rel != "manifest.json") {
        assert_eq!(
            std::fs::read(runtime.join(rel)).unwrap(),
            std::fs::read(new.join(rel)).unwrap(),
            "{rel}"
        );
    }

    // The archive holds only the files that change between builds.
    let exe = dir.path().join("EasyScribe-4.0.4-update.exe");
    let bytes = std::fs::read(&exe).unwrap();
    let start = footer.payload_offset as usize;
    let archive = &bytes[start..start + footer.payload_size as usize];
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(archive)).unwrap();
    assert!(zip.by_name("openasr/openasr.exe").is_ok());
    assert!(zip.by_name("models/silero_vad.onnx").is_ok());
    assert!(zip.by_name("models/diarization/embedding.onnx").is_ok());
    assert!(zip.by_name("models/live/en-ru-uk.tzf").is_err());
    assert!(zip.by_name("ffmpeg/ffmpeg.exe").is_err());
    assert!(
        zip.by_name("openasr/cohere-transcribe-2.0-nano-q8_0.oasr")
            .is_err()
    );

    // The kept files survive the old runtime's removal, and a second
    // update can reuse them from the runtime the first update made.
    std::fs::remove_dir_all(&old_runtime).unwrap();
    assert!(cache_complete(&runtime, &footer));
    let newer = write_payload(dir.path(), "4.0.5");
    let (footer, runtime) =
        pack_and_unpack(dir.path(), &runtime_root, &newer, "4.0.5", true).unwrap();
    assert!(cache_complete(&runtime, &footer));
}

/// An update must go on finding files in the runtimes that earlier releases
/// left behind, so this is their `manifest.json` and not one written here.
#[test]
fn reads_the_manifest_of_an_earlier_release() {
    let dir = tempfile::tempdir().unwrap();
    let runtime = dir.path().join("v1-00000000000000000000000000000000");
    std::fs::create_dir_all(&runtime).unwrap();
    std::fs::write(runtime.join(RUNTIME_MARKER), "{}").unwrap();
    std::fs::write(
        runtime.join("manifest.json"),
        r#"{
  "schema": 1,
  "app": "EasyScribe",
  "app_version": "5.0.0",
  "payload_format": 1,
  "target": "windows-x86_64",
  "built_utc": "2026-12-30T10:00:00.000000000+00:00",
  "build_id": "0123456789ab",
  "total_uncompressed": 12,
  "files": [
    {"path": "LICENSE", "size": 5, "method": "deflate", "sha256": "aa"},
    {"path": "ffmpeg/ffmpeg.exe", "size": 7, "method": "kept", "sha256": "bb", "kept": true},
    {"path": "../outside", "size": 7, "method": "store", "sha256": "cc"}
  ]
}"#,
    )
    .unwrap();
    assert_eq!(
        earlier_runtime_files(dir.path()),
        [
            ("aa".into(), 5, runtime.join("LICENSE")),
            ("bb".into(), 7, runtime.join("ffmpeg/ffmpeg.exe")),
        ]
    );
}

#[test]
fn update_without_an_earlier_runtime_asks_for_the_full_exe() {
    let dir = tempfile::tempdir().unwrap();
    let runtime_root = dir.path().join("runtime");
    let payload = write_payload(dir.path(), "4.0.4");
    let error = pack_and_unpack(dir.path(), &runtime_root, &payload, "4.0.4", true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("full EasyScribe-v4.0.4.exe"), "{error}");
    let left: Vec<_> = std::fs::read_dir(&runtime_root).unwrap().collect();
    assert!(left.is_empty(), "staging was left behind");
}

#[test]
fn update_never_reuses_a_changed_file() {
    let dir = tempfile::tempdir().unwrap();
    let runtime_root = dir.path().join("runtime");
    let old = write_payload(dir.path(), "4.0.3");
    let (_, old_runtime) =
        pack_and_unpack(dir.path(), &runtime_root, &old, "4.0.3", false).unwrap();
    // Same size, different bytes: only the hash check can catch it.
    let model = old_runtime.join("models/live/en-ru-uk.tzf");
    let mut bytes = std::fs::read(&model).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&model, bytes).unwrap();

    let new = write_payload(dir.path(), "4.0.4");
    let error = pack_and_unpack(dir.path(), &runtime_root, &new, "4.0.4", true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("full EasyScribe-v4.0.4.exe"), "{error}");
}

#[test]
fn container_extracts_and_verifies() {
    let dir = tempfile::tempdir().unwrap();
    let payload = dir.path().join("payload");
    std::fs::create_dir_all(payload.join("models")).unwrap();
    std::fs::write(payload.join("models/a.txt"), b"hello").unwrap();
    std::fs::write(payload.join("run.bin"), vec![0_u8; 100]).unwrap();
    std::fs::write(payload.join("big.bin"), vec![0_u8; 9 * 1024 * 1024]).unwrap();
    let container = container(&payload);
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(&container)).unwrap();
    assert!(archive.by_name("manifest.json").is_ok());
    assert!(archive.by_name("models/a.txt").is_ok());
    assert_eq!(
        archive.by_name("big.bin").unwrap().compression(),
        zip::CompressionMethod::Stored
    );
}

/// The folders `rune bundle` makes: the program finds its files from there.
#[cfg(not(windows))]
#[test]
fn an_installed_package_finds_its_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let (exe, runtime) = if cfg!(target_os = "macos") {
        ("Contents/MacOS/easyscribe", "Contents/Resources/runtime")
    } else {
        ("usr/bin/easyscribe", "usr/share/easyscribe/runtime")
    };
    let (exe, runtime) = (root.join(exe), root.join(runtime));
    std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, "program").unwrap();
    assert_eq!(installed_runtime(&exe), None);
    std::fs::create_dir_all(runtime.join("models")).unwrap();
    assert_eq!(installed_runtime(&exe), Some(runtime));
}
