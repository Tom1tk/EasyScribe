use super::super::jobs::tests::FakePipeline;
use super::super::{Context, Prepared};
use super::*;
use crate::Paths;
use crate::settings::Settings;
use std::sync::Arc;

struct Setup {
    _dir: tempfile::TempDir,
    root: PathBuf,
    context: Arc<Context>,
    paths: Paths,
}

fn setup(access: bool) -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let mut paths = Paths::at(root.clone()).unwrap();
    // Never the real Documents folder in tests.
    paths.default_recordings_dir = root.join("Recordings");
    Settings::load(&paths.settings_file)
        .save_agent_access(access)
        .unwrap();
    let context = Context::ready(Prepared {
        paths: paths.clone(),
        problem: None,
        pipeline: Arc::new(FakePipeline {
            gate: None,
            fail: false,
        }),
        workspace: None,
    });
    Setup {
        _dir: dir,
        root,
        context,
        paths,
    }
}

fn run(setup: &Setup, name: &str, args: Value) -> ToolResult {
    let args = args.as_object().cloned().unwrap_or_default();
    call(&setup.context, name, &args, &mut |_, _| {})
}

fn error(result: ToolResult) -> String {
    match result {
        Err(ToolError::Failed(message)) => message,
        other => panic!("expected a tool error, got {other:?}"),
    }
}

#[test]
fn every_tool_is_listed_with_an_object_schema() {
    let list = definitions();
    let names: Vec<&str> = list
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| {
            assert_eq!(tool["inputSchema"]["type"], "object");
            tool["name"].as_str().unwrap()
        })
        .collect();
    assert_eq!(
        names,
        [
            "get_status",
            "transcribe_file",
            "get_job",
            "cancel_job",
            "list_jobs",
            "get_settings",
            "update_settings",
            "list_recordings",
            "read_log"
        ]
    );
}

#[test]
fn access_off_blocks_everything_but_get_status() {
    let setup = setup(false);
    let status = run(&setup, "get_status", json!({})).unwrap();
    assert_eq!(status["agent_access"], false);
    assert_eq!(status["message"], ACCESS_OFF);
    for name in ["transcribe_file", "list_jobs", "get_settings", "read_log"] {
        assert_eq!(error(run(&setup, name, json!({}))), ACCESS_OFF, "{name}");
    }
    assert!(matches!(
        run(&setup, "format_disk", json!({})),
        Err(ToolError::Unknown(_))
    ));
}

#[test]
fn transcribes_a_file_next_to_the_source() {
    let setup = setup(true);
    let input = setup.root.join("talk.wav");
    std::fs::write(&input, b"RIFF").unwrap();
    std::fs::write(setup.root.join("talk.txt"), "older").unwrap();
    let job = run(
        &setup,
        "transcribe_file",
        json!({"path": input.display().to_string(), "timestamps": true}),
    )
    .unwrap();
    assert_eq!(job["state"], "queued");
    assert_eq!(job["options"]["timestamps"], true);
    let expected = setup.root.join("talk (2).txt");
    assert_eq!(job["output"], expected.display().to_string());

    let done = run(
        &setup,
        "get_job",
        json!({"job_id": job["job_id"], "wait_seconds": 10}),
    )
    .unwrap();
    assert_eq!(done["state"], "done");
    assert_eq!(done["transcript"], "hello");
    assert_eq!(
        std::fs::read_to_string(setup.root.join("talk.txt")).unwrap(),
        "older"
    );
    let jobs = run(&setup, "list_jobs", json!({})).unwrap();
    assert_eq!(jobs["jobs"].as_array().unwrap().len(), 1);
    assert!(jobs["jobs"][0].get("log").is_none());
}

#[test]
fn transcribe_file_checks_its_input() {
    let setup = setup(true);
    let text = setup.root.join("notes.txt");
    std::fs::write(&text, "x").unwrap();
    assert!(error(run(&setup, "transcribe_file", json!({}))).contains("required"));
    assert!(
        error(run(&setup, "transcribe_file", json!({"path": "talk.wav"}))).contains("absolute")
    );
    let missing = setup.root.join("gone.wav").display().to_string();
    assert!(error(run(&setup, "transcribe_file", json!({"path": missing}))).contains("No file"));
    let text = text.display().to_string();
    assert!(
        error(run(&setup, "transcribe_file", json!({"path": text}))).contains("Supported types")
    );
    let input = setup.root.join("a.mp3");
    std::fs::write(&input, b"x").unwrap();
    let input = input.display().to_string();
    let no_folder = setup.root.join("nowhere").display().to_string();
    assert!(
        error(run(
            &setup,
            "transcribe_file",
            json!({"path": input, "output_folder": no_folder})
        ))
        .contains("does not exist")
    );
    assert!(
        error(run(
            &setup,
            "transcribe_file",
            json!({"path": input, "timestamps": "yes"})
        ))
        .contains("true or false")
    );
    assert!(
        error(run(
            &setup,
            "transcribe_file",
            json!({"path": input, "find_speakers": true})
        ))
        .contains("speaker models")
    );
    assert!(
        error(run(
            &setup,
            "get_job",
            json!({"job_id": "job-1", "wait_seconds": 99})
        ))
        .contains("0 to 50")
    );
    assert!(error(run(&setup, "get_job", json!({"job_id": "job-7"}))).contains("no job"));
}

#[test]
fn only_the_recordings_folder_can_be_changed() {
    let setup = setup(true);
    assert_eq!(
        error(run(
            &setup,
            "update_settings",
            json!({"agent_access": false})
        )),
        ACCESS_IS_USERS
    );
    assert!(
        error(run(&setup, "update_settings", json!({"gpu_device": 1}))).contains("not a setting")
    );
    let folder = setup.root.join("recs");
    std::fs::create_dir(&folder).unwrap();
    let view = run(
        &setup,
        "update_settings",
        json!({"recordings_folder": folder.display().to_string()}),
    )
    .unwrap();
    assert_eq!(view["recordings_folder"], folder.display().to_string());
    assert_eq!(view["agent_access"], true);
    let view = run(
        &setup,
        "update_settings",
        json!({"recordings_folder": null}),
    )
    .unwrap();
    assert_eq!(
        view["recordings_folder"],
        setup.paths.default_recordings_dir.display().to_string()
    );
}

#[test]
fn lists_recordings_with_their_transcripts() {
    let setup = setup(true);
    let folder = &setup.paths.default_recordings_dir;
    std::fs::create_dir_all(folder).unwrap();
    for name in [
        "Recording 1.wav",
        "Recording 1.txt",
        "Recording 1 (speakers).txt",
        "Recording 12.txt",
        "notes.txt",
    ] {
        std::fs::write(folder.join(name), "x").unwrap();
    }
    let list = run(&setup, "list_recordings", json!({})).unwrap();
    assert_eq!(list["total"], 1);
    let first = &list["recordings"][0];
    assert_eq!(first["name"], "Recording 1.wav");
    let transcripts: Vec<String> = first["transcripts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| file_name(Path::new(t.as_str().unwrap())))
        .collect();
    assert_eq!(
        transcripts,
        ["Recording 1 (speakers).txt", "Recording 1.txt"]
    );
}

#[test]
fn read_log_only_reads_easyscribe_logs() {
    let setup = setup(true);
    let logs = &setup.paths.logs_dir;
    let lines: Vec<String> = (1..=5).map(|n| format!("line {n}")).collect();
    std::fs::write(
        logs.join("EasyScribe_20260101_000000.log"),
        lines.join("\n"),
    )
    .unwrap();
    std::fs::write(logs.join("other.log"), "secret").unwrap();
    let log = run(&setup, "read_log", json!({"tail_lines": 2})).unwrap();
    assert_eq!(log["files"], json!(["EasyScribe_20260101_000000.log"]));
    assert_eq!(log["lines"], json!(["line 4", "line 5"]));
    for name in ["other.log", "../settings.json", "EasyScribe_..\\..\\x.log"] {
        assert!(error(run(&setup, "read_log", json!({"file": name}))).contains("no log"));
    }
}

#[test]
fn get_status_reports_while_getting_ready() {
    let context = Context::preparing();
    let status = call(&context, "get_status", &Map::new(), &mut |_, _| {}).unwrap();
    assert_eq!(status["ready"], false);
    assert_eq!(status["message"], STILL_PREPARING);
}
