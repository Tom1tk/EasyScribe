//! The tools an agent can call, their input schemas and their checks.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use super::jobs::{JobSpec, free_output_path};
use super::{Context, Runtime};
use crate::outputs;

pub(crate) const STILL_PREPARING: &str = "EasyScribe is still getting ready (a first start unpacks its program files, which can take a minute). Try again shortly.";
pub(crate) const ACCESS_OFF: &str = "Agent access is turned off. Ask the user to open EasyScribe, select Settings, and turn on 'Let AI agents use EasyScribe'.";
const ACCESS_IS_USERS: &str =
    "Only the user can change agent access, in EasyScribe's Settings window.";

/// How long a tool waits for EasyScribe to get ready before answering.
const READY_WAIT: Duration = Duration::from_secs(20);
/// `get_status` answers sooner, so an agent can see it is still getting ready.
const STATUS_READY_WAIT: Duration = Duration::from_secs(2);
const MAX_WAIT_SECONDS: u64 = 50;
const DEFAULT_RECORDINGS: usize = 50;
const MAX_RECORDINGS: usize = 500;
const DEFAULT_TAIL_LINES: usize = 200;
const MAX_TAIL_LINES: usize = 2000;
const LOG_PREFIX: &str = "EasyScribe_";

/// Why a tool call did not return a result.
#[derive(Debug)]
pub(crate) enum ToolError {
    /// No tool has this name: a protocol error (-32602).
    Unknown(String),
    /// The tool ran and failed, or its input was wrong: reported to the agent
    /// as a result with `isError`, so it can correct itself.
    Failed(String),
}

type ToolResult = Result<Value, ToolError>;

fn fail<T>(message: impl Into<String>) -> Result<T, ToolError> {
    Err(ToolError::Failed(message.into()))
}

/// The `tools/list` entries.
pub(crate) fn definitions() -> Value {
    let job_id = json!({"type": "string", "description": "The job_id that transcribe_file returned, for example \"job-1\"."});
    json!([
        tool(
            "get_status",
            "Get status",
            "Check whether EasyScribe is ready and agent access is on, which engine it uses, whether it can find speakers, the supported file types, and how many jobs are running or waiting. Call this first.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "transcribe_file",
            "Transcribe a file",
            "Queue an audio or video file on this computer for transcription, with the same options as EasyScribe's Transcribe files card. Jobs run one at a time. Returns a job_id; follow it with get_job. The transcript is saved as a .txt file next to the source (or in output_folder) and never overwrites an existing file.",
            json!({
                "path": {"type": "string", "description": "Absolute path of the audio or video file."},
                "timestamps": {"type": "boolean", "default": false, "description": "Add timestamps to each line (the 'Add timestamps' option)."},
                "find_speakers": {"type": "boolean", "default": false, "description": "Label who is speaking (the 'Find speakers' option). Slower."},
                "output_folder": {"type": "string", "description": "Absolute path of an existing folder for the transcript (the 'Save transcripts to' option). Default: next to the source file."}
            }),
            &["path"],
            false,
        ),
        tool(
            "get_job",
            "Get a job",
            "Get a job's state, progress, activity lines and, once it is done, the transcript text. Set wait_seconds to wait for it to finish; the call returns as soon as it does.",
            json!({
                "job_id": job_id,
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_SECONDS, "default": 0, "description": "Wait up to this many seconds for the job to finish."},
                "log_from": {"type": "integer", "minimum": 0, "default": 0, "description": "Return activity lines from this index; pass the previous next_log_from to get only new lines."}
            }),
            &["job_id"],
            true,
        ),
        tool(
            "cancel_job",
            "Cancel a job",
            "Stop a running job or remove a waiting one. A stopped job saves no transcript.",
            json!({"job_id": job_id}),
            &["job_id"],
            false,
        ),
        tool(
            "list_jobs",
            "List jobs",
            "List every job started in this session, without activity lines or transcript text.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "get_settings",
            "Get settings",
            "Get EasyScribe's settings that agents can see: agent access, the recordings folder, and the default transcription options.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "update_settings",
            "Update settings",
            "Change the folder EasyScribe saves recordings to. Agent access can only be changed by the user.",
            json!({
                "recordings_folder": {"type": ["string", "null"], "description": "Absolute path of an existing folder, or null for the default folder."}
            }),
            &["recordings_folder"],
            false,
        ),
        tool(
            "list_recordings",
            "List recordings",
            "List the files in EasyScribe's recordings folder, newest first, with the transcripts made from each.",
            json!({
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECORDINGS, "default": DEFAULT_RECORDINGS}
            }),
            &[],
            true,
        ),
        tool(
            "read_log",
            "Read a log",
            "Read the end of one of EasyScribe's technical log files (the same logs a person can open from the Privacy tab). Logs hold file names and progress, never transcript text.",
            json!({
                "file": {"type": "string", "description": "A log file name from 'files'. Default: the newest."},
                "tail_lines": {"type": "integer", "minimum": 1, "maximum": MAX_TAIL_LINES, "default": DEFAULT_TAIL_LINES}
            }),
            &[],
            true,
        ),
    ])
}

fn tool(
    name: &str,
    title: &str,
    description: &str,
    properties: Value,
    required: &[&str],
    read_only: bool,
) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        },
        "annotations": {
            "title": title,
            "readOnlyHint": read_only,
            "destructiveHint": false,
            "idempotentHint": read_only,
            "openWorldHint": false,
        },
    })
}

/// A tool body: the runtime, its arguments, and a progress callback.
type Handler = fn(&Runtime, &Map<String, Value>, &mut dyn FnMut(f64, &str)) -> ToolResult;

/// Run one tool. `on_progress` gets the job's progress while `get_job` waits.
pub(crate) fn call(
    context: &Context,
    name: &str,
    args: &Map<String, Value>,
    on_progress: &mut dyn FnMut(f64, &str),
) -> ToolResult {
    if name == "get_status" {
        return get_status(context);
    }
    let handler: Handler = match name {
        "transcribe_file" => |rt, args, _| transcribe_file(rt, args),
        "get_job" => get_job,
        "cancel_job" => |rt, args, _| cancel_job(rt, args),
        "list_jobs" => |rt, _, _| Ok(json!({"jobs": rt.queue.list()})),
        "get_settings" => |rt, _, _| Ok(settings_view(rt)),
        "update_settings" => |rt, args, _| update_settings(rt, args),
        "list_recordings" => |rt, args, _| list_recordings(rt, args),
        "read_log" => |rt, args, _| read_log(rt, args),
        _ => return Err(ToolError::Unknown(name.to_string())),
    };
    let runtime = context.runtime(READY_WAIT).map_err(ToolError::Failed)?;
    if !runtime.access_enabled() {
        return fail(ACCESS_OFF);
    }
    handler(&runtime, args, on_progress)
}

fn get_status(context: &Context) -> ToolResult {
    let version = env!("CARGO_PKG_VERSION");
    let runtime = match context.runtime(STATUS_READY_WAIT) {
        Ok(runtime) => runtime,
        Err(problem) => {
            let ready = problem == STILL_PREPARING;
            return Ok(json!({
                "version": version,
                "ready": false,
                "agent_access": Value::Null,
                "problem": if ready { Value::Null } else { json!(problem) },
                "message": if ready { STILL_PREPARING } else { "" },
            }));
        }
    };
    let access = runtime.access_enabled();
    let (running, queued) = runtime.queue.counts();
    let mut status = json!({
        "version": version,
        "ready": runtime.problem.is_none(),
        "agent_access": access,
        "problem": runtime.problem,
        "engine": runtime.engine,
        "speakers_available": runtime.speakers_available,
        "supported_extensions": outputs::supported_extensions_display(),
        "recordings_folder": recordings_folder(&runtime).display().to_string(),
        "logs_folder": runtime.paths.logs_dir.display().to_string(),
        "jobs": {"running": running, "queued": queued},
    });
    if !access {
        status["message"] = json!(ACCESS_OFF);
    }
    Ok(status)
}

fn transcribe_file(runtime: &Runtime, args: &Map<String, Value>) -> ToolResult {
    if let Some(problem) = &runtime.problem {
        return fail(format!(
            "EasyScribe cannot transcribe on this computer: {problem}"
        ));
    }
    let input = absolute_path(args, "path")?.ok_or_else(|| missing("path"))?;
    let timestamps = flag(args, "timestamps")?;
    let find_speakers = flag(args, "find_speakers")?;
    let folder = absolute_path(args, "output_folder")?;
    if !input.is_file() {
        return fail(format!("No file was found at {}.", input.display()));
    }
    if !outputs::is_supported_media(&input) {
        return fail(format!(
            "EasyScribe cannot read this type of file. Supported types: {}.",
            outputs::supported_extensions_display()
        ));
    }
    if let Some(folder) = &folder
        && !folder.is_dir()
    {
        return fail(format!(
            "The output folder {} does not exist.",
            folder.display()
        ));
    }
    if find_speakers && !runtime.speakers_available {
        return fail(
            "Finding speakers is not available: the speaker models are missing from this install.",
        );
    }
    let planned = outputs::transcript_output(&input, folder.as_deref());
    let output = free_output_path(planned, &runtime.queue.planned_outputs());
    let mut job = runtime.queue.submit(JobSpec {
        input,
        output,
        timestamps,
        find_speakers,
    });
    job["next_step"] = json!("Call get_job with this job_id and wait_seconds to follow it.");
    Ok(job)
}

fn get_job(
    runtime: &Runtime,
    args: &Map<String, Value>,
    on_progress: &mut dyn FnMut(f64, &str),
) -> ToolResult {
    let id = string(args, "job_id")?.ok_or_else(|| missing("job_id"))?;
    let wait = integer(args, "wait_seconds", 0, MAX_WAIT_SECONDS)?.unwrap_or(0);
    let log_from = integer(args, "log_from", 0, u64::MAX)?.unwrap_or(0);
    let log_from = usize::try_from(log_from).unwrap_or(usize::MAX);
    runtime
        .queue
        .wait(&id, Duration::from_secs(wait), log_from, on_progress)
        .ok_or_else(|| unknown_job(&id))
}

fn cancel_job(runtime: &Runtime, args: &Map<String, Value>) -> ToolResult {
    let id = string(args, "job_id")?.ok_or_else(|| missing("job_id"))?;
    runtime.queue.cancel(&id).ok_or_else(|| unknown_job(&id))
}

fn settings_view(runtime: &Runtime) -> Value {
    let settings = runtime.settings();
    json!({
        "agent_access": settings.load_agent_access(),
        "recordings_folder": recordings_folder(runtime).display().to_string(),
        "default_recordings_folder": runtime.paths.default_recordings_dir.display().to_string(),
        "defaults": {
            "timestamps": false,
            "find_speakers": false,
            "output_folder": Value::Null,
        },
    })
}

fn update_settings(runtime: &Runtime, args: &Map<String, Value>) -> ToolResult {
    if let Some(key) = args.keys().find(|key| *key != "recordings_folder") {
        if key.starts_with("agent_access") {
            return fail(ACCESS_IS_USERS);
        }
        return fail(format!(
            "'{key}' is not a setting agents can change. Only recordings_folder can be changed."
        ));
    }
    let folder = match args.get("recordings_folder") {
        None => return Err(missing("recordings_folder")),
        Some(Value::Null) => None,
        Some(_) => absolute_path(args, "recordings_folder")?,
    };
    if let Some(folder) = &folder
        && !folder.is_dir()
    {
        return fail(format!("The folder {} does not exist.", folder.display()));
    }
    let mut settings = runtime.settings();
    settings
        .save_recordings_dir(folder.as_deref())
        .map_err(|error| ToolError::Failed(format!("Could not save the setting: {error}")))?;
    log::info!("Agent changed the recordings folder");
    let mut view = settings_view(runtime);
    view["note"] = json!("An open EasyScribe window uses the new folder after it is restarted.");
    Ok(view)
}

fn recordings_folder(runtime: &Runtime) -> PathBuf {
    runtime
        .settings()
        .load_recordings_dir()
        .unwrap_or_else(|| runtime.paths.default_recordings_dir.clone())
}

fn list_recordings(runtime: &Runtime, args: &Map<String, Value>) -> ToolResult {
    let limit = integer(args, "limit", 1, MAX_RECORDINGS as u64)?
        .map_or(DEFAULT_RECORDINGS, |limit| limit as usize);
    let folder = recordings_folder(runtime);
    let entries: Vec<(PathBuf, std::fs::Metadata)> = match std::fs::read_dir(&folder) {
        Ok(entries) => entries
            .flatten()
            .filter_map(|entry| Some((entry.path(), entry.metadata().ok()?)))
            .filter(|(_, meta)| meta.is_file())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return fail(format!("Could not read the recordings folder: {error}")),
    };
    let names: Vec<String> = entries.iter().map(|(path, _)| file_name(path)).collect();
    let mut media: Vec<&(PathBuf, std::fs::Metadata)> = entries
        .iter()
        .filter(|(path, _)| outputs::is_supported_media(path))
        .collect();
    media.sort_by_key(|(_, meta)| std::cmp::Reverse(meta.modified().ok()));
    let total = media.len();
    let recordings: Vec<Value> = media
        .into_iter()
        .take(limit)
        .map(|(path, meta)| {
            let transcripts: Vec<String> = transcripts_of(path, &names)
                .into_iter()
                .map(|name| folder.join(name).display().to_string())
                .collect();
            json!({
                "name": file_name(path),
                "path": path.display().to_string(),
                "size_bytes": meta.len(),
                "modified": meta.modified().ok().map(unix_seconds),
                "transcripts": transcripts,
            })
        })
        .collect();
    Ok(json!({
        "folder": folder.display().to_string(),
        "total": total,
        "recordings": recordings,
    }))
}

/// `<stem>.txt` and `<stem> (…).txt` among `names`, sorted.
fn transcripts_of(media: &Path, names: &[String]) -> Vec<String> {
    let stem = media
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let exact = format!("{stem}.txt");
    let prefix = format!("{stem} (");
    let mut found: Vec<String> = names
        .iter()
        .filter(|name| {
            **name == exact
                || (name.starts_with(&prefix)
                    && name.len() > prefix.len() + ").txt".len()
                    && name.ends_with(").txt"))
        })
        .cloned()
        .collect();
    found.sort();
    found
}

fn read_log(runtime: &Runtime, args: &Map<String, Value>) -> ToolResult {
    let tail = integer(args, "tail_lines", 1, MAX_TAIL_LINES as u64)?
        .map_or(DEFAULT_TAIL_LINES, |lines| lines as usize);
    let dir = &runtime.paths.logs_dir;
    let mut logs: Vec<(String, Option<SystemTime>)> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    is_log_name(&name)
                        .then(|| (name, entry.metadata().and_then(|m| m.modified()).ok()))
                })
                .collect()
        })
        .unwrap_or_default();
    logs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    let files: Vec<String> = logs.into_iter().map(|(name, _)| name).collect();
    let chosen = match string(args, "file")? {
        Some(name) if files.contains(&name) => name,
        Some(name) => {
            return fail(format!(
                "There is no log named '{name}'. Choose one of the names in 'files' from a call without 'file'."
            ));
        }
        None => match files.first() {
            Some(name) => name.clone(),
            None => return Ok(json!({"files": files, "file": Value::Null, "lines": []})),
        },
    };
    let bytes = std::fs::read(dir.join(&chosen))
        .map_err(|error| ToolError::Failed(format!("Could not read {chosen}: {error}")))?;
    let text = String::from_utf8_lossy(&bytes);
    let all: Vec<&str> = text.lines().collect();
    let lines = &all[all.len().saturating_sub(tail)..];
    Ok(json!({
        "files": files,
        "file": chosen,
        "total_lines": all.len(),
        "lines": lines,
    }))
}

/// Only names the logger writes: no folders, no other files.
fn is_log_name(name: &str) -> bool {
    name.starts_with(LOG_PREFIX)
        && name.ends_with(".log")
        && !name.contains(['/', '\\', ':'])
        && !name.contains("..")
}

fn missing(key: &str) -> ToolError {
    ToolError::Failed(format!("'{key}' is required."))
}

fn unknown_job(id: &str) -> ToolError {
    ToolError::Failed(format!(
        "There is no job '{id}' in this session. list_jobs shows the jobs; jobs are forgotten when the agent disconnects."
    ))
}

fn string(args: &Map<String, Value>, key: &str) -> Result<Option<String>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.clone())),
        Some(Value::String(_)) => fail(format!("'{key}' must not be empty.")),
        Some(_) => fail(format!("'{key}' must be a string.")),
    }
}

fn absolute_path(args: &Map<String, Value>, key: &str) -> Result<Option<PathBuf>, ToolError> {
    let Some(text) = string(args, key)? else {
        return Ok(None);
    };
    let path = PathBuf::from(text.trim());
    if !path.is_absolute() {
        return fail(format!("'{key}' must be an absolute path."));
    }
    Ok(Some(path))
}

fn flag(args: &Map<String, Value>, key: &str) -> Result<bool, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => fail(format!("'{key}' must be true or false.")),
    }
}

fn integer(
    args: &Map<String, Value>,
    key: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => match value.as_u64() {
            Some(n) if (min..=max).contains(&n) => Ok(Some(n)),
            _ if max == u64::MAX => fail(format!("'{key}' must be a whole number from {min}.")),
            _ => fail(format!(
                "'{key}' must be a whole number from {min} to {max}."
            )),
        },
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn unix_seconds(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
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
        assert!(
            error(run(&setup, "transcribe_file", json!({"path": missing}))).contains("No file")
        );
        let text = text.display().to_string();
        assert!(
            error(run(&setup, "transcribe_file", json!({"path": text})))
                .contains("Supported types")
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
            error(run(&setup, "update_settings", json!({"gpu_device": 1})))
                .contains("not a setting")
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
}
