//! The tools an agent can call, their input schemas and their checks.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use super::jobs::free_output_path;
use super::{Context, Runtime, add};
use crate::outputs;
use crate::transcriber::TranscribeRequest;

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

type Args = Map<String, Value>;
/// A tool's answer, or what went wrong, told to the agent so it can correct
/// itself.
type ToolResult = Result<Value, String>;

/// One tool: its `tools/list` entry and what runs when it is called.
struct Tool {
    name: &'static str,
    title: &'static str,
    description: &'static str,
    properties: fn() -> Value,
    required: &'static [&'static str],
    read_only: bool,
    run: Run,
}

/// The last argument takes the job's progress while `get_job` waits.
type ReadyTool = fn(&Runtime, &Args, &mut dyn FnMut(f64, &str)) -> ToolResult;

enum Run {
    /// Answers while EasyScribe is getting ready, and with access off.
    Always(fn(&Context) -> Value),
    /// Waits for EasyScribe to be ready, then needs agent access on.
    WhenReady(ReadyTool),
}

static TOOLS: [Tool; 9] = [
    Tool {
        name: "get_status",
        title: "Get status",
        description: "Check whether EasyScribe is ready and agent access is on, which engine it uses, whether it can find speakers, the supported file types, and how many jobs are running or waiting. Call this first.",
        properties: || json!({}),
        required: &[],
        read_only: true,
        run: Run::Always(get_status),
    },
    Tool {
        name: "transcribe_file",
        title: "Transcribe a file",
        description: "Queue an audio or video file on this computer for transcription, with the same options as EasyScribe's Transcribe files card. Jobs run one at a time. Returns a job_id; follow it with get_job. The transcript is saved as a .txt file next to the source (or in output_folder) and never overwrites an existing file.",
        properties: || {
            json!({
                "path": {"type": "string", "description": "Absolute path of the audio or video file."},
                "timestamps": {"type": "boolean", "default": false, "description": "Add timestamps to each line (the 'Add timestamps' option)."},
                "find_speakers": {"type": "boolean", "default": false, "description": "Label who is speaking (the 'Find speakers' option). Slower."},
                "output_folder": {"type": "string", "description": "Absolute path of an existing folder for the transcript (the 'Save transcripts to' option). Default: next to the source file."}
            })
        },
        required: &["path"],
        read_only: false,
        run: Run::WhenReady(|runtime, args, _| transcribe_file(runtime, args)),
    },
    Tool {
        name: "get_job",
        title: "Get a job",
        description: "Get a job's state, progress, activity lines and, once it is done, the transcript text. Set wait_seconds to wait for it to finish; the call returns as soon as it does.",
        properties: || {
            json!({
                "job_id": job_id(),
                "wait_seconds": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT_SECONDS, "default": 0, "description": "Wait up to this many seconds for the job to finish."},
                "log_from": {"type": "integer", "minimum": 0, "default": 0, "description": "Return activity lines from this index; pass the previous next_log_from to get only new lines."}
            })
        },
        required: &["job_id"],
        read_only: true,
        run: Run::WhenReady(get_job),
    },
    Tool {
        name: "cancel_job",
        title: "Cancel a job",
        description: "Stop a running job or remove a waiting one. A stopped job saves no transcript.",
        properties: || json!({"job_id": job_id()}),
        required: &["job_id"],
        read_only: false,
        run: Run::WhenReady(|runtime, args, _| cancel_job(runtime, args)),
    },
    Tool {
        name: "list_jobs",
        title: "List jobs",
        description: "List every job started in this session, without activity lines or transcript text.",
        properties: || json!({}),
        required: &[],
        read_only: true,
        run: Run::WhenReady(|runtime, _, _| Ok(json!({"jobs": runtime.queue.list()}))),
    },
    Tool {
        name: "get_settings",
        title: "Get settings",
        description: "Get EasyScribe's settings that agents can see: agent access, the recordings folder, and the default transcription options.",
        properties: || json!({}),
        required: &[],
        read_only: true,
        run: Run::WhenReady(|runtime, _, _| Ok(settings_view(runtime))),
    },
    Tool {
        name: "update_settings",
        title: "Update settings",
        description: "Change the folder EasyScribe saves recordings to. Agent access can only be changed by the user.",
        properties: || {
            json!({
                "recordings_folder": {"type": ["string", "null"], "description": "Absolute path of an existing folder, or null for the default folder."}
            })
        },
        required: &["recordings_folder"],
        read_only: false,
        run: Run::WhenReady(|runtime, args, _| update_settings(runtime, args)),
    },
    Tool {
        name: "list_recordings",
        title: "List recordings",
        description: "List the files in EasyScribe's recordings folder, newest first, with the transcripts made from each.",
        properties: || {
            json!({
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RECORDINGS, "default": DEFAULT_RECORDINGS}
            })
        },
        required: &[],
        read_only: true,
        run: Run::WhenReady(|runtime, args, _| list_recordings(runtime, args)),
    },
    Tool {
        name: "read_log",
        title: "Read a log",
        description: "Read the end of one of EasyScribe's technical log files (the same logs a person can open from the Privacy tab). Logs hold file names and progress, never transcript text.",
        properties: || {
            json!({
                "file": {"type": "string", "description": "A log file name from 'files'. Default: the newest."},
                "tail_lines": {"type": "integer", "minimum": 1, "maximum": MAX_TAIL_LINES, "default": DEFAULT_TAIL_LINES}
            })
        },
        required: &[],
        read_only: true,
        run: Run::WhenReady(|runtime, args, _| read_log(runtime, args)),
    },
];

fn job_id() -> Value {
    json!({"type": "string", "description": "The job_id that transcribe_file returned, for example \"job-1\"."})
}

/// The `tools/list` entries.
pub(crate) fn definitions() -> Value {
    TOOLS
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "title": tool.title,
                "description": tool.description,
                "inputSchema": {
                    "type": "object",
                    "properties": (tool.properties)(),
                    "required": tool.required,
                    "additionalProperties": false,
                },
                "annotations": {
                    "title": tool.title,
                    "readOnlyHint": tool.read_only,
                    "destructiveHint": false,
                    "idempotentHint": tool.read_only,
                    "openWorldHint": false,
                },
            })
        })
        .collect()
}

/// Run one tool; `None` if there is no tool called `name`.
pub(crate) fn call(
    context: &Context,
    name: &str,
    args: &Args,
    on_progress: &mut dyn FnMut(f64, &str),
) -> Option<ToolResult> {
    let tool = TOOLS.iter().find(|tool| tool.name == name)?;
    Some(match tool.run {
        Run::Always(run) => Ok(run(context)),
        Run::WhenReady(run) => context
            .runtime(READY_WAIT)
            .unwrap_or_else(|| Err(STILL_PREPARING.into()))
            .and_then(|runtime| {
                if !(runtime.access)() {
                    return Err(ACCESS_OFF.into());
                }
                run(&runtime, args, on_progress)
            }),
    })
}

fn get_status(context: &Context) -> Value {
    let version = env!("CARGO_PKG_VERSION");
    let runtime = match context.runtime(STATUS_READY_WAIT) {
        Some(Ok(runtime)) => runtime,
        preparing_or_failed => {
            let problem = preparing_or_failed.and_then(Result::err);
            return json!({
                "version": version,
                "ready": false,
                "agent_access": Value::Null,
                "message": if problem.is_some() { "" } else { STILL_PREPARING },
                "problem": problem,
            });
        }
    };
    let access = (runtime.access)();
    let (running, queued) = runtime.queue.counts();
    let mut status = json!({
        "version": version,
        "ready": runtime.problem.is_none(),
        "agent_access": access,
        "problem": runtime.problem,
        "engine": crate::openasr::ENGINE_LABEL,
        "speakers_available": runtime.speakers_available,
        "supported_extensions": outputs::supported_extensions_display(),
        "recordings_folder": recordings_folder(&runtime).display().to_string(),
        "logs_folder": runtime.paths.logs_dir.display().to_string(),
        "jobs": {"running": running, "queued": queued},
    });
    if !access {
        add(&mut status, "message", json!(ACCESS_OFF));
    }
    status
}

fn transcribe_file(runtime: &Runtime, args: &Args) -> ToolResult {
    if let Some(problem) = &runtime.problem {
        return Err(format!(
            "EasyScribe cannot transcribe on this computer: {problem}"
        ));
    }
    let input = absolute_path(args, "path")?.ok_or_else(|| missing("path"))?;
    let timestamps = flag(args, "timestamps")?;
    let find_speakers = flag(args, "find_speakers")?;
    let folder = absolute_path(args, "output_folder")?;
    if !input.is_file() {
        return Err(format!("No file was found at {}.", input.display()));
    }
    if !outputs::is_supported_media(&input) {
        return Err(format!(
            "EasyScribe cannot read this type of file. Supported types: {}.",
            outputs::supported_extensions_display()
        ));
    }
    if let Some(folder) = &folder
        && !folder.is_dir()
    {
        return Err(format!(
            "The output folder {} does not exist.",
            folder.display()
        ));
    }
    if find_speakers && !runtime.speakers_available {
        return Err(
            "Finding speakers is not available: the speaker models are missing from this install."
                .into(),
        );
    }
    let planned = outputs::transcript_output(&input, folder.as_deref());
    let output = free_output_path(planned, &runtime.queue.planned_outputs());
    let mut job = runtime.queue.submit(TranscribeRequest {
        input,
        output,
        timestamps,
        find_speakers,
    });
    let next_step = "Call get_job with this job_id and wait_seconds to follow it.";
    add(&mut job, "next_step", json!(next_step));
    Ok(job)
}

fn get_job(runtime: &Runtime, args: &Args, on_progress: &mut dyn FnMut(f64, &str)) -> ToolResult {
    let id = string(args, "job_id")?.ok_or_else(|| missing("job_id"))?;
    let wait = integer(args, "wait_seconds", 0, MAX_WAIT_SECONDS)?.unwrap_or(0);
    let log_from = integer(args, "log_from", 0, u64::MAX)?.unwrap_or(0);
    let log_from = usize::try_from(log_from).unwrap_or(usize::MAX);
    runtime
        .queue
        .wait(&id, Duration::from_secs(wait), log_from, on_progress)
        .ok_or_else(|| unknown_job(&id))
}

fn cancel_job(runtime: &Runtime, args: &Args) -> ToolResult {
    let id = string(args, "job_id")?.ok_or_else(|| missing("job_id"))?;
    runtime.queue.cancel(&id).ok_or_else(|| unknown_job(&id))
}

fn settings_view(runtime: &Runtime) -> Value {
    json!({
        "agent_access": (runtime.access)(),
        "recordings_folder": recordings_folder(runtime).display().to_string(),
        "default_recordings_folder": runtime.paths.default_recordings_dir.display().to_string(),
        "defaults": {
            "timestamps": false,
            "find_speakers": false,
            "output_folder": Value::Null,
        },
    })
}

fn update_settings(runtime: &Runtime, args: &Args) -> ToolResult {
    if let Some(key) = args.keys().find(|key| *key != "recordings_folder") {
        if key.starts_with("agent_access") {
            return Err(ACCESS_IS_USERS.into());
        }
        return Err(format!(
            "'{key}' is not a setting agents can change. Only recordings_folder can be changed."
        ));
    }
    // A null folder means the default one, so leaving it out is not the same.
    if !args.contains_key("recordings_folder") {
        return Err(missing("recordings_folder"));
    }
    let folder = absolute_path(args, "recordings_folder")?;
    if let Some(folder) = &folder
        && !folder.is_dir()
    {
        return Err(format!("The folder {} does not exist.", folder.display()));
    }
    runtime
        .settings()
        .save_recordings_dir(folder.as_deref())
        .map_err(|error| format!("Could not save the setting: {error}"))?;
    log::info!("Agent changed the recordings folder");
    let mut view = settings_view(runtime);
    let note = "An open EasyScribe window uses the new folder after it is restarted.";
    add(&mut view, "note", json!(note));
    Ok(view)
}

fn recordings_folder(runtime: &Runtime) -> PathBuf {
    runtime
        .settings()
        .load_recordings_dir()
        .unwrap_or_else(|| runtime.paths.default_recordings_dir.clone())
}

fn list_recordings(runtime: &Runtime, args: &Args) -> ToolResult {
    let limit = integer(args, "limit", 1, MAX_RECORDINGS as u64)?
        .map_or(DEFAULT_RECORDINGS, |limit| limit as usize);
    let folder = recordings_folder(runtime);
    let files: Vec<(String, std::fs::Metadata)> = match std::fs::read_dir(&folder) {
        Ok(entries) => entries
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                Some((name, entry.metadata().ok()?))
            })
            .filter(|(_, meta)| meta.is_file())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(format!("Could not read the recordings folder: {error}")),
    };
    let mut media: Vec<&(String, std::fs::Metadata)> = files
        .iter()
        .filter(|(name, _)| outputs::is_supported_media(Path::new(name)))
        .collect();
    media.sort_by_key(|(_, meta)| std::cmp::Reverse(meta.modified().ok()));
    let path_of = |name: &str| folder.join(name).display().to_string();
    let recordings: Vec<Value> = media
        .iter()
        .take(limit)
        .map(|(name, meta)| {
            let transcripts: Vec<String> = transcripts_of(name, &files)
                .into_iter()
                .map(path_of)
                .collect();
            json!({
                "name": name,
                "path": path_of(name),
                "size_bytes": meta.len(),
                "modified": meta.modified().ok().map(unix_seconds),
                "transcripts": transcripts,
            })
        })
        .collect();
    Ok(json!({
        "folder": folder.display().to_string(),
        "total": media.len(),
        "recordings": recordings,
    }))
}

/// `<stem>.txt` and `<stem> (…).txt` among `files`, sorted.
fn transcripts_of<'a>(media: &str, files: &'a [(String, std::fs::Metadata)]) -> Vec<&'a str> {
    let stem = Path::new(media)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    let exact = format!("{stem}.txt");
    let prefix = format!("{stem} (");
    let mut found: Vec<&str> = files
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| {
            *name == exact
                || (name.starts_with(&prefix)
                    && name.len() > prefix.len() + ").txt".len()
                    && name.ends_with(").txt"))
        })
        .collect();
    found.sort_unstable();
    found
}

/// The log files, newest first.
fn log_files(dir: &Path) -> Vec<String> {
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
    logs.into_iter().map(|(name, _)| name).collect()
}

fn read_log(runtime: &Runtime, args: &Args) -> ToolResult {
    let tail = integer(args, "tail_lines", 1, MAX_TAIL_LINES as u64)?
        .map_or(DEFAULT_TAIL_LINES, |lines| lines as usize);
    let dir = &runtime.paths.logs_dir;
    let files = log_files(dir);
    let chosen = match string(args, "file")? {
        Some(name) if files.contains(&name) => name,
        Some(name) => {
            return Err(format!(
                "There is no log named '{name}'. Choose one of the names in 'files' from a call without 'file'."
            ));
        }
        None => match files.first() {
            Some(name) => name.clone(),
            None => return Ok(json!({"files": files, "file": Value::Null, "lines": []})),
        },
    };
    let bytes = std::fs::read(dir.join(&chosen))
        .map_err(|error| format!("Could not read {chosen}: {error}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let all: Vec<&str> = text.lines().collect();
    let first = all.len().saturating_sub(tail);
    Ok(json!({
        "files": files,
        "file": chosen,
        "total_lines": all.len(),
        "lines": all.get(first..),
    }))
}

/// Only names the logger writes: no folders, no other files.
fn is_log_name(name: &str) -> bool {
    name.starts_with(LOG_PREFIX)
        && name.ends_with(".log")
        && !name.contains(['/', '\\', ':'])
        && !name.contains("..")
}

fn missing(key: &str) -> String {
    format!("'{key}' is required.")
}

fn unknown_job(id: &str) -> String {
    format!(
        "There is no job '{id}' in this session. list_jobs shows the jobs; jobs are forgotten when the agent disconnects."
    )
}

/// The argument called `key`, unless it is left out or null.
fn given<'a>(args: &'a Args, key: &str) -> Option<&'a Value> {
    args.get(key).filter(|value| !value.is_null())
}

fn string(args: &Args, key: &str) -> Result<Option<String>, String> {
    let Some(value) = given(args, key) else {
        return Ok(None);
    };
    match value.as_str() {
        Some(text) if !text.trim().is_empty() => Ok(Some(text.into())),
        Some(_) => Err(format!("'{key}' must not be empty.")),
        None => Err(format!("'{key}' must be a string.")),
    }
}

fn absolute_path(args: &Args, key: &str) -> Result<Option<PathBuf>, String> {
    let Some(text) = string(args, key)? else {
        return Ok(None);
    };
    let path = PathBuf::from(text.trim());
    if !path.is_absolute() {
        return Err(format!("'{key}' must be an absolute path."));
    }
    Ok(Some(path))
}

fn flag(args: &Args, key: &str) -> Result<bool, String> {
    given(args, key).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be true or false."))
    })
}

fn integer(args: &Args, key: &str, min: u64, max: u64) -> Result<Option<u64>, String> {
    let Some(value) = given(args, key) else {
        return Ok(None);
    };
    match value.as_u64().filter(|n| (min..=max).contains(n)) {
        Some(n) => Ok(Some(n)),
        None if max == u64::MAX => Err(format!("'{key}' must be a whole number from {min}.")),
        None => Err(format!(
            "'{key}' must be a whole number from {min} to {max}."
        )),
    }
}

fn unix_seconds(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests;
