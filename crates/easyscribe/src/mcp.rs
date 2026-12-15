//! `EasyScribe.exe --mcp`: the agent server, with no window.
//!
//! An AI app starts this process and talks MCP over stdin/stdout (see
//! `docs/rewrite/AGENT_API.md`). It shares the install, settings and logs
//! with the window, keeps its temporary files in its own folder, and never
//! shows a dialog: problems are reported to the agent instead.

use std::io::{BufReader, stdin, stdout};
use std::sync::Arc;

use easyscribe_core::agent::{self, MediaPipeline, Prepared, Workspace};
use easyscribe_core::{Paths, logger, payload};

use crate::{app, platform};

/// True when the command line asks for the agent server.
pub fn requested() -> bool {
    std::env::args_os().skip(1).any(|arg| arg == "--mcp")
}

/// Run the server until the agent disconnects. Returns the exit code.
pub fn run() -> i32 {
    // Never mirror the log to stdout: stdout carries only MCP messages.
    let logs_dir = payload::data_root_before_prepare().join("logs");
    if let Err(error) = logger::setup_file_only(&logs_dir) {
        eprintln!("EasyScribe: could not start file logging: {error}");
    }
    log::info!(
        "EasyScribe {} agent server starting",
        env!("CARGO_PKG_VERSION")
    );
    agent::serve(BufReader::new(stdin().lock()), stdout(), Box::new(prepare));
    log::info!("Agent server stopped");
    0
}

/// Make the program files ready, as the window does, without any dialogs.
fn prepare() -> Result<Prepared, String> {
    let mut paths = Paths::discover().map_err(|error| error.to_string())?;
    let workspace = Workspace::create(&paths.data_dir.join("temp"))
        .map_err(|error| format!("could not create a temporary folder: {error}"))?;
    paths.temp_dir = workspace.dir().to_path_buf();
    let problem = app::startup_error(&paths).or_else(platform::processor_problem);
    if let Some(problem) = &problem {
        log::warn!("Agent server cannot transcribe: {problem}");
    }
    log::info!("Agent server ready");
    Ok(Prepared {
        pipeline: Arc::new(MediaPipeline::new(paths.clone())),
        paths,
        problem,
        workspace: Some(workspace),
    })
}
