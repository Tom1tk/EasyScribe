# Agent API (MCP) — specification

Status: implemented on `rune-rewrite` (4.0.3). This file describes what was built.

## Goal

Let AI agents on the same computer use EasyScribe the way a person does:
transcribe any audio or video file, choose the same options, follow progress,
and read the same activity lines and technical logs. The user turns this on or
off in a new **Settings** window, which replaces the **Privacy** button and
also holds the privacy information.

## Non-goals

- No network. No HTTP server, not even on loopback (Rule 13; `hyper` and
  friends are in `FORBIDDEN_RUNTIME_CRATES`). Agents talk to EasyScribe over
  stdin/stdout only.
- No microphone tools. An agent cannot record. Recording stays a human action.
- No new settings that humans do not have.

## Transport

`EasyScribe.exe --mcp` runs a Model Context Protocol server over stdio:

- One JSON-RPC 2.0 message per line, UTF-8, no embedded newlines. Flush
  after every message.
- stdout carries protocol messages only. Nothing else may print there: the
  file logger's stdout mirror (non-Windows builds) is switched off in this
  mode. ffmpeg, whisper-cli and the diarize worker already have their stdout
  piped or nulled.
- stderr may carry short diagnostics.
- The process ends when stdin closes. Queued jobs are cancelled, and the
  running job is stopped through its `CancelToken`. Calls that were already
  received still get their answers first. A job submitted after shutdown has
  begun is recorded as cancelled, not queued.

Protocol versions: `initialize` is answered at once, before any slow work.
The server echoes the client's `protocolVersion` when it is one of
`2025-11-25`, `2025-06-18`, `2025-03-26` or `2024-11-05`, and otherwise
answers `2025-11-25`. The stateless `2026-07-28` revision (no handshake,
`server/discover`) is a follow-up, once it can be tested against a real client.

Methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`,
`tools/call`. `notifications/cancelled` is accepted and ignored (allowed by the
spec; every call returns within about 50 s). An unknown method gets -32601. A
malformed message gets -32700 or -32600. A tool's own failure is a normal
result with `isError: true` and a plain-English message. `structuredContent`
carries the same object as the text block, for clients on 2025-06-18 or
later.

`get_job` sends `notifications/progress` while it waits, when the call has
`_meta.progressToken`. A job's own progress starts again at each step
(extract, transcribe, find speakers), but MCP progress must always rise. So
`progress` counts the updates sent (1, 2, 3, …), there is no `total`, and
`message` holds the job's status and percentage. The job's real 0–1 progress
is in `get_job`'s result.

## Process model, alongside the GUI

The agent server is a separate process. It may run while the GUI is open.

| Concern | Decision |
|---|---|
| Entry point | `--mcp` is checked in `main()` right after `worker_mode()`, before the single-instance lock, the splash, crash recovery and every dialog |
| Runtime files | `Paths::discover()` starts on a background thread as soon as the server starts, so `initialize` is never delayed. On a first start it unpacks the runtime under the existing `CacheLock`, so it is safe beside the GUI. Until it is done, `get_status` returns `ready: false` with a "still getting ready" `message`, and the other tools return that message as `isError` |
| Temporary audio | Own folder `temp/agent-<pid>/` holding a locked `.lock` file. The GUI's `clean_temp_files` does not recurse, so the two never delete each other's files. At start the server removes `agent-*` folders whose lock is free (left by a crash). It removes its own when it stops, after the last job has let go of it |
| Startup checks | The same ffmpeg and model checks as `app::startup_error`, plus the CPU check. A failure is reported by `get_status` and by each job. No dialogs |
| Logging | File log in the same `logs/` folder (the newest 10 are kept, shared with the GUI). It records file names, options and progress, never transcript text |
| Jobs | One job runs at a time, the rest wait in order (the GPU is shared). A GUI transcription may run at the same time; both are then slower |
| Speaker names | No naming panel. Speakers are written as `Speaker 1`, `Speaker 2`, …, exactly as when a person skips naming |

## Access gate

- New setting `agent_access_enabled` (bool) in `settings.json`, read and
  saved through `Settings`, like the other keys. The default is **off**.
- Each `tools/call` reads `settings.json` again, so the GUI switch works at
  once, with no restart.
- When access is off, every tool except `get_status` returns `isError` with:
  "Agent access is turned off. Ask the user to open EasyScribe, select
  Settings, and turn on 'Let AI agents use EasyScribe'."
- Turning access off cancels queued jobs when they come up. A running job
  finishes.
- Agents cannot change this setting: `update_settings` accepts a whitelist
  of keys that does not include it. The switch records the user's consent. It
  is not a security boundary, because an agent with shell access could edit
  the file.

## Tools

All paths are absolute. Text lines are the same lines a person sees under
**Show details**.

| Tool | Input | Result |
|---|---|---|
| `get_status` (read-only) | – | `version`, `agent_access` (bool), `ready`, `problem` (or null), `engine` (`whisper.cpp (<label>)` with the same label the GUI logs, or `sherpa-onnx (CPU)` when whisper-cli is not bundled), `speakers_available`, `supported_extensions`, `recordings_folder`, `logs_folder`, `jobs` (`running`, `queued`), and `message` when access is off or the server is still getting ready. There is no `gpu` field: the device whisper.cpp really uses is only known once it runs, and it is in the job's log lines |
| `transcribe_file` | `path` (required, absolute, any file the user can read), `timestamps` (bool, default false), `find_speakers` (bool, default false), `output_folder` (optional; default is next to the source file) | the job, as in `get_job` (`job_id`, `state: "queued"`, `output` = the planned transcript path), plus `next_step` telling the agent to call `get_job` |
| `get_job` (read-only) | `job_id`, `wait_seconds` (0–50, default 0; returns as soon as the job ends), `log_from` (default 0) | `state` (`queued`, `running`, `done`, `failed`, `cancelled`), `status`, `detail`, `progress` (0–1), `input`, `output`, `options`, `log` (lines from `log_from`), `next_log_from`, `error`, `took_seconds`, and `transcript` (the file's text) when `done` |
| `cancel_job` | `job_id` | the job, in the same form as `get_job` |
| `list_jobs` (read-only) | – | every job of this server session, without logs and transcript text |
| `get_settings` (read-only) | – | `agent_access`, `recordings_folder`, `default_recordings_folder`, `defaults` (`timestamps: false`, `find_speakers: false`, `output_folder: null`, which means next to the source file) |
| `update_settings` | `recordings_folder` (string, or null for the default) | the new settings, plus a `note` that an open EasyScribe window uses the new folder after it is restarted. Only this key is accepted, and the folder must exist |
| `list_recordings` (read-only) | `limit` (default 50, max 500) | `folder`, `total` (all media files there), and `recordings`, newest first: `name`, `path`, `size_bytes`, `modified` (Unix seconds), and `transcripts` (matching `<stem>*.txt`) |
| `read_log` (read-only) | `file` (a log file name; default is the newest), `tail_lines` (default 200, max 2000) | `files` (the names, newest first), `file`, `total_lines`, `lines` (the last `tail_lines`). Only `EasyScribe_*.log` names in the logs folder are allowed, so there is no path traversal |

Option parity with the GUI's **Transcribe files** card:

- `timestamps` is **Add timestamps**.
- `find_speakers` is **Find speakers**. It is refused with `isError` when the
  speaker models are missing, just as the GUI disables the checkbox.
- `output_folder` is **Save transcripts to**.

The output name follows the same rules as the GUI: `outputs::transcript_output`,
then `unique_output_path`. A transcript is never overwritten.

Checks on `transcribe_file`:

- The path must be a file.
- Its extension must pass `outputs::is_supported_media`.
- The output folder, if given, must exist.

## Settings window (GUI)

- The utility row's **Privacy** button becomes **Settings**: the same
  `Subtle` kind and 30 px height, width 84, key `open-settings`.
- The card has the privacy card's exact style:
  - width 620, `RADIUS_LG`, `t.bg` fill, a border, the same shadow
  - padding 24, top and bottom 22, gap 14
  - the scrim closes it, Escape closes it
- Keys: `settings-scrim`, `settings-card`, `close-settings`.
- The title is **Settings**, in the current title style (renamed from
  `PRIVACY_TITLE` to `DIALOG_TITLE`).
- Under the title is a two-part switch, styled exactly like the Files/Record
  switch but teal for both parts:
  - **AI agents** (key `settings-tab-agents`), shown first by default
  - **Privacy** (key `settings-tab-privacy`)
  - When the window is too short for a tab (the Privacy tab at the 600 px
    minimum height), the tab's content scrolls (key `settings-body`). The
    title, the switch and the buttons stay in view.

**AI agents** tab:

1. A checkbox (teal), followed by **Let AI agents use EasyScribe** (`STRONG`).
   Pressing the text toggles it too. Key `agent-access-checkbox`.
2. Muted body: "AI apps on this computer, such as Claude, can then transcribe
   audio and video files, choose the same options you can, and read the
   technical logs. They connect to EasyScribe directly on this computer.
   Nothing goes online."
3. A state box:
   - on: `green_soft` fill, `green_ink` text, "Agent access is on."
   - off: `surface_alt` fill, muted text, "Agent access is off. Agents that
     connect are asked to check with you first."
4. **Connect an AI app** (`STRONG`), followed by a muted line: "Add
   EasyScribe as an MCP server in your AI app, with this command:"
5. A box (surface fill, border, `RADIUS_MD`, padding 12) holding the command
   in `MONO`: `"<agent copy>" --mcp`. It is selectable. Below it, muted
   `SMALL` text: "This path stays the same when you update or move
   EasyScribe." Without an agent copy (a development build, or a copy that
   could not be made) the box names this exe instead, and the text reads
   "If you move EasyScribe, update the path in your AI app."

   The agent copy is `%LOCALAPPDATA%\EasyScribe\agent\EasyScribe.exe` (or
   `agent\` in the portable data folder): the exe's program code without the
   payload, about 40 MB, and a `runtime.json` naming the runtime to use
   (`easyscribe-core/src/agent_copy.rs`). The downloaded exe has the version
   in its name, so its path changes with every update. With agent access on,
   each launch refreshes the copy, and turning access on makes it. A copy an
   AI app is still running is renamed aside, not overwritten. The copy finds
   its data root from its own folder; if the runtime it names has been
   removed, the agent is told to open EasyScribe once.
6. Buttons, right-aligned, below the scrolling content:
   - **Copy setup** (`Secondary`, 150×36). It copies the JSON config block
     (`mcpServers.easyscribe.command` / `args`) through `Tx::copy` and shows
     **Copied** until the tab or the window changes.
   - **Close** (`Teal`, 100×36).

If saving fails, the checkbox keeps its old value, and a crimson `SMALL` line
says "Could not save this setting: <error>".

**Privacy** tab:

- The current privacy content, unchanged except that the title "Your privacy"
  becomes the tab: the green notice, "Where your data is saved" with its rows,
  and the "To remove everything…" line.
- Buttons: **Open logs folder** and **Close**, as today.
- One new row in the data table:
  - **AI agents**: "Only when you turn on agent access. Agents get transcripts
    on this computer, through EasyScribe's own connection. Nothing goes
    online."

State and renames:

- `privacy_open` becomes `settings_open`, plus `settings_tab` and
  `settings_copied` / `settings_note`.
- The Escape handling and its test, the `rename_caret` guard, and the
  scenes are updated to match. The `privacy` scene becomes `settings-agents`
  and `settings-privacy`.

## Code layout

- `easyscribe-core/src/agent/`, which is UI-free and testable headlessly:
  - `protocol.rs`: framing, handshake, dispatch, over a generic `BufRead`
    and `Write`
  - `tools.rs`: schemas and handlers
  - `jobs.rs`: the queue, the worker thread and an in-memory `JobReporter`.
    The pipeline sits behind a trait, so tests run without models.
  - `workspace.rs`: the per-process temp folder and stale cleanup
- `easyscribe-core/src/transcriber.rs`: `transcribe_media()` runs
  extract → transcribe → remove the temp file. The agent uses it.
  `workers.rs` stays as it is, to keep the GUI's per-file error states
  unchanged.
- `easyscribe-core/src/settings.rs`: `load_agent_access` / `save_agent_access`.
- `easyscribe-core/src/logger.rs`: a quiet setup with no stdout mirror.
- `easyscribe/src/main.rs`: the `--mcp` branch.
- `easyscribe/src/settings_view.rs` (new): the Settings window. The privacy
  overlay moves out of `views.rs`, which is already over 2000 lines.

## Tests

- **Protocol, in memory:**
  - version negotiation (echo or fallback)
  - `tools/list` names and schemas
  - `ping`
  - -32601 and -32700
  - with access off, `get_status` works and the other tools are refused
  - the `update_settings` whitelist
  - an unknown `job_id`
- **Jobs, with a fake pipeline:**
  - queued, then running, then done or failed
  - FIFO order
  - cancelling a queued job and a running job
  - `wait_seconds` returns early when the job ends
  - `log_from` paging
- **Workspace:** a stale folder is removed, a locked one is kept.
- **Settings:** `agent_access` defaults to off, survives a save of another
  key, and round-trips.
- **GUI:**
  - Escape closes Settings
  - the access toggle saves to `settings.json`
  - the snapshot scenes for both tabs, at 900×600
- **Offline:** the existing guard test still passes, and no new crates are
  added.
- **End to end** (done by hand with a small script, not in CI): a script drives
  `EasyScribe.exe --mcp` over pipes:
  1. initialize
  2. `get_status`
  3. a refusal while access is off
  4. turn access on in `settings.json`
  5. `transcribe_file` on a copy of `assets/selftest_speech.wav`
  6. poll `get_job` until done
  7. `read_log`

  Also: a GUI launch while the server is running keeps both working.

## Known limitations

- Jobs belong to one server session. When the agent disconnects, its queued
  and running jobs stop and `list_jobs` forgets them. A finished transcript
  stays on disk.
- `cancel_job` on a running job stops it at the next check, which can take a
  few seconds inside ffmpeg or whisper-cli.
- The Settings switch records consent; it is not a security boundary (see
  Access gate).
- The command shown in Settings names the exe's current path. If the user
  moves EasyScribe, the AI app's setup must be updated by hand.
- The stateless MCP revision (`2026-07-28`) is not supported yet.
