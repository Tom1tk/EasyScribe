//! MCP over stdio: one JSON-RPC message per line, hand-written so the app
//! needs no network or async crates. Only MCP messages go to stdout; the log
//! goes to the log file.

use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use std::thread::{self, Scope};

use serde_json::{Map, Value, json};

use super::tools;
use super::{Context, Prepared, add, lock};

/// Protocol versions with the `initialize` handshake, newest first.
const SUPPORTED_VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// The first version with `structuredContent` in tool results.
const STRUCTURED_SINCE: &str = "2025-06-18";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

const INSTRUCTIONS: &str = "EasyScribe transcribes audio and video files on this computer, offline. Call get_status first: if agent_access is false, ask the user to turn it on in EasyScribe's Settings. Then call transcribe_file with an absolute path and follow the job with get_job (use wait_seconds). Jobs run one at a time.";

type Prepare = Box<dyn FnOnce() -> Result<Prepared, String> + Send>;

/// Serve MCP on `reader`/`writer` until the reader ends. `prepare` runs on a
/// background thread, so the handshake is answered at once.
pub fn serve<R, W>(reader: R, writer: W, prepare: Prepare)
where
    R: BufRead,
    W: Write + Send + 'static,
{
    let server = Server {
        context: Context::preparing(),
        out: Mutex::new(Box::new(writer)),
        version: Mutex::new(SUPPORTED_VERSIONS[0]),
    };
    // Not a scoped thread: a disconnect must not wait for the first unpack.
    let context = server.context.clone();
    let spawned = thread::Builder::new()
        .name("AgentPrepare".into())
        .spawn(move || context.finish(prepare()));
    if let Err(error) = spawned {
        server
            .context
            .finish(Err(format!("could not start: {error}")));
    }
    // Leaving the scope waits for the calls, so each still gets its answer.
    thread::scope(|calls| {
        for line in reader.lines() {
            let Ok(line) = line else { break };
            if !line.trim().is_empty() {
                server.handle_line(calls, &line);
            }
        }
        log::info!("Agent disconnected; stopping the agent server");
        server.context.shutdown();
    });
}

struct Server {
    context: Arc<Context>,
    out: Mutex<Box<dyn Write + Send>>,
    version: Mutex<&'static str>,
}

impl Server {
    /// Handle one message. A tool call runs on its own thread in `calls`.
    fn handle_line<'scope>(&'scope self, calls: &'scope Scope<'scope, '_>, line: &str) {
        let Ok(message) = serde_json::from_str::<Value>(line) else {
            log::warn!("Agent sent a message that is not JSON");
            return self.error(Value::Null, PARSE_ERROR, "Parse error");
        };
        let Some(object) = message.as_object() else {
            return self.error(
                Value::Null,
                INVALID_REQUEST,
                "Expected one JSON-RPC object per line",
            );
        };
        let id = object.get("id").cloned();
        let Some(method) = object.get("method").and_then(Value::as_str) else {
            if object.contains_key("method") {
                self.error(
                    id.unwrap_or(Value::Null),
                    INVALID_REQUEST,
                    "Invalid request",
                );
            }
            // Otherwise a response to a request we never send: ignore it.
            return;
        };
        let params = object.get("params").cloned().unwrap_or(Value::Null);
        let Some(id) = id else {
            return self.notification(method, &params);
        };
        match method {
            "initialize" => self.initialize(id, &params),
            "ping" => self.result(id, json!({})),
            "tools/list" => self.result(id, json!({"tools": tools::definitions()})),
            "tools/call" => self.tools_call(calls, id, &params),
            _ => self.error(id, METHOD_NOT_FOUND, &format!("Method not found: {method}")),
        }
    }

    fn notification(&self, method: &str, params: &Value) {
        match method {
            "notifications/initialized" => log::info!("Agent connected"),
            // A cancelled request still gets its answer; to stop a
            // transcription the agent calls cancel_job.
            "notifications/cancelled" => {
                log::info!("Agent cancelled request {}", params["requestId"]);
            }
            _ => {}
        }
    }

    fn initialize(&self, id: Value, params: &Value) {
        let asked = params["protocolVersion"].as_str().unwrap_or_default();
        let version = SUPPORTED_VERSIONS
            .into_iter()
            .find(|version| *version == asked)
            .unwrap_or(SUPPORTED_VERSIONS[0]);
        *lock(&self.version) = version;
        let client = params
            .pointer("/clientInfo/name")
            .and_then(Value::as_str)
            .unwrap_or("an unnamed app");
        log::info!("Agent handshake from {client} (protocol {version})");
        self.result(
            id,
            json!({
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": false}},
                "serverInfo": {
                    "name": "easyscribe",
                    "title": "EasyScribe",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "instructions": INSTRUCTIONS,
            }),
        );
    }

    fn tools_call<'scope>(
        &'scope self,
        calls: &'scope Scope<'scope, '_>,
        id: Value,
        params: &Value,
    ) {
        let Some(name) = params["name"].as_str().map(str::to_string) else {
            return self.error(id, INVALID_PARAMS, "tools/call needs a tool 'name'");
        };
        let arguments = &params["arguments"];
        let args = if arguments.is_null() {
            Some(Map::new())
        } else {
            arguments.as_object().cloned()
        };
        let Some(args) = args else {
            return self.error(id, INVALID_PARAMS, "'arguments' must be an object");
        };
        let token = params
            .pointer("/_meta/progressToken")
            .filter(|token| token.is_string() || token.is_number())
            .cloned();
        let reply_id = id.clone();
        let spawned = thread::Builder::new()
            .name("AgentCall".into())
            .spawn_scoped(calls, move || {
                // A panic in one call must not make the scope panic, which
                // would change how the server ends.
                let call = AssertUnwindSafe(|| self.run_tool(reply_id, &name, &args, token));
                drop(catch_unwind(call));
            });
        if let Err(error) = spawned {
            self.result(id, error_result(&format!("EasyScribe is busy: {error}")));
        }
    }

    fn run_tool(&self, id: Value, name: &str, args: &Map<String, Value>, token: Option<Value>) {
        log::info!("Agent called {name}");
        let mut progress = ProgressSender {
            server: self,
            token,
            count: 0,
            last: String::new(),
        };
        let outcome = tools::call(&self.context, name, args, &mut |fraction, status| {
            progress.send(fraction, status);
        });
        match outcome {
            Some(Ok(value)) => {
                let text = serde_json::to_string_pretty(&value).unwrap_or_default();
                let mut result = json!({
                    "content": [{"type": "text", "text": text}],
                    "isError": false,
                });
                if *lock(&self.version) >= STRUCTURED_SINCE {
                    add(&mut result, "structuredContent", value);
                }
                self.result(id, result);
            }
            Some(Err(message)) => {
                log::info!("Agent call {name} returned an error");
                self.result(id, error_result(&message));
            }
            None => self.error(id, INVALID_PARAMS, &format!("Unknown tool: {name}")),
        }
    }

    fn result(&self, id: Value, result: Value) {
        self.send(&json!({"jsonrpc": "2.0", "id": id, "result": result}));
    }

    fn error(&self, id: Value, code: i64, message: &str) {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": code, "message": message},
        }));
    }

    /// Write one message on its own line. Compact JSON has no raw newlines.
    fn send(&self, message: &Value) {
        let Ok(mut line) = serde_json::to_string(message) else {
            return;
        };
        line.push('\n');
        let mut out = lock(&self.out);
        if out
            .write_all(line.as_bytes())
            .and_then(|()| out.flush())
            .is_err()
        {
            log::warn!("Could not write to the agent; it may have disconnected");
        }
    }
}

fn error_result(message: &str) -> Value {
    json!({"content": [{"type": "text", "text": message}], "isError": true})
}

/// Sends `notifications/progress` while `get_job` waits, when the agent gave
/// a progress token. Job progress restarts at each step, but MCP progress
/// must always rise, so `progress` counts updates and `message` holds the
/// step and its percentage.
struct ProgressSender<'a> {
    server: &'a Server,
    token: Option<Value>,
    count: u64,
    last: String,
}

impl ProgressSender<'_> {
    fn send(&mut self, fraction: f64, status: &str) {
        let Some(token) = &self.token else {
            return;
        };
        let message = format!("{status} ({:.0}%)", fraction * 100.0);
        if self.last == message {
            return;
        }
        self.count += 1;
        self.server.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {
                "progressToken": token,
                "progress": self.count,
                "message": message,
            },
        }));
        self.last = message;
    }
}

#[cfg(test)]
mod tests {
    use super::super::jobs::tests::fake_pipeline;
    use super::*;
    use crate::Paths;
    use crate::settings::Settings;
    use std::collections::VecDeque;
    use std::io::BufReader;

    /// A writer the test can read back.
    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);

    impl Write for Captured {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            lock(&self.0).extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Hands over one line per read, once the line before it has its answer,
    /// the way an agent waits before its next call.
    struct SlowLines {
        lines: VecDeque<Vec<u8>>,
        out: Captured,
        waiting_for: Option<i64>,
    }

    impl SlowLines {
        fn answered(&self, id: i64) -> bool {
            String::from_utf8_lossy(&lock(&self.out.0))
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .any(|message| message["id"] == id)
        }
    }

    impl std::io::Read for SlowLines {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while let Some(id) = self.waiting_for
                && !self.answered(id)
            {
                assert!(std::time::Instant::now() < deadline, "no answer to {id}");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let Some(line) = self.lines.pop_front() else {
                return Ok(0);
            };
            self.waiting_for = serde_json::from_slice::<Value>(&line)
                .ok()
                .and_then(|message| message["id"].as_i64());
            assert!(line.len() <= buf.len());
            buf[..line.len()].copy_from_slice(&line);
            Ok(line.len())
        }
    }

    fn session(lines: &[Value], raw: &[&str]) -> (Vec<Value>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let mut paths = Paths::at(dir.path().to_path_buf()).unwrap();
        paths.default_recordings_dir = dir.path().join("Recordings");
        Settings::load(&paths.settings_file)
            .save_agent_access(true)
            .unwrap();
        std::fs::write(dir.path().join("talk.wav"), b"RIFF").unwrap();
        let mut input: VecDeque<Vec<u8>> = raw
            .iter()
            .map(|line| format!("{line}\n").into_bytes())
            .collect();
        for line in lines {
            let text = serde_json::to_string(line).unwrap().replace(
                "ROOT",
                &dir.path().display().to_string().replace('\\', "\\\\"),
            );
            input.push_back(format!("{text}\n").into_bytes());
        }
        let out = Captured::default();
        let prepared = Prepared {
            paths,
            problem: None,
            pipeline: fake_pipeline(None, false),
            workspace: None,
        };
        serve(
            BufReader::new(SlowLines {
                lines: input,
                out: out.clone(),
                waiting_for: None,
            }),
            out.clone(),
            Box::new(move || Ok(prepared)),
        );
        let text = String::from_utf8(lock(&out.0).clone()).unwrap();
        let messages = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("every line is one JSON message"))
            .collect();
        (messages, dir)
    }

    fn reply(messages: &[Value], id: i64) -> &Value {
        messages
            .iter()
            .find(|message| message["id"] == id)
            .unwrap_or_else(|| panic!("no reply to {id}: {messages:?}"))
    }

    #[test]
    fn a_disconnect_does_not_wait_for_preparation() {
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let started = std::time::Instant::now();
        serve(
            std::io::empty(),
            std::io::sink(),
            Box::new(move || {
                let _ = blocked.recv_timeout(std::time::Duration::from_secs(20));
                Err("released".into())
            }),
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        drop(release);
    }

    #[test]
    fn handshake_list_and_ping() {
        let (messages, _dir) = session(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test"}}}),
                json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
                json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}),
            ],
            &[],
        );
        let init = &reply(&messages, 1)["result"];
        assert_eq!(init["protocolVersion"], "2025-06-18");
        assert_eq!(init["serverInfo"]["name"], "easyscribe");
        assert_eq!(init["capabilities"]["tools"]["listChanged"], false);
        assert_eq!(
            reply(&messages, 2)["result"]["tools"]
                .as_array()
                .unwrap()
                .len(),
            9
        );
        assert_eq!(reply(&messages, 3)["result"], json!({}));
        assert_eq!(reply(&messages, 4)["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(messages.len(), 4, "notifications get no reply");
    }

    #[test]
    fn unknown_versions_get_the_newest_supported_one() {
        let (messages, _dir) = session(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}),
            ],
            &[],
        );
        assert_eq!(
            reply(&messages, 1)["result"]["protocolVersion"],
            "2025-11-25"
        );
    }

    #[test]
    fn bad_messages_get_json_rpc_errors() {
        let (messages, _dir) = session(
            &[
                json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope"}}),
                json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {}}),
                json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_status", "arguments": [1]}}),
            ],
            &["{not json", "[1, 2]"],
        );
        assert_eq!(messages[0]["error"]["code"], PARSE_ERROR);
        assert_eq!(messages[0]["id"], Value::Null);
        assert_eq!(messages[1]["error"]["code"], INVALID_REQUEST);
        for id in [5, 6, 7] {
            assert_eq!(
                reply(&messages, id)["error"]["code"],
                INVALID_PARAMS,
                "{id}"
            );
        }
    }

    #[test]
    fn transcribes_over_the_protocol_with_progress() {
        let (messages, dir) = session(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
                json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "transcribe_file", "arguments": {"path": "ROOT/talk.wav"}}}),
                json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_job", "arguments": {"job_id": "job-1", "wait_seconds": 10}, "_meta": {"progressToken": "p1"}}}),
                json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "transcribe_file", "arguments": {"path": "ROOT/missing.wav"}}}),
            ],
            &[],
        );
        let queued = &reply(&messages, 2)["result"];
        assert_eq!(queued["isError"], false);
        assert_eq!(queued["structuredContent"]["job_id"], "job-1");
        let text: Value =
            serde_json::from_str(queued["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text["job_id"], "job-1");

        let done = &reply(&messages, 3)["result"]["structuredContent"];
        assert_eq!(done["state"], "done");
        assert_eq!(done["transcript"], "hello");
        assert!(dir.path().join("talk.txt").is_file());

        let progress: Vec<&Value> = messages
            .iter()
            .filter(|m| m["method"] == "notifications/progress")
            .collect();
        assert!(!progress.is_empty());
        let counts: Vec<u64> = progress
            .iter()
            .map(|m| {
                assert_eq!(m["params"]["progressToken"], "p1");
                m["params"]["progress"].as_u64().unwrap()
            })
            .collect();
        assert!(
            counts.windows(2).all(|pair| pair[0] < pair[1]),
            "{counts:?}"
        );

        let missing = &reply(&messages, 4)["result"];
        assert_eq!(missing["isError"], true);
        assert!(missing.get("structuredContent").is_none());
    }

    #[test]
    fn old_versions_get_no_structured_content() {
        let (messages, _dir) = session(
            &[
                json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
                json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_jobs"}}),
            ],
            &[],
        );
        let result = &reply(&messages, 2)["result"];
        assert_eq!(result["isError"], false, "{result}");
        assert!(result.get("structuredContent").is_none());
    }
}
