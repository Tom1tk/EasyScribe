//! Every helper program is started and watched here: without a console window,
//! ended with the app, and killed on Stop or when its caller gives up.

use std::io::{BufReader, Read};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use crate::{CancelToken, Result};

const TICK: Duration = Duration::from_millis(100);

/// One line the child printed. Blank lines are left out.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Line {
    Out(String),
    Err(String),
}

pub(crate) fn command(program: &Path) -> Command {
    let mut command = Command::new(program);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// Wait for the child to exit. `watch` gets each line, and `None` about every
/// 100 ms in between. Stop, or an error from `watch`, kills the child.
pub(crate) fn wait(
    mut child: Child,
    cancel: &CancelToken,
    watch: impl FnMut(Option<Line>) -> Result<()>,
) -> Result<ExitStatus> {
    #[cfg(windows)]
    crate::win_job::assign(&child);
    let result = follow(&mut child, cancel, watch);
    if result.is_err() {
        kill_and_reap(&mut child);
    }
    result
}

fn follow(
    child: &mut Child,
    cancel: &CancelToken,
    mut watch: impl FnMut(Option<Line>) -> Result<()>,
) -> Result<ExitStatus> {
    let (tx, rx) = channel();
    if let Some(pipe) = child.stdout.take() {
        read_lines(pipe, Line::Out, tx.clone())?;
    }
    if let Some(pipe) = child.stderr.take() {
        read_lines(pipe, Line::Err, tx.clone())?;
    }
    drop(tx);
    loop {
        cancel.check()?;
        match rx.recv_timeout(TICK) {
            Ok(line) => watch(Some(line))?,
            Err(RecvTimeoutError::Timeout) => watch(None)?,
            // Both pipes are closed, so every line has been seen.
            Err(RecvTimeoutError::Disconnected) => {
                if let Some(status) = child.try_wait()? {
                    return Ok(status);
                }
                watch(None)?;
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

/// ffmpeg ends its progress updates with `\r`, so that ends a line too.
fn read_lines(
    pipe: impl Read + Send + 'static,
    wrap: fn(String) -> Line,
    lines: Sender<Line>,
) -> Result<()> {
    std::thread::Builder::new()
        .name("ChildOutput".into())
        .spawn(move || {
            let mut buffer = Vec::new();
            let send = |buffer: &mut Vec<u8>| {
                let text = String::from_utf8_lossy(buffer).trim_end().to_owned();
                buffer.clear();
                text.is_empty() || lines.send(wrap(text)).is_ok()
            };
            for byte in BufReader::new(pipe).bytes() {
                match byte {
                    Ok(b'\n' | b'\r') => {
                        if !send(&mut buffer) {
                            return;
                        }
                    }
                    Ok(byte) => buffer.push(byte),
                    Err(error) => {
                        log::warn!("Could not read a helper program's output: {error}");
                        break;
                    }
                }
            }
            send(&mut buffer);
        })?;
    Ok(())
}

/// The wait is bounded: a driver stuck in the kernel can make `wait()` hang for ever.
fn kill_and_reap(child: &mut Child) {
    if let Err(error) = child.kill() {
        log::warn!("Could not stop a helper program: {error}");
    }
    let started = Instant::now();
    while matches!(child.try_wait(), Ok(None)) && started.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    fn shell(script: &str) -> Child {
        let mut command = if cfg!(windows) {
            let mut command = command(Path::new("cmd"));
            command.arg("/C");
            command
        } else {
            let mut command = command(Path::new("sh"));
            command.arg("-c");
            command
        };
        command.arg(script).spawn().unwrap()
    }

    fn lines_of(bytes: &'static [u8]) -> Vec<Line> {
        let (tx, rx) = channel();
        read_lines(bytes, Line::Out, tx).unwrap();
        rx.iter().collect()
    }

    #[test]
    fn lines_end_at_either_mark_and_bad_text_is_kept() {
        let lines = lines_of(b"one\r\ntwo\rthr\xffee\n\nlast");
        let expected = ["one", "two", "thr\u{fffd}ee", "last"];
        assert_eq!(lines, expected.map(|line| Line::Out(line.into())));
    }

    #[test]
    fn both_pipes_and_the_exit_code_arrive() {
        let mut seen = Vec::new();
        let status = wait(
            shell("echo out&& echo err>&2&& exit 3"),
            &CancelToken::new(),
            |line| {
                seen.extend(line);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(status.code(), Some(3));
        assert!(seen.contains(&Line::Out("out".into())));
        assert!(seen.contains(&Line::Err("err".into())));
    }

    #[test]
    fn stop_and_a_caller_giving_up_end_the_child() {
        let sleep = if cfg!(windows) {
            "ping -n 30 127.0.0.1 >nul"
        } else {
            "exec sleep 30"
        };
        let started = Instant::now();
        let cancel = CancelToken::new();
        cancel.cancel();
        let stopped = wait(shell(sleep), &cancel, |_| Ok(()));
        assert!(matches!(stopped, Err(Error::Cancelled)));
        let gave_up = wait(shell(sleep), &CancelToken::new(), |_| {
            Err(Error::Transcription("too slow".into()))
        });
        assert!(matches!(gave_up, Err(Error::Transcription(_))));
        assert!(started.elapsed() < Duration::from_secs(10));
    }
}
