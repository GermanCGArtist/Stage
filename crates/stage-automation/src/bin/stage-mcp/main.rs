//! `stage-mcp`: connects MCP clients such as Claude Code, and the Python SDK, to Stage.
//!
//! Talks over standard input and output. Without arguments it uses the open editor.

mod mcp;
mod tools;

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use crossbeam_channel::{RecvTimeoutError, unbounded};
use serde_json::{Value, json};
use stage_automation::client::Session;
use stage_automation::protocol::{Code, Failure, Outcome, Request, Response};
use stage_automation::server::sessions_folder;

const HELP: &str = "\
Connects MCP clients and scripts to Stage over standard input and output.

Usage: stage-mcp [--project FILE | --editor PID] [--rpc]

  --project FILE  Work on a project file without the editor
  --editor PID    Use this editor when several are open
  --rpc           Plain requests, one JSON object per line, instead of MCP
  --help          Show this text

Without --project it uses the open editor. Allow that in Stage under Preferences, or start Stage
with --automation.
Exports of a --project session stop when this program ends. They can be restarted.";

#[derive(Default)]
struct Args {
    project: Option<PathBuf>,
    editor: Option<u32>,
    rpc: bool,
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Option<Args>, String> {
    let mut parsed = Args::default();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--project" => parsed.project = Some(value()?.into()),
            "--editor" => {
                let pid = value()?;
                parsed.editor = Some(pid.parse().map_err(|_| format!("{pid} is not a pid"))?);
            }
            "--rpc" => parsed.rpc = true,
            "--help" | "-h" => return Ok(None),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if parsed.project.is_some() && parsed.editor.is_some() {
        return Err("choose either --project or --editor".into());
    }
    Ok(Some(parsed))
}

fn main() -> ExitCode {
    // Standard output belongs to the protocol.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        tracing_subscriber::EnvFilter::new("warn,wgpu_hal=off,wgpu_core=error")
    });
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("{error}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let Some(folder) = sessions_folder() else {
        eprintln!("There is no folder for Stage settings. Set STAGE_CONFIG_DIR.");
        return ExitCode::FAILURE;
    };
    let mut session = Session::new(folder);
    let started = match (&args.project, args.editor) {
        (Some(path), _) => session.open(path).map(|_| ()),
        (None, Some(pid)) => session
            .call("connect_editor", json!({ "pid": pid }))
            .map(|_| ()),
        (None, None) => Ok(()),
    };
    if let Err(failure) = started {
        eprintln!("{failure}");
        return ExitCode::FAILURE;
    }
    serve(&mut session, args.rpc);
    ExitCode::SUCCESS
}

/// Answers lines until the input ends. Exports go on between them.
fn serve(session: &mut Session, rpc: bool) {
    let (send, lines) = unbounded();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if send.send(line).is_err() {
                break;
            }
        }
    });
    let mut output = std::io::stdout().lock();
    loop {
        let line = match lines.recv_timeout(Duration::from_millis(50)) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => {
                session.tick();
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if line.trim().is_empty() {
            continue;
        }
        let answer = if rpc {
            Some(answer_rpc(session, &line))
        } else {
            mcp::answer(session, &line)
        };
        if let Some(answer) = answer
            && (writeln!(output, "{answer}").is_err() || output.flush().is_err())
        {
            return;
        }
    }
}

fn answer_rpc(session: &mut Session, line: &str) -> Value {
    let response = match serde_json::from_str::<Request>(line) {
        Ok(request) => Response {
            id: request.id,
            outcome: session.call(&request.method, request.params).into(),
        },
        Err(error) => Response {
            id: 0,
            outcome: Outcome::Error(Failure::new(Code::InvalidRequest, error.to_string())),
        },
    };
    serde_json::to_value(response).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_checked() {
        let parse = |args: &[&str]| parse_args(args.iter().map(|arg| (*arg).to_owned()));
        let args = parse(&["--project", "a.stage.json", "--rpc"]).unwrap();
        assert!(args.is_some_and(|args| args.rpc && args.project.is_some()));
        assert!(parse(&["--help"]).unwrap().is_none());
        assert!(parse(&["--project"]).is_err());
        assert!(parse(&["--editor", "x"]).is_err());
        assert!(parse(&["--editor", "1", "--project", "a"]).is_err());
        assert!(parse(&["--wrong"]).is_err());
    }
}
