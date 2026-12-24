//! One client's view: which project it works with, and what it has seen of it.

use std::io::BufReader;
use std::net::{Shutdown, TcpStream};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::{Value, json};
use stage_session::render_queue::RenderQueue;

use crate::headless::Headless;
use crate::protocol::{Code, Failure, Hello, MAX_LINE, Request, Response, VERSION};
use crate::server::{Descriptor, GREETING, open_port, read_descriptor, read_line, write_line};

/// A connection to an open editor.
struct Editor {
    pid: u32,
    stream: TcpStream,
    reader: BufReader<TcpStream>,
}

impl Editor {
    fn connect(descriptor: &Descriptor) -> Result<Self, Failure> {
        let greet = || -> anyhow::Result<(Self, Value)> {
            let mut stream = open_port(descriptor.port)?;
            stream.set_nodelay(true)?;
            let hello = Hello {
                token: descriptor.token.clone(),
                version: VERSION,
            };
            write_line(&mut stream, &hello)?;
            let mut reader = BufReader::new(stream.try_clone()?);
            // On Windows a clone has a timeout of its own, so it is set where it is used.
            reader.get_ref().set_read_timeout(Some(GREETING))?;
            let line = read_line(&mut reader, 4096)?
                .ok_or_else(|| anyhow::anyhow!("it refused the connection"))?;
            reader.get_ref().set_read_timeout(None)?;
            let editor = Self {
                pid: descriptor.pid,
                stream,
                reader,
            };
            Ok((editor, serde_json::from_slice(&line)?))
        };
        let (editor, answer) = greet().map_err(|error| {
            Failure::new(
                Code::NotConnected,
                format!("cannot connect to editor {}: {error:#}", descriptor.pid),
            )
        })?;
        if answer["ok"] != true {
            return Err(Failure::new(
                Code::NotConnected,
                "the editor and this program have different versions",
            ));
        }
        Ok(editor)
    }

    fn call(&mut self, request: &Request) -> Result<Value, Failure> {
        let mut exchange = || -> anyhow::Result<Response> {
            write_line(&mut self.stream, request)?;
            let line = read_line(&mut self.reader, MAX_LINE)?
                .ok_or_else(|| anyhow::anyhow!("the connection was closed"))?;
            Ok(serde_json::from_slice(&line)?)
        };
        exchange()
            .map_err(|error| {
                Failure::new(
                    Code::NotConnected,
                    format!("lost the editor, it was closed or turned connections off: {error:#}"),
                )
            })?
            .outcome
            .into_result()
    }
}

impl Drop for Editor {
    fn drop(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Target {
    Nothing,
    Editor,
    File,
}

pub struct Session {
    folder: PathBuf,
    open_queue: fn() -> RenderQueue,
    target: Target,
    editor: Option<Editor>,
    /// Stays open after a switch to an editor, because it may be rendering.
    headless: Option<Headless>,
    project: Option<String>,
    /// The newest revision the client has read. Edits are checked against it.
    seen: Option<u64>,
    next_id: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenFile {
    path: PathBuf,
    #[serde(default)]
    discard_edits: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConnectEditor {
    pid: Option<u32>,
}

fn parse<T: serde::de::DeserializeOwned>(params: Value) -> Result<T, Failure> {
    let params = if params.is_null() { json!({}) } else { params };
    serde_json::from_value(params)
        .map_err(|error| Failure::new(Code::InvalidRequest, error.to_string()))
}

impl Session {
    pub fn new(folder: PathBuf) -> Self {
        Self::with_queue(folder, || RenderQueue::open("headless"))
    }

    pub fn with_queue(folder: PathBuf, open_queue: fn() -> RenderQueue) -> Self {
        Self {
            folder,
            open_queue,
            target: Target::Nothing,
            editor: None,
            headless: None,
            project: None,
            seen: None,
            next_id: 1,
        }
    }

    /// Lets headless exports go on. Call it several times a second.
    pub fn tick(&mut self) {
        if let Some(headless) = &mut self.headless {
            headless.tick();
        }
    }

    pub fn call(&mut self, method: &str, mut params: Value) -> Result<Value, Failure> {
        match method {
            "list_editors" => return Ok(json!({ "editors": self.list_editors() })),
            "connect_editor" => {
                let ConnectEditor { pid } = parse(params)?;
                return self.connect_editor(pid);
            }
            "open_file" => return self.open_file(&parse(params)?),
            _ => {}
        }
        if self.target == Target::Nothing {
            self.connect_editor(None)?;
        }
        if method == "edit_project"
            && let Some(params) = params.as_object_mut()
            && params.get("base_revision").is_none_or(Value::is_null)
        {
            params.insert("base_revision".into(), json!(self.seen));
        }
        let result = self.send(method, params)?;
        // Only these two show the whole project, so only they can make a client aware of
        // changes by others.
        let read_all = method == "project_info"
            || method == "get_project" && result["project"].get("camera_tracks").is_some();
        if read_all {
            self.project = result["project_id"].as_str().map(str::to_owned);
            self.seen = result["revision"].as_u64();
        }
        Ok(result)
    }

    fn send(&mut self, method: &str, params: Value) -> Result<Value, Failure> {
        let request = Request {
            id: self.next_id,
            method: method.to_owned(),
            params,
            project: self.project.clone(),
        };
        self.next_id += 1;
        let result = match self.target {
            Target::Editor => self.editor.as_mut().map(|editor| editor.call(&request)),
            Target::File => self.headless.as_mut().map(|file| file.call(request)),
            Target::Nothing => None,
        };
        let result = result
            .unwrap_or_else(|| Err(Failure::new(Code::NotConnected, "no project is connected")));
        if self.target == Target::Editor
            && matches!(&result, Err(failure) if failure.code == Code::NotConnected)
        {
            self.editor = None;
            self.target = Target::Nothing;
        }
        result
    }

    /// Starts over with the project that is open at the target.
    fn begin(&mut self, target: Target) -> Result<Value, Failure> {
        self.target = target;
        self.project = None;
        self.seen = None;
        self.call("project_info", Value::Null)
    }

    fn descriptors(&self) -> Vec<Descriptor> {
        let mut found: Vec<Descriptor> = std::fs::read_dir(&self.folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| read_descriptor(&entry.path()))
            .collect();
        found.sort_by_key(|descriptor| descriptor.pid);
        found
    }

    fn list_editors(&self) -> Vec<Value> {
        self.descriptors()
            .iter()
            .filter_map(|descriptor| {
                let mut editor = Editor::connect(descriptor).ok()?;
                let info = editor.call(&Request {
                    id: 1,
                    method: "project_info".into(),
                    params: Value::Null,
                    project: None,
                });
                let info = info.unwrap_or_default();
                Some(json!({
                    "pid": descriptor.pid,
                    "project": info["name"],
                    "file": info["file"],
                    "connected": self.target == Target::Editor
                        && self.editor.as_ref().is_some_and(|own| own.pid == descriptor.pid),
                }))
            })
            .collect()
    }

    fn connect_editor(&mut self, pid: Option<u32>) -> Result<Value, Failure> {
        let mut editors: Vec<Editor> = self
            .descriptors()
            .iter()
            .filter(|descriptor| pid.is_none_or(|pid| pid == descriptor.pid))
            .filter_map(|descriptor| Editor::connect(descriptor).ok())
            .collect();
        match editors.len() {
            0 => Err(Failure::new(
                Code::NotConnected,
                "no editor accepts connections. In Stage, open Preferences and turn on \
                 \"Let agents and scripts connect\", or open a project file with open_file",
            )),
            1 => {
                self.editor = editors.pop();
                self.begin(Target::Editor)
            }
            _ => {
                let pids: Vec<String> = editors.iter().map(|e| e.pid.to_string()).collect();
                Err(Failure::new(
                    Code::NotConnected,
                    format!(
                        "several editors are open, choose one with connect_editor and its pid: {}",
                        pids.join(", ")
                    ),
                ))
            }
        }
    }

    fn open_file(&mut self, params: &OpenFile) -> Result<Value, Failure> {
        if self.headless.is_some() && !params.discard_edits {
            let before = (self.target, self.project.clone(), self.seen);
            let info = self.begin(Target::File)?;
            if info["unsaved_changes"] == true && !info["undo"].is_null() {
                (self.target, self.project, self.seen) = before;
                return Err(Failure::new(
                    Code::Conflict,
                    format!(
                        "{} has edits that are not saved. Save them with save_project or set \
                         discard_edits",
                        info["file"].as_str().unwrap_or("the open file")
                    ),
                ));
            }
        }
        self.open(&params.path)
    }

    pub fn open(&mut self, path: &Path) -> Result<Value, Failure> {
        match &mut self.headless {
            Some(headless) => headless.switch(path)?,
            None => self.headless = Some(Headless::open(path, self.open_queue)?),
        }
        self.begin(Target::File)
    }
}
