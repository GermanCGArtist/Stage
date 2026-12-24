//! A project file that is open without a window.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;
use stage_edit::{Applied, Author, EditError, EditGroup, History};
use stage_session::Recordings;
use stage_session::render_queue::RenderQueue;
use stage_session::still::StillJob;
use stage_session::video_export::ExportInput;
use stage_types::StageProject;

use crate::host::{Call, Dispatcher, Host};
use crate::protocol::{Code, Failure, Request};

/// The only client of a headless session.
const CLIENT: Author = 1;

struct Document {
    project: StageProject,
    history: History,
    file: PathBuf,
    /// What the file held when it was read or saved last.
    on_disk: Vec<u8>,
    queue: RenderQueue,
    recordings: Recordings,
}

pub struct Headless {
    document: Document,
    dispatcher: Dispatcher,
}

fn read(path: &Path) -> Result<(StageProject, Vec<u8>), Failure> {
    let read = || {
        let bytes = std::fs::read(path)?;
        Ok((StageProject::load_from_file(path)?, bytes))
    };
    read().map_err(|error: std::io::Error| {
        let code = if error.kind() == std::io::ErrorKind::NotFound {
            Code::NotFound
        } else {
            Code::Failed
        };
        Failure::new(code, format!("cannot open {}: {error}", path.display()))
    })
}

impl Headless {
    pub fn open(path: &Path, queue: impl FnOnce() -> RenderQueue) -> Result<Self, Failure> {
        let file = std::path::absolute(path).map_err(Failure::failed)?;
        let (project, on_disk) = read(&file)?;
        let mut history = History::default();
        history.reset(&project);
        Ok(Self {
            document: Document {
                project,
                history,
                file,
                on_disk,
                queue: queue(),
                recordings: Recordings::default(),
            },
            dispatcher: Dispatcher::default(),
        })
    }

    /// Continues with another file. Exports go on. Edits that were not saved are lost.
    pub fn switch(&mut self, path: &Path) -> Result<(), Failure> {
        let file = std::path::absolute(path).map_err(Failure::failed)?;
        let (project, on_disk) = read(&file)?;
        let document = &mut self.document;
        document.history.reset(&project);
        (document.project, document.file, document.on_disk) = (project, file, on_disk);
        Ok(())
    }

    /// Lets the render queue go on. Call it several times a second.
    pub fn tick(&mut self) {
        self.document.queue.poll(|_| ExportInput::new(None));
        if let Some(problem) = self.document.queue.take_problem() {
            tracing::warn!("{problem}");
        }
        self.dispatcher.poll(&mut self.document);
    }

    /// Answers one request. Exports continue meanwhile.
    pub fn call(&mut self, request: Request) -> Result<Value, Failure> {
        let (call, pending) = Call::new(CLIENT, request);
        self.dispatcher.handle(&mut self.document, call);
        loop {
            self.tick();
            match pending.reply.recv_timeout(Duration::from_millis(20)) {
                Ok(response) => return response.outcome.into_result(),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    return Err(Failure::new(Code::Failed, "the request was dropped"));
                }
            }
        }
    }
}

impl Host for Document {
    fn project(&self) -> &StageProject {
        &self.project
    }

    fn history(&self) -> &History {
        &self.history
    }

    fn file(&self) -> Option<&Path> {
        Some(&self.file)
    }

    fn is_live(&self) -> bool {
        false
    }

    fn is_loading(&self) -> bool {
        false
    }

    fn apply(&mut self, group: &EditGroup, author: Author) -> Result<Applied, EditError> {
        self.history.apply(&mut self.project, group, author)
    }

    fn undo(&mut self) -> bool {
        self.history.undo(&mut self.project)
    }

    fn redo(&mut self) -> bool {
        self.history.redo(&mut self.project)
    }

    fn save(&mut self, path: &Path) -> std::io::Result<()> {
        self.project.save_to_file(path)?;
        self.on_disk = std::fs::read(path)?;
        self.file = path.to_owned();
        Ok(())
    }

    fn file_changed(&self) -> bool {
        std::fs::read(&self.file).is_ok_and(|bytes| bytes != self.on_disk)
    }

    fn queue(&mut self) -> &mut RenderQueue {
        &mut self.queue
    }

    fn ffmpeg(&self) -> Option<String> {
        None
    }

    fn recordings(&mut self) -> &mut Recordings {
        &mut self.recordings
    }

    fn still(&self, time: f64, size: (u32, u32)) -> anyhow::Result<StillJob> {
        let input = ExportInput::new(None);
        StillJob::spawn(
            self.project.clone(),
            input.assets,
            input.skins,
            time,
            Some(size),
        )
    }
}
