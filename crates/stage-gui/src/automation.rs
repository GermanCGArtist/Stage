//! Lets agents and scripts work with the project that is open here.

use std::path::Path;
use std::time::Duration;

use eframe::egui;
use stage_automation::host::{Dispatcher, Host};
use stage_automation::server::{Server, sessions_folder};
use stage_edit::{Applied, Author, EditError, EditGroup, History};
use stage_session::render_queue::RenderQueue;
use stage_session::still::StillJob;
use stage_session::video_export::ExportInput;
use stage_types::StageProject;

use crate::StageApp;

#[derive(Default)]
pub(crate) struct Automation {
    /// The preference.
    pub allowed: bool,
    /// Turned on for this run from the command line.
    pub forced: bool,
    server: Option<Server>,
    dispatcher: Dispatcher,
    pub problem: Option<String>,
}

impl Automation {
    pub fn new(allowed: bool, forced: bool) -> Self {
        Self {
            allowed,
            forced,
            ..Self::default()
        }
    }

    /// Connected programs, or `None` while connections are off.
    pub fn clients(&self) -> Option<usize> {
        self.server.as_ref().map(Server::clients)
    }

    fn update_server(&mut self, ctx: &egui::Context) {
        if !(self.allowed || self.forced) {
            self.server = None;
            self.problem = None;
        } else if self.server.is_none() && self.problem.is_none() {
            let ctx = ctx.clone();
            let started = sessions_folder()
                .ok_or_else(|| anyhow::anyhow!("There is no folder for Stage settings"))
                .and_then(|folder| Server::start(&folder, move || ctx.request_repaint()));
            match started {
                Ok(server) => self.server = Some(server),
                Err(error) => {
                    tracing::error!("Automation is off: {error:#}");
                    self.problem = Some(format!("{error:#}"));
                }
            }
        }
    }

    pub fn stop(&mut self) {
        self.server = None;
    }
}

impl StageApp {
    pub(crate) fn poll_automation(&mut self, ctx: &egui::Context) {
        self.automation.update_server(ctx);
        let mut dispatcher = std::mem::take(&mut self.automation.dispatcher);
        while let Some(call) = self.automation.server.as_ref().and_then(Server::next_call) {
            dispatcher.handle(self, call);
            ctx.request_repaint();
        }
        dispatcher.poll(self);
        if dispatcher.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        self.automation.dispatcher = dispatcher;
    }
}

impl Host for StageApp {
    fn project(&self) -> &StageProject {
        &self.project
    }

    fn history(&self) -> &History {
        &self.timeline.history
    }

    fn file(&self) -> Option<&Path> {
        self.project_file_path.as_deref()
    }

    fn is_live(&self) -> bool {
        true
    }

    fn is_loading(&self) -> bool {
        StageApp::is_loading(self)
    }

    fn apply(&mut self, group: &EditGroup, author: Author) -> Result<Applied, EditError> {
        let applied = self.apply_edits(group, author)?;
        if !applied.changed.is_empty() {
            let label = self.timeline.history.undo_label().unwrap_or("change");
            self.status_notice = Some(format!("Edited by a connected program: {label}"));
        }
        Ok(applied)
    }

    fn undo(&mut self) -> bool {
        self.restore_edit(false)
    }

    fn redo(&mut self) -> bool {
        self.restore_edit(true)
    }

    fn save(&mut self, path: &Path) -> std::io::Result<()> {
        self.write_project(path)
    }

    fn file_changed(&self) -> bool {
        self.file_seen.is_some() && self.file_seen != self.file_state()
    }

    fn queue(&mut self) -> &mut RenderQueue {
        &mut self.render.queue
    }

    fn ffmpeg(&self) -> Option<String> {
        self.export_state.custom_ffmpeg_path.clone()
    }

    fn recordings(&mut self) -> &mut stage_session::Recordings {
        &mut self.recordings
    }

    fn still(&self, time: f64, size: (u32, u32)) -> anyhow::Result<StillJob> {
        if let Some(session) = &self.session {
            return session.begin_still(&self.project, time, Some(size));
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CliArgs;
    use serde_json::{Value, json};
    use stage_automation::client::Session;
    use stage_automation::protocol::{Code, Failure};

    /// Runs `script` as a connected program while the editor keeps drawing.
    fn with_client<T: Send + 'static>(
        app: &mut StageApp,
        script: impl FnOnce(Session) -> T + Send + 'static,
    ) -> T {
        let folder = tempfile::tempdir().unwrap();
        app.automation.server = Some(Server::start(folder.path(), || {}).unwrap());
        app.automation.allowed = true;
        let path = folder.path().to_owned();
        let client = std::thread::spawn(move || script(Session::new(path)));
        let ctx = egui::Context::default();
        while !client.is_finished() {
            app.poll_automation(&ctx);
            std::thread::sleep(Duration::from_millis(1));
        }
        app.automation.stop();
        client.join().unwrap()
    }

    #[test]
    fn a_program_edits_the_unsaved_project_and_the_user_can_undo_it() {
        let mut app = StageApp::initialize(None, CliArgs::default(), |_| {});
        app.project.name = "Typed just now".into();
        app.observe_edits(&egui::Context::default());
        let info = with_client(&mut app, |mut session| {
            let info = session.call("project_info", Value::Null).unwrap();
            let edit = json!({
                "label": "two changes",
                "commands": [
                    { "type": "add_camera", "name": "Agent", "keyframes": [
                        { "time_secs": 1, "position": [1, 2, 3] }
                    ]},
                    { "type": "set_timeline", "duration_secs": 30 },
                ]
            });
            session.call("edit_project", edit).unwrap();
            info
        });
        assert_eq!(info["name"], "Typed just now");
        assert_eq!(info["live"], true);
        assert_eq!(info["unsaved_changes"], true);
        assert_eq!(app.project.camera_tracks.last().unwrap().name, "Agent");
        assert_eq!(app.project.timeline.target_duration_secs, 30.0);
        assert!(app.status_notice.as_ref().unwrap().contains("two changes"));

        assert!(app.restore_edit(false));
        assert_ne!(app.project.camera_tracks.last().unwrap().name, "Agent");
        assert_ne!(app.project.timeline.target_duration_secs, 30.0);
        assert_eq!(app.project.name, "Typed just now");
    }

    #[test]
    fn long_pauses_and_slow_answers_do_not_end_a_connection() {
        let mut app = StageApp::initialize(None, CliArgs::default(), |_| {});
        let folder = tempfile::tempdir().unwrap();
        app.automation.server = Some(Server::start(folder.path(), || {}).unwrap());
        app.automation.allowed = true;
        let path = folder.path().to_owned();
        let (told, busy) = std::sync::mpsc::channel::<()>();
        let client = std::thread::spawn(move || {
            let mut session = Session::new(path);
            session.call("project_info", Value::Null).unwrap();
            std::thread::sleep(Duration::from_millis(3500));
            session.call("project_info", Value::Null).unwrap();
            told.send(()).unwrap();
            // The editor is busy during this one.
            session.call("queue_list", Value::Null)
        });
        let ctx = egui::Context::default();
        while busy.try_recv().is_err() {
            app.poll_automation(&ctx);
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(3500));
        while !client.is_finished() {
            app.poll_automation(&ctx);
        }
        client.join().unwrap().unwrap();
    }

    #[test]
    fn newer_work_of_the_user_wins_and_another_project_is_noticed() {
        let mut app = StageApp::initialize(None, CliArgs::default(), |_| {});
        let (from_client, wait_for_user) = std::sync::mpsc::channel::<()>();
        let folder = tempfile::tempdir().unwrap();
        app.automation.server = Some(Server::start(folder.path(), || {}).unwrap());
        app.automation.allowed = true;
        let path = folder.path().to_owned();
        let (user_done, resume) = std::sync::mpsc::channel::<()>();
        let client = std::thread::spawn(move || {
            let mut session = Session::new(path);
            session.call("project_info", Value::Null).unwrap();
            from_client.send(()).unwrap();
            resume.recv().unwrap();
            let rename = |name: &str| {
                json!({ "commands": [
                    { "type": "rename_project", "name": name }
                ]})
            };
            let conflict = session.call("edit_project", rename("Agent")).unwrap_err();
            // Something else can still be changed.
            let other = json!({ "commands": [{ "type": "set_timeline", "duration_secs": 20 }] });
            session.call("edit_project", other).unwrap();
            // Its own step is on top, the one below belongs to the user.
            session.call("undo", Value::Null).unwrap();
            let undo = session.call("undo", Value::Null).unwrap_err();
            session.call("project_info", Value::Null).unwrap();
            session.call("edit_project", rename("Agreed")).unwrap();
            from_client.send(()).unwrap();
            resume.recv().unwrap();
            let changed = session.call("edit_project", rename("Lost")).unwrap_err();
            (conflict, undo, changed)
        });
        let ctx = egui::Context::default();
        let run_until_signal = |app: &mut StageApp| {
            while wait_for_user.try_recv().is_err() {
                app.poll_automation(&ctx);
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        run_until_signal(&mut app);
        app.project.name = "User".into();
        user_done.send(()).unwrap();
        run_until_signal(&mut app);
        assert_eq!(app.project.name, "Agreed");
        app.timeline.history.reset(&app.project);
        user_done.send(()).unwrap();
        while !client.is_finished() {
            app.poll_automation(&egui::Context::default());
            std::thread::sleep(Duration::from_millis(1));
        }
        let (conflict, undo, changed): (Failure, Failure, Failure) = client.join().unwrap();
        assert_eq!(conflict.code, Code::Conflict);
        assert_eq!(conflict.data["paths"][0], "name");
        assert_eq!(undo.code, Code::Conflict);
        assert_eq!(changed.code, Code::ProjectChanged);
        assert_eq!(app.project.name, "Agreed");
    }
}
