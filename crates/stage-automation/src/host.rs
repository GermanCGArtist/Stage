//! Answers requests for an open project.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use base64::Engine as _;
use crossbeam_channel::{Receiver, Sender, bounded};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use stage_edit::{Applied, Author, EditCommand, EditError, EditGroup, History};
use stage_session::render_queue::{JobState, RenderJob, RenderQueue};
use stage_session::still::{StillEvent, StillImage, StillJob};
use stage_session::{Reading, Recordings, Survey};
use stage_types::{CameraFollow, StageProject, TimelapseSettings};

use crate::protocol::{Code, Failure, Request, Response};

type Answer = Result<Value, Failure>;

/// Something with an open project: the editor or a headless session.
pub trait Host {
    fn project(&self) -> &StageProject;
    fn history(&self) -> &History;
    /// The project file, once there is one.
    fn file(&self) -> Option<&Path>;
    fn is_live(&self) -> bool;
    /// The scene of the project is still being read.
    fn is_loading(&self) -> bool;
    fn apply(&mut self, group: &EditGroup, author: Author) -> Result<Applied, EditError>;
    fn undo(&mut self) -> bool;
    fn redo(&mut self) -> bool;
    fn save(&mut self, path: &Path) -> std::io::Result<()>;
    /// The project file was changed by another program since it was read.
    fn file_changed(&self) -> bool;
    fn queue(&mut self) -> &mut RenderQueue;
    fn ffmpeg(&self) -> Option<String>;
    fn still(&self, time: f64, size: (u32, u32)) -> anyhow::Result<StillJob>;
    fn recordings(&mut self) -> &mut Recordings;
}

const WAITING: u8 = 0;
const TAKEN: u8 = 1;
const EXPIRED: u8 = 2;

/// A request that waits for its answer.
pub struct Call {
    pub author: Author,
    pub request: Request,
    reply: Sender<Response>,
    state: Arc<AtomicU8>,
}

/// The other end of a [`Call`].
pub struct Pending {
    pub reply: Receiver<Response>,
    state: Arc<AtomicU8>,
}

impl Call {
    pub fn new(author: Author, request: Request) -> (Self, Pending) {
        let (send, reply) = bounded(1);
        let state = Arc::new(AtomicU8::new(WAITING));
        let pending = Pending {
            reply,
            state: Arc::clone(&state),
        };
        let call = Self {
            author,
            request,
            reply: send,
            state,
        };
        (call, pending)
    }

    fn answer(self, answer: Answer) {
        let _ = self.reply.send(Response {
            id: self.request.id,
            outcome: answer.into(),
        });
    }
}

fn claim(state: &AtomicU8, as_what: u8) -> bool {
    state
        .compare_exchange(WAITING, as_what, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

impl Pending {
    /// Gives up on a request that nobody started working on. False when it is too late for that.
    pub fn withdraw(&self) -> bool {
        claim(&self.state, EXPIRED)
    }
}

struct Preview {
    call: Call,
    job: StillJob,
    details: Value,
}

/// Turns requests into calls to a [`Host`]. Previews and questions about recordings are answered
/// later, from [`Self::poll`].
#[derive(Default)]
pub struct Dispatcher {
    preview: Option<Preview>,
    /// Requests that wait until the recordings are read.
    surveys: Vec<Call>,
}

impl Dispatcher {
    /// A request waits, so [`Self::poll`] has to be called again soon.
    pub fn is_busy(&self) -> bool {
        self.preview.is_some() || !self.surveys.is_empty()
    }

    pub fn handle(&mut self, host: &mut dyn Host, call: Call) {
        // The client may have stopped waiting and reported a failure.
        if !claim(&call.state, TAKEN) {
            return;
        }
        if let Err(failure) = check_project(host, &call.request) {
            call.answer(Err(failure));
            return;
        }
        if call.request.method == "render_preview" {
            match self.start_preview(host, &call.request.params) {
                Ok((job, details)) => self.preview = Some(Preview { call, job, details }),
                Err(failure) => call.answer(Err(failure)),
            }
            return;
        }
        if SURVEYS.contains(&call.request.method.as_str()) {
            self.surveys.push(call);
            self.poll_surveys(host);
            return;
        }
        let answer = answer(host, &call);
        call.answer(answer);
    }

    fn start_preview(&self, host: &dyn Host, params: &Value) -> Result<(StillJob, Value), Failure> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Params {
            time_secs: Option<f64>,
            width: Option<u32>,
            height: Option<u32>,
        }
        let params: Params = parse(params)?;
        if self.preview.is_some() {
            return Err(Failure::new(
                Code::Busy,
                "another preview is being rendered, try again when it is done",
            ));
        }
        let project = host.project();
        let duration = project.timeline.target_duration_secs;
        let time = params.time_secs.unwrap_or(project.timeline.playhead_secs);
        if !(0.0..=duration).contains(&time) {
            return Err(Failure::new(
                Code::InvalidRequest,
                format!("time_secs has to be between 0 and {duration}"),
            ));
        }
        let size = preview_size(project.export.dimensions(), params.width, params.height)?;
        let job = host.still(time, size).map_err(Failure::failed)?;
        let details = json!({
            "time_secs": time,
            "revision": host.history().revision(),
            "export_renderer": project.look.renderer,
        });
        Ok((job, details))
    }

    fn poll_surveys(&mut self, host: &mut dyn Host) {
        if self.surveys.is_empty() {
            return;
        }
        let clips = host.project().clips.clone();
        if let Reading::Ready(survey) = host.recordings().read(&clips) {
            for call in std::mem::take(&mut self.surveys) {
                // Another project may have been opened meanwhile.
                let answer = check_project(host, &call.request)
                    .and_then(|()| answer_from_survey(host, &call, &survey));
                call.answer(answer);
            }
        }
    }

    pub fn poll(&mut self, host: &mut dyn Host) {
        self.poll_surveys(host);
        while let Some(preview) = &self.preview {
            let result = match preview.job.poll() {
                None => return,
                Some(StillEvent::Phase(_)) => continue,
                Some(StillEvent::Finished(result)) => result,
            };
            let Preview {
                call, mut details, ..
            } = self.preview.take().expect("a preview was running");
            // Compressing a large picture would stall the editor.
            std::thread::spawn(move || {
                let answer = match result {
                    Ok(Some(image)) => describe_picture(&image, &mut details).map(|()| details),
                    Ok(None) => Err(Failure::new(Code::Failed, "the preview was cancelled")),
                    Err(error) => Err(Failure::failed(error)),
                };
                call.answer(answer);
            });
        }
    }
}

fn describe_picture(image: &StillImage, details: &mut Value) -> Result<(), Failure> {
    let mut png = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut png),
        &image.rgba,
        image.width,
        image.height,
        image::ExtendedColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(Failure::failed)?;
    details["width"] = image.width.into();
    details["height"] = image.height.into();
    // Differs from the export setting when this computer cannot use that renderer.
    details["renderer"] = json!(image.renderer);
    details["png_base64"] = base64::engine::general_purpose::STANDARD.encode(png).into();
    Ok(())
}

/// Pictures for agents are at most 1280 wide unless they ask for more.
fn preview_size(
    (full_width, full_height): (u32, u32),
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(u32, u32), Failure> {
    let shape = f64::from(full_width) / f64::from(full_height.max(1));
    let scale = |value: u32, by: f64| (f64::from(value) * by).round() as u32;
    let size = match (width, height) {
        (Some(width), Some(height)) => (width, height),
        (Some(width), None) => (width, scale(width, 1.0 / shape)),
        (None, Some(height)) => (scale(height, shape), height),
        (None, None) => {
            let width = full_width.min(1280);
            (width, scale(width, 1.0 / shape))
        }
    };
    let fits = |side: u32| (16..=8192).contains(&side);
    if !fits(size.0) || !fits(size.1) {
        return Err(Failure::new(
            Code::InvalidRequest,
            format!("{} × {} is not a possible preview size", size.0, size.1),
        ));
    }
    Ok(size)
}

fn parse<T: DeserializeOwned>(params: &Value) -> Result<T, Failure> {
    let params = if params.is_null() {
        json!({})
    } else {
        params.clone()
    };
    serde_json::from_value(params)
        .map_err(|error| Failure::new(Code::InvalidRequest, error.to_string()))
}

fn project_id(host: &dyn Host) -> String {
    format!("{}-{}", std::process::id(), host.history().document())
}

fn check_project(host: &dyn Host, request: &Request) -> Result<(), Failure> {
    if request.method == "project_info" {
        return Ok(());
    }
    match &request.project {
        Some(id) if *id == project_id(host) => Ok(()),
        Some(_) => Err(Failure::new(
            Code::ProjectChanged,
            format!(
                "another project was opened in the meantime: {}. Call project_info to continue \
                 with that one",
                host.project().name
            ),
        )),
        None => Err(Failure::new(
            Code::InvalidRequest,
            "the request names no project, call project_info first",
        )),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct None {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JobParams {
    job: u64,
}

fn answer(host: &mut dyn Host, call: &Call) -> Answer {
    let params = &call.request.params;
    let job = || parse::<JobParams>(params).map(|params| params.job);
    match call.request.method.as_str() {
        "project_info" => {
            parse::<None>(params)?;
            Ok(project_info(host))
        }
        "get_project" => get_project(host, params),
        "edit_project" => {
            let group: EditGroup = parse(params)?;
            edit(host, &group, call.author)
        }
        method @ ("undo" | "redo") => {
            parse::<None>(params)?;
            restore(host, method == "redo", call.author)
        }
        "save_project" => save(host, params),
        "queue_list" => {
            parse::<None>(params)?;
            Ok(queue_state(host.queue()))
        }
        "queue_add" => add_export(host, params),
        "queue_cancel" => change_job(host, job()?, RenderQueue::cancel),
        "queue_restart" => change_job(host, job()?, RenderQueue::restart),
        "queue_remove" => change_job(host, job()?, RenderQueue::remove),
        method @ ("queue_pause" | "queue_resume") => {
            parse::<None>(params)?;
            host.queue().set_paused(method == "queue_pause");
            Ok(queue_state(host.queue()))
        }
        method => Err(Failure::new(
            Code::InvalidRequest,
            format!("there is no method {method}"),
        )),
    }
}

/// Methods that need the recordings to be read.
const SURVEYS: [&str; 3] = ["list_players", "follow_player", "skip_idle_time"];

fn answer_from_survey(host: &mut dyn Host, call: &Call, survey: &Survey) -> Answer {
    let params = &call.request.params;
    match call.request.method.as_str() {
        "list_players" => {
            parse::<None>(params)?;
            let players: Vec<Value> = (survey.players.iter())
                .map(|player| {
                    json!({
                        "name": player.name,
                        "is_recorder": player.is_recorder,
                        "clips": player.path.0
                            .iter()
                            .filter(|path| !path.points.is_empty())
                            .map(|path| &path.clip)
                            .collect::<Vec<_>>(),
                    })
                })
                .collect();
            Ok(json!({ "players": players }))
        }
        "follow_player" => {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Params {
                camera: String,
                player: String,
                #[serde(default)]
                time_secs: f64,
                smoothing_secs: Option<f32>,
                #[serde(default)]
                turns: bool,
                aims: Option<bool>,
            }
            let params: Params = parse(params)?;
            let found = survey
                .players
                .iter()
                .find(|player| player.name.eq_ignore_ascii_case(&params.player));
            let Some(player) = found else {
                return Err(Failure::new(
                    Code::NotFound,
                    format!("no recording shows {}, see list_players", params.player),
                ));
            };
            let project = host.project();
            let follow = CameraFollow::starting_at(
                project,
                params.time_secs,
                player.name.clone(),
                player.path.clone(),
            );
            let Some(mut follow) = follow else {
                return Err(Failure::new(Code::Failed, "the project has no recordings"));
            };
            follow.turns = params.turns;
            follow.aims = params.aims.unwrap_or(true);
            if let Some(smoothing) = params.smoothing_secs {
                follow.smoothing_secs = smoothing;
            }
            let command = EditCommand::SetFollow {
                camera: params.camera,
                follow: Some(Box::new(follow)),
            };
            edit(
                host,
                &EditGroup::new("follow player", vec![command]),
                call.author,
            )
        }
        _ => {
            let settings: TimelapseSettings = parse(params)?;
            let mut project = host.project().clone();
            let Some(summary) = project.skip_idle_time(&survey.activity, settings) else {
                return Err(Failure::new(Code::Failed, "the project has no recordings"));
            };
            let points = project.timeline.time_remap;
            let command = EditCommand::SetTimeRemap { points };
            let group = EditGroup::new("skip idle time", vec![command]);
            let mut answer = edit(host, &group, call.author)?;
            answer["recorded_time"] = json!(summary);
            Ok(answer)
        }
    }
}

fn project_info(host: &mut dyn Host) -> Value {
    let queue = host.queue();
    let count = |state| queue.jobs().iter().filter(|job| job.state == state).count();
    let queue = json!({
        "paused": queue.is_paused(),
        "waiting": count(JobState::Pending),
        "rendering": count(JobState::Running),
    });
    let project = host.project();
    let history = host.history();
    let unsaved = host.file().is_none_or(|file| {
        StageProject::load_from_file(file).map_or(true, |saved| {
            !stage_edit::changes(&saved, project).is_empty()
        })
    });
    let cameras: Vec<Value> = project
        .camera_tracks
        .iter()
        .map(|track| {
            let keys = track.keyframes.iter();
            json!({
                "id": track.id,
                "name": track.name,
                "locked": track.locked,
                "keyframes": keys
                    .map(|key| json!({ "id": key.id, "time_secs": key.time_secs }))
                    .collect::<Vec<_>>(),
            })
        })
        .collect();
    let (width, height) = project.export.dimensions();
    json!({
        "project_id": project_id(host),
        "revision": history.revision(),
        "name": project.name,
        "file": host.file(),
        "live": host.is_live(),
        "loading": host.is_loading(),
        "unsaved_changes": unsaved,
        "undo": history.undo_label(),
        "redo": history.redo_label(),
        "duration_secs": project.timeline.target_duration_secs,
        "fps": project.timeline.fps,
        "playhead_secs": project.timeline.playhead_secs,
        "cameras": cameras,
        "cuts": project.camera_cuts,
        "sky_cues": project.look_keyframes,
        "titles": project.titles,
        "clips": {
            "total": project.clips.len(),
            "enabled": project.clips.iter().filter(|clip| clip.enabled).count(),
        },
        "saved_world": project.saved_world,
        "export": {
            "width": width,
            "height": height,
            "fps": project.export.fps,
            "codec": project.export.codec,
            "renderer": project.look.renderer,
            "output_path": project.export.output_path,
        },
        "preview_mode": project.preview.mode,
        "render_queue": queue,
    })
}

fn get_project(host: &dyn Host, params: &Value) -> Answer {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Params {
        #[serde(default)]
        parts: Vec<String>,
    }
    let params: Params = parse(params)?;
    let mut project = serde_json::to_value(host.project()).map_err(Failure::failed)?;
    // Thousands of positions that no reader of the project needs.
    for camera in project["camera_tracks"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        if let Some(follow) = camera["follow"].as_object_mut() {
            follow.remove("path");
        }
    }
    if !params.parts.is_empty() {
        let all = project.as_object_mut().expect("a project is an object");
        if let Some(wrong) = params.parts.iter().find(|part| !all.contains_key(*part)) {
            let names: Vec<&str> = all.keys().map(String::as_str).collect();
            return Err(Failure::new(
                Code::InvalidRequest,
                format!("there is no part {wrong}, only {}", names.join(", ")),
            ));
        }
        all.retain(|name, _| params.parts.contains(name));
    }
    Ok(json!({
        "project_id": project_id(host),
        "revision": host.history().revision(),
        "project": project,
    }))
}

fn edit(host: &mut dyn Host, group: &EditGroup, author: Author) -> Answer {
    if group.commands.is_empty() {
        return Err(Failure::new(Code::InvalidEdit, "there are no commands"));
    }
    match host.apply(group, author) {
        Ok(applied) => serde_json::to_value(applied).map_err(Failure::failed),
        Err(EditError::Conflict { revision, paths }) => Err(Failure {
            code: Code::Conflict,
            message: format!(
                "nothing was changed, because {} changed since the project was read. The newer \
                 change was kept. Read the project again before another attempt",
                paths.join(", ")
            ),
            data: json!({ "revision": revision, "paths": paths }),
        }),
        Err(error @ EditError::Invalid { index, .. }) => Err(Failure {
            code: Code::InvalidEdit,
            message: format!("nothing was changed: {error}"),
            data: json!({ "command": index }),
        }),
    }
}

/// Takes back only what this client did, never the work of the user.
fn restore(host: &mut dyn Host, redo: bool, author: Author) -> Answer {
    let history = host.history();
    let (label, by) = if redo {
        (history.redo_label(), history.redo_author())
    } else {
        (history.undo_label(), history.undo_author())
    };
    let label = label.map(str::to_owned);
    match by {
        None => Err(Failure::new(
            Code::InvalidEdit,
            if redo {
                "there is nothing to redo"
            } else {
                "there is nothing to undo"
            },
        )),
        Some(by) if by != author => Err(Failure::new(
            Code::Conflict,
            format!(
                "the latest step, {}, was not made by this connection and was kept",
                label.unwrap_or_default()
            ),
        )),
        Some(_) => {
            if redo {
                host.redo();
            } else {
                host.undo();
            }
            Ok(json!({ "label": label, "revision": host.history().revision() }))
        }
    }
}

fn save(host: &mut dyn Host, params: &Value) -> Answer {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Params {
        path: Option<PathBuf>,
        #[serde(default)]
        overwrite: bool,
    }
    let params: Params = parse(params)?;
    let own = host.file().map(Path::to_owned);
    let path = match (params.path, &own) {
        (Some(path), _) => std::path::absolute(path).map_err(Failure::failed)?,
        (None, Some(own)) => own.clone(),
        (None, None) => {
            return Err(Failure::new(
                Code::InvalidRequest,
                "the project has no file yet, choose a path that ends in .stage.json",
            ));
        }
    };
    if !path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".stage.json")
    {
        return Err(Failure::new(
            Code::InvalidRequest,
            "project files end in .stage.json",
        ));
    }
    if !params.overwrite {
        let is_own = own.as_ref() == Some(&path);
        if !is_own && path.exists() {
            return Err(Failure::new(
                Code::Conflict,
                format!("{} exists, set overwrite to replace it", path.display()),
            ));
        }
        if is_own && host.file_changed() {
            return Err(Failure::new(
                Code::Conflict,
                format!(
                    "{} was changed by another program, set overwrite to replace it",
                    path.display()
                ),
            ));
        }
    }
    host.save(&path).map_err(Failure::failed)?;
    Ok(json!({ "file": path }))
}

#[derive(Serialize)]
struct Queue {
    paused: bool,
    jobs: Vec<Value>,
}

fn describe_job(job: &RenderJob) -> Value {
    let mut value = serde_json::to_value(job).unwrap_or_default();
    if let Some(job) = value.as_object_mut() {
        // Where unfinished videos are is nobody else's business.
        job.remove("partial");
    }
    value
}

fn queue_state(queue: &RenderQueue) -> Value {
    json!(Queue {
        paused: queue.is_paused(),
        jobs: queue.jobs().iter().map(describe_job).collect(),
    })
}

fn add_export(host: &mut dyn Host, params: &Value) -> Answer {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Params {
        output_path: Option<String>,
    }
    let params: Params = parse(params)?;
    let mut project = host.project().clone();
    if let Some(path) = params.output_path {
        project.export.output_path = path;
    }
    let ffmpeg = host.ffmpeg();
    let queue = host.queue();
    let job = queue
        .add(&project, ffmpeg)
        .map(describe_job)
        .map_err(Failure::failed)?;
    Ok(json!({ "job": job, "paused": queue.is_paused() }))
}

fn change_job(
    host: &mut dyn Host,
    job: u64,
    change: fn(&mut RenderQueue, u64) -> anyhow::Result<()>,
) -> Answer {
    let queue = host.queue();
    if queue.job(job).is_none() {
        return Err(Failure::new(
            Code::NotFound,
            format!("there is no render job {job}"),
        ));
    }
    change(queue, job).map_err(Failure::failed)?;
    Ok(queue_state(queue))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_keep_the_shape_of_the_export() {
        let size = |width, height| preview_size((3840, 2160), width, height);
        assert_eq!(size(None, None).unwrap(), (1280, 720));
        assert_eq!(size(Some(640), None).unwrap(), (640, 360));
        assert_eq!(size(None, Some(1080)).unwrap(), (1920, 1080));
        assert_eq!(size(Some(100), Some(50)).unwrap(), (100, 50));
        assert!(size(Some(2), None).is_err());
        assert!(size(Some(100_000), None).is_err());
    }
}
