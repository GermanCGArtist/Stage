//! Exports that wait for their turn, render in the background and survive a restart.
//!
//! Every job owns a copy of the project from the moment it was added, so later edits do not reach
//! it. The list and the copies are files in the user's Stage folder. A video is written next to
//! its destination under a temporary name and moved there when it is complete. Image sequences
//! are folders and treated the same. An existing file or folder is never replaced.

use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, TryRecvError, unbounded};
use serde::{Deserialize, Serialize};
use stage_encode::{ExportProgress, ExportStatus, normalize_output_path};
use stage_types::paths::write_atomic;
use stage_types::{ClipSourceKind, RenderMode, StageProject};

use crate::video_export::{ExportInput, export_frame_count, export_video};

const LIST: &str = "queue.json";
const LOCK: &str = "queue.lock";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
    /// Stage closed while the job was rendering.
    Interrupted,
}

impl JobState {
    pub const fn can_restart(self) -> bool {
        matches!(self, Self::Failed | Self::Cancelled | Self::Interrupted)
    }

    /// The job still needs its destination.
    const fn is_open(self) -> bool {
        matches!(self, Self::Pending | Self::Running)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderJob {
    pub id: u64,
    pub name: String,
    pub state: JobState,
    /// Where the finished video goes, or is.
    pub output: PathBuf,
    /// Seconds since 1970.
    pub added: u64,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub total_frames: u64,
    pub codec: String,
    pub renderer: RenderMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffmpeg: Option<String>,
    /// Why the job failed, or what was different from the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// The unfinished video of a running job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    partial: Option<PathBuf>,
    #[serde(default)]
    pub progress: JobProgress,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct JobProgress {
    pub frame: u64,
    pub fps: f32,
    pub eta_secs: f32,
    pub encoder: String,
    pub finishing: bool,
}

/// A small picture of the frame that was rendered last.
#[derive(Debug, Clone)]
pub struct JobPicture {
    pub job: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QueueEvent {
    Started(u64),
    Finished(u64),
}

#[derive(Serialize, Deserialize, Default)]
struct SavedQueue {
    next_id: u64,
    jobs: Vec<RenderJob>,
}

/// Renders one job. Replaced in tests.
type Renderer = Arc<
    dyn Fn(
            &StageProject,
            &Path,
            ExportInput,
            Sender<ExportProgress>,
            &Arc<AtomicBool>,
        ) -> Result<()>
        + Send
        + Sync,
>;

struct Active {
    job: u64,
    cancel: Arc<AtomicBool>,
    progress: Receiver<ExportProgress>,
    done: Receiver<Result<()>>,
    thread: Option<JoinHandle<()>>,
}

pub struct RenderQueue {
    folder: PathBuf,
    /// Held while this program uses the folder.
    _lock: Option<File>,
    jobs: Vec<RenderJob>,
    next_id: u64,
    paused: bool,
    active: Option<Active>,
    picture: Option<JobPicture>,
    renderer: Renderer,
    problem: Option<String>,
}

impl RenderQueue {
    /// Opens the queue called `name` in the user's Stage folder and restores its jobs. Waiting
    /// jobs come back paused, so that starting Stage never starts a render.
    pub fn open(name: &str) -> Self {
        let root = stage_types::paths::config_dir().unwrap_or_else(std::env::temp_dir);
        Self::open_at(&root.join("queue"), name)
    }

    /// Like [`Self::open`] with the lists below `root`.
    pub fn open_at(root: &Path, name: &str) -> Self {
        Self::open_in(root, name, Arc::new(export_video_job))
    }

    fn open_in(root: &Path, name: &str, renderer: Renderer) -> Self {
        // Another running Stage keeps its own list.
        for slot in 1..=32 {
            let folder = root.join(if slot == 1 {
                name.to_owned()
            } else {
                format!("{name}-{slot}")
            });
            let lock = match lock_folder(&folder) {
                Ok(Some(lock)) => lock,
                Ok(None) => continue,
                Err(error) => {
                    let mut queue = Self::empty(folder, None, renderer);
                    queue.problem = Some(format!("The render queue cannot be saved: {error}"));
                    return queue;
                }
            };
            let mut queue = Self::empty(folder, Some(lock), renderer);
            queue.restore();
            // Take over what other copies of Stage left behind.
            for other in slot + 1..=32 {
                queue.adopt(&root.join(format!("{name}-{other}")));
            }
            return queue;
        }
        let mut queue = Self::empty(root.join(name), None, renderer);
        queue.problem = Some("Too many copies of Stage are open to save the render queue".into());
        queue
    }

    fn empty(folder: PathBuf, lock: Option<File>, renderer: Renderer) -> Self {
        Self {
            folder,
            _lock: lock,
            jobs: Vec::new(),
            next_id: 1,
            paused: false,
            active: None,
            picture: None,
            renderer,
            problem: None,
        }
    }

    fn restore(&mut self) {
        match read_list(&self.folder) {
            Ok(Some(saved)) => {
                self.next_id = saved.next_id.max(1);
                self.jobs = saved.jobs;
            }
            Ok(None) => return,
            Err(error) => {
                // Keep the damaged list for inspection instead of overwriting it.
                let kept = self.folder.join("queue.damaged.json");
                let _ = std::fs::rename(self.folder.join(LIST), &kept);
                self.problem = Some(format!("The saved render queue was damaged: {error}"));
                return;
            }
        }
        for job in &mut self.jobs {
            interrupt(job);
        }
        self.paused = self.has_waiting();
        self.save();
    }

    fn adopt(&mut self, folder: &Path) {
        if !folder.join(LIST).exists() {
            return;
        }
        let Ok(Some(lock)) = lock_folder(folder) else {
            return;
        };
        let Ok(Some(saved)) = read_list(folder) else {
            return;
        };
        for mut job in saved.jobs {
            let from = snapshot_path(folder, job.id);
            interrupt(&mut job);
            job.id = self.next_id;
            if std::fs::copy(&from, self.snapshot(job.id)).is_err() && job.state.is_open() {
                job.state = JobState::Failed;
                job.message = Some("The saved project of this job is missing".into());
            }
            self.next_id += 1;
            self.jobs.push(job);
        }
        self.paused = self.has_waiting();
        if self.save() {
            for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
                let name = entry.file_name();
                if name != LOCK {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        drop(lock);
    }

    pub fn jobs(&self) -> &[RenderJob] {
        &self.jobs
    }

    pub fn job(&self, id: u64) -> Option<&RenderJob> {
        self.jobs.iter().find(|job| job.id == id)
    }

    fn job_mut(&mut self, id: u64) -> Result<&mut RenderJob> {
        self.jobs
            .iter_mut()
            .find(|job| job.id == id)
            .with_context(|| format!("there is no render job {id}"))
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn is_rendering(&self) -> bool {
        self.active.is_some()
    }

    pub fn has_waiting(&self) -> bool {
        self.jobs.iter().any(|job| job.state == JobState::Pending)
    }

    /// Work that continues without further input.
    pub fn is_busy(&self) -> bool {
        self.is_rendering() || self.has_waiting() && !self.paused
    }

    /// Takes the newest picture since the last call.
    pub fn take_picture(&mut self) -> Option<JobPicture> {
        self.picture.take()
    }

    /// Takes a problem with saving or restoring the queue, to show it once.
    pub fn take_problem(&mut self) -> Option<String> {
        self.problem.take()
    }

    /// A paused queue finishes the current job but does not start another one.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Adds a copy of `project` to the end of the queue. Fails when files it needs are missing.
    pub fn add(&mut self, project: &StageProject, ffmpeg: Option<String>) -> Result<&RenderJob> {
        let mut project = project.clone();
        use_absolute_paths(&mut project);
        let problems = missing_inputs(&project);
        if !problems.is_empty() {
            bail!("{}", problems.join(". "));
        }
        let wanted = output_path(&project)?;
        let output = self.free_path(&wanted, None);
        let id = self.next_id;
        let (width, height) = project.export.dimensions();
        let job = RenderJob {
            id,
            name: project.name.clone(),
            state: JobState::Pending,
            message: (output != wanted).then(|| kept_existing(&wanted)),
            output,
            added: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |time| time.as_secs()),
            width,
            height,
            fps: project.export.fps,
            total_frames: export_frame_count(&project),
            codec: project.export.codec.label().into(),
            renderer: project.look.renderer,
            ffmpeg,
            partial: None,
            progress: JobProgress::default(),
        };
        let json = serde_json::to_vec_pretty(&project)?;
        write_atomic(&self.snapshot(id), &json).context("Could not save the job")?;
        self.next_id += 1;
        self.jobs.push(job);
        self.save();
        Ok(self.jobs.last().expect("a job was just added"))
    }

    /// Stops a running job or takes a waiting one out of the queue. It stays in the list.
    pub fn cancel(&mut self, id: u64) -> Result<()> {
        if let Some(active) = &self.active
            && active.job == id
        {
            active.cancel.store(true, Ordering::Relaxed);
            return Ok(());
        }
        let job = self.job_mut(id)?;
        match job.state {
            JobState::Pending => job.state = JobState::Cancelled,
            _ => bail!("render job {id} is not waiting or running"),
        }
        self.save();
        Ok(())
    }

    /// Puts a job that did not finish back in line. It starts from its first frame.
    pub fn restart(&mut self, id: u64) -> Result<()> {
        let state = self.job_mut(id)?.state;
        if !state.can_restart() {
            bail!("render job {id} cannot be restarted");
        }
        let project = self.load_snapshot(id)?;
        let problems = missing_inputs(&project);
        if !problems.is_empty() {
            bail!("{}", problems.join(". "));
        }
        let wanted = output_path(&project)?;
        let output = self.free_path(&wanted, Some(id));
        let index = self.jobs.iter().position(|job| job.id == id);
        let mut job = self.jobs.remove(index.expect("the job was found above"));
        job.state = JobState::Pending;
        job.progress = JobProgress::default();
        job.message = (output != wanted).then(|| kept_existing(&wanted));
        job.output = output;
        self.jobs.push(job);
        self.save();
        Ok(())
    }

    /// Forgets a job that is not running. Its video stays.
    pub fn remove(&mut self, id: u64) -> Result<()> {
        if self.active.as_ref().is_some_and(|active| active.job == id) {
            bail!("render job {id} is still running, cancel it first");
        }
        self.job_mut(id)?;
        self.jobs.retain(|job| job.id != id);
        self.save();
        let _ = std::fs::remove_file(self.snapshot(id));
        Ok(())
    }

    pub fn remove_finished(&mut self) {
        let done: Vec<u64> = self
            .jobs
            .iter()
            .filter(|job| job.state == JobState::Completed)
            .map(|job| job.id)
            .collect();
        for id in done {
            let _ = self.remove(id);
        }
    }

    /// Collects progress and starts the next job. `input` supplies assets that are already loaded.
    pub fn poll(&mut self, input: impl FnOnce(&StageProject) -> ExportInput) -> Vec<QueueEvent> {
        let mut events = Vec::new();
        self.collect_progress();
        if let Some(active) = &self.active {
            let result = match active.done.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err(anyhow::anyhow!("The renderer stopped unexpectedly")))
                }
            };
            if let Some(result) = result {
                self.collect_progress();
                events.push(QueueEvent::Finished(self.finish(result)));
            }
        }
        if self.active.is_none()
            && !self.paused
            && let Some(id) = self
                .jobs
                .iter()
                .find(|job| job.state == JobState::Pending)
                .map(|job| job.id)
        {
            match self.start(id, input) {
                Ok(()) => events.push(QueueEvent::Started(id)),
                Err(error) => {
                    self.fail(id, format!("{error:#}"));
                    events.push(QueueEvent::Finished(id));
                }
            }
        }
        events
    }

    fn collect_progress(&mut self) {
        let Some(active) = &self.active else {
            return;
        };
        let updates: Vec<ExportProgress> = active.progress.try_iter().collect();
        let id = active.job;
        for update in updates {
            if let Some((width, height, rgba)) = update.preview_rgba {
                self.picture = Some(JobPicture {
                    job: id,
                    width,
                    height,
                    rgba,
                });
            }
            if let Ok(job) = self.job_mut(id) {
                job.progress = JobProgress {
                    frame: update.frame.max(job.progress.frame),
                    fps: update.fps,
                    eta_secs: update.eta_secs,
                    encoder: update.encoder_name,
                    finishing: update.status == ExportStatus::Finalizing || job.progress.finishing,
                };
            }
        }
    }

    fn start(&mut self, id: u64, input: impl FnOnce(&StageProject) -> ExportInput) -> Result<()> {
        let project = self.load_snapshot(id)?;
        let problems = missing_inputs(&project);
        if !problems.is_empty() {
            bail!("{}", problems.join(". "));
        }
        let job = self.job_mut(id)?;
        let folder = job.output.parent().context("The output has no folder")?;
        std::fs::create_dir_all(folder)
            .with_context(|| format!("Cannot create the folder {}", folder.display()))?;
        let partial = partial_path(&job.output, id);
        job.partial = Some(partial.clone());
        job.state = JobState::Running;
        job.progress = JobProgress::default();
        let mut input = input(&project);
        if job.ffmpeg.is_some() && job.ffmpeg != input.ffmpeg {
            input.ffmpeg = job.ffmpeg.clone();
            input.encoders = None;
        }

        let (progress_send, progress) = unbounded();
        let (done_send, done) = unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let renderer = Arc::clone(&self.renderer);
        let thread = std::thread::Builder::new()
            .name("stage-render-queue".into())
            .spawn(move || {
                let result = renderer(&project, &partial, input, progress_send, &stop);
                let _ = done_send.send(result);
            })
            .context("Could not start the renderer")?;
        self.picture = None;
        self.active = Some(Active {
            job: id,
            cancel,
            progress,
            done,
            thread: Some(thread),
        });
        self.save();
        Ok(())
    }

    fn finish(&mut self, result: Result<()>) -> u64 {
        let mut active = self.active.take().expect("a job was running");
        if let Some(thread) = active.thread.take() {
            let _ = thread.join();
        }
        let id = active.job;
        let cancelled = active.cancel.load(Ordering::Relaxed);
        let outcome = match result {
            Ok(()) if !cancelled => self.publish(id),
            Ok(()) => Ok(()),
            Err(error) => Err(error),
        };
        let Ok(job) = self.job_mut(id) else {
            return id;
        };
        if let Some(partial) = job.partial.take() {
            remove_partial(&partial);
        }
        match outcome {
            _ if cancelled && job.state != JobState::Completed => {
                job.state = JobState::Cancelled;
                job.message = None;
            }
            Ok(()) => {
                job.state = JobState::Completed;
                job.progress.frame = job.total_frames;
                job.progress.finishing = false;
            }
            Err(error) => {
                tracing::error!("Render job {id} failed: {error:#}");
                job.state = JobState::Failed;
                job.message = Some(format!("{error:#}"));
            }
        }
        self.save();
        id
    }

    /// Moves the finished video to its destination without ever replacing a file.
    fn publish(&mut self, id: u64) -> Result<()> {
        let job = self.job_mut(id)?;
        let wanted = job.output.clone();
        let partial = job.partial.clone().context("The video has no file")?;
        for _ in 0..100 {
            let target = self.free_path(&wanted, Some(id));
            if partial.is_dir() {
                std::fs::rename(&partial, &target).with_context(|| {
                    format!(
                        "The images are in {} but the folder could not be renamed to {}",
                        partial.display(),
                        target.display()
                    )
                })?;
                return self.published(id, &wanted, target);
            }
            let file = tempfile::TempPath::try_from_path(&partial)?;
            match file.persist_noclobber(&target) {
                Ok(()) => {
                    return self.published(id, &wanted, target);
                }
                Err(error) => {
                    let kind = error.error.kind();
                    // Not a temporary file any more: it holds the finished video.
                    let _ = error.path.keep();
                    if kind != io::ErrorKind::AlreadyExists {
                        let job = self.job_mut(id)?;
                        job.partial = None;
                        bail!(
                            "The video was rendered to {} but could not be moved to {}: {}",
                            partial.display(),
                            target.display(),
                            error.error
                        );
                    }
                }
            }
        }
        bail!("There is no free file name next to {}", wanted.display())
    }

    fn published(&mut self, id: u64, wanted: &Path, target: PathBuf) -> Result<()> {
        let job = self.job_mut(id)?;
        job.partial = None;
        if target != wanted {
            job.message = Some(kept_existing(wanted));
            job.output = target;
        }
        Ok(())
    }

    fn fail(&mut self, id: u64, message: String) {
        if let Ok(job) = self.job_mut(id) {
            job.state = JobState::Failed;
            job.message = Some(message);
            job.partial = None;
        }
        self.save();
    }

    /// `wanted`, or the same name with a number when a file or another job has it already.
    fn free_path(&self, wanted: &Path, own: Option<u64>) -> PathBuf {
        let taken = |path: &Path| {
            path.exists()
                || self.jobs.iter().any(|job| {
                    Some(job.id) != own && job.state.is_open() && same_path(&job.output, path)
                })
        };
        if !taken(wanted) {
            return wanted.to_owned();
        }
        let stem = wanted.file_stem().unwrap_or_default().to_string_lossy();
        (2..)
            .map(|number| {
                let mut name = format!("{stem} ({number})");
                if let Some(extension) = wanted.extension() {
                    name.push('.');
                    name.push_str(&extension.to_string_lossy());
                }
                wanted.with_file_name(name)
            })
            .find(|path| !taken(path))
            .expect("there are endless numbers")
    }

    fn snapshot(&self, id: u64) -> PathBuf {
        snapshot_path(&self.folder, id)
    }

    fn load_snapshot(&self, id: u64) -> Result<StageProject> {
        StageProject::load_from_file(self.snapshot(id))
            .context("The saved project of this job cannot be read")
    }

    fn save(&mut self) -> bool {
        let list = SavedQueue {
            next_id: self.next_id,
            jobs: self.jobs.clone(),
        };
        let result = serde_json::to_vec_pretty(&list)
            .map_err(io::Error::from)
            .and_then(|json| write_atomic(&self.folder.join(LIST), &json));
        if let Err(error) = &result {
            tracing::error!("Could not save the render queue: {error}");
            self.problem = Some(format!("The render queue could not be saved: {error}"));
        }
        result.is_ok()
    }

    /// Stops rendering before the program ends. The running job can be restarted next time.
    pub fn shut_down(&mut self) {
        let Some(mut active) = self.active.take() else {
            return;
        };
        active.cancel.store(true, Ordering::Relaxed);
        let deadline = Instant::now() + Duration::from_secs(8);
        while active.done.is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if !active.done.is_empty()
            && let Some(thread) = active.thread.take()
        {
            let _ = thread.join();
        }
        if let Ok(job) = self.job_mut(active.job) {
            interrupt(job);
        }
        self.save();
    }
}

impl Drop for RenderQueue {
    fn drop(&mut self) {
        self.shut_down();
    }
}

fn export_video_job(
    project: &StageProject,
    output: &Path,
    input: ExportInput,
    progress: Sender<ExportProgress>,
    cancel: &Arc<AtomicBool>,
) -> Result<()> {
    export_video(project, output, input, progress, cancel)
}

/// `None` when another program uses the folder.
fn lock_folder(folder: &Path) -> io::Result<Option<File>> {
    std::fs::create_dir_all(folder)?;
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(folder.join(LOCK))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

fn read_list(folder: &Path) -> Result<Option<SavedQueue>> {
    match std::fs::read(folder.join(LIST)) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn snapshot_path(folder: &Path, id: u64) -> PathBuf {
    folder.join(format!("job-{id}.stage.json"))
}

/// Marks a job that was running when its program ended.
fn interrupt(job: &mut RenderJob) {
    if job.partial.as_deref().is_some_and(remove_partial) {
        job.partial = None;
    }
    if job.state == JobState::Running {
        job.state = JobState::Interrupted;
        job.message = None;
        job.progress = JobProgress::default();
    }
}

fn partial_path(output: &Path, id: u64) -> PathBuf {
    let stem = output.file_stem().unwrap_or_default().to_string_lossy();
    // Folders of images have no extension.
    let extension = output
        .extension()
        .map_or("images".into(), |extension| extension.to_string_lossy());
    let process = std::process::id();
    output.with_file_name(format!("{stem}.stage-{process}-{id}.partial.{extension}"))
}

/// Deletes an unfinished video or folder of images. The name is checked because it comes from a
/// file, and a folder loses only images. False when it is still there.
fn remove_partial(path: &Path) -> bool {
    let ours = path.file_name().is_some_and(|name| {
        let name = name.to_string_lossy();
        name.contains(".stage-") && name.contains(".partial.")
    });
    if ours && path.is_dir() {
        for entry in std::fs::read_dir(path).into_iter().flatten().flatten() {
            let file = entry.path();
            let extension = file.extension().unwrap_or_default();
            if extension == "png" || extension == "exr" {
                let _ = std::fs::remove_file(&file);
            }
        }
        return std::fs::remove_dir(path).is_ok();
    }
    !ours || std::fs::remove_file(path).is_ok() || !path.exists()
}

fn kept_existing(wanted: &Path) -> String {
    let name = wanted.file_name().unwrap_or_default().to_string_lossy();
    format!("{name} already exists or is reserved, so this export gets another name")
}

fn same_path(a: &Path, b: &Path) -> bool {
    if cfg!(any(windows, target_os = "macos")) {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    } else {
        a == b
    }
}

fn output_path(project: &StageProject) -> Result<PathBuf> {
    let export = &project.export;
    let path = PathBuf::from(normalize_output_path(&export.output_path, export.codec));
    if path.as_os_str().is_empty() || path.file_name().is_none() {
        bail!("Choose where to save the video");
    }
    let images = export.codec.is_image_sequence();
    if path.is_dir() && !images {
        bail!("{} is a folder, add a file name", path.display());
    }
    let mut path = std::path::absolute(path)?;
    if path.extension().is_none() && !images {
        path.set_extension(export.codec.extension());
    }
    // The deepest folder that exists shows whether the drive is there.
    if !path.ancestors().skip(1).any(Path::is_dir) {
        bail!("{} is not available", path.display());
    }
    Ok(path)
}

/// The queue may continue from another working folder.
fn use_absolute_paths(project: &mut StageProject) {
    let absolute = |path: &str| {
        std::path::absolute(path)
            .map_or_else(|_| path.to_owned(), |path| path.display().to_string())
    };
    for clip in &mut project.clips {
        if clip.source_kind != ClipSourceKind::Demo {
            clip.path = absolute(&clip.path);
        }
    }
    for pack in &mut project.resource_packs {
        if Path::new(&pack.filename).exists() {
            pack.filename = absolute(&pack.filename);
        }
    }
    if let Some(world) = &mut project.saved_world
        && let Ok(path) = std::path::absolute(&*world)
    {
        *world = path;
    }
}

/// Files that a project needs and that are not there, as messages for the user.
pub fn missing_inputs(project: &StageProject) -> Vec<String> {
    let clips = project
        .clips
        .iter()
        .filter(|clip| clip.enabled && clip.source_kind != ClipSourceKind::Demo)
        .map(|clip| ("clip", clip.name.clone(), PathBuf::from(&clip.path)));
    let packs = project
        .resource_packs
        .iter()
        .filter(|pack| pack.enabled && !pack.is_vanilla)
        .map(|pack| {
            (
                "resource pack",
                pack.name.clone(),
                PathBuf::from(&pack.filename),
            )
        })
        // Sample entries of the demo have no real files.
        .filter(|(_, _, path)| path.is_absolute());
    let world = project
        .saved_world
        .iter()
        .map(|path| ("world", String::new(), path.clone()));
    let missing: Vec<String> = clips
        .chain(packs)
        .chain(world)
        .filter(|(_, _, path)| !path.exists())
        .map(|(kind, name, path)| {
            let space = if name.is_empty() { "" } else { " " };
            format!("The {kind}{space}{name} is missing: {}", path.display())
        })
        .collect();
    if missing.len() <= 3 {
        return missing;
    }
    let more = missing.len() - 3;
    let mut shown = missing;
    shown.truncate(3);
    shown.push(format!("{more} more files are missing"));
    shown
}

#[cfg(test)]
#[path = "render_queue_tests.rs"]
mod tests;
