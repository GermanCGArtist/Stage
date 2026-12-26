//! The Render queue window, and rendering while the editor is in use.

use std::path::Path;
use std::time::Duration;

use eframe::egui::{
    self, Color32, ColorImage, Margin, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use stage_session::render_queue::{JobState, QueueEvent, RenderJob, RenderQueue};
use stage_session::video_export::ExportInput;
use stage_ui::{self as theme, ButtonTone, Icon, Palette, icon_button};

use crate::StageApp;

pub(crate) struct QueueView {
    pub queue: RenderQueue,
    pub open: bool,
    picture: Option<(u64, TextureHandle)>,
    /// The user has to confirm that Stage closes during a render.
    asking_to_close: bool,
    close_anyway: bool,
}

enum Action {
    Pause(bool),
    ClearFinished,
    Cancel(u64),
    Restart(u64),
    Remove(u64),
    Show(u64),
}

impl QueueView {
    pub fn new(open: bool) -> Self {
        // Tests leave the user's queue alone.
        let queue = if cfg!(test) {
            let root = std::env::temp_dir().join(format!("stage-gui-test-{}", std::process::id()));
            RenderQueue::open_at(&root, "editor")
        } else {
            RenderQueue::open("editor")
        };
        Self {
            queue,
            open,
            picture: None,
            asking_to_close: false,
            close_anyway: false,
        }
    }

    /// The bar for the toolbar: how far the running job is and how many wait.
    pub fn progress(&self) -> Option<(f32, String)> {
        let running = self.running()?;
        let done = fraction(running);
        let waiting = self.waiting();
        let more = if waiting > 0 {
            format!(" +{waiting}")
        } else {
            String::new()
        };
        Some((done, format!("Export {:.0}%{more}", done * 100.0)))
    }

    fn running(&self) -> Option<&RenderJob> {
        self.queue
            .jobs()
            .iter()
            .find(|job| job.state == JobState::Running)
    }

    fn waiting(&self) -> usize {
        self.queue
            .jobs()
            .iter()
            .filter(|job| job.state == JobState::Pending)
            .count()
    }
}

fn fraction(job: &RenderJob) -> f32 {
    job.progress.frame as f32 / job.total_frames.max(1) as f32
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

impl StageApp {
    /// Adds the project as it is now to the render queue.
    /// When `freeze_viewport` is true, unloads and freezes the viewport scene to free VRAM.
    pub(crate) fn queue_export(&mut self, freeze_viewport: bool) {
        let ffmpeg = self.export_state.custom_ffmpeg_path.clone();
        let paused = self.render.queue.is_paused();
        match self.render.queue.add(&self.project, ffmpeg) {
            Ok(job) => {
                let name = file_name(&job.output);
                if freeze_viewport {
                    self.freeze_viewport();
                }
                self.status_notice = Some(if paused && freeze_viewport {
                    format!("Added {name} (viewport unloaded). The render queue is paused")
                } else if paused {
                    format!("Added {name}. The render queue is paused")
                } else if freeze_viewport {
                    format!("Added {name} to the render queue (viewport unloaded to free VRAM)")
                } else {
                    format!("Added {name} to the render queue")
                });
                self.show_export_modal = false;
                self.render.open = true;
            }
            Err(error) => self.status_notice = Some(format!("Not added: {error:#}")),
        }
    }

    pub(crate) fn freeze_viewport(&mut self) {
        self.playing = false;
        self.viewport_frozen = true;
        if let Some(session) = &mut self.session {
            session.unload_viewport();
        }
    }

    pub(crate) fn resume_viewport(&mut self) {
        if !self.viewport_frozen {
            return;
        }
        self.viewport_frozen = false;
        let show_demo =
            self.project.is_demo_project() && self.project.clips.iter().any(|clip| clip.enabled);
        if let Some(session) = &mut self.session {
            session.resume_viewport(show_demo);
        }
    }

    pub(crate) fn poll_render_queue(&mut self, ctx: &egui::Context) {
        let ffmpeg = self.export_state.custom_ffmpeg_path.clone();
        let session = self.session.as_ref();
        let events = self.render.queue.poll(|project| match session {
            // Loaded textures and known encoders save a job from finding them again.
            Some(session) => session.export_input(project, ffmpeg),
            None => ExportInput::new(ffmpeg),
        });
        let mut finished_any = false;
        for event in events {
            let QueueEvent::Finished(id) = event else {
                continue;
            };
            finished_any = true;
            let Some(job) = self.render.queue.job(id) else {
                continue;
            };
            let name = file_name(&job.output);
            self.status_notice = Some(match job.state {
                JobState::Completed => format!("Finished {name}"),
                JobState::Cancelled => format!("Cancelled {name}"),
                _ => format!(
                    "{name} failed: {}",
                    job.message.as_deref().unwrap_or("unknown error")
                ),
            });
        }
        if finished_any && self.viewport_frozen && !self.render.queue.is_busy() {
            self.resume_viewport();
        }
        if let Some(problem) = self.render.queue.take_problem() {
            self.status_notice = Some(problem);
        }
        if self.render.queue.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }

    pub(crate) fn show_render_queue(&mut self, ctx: &egui::Context, palette: &Palette) {
        self.confirm_close(ctx, palette);
        if !self.render.open {
            return;
        }
        self.render.update_picture(ctx);
        let mut open = true;
        let mut action = None;
        let screen = ctx.screen_rect();
        let width = 430.0_f32.min(screen.width() - 40.0);
        egui::Window::new(RichText::new("Render queue").size(12.5).strong())
            .id(egui::Id::new("stage_render_queue"))
            .open(&mut open)
            .default_pos(egui::pos2(screen.right() - width - 30.0, 60.0))
            .default_size(Vec2::new(width, 380.0))
            .min_width(280.0)
            .max_height(screen.height() - 90.0)
            .resizable(true)
            .collapsible(true)
            .frame(
                egui::Frame::window(ctx.style().as_ref())
                    .fill(palette.panel)
                    .stroke(Stroke::new(1.0_f32, palette.border_hi))
                    .corner_radius(ctx.style().visuals.window_corner_radius)
                    .inner_margin(Margin::same(10)),
            )
            .show(ctx, |ui| action = self.render.contents(ui, palette));
        self.render.open = open;
        if let Some(action) = action {
            self.run_queue_action(action);
        }
    }

    fn run_queue_action(&mut self, action: Action) {
        let queue = &mut self.render.queue;
        let result = match action {
            Action::Pause(paused) => {
                queue.set_paused(paused);
                Ok(())
            }
            Action::ClearFinished => {
                queue.remove_finished();
                Ok(())
            }
            Action::Cancel(id) => queue.cancel(id),
            Action::Restart(id) => queue.restart(id),
            Action::Remove(id) => queue.remove(id),
            Action::Show(id) => queue.job(id).map_or(Ok(()), |job| {
                show_in_folder(&job.output).map_err(Into::into)
            }),
        };
        if let Err(error) = result {
            self.status_notice = Some(format!("Render queue: {error:#}"));
        }
    }

    fn confirm_close(&mut self, ctx: &egui::Context, palette: &Palette) {
        let render = &mut self.render;
        if ctx.input(|i| i.viewport().close_requested())
            && render.queue.is_rendering()
            && !render.close_anyway
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            render.asking_to_close = true;
        }
        if !render.asking_to_close {
            return;
        }
        if !render.queue.is_rendering() {
            render.asking_to_close = false;
            return;
        }
        let mut close = false;
        let mut stay = false;
        let shown = theme::dialog(
            ctx,
            palette,
            "stage_close",
            "Stop rendering and close?",
            400.0,
            |ui| {
                ui.label(
                    "A video is still rendering. You can restart it from its first frame the \
                     next time you open Stage. Waiting jobs are kept.",
                );
            },
            |ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    stay = theme::term_button(ui, palette, "Keep rendering", ButtonTone::Cta)
                        .clicked();
                    close = theme::term_button(ui, palette, "Stop and close", ButtonTone::Danger)
                        .clicked();
                });
            },
        );
        render.asking_to_close = shown && !stay && !close;
        if close {
            render.close_anyway = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl QueueView {
    fn update_picture(&mut self, ctx: &egui::Context) {
        let Some(picture) = self.queue.take_picture() else {
            return;
        };
        let size = [picture.width as usize, picture.height as usize];
        if picture.rgba.len() != size[0] * size[1] * 4 || size.contains(&0) {
            return;
        }
        let image = ColorImage::from_rgba_unmultiplied(size, &picture.rgba);
        match &mut self.picture {
            Some((job, texture)) => {
                *job = picture.job;
                texture.set(image, TextureOptions::LINEAR);
            }
            None => {
                let texture = ctx.load_texture("stage_render_queue", image, TextureOptions::LINEAR);
                self.picture = Some((picture.job, texture));
            }
        }
    }

    fn contents(&self, ui: &mut egui::Ui, palette: &Palette) -> Option<Action> {
        let mut action = None;
        let jobs = self.queue.jobs();
        if jobs.is_empty() {
            ui.set_min_width(ui.available_width());
            ui.add_space(12.0);
            ui.label(RichText::new("No exports yet").strong());
            ui.label(
                RichText::new("Add one with Export. You can keep editing while it renders.")
                    .size(11.0)
                    .color(palette.ink_dim),
            );
            ui.add_space(12.0);
            return None;
        }
        ui.horizontal_wrapped(|ui| {
            let (label, hint, tone) = if self.queue.is_paused() {
                ("Resume", "Start the waiting jobs", ButtonTone::Cta)
            } else {
                (
                    "Pause",
                    "Finish the current job, then wait",
                    ButtonTone::Secondary,
                )
            };
            if theme::term_button_compact(ui, palette, label, tone)
                .on_hover_text(hint)
                .clicked()
            {
                action = Some(Action::Pause(!self.queue.is_paused()));
            }
            let finished = jobs.iter().any(|job| job.state == JobState::Completed);
            if finished
                && theme::term_button_compact(ui, palette, "Clear finished", ButtonTone::Subtle)
                    .on_hover_text("Remove finished jobs from this list. The videos stay")
                    .clicked()
            {
                action = Some(Action::ClearFinished);
            }
            let waiting = self.waiting();
            let text = match (self.queue.is_paused(), waiting) {
                (true, 0) => "Paused".to_owned(),
                (true, waiting) => format!("Paused, {waiting} waiting"),
                (false, 0) => String::new(),
                (false, waiting) => format!("{waiting} waiting"),
            };
            ui.label(RichText::new(text).size(11.0).color(palette.ink_dim));
        });
        ui.add_space(4.0);
        egui::ScrollArea::vertical()
            .id_salt("render_queue_jobs")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.set_width(ui.available_width() - 8.0);
                for job in jobs {
                    ui.push_id(job.id, |ui| {
                        if let Some(chosen) = self.row(ui, palette, job) {
                            action = Some(chosen);
                        }
                    });
                }
            });
        action
    }

    fn row(&self, ui: &mut egui::Ui, palette: &Palette, job: &RenderJob) -> Option<Action> {
        let mut action = None;
        let (state, color) = state_label(job.state, palette);
        egui::Frame::new()
            .fill(palette.surface)
            .stroke(Stroke::new(1.0_f32, palette.border))
            .corner_radius(theme::radius(ui))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        action = buttons(ui, palette, job);
                        ui.label(RichText::new(state).size(11.0).color(color));
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            let name = RichText::new(file_name(&job.output)).strong();
                            ui.add(egui::Label::new(name).truncate())
                                .on_hover_text(job.output.display().to_string());
                        });
                    });
                });
                let details = format!(
                    "{} · {} × {}, {} fps · {} · {}",
                    job.name,
                    job.width,
                    job.height,
                    job.fps,
                    job.codec,
                    job.renderer.label()
                );
                let details = RichText::new(details).size(10.5).color(palette.ink_dim);
                ui.add(egui::Label::new(details).wrap());
                if job.state == JobState::Running {
                    self.progress_of(ui, palette, job);
                }
                if let Some(message) = &job.message {
                    let color = if job.state == JobState::Failed {
                        palette.danger
                    } else {
                        palette.ink_dim
                    };
                    let message = RichText::new(message).size(10.5).color(color);
                    ui.add(egui::Label::new(message).wrap());
                }
            });
        ui.add_space(4.0);
        action
    }

    fn progress_of(&self, ui: &mut egui::Ui, palette: &Palette, job: &RenderJob) {
        let progress = &job.progress;
        ui.add_space(2.0);
        if let Some((_, texture)) = self.picture.as_ref().filter(|(id, _)| *id == job.id) {
            let size = texture.size_vec2();
            let width = ui.available_width().min(320.0);
            let (rect, _) =
                ui.allocate_exact_size(Vec2::new(width, width * size.y / size.x), Sense::hover());
            let uv = Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));
            ui.painter().image(texture.id(), rect, uv, Color32::WHITE);
        }
        let width = ui.available_width();
        let (part, label) = if progress.finishing {
            (None, "Finishing the file".to_owned())
        } else if progress.frame == 0 {
            (None, "Preparing the scene".to_owned())
        } else {
            let label = format!("{}/{} frames", progress.frame, job.total_frames);
            (Some(fraction(job)), label)
        };
        theme::progress_bar(ui, palette, part, &label, palette.warn, width, 16.0);
        if progress.fps > 0.0 && !progress.finishing {
            let text = format!(
                "{:.1} fps · {} left · {}",
                progress.fps,
                duration(progress.eta_secs),
                progress.encoder
            );
            ui.label(RichText::new(text).size(10.5).color(palette.ink_dim));
        }
    }
}

fn duration(secs: f32) -> String {
    let secs = secs.max(0.0).round() as u64;
    if secs >= 3600 {
        format!("{} h {} min", secs / 3600, secs % 3600 / 60)
    } else if secs >= 60 {
        format!("{} min {} s", secs / 60, secs % 60)
    } else {
        format!("{secs} s")
    }
}

fn state_label(state: JobState, palette: &Palette) -> (&'static str, Color32) {
    match state {
        JobState::Pending => ("Waiting", palette.ink_dim),
        JobState::Running => ("Rendering", palette.focus),
        JobState::Completed => ("Finished", palette.mr),
        JobState::Failed => ("Failed", palette.danger),
        JobState::Cancelled => ("Cancelled", palette.ink_dim),
        JobState::Interrupted => ("Interrupted", palette.warn),
    }
}

fn buttons(ui: &mut egui::Ui, palette: &Palette, job: &RenderJob) -> Option<Action> {
    let mut action = None;
    let open = matches!(job.state, JobState::Pending | JobState::Running);
    if job.state != JobState::Running
        && icon_button(ui, palette, Icon::Trash, "Remove", "", ButtonTone::Quiet)
            .on_hover_text("Remove from this list. A finished video stays")
            .clicked()
    {
        action = Some(Action::Remove(job.id));
    }
    if open && theme::term_button_compact(ui, palette, "Cancel", ButtonTone::Subtle).clicked() {
        action = Some(Action::Cancel(job.id));
    }
    if job.state.can_restart()
        && theme::term_button_compact(ui, palette, "Restart", ButtonTone::Secondary)
            .on_hover_text("Render again from the first frame")
            .clicked()
    {
        action = Some(Action::Restart(job.id));
    }
    if job.state == JobState::Completed
        && icon_button(
            ui,
            palette,
            Icon::Folder,
            "Show in folder",
            "",
            ButtonTone::Quiet,
        )
        .clicked()
    {
        action = Some(Action::Show(job.id));
    }
    action
}

fn show_in_folder(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt as _;
        std::process::Command::new("explorer")
            .raw_arg(format!("/select,\"{}\"", path.display()))
            .spawn()?;
    }
    #[cfg(target_os = "macos")]
    std::process::Command::new("open")
        .arg("-R")
        .arg(path)
        .spawn()?;
    #[cfg(not(any(windows, target_os = "macos")))]
    std::process::Command::new("xdg-open")
        .arg(path.parent().unwrap_or(path))
        .spawn()?;
    Ok(())
}
