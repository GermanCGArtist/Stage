//! Opening projects and reloading clips without stopping the editor.
//!
//! A project replaces the current one as soon as its clips are known, so cameras and the timeline
//! can be edited while terrain loads. Until its scene is complete the previous project and its
//! scene are kept, and a failed load can go back to them.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use eframe::egui::{self, Align2, Margin, RichText, Vec2};
use stage_session::{LoadEvent, LoadPhase, LoadedScene, SceneLoad, SessionEngine};
use stage_types::{FlashbackClipRef, StageProject};
use stage_ui::{self as theme, Palette};
use stage_ui_timeline::TimelineUiState;

use crate::StageApp;

/// The project that was open before the one being loaded.
struct Previous {
    project: StageProject,
    file: Option<PathBuf>,
    timeline: TimelineUiState,
    selection: (usize, usize, usize),
}

enum Purpose {
    /// Opens another project. `next` holds it until its clips are known.
    Open {
        next: Option<(Box<StageProject>, Option<PathBuf>)>,
        place_cameras: bool,
        previous: Option<Box<Previous>>,
    },
    /// Rebuilds the scene after clips or terrain of the current project changed.
    Refresh,
}

pub(crate) struct Loading {
    job: Option<SceneLoad>,
    purpose: Purpose,
    name: String,
    phase: LoadPhase,
    started: Instant,
    error: Option<String>,
    /// The project already has what the load found out about its clips.
    details_applied: bool,
}

/// Inputs of the scene that is on screen, to undo a change that cannot be loaded.
#[derive(Clone, Default)]
pub(crate) struct SceneInputs {
    clips: Vec<FlashbackClipRef>,
    saved_world: Option<PathBuf>,
}

impl SceneInputs {
    pub fn of(project: &StageProject) -> Self {
        Self {
            clips: project.clips.clone(),
            saved_world: project.saved_world.clone(),
        }
    }
}

impl StageApp {
    /// True while the viewport cannot show the current project yet.
    pub(crate) fn scene_pending(&self) -> bool {
        self.loading
            .as_ref()
            .is_some_and(|loading| matches!(loading.purpose, Purpose::Open { next: None, .. }))
    }

    pub(crate) fn is_loading(&self) -> bool {
        self.loading
            .as_ref()
            .is_some_and(|loading| loading.job.is_some())
    }

    /// Progress of a load that has not taken over the viewport.
    pub(crate) fn background_load(&self) -> Option<LoadPhase> {
        self.loading
            .as_ref()
            .filter(|loading| loading.job.is_some())
            .map(|loading| loading.phase)
    }

    pub(crate) fn open_project(
        &mut self,
        project: StageProject,
        file: Option<PathBuf>,
        place_cameras: bool,
    ) {
        self.autosave.forget_opening();
        let previous = match self.loading.take().map(|loading| loading.purpose) {
            // The project on screen never got its scene; go back to the one that has it.
            Some(Purpose::Open { previous, .. }) => previous,
            _ => None,
        };
        let name = project.name.clone();
        self.begin(
            &project.clone(),
            place_cameras,
            name,
            Purpose::Open {
                next: Some((Box::new(project), file)),
                place_cameras,
                previous,
            },
        );
    }

    /// Applies changed clips or terrain to the scene.
    pub(crate) fn refresh_scene(&mut self) {
        self.playing = false;
        let purpose = if self.scene_pending()
            && let Some(Purpose::Open { previous, .. }) =
                self.loading.take().map(|loading| loading.purpose)
        {
            // The project is still opening: start over with its current clips.
            Purpose::Open {
                next: None,
                place_cameras: false,
                previous,
            }
        } else {
            Purpose::Refresh
        };
        let project = self.project.clone();
        let name = project.name.clone();
        self.begin(&project, false, name, purpose);
    }

    fn begin(&mut self, project: &StageProject, cameras: bool, name: String, purpose: Purpose) {
        let mut loading = Loading {
            job: None,
            purpose,
            name,
            phase: LoadPhase::Clips(0, 0),
            started: Instant::now(),
            error: None,
            details_applied: false,
        };
        match self
            .session
            .as_ref()
            .map(|s| s.begin_load(project, cameras))
        {
            Some(Ok(job)) => {
                loading.job = Some(job);
                self.loading = Some(loading);
            }
            Some(Err(error)) => {
                self.loading = Some(loading);
                self.load_failed(format!("{error:#}"));
            }
            None => {
                // Without a graphics device there is no scene to build.
                self.loading = Some(loading);
                self.become_editable();
                self.loading = None;
            }
        }
    }

    pub(crate) fn poll_loading(&mut self, ctx: &egui::Context) {
        loop {
            let Some(event) = self
                .loading
                .as_ref()
                .and_then(|loading| loading.job.as_ref())
                .and_then(SceneLoad::poll)
            else {
                break;
            };
            match event {
                LoadEvent::Phase(phase) => {
                    if let Some(loading) = &mut self.loading {
                        loading.phase = phase;
                    }
                }
                LoadEvent::Editable(details) => {
                    // A refreshed project keeps its scene until the new one is complete.
                    if self.become_editable() {
                        details.apply(&mut self.project);
                        self.timeline.history.reset(&self.project);
                        self.autosave.opened(self.timeline.history.document());
                        if let Some(loading) = &mut self.loading {
                            loading.details_applied = true;
                        }
                    }
                }
                LoadEvent::Finished(result) => match *result {
                    Ok(scene) => self.finish_load(scene),
                    Err(error) => self.load_failed(format!("{error:#}")),
                },
            }
        }
        if self.is_loading() {
            ctx.request_repaint_after(Duration::from_millis(40));
        }
    }

    /// Makes the project being opened the current one. False when there is none waiting.
    fn become_editable(&mut self) -> bool {
        let waiting = self
            .loading
            .as_ref()
            .is_some_and(|loading| matches!(loading.purpose, Purpose::Open { next: Some(_), .. }));
        if waiting {
            self.autosave_now();
        }
        let Some(Loading {
            purpose: Purpose::Open { next, previous, .. },
            ..
        }) = &mut self.loading
        else {
            return false;
        };
        let Some((project, file)) = next.take() else {
            return false;
        };
        let replaced = Previous {
            project: std::mem::replace(&mut self.project, *project),
            file: std::mem::replace(&mut self.project_file_path, file),
            timeline: std::mem::take(&mut self.timeline),
            selection: (
                self.selected_clip_idx,
                self.selected_camera_idx,
                self.selected_keyframe_idx,
            ),
        };
        previous.get_or_insert_with(|| Box::new(replaced));
        self.file_seen = self.file_state();
        self.selected_clip_idx = 0;
        self.selected_camera_idx = 0;
        self.selected_keyframe_idx = 0;
        self.playing = false;
        self.timeline.history.reset(&self.project);
        self.viewport.follow_director();
        self.show_mub_modal = false;
        self.mub_modal_state.load_error = None;
        self.status_notice = None;
        true
    }

    fn finish_load(&mut self, scene: LoadedScene) {
        let Some(loading) = self.loading.take() else {
            return;
        };
        let opened = matches!(loading.purpose, Purpose::Open { .. });
        let details = scene.details.clone();
        let mut notice = scene.summary.clone();
        if !scene.problems.is_empty() {
            for problem in &scene.problems {
                tracing::warn!("{problem}");
            }
            notice = match scene.problems.as_slice() {
                [only] => only.clone(),
                [first, rest @ ..] => format!("{first} (and {} more, see the log)", rest.len()),
                [] => notice,
            };
        }
        let installed = self
            .session
            .as_mut()
            .map_or(Ok(()), |session| session.install_scene(scene));
        if let Err(error) = installed {
            self.loading = Some(Loading {
                job: None,
                ..loading
            });
            self.load_failed(format!("{error:#}"));
            return;
        }
        self.viewport_frozen = false;
        if !loading.details_applied {
            details.apply(&mut self.project);
            self.timeline.history.absorb(&self.project);
        }
        self.scene_inputs = SceneInputs::of(&self.project);
        self.forget_map();
        self.player_jump_idx = 0;
        // Leave the view alone when the user already looked around while loading.
        if opened && !self.viewport.has_manual_view() {
            let anchor = self
                .session
                .as_ref()
                .map(SessionEngine::world_spawn_or_center);
            if let Some(anchor) = anchor {
                self.viewport.focus_world_anchor(anchor, &self.project);
            }
        }
        if let Some(bench) = &mut self.benchmark {
            bench.opened();
        }
        if std::mem::take(&mut self.jump_player_when_loaded) {
            self.jump_to_next_player();
        }
        tracing::info!(
            "Scene ready after {:.1} s",
            loading.started.elapsed().as_secs_f32()
        );
        self.status_notice = Some(notice);
    }

    fn load_failed(&mut self, error: String) {
        tracing::error!("Loading failed: {error}");
        let Some(loading) = &mut self.loading else {
            return;
        };
        loading.job = None;
        match &loading.purpose {
            // The new project is already being edited: let the user decide in the viewport.
            Purpose::Open { next: None, .. } => loading.error = Some(error),
            Purpose::Open { .. } => {
                let notice = format!("Could not open {}: {error}", loading.name);
                self.mub_modal_state.load_error = Some(notice.clone());
                self.status_notice = Some(notice);
                self.loading = None;
            }
            Purpose::Refresh => {
                self.project.clips.clone_from(&self.scene_inputs.clips);
                self.project
                    .saved_world
                    .clone_from(&self.scene_inputs.saved_world);
                self.selected_clip_idx = self
                    .selected_clip_idx
                    .min(self.project.clips.len().saturating_sub(1));
                self.timeline.history.absorb(&self.project);
                self.status_notice = Some(format!("The change was undone: {error}"));
                self.loading = None;
            }
        }
    }

    fn retry_load(&mut self) {
        let Some(Loading {
            purpose: Purpose::Open { place_cameras, .. },
            ..
        }) = &self.loading
        else {
            return;
        };
        // Cameras exist by now unless the first attempt failed before placing them.
        let place_cameras = *place_cameras && self.project.camera_tracks.is_empty();
        let project = self.project.clone();
        let file = self.project_file_path.clone();
        self.open_project(project, file, place_cameras);
    }

    /// Goes back to the project that was open before, whose scene is still loaded.
    fn return_to_previous(&mut self) {
        let Some(Loading {
            purpose: Purpose::Open { previous, .. },
            ..
        }) = self.loading.take()
        else {
            return;
        };
        if let Some(previous) = previous {
            self.project = previous.project;
            self.project_file_path = previous.file;
            self.file_seen = self.file_state();
            self.timeline = previous.timeline;
            (
                self.selected_clip_idx,
                self.selected_camera_idx,
                self.selected_keyframe_idx,
            ) = previous.selection;
            self.playing = false;
            self.viewport.follow_director();
            self.status_notice = Some(format!("Back to {}", self.project.name));
        }
    }

    /// Card over the viewport while the current project has no scene.
    pub(crate) fn show_loading_card(
        &mut self,
        ctx: &egui::Context,
        palette: &Palette,
        viewport: egui::Rect,
    ) {
        let Some(loading) = &self.loading else {
            return;
        };
        if !self.scene_pending() {
            return;
        }
        let (mut retry, mut back) = (false, false);
        let width = 320.0_f32.min(viewport.width() - 24.0).max(120.0);
        egui::Area::new(egui::Id::new("scene_loading"))
            .pivot(Align2::CENTER_CENTER)
            .fixed_pos(viewport.center())
            .constrain_to(viewport)
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                theme::term_box(
                    ui,
                    palette.surface,
                    palette.border_hi,
                    Margin::same(14),
                    |ui| {
                        ui.set_width(width - 28.0);
                        let title = if loading.error.is_some() {
                            format!("Could not load {}", loading.name)
                        } else {
                            format!("Loading {}", loading.name)
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(title).size(13.0).strong().color(palette.ink),
                            )
                            .truncate(),
                        );
                        ui.add_space(6.0);
                        if let Some(error) = &loading.error {
                            egui::ScrollArea::vertical()
                                .max_height((viewport.height() - 130.0).clamp(30.0, 160.0))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(error).size(11.0).color(palette.danger));
                                });
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                retry = ui.button("Try again").clicked();
                                back = ui.button("Return to the previous project").clicked();
                            });
                        } else {
                            theme::progress_bar(
                                ui,
                                palette,
                                loading.phase.fraction(),
                                &loading.phase.label(),
                                palette.focus,
                                width - 28.0,
                                20.0,
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("Cameras and the timeline are ready to edit.")
                                    .size(11.0)
                                    .color(palette.ink_dim),
                            );
                            if ui.button("Cancel").clicked() {
                                back = true;
                            }
                        }
                    },
                );
            });
        // Keep the card centred while the window is resized.
        if viewport.size() == Vec2::ZERO {
            ctx.request_repaint();
        }
        if retry {
            self.retry_load();
        } else if back {
            self.return_to_previous();
        }
    }
}
