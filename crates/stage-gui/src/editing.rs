//! Edits that the timeline, the shortcuts and other programs make through shared commands.

use stage_edit::{Applied, Author, EditCommand, EditError, EditGroup, KeySpec, KeyValues, USER};
use stage_types::{FlashbackClipRef, ResourcePackEntry};

use crate::*;

/// Parts of a project whose files the scene has to read again after a change.
struct Sources {
    clips: Vec<FlashbackClipRef>,
    saved_world: Option<PathBuf>,
    packs: Vec<ResourcePackEntry>,
}

impl StageApp {
    fn sources(&self) -> Sources {
        Sources {
            clips: self.project.clips.clone(),
            saved_world: self.project.saved_world.clone(),
            packs: self.project.resource_packs.clone(),
        }
    }

    /// Applies commands as one undo step and brings the scene and the selection up to date.
    pub(crate) fn apply_edits(
        &mut self,
        group: &EditGroup,
        author: Author,
    ) -> Result<Applied, EditError> {
        let before = self.sources();
        let applied = self
            .timeline
            .history
            .apply(&mut self.project, group, author)?;
        if !applied.changed.is_empty() {
            self.after_edit(&before);
        }
        Ok(applied)
    }

    /// Runs one command for the user. Explains in the status bar why it did not work.
    pub(crate) fn command(&mut self, label: &str, command: EditCommand) -> Option<Applied> {
        match self.apply_edits(&EditGroup::new(label, vec![command]), USER) {
            Ok(applied) => Some(applied),
            Err(error) => {
                let message = match error {
                    EditError::Invalid { message, .. } => message,
                    conflict => conflict.to_string(),
                };
                let mut letters = message.chars();
                self.status_notice = letters
                    .next()
                    .map(|first| first.to_uppercase().chain(letters).collect());
                None
            }
        }
    }

    fn after_edit(&mut self, before: &Sources) {
        let last = |len: usize| len.saturating_sub(1);
        self.selected_clip_idx = self.selected_clip_idx.min(last(self.project.clips.len()));
        self.selected_camera_idx = self
            .selected_camera_idx
            .min(last(self.project.camera_tracks.len()));
        let keys = self
            .project
            .camera_tracks
            .get(self.selected_camera_idx)
            .map_or(0, |track| track.keyframes.len());
        self.selected_keyframe_idx = self.selected_keyframe_idx.min(last(keys));
        if self.project.clips != before.clips || self.project.saved_world != before.saved_world {
            self.refresh_scene();
        } else if self.project.resource_packs != before.packs {
            self.reload_resource_packs_async();
        }
    }

    pub(crate) fn restore_edit(&mut self, redo: bool) -> bool {
        let before = self.sources();
        let cameras = (
            self.project.camera_tracks.clone(),
            self.project.camera_cuts.clone(),
        );
        let history = &mut self.timeline.history;
        let changed = if redo {
            history.redo(&mut self.project)
        } else {
            history.undo(&mut self.project)
        };
        if changed {
            self.timeline.clear_selection();
            self.after_edit(&before);
            if cameras.0 != self.project.camera_tracks || cameras.1 != self.project.camera_cuts {
                self.playing = false;
                self.viewport.follow_director();
            }
        }
        changed
    }

    pub(crate) fn camera_id(&self, index: usize) -> String {
        self.project
            .camera_tracks
            .get(index)
            .map(|track| track.id.clone())
            .unwrap_or_default()
    }

    fn key_id(&self, track: usize, key: usize) -> String {
        self.project
            .camera_tracks
            .get(track)
            .and_then(|track| track.keyframes.get(key))
            .map(|key| key.id.clone())
            .unwrap_or_default()
    }

    pub(crate) fn key_index(&self, track: usize, id: &str) -> usize {
        self.project
            .camera_tracks
            .get(track)
            .and_then(|track| track.keyframes.iter().position(|key| key.id == id))
            .unwrap_or_default()
    }

    pub(crate) fn add_camera(&mut self) {
        self.playing = false;
        let values = KeyValues::from(self.viewport.current_camera_pose(&self.project));
        let time_secs = self.project.timeline.playhead_secs;
        let camera = stage_edit::CameraSpec {
            keyframes: vec![KeySpec { time_secs, values }],
            ..Default::default()
        };
        if self
            .command("new camera", EditCommand::AddCamera { camera })
            .is_some()
        {
            let index = self.project.camera_tracks.len() - 1;
            self.select_camera(index, 0, true);
            self.timeline.selection = Some(TimelineSelection::Camera(index));
            self.timeline.reveal_camera = Some(index);
            self.status_notice = Some(format!(
                "Created {}",
                self.project.camera_tracks[index].name
            ));
        }
    }

    pub(crate) fn add_keyframe_at_playhead(&mut self) {
        self.playing = false;
        let track = self.selected_camera_idx;
        if self.project.camera_tracks.get(track).is_none() {
            self.status_notice = Some("Create a camera to capture a keyframe".into());
            return;
        }
        let command = EditCommand::SetKeyframe {
            camera: self.camera_id(track),
            time_secs: self.project.timeline.playhead_secs,
            values: self.viewport.current_camera_pose(&self.project).into(),
        };
        if let Some(applied) = self.command("keyframe", command) {
            let index = self.key_index(track, &applied.results[0].keyframes[0]);
            self.selected_keyframe_idx = index;
            self.timeline.selection = Some(TimelineSelection::Key(track, index));
            self.timeline.reveal_camera = Some(track);
            self.status_notice = Some(format!(
                "Captured keyframe at {:.2}s",
                self.project.camera_tracks[track].keyframes[index].time_secs
            ));
        }
    }

    pub(crate) fn add_cut_at_playhead(&mut self) {
        self.playing = false;
        let track = self.selected_camera_idx;
        if self.project.camera_tracks.get(track).is_none() {
            self.status_notice = Some("Create a camera before cutting to it".into());
            return;
        }
        let command = EditCommand::CutToCamera {
            camera: self.camera_id(track),
            time_secs: self.project.timeline.playhead_secs,
        };
        if let Some(applied) = self.command("cut", command) {
            let cut = &applied.results[0].cut;
            self.timeline.selection = self
                .project
                .camera_cuts
                .iter()
                .position(|other| Some(&other.id) == cut.as_ref())
                .map(TimelineSelection::Cut);
            self.viewport.follow_director();
            self.status_notice = Some("Assigned the selected camera at the playhead".into());
        }
    }

    pub(crate) fn delete_timeline_item(&mut self, item: TimelineSelection) {
        use TimelineSelection::*;
        let project = &self.project;
        let command = match item {
            Clip(index) => project.clips.get(index).map(|clip| {
                let clip = clip.id.clone();
                ("delete clip", EditCommand::RemoveClip { clip })
            }),
            Camera(track) => project.camera_tracks.get(track).map(|track| {
                let camera = track.id.clone();
                ("delete camera", EditCommand::RemoveCamera { camera })
            }),
            Key(track, key) => {
                let camera = self.camera_id(track);
                let key = self.key_id(track, key);
                Some((
                    "delete keyframe",
                    EditCommand::RemoveKeyframe { camera, key },
                ))
            }
            Cut(index) => project.camera_cuts.get(index).map(|cut| {
                let cut = cut.id.clone();
                ("delete cut", EditCommand::RemoveCut { cut })
            }),
            Sky(index) => project.look_keyframes.get(index).map(|cue| {
                let cue = cue.id.clone();
                ("delete sky cue", EditCommand::RemoveSkyCue { cue })
            }),
            Remap(index) => {
                let mut points = project.timeline.time_remap.clone();
                (index > 0 && index + 1 < points.len()).then(|| {
                    points.remove(index);
                    ("delete remap point", EditCommand::SetTimeRemap { points })
                })
            }
        };
        let Some((label, command)) = command else {
            self.status_notice = Some("The first and last remap points have to stay".into());
            return;
        };
        if self.command(label, command).is_none() {
            return;
        }
        match item {
            Camera(_) | Cut(_) => self.viewport.follow_director(),
            Key(track, key) => self.select_camera(track, key, true),
            _ => {}
        }
        self.timeline.clear_selection();
        self.playing = false;
    }

    pub(crate) fn move_timeline_item(
        &mut self,
        item: TimelineSelection,
        time: f64,
        duplicate: bool,
    ) {
        use TimelineSelection::*;
        let project = &self.project;
        let timeline = &project.timeline;
        let time_secs = time.clamp(0.0, timeline.target_duration_secs);
        let command = match item {
            Key(track, key) => {
                let camera = self.camera_id(track);
                let key = self.key_id(track, key);
                Some(if duplicate {
                    EditCommand::DuplicateKeyframe {
                        camera,
                        key,
                        time_secs,
                    }
                } else {
                    EditCommand::MoveKeyframe {
                        camera,
                        key,
                        time_secs,
                    }
                })
            }
            Cut(index) => project
                .camera_cuts
                .get(index)
                .map(|cut| EditCommand::MoveCut {
                    cut: cut.id.clone(),
                    time_secs,
                }),
            Sky(index) => project
                .look_keyframes
                .get(index)
                .map(|cue| EditCommand::MoveSkyCue {
                    cue: cue.id.clone(),
                    time_secs,
                }),
            Remap(index) if index > 0 && index + 1 < timeline.time_remap.len() => {
                let duration = timeline.target_duration_secs;
                let gap = timeline.frame_duration() / duration;
                let mut points = timeline.time_remap.clone();
                let min = points[index - 1].output_norm + gap;
                let max = points[index + 1].output_norm - gap;
                (min <= max).then(|| {
                    points[index].output_norm = (time_secs / duration).clamp(min, max);
                    EditCommand::SetTimeRemap { points }
                })
            }
            _ => None,
        };
        let Some(command) = command else {
            self.status_notice = Some("There is no room to move this item".into());
            return;
        };
        let label = if duplicate { "duplicate" } else { "move" };
        let Some(applied) = self.command(label, command) else {
            return;
        };
        let result = &applied.results[0];
        let selected = match item {
            Key(track, _) => Key(track, self.key_index(track, &result.keyframes[0])),
            Sky(_) => Sky(self
                .project
                .look_keyframes
                .iter()
                .position(|cue| Some(&cue.id) == result.cue.as_ref())
                .unwrap_or_default()),
            other => other,
        };
        let moved_to = match selected {
            Remap(index) => {
                let timeline = &self.project.timeline;
                timeline.time_remap[index].output_norm * timeline.target_duration_secs
            }
            _ => result.time_secs.unwrap_or(time_secs),
        };
        self.timeline.selection = Some(selected);
        self.project.timeline.playhead_secs = moved_to;
        self.playing = false;
        match selected {
            Key(track, key) => self.select_camera(track, key, true),
            Cut(_) => self.viewport.follow_director(),
            _ => {}
        }
    }

    /// Records what the user changed directly in the panels.
    pub(crate) fn observe_edits(&mut self, ctx: &egui::Context) {
        // Typing into one field is one step, like a drag.
        let typing = ctx
            .memory(|memory| memory.focused())
            .is_some_and(|id| egui::text_edit::TextEditState::load(ctx, id).is_some());
        let dragging = ctx.input(|i| i.pointer.primary_down()) || typing;
        if self.timeline.history.observe(&self.project, dragging) {
            ctx.request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera_captured_moved_and_deleted_in_the_editor_can_be_undone_step_by_step() {
        let mut app = StageApp::initialize(None, CliArgs::default(), |_| {});
        let cameras = app.project.camera_tracks.len();
        app.project.timeline.playhead_secs = 2.0;
        app.add_camera();
        assert_eq!(
            app.timeline.selection,
            Some(TimelineSelection::Camera(cameras))
        );
        app.project.timeline.playhead_secs = 6.0;
        app.add_keyframe_at_playhead();
        assert_eq!(
            app.timeline.selection,
            Some(TimelineSelection::Key(cameras, 1))
        );
        app.move_timeline_item(TimelineSelection::Key(cameras, 1), 1.0, false);
        assert_eq!(
            app.timeline.selection,
            Some(TimelineSelection::Key(cameras, 0))
        );
        assert_eq!(app.project.timeline.playhead_secs, 1.0);

        // Occupied: nothing changes and the user is told why.
        app.move_timeline_item(TimelineSelection::Key(cameras, 0), 2.0, false);
        assert!(app.status_notice.as_ref().unwrap().contains("already"));

        app.delete_timeline_item(TimelineSelection::Camera(cameras));
        assert_eq!(app.project.camera_tracks.len(), cameras);
        assert_eq!(app.timeline.history.undo_label(), Some("delete camera"));

        app.restore_edit(false);
        assert_eq!(
            app.project.camera_tracks[cameras].keyframes[0].time_secs,
            1.0
        );
        app.restore_edit(false);
        assert_eq!(
            app.project.camera_tracks[cameras].keyframes[1].time_secs,
            6.0
        );
        app.restore_edit(false);
        app.restore_edit(false);
        assert_eq!(app.project.camera_tracks.len(), cameras);
        assert!(!app.timeline.history.can_undo());
    }

    #[test]
    fn showing_a_project_does_not_change_it() {
        let palette = Palette::for_preset(ThemePreset::Graphite);
        let mut project = StageProject::demo_citadel();
        project.look.renderer = RenderMode::PathTracing;
        project.preview.path_tracer.max_samples = 1000;
        project.export.samples = 200;
        // Values that programs may set although the fields offer less.
        project.set_target_duration(2.0);
        project.export.resolution = stage_types::ResolutionPreset::Custom;
        (project.export.custom_width, project.export.custom_height) = (64, 36);
        (project.export.crf_or_cq, project.export.bitrate_mbps) = (2, 900);
        project.look.path_tracer.max_samples = 2;
        let before = project.clone();
        let mut show = |name: &str, add: &mut dyn FnMut(&mut egui::Ui, &mut StageProject)| {
            let ctx = egui::Context::default();
            for _ in 0..3 {
                let _ = ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| add(ui, &mut project));
                });
            }
            assert_eq!(stage_edit::changes(&before, &project), [""; 0], "{name}");
        };
        for (tab, name, _) in InspectorTab::ALL_TABS {
            for available in [false, true] {
                let support = RendererSupport {
                    ray_tracing: available,
                    path_tracing: available,
                };
                show(name, &mut |ui, project| {
                    let names = KnownPlayers::Names(vec!["Ann".into()]);
                    show_inspector(
                        ui,
                        &palette,
                        project,
                        &mut tab.clone(),
                        0,
                        &mut 0,
                        support,
                        &names,
                    );
                });
            }
        }
        for (tab, name, _) in LeftTab::ALL {
            show(name, &mut |ui, project| {
                let saved = stage_types::presets::UserPresets::default();
                show_left_rail(
                    ui,
                    &palette,
                    project,
                    &mut tab.clone(),
                    &mut 0,
                    &mut 0,
                    &saved,
                );
            });
        }
        show("Timeline", &mut |ui, project| {
            let state = &mut TimelineUiState::default();
            show_timeline_dock(
                ui, &palette, project, state, false, &mut 0, &mut 0, true, false,
            );
        });
        show("Export", &mut |ui, project| {
            let state = &mut ExportModalState::default();
            show_export_modal(ui.ctx(), &palette, project, &mut true, state, None);
        });
    }
}
