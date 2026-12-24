//! Full NLE bottom dock: transport bar, editable Target Video Duration,
//! mapped Replay Timecode/Tick readout, interactive time ruler + playhead, and 4 tracks:
//! Replay clips, time remap, director shots, individual camera tracks, and sky cues.

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind,
    Vec2,
};
use stage_types::{
    StageProject, TimelapseSettings, average_timelapse_speed, effective_speed_multiplier,
    eval_time_remap_norm, format_replay_hms, format_timecode, output_time_to_replay_tick,
};

use stage_edit::History;
use stage_ui::icons::hint;
use stage_ui::{
    self as theme, ButtonTone, Icon, Palette, icon_button, icon_button_sized, icon_menu_button,
    icon_text_button, with_alpha,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimelineSelection {
    Clip(usize),
    Camera(usize),
    Key(usize, usize),
    Cut(usize),
    Remap(usize),
    Sky(usize),
}

impl TimelineSelection {
    fn delete_label(self) -> &'static str {
        match self {
            Self::Clip(_) => "Delete clip",
            Self::Camera(_) => "Delete camera",
            Self::Key(..) => "Delete keyframe",
            Self::Cut(_) => "Delete cut",
            Self::Remap(_) => "Delete remap point",
            Self::Sky(_) => "Delete sky cue",
        }
    }

    fn movable_time(self, project: &StageProject) -> Option<f64> {
        match self {
            Self::Key(track, key) => {
                let track = project.camera_tracks.get(track)?;
                (!track.locked).then_some(track.keyframes.get(key)?.time_secs)
            }
            Self::Cut(index) if index > 0 => Some(project.camera_cuts.get(index)?.start_secs),
            Self::Sky(index) => Some(project.look_keyframes.get(index)?.time_secs),
            Self::Remap(index) if index > 0 && index + 1 < project.timeline.time_remap.len() => {
                Some(
                    project.timeline.time_remap[index].output_norm
                        * project.timeline.target_duration_secs,
                )
            }
            _ => None,
        }
    }
}

struct Grab {
    item: TimelineSelection,
    origin_x: f32,
    start_time: f64,
    duplicate: bool,
}

pub struct TimelineUiState {
    zoom: f32,
    start_secs: f64,
    timelapse: TimelapseSettings,
    dragging_remap_idx: Option<usize>,
    dragging_keyframe: Option<(usize, String)>,
    dragging_cut: Option<usize>,
    /// A title and how far behind its start it was grabbed, in seconds.
    dragging_title: Option<(usize, f64)>,
    pub selection: Option<TimelineSelection>,
    grab: Option<Grab>,
    pub reveal_camera: Option<usize>,
    pub history: History,
}

impl Default for TimelineUiState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            start_secs: 0.0,
            timelapse: TimelapseSettings::default(),
            dragging_remap_idx: None,
            dragging_keyframe: None,
            dragging_cut: None,
            dragging_title: None,
            selection: None,
            grab: None,
            reveal_camera: None,
            history: History::default(),
        }
    }
}

impl TimelineUiState {
    pub fn clear_selection(&mut self) {
        self.selection = None;
        self.grab = None;
    }

    pub fn is_grabbing(&self) -> bool {
        self.grab.is_some()
    }

    fn zoom_about(&mut self, zoom: f32, duration: f64, anchor: f64) {
        let old_span = duration / f64::from(self.zoom);
        let fraction = ((anchor - self.start_secs) / old_span).clamp(0.0, 1.0);
        self.zoom = zoom.clamp(1.0, 32.0);
        let span = duration / f64::from(self.zoom);
        self.start_secs = (anchor - fraction * span).clamp(0.0, duration - span);
    }
}

pub enum TimelineAction {
    TogglePlay,
    StepFrame(i32),
    JumpStart,
    JumpEnd,
    Scrub,
    Undo,
    Redo,
    AddCamera,
    AddKeyframe,
    Delete(TimelineSelection),
    Move(TimelineSelection, f64, bool),
    FollowDirector,
    AddCut,
    AddClip,
    /// Lets idle time pass quickly.
    SkipIdleTime(TimelapseSettings),
    ConstantSpeed,
    SelectClip(usize),
    SelectCameraKeyframe(usize, usize),
}

/// Height the tracks need before the camera list starts to scroll.
const TRACKS_COMFORT: f32 = 214.0;

#[allow(clippy::too_many_arguments)]
pub fn show_timeline_dock(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    playing: bool,
    selected_clip_idx: &mut usize,
    selected_camera_idx: &mut usize,
    keyboard_enabled: bool,
    folded: bool,
) -> Vec<TimelineAction> {
    let mut actions = Vec::new();

    let playhead = project.timeline.playhead_secs;
    let duration = project.timeline.target_duration_secs.max(1.0);
    let owns_keys = keyboard_enabled
        && !ui.ctx().wants_keyboard_input()
        && (ui.rect_contains_pointer(ui.max_rect()) || state.grab.is_some());
    if owns_keys && state.grab.is_none() {
        use egui::Key;
        ui.input(|input| {
            if input.modifiers.command || input.modifiers.alt {
                return;
            }
            let pressed = |key| input.key_pressed(key);
            if pressed(Key::Home) {
                state.zoom_about(1.0, duration, playhead);
            } else if pressed(Key::Num0) {
                let span = duration / f64::from(state.zoom);
                state.start_secs = (playhead - span * 0.5).clamp(0.0, duration - span);
            } else if pressed(Key::ArrowLeft) || pressed(Key::ArrowRight) {
                let right = pressed(Key::ArrowRight);
                actions.push(if input.modifiers.shift {
                    if right {
                        TimelineAction::JumpEnd
                    } else {
                        TimelineAction::JumpStart
                    }
                } else {
                    TimelineAction::StepFrame(if right { 1 } else { -1 })
                });
            } else if pressed(Key::I) {
                actions.push(TimelineAction::AddKeyframe);
            } else if let Some(item) = state.selection {
                if pressed(Key::X) || pressed(Key::Delete) {
                    actions.push(TimelineAction::Delete(item));
                } else {
                    let duplicate = input.modifiers.shift
                        && pressed(Key::D)
                        && matches!(item, TimelineSelection::Key(..));
                    if (pressed(Key::G) || duplicate)
                        && let Some(start_time) = item.movable_time(project)
                        && let Some(pointer) = input.pointer.hover_pos()
                    {
                        state.grab = Some(Grab {
                            item,
                            start_time,
                            origin_x: pointer.x,
                            duplicate,
                        });
                        actions.push(TimelineAction::Scrub);
                    }
                }
            }
        });
    }

    show_transport(ui, palette, project, state, playing, &mut actions);
    if folded {
        // A grab needs the ruler to show where the item will land.
        state.grab = None;
        return actions;
    }
    ui.add_space(4.0);
    theme::term_divider(ui, palette);

    let tight = ui.available_height() < TRACKS_COMFORT;
    egui::ScrollArea::vertical()
        .id_salt("timeline_tracks")
        .auto_shrink([false, false])
        .show_viewport(ui, |ui, visible| {
            show_tracks(
                ui,
                palette,
                project,
                state,
                selected_clip_idx,
                *selected_camera_idx,
                keyboard_enabled,
                tight,
                visible.height(),
                &mut actions,
            );
        });
    actions
}

/// Playback, editing and zoom in one row. Readouts give way first when it gets narrow, then the
/// labels on the edit buttons; the buttons themselves always remain.
fn show_transport(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    playing: bool,
    actions: &mut Vec<TimelineAction>,
) {
    let width = ui.available_width();
    let labels = width >= 1120.0;
    let total_ticks = project.total_replay_ticks();
    let playhead = project.timeline.playhead_secs;
    let duration = project.timeline.target_duration_secs.max(1.0);
    ui.horizontal(|ui| {
        ui.set_height(26.0);
        ui.spacing_mut().item_spacing.x = 3.0;
        for (icon, name, key, tone, action) in [
            (
                Icon::SkipStart,
                "Go to start",
                "Shift+Left",
                ButtonTone::Quiet,
                TimelineAction::JumpStart,
            ),
            (
                Icon::StepBack,
                "Previous frame",
                "Left",
                ButtonTone::Quiet,
                TimelineAction::StepFrame(-1),
            ),
            (
                if playing { Icon::Pause } else { Icon::Play },
                if playing { "Pause" } else { "Play" },
                "Space",
                ButtonTone::Focus,
                TimelineAction::TogglePlay,
            ),
            (
                Icon::StepForward,
                "Next frame",
                "Right",
                ButtonTone::Quiet,
                TimelineAction::StepFrame(1),
            ),
            (
                Icon::SkipEnd,
                "Go to end",
                "Shift+Right",
                ButtonTone::Quiet,
                TimelineAction::JumpEnd,
            ),
        ] {
            if icon_button(ui, palette, icon, name, key, tone).clicked() {
                actions.push(action);
            }
        }
        let loop_tone = if project.timeline.looping {
            ButtonTone::Focus
        } else {
            ButtonTone::Quiet
        };
        if icon_button(ui, palette, Icon::Loop, "Loop playback", "", loop_tone).clicked() {
            project.timeline.looping = !project.timeline.looping;
        }

        ui.add_space(4.0);
        ui.label(
            RichText::new(if width >= 620.0 {
                format!(
                    "{} / {}",
                    format_timecode(playhead),
                    format_timecode(duration)
                )
            } else {
                format_timecode(playhead)
            })
            .monospace()
            .size(12.0)
            .strong()
            .color(palette.ink),
        );
        ui.add_space(4.0);

        for (icon, name, label, enabled, action) in [
            (
                Icon::Undo,
                "Undo",
                state.history.undo_label(),
                state.history.can_undo(),
                TimelineAction::Undo,
            ),
            (
                Icon::Redo,
                "Redo",
                state.history.redo_label(),
                state.history.can_redo(),
                TimelineAction::Redo,
            ),
        ] {
            let key = if icon == Icon::Undo {
                "Ctrl+Z"
            } else {
                "Ctrl+Shift+Z"
            };
            let name = label.map_or_else(|| name.to_owned(), |label| format!("{name} {label}"));
            ui.add_enabled_ui(enabled, |ui| {
                if icon_button(ui, palette, icon, &name, key, ButtonTone::Quiet).clicked() {
                    actions.push(action);
                }
            });
        }
        ui.add_space(4.0);
        for (icon, label, tip, key, tone, action) in [
            (
                Icon::Camera,
                "New camera",
                "Create a camera from the current view at the playhead",
                "",
                ButtonTone::Secondary,
                TimelineAction::AddCamera,
            ),
            (
                Icon::Key,
                "Keyframe",
                "Save the current view as a keyframe on the selected camera",
                "K",
                ButtonTone::Focus,
                TimelineAction::AddKeyframe,
            ),
            (
                Icon::Cut,
                "Cut here",
                "Switch to the selected camera at the playhead",
                "C",
                ButtonTone::Secondary,
                TimelineAction::AddCut,
            ),
        ] {
            let clicked = if labels {
                icon_text_button(ui, palette, icon, label, tone)
                    .on_hover_text(hint(tip, key))
                    .clicked()
            } else {
                icon_button(ui, palette, icon, tip, key, tone).clicked()
            };
            if clicked {
                actions.push(action);
            }
        }
        if icon_button(
            ui,
            palette,
            Icon::Clapper,
            "Show the director's shots, as they will export",
            "",
            ButtonTone::Quiet,
        )
        .clicked()
        {
            actions.push(TimelineAction::FollowDirector);
        }
        icon_menu_button(
            ui,
            palette,
            Icon::Gauge,
            "Speed: hurry through idle time",
            ButtonTone::Quiet,
            |ui| {
                ui.set_min_width(250.0);
                ui.label("How much faster than building");
                let settings = &mut state.timelapse;
                for (name, speed, max) in [
                    ("Idle time", &mut settings.idle_speed, 200.0),
                    ("Walking", &mut settings.walk_speed, 20.0),
                ] {
                    ui.horizontal(|ui| {
                        ui.add_sized([70.0, 18.0], egui::Label::new(name));
                        ui.add(
                            egui::Slider::new(speed, 1.0..=max)
                                .logarithmic(true)
                                .max_decimals(1)
                                .suffix("×"),
                        );
                    });
                }
                if ui
                    .button("Skip idle time")
                    .on_hover_text("Replaces the speed curve. The video keeps its length")
                    .clicked()
                {
                    actions.push(TimelineAction::SkipIdleTime(state.timelapse));
                    ui.close_menu();
                }
                if ui.button("Constant speed").clicked() {
                    actions.push(TimelineAction::ConstantSpeed);
                    ui.close_menu();
                }
            },
        );
        ui.add_enabled_ui(state.selection.is_some(), |ui| {
            let name = state.selection.map_or(
                "Select a clip, camera, keyframe, cut or cue to delete it",
                TimelineSelection::delete_label,
            );
            if icon_button(ui, palette, Icon::Trash, name, "X", ButtonTone::Quiet).clicked()
                && let Some(item) = state.selection
            {
                actions.push(TimelineAction::Delete(item));
            }
        });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui.available_width() < 110.0 {
                return;
            }
            if icon_button(
                ui,
                palette,
                Icon::Fit,
                "Show the whole timeline",
                "Home",
                ButtonTone::Quiet,
            )
            .clicked()
            {
                state.zoom_about(1.0, duration, playhead);
            }
            if icon_button(ui, palette, Icon::Plus, "Zoom in", "", ButtonTone::Quiet).clicked() {
                state.zoom_about(state.zoom * 1.5, duration, playhead);
            }
            ui.label(
                RichText::new(format!("{:.0}%", state.zoom * 100.0))
                    .size(11.0)
                    .color(palette.ink_dim),
            );
            if icon_button(ui, palette, Icon::Minus, "Zoom out", "", ButtonTone::Quiet).clicked() {
                state.zoom_about(state.zoom / 1.5, duration, playhead);
            }
            if state.zoom > 1.0 && ui.available_width() > 120.0 {
                let span = duration / f64::from(state.zoom);
                ui.spacing_mut().slider_width = 80.0;
                ui.add(
                    egui::Slider::new(&mut state.start_secs, 0.0..=(duration - span))
                        .show_value(false),
                )
                .on_hover_text("Scroll the timeline");
            }

            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add_space(6.0);
                if ui.available_width() < 130.0 {
                    return;
                }
                ui.label(RichText::new("Length").size(11.0).color(palette.ink_muted));
                let mut target = project.timeline.target_duration_secs;
                if ui
                    .add(
                        egui::DragValue::new(&mut target)
                            .range(5.0..=1800.0)
                            .clamp_existing_to_range(false)
                            .speed(0.5)
                            .suffix(" s")
                            .max_decimals(1),
                    )
                    .on_hover_text("Length of the finished video")
                    .changed()
                {
                    project.set_target_duration(target);
                }
                let tick = output_time_to_replay_tick(playhead, &project.timeline, total_ticks);
                let now = effective_speed_multiplier(playhead, &project.timeline, total_ticks);
                let average = average_timelapse_speed(&project.timeline, total_ticks);
                let speed = format!("{now:.0}× now · {average:.0}× average");
                let replay = format!("Replay {}", format_replay_hms(tick));
                for (text, tip) in [
                    (replay, format!("Replay tick {}", tick.round() as u64)),
                    (
                        speed,
                        "Playback speed compared with the recording".to_owned(),
                    ),
                ] {
                    let text = RichText::new(text).size(11.0).color(palette.ink_dim);
                    let galley = egui::WidgetText::from(text.clone()).into_galley(
                        ui,
                        Some(egui::TextWrapMode::Extend),
                        f32::INFINITY,
                        egui::TextStyle::Body,
                    );
                    if galley.size().x + 12.0 > ui.available_width() {
                        break;
                    }
                    ui.add_space(6.0);
                    ui.label(text).on_hover_text(tip);
                }
            });
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn show_tracks(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    selected_clip_idx: &mut usize,
    selected_camera_idx: usize,
    keyboard_enabled: bool,
    tight: bool,
    visible_height: f32,
    actions: &mut Vec<TimelineAction>,
) {
    ui.spacing_mut().item_spacing.y = 4.0;
    let top = ui.cursor().top();
    let total_ticks = project.total_replay_ticks();
    let playhead = project.timeline.playhead_secs;
    let duration = project.timeline.target_duration_secs.max(1.0);
    let now_speed = effective_speed_multiplier(playhead, &project.timeline, total_ticks);
    let selecting = state.grab.is_none();

    let total_w = ui.available_width();
    let header_w = if total_w < 700.0 { 104.0 } else { 150.0 };
    let lane_w = (total_w - header_w - 4.0).max(40.0);
    let visible_duration = duration / f64::from(state.zoom);
    let start_secs = state.start_secs.clamp(0.0, duration - visible_duration);
    let end_secs = start_secs + visible_duration;
    let time_to_x = |lane: Rect, time: f64| {
        lane.left() + ((time - start_secs) / visible_duration) as f32 * lane.width()
    };
    let x_to_time = |lane: Rect, x: f32| {
        let fraction = ((x - lane.left()) / lane.width().max(1.0)).clamp(0.0, 1.0);
        start_secs + f64::from(fraction) * visible_duration
    };

    // Markers attract the playhead and dragged keyframes within a few pixels.
    let marker_reach = visible_duration * 6.0 / f64::from(lane_w);

    // Ruler Row
    let ruler_h = 20.0;
    let (ruler_full, _) = ui.allocate_exact_size(Vec2::new(total_w, ruler_h), Sense::hover());
    let ruler_hdr = Rect::from_min_size(ruler_full.min, Vec2::new(header_w, ruler_h));
    let ruler_lane = Rect::from_min_size(
        Pos2::new(ruler_full.left() + header_w + 4.0, ruler_full.top()),
        Vec2::new(lane_w, ruler_h),
    );
    let ruler_resp = ui.interact(
        ruler_lane,
        ui.id().with("stage_ruler"),
        Sense::click_and_drag(),
    );
    if selecting
        && (ruler_resp.clicked() || ruler_resp.dragged())
        && let Some(pos) = ruler_resp.interact_pointer_pos()
    {
        project.timeline.playhead_secs =
            project.snap_to_marker(x_to_time(ruler_lane, pos.x), marker_reach);
        actions.push(TimelineAction::Scrub);
    }

    {
        let p = ui.painter();
        p.rect_filled(ruler_hdr, CornerRadius::ZERO, palette.surface);
        p.rect_stroke(
            ruler_hdr,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border),
            StrokeKind::Inside,
        );
        let g = p.layout_no_wrap(
            format!("{} fps", project.timeline.fps),
            FontId::monospace(9.5),
            palette.ink_muted,
        );
        p.galley(
            Pos2::new(
                ruler_hdr.left() + 6.0,
                ruler_hdr.center().y - g.size().y * 0.5,
            ),
            g,
            palette.ink_muted,
        );

        p.rect_filled(ruler_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(
            ruler_lane,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border),
            StrokeKind::Inside,
        );

        let major_step = choose_ruler_step(visible_duration);
        let minor_step = major_step / 5.0;
        let mut t = (start_secs / minor_step).ceil() * minor_step;
        while t <= end_secs + 1e-6 {
            let x = time_to_x(ruler_lane, t);
            let is_major = ((t / major_step) - (t / major_step).round()).abs() < 0.02;
            let tick_h = if is_major { 9.0 } else { 4.0 };
            p.line_segment(
                [
                    Pos2::new(x, ruler_lane.bottom() - tick_h),
                    Pos2::new(x, ruler_lane.bottom()),
                ],
                Stroke::new(
                    1.0_f32,
                    if is_major {
                        palette.border_hi
                    } else {
                        palette.border
                    },
                ),
            );
            if is_major && x < ruler_lane.right() - 28.0 {
                let lbl = format_ruler_sec(t);
                let g = p.layout_no_wrap(lbl, FontId::monospace(9.0), palette.ink_muted);
                p.galley(
                    Pos2::new(x + 3.0, ruler_lane.top() + 2.0),
                    g,
                    palette.ink_muted,
                );
            }
            t += minor_step;
        }
    }

    // Moments that were marked while recording
    let hovered = ruler_resp.hover_pos();
    let mut label = None;
    for (time, marker) in project.marker_times() {
        if !(start_secs..=end_secs).contains(&time) {
            continue;
        }
        let x = time_to_x(ruler_lane, time);
        let [r, g, b] = marker.color;
        let (top, bottom) = (ruler_lane.top() + 1.0, ruler_lane.bottom());
        ui.painter().add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(x - 4.0, top),
                Pos2::new(x + 4.0, top),
                Pos2::new(x + 4.0, top + 7.0),
                Pos2::new(x, bottom),
                Pos2::new(x - 4.0, top + 7.0),
            ],
            Color32::from_rgb(r, g, b),
            Stroke::new(1.0_f32, palette.bg),
        ));
        if hovered.is_some_and(|pos| (pos.x - x).abs() <= 6.0) {
            let name = marker.label.trim();
            label = Some(if name.is_empty() { "Marker" } else { name }.to_owned());
        }
    }
    if let Some(label) = label {
        ruler_resp.on_hover_text(label);
    }

    // Track 1: replay clips
    let t1_h = if tight { 28.0 } else { 42.0 };
    let (t1_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t1_h), Sense::hover());
    let t1_hdr = Rect::from_min_size(t1_full.min, Vec2::new(header_w, t1_h));
    let t1_lane = Rect::from_min_size(
        Pos2::new(t1_full.left() + header_w + 4.0, t1_full.top()),
        Vec2::new(lane_w, t1_h),
    );
    paint_track_header_box(ui, palette, t1_hdr, "Clips", palette.player);
    let add = Rect::from_center_size(
        Pos2::new(t1_hdr.right() - 15.0, t1_hdr.center().y),
        Vec2::splat(22.0),
    );
    let mut add_ui = ui.new_child(egui::UiBuilder::new().max_rect(add));
    if icon_button_sized(
        &mut add_ui,
        palette,
        Icon::Plus,
        "Add a replay clip",
        "",
        ButtonTone::Quiet,
        22.0,
    )
    .clicked()
    {
        actions.push(TimelineAction::AddClip);
    }

    // Paint stitched Flashback clip blocks
    {
        let p = ui.painter_at(t1_lane);
        p.rect_filled(t1_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(
            t1_lane,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border),
            StrokeKind::Inside,
        );

        let total_f = total_ticks.max(1) as f64;
        let mut cursor_ticks = 0.0_f64;
        let clip_click_resp =
            ui.interact(t1_lane, ui.id().with("stage_clips_lane"), Sense::click());
        let click_pos =
            if selecting && (clip_click_resp.clicked() || clip_click_resp.secondary_clicked()) {
                clip_click_resp.interact_pointer_pos()
            } else {
                None
            };

        for (idx, clip) in project.clips.iter().enumerate() {
            if !clip.enabled {
                continue;
            }
            let len_ticks = clip.effective_ticks() as f64;
            let s_norm = cursor_ticks / total_f;
            let e_norm = (cursor_ticks + len_ticks) / total_f;
            cursor_ticks += len_ticks;

            let clip_start = project.timeline.output_time_for_replay_fraction(s_norm);
            let clip_end = project.timeline.output_time_for_replay_fraction(e_norm);
            let x0 = time_to_x(t1_lane, clip_start).max(t1_lane.left());
            let x1 = time_to_x(t1_lane, clip_end).min(t1_lane.right());
            if x1 <= x0 + 1.0 {
                continue;
            }

            let block = Rect::from_min_max(
                Pos2::new(x0 + 1.0, t1_lane.top() + 3.0),
                Pos2::new((x1 - 1.0).max(x0 + 2.0), t1_lane.bottom() - 3.0),
            );
            let (fg, bg_tint) = palette.slot_color(clip.color_slot);
            let selected = state.selection == Some(TimelineSelection::Clip(idx));

            p.rect_filled(
                block,
                CornerRadius::ZERO,
                if selected {
                    with_alpha(fg, 58)
                } else {
                    bg_tint
                },
            );
            p.rect_stroke(
                block,
                CornerRadius::ZERO,
                Stroke::new(if selected { 1.5_f32 } else { 1.0_f32 }, fg),
                StrokeKind::Inside,
            );
            // Left accent strip
            p.rect_filled(
                Rect::from_min_size(block.min, Vec2::new(3.0, block.height())),
                CornerRadius::ZERO,
                fg,
            );

            // Splice seam marker at boundary
            if idx > 0 {
                p.line_segment(
                    [
                        Pos2::new(x0, t1_lane.top()),
                        Pos2::new(x0, t1_lane.bottom()),
                    ],
                    Stroke::new(1.5_f32, palette.warn),
                );
            }

            if block.width() > 54.0 {
                let clip_p =
                    p.with_clip_rect(block.shrink2(Vec2::new(6.0, 2.0)).intersect(p.clip_rect()));
                let g1 =
                    clip_p.layout_no_wrap(clip.name.clone(), FontId::monospace(10.5), palette.ink);
                clip_p.galley(
                    Pos2::new(block.left() + 7.0, block.top() + 4.0),
                    g1,
                    palette.ink,
                );
                let sub = format!("{} · MC {}", clip.bot_name, clip.mc_version);
                let g2 = clip_p.layout_no_wrap(sub, FontId::monospace(9.5), fg);
                clip_p.galley(Pos2::new(block.left() + 7.0, block.top() + 20.0), g2, fg);
            }

            if let Some(cp) = click_pos
                && block.contains(cp)
            {
                *selected_clip_idx = idx;
                state.selection = Some(TimelineSelection::Clip(idx));
                actions.push(TimelineAction::SelectClip(idx));
            }
        }
        selection_menu(
            &clip_click_resp,
            state
                .selection
                .filter(|item| matches!(item, TimelineSelection::Clip(_))),
            actions,
        );
    }

    // Track 2: time remap curve
    let t2_h = if tight { 28.0 } else { 42.0 };
    let (t2_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t2_h), Sense::hover());
    let t2_hdr = Rect::from_min_size(t2_full.min, Vec2::new(header_w, t2_h));
    let t2_lane = Rect::from_min_size(
        Pos2::new(t2_full.left() + header_w + 4.0, t2_full.top()),
        Vec2::new(lane_w, t2_h),
    );
    paint_track_header_box(ui, palette, t2_hdr, "Time remap", palette.bot);
    if !tight {
        let p = ui.painter_at(t2_hdr);
        let g = p.layout_no_wrap(
            format!("{now_speed:.0}× · drag points"),
            FontId::monospace(9.5),
            palette.ink_muted,
        );
        p.galley(
            Pos2::new(t2_hdr.left() + 6.0, t2_hdr.bottom() - 16.0),
            g,
            palette.ink_muted,
        );
    }

    // Interactive speed-ramp curve
    let remap_resp = ui.interact(
        t2_lane,
        ui.id().with("stage_remap_lane"),
        Sense::click_and_drag(),
    );
    let curve_pad = 5.0;
    let curve_rect = t2_lane.shrink2(Vec2::new(0.0, curve_pad));

    if selecting
        && (remap_resp.clicked()
            || remap_resp.secondary_clicked()
            || remap_resp.drag_started_by(egui::PointerButton::Primary))
        && let Some(pos) = ui
            .input(|input| input.pointer.press_origin())
            .or_else(|| remap_resp.interact_pointer_pos())
    {
        let mut best: Option<(usize, f32)> = None;
        for (i, pt) in project.timeline.time_remap.iter().enumerate() {
            let px = time_to_x(
                t2_lane,
                pt.output_norm * project.timeline.target_duration_secs,
            );
            let py = curve_rect.bottom() - pt.replay_norm as f32 * curve_rect.height();
            let d = pos.distance(Pos2::new(px, py));
            if d < 14.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        state.selection = best.map(|(index, _)| TimelineSelection::Remap(index));
        state.dragging_remap_idx = best.filter(|_| remap_resp.drag_started()).map(|(i, _)| i);
    }
    if remap_resp.dragged()
        && let Some(idx) = state.dragging_remap_idx
        && let Some(pos) = remap_resp.interact_pointer_pos()
    {
        let last = project.timeline.time_remap.len().saturating_sub(1);
        if idx > 0 && idx < last {
            let gap = project.timeline.frame_duration() / project.timeline.target_duration_secs;
            let min_x = project.timeline.time_remap[idx - 1].output_norm + gap;
            let max_x = project.timeline.time_remap[idx + 1].output_norm - gap;
            let min_y = project.timeline.time_remap[idx - 1].replay_norm;
            let max_y = project.timeline.time_remap[idx + 1].replay_norm;
            if min_x <= max_x && min_y <= max_y {
                let t_norm = (x_to_time(t2_lane, pos.x) / project.timeline.target_duration_secs)
                    .clamp(min_x, max_x);
                let r_norm = ((curve_rect.bottom() - pos.y) / curve_rect.height().max(1.0)) as f64;
                project.timeline.time_remap[idx].output_norm = t_norm;
                project.timeline.time_remap[idx].replay_norm = r_norm.clamp(min_y, max_y);
                actions.push(TimelineAction::Scrub);
            }
        }
    }
    if remap_resp.drag_stopped() {
        state.dragging_remap_idx = None;
    }
    selection_menu(
        &remap_resp,
        state
            .selection
            .filter(|item| matches!(item, TimelineSelection::Remap(_))),
        actions,
    );

    {
        let p = ui.painter_at(t2_lane);
        p.rect_filled(t2_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(
            t2_lane,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border),
            StrokeKind::Inside,
        );

        // Linear 1:1 diagonal reference
        p.line_segment(
            [
                Pos2::new(t2_lane.left(), curve_rect.bottom()),
                Pos2::new(
                    time_to_x(t2_lane, project.timeline.target_duration_secs),
                    curve_rect.top(),
                ),
            ],
            Stroke::new(1.0_f32, with_alpha(palette.border_hi, 120)),
        );

        // Sampled curve polyline
        let samples = 240usize;
        let mut pts = Vec::with_capacity(samples + 1);
        for s in 0..=samples {
            let t_sec = start_secs + visible_duration * (s as f64 / samples as f64);
            let u = (t_sec / project.timeline.target_duration_secs).clamp(0.0, 1.0);
            let v = eval_time_remap_norm(&project.timeline.time_remap, u);
            let x = time_to_x(t2_lane, t_sec);
            let y = curve_rect.bottom() - v as f32 * curve_rect.height();
            pts.push(Pos2::new(x, y));
        }

        // Subtle vertical fill bars under curve for terminal oscilloscope feel
        for w in pts.windows(2) {
            let mid = (w[0].x + w[1].x) * 0.5;
            let top_y = (w[0].y + w[1].y) * 0.5;
            p.line_segment(
                [Pos2::new(mid, top_y), Pos2::new(mid, curve_rect.bottom())],
                Stroke::new(2.0_f32, with_alpha(palette.bot, 26)),
            );
        }
        p.add(Shape::line(pts, Stroke::new(1.8_f32, palette.bot)));

        // Control point handles, smaller when a curve has many of them
        let handle = if project.timeline.time_remap.len() > 40 {
            2.0
        } else {
            3.8
        };
        for (i, pt) in project.timeline.time_remap.iter().enumerate() {
            let x = time_to_x(
                t2_lane,
                pt.output_norm * project.timeline.target_duration_secs,
            );
            let y = curve_rect.bottom() - pt.replay_norm as f32 * curve_rect.height();
            let active = state.selection == Some(TimelineSelection::Remap(i));
            let r = if active { 5.0 } else { handle };
            p.rect_filled(
                Rect::from_center_size(Pos2::new(x, y), Vec2::splat(r * 2.0)),
                CornerRadius::ZERO,
                if active { palette.warn } else { palette.bot },
            );
            p.rect_stroke(
                Rect::from_center_size(Pos2::new(x, y), Vec2::splat(r * 2.0)),
                CornerRadius::ZERO,
                Stroke::new(1.0_f32, palette.bg),
                StrokeKind::Inside,
            );
        }
    }

    draw_camera_lanes(
        ui,
        palette,
        project,
        state,
        (header_w, lane_w),
        // Leaves room for the sky row, and lets the whole stack scroll when even that is short.
        visible_height
            - (ui.cursor().top() - top)
            - 25.0
            - 34.0
            - if project.titles.is_empty() { 0.0 } else { 26.0 },
        time_to_x,
        x_to_time,
        selected_camera_idx,
        actions,
    );

    // Track 4: sky cues
    let t4_h = 26.0;
    let (t4_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t4_h), Sense::hover());
    let t4_hdr = Rect::from_min_size(t4_full.min, Vec2::new(header_w, t4_h));
    let t4_lane = Rect::from_min_size(
        Pos2::new(t4_full.left() + header_w + 4.0, t4_full.top()),
        Vec2::new(lane_w, t4_h),
    );
    paint_track_header_box(ui, palette, t4_hdr, "Sky", palette.cf);

    let look_click = ui.interact(t4_lane, ui.id().with("stage_look_lane"), Sense::click());
    if selecting
        && (look_click.clicked() || look_click.secondary_clicked())
        && let Some(pos) = look_click.interact_pointer_pos()
    {
        let nearest = project
            .look_keyframes
            .iter()
            .enumerate()
            .map(|(index, cue)| (index, (pos.x - time_to_x(t4_lane, cue.time_secs)).abs()))
            .filter(|(_, distance)| *distance < 32.0)
            .min_by(|(_, a), (_, b)| a.total_cmp(b));
        state.selection = nearest.map(|(index, _)| TimelineSelection::Sky(index));
        if let Some((index, _)) = nearest {
            let cue = &project.look_keyframes[index];
            project.timeline.playhead_secs = cue.time_secs;
            project.look.time_of_day = cue.time_of_day;
            project.look.weather_rain = cue.weather_rain;
            actions.push(TimelineAction::Scrub);
        }
    }

    selection_menu(
        &look_click,
        state
            .selection
            .filter(|item| matches!(item, TimelineSelection::Sky(_))),
        actions,
    );

    {
        let p = ui.painter_at(t4_lane);
        p.rect_filled(t4_lane, CornerRadius::ZERO, palette.bg);

        // Subtle atmospheric gradient ribbon across the lane
        let strips = 32usize;
        let sw = t4_lane.width() / strips as f32 + 1.0;
        for i in 0..strips {
            let t_sec = start_secs + visible_duration * (i as f64 / strips as f64);
            let (tod, _, _) = project.evaluated_sky_at(t_sec);
            let col = tod_ribbon_color(tod);
            let r = Rect::from_min_size(
                Pos2::new(
                    t4_lane.left() + i as f32 * (t4_lane.width() / strips as f32),
                    t4_lane.top() + 1.0,
                ),
                Vec2::new(sw, t4_lane.height() - 2.0),
            );
            p.rect_filled(r, CornerRadius::ZERO, with_alpha(col, 95));
        }
        p.rect_stroke(
            t4_lane,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border),
            StrokeKind::Inside,
        );

        for (index, lk) in project.look_keyframes.iter().enumerate() {
            let tint = if state.selection == Some(TimelineSelection::Sky(index)) {
                palette.warn
            } else {
                palette.cf
            };
            let x = time_to_x(t4_lane, lk.time_secs);
            if x < t4_lane.left() || x > t4_lane.right() {
                continue;
            }
            p.line_segment(
                [
                    Pos2::new(x, t4_lane.top() + 1.0),
                    Pos2::new(x, t4_lane.bottom() - 1.0),
                ],
                Stroke::new(1.5_f32, tint),
            );
            let tag = format!("{} {:02.0}h", lk.label, lk.time_of_day);
            let g = p.layout_no_wrap(tag, FontId::monospace(9.0), palette.ink);
            let pill = Rect::from_min_size(
                Pos2::new(
                    (x + 3.0).min(t4_lane.right() - g.size().x - 8.0),
                    t4_lane.center().y - 8.0,
                ),
                Vec2::new(g.size().x + 6.0, 16.0),
            );
            p.rect_filled(pill, CornerRadius::ZERO, with_alpha(palette.bg, 210));
            p.rect_stroke(
                pill,
                CornerRadius::ZERO,
                Stroke::new(1.0_f32, tint),
                StrokeKind::Inside,
            );
            p.galley(
                Pos2::new(pill.left() + 3.0, pill.center().y - g.size().y * 0.5),
                g,
                palette.ink,
            );
        }
    }

    let bottom = if project.titles.is_empty() {
        t4_lane.bottom()
    } else {
        draw_titles(
            ui,
            palette,
            project,
            state,
            (header_w, lane_w),
            time_to_x,
            x_to_time,
            actions,
        )
    };

    // Global playhead across the visible lanes.
    if (start_secs..=end_secs).contains(&project.timeline.playhead_secs) {
        let p = ui.painter();
        let px = time_to_x(ruler_lane, project.timeline.playhead_secs);
        let top_y = ruler_lane.top();
        let bot_y = bottom;

        // Sharp triangular/rectangular playhead cap
        let head_poly = vec![
            Pos2::new(px - 6.0, top_y),
            Pos2::new(px + 6.0, top_y),
            Pos2::new(px + 6.0, top_y + 7.0),
            Pos2::new(px, top_y + 13.0),
            Pos2::new(px - 6.0, top_y + 7.0),
        ];
        p.add(Shape::convex_polygon(
            head_poly,
            palette.danger,
            Stroke::NONE,
        ));
        p.line_segment(
            [Pos2::new(px, top_y + 12.0), Pos2::new(px, bot_y)],
            Stroke::new(1.6_f32, palette.danger),
        );
    }

    if let Some(grab) = &state.grab {
        let (pointer_x, cancel, confirm) = ui.input(|input| {
            (
                input
                    .pointer
                    .latest_pos()
                    .map_or(grab.origin_x, |pos| pos.x),
                !keyboard_enabled
                    || !input.focused
                    || input.key_pressed(egui::Key::Escape)
                    || input.pointer.secondary_clicked(),
                input.key_pressed(egui::Key::Enter) || input.pointer.primary_clicked(),
            )
        });
        let delta = f64::from((pointer_x - grab.origin_x) / ruler_lane.width()) * visible_duration;
        let time = project.snap_to_marker(grab.start_time + delta, marker_reach);
        let x = time_to_x(ruler_lane, time);
        if ruler_lane.x_range().contains(x) {
            ui.painter().line_segment(
                [Pos2::new(x, ruler_lane.top()), Pos2::new(x, bottom)],
                Stroke::new(1.5_f32, palette.warn),
            );
        }
        let verb = if grab.duplicate { "Duplicate" } else { "Move" };
        let p = ui.painter();
        p.rect_filled(ruler_hdr, CornerRadius::ZERO, palette.surface);
        p.rect_stroke(
            ruler_hdr,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.warn),
            StrokeKind::Inside,
        );
        p.text(
            ruler_hdr.left_center() + Vec2::new(6.0, 0.0),
            egui::Align2::LEFT_CENTER,
            format!("{verb}  {time:.2}s"),
            FontId::monospace(11.0),
            palette.warn,
        );
        if !cancel && confirm {
            actions.push(TimelineAction::Move(grab.item, time, grab.duplicate));
        }
        if cancel || confirm {
            state.grab = None;
        }
    }
}

/// Blocks that a drag moves in time. Returns where the row ends.
#[allow(clippy::too_many_arguments)]
fn draw_titles(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    (header_w, lane_w): (f32, f32),
    time_to_x: impl Fn(Rect, f64) -> f32,
    x_to_time: impl Fn(Rect, f32) -> f64,
    actions: &mut Vec<TimelineAction>,
) -> f32 {
    let size = Vec2::new(header_w + 4.0 + lane_w, 22.0);
    let (full, _) = ui.allocate_exact_size(size, Sense::hover());
    let header = Rect::from_min_size(full.min, Vec2::new(header_w, size.y));
    let lane = Rect::from_min_max(Pos2::new(full.right() - lane_w, full.top()), full.max);
    paint_track_header_box(ui, palette, header, "Titles", palette.player);
    let response = ui.interact(lane, ui.id().with("stage_titles"), Sense::click_and_drag());
    let grabbed = response.drag_started_by(egui::PointerButton::Primary);
    if state.grab.is_none()
        && (response.clicked() || grabbed)
        && let Some(pos) = ui
            .input(|input| input.pointer.press_origin())
            .or_else(|| response.interact_pointer_pos())
    {
        let time = x_to_time(lane, pos.x);
        // The last one is drawn on top.
        let hit = project
            .titles
            .iter()
            .rposition(|title| (title.start_secs..title.end_secs).contains(&time));
        if let Some(index) = hit {
            let start = project.titles[index].start_secs;
            state.dragging_title = grabbed.then_some((index, time - start));
            if !grabbed {
                project.timeline.playhead_secs = project.timeline.snap_time(time);
                actions.push(TimelineAction::Scrub);
            }
        }
    }
    if response.dragged()
        && let Some((index, behind)) = state.dragging_title
        && let Some(pos) = response.interact_pointer_pos()
        && let Some(title) = project.titles.get(index)
    {
        let length = title.end_secs - title.start_secs;
        let latest = (project.timeline.target_duration_secs - length).max(0.0);
        let start = project.timeline.snap_time(x_to_time(lane, pos.x) - behind);
        let title = &mut project.titles[index];
        title.start_secs = start.min(latest);
        title.end_secs = title.start_secs + length;
    }
    if response.drag_stopped() {
        state.dragging_title = None;
    }

    let p = ui.painter_at(lane);
    p.rect_filled(lane, CornerRadius::ZERO, palette.bg);
    let outline = Stroke::new(1.0_f32, palette.border);
    p.rect_stroke(lane, CornerRadius::ZERO, outline, StrokeKind::Inside);
    for title in &project.titles {
        let block = Rect::from_min_max(
            Pos2::new(time_to_x(lane, title.start_secs), lane.top() + 3.0),
            Pos2::new(time_to_x(lane, title.end_secs), lane.bottom() - 3.0),
        );
        if !block.intersects(lane) {
            continue;
        }
        // Hides the text of titles below it.
        p.rect_filled(block, CornerRadius::ZERO, palette.bg);
        p.rect_filled(block, CornerRadius::ZERO, with_alpha(palette.player, 46));
        let edge = Stroke::new(1.0_f32, palette.player);
        p.rect_stroke(block, CornerRadius::ZERO, edge, StrokeKind::Inside);
        let text = title.text.lines().next().unwrap_or_default().to_owned();
        let text = p.layout_no_wrap(text, FontId::monospace(9.5), palette.ink);
        let inside = block.shrink2(Vec2::new(4.0, 0.0)).intersect(lane);
        let place = Pos2::new(inside.left(), block.center().y - text.size().y * 0.5);
        p.with_clip_rect(inside).galley(place, text, palette.ink);
    }
    lane.bottom()
}

#[allow(clippy::too_many_arguments)]
fn draw_camera_lanes(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    (header_width, lane_width): (f32, f32),
    list_height: f32,
    time_to_x: impl Fn(Rect, f64) -> f32,
    x_to_time: impl Fn(Rect, f32) -> f64,
    selected_track: usize,
    actions: &mut Vec<TimelineAction>,
) {
    let (header, lane) = allocate_track_row(ui, header_width, lane_width, 25.0);
    paint_track_header_box(ui, palette, header, "Director", palette.warn);
    let director = ui.interact(lane, ui.id().with("director_cuts"), Sense::click_and_drag());
    if state.grab.is_none()
        && director.drag_started_by(egui::PointerButton::Primary)
        && let Some(origin) = ui.input(|input| input.pointer.press_origin())
    {
        state.dragging_cut = project
            .camera_cuts
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, cut)| (origin.x - time_to_x(lane, cut.start_secs)).abs() <= 7.0)
            .min_by(|(_, a), (_, b)| {
                (origin.x - time_to_x(lane, a.start_secs))
                    .abs()
                    .total_cmp(&(origin.x - time_to_x(lane, b.start_secs)).abs())
            })
            .map(|(index, _)| index);
        if let Some(index) = state.dragging_cut {
            state.selection = Some(TimelineSelection::Cut(index));
            actions.push(TimelineAction::FollowDirector);
        }
    }
    if director.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = director.interact_pointer_pos()
        && let Some(index) = state.dragging_cut
        && let Some(time) = project.move_director_boundary(index, x_to_time(lane, pos.x))
    {
        project.timeline.playhead_secs = time;
        actions.push(TimelineAction::Scrub);
    }
    if director.drag_stopped() {
        state.dragging_cut = None;
    }
    if state.grab.is_none()
        && (director.clicked() || director.secondary_clicked())
        && let Some(pos) = director.interact_pointer_pos()
    {
        let time = project.timeline.snap_time(x_to_time(lane, pos.x));
        project.timeline.playhead_secs = time;
        state.selection = project
            .camera_cut_index_at(time)
            .map(TimelineSelection::Cut);
        actions.push(TimelineAction::FollowDirector);
    }

    selection_menu(
        &director,
        state
            .selection
            .filter(|item| matches!(item, TimelineSelection::Cut(_))),
        actions,
    );

    let painter = ui.painter_at(lane);
    painter.rect_filled(lane, CornerRadius::ZERO, palette.bg);
    for (index, cut) in project.camera_cuts.iter().enumerate() {
        let left = time_to_x(lane, cut.start_secs);
        let right = time_to_x(lane, cut.end_secs);
        if right <= lane.left() || left >= lane.right() || right <= left {
            continue;
        }
        let shot = project
            .camera_tracks
            .iter()
            .find(|track| track.id == cut.track_id);
        let (fg, bg) = palette.slot_color(shot.map_or(0, |track| track.color_slot));
        let segment = Rect::from_min_max(
            Pos2::new(left.max(lane.left()), lane.top() + 2.0),
            Pos2::new(right.min(lane.right()), lane.bottom() - 2.0),
        );
        let selected = state.selection == Some(TimelineSelection::Cut(index));
        painter.rect_filled(segment, CornerRadius::ZERO, bg);
        painter.rect_stroke(
            segment,
            CornerRadius::ZERO,
            Stroke::new(
                if selected { 2.0_f32 } else { 1.0_f32 },
                if selected { palette.warn } else { fg },
            ),
            StrokeKind::Inside,
        );
        if segment.width() > 25.0 {
            painter
                .with_clip_rect(segment.intersect(painter.clip_rect()))
                .text(
                    Pos2::new(segment.left() + 7.0, segment.center().y),
                    egui::Align2::LEFT_CENTER,
                    shot.map_or(cut.label.as_str(), |track| track.name.as_str()),
                    FontId::monospace(10.0),
                    fg,
                );
        }
    }

    let reveal_camera = state.reveal_camera.take();
    let max_cam_h = list_height.max(24.0);
    let needs_scrollbar = project.camera_tracks.len() as f32 * 24.0 > max_cam_h;
    let cam_lane_w = lane_width - if needs_scrollbar { 8.0 } else { 0.0 };
    egui::ScrollArea::vertical()
        .id_salt("camera_tracks")
        .max_height(max_cam_h)
        .min_scrolled_height(24.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            for index in 0..project.camera_tracks.len() {
                let (header, lane) = allocate_track_row(ui, header_width, cam_lane_w, 23.0);
                let track = &project.camera_tracks[index];
                let id = ui.id().with(&track.id);
                let (fg, bg) = palette.slot_color(track.color_slot);
                let row_selected = index == selected_track;
                let name = if track.locked {
                    format!("{} (locked)", track.name)
                } else {
                    track.name.clone()
                };
                let name_response = ui.interact(header, id.with("name"), Sense::click());
                if state.grab.is_none()
                    && (name_response.clicked() || name_response.secondary_clicked())
                {
                    state.selection = Some(TimelineSelection::Camera(index));
                    actions.push(TimelineAction::SelectCameraKeyframe(index, 0));
                }
                selection_menu(
                    &name_response,
                    Some(TimelineSelection::Camera(index)),
                    actions,
                );
                let painter = ui.painter_at(header);
                painter.rect_filled(
                    header,
                    CornerRadius::ZERO,
                    if row_selected { bg } else { palette.surface },
                );
                painter.text(
                    header.left_center() + Vec2::new(6.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    name,
                    FontId::monospace(10.0),
                    fg,
                );
                if reveal_camera == Some(index) {
                    ui.scroll_to_rect(header, Some(egui::Align::Center));
                }

                let nearest_key = |x: f32| {
                    track
                        .keyframes
                        .iter()
                        .enumerate()
                        .map(|(index, key)| (index, (time_to_x(lane, key.time_secs) - x).abs()))
                        .filter(|(_, distance)| *distance <= 8.0)
                        .min_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(index, _)| index)
                };
                let response = ui.interact(lane, id.with("keys"), Sense::click_and_drag());
                if state.grab.is_none()
                    && response.drag_started_by(egui::PointerButton::Primary)
                    && let Some(origin) = ui.input(|input| input.pointer.press_origin())
                    && let Some(key) = nearest_key(origin.x)
                {
                    state.dragging_keyframe =
                        (!track.locked).then(|| (index, track.keyframes[key].id.clone()));
                    state.selection = Some(TimelineSelection::Key(index, key));
                    actions.push(TimelineAction::SelectCameraKeyframe(index, key));
                }
                if state.grab.is_none()
                    && (response.clicked() || response.secondary_clicked())
                    && let Some(pos) = response.interact_pointer_pos()
                {
                    let hit = nearest_key(pos.x);
                    state.selection = hit.map(|key| TimelineSelection::Key(index, key));
                    project.timeline.playhead_secs = hit.map_or_else(
                        || project.timeline.snap_time(x_to_time(lane, pos.x)),
                        |key| track.keyframes[key].time_secs,
                    );
                    actions.push(TimelineAction::SelectCameraKeyframe(
                        index,
                        hit.unwrap_or(0),
                    ));
                }
                if response.dragged_by(egui::PointerButton::Primary)
                    && let Some((track_index, key_id)) = &state.dragging_keyframe
                    && *track_index == index
                    && let Some(pos) = response.interact_pointer_pos()
                    && let Some(key) =
                        project.move_camera_key(index, key_id, x_to_time(lane, pos.x))
                {
                    project.timeline.playhead_secs =
                        project.camera_tracks[index].keyframes[key].time_secs;
                    state.selection = Some(TimelineSelection::Key(index, key));
                    actions.push(TimelineAction::SelectCameraKeyframe(index, key));
                }
                if response.drag_stopped() {
                    state.dragging_keyframe = None;
                }

                selection_menu(
                    &response,
                    state.selection.filter(
                        |item| matches!(item, TimelineSelection::Key(track, _) if *track == index),
                    ),
                    actions,
                );
                let painter = ui.painter_at(lane);
                painter.rect_filled(
                    lane,
                    CornerRadius::ZERO,
                    if row_selected {
                        palette.surface
                    } else {
                        palette.bg
                    },
                );
                painter.line_segment(
                    [lane.left_center(), lane.right_center()],
                    Stroke::new(1.0_f32, palette.border),
                );
                for (key_index, key) in project.camera_tracks[index].keyframes.iter().enumerate() {
                    let x = time_to_x(lane, key.time_secs);
                    if x < lane.left() || x > lane.right() {
                        continue;
                    }
                    let y = lane.center().y;
                    let selected =
                        state.selection == Some(TimelineSelection::Key(index, key_index));
                    let radius = if selected { 5.5 } else { 4.5 };
                    painter.add(Shape::convex_polygon(
                        vec![
                            Pos2::new(x, y - radius),
                            Pos2::new(x + radius, y),
                            Pos2::new(x, y + radius),
                            Pos2::new(x - radius, y),
                        ],
                        if selected { palette.warn } else { fg },
                        Stroke::new(1.0_f32, palette.bg),
                    ));
                }
            }
        });
}

fn selection_menu(
    response: &egui::Response,
    item: Option<TimelineSelection>,
    actions: &mut Vec<TimelineAction>,
) {
    if let Some(item) = item {
        response.context_menu(|ui| {
            if ui.button(item.delete_label()).clicked() {
                actions.push(TimelineAction::Delete(item));
                ui.close_menu();
            }
        });
    }
}

fn allocate_track_row(
    ui: &mut egui::Ui,
    header_width: f32,
    lane_width: f32,
    height: f32,
) -> (Rect, Rect) {
    let size = Vec2::new(header_width + 4.0 + lane_width, height);
    let (row, _) = ui.allocate_exact_size(size, Sense::hover());
    let header = Rect::from_min_size(row.min, Vec2::new(header_width, height));
    let lane = Rect::from_min_size(
        Pos2::new(header.right() + 4.0, row.top()),
        Vec2::new(lane_width, height),
    );
    (header, lane)
}

fn paint_track_header_box(
    ui: &egui::Ui,
    palette: &Palette,
    rect: Rect,
    title: &str,
    accent: Color32,
) {
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::ZERO, palette.surface);
    p.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, palette.border),
        StrokeKind::Inside,
    );
    p.rect_filled(
        Rect::from_min_size(rect.min, Vec2::new(3.0, rect.height())),
        CornerRadius::ZERO,
        accent,
    );
    let g = p.layout_no_wrap(title.to_string(), FontId::monospace(10.0), accent);
    p.galley(Pos2::new(rect.left() + 8.0, rect.top() + 5.0), g, accent);
}

fn choose_ruler_step(visible_secs: f64) -> f64 {
    if visible_secs <= 20.0 {
        5.0
    } else if visible_secs <= 60.0 {
        10.0
    } else if visible_secs <= 180.0 {
        15.0
    } else {
        30.0
    }
}

fn format_ruler_sec(secs: f64) -> String {
    let total = secs.round() as u64;
    let m = total / 60;
    let s = total % 60;
    format!("{m:02}:{s:02}")
}

fn tod_ribbon_color(tod: f32) -> Color32 {
    let h = tod.rem_euclid(24.0);
    if h < 5.5 || h >= 20.5 {
        Color32::from_rgb(26, 36, 78)
    } else if h < 8.5 {
        Color32::from_rgb(232, 134, 82)
    } else if h < 16.0 {
        Color32::from_rgb(56, 152, 232)
    } else {
        Color32::from_rgb(238, 114, 58)
    }
}
