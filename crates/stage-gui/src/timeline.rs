//! Full NLE bottom dock: transport bar, editable Target Video Duration,
//! mapped Replay Timecode/Tick readout, interactive time ruler + playhead, and 4 tracks:
//! 1) FLASHBACK CLIPS  2) TIME REMAP  3) CAMERAS & CUTS  4) LOOK / SKY

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Shape, Stroke,
    StrokeKind, Vec2,
};
use stage_types::{
    StageProject, average_timelapse_speed, effective_speed_multiplier, eval_time_remap_norm,
    format_replay_hms, format_timecode, output_time_to_replay_tick,
};

use crate::theme::{self, ButtonTone, Palette, with_alpha};

pub struct TimelineUiState {
    pub zoom: f32,
    pub dragging_playhead: bool,
    pub dragging_remap_idx: Option<usize>,
    pub dragging_keyframe: Option<(usize, usize)>,
}

impl Default for TimelineUiState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            dragging_playhead: false,
            dragging_remap_idx: None,
            dragging_keyframe: None,
        }
    }
}

pub enum TimelineAction {
    TogglePlay,
    StepFrame(i32),
    JumpStart,
    AddKeyframe,
    AddCut,
    AddDemoClip,
    ImportMub,
    SelectClip(usize),
    SelectCameraKeyframe(usize, usize),
}

const TRACK_HEADER_W: f32 = 158.0;

#[allow(clippy::too_many_arguments)]
pub fn show_timeline_dock(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut TimelineUiState,
    playing: bool,
    selected_clip_idx: &mut usize,
    selected_camera_idx: &mut usize,
    selected_keyframe_idx: &mut usize,
) -> Vec<TimelineAction> {
    let mut actions = Vec::new();

    let total_ticks = project.total_replay_ticks();
    let playhead = project.timeline.playhead_secs;
    let duration = project.timeline.target_duration_secs.max(1.0);
    let mapped_tick = output_time_to_replay_tick(playhead, &project.timeline, total_ticks);
    let avg_speed = average_timelapse_speed(&project.timeline, total_ticks);
    let now_speed = effective_speed_multiplier(playhead, &project.timeline, total_ticks);

    // 1. Transport & Timecode Bar
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;

        if theme::term_button_compact(ui, palette, "|<<", ButtonTone::Secondary).clicked() {
            actions.push(TimelineAction::JumpStart);
        }
        if theme::term_button_compact(ui, palette, "<", ButtonTone::Secondary).clicked() {
            actions.push(TimelineAction::StepFrame(-1));
        }
        let play_lbl = if playing { "PAUSE [Spc]" } else { "PLAY [Spc]" };
        let play_tone = if playing { ButtonTone::Warn } else { ButtonTone::Focus };
        if theme::term_button_compact(ui, palette, play_lbl, play_tone).clicked() {
            actions.push(TimelineAction::TogglePlay);
        }
        if theme::term_button_compact(ui, palette, ">", ButtonTone::Secondary).clicked() {
            actions.push(TimelineAction::StepFrame(1));
        }
        let loop_tone = if project.timeline.looping {
            ButtonTone::Mr
        } else {
            ButtonTone::Subtle
        };
        if theme::term_button_compact(ui, palette, "LOOP", loop_tone).clicked() {
            project.timeline.looping = !project.timeline.looping;
        }

        ui.add_space(6.0);

        // Output Timecode readout
        theme::term_box(ui, palette.bg, palette.border_hi, Margin::symmetric(6, 2), |ui| {
            ui.label(
                RichText::new(format!(
                    "{} / {}",
                    format_timecode(playhead),
                    format_timecode(duration)
                ))
                .monospace()
                .size(11.5)
                .strong()
                .color(palette.ink),
            );
        });

        // Editable Target Video Duration
        ui.label(
            RichText::new("TARGET")
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
        );
        let mut target_s = project.timeline.target_duration_secs;
        let dur_resp = ui.add(
            egui::DragValue::new(&mut target_s)
                .range(5.0..=1800.0)
                .speed(0.5)
                .suffix("s")
                .max_decimals(1),
        );
        if dur_resp.changed() {
            project.set_target_duration(target_s);
        }

        // Effective timelapse speed + mapped replay timecode/tick
        theme::term_badge(
            ui,
            &format!("{now_speed:.0}x NOW · {avg_speed:.0}x AVG"),
            palette.bot,
            palette.bot_bg,
        );
        theme::term_badge_bordered(
            ui,
            &format!(
                "REPLAY {} · T{}",
                format_replay_hms(mapped_tick),
                mapped_tick.round() as u64
            ),
            palette.player,
            palette.bg,
            palette.border_hi,
        );

        // Right side: +KF, +CUT, Zoom controls
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if theme::term_button_compact(ui, palette, "FIT", ButtonTone::Subtle).clicked() {
                state.zoom = 1.0;
            }
            if theme::term_button_compact(ui, palette, "+", ButtonTone::Subtle).clicked() {
                state.zoom = (state.zoom * 1.25).clamp(1.0, 6.0);
            }
            ui.label(
                RichText::new(format!("{:.0}%", state.zoom * 100.0))
                    .monospace()
                    .size(10.0)
                    .color(palette.ink_muted),
            );
            if theme::term_button_compact(ui, palette, "-", ButtonTone::Subtle).clicked() {
                state.zoom = (state.zoom / 1.25).clamp(1.0, 6.0);
            }
            ui.add_space(4.0);
            if theme::term_button_compact(ui, palette, "+ CUT (C)", ButtonTone::Warn).clicked() {
                actions.push(TimelineAction::AddCut);
            }
            if theme::term_button_compact(ui, palette, "+ KEYFRAME (K)", ButtonTone::Player).clicked() {
                actions.push(TimelineAction::AddKeyframe);
            }
        });
    });

    ui.add_space(4.0);
    theme::term_divider(ui, palette);

    // 2. Track Stack Geometry
    let total_w = ui.available_width().max(400.0);
    let lane_w = (total_w - TRACK_HEADER_W - 6.0).max(200.0);
    let visible_duration = (project.timeline.target_duration_secs / state.zoom as f64).max(1.0);
    let time_to_x = |lane_rect: Rect, t_secs: f64| -> f32 {
        let f = (t_secs / visible_duration).clamp(0.0, 1.0) as f32;
        lane_rect.left() + f * lane_rect.width()
    };
    let x_to_time = |lane_rect: Rect, x: f32| -> f64 {
        let f = ((x - lane_rect.left()) / lane_rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        (f * visible_duration).clamp(0.0, project.timeline.target_duration_secs)
    };

    // Ruler Row
    let ruler_h = 20.0;
    let (ruler_full, _) = ui.allocate_exact_size(Vec2::new(total_w, ruler_h), Sense::hover());
    let ruler_hdr = Rect::from_min_size(ruler_full.min, Vec2::new(TRACK_HEADER_W, ruler_h));
    let ruler_lane = Rect::from_min_size(
        Pos2::new(ruler_full.left() + TRACK_HEADER_W + 4.0, ruler_full.top()),
        Vec2::new(lane_w, ruler_h),
    );
    let ruler_resp = ui.interact(ruler_lane, ui.id().with("stage_ruler"), Sense::click_and_drag());
    if ruler_resp.clicked() || ruler_resp.dragged() {
        if let Some(pos) = ruler_resp.interact_pointer_pos() {
            project.timeline.playhead_secs = x_to_time(ruler_lane, pos.x);
            state.dragging_playhead = true;
        }
    } else if state.dragging_playhead && !ui.input(|i| i.pointer.primary_down()) {
        state.dragging_playhead = false;
    }

    // Paint ruler header & ticks
    {
        let p = ui.painter();
        p.rect_filled(ruler_hdr, CornerRadius::ZERO, palette.surface);
        p.rect_stroke(ruler_hdr, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);
        let g = p.layout_no_wrap(
            format!("TIMELINE · {} FPS", project.timeline.fps),
            FontId::monospace(9.5),
            palette.ink_muted,
        );
        p.galley(Pos2::new(ruler_hdr.left() + 6.0, ruler_hdr.center().y - g.size().y * 0.5), g, palette.ink_muted);

        p.rect_filled(ruler_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(ruler_lane, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);

        let major_step = choose_ruler_step(visible_duration);
        let minor_step = major_step / 5.0;
        let mut t = 0.0;
        while t <= visible_duration + 1e-6 {
            let x = time_to_x(ruler_lane, t);
            let is_major = ((t / major_step) - (t / major_step).round()).abs() < 0.02;
            let tick_h = if is_major { 9.0 } else { 4.0 };
            p.line_segment(
                [Pos2::new(x, ruler_lane.bottom() - tick_h), Pos2::new(x, ruler_lane.bottom())],
                Stroke::new(1.0_f32, if is_major { palette.border_hi } else { palette.border }),
            );
            if is_major && x < ruler_lane.right() - 28.0 {
                let lbl = format_ruler_sec(t);
                let g = p.layout_no_wrap(lbl, FontId::monospace(9.0), palette.ink_muted);
                p.galley(Pos2::new(x + 3.0, ruler_lane.top() + 2.0), g, palette.ink_muted);
            }
            t += minor_step;
        }
    }

    ui.add_space(3.0);

    // Track 1: FLASHBACK CLIPS (42px)
    let t1_h = 42.0;
    let (t1_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t1_h), Sense::hover());
    let t1_hdr = Rect::from_min_size(t1_full.min, Vec2::new(TRACK_HEADER_W, t1_h));
    let t1_lane = Rect::from_min_size(
        Pos2::new(t1_full.left() + TRACK_HEADER_W + 4.0, t1_full.top()),
        Vec2::new(lane_w, t1_h),
    );
    paint_track_header_box(ui, palette, t1_hdr, "01 FLASHBACK CLIPS", palette.player);
    // Inline + ADD / MUB buttons inside track 1 header bottom row
    let hdr1_btn_rect = Rect::from_min_size(
        Pos2::new(t1_hdr.left() + 6.0, t1_hdr.bottom() - 23.0),
        Vec2::new(TRACK_HEADER_W - 12.0, 20.0),
    );
    let mut hdr1_ui = ui.new_child(egui::UiBuilder::new().max_rect(hdr1_btn_rect));
    hdr1_ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        if theme::term_button_compact(ui, palette, "+ ADD", ButtonTone::Focus).clicked() {
            actions.push(TimelineAction::AddDemoClip);
        }
        if theme::term_button_compact(ui, palette, "IMPORT MUB", ButtonTone::Bot).clicked() {
            actions.push(TimelineAction::ImportMub);
        }
    });

    // Paint stitched Flashback clip blocks
    {
        let p = ui.painter();
        p.rect_filled(t1_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(t1_lane, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);

        let total_f = total_ticks.max(1) as f64;
        let mut cursor_ticks = 0.0_f64;
        let clip_click_resp = ui.interact(t1_lane, ui.id().with("stage_clips_lane"), Sense::click());
        let click_pos = if clip_click_resp.clicked() {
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

            let x0 = time_to_x(t1_lane, s_norm * project.timeline.target_duration_secs);
            let x1 = time_to_x(t1_lane, e_norm * project.timeline.target_duration_secs);
            if x1 <= x0 + 1.0 {
                continue;
            }

            let block = Rect::from_min_max(
                Pos2::new(x0 + 1.0, t1_lane.top() + 3.0),
                Pos2::new((x1 - 1.0).max(x0 + 2.0), t1_lane.bottom() - 3.0),
            );
            let (fg, bg_tint) = palette.slot_color(clip.color_slot);
            let selected = *selected_clip_idx == idx;

            p.rect_filled(block, CornerRadius::ZERO, if selected { with_alpha(fg, 58) } else { bg_tint });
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
                    [Pos2::new(x0, t1_lane.top()), Pos2::new(x0, t1_lane.bottom())],
                    Stroke::new(1.5_f32, palette.warn),
                );
            }

            if block.width() > 54.0 {
                let clip_p = p.with_clip_rect(block.shrink2(Vec2::new(6.0, 2.0)));
                let g1 = clip_p.layout_no_wrap(clip.name.clone(), FontId::monospace(10.5), palette.ink);
                clip_p.galley(Pos2::new(block.left() + 7.0, block.top() + 4.0), g1, palette.ink);
                let sub = format!("{} · MC {}", clip.bot_name, clip.mc_version);
                let g2 = clip_p.layout_no_wrap(sub, FontId::monospace(9.5), fg);
                clip_p.galley(Pos2::new(block.left() + 7.0, block.top() + 20.0), g2, fg);
            }

            if let Some(cp) = click_pos
                && block.contains(cp)
            {
                *selected_clip_idx = idx;
                actions.push(TimelineAction::SelectClip(idx));
            }
        }
    }

    ui.add_space(3.0);

    // Track 2: TIME REMAP CURVE EDITOR (42px)
    let t2_h = 42.0;
    let (t2_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t2_h), Sense::hover());
    let t2_hdr = Rect::from_min_size(t2_full.min, Vec2::new(TRACK_HEADER_W, t2_h));
    let t2_lane = Rect::from_min_size(
        Pos2::new(t2_full.left() + TRACK_HEADER_W + 4.0, t2_full.top()),
        Vec2::new(lane_w, t2_h),
    );
    paint_track_header_box(ui, palette, t2_hdr, "02 TIME REMAP", palette.bot);
    {
        let p = ui.painter();
        let g = p.layout_no_wrap(
            format!("SPEED {now_speed:.0}x · DRAG PTS"),
            FontId::monospace(9.5),
            palette.ink_muted,
        );
        p.galley(Pos2::new(t2_hdr.left() + 6.0, t2_hdr.bottom() - 16.0), g, palette.ink_muted);
    }

    // Interactive speed-ramp curve
    let remap_resp = ui.interact(t2_lane, ui.id().with("stage_remap_lane"), Sense::click_and_drag());
    let curve_pad = 5.0;
    let curve_rect = t2_lane.shrink2(Vec2::new(0.0, curve_pad));

    if remap_resp.drag_started()
        && let Some(pos) = remap_resp.interact_pointer_pos()
    {
        let mut best: Option<(usize, f32)> = None;
        for (i, pt) in project.timeline.time_remap.iter().enumerate() {
            let px = time_to_x(t2_lane, pt.output_norm * project.timeline.target_duration_secs);
            let py = curve_rect.bottom() - pt.replay_norm as f32 * curve_rect.height();
            let d = pos.distance(Pos2::new(px, py));
            if d < 14.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        state.dragging_remap_idx = best.map(|(i, _)| i);
    }
    if remap_resp.dragged()
        && let Some(idx) = state.dragging_remap_idx
        && let Some(pos) = remap_resp.interact_pointer_pos()
    {
        let last = project.timeline.time_remap.len().saturating_sub(1);
        if idx > 0 && idx < last {
            let min_x = project.timeline.time_remap[idx - 1].output_norm + 0.03;
            let max_x = project.timeline.time_remap[idx + 1].output_norm - 0.03;
            let min_y = project.timeline.time_remap[idx - 1].replay_norm;
            let max_y = project.timeline.time_remap[idx + 1].replay_norm;
            let t_norm = (x_to_time(t2_lane, pos.x) / project.timeline.target_duration_secs).clamp(min_x, max_x);
            let r_norm = ((curve_rect.bottom() - pos.y) / curve_rect.height().max(1.0)) as f64;
            project.timeline.time_remap[idx].output_norm = t_norm;
            project.timeline.time_remap[idx].replay_norm = r_norm.clamp(min_y, max_y);
        }
    }
    if remap_resp.drag_stopped() {
        state.dragging_remap_idx = None;
    }

    {
        let p = ui.painter();
        p.rect_filled(t2_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(t2_lane, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);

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
        let samples = 72usize;
        let mut pts = Vec::with_capacity(samples + 1);
        for s in 0..=samples {
            let t_sec = visible_duration * (s as f64 / samples as f64);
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

        // Control point handles
        for (i, pt) in project.timeline.time_remap.iter().enumerate() {
            let x = time_to_x(t2_lane, pt.output_norm * project.timeline.target_duration_secs);
            let y = curve_rect.bottom() - pt.replay_norm as f32 * curve_rect.height();
            let active = state.dragging_remap_idx == Some(i);
            let r = if active { 5.0 } else { 3.8 };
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

    ui.add_space(3.0);

    // Track 3: CAMERAS & CUTS (36px)
    let t3_h = 36.0;
    let (t3_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t3_h), Sense::hover());
    let t3_hdr = Rect::from_min_size(t3_full.min, Vec2::new(TRACK_HEADER_W, t3_h));
    let t3_lane = Rect::from_min_size(
        Pos2::new(t3_full.left() + TRACK_HEADER_W + 4.0, t3_full.top()),
        Vec2::new(lane_w, t3_h),
    );
    paint_track_header_box(ui, palette, t3_hdr, "03 CAMERAS & CUTS", palette.warn);
    {
        let p = ui.painter();
        let g = p.layout_no_wrap(
            format!(
                "{} CAMS · {} CUTS",
                project.camera_tracks.len(),
                project.camera_cuts.len()
            ),
            FontId::monospace(9.5),
            palette.ink_muted,
        );
        p.galley(Pos2::new(t3_hdr.left() + 6.0, t3_hdr.bottom() - 15.0), g, palette.ink_muted);
    }

    let cam_lane_resp = ui.interact(t3_lane, ui.id().with("stage_cams_lane"), Sense::click_and_drag());
    let kf_y = t3_lane.bottom() - 10.0;

    if cam_lane_resp.drag_started()
        && let Some(pos) = cam_lane_resp.interact_pointer_pos()
    {
        let mut found = None;
        for (ti, track) in project.camera_tracks.iter().enumerate() {
            for (ki, kf) in track.keyframes.iter().enumerate() {
                let x = time_to_x(t3_lane, kf.time_secs);
                if pos.distance(Pos2::new(x, kf_y)) < 11.0 {
                    found = Some((ti, ki));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        state.dragging_keyframe = found;
        if let Some((ti, ki)) = found {
            *selected_camera_idx = ti;
            *selected_keyframe_idx = ki;
            actions.push(TimelineAction::SelectCameraKeyframe(ti, ki));
        }
    }
    if cam_lane_resp.dragged()
        && let Some((ti, ki)) = state.dragging_keyframe
        && let Some(pos) = cam_lane_resp.interact_pointer_pos()
    {
        let new_t = x_to_time(t3_lane, pos.x);
        if let Some(track) = project.camera_tracks.get_mut(ti)
            && let Some(kf) = track.keyframes.get_mut(ki)
        {
            kf.time_secs = new_t;
        }
    }
    if cam_lane_resp.drag_stopped() {
        if let Some((ti, _)) = state.dragging_keyframe
            && let Some(track) = project.camera_tracks.get_mut(ti)
        {
            track.keyframes.sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
        }
        state.dragging_keyframe = None;
    }
    if cam_lane_resp.clicked()
        && let Some(pos) = cam_lane_resp.interact_pointer_pos()
    {
        for (ti, track) in project.camera_tracks.iter().enumerate() {
            for (ki, kf) in track.keyframes.iter().enumerate() {
                let x = time_to_x(t3_lane, kf.time_secs);
                if pos.distance(Pos2::new(x, kf_y)) < 11.0 {
                    *selected_camera_idx = ti;
                    *selected_keyframe_idx = ki;
                    project.timeline.playhead_secs = kf.time_secs;
                    actions.push(TimelineAction::SelectCameraKeyframe(ti, ki));
                }
            }
        }
    }

    {
        let p = ui.painter();
        p.rect_filled(t3_lane, CornerRadius::ZERO, palette.bg);
        p.rect_stroke(t3_lane, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);

        // Upper half: Director Camera Cut segments
        for cut in &project.camera_cuts {
            let x0 = time_to_x(t3_lane, cut.start_secs);
            let x1 = time_to_x(t3_lane, cut.end_secs);
            if x1 <= x0 + 2.0 {
                continue;
            }
            let slot = project
                .camera_tracks
                .iter()
                .find(|t| t.id == cut.track_id)
                .map_or(0, |t| t.color_slot);
            let (fg, bg_tint) = palette.slot_color(slot);
            let seg = Rect::from_min_max(
                Pos2::new(x0 + 1.0, t3_lane.top() + 3.0),
                Pos2::new((x1 - 1.0).max(x0 + 2.0), t3_lane.top() + 20.0),
            );
            p.rect_filled(seg, CornerRadius::ZERO, bg_tint);
            p.rect_stroke(seg, CornerRadius::ZERO, Stroke::new(1.0_f32, fg), StrokeKind::Inside);
            if seg.width() > 48.0 {
                let cp = p.with_clip_rect(seg.shrink2(Vec2::new(4.0, 1.0)));
                let g = cp.layout_no_wrap(cut.label.clone(), FontId::monospace(9.5), fg);
                cp.galley(Pos2::new(seg.left() + 5.0, seg.center().y - g.size().y * 0.5), g, fg);
            }
        }

        // Lower half: Camera Keyframe Diamonds
        p.line_segment(
            [Pos2::new(t3_lane.left(), kf_y), Pos2::new(t3_lane.right(), kf_y)],
            Stroke::new(1.0_f32, palette.border),
        );
        for (ti, track) in project.camera_tracks.iter().enumerate() {
            let (fg, _) = palette.slot_color(track.color_slot);
            for (ki, kf) in track.keyframes.iter().enumerate() {
                let x = time_to_x(t3_lane, kf.time_secs);
                let sel = *selected_camera_idx == ti && *selected_keyframe_idx == ki;
                let r = if sel { 5.5 } else { 4.2 };
                let diamond = vec![
                    Pos2::new(x, kf_y - r),
                    Pos2::new(x + r, kf_y),
                    Pos2::new(x, kf_y + r),
                    Pos2::new(x - r, kf_y),
                ];
                p.add(Shape::convex_polygon(
                    diamond,
                    if sel { palette.warn } else { fg },
                    Stroke::new(1.0_f32, palette.bg),
                ));
            }
        }
    }

    ui.add_space(3.0);

    // Track 4: LOOK / SKY (28px)
    let t4_h = 28.0;
    let (t4_full, _) = ui.allocate_exact_size(Vec2::new(total_w, t4_h), Sense::hover());
    let t4_hdr = Rect::from_min_size(t4_full.min, Vec2::new(TRACK_HEADER_W, t4_h));
    let t4_lane = Rect::from_min_size(
        Pos2::new(t4_full.left() + TRACK_HEADER_W + 4.0, t4_full.top()),
        Vec2::new(lane_w, t4_h),
    );
    paint_track_header_box(ui, palette, t4_hdr, "04 LOOK / SKY", palette.cf);

    let look_click = ui.interact(t4_lane, ui.id().with("stage_look_lane"), Sense::click());
    if look_click.clicked()
        && let Some(pos) = look_click.interact_pointer_pos()
    {
        for lk in &project.look_keyframes {
            let x = time_to_x(t4_lane, lk.time_secs);
            if (pos.x - x).abs() < 34.0 {
                project.timeline.playhead_secs = lk.time_secs;
                project.look.time_of_day = lk.time_of_day;
                project.look.preset = lk.preset;
            }
        }
    }

    {
        let p = ui.painter();
        p.rect_filled(t4_lane, CornerRadius::ZERO, palette.bg);

        // Subtle atmospheric gradient ribbon across the lane
        let strips = 32usize;
        let sw = t4_lane.width() / strips as f32 + 1.0;
        for i in 0..strips {
            let t_sec = visible_duration * (i as f64 / strips as f64);
            let (tod, _, _) = project.evaluated_sky_at(t_sec);
            let col = tod_ribbon_color(tod);
            let r = Rect::from_min_size(
                Pos2::new(t4_lane.left() + i as f32 * (t4_lane.width() / strips as f32), t4_lane.top() + 1.0),
                Vec2::new(sw, t4_lane.height() - 2.0),
            );
            p.rect_filled(r, CornerRadius::ZERO, with_alpha(col, 95));
        }
        p.rect_stroke(t4_lane, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);

        for lk in &project.look_keyframes {
            let x = time_to_x(t4_lane, lk.time_secs);
            p.line_segment(
                [Pos2::new(x, t4_lane.top() + 1.0), Pos2::new(x, t4_lane.bottom() - 1.0)],
                Stroke::new(1.5_f32, palette.cf),
            );
            let tag = format!("{} {:02.0}h", lk.label, lk.time_of_day);
            let g = p.layout_no_wrap(tag, FontId::monospace(9.0), palette.ink);
            let pill = Rect::from_min_size(
                Pos2::new((x + 3.0).min(t4_lane.right() - g.size().x - 8.0), t4_lane.center().y - 8.0),
                Vec2::new(g.size().x + 6.0, 16.0),
            );
            p.rect_filled(pill, CornerRadius::ZERO, with_alpha(palette.bg, 210));
            p.rect_stroke(pill, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.cf), StrokeKind::Inside);
            p.galley(Pos2::new(pill.left() + 3.0, pill.center().y - g.size().y * 0.5), g, palette.ink);
        }
    }

    // 3. Global Playhead Needle spanning Ruler + all 4 tracks
    {
        let p = ui.painter();
        let px = time_to_x(ruler_lane, project.timeline.playhead_secs);
        let top_y = ruler_lane.top();
        let bot_y = t4_lane.bottom();

        // Sharp triangular/rectangular playhead cap
        let head_poly = vec![
            Pos2::new(px - 6.0, top_y),
            Pos2::new(px + 6.0, top_y),
            Pos2::new(px + 6.0, top_y + 7.0),
            Pos2::new(px, top_y + 13.0),
            Pos2::new(px - 6.0, top_y + 7.0),
        ];
        p.add(Shape::convex_polygon(head_poly, palette.danger, Stroke::NONE));
        p.line_segment(
            [Pos2::new(px, top_y + 12.0), Pos2::new(px, bot_y)],
            Stroke::new(1.6_f32, palette.danger),
        );
    }

    actions
}

fn paint_track_header_box(
    ui: &egui::Ui,
    palette: &Palette,
    rect: Rect,
    title: &str,
    accent: Color32,
) {
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::ZERO, palette.surface);
    p.rect_stroke(rect, CornerRadius::ZERO, Stroke::new(1.0_f32, palette.border), StrokeKind::Inside);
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
