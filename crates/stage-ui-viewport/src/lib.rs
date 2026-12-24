//! Interactive 3D wgpu HDR viewport with Blender-style navigation,
//! camera spline/frustum gizmos, safe frames, rule-of-thirds, and ModsUndBots HUD overlays.

use std::sync::Arc;

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2,
};
use glam::Vec3;
use stage_types::{
    CameraPose, CameraTrack, EvaluatedCamera, FlyCamState, OverlayPicture, PreviewMode, RenderMode,
    StageProject, eval_time_remap_norm,
};

use stage_session::Canvas;
use stage_session::session::SessionEngine;
use stage_ui::{self as theme, Palette, rgba, with_alpha};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeFrameMode {
    Off,
    /// The format chosen for the export.
    Export,
    Aspect16x9,
    Aspect21x9,
}

impl SafeFrameMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Safe frame off",
            Self::Export => "Export frame",
            Self::Aspect16x9 => "Safe frame 16:9",
            Self::Aspect21x9 => "Safe frame 21:9",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Export,
            Self::Export => Self::Aspect16x9,
            Self::Aspect16x9 => Self::Aspect21x9,
            Self::Aspect21x9 => Self::Off,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Projection {
    Perspective,
    Orthographic,
    Axis,
}

fn flight_movement(input: &egui::InputState, arrows: bool) -> Vec3 {
    use egui::Key;
    if !input.focused || input.modifiers.command {
        return Vec3::ZERO;
    }
    let down = |key| input.key_down(key);
    let axis = |positive, negative| i32::from(positive) as f32 - i32::from(negative) as f32;
    Vec3::new(
        axis(
            down(Key::W) || arrows && down(Key::ArrowUp),
            down(Key::S) || arrows && down(Key::ArrowDown),
        ),
        axis(
            down(Key::D) || arrows && down(Key::ArrowRight),
            down(Key::A) || arrows && down(Key::ArrowLeft),
        ),
        axis(down(Key::E), down(Key::Q)),
    )
}

fn move_fly_camera(camera: &mut FlyCamState, movement: Vec3, dt: f32, modifiers: egui::Modifiers) {
    let speed_scale = if modifiers.alt { 0.2 } else { 1.0 };
    camera.apply_wasd_qe(
        movement.x,
        movement.y,
        movement.z,
        dt.clamp(0.0, 0.05) * speed_scale,
        modifiers.shift && !modifiers.alt,
    );
}

struct WalkNavigation {
    camera: FlyCamState,
    roll_deg: f32,
    confirm: Option<bool>,
}

pub struct ViewportState {
    pub orbit_yaw_deg: f32,
    pub orbit_pitch_deg: f32,
    pub orbit_distance: f32,
    pub orbit_target: Vec3,
    navigation_roll_deg: f32,
    projection: Projection,
    timeline_camera: bool,
    preview_track_id: Option<String>,
    walk: Option<WalkNavigation>,
    pub pointer_over_viewport: bool,
    manual_orbit_active: bool,
    fly_cam_mode: bool,
    pub fly_cam: FlyCamState,
    pub show_splines: bool,
    pub show_frustum: bool,
    pub show_thirds: bool,
    pub safe_frame: SafeFrameMode,
    overlay: Option<(Arc<OverlayPicture>, egui::TextureHandle)>,
}

impl Default for ViewportState {
    fn default() -> Self {
        let mut fly_cam = FlyCamState {
            position: Vec3::new(-45.0, 96.0, 68.0),
            yaw_deg: 34.0,
            pitch_deg: -18.0,
            fov_deg: 68.0,
            move_speed: 36.0,
        };
        fly_cam.look_at(Vec3::new(0.0, 78.0, 0.0));
        Self {
            orbit_yaw_deg: -34.0,
            orbit_pitch_deg: 21.0,
            orbit_distance: 88.0,
            orbit_target: Vec3::new(0.0, 76.0, 0.0),
            navigation_roll_deg: 0.0,
            projection: Projection::Perspective,
            timeline_camera: false,
            preview_track_id: None,
            walk: None,
            pointer_over_viewport: false,
            manual_orbit_active: false,
            fly_cam_mode: false,
            fly_cam,
            show_splines: false,
            show_frustum: false,
            show_thirds: true,
            safe_frame: SafeFrameMode::Export,
            overlay: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewportAction {
    JumpToPlayer,
    FrameWorld,
    /// Render the current frame with the export settings.
    FinalPreview,
}

impl ViewportState {
    /// Draws titles and names over the picture in `rect`.
    fn show_overlay(
        &mut self,
        painter: &egui::Painter,
        rect: Rect,
        picture: Option<Arc<OverlayPicture>>,
    ) {
        let Some(picture) = picture else {
            self.overlay = None;
            return;
        };
        let scale = painter.ctx().pixels_per_point();
        let place = Rect::from_min_size(
            rect.min + Vec2::new(picture.x as f32, picture.y as f32) / scale,
            Vec2::new(picture.width as f32, picture.height as f32) / scale,
        );
        if !matches!(&self.overlay, Some((shown, _)) if Arc::ptr_eq(shown, &picture)) {
            let size = [picture.width as usize, picture.height as usize];
            let image = egui::ColorImage::from_rgba_premultiplied(size, &picture.rgba);
            let options = egui::TextureOptions::LINEAR;
            let texture = match self.overlay.take() {
                Some((_, mut texture)) => {
                    texture.set(image, options);
                    texture
                }
                None => painter.ctx().load_texture("overlay", image, options),
            };
            self.overlay = Some((picture, texture));
        }
        if let Some((_, texture)) = &self.overlay {
            let whole = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
            painter.image(texture.id(), place, whole, egui::Color32::WHITE);
        }
    }

    /// Resets orbit & fly-cam around a new world anchor (e.g. after loading a real Flashback replay).
    pub fn focus_world_anchor(&mut self, anchor: Vec3, project: &StageProject) {
        self.orbit_target = anchor + Vec3::new(0.0, 10.0, 0.0);
        self.orbit_distance = 72.0;
        self.follow_director();
        if let Some((_, eval)) = project.active_camera_at(project.timeline.playhead_secs) {
            self.fly_cam.sync_from_pose(CameraPose::from(eval));
        } else {
            self.fly_cam.position = anchor + Vec3::new(-44.0, 38.0, 52.0);
            self.fly_cam.look_at(self.orbit_target);
        }
    }

    pub fn follow_director(&mut self) {
        self.preview_track_id = None;
        self.timeline_camera = false;
        self.follow_animation();
    }

    pub fn follow_animation(&mut self) {
        self.manual_orbit_active = false;
        self.fly_cam_mode = false;
        self.projection = Projection::Perspective;
    }

    pub fn preview_camera(&mut self, id: &str) {
        self.preview_track_id = Some(id.to_owned());
        self.timeline_camera = false;
        self.follow_animation();
    }

    fn evaluated_camera<'a>(
        &self,
        project: &'a StageProject,
    ) -> Option<(&'a CameraTrack, EvaluatedCamera)> {
        let time = project.timeline.playhead_secs;
        if !self.timeline_camera
            && let Some(id) = &self.preview_track_id
            && let Some(track) = project.camera_tracks.iter().find(|track| &track.id == id)
            && let Some(eval) = project.camera_shot(track, time)
        {
            return Some((track, eval));
        }
        project.active_camera_at(time)
    }

    /// Jumps Free Fly-Cam into a crisp 3/4 view aimed directly at `player_pos`.
    pub fn jump_to_target(&mut self, cam_pos: Vec3, look_target: Vec3) {
        self.timeline_camera = false;
        self.projection = Projection::Perspective;
        self.fly_cam.position = cam_pos;
        self.navigation_roll_deg = 0.0;
        self.fly_cam.look_at(look_target);
        self.fly_cam_mode = true;
        self.manual_orbit_active = false;
        self.orbit_target = look_target;
        self.orbit_distance = (cam_pos - look_target).length().clamp(12.0, 320.0);
    }

    pub fn frame_target(&mut self, cam_pos: Vec3, look_target: Vec3) {
        self.jump_to_target(cam_pos, look_target);
        self.begin_orbit(self.fly_cam.pose(), look_target);
    }

    pub fn has_manual_view(&self) -> bool {
        !self.timeline_camera && (self.fly_cam_mode || self.manual_orbit_active)
    }

    pub fn walk_active(&self) -> bool {
        self.walk.is_some()
    }

    pub fn capture_walk_buttons(&mut self, raw_input: &mut egui::RawInput) {
        let Some(walk) = &mut self.walk else { return };
        raw_input.events.retain(|event| {
            if let egui::Event::PointerButton {
                button, pressed, ..
            } = event
            {
                if *pressed && walk.confirm.is_none() {
                    walk.confirm = match button {
                        egui::PointerButton::Primary => Some(true),
                        egui::PointerButton::Secondary => Some(false),
                        _ => None,
                    };
                }
                return false;
            }
            true
        });
    }

    /// What the view is about: the middle of an orbit, or else what a camera has in focus.
    pub fn subject(&self, project: &StageProject) -> Vec3 {
        if self.manual_orbit_active && !self.timeline_camera {
            return self.orbit_target;
        }
        let pose = self.current_camera_pose(project);
        let distance = match self.evaluated_camera(project) {
            Some((_, camera)) if !self.fly_cam_mode || self.timeline_camera => {
                camera.focus_distance
            }
            _ => 24.0,
        };
        pose.position + pose.forward() * distance.clamp(2.0, 400.0)
    }

    /// Returns the live camera pose currently viewed in the viewport.
    pub fn current_camera_pose(&self, project: &StageProject) -> CameraPose {
        if let Some(walk) = &self.walk {
            return CameraPose {
                roll_deg: walk.roll_deg,
                ..walk.camera.pose()
            };
        }
        if self.timeline_camera
            && let Some((_, eval)) = project.active_camera_at(project.timeline.playhead_secs)
        {
            return CameraPose::from(eval);
        }
        if self.fly_cam_mode {
            return CameraPose {
                roll_deg: self.navigation_roll_deg,
                ..self.fly_cam.pose()
            };
        }
        if self.manual_orbit_active {
            let yaw = self.orbit_yaw_deg.to_radians();
            let pitch = self.orbit_pitch_deg.to_radians();
            let eye = self.orbit_target
                + Vec3::new(
                    self.orbit_distance * pitch.cos() * yaw.sin(),
                    self.orbit_distance * pitch.sin(),
                    self.orbit_distance * pitch.cos() * yaw.cos(),
                );
            return CameraPose {
                position: eye,
                yaw_deg: -self.orbit_yaw_deg,
                pitch_deg: -self.orbit_pitch_deg,
                roll_deg: self.navigation_roll_deg,
                fov_deg: self.fly_cam.fov_deg,
            };
        }
        self.evaluated_camera(project)
            .map_or_else(|| self.fly_cam.pose(), |(_, eval)| CameraPose::from(eval))
    }

    fn begin_orbit(&mut self, pose: CameraPose, focus: Vec3) {
        if self.timeline_camera {
            self.timeline_camera = false;
            self.projection = Projection::Perspective;
        }
        let forward = pose.forward();
        let offset = focus - pose.position;
        let depth = offset.dot(forward);
        self.orbit_distance = if depth > 1.0 {
            depth
        } else {
            offset.length().max(1.0)
        };
        self.orbit_target = pose.position + forward * self.orbit_distance;
        self.orbit_yaw_deg = -pose.yaw_deg;
        self.orbit_pitch_deg = -pose.pitch_deg;
        self.fly_cam.fov_deg = pose.fov_deg;
        self.navigation_roll_deg = pose.roll_deg;
        self.manual_orbit_active = true;
        self.fly_cam_mode = false;
    }

    fn ensure_orbit(&mut self, project: &StageProject) {
        if !self.manual_orbit_active || self.timeline_camera {
            self.begin_orbit(self.current_camera_pose(project), self.orbit_target);
        }
    }

    fn begin_fly(&mut self, pose: CameraPose) {
        self.fly_cam.sync_from_pose(pose);
        self.navigation_roll_deg = pose.roll_deg;
        self.timeline_camera = false;
        self.projection = Projection::Perspective;
        self.fly_cam_mode = true;
        self.manual_orbit_active = false;
    }

    fn toggle_timeline_camera(&mut self, project: &StageProject) {
        if self.timeline_camera {
            self.timeline_camera = false;
        } else if self.preview_track_id.is_none() && !self.has_manual_view() {
            self.ensure_orbit(project);
        } else if project
            .active_camera_at(project.timeline.playhead_secs)
            .is_some()
        {
            self.timeline_camera = true;
        }
    }

    fn orbit(&mut self, yaw_delta: f32, pitch_delta: f32) {
        if yaw_delta == 0.0 && pitch_delta == 0.0 {
            return;
        }
        self.orbit_yaw_deg = (self.orbit_yaw_deg + yaw_delta).rem_euclid(360.0);
        self.orbit_pitch_deg = (self.orbit_pitch_deg + pitch_delta).clamp(-90.0, 90.0);
        if self.projection == Projection::Axis {
            self.projection = Projection::Perspective;
        }
    }

    fn pan(&mut self, delta: Vec2, height: f32, pose: CameraPose) {
        let view = pose.view_matrix();
        let scale = self.view_height() / height.max(1.0);
        self.orbit_target +=
            (view.row(1).truncate() * delta.y - view.row(0).truncate() * delta.x) * scale;
    }

    fn view_height(&self) -> f32 {
        2.0 * self.orbit_distance * (self.fly_cam.fov_deg.to_radians() * 0.5).tan()
    }

    fn orthographic_height(&self) -> Option<f32> {
        (self.manual_orbit_active
            && !self.timeline_camera
            && self.walk.is_none()
            && self.projection != Projection::Perspective)
            .then(|| self.view_height())
    }

    fn zoom(&mut self, amount: f32) {
        self.orbit_distance = (self.orbit_distance * (-amount * 0.0025).exp()).clamp(1.0, 4096.0);
    }

    fn start_walk(&mut self, pose: CameraPose, ctx: &egui::Context) {
        let mut camera = self.fly_cam;
        camera.sync_from_pose(pose);
        self.walk = Some(WalkNavigation {
            camera,
            roll_deg: pose.roll_deg,
            confirm: None,
        });
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
            egui::viewport::CursorGrab::Confined,
        ));
        ctx.set_cursor_icon(egui::CursorIcon::None);
    }

    fn update_walk(&mut self, ui: &egui::Ui, navigation_enabled: bool) {
        let Some(walk) = &mut self.walk else { return };
        let finish = ui.input(|i| {
            if !navigation_enabled || !i.focused || i.key_pressed(egui::Key::Escape) {
                Some(false)
            } else if i.key_pressed(egui::Key::Enter) {
                Some(true)
            } else {
                walk.confirm
            }
        });
        if let Some(confirm) = finish {
            let pose = CameraPose {
                roll_deg: walk.roll_deg,
                ..walk.camera.pose()
            };
            let speed = walk.camera.move_speed;
            self.walk = None;
            ui.ctx()
                .send_viewport_cmd(egui::ViewportCommand::CursorGrab(
                    egui::viewport::CursorGrab::None,
                ));
            ui.ctx().set_cursor_icon(egui::CursorIcon::Default);
            if confirm {
                self.begin_fly(pose);
                self.fly_cam.move_speed = speed;
            }
            return;
        }

        ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        ui.input(|i| {
            let delta = i.pointer.motion().unwrap_or_else(|| i.pointer.delta());
            let sensitivity = 0.20 * (walk.camera.fov_deg / 68.0);
            walk.camera.apply_look_delta(delta.x, delta.y, sensitivity);
            walk.camera.adjust_speed_scroll(i.raw_scroll_delta.y);

            let movement = flight_movement(i, true);
            if movement != Vec3::ZERO {
                move_fly_camera(&mut walk.camera, movement, i.stable_dt, i.modifiers);
                ui.ctx().request_repaint();
            }
        });
    }

    fn apply_view_key(
        &mut self,
        key: egui::Key,
        modifiers: egui::Modifiers,
        pose: CameraPose,
        height: f32,
    ) {
        use egui::Key;
        match key {
            Key::Num1 | Key::Num3 | Key::Num7 => {
                let (yaw, pitch) = match key {
                    Key::Num3 => (90.0, 0.0),
                    Key::Num7 => (0.0, 90.0),
                    _ => (0.0, 0.0),
                };
                self.orbit_yaw_deg = yaw
                    + if modifiers.ctrl && key != Key::Num7 {
                        180.0
                    } else {
                        0.0
                    };
                self.orbit_pitch_deg = if modifiers.ctrl { -pitch } else { pitch };
                self.navigation_roll_deg = 0.0;
                self.projection = Projection::Axis;
            }
            Key::Num5 => {
                self.projection = if self.projection == Projection::Perspective {
                    Projection::Orthographic
                } else {
                    Projection::Perspective
                };
            }
            Key::Num9 => {
                self.orbit_yaw_deg = (self.orbit_yaw_deg + 180.0).rem_euclid(360.0);
                self.orbit_pitch_deg = -self.orbit_pitch_deg;
            }
            Key::Plus => self.zoom(100.0),
            Key::Minus => self.zoom(-100.0),
            Key::Num2 | Key::Num4 | Key::Num6 | Key::Num8 => {
                let x = (key == Key::Num4) as i32 - (key == Key::Num6) as i32;
                let y = (key == Key::Num2) as i32 - (key == Key::Num8) as i32;
                if modifiers.ctrl {
                    self.pan(Vec2::new(x as f32, -y as f32) * height * 0.08, height, pose);
                } else if modifiers.shift {
                    self.navigation_roll_deg =
                        (self.navigation_roll_deg + x as f32 * 15.0).rem_euclid(360.0);
                } else {
                    self.orbit(x as f32 * 15.0, -y as f32 * 15.0);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_viewport(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut ViewportState,
    session: Option<&mut SessionEngine>,
    elapsed_secs: f32,
    navigation_enabled: bool,
) -> Vec<ViewportAction> {
    let has_scene = session.is_some();
    let mut actions = Vec::new();
    let avail = ui.available_size();
    let (rect, resp) = ui.allocate_exact_size(avail.max(Vec2::splat(1.0)), Sense::click_and_drag());

    let is_real_replay = session.as_ref().is_some_and(|s| s.is_real_replay_loaded());
    let is_saved_world = session.as_ref().is_some_and(|s| s.has_loaded_world()) && !is_real_replay;

    state.pointer_over_viewport = ui.rect_contains_pointer(rect);
    if state.walk_active() {
        state.update_walk(ui, navigation_enabled);
    } else if navigation_enabled {
        use egui::Key;
        let (scroll_y, modifiers) = ui.input(|i| (i.raw_scroll_delta.y, i.modifiers));
        let freelook = resp.dragged_by(egui::PointerButton::Secondary);
        let can_move = (resp.hovered() || freelook) && !ui.ctx().wants_keyboard_input();
        let (movement, dt) = ui.input(|input| (flight_movement(input, false), input.stable_dt));
        if can_move && (freelook || movement != Vec3::ZERO) {
            if !state.fly_cam_mode || state.timeline_camera {
                state.begin_fly(state.current_camera_pose(project));
            }
            if freelook {
                let delta = resp.drag_delta();
                let sensitivity = 0.24 * state.fly_cam.fov_deg / 68.0;
                state
                    .fly_cam
                    .apply_look_delta(delta.x, delta.y, sensitivity);
                if !modifiers.ctrl {
                    state.fly_cam.adjust_speed_scroll(scroll_y);
                }
            }
            move_fly_camera(&mut state.fly_cam, movement, dt, modifiers);
            ui.ctx().request_repaint();
        }
        let middle_drag = resp.dragged_by(egui::PointerButton::Middle);
        let zoom_scroll =
            if resp.hovered() && !freelook && movement == Vec3::ZERO && !modifiers.ctrl {
                scroll_y
            } else {
                0.0
            };
        if middle_drag || zoom_scroll != 0.0 {
            state.ensure_orbit(project);
            let delta = resp.drag_delta();
            if middle_drag && modifiers.ctrl {
                state.zoom(-delta.y * 3.0);
            } else if middle_drag && modifiers.shift {
                let pose = state.current_camera_pose(project);
                state.pan(delta, rect.height(), pose);
            } else if middle_drag {
                state.orbit(delta.x * 0.35, delta.y * 0.30);
            }
            if zoom_scroll != 0.0 {
                if modifiers.alt {
                    state.fly_cam.fov_deg =
                        (state.fly_cam.fov_deg * (-zoom_scroll * 0.0025).exp()).clamp(15.0, 130.0);
                } else {
                    state.zoom(zoom_scroll);
                }
            }
        }

        if state.pointer_over_viewport && !ui.ctx().wants_keyboard_input() {
            let key = ui.input(|i| {
                i.events.iter().find_map(|event| {
                    let egui::Event::Key {
                        key,
                        physical_key,
                        modifiers,
                        pressed: true,
                        repeat,
                        ..
                    } = event
                    else {
                        return None;
                    };
                    let key = if *physical_key == Some(Key::Backtick) {
                        Key::Backtick
                    } else {
                        *key
                    };
                    let accepted = match key {
                        Key::Backtick => {
                            modifiers.shift && !modifiers.command && !modifiers.alt && !repeat
                        }
                        Key::Num1 | Key::Num3 | Key::Num7 => !modifiers.alt && !modifiers.shift,
                        Key::Num2 | Key::Num4 | Key::Num6 | Key::Num8 => !modifiers.alt,
                        Key::Num0
                        | Key::Num5
                        | Key::Num9
                        | Key::Home
                        | Key::Period
                        | Key::Comma => !modifiers.any() && !repeat,
                        Key::Plus | Key::Minus => !modifiers.command && !modifiers.alt,
                        _ => false,
                    };
                    accepted.then_some((key, *modifiers))
                })
            });
            if let Some((key, modifiers)) = key {
                match key {
                    Key::Backtick => state.start_walk(state.current_camera_pose(project), ui.ctx()),
                    Key::Num0 => state.toggle_timeline_camera(project),
                    Key::Home => actions.push(ViewportAction::FrameWorld),
                    Key::Period | Key::Comma => actions.push(ViewportAction::JumpToPlayer),
                    _ => {
                        state.ensure_orbit(project);
                        let pose = state.current_camera_pose(project);
                        state.apply_view_key(key, modifiers, pose, rect.height());
                    }
                }
            }
        }
    }

    let camera = state.current_camera_pose(project);
    let lens = state.evaluated_camera(project).map(|(_, lens)| lens);
    let mut renderer = RenderMode::Raster;
    let mut tod = project
        .effective_look_at(project.timeline.playhead_secs, None)
        .time_of_day;
    let painter = ui.painter_at(rect);

    // 2. Render live 3D wgpu HDR scene via `egui_wgpu::CallbackTrait`!
    if let Some(eng) = session {
        let frame_params = eng.prepare_viewport_frame(
            project,
            camera,
            lens,
            state.orthographic_height(),
            state.show_splines,
            state.show_frustum,
            elapsed_secs,
        );
        tod = frame_params.look.time_of_day;
        renderer = frame_params.look.renderer;
        let overlay = {
            let scale = ui.ctx().pixels_per_point();
            let (width, height) = project.export.dimensions();
            let export = fit_aspect_rect(rect, width as f32 / height as f32);
            let corner = (export.min - rect.min) * scale;
            let canvas = Canvas {
                size: (
                    (rect.width() * scale).round() as u32,
                    (rect.height() * scale).round() as u32,
                ),
                export: [
                    corner.x,
                    corner.y,
                    export.width() * scale,
                    export.height() * scale,
                ],
            };
            eng.overlay(project, &frame_params, canvas)
        };
        let cb = stage_render::paint_callback(rect, Arc::clone(&eng.renderer), frame_params);
        painter.add(cb);
        state.show_overlay(&painter, rect, overlay);
    } else {
        painter.rect_filled(rect, CornerRadius::ZERO, palette.bg);
    }

    // 3. Safe Frames & Rule-of-Thirds Guides
    let guide_rect = match state.safe_frame {
        SafeFrameMode::Off => rect,
        // The view angle is vertical, so at full height this is exactly what gets exported.
        SafeFrameMode::Export => {
            let (width, height) = project.export.dimensions();
            fit_aspect_rect(rect, width as f32 / height as f32)
        }
        SafeFrameMode::Aspect16x9 => fit_aspect_rect(rect.shrink(14.0), 16.0 / 9.0),
        SafeFrameMode::Aspect21x9 => fit_aspect_rect(rect.shrink(14.0), 21.0 / 9.0),
    };

    if state.safe_frame != SafeFrameMode::Off {
        let matte = rgba(8, 10, 16, 86);
        if guide_rect.top() > rect.top() {
            painter.rect_filled(
                Rect::from_min_max(rect.min, Pos2::new(rect.right(), guide_rect.top())),
                CornerRadius::ZERO,
                matte,
            );
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(rect.left(), guide_rect.bottom()), rect.max),
                CornerRadius::ZERO,
                matte,
            );
        }
        if guide_rect.left() > rect.left() {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(rect.left(), guide_rect.top()),
                    Pos2::new(guide_rect.left(), guide_rect.bottom()),
                ),
                CornerRadius::ZERO,
                matte,
            );
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(guide_rect.right(), guide_rect.top()),
                    Pos2::new(rect.right(), guide_rect.bottom()),
                ),
                CornerRadius::ZERO,
                matte,
            );
        }

        let brk = Stroke::new(1.2_f32, with_alpha(palette.ink, 175));
        let len = 14.0;
        let corners = [
            (
                guide_rect.left_top(),
                Vec2::new(len, 0.0),
                Vec2::new(0.0, len),
            ),
            (
                guide_rect.right_top(),
                Vec2::new(-len, 0.0),
                Vec2::new(0.0, len),
            ),
            (
                guide_rect.left_bottom(),
                Vec2::new(len, 0.0),
                Vec2::new(0.0, -len),
            ),
            (
                guide_rect.right_bottom(),
                Vec2::new(-len, 0.0),
                Vec2::new(0.0, -len),
            ),
        ];
        for (c, dx, dy) in corners {
            painter.line_segment([c, c + dx], brk);
            painter.line_segment([c, c + dy], brk);
        }
    }

    if state.show_thirds {
        let third_col = rgba(235, 240, 250, 36);
        let st = Stroke::new(1.0_f32, third_col);
        for i in 1..=2 {
            let f = i as f32 / 3.0;
            let x = guide_rect.left() + guide_rect.width() * f;
            let y = guide_rect.top() + guide_rect.height() * f;
            painter.line_segment(
                [
                    Pos2::new(x, guide_rect.top()),
                    Pos2::new(x, guide_rect.bottom()),
                ],
                st,
            );
            painter.line_segment(
                [
                    Pos2::new(guide_rect.left(), y),
                    Pos2::new(guide_rect.right(), y),
                ],
                st,
            );
        }
        let cc = guide_rect.center();
        painter.line_segment(
            [cc - Vec2::new(7.0, 0.0), cc + Vec2::new(7.0, 0.0)],
            Stroke::new(1.0_f32, rgba(235, 240, 250, 95)),
        );
        painter.line_segment(
            [cc - Vec2::new(0.0, 7.0), cc + Vec2::new(0.0, 7.0)],
            Stroke::new(1.0_f32, rgba(235, 240, 250, 95)),
        );
    }

    // Sharp 1px viewport border
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0_f32, palette.border_hi),
        StrokeKind::Inside,
    );

    // 4. Crisp Corner HUD Overlays
    let hud_bg = if palette.preset.is_light() {
        rgba(243, 241, 234, 224)
    } else {
        rgba(12, 14, 20, 208)
    };
    let hud_border = palette.border_hi;

    let playhead = project.timeline.playhead_secs;
    let active_track = state.evaluated_camera(project);
    let cam_name = if state.walk_active() {
        "Walk"
    } else if state.orthographic_height().is_some() {
        "Orthographic"
    } else if state.has_manual_view() {
        "Perspective"
    } else if !state.timeline_camera && state.preview_track_id.is_some() {
        "Camera preview"
    } else {
        "Director"
    };
    let focal = active_track.map_or(35.0, |(_, e)| e.focal_length_mm);
    let source = if !has_scene || is_real_replay {
        ""
    } else if is_saved_world {
        " · Saved world"
    } else {
        " · Demo"
    };

    let source = match renderer {
        RenderMode::Raster => source.to_owned(),
        RenderMode::RayTracing => format!("{source} · Ray traced"),
        RenderMode::PathTracing => format!("{source} · Path traced"),
    };

    // Plates share the edges of the viewport, so each one takes the longest text that still
    // leaves room for its neighbour and disappears when nothing fits.
    const PAD: f32 = 10.0;
    const GAP: f32 = 8.0;
    let inner = rect.shrink(PAD);
    let hud = HudStyle {
        fill: hud_bg,
        border: hud_border,
        radius: theme::radius(ui),
    };
    let tel = project.telemetry.clone();
    let chunks = tel.chunks_full + tel.chunks_lod;
    let fov = camera.fov_deg;
    let cam_plate = hud.plate(
        &painter,
        inner,
        egui::Align2::LEFT_TOP,
        &[
            format!("{cam_name} · {focal:.0} mm · FOV {fov:.0}°{source}"),
            format!("{cam_name} · {fov:.0}°"),
            cam_name.to_owned(),
        ],
        palette.player,
    );
    let mut top_free = inner;
    top_free.min.x = cam_plate.map_or(inner.left(), |plate| plate.right() + GAP);

    // Controls sit beside the camera plate when they fit and below it otherwise.
    const BUTTON: f32 = 24.0;
    let controls_w = BUTTON * 8.0 + 4.0 * 7.0 + 6.0;
    let beside = top_free.width() >= controls_w;
    let controls_min = if beside {
        Pos2::new(top_free.left(), inner.top() - 4.0)
    } else {
        Pos2::new(
            inner.left(),
            cam_plate.map_or(inner.top(), |plate| plate.bottom() + 4.0),
        )
    };
    let controls_rect = Rect::from_min_size(controls_min, Vec2::new(controls_w, BUTTON + 4.0));
    if beside {
        top_free.min.x = controls_rect.right() + GAP;
    }
    if inner.expand(5.0).contains_rect(controls_rect) {
        painter.rect(
            controls_rect,
            theme::radius(ui),
            hud_bg,
            Stroke::new(1.0_f32, hud_border),
            StrokeKind::Inside,
        );
        let mut hud_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(controls_rect.shrink2(Vec2::new(3.0, 2.0)))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        show_view_controls(&mut hud_ui, palette, project, state, &mut actions);
    }

    if has_scene {
        hud.plate(
            &painter,
            top_free,
            egui::Align2::RIGHT_TOP,
            &[
                format!(
                    "{:.0} FPS · {chunks} chunks ({} full, {} distant)",
                    tel.fps, tel.chunks_full, tel.chunks_lod
                ),
                format!("{:.0} FPS · {chunks} chunks", tel.fps),
                format!("{:.0} FPS", tel.fps),
            ],
            palette.ink_dim,
        );
    }

    let out_norm = if project.timeline.target_duration_secs > 0.0 {
        (playhead / project.timeline.target_duration_secs).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let replay_norm = eval_time_remap_norm(&project.timeline.time_remap, out_norm) as f32;
    let hdr_plate = hud.plate(
        &painter,
        inner,
        egui::Align2::RIGHT_BOTTOM,
        &[format!(
            "{} · {:.0} nits",
            project.export.hdr_mode.short_badge(),
            project.look.peak_nits
        )],
        palette.warn,
    );
    let mut bottom_free = inner;
    bottom_free.max.x = hdr_plate.map_or(inner.right(), |plate| plate.left() - GAP);
    let position = format!(
        "XYZ {:.0}, {:.0}, {:.0}",
        camera.position.x, camera.position.y, camera.position.z
    );
    let clock = format!("{:02.0}:{:02.0}", tod.floor(), (tod.fract() * 60.0).floor());
    let hint = if state.walk_active() {
        "WASD QE move · Enter confirm · Esc cancel"
    } else {
        "WASD QE move · right-drag look · middle-drag orbit"
    };
    let mut texts = vec![
        format!(
            "{position} · Replay {:.0}% · {clock} · {hint}",
            replay_norm * 100.0
        ),
        format!("{position} · {clock}"),
        position,
    ];
    if state.walk_active() {
        // While walking, how to leave matters more than where the camera is.
        texts.insert(1, hint.to_owned());
    }
    hud.plate(
        &painter,
        bottom_free,
        egui::Align2::LEFT_BOTTOM,
        &texts,
        palette.ink_dim,
    );

    actions
}

fn fit_aspect_rect(bounds: Rect, target_aspect: f32) -> Rect {
    let bw = bounds.width().max(1.0);
    let bh = bounds.height().max(1.0);
    let cur = bw / bh;
    let (w, h) = if cur > target_aspect {
        (bh * target_aspect, bh)
    } else {
        (bw, bw / target_aspect)
    };
    Rect::from_center_size(bounds.center(), Vec2::new(w, h))
}

struct HudStyle {
    fill: Color32,
    border: Color32,
    radius: CornerRadius,
}

impl HudStyle {
    /// Paints the first of `texts` that fits inside `area`, in the given corner.
    fn plate(
        &self,
        painter: &egui::Painter,
        area: Rect,
        corner: egui::Align2,
        texts: &[String],
        ink: Color32,
    ) -> Option<Rect> {
        const HEIGHT: f32 = 20.0;
        if area.height() < HEIGHT {
            return None;
        }
        let font = FontId::monospace(10.5);
        texts.iter().find_map(|text| {
            let galley = painter.layout_no_wrap(text.clone(), font.clone(), ink);
            let size = Vec2::new(galley.size().x + 12.0, HEIGHT);
            if size.x > area.width() {
                return None;
            }
            let plate = corner.align_size_within_rect(size, area);
            painter.rect(
                plate,
                self.radius,
                self.fill,
                Stroke::new(1.0_f32, self.border),
                StrokeKind::Inside,
            );
            painter.galley(plate.center() - galley.size() * 0.5, galley, ink);
            Some(plate)
        })
    }
}

fn show_view_controls(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    state: &mut ViewportState,
    actions: &mut Vec<ViewportAction>,
) {
    use theme::{ButtonTone, Icon, icon_button};
    ui.spacing_mut().item_spacing.x = 4.0;
    let tone = |on| {
        if on {
            ButtonTone::Focus
        } else {
            ButtonTone::Quiet
        }
    };
    if icon_button(
        ui,
        palette,
        Icon::Path,
        "Camera paths and frustums",
        "",
        tone(state.show_splines),
    )
    .clicked()
    {
        state.show_splines = !state.show_splines;
        state.show_frustum = state.show_splines;
    }
    if icon_button(
        ui,
        palette,
        Icon::Aspect,
        state.safe_frame.label(),
        "",
        tone(state.safe_frame != SafeFrameMode::Off),
    )
    .clicked()
    {
        state.safe_frame = state.safe_frame.next();
    }
    if icon_button(
        ui,
        palette,
        Icon::Thirds,
        "Rule of thirds",
        "",
        tone(state.show_thirds),
    )
    .clicked()
    {
        state.show_thirds = !state.show_thirds;
    }
    if icon_button(
        ui,
        palette,
        Icon::Clapper,
        "Director camera",
        "Numpad 0",
        tone(state.timeline_camera),
    )
    .clicked()
    {
        state.toggle_timeline_camera(project);
    }
    if icon_button(
        ui,
        palette,
        Icon::Person,
        "Jump to player",
        "F",
        ButtonTone::Quiet,
    )
    .clicked()
    {
        actions.push(ViewportAction::JumpToPlayer);
    }
    if icon_button(
        ui,
        palette,
        Icon::Fit,
        "Frame the loaded world",
        "Home",
        ButtonTone::Quiet,
    )
    .clicked()
    {
        actions.push(ViewportAction::FrameWorld);
    }
    let preview = &mut project.preview;
    theme::icon_menu_button(
        ui,
        palette,
        Icon::Sun,
        "Preview renderer",
        ButtonTone::Quiet,
        |ui| {
            for (mode, label, hint) in PreviewMode::ALL {
                if mode == PreviewMode::Manual {
                    continue;
                }
                if ui
                    .selectable_label(preview.mode == mode, label)
                    .on_hover_text(hint)
                    .clicked()
                {
                    preview.mode = mode;
                    ui.close_menu();
                }
            }
            ui.separator();
            for (renderer, label) in [
                (RenderMode::Raster, "Raster"),
                (RenderMode::RayTracing, "Ray tracing"),
                (RenderMode::PathTracing, "Path tracing"),
            ] {
                let chosen = preview.mode == PreviewMode::Manual && preview.renderer == renderer;
                if ui
                    .selectable_label(chosen, format!("Only {}", label.to_lowercase()))
                    .clicked()
                {
                    preview.mode = PreviewMode::Manual;
                    preview.renderer = renderer;
                    ui.close_menu();
                }
            }
        },
    );
    if icon_button(
        ui,
        palette,
        Icon::Preview,
        "Final preview with the export settings",
        "P",
        ButtonTone::Quiet,
    )
    .clicked()
    {
        actions.push(ViewportAction::FinalPreview);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasd_moves_the_hovered_viewport_and_the_pose_can_be_captured() {
        let ctx = egui::Context::default();
        let palette = Palette::for_preset(crate::theme::ThemePreset::SynthTerminal);
        let mut project = StageProject::demo_citadel();
        let mut state = ViewportState::default();
        let original = state.current_camera_pose(&project);
        let mut frame = |events| {
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
                events,
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    show_viewport(ui, &palette, &mut project, &mut state, None, 0.0, true);
                });
            });
        };
        frame(vec![egui::Event::PointerMoved(Pos2::new(320.0, 240.0))]);
        frame(vec![egui::Event::Key {
            key: egui::Key::W,
            physical_key: Some(egui::Key::W),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);

        assert!(state.has_manual_view());
        let pose = state.current_camera_pose(&project);
        assert!((pose.position - original.position).dot(original.forward()) > 0.0);
        let key = project.capture_camera_key(0, pose).unwrap();
        assert_eq!(
            project.camera_tracks[0].keyframes[key].position,
            pose.position
        );
    }

    #[test]
    fn orbit_and_fly_take_over_without_changing_the_view() {
        let project = StageProject::demo_citadel();
        let pose = CameraPose {
            position: Vec3::new(36.0, 115.0, -42.0),
            yaw_deg: 147.0,
            pitch_deg: -28.0,
            roll_deg: 16.0,
            fov_deg: 82.0,
        };
        let mut state = ViewportState::default();

        state.begin_fly(pose);
        assert_eq!(state.current_camera_pose(&project), pose);

        state.begin_orbit(pose, Vec3::new(5.0, 75.0, 9.0));
        let orbit = state.current_camera_pose(&project);
        assert!(orbit.position.abs_diff_eq(pose.position, 0.0001));
        assert!(orbit.forward().abs_diff_eq(pose.forward(), 0.0001));
        assert_eq!(orbit.fov_deg, pose.fov_deg);
        assert_eq!(orbit.roll_deg, pose.roll_deg);
    }

    #[test]
    fn axis_shortcuts_switch_projection_and_restore_the_view_after_camera_mode() {
        let project = StageProject::demo_citadel();
        let mut state = ViewportState::default();
        state.ensure_orbit(&project);
        let pose = state.current_camera_pose(&project);

        state.apply_view_key(egui::Key::Num7, egui::Modifiers::NONE, pose, 500.0);
        let top = state.current_camera_pose(&project);
        assert!(top.forward().abs_diff_eq(Vec3::NEG_Y, 0.0001));
        assert!(state.orthographic_height().is_some());

        state.toggle_timeline_camera(&project);
        assert!(state.orthographic_height().is_none());
        assert_eq!(
            state.current_camera_pose(&project),
            CameraPose::from(
                project
                    .active_camera_at(project.timeline.playhead_secs)
                    .unwrap()
                    .1
            ),
        );
        state.toggle_timeline_camera(&project);
        assert_eq!(state.current_camera_pose(&project), top);
        assert!(state.orthographic_height().is_some());

        state.apply_view_key(egui::Key::Num7, egui::Modifiers::CTRL, top, 500.0);
        let bottom = state.current_camera_pose(&project);
        assert!(bottom.forward().abs_diff_eq(Vec3::Y, 0.0001));
        state.apply_view_key(egui::Key::Num8, egui::Modifiers::NONE, bottom, 500.0);
        assert!(state.orthographic_height().is_none());
    }

    #[test]
    fn cancelling_walk_restores_the_original_view() {
        let ctx = egui::Context::default();
        let project = StageProject::demo_citadel();
        let mut state = ViewportState::default();
        let original = state.current_camera_pose(&project);
        state.start_walk(original, &ctx);
        state.walk.as_mut().unwrap().camera.position += Vec3::X;

        let mut raw = egui::RawInput::default();
        raw.events.push(egui::Event::PointerButton {
            pos: Pos2::ZERO,
            button: egui::PointerButton::Secondary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        state.capture_walk_buttons(&mut raw);
        assert!(raw.events.is_empty());
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| state.update_walk(ui, true));
        });

        assert!(!state.walk_active());
        assert_eq!(state.current_camera_pose(&project), original);
    }
}
