//! Collapsible right studio inspector:
//! Camera & Keyframe Transform/FOV/DOF/Easing, Vibrant Visuals & HDR, and World/Streaming Performance.

mod look_tab;
mod motion_section;
mod preview_section;
mod sky_section;
mod widgets;
mod world_tab;

use eframe::egui::{self, Margin, RichText, Vec2};
use stage_types::{CameraInterpolation, CameraMove, EasingKind, StageProject};
use stage_ui::{self as theme, ButtonTone, Icon, Palette};

use crate::look_tab::ui_look_hdr_section;
pub use crate::motion_section::KnownPlayers;
use crate::motion_section::{ui_follow, ui_moves};
use crate::widgets::{prop_slider, prop_slider_prefix, section_header};
use crate::world_tab::ui_world_section;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectorTab {
    #[default]
    All,
    Camera,
    LookHdr,
    World,
}

impl InspectorTab {
    pub const ALL_TABS: [(Self, &'static str, Icon); 4] = [
        (Self::All, "All", Icon::Menu),
        (Self::Camera, "Camera", Icon::Camera),
        (Self::LookHdr, "Look", Icon::Sun),
        (Self::World, "World", Icon::Globe),
    ];
}

#[derive(Debug, Clone, PartialEq)]
pub enum InspectorAction {
    JumpToPlayer,
    FrameWorld,
    OpenWorld,
    AttachWorld,
    RemoveWorld,
    /// Asks for a `.cube` file.
    ChooseLut,
    /// Find out which players there are.
    ReadRecordings,
    /// Lets the selected camera follow this player, or nobody.
    Follow(Option<String>),
    /// Reads the way of the player again and keeps the settings.
    UpdateFollow(String),
    /// A move of so many seconds for the selected camera, from the playhead on.
    AddMove(CameraMove, f64),
}

/// Renderers that this computer and this build can use besides raster.
#[derive(Debug, Clone, Copy, Default)]
pub struct RendererSupport {
    pub ray_tracing: bool,
    pub path_tracing: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn show_inspector(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    tab: &mut InspectorTab,
    selected_camera_idx: usize,
    selected_keyframe_idx: &mut usize,
    support: RendererSupport,
    players: &KnownPlayers,
) -> Vec<InspectorAction> {
    let mut actions = Vec::new();
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for (t, lbl, _) in InspectorTab::ALL_TABS {
            if theme::term_tab(ui, palette, lbl, *tab == t).clicked() {
                *tab = t;
                changed = true;
            }
        }
    });
    theme::term_divider(ui, palette);

    egui::ScrollArea::vertical()
        .id_salt("stage_right_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if matches!(*tab, InspectorTab::All | InspectorTab::Camera) {
                changed |= ui_camera_section(
                    ui,
                    palette,
                    project,
                    selected_camera_idx,
                    selected_keyframe_idx,
                    players,
                    &mut actions,
                );
                ui.add_space(6.0);
            }
            if matches!(*tab, InspectorTab::All | InspectorTab::LookHdr) {
                changed |= ui_look_hdr_section(ui, palette, project, support, &mut actions);
                ui.add_space(6.0);
            }
            if matches!(*tab, InspectorTab::All | InspectorTab::World) {
                changed |= ui_world_section(ui, palette, project, &mut actions);
                ui.add_space(4.0);
            }
        });
    if changed || !actions.is_empty() {
        ui.ctx().request_repaint();
    }
    actions
}

fn ui_camera_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    selected_camera_idx: usize,
    selected_keyframe_idx: &mut usize,
    players: &KnownPlayers,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut changed = false;
    section_header(ui, "Camera and keyframe", palette.player);
    ui.add_space(3.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if theme::term_button_compact(ui, palette, "Go to player", ButtonTone::Player).clicked() {
            actions.push(InspectorAction::JumpToPlayer);
        }
        if theme::term_button_compact(ui, palette, "Frame world", ButtonTone::Secondary).clicked() {
            actions.push(InspectorAction::FrameWorld);
        }
    });
    ui.add_space(4.0);

    let playhead = project.timeline.playhead_secs;
    let Some(track) = project.camera_tracks.get(selected_camera_idx) else {
        ui.label(
            RichText::new("No camera track selected.")
                .monospace()
                .size(11.0)
                .color(palette.ink_muted),
        );
        return changed;
    };

    if !track.locked {
        ui_moves(ui, palette, project, actions);
        changed |= ui_follow(ui, palette, project, selected_camera_idx, players, actions);
        ui.add_space(4.0);
    }
    let track = &mut project.camera_tracks[selected_camera_idx];

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        // Track name & Interpolation selector
        ui.horizontal(|ui| {
            changed |= ui
                .add(egui::TextEdit::singleline(&mut track.name).desired_width(110.0))
                .on_hover_text("Camera name")
                .changed();
            changed |= ui.checkbox(&mut track.locked, "Lock").changed();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::term_badge(
                    ui,
                    &format!("{} keys", track.keyframes.len()),
                    palette.player,
                    palette.player_bg,
                );
            });
        });
        ui.add_space(3.0);

        ui.add_enabled_ui(!track.locked, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                for mode in CameraInterpolation::ALL {
                    let tone = if track.interpolation == mode {
                        ButtonTone::Focus
                    } else {
                        ButtonTone::Subtle
                    };
                    if theme::term_button_compact(ui, palette, mode.label(), tone).clicked() {
                        track.interpolation = mode;
                        changed = true;
                    }
                }
            });

            changed |= prop_slider(ui, palette, "Shake", &mut track.motion.shake, 0.0..=3.0, "");
            if track.motion.shake > 0.0 {
                let speed = &mut track.motion.shake_speed;
                changed |= prop_slider(ui, palette, "Shake speed", speed, 0.1..=5.0, "×");
            }
            let mut looks = track.motion.look_at.is_some();
            if ui
                .checkbox(&mut looks, "Keep looking at a point")
                .on_hover_text("Starts with the point in focus at the playhead")
                .changed()
            {
                track.motion.look_at = looks
                    .then(|| stage_types::evaluate_camera_track(track, playhead))
                    .flatten()
                    .map(|camera| camera.focus_point());
                changed = true;
            }
            if let Some(point) = &mut track.motion.look_at {
                ui.horizontal(|ui| {
                    for (axis, name) in point.as_mut().iter_mut().zip(["X ", "Y ", "Z "]) {
                        changed |= ui
                            .add(egui::DragValue::new(axis).speed(0.25).prefix(name))
                            .changed();
                    }
                });
            }

            if track.keyframes.is_empty() {
                return;
            }
            if *selected_keyframe_idx >= track.keyframes.len() {
                *selected_keyframe_idx = track.keyframes.len() - 1;
            }

            ui.add_space(4.0);
            // Keyframe selector strip
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.label(
                    RichText::new("Key")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                for i in 0..track.keyframes.len() {
                    let tone = if *selected_keyframe_idx == i {
                        ButtonTone::Player
                    } else {
                        ButtonTone::Subtle
                    };
                    if theme::term_button_compact(ui, palette, &format!("#{}", i + 1), tone)
                        .clicked()
                    {
                        *selected_keyframe_idx = i;
                        changed = true;
                    }
                }
            });

            let kf = &mut track.keyframes[*selected_keyframe_idx];
            ui.add_space(4.0);

            // XYZ Transform row
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label(
                    RichText::new("X")
                        .monospace()
                        .size(10.0)
                        .color(palette.danger),
                );
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut kf.position.x)
                            .speed(1.0)
                            .max_decimals(1),
                    )
                    .changed();
                ui.label(RichText::new("Y").monospace().size(10.0).color(palette.mr));
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut kf.position.y)
                            .speed(1.0)
                            .max_decimals(1),
                    )
                    .changed();
                ui.label(
                    RichText::new("Z")
                        .monospace()
                        .size(10.0)
                        .color(palette.player),
                );
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut kf.position.z)
                            .speed(1.0)
                            .max_decimals(1),
                    )
                    .changed();
            });

            // Rotation row
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label(
                    RichText::new("Yaw")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut kf.yaw_deg)
                            .speed(0.5)
                            .suffix("°")
                            .max_decimals(1),
                    )
                    .changed();
                ui.label(
                    RichText::new("Pitch")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut kf.pitch_deg)
                            .range(-89.0..=89.0)
                            .clamp_existing_to_range(false)
                            .speed(0.5)
                            .suffix("°")
                            .max_decimals(1),
                    )
                    .changed();
            });

            changed |= prop_slider(ui, palette, "Roll", &mut kf.roll_deg, -180.0..=180.0, "°");

            // Lens / FOV / DOF
            changed |= prop_slider(
                ui,
                palette,
                "View angle",
                &mut kf.fov_deg,
                24.0..=110.0,
                "°",
            );
            changed |= prop_slider(
                ui,
                palette,
                "Focus",
                &mut kf.focus_distance,
                0.5..=400.0,
                "m",
            );
            changed |= prop_slider_prefix(
                ui,
                palette,
                "Aperture",
                &mut kf.aperture_fstop,
                1.4..=16.0,
                "f/",
                1,
            );

            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.label(
                    RichText::new("Easing")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                for ease in EasingKind::ALL {
                    let tone = if kf.easing == ease {
                        ButtonTone::Bot
                    } else {
                        ButtonTone::Subtle
                    };
                    if theme::term_button_compact(ui, palette, ease.label(), tone).clicked() {
                        kf.easing = ease;
                        changed = true;
                    }
                }
            });
        });
    });
    changed
}
