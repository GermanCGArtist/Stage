//! Left rail with the clips, cameras, resource packs and look presets of a project.

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    Vec2,
};
mod saved;
mod titles;

use stage_types::presets::UserPresets;
use stage_types::{LookPresetKind, LookSettings, StageProject, format_bytes, format_replay_hms};

use stage_ui::{self as theme, ButtonTone, Icon, Palette, icons::hint};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Clips,
    Cameras,
    Packs,
    Looks,
    Titles,
}

impl LeftTab {
    /// Tab, name and icon, in shortcut order from 1.
    pub const ALL: [(Self, &'static str, Icon); 5] = [
        (Self::Clips, "Clips", Icon::Film),
        (Self::Cameras, "Cameras", Icon::Camera),
        (Self::Packs, "Packs", Icon::Package),
        (Self::Looks, "Looks", Icon::Sun),
        (Self::Titles, "Titles", Icon::Text),
    ];
}

pub enum LeftRailAction {
    AddClip,
    ImportFromMub,
    AddResourcePackZip,
    AddCamera,
    AddCameraKeyframe,
    ClipsChanged,
    SelectClip(usize),
    SelectCamera(usize),
    StatusNotice(String),
    /// Asks for the font file of the title with this id.
    ChooseTitleFont(String),
    Presets(PresetAction),
}

/// What to do with the user's own looks and camera paths, by name.
pub enum PresetAction {
    SaveLook(String),
    DeleteLook(String),
    /// Keeps the path of the camera at this index.
    SaveCamera(usize, String),
    AddCamera(String),
    DeleteCamera(String),
}

pub fn show_left_rail(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    active_tab: &mut LeftTab,
    selected_clip_idx: &mut usize,
    selected_camera_idx: &mut usize,
    saved: &UserPresets,
) -> Vec<LeftRailAction> {
    let mut actions = Vec::new();

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for (index, (tab, label, _)) in LeftTab::ALL.into_iter().enumerate() {
            if theme::term_tab(ui, palette, label, *active_tab == tab)
                .on_hover_text(hint(label, &(index + 1).to_string()))
                .clicked()
            {
                *active_tab = tab;
            }
        }
    });
    theme::term_divider(ui, palette);

    egui::ScrollArea::vertical()
        .id_salt("stage_left_rail_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| match *active_tab {
            LeftTab::Clips => {
                ui_clips_tab(ui, palette, project, selected_clip_idx, &mut actions);
            }
            LeftTab::Cameras => {
                ui_cameras_tab(ui, palette, project, selected_camera_idx, &mut actions);
                saved::ui_saved_cameras(
                    ui,
                    palette,
                    project,
                    *selected_camera_idx,
                    saved,
                    &mut actions,
                );
            }
            LeftTab::Packs => {
                ui_packs_tab(ui, palette, project, &mut actions);
            }
            LeftTab::Looks => {
                ui_looks_tab(ui, palette, project, &mut actions);
                saved::ui_saved_looks(ui, palette, project, saved, &mut actions);
            }
            LeftTab::Titles => titles::ui_titles_tab(ui, palette, project, &mut actions),
        });

    actions
}

fn ui_clips_tab(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    selected_clip_idx: &mut usize,
    actions: &mut Vec<LeftRailAction>,
) {
    ui.horizontal(|ui| {
        theme::section_header(ui, "Replay clips", palette.player);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!("{}", project.clips.len()))
                    .monospace()
                    .size(10.0)
                    .color(palette.ink_muted),
            );
        });
    });
    ui.add_space(3.0);

    ui.horizontal(|ui| {
        if theme::icon_text_button(ui, palette, Icon::Plus, "Add clip", ButtonTone::Focus).clicked()
        {
            actions.push(LeftRailAction::AddClip);
        }
        if theme::icon_text_button(
            ui,
            palette,
            Icon::Folder,
            "Import session",
            ButtonTone::Secondary,
        )
        .clicked()
        {
            actions.push(LeftRailAction::ImportFromMub);
        }
    });
    ui.add_space(6.0);

    let mut swap_req: Option<(usize, usize)> = None;
    let total_clips = project.clips.len();
    let mut enabled_count = project.clips.iter().filter(|clip| clip.enabled).count();
    let mut clips_changed = false;

    for (idx, clip) in project.clips.iter_mut().enumerate() {
        let selected = *selected_clip_idx == idx;
        let (slot_fg, slot_bg) = palette.slot_color(clip.color_slot);
        let bg = if selected {
            palette.raised
        } else {
            palette.surface
        };
        let border = if selected { slot_fg } else { palette.border };

        let mut card_clicked = false;
        theme::term_box(ui, bg, border, Margin::same(7), |ui| {
            ui.set_width(ui.available_width());
            // Top line: color accent bar + clip name (clickable header)
            ui.horizontal(|ui| {
                let (bar_r, _) = ui.allocate_exact_size(Vec2::new(4.0, 14.0), Sense::hover());
                ui.painter().rect_filled(bar_r, CornerRadius::ZERO, slot_fg);
                let title_resp = ui.add(
                    egui::Label::new(
                        RichText::new(&clip.name)
                            .monospace()
                            .size(11.0)
                            .strong()
                            .color(if clip.enabled {
                                palette.ink
                            } else {
                                palette.ink_muted
                            }),
                    )
                    .truncate()
                    .sense(Sense::click()),
                );
                if title_resp.clicked() {
                    card_clicked = true;
                }
            });
            ui.add_space(3.0);

            // Badges: Bot + MC version + chunks
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                theme::term_badge(ui, &clip.bot_name, slot_fg, slot_bg);
                theme::term_badge_bordered(
                    ui,
                    &format!("MC {}", clip.mc_version),
                    palette.ink_dim,
                    palette.bg,
                    palette.border,
                );
            });
            ui.add_space(3.0);

            // Duration / Size + Reorder/Toggle controls
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "{} · {}",
                        format_replay_hms(clip.effective_ticks() as f64),
                        format_bytes(clip.file_size_bytes)
                    ))
                    .monospace()
                    .size(10.0)
                    .color(palette.ink_dim),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    let mut enabled = clip.enabled;
                    if theme::term_toggle(ui, palette, &mut enabled, "Use", palette.mr)
                        .on_hover_text("Include this clip in the timeline")
                        .clicked()
                        && (!clip.enabled || enabled_count > 1)
                    {
                        clip.enabled = !clip.enabled;
                        enabled_count = if clip.enabled {
                            enabled_count + 1
                        } else {
                            enabled_count - 1
                        };
                        clips_changed = true;
                    }
                    if idx + 1 < total_clips
                        && theme::icon_button_sized(
                            ui,
                            palette,
                            Icon::ChevronDown,
                            "Move down",
                            "",
                            ButtonTone::Quiet,
                            21.0,
                        )
                        .clicked()
                    {
                        swap_req = Some((idx, idx + 1));
                    }
                    if idx > 0
                        && theme::icon_button_sized(
                            ui,
                            palette,
                            Icon::ChevronUp,
                            "Move up",
                            "",
                            ButtonTone::Quiet,
                            21.0,
                        )
                        .clicked()
                    {
                        swap_req = Some((idx, idx - 1));
                    }
                });
            });
        });

        if card_clicked {
            *selected_clip_idx = idx;
            actions.push(LeftRailAction::SelectClip(idx));
        }
        ui.add_space(4.0);
    }

    if let Some((a, b)) = swap_req {
        project.clips.swap(a, b);
        clips_changed = true;
        if *selected_clip_idx == a {
            *selected_clip_idx = b;
        } else if *selected_clip_idx == b {
            *selected_clip_idx = a;
        }
    }

    // Selected clip quick trim summary
    if let Some(clip) = project.clips.get_mut(*selected_clip_idx) {
        ui.add_space(4.0);
        theme::term_divider(ui, palette);
        theme::section_header(ui, "Trim", palette.meta);
        ui.add_space(3.0);
        theme::term_box(ui, palette.bg, palette.border, Margin::same(7), |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Start")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                let max_in = clip.trim_out_ticks.saturating_sub(1);
                let response = ui.add(
                    egui::DragValue::new(&mut clip.trim_in_ticks)
                        .range(0..=max_in)
                        .clamp_existing_to_range(false)
                        .speed(20),
                );
                clips_changed |=
                    response.drag_stopped() || response.changed() && !response.dragged();
            });
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("End")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                let min_out = clip.trim_in_ticks.saturating_add(1).min(clip.total_ticks);
                let response = ui.add(
                    egui::DragValue::new(&mut clip.trim_out_ticks)
                        .range(min_out..=clip.total_ticks)
                        .clamp_existing_to_range(false)
                        .speed(20),
                );
                clips_changed |=
                    response.drag_stopped() || response.changed() && !response.dragged();
            });
            ui.label(
                RichText::new(format!(
                    "Data version {} · {} chunks",
                    clip.data_version, clip.chunk_count
                ))
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
            );
        });
    }
    if clips_changed {
        actions.push(LeftRailAction::ClipsChanged);
    }
}

fn ui_cameras_tab(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    selected_camera_idx: &mut usize,
    actions: &mut Vec<LeftRailAction>,
) {
    theme::section_header(ui, "Cameras", palette.bot);
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        if theme::icon_text_button(ui, palette, Icon::Plus, "Add camera", ButtonTone::Focus)
            .clicked()
        {
            actions.push(LeftRailAction::AddCamera);
        }
        if theme::icon_text_button(ui, palette, Icon::Key, "Keyframe", ButtonTone::Secondary)
            .on_hover_text(hint("Add a keyframe at the playhead", "K"))
            .clicked()
        {
            actions.push(LeftRailAction::AddCameraKeyframe);
        }
    });
    ui.add_space(6.0);

    for (idx, track) in project.camera_tracks.iter_mut().enumerate() {
        let selected = *selected_camera_idx == idx;
        let (fg, bg_tint) = palette.slot_color(track.color_slot);
        let bg = if selected {
            palette.raised
        } else {
            palette.surface
        };
        let border = if selected { fg } else { palette.border };

        let mut card_clicked = false;
        theme::term_box(ui, bg, border, Margin::same(7), |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (name, tone) = if track.visible {
                        ("Hide the camera path", ButtonTone::Quiet)
                    } else {
                        ("Show the camera path", ButtonTone::Subtle)
                    };
                    let icon = if track.visible {
                        Icon::Eye
                    } else {
                        Icon::EyeOff
                    };
                    if theme::icon_button_sized(ui, palette, icon, name, "", tone, 21.0).clicked() {
                        track.visible = !track.visible;
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let (dot_r, _) =
                            ui.allocate_exact_size(Vec2::new(6.0, 12.0), Sense::hover());
                        ui.painter().rect_filled(dot_r, CornerRadius::ZERO, fg);
                        let title_resp = ui.add(
                            egui::Label::new(
                                RichText::new(&track.name)
                                    .monospace()
                                    .size(11.0)
                                    .strong()
                                    .color(palette.ink),
                            )
                            .truncate()
                            .sense(Sense::click()),
                        );
                        if title_resp.clicked() {
                            card_clicked = true;
                        }
                    });
                });
            });
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                theme::term_badge(ui, track.interpolation.label(), fg, bg_tint);
                ui.label(
                    RichText::new(format!("{} keys", track.keyframes.len()))
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_dim),
                );
            });
        });

        if card_clicked {
            *selected_camera_idx = idx;
            actions.push(LeftRailAction::SelectCamera(idx));
        }
        ui.add_space(4.0);
    }

    ui.add_space(4.0);
    theme::term_divider(ui, palette);
    theme::section_header(ui, "Director cuts", palette.warn);
    ui.add_space(3.0);
    for cut in &project.camera_cuts {
        theme::term_box(
            ui,
            palette.bg,
            palette.border,
            Margin::symmetric(7, 5),
            |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.0}s–{:.0}s", cut.start_secs, cut.end_secs))
                                .monospace()
                                .size(10.0)
                                .color(palette.ink_muted),
                        );
                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&cut.label)
                                        .monospace()
                                        .size(10.5)
                                        .color(palette.ink),
                                )
                                .truncate(),
                            );
                        });
                    });
                });
            },
        );
        ui.add_space(3.0);
    }
}

fn ui_packs_tab(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<LeftRailAction>,
) {
    theme::section_header(ui, "Resource packs", palette.mr);
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        if theme::icon_text_button(ui, palette, Icon::Plus, "Add pack", ButtonTone::Focus).clicked()
        {
            actions.push(LeftRailAction::AddResourcePackZip);
        }
        ui.label(
            RichText::new("First pack wins")
                .monospace()
                .size(9.5)
                .color(palette.ink_muted),
        );
    });
    ui.add_space(6.0);

    let mut swap_req: Option<(usize, usize)> = None;
    let pack_count = project.resource_packs.len();

    for (idx, pack) in project.resource_packs.iter_mut().enumerate() {
        let border = if pack.enabled {
            if pack.lab_pbr {
                palette.mr
            } else {
                palette.border_hi
            }
        } else {
            palette.border
        };
        theme::term_box(ui, palette.surface, border, Margin::same(7), |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(&pack.name)
                            .monospace()
                            .size(11.0)
                            .strong()
                            .color(if pack.enabled {
                                palette.ink
                            } else {
                                palette.ink_muted
                            }),
                    )
                    .truncate(),
                );
            });
            ui.add(
                egui::Label::new(
                    RichText::new(&pack.filename)
                        .monospace()
                        .size(9.5)
                        .color(palette.ink_muted),
                )
                .truncate(),
            );
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
                if pack.lab_pbr {
                    theme::term_badge(ui, "LabPBR", palette.mr, palette.mr_bg);
                }
                if pack.is_vanilla {
                    theme::term_badge(ui, "Base", palette.meta, palette.meta_bg);
                }
                theme::term_badge_bordered(
                    ui,
                    &format!("{} px · {:.1} MB", pack.resolution_px, pack.size_mb),
                    palette.ink_dim,
                    palette.bg,
                    palette.border,
                );
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if !pack.is_vanilla {
                    let mut on = pack.enabled;
                    if theme::term_toggle(ui, palette, &mut on, "Use", palette.mr).clicked() {
                        pack.enabled = on;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        if idx + 1 < pack_count
                            && theme::icon_button_sized(
                                ui,
                                palette,
                                Icon::ChevronDown,
                                "Move down",
                                "",
                                ButtonTone::Quiet,
                                21.0,
                            )
                            .clicked()
                        {
                            swap_req = Some((idx, idx + 1));
                        }
                        if idx > 0
                            && theme::icon_button_sized(
                                ui,
                                palette,
                                Icon::ChevronUp,
                                "Move up",
                                "",
                                ButtonTone::Quiet,
                                21.0,
                            )
                            .clicked()
                        {
                            swap_req = Some((idx, idx - 1));
                        }
                    });
                } else {
                    ui.label(
                        RichText::new("Built-in textures")
                            .monospace()
                            .size(9.5)
                            .color(palette.ink_muted),
                    );
                }
            });
        });
        ui.add_space(4.0);
    }

    if let Some((a, b)) = swap_req
        && !project.resource_packs[a].is_vanilla
        && !project.resource_packs[b].is_vanilla
    {
        project.resource_packs.swap(a, b);
    }
}

fn look_swatches(preset: LookPresetKind) -> [Color32; 5] {
    match preset {
        LookPresetKind::CinematicVibrant => [
            Color32::from_rgb(28, 108, 212),
            Color32::from_rgb(132, 206, 250),
            Color32::from_rgb(255, 224, 156),
            Color32::from_rgb(66, 174, 114),
            Color32::from_rgb(46, 62, 88),
        ],
        LookPresetKind::GoldenHourHdr => [
            Color32::from_rgb(56, 48, 108),
            Color32::from_rgb(238, 116, 62),
            Color32::from_rgb(255, 194, 88),
            Color32::from_rgb(198, 92, 54),
            Color32::from_rgb(38, 30, 52),
        ],
        LookPresetKind::NoonArchitect => [
            Color32::from_rgb(76, 148, 224),
            Color32::from_rgb(194, 224, 248),
            Color32::from_rgb(245, 246, 244),
            Color32::from_rgb(122, 134, 148),
            Color32::from_rgb(66, 76, 88),
        ],
        LookPresetKind::MoodyOvercast => [
            Color32::from_rgb(58, 68, 82),
            Color32::from_rgb(112, 124, 138),
            Color32::from_rgb(154, 166, 178),
            Color32::from_rgb(76, 98, 92),
            Color32::from_rgb(36, 42, 52),
        ],
        LookPresetKind::NeonNight | LookPresetKind::Custom => [
            Color32::from_rgb(14, 20, 44),
            Color32::from_rgb(52, 72, 146),
            Color32::from_rgb(56, 212, 248),
            Color32::from_rgb(248, 186, 78),
            Color32::from_rgb(168, 98, 242),
        ],
    }
}

fn ui_looks_tab(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<LeftRailAction>,
) {
    theme::section_header(ui, "Looks", palette.warn);
    ui.add_space(4.0);

    for preset in LookPresetKind::PRESETS {
        let selected = project.look.preset == preset;
        let sample = LookSettings::from_preset(preset);
        let swatches = look_swatches(preset);

        let desired = Vec2::new(ui.available_width().max(180.0), 66.0);
        let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());

        if ui.is_rect_visible(rect) {
            let p = ui.painter().with_clip_rect(rect);
            let border = if selected {
                palette.focus
            } else if resp.hovered() {
                palette.ink_dim
            } else {
                palette.border_hi
            };
            let fill = if selected {
                palette.raised
            } else if resp.hovered() {
                palette.surface
            } else {
                palette.bg
            };
            p.rect_filled(rect, CornerRadius::ZERO, fill);
            p.rect_stroke(
                rect,
                CornerRadius::ZERO,
                Stroke::new(1.0_f32, border),
                StrokeKind::Inside,
            );

            // 5-color HDR grade swatch bar
            let pad = 8.0;
            let bar_w = rect.width() - pad * 2.0;
            let sw_w = bar_w / 5.0;
            for (i, col) in swatches.into_iter().enumerate() {
                let r = Rect::from_min_size(
                    Pos2::new(rect.left() + pad + i as f32 * sw_w, rect.top() + pad),
                    Vec2::new(sw_w - 2.0, 10.0),
                );
                p.rect_filled(r, CornerRadius::ZERO, col);
            }

            let name_g = p.layout_no_wrap(
                preset.name().to_string(),
                FontId::monospace(11.0),
                palette.ink,
            );
            p.galley(
                Pos2::new(rect.left() + pad, rect.top() + 24.0),
                name_g,
                palette.ink,
            );

            let right_tag = if selected {
                "Active".to_string()
            } else {
                format!("{:.0} nits", sample.peak_nits)
            };
            let right_col = if selected {
                palette.focus
            } else {
                palette.warn
            };
            let tag_g = p.layout_no_wrap(right_tag, FontId::monospace(10.0), right_col);
            p.galley(
                Pos2::new(rect.right() - pad - tag_g.size().x, rect.top() + 25.0),
                tag_g,
                right_col,
            );

            let sub_g = p.layout_no_wrap(
                preset.subtitle().to_string(),
                FontId::monospace(9.5),
                palette.ink_muted,
            );
            p.galley(
                Pos2::new(rect.left() + pad, rect.top() + 43.0),
                sub_g,
                palette.ink_muted,
            );
        }

        if resp.clicked() {
            project.look = LookSettings {
                style: project.look.style,
                lens: project.look.lens,
                lights: project.look.lights,
                renderer: project.look.renderer,
                sky: project.look.sky,
                lut: project.look.lut.clone(),
                ..sample
            };
            actions.push(LeftRailAction::StatusNotice(format!(
                "Applied look preset: {}",
                preset.name()
            )));
        }
        ui.add_space(5.0);
    }
}
