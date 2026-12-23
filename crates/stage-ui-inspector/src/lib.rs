//! Collapsible right studio inspector:
//! Camera & Keyframe Transform/FOV/DOF/Easing, Vibrant Visuals & HDR, and World/Streaming Performance.

use eframe::egui::{self, Margin, RichText, Vec2};
use stage_types::{
    CameraInterpolation, ClockSource, EasingKind, HdrMode, LookPresetKind, RenderMode,
    StageProject, TonemapperKind, VisualStyle, WeatherKind,
};

use stage_ui::{self as theme, ButtonTone, Palette};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectorTab {
    #[default]
    All,
    Camera,
    LookHdr,
    World,
}

impl InspectorTab {
    pub const ALL_TABS: [(Self, &'static str); 4] = [
        (Self::All, "ALL"),
        (Self::Camera, "CAM"),
        (Self::LookHdr, "LOOK/HDR"),
        (Self::World, "WORLD"),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorAction {
    JumpToPlayer,
    FrameWorld,
    OpenWorld,
    AttachWorld,
    RemoveWorld,
}

pub fn show_inspector(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    tab: &mut InspectorTab,
    selected_camera_idx: usize,
    selected_keyframe_idx: &mut usize,
    ray_tracing_available: bool,
) -> Vec<InspectorAction> {
    let mut actions = Vec::new();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        for (t, lbl) in InspectorTab::ALL_TABS {
            if theme::term_tab(ui, palette, lbl, *tab == t).clicked() {
                *tab = t;
            }
        }
    });
    theme::term_divider(ui, palette);

    egui::ScrollArea::vertical()
        .id_salt("stage_right_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if matches!(*tab, InspectorTab::All | InspectorTab::Camera) {
                ui_camera_section(
                    ui,
                    palette,
                    project,
                    selected_camera_idx,
                    selected_keyframe_idx,
                    &mut actions,
                );
                ui.add_space(6.0);
            }
            if matches!(*tab, InspectorTab::All | InspectorTab::LookHdr) {
                ui_look_hdr_section(ui, palette, project, ray_tracing_available);
                ui.add_space(6.0);
            }
            if matches!(*tab, InspectorTab::All | InspectorTab::World) {
                ui_world_section(ui, palette, project, &mut actions);
                ui.add_space(4.0);
            }
        });
    actions
}

fn ui_camera_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    selected_camera_idx: usize,
    selected_keyframe_idx: &mut usize,
    actions: &mut Vec<InspectorAction>,
) {
    theme::section_header(ui, "CAMERA / KEYFRAME", palette.player);
    ui.add_space(3.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if theme::term_button_compact(ui, palette, "JUMP TO PLAYER [F]", ButtonTone::Player)
            .clicked()
        {
            actions.push(InspectorAction::JumpToPlayer);
        }
        if theme::term_button_compact(ui, palette, "FRAME WORLD", ButtonTone::Secondary).clicked() {
            actions.push(InspectorAction::FrameWorld);
        }
    });
    ui.add_space(4.0);

    let Some(track) = project.camera_tracks.get_mut(selected_camera_idx) else {
        ui.label(
            RichText::new("No camera track selected.")
                .monospace()
                .size(11.0)
                .color(palette.ink_muted),
        );
        return;
    };

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        // Track name & Interpolation selector
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut track.name).desired_width(110.0))
                .on_hover_text("Camera name");
            ui.checkbox(&mut track.locked, "Lock");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::term_badge(
                    ui,
                    &format!("{} KFs", track.keyframes.len()),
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
                    }
                }
            });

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
                    RichText::new("KF:")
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
                ui.add(
                    egui::DragValue::new(&mut kf.position.x)
                        .speed(1.0)
                        .max_decimals(1),
                );
                ui.label(RichText::new("Y").monospace().size(10.0).color(palette.mr));
                ui.add(
                    egui::DragValue::new(&mut kf.position.y)
                        .speed(1.0)
                        .max_decimals(1),
                );
                ui.label(
                    RichText::new("Z")
                        .monospace()
                        .size(10.0)
                        .color(palette.player),
                );
                ui.add(
                    egui::DragValue::new(&mut kf.position.z)
                        .speed(1.0)
                        .max_decimals(1),
                );
            });

            // Rotation row
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.label(
                    RichText::new("YAW")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                ui.add(
                    egui::DragValue::new(&mut kf.yaw_deg)
                        .speed(0.5)
                        .suffix("°")
                        .max_decimals(1),
                );
                ui.label(
                    RichText::new("PIT")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                ui.add(
                    egui::DragValue::new(&mut kf.pitch_deg)
                        .range(-89.0..=89.0)
                        .speed(0.5)
                        .suffix("°")
                        .max_decimals(1),
                );
            });

            prop_slider(
                ui,
                palette,
                "ROLL",
                &mut kf.roll_deg,
                -180.0..=180.0,
                "°",
            );

            // Lens / FOV / DOF
            prop_slider(ui, palette, "FOV", &mut kf.fov_deg, 24.0..=110.0, "°");
            prop_slider(
                ui,
                palette,
                "FOCUS",
                &mut kf.focus_distance,
                10.0..=400.0,
                "m",
            );
            prop_slider_prefix(
                ui,
                palette,
                "APERT",
                &mut kf.aperture_fstop,
                1.4..=16.0,
                "f/",
                1,
            );

            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.label(
                    RichText::new("EASE")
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
                    }
                }
            });
        });
    });
}

fn ui_look_hdr_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    ray_tracing_available: bool,
) {
    theme::section_header(ui, "VIBRANT VISUALS & HDR", palette.warn);
    ui.add_space(3.0);

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut project.look.style,
                VisualStyle::Vibrant,
                "Vibrant Visuals",
            );
            ui.selectable_value(&mut project.look.style, VisualStyle::Vanilla, "Vanilla");
        });
        ui.label(
            RichText::new("RENDERER")
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
        );
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut project.look.renderer, RenderMode::Raster, "Raster");
            ui.add_enabled_ui(ray_tracing_available, |ui| {
                ui.selectable_value(
                    &mut project.look.renderer,
                    RenderMode::RayTracing,
                    "Ray tracing",
                )
                .on_hover_text("Hardware ray-traced terrain shadows and contact shading");
                ui.selectable_value(
                    &mut project.look.renderer,
                    RenderMode::PathTracing,
                    "Path tracing",
                )
                .on_hover_text("Full OptiX/CUDA path tracing with AI denoising and optional 2x AI upscale");
            });
        });
        if !ray_tracing_available {
            ui.label(
                RichText::new("Ray tracing unavailable on this GPU backend")
                    .small()
                    .color(palette.ink_muted),
            );
        }
        if project.look.renderer == RenderMode::PathTracing {
            egui::CollapsingHeader::new("Path tracer (Cycles)")
                .default_open(true)
                .show(ui, |ui| {
                    let pt = &mut project.look.path_tracer;
                    ui.checkbox(&mut pt.denoiser, "AI Denoiser (OptiX)")
                        .on_hover_text("Enable OptiX 9.1 Tensor Core denoising while moving");
                    ui.add_enabled_ui(pt.denoiser, |ui| {
                        ui.checkbox(&mut pt.upscale_2x, "2x AI Upscale (moving)")
                            .on_hover_text("Trace at half resolution and upscale 2x while flying");
                        ui.checkbox(&mut pt.denoise_still, "Denoise while refining")
                            .on_hover_text("Keep the AI denoiser active on progressive still frames");
                    });
                    prop_slider_u32(ui, palette, "BOUNCE", &mut pt.max_bounces, 1..=8, "");
                    prop_slider_u32(ui, palette, "SPP/PASS", &mut pt.spp_per_pass, 1..=16, "");
                    prop_slider_u32(ui, palette, "SAMPLES", &mut pt.max_samples, 8..=256, "");
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new("DEPTH OF FIELD")
                            .monospace()
                            .size(9.5)
                            .color(palette.ink_muted),
                    );
                    ui.checkbox(&mut pt.dof_enabled, "Enable DOF")
                        .on_hover_text("Physically-based thin-lens depth of field");
                    ui.add_enabled_ui(pt.dof_enabled, |ui| {
                        prop_slider_prefix(
                            ui,
                            palette,
                            "F-STOP",
                            &mut pt.dof_f_stop,
                            1.2..=22.0,
                            "f/",
                            1,
                        );
                        prop_slider(
                            ui,
                            palette,
                            "FOCUS",
                            &mut pt.dof_focal_distance,
                            1.0..=250.0,
                            "m",
                        );
                        prop_slider_u32(
                            ui,
                            palette,
                            "BLADES",
                            &mut pt.dof_aperture_blades,
                            0..=12,
                            "",
                        );
                    });
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new("SAMPLING & FX")
                            .monospace()
                            .size(9.5)
                            .color(palette.ink_muted),
                    );
                    ui.checkbox(&mut pt.adaptive_sampling, "Adaptive sampling")
                        .on_hover_text("Stop tracing converged pixels adaptively");
                    ui.add_enabled_ui(pt.adaptive_sampling, |ui| {
                        prop_slider_decimals(
                            ui,
                            palette,
                            "THRESH",
                            &mut pt.adaptive_threshold,
                            0.002..=0.1,
                            "",
                            3,
                        );
                    });
                    prop_slider(
                        ui,
                        palette,
                        "BLOOM",
                        &mut pt.bloom_intensity,
                        0.0..=2.0,
                        "",
                    );
                    prop_slider(
                        ui,
                        palette,
                        "B-THR",
                        &mut pt.bloom_threshold,
                        0.2..=5.0,
                        "",
                    );
                    prop_slider(
                        ui,
                        palette,
                        "CAUSTIC",
                        &mut pt.caustics_strength,
                        0.0..=2.0,
                        "",
                    );
                    prop_slider_u32(
                        ui,
                        palette,
                        "FOG STP",
                        &mut pt.volumetric_fog_steps,
                        0..=16,
                        "",
                    );
                    prop_slider(
                        ui,
                        palette,
                        "SHUTTER",
                        &mut pt.motion_blur_shutter,
                        0.0..=1.0,
                        "",
                    );
                });
        }
        let mut clock = project.look.clock_source();
        egui::ComboBox::from_id_salt("clock_source")
            .selected_text(match clock {
                ClockSource::Manual => "Manual clock",
                ClockSource::Timeline => "Sky cues",
                ClockSource::Replay => "Replay clock",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut clock, ClockSource::Manual, "Manual clock");
                ui.selectable_value(&mut clock, ClockSource::Timeline, "Sky cues");
                ui.selectable_value(&mut clock, ClockSource::Replay, "Replay clock");
            });
        project.look.clock = Some(clock);
        if clock != ClockSource::Replay {
            prop_slider(
                ui,
                palette,
                "TIME",
                &mut project.look.time_of_day,
                0.0..=23.999,
                "h",
            );
            prop_slider(
                ui,
                palette,
                "RAIN",
                &mut project.look.weather_rain,
                0.0..=1.0,
                "",
            );
            if theme::term_button_compact(ui, palette, "SET SKY CUE", ButtonTone::Focus)
                .on_hover_text("Keyframe this time and weather at the playhead")
                .clicked()
            {
                project.capture_sky_cue(project.look.time_of_day, project.look.weather_rain);
                project.look.clock = Some(ClockSource::Timeline);
            }
        }
        egui::CollapsingHeader::new("Block lights").show(ui, |ui| {
            let label_font = egui::TextStyle::Body.resolve(ui.style());
            let label_width = stage_types::SceneLight::ALL
                .iter()
                .map(|(_, name)| {
                    ui.painter()
                        .layout_no_wrap((*name).into(), label_font.clone(), palette.ink)
                        .size()
                        .x
                })
                .fold(0.0, f32::max);
            let value_font = ui.style().drag_value_text_style.resolve(ui.style());
            let value_width = ui
                .painter()
                .layout_no_wrap("2.00×".into(), value_font, palette.ink)
                .size()
                .x
                + 2.0 * ui.spacing().button_padding.x
                + 2.0;
            let width = ui
                .available_width()
                .min(ui.clip_rect().right() - ui.cursor().left());
            let slider_width = (width - label_width - value_width - 20.0).clamp(28.0, 130.0);
            egui::Grid::new("block_light_mix")
                .num_columns(3)
                .min_col_width(0.0)
                .spacing([6.0, 2.0])
                .show(ui, |ui| {
                    ui.spacing_mut().slider_width = slider_width;
                    for (source, name) in stage_types::SceneLight::ALL {
                        let gain = &mut project.look.lights.strength[source as usize];
                        ui.label(name);
                        ui.add(egui::Slider::new(gain, 0.0..=2.0).show_value(false))
                            .on_hover_text(name);
                        ui.add(
                            egui::DragValue::new(gain)
                                .range(0.0..=2.0)
                                .speed(0.01)
                                .fixed_decimals(2)
                                .suffix("×"),
                        );
                        ui.end_row();
                    }
                });
            if ui.button("Reset lights").clicked() {
                project.look.lights = stage_types::SceneLightMix::default();
            }
        });
        let vibrant = project.look.style == VisualStyle::Vibrant;
        if vibrant {
            ui.checkbox(&mut project.look.custom_sun, "Custom sun angles");
            if project.look.custom_sun {
                prop_slider(
                    ui,
                    palette,
                    "SUN EL",
                    &mut project.look.sun_elevation_deg,
                    -80.0..=89.0,
                    "°",
                );
                prop_slider(
                    ui,
                    palette,
                    "SUN AZ",
                    &mut project.look.sun_azimuth_deg,
                    0.0..=360.0,
                    "°",
                );
            }
        }

        // HDR Output Space pills
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for mode in HdrMode::ALL {
                let lbl = match mode {
                    HdrMode::SdrRec709 => "SDR",
                    HdrMode::Hdr10Pq => "HDR10 PQ",
                    HdrMode::Hlg => "HLG",
                };
                let tone = if project.look.hdr_mode == mode {
                    ButtonTone::Warn
                } else {
                    ButtonTone::Subtle
                };
                if theme::term_button_compact(ui, palette, lbl, tone).clicked() {
                    project.look.hdr_mode = mode;
                    project.export.hdr_mode = mode;
                }
            }
        });

        ui.add_enabled_ui(vibrant, |ui| {
            let is_pt = project.look.renderer == RenderMode::PathTracing;
            ui.add_space(3.0);
            let mut touched = false;
            touched |= prop_slider(
                ui,
                palette,
                "PEAK",
                &mut project.look.peak_nits,
                200.0..=2000.0,
                "n",
            );
            touched |= prop_slider(
                ui,
                palette,
                "EXPOS",
                &mut project.look.exposure_ev,
                -2.0..=2.0,
                "EV",
            );
            touched |= prop_slider(
                ui,
                palette,
                "VIBR",
                &mut project.look.vibrance,
                0.5..=1.8,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "SATUR",
                &mut project.look.saturation,
                0.0..=2.0,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "CONTR",
                &mut project.look.contrast,
                0.5..=1.6,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "CLOUDS",
                &mut project.look.cloud_coverage,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "DENSITY",
                &mut project.look.cloud_density,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "FOG",
                &mut project.look.fog_density,
                0.0..=1.0,
                "",
            );
            if !is_pt {
                touched |= prop_slider(
                    ui,
                    palette,
                    "WATER",
                    &mut project.look.water_reflection,
                    0.0..=1.0,
                    "",
                );
            }
            touched |= prop_slider(
                ui,
                palette,
                "CAUSTIC",
                &mut project.look.water_caustics,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "BLOOM",
                &mut project.look.bloom_intensity,
                0.0..=1.0,
                "",
            );

            if touched {
                project.look.preset = LookPresetKind::Custom;
            }

            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
                ui.label(
                    RichText::new("TONEMAP")
                        .monospace()
                        .size(10.0)
                        .color(palette.ink_muted),
                );
                for tm in TonemapperKind::ALL {
                    let short = match tm {
                        TonemapperKind::AgxPunchy => "AgX-P",
                        TonemapperKind::AgX => "AgX",
                        TonemapperKind::AcesFilmic => "ACES",
                        TonemapperKind::KhronosPbrNeutral => "PBR-N",
                        TonemapperKind::ReinhardExtended => "REINH",
                    };
                    let tone = if project.look.tonemapper == tm {
                        ButtonTone::Focus
                    } else {
                        ButtonTone::Subtle
                    };
                    if theme::term_button_compact(ui, palette, short, tone).clicked() {
                        project.look.tonemapper = tm;
                    }
                }
            });
            ui.separator();
            ui.label("Lens effects");
            let lens = &mut project.look.lens;
            prop_slider(ui, palette, "STREAKS", &mut lens.streaks, 0.0..=1.0, "");
            if lens.streaks > 0.0 {
                prop_slider(
                    ui,
                    palette,
                    "ANGLE",
                    &mut lens.streak_angle_deg,
                    0.0..=180.0,
                    "°",
                );
            }
            prop_slider(ui, palette, "FLARES", &mut lens.flares, 0.0..=1.0, "");
            prop_slider(ui, palette, "VIGNETTE", &mut lens.vignette, 0.0..=1.0, "");
            prop_slider(
                ui,
                palette,
                "FRINGING",
                &mut lens.chromatic_aberration,
                0.0..=1.0,
                "",
            );
        });

        ui.add_space(4.0);
        ui.separator();
        ui_weather_env_section(ui, palette, project);
    });
}

fn ui_weather_env_section(ui: &mut egui::Ui, palette: &Palette, project: &mut StageProject) {
    egui::CollapsingHeader::new(
        RichText::new("WEATHER & FX")
            .monospace()
            .size(10.0)
            .strong()
            .color(palette.player),
    )
    .id_salt("weather_wind_waves_particles")
    .default_open(true)
    .show(ui, |ui| {
        // Explicit, prominent Particles toggle right at the top
        ui.horizontal(|ui| {
            theme::term_toggle(
                ui,
                palette,
                &mut project.look.particles.enabled,
                "PARTICLES",
                palette.bot,
            )
            .on_hover_text("Unified atmospheric particle simulation (OFF by default)");
            ui.label(
                RichText::new(if project.look.particles.enabled {
                    "ON"
                } else {
                    "OFF by default"
                })
                .monospace()
                .size(9.5)
                .color(if project.look.particles.enabled {
                    palette.bot
                } else {
                    palette.ink_muted
                }),
            );
        });
        if project.look.particles.enabled {
            let p = &mut project.look.particles;
            prop_slider(ui, palette, "DENSITY", &mut p.density, 0.0..=5.0, "×");
            prop_slider_u32(ui, palette, "MAX CNT", &mut p.max_particles, 0..=120_000, "");
            ui.add_space(2.0);
            prop_slider(ui, palette, "RAIN", &mut p.rain, 0.0..=2.0, "");
            prop_slider(ui, palette, "SNOW", &mut p.snow, 0.0..=2.0, "");
            prop_slider(ui, palette, "EMBERS", &mut p.embers, 0.0..=2.0, "");
            prop_slider(ui, palette, "FIREFLY", &mut p.fireflies, 0.0..=2.0, "");
            prop_slider(ui, palette, "DUST", &mut p.dust, 0.0..=2.0, "");
            prop_slider(ui, palette, "LEAVES", &mut p.leaves, 0.0..=2.0, "");
            prop_slider(ui, palette, "SPLASH", &mut p.splashes, 0.0..=2.0, "");
        }

        ui.add_space(3.0);
        // Weather
        ui.label(
            RichText::new("WEATHER")
                .monospace()
                .size(9.5)
                .color(palette.ink_muted),
        );
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
            for kind in WeatherKind::ALL {
                let tone = if project.look.weather.kind == kind {
                    ButtonTone::Player
                } else {
                    ButtonTone::Subtle
                };
                if theme::term_button_compact(ui, palette, kind.label(), tone).clicked() {
                    project.look.weather.kind = kind;
                }
            }
        });
        prop_slider(
            ui,
            palette,
            "INTENS",
            &mut project.look.weather.intensity,
            0.0..=1.0,
            "",
        );
        prop_slider(
            ui,
            palette,
            "WETNESS",
            &mut project.look.weather.wetness,
            0.0..=1.0,
            "",
        );
        prop_slider(
            ui,
            palette,
            "PUDDLES",
            &mut project.look.weather.puddle_coverage,
            0.0..=1.0,
            "",
        );

        ui.add_space(3.0);
        // Waves
        ui.label(
            RichText::new("WAVES")
                .monospace()
                .size(9.5)
                .color(palette.ink_muted),
        );
        prop_slider(
            ui,
            palette,
            "HEIGHT",
            &mut project.look.waves.height,
            0.0..=2.0,
            "",
        );
        prop_slider(
            ui,
            palette,
            "CHOP",
            &mut project.look.waves.choppiness,
            0.0..=2.0,
            "",
        );
        prop_slider(
            ui,
            palette,
            "SPEED",
            &mut project.look.waves.speed,
            0.0..=3.0,
            "×",
        );

        ui.add_space(3.0);
        // Wind
        ui.label(
            RichText::new("WIND")
                .monospace()
                .size(9.5)
                .color(palette.ink_muted),
        );
        prop_slider(
            ui,
            palette,
            "STREN",
            &mut project.look.wind.strength,
            0.0..=2.0,
            "",
        );
        prop_slider(
            ui,
            palette,
            "DIR",
            &mut project.look.wind.direction_deg,
            0.0..=360.0,
            "°",
        );
        prop_slider(
            ui,
            palette,
            "GUST",
            &mut project.look.wind.gustiness,
            0.0..=1.0,
            "",
        );
    });
}

fn ui_world_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<InspectorAction>,
) {
    theme::section_header(ui, "WORLD & STREAMING PERF", palette.mr);
    ui.add_space(3.0);

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        // Saved Minecraft world status & management
        ui.label(
            RichText::new("SAVED TERRAIN")
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
        );
        if let Some(ref world_path) = project.saved_world {
            let name = world_path
                .file_name()
                .unwrap_or(world_path.as_os_str())
                .to_string_lossy();
            ui.add(
                egui::Label::new(
                    RichText::new(name.as_ref())
                        .monospace()
                        .size(10.5)
                        .strong()
                        .color(palette.mr),
                )
                .truncate(),
            )
            .on_hover_text(world_path.display().to_string());
        } else {
            ui.label(
                RichText::new("None attached")
                    .monospace()
                    .size(10.0)
                    .color(palette.ink_muted),
            );
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            if theme::term_button_compact(ui, palette, "OPEN WORLD", ButtonTone::Secondary).clicked()
            {
                actions.push(InspectorAction::OpenWorld);
            }
            if !project.is_demo_project()
                && theme::term_button_compact(ui, palette, "ATTACH", ButtonTone::Mr).clicked()
            {
                actions.push(InspectorAction::AttachWorld);
            }
            if project.saved_world.is_some()
                && theme::term_button_compact(ui, palette, "REMOVE", ButtonTone::Danger).clicked()
            {
                actions.push(InspectorAction::RemoveWorld);
            }
        });
        ui.add_space(4.0);
        theme::term_divider(ui, palette);

        egui::Grid::new("world_distance_grid")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.label("Render distance");
                if ui
                    .add(
                        egui::DragValue::new(&mut project.world.render_distance_chunks)
                            .range(1..=u32::MAX)
                            .suffix(" ch"),
                    )
                    .changed()
                {
                    project.world.near_detail_chunks = project
                        .world
                        .near_detail_chunks
                        .min(project.world.render_distance_chunks);
                }
                ui.end_row();

                ui.label("Full-detail distance");
                if ui
                    .add(
                        egui::DragValue::new(&mut project.world.near_detail_chunks)
                            .range(1..=u32::MAX)
                            .suffix(" ch"),
                    )
                    .changed()
                {
                    project.world.render_distance_chunks = project
                        .world
                        .render_distance_chunks
                        .max(project.world.near_detail_chunks);
                }
                ui.end_row();
            });
        ui.add_space(3.0);
        theme::term_toggle(
            ui,
            palette,
            &mut project.world.keep_unloaded_chunks,
            "Keep Unloaded Chunks",
            palette.mr,
        );
        ui.add_space(2.0);
        theme::term_toggle(
            ui,
            palette,
            &mut project.world.distant_horizons_lods,
            "Distant Horizons LODs",
            palette.player,
        );

        ui.add_space(4.0);
        prop_slider_u32(
            ui,
            palette,
            "VRAM",
            &mut project.world.vram_budget_mb,
            2048..=24576,
            "MB",
        );
        prop_slider_u32(
            ui,
            palette,
            "RAM",
            &mut project.world.ram_budget_mb,
            4096..=65536,
            "MB",
        );
        if project.look.renderer != RenderMode::PathTracing {
            ui.horizontal(|ui| {
                ui.label("Shadow detail");
                egui::ComboBox::from_id_salt("shadow_resolution")
                    .selected_text(format!("{} px", project.world.shadow_resolution))
                    .show_ui(ui, |ui| {
                        for size in [1024, 2048, 4096, 8192] {
                            ui.selectable_value(
                                &mut project.world.shadow_resolution,
                                size,
                                format!("{size} px"),
                            );
                        }
                    });
            })
            .response
            .on_hover_text("Sharpness of sun shadows. 8192 px needs about 800 MB of GPU memory.");
        } else {
            ui.label(
                RichText::new("Shadows: ray-traced by Path Tracer (shadow map unused)")
                    .monospace()
                    .size(9.5)
                    .color(palette.ink_muted),
            );
        }
    });
}

fn prop_slider(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> bool {
    prop_slider_decimals(ui, palette, label, val, range, suffix, 2)
}

fn prop_slider_decimals(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
    max_decimals: usize,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(60.0, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(label)
                            .monospace()
                            .size(10.0)
                            .color(palette.ink_muted),
                    )
                    .truncate(),
                );
            },
        );
        let avail = ui
            .available_width()
            .min((ui.clip_rect().right() - ui.cursor().left()).max(0.0));
        let slider_w = (avail - 84.0).clamp(36.0, 160.0);
        ui.spacing_mut().slider_width = slider_w;
        let resp = ui.add(
            egui::Slider::new(val, range)
                .suffix(suffix)
                .max_decimals(max_decimals)
                .clamping(egui::SliderClamping::Always),
        );
        if resp.changed() {
            changed = true;
        }
    });
    changed
}

fn prop_slider_prefix(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    prefix: &str,
    max_decimals: usize,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(60.0, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(label)
                            .monospace()
                            .size(10.0)
                            .color(palette.ink_muted),
                    )
                    .truncate(),
                );
            },
        );
        let avail = ui
            .available_width()
            .min((ui.clip_rect().right() - ui.cursor().left()).max(0.0));
        let slider_w = (avail - 84.0).clamp(36.0, 160.0);
        ui.spacing_mut().slider_width = slider_w;
        let resp = ui.add(
            egui::Slider::new(val, range)
                .prefix(prefix)
                .max_decimals(max_decimals)
                .clamping(egui::SliderClamping::Always),
        );
        if resp.changed() {
            changed = true;
        }
    });
    changed
}

fn prop_slider_u32(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
) {
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(60.0, 22.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(label)
                            .monospace()
                            .size(10.0)
                            .color(palette.ink_muted),
                    )
                    .truncate(),
                );
            },
        );
        let avail = ui
            .available_width()
            .min((ui.clip_rect().right() - ui.cursor().left()).max(0.0));
        let slider_w = (avail - 84.0).clamp(36.0, 160.0);
        ui.spacing_mut().slider_width = slider_w;
        ui.add(
            egui::Slider::new(val, range)
                .suffix(suffix)
                .clamping(egui::SliderClamping::Always),
        );
    });
}
