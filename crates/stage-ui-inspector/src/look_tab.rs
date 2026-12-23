//! LOOK/HDR inspector tab: Vibrant Visuals & HDR, Path tracer (OptiX), Lens effects, Weather & FX.

use eframe::egui::{self, Margin, RichText, Vec2};
use stage_types::{
    ClockSource, HdrMode, LookPresetKind, RenderMode, StageProject, TonemapperKind, VisualStyle,
    WeatherKind,
};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::widgets::{
    prop_slider, prop_slider_decimals, prop_slider_prefix, prop_slider_u32, section_header,
};

pub(crate) fn ui_look_hdr_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    ray_tracing_available: bool,
) -> bool {
    let mut changed = false;
    section_header(ui, "VIBRANT VISUALS & HDR", palette.warn);
    ui.add_space(3.0);

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .selectable_value(
                    &mut project.look.style,
                    VisualStyle::Vibrant,
                    "Vibrant Visuals",
                )
                .changed();
            changed |= ui
                .selectable_value(&mut project.look.style, VisualStyle::Vanilla, "Vanilla")
                .changed();
        });
        ui.label(
            RichText::new("RENDERER")
                .monospace()
                .size(10.0)
                .color(palette.ink_muted),
        );
        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .selectable_value(&mut project.look.renderer, RenderMode::Raster, "Raster")
                .changed();
            ui.add_enabled_ui(ray_tracing_available, |ui| {
                changed |= ui
                    .selectable_value(
                        &mut project.look.renderer,
                        RenderMode::RayTracing,
                        "Ray tracing",
                    )
                    .on_hover_text("Hardware ray-traced terrain shadows and contact shading")
                    .changed();
                changed |= ui
                    .selectable_value(
                        &mut project.look.renderer,
                        RenderMode::PathTracing,
                        "Path tracing",
                    )
                    .on_hover_text(
                        "Full OptiX/CUDA path tracing with AI denoising and optional 2x AI upscale",
                    )
                    .changed();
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
            egui::CollapsingHeader::new("Path tracer (OptiX)")
                .default_open(true)
                .show(ui, |ui| {
                    let pt = &mut project.look.path_tracer;
                    changed |= ui
                        .checkbox(&mut pt.denoiser, "AI Denoiser (OptiX)")
                        .on_hover_text("Enable OptiX 9.1 Tensor Core denoising while moving")
                        .changed();
                    ui.add_enabled_ui(pt.denoiser, |ui| {
                        changed |= ui
                            .checkbox(&mut pt.upscale_2x, "2x AI Upscale (moving)")
                            .on_hover_text("Trace at half resolution and upscale 2x while flying")
                            .changed();
                        changed |= ui
                            .checkbox(&mut pt.denoise_still, "Denoise while refining")
                            .on_hover_text(
                                "Keep the AI denoiser active on progressive still frames",
                            )
                            .changed();
                    });
                    changed |= prop_slider_u32(ui, palette, "BOUNCE", &mut pt.max_bounces, 1..=8, "");
                    changed |=
                        prop_slider_u32(ui, palette, "SPP/PASS", &mut pt.spp_per_pass, 1..=16, "");
                    changed |=
                        prop_slider_u32(ui, palette, "SAMPLES", &mut pt.max_samples, 8..=256, "");
                    ui.add_space(3.0);
                    ui.label(
                        RichText::new("DEPTH OF FIELD")
                            .monospace()
                            .size(9.5)
                            .color(palette.ink_muted),
                    );
                    changed |= ui
                        .checkbox(&mut pt.dof_enabled, "Enable DOF")
                        .on_hover_text("Physically-based thin-lens depth of field")
                        .changed();
                    ui.add_enabled_ui(pt.dof_enabled, |ui| {
                        changed |= prop_slider_prefix(
                            ui,
                            palette,
                            "F-STOP",
                            &mut pt.dof_f_stop,
                            1.2..=22.0,
                            "f/",
                            1,
                        );
                        changed |= prop_slider(
                            ui,
                            palette,
                            "FOCUS",
                            &mut pt.dof_focal_distance,
                            1.0..=250.0,
                            "m",
                        );
                        changed |= prop_slider_u32(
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
                    changed |= ui
                        .checkbox(&mut pt.adaptive_sampling, "Adaptive sampling")
                        .on_hover_text("Stop tracing converged pixels adaptively")
                        .changed();
                    ui.add_enabled_ui(pt.adaptive_sampling, |ui| {
                        changed |= prop_slider_decimals(
                            ui,
                            palette,
                            "THRESH",
                            &mut pt.adaptive_threshold,
                            0.002..=0.1,
                            "",
                            3,
                        );
                    });
                    changed |= prop_slider(
                        ui,
                        palette,
                        "BLOOM",
                        &mut pt.bloom_intensity,
                        0.0..=2.0,
                        "",
                    );
                    changed |= prop_slider(
                        ui,
                        palette,
                        "B-THR",
                        &mut pt.bloom_threshold,
                        0.2..=5.0,
                        "",
                    );
                    changed |= prop_slider(
                        ui,
                        palette,
                        "CAUSTIC",
                        &mut pt.caustics_strength,
                        0.0..=2.0,
                        "",
                    );
                    changed |= prop_slider_u32(
                        ui,
                        palette,
                        "FOG STP",
                        &mut pt.volumetric_fog_steps,
                        0..=16,
                        "",
                    );
                    changed |= prop_slider(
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
        let prev_clock = clock;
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
        if clock != prev_clock {
            changed = true;
        }
        project.look.clock = Some(clock);
        if clock != ClockSource::Replay {
            changed |= prop_slider(
                ui,
                palette,
                "TIME",
                &mut project.look.time_of_day,
                0.0..=23.999,
                "h",
            );
            changed |= prop_slider(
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
                changed = true;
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
                        changed |= ui
                            .add(egui::Slider::new(gain, 0.0..=2.0).show_value(false))
                            .on_hover_text(name)
                            .changed();
                        changed |= ui
                            .add(
                                egui::DragValue::new(gain)
                                    .range(0.0..=2.0)
                                    .speed(0.01)
                                    .fixed_decimals(2)
                                    .suffix("×"),
                            )
                            .changed();
                        ui.end_row();
                    }
                });
            if ui.button("Reset lights").clicked() {
                project.look.lights = stage_types::SceneLightMix::default();
                changed = true;
            }
        });
        let vibrant = project.look.style == VisualStyle::Vibrant;
        if vibrant {
            changed |= ui
                .checkbox(&mut project.look.custom_sun, "Custom sun angles")
                .changed();
            if project.look.custom_sun {
                changed |= prop_slider(
                    ui,
                    palette,
                    "SUN EL",
                    &mut project.look.sun_elevation_deg,
                    -80.0..=89.0,
                    "°",
                );
                changed |= prop_slider(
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
                    changed = true;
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
                changed = true;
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
                        changed = true;
                    }
                }
            });
            ui.separator();
            ui.label("Lens effects");
            let lens = &mut project.look.lens;
            changed |= prop_slider(ui, palette, "STREAKS", &mut lens.streaks, 0.0..=1.0, "");
            if lens.streaks > 0.0 {
                changed |= prop_slider(
                    ui,
                    palette,
                    "ANGLE",
                    &mut lens.streak_angle_deg,
                    0.0..=180.0,
                    "°",
                );
            }
            changed |= prop_slider(ui, palette, "FLARES", &mut lens.flares, 0.0..=1.0, "");
            changed |= prop_slider(ui, palette, "VIGNETTE", &mut lens.vignette, 0.0..=1.0, "");
            changed |= prop_slider(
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
        changed |= ui_weather_env_section(ui, palette, project);
    });
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}

fn ui_weather_env_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
) -> bool {
    let mut changed = false;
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
            changed |= theme::term_toggle(
                ui,
                palette,
                &mut project.look.particles.enabled,
                "PARTICLES",
                palette.bot,
            )
            .on_hover_text("Unified atmospheric particle simulation (OFF by default)")
            .changed();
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
            changed |= prop_slider(ui, palette, "DENSITY", &mut p.density, 0.0..=5.0, "×");
            changed |= prop_slider_u32(ui, palette, "MAX CNT", &mut p.max_particles, 0..=120_000, "");
            ui.add_space(2.0);
            changed |= prop_slider(ui, palette, "RAIN", &mut p.rain, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "SNOW", &mut p.snow, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "EMBERS", &mut p.embers, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "FIREFLY", &mut p.fireflies, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "DUST", &mut p.dust, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "LEAVES", &mut p.leaves, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "SPLASH", &mut p.splashes, 0.0..=2.0, "");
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
                    changed = true;
                }
            }
        });
        changed |= prop_slider(
            ui,
            palette,
            "INTENS",
            &mut project.look.weather.intensity,
            0.0..=1.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "WETNESS",
            &mut project.look.weather.wetness,
            0.0..=1.0,
            "",
        );
        changed |= prop_slider(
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
        changed |= prop_slider(
            ui,
            palette,
            "HEIGHT",
            &mut project.look.waves.height,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "CHOP",
            &mut project.look.waves.choppiness,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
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
        changed |= prop_slider(
            ui,
            palette,
            "STREN",
            &mut project.look.wind.strength,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "DIR",
            &mut project.look.wind.direction_deg,
            0.0..=360.0,
            "°",
        );
        changed |= prop_slider(
            ui,
            palette,
            "GUST",
            &mut project.look.wind.gustiness,
            0.0..=1.0,
            "",
        );
    });
    changed
}
