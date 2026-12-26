//! LOOK/HDR inspector tab: Vibrant Visuals & HDR, Path tracer (OptiX), Lens effects, Weather & FX.

use eframe::egui::{self, Margin, RichText, Vec2};
use stage_types::{
    ClockSource, CueLook, HdrMode, LookPresetKind, LutSettings, RenderMode, StageProject,
    TonemapperKind, VideoCodec, VisualStyle, WeatherKind,
};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::InspectorAction;
use crate::widgets::{group_label, prop_slider, prop_slider_u32, section_header};

pub(crate) fn ui_look_hdr_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    support: crate::RendererSupport,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut changed = false;
    section_header(ui, "Look and light", palette.warn);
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
        changed |= crate::preview_section::ui_preview(ui, palette, project, support);
        ui.add_space(3.0);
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
            project.look.clock = Some(clock);
            changed = true;
        }
        if clock != ClockSource::Replay {
            changed |= prop_slider(
                ui,
                palette,
                "Time",
                &mut project.look.time_of_day,
                0.0..=23.999,
                "h",
            );
            changed |= prop_slider(
                ui,
                palette,
                "Rain",
                &mut project.look.weather_rain,
                0.0..=1.0,
                "",
            );
            if theme::term_button_compact(ui, palette, "Set sky cue", ButtonTone::Focus)
                .on_hover_text("Keyframe this time and weather at the playhead")
                .clicked()
            {
                project.capture_sky_cue(project.look.time_of_day, project.look.weather_rain);
                project.look.clock = Some(ClockSource::Timeline);
                changed = true;
            }
            if theme::term_button_compact(ui, palette, "Set look cue", ButtonTone::Focus)
                .on_hover_text(
                    "Keyframe the time, weather, colors, clouds and sky effects at the playhead. \
                     They blend from cue to cue.",
                )
                .clicked()
            {
                let cue =
                    project.capture_sky_cue(project.look.time_of_day, project.look.weather_rain);
                project.look_keyframes[cue].look = Some(CueLook::of(&project.look));
                project.look.clock = Some(ClockSource::Timeline);
                changed = true;
            }
        }
        if clock != ClockSource::Manual
            && let Some(shown) = project.cue_look_at(project.timeline.playhead_secs)
            && shown != CueLook::of(&project.look)
        {
            ui.label(
                RichText::new("Look cues control colors, clouds and sky here.")
                    .size(11.0)
                    .color(palette.warn),
            );
            if theme::term_button_compact(ui, palette, "Edit this moment", ButtonTone::Subtle)
                .on_hover_text("Copies the look at the playhead into the sliders. Set a look cue to keep your changes.")
                .clicked()
            {
                shown.apply(&mut project.look);
                changed = true;
            }
        }
        changed |= crate::sky_section::ui_sky(ui, palette, &mut project.look);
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
                                    .clamp_existing_to_range(false)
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
                    "Sun height",
                    &mut project.look.sun_elevation_deg,
                    -80.0..=89.0,
                    "°",
                );
                changed |= prop_slider(
                    ui,
                    palette,
                    "Sun direction",
                    &mut project.look.sun_azimuth_deg,
                    0.0..=360.0,
                    "°",
                );
            }
        }

        ui.add_enabled_ui(vibrant, |ui| {
            let is_pt = project.look.renderer == RenderMode::PathTracing;
            ui.add_space(3.0);
            let mut touched = false;
            touched |= prop_slider(
                ui,
                palette,
                "Peak",
                &mut project.look.peak_nits,
                200.0..=2000.0,
                " nits",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Exposure",
                &mut project.look.exposure_ev,
                -2.0..=2.0,
                " EV",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Vibrance",
                &mut project.look.vibrance,
                0.5..=1.8,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Saturation",
                &mut project.look.saturation,
                0.0..=2.0,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Contrast",
                &mut project.look.contrast,
                0.5..=1.6,
                "x",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Clouds",
                &mut project.look.cloud_coverage,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Density",
                &mut project.look.cloud_density,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Fog",
                &mut project.look.fog_density,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "God rays",
                &mut project.look.god_rays,
                0.0..=2.0,
                "",
            );
            if !is_pt {
                touched |= prop_slider(
                    ui,
                    palette,
                    "Water",
                    &mut project.look.water_reflection,
                    0.0..=1.0,
                    "",
                );
            }
            touched |= prop_slider(
                ui,
                palette,
                "Caustics",
                &mut project.look.water_caustics,
                0.0..=1.0,
                "",
            );
            touched |= prop_slider(
                ui,
                palette,
                "Bloom",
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
                group_label(ui, palette, "Tone mapping");
                for tm in TonemapperKind::ALL {
                    let short = match tm {
                        TonemapperKind::AgxPunchy => "AgX Punchy",
                        TonemapperKind::AgX => "AgX",
                        TonemapperKind::AcesFilmic => "ACES",
                        TonemapperKind::KhronosPbrNeutral => "PBR Neutral",
                        TonemapperKind::ReinhardExtended => "Reinhard",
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
            changed |= prop_slider(ui, palette, "Streaks", &mut lens.streaks, 0.0..=1.0, "");
            if lens.streaks > 0.0 {
                changed |= prop_slider(
                    ui,
                    palette,
                    "Angle",
                    &mut lens.streak_angle_deg,
                    0.0..=180.0,
                    "°",
                );
            }
            changed |= prop_slider(ui, palette, "Flares", &mut lens.flares, 0.0..=1.0, "");
            changed |= prop_slider(ui, palette, "Vignette", &mut lens.vignette, 0.0..=1.0, "");
            changed |= prop_slider(
                ui,
                palette,
                "Fringing",
                &mut lens.chromatic_aberration,
                0.0..=1.0,
                "",
            );
        });

        ui.separator();
        changed |= ui_lut(ui, palette, project, actions);
        ui.add_space(4.0);
        ui.separator();
        changed |= ui_weather_env_section(ui, palette, project);
    });
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}

fn ui_lut(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut changed = false;
    let export = &project.export;
    let left_out = match export.codec {
        VideoCodec::ExrSequence => true,
        codec => codec.supports_hdr10() && export.hdr_mode != HdrMode::SdrRec709,
    };
    let lut = &mut project.look.lut;
    group_label(ui, palette, "Color table (LUT)");
    let Some(file) = lut.file.clone() else {
        if theme::term_button_compact(ui, palette, "Choose .cube file", ButtonTone::Secondary)
            .on_hover_text("Changes the finished colors. HDR and EXR exports leave it out.")
            .clicked()
        {
            actions.push(InspectorAction::ChooseLut);
        }
        return false;
    };
    let name = file.file_name().unwrap_or(file.as_os_str());
    ui.add(
        egui::Label::new(
            RichText::new(name.to_string_lossy())
                .monospace()
                .size(10.5)
                .color(palette.ink),
        )
        .truncate(),
    )
    .on_hover_text(file.display().to_string());
    if !file.is_file() {
        ui.label(
            RichText::new("This file is missing. Exports fail without it.")
                .size(11.0)
                .color(palette.warn),
        );
    }
    if left_out {
        ui.label(
            RichText::new(
                "The chosen export format leaves the color table out. Use SDR to keep it.",
            )
            .size(11.0)
            .color(palette.warn),
        );
    }
    changed |= prop_slider(ui, palette, "Strength", &mut lut.strength, 0.0..=1.0, "");
    ui.horizontal(|ui| {
        if theme::term_button_compact(ui, palette, "Change", ButtonTone::Secondary).clicked() {
            actions.push(InspectorAction::ChooseLut);
        }
        if theme::term_button_compact(ui, palette, "Remove", ButtonTone::Subtle).clicked() {
            *lut = LutSettings::default();
            changed = true;
        }
    });
    changed
}

fn ui_weather_env_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
) -> bool {
    let mut changed = false;
    egui::CollapsingHeader::new(
        RichText::new("Weather and particles")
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
                "Particles",
                palette.bot,
            )
            .on_hover_text("Rain, snow, embers and other particles in the air")
            .changed();
        });
        if project.look.particles.enabled {
            let p = &mut project.look.particles;
            changed |= prop_slider(ui, palette, "Density", &mut p.density, 0.0..=5.0, "×");
            changed |= prop_slider_u32(ui, palette, "Limit", &mut p.max_particles, 0..=120_000, "");
            ui.add_space(2.0);
            changed |= prop_slider(ui, palette, "Rain", &mut p.rain, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Snow", &mut p.snow, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Embers", &mut p.embers, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Fireflies", &mut p.fireflies, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Dust", &mut p.dust, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Leaves", &mut p.leaves, 0.0..=2.0, "");
            changed |= prop_slider(ui, palette, "Splashes", &mut p.splashes, 0.0..=2.0, "");
        }

        ui.add_space(3.0);
        // Weather
        group_label(ui, palette, "Weather");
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
            "Intensity",
            &mut project.look.weather.intensity,
            0.0..=1.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Wetness",
            &mut project.look.weather.wetness,
            0.0..=1.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Puddles",
            &mut project.look.weather.puddle_coverage,
            0.0..=1.0,
            "",
        );

        ui.add_space(3.0);
        // Waves
        group_label(ui, palette, "Waves");
        changed |= prop_slider(
            ui,
            palette,
            "Height",
            &mut project.look.waves.height,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Choppiness",
            &mut project.look.waves.choppiness,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Speed",
            &mut project.look.waves.speed,
            0.0..=3.0,
            "×",
        );

        ui.add_space(3.0);
        // Wind
        group_label(ui, palette, "Wind");
        changed |= prop_slider(
            ui,
            palette,
            "Strength",
            &mut project.look.wind.strength,
            0.0..=2.0,
            "",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Direction",
            &mut project.look.wind.direction_deg,
            0.0..=360.0,
            "°",
        );
        changed |= prop_slider(
            ui,
            palette,
            "Gusts",
            &mut project.look.wind.gustiness,
            0.0..=1.0,
            "",
        );
    });
    changed
}
