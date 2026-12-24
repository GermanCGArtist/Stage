//! Stars, moon, aurora and everything else in the sky.

use eframe::egui::{self, Vec2};
use stage_types::{LookSettings, SkyPreset, VisualStyle};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::widgets::{group_label, prop_slider};

fn color_row(ui: &mut egui::Ui, label: &str, color: &mut [f32; 3]) -> bool {
    ui.horizontal(|ui| {
        let changed = ui.color_edit_button_rgb(color).changed();
        ui.label(label);
        changed
    })
    .inner
}

pub(crate) fn ui_sky(ui: &mut egui::Ui, palette: &Palette, look: &mut LookSettings) -> bool {
    egui::CollapsingHeader::new("Sky")
        .default_open(true)
        .show(ui, |ui| ui_sky_settings(ui, palette, look))
        .body_returned
        .unwrap_or(false)
}

fn ui_sky_settings(ui: &mut egui::Ui, palette: &Palette, look: &mut LookSettings) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
        for (preset, label) in SkyPreset::ALL {
            let tone = if look.sky == preset.settings() {
                ButtonTone::Focus
            } else {
                ButtonTone::Subtle
            };
            if theme::term_button_compact(ui, palette, label, tone)
                .on_hover_text("Also sets the time of day and the weather that this sky needs")
                .clicked()
            {
                look.apply_sky_preset(preset);
                changed = true;
            }
        }
    });
    let vibrant = look.style == VisualStyle::Vibrant;
    let sky = &mut look.sky;
    let row = |ui: &mut egui::Ui, label, value: &mut f32, end, unit| {
        prop_slider(ui, palette, label, value, 0.0..=end, unit)
    };

    ui.collapsing("Stars", |ui| {
        changed |= row(ui, "Stars", &mut sky.stars, 3.0, "");
        changed |= row(ui, "Amount", &mut sky.star_density, 1.0, "");
        changed |= row(ui, "Size", &mut sky.star_size, 4.0, "×");
        changed |= row(ui, "Twinkle", &mut sky.twinkle, 1.0, "");
        if vibrant {
            changed |= row(ui, "Milky Way", &mut sky.milky_way, 3.0, "");
            changed |= row(ui, "Planets", &mut sky.planets, 3.0, "");
            changed |= row(ui, "Airglow", &mut sky.airglow, 2.0, "");
        }
        changed |= row(ui, "Meteors", &mut sky.meteors, 120.0, "/min");
        changed |= row(ui, "Rotation", &mut sky.star_rotation_deg, 360.0, "°");
        changed |= row(ui, "By day", &mut sky.night_by_day, 1.0, "");
    });
    ui.collapsing("Moon", |ui| {
        changed |= row(ui, "Brightness", &mut sky.moon, 3.0, "");
        changed |= row(ui, "Size", &mut sky.moon_size, 10.0, "×");
        // 0 and 1 are a new moon, 0.5 is a full moon.
        changed |= row(ui, "Phase", &mut sky.moon_phase, 1.0, "");
        if vibrant {
            changed |= row(ui, "Moonlight", &mut sky.moonlight, 4.0, "");
        }
        changed |= color_row(ui, "Color", &mut sky.moon_color);
        changed |= ui
            .checkbox(&mut sky.custom_moon, "Custom moon position")
            .changed();
        if sky.custom_moon {
            changed |= prop_slider(
                ui,
                palette,
                "Height",
                &mut sky.moon_elevation_deg,
                -20.0..=90.0,
                "°",
            );
            changed |= row(ui, "Direction", &mut sky.moon_azimuth_deg, 360.0, "°");
        }
    });
    ui.collapsing("Aurora", |ui| {
        changed |= row(ui, "Strength", &mut sky.aurora, 3.0, "");
        if sky.aurora > 0.0 {
            changed |= row(ui, "Coverage", &mut sky.aurora_coverage, 1.0, "");
            changed |= row(ui, "Height", &mut sky.aurora_height, 3.0, "");
            changed |= row(ui, "Speed", &mut sky.aurora_speed, 5.0, "×");
            changed |= row(ui, "Rays", &mut sky.aurora_rays, 1.0, "");
            changed |= row(ui, "Direction", &mut sky.aurora_direction_deg, 360.0, "°");
            changed |= color_row(ui, "Lower edge", &mut sky.aurora_low_color);
            changed |= color_row(ui, "Upper edge", &mut sky.aurora_high_color);
        }
    });
    ui.collapsing("Sun and weather", |ui| {
        changed |= row(ui, "Sun size", &mut sky.sun_size, 10.0, "×");
        changed |= row(ui, "Eclipse", &mut sky.eclipse, 1.0, "");
        if vibrant {
            changed |= row(ui, "Halo", &mut sky.halo, 2.0, "");
            changed |= row(ui, "Rainbow", &mut sky.rainbow, 2.0, "");
        }
        changed |= row(ui, "Lightning", &mut sky.lightning, 60.0, "/min");
    });
    ui.collapsing("Clouds", |ui| {
        if vibrant {
            group_label(ui, palette, "Coverage and density are below");
        }
        changed |= row(ui, "Cirrus", &mut sky.cirrus, 1.5, "");
        changed |= row(ui, "Height", &mut sky.cloud_height, 600.0, "");
        if vibrant {
            changed |= row(ui, "Thickness", &mut sky.cloud_thickness, 400.0, "");
        }
        changed |= row(ui, "Speed", &mut sky.cloud_speed, 20.0, "×");
        changed |= row(ui, "Shadows", &mut sky.cloud_shadows, 1.0, "");
    });
    changed
}
