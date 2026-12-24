//! Shared property-row widgets for the Studio Inspector.

use eframe::egui::{self, RichText, Vec2};
use stage_ui::{self as theme, Palette};

pub(crate) fn section_header(ui: &mut egui::Ui, title: &str, accent: egui::Color32) {
    theme::section_header(ui, title, accent);
}

pub(crate) fn prop_slider(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> bool {
    prop_slider_decimals(ui, palette, label, val, range, suffix, 2)
}

pub(crate) fn prop_slider_decimals(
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
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}

pub(crate) fn prop_slider_prefix(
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
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}

pub(crate) fn prop_slider_u32(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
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
                .clamping(egui::SliderClamping::Always),
        );
        if resp.changed() {
            changed = true;
        }
    });
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}
