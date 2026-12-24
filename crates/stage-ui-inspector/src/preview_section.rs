//! How the viewport renders while editing, and the part of path tracing that belongs to the look.

use eframe::egui::{self, RichText};
use stage_types::{PreviewMode, RenderMode, StageProject, TraceQuality};
use stage_ui::Palette;

use crate::RendererSupport;
use crate::widgets::{
    group_label, prop_slider, prop_slider_decimals, prop_slider_prefix, prop_slider_u32,
};

pub(crate) fn ui_preview(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    support: RendererSupport,
) -> bool {
    let mut changed = false;
    group_label(ui, palette, "Preview");
    let preview = &mut project.preview;
    ui.horizontal_wrapped(|ui| {
        for (mode, label, hint) in PreviewMode::ALL {
            changed |= ui
                .selectable_value(&mut preview.mode, mode, label)
                .on_hover_text(hint)
                .changed();
        }
    });
    if preview.mode == PreviewMode::Manual {
        ui.horizontal_wrapped(|ui| {
            for (renderer, label, available) in [
                (RenderMode::Raster, "Raster", true),
                (RenderMode::RayTracing, "Ray tracing", support.ray_tracing),
                (
                    RenderMode::PathTracing,
                    "Path tracing",
                    support.path_tracing,
                ),
            ] {
                ui.add_enabled_ui(available, |ui| {
                    changed |= ui
                        .selectable_value(&mut preview.renderer, renderer, label)
                        .on_disabled_hover_text("Not available on this computer")
                        .changed();
                });
            }
        });
    }
    let traces = preview.mode != PreviewMode::Manual || preview.renderer == RenderMode::PathTracing;
    if traces && !support.path_tracing {
        ui.label(
            RichText::new("Path tracing needs the OptiX build and an NVIDIA card. Showing raster.")
                .small()
                .color(palette.ink_muted),
        );
    }
    if traces && support.path_tracing {
        egui::CollapsingHeader::new("Preview quality")
            .id_salt("preview_quality")
            .show(ui, |ui| {
                changed |= ui_quality(ui, palette, &mut preview.path_tracer);
            });
    }
    let used = traces || project.look.renderer == RenderMode::PathTracing;
    if used {
        egui::CollapsingHeader::new("Path-traced look")
            .id_salt("path_traced_look")
            .show(ui, |ui| changed |= ui_traced_look(ui, palette, project));
    }
    changed
}

fn ui_quality(ui: &mut egui::Ui, palette: &Palette, quality: &mut TraceQuality) -> bool {
    let mut changed = ui
        .checkbox(&mut quality.denoiser, "AI denoiser")
        .on_hover_text("Clean up the first frames after the camera moved")
        .changed();
    ui.add_enabled_ui(quality.denoiser, |ui| {
        changed |= ui
            .checkbox(&mut quality.upscale_2x, "AI upscale while moving")
            .on_hover_text("Trace at half resolution and enlarge the picture twofold")
            .changed();
        changed |= ui
            .checkbox(&mut quality.denoise_still, "Denoise while refining")
            .changed();
    });
    changed |= prop_slider_u32(ui, palette, "Bounces", &mut quality.max_bounces, 1..=8, "");
    changed |= prop_slider_u32(
        ui,
        palette,
        "Per pass",
        &mut quality.spp_per_pass,
        1..=16,
        "",
    );
    changed |= prop_slider_u32(
        ui,
        palette,
        "Samples",
        &mut quality.max_samples,
        8..=256,
        "",
    );
    changed |= prop_slider_u32(
        ui,
        palette,
        "Fog steps",
        &mut quality.volumetric_fog_steps,
        0..=16,
        "",
    );
    changed |= ui
        .checkbox(&mut quality.adaptive_sampling, "Adaptive sampling")
        .on_hover_text("Stop tracing pixels once their noise is low")
        .changed();
    if quality.adaptive_sampling {
        changed |= prop_slider_decimals(
            ui,
            palette,
            "Threshold",
            &mut quality.adaptive_threshold,
            0.002..=0.1,
            "",
            3,
        );
    }
    changed
}

/// These change the picture, so the export uses them too.
fn ui_traced_look(ui: &mut egui::Ui, palette: &Palette, project: &mut StageProject) -> bool {
    let pt = &mut project.look.path_tracer;
    let mut changed = ui.checkbox(&mut pt.dof_enabled, "Depth of field").changed();
    ui.add_enabled_ui(pt.dof_enabled, |ui| {
        changed |= ui
            .checkbox(&mut pt.dof_from_camera, "Focus from camera keyframes")
            .on_hover_text("Aperture and Focus of each camera keyframe, which can change over time")
            .changed();
        if !pt.dof_from_camera {
            changed |= prop_slider_prefix(
                ui,
                palette,
                "Aperture",
                &mut pt.dof_f_stop,
                1.2..=22.0,
                "f/",
                1,
            );
            changed |= prop_slider(
                ui,
                palette,
                "Focus",
                &mut pt.dof_focal_distance,
                1.0..=250.0,
                "m",
            );
        }
        changed |= prop_slider_u32(
            ui,
            palette,
            "Blades",
            &mut pt.dof_aperture_blades,
            0..=12,
            "",
        );
    });
    for (label, value, range) in [
        ("Bloom", &mut pt.bloom_intensity, 0.0..=2.0),
        ("Bloom from", &mut pt.bloom_threshold, 0.2..=5.0),
        ("Caustics", &mut pt.caustics_strength, 0.0..=2.0),
        ("Shutter", &mut pt.motion_blur_shutter, 0.0..=1.0),
    ] {
        changed |= prop_slider(ui, palette, label, value, range, "");
    }
    changed
}
