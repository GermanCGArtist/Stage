//! WORLD inspector tab: saved terrain management, streaming distances, LODs, memory budgets.

use eframe::egui::{self, Margin, RichText, Vec2};
use stage_types::{PreviewMode, RenderMode, StageProject};
use stage_ui::{self as theme, ButtonTone, Palette};

use crate::InspectorAction;
use crate::widgets::{group_label, prop_slider_u32, section_header};

pub(crate) fn ui_world_section(
    ui: &mut egui::Ui,
    palette: &Palette,
    project: &mut StageProject,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut changed = false;
    section_header(ui, "World", palette.mr);
    ui.add_space(3.0);

    theme::term_box(ui, palette.surface, palette.border, Margin::same(8), |ui| {
        ui.set_width(ui.available_width());

        // Saved Minecraft world status & management
        group_label(ui, palette, "Saved terrain");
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
            if theme::term_button_compact(ui, palette, "Open world", ButtonTone::Secondary)
                .clicked()
            {
                actions.push(InspectorAction::OpenWorld);
                changed = true;
            }
            if !project.is_demo_project()
                && theme::term_button_compact(ui, palette, "Attach", ButtonTone::Mr).clicked()
            {
                actions.push(InspectorAction::AttachWorld);
                changed = true;
            }
            if project.saved_world.is_some()
                && theme::term_button_compact(ui, palette, "Remove", ButtonTone::Danger).clicked()
            {
                actions.push(InspectorAction::RemoveWorld);
                changed = true;
            }
        });
        ui.add_space(4.0);
        theme::term_divider(ui, palette);

        group_label(ui, palette, "Names");
        let names = &mut project.visibility;
        changed |= theme::term_toggle(
            ui,
            palette,
            &mut names.player_names,
            "Names of players",
            palette.player,
        )
        .on_hover_text("Shows names above players, also in exports")
        .changed();
        changed |= theme::term_toggle(
            ui,
            palette,
            &mut names.mob_names,
            "Names of mobs",
            palette.player,
        )
        .on_hover_text("Shows the names that mobs got from a name tag")
        .changed();
        if names.player_names || names.mob_names {
            changed |= crate::widgets::prop_slider(
                ui,
                palette,
                "Up to",
                &mut names.name_distance,
                4.0..=256.0,
                " m",
            );
        }
        ui.add_space(4.0);
        theme::term_divider(ui, palette);

        group_label(ui, palette, "Terrain in the viewport");
        if project.saved_world.is_some() && theme::term_button_compact(ui,palette,"Whole saved world",ButtonTone::Secondary).on_hover_text("Stream all generated regions with terrain LODs and 16 chunks of full detail. Large saves can exceed GPU memory.").clicked(){
project.preview.world.render_distance_chunks=4_000_000;
project.preview.world.near_detail_chunks=16;
project.preview.world.distant_horizons_lods=true;
changed=true;
}
        egui::Grid::new("world_distance_grid")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.label("Render distance");
                if ui
                    .add(
                        egui::DragValue::new(&mut project.preview.world.render_distance_chunks)
                            .range(1..=u32::MAX)
                            .clamp_existing_to_range(false)
                            .suffix(" ch"),
                    )
                    .changed()
                {
                    project.preview.world.near_detail_chunks = project
                        .preview
                        .world
                        .near_detail_chunks
                        .min(project.preview.world.render_distance_chunks);
                    changed = true;
                }
                ui.end_row();

                ui.label("Full-detail distance");
                if ui
                    .add(
                        egui::DragValue::new(&mut project.preview.world.near_detail_chunks)
                            .range(1..=u32::MAX)
                            .clamp_existing_to_range(false)
                            .suffix(" ch"),
                    )
                    .changed()
                {
                    project.preview.world.render_distance_chunks = project
                        .preview
                        .world
                        .render_distance_chunks
                        .max(project.preview.world.near_detail_chunks);
                    changed = true;
                }
                ui.end_row();
            });
        ui.add_space(3.0);
        changed |= theme::term_toggle(
            ui,
            palette,
            &mut project.preview.world.keep_unloaded_chunks,
            "Keep unloaded chunks",
            palette.mr,
        )
        .changed();
        ui.add_space(2.0);
        changed |= theme::term_toggle(
            ui,
            palette,
            &mut project.preview.world.distant_horizons_lods,
            "Simplify distant terrain",
            palette.player,
        )
        .changed();

        ui.add_space(4.0);
        changed |= prop_slider_u32(
            ui,
            palette,
            "GPU memory",
            &mut project.preview.world.vram_budget_mb,
            2048..=24576,
            " MB",
        );
        changed |= prop_slider_u32(
            ui,
            palette,
            "Memory",
            &mut project.preview.world.ram_budget_mb,
            4096..=65536,
            " MB",
        );
        let traced = match project.preview.mode {
            PreviewMode::Automatic => false,
            PreviewMode::PathTracing => true,
            PreviewMode::Manual => project.preview.renderer == RenderMode::PathTracing,
        };
        if !traced {
            let prev_shadow = project.preview.world.shadow_resolution;
            ui.horizontal(|ui| {
                ui.label("Shadow detail");
                egui::ComboBox::from_id_salt("shadow_resolution")
                    .selected_text(format!("{} px", project.preview.world.shadow_resolution))
                    .show_ui(ui, |ui| {
                        for size in [1024, 2048, 4096, 8192] {
                            ui.selectable_value(
                                &mut project.preview.world.shadow_resolution,
                                size,
                                format!("{size} px"),
                            );
                        }
                    });
            })
            .response
            .on_hover_text("Sharpness of sun shadows. 8192 px needs about 800 MB of GPU memory.");
            if project.preview.world.shadow_resolution != prev_shadow {
                changed = true;
            }
        } else {
            ui.label(
                RichText::new("The path tracer computes its own shadows")
                    .monospace()
                    .size(9.5)
                    .color(palette.ink_muted),
            );
        }
    });
    if changed {
        ui.ctx().request_repaint();
    }
    changed
}
