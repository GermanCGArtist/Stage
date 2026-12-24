//! Interactive World Minimap floating panel with `.mca` region grid,
//! height-colored loaded chunks, spawn & camera cone markers, pan/zoom, and click-to-teleport.

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use stage_ui::{self as theme, ButtonTone, Palette, rgba, with_alpha};

#[derive(Debug, Clone)]
pub struct MinimapState {
    /// Center of the minimap view in world XZ block coordinates.
    pub center_x: f32,
    pub center_z: f32,
    /// Pixels per block.
    pub zoom: f32,
    /// Whether the view has auto-centered on the current world yet.
    pub initialized: bool,
    /// Last hovered world coordinate.
    pub hover_xz: Option<(f32, f32)>,
}

impl Default for MinimapState {
    fn default() -> Self {
        Self {
            center_x: 0.0,
            center_z: 0.0,
            zoom: 0.25,
            initialized: false,
            hover_xz: None,
        }
    }
}

impl MinimapState {
    pub fn reset_to(&mut self, x: f32, z: f32) {
        self.center_x = x;
        self.center_z = z;
        self.initialized = true;
    }

    pub fn invalidate(&mut self) {
        self.initialized = false;
    }
}

pub struct MinimapSnapshot<'a> {
    pub saved_regions: &'a [(i32, i32)],
    pub loaded_chunks: &'a [(i32, i32, i16)],
    pub spawn_xz: (f32, f32),
    pub default_y: f32,
    pub cam_pos: [f32; 3],
    pub cam_yaw_deg: f32,
    pub loaded_total: (usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MinimapAction {
    Teleport { x: f32, y: f32, z: f32 },
}

fn height_color(surface_y: i16) -> Color32 {
    let y = surface_y as f32;
    if y < 56.0 {
        // Deep water / caves
        Color32::from_rgb(36, 86, 148)
    } else if y < 64.0 {
        // Shallow water / coast
        Color32::from_rgb(56, 128, 178)
    } else if y < 74.0 {
        // Plains / lush grass
        Color32::from_rgb(76, 148, 86)
    } else if y < 96.0 {
        // Forest / hills
        Color32::from_rgb(98, 134, 72)
    } else if y < 128.0 {
        // Highlands / stone
        Color32::from_rgb(138, 134, 122)
    } else if y < 168.0 {
        // Mountain peaks
        Color32::from_rgb(176, 178, 184)
    } else {
        // Snow caps
        Color32::from_rgb(228, 234, 242)
    }
}

/// Computes a safe teleport Y above terrain for a given world XZ coordinate.
pub fn safe_teleport_y(loaded_chunks: &[(i32, i32, i16)], x: f32, z: f32, default_y: f32) -> f32 {
    let cx = (x / 16.0).floor() as i32;
    let cz = (z / 16.0).floor() as i32;
    if let Some((_, _, sy)) = loaded_chunks
        .iter()
        .find(|(c_x, c_z, _)| *c_x == cx && *c_z == cz)
    {
        (*sy as f32 + 24.0).max(-48.0)
    } else {
        default_y.max(96.0)
    }
}

pub fn show_minimap_window(
    ctx: &egui::Context,
    palette: &Palette,
    open: &mut bool,
    state: &mut MinimapState,
    snap: &MinimapSnapshot<'_>,
) -> Option<MinimapAction> {
    if !*open {
        return None;
    }

    if !state.initialized {
        state.reset_to(snap.cam_pos[0], snap.cam_pos[2]);
    }

    let mut action = None;
    let mut keep_open = *open;

    egui::Window::new(
        RichText::new("World map")
            .monospace()
            .size(11.5)
            .strong()
            .color(palette.ink),
    )
    .id(egui::Id::new("stage_world_minimap"))
    .open(&mut keep_open)
    .default_size(Vec2::new(420.0, 420.0))
    .min_size(Vec2::new(280.0, 280.0))
    .resizable(true)
    .collapsible(true)
    .frame(
        egui::Frame::window(ctx.style().as_ref())
            .fill(palette.panel)
            .stroke(Stroke::new(1.0_f32, palette.border_hi))
            .corner_radius(ctx.style().visuals.window_corner_radius)
            .inner_margin(egui::Margin::same(8)),
    )
    .show(ctx, |ui| {
        // Toolbar
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if theme::term_button_compact(ui, palette, "Camera", ButtonTone::Player)
                .on_hover_text("Center map on camera")
                .clicked()
            {
                state.center_x = snap.cam_pos[0];
                state.center_z = snap.cam_pos[2];
            }
            if theme::term_button_compact(ui, palette, "Spawn", ButtonTone::Meta)
                .on_hover_text("Center map on world spawn")
                .clicked()
            {
                state.center_x = snap.spawn_xz.0;
                state.center_z = snap.spawn_xz.1;
            }
            if theme::term_button_compact(ui, palette, "Fit all", ButtonTone::Secondary)
                .on_hover_text("Fit all saved regions into view")
                .clicked()
                && !snap.saved_regions.is_empty()
            {
                let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
                let (mut min_z, mut max_z) = (f32::MAX, f32::MIN);
                for &(rx, rz) in snap.saved_regions {
                    min_x = min_x.min((rx * 512) as f32);
                    max_x = max_x.max(((rx + 1) * 512) as f32);
                    min_z = min_z.min((rz * 512) as f32);
                    max_z = max_z.max(((rz + 1) * 512) as f32);
                }
                state.center_x = (min_x + max_x) * 0.5;
                state.center_z = (min_z + max_z) * 0.5;
                let span = (max_x - min_x).max(max_z - min_z).max(256.0);
                let map_px = ui.available_width().max(200.0);
                state.zoom = (map_px * 0.85 / span).clamp(0.01, 4.0);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{} reg · {}/{} ch",
                        snap.saved_regions.len(),
                        snap.loaded_total.0,
                        snap.loaded_total.1.max(snap.loaded_total.0)
                    ))
                    .monospace()
                    .size(9.5)
                    .color(palette.ink_muted),
                );
            });
        });
        ui.add_space(4.0);

        // Map canvas
        let footer_h = 22.0;
        let canvas_size = Vec2::new(
            ui.available_width().max(180.0),
            (ui.available_height() - footer_h - 4.0).max(160.0),
        );
        let (rect, resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());

        // Scroll-wheel zoom anchored around cursor
        if resp.hovered() {
            let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
            if scroll_y != 0.0 {
                let factor = (scroll_y * 0.003).exp();
                let old_zoom = state.zoom;
                let new_zoom = (old_zoom * factor).clamp(0.008, 6.0);
                if let Some(pointer) = ui.input(|i| i.pointer.hover_pos()) {
                    let offset = pointer - rect.center();
                    let wx = state.center_x + offset.x / old_zoom;
                    let wz = state.center_z + offset.y / old_zoom;
                    state.zoom = new_zoom;
                    state.center_x = wx - offset.x / new_zoom;
                    state.center_z = wz - offset.y / new_zoom;
                } else {
                    state.zoom = new_zoom;
                }
            }
        }

        // Drag to pan
        if resp.dragged() {
            let delta = resp.drag_delta();
            state.center_x -= delta.x / state.zoom;
            state.center_z -= delta.y / state.zoom;
        }

        let to_screen = |wx: f32, wz: f32| -> Pos2 {
            Pos2::new(
                rect.center().x + (wx - state.center_x) * state.zoom,
                rect.center().y + (wz - state.center_z) * state.zoom,
            )
        };
        let to_world = |pos: Pos2| -> (f32, f32) {
            (
                state.center_x + (pos.x - rect.center().x) / state.zoom,
                state.center_z + (pos.y - rect.center().y) / state.zoom,
            )
        };

        // Cursor hover readout
        state.hover_xz = resp.hover_pos().map(to_world);

        // Click to teleport (ignore drag releases)
        if resp.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let (wx, wz) = to_world(pos);
            let wy = safe_teleport_y(snap.loaded_chunks, wx, wz, snap.default_y);
            action = Some(MinimapAction::Teleport {
                x: wx,
                y: wy,
                z: wz,
            });
        }

        // Painting
        let p = ui.painter_at(rect);
        p.rect_filled(rect, CornerRadius::ZERO, palette.bg);

        // Draw .mca region tiles (512x512 blocks each)
        let reg_fill = with_alpha(palette.surface, 200);
        let reg_stroke = Stroke::new(1.0_f32, palette.border_hi);
        let reg_font = FontId::monospace(9.0);
        let draw_reg_labels = 512.0 * state.zoom >= 44.0;
        for &(rx, rz) in snap.saved_regions {
            let min_s = to_screen((rx * 512) as f32, (rz * 512) as f32);
            let max_s = to_screen(((rx + 1) * 512) as f32, ((rz + 1) * 512) as f32);
            let r_rect = Rect::from_min_max(min_s, max_s);
            if !r_rect.intersects(rect) {
                continue;
            }
            p.rect_filled(r_rect, CornerRadius::ZERO, reg_fill);
            p.rect_stroke(r_rect, CornerRadius::ZERO, reg_stroke, StrokeKind::Inside);
            if draw_reg_labels {
                let lbl = format!("r.{rx}.{rz}");
                let g = p.layout_no_wrap(lbl, reg_font.clone(), with_alpha(palette.ink_muted, 150));
                p.galley(
                    Pos2::new(r_rect.left() + 3.0, r_rect.top() + 2.0),
                    g,
                    with_alpha(palette.ink_muted, 150),
                );
            }
        }

        // Draw loaded chunks colored by surface height (16x16 blocks each)
        let chunk_px = (16.0 * state.zoom).max(1.0);
        for &(cx, cz, sy) in snap.loaded_chunks {
            let tl = to_screen((cx * 16) as f32, (cz * 16) as f32);
            let c_rect = Rect::from_min_size(tl, Vec2::splat(chunk_px));
            if !c_rect.intersects(rect) {
                continue;
            }
            p.rect_filled(c_rect, CornerRadius::ZERO, height_color(sy));
        }

        // Origin crosshair (0, 0)
        let origin = to_screen(0.0, 0.0);
        if rect.contains(origin) {
            let st = Stroke::new(1.0_f32, with_alpha(palette.ink_muted, 120));
            p.line_segment(
                [origin - Vec2::new(6.0, 0.0), origin + Vec2::new(6.0, 0.0)],
                st,
            );
            p.line_segment(
                [origin - Vec2::new(0.0, 6.0), origin + Vec2::new(0.0, 6.0)],
                st,
            );
        }

        // World spawn marker
        let sp = to_screen(snap.spawn_xz.0, snap.spawn_xz.1);
        if rect.contains(sp) {
            p.circle_filled(sp, 4.5, palette.meta);
            p.circle_stroke(sp, 6.5, Stroke::new(1.2_f32, palette.bg));
            let g = p.layout_no_wrap("S".into(), FontId::monospace(8.5), palette.bg);
            p.galley(
                Pos2::new(sp.x - g.size().x * 0.5, sp.y - g.size().y * 0.5),
                g,
                palette.bg,
            );
        }

        // Camera position & facing direction cone
        let cam_s = to_screen(snap.cam_pos[0], snap.cam_pos[2]);
        let yaw_rad = snap.cam_yaw_deg.to_radians();
        // Stage/MC convention: forward XZ = (-sin(yaw), cos(yaw))
        let fwd = Vec2::new(-yaw_rad.sin(), yaw_rad.cos());
        let right = Vec2::new(fwd.y, -fwd.x);
        let cone_len = 26.0;
        let cone_half_w = 13.0;
        let tip_l = cam_s + fwd * cone_len - right * cone_half_w;
        let tip_r = cam_s + fwd * cone_len + right * cone_half_w;
        p.add(egui::Shape::convex_polygon(
            vec![cam_s, tip_l, tip_r],
            rgba(56, 189, 248, 64),
            Stroke::new(1.0_f32, with_alpha(palette.player, 175)),
        ));
        p.circle_filled(cam_s, 4.0, palette.player);
        p.circle_stroke(cam_s, 4.5, Stroke::new(1.2_f32, palette.ink));

        // North indicator
        let n_pos = Pos2::new(rect.right() - 16.0, rect.top() + 8.0);
        let n_g = p.layout_no_wrap("N↑".into(), FontId::monospace(9.5), palette.ink_dim);
        p.galley(
            Pos2::new(n_pos.x - n_g.size().x * 0.5, n_pos.y),
            n_g,
            palette.ink_dim,
        );

        // Border
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, palette.border_hi),
            StrokeKind::Inside,
        );

        ui.add_space(3.0);
        // Footer readout
        ui.horizontal(|ui| {
            if let Some((hx, hz)) = state.hover_xz {
                let cx = (hx / 16.0).floor() as i32;
                let cz = (hz / 16.0).floor() as i32;
                let rx = cx.div_euclid(32);
                let rz = cz.div_euclid(32);
                ui.label(
                    RichText::new(format!(
                        "X {hx:.0}  Z {hz:.0} · ch ({cx},{cz}) · r.{rx}.{rz}"
                    ))
                    .monospace()
                    .size(9.5)
                    .color(palette.ink_dim),
                );
            } else {
                ui.label(
                    RichText::new("Click to teleport · Drag to pan · Scroll to zoom")
                        .monospace()
                        .size(9.5)
                        .color(palette.ink_muted),
                );
            }
        });
    });

    *open = keep_open;
    action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_teleport_uses_loaded_surface_height() {
        let chunks = vec![(0, 0, 72), (-1, 2, 120)];
        assert_eq!(safe_teleport_y(&chunks, 4.0, 8.0, 64.0), 96.0);
        assert_eq!(safe_teleport_y(&chunks, -8.0, 35.0, 64.0), 144.0);
        assert_eq!(safe_teleport_y(&chunks, 500.0, 500.0, 64.0), 96.0);
    }
}
