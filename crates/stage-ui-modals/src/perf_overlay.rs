//! Compact live Performance Monitor floating overlay:
//! FPS, 120-frame frame-time sparkline, render/PT/upload ms breakdown, chunk counts,
//! VRAM/RAM meters, and PT sample convergence.

use std::collections::VecDeque;

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2,
};
use stage_ui::{self as theme, Palette, with_alpha};

pub const SPARKLINE_HISTORY_LEN: usize = 120;

#[derive(Debug, Clone)]
pub struct PerfMonitorState {
    pub frame_times_ms: VecDeque<f32>,
}

impl Default for PerfMonitorState {
    fn default() -> Self {
        Self {
            frame_times_ms: VecDeque::with_capacity(SPARKLINE_HISTORY_LEN),
        }
    }
}

impl PerfMonitorState {
    pub fn push_frame_ms(&mut self, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.frame_times_ms.len() >= SPARKLINE_HISTORY_LEN {
            self.frame_times_ms.pop_front();
        }
        self.frame_times_ms.push_back(ms.clamp(0.0, 500.0));
    }

    pub fn avg_frame_ms(&self) -> f32 {
        if self.frame_times_ms.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.frame_times_ms.iter().sum();
        sum / self.frame_times_ms.len() as f32
    }

    pub fn max_frame_ms(&self) -> f32 {
        self.frame_times_ms.iter().copied().fold(0.0_f32, f32::max)
    }
}

pub struct PerfSnapshot {
    pub fps: f32,
    pub frame_ms: f32,
    pub render_ms: f32,
    pub upload_ms: f32,
    pub chunks_full: usize,
    pub chunks_lod: usize,
    pub pending_mesh: usize,
    pub pending_upload: usize,
    pub vram_used_mb: u32,
    pub vram_budget_mb: u32,
    pub ram_used_mb: u32,
    pub ram_budget_mb: u32,
    pub is_path_tracing: bool,
    pub pt_progress: Option<(u32, u32)>,
    pub pt_ias_ms: f32,
    pub pt_trace_ms: f32,
    pub pt_denoise_ms: f32,
}

pub fn show_perf_monitor(
    ctx: &egui::Context,
    palette: &Palette,
    open: &mut bool,
    state: &PerfMonitorState,
    snap: &PerfSnapshot,
) {
    if !*open {
        return;
    }

    let mut keep_open = *open;
    egui::Window::new(
        RichText::new("Performance")
            .monospace()
            .size(11.0)
            .strong()
            .color(palette.mr),
    )
    .id(egui::Id::new("stage_perf_monitor"))
    .open(&mut keep_open)
    .default_size(Vec2::new(296.0, 290.0))
    .min_width(250.0)
    .resizable(false)
    .collapsible(true)
    .frame(
        egui::Frame::window(ctx.style().as_ref())
            .fill(with_alpha(palette.panel, 238))
            .stroke(Stroke::new(1.0_f32, palette.border_hi))
            .corner_radius(ctx.style().visuals.window_corner_radius)
            .inner_margin(egui::Margin::same(8)),
    )
    .show(ctx, |ui| {
        let fps_col = if snap.fps >= 55.0 {
            palette.mr
        } else if snap.fps >= 28.0 {
            palette.warn
        } else {
            palette.danger
        };

        // Top FPS / Frame Time row
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{:.0} FPS", snap.fps))
                    .monospace()
                    .size(15.0)
                    .strong()
                    .color(fps_col),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!(
                        "{:.1} ms (avg {:.1} / peak {:.0})",
                        snap.frame_ms,
                        state.avg_frame_ms(),
                        state.max_frame_ms()
                    ))
                    .monospace()
                    .size(9.5)
                    .color(palette.ink_dim),
                );
            });
        });

        ui.add_space(3.0);
        // 120-frame sparkline graph
        let spark_w = ui.available_width().max(180.0);
        let spark_h = 48.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(spark_w, spark_h), Sense::hover());
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::ZERO, palette.bg);
            let scale_ms = state.max_frame_ms().clamp(33.3, 200.0);

            // 16.6ms (60fps) and 33.3ms (30fps) reference lines
            for (target_ms, label, col) in [
                (16.6_f32, "16ms", with_alpha(palette.mr, 90)),
                (33.3_f32, "33ms", with_alpha(palette.warn, 90)),
            ] {
                if target_ms <= scale_ms {
                    let y = rect.bottom() - (target_ms / scale_ms) * (rect.height() - 4.0) - 2.0;
                    p.line_segment(
                        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                        Stroke::new(1.0_f32, col),
                    );
                    let g = p.layout_no_wrap(label.into(), FontId::monospace(8.5), col);
                    p.galley(Pos2::new(rect.left() + 3.0, y - g.size().y), g, col);
                }
            }

            let count = state.frame_times_ms.len();
            if count > 0 {
                let bar_w = (rect.width() / SPARKLINE_HISTORY_LEN as f32).max(1.0);
                let start_idx = SPARKLINE_HISTORY_LEN.saturating_sub(count);
                for (i, &ms) in state.frame_times_ms.iter().enumerate() {
                    let x0 = rect.left() + (start_idx + i) as f32 * bar_w;
                    let frac = (ms / scale_ms).clamp(0.0, 1.0);
                    let h = (frac * (rect.height() - 2.0)).max(1.0);
                    let col: Color32 = if ms <= 18.0 {
                        palette.mr
                    } else if ms <= 35.0 {
                        palette.warn
                    } else {
                        palette.danger
                    };
                    p.rect_filled(
                        Rect::from_min_size(
                            Pos2::new(x0, rect.bottom() - h),
                            Vec2::new((bar_w - 0.5).max(1.0), h),
                        ),
                        CornerRadius::ZERO,
                        col,
                    );
                }
            }

            p.rect_stroke(
                rect,
                CornerRadius::ZERO,
                Stroke::new(1.0_f32, palette.border),
                StrokeKind::Inside,
            );
        }

        ui.add_space(4.0);
        theme::term_divider(ui, palette);

        // Timing breakdown
        egui::Grid::new("perf_timing_grid")
            .num_columns(2)
            .spacing([10.0, 2.0])
            .show(ui, |ui| {
                stat_row(
                    ui,
                    palette,
                    "Frame",
                    &format!("{:.2} ms", snap.frame_ms),
                    palette.ink,
                );
                stat_row(
                    ui,
                    palette,
                    "Render",
                    &format!("{:.2} ms", snap.render_ms),
                    palette.player,
                );
                stat_row(
                    ui,
                    palette,
                    "GPU upload",
                    &format!("{:.2} ms", snap.upload_ms),
                    palette.meta,
                );
                if snap.is_path_tracing {
                    stat_row(
                        ui,
                        palette,
                        "Path trace",
                        &format!("{:.2} ms", snap.pt_trace_ms),
                        palette.focus,
                    );
                    stat_row(
                        ui,
                        palette,
                        "Denoise",
                        &format!("{:.2} ms", snap.pt_denoise_ms),
                        palette.focus,
                    );
                    stat_row(
                        ui,
                        palette,
                        "Acceleration",
                        &format!("{:.2} ms", snap.pt_ias_ms),
                        palette.ink_dim,
                    );
                }
            });

        ui.add_space(3.0);
        theme::term_divider(ui, palette);

        // Chunk counts
        egui::Grid::new("perf_chunk_grid")
            .num_columns(2)
            .spacing([10.0, 2.0])
            .show(ui, |ui| {
                stat_row(
                    ui,
                    palette,
                    "Full chunks",
                    &format!("{}", snap.chunks_full),
                    palette.mr,
                );
                stat_row(
                    ui,
                    palette,
                    "Distant chunks",
                    &format!("{}", snap.chunks_lod),
                    palette.player,
                );
                stat_row(
                    ui,
                    palette,
                    "Waiting to mesh",
                    &format!("{}", snap.pending_mesh),
                    if snap.pending_mesh > 0 {
                        palette.warn
                    } else {
                        palette.ink_muted
                    },
                );
                stat_row(
                    ui,
                    palette,
                    "Waiting to upload",
                    &format!("{}", snap.pending_upload),
                    if snap.pending_upload > 0 {
                        palette.warn
                    } else {
                        palette.ink_muted
                    },
                );
            });

        ui.add_space(4.0);
        theme::term_divider(ui, palette);

        // VRAM / RAM bars
        let vram_frac =
            (snap.vram_used_mb as f32 / snap.vram_budget_mb.max(1) as f32).clamp(0.0, 1.0);
        let ram_frac = (snap.ram_used_mb as f32 / snap.ram_budget_mb.max(1) as f32).clamp(0.0, 1.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!(
                    "VRAM {:.2}/{:.1}G",
                    snap.vram_used_mb as f32 / 1024.0,
                    snap.vram_budget_mb as f32 / 1024.0
                ))
                .monospace()
                .size(9.5)
                .color(palette.player),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::term_pixel_meter(ui, palette, 12, vram_frac, palette.player, 110.0, 8.0);
            });
        });
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!(
                    "RAM {:.2}/{:.1}G",
                    snap.ram_used_mb as f32 / 1024.0,
                    snap.ram_budget_mb as f32 / 1024.0
                ))
                .monospace()
                .size(9.5)
                .color(palette.bot),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::term_pixel_meter(ui, palette, 12, ram_frac, palette.bot, 110.0, 8.0);
            });
        });

        // PT convergence bar
        if snap.is_path_tracing
            && let Some((cur, total)) = snap.pt_progress
        {
            ui.add_space(4.0);
            let frac = (cur as f32 / total.max(1) as f32).clamp(0.0, 1.0);
            let status = if cur >= total {
                format!("PT {cur}/{total} · Converged")
            } else {
                format!("PT {cur}/{total} · {:.0}%", frac * 100.0)
            };
            let accent = if cur >= total {
                palette.mr
            } else {
                palette.focus
            };
            theme::progress_bar(
                ui,
                palette,
                Some(frac),
                &status,
                accent,
                ui.available_width(),
                16.0,
            );
        }
    });

    *open = keep_open;
}

fn stat_row(ui: &mut egui::Ui, palette: &Palette, label: &str, value: &str, val_col: Color32) {
    ui.label(
        RichText::new(label)
            .monospace()
            .size(9.5)
            .color(palette.ink_muted),
    );
    ui.label(
        RichText::new(value)
            .monospace()
            .size(9.5)
            .strong()
            .color(val_col),
    );
    ui.end_row();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparkline_caps_at_120_and_averages() {
        let mut s = PerfMonitorState::default();
        for _ in 0..150 {
            s.push_frame_ms(16.0);
        }
        assert_eq!(s.frame_times_ms.len(), SPARKLINE_HISTORY_LEN);
        assert!((s.avg_frame_ms() - 16.0).abs() < 0.01);
        assert!((s.max_frame_ms() - 16.0).abs() < 0.01);
    }
}
