use std::{path::PathBuf, time::Instant};

use egui::{Context, ViewportCommand};
use serde_json::json;
use stage_session::SessionEngine;
use stage_types::StageProject;

pub struct ViewportBench {
    pub radius: u32,
    pub vram_mb: Option<u32>,
    path: PathBuf,
    start: Instant,
    open_ms: u64,
    drained: Option<u64>,
    capture: Option<u64>,
    upload_ms: f32,
    peak_pending: usize,
    peak_pt: usize,
    frames: usize,
    first: Option<u64>,
}

impl ViewportBench {
    pub fn new(path: PathBuf, radius: u32, vram_mb: Option<u32>) -> Self {
        Self {
            path,
            radius,
            vram_mb,
            start: Instant::now(),
            open_ms: 0,
            drained: None,
            capture: None,
            upload_ms: 0.,
            peak_pending: 0,
            peak_pt: 0,
            frames: 0,
            first: None,
        }
    }

    fn elapsed(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    pub fn opened(&mut self) {
        self.open_ms = self.elapsed();
    }

    pub fn tick(&mut self, ctx: &Context, session: Option<&SessionEngine>, project: &StageProject) {
        ctx.request_repaint();
        let Some(session) = session else {
            ctx.send_viewport_cmd(ViewportCommand::Close);
            return;
        };
        let now = self.elapsed();
        self.frames += 1;
        self.upload_ms += session.last_upload_ms();
        self.peak_pending = self.peak_pending.max(session.pending_upload_count());
        let streaming = session.is_streaming();
        let (loaded, target) = session.world_loading_progress();
        let renderer = session.renderer.lock();
        let pending = renderer.pending_pt_bytes();
        self.peak_pt = self.peak_pt.max(pending);
        let (revision, displayed, [chunks, errors, upload_us, rays, render_us]) =
            renderer.viewport_profile();
        let stats = renderer.pt_stats();
        if displayed.is_some() && self.first.is_none() {
            self.first = Some(now);
        }
        if streaming {
            self.drained = None;
        } else {
            self.drained.get_or_insert(now);
        }
        let ready = !streaming
            && pending == 0
            && loaded > 0
            && displayed == Some(revision)
            && renderer.pt_progress().is_some_and(|(s, _)| s > 0);
        // A screenshot event is delivered only after the actual window
        // framebuffer has been drawn and read back. Discard its pixels.
        let captured = self.capture.is_some()
            && ctx.input(|i| {
                i.events
                    .iter()
                    .any(|e| matches!(e, egui::Event::Screenshot { .. }))
            });
        if ready && self.capture.is_none() {
            self.capture = Some(now);
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(egui::UserData::default()));
        }
        let failed = !session.has_loaded_world()
            || !renderer.supports_path_tracing()
            || now >= 600_000
            || errors > 0;
        if captured || failed || self.frames == 1 || self.frames.is_multiple_of(30) {
            let report = json!({
                "success": captured && ready && !failed && loaded == target,
                "elapsed_ms":now, "open_ms":self.open_ms, "first_pt_ms":self.first,
                "stream_drained_ms": self.drained, "final_pt_ms":self.capture,
                "radius": project.preview.world.render_distance_chunks, "near": project.preview.world.near_detail_chunks,
                "cached_regions":session.cached_regions(),"loaded":loaded, "target":target, "full":project.telemetry.chunks_full,
                "lod":project.telemetry.chunks_lod, "ui_frames":self.frames,
                "upload_ms":self.upload_ms, "peak_queue":self.peak_pending,
                "peak_pt_mb":self.peak_pt >> 20, "pt_chunks":chunks, "pt_upload_errors":errors,
                "pt_upload_ms":upload_us/1000, "pt_passes":rays, "pt_render_ms":render_us/1000,
                "budget_mb":project.preview.world.vram_budget_mb, "terrain_mb":renderer.pt_usage().map(|u|u.geometry_bytes >> 20),
                "mesh_mb":renderer.pt_usage().map(|u|u.mesh_bytes >> 20), "available_mb":renderer.pt_usage().and_then(|u|u.available_bytes).map(|b|b >> 20),
                "size": stats.map(|s| [s.out_width,s.out_height]), "vram_mb":stats.map(|s|s.vram_used_bytes >> 20),
            });
            if let Err(e) = std::fs::write(&self.path, report.to_string()) {
                tracing::error!("Benchmark output failed: {e}");
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }
        if captured || failed {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }
}
