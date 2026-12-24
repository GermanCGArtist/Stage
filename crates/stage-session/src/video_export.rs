//! Renders a whole project into a video file.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use crossbeam_channel::Sender;
use stage_assets::PlayerSkinBank;
use stage_encode::{EncoderCapabilityReport, ExportJobConfig, ExportProgress, VideoExporter};
use stage_types::{StageProject, VisualStyle};

use crate::offscreen_scene::{FrameAdjustments, FrameSampling, OffscreenScene};
use crate::still::CachedAssets;

pub fn export_frame_count(project: &StageProject) -> u64 {
    (project.timeline.target_duration_secs * f64::from(project.export.fps.max(1)))
        .round()
        .max(1.0) as u64
}

/// Everything one export needs besides the project.
pub struct ExportInput {
    pub assets: CachedAssets,
    pub skins: PlayerSkinBank,
    /// Looked up when missing, which takes a moment.
    pub encoders: Option<EncoderCapabilityReport>,
    pub ffmpeg: Option<String>,
}

impl ExportInput {
    /// Nothing is loaded yet.
    pub fn new(ffmpeg: Option<String>) -> Self {
        Self {
            assets: None,
            skins: PlayerSkinBank::new_procedural(),
            encoders: None,
            ffmpeg,
        }
    }
}

/// Writes the video to `output`, whatever path the project names. Returns early with an error
/// when `cancel` is set.
pub fn export_video(
    project: &StageProject,
    output: &Path,
    input: ExportInput,
    progress: Sender<ExportProgress>,
    cancel: &Arc<AtomicBool>,
) -> Result<()> {
    let encoders = input
        .encoders
        .unwrap_or_else(|| crate::video_tools::probe(input.ffmpeg.as_deref()));
    let total_frames = export_frame_count(project);
    let mut settings = project.export.clone();
    settings.output_path = output.display().to_string();
    let config = ExportJobConfig {
        settings,
        total_frames,
        peak_nits: project.look.peak_nits,
        tonemapper: project.look.tonemapper,
        contrast: project.look.contrast,
        vanilla: project.look.style == VisualStyle::Vanilla,
        custom_ffmpeg_path: input.ffmpeg,
    };
    // Fails before the scene is loaded when no encoder fits.
    stage_encode::build_ffmpeg_command(&config, &encoders)?;

    let cancelled = || cancel.load(Ordering::Relaxed);
    let mut scene = OffscreenScene::new(project, input.assets, input.skins)?;
    let mut exporter = VideoExporter::begin(
        &scene.gpu.device,
        &config,
        &encoders,
        Some(progress),
        Arc::clone(cancel),
    )?;
    let (width, height) = exporter.dimensions();
    let fps = f64::from(project.export.fps.max(1));
    let sampling = FrameSampling::for_export(&project.export);
    for frame in 0..total_frames {
        if cancelled() {
            break;
        }
        let time = frame as f64 / fps;
        let adjustments = FrameAdjustments::default();
        let Some(params) = scene.prepare_frame(project, time, adjustments, sampling, cancelled)?
        else {
            break;
        };
        let (device, queue) = (&scene.gpu.device, &scene.gpu.queue);
        let texture = scene
            .renderer
            .render_offscreen_hdr(device, queue, width, height, &params);
        exporter.submit_hdr_frame(device, queue, texture)?;
    }
    exporter.finish(&scene.gpu.device)
}
