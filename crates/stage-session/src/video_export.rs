//! Renders a whole project into a video file.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use crossbeam_channel::Sender;
use stage_assets::PlayerSkinBank;
use stage_encode::{
    EncoderCapabilityReport, ExportJobConfig, ExportProgress, FramePasses, SequenceExporter,
    VideoExporter,
};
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

/// Writes the video or the folder of images to `output`, whatever path the project names. Returns early with an error
/// when `cancel` is set.
pub fn export_video(
    project: &StageProject,
    output: &Path,
    input: ExportInput,
    progress: Sender<ExportProgress>,
    cancel: &Arc<AtomicBool>,
) -> Result<()> {
    let total_frames = export_frame_count(project);
    let mut settings = project.export.clone();
    settings.output_path = output.display().to_string();
    let mut config = ExportJobConfig {
        settings,
        total_frames,
        peak_nits: project.look.peak_nits,
        tonemapper: project.look.tonemapper,
        contrast: project.look.contrast,
        vanilla: project.look.style == VisualStyle::Vanilla,
        custom_ffmpeg_path: input.ffmpeg,
        lut: None,
    };
    let images = project.export.codec.is_image_sequence();
    // Fails before the scene is loaded when no encoder fits.
    let encoders = if images {
        None
    } else {
        let encoders = input
            .encoders
            .unwrap_or_else(|| crate::video_tools::probe(config.custom_ffmpeg_path.as_deref()));
        stage_encode::build_ffmpeg_command(&config, &encoders)?;
        Some(encoders)
    };

    let cancelled = || cancel.load(Ordering::Relaxed);
    let mut scene = OffscreenScene::new(project, input.assets, input.skins)?;
    config.lut = scene.lut(project)?;
    let gpu = (&scene.gpu.device, &scene.gpu.queue);
    let (progress, stop) = (Some(progress), Arc::clone(cancel));
    let mut exporter = match &encoders {
        Some(encoders) => Exporter::Video(Box::new(VideoExporter::begin(
            gpu, &config, encoders, progress, stop,
        )?)),
        None => Exporter::Images(Box::new(SequenceExporter::begin(
            gpu,
            &config,
            output,
            &image_name(project, output),
            progress,
            stop,
        )?)),
    };
    let (width, height) = match &exporter {
        Exporter::Video(exporter) => exporter.dimensions(),
        Exporter::Images(exporter) => exporter.dimensions(),
    };
    let fps = f64::from(project.export.fps.max(1));
    let sampling = FrameSampling::for_export(&project.export);
    let passes = images && (project.export.depth_pass || project.export.mask_pass);
    for frame in 0..total_frames {
        if cancelled() {
            break;
        }
        let time = frame as f64 / fps;
        let adjustments = FrameAdjustments::default();
        let Some(mut params) =
            scene.prepare_frame(project, time, adjustments, sampling, cancelled)?
        else {
            break;
        };
        params.passes = passes;
        let overlay = scene.overlay(project, time, &params, (width, height));
        let overlay = overlay.as_deref();
        let (device, queue) = (&scene.gpu.device, &scene.gpu.queue);
        let texture = scene
            .renderer
            .render_offscreen_hdr(device, queue, width, height, &params)
            .clone();
        match &mut exporter {
            Exporter::Video(exporter) => {
                exporter.submit_hdr_frame(device, queue, &texture, overlay)?
            }
            Exporter::Images(exporter) => {
                let extra = scene.renderer.frame_passes().filter(|_| passes);
                let extra = extra.map(|passes| FramePasses {
                    depth: passes.depth,
                    distance: passes.distance,
                    masks: passes.masks,
                });
                exporter.submit(device, queue, &texture, extra, overlay)?;
            }
        }
    }
    match exporter {
        Exporter::Video(exporter) => exporter.finish(&scene.gpu.device),
        Exporter::Images(exporter) => exporter.finish(),
    }
}

enum Exporter {
    Video(Box<VideoExporter>),
    Images(Box<SequenceExporter>),
}

/// What the pictures are called. The folder can have a temporary name while it is written.
fn image_name(project: &StageProject, output: &Path) -> String {
    let wanted =
        stage_encode::normalize_output_path(&project.export.output_path, project.export.codec);
    let name = Path::new(&wanted).file_name().or(output.file_name());
    name.map_or_else(
        || "frame".into(),
        |name| name.to_string_lossy().into_owned(),
    )
}
