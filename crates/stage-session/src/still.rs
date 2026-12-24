//! Renders single frames like an export does, for the Final Preview and for automation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use crossbeam_channel::{Receiver, unbounded};
use stage_assets::{BlockRegistryVisuals, PlayerSkinBank, TextureAtlas};
use stage_encode::{ConversionParams, GpuReadbackRing, PixelOutputFormat};
use stage_types::{RenderMode, StageProject, VisualStyle};

use crate::offscreen_scene::{FrameAdjustments, FrameSampling, OffscreenScene};

/// Largest side that every graphics card can show as one texture.
const MAX_SIDE: u32 = 8192;

/// A rendered frame, tone mapped for normal displays.
#[derive(Clone)]
pub struct StillImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Differs from the project when this computer cannot use the chosen renderer.
    pub renderer: RenderMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillPhase {
    Scene,
    Terrain,
    Render,
}

impl StillPhase {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scene => "Preparing the scene",
            Self::Terrain => "Collecting terrain from earlier clips",
            Self::Render => "Rendering",
        }
    }
}

pub enum StillEvent {
    Phase(StillPhase),
    /// `None` after a cancellation.
    Finished(Result<Option<StillImage>>),
}

/// Assets that a running editor already holds.
pub type CachedAssets = Option<(Arc<TextureAtlas>, Arc<BlockRegistryVisuals>)>;

/// Renders the frame at `time` through the director's camera with the export settings.
pub fn render_still(
    project: &StageProject,
    assets: CachedAssets,
    skins: PlayerSkinBank,
    time: f64,
    size: Option<(u32, u32)>,
    cancelled: impl Fn() -> bool,
    mut phase: impl FnMut(StillPhase),
) -> Result<Option<StillImage>> {
    let (width, height) = limit(size.unwrap_or_else(|| project.export.dimensions()));
    phase(StillPhase::Scene);
    let mut scene = OffscreenScene::new(project, assets, skins)?;
    if cancelled() {
        return Ok(None);
    }
    phase(StillPhase::Terrain);
    if !scene.catch_up(project, time, &cancelled)? {
        return Ok(None);
    }
    let Some(frame) = scene.prepare_frame(
        project,
        time,
        FrameAdjustments::default(),
        FrameSampling::for_export(&project.export),
        &cancelled,
    )?
    else {
        return Ok(None);
    };
    if cancelled() {
        return Ok(None);
    }
    phase(StillPhase::Render);
    let renderer = match frame.look.renderer {
        RenderMode::PathTracing if !scene.renderer.supports_path_tracing() => RenderMode::Raster,
        RenderMode::RayTracing if !scene.renderer.supports_ray_tracing() => RenderMode::Raster,
        renderer => renderer,
    };
    let overlay = scene.overlay(project, time, &frame, (width, height));
    let lut = scene.lut(project)?;
    let (device, queue) = (&scene.gpu.device, &scene.gpu.queue);
    let mut ring = GpuReadbackRing::new(device, width, height, PixelOutputFormat::Rgba8Sdr)?;
    ring.set_overlay(device, queue, overlay.as_deref());
    ring.set_lut(device, queue, lut.as_deref());
    let texture = scene
        .renderer
        .render_offscreen_hdr(device, queue, width, height, &frame);
    let look = &project.look;
    let rgba = ring
        .convert_and_read(
            device,
            queue,
            texture,
            ConversionParams {
                tonemapper: look.tonemapper,
                peak_nits: look.peak_nits,
                contrast: look.contrast,
                vanilla: look.style == VisualStyle::Vanilla,
                ..Default::default()
            },
        )
        .context("Could not read the rendered frame")?;
    Ok((!cancelled()).then_some(StillImage {
        width,
        height,
        rgba,
        renderer,
    }))
}

/// Shrinks a size that is too large to show, keeping its shape.
fn limit((width, height): (u32, u32)) -> (u32, u32) {
    let side = width.max(height);
    if side <= MAX_SIDE {
        return (width.max(2), height.max(2));
    }
    let scale = f64::from(MAX_SIDE) / f64::from(side);
    let fit = |value: u32| ((f64::from(value) * scale) as u32 & !1).max(2);
    (fit(width), fit(height))
}

/// A frame being rendered in the background. Dropping it cancels the work.
pub struct StillJob {
    events: Receiver<StillEvent>,
    cancel: Arc<AtomicBool>,
}

impl StillJob {
    pub fn spawn(
        project: StageProject,
        assets: CachedAssets,
        skins: PlayerSkinBank,
        time: f64,
        size: Option<(u32, u32)>,
    ) -> Result<Self> {
        let (send, events) = unbounded();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        std::thread::Builder::new()
            .name("stage-still".into())
            .spawn(move || {
                let result = render_still(
                    &project,
                    assets,
                    skins,
                    time,
                    size,
                    || stop.load(Ordering::Relaxed),
                    |phase| {
                        let _ = send.send(StillEvent::Phase(phase));
                    },
                );
                let _ = send.send(StillEvent::Finished(result));
            })
            .context("Could not start rendering")?;
        Ok(Self { events, cancel })
    }

    pub fn poll(&self) -> Option<StillEvent> {
        match self.events.try_recv() {
            Ok(event) => Some(event),
            Err(crossbeam_channel::TryRecvError::Empty) => None,
            Err(crossbeam_channel::TryRecvError::Disconnected) => Some(StillEvent::Finished(Err(
                anyhow::anyhow!("The renderer stopped unexpectedly"),
            ))),
        }
    }
}

impl Drop for StillJob {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_exports_are_shown_smaller_with_the_same_shape() {
        assert_eq!(limit((1920, 1080)), (1920, 1080));
        assert_eq!(limit((16384, 8192)), (8192, 4096));
    }
}
