//! Backend-agnostic interface for full GPU path tracing (implemented by `stage-nvidia`
//! using OptiX 9.1 + CUDA 13.5 when compiled with `--features optix-cuda`).

use anyhow::Result;

use crate::entities::EntityVertex;
use crate::types::{AtlasUpload, ChunkMeshUpload};

/// Dynamic entity mesh + optional packed 64x64 RGBA8 player skin layers for path tracing.
#[derive(Debug, Clone, Copy)]
pub struct EntityUpload<'a> {
    pub vertices: &'a [EntityVertex],
    pub indices: &'a [u32],
    /// Optional concatenated 64x64 RGBA8 player skin slices (`skin_count * 64 * 64 * 4` bytes).
    /// When `None`, previously uploaded skins are retained by the backend.
    pub skin_atlas_rgba: Option<&'a [u8]>,
    pub skin_count: u32,
}

/// Per-frame path tracer sampling, bounce, and AI denoiser settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTracerConfig {
    /// Samples per pixel for this frame.
    pub spp: u32,
    /// Maximum ray bounce depth (diffuse / specular / transmission).
    pub max_bounces: u32,
    /// Run AI denoising on the linear HDR output.
    pub denoise: bool,
    /// Enable temporal accumulation across frames (requires valid `prev_view_proj`).
    pub temporal: bool,
    /// Trace at half resolution (width/2 x height/2) and AI-upscale 2x with OptiX.
    pub upscale_2x: bool,
    /// Flush temporal history (e.g. camera cut, resize, or first frame).
    pub reset_history: bool,
    /// Monotonic frame index used to seed deterministic RNG.
    pub frame_index: u32,
    /// Accumulate raw linear beauty samples into GPU FP32 `d_accum` buffer.
    pub accumulate: bool,
}

impl Default for PathTracerConfig {
    fn default() -> Self {
        Self {
            spp: 2,
            max_bounces: 4,
            denoise: true,
            temporal: true,
            upscale_2x: false,
            reset_history: false,
            frame_index: 0,
            accumulate: false,
        }
    }
}

/// Camera, sky, and grading uniforms forwarded to the path tracer each frame.
#[derive(Debug, Clone, Copy)]
pub struct PathTracerFrameParams {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub time_secs: f32,
    pub sun_dir: [f32; 3],
    pub sun_intensity: f32,
    pub sun_color: [f32; 3],
    pub weather_rain: f32,
    pub sky_zenith: [f32; 3],
    pub fog_density: f32,
    pub sky_horizon: [f32; 3],
    pub exposure_ev: f32,
    pub water_reflection: f32,
    pub water_caustics: f32,
    pub vanilla: bool,
    pub light_mix: [f32; 12],
}

/// Timing and resolution telemetry reported by a path-traced frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct PathTracerStats {
    /// Pure GPU path-tracing kernel time (ms).
    pub trace_ms: f32,
    /// Pure GPU AI denoiser / upscale time (ms).
    pub denoise_ms: f32,
    /// Total GPU + conversion + readback time (ms).
    pub total_ms: f32,
    /// Internal ray-traced width.
    pub render_width: u32,
    /// Internal ray-traced height.
    pub render_height: u32,
    /// Output HDR width.
    pub out_width: u32,
    /// Output HDR height.
    pub out_height: u32,
    /// Device VRAM used (bytes) if reported by the backend.
    pub vram_used_bytes: u64,
}

/// Pluggable GPU path tracer attached to `StageRenderer` at runtime.
pub trait PathTracerBackend: Send {
    fn name(&self) -> &str;

    fn upload_atlas(&mut self, atlas: &AtlasUpload) -> Result<()>;

    fn upsert_chunk(&mut self, upload: &ChunkMeshUpload) -> Result<()>;

    fn remove_chunk(&mut self, cx: i32, cz: i32);

    fn clear_chunks(&mut self);

    fn upload_entities(&mut self, _entities: &EntityUpload<'_>) -> Result<()> {
        Ok(())
    }

    fn clear_entities(&mut self) {}

    /// Renders a frame into `out_rgba16f` (`out_width * out_height * 4` IEEE 754 f16 bits).
    fn render_frame(
        &mut self,
        out_width: u32,
        out_height: u32,
        params: &PathTracerFrameParams,
        config: &PathTracerConfig,
        out_rgba16f: &mut [u16],
    ) -> Result<PathTracerStats>;
}
