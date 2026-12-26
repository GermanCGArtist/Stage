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
    pub prev_inv_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub prev_camera_pos: [f32; 3],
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
    pub sky: crate::sky::SkyRows,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub dof_enabled: bool,
    pub dof_f_stop: f32,
    pub dof_focal_distance: f32,
    pub dof_aperture_blades: u32,
    pub adaptive_sampling: bool,
    pub adaptive_threshold: f32,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub caustics_strength: f32,
    pub volumetric_fog_steps: u32,
    pub god_rays: f32,
    pub motion_blur_shutter: f32,
    pub weather_kind: u32,
    pub weather_intensity: f32,
    pub wetness: f32,
    pub puddle_coverage: f32,
    pub wave_height: f32,
    pub wave_choppiness: f32,
    pub wave_speed: f32,
    pub wind_strength: f32,
    pub wind_direction_deg: f32,
    pub wind_gustiness: f32,
}

impl Default for PathTracerFrameParams {
    fn default() -> Self {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            view_proj: identity,
            inv_view_proj: identity,
            prev_view_proj: identity,
            prev_inv_view_proj: identity,
            camera_pos: [0.0, 64.0, 0.0],
            prev_camera_pos: [0.0, 64.0, 0.0],
            time_secs: 0.0,
            sun_dir: [0.4, 0.8, 0.3],
            sun_intensity: 3.0,
            sun_color: [1.0, 0.96, 0.9],
            weather_rain: 0.0,
            sky_zenith: [0.16, 0.38, 0.82],
            fog_density: 0.002,
            sky_horizon: [0.68, 0.80, 0.96],
            exposure_ev: 0.0,
            water_reflection: 1.0,
            water_caustics: 0.75,
            vanilla: false,
            light_mix: [1.0; 12],
            sky: crate::sky::sky_frame(
                &stage_types::LookSettings::from_preset(
                    stage_types::LookPresetKind::CinematicVibrant,
                ),
                0.0,
            )
            .rows,
            cloud_coverage: 0.45,
            cloud_density: 0.65,
            dof_enabled: false,
            dof_f_stop: 2.8,
            dof_focal_distance: 18.0,
            dof_aperture_blades: 6,
            adaptive_sampling: true,
            adaptive_threshold: 0.015,
            bloom_intensity: 0.25,
            bloom_threshold: 1.2,
            caustics_strength: 0.75,
            volumetric_fog_steps: 6,
            god_rays: 0.0,
            motion_blur_shutter: 0.5,
            weather_kind: 0,
            weather_intensity: 0.0,
            wetness: 0.0,
            puddle_coverage: 0.35,
            wave_height: 0.35,
            wave_choppiness: 0.6,
            wave_speed: 1.0,
            wind_strength: 0.35,
            wind_direction_deg: 35.0,
            wind_gustiness: 0.4,
        }
    }
}

/// Timing and resolution telemetry reported by a path-traced frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct PathTracerStats {
    /// Host+GPU IAS build / dynamic entity slot update time (ms).
    pub ias_ms: f32,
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

/// GPU memory seen by a path tracer backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PtMemory {
    /// Terrain faces and their acceleration structures.
    pub geometry_bytes: u64,
    /// What the device can still allocate.
    pub free_bytes: u64,
}

/// Pluggable GPU path tracer attached to `StageRenderer` at runtime.
pub trait PathTracerBackend: Send {
    fn name(&self) -> &str;

    fn upload_atlas(&mut self, atlas: &AtlasUpload) -> Result<()>;

    fn upsert_chunk(&mut self, upload: &ChunkMeshUpload) -> Result<()>;

    fn remove_chunk(&mut self, cx: i32, cz: i32);

    fn clear_chunks(&mut self);

    /// Current GPU memory, or `None` if the backend cannot tell.
    fn memory(&mut self) -> Option<PtMemory> {
        None
    }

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
