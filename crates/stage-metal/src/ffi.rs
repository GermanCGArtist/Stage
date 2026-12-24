//! Raw FFI declarations matching `native/metal_pt_bridge.h`.

#[repr(C)]
pub struct StageMetalPtContext {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageMetalPtFrameParams {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub prev_view_proj: [f32; 16],
    pub prev_inv_view_proj: [f32; 16],
    pub camera_pos: [f32; 3],
    pub time_secs: f32,
    pub prev_camera_pos: [f32; 3],
    pub sun_intensity: f32,
    pub sun_dir: [f32; 3],
    pub weather_rain: f32,
    pub sun_color: [f32; 3],
    pub fog_density: f32,
    pub sky_zenith: [f32; 3],
    pub exposure_ev: f32,
    pub sky_horizon: [f32; 3],
    pub water_reflection: f32,
    pub water_caustics: f32,
    pub vanilla: u32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub dof_enabled: u32,
    pub dof_f_stop: f32,
    pub dof_focal_distance: f32,
    pub dof_aperture_blades: u32,
    pub adaptive_sampling: u32,
    pub adaptive_threshold: f32,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub caustics_strength: f32,
    pub volumetric_fog_steps: u32,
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
    pub pad0: u32,
    pub light_mix: [f32; 12],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageMetalPtConfig {
    pub out_width: u32,
    pub out_height: u32,
    pub spp: u32,
    pub max_bounces: u32,
    pub denoise: u32,
    pub temporal: u32,
    pub upscale_2x: u32,
    pub reset_history: u32,
    pub frame_index: u32,
    pub accumulate: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StageMetalPtStats {
    pub ias_ms: f32,
    pub trace_ms: f32,
    pub denoise_ms: f32,
    pub total_ms: f32,
    pub render_width: u32,
    pub render_height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub vram_used_bytes: u64,
}

#[cfg(all(target_os = "macos", feature = "metal-pt"))]
unsafe extern "C" {
    pub fn metal_pt_create(
        metallib_bytes: *const u8,
        metallib_len: usize,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> *mut StageMetalPtContext;

    pub fn metal_pt_destroy(ctx: *mut StageMetalPtContext);

    pub fn metal_pt_has_mfx_denoiser(ctx: *const StageMetalPtContext) -> i32;

    pub fn metal_pt_device_name(
        ctx: *const StageMetalPtContext,
        out_buf: *mut u8,
        out_cap: usize,
    ) -> i32;

    pub fn metal_pt_upload_atlas(
        ctx: *mut StageMetalPtContext,
        albedo_rgba: *const u8,
        normal_rgba: *const u8,
        specular_rgba: *const u8,
        width: u32,
        height: u32,
        tile_size: f32,
        tile_stride: f32,
        cols: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn metal_pt_upload_entities(
        ctx: *mut StageMetalPtContext,
        verts: *const core::ffi::c_void,
        vcount: u32,
        inds: *const u32,
        icount: u32,
        skin_atlas_rgba: *const u8,
        skin_count: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn metal_pt_clear_entities(ctx: *mut StageMetalPtContext);

    pub fn metal_pt_upsert_chunk(
        ctx: *mut StageMetalPtContext,
        cx: i32,
        cz: i32,
        opaque_verts: *const core::ffi::c_void,
        opaque_vcount: u32,
        opaque_inds: *const u32,
        opaque_icount: u32,
        cutout_verts: *const core::ffi::c_void,
        cutout_vcount: u32,
        cutout_inds: *const u32,
        cutout_icount: u32,
        trans_verts: *const core::ffi::c_void,
        trans_vcount: u32,
        trans_inds: *const u32,
        trans_icount: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn metal_pt_remove_chunk(ctx: *mut StageMetalPtContext, cx: i32, cz: i32);

    pub fn metal_pt_clear_chunks(ctx: *mut StageMetalPtContext);

    pub fn metal_pt_build_ias(
        ctx: *mut StageMetalPtContext,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn metal_pt_render(
        ctx: *mut StageMetalPtContext,
        frame: *const StageMetalPtFrameParams,
        cfg: *const StageMetalPtConfig,
        out_rgba16f: *mut u16,
        out_rgba16f_len: usize,
        out_stats: *mut StageMetalPtStats,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;
}
