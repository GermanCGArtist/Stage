#![allow(dead_code)]

#[cfg(feature = "optix-cuda")]
use std::ffi::c_void;

#[repr(C)]
pub struct StageNvContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct StageNvExternalTex {
    _private: [u8; 0],
}

#[repr(C)]
pub struct StageNvExternalFence {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageNvColorspaceParams {
    pub width: u32,
    pub height: u32,
    pub hdr_mode: u32,
    pub tonemapper_id: u32,
    pub peak_nits: f32,
    pub sdr_white_nits: f32,
    pub contrast: f32,
    pub vanilla: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageNvRayFrameParams {
    pub inv_view_proj: [f32; 16],
    pub camera_pos_time: [f32; 4],
    pub sun_dir_tod: [f32; 4],
    pub lens_style: [f32; 4],
    pub depth_width: u32,
    pub depth_height: u32,
    pub vis_width: u32,
    pub vis_height: u32,
}

#[cfg(feature = "optix-cuda")]
unsafe extern "C" {
    pub fn nv_context_create(
        adapter_luid: *const u8,
        optix_ptx: *const u8,
        optix_ptx_len: usize,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> *mut StageNvContext;

    pub fn nv_context_destroy(ctx: *mut StageNvContext);

    pub fn nv_import_dx12_texture(
        ctx: *mut StageNvContext,
        win32_handle: *mut c_void,
        allocation_size: u64,
        width: u32,
        height: u32,
        format: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> *mut StageNvExternalTex;

    pub fn nv_destroy_external_tex(tex: *mut StageNvExternalTex);

    pub fn nv_import_dx12_fence(
        ctx: *mut StageNvContext,
        win32_handle: *mut c_void,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> *mut StageNvExternalFence;

    pub fn nv_destroy_external_fence(fence: *mut StageNvExternalFence);

    pub fn nv_wait_fence(
        ctx: *mut StageNvContext,
        fence: *mut StageNvExternalFence,
        value: u64,
    ) -> i32;

    pub fn nv_signal_fence(
        ctx: *mut StageNvContext,
        fence: *mut StageNvExternalFence,
        value: u64,
    ) -> i32;

    pub fn nv_ray_scene_upsert_chunk(
        ctx: *mut StageNvContext,
        cx: i32,
        cz: i32,
        vertices: *const c_void,
        vertex_count: u32,
        vertex_stride: u32,
        indices: *const u32,
        index_count: u32,
        out_build_ms: *mut f64,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_ray_scene_remove_chunk(ctx: *mut StageNvContext, cx: i32, cz: i32);

    pub fn nv_ray_scene_build_ias(
        ctx: *mut StageNvContext,
        out_build_ms: *mut f64,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_trace_lighting(
        ctx: *mut StageNvContext,
        depth_tex: *const StageNvExternalTex,
        vis_tex: *const StageNvExternalTex,
        params: *const StageNvRayFrameParams,
        out_gpu_ms: *mut f32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_colorspace_configure(
        ctx: *mut StageNvContext,
        width: u32,
        height: u32,
        format: u32,
        frame_bytes: usize,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_colorspace_convert_async(
        ctx: *mut StageNvContext,
        hdr_tex: *const StageNvExternalTex,
        params: *const StageNvColorspaceParams,
        format: u32,
        slot: u32,
        out_kernel_ms: *mut f32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_colorspace_wait_slot(
        ctx: *mut StageNvContext,
        slot: u32,
        out_ptr: *mut *const u8,
        out_len: *mut usize,
        out_total_ms: *mut f32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_colorspace_convert_rgba16f_host(
        ctx: *mut StageNvContext,
        rgba16f_pixels: *const u16,
        params: *const StageNvColorspaceParams,
        format: u32,
        out_bytes: *mut u8,
        out_len: usize,
        out_kernel_ms: *mut f32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_trace_lighting_depth_host(
        ctx: *mut StageNvContext,
        depth_r32f: *const f32,
        params: *const StageNvRayFrameParams,
        iterations: u32,
        out_mean_gpu_ms: *mut f32,
        out_p95_gpu_ms: *mut f32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_pt_create(
        pt_ptx: *const u8,
        pt_ptx_len: usize,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> *mut StageNvPtContext;

    pub fn nv_pt_destroy(ctx: *mut StageNvPtContext);

    pub fn nv_pt_upload_atlas(
        ctx: *mut StageNvPtContext,
        rgba8: *const u8,
        normal_rgba8: *const u8,
        specular_rgba8: *const u8,
        width: u32,
        height: u32,
        tile_size: f32,
        tile_stride: f32,
        cols: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_pt_upload_entities(
        ctx: *mut StageNvPtContext,
        verts: *const c_void,
        vcount: u32,
        inds: *const u32,
        icount: u32,
        skin_rgba8: *const u8,
        skin_count: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_pt_clear_entities(ctx: *mut StageNvPtContext);

    #[allow(clippy::too_many_arguments)]
    pub fn nv_pt_upsert_chunk(
        ctx: *mut StageNvPtContext,
        cx: i32,
        cz: i32,
        opaque_verts: *const c_void,
        opaque_vcount: u32,
        opaque_inds: *const u32,
        opaque_icount: u32,
        cutout_verts: *const c_void,
        cutout_vcount: u32,
        cutout_inds: *const u32,
        cutout_icount: u32,
        trans_verts: *const c_void,
        trans_vcount: u32,
        trans_inds: *const u32,
        trans_icount: u32,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;

    pub fn nv_pt_remove_chunk(ctx: *mut StageNvPtContext, cx: i32, cz: i32);

    pub fn nv_pt_clear_chunks(ctx: *mut StageNvPtContext);

    pub fn nv_pt_build_ias(ctx: *mut StageNvPtContext, err_buf: *mut u8, err_cap: usize) -> i32;

    pub fn nv_pt_render(
        ctx: *mut StageNvPtContext,
        frame: *const StageNvPtFrameParams,
        cfg: *const StageNvPtConfig,
        out_rgba16f: *mut u16,
        out_rgba16f_len: usize,
        out_stats: *mut StageNvPtStats,
        err_buf: *mut u8,
        err_cap: usize,
    ) -> i32;
}

#[repr(C)]
pub struct StageNvPtContext {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageNvPtFrameParams {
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
    pub sky: [[f32; 4]; stage_render::sky::SKY_ROWS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StageNvPtConfig {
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
pub struct StageNvPtStats {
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
