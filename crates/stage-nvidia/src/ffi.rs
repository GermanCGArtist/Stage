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
}
