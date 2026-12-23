#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StageNvContext StageNvContext;
typedef struct StageNvExternalTex StageNvExternalTex;
typedef struct StageNvExternalFence StageNvExternalFence;

/// Mirrors `ColorspaceUniforms` in `crates/stage-encode/src/colorspace.wgsl`.
typedef struct StageNvColorspaceParams {
    uint32_t width;
    uint32_t height;
    uint32_t hdr_mode;      // 0 = SDR Rec.709, 1 = HDR10 PQ, 2 = HLG
    uint32_t tonemapper_id; // 0 = AgX, 1 = ACES, 2 = Khronos Neutral, 3 = Reinhard
    float peak_nits;
    float sdr_white_nits;
    float contrast;
    uint32_t vanilla;
} StageNvColorspaceParams;

/// Subset of `FrameUniforms` needed by `ray_lighting.cu`.
typedef struct StageNvRayFrameParams {
    float inv_view_proj[16];
    float camera_pos_time[4];
    float sun_dir_tod[4];
    float lens_style[4];
    uint32_t depth_width;
    uint32_t depth_height;
    uint32_t vis_width;
    uint32_t vis_height;
} StageNvRayFrameParams;

/// Initializes CUDA + OptiX on the device matching the given DX12 adapter LUID.
/// Returns NULL and writes a message into `err_buf` on failure.
StageNvContext* nv_context_create(
    const uint8_t adapter_luid[8],
    const char* optix_ptx,
    size_t optix_ptx_len,
    char* err_buf,
    size_t err_cap);

void nv_context_destroy(StageNvContext* ctx);

/// Imports a DX12 shared texture handle (`D3D12_HEAP_FLAG_SHARED` / `CreateSharedHandle`)
/// as a CUDA mipmapped array for surface read/write without CPU round-trips.
/// `format`: 0 = R32_FLOAT (depth), 1 = R16G16B16A16_FLOAT (HDR / visibility).
StageNvExternalTex* nv_import_dx12_texture(
    StageNvContext* ctx,
    void* win32_handle,
    uint64_t allocation_size,
    uint32_t width,
    uint32_t height,
    uint32_t format,
    char* err_buf,
    size_t err_cap);

void nv_destroy_external_tex(StageNvExternalTex* tex);

/// Imports a DX12 shared fence handle as a CUDA external semaphore.
StageNvExternalFence* nv_import_dx12_fence(
    StageNvContext* ctx,
    void* win32_handle,
    char* err_buf,
    size_t err_cap);

void nv_destroy_external_fence(StageNvExternalFence* fence);

int32_t nv_wait_fence(StageNvContext* ctx, StageNvExternalFence* fence, uint64_t value);
int32_t nv_signal_fence(StageNvContext* ctx, StageNvExternalFence* fence, uint64_t value);

/// Builds or replaces an OptiX GAS for a chunk's opaque triangle mesh.
/// `vertices` must have stride `vertex_stride` bytes with float3 position at offset 0.
int32_t nv_ray_scene_upsert_chunk(
    StageNvContext* ctx,
    int32_t cx,
    int32_t cz,
    const void* vertices,
    uint32_t vertex_count,
    uint32_t vertex_stride,
    const uint32_t* indices,
    uint32_t index_count,
    double* out_build_ms,
    char* err_buf,
    size_t err_cap);

void nv_ray_scene_remove_chunk(StageNvContext* ctx, int32_t cx, int32_t cz);

/// Rebuilds the top-level OptiX IAS from all uploaded chunks.
int32_t nv_ray_scene_build_ias(
    StageNvContext* ctx,
    double* out_build_ms,
    char* err_buf,
    size_t err_cap);

/// Launches the OptiX ray-lighting pass on shared DX12 depth -> shared visibility surface.
int32_t nv_trace_lighting(
    StageNvContext* ctx,
    const StageNvExternalTex* depth_tex,
    const StageNvExternalTex* vis_tex,
    const StageNvRayFrameParams* params,
    float* out_gpu_ms,
    char* err_buf,
    size_t err_cap);

/// Allocates/resizes the double-buffered pinned host readback ring for CUDA colorspace output.
int32_t nv_colorspace_configure(
    StageNvContext* ctx,
    uint32_t width,
    uint32_t height,
    uint32_t format, // 0 = rgba8, 1 = yuv420p10le, 2 = p010le, 3 = rgba64le
    size_t frame_bytes,
    char* err_buf,
    size_t err_cap);

/// Runs the CUDA colorspace kernel on a shared HDR Rgba16Float texture and queues an async
/// copy into pinned host buffer `slot` (0 or 1).
int32_t nv_colorspace_convert_async(
    StageNvContext* ctx,
    const StageNvExternalTex* hdr_tex,
    const StageNvColorspaceParams* params,
    uint32_t format,
    uint32_t slot,
    float* out_kernel_ms,
    char* err_buf,
    size_t err_cap);

/// Waits for `slot` async copy to finish and returns a pointer to the pinned host bytes.
int32_t nv_colorspace_wait_slot(
    StageNvContext* ctx,
    uint32_t slot,
    const uint8_t** out_ptr,
    size_t* out_len,
    float* out_total_ms,
    char* err_buf,
    size_t err_cap);

/// CPU-free fallback entry point for unit-testing colorspace kernels with device-uploaded HDR data.
int32_t nv_colorspace_convert_rgba16f_host(
    StageNvContext* ctx,
    const uint16_t* rgba16f_pixels,
    const StageNvColorspaceParams* params,
    uint32_t format,
    uint8_t* out_bytes,
    size_t out_len,
    float* out_kernel_ms,
    char* err_buf,
    size_t err_cap);

/// Runs the OptiX ray-lighting pass on host-uploaded 4K depth (R32_FLOAT) into a CUDA surface,
/// measuring pure GPU OptiX kernel time via CUDA events.
int32_t nv_trace_lighting_depth_host(
    StageNvContext* ctx,
    const float* depth_r32f,
    const StageNvRayFrameParams* params,
    uint32_t iterations,
    float* out_mean_gpu_ms,
    float* out_p95_gpu_ms,
    char* err_buf,
    size_t err_cap);

#ifdef __cplusplus
}
#endif
