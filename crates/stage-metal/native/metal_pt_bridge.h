#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StageMetalPtContext StageMetalPtContext;

typedef struct StageMetalPtFrameParams {
    float view_proj[16];
    float inv_view_proj[16];
    float prev_view_proj[16];
    float prev_inv_view_proj[16];
    float camera_pos[3];
    float time_secs;
    float prev_camera_pos[3];
    float sun_intensity;
    float sun_dir[3];
    float weather_rain;
    float sun_color[3];
    float fog_density;
    float sky_zenith[3];
    float exposure_ev;
    float sky_horizon[3];
    float water_reflection;
    float water_caustics;
    uint32_t vanilla;
    float cloud_coverage;
    float cloud_density;
    uint32_t dof_enabled;
    float dof_f_stop;
    float dof_focal_distance;
    uint32_t dof_aperture_blades;
    uint32_t adaptive_sampling;
    float adaptive_threshold;
    float bloom_intensity;
    float bloom_threshold;
    float caustics_strength;
    uint32_t volumetric_fog_steps;
    float motion_blur_shutter;
    uint32_t weather_kind;
    float weather_intensity;
    float wetness;
    float puddle_coverage;
    float wave_height;
    float wave_choppiness;
    float wave_speed;
    float wind_strength;
    float wind_direction_deg;
    float wind_gustiness;
    uint32_t pad0;
    float light_mix[12];
} StageMetalPtFrameParams;

typedef struct StageMetalPtConfig {
    uint32_t out_width;
    uint32_t out_height;
    uint32_t spp;
    uint32_t max_bounces;
    uint32_t denoise;
    uint32_t temporal;
    uint32_t upscale_2x;
    uint32_t reset_history;
    uint32_t frame_index;
    uint32_t accumulate;
} StageMetalPtConfig;

typedef struct StageMetalPtStats {
    float ias_ms;
    float trace_ms;
    float denoise_ms;
    float total_ms;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t out_width;
    uint32_t out_height;
    uint64_t vram_used_bytes;
} StageMetalPtStats;

StageMetalPtContext* metal_pt_create(
    const uint8_t* metallib_bytes,
    size_t metallib_len,
    char* err_buf,
    size_t err_cap);

void metal_pt_destroy(StageMetalPtContext* ctx);

int32_t metal_pt_has_mfx_denoiser(const StageMetalPtContext* ctx);

int32_t metal_pt_device_name(
    const StageMetalPtContext* ctx,
    char* out_buf,
    size_t out_cap);

int32_t metal_pt_upload_atlas(
    StageMetalPtContext* ctx,
    const uint8_t* albedo_rgba,
    const uint8_t* normal_rgba,
    const uint8_t* specular_rgba,
    uint32_t width,
    uint32_t height,
    float tile_size,
    float tile_stride,
    uint32_t cols,
    char* err_buf,
    size_t err_cap);

int32_t metal_pt_upload_entities(
    StageMetalPtContext* ctx,
    const void* verts,
    uint32_t vcount,
    const uint32_t* inds,
    uint32_t icount,
    const uint8_t* skin_atlas_rgba,
    uint32_t skin_count,
    char* err_buf,
    size_t err_cap);

void metal_pt_clear_entities(StageMetalPtContext* ctx);

int32_t metal_pt_upsert_chunk(
    StageMetalPtContext* ctx,
    int32_t cx,
    int32_t cz,
    const void* opaque_verts, uint32_t opaque_vcount, const uint32_t* opaque_inds, uint32_t opaque_icount,
    const void* cutout_verts, uint32_t cutout_vcount, const uint32_t* cutout_inds, uint32_t cutout_icount,
    const void* trans_verts,  uint32_t trans_vcount,  const uint32_t* trans_inds,  uint32_t trans_icount,
    char* err_buf,
    size_t err_cap);

void metal_pt_remove_chunk(StageMetalPtContext* ctx, int32_t cx, int32_t cz);

void metal_pt_clear_chunks(StageMetalPtContext* ctx);

int32_t metal_pt_build_ias(
    StageMetalPtContext* ctx,
    char* err_buf,
    size_t err_cap);

int32_t metal_pt_render(
    StageMetalPtContext* ctx,
    const StageMetalPtFrameParams* frame,
    const StageMetalPtConfig* cfg,
    uint16_t* out_rgba16f,
    size_t out_rgba16f_len,
    StageMetalPtStats* out_stats,
    char* err_buf,
    size_t err_cap);

#ifdef __cplusplus
}
#endif
