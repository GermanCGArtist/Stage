#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define PT_STRUCT_ASSERT(cond, msg) static_assert(cond, msg)
#else
#include <stdint.h>
#define PT_STRUCT_ASSERT(cond, msg) static_assert(cond, msg)
#endif

// Shared C++ / MSL ABI for Stage's Metal path tracer.
// Keep every struct strictly scalar / fixed-array aligned so host and MSL match byte-for-byte.

struct PtTerrainVertex {
    float pos[3];
    uint32_t normal_ao_light;
    float uv_tile[3];
    uint32_t tint_emissive;
};
PT_STRUCT_ASSERT(sizeof(PtTerrainVertex) == 32, "PtTerrainVertex must be 32 bytes");

struct PtEntityVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float color[4];
    uint32_t skin_layer;
};
PT_STRUCT_ASSERT(sizeof(PtEntityVertex) == 52, "PtEntityVertex must be 52 bytes");

struct PtEmissiveTri {
    float v0[3];
    float area;
    float v1[3];
    float power;
    float v2[3];
    float pad0;
    float normal[3];
    float pad1;
    float emission[3];
    float pad2;
};
PT_STRUCT_ASSERT(sizeof(PtEmissiveTri) == 80, "PtEmissiveTri must be 80 bytes");

// Per-instance geometry table entry indexed by Metal's instance_id inside inline ray queries.
struct PtInstanceData {
    uint64_t vertices_addr; // const device PtTerrainVertex* or const device PtEntityVertex*
    uint64_t indices_addr;  // const device uint32_t*
    uint32_t layer;         // 0=opaque, 1=cutout, 2=translucent, 3=entity
    uint32_t pad;
};
PT_STRUCT_ASSERT(sizeof(PtInstanceData) == 24, "PtInstanceData must be 24 bytes");

// Launch parameters uploaded once per frame in a shared constant buffer.
struct PtLaunchParams {
    // Texture atlas metadata
    uint32_t has_normal_atlas;
    uint32_t has_specular_atlas;
    uint32_t atlas_width;
    uint32_t atlas_height;
    float tile_size;
    float tile_stride;
    uint32_t atlas_cols;
    uint32_t entity_skin_count;

    // Emissive triangle list metadata
    uint32_t emissive_count;
    float emissive_total_power;
    uint32_t pad_em0;
    uint32_t pad_em1;

    // Camera matrices (column-major, matching glam::Mat4)
    float view_proj[16];
    float inv_view_proj[16];
    float prev_view_proj[16];
    float prev_inv_view_proj[16];

    float camera_pos[3];
    float time_secs;
    float prev_camera_pos[3];
    float sun_intensity;

    // Sky / Sun / Weather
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

    // Clouds / Volumetric Fog / Caustics
    float cloud_coverage;
    float cloud_density;
    float caustics_strength;
    uint32_t volumetric_fog_steps;

    // DoF / Motion Blur / Adaptive Sampling
    uint32_t dof_enabled;
    float dof_f_stop;
    float dof_focal_distance;
    uint32_t dof_aperture_blades;
    uint32_t adaptive_sampling;
    float adaptive_threshold;
    float motion_blur_shutter;
    uint32_t accum_samples;

    // Weather / Waves / Wind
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

    // Light mixer multipliers
    float light_mix[12];

    // Sampling & dimensions
    uint32_t render_width;
    uint32_t render_height;
    uint32_t spp;
    uint32_t max_bounces;
    uint32_t frame_index;
    uint32_t reset_history;
    uint32_t write_mfx_guides;
    uint32_t pad_end;
};

struct PtPostParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t prev_samples;
    uint32_t added_samples;
    uint32_t reset;
    uint32_t dir_x;
    int32_t dir_y;
    float threshold;
    float intensity;
    uint32_t pad;
};

// Material flag bits matching stage_render::types
#define PT_MAT_WATER   (1u << 0)
#define PT_MAT_FOLIAGE (1u << 1)
#define PT_MAT_LOD     (1u << 2)
#define PT_MAT_GLASS   (1u << 3)
