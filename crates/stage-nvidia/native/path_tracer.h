#pragma once

#include <stdint.h>

// Shared ABI between path_tracer.cu (PTX) and path_tracer_bridge.cpp (host).

struct PtTerrainVertex {
    float pos[3];
    uint32_t normal_ao_light;
    float uv_tile[3];
    uint32_t tint_emissive;
};

// Matches stage_render::entities::EntityVertex (60 bytes).
struct PtEntityVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float color[4];
    uint32_t skin_layer;
    float light[2]; // only for the raster renderer
};

struct PtEmissiveTri {
    float v0[3];
    float v1[3];
    float v2[3];
    float emission[3]; // linear RGB radiance * weight
    float area;
    float normal[3];
    float power;       // area * luminance(emission) for CDF importance sampling
};

struct PtHitGroupData {
    const PtTerrainVertex* vertices;
    const uint32_t* indices;
    const PtEntityVertex* entity_verts;
    uint32_t layer; // 0 = opaque, 1 = cutout, 2 = translucent, 3 = entity
    uint32_t pad;
};

struct PtLaunchParams {
    OptixTraversableHandle scene;
    float4* beauty_out;     // render_w * render_h
    float4* albedo_out;     // render_w * render_h (first-hit diffuse albedo)
    float4* normal_out;     // render_w * render_h (first-hit world-space normal)
    float2* flow_out;       // render_w * render_h (screen-space motion vectors, curr - prev px)
    float4* accum_var;      // render_w * render_h (x=mean_lum, y=m2, z=count, w=converged)

    // Texture atlas (RGBA8 normalized, crisp point/linear lookup via manual UV wrap)
    const uchar4* atlas_rgba;
    cudaTextureObject_t atlas_normal_tex;
    cudaTextureObject_t atlas_specular_tex;
    uint32_t has_normal_atlas;
    uint32_t has_specular_atlas;
    uint32_t atlas_width;
    uint32_t atlas_height;
    float tile_size;
    float tile_stride;
    uint32_t atlas_cols;
    uint32_t pad0;

    // Dynamic entity player skin slices (64x64 RGBA8 concatenated)
    const uchar4* entity_skins_rgba;
    uint32_t entity_skin_count;
    uint32_t pad_ent;

    // Emissive triangle list + power CDF for Next Event Estimation
    const PtEmissiveTri* emissives;
    const float* emissive_cdf;
    uint32_t emissive_count;
    float emissive_total_power;

    // Camera matrices (column-major, matching glam::Mat4)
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

    // Rows of stage_render::sky, four values each
    float sky[80];

    // Sampling & denoiser dimensions
    uint32_t render_width;
    uint32_t render_height;
    uint32_t spp;
    uint32_t max_bounces;
    uint32_t frame_index;
    uint32_t reset_history;
};

// Material flag bits matching stage_render::types
static constexpr uint32_t PT_MAT_WATER   = 1u << 0;
static constexpr uint32_t PT_MAT_FOLIAGE = 1u << 1;
static constexpr uint32_t PT_MAT_LOD     = 1u << 2;
static constexpr uint32_t PT_MAT_GLASS   = 1u << 3;
