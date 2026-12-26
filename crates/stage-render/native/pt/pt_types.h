// Vertex layouts, material flags and per-frame settings shared by every path
// tracing backend and its host code. Scalars and fixed arrays only, so C++,
// CUDA and Metal agree on every byte.
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <stdint.h>
#endif

// A decoded corner of a PtFace. Matches stage_render::types::TerrainVertex.
struct PtTerrainVertex {
    float pos[3];
    uint32_t normal_ao_light;
    float uv_tile[3];
    uint32_t tint_emissive;
};
static_assert(sizeof(PtTerrainVertex) == 32, "PtTerrainVertex must be 32 bytes");

// One terrain quad. Matches stage_render::pt_faces::PtFace, which documents it.
// The uint16_t fields hold half floats.
struct PtFace {
    float origin[3];
    uint16_t edge_a[3];
    uint16_t edge_b[3];
    uint16_t uv[2];
    uint16_t uv_a[2];
    uint16_t uv_b[2];
    uint32_t tint_emissive;
    uint32_t material;
    uint32_t emitter;
};
static_assert(sizeof(PtFace) == 48, "PtFace must be 48 bytes");

#ifndef __METAL_VERSION__
// One layer of a chunk upload. Matches stage_render::pt_faces::PtFaceMeshView.
struct PtFaceMeshView {
    const PtFace* faces;
    const float (*positions)[3]; // 4 per face, only needed to build the BVH
    const uint32_t* indices;     // 6 per face, only needed to build the BVH
    uint32_t face_count;
    uint32_t pad;
};
#endif

// Matches stage_render::entities::EntityVertex.
struct PtEntityVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float color[4];
    uint32_t skin_layer;
    float light[2]; // only for the raster renderer
};
static_assert(sizeof(PtEntityVertex) == 60, "PtEntityVertex must be 60 bytes");

// Material flag bits matching stage_render::types.
#define PT_MAT_WATER   (1u << 0)
#define PT_MAT_FOLIAGE (1u << 1)
#define PT_MAT_LOD     (1u << 2)
#define PT_MAT_GLASS   (1u << 3)

// Launch parameters every backend passes to the core. Each backend's
// PtLaunchParams embeds this block, so a new setting is added once.
#define PT_FRAME_FIELDS \
    float inv_view_proj[16]; \
    float prev_view_proj[16]; \
    float prev_inv_view_proj[16]; \
    float camera_pos[3]; \
    float time_secs; \
    float prev_camera_pos[3]; \
    float sun_intensity; \
    float sun_dir[3]; \
    float weather_rain; \
    float sun_color[3]; \
    float fog_density; \
    float sky_zenith[3]; \
    float exposure_ev; \
    float sky_horizon[3]; \
    float water_reflection; \
    float water_caustics; \
    uint32_t vanilla; \
    float cloud_coverage; \
    float cloud_density; \
    float caustics_strength; \
    uint32_t volumetric_fog_steps; \
    float god_rays; \
    uint32_t dof_enabled; \
    float dof_f_stop; \
    float dof_focal_distance; \
    uint32_t dof_aperture_blades; \
    uint32_t adaptive_sampling; \
    float adaptive_threshold; \
    float motion_blur_shutter; \
    uint32_t accum_samples; \
    uint32_t weather_kind; \
    float weather_intensity; \
    float wetness; \
    float puddle_coverage; \
    float wave_height; \
    float wave_choppiness; \
    float wave_speed; \
    float wind_strength; \
    float wind_direction_deg; \
    float wind_gustiness; \
    float light_mix[12]; \
    float sky[80]; /* rows of stage_render::sky, four values each */ \
    uint32_t render_width; \
    uint32_t render_height; \
    uint32_t spp; \
    uint32_t max_bounces; \
    uint32_t frame_index; \
    uint32_t reset_history;
