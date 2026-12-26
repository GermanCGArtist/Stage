#pragma once

#include "pt/pt_types.h"

// Shared ABI between path_tracer.cu (PTX) and path_tracer_bridge.cpp (host).

struct PtEmissiveTri {
    float v0[3];
    float v1[3];
    float v2[3];
    float emission[3]; // linear RGB radiance * weight
    float area;
    float normal[3];
    float power;       // area * luminance(emission) for CDF importance sampling
    uint32_t light_source;
};

struct PtHitGroupData {
    const PtFace* faces;     // terrain layers
    const uint32_t* indices; // entities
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
    PT_FRAME_FIELDS
};
