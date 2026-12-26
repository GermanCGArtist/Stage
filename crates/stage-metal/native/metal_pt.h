#pragma once

#include "pt/pt_types.h"

#define PT_STRUCT_ASSERT(cond, msg) static_assert(cond, msg)

// Shared C++ / MSL ABI for Stage's Metal path tracer.
// Keep every struct strictly scalar / fixed-array aligned so host and MSL match byte-for-byte.

struct PtEmissiveTri {
    float v0[3];
    float area;
    float v1[3];
    float power;
    float v2[3];
    uint32_t light_source;
    float normal[3];
    float pad1;
    float emission[3];
    float pad2;
};
PT_STRUCT_ASSERT(sizeof(PtEmissiveTri) == 80, "PtEmissiveTri must be 80 bytes");

// Per-instance geometry table entry indexed by Metal's instance_id inside inline ray queries.
struct PtInstanceData {
    uint64_t geometry_addr; // const device PtFace* or const device PtEntityVertex*
    uint64_t indices_addr;  // const device uint32_t*, entities only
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
    PT_FRAME_FIELDS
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
