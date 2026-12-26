// Metal layer of the path tracer: inline ray queries and MetalFX guides.
// Sampling, materials, sky and the bounce loop are in stage-render/native/pt/pt_core.h.
#include <metal_stdlib>
#include <metal_raytracing>
#include "metal_pt.h"

using namespace metal;
using namespace metal::raytracing;

#define PT_FN inline
#define PT_CONST constant
#define PT_OUT(T) thread T&
#define PT_LOCAL_REF(T) const thread T&
#define PT_GLOBAL device
#define PT_CONSTANT constant
#define PT_PARAMS constant PtLaunchParams&
#define PT_SCENE_PARAMS \
    instance_acceleration_structure scene, \
    const device PtInstanceData* instances, \
    const device uchar4* atlas_rgba, \
    const device uchar4* entity_skins, \
    const device PtEmissiveTri* emissives, \
    const device float* emissive_cdf, \
    const device float4* accum_var, \
    texture2d<float, access::read> atlas_normal_tex, \
    texture2d<float, access::read> atlas_specular_tex, \
    constant PtLaunchParams& p
#define PT_SCENE_ARGS \
    scene, instances, atlas_rgba, entity_skins, emissives, emissive_cdf, accum_var, \
    atlas_normal_tex, atlas_specular_tex, p
#define PT_ATLAS_RGBA atlas_rgba
#define PT_SKINS_RGBA entity_skins
#define PT_EMISSIVES emissives
#define PT_EMISSIVE_CDF emissive_cdf
#define PT_ACCUM_VAR accum_var
#define PT_FETCH_NORMAL(px) pt_fetch_texel(atlas_normal_tex, px, p)
#define PT_FETCH_SPECULAR(px) pt_fetch_texel(atlas_specular_tex, px, p)
#define PT_FLOAT_AS_INT(x) as_type<int>(x)
#define PT_INT_AS_FLOAT(x) as_type<float>(x)
#define PT_HALF(x) float(as_type<half>(ushort(x)))

// Metal spells the C math names without a suffix. The sky has its own functions with these names.
#define sinf(x) metal::sin(x)
#define cosf(x) metal::cos(x)
#define sqrtf(x) metal::sqrt(x)
#define expf(x) metal::exp(x)
#define floorf(x) metal::floor(x)
#define fabsf(x) metal::fabs(x)
#define rsqrtf(x) metal::rsqrt(x)
#define acosf(x) metal::acos(x)
#define atan2f(y, x) metal::atan2(y, x)
#define powf(x, y) metal::pow(x, y)
#define fminf(x, y) metal::min(x, y)
#define fmaxf(x, y) metal::max(x, y)
#define clampf(x, lo, hi) clamp(x, lo, hi)
#define clamp3(v, lo, hi) clamp(v, lo, hi)
#define lerp3(a, b, t) mix(a, b, t)
#define dot3(a, b) dot(a, b)
#define cross3(a, b) cross(a, b)
#define reflect3(i, n) reflect(i, n)
#define f2 float2
#define f3 float3
#define f4 float4

inline float4 pt_fetch_texel(texture2d<float, access::read> tex, float2 px, constant PtLaunchParams& p) {
    uint ix = uint(clamp(int(px.x), 0, int(p.atlas_width) - 1));
    uint iy = uint(clamp(int(px.y), 0, int(p.atlas_height) - 1));
    return tex.read(uint2(ix, iy));
}

#include "pt/pt_core.h"

inline PtTerrainVertex load_terrain_vertex(PtInstanceData data, uint32_t prim, uint32_t corner) {
    const PtFace face = reinterpret_cast<const device PtFace*>(data.geometry_addr)[prim >> 1];
    return pt_face_vertex(face, prim, corner);
}

inline PtEntityVertex load_entity_vertex(PtInstanceData data, uint32_t prim, uint32_t corner) {
    const device uint32_t* indices = reinterpret_cast<const device uint32_t*>(data.indices_addr);
    return reinterpret_cast<const device PtEntityVertex*>(data.geometry_addr)[indices[prim * 3u + corner]];
}

// Alpha test for a candidate hit. Only cutout terrain and entities have holes.
inline bool is_hole(PT_SCENE_PARAMS, PtInstanceData data, uint32_t prim, float2 bary) {
    if (data.layer == 1u) {
        const PtTerrainVertex v0 = load_terrain_vertex(data, prim, 0u);
        const PtTerrainVertex v1 = load_terrain_vertex(data, prim, 1u);
        const PtTerrainVertex v2 = load_terrain_vertex(data, prim, 2u);
        return pt_terrain_hole(PT_SCENE_ARGS, v0, v1, v2, bary);
    }
    if (data.layer == 3u) {
        const PtEntityVertex v0 = load_entity_vertex(data, prim, 0u);
        const PtEntityVertex v1 = load_entity_vertex(data, prim, 1u);
        const PtEntityVertex v2 = load_entity_vertex(data, prim, 2u);
        return pt_entity_hole(PT_SCENE_ARGS, v0, v1, v2, bary);
    }
    return false;
}

inline float3 trace_shadow_transmittance(PT_SCENE_PARAMS, float3 origin, float3 dir, float tmax) {
    ray r;
    r.origin = origin;
    r.direction = dir;
    r.min_distance = 1e-4f;
    r.max_distance = max(tmax, 1e-3f);

    float3 transmittance = float3(1.0f);
    intersection_params ip;
    ip.accept_any_intersection(true);
    ip.assume_geometry_type(geometry_type::triangle);

    intersection_query<instancing, triangle_data> q;
    q.reset(r, scene, 0xff, ip);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        const PtInstanceData data = instances[q.get_candidate_instance_id()];
        const uint32_t prim = q.get_candidate_primitive_id();
        if (data.layer == 2u) {
            // Water and stained glass attenuate light with their texture color instead of blocking it.
            const PtTerrainVertex v0 = load_terrain_vertex(data, prim, 0u);
            const PtTerrainVertex v1 = load_terrain_vertex(data, prim, 1u);
            const PtTerrainVertex v2 = load_terrain_vertex(data, prim, 2u);
            transmittance *= pt_translucent_tint(PT_SCENE_ARGS, v0, v1, v2, q.get_candidate_triangle_barycentric_coord());
            if (max(transmittance.x, max(transmittance.y, transmittance.z)) < 1e-3f) {
                q.abort();
                return float3(0.0f);
            }
        } else if (!is_hole(PT_SCENE_ARGS, data, prim, q.get_candidate_triangle_barycentric_coord())) {
            q.commit_triangle_intersection();
            q.abort();
            return float3(0.0f);
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        return float3(0.0f);
    }
    return transmittance;
}

inline void trace_radiance_ray(
    PT_SCENE_PARAMS, float3 origin, float3 dir, float tmin, float tmax, thread RadiancePayload& pay)
{
    ray r;
    r.origin = origin;
    r.direction = dir;
    r.min_distance = tmin;
    r.max_distance = tmax;

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);

    intersection_query<instancing, triangle_data> q;
    q.reset(r, scene, 0xff, ip);
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        const PtInstanceData data = instances[q.get_candidate_instance_id()];
        if (!is_hole(PT_SCENE_ARGS, data, q.get_candidate_primitive_id(),
                     q.get_candidate_triangle_barycentric_coord())) {
            q.commit_triangle_intersection();
        }
    }
    if (q.get_committed_intersection_type() != intersection_type::triangle) return;

    const PtInstanceData data = instances[q.get_committed_instance_id()];
    const uint32_t prim = q.get_committed_primitive_id();
    const float2 bary = q.get_committed_triangle_barycentric_coord();
    const float hit_t = q.get_committed_distance();
    if (data.layer == 3u) {
        const PtEntityVertex v0 = load_entity_vertex(data, prim, 0u);
        const PtEntityVertex v1 = load_entity_vertex(data, prim, 1u);
        const PtEntityVertex v2 = load_entity_vertex(data, prim, 2u);
        pt_shade_entity(PT_SCENE_ARGS, v0, v1, v2, bary, hit_t, pay);
    } else {
        const PtTerrainVertex v0 = load_terrain_vertex(data, prim, 0u);
        const PtTerrainVertex v1 = load_terrain_vertex(data, prim, 1u);
        const PtTerrainVertex v2 = load_terrain_vertex(data, prim, 2u);
        pt_shade_terrain(PT_SCENE_ARGS, v0, v1, v2, bary, hit_t, pay);
    }
}

kernel void stage_pathtrace_kernel(
    instance_acceleration_structure scene [[buffer(0)]],
    const device PtInstanceData* instances [[buffer(1)]],
    constant PtLaunchParams& p [[buffer(2)]],
    const device uchar4* atlas_rgba [[buffer(3)]],
    const device uchar4* entity_skins [[buffer(4)]],
    const device PtEmissiveTri* emissives [[buffer(5)]],
    const device float* emissive_cdf [[buffer(6)]],
    device float4* beauty_buf [[buffer(7)]],
    device float4* accum_var [[buffer(8)]],
    texture2d<float, access::read> atlas_normal_tex [[texture(0)]],
    texture2d<float, access::read> atlas_specular_tex [[texture(1)]],
    texture2d<float, access::write> mfx_color [[texture(2)]],
    texture2d<float, access::write> mfx_diffuse_albedo [[texture(3)]],
    texture2d<float, access::write> mfx_specular_albedo [[texture(4)]],
    texture2d<float, access::write> mfx_normal [[texture(5)]],
    texture2d<float, access::write> mfx_roughness [[texture(6)]],
    texture2d<float, access::write> mfx_depth [[texture(7)]],
    texture2d<float, access::write> mfx_motion [[texture(8)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.render_width || gid.y >= p.render_height) return;
    const uint32_t pixel_idx = gid.y * p.render_width + gid.x;

    PtPixel px;
    if (!pt_render_pixel(PT_SCENE_ARGS, gid.x, gid.y, px)) {
        beauty_buf[pixel_idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float3 final_rad = px.radiance;
    beauty_buf[pixel_idx] = float4(final_rad, 1.0f);

    if (p.write_mfx_guides != 0u) {
        const float3 first_diffuse_albedo = clamp(px.albedo * (1.0f - px.metallic), 0.0f, 1.0f);
        const float3 first_spec_albedo = clamp(px.f0, 0.0f, 1.0f);
        const float3 first_normal = px.normal;
        const float first_roughness = clamp(sqrt(clamp(px.roughness, 0.02f, 1.0f)), 0.0f, 1.0f);
        const float2 first_motion = -px.flow; // MetalFX expects prev_px - curr_px
        float first_depth = 0.0f;
        if (px.hit) {
            float4 curr_clip = mul_mat4_vec4(p.view_proj, float4(px.pos, 1.0f));
            if (curr_clip.w > 1e-5f) {
                first_depth = clamp(curr_clip.z / curr_clip.w, 0.0f, 1.0f);
            }
        }
        float3 safe_rad = float3(
            isfinite(final_rad.x) ? clamp(final_rad.x, 0.0f, 65000.0f) : 0.0f,
            isfinite(final_rad.y) ? clamp(final_rad.y, 0.0f, 65000.0f) : 0.0f,
            isfinite(final_rad.z) ? clamp(final_rad.z, 0.0f, 65000.0f) : 0.0f);
        mfx_color.write(float4(safe_rad, 1.0f), gid);
        mfx_diffuse_albedo.write(float4(first_diffuse_albedo, 1.0f), gid);
        mfx_specular_albedo.write(float4(first_spec_albedo, 1.0f), gid);
        mfx_normal.write(float4(first_normal, 0.0f), gid);
        mfx_roughness.write(float4(first_roughness, 0.0f, 0.0f, 1.0f), gid);
        mfx_depth.write(float4(first_depth, 0.0f, 0.0f, 1.0f), gid);
        mfx_motion.write(float4(first_motion, 0.0f, 0.0f), gid);
    }
}
