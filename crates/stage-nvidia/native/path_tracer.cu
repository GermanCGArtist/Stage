// OptiX layer of the path tracer: ray launches, hit programs and denoiser guides.
// Sampling, materials, sky and the bounce loop are in stage-render/native/pt/pt_core.h.
#include <optix.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include "path_tracer.h"

extern "C" {
__constant__ PtLaunchParams pt_params;
}

__device__ __forceinline__ float3 f3(float x, float y, float z) {
    return make_float3(x, y, z);
}
__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
    return f3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return f3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 operator*(float3 a, float3 b) {
    return f3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__device__ __forceinline__ float3 operator*(float3 a, float s) {
    return f3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float3 operator/(float3 a, float s) {
    float inv = 1.0f / s;
    return f3(a.x * inv, a.y * inv, a.z * inv);
}
__device__ __forceinline__ float3 operator-(float3 a) {
    return f3(-a.x, -a.y, -a.z);
}
__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}
__device__ __forceinline__ float3 clamp3(float3 v, float lo, float hi) {
    return f3(clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi));
}
__device__ __forceinline__ float3 lerp3(float3 a, float3 b, float t) {
    return a + (b - a) * t;
}
__device__ __forceinline__ float3 reflect3(float3 i, float3 n) {
    return i - n * (2.0f * dot3(i, n));
}

#define PT_FN __device__ __forceinline__
#define PT_CONST static constexpr
#define PT_OUT(T) T&
#define PT_LOCAL_REF(T) const T&
#define PT_GLOBAL
#define PT_CONSTANT const
#define PT_PARAMS const PtLaunchParams&
#define PT_SCENE_PARAMS const PtLaunchParams& p
#define PT_SCENE_ARGS p
#define PT_ATLAS_RGBA p.atlas_rgba
#define PT_SKINS_RGBA p.entity_skins_rgba
#define PT_EMISSIVES p.emissives
#define PT_EMISSIVE_CDF p.emissive_cdf
#define PT_ACCUM_VAR p.accum_var
#define PT_FETCH_NORMAL(px) pt_fetch_texel(p.atlas_normal_tex, px)
#define PT_FETCH_SPECULAR(px) pt_fetch_texel(p.atlas_specular_tex, px)
#define PT_FLOAT_AS_INT(x) __float_as_int(x)
#define PT_INT_AS_FLOAT(x) __int_as_float(x)
#define PT_HALF(x) __half2float(__ushort_as_half(x))
#define f2 make_float2
#define f4 make_float4

__device__ __forceinline__ float4 pt_fetch_texel(cudaTextureObject_t tex, float2 px) {
    // Point sampling picks texel floor(px), the same one the albedo lookup reads.
    return tex2D<float4>(tex, px.x, px.y);
}

#include "pt/pt_core.h"

static __device__ __forceinline__ void* unpack_ptr(uint32_t i0, uint32_t i1) {
    const uint64_t uptr = (uint64_t(i0) << 32) | i1;
    return reinterpret_cast<void*>(uptr);
}
static __device__ __forceinline__ void pack_ptr(void* ptr, uint32_t& i0, uint32_t& i1) {
    const uint64_t uptr = reinterpret_cast<uint64_t>(ptr);
    i0 = uint32_t(uptr >> 32);
    i1 = uint32_t(uptr & 0xffffffffu);
}

__device__ __forceinline__ void trace_radiance_ray(
    PT_SCENE_PARAMS, float3 origin, float3 dir, float tmin, float tmax, RadiancePayload& pay)
{
    uint32_t p0, p1;
    pack_ptr(&pay, p0, p1);
    optixTrace(
        p.scene,
        origin,
        dir,
        tmin,
        tmax,
        0.0f,
        OptixVisibilityMask(0xff),
        OPTIX_RAY_FLAG_NONE,
        0, // radiance SBT offset
        2, // stride
        0, // radiance miss index
        p0, p1);
}

__device__ __forceinline__ float3 trace_shadow_transmittance(PT_SCENE_PARAMS, float3 origin, float3 dir, float tmax) {
    uint32_t tr_r = __float_as_uint(1.0f);
    uint32_t tr_g = __float_as_uint(1.0f);
    uint32_t tr_b = __float_as_uint(1.0f);
    optixTrace(
        p.scene,
        origin,
        dir,
        1e-4f,
        fmaxf(tmax, 1e-3f),
        0.0f,
        OptixVisibilityMask(0xff),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        1, // shadow SBT offset
        2, // stride (radiance + shadow)
        1, // shadow miss index
        tr_r, tr_g, tr_b);
    return f3(__uint_as_float(tr_r), __uint_as_float(tr_g), __uint_as_float(tr_b));
}

extern "C" __global__ void __raygen__pathtrace() {
    const uint3 idx = optixGetLaunchIndex();
    if (idx.x >= pt_params.render_width || idx.y >= pt_params.render_height) return;
    const uint32_t pixel_idx = idx.y * pt_params.render_width + idx.x;

    PtPixel px;
    if (!pt_render_pixel(pt_params, idx.x, idx.y, px)) {
        // Sentinel w = 0.0 tells accum_blend_kernel to preserve existing d_accum pixel.
        pt_params.beauty_out[pixel_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    pt_params.beauty_out[pixel_idx] = make_float4(px.radiance.x, px.radiance.y, px.radiance.z, 1.0f);
    pt_params.albedo_out[pixel_idx] = make_float4(px.albedo.x, px.albedo.y, px.albedo.z, 1.0f);
    pt_params.normal_out[pixel_idx] = make_float4(px.normal.x, px.normal.y, px.normal.z, 0.0f);
    pt_params.flow_out[pixel_idx] = px.flow;
}

extern "C" __global__ void __closesthit__terrain() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const PtFace& face = data->faces[prim >> 1];
    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pt_shade_terrain(
        pt_params,
        pt_face_vertex(face, prim, 0u), pt_face_vertex(face, prim, 1u), pt_face_vertex(face, prim, 2u),
        optixGetTriangleBarycentrics(), optixGetRayTmax(), *pay);
}

extern "C" __global__ void __closesthit__entity() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t* tri = data->indices + optixGetPrimitiveIndex() * 3u;
    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pt_shade_entity(
        pt_params, data->entity_verts[tri[0]], data->entity_verts[tri[1]], data->entity_verts[tri[2]],
        optixGetTriangleBarycentrics(), optixGetRayTmax(), *pay);
}

extern "C" __global__ void __anyhit__cutout() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const PtFace& face = data->faces[prim >> 1];
    if (pt_terrain_hole(
            pt_params,
            pt_face_vertex(face, prim, 0u), pt_face_vertex(face, prim, 1u), pt_face_vertex(face, prim, 2u),
            optixGetTriangleBarycentrics())) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__entity_cutout() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t* tri = data->indices + optixGetPrimitiveIndex() * 3u;
    if (pt_entity_hole(pt_params, data->entity_verts[tri[0]], data->entity_verts[tri[1]], data->entity_verts[tri[2]], optixGetTriangleBarycentrics())) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__shadow_translucent() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const PtFace& face = data->faces[prim >> 1];
    const float3 tint = pt_translucent_tint(
        pt_params,
        pt_face_vertex(face, prim, 0u), pt_face_vertex(face, prim, 1u), pt_face_vertex(face, prim, 2u),
        optixGetTriangleBarycentrics());
    optixSetPayload_0(__float_as_uint(__uint_as_float(optixGetPayload_0()) * tint.x));
    optixSetPayload_1(__float_as_uint(__uint_as_float(optixGetPayload_1()) * tint.y));
    optixSetPayload_2(__float_as_uint(__uint_as_float(optixGetPayload_2()) * tint.z));
    optixIgnoreIntersection();
}

extern "C" __global__ void __closesthit__shadow_opaque() {
    optixSetPayload_0(__float_as_uint(0.0f));
    optixSetPayload_1(__float_as_uint(0.0f));
    optixSetPayload_2(__float_as_uint(0.0f));
}

// ---------------------------------------------------------------------------
// Miss Programs
// ---------------------------------------------------------------------------
extern "C" __global__ void __miss__sky() {
    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pay->hit = 0u;
}

extern "C" __global__ void __miss__shadow() {
    // Transmittance already initialized to (1,1,1) and attenuated by translucent any-hits.
}
