#include <optix.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct RayLightingLaunchParams {
    OptixTraversableHandle scene;
    cudaSurfaceObject_t depth;
    cudaSurfaceObject_t visibility;
    float inv_view_proj[16]; // column-major matching glam::Mat4 / WGSL
    float camera_pos_time[4];
    float sun_dir_tod[4];
    float lens_style[4];
    unsigned int depth_width;
    unsigned int depth_height;
    unsigned int vis_width;
    unsigned int vis_height;
};

extern "C" {
__constant__ RayLightingLaunchParams params;
}

__device__ __forceinline__ float3 make_f3(float x, float y, float z) {
    return make_float3(x, y, z);
}

__device__ __forceinline__ float3 operator+(float3 a, float3 b) {
    return make_f3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator-(float3 a, float3 b) {
    return make_f3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator*(float3 a, float s) {
    return make_f3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_f3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float3 normalize3(float3 v) {
    float inv = rsqrtf(fmaxf(dot3(v, v), 1e-18f));
    return v * inv;
}

__device__ __forceinline__ float smoothstepf(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float load_depth(int px, int py) {
    float z = 0.0f;
    surf2Dread(&z, params.depth, px * (int)sizeof(float), py);
    return z;
}

__device__ __forceinline__ void store_vis(int px, int py, float r, float g, float b, float a) {
    ushort4 packed;
    packed.x = __half_as_ushort(__float2half(r));
    packed.y = __half_as_ushort(__float2half(g));
    packed.z = __half_as_ushort(__float2half(b));
    packed.w = __half_as_ushort(__float2half(a));
    surf2Dwrite(packed, params.visibility, px * (int)sizeof(ushort4), py);
}

__device__ __forceinline__ float3 world_position(int px, int py, float z) {
    float uv_x = (float(px) + 0.5f) / float(params.depth_width);
    float uv_y = (float(py) + 0.5f) / float(params.depth_height);
    float ndc_x = uv_x * 2.0f - 1.0f;
    float ndc_y = 1.0f - uv_y * 2.0f;
    const float* m = params.inv_view_proj;
    float wx = m[0] * ndc_x + m[4] * ndc_y + m[8] * z + m[12];
    float wy = m[1] * ndc_x + m[5] * ndc_y + m[9] * z + m[13];
    float wz = m[2] * ndc_x + m[6] * ndc_y + m[10] * z + m[14];
    float ww = m[3] * ndc_x + m[7] * ndc_y + m[11] * z + m[15];
    float inv_w = 1.0f / ww;
    return make_f3(wx * inv_w, wy * inv_w, wz * inv_w);
}

__device__ __forceinline__ float3 surface_tangent(int px, int py, int sx, int sy, float3 pos) {
    int max_x = (int)params.depth_width - 1;
    int max_y = (int)params.depth_height - 1;
    int p0x = clamp_i(px - sx, 0, max_x);
    int p0y = clamp_i(py - sy, 0, max_y);
    int p1x = clamp_i(px + sx, 0, max_x);
    int p1y = clamp_i(py + sy, 0, max_y);
    float3 t0 = pos - world_position(p0x, p0y, load_depth(p0x, p0y));
    float3 t1 = world_position(p1x, p1y, load_depth(p1x, p1y)) - pos;
    bool use_left = (p0x != px || p0y != py) &&
                    ((p1x == px && p1y == py) || dot3(t0, t0) < dot3(t1, t1));
    return use_left ? t0 : t1;
}

extern "C" __global__ void __raygen__trace_lighting() {
    const uint3 idx = optixGetLaunchIndex();
    if (idx.x >= params.vis_width || idx.y >= params.vis_height) {
        return;
    }

    int px = min((int)idx.x * 2 + 1, (int)params.depth_width - 1);
    int py = min((int)idx.y * 2 + 1, (int)params.depth_height - 1);
    float z = load_depth(px, py);
    if (z <= 0.0f) {
        store_vis((int)idx.x, (int)idx.y, 1.0f, 1.0f, 0.0f, 0.0f);
        return;
    }

    float3 pos = world_position(px, py, z);
    float dx = fabsf(pos.x - params.camera_pos_time[0]);
    float dz = fabsf(pos.z - params.camera_pos_time[2]);
    float weight = 1.0f - smoothstepf(88.0f, 136.0f, fmaxf(dx, dz));
    float3 tx = surface_tangent(px, py, 1, 0, pos);
    float3 ty = surface_tangent(px, py, 0, 1, pos);
    float3 surface = cross3(ty, tx);
    if (weight <= 0.0f || dot3(surface, surface) < 1e-12f) {
        store_vis((int)idx.x, (int)idx.y, 1.0f, 1.0f, z, 1.0f);
        return;
    }

    float3 normal = normalize3(surface);
    float3 origin = pos + normal * 0.04f;
    float3 sun = normalize3(make_f3(params.sun_dir_tod[0], params.sun_dir_tod[1], params.sun_dir_tod[2]));
    bool direct = params.lens_style[2] <= 0.5f && sun.y > -0.08f && dot3(normal, sun) > 0.04f;
    float3 up_ref = fabsf(normal.y) > 0.8f ? make_f3(1.0f, 0.0f, 0.0f) : make_f3(0.0f, 1.0f, 0.0f);
    float3 tangent = normalize3(cross3(normal, up_ref));
    float3 dir_ao = normalize3(normal + tangent * 0.9f + cross3(normal, tangent) * 0.7f);
    float3 ray_dir = direct ? sun : dir_ao;
    float reach = direct ? 128.0f : 2.6f;

    // Payload = 1 if blocked, 0 if miss (miss shader writes 0).
    unsigned int blocked = 1u;
    optixTrace(
        params.scene,
        origin,
        ray_dir,
        0.025f,
        reach,
        0.0f,
        OptixVisibilityMask(0xff),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
            OPTIX_RAY_FLAG_DISABLE_ANYHIT |
            OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
        0,
        1,
        0,
        blocked);

    float shadow = (blocked && direct) ? (1.0f - weight) : 1.0f;
    float contact = (blocked && !direct) ? (1.0f - 0.32f * weight) : 1.0f;
    store_vis((int)idx.x, (int)idx.y, shadow, contact, z, 1.0f);
}

extern "C" __global__ void __miss__visibility() {
    optixSetPayload_0(0u);
}
