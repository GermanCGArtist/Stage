#include <optix.h>
#include <cuda_runtime.h>
#include <math.h>
#include "path_tracer.h"

extern "C" {
__constant__ PtLaunchParams pt_params;
}

static constexpr float PT_PI = 3.14159265359f;
static constexpr float PT_INV_PI = 0.31830988618f;

// ---------------------------------------------------------------------------
// Minimal vector math helpers
// ---------------------------------------------------------------------------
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
__device__ __forceinline__ float length3(float3 v) {
    return sqrtf(dot3(v, v));
}
__device__ __forceinline__ float3 normalize3(float3 v) {
    float inv = rsqrtf(fmaxf(dot3(v, v), 1e-18f));
    return v * inv;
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
__device__ __forceinline__ bool refract3(float3 i, float3 n, float eta, float3& out_dir) {
    float cosi = clampf(-dot3(i, n), -1.0f, 1.0f);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return false;
    out_dir = i * eta + n * (eta * cosi - sqrtf(k));
    return true;
}
__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float srgb_to_linear_c(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

// Wachter & Binder (Ray Tracing Gems Ch. 6) integer-ULP ray origin offset.
// Avoids both cave/cliff acne at large Minecraft coordinates and light leaks at small coords.
__device__ __forceinline__ float3 offset_ray(float3 p, float3 n) {
    constexpr float origin = 1.0f / 32.0f;
    constexpr float float_scale = 1.0f / 65536.0f;
    constexpr float int_scale = 256.0f;
    int3 of_i = make_int3(
        static_cast<int>(int_scale * n.x),
        static_cast<int>(int_scale * n.y),
        static_cast<int>(int_scale * n.z));
    float3 p_i = make_float3(
        __int_as_float(__float_as_int(p.x) + ((p.x < 0.0f) ? -of_i.x : of_i.x)),
        __int_as_float(__float_as_int(p.y) + ((p.y < 0.0f) ? -of_i.y : of_i.y)),
        __int_as_float(__float_as_int(p.z) + ((p.z < 0.0f) ? -of_i.z : of_i.z)));
    return make_float3(
        (fabsf(p.x) < origin) ? (p.x + float_scale * n.x) : p_i.x,
        (fabsf(p.y) < origin) ? (p.y + float_scale * n.y) : p_i.y,
        (fabsf(p.z) < origin) ? (p.z + float_scale * n.z) : p_i.z);
}

// Multi-octave animated procedural water ripples matching Stage's look shader wave directions.
__device__ __forceinline__ float3 perturb_water_normal(float3 pos, float3 base_n, float time_secs) {
    float t = time_secs;
    float2 wp = make_float2(pos.x, pos.z);
    if (fabsf(base_n.y) > 0.5f) {
        // 4 directional wave octaves (Gerstner-style analytical slopes)
        float p0 = wp.x * 1.05f + wp.y * 0.42f + t * 1.60f;
        float p1 = wp.x * -0.58f + wp.y * 1.48f - t * 1.30f;
        float p2 = wp.x * 2.70f + wp.y * -2.05f + t * 2.25f;
        float p3 = wp.x * 4.50f + wp.y * 5.20f - t * 2.80f;

        float d0 = cosf(p0) * 0.038f;
        float d1 = cosf(p1) * 0.025f;
        float d2 = cosf(p2) * 0.012f;
        float d3 = cosf(p3) * 0.006f;

        float sx = d0 * 1.05f + d1 * -0.58f + d2 * 2.70f + d3 * 4.50f;
        float sz = d0 * 0.42f + d1 * 1.48f + d2 * -2.05f + d3 * 5.20f;
        float sign_y = (base_n.y >= 0.0f) ? 1.0f : -1.0f;
        return normalize3(f3(-sx * sign_y, base_n.y, -sz * sign_y));
    } else {
        // Vertical flowing water side face
        float p0 = pos.y * 3.2f + (pos.x + pos.z) * 1.4f + t * 2.4f;
        float p1 = pos.y * 6.5f - (pos.x - pos.z) * 2.3f + t * 3.6f;
        float ripple = cosf(p0) * 0.04f + cosf(p1) * 0.02f;
        float3 side_t = normalize3(cross3(f3(0.0f, 1.0f, 0.0f), base_n));
        return normalize3(base_n + f3(0.0f, ripple, 0.0f) + side_t * (ripple * 0.5f));
    }
}

// ---------------------------------------------------------------------------
// PCG RNG
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pcg_hash(uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float randf(uint32_t& state) {
    return float(pcg_hash(state) >> 8) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Orthonormal basis & cosine hemisphere sampling
// ---------------------------------------------------------------------------
__device__ __forceinline__ void build_onb(float3 n, float3& t, float3& b) {
    float3 up = (fabsf(n.y) > 0.85f) ? f3(1.0f, 0.0f, 0.0f) : f3(0.0f, 1.0f, 0.0f);
    t = normalize3(cross3(up, n));
    b = cross3(n, t);
}
__device__ __forceinline__ float3 sample_cosine_hemisphere(float3 n, float u1, float u2) {
    float r = sqrtf(u1);
    float phi = 2.0f * PT_PI * u2;
    float x = r * cosf(phi);
    float y = r * sinf(phi);
    float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * x + b * y + n * z);
}

// ---------------------------------------------------------------------------
// Atlas sampling (crisp Minecraft pixel art with local UV tiling inside tile)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 sample_atlas(float u, float v, float tile_id_f) {
    if (!pt_params.atlas_rgba || pt_params.atlas_width == 0 || pt_params.atlas_height == 0) {
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    int tile_id = max(0, int(floorf(tile_id_f + 0.5f)));
    int cols = (int)max(1u, pt_params.atlas_cols);
    int tx = tile_id % cols;
    int ty = tile_id / cols;
    float fu = u - floorf(u);
    float fv = v - floorf(v);
    if (fu < 0.0f) fu += 1.0f;
    if (fv < 0.0f) fv += 1.0f;
    float pad = 0.5f * (pt_params.tile_stride - pt_params.tile_size);
    float px = float(tx) * pt_params.tile_stride + pad + clampf(fu, 0.0f, 0.9999f) * pt_params.tile_size;
    float py = float(ty) * pt_params.tile_stride + pad + clampf(fv, 0.0f, 0.9999f) * pt_params.tile_size;
    int ix = min(max(int(px), 0), (int)pt_params.atlas_width - 1);
    int iy = min(max(int(py), 0), (int)pt_params.atlas_height - 1);
    uchar4 c = pt_params.atlas_rgba[iy * (int)pt_params.atlas_width + ix];
    const float inv = 1.0f / 255.0f;
    return make_float4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

// ---------------------------------------------------------------------------
// Normal unpacking matching TerrainVertex::normal_ao_light bits 0..3
// ---------------------------------------------------------------------------
__device__ __forceinline__ float3 decode_vertex_normal(uint32_t packed) {
    uint32_t id = packed & 7u;
    switch (id) {
        case 0: return f3(0.0f,  1.0f, 0.0f);
        case 1: return f3(0.0f, -1.0f, 0.0f);
        case 2: return f3( 1.0f, 0.0f, 0.0f);
        case 3: return f3(-1.0f, 0.0f, 0.0f);
        case 4: return f3(0.0f, 0.0f,  1.0f);
        case 5: return f3(0.0f, 0.0f, -1.0f);
        default: return f3(0.0f, 1.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Physical Rayleigh/Mie Sky + Sun Disk matching Stage's Sky Dome
// ---------------------------------------------------------------------------
__device__ __forceinline__ float3 eval_sky(float3 dir, bool include_sun_disk) {
    float3 d = normalize3(dir);
    float3 sun = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
    float3 zenith = f3(pt_params.sky_zenith[0], pt_params.sky_zenith[1], pt_params.sky_zenith[2]);
    float3 horizon = f3(pt_params.sky_horizon[0], pt_params.sky_horizon[1], pt_params.sky_horizon[2]);
    float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);

    float elev = clampf(d.y, 0.0f, 1.0f);
    float3 sky = lerp3(horizon, zenith, powf(elev, 0.52f));

    // Slightly darken ground hemisphere bounce so below-horizon rays stay physically grounded
    if (d.y < 0.0f) {
        sky = horizon * (0.28f + 0.12f * (1.0f + clampf(d.y, -1.0f, 0.0f)));
    }

    // Subtle Mie glow around the sun
    float cos_sun = clampf(dot3(d, sun), 0.0f, 1.0f);
    float rain = clampf(pt_params.weather_rain, 0.0f, 1.0f);
    float day_vis = smoothstepf(-0.12f, 0.12f, sun.y);
    float mie = powf(cos_sun, 16.0f) * 0.45f * day_vis * (1.0f - 0.7f * rain);
    sky = sky + sun_col * (mie * pt_params.sun_intensity * 0.25f);

    if (include_sun_disk && sun.y > -0.08f) {
        float disk = smoothstepf(0.99935f, 0.99975f, cos_sun);
        sky = sky + sun_col * (disk * pt_params.sun_intensity * 9.0f * (1.0f - 0.85f * rain));
    }

    return sky;
}

// ---------------------------------------------------------------------------
// Matrix helpers (column-major)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 mul_mat4_vec4(const float m[16], float4 v) {
    return make_float4(
        m[0]*v.x + m[4]*v.y + m[8]*v.z  + m[12]*v.w,
        m[1]*v.x + m[5]*v.y + m[9]*v.z  + m[13]*v.w,
        m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]*v.w,
        m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]*v.w);
}

// ---------------------------------------------------------------------------
// Ray Payload for Path Tracer
// ---------------------------------------------------------------------------
struct RadiancePayload {
    int hit;
    float t;
    float3 pos;
    float3 normal;
    float3 geo_normal;
    float3 albedo;
    float3 emission;
    float alpha;
    uint32_t flags;
    float3 sky_color;
};

static __device__ __forceinline__ void* unpack_ptr(uint32_t i0, uint32_t i1) {
    const uint64_t uptr = (uint64_t(i0) << 32) | i1;
    return reinterpret_cast<void*>(uptr);
}
static __device__ __forceinline__ void pack_ptr(void* ptr, uint32_t& i0, uint32_t& i1) {
    const uint64_t uptr = reinterpret_cast<uint64_t>(ptr);
    i0 = uint32_t(uptr >> 32);
    i1 = uint32_t(uptr & 0xffffffffu);
}

__device__ __forceinline__ float3 trace_shadow_transmittance(float3 origin, float3 dir, float tmax) {
    uint32_t tr_r = __float_as_uint(1.0f);
    uint32_t tr_g = __float_as_uint(1.0f);
    uint32_t tr_b = __float_as_uint(1.0f);
    optixTrace(
        pt_params.scene,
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

// ---------------------------------------------------------------------------
// Ray Generation — Multi-Bounce Path Tracer with NEE + Denoiser Guides
// ---------------------------------------------------------------------------
extern "C" __global__ void __raygen__pathtrace() {
    const uint3 idx = optixGetLaunchIndex();
    const uint32_t w = pt_params.render_width;
    const uint32_t h = pt_params.render_height;
    if (idx.x >= w || idx.y >= h) return;

    const uint32_t pixel_idx = idx.y * w + idx.x;
    uint32_t rng = pixel_idx * 1973u + pt_params.frame_index * 9277u + 26699u;
    pcg_hash(rng);

    const float3 cam_origin = f3(pt_params.camera_pos[0], pt_params.camera_pos[1], pt_params.camera_pos[2]);
    const uint32_t spp = max(1u, pt_params.spp);
    const uint32_t max_bounces = max(1u, min(pt_params.max_bounces, 8u));

    float3 accum_radiance = f3(0.0f, 0.0f, 0.0f);
    float3 first_albedo = f3(0.0f, 0.0f, 0.0f);
    float3 first_normal = f3(0.0f, 1.0f, 0.0f);
    float2 first_flow = make_float2(0.0f, 0.0f);
    bool got_primary_hit = false;

    for (uint32_t s = 0; s < spp; ++s) {
        float jx = (spp > 1) ? randf(rng) : 0.5f;
        float jy = (spp > 1) ? randf(rng) : 0.5f;
        float uv_x = (float(idx.x) + jx) / float(w);
        float uv_y = (float(idx.y) + jy) / float(h);
        float ndc_x = uv_x * 2.0f - 1.0f;
        float ndc_y = 1.0f - uv_y * 2.0f;

        // Reversed-Z projection: near plane z=1, far plane z=0
        float4 p_near = mul_mat4_vec4(pt_params.inv_view_proj, make_float4(ndc_x, ndc_y, 1.0f, 1.0f));
        float4 p_far  = mul_mat4_vec4(pt_params.inv_view_proj, make_float4(ndc_x, ndc_y, 0.1f, 1.0f));
        float3 wn = f3(p_near.x, p_near.y, p_near.z) / p_near.w;
        float3 wf = f3(p_far.x,  p_far.y,  p_far.z)  / p_far.w;
        float3 ray_orig = wn;
        float3 ray_dir = normalize3(wf - wn);

        float3 throughput = f3(1.0f, 1.0f, 1.0f);
        float3 sample_rad = f3(0.0f, 0.0f, 0.0f);
        bool specular_bounce = true;
        bool in_water = false;
        bool in_ice = false;

        for (uint32_t bounce = 0; bounce < max_bounces; ++bounce) {
            RadiancePayload pay{};
            pay.hit = 0;
            uint32_t p0, p1;
            pack_ptr(&pay, p0, p1);

            optixTrace(
                pt_params.scene,
                ray_orig,
                ray_dir,
                (bounce == 0) ? 1e-3f : 1e-4f,
                1000.0f,
                0.0f,
                OptixVisibilityMask(0xff),
                OPTIX_RAY_FLAG_NONE,
                0, // radiance SBT offset
                2, // stride
                0, // radiance miss index
                p0, p1);

            // Apply Beer-Lambert absorption for rays traveling through water or ice/glass.
            if (pay.hit && (in_water || in_ice)) {
                float dist = fmaxf(pay.t, 0.0f);
                float3 sigma_a = in_water ? f3(0.42f, 0.14f, 0.08f) : f3(0.18f, 0.07f, 0.04f);
                throughput = throughput * f3(
                    expf(-sigma_a.x * dist),
                    expf(-sigma_a.y * dist),
                    expf(-sigma_a.z * dist));
            }

            if (!pay.hit) {
                float3 sky = eval_sky(ray_dir, specular_bounce || bounce == 0);
                // Gently lift indirect sky bounce energy so shadowed terrain retains crisp Minecraft detail.
                if (bounce > 0 && !specular_bounce) {
                    sky = sky * 1.45f + f3(0.03f, 0.04f, 0.06f);
                }
                sample_rad = sample_rad + throughput * sky;
                if (bounce == 0 && s == 0) {
                    first_albedo = clamp3(sky, 0.0f, 1.0f);
                    first_normal = -ray_dir;
                    if (!pt_params.reset_history) {
                        float3 far_pt = cam_origin + ray_dir * 500.0f;
                        float4 prev_clip = mul_mat4_vec4(pt_params.prev_view_proj, make_float4(far_pt.x, far_pt.y, far_pt.z, 1.0f));
                        if (prev_clip.w > 1e-4f) {
                            float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                            float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                            first_flow = make_float2((uv_x - puv_x) * float(w), (uv_y - puv_y) * float(h));
                        }
                    }
                }
                break;
            }

            // Geometric normal oriented against incoming ray for robust Wachter & Binder offsetting.
            float3 geo_n = (dot3(ray_dir, pay.geo_normal) < 0.0f) ? pay.geo_normal : -pay.geo_normal;
            float3 hit_n = pay.normal;
            bool front_face = dot3(ray_dir, hit_n) < 0.0f;
            float3 n = front_face ? hit_n : -hit_n;
            // Ensure shading normal agrees with geometric hemisphere to prevent black grazing hits.
            if (dot3(n, geo_n) < 0.05f) {
                n = geo_n;
            }

            if (bounce == 0 && s == 0) {
                got_primary_hit = true;
                first_albedo = clamp3(pay.albedo, 0.0f, 1.0f);
                first_normal = n;
                if (!pt_params.reset_history) {
                    float4 prev_clip = mul_mat4_vec4(pt_params.prev_view_proj, make_float4(pay.pos.x, pay.pos.y, pay.pos.z, 1.0f));
                    if (prev_clip.w > 1e-4f) {
                        float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                        float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                        first_flow = make_float2((uv_x - puv_x) * float(w), (uv_y - puv_y) * float(h));
                    }
                }
            }

            // Emissive contribution
            if (dot3(pay.emission, pay.emission) > 1e-6f) {
                sample_rad = sample_rad + throughput * pay.emission;
            }

            const bool is_water = (pay.flags & PT_MAT_WATER) != 0u;
            const bool is_glass = (pay.flags & PT_MAT_GLASS) != 0u;

            if (is_water || is_glass) {
                if (is_water) {
                    n = perturb_water_normal(pay.pos, n, pt_params.time_secs);
                    // Keep perturbed normal in the same hemisphere as the incoming ray to avoid grazing TIR traps.
                    if (dot3(n, -ray_dir) < 0.04f) {
                        n = normalize3(lerp3(n, geo_n, 0.5f));
                    }
                }
                const bool entering = is_water ? !in_water : !in_ice;
                float ior = is_water ? 1.333f : 1.50f;
                float eta = entering ? (1.0f / ior) : ior;
                float cosi = clampf(-dot3(ray_dir, n), 0.0f, 1.0f);
                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float fresnel = r0 + (1.0f - r0) * powf(1.0f - cosi, 5.0f);
                if (is_water) {
                    fresnel = clampf(fresnel * fmaxf(pt_params.water_reflection, 0.2f) + 0.04f, 0.04f, 0.96f);
                }

                float3 surface_tint = is_water
                    ? lerp3(f3(0.82f, 0.94f, 0.98f), pay.albedo, 0.15f)
                    : lerp3(f3(0.92f, 0.96f, 0.98f), pay.albedo, clampf(pay.alpha, 0.15f, 0.85f));

                // Direct sun glint on water/glass
                float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
                if (entering && sun_dir.y > -0.04f && dot3(n, sun_dir) > 0.0f) {
                    float3 hvec = normalize3(sun_dir - ray_dir);
                    float spec = powf(fmaxf(dot3(n, hvec), 0.0f), is_water ? 96.0f : 128.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), sun_dir, 400.0f);
                        float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);
                        sample_rad = sample_rad + throughput * sun_col * sun_tr * (spec * pt_params.sun_intensity * 1.6f);
                    }
                }

                float3 refr_dir;
                bool can_refract = refract3(ray_dir, n, eta, refr_dir);
                if (!can_refract || randf(rng) < fresnel) {
                    ray_dir = normalize3(reflect3(ray_dir, n));
                    if (dot3(ray_dir, geo_n) <= 0.0f) {
                        ray_dir = normalize3(reflect3(ray_dir, geo_n));
                    }
                    ray_orig = offset_ray(pay.pos, geo_n);
                } else {
                    ray_dir = normalize3(refr_dir);
                    ray_orig = offset_ray(pay.pos, -geo_n);
                    if (is_water) {
                        in_water = !in_water;
                    } else {
                        in_ice = !in_ice;
                    }
                    throughput = throughput * surface_tint;
                }
                specular_bounce = true;
                continue;
            }

            // Diffuse / Foliage surface
            float3 albedo = pay.albedo;
            // Direct Sun Next Event Estimation (soft jittered disk)
            float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
            if (sun_dir.y > -0.06f) {
                float3 st, sb;
                build_onb(sun_dir, st, sb);
                float sr = 0.018f * sqrtf(randf(rng));
                float sp = 2.0f * PT_PI * randf(rng);
                float3 s_jitter = normalize3(sun_dir + st * (sr * cosf(sp)) + sb * (sr * sinf(sp)));
                float ndl = dot3(n, s_jitter);
                if (ndl > 0.0f) {
                    float3 tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), s_jitter, 450.0f);
                    float rain_att = 1.0f - 0.72f * clampf(pt_params.weather_rain, 0.0f, 1.0f);
                    float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);
                    sample_rad = sample_rad + throughput * albedo * PT_INV_PI * sun_col * tr * (ndl * pt_params.sun_intensity * 3.1f * rain_att);
                }
            }

            // Emissive Triangle Next Event Estimation (1 random light sample)
            if (pt_params.emissive_count > 0) {
                uint32_t li = pcg_hash(rng) % pt_params.emissive_count;
                const PtEmissiveTri tri = pt_params.emissives[li];
                float r1 = sqrtf(randf(rng));
                float r2 = randf(rng);
                float bu = 1.0f - r1;
                float bv = r1 * (1.0f - r2);
                float bw = r1 * r2;
                float3 lp = f3(
                    tri.v0[0]*bu + tri.v1[0]*bv + tri.v2[0]*bw,
                    tri.v0[1]*bu + tri.v1[1]*bv + tri.v2[1]*bw,
                    tri.v0[2]*bu + tri.v1[2]*bv + tri.v2[2]*bw);
                float3 ln = f3(tri.normal[0], tri.normal[1], tri.normal[2]);
                float3 to_l = lp - pay.pos;
                float dist2 = dot3(to_l, to_l);
                if (dist2 > 1e-3f && dist2 < 40.0f * 40.0f) {
                    float dist = sqrtf(dist2);
                    float3 ldir = to_l / dist;
                    float ndl = dot3(n, ldir);
                    float lnd = fabsf(dot3(ln, ldir));
                    if (ndl > 0.01f && lnd > 0.01f) {
                        float3 tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), ldir, dist - 0.05f);
                        if (dot3(tr, tr) > 1e-5f) {
                            float pdf_inv = tri.area * float(pt_params.emissive_count);
                            float3 em = f3(tri.emission[0], tri.emission[1], tri.emission[2]);
                            float geom = (ndl * lnd) / fmaxf(dist2, 0.08f);
                            float3 contrib = throughput * albedo * PT_INV_PI * em * tr * (geom * pdf_inv);
                            sample_rad = sample_rad + clamp3(contrib, 0.0f, 12.0f);
                        }
                    }
                }
            }

            // Diffuse bounce (cosine-weighted hemisphere)
            throughput = throughput * albedo;
            specular_bounce = false;

            // Russian roulette after bounce 1
            if (bounce >= 1) {
                float p = clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.1f, 0.92f);
                if (randf(rng) > p) break;
                throughput = throughput / p;
            }

            // Subtle leaf/foliage subsurface transmission
            if ((pay.flags & PT_MAT_FOLIAGE) != 0u && randf(rng) < 0.28f) {
                ray_orig = offset_ray(pay.pos, -geo_n);
                ray_dir = sample_cosine_hemisphere(-n, randf(rng), randf(rng));
            } else {
                ray_orig = offset_ray(pay.pos, geo_n);
                ray_dir = sample_cosine_hemisphere(n, randf(rng), randf(rng));
                if (dot3(ray_dir, geo_n) <= 0.0f) {
                    ray_dir = normalize3(reflect3(ray_dir, geo_n));
                }
            }
        }

        // Firefly suppression clamp per sample
        accum_radiance = accum_radiance + clamp3(sample_rad, 0.0f, 24.0f);
    }

    float3 final_rad = accum_radiance / float(spp);
    if (!got_primary_hit && spp > 0) {
        // Keep sky albedo sane
        first_albedo = clamp3(first_albedo, 0.0f, 1.0f);
    }
    pt_params.beauty_out[pixel_idx] = make_float4(final_rad.x, final_rad.y, final_rad.z, 1.0f);
    pt_params.albedo_out[pixel_idx] = make_float4(first_albedo.x, first_albedo.y, first_albedo.z, 1.0f);
    pt_params.normal_out[pixel_idx] = make_float4(first_normal.x, first_normal.y, first_normal.z, 0.0f);
    pt_params.flow_out[pixel_idx]   = first_flow;
}

// ---------------------------------------------------------------------------
// Closest Hit — Radiance Ray
// ---------------------------------------------------------------------------
extern "C" __global__ void __closesthit__terrain() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const uint32_t i0 = data->indices[prim * 3 + 0];
    const uint32_t i1 = data->indices[prim * 3 + 1];
    const uint32_t i2 = data->indices[prim * 3 + 2];

    const PtTerrainVertex& v0 = data->vertices[i0];
    const PtTerrainVertex& v1 = data->vertices[i1];
    const PtTerrainVertex& v2 = data->vertices[i2];

    const float2 bary = optixGetTriangleBarycentrics();
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    float3 p0 = f3(v0.pos[0], v0.pos[1], v0.pos[2]);
    float3 p1 = f3(v1.pos[0], v1.pos[1], v1.pos[2]);
    float3 p2 = f3(v2.pos[0], v2.pos[1], v2.pos[2]);
    float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

    float u = v0.uv_tile[0] * w0 + v1.uv_tile[0] * w1 + v2.uv_tile[0] * w2;
    float v = v0.uv_tile[1] * w0 + v1.uv_tile[1] * w1 + v2.uv_tile[1] * w2;
    float tile_id = v0.uv_tile[2];

    uint32_t te = v0.tint_emissive;
    float3 tint = f3(
        srgb_to_linear_c(float(te & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f));
    float emissive = float((te >> 24) & 255u) / 255.0f;

    uint32_t flags = (v0.normal_ao_light >> 24) & 255u;
    float4 tex = ((flags & PT_MAT_LOD) != 0u)
        ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
        : sample_atlas(u, v, tile_id);

    float3 raw_geo = cross3(p1 - p0, p2 - p0);
    float3 vert_n = decode_vertex_normal(v0.normal_ao_light);
    float3 geo_n = (dot3(raw_geo, raw_geo) > 1e-12f) ? normalize3(raw_geo) : vert_n;
    float3 normal = (dot3(vert_n, vert_n) > 0.1f && (flags & PT_MAT_FOLIAGE) == 0u && (flags & PT_MAT_LOD) == 0u)
        ? vert_n
        : geo_n;

    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pay->hit = 1;
    pay->t = optixGetRayTmax();
    pay->pos = pos;
    pay->normal = normal;
    pay->geo_normal = geo_n;
    pay->albedo = f3(tex.x, tex.y, tex.z) * tint;
    pay->alpha = tex.w;
    pay->flags = flags;
    pay->emission = (emissive > 0.01f) ? (pay->albedo * (emissive * 5.2f)) : f3(0.0f, 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------
// Any-Hit — Cutout Alpha Testing (Radiance & Shadow)
// ---------------------------------------------------------------------------
extern "C" __global__ void __anyhit__cutout() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const uint32_t i0 = data->indices[prim * 3 + 0];
    const uint32_t i1 = data->indices[prim * 3 + 1];
    const uint32_t i2 = data->indices[prim * 3 + 2];

    const PtTerrainVertex& v0 = data->vertices[i0];
    const PtTerrainVertex& v1 = data->vertices[i1];
    const PtTerrainVertex& v2 = data->vertices[i2];

    const float2 bary = optixGetTriangleBarycentrics();
    const float w0 = 1.0f - bary.x - bary.y;
    float u = v0.uv_tile[0] * w0 + v1.uv_tile[0] * bary.x + v2.uv_tile[0] * bary.y;
    float v = v0.uv_tile[1] * w0 + v1.uv_tile[1] * bary.x + v2.uv_tile[1] * bary.y;
    float4 tex = sample_atlas(u, v, v0.uv_tile[2]);
    if (tex.w < 0.45f) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __anyhit__shadow_translucent() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const PtTerrainVertex& v0 = data->vertices[data->indices[prim * 3 + 0]];
    uint32_t te = v0.tint_emissive;
    float tr = __uint_as_float(optixGetPayload_0());
    float tg = __uint_as_float(optixGetPayload_1());
    float tb = __uint_as_float(optixGetPayload_2());
    uint32_t flags = (v0.normal_ao_light >> 24) & 255u;
    if ((flags & PT_MAT_WATER) != 0u) {
        tr *= 0.65f; tg *= 0.80f; tb *= 0.90f;
    } else {
        tr *= 0.45f + 0.45f * srgb_to_linear_c(float(te & 255u) / 255.0f);
        tg *= 0.45f + 0.45f * srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f);
        tb *= 0.45f + 0.45f * srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f);
    }
    optixSetPayload_0(__float_as_uint(tr));
    optixSetPayload_1(__float_as_uint(tg));
    optixSetPayload_2(__float_as_uint(tb));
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
    pay->hit = 0;
}

extern "C" __global__ void __miss__shadow() {
    // Transmittance already initialized to (1,1,1) and attenuated by translucent any-hits.
}
