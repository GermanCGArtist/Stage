#include <optix.h>
#include <cuda_runtime.h>
#include <math.h>
#include "path_tracer.h"

extern "C" {
__constant__ PtLaunchParams pt_params;
}

static constexpr float PT_PI = 3.14159265359f;
static constexpr float PT_INV_PI = 0.31830988618f;
static constexpr float PT_EMISSIVE_SCALE = 8.0f;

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

// Multi-octave animated procedural water ripples driven by wave & wind uniforms.
// Uses irrational-angle domain-warped wave directions so water never produces grid/checkerboard moire.
__device__ __forceinline__ float3 perturb_water_normal(float3 pos, float3 base_n, float time_secs) {
    float wave_h = clampf(pt_params.wave_height, 0.0f, 3.0f);
    float chop = clampf(pt_params.wave_choppiness, 0.0f, 2.5f);
    float speed = fmaxf(pt_params.wave_speed, 0.0f);
    float wind_s = clampf(pt_params.wind_strength, 0.0f, 3.0f);
    float wind_rad = pt_params.wind_direction_deg * (PT_PI / 180.0f);
    float wx = cosf(wind_rad);
    float wz = sinf(wind_rad);
    float gust = 1.0f + pt_params.wind_gustiness * 0.25f * sinf(time_secs * 0.7f + (pos.x * wx + pos.z * wz) * 0.06f);
    float amp = fmaxf(wave_h, 0.05f) * (1.0f + wind_s * 0.35f) * gust;
    float freq = 0.75f + chop * 0.55f;
    float t = time_secs * fmaxf(speed, 0.05f);

    if (fabsf(base_n.y) > 0.5f) {
        // Gentle domain warp breaks any periodic interference across long water expanses.
        float warp_x = 0.37f * sinf(pos.z * 0.23f + t * 0.41f) + 0.19f * cosf(pos.x * 0.17f - t * 0.33f);
        float warp_z = 0.31f * cosf(pos.x * 0.29f - t * 0.37f) + 0.23f * sinf(pos.z * 0.19f + t * 0.29f);
        float x = pos.x + warp_x;
        float z = pos.z + warp_z;

        // 4 irrational-angle wave directions rotated gently by the wind direction.
        const float dir_x[4] = { 0.83f, -0.47f,  0.29f, -0.91f };
        const float dir_z[4] = { 0.55f,  0.88f, -0.95f, -0.41f };
        const float oct_f[4] = { 0.93f,  1.61f,  2.73f,  4.19f };
        const float oct_s[4] = { 1.47f, -1.21f,  2.13f, -2.79f };
        const float oct_a[4] = {
            0.036f * amp,
            0.023f * amp,
            0.011f * amp * (0.5f + 0.5f * chop),
            0.0055f * amp * (0.5f + 0.5f * chop)
        };

        float sx = 0.0f;
        float sz = 0.0f;
        for (int i = 0; i < 4; ++i) {
            // Rotate base direction by wind angle to keep waves wind-driven without axis alignment.
            float dx = dir_x[i] * wx - dir_z[i] * wz;
            float dz = dir_x[i] * wz + dir_z[i] * wx;
            float k = oct_f[i] * freq;
            float phase = (x * dx + z * dz) * k + t * oct_s[i];
            float d = cosf(phase) * oct_a[i] * k;
            sx += d * dx;
            sz += d * dz;
        }
        float sign_y = (base_n.y >= 0.0f) ? 1.0f : -1.0f;
        return normalize3(f3(-sx * sign_y, base_n.y, -sz * sign_y));
    } else {
        // Vertical flowing water side face
        float p0 = pos.y * 3.17f + (pos.x * 0.83f + pos.z * 0.55f) * 1.41f + t * 2.37f;
        float p1 = pos.y * 6.43f - (pos.x * 0.47f - pos.z * 0.88f) * 2.29f + t * 3.53f;
        float ripple = (cosf(p0) * 0.04f + cosf(p1) * 0.02f) * amp;
        float3 side_t = normalize3(cross3(f3(0.0f, 1.0f, 0.0f), base_n));
        return normalize3(base_n + f3(0.0f, ripple, 0.0f) + side_t * (ripple * 0.5f));
    }
}


// ---------------------------------------------------------------------------
// Procedural noise helpers (clouds, rain puddles, ripples, water caustics)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float hash21_f(float x, float y) {
    float p = sinf(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return p - floorf(p);
}

__device__ __forceinline__ float value_noise2(float x, float y) {
    float ix = floorf(x);
    float iy = floorf(y);
    float fx = x - ix;
    float fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash21_f(ix, iy);
    float b = hash21_f(ix + 1.0f, iy);
    float c = hash21_f(ix, iy + 1.0f);
    float d = hash21_f(ix + 1.0f, iy + 1.0f);
    return (a * (1.0f - ux) + b * ux) * (1.0f - uy) + (c * (1.0f - ux) + d * ux) * uy;
}

__device__ __forceinline__ float fbm_cloud(float x, float y) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise2(x, y);
        float nx = x * 2.03f - y * 0.37f + 13.7f;
        float ny = x * 0.37f + y * 2.03f + 7.1f;
        x = nx;
        y = ny;
        a *= 0.5f;
    }
    return v;
}

__device__ __forceinline__ float puddle_mask(float3 pos, float coverage) {
    if (coverage <= 0.001f) return 0.0f;
    float n = value_noise2(pos.x * 0.14f, pos.z * 0.14f) * 0.65f
            + value_noise2(pos.x * 0.41f + 17.0f, pos.z * 0.41f - 9.0f) * 0.35f;
    float thresh = 1.0f - clampf(coverage, 0.0f, 1.0f) * 0.85f;
    return smoothstepf(thresh - 0.12f, thresh + 0.12f, n);
}

__device__ __forceinline__ float3 rain_ripple_normal(float3 pos, float3 base_n, float time_secs, float intensity) {
    if (intensity <= 0.001f) return base_n;
    float gx = floorf(pos.x * 2.2f);
    float gz = floorf(pos.z * 2.2f);
    float fx = (pos.x * 2.2f - gx) - 0.5f;
    float fz = (pos.z * 2.2f - gz) - 0.5f;
    float seed = hash21_f(gx, gz);
    float phase = time_secs * 2.6f + seed * 12.566f;
    float life = phase - floorf(phase);
    float dist = sqrtf(fx * fx + fz * fz);
    float radius = life * 0.48f;
    float ring = expf(-fabsf(dist - radius) * 28.0f) * (1.0f - life) * sinf((dist - radius) * 55.0f);
    float inv_d = (dist > 1e-4f) ? (1.0f / dist) : 0.0f;
    float s = ring * 0.22f * clampf(intensity, 0.0f, 1.5f);
    return normalize3(f3(base_n.x + fx * inv_d * s, base_n.y, base_n.z + fz * inv_d * s));
}

// Dual-layer animated Voronoi/wave caustics for submerged surfaces.
__device__ __forceinline__ float eval_water_caustics(float3 pos, float time_secs) {
    float speed = fmaxf(pt_params.wave_speed, 0.1f);
    float t = time_secs * 0.9f * speed;
    auto vor_layer = [](float x, float y) -> float {
        float ix = floorf(x), iy = floorf(y);
        float fx = x - ix, fy = y - iy;
        float min_d = 1.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float rx = hash21_f(ix + float(dx), iy + float(dy));
                float ry = hash21_f(ix + float(dx) + 37.2f, iy + float(dy) + 19.8f);
                float px = float(dx) + rx - fx;
                float py = float(dy) + ry - fy;
                min_d = fminf(min_d, px * px + py * py);
            }
        }
        return clampf(min_d, 0.0f, 1.0f);
    };
    float c1 = vor_layer(pos.x * 0.55f + t * 0.22f, pos.z * 0.55f - t * 0.18f);
    float c2 = vor_layer(pos.x * 0.78f - t * 0.16f + 11.3f, pos.z * 0.78f + t * 0.24f - 5.1f);
    float net = powf(fmaxf(c1, c2), 2.4f);
    return clampf(net * 2.4f, 0.0f, 2.5f);
}

// Henyey-Greenstein phase function for volumetric single scattering.
__device__ __forceinline__ float phase_hg(float cos_theta, float g) {
    float g2 = g * g;
    float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_theta, 1e-4f);
    return (1.0f - g2) / (4.0f * PT_PI * denom * sqrtf(denom));
}

// Power CDF binary search for emissive triangle importance sampling.
__device__ __forceinline__ uint32_t sample_emissive_cdf(float u, const float* cdf, uint32_t count, float total_power) {
    float target = clampf(u, 0.0f, 0.999999f) * total_power;
    uint32_t lo = 0u;
    uint32_t hi = (count > 0u) ? (count - 1u) : 0u;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (cdf[mid] < target) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Applies light_mix[12] sliders matching SceneLight::ALL:
// 0=Torch, 1=SoulTorch, 2=Lantern, 3=SoulLantern, 4=SeaLantern, 5=Glowstone,
// 6=RedstoneLamp, 7=Froglight, 8=Shroomlight, 9=EndRod, 10=Fire/Lava, 11=Other.
__device__ __forceinline__ float3 apply_emissive_light_mix(float3 em, uint32_t light_source = 0u) {
    float max_c = fmaxf(em.x, fmaxf(em.y, em.z));
    if (max_c < 1e-5f) return em;
    float mix_val = 1.0f;
    if (light_source >= 1u && light_source <= 12u) {
        mix_val = pt_params.light_mix[light_source - 1u];
    } else if (em.z > em.x * 1.15f && em.z > em.y * 0.95f) {
        // Cool cyan/blue (sea lanterns, soul lanterns, soul torches)
        mix_val = pt_params.light_mix[4];
    } else if (em.y > em.x * 1.15f && em.y > em.z * 1.15f) {
        // Greenish (froglight / glow lichen)
        mix_val = pt_params.light_mix[7];
    } else if (fabsf(em.x - em.z) < max_c * 0.2f && fabsf(em.x - em.y) < max_c * 0.2f) {
        // Neutral white (end rods, pearlescent froglights, sea lanterns)
        mix_val = pt_params.light_mix[4];
    } else {
        // Warm (torches, lanterns, glowstone, lava, redstone lamps)
        mix_val = pt_params.light_mix[0];
    }
    return em * fmaxf(mix_val, 0.0f);
}

__device__ __forceinline__ float3 block_light_tint(uint32_t light_source) {
    // Cool lights: SoulTorch (2), SoulLantern (4), SeaLantern (5)
    if (light_source == 2u || light_source == 4u) {
        return f3(0.45f, 0.95f, 1.15f);
    }
    if (light_source == 5u) {
        return f3(0.78f, 0.98f, 1.05f);
    }
    // Neutral white: EndRod (10), Froglight (8)
    if (light_source == 10u || light_source == 8u) {
        return f3(1.05f, 0.98f, 0.92f);
    }
    // Warm amber: Torch (1), Lantern (3), Glowstone (6), RedstoneLamp (7), Shroomlight (9), Fire/Lava (11)
    return f3(1.18f, 0.80f, 0.45f);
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

// Soft sun disk cone sampling (~0.8 deg angular radius) for natural penumbras and reflections.
static constexpr float PT_SUN_HALF_ANGLE_RAD = 0.014f;
__device__ __forceinline__ float3 sample_sun_cone(float3 sun_dir, uint32_t& rng) {
    float3 st, sb;
    build_onb(sun_dir, st, sb);
    float sr = PT_SUN_HALF_ANGLE_RAD * sqrtf(randf(rng));
    float sp = 2.0f * PT_PI * randf(rng);
    return normalize3(sun_dir + st * (sr * cosf(sp)) + sb * (sr * sinf(sp)));
}

// ---------------------------------------------------------------------------
// Atlas sampling (crisp Minecraft pixel art with local UV tiling inside tile)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 atlas_pixel_coords(float u, float v, float tile_id_f) {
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
    return make_float2(px, py);
}

__device__ __forceinline__ float4 sample_atlas(float u, float v, float tile_id_f) {
    if (!pt_params.atlas_rgba || pt_params.atlas_width == 0 || pt_params.atlas_height == 0) {
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    float2 p = atlas_pixel_coords(u, v, tile_id_f);
    int ix = min(max(int(p.x), 0), (int)pt_params.atlas_width - 1);
    int iy = min(max(int(p.y), 0), (int)pt_params.atlas_height - 1);
    uchar4 c = pt_params.atlas_rgba[iy * (int)pt_params.atlas_width + ix];
    const float inv = 1.0f / 255.0f;
    return make_float4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

__device__ __forceinline__ float4 sample_atlas_tex_raw(
    cudaTextureObject_t tex,
    float u,
    float v,
    float tile_id_f)
{
    float2 p = atlas_pixel_coords(u, v, tile_id_f);
    return tex2D<float4>(tex, p.x + 0.5f, p.y + 0.5f);
}

__device__ __forceinline__ float4 sample_entity_skin(float u, float v, uint32_t skin_layer) {
    if (!pt_params.entity_skins_rgba || skin_layer >= pt_params.entity_skin_count) {
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    int ix = min(max(int(floorf(clampf(u, 0.0f, 0.9999f) * 64.0f)), 0), 63);
    int iy = min(max(int(floorf(clampf(v, 0.0f, 0.9999f) * 64.0f)), 0), 63);
    size_t idx = (size_t)skin_layer * 64u * 64u + (size_t)iy * 64u + (size_t)ix;
    uchar4 c = pt_params.entity_skins_rgba[idx];
    const float inv = 1.0f / 255.0f;
    return make_float4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

// Constructs a right-handed tangent basis from triangle positions and UVs.
__device__ __forceinline__ void compute_tangent_frame(
    float3 p0, float3 p1, float3 p2,
    float u0, float v0, float u1, float v1, float u2, float v2,
    float3 n,
    float3& out_t, float3& out_b)
{
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float du1 = u1 - u0;
    float dv1 = v1 - v0;
    float du2 = u2 - u0;
    float dv2 = v2 - v0;
    float det = du1 * dv2 - du2 * dv1;
    if (fabsf(det) > 1e-8f) {
        float inv_det = 1.0f / det;
        float3 t = (e1 * dv2 - e2 * dv1) * inv_det;
        t = t - n * dot3(t, n);
        if (dot3(t, t) > 1e-8f) {
            out_t = normalize3(t);
            out_b = normalize3(cross3(n, out_t));
            return;
        }
    }
    build_onb(n, out_t, out_b);
}

// ---------------------------------------------------------------------------
// GGX Microfacet BRDF + Fresnel Schlick + Balance-Heuristic MIS
// ---------------------------------------------------------------------------
__device__ __forceinline__ float luminance3(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

__device__ __forceinline__ float3 fresnel_schlick(float cos_theta, float3 f0) {
    float t = powf(clampf(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
    return f0 + (f3(1.0f, 1.0f, 1.0f) - f0) * t;
}

__device__ __forceinline__ float D_GGX(float ndh, float alpha) {
    float a2 = alpha * alpha;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / fmaxf(PT_PI * denom * denom, 1e-7f);
}

__device__ __forceinline__ float G1_Smith_GGX(float ndx, float alpha) {
    float a2 = alpha * alpha;
    float k = a2;
    return (2.0f * ndx) / fmaxf(ndx + sqrtf(k + (1.0f - k) * ndx * ndx), 1e-6f);
}

__device__ __forceinline__ float G_Smith_GGX(float ndv, float ndl, float alpha) {
    return G1_Smith_GGX(ndv, alpha) * G1_Smith_GGX(ndl, alpha);
}

__device__ __forceinline__ float3 eval_ggx_brdf(
    float3 n, float3 v, float3 l,
    float3 albedo, float metallic, float3 f0, float alpha)
{
    float ndl = clampf(dot3(n, l), 0.0f, 1.0f);
    float ndv = clampf(dot3(n, v), 1e-4f, 1.0f);
    if (ndl <= 0.0f) return f3(0.0f, 0.0f, 0.0f);
    float3 h = normalize3(v + l);
    float ndh = clampf(dot3(n, h), 0.0f, 1.0f);
    float vdh = clampf(dot3(v, h), 0.0f, 1.0f);
    float3 F = fresnel_schlick(vdh, f0);
    float D = D_GGX(ndh, alpha);
    float G = G_Smith_GGX(ndv, ndl, alpha);
    float3 spec = F * (D * G / fmaxf(4.0f * ndv * ndl, 1e-6f));
    float3 kd = (f3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metallic);
    float3 diff = kd * albedo * PT_INV_PI;
    return diff + spec;
}

__device__ __forceinline__ float3 sample_ggx_half_vector(float3 n, float alpha, float u1, float u2) {
    float a2 = alpha * alpha;
    float cos_theta = sqrtf((1.0f - u1) / fmaxf(1.0f + (a2 - 1.0f) * u1, 1e-6f));
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * PT_PI * u2;
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * (sin_theta * cosf(phi)) + b * (sin_theta * sinf(phi)) + n * cos_theta);
}

__device__ __forceinline__ float pdf_ggx_dir(float3 n, float3 v, float3 l, float alpha) {
    float ndl = dot3(n, l);
    if (ndl <= 0.0f) return 0.0f;
    float3 h = normalize3(v + l);
    float ndh = clampf(dot3(n, h), 0.0f, 1.0f);
    float vdh = fmaxf(dot3(v, h), 1e-5f);
    return (D_GGX(ndh, alpha) * ndh) / (4.0f * vdh);
}

__device__ __forceinline__ float balance_heuristic(float pdf_a, float pdf_b) {
    float denom = pdf_a + pdf_b;
    return (denom > 1e-8f) ? (pdf_a / denom) : 0.0f;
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
// Physical Rayleigh/Mie Sky + Procedural/Vanilla Clouds + Sun Disk
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sample_cloud_density(float2 cloud_uv, bool vanilla) {
    float cov = clampf(pt_params.cloud_coverage + clampf(pt_params.weather_rain, 0.0f, 1.0f) * 0.30f, 0.0f, 1.0f);
    if (cov <= 0.01f || pt_params.cloud_density <= 0.001f) return 0.0f;
    if (vanilla) {
        // Blocky Minecraft-style flat cloud plane
        float bx = floorf(cloud_uv.x * 2.2f);
        float bz = floorf(cloud_uv.y * 2.2f);
        float n = hash21_f(bx, bz) * 0.7f + value_noise2(bx * 0.25f, bz * 0.25f) * 0.3f;
        float thresh = 1.0f - cov * 0.75f;
        return (n > thresh) ? clampf(pt_params.cloud_density * 0.9f, 0.0f, 1.0f) : 0.0f;
    }
    float low = fbm_cloud(cloud_uv.x * 0.65f, cloud_uv.y * 0.65f);
    float high = fbm_cloud(cloud_uv.x * 1.45f + 23.1f, cloud_uv.y * 1.45f - 11.7f) * 0.35f;
    float base = low * 0.75f + high;
    float thresh = 1.0f - cov * 0.88f;
    float shape = smoothstepf(thresh - 0.14f, thresh + 0.18f, base);
    return clampf(shape * pt_params.cloud_density, 0.0f, 1.0f);
}

__device__ __forceinline__ float eval_cloud_transmittance(float3 pos, float3 sun_dir) {
    if (sun_dir.y <= 0.02f || pt_params.cloud_coverage <= 0.01f || pt_params.cloud_density <= 0.001f) {
        return 1.0f;
    }
    float cloud_alt = pt_params.vanilla ? 192.0f : 260.0f;
    float t_hit = (cloud_alt - pos.y) / fmaxf(sun_dir.y, 0.08f);
    if (t_hit <= 0.0f) return 1.0f;
    float wind_rad = pt_params.wind_direction_deg * (PT_PI / 180.0f);
    float drift = pt_params.time_secs * (0.012f + pt_params.wind_strength * 0.018f);
    float2 uv = make_float2(
        (pos.x + sun_dir.x * t_hit) * 0.0022f + cosf(wind_rad) * drift,
        (pos.z + sun_dir.z * t_hit) * 0.0022f + sinf(wind_rad) * drift);
    float d = sample_cloud_density(uv, pt_params.vanilla != 0u);
    return expf(-d * (pt_params.vanilla ? 0.85f : 1.15f));
}

__device__ __forceinline__ float3 eval_sky(float3 dir, bool include_sun_disk) {
    float3 d = normalize3(dir);
    float3 sun = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
    float3 zenith = f3(pt_params.sky_zenith[0], pt_params.sky_zenith[1], pt_params.sky_zenith[2]);
    float3 horizon = f3(pt_params.sky_horizon[0], pt_params.sky_horizon[1], pt_params.sky_horizon[2]);
    float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);

    float elev = clampf(d.y, 0.0f, 1.0f);
    float3 sky = lerp3(horizon, zenith, powf(elev, 0.52f)) * fmaxf(pt_params.light_mix[1], 0.0f);

    // Slightly darken ground hemisphere bounce so below-horizon rays stay physically grounded
    if (d.y < 0.0f) {
        sky = horizon * (0.28f + 0.12f * (1.0f + clampf(d.y, -1.0f, 0.0f))) * fmaxf(pt_params.light_mix[1], 0.0f);
    }

    // Subtle Mie glow around the sun
    float cos_sun = clampf(dot3(d, sun), 0.0f, 1.0f);
    float rain = clampf(pt_params.weather_rain, 0.0f, 1.0f);
    float day_vis = smoothstepf(-0.12f, 0.12f, sun.y);
    float mie = powf(cos_sun, 16.0f) * 0.45f * day_vis * (1.0f - 0.7f * rain);
    sky = sky + sun_col * (mie * pt_params.sun_intensity * 0.25f * fmaxf(pt_params.light_mix[0], 0.0f));

    if (include_sun_disk && sun.y > -0.08f) {
        float disk = smoothstepf(0.99935f, 0.99975f, cos_sun);
        sky = sky + sun_col * (disk * pt_params.sun_intensity * 9.0f * (1.0f - 0.85f * rain) * fmaxf(pt_params.light_mix[0], 0.0f));
    }

    // Multi-layer procedural / blocky Vanilla clouds
    if (d.y > 0.03f && pt_params.cloud_coverage > 0.01f && pt_params.cloud_density > 0.001f) {
        float wind_rad = pt_params.wind_direction_deg * (PT_PI / 180.0f);
        float drift = pt_params.time_secs * (0.012f + pt_params.wind_strength * 0.018f);
        float dist = 1.0f / fmaxf(d.y, 0.06f);
        float2 uv = make_float2(
            d.x * dist * 0.42f + cosf(wind_rad) * drift,
            d.z * dist * 0.42f + sinf(wind_rad) * drift);
        float c_dens = sample_cloud_density(uv, pt_params.vanilla != 0u);
        if (c_dens > 0.001f) {
            float horizon_fade = smoothstepf(0.03f, 0.22f, d.y);
            float alpha = clampf(c_dens * horizon_fade * 0.88f, 0.0f, 0.94f);
            float sun_lit = 0.35f + 0.65f * day_vis;
            float silver = powf(cos_sun, 8.0f) * 0.45f * day_vis * (1.0f - rain);
            float3 cloud_col = lerp3(
                horizon * (0.65f - 0.25f * rain),
                lerp3(f3(0.92f, 0.94f, 0.98f), sun_col, 0.28f),
                sun_lit) + sun_col * silver;
            if (pt_params.vanilla != 0u) {
                cloud_col = lerp3(f3(0.28f, 0.30f, 0.36f), f3(0.98f, 0.98f, 0.98f), sun_lit * (1.0f - 0.45f * rain));
            }
            sky = lerp3(sky, cloud_col, alpha);
        }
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
    float roughness;   // GGX alpha = max(0.02, (1 - smoothness)^2)
    float metallic;    // 0 = dielectric, 1 = conductor
    float3 f0;         // specular reflectance at normal incidence
    float sss;         // LabPBR porosity/subsurface hint [0,1]
    float emissive_area;
    float block_light; // baked Minecraft block light [0..15]
    uint32_t light_source; // encoded SceneLight id (1..12, 0=none)
    uint32_t flags;
    uint32_t is_entity;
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

// The diagonal across the Java world border is about 85 million blocks.
// OptiX bounds traversal to the resident scene, including region LOD meshes.
static constexpr float WORLD_RAY_MAX = 1.0e8f;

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

    // Adaptive Sampling: after >= 8 accumulated samples, skip pixels whose RSE < threshold.
    if (pt_params.adaptive_sampling != 0u && pt_params.reset_history == 0u &&
        pt_params.accum_samples >= 8u && pt_params.accum_var != nullptr) {
        float4 v = pt_params.accum_var[pixel_idx];
        float n = v.z;
        if (n >= 8.0f) {
            float var_l = fmaxf(v.y, 0.0f) / fmaxf(n - 1.0f, 1.0f);
            float rse = sqrtf(var_l / n) / fmaxf(v.x, 0.05f);
            if (rse < pt_params.adaptive_threshold) {
                // Sentinel w = 0.0 tells accum_blend_kernel to preserve existing d_accum pixel.
                pt_params.beauty_out[pixel_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                return;
            }
        }
    }

    uint32_t rng = pixel_idx * 1973u + pt_params.frame_index * 9277u + 26699u;
    pcg_hash(rng);

    const float3 cam_origin = f3(pt_params.camera_pos[0], pt_params.camera_pos[1], pt_params.camera_pos[2]);
    const float3 prev_cam_origin = f3(pt_params.prev_camera_pos[0], pt_params.prev_camera_pos[1], pt_params.prev_camera_pos[2]);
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

        // Camera Shutter Motion Blur: temporal jitter between prev and current camera.
        if (pt_params.motion_blur_shutter > 1e-4f && pt_params.reset_history == 0u) {
            float tj = randf(rng) * clampf(pt_params.motion_blur_shutter, 0.0f, 1.0f);
            if (tj > 1e-4f) {
                float4 pp_near = mul_mat4_vec4(pt_params.prev_inv_view_proj, make_float4(ndc_x, ndc_y, 1.0f, 1.0f));
                float4 pp_far  = mul_mat4_vec4(pt_params.prev_inv_view_proj, make_float4(ndc_x, ndc_y, 0.1f, 1.0f));
                if (fabsf(pp_near.w) > 1e-5f && fabsf(pp_far.w) > 1e-5f) {
                    float3 pwn = f3(pp_near.x, pp_near.y, pp_near.z) / pp_near.w;
                    float3 pwf = f3(pp_far.x,  pp_far.y,  pp_far.z)  / pp_far.w;
                    float3 prev_dir = normalize3(pwf - pwn);
                    ray_orig = lerp3(wn, pwn + (prev_cam_origin - prev_cam_origin), tj);
                    ray_dir = normalize3(lerp3(ray_dir, prev_dir, tj));
                }
            }
        }

        // Physical Thin-Lens Depth of Field with polygonal aperture blades (uniform area sampling).
        if (pt_params.dof_enabled != 0u && pt_params.dof_f_stop > 0.1f && pt_params.dof_focal_distance > 0.1f) {
            float focus_dist = pt_params.dof_focal_distance;
            // focal_length / (2 * f_stop) scaled cleanly for Minecraft block units
            float aperture_r = clampf(0.35f / fmaxf(pt_params.dof_f_stop, 0.25f), 0.0f, 0.65f);
            uint32_t blades = max(3u, min(pt_params.dof_aperture_blades, 12u));
            float u_r = sqrtf(randf(rng));
            float u_a = randf(rng);
            float sector = (2.0f * PT_PI) / float(blades);
            float idx_b = floorf(u_a * float(blades));
            float frac = u_a * float(blades) - idx_b;
            float a0 = idx_b * sector;
            float a1 = a0 + sector;
            float vx = cosf(a0) * (1.0f - frac) + cosf(a1) * frac;
            float vy = sinf(a0) * (1.0f - frac) + sinf(a1) * frac;
            float lx = vx * u_r * aperture_r;
            float ly = vy * u_r * aperture_r;
            float3 focal_pt = ray_orig + ray_dir * focus_dist;
            float3 cam_r, cam_u;
            build_onb(ray_dir, cam_r, cam_u);
            ray_orig = ray_orig + cam_r * lx + cam_u * ly;
            ray_dir = normalize3(focal_pt - ray_orig);
        }

        float3 primary_orig = ray_orig;
        float3 primary_dir = ray_dir;
        float primary_hit_t = 220.0f;

        float3 throughput = f3(1.0f, 1.0f, 1.0f);
        float3 sample_rad = f3(0.0f, 0.0f, 0.0f);
        bool specular_bounce = true;
        float prev_bsdf_pdf = 0.0f;
        bool in_water = false;
        uint32_t glass_passes = 0u;
        static constexpr uint32_t MAX_GLASS_PASSES = 8u;
        uint32_t bounce = 0u;
        const uint32_t max_total_steps = max_bounces + MAX_GLASS_PASSES + 2u;

        for (uint32_t step = 0u; step < max_total_steps && bounce < max_bounces; ++step) {
            RadiancePayload pay{};
            pay.hit = 0;
            uint32_t p0, p1;
            pack_ptr(&pay, p0, p1);

            optixTrace(
                pt_params.scene,
                ray_orig,
                ray_dir,
                (step == 0u) ? 1e-3f : 1e-4f,
                WORLD_RAY_MAX,
                0.0f,
                OptixVisibilityMask(0xff),
                OPTIX_RAY_FLAG_NONE,
                0, // radiance SBT offset
                2, // stride
                0, // radiance miss index
                p0, p1);

            // Apply Beer-Lambert absorption for rays traveling through water only (never thin glass).
            if (pay.hit && in_water) {
                float dist = fmaxf(pay.t, 0.0f);
                float3 sigma_a = f3(0.42f, 0.14f, 0.08f);
                throughput = throughput * f3(
                    expf(-sigma_a.x * dist),
                    expf(-sigma_a.y * dist),
                    expf(-sigma_a.z * dist));
            }

            if (!pay.hit) {
                float3 sky = eval_sky(ray_dir, specular_bounce || bounce == 0u);
                // Gently lift indirect sky bounce energy so shadowed terrain retains crisp Minecraft detail.
                if (bounce > 0u && !specular_bounce) {
                    sky = sky * 1.45f + f3(0.03f, 0.04f, 0.06f);
                }
                if (glass_passes > 0u) {
                    sky = clamp3(sky, 0.0f, 6.0f);
                }
                sample_rad = sample_rad + throughput * sky;
                if (step == 0u && s == 0u) {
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

            if (step == 0u && s == 0u) {
                got_primary_hit = true;
                primary_hit_t = fminf(pay.t, 220.0f);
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

            // Emissive contribution with balance-heuristic MIS matching power CDF PDF
            if (dot3(pay.emission, pay.emission) > 1e-6f) {
                float3 mixed_em = apply_emissive_light_mix(pay.emission, pay.light_source);
                if (specular_bounce || bounce == 0u || pt_params.emissive_count == 0u || pt_params.emissive_total_power <= 1e-6f) {
                    sample_rad = sample_rad + throughput * mixed_em;
                } else {
                    float cos_l = fmaxf(fabsf(dot3(pay.geo_normal, ray_dir)), 0.01f);
                    float area = fmaxf(pay.emissive_area, 1e-4f);
                    float tri_power = fmaxf(area * luminance3(pay.emission), 1e-5f);
                    float p_tri = clampf(tri_power / pt_params.emissive_total_power, 1e-6f, 1.0f);
                    float pdf_light = p_tri * (pay.t * pay.t) / (area * cos_l);
                    float w_bsdf = balance_heuristic(prev_bsdf_pdf, pdf_light);
                    sample_rad = sample_rad + throughput * mixed_em * w_bsdf;
                }
            }

            const bool is_water = (pay.flags & PT_MAT_WATER) != 0u;
            const bool is_glass = (pay.flags & PT_MAT_GLASS) != 0u;

            if (is_glass) {
                // Architectural thin glass: Schlick Fresnel (IOR 1.5) reflection + straight-through
                // transmission tinted by glass color, WITHOUT consuming diffuse bounce budget
                // (up to MAX_GLASS_PASSES) and without Beer-Lambert distance absorption.
                float cosi = clampf(-dot3(ray_dir, n), 0.0f, 1.0f);
                constexpr float ior = 1.50f;
                constexpr float r0 = ((1.0f - ior) / (1.0f + ior)) * ((1.0f - ior) / (1.0f + ior));
                float fresnel = clampf(r0 + (1.0f - r0) * powf(1.0f - cosi, 5.0f), 0.04f, 0.88f);
                float3 glass_tint = lerp3(f3(1.0f, 1.0f, 1.0f), pay.albedo, clampf(pay.alpha * 0.75f, 0.05f, 0.75f));

                // Sun specular glint on glass (soft sun disk cone)
                float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
                if (sun_dir.y > -0.04f && dot3(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = powf(fmaxf(dot3(n, hvec), 0.0f), 128.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
                        float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);
                        float3 glint = sun_col * sun_tr * (spec * pt_params.sun_intensity * 1.1f);
                        float glint_max = (pt_params.dof_enabled != 0u) ? 16.0f : 4.0f;
                        sample_rad = sample_rad + throughput * clamp3(glint, 0.0f, glint_max);
                    }
                }

                if (glass_passes < MAX_GLASS_PASSES) {
                    ++glass_passes;
                    // Smooth Fresnel reflection vs straight-through pass-through
                    if (randf(rng) < fresnel * 0.65f) {
                        // Subtle sky/env reflection without full stochastic firefly spikes
                        float3 refl_dir = normalize3(reflect3(ray_dir, n));
                        if (dot3(refl_dir, geo_n) <= 0.0f) {
                            refl_dir = normalize3(reflect3(ray_dir, geo_n));
                        }
                        ray_dir = refl_dir;
                        ray_orig = offset_ray(pay.pos, geo_n);
                        throughput = throughput * clampf(0.85f, 0.0f, 1.0f);
                        specular_bounce = true;
                        ++bounce;
                    } else {
                        // Straight-through transmission: do NOT consume diffuse bounce budget
                        ray_orig = offset_ray(pay.pos, -geo_n);
                        throughput = throughput * glass_tint;
                        specular_bounce = true;
                    }
                    continue;
                }
                // Past pass-through limit: terminate cleanly instead of turning black
                sample_rad = sample_rad + throughput * clamp3(eval_sky(ray_dir, false) * 0.35f, 0.0f, 2.0f);
                break;
            }

            if (is_water) {
                n = perturb_water_normal(pay.pos, n, pt_params.time_secs);
                // Keep perturbed normal in the same hemisphere as the incoming ray to avoid grazing TIR traps.
                if (dot3(n, -ray_dir) < 0.04f) {
                    n = normalize3(lerp3(n, geo_n, 0.5f));
                }
                const bool entering = !in_water;
                const float ior = 1.333f;
                const float eta = entering ? (1.0f / ior) : ior;
                float cosi = clampf(-dot3(ray_dir, n), 0.0f, 1.0f);
                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float fresnel = r0 + (1.0f - r0) * powf(1.0f - cosi, 5.0f);
                fresnel = clampf(fresnel * fmaxf(pt_params.water_reflection, 0.2f) + 0.04f, 0.04f, 0.96f);

                float3 surface_tint = lerp3(f3(0.82f, 0.94f, 0.98f), pay.albedo, 0.15f);

                // Direct sun glint on water (sampled across soft sun disk cone)
                float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
                if (entering && sun_dir.y > -0.04f && dot3(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = powf(fmaxf(dot3(n, hvec), 0.0f), 96.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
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
                    in_water = !in_water;
                    throughput = throughput * surface_tint;
                }
                specular_bounce = true;
                ++bounce;
                continue;
            }

            // Diffuse / LabPBR GGX Microfacet surface
            float3 albedo = pay.albedo;
            float3 view_dir = -ray_dir;
            float alpha = clampf(pay.roughness, 0.02f, 1.0f);
            float metallic = clampf(pay.metallic, 0.0f, 1.0f);
            float3 f0 = pay.f0;
            float ndv = clampf(dot3(n, view_dir), 1e-4f, 1.0f);
            float3 f_view = fresnel_schlick(ndv, f0);
            float spec_e = luminance3(f_view);
            float diff_e = luminance3(albedo) * (1.0f - metallic) * (1.0f - spec_e);
            float p_spec = clampf(spec_e / fmaxf(spec_e + diff_e, 1e-5f), (metallic > 0.5f) ? 0.5f : 0.05f, 0.95f);

            // Local block-light GI fill on primary diffuse hits so interiors lit by sea lanterns,
            // torches, glowstone, lava, and redstone lamps stay cleanly illuminated even when
            // distant world emissives dominate the global power CDF.
            if (bounce == 0u && pay.block_light > 0.5f && dot3(pay.emission, pay.emission) < 1e-4f) {
                float bl_n = clampf(pay.block_light / 15.0f, 0.0f, 1.0f);
                float bl_curve = powf(bl_n, 2.1f);
                float3 bl_col = apply_emissive_light_mix(block_light_tint(pay.light_source) * bl_curve, pay.light_source);
                sample_rad = sample_rad + throughput * albedo * (1.0f - metallic) * bl_col * 1.45f;
            }

            // Direct Sun Next Event Estimation (soft ~0.8 deg disk cone) with GGX BRDF, cloud shadow & caustics
            float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
            if (sun_dir.y > -0.06f) {
                float3 s_jitter = sample_sun_cone(sun_dir, rng);
                float ndl = dot3(n, s_jitter);
                if (ndl > 0.0f) {
                    float3 tr = trace_shadow_transmittance(offset_ray(pay.pos, geo_n), s_jitter, WORLD_RAY_MAX);
                    float cloud_tr = eval_cloud_transmittance(pay.pos, s_jitter);
                    float caustic_boost = 1.0f;
                    if (in_water && pt_params.caustics_strength > 0.001f) {
                        caustic_boost = 1.0f + eval_water_caustics(pay.pos, pt_params.time_secs) * pt_params.caustics_strength;
                    }
                    float rain_att = 1.0f - 0.72f * clampf(pt_params.weather_rain, 0.0f, 1.0f);
                    float sun_mix = fmaxf(pt_params.light_mix[0], 0.0f);
                    float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);
                    float3 brdf = eval_ggx_brdf(n, view_dir, s_jitter, albedo, metallic, f0, alpha);
                    sample_rad = sample_rad + throughput * brdf * sun_col * tr * (ndl * pt_params.sun_intensity * 3.1f * rain_att * cloud_tr * caustic_boost * sun_mix);
                }
            }

            // Emissive Triangle Next Event Estimation via Power CDF (4 stratified samples) with balance-heuristic MIS
            if (pt_params.emissive_count > 0u && pt_params.emissive_cdf != nullptr && pt_params.emissive_total_power > 1e-6f) {
                static constexpr uint32_t NEE_SAMPLES = 4u;
                const float inv_nee = 1.0f / float(NEE_SAMPLES);
                float3 nee_sum = f3(0.0f, 0.0f, 0.0f);
                for (uint32_t ni = 0u; ni < NEE_SAMPLES; ++ni) {
                    float u_cdf = (float(ni) + randf(rng)) * inv_nee;
                    uint32_t li = sample_emissive_cdf(u_cdf, pt_params.emissive_cdf, pt_params.emissive_count, pt_params.emissive_total_power);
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
                    if (dist2 > 1e-4f && dist2 < 96.0f * 96.0f) {
                        float dist = sqrtf(dist2);
                        float3 ldir = to_l / dist;
                        float ndl = dot3(n, ldir);
                        float lnd = fabsf(dot3(ln, ldir));
                        if (ndl > 0.01f && lnd > 0.01f) {
                            float3 orig_sh = offset_ray(pay.pos, geo_n);
                            float3 tr = trace_shadow_transmittance(orig_sh, ldir, fmaxf(dist * 0.985f, 1e-3f));
                            if (dot3(tr, tr) > 1e-5f) {
                                float p_tri = clampf(tri.power / pt_params.emissive_total_power, 1e-6f, 1.0f);
                                float pdf_light = p_tri * fmaxf(dist2, 0.08f) / fmaxf(lnd * tri.area, 1e-6f);
                                float pdf_diff = ndl * PT_INV_PI;
                                float pdf_spec = pdf_ggx_dir(n, view_dir, ldir, alpha);
                                float pdf_bsdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                                float w_nee = balance_heuristic(pdf_light, pdf_bsdf);

                                float3 brdf = eval_ggx_brdf(n, view_dir, ldir, albedo, metallic, f0, alpha);
                                float3 em = apply_emissive_light_mix(f3(tri.emission[0], tri.emission[1], tri.emission[2]), 0u);
                                float3 contrib = throughput * brdf * em * tr * (ndl * w_nee / fmaxf(pdf_light, 1e-6f));
                                nee_sum = nee_sum + clamp3(contrib, 0.0f, 32.0f);
                            }
                        }
                    }
                }
                sample_rad = sample_rad + nee_sum * inv_nee;
            }

            // Choose indirect bounce lobe: GGX specular or cosine-weighted diffuse
            float u_lobe = randf(rng);
            float3 next_dir;
            bool is_trans = false;
            if (u_lobe < p_spec) {
                float3 hvec = sample_ggx_half_vector(n, alpha, randf(rng), randf(rng));
                next_dir = normalize3(reflect3(ray_dir, hvec));
                float ndl = dot3(n, next_dir);
                if (ndl <= 0.001f || dot3(next_dir, geo_n) <= 0.0f) {
                    break;
                }
                float vdh = fmaxf(dot3(view_dir, hvec), 1e-5f);
                float ndh = fmaxf(dot3(n, hvec), 1e-5f);
                float3 F = fresnel_schlick(vdh, f0);
                float G = G_Smith_GGX(ndv, ndl, alpha);
                float weight_num = G * vdh;
                float weight_den = fmaxf(ndv * ndh, 1e-6f);
                throughput = throughput * F * (weight_num / weight_den) / p_spec;
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = (alpha < 0.08f);
            } else {
                // Subtle leaf/foliage or LabPBR SSS transmission
                float sss_prob = ((pay.flags & PT_MAT_FOLIAGE) != 0u) ? 0.28f : (pay.sss * 0.22f);
                if (sss_prob > 0.02f && randf(rng) < sss_prob) {
                    next_dir = sample_cosine_hemisphere(-n, randf(rng), randf(rng));
                    is_trans = true;
                } else {
                    next_dir = sample_cosine_hemisphere(n, randf(rng), randf(rng));
                    if (dot3(next_dir, geo_n) <= 0.0f) {
                        next_dir = normalize3(reflect3(next_dir, geo_n));
                    }
                }
                float ndl = fmaxf(fabsf(dot3(n, next_dir)), 1e-4f);
                float3 kd = (f3(1.0f, 1.0f, 1.0f) - f_view) * (1.0f - metallic);
                throughput = throughput * kd * albedo / fmaxf(1.0f - p_spec, 1e-4f);
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = is_trans ? 0.0f : pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = false;
            }

            // Russian roulette after bounce 1
            if (bounce >= 1u) {
                float p = clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.1f, 0.92f);
                if (randf(rng) > p) break;
                throughput = throughput / p;
            }

            ray_orig = offset_ray(pay.pos, is_trans ? -geo_n : geo_n);
            ray_dir = next_dir;
            ++bounce;
        }

        // Volumetric height-fog single scattering & god rays (quadratic physical curve so 0.01 is faint haze, 0.25 mist, 1.0 dense)
        uint32_t fog_steps = min(pt_params.volumetric_fog_steps, 16u);
        float fd = clampf(pt_params.fog_density, 0.0f, 2.0f);
        float base_fog = fd * fd * 0.004f * (1.0f + clampf(pt_params.weather_intensity, 0.0f, 1.5f) * 1.4f);
        if (fog_steps > 0u && base_fog > 1e-6f && primary_hit_t > 0.2f) {
            float3 sun_dir = normalize3(f3(pt_params.sun_dir[0], pt_params.sun_dir[1], pt_params.sun_dir[2]));
            if (sun_dir.y > -0.05f) {
                float3 sun_col = f3(pt_params.sun_color[0], pt_params.sun_color[1], pt_params.sun_color[2]);
                float march_max = fminf(primary_hit_t, 180.0f);
                float dt = march_max / float(fog_steps);
                float phase = phase_hg(dot3(primary_dir, sun_dir), 0.62f);
                float rain_att = 1.0f - 0.55f * clampf(pt_params.weather_rain, 0.0f, 1.0f);
                float sun_mix = fmaxf(pt_params.light_mix[0], 0.0f);
                float trans = 1.0f;
                float3 scatter = f3(0.0f, 0.0f, 0.0f);
                for (uint32_t k = 0u; k < fog_steps; ++k) {
                    float t_s = (float(k) + randf(rng)) * dt;
                    float3 p_s = primary_orig + primary_dir * t_s;
                    float height_atten = expf(-fmaxf(p_s.y - 62.0f, 0.0f) * 0.032f);
                    float sigma = base_fog * height_atten;
                    if (sigma > 1e-6f) {
                        float3 tr_sun = trace_shadow_transmittance(p_s, sun_dir, WORLD_RAY_MAX);
                        float tr_cloud = eval_cloud_transmittance(p_s, sun_dir);
                        scatter = scatter + sun_col * tr_sun * (trans * sigma * dt * phase * tr_cloud * pt_params.sun_intensity * rain_att * sun_mix);
                        trans *= expf(-sigma * dt);
                    }
                }
                sample_rad = sample_rad * trans + scatter;
            }
        }

        // Preserve HDR highlights for crisp polygonal DoF bokeh while still clamping extreme fireflies.
        float sample_clamp = (pt_params.dof_enabled != 0u) ? 96.0f : 24.0f;
        accum_radiance = accum_radiance + clamp3(sample_rad, 0.0f, sample_clamp);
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

    float block_light = float((v0.normal_ao_light >> 16) & 15u);
    uint32_t flags = (v0.normal_ao_light >> 24) & 15u;
    uint32_t light_source = (v0.normal_ao_light >> 28) & 15u;
    float4 tex = ((flags & PT_MAT_LOD) != 0u)
        ? make_float4(1.0f, 1.0f, 1.0f, 1.0f)
        : sample_atlas(u, v, tile_id);

    float3 raw_geo = cross3(p1 - p0, p2 - p0);
    float raw_geo_len = sqrtf(dot3(raw_geo, raw_geo));
    float3 vert_n = decode_vertex_normal(v0.normal_ao_light);
    float3 geo_n = (raw_geo_len > 1e-6f) ? (raw_geo / raw_geo_len) : vert_n;
    float3 normal = (dot3(vert_n, vert_n) > 0.1f && (flags & PT_MAT_FOLIAGE) == 0u && (flags & PT_MAT_LOD) == 0u)
        ? vert_n
        : geo_n;

    float3 albedo = f3(tex.x, tex.y, tex.z) * tint;
    float roughness = 0.85f;
    float metallic = 0.0f;
    float3 f0 = f3(0.04f, 0.04f, 0.04f);
    float sss = 0.0f;
    float3 emission = (emissive > 0.01f) ? (albedo * (emissive * PT_EMISSIVE_SCALE)) : f3(0.0f, 0.0f, 0.0f);

    if ((flags & PT_MAT_LOD) == 0u && (flags & PT_MAT_WATER) == 0u) {
        // LabPBR 1.3 Normal Map: RG -> tangent-space normal perturbation (reconstruct Z)
        if (pt_params.has_normal_atlas != 0u) {
            float4 n_raw = sample_atlas_tex_raw(pt_params.atlas_normal_tex, u, v, tile_id);
            float nx = n_raw.x * 2.0f - 1.0f;
            float ny = n_raw.y * 2.0f - 1.0f;
            float nz = sqrtf(fmaxf(1.0f - nx * nx - ny * ny, 0.0f));
            float3 T, B;
            compute_tangent_frame(
                p0, p1, p2,
                v0.uv_tile[0], v0.uv_tile[1],
                v1.uv_tile[0], v1.uv_tile[1],
                v2.uv_tile[0], v2.uv_tile[1],
                normal, T, B);
            float3 perturbed = normalize3(T * nx + B * ny + normal * nz);
            if (dot3(perturbed, geo_n) > 0.05f) {
                normal = perturbed;
            }
        }

        // LabPBR 1.3 Specular Map:
        // R = perceptual smoothness -> alpha = max(0.02, (1 - s)^2)
        // G = F0 / metalness (G >= 230 metallic, < 230 dielectric)
        // B = porosity / SSS hint
        // A = per-texel emission (A < 255 -> emissive radiance boost)
        if (pt_params.has_specular_atlas != 0u) {
            float4 s_raw = sample_atlas_tex_raw(pt_params.atlas_specular_tex, u, v, tile_id);
            float smoothness = clampf(s_raw.x, 0.0f, 1.0f);
            float pr = 1.0f - smoothness;
            roughness = fmaxf(0.02f, pr * pr);

            uint32_t g_u = uint32_t(s_raw.y * 255.0f + 0.5f);
            if (g_u >= 230u) {
                metallic = 1.0f;
                f0 = albedo;
            } else {
                metallic = 0.0f;
                float f0_s = clampf(s_raw.y, 0.02f, 0.90f);
                f0 = f3(f0_s, f0_s, f0_s);
            }

            uint32_t b_u = uint32_t(s_raw.z * 255.0f + 0.5f);
            if (b_u > 64u) {
                sss = float(b_u - 64u) / 191.0f;
            }

            uint32_t a_u = uint32_t(s_raw.w * 255.0f + 0.5f);
            if (a_u < 255u) {
                float em_tex = float(a_u) / 254.0f;
                if (em_tex > 0.01f) {
                    emission = emission + albedo * (em_tex * PT_EMISSIVE_SCALE);
                }
            }
        }

        // Weather wetness, glossy rain puddles & animated raindrop ripple rings on exposed top faces.
        float wet = clampf(fmaxf(pt_params.wetness, pt_params.weather_rain), 0.0f, 1.0f);
        if (geo_n.y > 0.7f && (wet > 0.001f || pt_params.puddle_coverage > 0.001f)) {
            float puddle = puddle_mask(pos, pt_params.puddle_coverage * wet);
            float wet_total = clampf(fmaxf(wet * 0.7f, puddle), 0.0f, 1.0f);
            albedo = albedo * (1.0f - 0.42f * wet_total);
            roughness = roughness + (0.04f - roughness) * fmaxf(puddle, wet * 0.65f);
            if (metallic < 0.5f) {
                float f0_w = f0.x + (0.06f - f0.x) * wet_total;
                f0 = f3(f0_w, f0_w, f0_w);
            }
            if (puddle > 0.1f && pt_params.weather_intensity > 0.01f) {
                normal = rain_ripple_normal(pos, normal, pt_params.time_secs, pt_params.weather_intensity * puddle);
            }
        }
    }

    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pay->hit = 1;
    pay->t = optixGetRayTmax();
    pay->pos = pos;
    pay->normal = normal;
    pay->geo_normal = geo_n;
    pay->albedo = albedo;
    pay->alpha = tex.w;
    pay->roughness = roughness;
    pay->metallic = metallic;
    pay->f0 = f0;
    pay->sss = sss;
    pay->emissive_area = raw_geo_len * 0.5f;
    pay->block_light = block_light;
    pay->light_source = light_source;
    pay->flags = flags;
    pay->is_entity = 0u;
    pay->emission = emission;
}

// ---------------------------------------------------------------------------
// Closest Hit & Any-Hit — Dynamic Entity / Player / Mob Geometry
// ---------------------------------------------------------------------------
extern "C" __global__ void __anyhit__entity_cutout() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const uint32_t i0 = data->indices[prim * 3 + 0];
    const uint32_t i1 = data->indices[prim * 3 + 1];
    const uint32_t i2 = data->indices[prim * 3 + 2];

    const PtEntityVertex& v0 = data->entity_verts[i0];
    if (v0.skin_layer == 0xFFFFFFFFu) {
        return; // untextured mob/box solid geometry
    }
    const PtEntityVertex& v1 = data->entity_verts[i1];
    const PtEntityVertex& v2 = data->entity_verts[i2];
    const float2 bary = optixGetTriangleBarycentrics();
    const float w0 = 1.0f - bary.x - bary.y;
    float u = v0.uv[0] * w0 + v1.uv[0] * bary.x + v2.uv[0] * bary.y;
    float v = v0.uv[1] * w0 + v1.uv[1] * bary.x + v2.uv[1] * bary.y;
    float4 skin = sample_entity_skin(u, v, v0.skin_layer);
    if (skin.w < 0.45f) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __closesthit__entity() {
    const PtHitGroupData* data = reinterpret_cast<const PtHitGroupData*>(optixGetSbtDataPointer());
    const uint32_t prim = optixGetPrimitiveIndex();
    const uint32_t i0 = data->indices[prim * 3 + 0];
    const uint32_t i1 = data->indices[prim * 3 + 1];
    const uint32_t i2 = data->indices[prim * 3 + 2];

    const PtEntityVertex& v0 = data->entity_verts[i0];
    const PtEntityVertex& v1 = data->entity_verts[i1];
    const PtEntityVertex& v2 = data->entity_verts[i2];

    const float2 bary = optixGetTriangleBarycentrics();
    const float w0 = 1.0f - bary.x - bary.y;
    const float w1 = bary.x;
    const float w2 = bary.y;

    float3 p0 = f3(v0.pos[0], v0.pos[1], v0.pos[2]);
    float3 p1 = f3(v1.pos[0], v1.pos[1], v1.pos[2]);
    float3 p2 = f3(v2.pos[0], v2.pos[1], v2.pos[2]);
    float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

    float3 raw_geo = cross3(p1 - p0, p2 - p0);
    float3 geo_n = (dot3(raw_geo, raw_geo) > 1e-12f) ? normalize3(raw_geo) : f3(0.0f, 1.0f, 0.0f);
    float3 vn = f3(
        v0.normal[0] * w0 + v1.normal[0] * w1 + v2.normal[0] * w2,
        v0.normal[1] * w0 + v1.normal[1] * w1 + v2.normal[1] * w2,
        v0.normal[2] * w0 + v1.normal[2] * w1 + v2.normal[2] * w2);
    float3 normal = (dot3(vn, vn) > 1e-6f) ? normalize3(vn) : geo_n;

    float3 vcol = f3(
        v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2,
        v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2,
        v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2);
    float3 albedo = vcol;
    float alpha = v0.color[3] * w0 + v1.color[3] * w1 + v2.color[3] * w2;

    if (v0.skin_layer != 0xFFFFFFFFu) {
        float u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
        float v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
        float4 skin = sample_entity_skin(u, v, v0.skin_layer);
        albedo = f3(skin.x, skin.y, skin.z) * vcol;
        alpha = skin.w;
    }

    // Support HDR emissive entity/particle vertices (color > 1.0 -> glowing embers/fireflies).
    float max_vc = fmaxf(vcol.x, fmaxf(vcol.y, vcol.z));
    float3 ent_emission = (max_vc > 1.0f) ? vcol : f3(0.0f, 0.0f, 0.0f);
    if (max_vc > 1.0f) {
        albedo = clamp3(albedo, 0.0f, 1.0f);
    }

    RadiancePayload* pay = reinterpret_cast<RadiancePayload*>(
        unpack_ptr(optixGetPayload_0(), optixGetPayload_1()));
    pay->hit = 1;
    pay->t = optixGetRayTmax();
    pay->pos = pos;
    pay->normal = normal;
    pay->geo_normal = geo_n;
    pay->albedo = albedo;
    pay->alpha = alpha;
    pay->roughness = 0.72f;
    pay->metallic = 0.0f;
    pay->f0 = f3(0.04f, 0.04f, 0.04f);
    pay->sss = 0.0f;
    pay->emissive_area = 0.0f;
    pay->block_light = 0.0f;
    pay->light_source = 0u;
    pay->flags = 0u;
    pay->is_entity = 1u;
    pay->emission = ent_emission;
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
