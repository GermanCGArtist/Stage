#include <metal_stdlib>
#include <metal_raytracing>
#include "metal_pt.h"

using namespace metal;
using namespace metal::raytracing;

constant float PT_PI = 3.14159265359f;
constant float PT_INV_PI = 0.31830988618f;
constant float PT_EMISSIVE_SCALE = 8.0f;
constant float PT_SUN_HALF_ANGLE_RAD = 0.014f;
constant uint32_t MAX_GLASS_PASSES = 8u;
constant uint32_t NEE_SAMPLES = 4u;

// ---------------------------------------------------------------------------
// Helpers matching path_tracer.cu
// ---------------------------------------------------------------------------
inline float3 load_f3(constant float v[3]) {
    return float3(v[0], v[1], v[2]);
}
inline float3 load_f3_dev(const device float v[3]) {
    return float3(v[0], v[1], v[2]);
}
inline float3 load_f3_t(const thread float v[3]) {
    return float3(v[0], v[1], v[2]);
}
inline float srgb_to_linear_c(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}
inline float luminance3(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}
inline float3 normalize3(float3 v) {
    return v * rsqrt(max(dot(v, v), 1e-18f));
}
inline bool refract3(float3 i, float3 n, float eta, thread float3& out_dir) {
    float cosi = clamp(-dot(i, n), -1.0f, 1.0f);
    float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    if (k < 0.0f) return false;
    out_dir = i * eta + n * (eta * cosi - sqrt(k));
    return true;
}
inline float smoothstepf(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Wachter & Binder (Ray Tracing Gems Ch. 6) integer-ULP ray origin offset.
inline float3 offset_ray(float3 p, float3 n) {
    constexpr float origin = 1.0f / 32.0f;
    constexpr float float_scale = 1.0f / 65536.0f;
    constexpr float int_scale = 256.0f;
    int3 of_i = int3(
        int(int_scale * n.x),
        int(int_scale * n.y),
        int(int_scale * n.z));
    float3 p_i = float3(
        as_type<float>(as_type<int>(p.x) + ((p.x < 0.0f) ? -of_i.x : of_i.x)),
        as_type<float>(as_type<int>(p.y) + ((p.y < 0.0f) ? -of_i.y : of_i.y)),
        as_type<float>(as_type<int>(p.z) + ((p.z < 0.0f) ? -of_i.z : of_i.z)));
    return float3(
        (fabs(p.x) < origin) ? (p.x + float_scale * n.x) : p_i.x,
        (fabs(p.y) < origin) ? (p.y + float_scale * n.y) : p_i.y,
        (fabs(p.z) < origin) ? (p.z + float_scale * n.z) : p_i.z);
}

inline float4 mul_mat4_vec4(constant float m[16], float4 v) {
    return float4(
        m[0] * v.x + m[4] * v.y + m[8]  * v.z + m[12] * v.w,
        m[1] * v.x + m[5] * v.y + m[9]  * v.z + m[13] * v.w,
        m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
        m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w);
}

// ---------------------------------------------------------------------------
// PCG RNG & Sampling
// ---------------------------------------------------------------------------
inline uint32_t pcg_hash(thread uint32_t& state) {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
inline float randf(thread uint32_t& state) {
    return float(pcg_hash(state) >> 8) * (1.0f / 16777216.0f);
}
inline void build_onb(float3 n, thread float3& t, thread float3& b) {
    float3 up = (fabs(n.y) > 0.85f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    t = normalize3(cross(up, n));
    b = cross(n, t);
}
inline float3 sample_cosine_hemisphere(float3 n, float u1, float u2) {
    float r = sqrt(u1);
    float phi = 2.0f * PT_PI * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u1));
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * x + b * y + n * z);
}
inline float3 sample_sun_cone(float3 sun_dir, thread uint32_t& rng) {
    float3 st, sb;
    build_onb(sun_dir, st, sb);
    float sr = PT_SUN_HALF_ANGLE_RAD * sqrt(randf(rng));
    float sp = 2.0f * PT_PI * randf(rng);
    return normalize3(sun_dir + st * (sr * cos(sp)) + sb * (sr * sin(sp)));
}

// ---------------------------------------------------------------------------
// Procedural water ripples, noise, clouds, puddles, rain rings, caustics
// ---------------------------------------------------------------------------
inline float3 perturb_water_normal(float3 pos, float3 base_n, float time_secs, constant PtLaunchParams& p) {
    float wave_h = clamp(p.wave_height, 0.0f, 3.0f);
    float chop = clamp(p.wave_choppiness, 0.0f, 2.5f);
    float speed = max(p.wave_speed, 0.0f);
    float wind_s = clamp(p.wind_strength, 0.0f, 3.0f);
    float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
    float wx = cos(wind_rad);
    float wz = sin(wind_rad);
    float gust = 1.0f + p.wind_gustiness * 0.25f * sin(time_secs * 0.7f + (pos.x * wx + pos.z * wz) * 0.06f);
    float amp = max(wave_h, 0.05f) * (1.0f + wind_s * 0.35f) * gust;
    float freq = 0.75f + chop * 0.55f;
    float t = time_secs * max(speed, 0.05f);

    if (fabs(base_n.y) > 0.5f) {
        float warp_x = 0.37f * sin(pos.z * 0.23f + t * 0.41f) + 0.19f * cos(pos.x * 0.17f - t * 0.33f);
        float warp_z = 0.31f * cos(pos.x * 0.29f - t * 0.37f) + 0.23f * sin(pos.z * 0.19f + t * 0.29f);
        float x = pos.x + warp_x;
        float z = pos.z + warp_z;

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
            float dx = dir_x[i] * wx - dir_z[i] * wz;
            float dz = dir_x[i] * wz + dir_z[i] * wx;
            float k = oct_f[i] * freq;
            float phase = (x * dx + z * dz) * k + t * oct_s[i];
            float d = cos(phase) * oct_a[i] * k;
            sx += d * dx;
            sz += d * dz;
        }
        float sign_y = (base_n.y >= 0.0f) ? 1.0f : -1.0f;
        return normalize3(float3(-sx * sign_y, base_n.y, -sz * sign_y));
    } else {
        float p0 = pos.y * 3.17f + (pos.x * 0.83f + pos.z * 0.55f) * 1.41f + t * 2.37f;
        float p1 = pos.y * 6.43f - (pos.x * 0.47f - pos.z * 0.88f) * 2.29f + t * 3.53f;
        float ripple = (cos(p0) * 0.04f + cos(p1) * 0.02f) * amp;
        float3 side_t = normalize3(cross(float3(0.0f, 1.0f, 0.0f), base_n));
        return normalize3(base_n + float3(0.0f, ripple, 0.0f) + side_t * (ripple * 0.5f));
    }
}

inline float hash21_f(float x, float y) {
    float p = sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return p - floor(p);
}

inline float value_noise2(float x, float y) {
    float ix = floor(x);
    float iy = floor(y);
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

inline float fbm_cloud(float x, float y) {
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

inline float puddle_mask(float3 pos, float coverage) {
    if (coverage <= 0.001f) return 0.0f;
    float n = value_noise2(pos.x * 0.14f, pos.z * 0.14f) * 0.65f
            + value_noise2(pos.x * 0.41f + 17.0f, pos.z * 0.41f - 9.0f) * 0.35f;
    float thresh = 1.0f - clamp(coverage, 0.0f, 1.0f) * 0.85f;
    return smoothstepf(thresh - 0.12f, thresh + 0.12f, n);
}

inline float3 rain_ripple_normal(float3 pos, float3 base_n, float time_secs, float intensity) {
    if (intensity <= 0.001f) return base_n;
    float gx = floor(pos.x * 2.2f);
    float gz = floor(pos.z * 2.2f);
    float fx = (pos.x * 2.2f - gx) - 0.5f;
    float fz = (pos.z * 2.2f - gz) - 0.5f;
    float seed = hash21_f(gx, gz);
    float phase = time_secs * 2.6f + seed * 12.566f;
    float life = phase - floor(phase);
    float dist = sqrt(fx * fx + fz * fz);
    float radius = life * 0.48f;
    float ring = exp(-fabs(dist - radius) * 28.0f) * (1.0f - life) * sin((dist - radius) * 55.0f);
    float inv_d = (dist > 1e-4f) ? (1.0f / dist) : 0.0f;
    float s = ring * 0.22f * clamp(intensity, 0.0f, 1.5f);
    return normalize3(float3(base_n.x + fx * inv_d * s, base_n.y, base_n.z + fz * inv_d * s));
}

inline float vor_layer(float x, float y) {
    float ix = floor(x), iy = floor(y);
    float fx = x - ix, fy = y - iy;
    float min_d = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float rx = hash21_f(ix + float(dx), iy + float(dy));
            float ry = hash21_f(ix + float(dx) + 37.2f, iy + float(dy) + 19.8f);
            float px = float(dx) + rx - fx;
            float py = float(dy) + ry - fy;
            min_d = min(min_d, px * px + py * py);
        }
    }
    return clamp(min_d, 0.0f, 1.0f);
}

inline float eval_water_caustics(float3 pos, float time_secs, float wave_speed) {
    float speed = max(wave_speed, 0.1f);
    float t = time_secs * 0.9f * speed;
    float c1 = vor_layer(pos.x * 0.55f + t * 0.22f, pos.z * 0.55f - t * 0.18f);
    float c2 = vor_layer(pos.x * 0.78f - t * 0.16f + 11.3f, pos.z * 0.78f + t * 0.24f - 5.1f);
    float net = pow(max(c1, c2), 2.4f);
    return clamp(net * 2.4f, 0.0f, 2.5f);
}

inline float phase_hg(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cos_theta, 1e-4f);
    return (1.0f - g2) / (4.0f * PT_PI * denom * sqrt(denom));
}

inline uint32_t sample_emissive_cdf(float u, const device float* cdf, uint32_t count, float total_power) {
    float target = clamp(u, 0.0f, 0.999999f) * total_power;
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

inline float3 apply_emissive_light_mix(float3 em, uint32_t light_source, constant PtLaunchParams& p) {
    float max_c = max(em.x, max(em.y, em.z));
    if (max_c < 1e-5f) return em;
    float mix_val = 1.0f;
    if (light_source >= 1u && light_source <= 12u) {
        mix_val = p.light_mix[light_source - 1u];
    } else if (em.z > em.x * 1.15f && em.z > em.y * 0.95f) {
        mix_val = p.light_mix[4];
    } else if (em.y > em.x * 1.15f && em.y > em.z * 1.15f) {
        mix_val = p.light_mix[7];
    } else if (fabs(em.x - em.z) < max_c * 0.2f && fabs(em.x - em.y) < max_c * 0.2f) {
        mix_val = p.light_mix[4];
    } else {
        mix_val = p.light_mix[0];
    }
    return em * max(mix_val, 0.0f);
}

inline float3 block_light_tint(uint32_t light_source) {
    if (light_source == 2u || light_source == 4u) return float3(0.45f, 0.95f, 1.15f);
    if (light_source == 5u) return float3(0.78f, 0.98f, 1.05f);
    if (light_source == 10u || light_source == 8u) return float3(1.05f, 0.98f, 0.92f);
    return float3(1.18f, 0.80f, 0.45f);
}

// ---------------------------------------------------------------------------
// Atlas & Skin sampling
// ---------------------------------------------------------------------------
inline float2 atlas_pixel_coords(float u, float v, float tile_id_f, constant PtLaunchParams& p) {
    int tile_id = max(0, int(floor(tile_id_f + 0.5f)));
    int cols = int(max(1u, p.atlas_cols));
    int tx = tile_id % cols;
    int ty = tile_id / cols;
    float fu = u - floor(u);
    float fv = v - floor(v);
    if (fu < 0.0f) fu += 1.0f;
    if (fv < 0.0f) fv += 1.0f;
    float pad = 0.5f * (p.tile_stride - p.tile_size);
    float px = float(tx) * p.tile_stride + pad + clamp(fu, 0.0f, 0.9999f) * p.tile_size;
    float py = float(ty) * p.tile_stride + pad + clamp(fv, 0.0f, 0.9999f) * p.tile_size;
    return float2(px, py);
}

inline float4 sample_atlas(
    const device uchar4* atlas_rgba,
    float u, float v, float tile_id_f,
    constant PtLaunchParams& p)
{
    if (!atlas_rgba || p.atlas_width == 0u || p.atlas_height == 0u) {
        return float4(1.0f);
    }
    float2 pc = atlas_pixel_coords(u, v, tile_id_f, p);
    int ix = clamp(int(pc.x), 0, int(p.atlas_width) - 1);
    int iy = clamp(int(pc.y), 0, int(p.atlas_height) - 1);
    uchar4 c = atlas_rgba[iy * int(p.atlas_width) + ix];
    constexpr float inv = 1.0f / 255.0f;
    return float4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

inline float4 sample_atlas_tex_raw(
    texture2d<float, access::read> tex,
    float u, float v, float tile_id_f,
    constant PtLaunchParams& p)
{
    float2 pc = atlas_pixel_coords(u, v, tile_id_f, p);
    uint ix = uint(clamp(int(pc.x), 0, int(p.atlas_width) - 1));
    uint iy = uint(clamp(int(pc.y), 0, int(p.atlas_height) - 1));
    return tex.read(uint2(ix, iy));
}

inline float4 sample_entity_skin(
    const device uchar4* skins,
    float u, float v,
    uint32_t skin_layer,
    constant PtLaunchParams& p)
{
    if (!skins || skin_layer >= p.entity_skin_count) {
        return float4(1.0f);
    }
    int ix = clamp(int(floor(clamp(u, 0.0f, 0.9999f) * 64.0f)), 0, 63);
    int iy = clamp(int(floor(clamp(v, 0.0f, 0.9999f) * 64.0f)), 0, 63);
    uint64_t idx = uint64_t(skin_layer) * 4096ull + uint64_t(iy) * 64ull + uint64_t(ix);
    uchar4 c = skins[idx];
    constexpr float inv = 1.0f / 255.0f;
    return float4(
        srgb_to_linear_c(float(c.x) * inv),
        srgb_to_linear_c(float(c.y) * inv),
        srgb_to_linear_c(float(c.z) * inv),
        float(c.w) * inv);
}

inline void compute_tangent_frame(
    float3 p0, float3 p1, float3 p2,
    float u0, float v0, float u1, float v1, float u2, float v2,
    float3 n,
    thread float3& out_t, thread float3& out_b)
{
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float du1 = u1 - u0;
    float dv1 = v1 - v0;
    float du2 = u2 - u0;
    float dv2 = v2 - v0;
    float det = du1 * dv2 - du2 * dv1;
    if (fabs(det) > 1e-8f) {
        float inv_det = 1.0f / det;
        float3 t = (e1 * dv2 - e2 * dv1) * inv_det;
        t = t - n * dot(t, n);
        if (dot(t, t) > 1e-8f) {
            out_t = normalize3(t);
            out_b = normalize3(cross(n, out_t));
            return;
        }
    }
    build_onb(n, out_t, out_b);
}

// ---------------------------------------------------------------------------
// GGX Microfacet BRDF + MIS
// ---------------------------------------------------------------------------
inline float3 fresnel_schlick(float cos_theta, float3 f0) {
    float t = pow(clamp(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
    return f0 + (float3(1.0f) - f0) * t;
}
inline float D_GGX(float ndh, float alpha) {
    float a2 = alpha * alpha;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / max(PT_PI * denom * denom, 1e-7f);
}
inline float G1_Smith_GGX(float ndx, float alpha) {
    float a2 = alpha * alpha;
    return (2.0f * ndx) / max(ndx + sqrt(a2 + (1.0f - a2) * ndx * ndx), 1e-6f);
}
inline float G_Smith_GGX(float ndv, float ndl, float alpha) {
    return G1_Smith_GGX(ndv, alpha) * G1_Smith_GGX(ndl, alpha);
}
inline float3 eval_ggx_brdf(
    float3 n, float3 v, float3 l,
    float3 albedo, float metallic, float3 f0, float alpha)
{
    float ndl = clamp(dot(n, l), 0.0f, 1.0f);
    float ndv = clamp(dot(n, v), 1e-4f, 1.0f);
    if (ndl <= 0.0f) return float3(0.0f);
    float3 h = normalize3(v + l);
    float ndh = clamp(dot(n, h), 0.0f, 1.0f);
    float vdh = clamp(dot(v, h), 0.0f, 1.0f);
    float3 F = fresnel_schlick(vdh, f0);
    float D = D_GGX(ndh, alpha);
    float G = G_Smith_GGX(ndv, ndl, alpha);
    float3 spec = F * (D * G / max(4.0f * ndv * ndl, 1e-6f));
    float3 kd = (float3(1.0f) - F) * (1.0f - metallic);
    return kd * albedo * PT_INV_PI + spec;
}
inline float3 sample_ggx_half_vector(float3 n, float alpha, float u1, float u2) {
    float a2 = alpha * alpha;
    float cos_theta = sqrt((1.0f - u1) / max(1.0f + (a2 - 1.0f) * u1, 1e-6f));
    float sin_theta = sqrt(max(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * PT_PI * u2;
    float3 t, b;
    build_onb(n, t, b);
    return normalize3(t * (sin_theta * cos(phi)) + b * (sin_theta * sin(phi)) + n * cos_theta);
}
inline float pdf_ggx_dir(float3 n, float3 v, float3 l, float alpha) {
    float ndl = dot(n, l);
    if (ndl <= 0.0f) return 0.0f;
    float3 h = normalize3(v + l);
    float ndh = clamp(dot(n, h), 0.0f, 1.0f);
    float vdh = max(dot(v, h), 1e-5f);
    return (D_GGX(ndh, alpha) * ndh) / (4.0f * vdh);
}
inline float balance_heuristic(float pdf_a, float pdf_b) {
    float denom = pdf_a + pdf_b;
    return (denom > 1e-8f) ? (pdf_a / denom) : 0.0f;
}

inline float3 decode_vertex_normal(uint32_t packed) {
    switch (packed & 7u) {
        case 0: return float3(0.0f,  1.0f, 0.0f);
        case 1: return float3(0.0f, -1.0f, 0.0f);
        case 2: return float3( 1.0f, 0.0f, 0.0f);
        case 3: return float3(-1.0f, 0.0f, 0.0f);
        case 4: return float3(0.0f, 0.0f,  1.0f);
        case 5: return float3(0.0f, 0.0f, -1.0f);
        default: return float3(0.0f, 1.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// Sky, Clouds & Atmospheric Transmittance
// ---------------------------------------------------------------------------
inline float sample_cloud_density(float2 cloud_uv, bool vanilla, constant PtLaunchParams& p) {
    float cov = clamp(p.cloud_coverage + clamp(p.weather_rain, 0.0f, 1.0f) * 0.30f, 0.0f, 1.0f);
    if (cov <= 0.01f || p.cloud_density <= 0.001f) return 0.0f;
    if (vanilla) {
        float bx = floor(cloud_uv.x * 2.2f);
        float bz = floor(cloud_uv.y * 2.2f);
        float n = hash21_f(bx, bz) * 0.7f + value_noise2(bx * 0.25f, bz * 0.25f) * 0.3f;
        float thresh = 1.0f - cov * 0.75f;
        return (n > thresh) ? clamp(p.cloud_density * 0.9f, 0.0f, 1.0f) : 0.0f;
    }
    float low = fbm_cloud(cloud_uv.x * 0.65f, cloud_uv.y * 0.65f);
    float high = fbm_cloud(cloud_uv.x * 1.45f + 23.1f, cloud_uv.y * 1.45f - 11.7f) * 0.35f;
    float base = low * 0.75f + high;
    float thresh = 1.0f - cov * 0.88f;
    float shape = smoothstepf(thresh - 0.14f, thresh + 0.18f, base);
    return clamp(shape * p.cloud_density, 0.0f, 1.0f);
}

inline float eval_cloud_transmittance(float3 pos, float3 sun_dir, constant PtLaunchParams& p) {
    if (sun_dir.y <= 0.02f || p.cloud_coverage <= 0.01f || p.cloud_density <= 0.001f) {
        return 1.0f;
    }
    float cloud_alt = (p.vanilla != 0u) ? 192.0f : 260.0f;
    float t_hit = (cloud_alt - pos.y) / max(sun_dir.y, 0.08f);
    if (t_hit <= 0.0f) return 1.0f;
    float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
    float drift = p.time_secs * (0.012f + p.wind_strength * 0.018f);
    float2 uv = float2(
        (pos.x + sun_dir.x * t_hit) * 0.0022f + cos(wind_rad) * drift,
        (pos.z + sun_dir.z * t_hit) * 0.0022f + sin(wind_rad) * drift);
    float d = sample_cloud_density(uv, p.vanilla != 0u, p);
    return exp(-d * ((p.vanilla != 0u) ? 0.85f : 1.15f));
}

inline float3 eval_sky(float3 dir, bool include_sun_disk, constant PtLaunchParams& p) {
    float3 d = normalize3(dir);
    float3 sun = normalize3(load_f3(p.sun_dir));
    float3 zenith = load_f3(p.sky_zenith);
    float3 horizon = load_f3(p.sky_horizon);
    float3 sun_col = load_f3(p.sun_color);

    float elev = clamp(d.y, 0.0f, 1.0f);
    float3 sky = mix(horizon, zenith, pow(elev, 0.52f)) * max(p.light_mix[1], 0.0f);
    if (d.y < 0.0f) {
        sky = horizon * (0.28f + 0.12f * (1.0f + clamp(d.y, -1.0f, 0.0f))) * max(p.light_mix[1], 0.0f);
    }

    float cos_sun = clamp(dot(d, sun), 0.0f, 1.0f);
    float rain = clamp(p.weather_rain, 0.0f, 1.0f);
    float day_vis = smoothstepf(-0.12f, 0.12f, sun.y);
    float mie = pow(cos_sun, 16.0f) * 0.45f * day_vis * (1.0f - 0.7f * rain);
    sky += sun_col * (mie * p.sun_intensity * 0.25f * max(p.light_mix[0], 0.0f));

    if (include_sun_disk && sun.y > -0.08f) {
        float disk = smoothstepf(0.99935f, 0.99975f, cos_sun);
        sky += sun_col * (disk * p.sun_intensity * 9.0f * (1.0f - 0.85f * rain) * max(p.light_mix[0], 0.0f));
    }

    if (d.y > 0.03f && p.cloud_coverage > 0.01f && p.cloud_density > 0.001f) {
        float wind_rad = p.wind_direction_deg * (PT_PI / 180.0f);
        float drift = p.time_secs * (0.012f + p.wind_strength * 0.018f);
        float dist = 1.0f / max(d.y, 0.06f);
        float2 uv = float2(
            d.x * dist * 0.42f + cos(wind_rad) * drift,
            d.z * dist * 0.42f + sin(wind_rad) * drift);
        float c_dens = sample_cloud_density(uv, p.vanilla != 0u, p);
        if (c_dens > 0.001f) {
            float horizon_fade = smoothstepf(0.03f, 0.22f, d.y);
            float alpha = clamp(c_dens * horizon_fade * 0.88f, 0.0f, 0.94f);
            float sun_lit = 0.35f + 0.65f * day_vis;
            float silver = pow(cos_sun, 8.0f) * 0.45f * day_vis * (1.0f - rain);
            float3 cloud_col = mix(
                horizon * (0.65f - 0.25f * rain),
                mix(float3(0.92f, 0.94f, 0.98f), sun_col, 0.28f),
                sun_lit) + sun_col * silver;
            if (p.vanilla != 0u) {
                cloud_col = mix(float3(0.28f, 0.30f, 0.36f), float3(0.98f, 0.98f, 0.98f), sun_lit * (1.0f - 0.45f * rain));
            }
            sky = mix(sky, cloud_col, alpha);
        }
    }
    return sky;
}

// ---------------------------------------------------------------------------
// Hit payload & Metal inline ray tracing (intersection_query)
// ---------------------------------------------------------------------------
struct RadiancePayload {
    bool hit;
    float t;
    float3 pos;
    float3 normal;
    float3 geo_normal;
    float3 albedo;
    float3 emission;
    float alpha;
    float roughness;
    float metallic;
    float3 f0;
    float sss;
    float emissive_area;
    float block_light;
    uint32_t light_source;
    uint32_t flags;
    uint32_t is_entity;
};

inline float3 trace_shadow_transmittance(
    instance_acceleration_structure scene,
    const device PtInstanceData* instances,
    const device uchar4* atlas_rgba,
    const device uchar4* entity_skins,
    constant PtLaunchParams& p,
    float3 origin,
    float3 dir,
    float tmax)
{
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
        uint32_t inst_id = q.get_candidate_instance_id();
        PtInstanceData data = instances[inst_id];
        uint32_t prim = q.get_candidate_primitive_id();
        const device uint32_t* indices = reinterpret_cast<const device uint32_t*>(data.indices_addr);
        uint32_t i0 = indices[prim * 3u + 0u];
        uint32_t i1 = indices[prim * 3u + 1u];
        uint32_t i2 = indices[prim * 3u + 2u];
        float2 bary = q.get_candidate_triangle_barycentric_coord();
        float w0 = 1.0f - bary.x - bary.y;

        if (data.layer == 0u) {
            // Opaque terrain completely blocks light.
            q.commit_triangle_intersection();
            q.abort();
            return float3(0.0f);
        } else if (data.layer == 1u) {
            const device PtTerrainVertex* verts = reinterpret_cast<const device PtTerrainVertex*>(data.vertices_addr);
            float u = verts[i0].uv_tile[0] * w0 + verts[i1].uv_tile[0] * bary.x + verts[i2].uv_tile[0] * bary.y;
            float v = verts[i0].uv_tile[1] * w0 + verts[i1].uv_tile[1] * bary.x + verts[i2].uv_tile[1] * bary.y;
            float4 tex = sample_atlas(atlas_rgba, u, v, verts[i0].uv_tile[2], p);
            if (tex.w >= 0.45f) {
                q.commit_triangle_intersection();
                q.abort();
                return float3(0.0f);
            }
        } else if (data.layer == 2u) {
            // Translucent water / stained glass attenuates shadow transmittance.
            const device PtTerrainVertex* verts = reinterpret_cast<const device PtTerrainVertex*>(data.vertices_addr);
            const PtTerrainVertex v0 = verts[i0];
            uint32_t flags = (v0.normal_ao_light >> 24) & 255u;
            if ((flags & PT_MAT_WATER) != 0u) {
                transmittance *= float3(0.65f, 0.80f, 0.90f);
            } else {
                uint32_t te = v0.tint_emissive;
                transmittance *= float3(
                    0.45f + 0.45f * srgb_to_linear_c(float(te & 255u) / 255.0f),
                    0.45f + 0.45f * srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f),
                    0.45f + 0.45f * srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f));
            }
            if (max(transmittance.x, max(transmittance.y, transmittance.z)) < 1e-3f) {
                q.abort();
                return float3(0.0f);
            }
        } else if (data.layer == 3u) {
            const device PtEntityVertex* verts = reinterpret_cast<const device PtEntityVertex*>(data.vertices_addr);
            uint32_t sl = verts[i0].skin_layer;
            if (sl == 0xFFFFFFFFu) {
                q.commit_triangle_intersection();
                q.abort();
                return float3(0.0f);
            }
            float u = verts[i0].uv[0] * w0 + verts[i1].uv[0] * bary.x + verts[i2].uv[0] * bary.y;
            float v = verts[i0].uv[1] * w0 + verts[i1].uv[1] * bary.x + verts[i2].uv[1] * bary.y;
            float4 skin = sample_entity_skin(entity_skins, u, v, sl, p);
            if (skin.w >= 0.45f) {
                q.commit_triangle_intersection();
                q.abort();
                return float3(0.0f);
            }
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        return float3(0.0f);
    }
    return transmittance;
}

inline bool trace_radiance_ray(
    instance_acceleration_structure scene,
    const device PtInstanceData* instances,
    const device uchar4* atlas_rgba,
    texture2d<float, access::read> atlas_normal_tex,
    texture2d<float, access::read> atlas_specular_tex,
    const device uchar4* entity_skins,
    constant PtLaunchParams& p,
    float3 origin,
    float3 dir,
    float tmin,
    float tmax,
    thread RadiancePayload& pay)
{
    pay.hit = false;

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
        uint32_t inst_id = q.get_candidate_instance_id();
        PtInstanceData data = instances[inst_id];
        uint32_t prim = q.get_candidate_primitive_id();
        const device uint32_t* indices = reinterpret_cast<const device uint32_t*>(data.indices_addr);
        uint32_t i0 = indices[prim * 3u + 0u];
        uint32_t i1 = indices[prim * 3u + 1u];
        uint32_t i2 = indices[prim * 3u + 2u];
        float2 bary = q.get_candidate_triangle_barycentric_coord();
        float w0 = 1.0f - bary.x - bary.y;

        if (data.layer == 1u) {
            const device PtTerrainVertex* verts = reinterpret_cast<const device PtTerrainVertex*>(data.vertices_addr);
            float u = verts[i0].uv_tile[0] * w0 + verts[i1].uv_tile[0] * bary.x + verts[i2].uv_tile[0] * bary.y;
            float v = verts[i0].uv_tile[1] * w0 + verts[i1].uv_tile[1] * bary.x + verts[i2].uv_tile[1] * bary.y;
            float4 tex = sample_atlas(atlas_rgba, u, v, verts[i0].uv_tile[2], p);
            if (tex.w >= 0.45f) {
                q.commit_triangle_intersection();
            }
        } else if (data.layer == 3u) {
            const device PtEntityVertex* verts = reinterpret_cast<const device PtEntityVertex*>(data.vertices_addr);
            uint32_t sl = verts[i0].skin_layer;
            if (sl == 0xFFFFFFFFu) {
                q.commit_triangle_intersection();
            } else {
                float u = verts[i0].uv[0] * w0 + verts[i1].uv[0] * bary.x + verts[i2].uv[0] * bary.y;
                float v = verts[i0].uv[1] * w0 + verts[i1].uv[1] * bary.x + verts[i2].uv[1] * bary.y;
                float4 skin = sample_entity_skin(entity_skins, u, v, sl, p);
                if (skin.w >= 0.45f) {
                    q.commit_triangle_intersection();
                }
            }
        } else {
            q.commit_triangle_intersection();
        }
    }

    if (q.get_committed_intersection_type() != intersection_type::triangle) {
        return false;
    }

    uint32_t inst_id = q.get_committed_instance_id();
    PtInstanceData data = instances[inst_id];
    uint32_t prim = q.get_committed_primitive_id();
    const device uint32_t* indices = reinterpret_cast<const device uint32_t*>(data.indices_addr);
    uint32_t i0 = indices[prim * 3u + 0u];
    uint32_t i1 = indices[prim * 3u + 1u];
    uint32_t i2 = indices[prim * 3u + 2u];
    float2 bary = q.get_committed_triangle_barycentric_coord();
    float w0 = 1.0f - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;
    float hit_t = q.get_committed_distance();

    if (data.layer == 3u) {
        const device PtEntityVertex* verts = reinterpret_cast<const device PtEntityVertex*>(data.vertices_addr);
        const PtEntityVertex v0 = verts[i0];
        const PtEntityVertex v1 = verts[i1];
        const PtEntityVertex v2 = verts[i2];

        float3 p0 = float3(v0.pos[0], v0.pos[1], v0.pos[2]);
        float3 p1 = float3(v1.pos[0], v1.pos[1], v1.pos[2]);
        float3 p2 = float3(v2.pos[0], v2.pos[1], v2.pos[2]);
        float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

        float3 raw_geo = cross(p1 - p0, p2 - p0);
        float3 geo_n = (dot(raw_geo, raw_geo) > 1e-12f) ? normalize3(raw_geo) : float3(0.0f, 1.0f, 0.0f);
        float3 vn = float3(
            v0.normal[0] * w0 + v1.normal[0] * w1 + v2.normal[0] * w2,
            v0.normal[1] * w0 + v1.normal[1] * w1 + v2.normal[1] * w2,
            v0.normal[2] * w0 + v1.normal[2] * w1 + v2.normal[2] * w2);
        float3 normal = (dot(vn, vn) > 1e-6f) ? normalize3(vn) : geo_n;

        float3 vcol = float3(
            v0.color[0] * w0 + v1.color[0] * w1 + v2.color[0] * w2,
            v0.color[1] * w0 + v1.color[1] * w1 + v2.color[1] * w2,
            v0.color[2] * w0 + v1.color[2] * w1 + v2.color[2] * w2);
        float3 albedo = vcol;
        float alpha = v0.color[3] * w0 + v1.color[3] * w1 + v2.color[3] * w2;

        if (v0.skin_layer != 0xFFFFFFFFu) {
            float u = v0.uv[0] * w0 + v1.uv[0] * w1 + v2.uv[0] * w2;
            float v = v0.uv[1] * w0 + v1.uv[1] * w1 + v2.uv[1] * w2;
            float4 skin = sample_entity_skin(entity_skins, u, v, v0.skin_layer, p);
            albedo = skin.xyz * vcol;
            alpha = skin.w;
        }

        float max_vc = max(vcol.x, max(vcol.y, vcol.z));
        float3 ent_emission = (max_vc > 1.0f) ? vcol : float3(0.0f);
        if (max_vc > 1.0f) {
            albedo = clamp(albedo, 0.0f, 1.0f);
        }

        pay.hit = true;
        pay.t = hit_t;
        pay.pos = pos;
        pay.normal = normal;
        pay.geo_normal = geo_n;
        pay.albedo = albedo;
        pay.alpha = alpha;
        pay.roughness = 0.72f;
        pay.metallic = 0.0f;
        pay.f0 = float3(0.04f);
        pay.sss = 0.0f;
        pay.emissive_area = 0.0f;
        pay.block_light = 0.0f;
        pay.light_source = 0u;
        pay.flags = 0u;
        pay.is_entity = 1u;
        pay.emission = ent_emission;
        return true;
    }

    const device PtTerrainVertex* verts = reinterpret_cast<const device PtTerrainVertex*>(data.vertices_addr);
    const PtTerrainVertex v0 = verts[i0];
    const PtTerrainVertex v1 = verts[i1];
    const PtTerrainVertex v2 = verts[i2];

    float3 p0 = float3(v0.pos[0], v0.pos[1], v0.pos[2]);
    float3 p1 = float3(v1.pos[0], v1.pos[1], v1.pos[2]);
    float3 p2 = float3(v2.pos[0], v2.pos[1], v2.pos[2]);
    float3 pos = p0 * w0 + p1 * w1 + p2 * w2;

    float u = v0.uv_tile[0] * w0 + v1.uv_tile[0] * w1 + v2.uv_tile[0] * w2;
    float v = v0.uv_tile[1] * w0 + v1.uv_tile[1] * w1 + v2.uv_tile[1] * w2;
    float tile_id = v0.uv_tile[2];

    uint32_t te = v0.tint_emissive;
    float3 tint = float3(
        srgb_to_linear_c(float(te & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 8) & 255u) / 255.0f),
        srgb_to_linear_c(float((te >> 16) & 255u) / 255.0f));
    float emissive = float((te >> 24) & 255u) / 255.0f;

    float block_light = float((v0.normal_ao_light >> 16) & 15u);
    uint32_t flags = (v0.normal_ao_light >> 24) & 15u;
    uint32_t light_source = (v0.normal_ao_light >> 28) & 15u;
    float4 tex = ((flags & PT_MAT_LOD) != 0u)
        ? float4(1.0f)
        : sample_atlas(atlas_rgba, u, v, tile_id, p);

    float3 raw_geo = cross(p1 - p0, p2 - p0);
    float raw_geo_len = sqrt(dot(raw_geo, raw_geo));
    float3 vert_n = decode_vertex_normal(v0.normal_ao_light);
    float3 geo_n = (raw_geo_len > 1e-6f) ? (raw_geo / raw_geo_len) : vert_n;
    float3 normal = (dot(vert_n, vert_n) > 0.1f && (flags & PT_MAT_FOLIAGE) == 0u && (flags & PT_MAT_LOD) == 0u)
        ? vert_n
        : geo_n;

    float3 albedo = tex.xyz * tint;
    float roughness = 0.85f;
    float metallic = 0.0f;
    float3 f0 = float3(0.04f);
    float sss = 0.0f;
    float3 emission = (emissive > 0.01f) ? (albedo * (emissive * PT_EMISSIVE_SCALE)) : float3(0.0f);

    if ((flags & PT_MAT_LOD) == 0u && (flags & PT_MAT_WATER) == 0u) {
        if (p.has_normal_atlas != 0u) {
            float4 n_raw = sample_atlas_tex_raw(atlas_normal_tex, u, v, tile_id, p);
            float nx = n_raw.x * 2.0f - 1.0f;
            float ny = n_raw.y * 2.0f - 1.0f;
            float nz = sqrt(max(1.0f - nx * nx - ny * ny, 0.0f));
            float3 T, B;
            compute_tangent_frame(
                p0, p1, p2,
                v0.uv_tile[0], v0.uv_tile[1],
                v1.uv_tile[0], v1.uv_tile[1],
                v2.uv_tile[0], v2.uv_tile[1],
                normal, T, B);
            float3 perturbed = normalize3(T * nx + B * ny + normal * nz);
            if (dot(perturbed, geo_n) > 0.05f) {
                normal = perturbed;
            }
        }

        if (p.has_specular_atlas != 0u) {
            float4 s_raw = sample_atlas_tex_raw(atlas_specular_tex, u, v, tile_id, p);
            float smoothness = clamp(s_raw.x, 0.0f, 1.0f);
            float pr = 1.0f - smoothness;
            roughness = max(0.02f, pr * pr);

            uint32_t g_u = uint32_t(s_raw.y * 255.0f + 0.5f);
            if (g_u >= 230u) {
                metallic = 1.0f;
                f0 = albedo;
            } else {
                metallic = 0.0f;
                float f0_s = clamp(s_raw.y, 0.02f, 0.90f);
                f0 = float3(f0_s);
            }

            uint32_t b_u = uint32_t(s_raw.z * 255.0f + 0.5f);
            if (b_u > 64u) {
                sss = float(b_u - 64u) / 191.0f;
            }

            uint32_t a_u = uint32_t(s_raw.w * 255.0f + 0.5f);
            if (a_u < 255u) {
                float em_tex = float(a_u) / 254.0f;
                if (em_tex > 0.01f) {
                    emission += albedo * (em_tex * PT_EMISSIVE_SCALE);
                }
            }
        }

        float wet = clamp(max(p.wetness, p.weather_rain), 0.0f, 1.0f);
        if (geo_n.y > 0.7f && (wet > 0.001f || p.puddle_coverage > 0.001f)) {
            float puddle = puddle_mask(pos, p.puddle_coverage * wet);
            float wet_total = clamp(max(wet * 0.7f, puddle), 0.0f, 1.0f);
            albedo *= (1.0f - 0.42f * wet_total);
            roughness = roughness + (0.04f - roughness) * max(puddle, wet * 0.65f);
            if (metallic < 0.5f) {
                float f0_w = f0.x + (0.06f - f0.x) * wet_total;
                f0 = float3(f0_w);
            }
            if (puddle > 0.1f && p.weather_intensity > 0.01f) {
                normal = rain_ripple_normal(pos, normal, p.time_secs, p.weather_intensity * puddle);
            }
        }
    }

    pay.hit = true;
    pay.t = hit_t;
    pay.pos = pos;
    pay.normal = normal;
    pay.geo_normal = geo_n;
    pay.albedo = albedo;
    pay.alpha = tex.w;
    pay.roughness = roughness;
    pay.metallic = metallic;
    pay.f0 = f0;
    pay.sss = sss;
    pay.emissive_area = raw_geo_len * 0.5f;
    pay.block_light = block_light;
    pay.light_source = light_source;
    pay.flags = flags;
    pay.is_entity = 0u;
    pay.emission = emission;
    return true;
}

// ---------------------------------------------------------------------------
// Main Path Tracing Kernel
// ---------------------------------------------------------------------------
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
    const uint32_t w = p.render_width;
    const uint32_t h = p.render_height;
    if (gid.x >= w || gid.y >= h) return;

    const uint32_t pixel_idx = gid.y * w + gid.x;

    // Adaptive Sampling: after >= 8 accumulated samples, skip converged pixels.
    if (p.adaptive_sampling != 0u && p.reset_history == 0u && p.accum_samples >= 8u && accum_var != nullptr) {
        float4 v = accum_var[pixel_idx];
        float n = v.z;
        if (n >= 8.0f) {
            float var_l = max(v.y, 0.0f) / max(n - 1.0f, 1.0f);
            float rse = sqrt(var_l / n) / max(v.x, 0.05f);
            if (rse < p.adaptive_threshold) {
                beauty_buf[pixel_idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                return;
            }
        }
    }

    uint32_t rng = pixel_idx * 1973u + p.frame_index * 9277u + 26699u;
    pcg_hash(rng);

    const float3 cam_origin = load_f3(p.camera_pos);
    const uint32_t spp = max(1u, p.spp);
    const uint32_t max_bounces = max(1u, min(p.max_bounces, 8u));

    float3 accum_radiance = float3(0.0f);
    float3 first_diffuse_albedo = float3(0.0f);
    float3 first_spec_albedo = float3(0.04f);
    float3 first_normal = float3(0.0f, 1.0f, 0.0f);
    float first_roughness = 1.0f;
    float first_depth = 0.0f;
    float2 first_motion = float2(0.0f); // MetalFX expects prev_px - curr_px
    bool got_primary_hit = false;

    for (uint32_t s = 0u; s < spp; ++s) {
        float jx = (spp > 1u) ? randf(rng) : 0.5f;
        float jy = (spp > 1u) ? randf(rng) : 0.5f;
        float uv_x = (float(gid.x) + jx) / float(w);
        float uv_y = (float(gid.y) + jy) / float(h);
        float ndc_x = uv_x * 2.0f - 1.0f;
        float ndc_y = 1.0f - uv_y * 2.0f;

        // Reversed-Z projection: near plane z=1, far plane z=0
        float4 p_near = mul_mat4_vec4(p.inv_view_proj, float4(ndc_x, ndc_y, 1.0f, 1.0f));
        float4 p_far  = mul_mat4_vec4(p.inv_view_proj, float4(ndc_x, ndc_y, 0.1f, 1.0f));
        float3 wn = p_near.xyz / p_near.w;
        float3 wf = p_far.xyz / p_far.w;
        float3 ray_orig = wn;
        float3 ray_dir = normalize3(wf - wn);

        // Camera shutter motion blur
        if (p.motion_blur_shutter > 1e-4f && p.reset_history == 0u) {
            float tj = randf(rng) * clamp(p.motion_blur_shutter, 0.0f, 1.0f);
            if (tj > 1e-4f) {
                float4 pp_near = mul_mat4_vec4(p.prev_inv_view_proj, float4(ndc_x, ndc_y, 1.0f, 1.0f));
                float4 pp_far  = mul_mat4_vec4(p.prev_inv_view_proj, float4(ndc_x, ndc_y, 0.1f, 1.0f));
                if (fabs(pp_near.w) > 1e-5f && fabs(pp_far.w) > 1e-5f) {
                    float3 pwn = pp_near.xyz / pp_near.w;
                    float3 pwf = pp_far.xyz / pp_far.w;
                    float3 prev_dir = normalize3(pwf - pwn);
                    ray_orig = mix(wn, pwn, tj);
                    ray_dir = normalize3(mix(ray_dir, prev_dir, tj));
                }
            }
        }

        // Physical thin-lens DoF with polygonal aperture blades
        if (p.dof_enabled != 0u && p.dof_f_stop > 0.1f && p.dof_focal_distance > 0.1f) {
            float focus_dist = p.dof_focal_distance;
            float aperture_r = clamp(0.35f / max(p.dof_f_stop, 0.25f), 0.0f, 0.65f);
            uint32_t blades = max(3u, min(p.dof_aperture_blades, 12u));
            float u_r = sqrt(randf(rng));
            float u_a = randf(rng);
            float sector = (2.0f * PT_PI) / float(blades);
            float idx_b = floor(u_a * float(blades));
            float frac = u_a * float(blades) - idx_b;
            float a0 = idx_b * sector;
            float a1 = a0 + sector;
            float vx = cos(a0) * (1.0f - frac) + cos(a1) * frac;
            float vy = sin(a0) * (1.0f - frac) + sin(a1) * frac;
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

        float3 throughput = float3(1.0f);
        float3 sample_rad = float3(0.0f);
        bool specular_bounce = true;
        float prev_bsdf_pdf = 0.0f;
        bool in_water = false;
        uint32_t glass_passes = 0u;
        uint32_t bounce = 0u;
        const uint32_t max_total_steps = max_bounces + MAX_GLASS_PASSES + 2u;

        for (uint32_t step = 0u; step < max_total_steps && bounce < max_bounces; ++step) {
            RadiancePayload pay;
            bool did_hit = trace_radiance_ray(
                scene, instances, atlas_rgba, atlas_normal_tex, atlas_specular_tex,
                entity_skins, p, ray_orig, ray_dir,
                (step == 0u) ? 1e-3f : 1e-4f, 1000.0f, pay);

            if (did_hit && in_water) {
                float dist = max(pay.t, 0.0f);
                float3 sigma_a = float3(0.42f, 0.14f, 0.08f);
                throughput *= exp(-sigma_a * dist);
            }

            if (!did_hit) {
                float3 sky = eval_sky(ray_dir, specular_bounce || bounce == 0u, p);
                if (bounce > 0u && !specular_bounce) {
                    sky = sky * 1.45f + float3(0.03f, 0.04f, 0.06f);
                }
                if (glass_passes > 0u) {
                    sky = clamp(sky, 0.0f, 6.0f);
                }
                sample_rad += throughput * sky;
                if (step == 0u && s == 0u) {
                    first_diffuse_albedo = clamp(sky, 0.0f, 1.0f);
                    first_spec_albedo = float3(0.0f);
                    first_normal = -ray_dir;
                    first_roughness = 1.0f;
                    first_depth = 0.0f;
                    if (p.reset_history == 0u) {
                        float3 far_pt = cam_origin + ray_dir * 500.0f;
                        float4 prev_clip = mul_mat4_vec4(p.prev_view_proj, float4(far_pt, 1.0f));
                        if (prev_clip.w > 1e-4f) {
                            float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                            float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                            first_motion = float2((puv_x - uv_x) * float(w), (puv_y - uv_y) * float(h));
                        }
                    }
                }
                break;
            }

            float3 geo_n = (dot(ray_dir, pay.geo_normal) < 0.0f) ? pay.geo_normal : -pay.geo_normal;
            float3 hit_n = pay.normal;
            bool front_face = dot(ray_dir, hit_n) < 0.0f;
            float3 n = front_face ? hit_n : -hit_n;
            if (dot(n, geo_n) < 0.05f) n = geo_n;

            if (step == 0u && s == 0u) {
                got_primary_hit = true;
                primary_hit_t = min(pay.t, 220.0f);
                first_diffuse_albedo = clamp(pay.albedo * (1.0f - pay.metallic), 0.0f, 1.0f);
                first_spec_albedo = clamp(pay.f0, 0.0f, 1.0f);
                first_normal = n;
                first_roughness = clamp(sqrt(clamp(pay.roughness, 0.02f, 1.0f)), 0.0f, 1.0f);
                float4 curr_clip = mul_mat4_vec4(p.view_proj, float4(pay.pos, 1.0f));
                if (curr_clip.w > 1e-5f) {
                    first_depth = clamp(curr_clip.z / curr_clip.w, 0.0f, 1.0f);
                }
                if (p.reset_history == 0u) {
                    float4 prev_clip = mul_mat4_vec4(p.prev_view_proj, float4(pay.pos, 1.0f));
                    if (prev_clip.w > 1e-4f) {
                        float puv_x = (prev_clip.x / prev_clip.w) * 0.5f + 0.5f;
                        float puv_y = 0.5f - (prev_clip.y / prev_clip.w) * 0.5f;
                        first_motion = float2((puv_x - uv_x) * float(w), (puv_y - uv_y) * float(h));
                    }
                }
            }

            // Emissive contribution with balance-heuristic MIS
            if (dot(pay.emission, pay.emission) > 1e-6f) {
                float3 mixed_em = apply_emissive_light_mix(pay.emission, pay.light_source, p);
                if (specular_bounce || bounce == 0u || p.emissive_count == 0u || p.emissive_total_power <= 1e-6f) {
                    sample_rad += throughput * mixed_em;
                } else {
                    float cos_l = max(fabs(dot(pay.geo_normal, ray_dir)), 0.01f);
                    float area = max(pay.emissive_area, 1e-4f);
                    float tri_power = max(area * luminance3(pay.emission), 1e-5f);
                    float p_tri = clamp(tri_power / p.emissive_total_power, 1e-6f, 1.0f);
                    float pdf_light = p_tri * (pay.t * pay.t) / (area * cos_l);
                    float w_bsdf = balance_heuristic(prev_bsdf_pdf, pdf_light);
                    sample_rad += throughput * mixed_em * w_bsdf;
                }
            }

            const bool is_water = (pay.flags & PT_MAT_WATER) != 0u;
            const bool is_glass = (pay.flags & PT_MAT_GLASS) != 0u;

            if (is_glass) {
                float cosi = clamp(-dot(ray_dir, n), 0.0f, 1.0f);
                constexpr float ior = 1.50f;
                constexpr float r0 = ((1.0f - ior) / (1.0f + ior)) * ((1.0f - ior) / (1.0f + ior));
                float fresnel = clamp(r0 + (1.0f - r0) * pow(1.0f - cosi, 5.0f), 0.04f, 0.88f);
                float3 glass_tint = mix(float3(1.0f), pay.albedo, clamp(pay.alpha * 0.75f, 0.05f, 0.75f));

                float3 sun_dir = normalize3(load_f3(p.sun_dir));
                if (sun_dir.y > -0.04f && dot(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = pow(max(dot(n, hvec), 0.0f), 128.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(
                            scene, instances, atlas_rgba, entity_skins, p,
                            offset_ray(pay.pos, geo_n), s_jitter, 400.0f);
                        float3 sun_col = load_f3(p.sun_color);
                        float3 glint = sun_col * sun_tr * (spec * p.sun_intensity * 1.1f);
                        float glint_max = (p.dof_enabled != 0u) ? 16.0f : 4.0f;
                        sample_rad += throughput * clamp(glint, 0.0f, glint_max);
                    }
                }

                if (glass_passes < MAX_GLASS_PASSES) {
                    ++glass_passes;
                    if (randf(rng) < fresnel * 0.65f) {
                        float3 refl_dir = normalize3(reflect(ray_dir, n));
                        if (dot(refl_dir, geo_n) <= 0.0f) refl_dir = normalize3(reflect(ray_dir, geo_n));
                        ray_dir = refl_dir;
                        ray_orig = offset_ray(pay.pos, geo_n);
                        throughput *= 0.85f;
                        specular_bounce = true;
                        ++bounce;
                    } else {
                        ray_orig = offset_ray(pay.pos, -geo_n);
                        throughput *= glass_tint;
                        specular_bounce = true;
                    }
                    continue;
                }
                sample_rad += throughput * clamp(eval_sky(ray_dir, false, p) * 0.35f, 0.0f, 2.0f);
                break;
            }

            if (is_water) {
                n = perturb_water_normal(pay.pos, n, p.time_secs, p);
                if (dot(n, -ray_dir) < 0.04f) {
                    n = normalize3(mix(n, geo_n, 0.5f));
                }
                const bool entering = !in_water;
                const float ior = 1.333f;
                const float eta = entering ? (1.0f / ior) : ior;
                float cosi = clamp(-dot(ray_dir, n), 0.0f, 1.0f);
                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float fresnel = r0 + (1.0f - r0) * pow(1.0f - cosi, 5.0f);
                fresnel = clamp(fresnel * max(p.water_reflection, 0.2f) + 0.04f, 0.04f, 0.96f);

                float3 surface_tint = mix(float3(0.82f, 0.94f, 0.98f), pay.albedo, 0.15f);

                float3 sun_dir = normalize3(load_f3(p.sun_dir));
                if (entering && sun_dir.y > -0.04f && dot(n, sun_dir) > 0.0f) {
                    float3 s_jitter = sample_sun_cone(sun_dir, rng);
                    float3 hvec = normalize3(s_jitter - ray_dir);
                    float spec = pow(max(dot(n, hvec), 0.0f), 96.0f);
                    if (spec > 1e-4f) {
                        float3 sun_tr = trace_shadow_transmittance(
                            scene, instances, atlas_rgba, entity_skins, p,
                            offset_ray(pay.pos, geo_n), s_jitter, 400.0f);
                        float3 sun_col = load_f3(p.sun_color);
                        sample_rad += throughput * sun_col * sun_tr * (spec * p.sun_intensity * 1.6f);
                    }
                }

                float3 refr_dir;
                bool can_refract = refract3(ray_dir, n, eta, refr_dir);
                if (!can_refract || randf(rng) < fresnel) {
                    ray_dir = normalize3(reflect(ray_dir, n));
                    if (dot(ray_dir, geo_n) <= 0.0f) ray_dir = normalize3(reflect(ray_dir, geo_n));
                    ray_orig = offset_ray(pay.pos, geo_n);
                } else {
                    ray_dir = normalize3(refr_dir);
                    ray_orig = offset_ray(pay.pos, -geo_n);
                    in_water = !in_water;
                    throughput *= surface_tint;
                }
                specular_bounce = true;
                ++bounce;
                continue;
            }

            // Diffuse / LabPBR GGX Microfacet surface
            float3 albedo = pay.albedo;
            float3 view_dir = -ray_dir;
            float alpha = clamp(pay.roughness, 0.02f, 1.0f);
            float metallic = clamp(pay.metallic, 0.0f, 1.0f);
            float3 f0 = pay.f0;
            float ndv = clamp(dot(n, view_dir), 1e-4f, 1.0f);
            float3 f_view = fresnel_schlick(ndv, f0);
            float spec_e = luminance3(f_view);
            float diff_e = luminance3(albedo) * (1.0f - metallic) * (1.0f - spec_e);
            float p_spec = clamp(spec_e / max(spec_e + diff_e, 1e-5f), (metallic > 0.5f) ? 0.5f : 0.05f, 0.95f);

            // Local block-light GI fill on primary diffuse hits
            if (bounce == 0u && pay.block_light > 0.5f && dot(pay.emission, pay.emission) < 1e-4f) {
                float bl_n = clamp(pay.block_light / 15.0f, 0.0f, 1.0f);
                float bl_curve = pow(bl_n, 2.1f);
                float3 bl_col = apply_emissive_light_mix(block_light_tint(pay.light_source) * bl_curve, pay.light_source, p);
                sample_rad += throughput * albedo * (1.0f - metallic) * bl_col * 1.45f;
            }

            // Direct Sun Next Event Estimation
            float3 sun_dir = normalize3(load_f3(p.sun_dir));
            if (sun_dir.y > -0.06f) {
                float3 s_jitter = sample_sun_cone(sun_dir, rng);
                float ndl = dot(n, s_jitter);
                if (ndl > 0.0f) {
                    float3 tr = trace_shadow_transmittance(
                        scene, instances, atlas_rgba, entity_skins, p,
                        offset_ray(pay.pos, geo_n), s_jitter, 450.0f);
                    float cloud_tr = eval_cloud_transmittance(pay.pos, s_jitter, p);
                    float caustic_boost = 1.0f;
                    if (in_water && p.caustics_strength > 0.001f) {
                        caustic_boost = 1.0f + eval_water_caustics(pay.pos, p.time_secs, p.wave_speed) * p.caustics_strength;
                    }
                    float rain_att = 1.0f - 0.72f * clamp(p.weather_rain, 0.0f, 1.0f);
                    float sun_mix = max(p.light_mix[0], 0.0f);
                    float3 sun_col = load_f3(p.sun_color);
                    float3 brdf = eval_ggx_brdf(n, view_dir, s_jitter, albedo, metallic, f0, alpha);
                    sample_rad += throughput * brdf * sun_col * tr * (ndl * p.sun_intensity * 3.1f * rain_att * cloud_tr * caustic_boost * sun_mix);
                }
            }

            // Emissive Triangle NEE (4 stratified power-CDF samples) + balance-heuristic MIS
            if (p.emissive_count > 0u && emissive_cdf != nullptr && emissives != nullptr && p.emissive_total_power > 1e-6f) {
                constexpr float inv_nee = 1.0f / float(NEE_SAMPLES);
                float3 nee_sum = float3(0.0f);
                for (uint32_t ni = 0u; ni < NEE_SAMPLES; ++ni) {
                    float u_cdf = (float(ni) + randf(rng)) * inv_nee;
                    uint32_t li = sample_emissive_cdf(u_cdf, emissive_cdf, p.emissive_count, p.emissive_total_power);
                    PtEmissiveTri tri = emissives[li];
                    float r1 = sqrt(randf(rng));
                    float r2 = randf(rng);
                    float bu = 1.0f - r1;
                    float bv = r1 * (1.0f - r2);
                    float bw = r1 * r2;
                    float3 lp = float3(
                        tri.v0[0] * bu + tri.v1[0] * bv + tri.v2[0] * bw,
                        tri.v0[1] * bu + tri.v1[1] * bv + tri.v2[1] * bw,
                        tri.v0[2] * bu + tri.v1[2] * bv + tri.v2[2] * bw);
                    float3 ln = load_f3_t(tri.normal);
                    float3 to_l = lp - pay.pos;
                    float dist2 = dot(to_l, to_l);
                    if (dist2 > 1e-4f && dist2 < 96.0f * 96.0f) {
                        float dist = sqrt(dist2);
                        float3 ldir = to_l / dist;
                        float ndl = dot(n, ldir);
                        float lnd = fabs(dot(ln, ldir));
                        if (ndl > 0.01f && lnd > 0.01f) {
                            float3 tr = trace_shadow_transmittance(
                                scene, instances, atlas_rgba, entity_skins, p,
                                offset_ray(pay.pos, geo_n), ldir, max(dist * 0.985f, 1e-3f));
                            if (dot(tr, tr) > 1e-5f) {
                                float p_tri = clamp(tri.power / p.emissive_total_power, 1e-6f, 1.0f);
                                float pdf_light = p_tri * max(dist2, 0.08f) / max(lnd * tri.area, 1e-6f);
                                float pdf_diff = ndl * PT_INV_PI;
                                float pdf_spec = pdf_ggx_dir(n, view_dir, ldir, alpha);
                                float pdf_bsdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                                float w_nee = balance_heuristic(pdf_light, pdf_bsdf);

                                float3 brdf = eval_ggx_brdf(n, view_dir, ldir, albedo, metallic, f0, alpha);
                                float3 em = apply_emissive_light_mix(load_f3_t(tri.emission), 0u, p);
                                float3 contrib = throughput * brdf * em * tr * (ndl * w_nee / max(pdf_light, 1e-6f));
                                nee_sum += clamp(contrib, 0.0f, 32.0f);
                            }
                        }
                    }
                }
                sample_rad += nee_sum * inv_nee;
            }

            // Indirect bounce lobe selection
            float u_lobe = randf(rng);
            float3 next_dir;
            bool is_trans = false;
            if (u_lobe < p_spec) {
                float3 hvec = sample_ggx_half_vector(n, alpha, randf(rng), randf(rng));
                next_dir = normalize3(reflect(ray_dir, hvec));
                float ndl = dot(n, next_dir);
                if (ndl <= 0.001f || dot(next_dir, geo_n) <= 0.0f) break;
                float vdh = max(dot(view_dir, hvec), 1e-5f);
                float ndh = max(dot(n, hvec), 1e-5f);
                float3 F = fresnel_schlick(vdh, f0);
                float G = G_Smith_GGX(ndv, ndl, alpha);
                throughput *= F * ((G * vdh) / max(ndv * ndh, 1e-6f)) / p_spec;
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = (alpha < 0.08f);
            } else {
                float sss_prob = ((pay.flags & PT_MAT_FOLIAGE) != 0u) ? 0.28f : (pay.sss * 0.22f);
                if (sss_prob > 0.02f && randf(rng) < sss_prob) {
                    next_dir = sample_cosine_hemisphere(-n, randf(rng), randf(rng));
                    is_trans = true;
                } else {
                    next_dir = sample_cosine_hemisphere(n, randf(rng), randf(rng));
                    if (dot(next_dir, geo_n) <= 0.0f) {
                        next_dir = normalize3(reflect(next_dir, geo_n));
                    }
                }
                float ndl = max(fabs(dot(n, next_dir)), 1e-4f);
                float3 kd = (float3(1.0f) - f_view) * (1.0f - metallic);
                throughput *= kd * albedo / max(1.0f - p_spec, 1e-4f);
                float pdf_diff = ndl * PT_INV_PI;
                float pdf_spec = is_trans ? 0.0f : pdf_ggx_dir(n, view_dir, next_dir, alpha);
                prev_bsdf_pdf = (1.0f - p_spec) * pdf_diff + p_spec * pdf_spec;
                specular_bounce = false;
            }

            if (bounce >= 1u) {
                float pr = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.1f, 0.92f);
                if (randf(rng) > pr) break;
                throughput /= pr;
            }

            ray_orig = offset_ray(pay.pos, is_trans ? -geo_n : geo_n);
            ray_dir = next_dir;
            ++bounce;
        }

        // Volumetric height-fog single scattering & god rays
        uint32_t fog_steps = min(p.volumetric_fog_steps, 16u);
        float fd = clamp(p.fog_density, 0.0f, 2.0f);
        float base_fog = fd * fd * 0.004f * (1.0f + clamp(p.weather_intensity, 0.0f, 1.5f) * 1.4f);
        if (fog_steps > 0u && base_fog > 1e-6f && primary_hit_t > 0.2f) {
            float3 sun_dir = normalize3(load_f3(p.sun_dir));
            if (sun_dir.y > -0.05f) {
                float3 sun_col = load_f3(p.sun_color);
                float march_max = min(primary_hit_t, 180.0f);
                float dt = march_max / float(fog_steps);
                float phase = phase_hg(dot(primary_dir, sun_dir), 0.62f);
                float rain_att = 1.0f - 0.55f * clamp(p.weather_rain, 0.0f, 1.0f);
                float sun_mix = max(p.light_mix[0], 0.0f);
                float trans = 1.0f;
                float3 scatter = float3(0.0f);
                for (uint32_t k = 0u; k < fog_steps; ++k) {
                    float t_s = (float(k) + randf(rng)) * dt;
                    float3 p_s = primary_orig + primary_dir * t_s;
                    float height_atten = exp(-max(p_s.y - 62.0f, 0.0f) * 0.032f);
                    float sigma = base_fog * height_atten;
                    if (sigma > 1e-6f) {
                        float3 tr_sun = trace_shadow_transmittance(
                            scene, instances, atlas_rgba, entity_skins, p, p_s, sun_dir, 300.0f);
                        float tr_cloud = eval_cloud_transmittance(p_s, sun_dir, p);
                        scatter += sun_col * tr_sun * (trans * sigma * dt * phase * tr_cloud * p.sun_intensity * rain_att * sun_mix);
                        trans *= exp(-sigma * dt);
                    }
                }
                sample_rad = sample_rad * trans + scatter;
            }
        }

        float sample_clamp = (p.dof_enabled != 0u) ? 96.0f : 24.0f;
        accum_radiance += clamp(sample_rad, 0.0f, sample_clamp);
    }

    float3 final_rad = accum_radiance / float(spp);
    if (!got_primary_hit) {
        first_diffuse_albedo = clamp(first_diffuse_albedo, 0.0f, 1.0f);
    }

    beauty_buf[pixel_idx] = float4(final_rad, 1.0f);

    if (p.write_mfx_guides != 0u) {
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
