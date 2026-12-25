#include <metal_stdlib>
#include "metal_pt.h"

using namespace metal;

kernel void stage_accum_blend_kernel(
    const device float4* src [[buffer(0)]],
    device float4* accum [[buffer(1)]],
    device float4* accum_var [[buffer(2)]],
    constant PtPostParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint count = p.src_w * p.src_h;
    if (gid >= count) return;

    float4 c = src[gid];
    const bool reset = (p.reset != 0u);
    if (!reset && c.w < 0.5f) {
        return;
    }
    float cr = isfinite(c.x) ? max(0.0f, c.x) : 0.0f;
    float cg = isfinite(c.y) ? max(0.0f, c.y) : 0.0f;
    float cb = isfinite(c.z) ? max(0.0f, c.z) : 0.0f;
    float lum = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;

    if (reset) {
        accum[gid] = float4(cr, cg, cb, 1.0f);
        if (accum_var) {
            accum_var[gid] = float4(lum, 0.0f, 1.0f, 0.0f);
        }
    } else {
        float total = float(p.prev_samples + p.added_samples);
        float w_prev = float(p.prev_samples) / max(total, 1.0f);
        float w_new = float(p.added_samples) / max(total, 1.0f);
        float4 a = accum[gid];
        float ar = isfinite(a.x) ? max(0.0f, a.x) : 0.0f;
        float ag = isfinite(a.y) ? max(0.0f, a.y) : 0.0f;
        float ab = isfinite(a.z) ? max(0.0f, a.z) : 0.0f;
        accum[gid] = float4(
            ar * w_prev + cr * w_new,
            ag * w_prev + cg * w_new,
            ab * w_prev + cb * w_new,
            1.0f);
        if (accum_var) {
            float4 v = accum_var[gid];
            float n = v.z + 1.0f;
            float delta = lum - v.x;
            float mean = v.x + delta / n;
            float delta2 = lum - mean;
            float m2 = v.y + delta * delta2;
            accum_var[gid] = float4(mean, max(0.0f, m2), n, v.w);
        }
    }
}

kernel void stage_copy_accum_to_mfx_kernel(
    const device float4* accum [[buffer(0)]],
    constant PtPostParams& p [[buffer(1)]],
    texture2d<float, access::write> mfx_color [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;
    float4 c = accum[gid.y * p.src_w + gid.x];
    float r = isfinite(c.x) ? clamp(c.x, 0.0f, 65000.0f) : 0.0f;
    float g = isfinite(c.y) ? clamp(c.y, 0.0f, 65000.0f) : 0.0f;
    float b = isfinite(c.z) ? clamp(c.z, 0.0f, 65000.0f) : 0.0f;
    mfx_color.write(float4(r, g, b, 1.0f), gid);
}

inline float4 bloom_soft_threshold(float r, float g, float b, float threshold) {
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;
    r = max(0.0f, r);
    g = max(0.0f, g);
    b = max(0.0f, b);
    float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float soft = 0.5f * max(threshold, 0.01f);
    float knee = clamp(lum - threshold + soft, 0.0f, 2.0f * soft);
    float contrib = max(lum - threshold, (knee * knee) / (4.0f * soft + 1e-5f));
    float scale = (lum > 1e-5f) ? min(contrib / lum, 16.0f) : 0.0f;
    return float4(r * scale, g * scale, b * scale, 1.0f);
}

kernel void stage_bloom_threshold_buf_kernel(
    const device float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant PtPostParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    uint sx0 = min(gid.x * 2u, p.src_w - 1u);
    uint sy0 = min(gid.y * 2u, p.src_h - 1u);
    uint sx1 = min(sx0 + 1u, p.src_w - 1u);
    uint sy1 = min(sy0 + 1u, p.src_h - 1u);
    float4 c = 0.25f * (
        src[sy0 * p.src_w + sx0] +
        src[sy0 * p.src_w + sx1] +
        src[sy1 * p.src_w + sx0] +
        src[sy1 * p.src_w + sx1]);
    dst[gid.y * p.dst_w + gid.x] = bloom_soft_threshold(c.x, c.y, c.z, p.threshold);
}

kernel void stage_bloom_threshold_tex_kernel(
    texture2d<float, access::read> src [[texture(0)]],
    device float4* dst [[buffer(0)]],
    constant PtPostParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    uint sx0 = min(gid.x * 2u, p.src_w - 1u);
    uint sy0 = min(gid.y * 2u, p.src_h - 1u);
    uint sx1 = min(sx0 + 1u, p.src_w - 1u);
    uint sy1 = min(sy0 + 1u, p.src_h - 1u);
    float4 c = 0.25f * (
        src.read(uint2(sx0, sy0)) +
        src.read(uint2(sx1, sy0)) +
        src.read(uint2(sx0, sy1)) +
        src.read(uint2(sx1, sy1)));
    dst[gid.y * p.dst_w + gid.x] = bloom_soft_threshold(c.x, c.y, c.z, p.threshold);
}

kernel void stage_bloom_blur_1d_kernel(
    const device float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant PtPostParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.src_w || gid.y >= p.src_h) return;
    constexpr float weights[7] = {
        0.13298f, 0.12585f, 0.10670f, 0.08102f, 0.05512f, 0.03358f, 0.01832f
    };
    float4 sum = src[gid.y * p.src_w + gid.x] * weights[0];
    int dx = int(p.dir_x);
    int dy = p.dir_y;
    for (int k = 1; k <= 6; ++k) {
        int px1 = clamp(int(gid.x) + dx * k * 2, 0, int(p.src_w) - 1);
        int py1 = clamp(int(gid.y) + dy * k * 2, 0, int(p.src_h) - 1);
        int px2 = clamp(int(gid.x) - dx * k * 2, 0, int(p.src_w) - 1);
        int py2 = clamp(int(gid.y) - dy * k * 2, 0, int(p.src_h) - 1);
        sum += (src[uint(py1) * p.src_w + uint(px1)] + src[uint(py2) * p.src_w + uint(px2)]) * weights[k];
    }
    dst[gid.y * p.src_w + gid.x] = float4(sum.xyz, 1.0f);
}

inline float3 sample_bloom_bilinear(
    const device float4* bloom,
    uint2 gid,
    constant PtPostParams& p)
{
    float fx = (float(gid.x) + 0.5f) * (float(p.src_w) / float(p.dst_w)) - 0.5f;
    float fy = (float(gid.y) + 0.5f) * (float(p.src_h) / float(p.dst_h)) - 0.5f;
    fx = clamp(fx, 0.0f, float(p.src_w - 1u));
    fy = clamp(fy, 0.0f, float(p.src_h - 1u));
    uint x0 = uint(fx);
    uint y0 = uint(fy);
    uint x1 = min(x0 + 1u, p.src_w - 1u);
    uint y1 = min(y0 + 1u, p.src_h - 1u);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    float3 b00 = bloom[y0 * p.src_w + x0].xyz;
    float3 b10 = bloom[y0 * p.src_w + x1].xyz;
    float3 b01 = bloom[y1 * p.src_w + x0].xyz;
    float3 b11 = bloom[y1 * p.src_w + x1].xyz;
    return mix(mix(b00, b10, tx), mix(b01, b11, tx), ty);
}

kernel void stage_composite_buf_to_half4_kernel(
    const device float4* src [[buffer(0)]],
    const device float4* bloom [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant PtPostParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    uint idx = gid.y * p.dst_w + gid.x;
    float4 c = src[idx];
    float3 rgb = float3(
        isfinite(c.x) ? max(0.0f, c.x) : 0.0f,
        isfinite(c.y) ? max(0.0f, c.y) : 0.0f,
        isfinite(c.z) ? max(0.0f, c.z) : 0.0f);
    if (bloom && p.intensity > 1e-4f) {
        rgb += sample_bloom_bilinear(bloom, gid, p) * p.intensity;
    }
    rgb = min(rgb, float3(65000.0f));
    dst[idx] = half4(half(rgb.x), half(rgb.y), half(rgb.z), half(1.0f));
}

kernel void stage_composite_tex_to_half4_kernel(
    texture2d<float, access::read> src [[texture(0)]],
    const device float4* bloom [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant PtPostParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
    float4 c = src.read(gid);
    float3 rgb = float3(
        isfinite(c.x) ? max(0.0f, c.x) : 0.0f,
        isfinite(c.y) ? max(0.0f, c.y) : 0.0f,
        isfinite(c.z) ? max(0.0f, c.z) : 0.0f);
    if (bloom && p.intensity > 1e-4f) {
        rgb += sample_bloom_bilinear(bloom, gid, p) * p.intensity;
    }
    rgb = min(rgb, float3(65000.0f));
    dst[gid.y * p.dst_w + gid.x] = half4(half(rgb.x), half(rgb.y), half(rgb.z), half(1.0f));
}
