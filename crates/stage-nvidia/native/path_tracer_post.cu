#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void float4_to_half4_kernel(
    const float4* __restrict__ src,
    ushort4* __restrict__ dst,
    uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 c = src[i];
    // Guard against NaN/Inf from extreme grazing samples before writing half floats.
    float r = isfinite(c.x) ? fmaxf(0.0f, fminf(c.x, 65000.0f)) : 0.0f;
    float g = isfinite(c.y) ? fmaxf(0.0f, fminf(c.y, 65000.0f)) : 0.0f;
    float b = isfinite(c.z) ? fmaxf(0.0f, fminf(c.z, 65000.0f)) : 0.0f;
    ushort4 out;
    out.x = __half_as_ushort(__float2half(r));
    out.y = __half_as_ushort(__float2half(g));
    out.z = __half_as_ushort(__float2half(b));
    out.w = __half_as_ushort(__float2half(1.0f));
    dst[i] = out;
}

__global__ void accum_blend_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ accum,
    float4* __restrict__ accum_var,
    float w_prev,
    float w_new,
    uint32_t reset,
    uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 c = src[i];
    // Adaptive sampling sentinel: beauty_out.w < 0.5 means pixel converged and was skipped.
    if (!reset && c.w < 0.5f) {
        return;
    }
    float cr = isfinite(c.x) ? fmaxf(0.0f, c.x) : 0.0f;
    float cg = isfinite(c.y) ? fmaxf(0.0f, c.y) : 0.0f;
    float cb = isfinite(c.z) ? fmaxf(0.0f, c.z) : 0.0f;
    float lum = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;

    if (reset) {
        accum[i] = make_float4(cr, cg, cb, 1.0f);
        if (accum_var) {
            accum_var[i] = make_float4(lum, 0.0f, 1.0f, 0.0f);
        }
    } else {
        float4 a = accum[i];
        float ar = isfinite(a.x) ? fmaxf(0.0f, a.x) : 0.0f;
        float ag = isfinite(a.y) ? fmaxf(0.0f, a.y) : 0.0f;
        float ab = isfinite(a.z) ? fmaxf(0.0f, a.z) : 0.0f;
        accum[i] = make_float4(
            ar * w_prev + cr * w_new,
            ag * w_prev + cg * w_new,
            ab * w_prev + cb * w_new,
            1.0f);
        if (accum_var) {
            float4 v = accum_var[i];
            float n = v.z + 1.0f;
            float delta = lum - v.x;
            float mean = v.x + delta / n;
            float delta2 = lum - mean;
            float m2 = v.y + delta * delta2;
            accum_var[i] = make_float4(mean, fmaxf(0.0f, m2), n, v.w);
        }
    }
}

__global__ void bloom_threshold_downsample_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t dst_w,
    uint32_t dst_h,
    float threshold)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    uint32_t sx0 = min(x * 2u, src_w - 1u);
    uint32_t sy0 = min(y * 2u, src_h - 1u);
    uint32_t sx1 = min(sx0 + 1u, src_w - 1u);
    uint32_t sy1 = min(sy0 + 1u, src_h - 1u);

    float4 c0 = src[sy0 * src_w + sx0];
    float4 c1 = src[sy0 * src_w + sx1];
    float4 c2 = src[sy1 * src_w + sx0];
    float4 c3 = src[sy1 * src_w + sx1];
    float r = 0.25f * (c0.x + c1.x + c2.x + c3.x);
    float g = 0.25f * (c0.y + c1.y + c2.y + c3.y);
    float b = 0.25f * (c0.z + c1.z + c2.z + c3.z);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;
    r = fmaxf(0.0f, r);
    g = fmaxf(0.0f, g);
    b = fmaxf(0.0f, b);

    float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float soft = 0.5f * fmaxf(threshold, 0.01f);
    float knee = fmaxf(0.0f, lum - threshold + soft);
    knee = fminf(knee, 2.0f * soft);
    float contrib = fmaxf(lum - threshold, (knee * knee) / (4.0f * soft + 1e-5f));
    float scale = (lum > 1e-5f) ? fminf(contrib / lum, 16.0f) : 0.0f;
    dst[y * dst_w + x] = make_float4(r * scale, g * scale, b * scale, 1.0f);
}

__global__ void bloom_blur_1d_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    uint32_t w,
    uint32_t h,
    int dir_x,
    int dir_y)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    // 13-tap Gaussian weights (sigma ~ 3.2)
    static constexpr float weights[7] = {
        0.13298f, 0.12585f, 0.10670f, 0.08102f, 0.05512f, 0.03358f, 0.01832f
    };

    float4 sum = src[y * w + x];
    float wr = sum.x * weights[0];
    float wg = sum.y * weights[0];
    float wb = sum.z * weights[0];

    for (int k = 1; k <= 6; ++k) {
        int px1 = min(max(int(x) + dir_x * k * 2, 0), int(w) - 1);
        int py1 = min(max(int(y) + dir_y * k * 2, 0), int(h) - 1);
        int px2 = min(max(int(x) - dir_x * k * 2, 0), int(w) - 1);
        int py2 = min(max(int(y) - dir_y * k * 2, 0), int(h) - 1);
        float4 s1 = src[py1 * w + px1];
        float4 s2 = src[py2 * w + px2];
        wr += (s1.x + s2.x) * weights[k];
        wg += (s1.y + s2.y) * weights[k];
        wb += (s1.z + s2.z) * weights[k];
    }
    dst[y * w + x] = make_float4(wr, wg, wb, 1.0f);
}

__global__ void bloom_composite_to_half4_kernel(
    const float4* __restrict__ src,
    const float4* __restrict__ bloom,
    ushort4* __restrict__ dst,
    uint32_t out_w,
    uint32_t out_h,
    uint32_t bloom_w,
    uint32_t bloom_h,
    float bloom_intensity)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_w || y >= out_h) return;

    uint32_t i = y * out_w + x;
    float4 c = src[i];
    float r = isfinite(c.x) ? fmaxf(0.0f, c.x) : 0.0f;
    float g = isfinite(c.y) ? fmaxf(0.0f, c.y) : 0.0f;
    float b = isfinite(c.z) ? fmaxf(0.0f, c.z) : 0.0f;

    if (bloom && bloom_intensity > 1e-4f) {
        // Bilinear sample from half-res bloom buffer
        float fx = (float(x) + 0.5f) * (float(bloom_w) / float(out_w)) - 0.5f;
        float fy = (float(y) + 0.5f) * (float(bloom_h) / float(out_h)) - 0.5f;
        fx = fminf(fmaxf(fx, 0.0f), float(bloom_w - 1u));
        fy = fminf(fmaxf(fy, 0.0f), float(bloom_h - 1u));
        uint32_t x0 = uint32_t(fx);
        uint32_t y0 = uint32_t(fy);
        uint32_t x1 = min(x0 + 1u, bloom_w - 1u);
        uint32_t y1 = min(y0 + 1u, bloom_h - 1u);
        float tx = fx - float(x0);
        float ty = fy - float(y0);
        float4 b00 = bloom[y0 * bloom_w + x0];
        float4 b10 = bloom[y0 * bloom_w + x1];
        float4 b01 = bloom[y1 * bloom_w + x0];
        float4 b11 = bloom[y1 * bloom_w + x1];
        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;
        float br = b00.x * w00 + b10.x * w10 + b01.x * w01 + b11.x * w11;
        float bg = b00.y * w00 + b10.y * w10 + b01.y * w01 + b11.y * w11;
        float bb = b00.z * w00 + b10.z * w10 + b01.z * w01 + b11.z * w11;
        r += br * bloom_intensity;
        g += bg * bloom_intensity;
        b += bb * bloom_intensity;
    }

    r = fminf(r, 65000.0f);
    g = fminf(g, 65000.0f);
    b = fminf(b, 65000.0f);
    ushort4 out;
    out.x = __half_as_ushort(__float2half(r));
    out.y = __half_as_ushort(__float2half(g));
    out.z = __half_as_ushort(__float2half(b));
    out.w = __half_as_ushort(__float2half(1.0f));
    dst[i] = out;
}

extern "C" cudaError_t launch_accum_blend(
    const float4* src_beauty,
    float4* accum,
    float4* accum_var,
    uint32_t prev_samples,
    uint32_t added_samples,
    uint32_t pixel_count,
    cudaStream_t stream)
{
    if (pixel_count == 0) return cudaSuccess;
    const uint32_t block = 256;
    const uint32_t grid = (pixel_count + block - 1) / block;
    const uint32_t reset = (prev_samples == 0) ? 1u : 0u;
    const float total = float(prev_samples + added_samples);
    const float w_prev = reset ? 0.0f : (float(prev_samples) / total);
    const float w_new = reset ? 1.0f : (float(added_samples) / total);
    accum_blend_kernel<<<grid, block, 0, stream>>>(
        src_beauty,
        accum,
        accum_var,
        w_prev,
        w_new,
        reset,
        pixel_count);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_bloom_and_half4(
    const float4* src,
    float4* bloom_a,
    float4* bloom_b,
    uint16_t* dst_rgba16f,
    uint32_t out_w,
    uint32_t out_h,
    uint32_t bloom_w,
    uint32_t bloom_h,
    float bloom_threshold,
    float bloom_intensity,
    cudaStream_t stream)
{
    if (out_w == 0 || out_h == 0) return cudaSuccess;
    dim3 blk(16, 16);
    if (bloom_a && bloom_b && bloom_w > 0 && bloom_h > 0 && bloom_intensity > 1e-4f) {
        dim3 bgrid((bloom_w + 15u) / 16u, (bloom_h + 15u) / 16u);
        bloom_threshold_downsample_kernel<<<bgrid, blk, 0, stream>>>(
            src, bloom_a, out_w, out_h, bloom_w, bloom_h, bloom_threshold);
        bloom_blur_1d_kernel<<<bgrid, blk, 0, stream>>>(bloom_a, bloom_b, bloom_w, bloom_h, 1, 0);
        bloom_blur_1d_kernel<<<bgrid, blk, 0, stream>>>(bloom_b, bloom_a, bloom_w, bloom_h, 0, 1);
    }
    dim3 ogrid((out_w + 15u) / 16u, (out_h + 15u) / 16u);
    bloom_composite_to_half4_kernel<<<ogrid, blk, 0, stream>>>(
        src,
        bloom_a,
        reinterpret_cast<ushort4*>(dst_rgba16f),
        out_w,
        out_h,
        bloom_w,
        bloom_h,
        bloom_intensity);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_float4_to_half4(
    const float4* src,
    uint16_t* dst_rgba16f,
    uint32_t pixel_count,
    cudaStream_t stream)
{
    if (pixel_count == 0) return cudaSuccess;
    const uint32_t block = 256;
    const uint32_t grid = (pixel_count + block - 1) / block;
    float4_to_half4_kernel<<<grid, block, 0, stream>>>(
        src,
        reinterpret_cast<ushort4*>(dst_rgba16f),
        pixel_count);
    return cudaGetLastError();
}
