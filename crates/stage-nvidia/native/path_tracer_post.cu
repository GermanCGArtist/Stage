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
    float w_prev,
    float w_new,
    uint32_t reset,
    uint32_t count)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 c = src[i];
    float cr = isfinite(c.x) ? fmaxf(0.0f, c.x) : 0.0f;
    float cg = isfinite(c.y) ? fmaxf(0.0f, c.y) : 0.0f;
    float cb = isfinite(c.z) ? fmaxf(0.0f, c.z) : 0.0f;
    if (reset) {
        accum[i] = make_float4(cr, cg, cb, 1.0f);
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
    }
}

extern "C" cudaError_t launch_accum_blend(
    const float4* src_beauty,
    float4* accum,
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
        w_prev,
        w_new,
        reset,
        pixel_count);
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
