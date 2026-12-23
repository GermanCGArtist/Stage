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
