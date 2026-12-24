#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#include "nvidia_bridge.h"

namespace {

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float3 f3_max(float3 a, float b) {
    return make_float3(fmaxf(a.x, b), fmaxf(a.y, b), fmaxf(a.z, b));
}

__device__ __forceinline__ float3 f3_clamp(float3 a, float lo, float hi) {
    return make_float3(clampf(a.x, lo, hi), clampf(a.y, lo, hi), clampf(a.z, lo, hi));
}

__device__ __forceinline__ float3 f3_pow(float3 a, float p) {
    return make_float3(powf(fmaxf(a.x, 0.0f), p), powf(fmaxf(a.y, 0.0f), p), powf(fmaxf(a.z, 0.0f), p));
}

__device__ __forceinline__ float3 f3_mul(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 f3_mix(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

__device__ __forceinline__ float3 tonemap_agx_punchy(float3 val) {
    float3 v = make_float3(
        0.84247906f * val.x + 0.07843360f * val.y + 0.07922375f * val.z,
        0.04232824f * val.x + 0.87846864f * val.y + 0.07916613f * val.z,
        0.04237565f * val.x + 0.07843360f * val.y + 0.87914297f * val.z);
    v = f3_max(v, 1e-6f);
    v.x = clampf((log2f(v.x) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    v.y = clampf((log2f(v.y) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    v.z = clampf((log2f(v.z) + 12.47393f) / 16.5f, 0.0f, 1.0f);

    auto curve = [](float x) -> float {
        float x2 = x * x;
        float x4 = x2 * x2;
        return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x +
               0.4298f * x2 + 0.1191f * x - 0.00232f;
    };
    float3 c = make_float3(curve(v.x), curve(v.y), curve(v.z));
    float3 lin = make_float3(
        1.19687900f * c.x - 0.09802088f * c.y - 0.09902975f * c.z,
        -0.05289685f * c.x + 1.15190313f * c.y - 0.09896118f * c.z,
        -0.05297163f * c.x - 0.09804345f * c.y + 1.15107367f * c.z);
    float3 out = f3_pow(f3_clamp(lin, 0.0f, 1.0f), 2.2f);
    float lw = 0.2126f * out.x + 0.7152f * out.y + 0.0722f * out.z;
    out = f3_pow(out, 1.14f);
    out = f3_mix(make_float3(lw, lw, lw), out, 1.16f);
    return f3_clamp(out, 0.0f, 1.0f);
}

__device__ __forceinline__ float3 tonemap_aces(float3 x) {
    auto ch = [](float v) -> float {
        return clampf((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
    };
    return make_float3(ch(x.x), ch(x.y), ch(x.z));
}

__device__ __forceinline__ float3 tonemap_khronos_neutral(float3 col_in) {
    float3 c = f3_max(col_in, 0.0f);
    float x = fminf(c.x, fminf(c.y, c.z));
    float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    c.x -= offset;
    c.y -= offset;
    c.z -= offset;
    float peak = fmaxf(c.x, fmaxf(c.y, c.z));
    const float start_c = 0.76f;
    if (peak < start_c) {
        return f3_clamp(c, 0.0f, 1.0f);
    }
    float d = 1.0f - start_c;
    float new_peak = 1.0f - d * d / (peak + d - start_c);
    c = f3_mul(c, new_peak / peak);
    float g = 1.0f - 1.0f / (0.15f * (peak - new_peak) + 1.0f);
    return f3_clamp(f3_mix(c, make_float3(new_peak, new_peak, new_peak), g), 0.0f, 1.0f);
}

__device__ __forceinline__ float3 tonemap_reinhard_ext(float3 x) {
    auto ch = [](float v) -> float {
        return clampf((v * (1.0f + v / 16.0f)) / (1.0f + v), 0.0f, 1.0f);
    };
    return make_float3(ch(x.x), ch(x.y), ch(x.z));
}

__device__ __forceinline__ float3 linear_to_srgb(float3 c) {
    auto ch = [](float v) -> float {
        return (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * powf(fmaxf(v, 0.0f), 1.0f / 2.4f) - 0.055f);
    };
    return make_float3(ch(c.x), ch(c.y), ch(c.z));
}

__device__ __forceinline__ float3 apply_contrast(float3 x, float contrast) {
    auto ch = [contrast](float v) -> float {
        return (v < 0.5f) ? (0.5f * powf(2.0f * fmaxf(v, 0.0f), contrast))
                          : (1.0f - 0.5f * powf(2.0f * fmaxf(1.0f - v, 0.0f), contrast));
    };
    return make_float3(ch(x.x), ch(x.y), ch(x.z));
}

__device__ __forceinline__ float3 map_sdr_srgb(float3 hdr, const StageNvColorspaceParams& cfg) {
    if (cfg.vanilla != 0u) {
        return linear_to_srgb(f3_clamp(hdr, 0.0f, 1.0f));
    }
    float3 mapped;
    switch (cfg.tonemapper_id) {
    case 0u: mapped = tonemap_agx_punchy(hdr); break;
    case 1u: mapped = tonemap_aces(hdr); break;
    case 2u: mapped = tonemap_khronos_neutral(hdr); break;
    default: mapped = tonemap_reinhard_ext(hdr); break;
    }
    mapped = apply_contrast(mapped, clampf(cfg.contrast, 0.25f, 4.0f));
    return f3_clamp(linear_to_srgb(mapped), 0.0f, 1.0f);
}

__device__ __forceinline__ float3 rec709_to_rec2020(float3 c) {
    return f3_max(make_float3(
        0.6274039f * c.x + 0.3292830f * c.y + 0.0433131f * c.z,
        0.0690973f * c.x + 0.9195404f * c.y + 0.0113623f * c.z,
        0.0163914f * c.x + 0.0880133f * c.y + 0.8955953f * c.z), 0.0f);
}

__device__ __forceinline__ float3 soft_peak(float3 color, float peak) {
    float brightest = fmaxf(color.x, fmaxf(color.y, color.z));
    float knee = peak * 0.6f;
    if (brightest <= knee) return color;
    float range = peak - knee;
    float rolled = knee + range * (1.0f - expf(-(brightest - knee) / range));
    return f3_mul(color, rolled / brightest);
}

__device__ __forceinline__ float pq_oetf_channel(float l_norm) {
    const float m1 = 0.1593017578125f;
    const float m2 = 78.84375f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float y = clampf(l_norm, 0.0f, 1.0f);
    float ym1 = powf(y, m1);
    return powf((c1 + c2 * ym1) / (1.0f + c3 * ym1), m2);
}

__device__ __forceinline__ float hlg_oetf_channel(float e_in) {
    const float a = 0.17883277f;
    const float b = 0.28466892f;
    const float c = 0.55991073f;
    float e = clampf(e_in, 0.0f, 1.0f);
    return (e <= 1.0f / 12.0f) ? sqrtf(3.0f * e) : (a * logf(12.0f * e - b) + c);
}

__device__ __forceinline__ float3 hdr_contrast(float3 color, const StageNvColorspaceParams& cfg) {
    if (cfg.vanilla != 0u) return color;
    float c = clampf(cfg.contrast, 0.25f, 4.0f);
    return f3_mul(f3_pow(f3_mul(f3_max(color, 0.0f), 2.0f), c), 0.5f);
}

__device__ __forceinline__ float3 encode_hdr_transfer(float3 hdr_709, const StageNvColorspaceParams& cfg) {
    if (cfg.hdr_mode == 1u) {
        float3 lin2020 = rec709_to_rec2020(hdr_contrast(hdr_709, cfg));
        float peak_scale = fmaxf(cfg.sdr_white_nits, 80.0f) / 10000.0f;
        float max_norm = clampf(cfg.peak_nits / 10000.0f, 0.01f, 1.0f);
        float3 scaled = soft_peak(f3_mul(lin2020, peak_scale), max_norm);
        return make_float3(pq_oetf_channel(scaled.x), pq_oetf_channel(scaled.y), pq_oetf_channel(scaled.z));
    } else if (cfg.hdr_mode == 2u) {
        float3 lin2020 = rec709_to_rec2020(hdr_contrast(hdr_709, cfg));
        float3 norm = soft_peak(f3_mul(lin2020, 0.25f), 1.0f);
        return make_float3(hlg_oetf_channel(norm.x), hlg_oetf_channel(norm.y), hlg_oetf_channel(norm.z));
    }
    return map_sdr_srgb(hdr_709, cfg);
}

__device__ __forceinline__ float3 rgb_to_ycbcr_2020(float3 rgb) {
    const float kr = 0.2627f;
    const float kb = 0.0593f;
    const float kg = 1.0f - kr - kb;
    float y = kr * rgb.x + kg * rgb.y + kb * rgb.z;
    float cb = (rgb.z - y) / (2.0f * (1.0f - kb));
    float cr = (rgb.x - y) / (2.0f * (1.0f - kr));
    return make_float3(y, cb, cr);
}

__device__ __forceinline__ uint32_t quantize_y10(float y) {
    return (uint32_t)clampf(roundf(64.0f + y * 876.0f), 64.0f, 940.0f);
}

__device__ __forceinline__ uint32_t quantize_c10(float c) {
    return (uint32_t)clampf(roundf(512.0f + c * 896.0f), 64.0f, 960.0f);
}

__device__ __forceinline__ float fractf(float x) {
    return x - floorf(x);
}

__device__ __forceinline__ float3 load_hdr_surf(cudaSurfaceObject_t surf, uint32_t x, uint32_t y) {
    ushort4 px;
    surf2Dread(&px, surf, (int)(x * sizeof(ushort4)), (int)y);
    return make_float3(
        __half2float(__ushort_as_half(px.x)),
        __half2float(__ushort_as_half(px.y)),
        __half2float(__ushort_as_half(px.z)));
}

__device__ __forceinline__ float3 load_hdr_buf(const uint16_t* buf, uint32_t width, uint32_t x, uint32_t y) {
    size_t base = ((size_t)y * width + x) * 4u;
    return make_float3(
        __half2float(__ushort_as_half(buf[base])),
        __half2float(__ushort_as_half(buf[base + 1u])),
        __half2float(__ushort_as_half(buf[base + 2u])));
}

template <bool USE_SURF>
__device__ __forceinline__ float3 load_hdr(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t width, uint32_t x, uint32_t y) {
    return USE_SURF ? load_hdr_surf(surf, x, y) : load_hdr_buf(buf, width, x, y);
}

template <bool USE_SURF>
__global__ void kernel_hdr_to_rgba8(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t* out_words, StageNvColorspaceParams cfg) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cfg.width || y >= cfg.height) return;

    float3 hdr = load_hdr<USE_SURF>(surf, buf, cfg.width, x, y);
    float3 srgb = map_sdr_srgb(hdr, cfg);
    float noise = fractf(52.9829189f * fractf(float(x) * 0.06711056f + float(y) * 0.00583715f));
    uint32_t r = (uint32_t)fminf(floorf(srgb.x * 255.0f + noise), 255.0f);
    uint32_t g = (uint32_t)fminf(floorf(srgb.y * 255.0f + noise), 255.0f);
    uint32_t b = (uint32_t)fminf(floorf(srgb.z * 255.0f + noise), 255.0f);
    out_words[y * cfg.width + x] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

template <bool USE_SURF>
__global__ void kernel_hdr_to_yuv420p10(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t* out_words, StageNvColorspaceParams cfg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bx = gx * 4u;
    uint32_t by = gy * 2u;
    if (bx >= cfg.width || by >= cfg.height) return;

    uint32_t y_vals[2][4];
    float cb_sum[2] = {0.0f, 0.0f};
    float cr_sum[2] = {0.0f, 0.0f};
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        for (uint32_t dx = 0u; dx < 4u; ++dx) {
            uint32_t px = min(bx + dx, cfg.width - 1u);
            uint32_t py = min(by + dy, cfg.height - 1u);
            float3 enc = encode_hdr_transfer(load_hdr<USE_SURF>(surf, buf, cfg.width, px, py), cfg);
            float3 ycc = rgb_to_ycbcr_2020(enc);
            y_vals[dy][dx] = quantize_y10(ycc.x);
            uint32_t c_idx = dx / 2u;
            cb_sum[c_idx] += ycc.y;
            cr_sum[c_idx] += ycc.z;
        }
    }

    uint32_t y_row_words = cfg.width / 2u;
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        uint32_t row_base = (by + dy) * y_row_words + (bx / 2u);
        out_words[row_base] = y_vals[dy][0] | (y_vals[dy][1] << 16u);
        out_words[row_base + 1u] = y_vals[dy][2] | (y_vals[dy][3] << 16u);
    }

    uint32_t y_plane_words = (cfg.width * cfg.height) / 2u;
    uint32_t c_plane_words = (cfg.width * cfg.height) / 8u;
    uint32_t c_row_words = cfg.width / 4u;
    uint32_t c_word_idx = gy * c_row_words + gx;
    out_words[y_plane_words + c_word_idx] =
        quantize_c10(cb_sum[0] * 0.25f) | (quantize_c10(cb_sum[1] * 0.25f) << 16u);
    out_words[y_plane_words + c_plane_words + c_word_idx] =
        quantize_c10(cr_sum[0] * 0.25f) | (quantize_c10(cr_sum[1] * 0.25f) << 16u);
}

template <bool USE_SURF>
__global__ void kernel_hdr_to_p010(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t* out_words, StageNvColorspaceParams cfg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bx = gx * 2u;
    uint32_t by = gy * 2u;
    if (bx >= cfg.width || by >= cfg.height) return;

    uint32_t y_vals[2][2];
    float cb_sum = 0.0f;
    float cr_sum = 0.0f;
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        for (uint32_t dx = 0u; dx < 2u; ++dx) {
            uint32_t px = min(bx + dx, cfg.width - 1u);
            uint32_t py = min(by + dy, cfg.height - 1u);
            float3 enc = encode_hdr_transfer(load_hdr<USE_SURF>(surf, buf, cfg.width, px, py), cfg);
            float3 ycc = rgb_to_ycbcr_2020(enc);
            y_vals[dy][dx] = quantize_y10(ycc.x) << 6u;
            cb_sum += ycc.y;
            cr_sum += ycc.z;
        }
    }

    uint32_t y_row_words = cfg.width / 2u;
    out_words[by * y_row_words + gx] = y_vals[0][0] | (y_vals[0][1] << 16u);
    out_words[(by + 1u) * y_row_words + gx] = y_vals[1][0] | (y_vals[1][1] << 16u);

    uint32_t y_plane_words = (cfg.width * cfg.height) / 2u;
    uint32_t uv_row_words = cfg.width / 2u;
    uint32_t u = quantize_c10(cb_sum * 0.25f) << 6u;
    uint32_t v = quantize_c10(cr_sum * 0.25f) << 6u;
    out_words[y_plane_words + gy * uv_row_words + gx] = u | (v << 16u);
}

template <bool USE_SURF>
__global__ void kernel_hdr_to_rgba64(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t* out_words, StageNvColorspaceParams cfg) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cfg.width || y >= cfg.height) return;

    float3 enc = encode_hdr_transfer(load_hdr<USE_SURF>(surf, buf, cfg.width, x, y), cfg);
    uint32_t r = (uint32_t)clampf(roundf(enc.x * 65535.0f), 0.0f, 65535.0f);
    uint32_t g = (uint32_t)clampf(roundf(enc.y * 65535.0f), 0.0f, 65535.0f);
    uint32_t b = (uint32_t)clampf(roundf(enc.z * 65535.0f), 0.0f, 65535.0f);
    size_t base = ((size_t)y * cfg.width + x) * 2u;
    out_words[base] = r | (g << 16u);
    out_words[base + 1u] = b | (65535u << 16u);
}

} // namespace

__device__ __forceinline__ float3 rgb_to_ycbcr_709(float3 rgb) {
    const float kr = 0.2126f;
    const float kb = 0.0722f;
    const float kg = 1.0f - kr - kb;
    float y = kr * rgb.x + kg * rgb.y + kb * rgb.z;
    float cb = (rgb.z - y) / (2.0f * (1.0f - kb));
    float cr = (rgb.x - y) / (2.0f * (1.0f - kr));
    return make_float3(y, cb, cr);
}

template <bool USE_SURF>
__global__ void kernel_hdr_to_nv12(
    cudaSurfaceObject_t surf, const uint16_t* buf, uint32_t* out_words, StageNvColorspaceParams cfg) {
    uint32_t gx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bx = gx * 4u;
    uint32_t by = gy * 2u;
    if (bx >= cfg.width || by >= cfg.height) return;

    uint32_t y_vals[2][4];
    float cb_sum[2] = {0.0f, 0.0f};
    float cr_sum[2] = {0.0f, 0.0f};
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        for (uint32_t dx = 0u; dx < 4u; ++dx) {
            uint32_t px = min(bx + dx, cfg.width - 1u);
            uint32_t py = min(by + dy, cfg.height - 1u);
            float3 srgb = map_sdr_srgb(load_hdr<USE_SURF>(surf, buf, cfg.width, px, py), cfg);
            float3 ycc = rgb_to_ycbcr_709(srgb);
            float noise = fractf(52.9829189f * fractf(float(px) * 0.06711056f + float(py) * 0.00583715f));
            y_vals[dy][dx] = (uint32_t)clampf(floorf(16.0f + ycc.x * 219.0f + noise), 16.0f, 235.0f);
            uint32_t c_idx = dx / 2u;
            cb_sum[c_idx] += ycc.y;
            cr_sum[c_idx] += ycc.z;
        }
    }

    uint32_t y_row_words = cfg.width / 4u;
    for (uint32_t dy = 0u; dy < 2u; ++dy) {
        out_words[(by + dy) * y_row_words + gx] =
            y_vals[dy][0] | (y_vals[dy][1] << 8u) | (y_vals[dy][2] << 16u) | (y_vals[dy][3] << 24u);
    }

    uint32_t y_plane_words = (cfg.width * cfg.height) / 4u;
    uint32_t u0 = (uint32_t)clampf(roundf(128.0f + (cb_sum[0] * 0.25f) * 224.0f), 16.0f, 240.0f);
    uint32_t v0 = (uint32_t)clampf(roundf(128.0f + (cr_sum[0] * 0.25f) * 224.0f), 16.0f, 240.0f);
    uint32_t u1 = (uint32_t)clampf(roundf(128.0f + (cb_sum[1] * 0.25f) * 224.0f), 16.0f, 240.0f);
    uint32_t v1 = (uint32_t)clampf(roundf(128.0f + (cr_sum[1] * 0.25f) * 224.0f), 16.0f, 240.0f);
    out_words[y_plane_words + gy * y_row_words + gx] =
        u0 | (v0 << 8u) | (u1 << 16u) | (v1 << 24u);
}

template <bool SURF>
static void launch_colorspace_impl(
    cudaStream_t stream,
    cudaSurfaceObject_t hdr_surf,
    const uint16_t* hdr_buf,
    uint32_t* out_words,
    StageNvColorspaceParams cfg,
    uint32_t format) {
    dim3 block(8, 8, 1);
    if (format == 0u) {
        dim3 grid((cfg.width + 7u) / 8u, (cfg.height + 7u) / 8u, 1u);
        kernel_hdr_to_rgba8<SURF><<<grid, block, 0, stream>>>(hdr_surf, hdr_buf, out_words, cfg);
    } else if (format == 1u) {
        dim3 grid(((cfg.width / 4u) + 7u) / 8u, ((cfg.height / 2u) + 7u) / 8u, 1u);
        kernel_hdr_to_yuv420p10<SURF><<<grid, block, 0, stream>>>(hdr_surf, hdr_buf, out_words, cfg);
    } else if (format == 2u) {
        dim3 grid(((cfg.width / 2u) + 7u) / 8u, ((cfg.height / 2u) + 7u) / 8u, 1u);
        kernel_hdr_to_p010<SURF><<<grid, block, 0, stream>>>(hdr_surf, hdr_buf, out_words, cfg);
    } else if (format == 4u) {
        dim3 grid(((cfg.width / 4u) + 7u) / 8u, ((cfg.height / 2u) + 7u) / 8u, 1u);
        kernel_hdr_to_nv12<SURF><<<grid, block, 0, stream>>>(hdr_surf, hdr_buf, out_words, cfg);
    } else {
        dim3 grid((cfg.width + 7u) / 8u, (cfg.height + 7u) / 8u, 1u);
        kernel_hdr_to_rgba64<SURF><<<grid, block, 0, stream>>>(hdr_surf, hdr_buf, out_words, cfg);
    }
}

extern "C" cudaError_t stage_launch_colorspace(
    cudaStream_t stream,
    cudaSurfaceObject_t hdr_surf,
    const uint16_t* hdr_buf,
    bool use_surface,
    uint32_t* out_words,
    StageNvColorspaceParams cfg,
    uint32_t format) {
    if (use_surface) {
        launch_colorspace_impl<true>(stream, hdr_surf, hdr_buf, out_words, cfg, format);
    } else {
        launch_colorspace_impl<false>(stream, hdr_surf, hdr_buf, out_words, cfg, format);
    }
    return cudaGetLastError();
}
