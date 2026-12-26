#include "nvidia_bridge.h"

#include <optix.h>
#include <optix_stubs.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "path_tracer.h"

extern "C" cudaError_t launch_accum_blend(
    const float4* src_beauty,
    float4* accum,
    float4* accum_var,
    uint32_t prev_samples,
    uint32_t added_samples,
    uint32_t pixel_count,
    cudaStream_t stream);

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
    cudaStream_t stream);

extern "C" cudaError_t launch_float4_to_half4(
    const float4* src,
    uint16_t* dst_rgba16f,
    uint32_t pixel_count,
    cudaStream_t stream);

namespace {

inline void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

inline float srgb_to_lin(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

#define CHECK_CUDA(expr)                                                          \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            write_err(err_buf, err_cap, std::string(#expr ": ") + cudaGetErrorString(_err)); \
            return -1;                                                            \
        }                                                                         \
    } while (0)

#define CHECK_OPTIX(expr)                                                         \
    do {                                                                          \
        OptixResult _res = (expr);                                                \
        if (_res != OPTIX_SUCCESS) {                                              \
            write_err(err_buf, err_cap, std::string(#expr ": ") + optixGetErrorString(_res)); \
            return -1;                                                            \
        }                                                                         \
    } while (0)

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

struct EmptyData {};

constexpr size_t GAS_BATCH = 16;

struct ChunkLayerGas {
    // Map entries are stable until erased. Invalidate the slot before
    // replacing or removing a layer whose compaction is still pending.
    ChunkLayerGas** batch_slot = nullptr;
    size_t build_bytes = 0;
    size_t face_bytes = 0;
    size_t gas_bytes = 0; // shrinks when the pending compaction finishes
    // All operations for a layer are ordered on this context's stream.
    // On devices without CUDA memory pools, keep ordinary allocations.
    cudaStream_t allocation_stream = nullptr;
    cudaError_t allocate(CUdeviceptr& dst, size_t bytes) {
        return allocation_stream
            ? cudaMallocAsync((void**)&dst, bytes, allocation_stream)
            : cudaMalloc((void**)&dst, bytes);
    }
    void release(CUdeviceptr& dst) {
        if (!dst) return;
        if (allocation_stream) cudaFreeAsync((void*)dst, allocation_stream);
        else cudaFree((void*)dst);
        dst = 0;
    }

    CUdeviceptr d_faces = 0;
    CUdeviceptr d_gas = 0;
    OptixTraversableHandle handle = 0;

    void free_all() {
        if (batch_slot) {
            *batch_slot = nullptr;
            batch_slot = nullptr;
        }
        release(d_faces);
        release(d_gas);
        face_bytes = 0;
        gas_bytes = 0;
        handle = 0;
    }
};

struct ChunkPtEntry {
    ChunkLayerGas layers[3]; // 0=opaque, 1=cutout, 2=translucent
    std::vector<PtEmissiveTri> emissives;

    void free_all() {
        for (auto& l : layers) l.free_all();
        emissives.clear();
    }
};

} // namespace

struct StageNvPtContext {
    CUcontext cu_ctx = nullptr;
    cudaStream_t stream = nullptr;
    OptixDeviceContext optix_ctx = nullptr;

    OptixModule module = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixProgramGroup pg_raygen = nullptr;
    OptixProgramGroup pg_miss_rad = nullptr;
    OptixProgramGroup pg_miss_sh = nullptr;
    OptixProgramGroup pg_hg_opaque_rad = nullptr;
    OptixProgramGroup pg_hg_opaque_sh = nullptr;
    OptixProgramGroup pg_hg_cutout_rad = nullptr;
    OptixProgramGroup pg_hg_cutout_sh = nullptr;
    OptixProgramGroup pg_hg_trans_rad = nullptr;
    OptixProgramGroup pg_hg_trans_sh = nullptr;
    OptixProgramGroup pg_hg_entity_rad = nullptr;
    OptixProgramGroup pg_hg_entity_sh = nullptr;

    OptixShaderBindingTable sbt{};
    CUdeviceptr d_raygen_rec = 0;
    CUdeviceptr d_miss_rec = 0;
    CUdeviceptr d_hitgroup_rec = 0;
    size_t hitgroup_cap = 0;

    // Scene
    std::map<std::pair<int32_t, int32_t>, ChunkPtEntry> chunks;
    std::vector<OptixInstance> static_instances;
    std::vector<SbtRecord<PtHitGroupData>> static_hg_recs;
    CUdeviceptr d_ias = 0;
    size_t ias_cap = 0;
    CUdeviceptr d_ias_inst = 0;
    size_t ias_inst_cap = 0;
    // GAS builds run serially on the context stream. Retain scratch and
    // the compacted-size word across all layers and chunk replacements.
    CUdeviceptr d_chunk_tmp = 0;
    size_t chunk_tmp_cap = 0;
    // BVH build inputs: corner positions, then indices.
    CUdeviceptr d_chunk_in = 0;
    size_t chunk_in_cap = 0;
    CUdeviceptr d_chunk_size = 0;
    struct BuildSlot {
        unsigned char* host = nullptr;
        size_t capacity = 0;
        ChunkLayerGas* layer = nullptr;
    };
    BuildSlot builds[GAS_BATCH]{};
    size_t build_count = 0;
    bool use_pool = false;
    CUdeviceptr d_ias_tmp = 0;
    size_t ias_tmp_cap = 0;
    OptixTraversableHandle ias_handle = 0;
    bool ias_dirty = false;
    bool chunks_dirty = true;
    bool ent_dirty = false;

    // Timing telemetry (ms)
    float last_ias_ms = 0.0f;
    float last_trace_ms = 0.0f;
    float last_denoise_ms = 0.0f;

    // Dynamic entity GAS (reusable pre-sized device buffers to avoid per-frame cudaMalloc churn)
    CUdeviceptr d_ent_verts = 0;
    size_t ent_verts_cap = 0;
    CUdeviceptr d_ent_inds = 0;
    size_t ent_inds_cap = 0;
    CUdeviceptr d_ent_gas = 0;
    size_t ent_gas_cap = 0;
    CUdeviceptr d_ent_gas_tmp = 0;
    size_t ent_gas_tmp_cap = 0;
    OptixTraversableHandle ent_gas_handle = 0;
    uint32_t ent_vcount = 0;
    uint32_t ent_icount = 0;
    bool had_ent_in_ias = false;

    // Entity 64x64 RGBA8 player skin slices
    CUdeviceptr d_ent_skins = 0;
    size_t ent_skins_cap = 0;
    uint32_t ent_skin_count = 0;

    // Emissive triangle list + power CDF
    CUdeviceptr d_emissives = 0;
    CUdeviceptr d_emissive_cdf = 0;
    uint32_t emissive_count = 0;
    float emissive_total_power = 0.0f;
    bool emissives_dirty = false;

    // Atlas (albedo + optional LabPBR 1.3 normal/specular texture objects)
    CUdeviceptr d_atlas = 0;
    cudaArray_t d_normal_arr = nullptr;
    cudaTextureObject_t atlas_normal_tex = 0;
    bool has_normal_atlas = false;
    cudaArray_t d_specular_arr = nullptr;
    cudaTextureObject_t atlas_specular_tex = 0;
    bool has_specular_atlas = false;
    uint32_t atlas_w = 0;
    uint32_t atlas_h = 0;
    float tile_size = 16.0f;
    float tile_stride = 16.0f;
    uint32_t atlas_cols = 1;

    // Launch params
    CUdeviceptr d_params = 0;

    // Working buffers
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    CUdeviceptr d_beauty = 0;
    CUdeviceptr d_accum = 0;
    CUdeviceptr d_accum_var = 0;
    uint32_t accum_samples = 0;
    CUdeviceptr d_albedo = 0;
    CUdeviceptr d_normal = 0;
    CUdeviceptr d_flow = 0;
    CUdeviceptr d_denoised = 0;
    CUdeviceptr d_prev_denoised = 0;
    CUdeviceptr d_internal_prev = 0;
    CUdeviceptr d_internal_curr = 0;
    CUdeviceptr d_bloom_a = 0;
    CUdeviceptr d_bloom_b = 0;
    uint32_t bloom_w = 0;
    uint32_t bloom_h = 0;
    CUdeviceptr d_out_half = 0;
    uint16_t* h_out_pinned = nullptr;
    size_t h_out_cap = 0;

    // OptiX Denoiser
    OptixDenoiser denoiser = nullptr;
    OptixDenoiserModelKind denoiser_kind = OPTIX_DENOISER_MODEL_KIND_AOV;
    uint32_t den_render_w = 0;
    uint32_t den_render_h = 0;
    uint32_t den_out_w = 0;
    uint32_t den_out_h = 0;
    uint32_t internal_guide_w = 0;
    uint32_t internal_guide_h = 0;
    size_t internal_guide_bytes = 0;
    CUdeviceptr d_den_state = 0;
    size_t den_state_bytes = 0;
    CUdeviceptr d_den_scratch = 0;
    size_t den_scratch_bytes = 0;
    CUdeviceptr d_den_intensity = 0;

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_after_trace = nullptr;
    cudaEvent_t ev_after_denoise = nullptr;
    cudaEvent_t ev_end = nullptr;
    bool has_prev_frame = false;
    bool has_prev_denoised = false;

    void free_denoiser() {
        if (denoiser) { optixDenoiserDestroy(denoiser); denoiser = nullptr; }
        if (d_den_state) { cudaFree((void*)d_den_state); d_den_state = 0; den_state_bytes = 0; }
        if (d_den_scratch) { cudaFree((void*)d_den_scratch); d_den_scratch = 0; den_scratch_bytes = 0; }
        if (d_internal_prev) { cudaFree((void*)d_internal_prev); d_internal_prev = 0; }
        if (d_internal_curr) { cudaFree((void*)d_internal_curr); d_internal_curr = 0; }
        internal_guide_w = internal_guide_h = 0;
        internal_guide_bytes = 0;
        has_prev_frame = false;
        has_prev_denoised = false;
    }

    void free_targets() {
        if (d_beauty) { cudaFree((void*)d_beauty); d_beauty = 0; }
        if (d_accum)  { cudaFree((void*)d_accum);  d_accum = 0; }
        if (d_accum_var) { cudaFree((void*)d_accum_var); d_accum_var = 0; }
        accum_samples = 0;
        if (d_albedo) { cudaFree((void*)d_albedo); d_albedo = 0; }
        if (d_normal) { cudaFree((void*)d_normal); d_normal = 0; }
        if (d_flow)   { cudaFree((void*)d_flow);   d_flow = 0; }
        if (d_denoised) { cudaFree((void*)d_denoised); d_denoised = 0; }
        if (d_prev_denoised) { cudaFree((void*)d_prev_denoised); d_prev_denoised = 0; }
        if (d_bloom_a) { cudaFree((void*)d_bloom_a); d_bloom_a = 0; }
        if (d_bloom_b) { cudaFree((void*)d_bloom_b); d_bloom_b = 0; }
        bloom_w = bloom_h = 0;
        if (d_out_half) { cudaFree((void*)d_out_half); d_out_half = 0; }
        render_w = render_h = out_w = out_h = 0;
        has_prev_frame = false;
        has_prev_denoised = false;
    }
};

static int32_t ensure_cap(CUdeviceptr& ptr, size_t& cap, size_t needed, char* err_buf, size_t err_cap) {
    if (needed <= cap) return 0;
    size_t alloc_sz = std::max(needed, cap * 2);
    if (ptr) { cudaFree((void*)ptr); ptr = 0; cap = 0; }
    CHECK_CUDA(cudaMalloc((void**)&ptr, alloc_sz));
    cap = alloc_sz;
    return 0;
}

// Copy all compacted sizes with one stream fence. Each original GAS
// remains valid until its replacement has been enqueued on the same stream.
static int32_t finish_builds(StageNvPtContext* ctx, char* err_buf, size_t err_cap) {
    if (!ctx->build_count) return 0;
    uint64_t sizes[GAS_BATCH]{};
    CHECK_CUDA(cudaMemcpyAsync(sizes, (void*)ctx->d_chunk_size,
                               ctx->build_count * sizeof(uint64_t),
                               cudaMemcpyDeviceToHost, ctx->stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx->stream));
    for (size_t i = 0; i < ctx->build_count; ++i) {
        auto& slot = ctx->builds[i];
        auto* layer = slot.layer;
        if (!layer) continue;
        layer->batch_slot = nullptr;
        slot.layer = nullptr;
        if (!sizes[i] || sizes[i] >= layer->build_bytes) continue;
        CUdeviceptr dst = 0;
        if (layer->allocate(dst, sizes[i]) != cudaSuccess) continue;
        OptixTraversableHandle compacted = 0;
        OptixResult result = optixAccelCompact(ctx->optix_ctx, ctx->stream,
                                              layer->handle, dst, sizes[i], &compacted);
        if (result != OPTIX_SUCCESS) {
            layer->release(dst);
            write_err(err_buf, err_cap, optixGetErrorString(result));
            return -1;
        }
        layer->release(layer->d_gas);
        layer->d_gas = dst;
        layer->gas_bytes = sizes[i];
        layer->handle = compacted;
    }
    ctx->build_count = 0;
    return 0;
}

static int32_t build_layer_gas(
    StageNvPtContext* ctx,
    const PtFaceMeshView& mesh,
    ChunkLayerGas& out,
    char* err_buf,
    size_t err_cap)
{
    out.free_all();
    if (mesh.face_count == 0) return 0;

    const size_t fbytes = (size_t)mesh.face_count * sizeof(PtFace);
    const size_t pbytes = (size_t)mesh.face_count * 4 * sizeof(mesh.positions[0]);
    const size_t ibytes = (size_t)mesh.face_count * 6 * sizeof(uint32_t);
    out.allocation_stream = ctx->use_pool ? ctx->stream : nullptr;
    CHECK_CUDA(out.allocate(out.d_faces, fbytes));
    out.face_bytes = fbytes;
    // The BVH stores its own triangles, so its inputs share one scratch buffer.
    // Copies and builds run in order on the stream and never overlap.
    if (ensure_cap(ctx->d_chunk_in, ctx->chunk_in_cap, pbytes + ibytes, err_buf, err_cap) != 0)
        return -1;
    const CUdeviceptr d_positions = ctx->d_chunk_in;
    const CUdeviceptr d_indices = ctx->d_chunk_in + pbytes;
    if (ctx->build_count == GAS_BATCH && finish_builds(ctx, err_buf, err_cap) != 0)
        return -1;
    auto& slot = ctx->builds[ctx->build_count];
    const size_t bytes = fbytes + pbytes + ibytes;
    // The Rust upload can be dropped on return. Keep at most 64 MiB of
    // pinned inputs across the ring; exceptional layers use a fenced copy.
    if (bytes <= 4 * 1024 * 1024 && bytes > slot.capacity) {
        if (slot.host) cudaFreeHost(slot.host);
        slot.host = nullptr;
        slot.capacity = 0;
        const size_t capacity = (bytes + 65535) & ~size_t(65535);
        if (cudaMallocHost((void**)&slot.host, capacity) == cudaSuccess)
            slot.capacity = capacity;
    }
    const void* faces = mesh.faces;
    const void* positions = mesh.positions;
    const void* indices = mesh.indices;
    const bool pinned = bytes <= slot.capacity;
    if (pinned) {
        faces = std::memcpy(slot.host, mesh.faces, fbytes);
        positions = std::memcpy(slot.host + fbytes, mesh.positions, pbytes);
        indices = std::memcpy(slot.host + fbytes + pbytes, mesh.indices, ibytes);
    }
    CHECK_CUDA(cudaMemcpyAsync((void*)out.d_faces, faces, fbytes, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync((void*)d_positions, positions, pbytes, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync((void*)d_indices, indices, ibytes, cudaMemcpyHostToDevice, ctx->stream));
    if (!pinned) CHECK_CUDA(cudaStreamSynchronize(ctx->stream));

    uint32_t flags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexBuffers = &d_positions;
    input.triangleArray.numVertices = mesh.face_count * 4;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = sizeof(mesh.positions[0]);
    input.triangleArray.indexBuffer = d_indices;
    input.triangleArray.numIndexTriplets = mesh.face_count * 2;
    input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    input.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
    input.triangleArray.flags = flags;
    input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions opts{};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    CHECK_OPTIX(optixAccelComputeMemoryUsage(ctx->optix_ctx, &opts, &input, 1, &sizes));

    if (ensure_cap(ctx->d_chunk_tmp, ctx->chunk_tmp_cap, sizes.tempSizeInBytes, err_buf, err_cap) != 0)
        return -1;
    if (!ctx->d_chunk_size) {
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_chunk_size, GAS_BATCH * sizeof(uint64_t)));
    }
    out.build_bytes = sizes.outputSizeInBytes;
    CHECK_CUDA(out.allocate(out.d_gas, out.build_bytes));
    out.gas_bytes = out.build_bytes;
    OptixAccelEmitDesc emit{};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = ctx->d_chunk_size + ctx->build_count * sizeof(uint64_t);
    CHECK_OPTIX(optixAccelBuild(
        ctx->optix_ctx, ctx->stream, &opts, &input, 1, ctx->d_chunk_tmp,
        sizes.tempSizeInBytes, out.d_gas, out.build_bytes, &out.handle, &emit, 1));
    slot.layer = &out;
    out.batch_slot = &slot.layer;
    ++ctx->build_count;
    return 0;
}

static int32_t ensure_targets_and_denoiser(
    StageNvPtContext* ctx,
    const StageNvPtConfig* cfg,
    char* err_buf,
    size_t err_cap)
{
    const uint32_t ow = cfg->out_width;
    const uint32_t oh = cfg->out_height;
    const uint32_t rw = cfg->upscale_2x ? std::max(1u, (ow + 1) / 2) : ow;
    const uint32_t rh = cfg->upscale_2x ? std::max(1u, (oh + 1) / 2) : oh;

    if (rw != ctx->render_w || rh != ctx->render_h || ow != ctx->out_w || oh != ctx->out_h) {
        ctx->free_targets();
        const size_t rpix = (size_t)rw * rh;
        const size_t opix = (size_t)ow * oh;
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_beauty, rpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_accum,  rpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_accum_var, rpix * sizeof(float4)));
        CHECK_CUDA(cudaMemsetAsync((void*)ctx->d_accum_var, 0, rpix * sizeof(float4), ctx->stream));
        ctx->accum_samples = 0;
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_albedo, rpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_normal, rpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_flow,   rpix * sizeof(float2)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_denoised, opix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_prev_denoised, opix * sizeof(float4)));
        ctx->bloom_w = std::max(1u, (ow + 1u) / 2u);
        ctx->bloom_h = std::max(1u, (oh + 1u) / 2u);
        const size_t bpix = (size_t)ctx->bloom_w * ctx->bloom_h;
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_bloom_a, bpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_bloom_b, bpix * sizeof(float4)));
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_out_half, opix * 4 * sizeof(uint16_t)));
        ctx->render_w = rw;
        ctx->render_h = rh;
        ctx->out_w = ow;
        ctx->out_h = oh;
    }

    const size_t need_host = (size_t)ow * oh * 4 * sizeof(uint16_t);
    if (need_host > ctx->h_out_cap) {
        if (ctx->h_out_pinned) cudaFreeHost(ctx->h_out_pinned);
        CHECK_CUDA(cudaMallocHost((void**)&ctx->h_out_pinned, need_host));
        ctx->h_out_cap = need_host;
    }

    if (!cfg->denoise) {
        return 0;
    }

    OptixDenoiserModelKind desired_kind;
    if (cfg->upscale_2x) {
        desired_kind = cfg->temporal
            ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X
            : OPTIX_DENOISER_MODEL_KIND_UPSCALE2X;
    } else {
        desired_kind = cfg->temporal
            ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV
            : OPTIX_DENOISER_MODEL_KIND_AOV;
    }

    if (ctx->denoiser && ctx->denoiser_kind == desired_kind &&
        ctx->den_render_w == rw && ctx->den_render_h == rh &&
        ctx->den_out_w == ow && ctx->den_out_h == oh) {
        return 0;
    }

    ctx->free_denoiser();
    OptixDenoiserOptions dopts{};
    dopts.guideAlbedo = 1;
    dopts.guideNormal = 1;
    dopts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
    CHECK_OPTIX(optixDenoiserCreate(ctx->optix_ctx, desired_kind, &dopts, &ctx->denoiser));

    OptixDenoiserSizes dsizes{};
    OptixResult mem_res = optixDenoiserComputeMemoryResources(ctx->denoiser, ow, oh, &dsizes);
    if (mem_res != OPTIX_SUCCESS && cfg->upscale_2x) {
        mem_res = optixDenoiserComputeMemoryResources(ctx->denoiser, rw, rh, &dsizes);
    }
    CHECK_OPTIX(mem_res);
    CHECK_CUDA(cudaMalloc((void**)&ctx->d_den_state, dsizes.stateSizeInBytes));
    ctx->den_state_bytes = dsizes.stateSizeInBytes;
    const size_t scratch = std::max(dsizes.withoutOverlapScratchSizeInBytes, (size_t)1024);
    CHECK_CUDA(cudaMalloc((void**)&ctx->d_den_scratch, scratch));
    ctx->den_scratch_bytes = scratch;

    CHECK_OPTIX(optixDenoiserSetup(
        ctx->denoiser,
        ctx->stream,
        rw,
        rh,
        ctx->d_den_state,
        ctx->den_state_bytes,
        ctx->d_den_scratch,
        ctx->den_scratch_bytes));

    if (cfg->temporal) {
        const uint32_t iw = cfg->upscale_2x ? rw * 2u : rw;
        const uint32_t ih = cfg->upscale_2x ? rh * 2u : rh;
        ctx->internal_guide_w = iw;
        ctx->internal_guide_h = ih;
        ctx->internal_guide_bytes = (size_t)iw * ih * dsizes.internalGuideLayerPixelSizeInBytes;
        if (ctx->internal_guide_bytes > 0) {
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_internal_prev, ctx->internal_guide_bytes));
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_internal_curr, ctx->internal_guide_bytes));
            CHECK_CUDA(cudaMemsetAsync((void*)ctx->d_internal_prev, 0, ctx->internal_guide_bytes, ctx->stream));
        }
    }

    if (!ctx->d_den_intensity) {
        CHECK_CUDA(cudaMalloc((void**)&ctx->d_den_intensity, sizeof(float)));
    }

    ctx->denoiser_kind = desired_kind;
    ctx->den_render_w = rw;
    ctx->den_render_h = rh;
    ctx->den_out_w = ow;
    ctx->den_out_h = oh;
    ctx->has_prev_frame = false;
    ctx->has_prev_denoised = false;
    return 0;
}

extern "C" StageNvPtContext* nv_pt_create(
    const char* pt_ptx,
    size_t pt_ptx_len,
    char* err_buf,
    size_t err_cap)
{
    if (!pt_ptx || pt_ptx_len == 0) {
        write_err(err_buf, err_cap, "empty path_tracer PTX");
        return nullptr;
    }
    if (cudaFree(nullptr) != cudaSuccess) {
        write_err(err_buf, err_cap, "failed to initialize CUDA runtime");
        return nullptr;
    }
    if (optixInit() != OPTIX_SUCCESS) {
        write_err(err_buf, err_cap, "optixInit failed");
        return nullptr;
    }

    auto* ctx = new StageNvPtContext();
    cuCtxGetCurrent(&ctx->cu_ctx);
    cudaStreamCreate(&ctx->stream);
    int device = 0, supported = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) == cudaSuccess) {
        ctx->use_pool = supported != 0;
    }
    cudaEventCreate(&ctx->ev_start);
    cudaEventCreate(&ctx->ev_after_trace);
    cudaEventCreate(&ctx->ev_after_denoise);
    cudaEventCreate(&ctx->ev_end);

    OptixDeviceContextOptions dc_opts{};
    dc_opts.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF;
    if (optixDeviceContextCreate(ctx->cu_ctx, &dc_opts, &ctx->optix_ctx) != OPTIX_SUCCESS) {
        write_err(err_buf, err_cap, "optixDeviceContextCreate failed");
        nv_pt_destroy(ctx);
        return nullptr;
    }

    OptixModuleCompileOptions mod_opts{};
    mod_opts.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts{};
    pipe_opts.usesMotionBlur = false;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipe_opts.numPayloadValues = 3;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "pt_params";

    char log[4096];
    size_t log_sz = sizeof(log);
    if (optixModuleCreate(
            ctx->optix_ctx, &mod_opts, &pipe_opts, pt_ptx, pt_ptx_len, log, &log_sz, &ctx->module) != OPTIX_SUCCESS) {
        write_err(err_buf, err_cap, std::string("optixModuleCreate(pt): ") + log);
        nv_pt_destroy(ctx);
        return nullptr;
    }

    OptixProgramGroupOptions pg_opts{};
    auto make_pg = [&](const OptixProgramGroupDesc& desc, OptixProgramGroup* out, const char* name) -> bool {
        size_t lsz = sizeof(log);
        OptixResult r = optixProgramGroupCreate(ctx->optix_ctx, &desc, 1, &pg_opts, log, &lsz, out);
        if (r != OPTIX_SUCCESS) {
            write_err(err_buf, err_cap, std::string("optixProgramGroupCreate(") + name + "): " + log);
            return false;
        }
        return true;
    };

    OptixProgramGroupDesc rg{};
    rg.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg.raygen.module = ctx->module;
    rg.raygen.entryFunctionName = "__raygen__pathtrace";
    if (!make_pg(rg, &ctx->pg_raygen, "raygen")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc ms_rad{};
    ms_rad.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_rad.miss.module = ctx->module;
    ms_rad.miss.entryFunctionName = "__miss__sky";
    if (!make_pg(ms_rad, &ctx->pg_miss_rad, "miss_sky")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc ms_sh{};
    ms_sh.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_sh.miss.module = ctx->module;
    ms_sh.miss.entryFunctionName = "__miss__shadow";
    if (!make_pg(ms_sh, &ctx->pg_miss_sh, "miss_shadow")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_op_rad{};
    hg_op_rad.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_op_rad.hitgroup.moduleCH = ctx->module;
    hg_op_rad.hitgroup.entryFunctionNameCH = "__closesthit__terrain";
    if (!make_pg(hg_op_rad, &ctx->pg_hg_opaque_rad, "hg_op_rad")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_op_sh{};
    hg_op_sh.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_op_sh.hitgroup.moduleCH = ctx->module;
    hg_op_sh.hitgroup.entryFunctionNameCH = "__closesthit__shadow_opaque";
    if (!make_pg(hg_op_sh, &ctx->pg_hg_opaque_sh, "hg_op_sh")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_cut_rad{};
    hg_cut_rad.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_cut_rad.hitgroup.moduleCH = ctx->module;
    hg_cut_rad.hitgroup.entryFunctionNameCH = "__closesthit__terrain";
    hg_cut_rad.hitgroup.moduleAH = ctx->module;
    hg_cut_rad.hitgroup.entryFunctionNameAH = "__anyhit__cutout";
    if (!make_pg(hg_cut_rad, &ctx->pg_hg_cutout_rad, "hg_cut_rad")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_cut_sh{};
    hg_cut_sh.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_cut_sh.hitgroup.moduleCH = ctx->module;
    hg_cut_sh.hitgroup.entryFunctionNameCH = "__closesthit__shadow_opaque";
    hg_cut_sh.hitgroup.moduleAH = ctx->module;
    hg_cut_sh.hitgroup.entryFunctionNameAH = "__anyhit__cutout";
    if (!make_pg(hg_cut_sh, &ctx->pg_hg_cutout_sh, "hg_cut_sh")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_tr_rad{};
    hg_tr_rad.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_tr_rad.hitgroup.moduleCH = ctx->module;
    hg_tr_rad.hitgroup.entryFunctionNameCH = "__closesthit__terrain";
    if (!make_pg(hg_tr_rad, &ctx->pg_hg_trans_rad, "hg_tr_rad")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_tr_sh{};
    hg_tr_sh.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_tr_sh.hitgroup.moduleAH = ctx->module;
    hg_tr_sh.hitgroup.entryFunctionNameAH = "__anyhit__shadow_translucent";
    if (!make_pg(hg_tr_sh, &ctx->pg_hg_trans_sh, "hg_tr_sh")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_ent_rad{};
    hg_ent_rad.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_ent_rad.hitgroup.moduleCH = ctx->module;
    hg_ent_rad.hitgroup.entryFunctionNameCH = "__closesthit__entity";
    hg_ent_rad.hitgroup.moduleAH = ctx->module;
    hg_ent_rad.hitgroup.entryFunctionNameAH = "__anyhit__entity_cutout";
    if (!make_pg(hg_ent_rad, &ctx->pg_hg_entity_rad, "hg_ent_rad")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroupDesc hg_ent_sh{};
    hg_ent_sh.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_ent_sh.hitgroup.moduleCH = ctx->module;
    hg_ent_sh.hitgroup.entryFunctionNameCH = "__closesthit__shadow_opaque";
    hg_ent_sh.hitgroup.moduleAH = ctx->module;
    hg_ent_sh.hitgroup.entryFunctionNameAH = "__anyhit__entity_cutout";
    if (!make_pg(hg_ent_sh, &ctx->pg_hg_entity_sh, "hg_ent_sh")) { nv_pt_destroy(ctx); return nullptr; }

    OptixProgramGroup pgs[] = {
        ctx->pg_raygen,
        ctx->pg_miss_rad, ctx->pg_miss_sh,
        ctx->pg_hg_opaque_rad, ctx->pg_hg_opaque_sh,
        ctx->pg_hg_cutout_rad, ctx->pg_hg_cutout_sh,
        ctx->pg_hg_trans_rad, ctx->pg_hg_trans_sh,
        ctx->pg_hg_entity_rad, ctx->pg_hg_entity_sh,
    };

    OptixPipelineLinkOptions link_opts{};
    link_opts.maxTraceDepth = 2; // radiance + shadow ray from raygen
    log_sz = sizeof(log);
    if (optixPipelineCreate(ctx->optix_ctx, &pipe_opts, &link_opts, pgs, 11, log, &log_sz, &ctx->pipeline) != OPTIX_SUCCESS) {
        write_err(err_buf, err_cap, std::string("optixPipelineCreate(pt): ") + log);
        nv_pt_destroy(ctx);
        return nullptr;
    }

    // Raygen + Miss SBT records (hitgroup records rebuilt per IAS build)
    SbtRecord<EmptyData> rg_rec{};
    optixSbtRecordPackHeader(ctx->pg_raygen, &rg_rec);
    cudaMalloc((void**)&ctx->d_raygen_rec, sizeof(rg_rec));
    cudaMemcpy((void*)ctx->d_raygen_rec, &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice);

    SbtRecord<EmptyData> ms_recs[2]{};
    optixSbtRecordPackHeader(ctx->pg_miss_rad, &ms_recs[0]);
    optixSbtRecordPackHeader(ctx->pg_miss_sh, &ms_recs[1]);
    cudaMalloc((void**)&ctx->d_miss_rec, sizeof(ms_recs));
    cudaMemcpy((void*)ctx->d_miss_rec, ms_recs, sizeof(ms_recs), cudaMemcpyHostToDevice);

    cudaMalloc((void**)&ctx->d_params, sizeof(PtLaunchParams));

    ctx->sbt.raygenRecord = ctx->d_raygen_rec;
    ctx->sbt.missRecordBase = ctx->d_miss_rec;
    ctx->sbt.missRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    ctx->sbt.missRecordCount = 2;

    return ctx;
}

static void free_tex_object(cudaArray_t& arr, cudaTextureObject_t& tex, bool& flag) {
    if (tex) { cudaDestroyTextureObject(tex); tex = 0; }
    if (arr) { cudaFreeArray(arr); arr = nullptr; }
    flag = false;
}

static int32_t upload_rgba8_tex_object(
    const uint8_t* rgba8,
    uint32_t width,
    uint32_t height,
    cudaArray_t& out_arr,
    cudaTextureObject_t& out_tex,
    bool& out_flag,
    char* err_buf,
    size_t err_cap)
{
    free_tex_object(out_arr, out_tex, out_flag);
    if (!rgba8 || width == 0 || height == 0) return 0;

    cudaChannelFormatDesc desc = cudaCreateChannelDesc<uchar4>();
    CHECK_CUDA(cudaMallocArray(&out_arr, &desc, width, height));
    CHECK_CUDA(cudaMemcpy2DToArray(
        out_arr,
        0,
        0,
        rgba8,
        (size_t)width * 4,
        (size_t)width * 4,
        height,
        cudaMemcpyHostToDevice));

    cudaResourceDesc res{};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = out_arr;

    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 0;

    CHECK_CUDA(cudaCreateTextureObject(&out_tex, &res, &td, nullptr));
    out_flag = true;
    return 0;
}

extern "C" void nv_pt_destroy(StageNvPtContext* ctx) {
    if (!ctx) return;

    // Synchronize stream first; if the CUDA driver/runtime is already unloading
    // during process exit, skip GPU API teardown to avoid crashing inside nvcuda.dll.
    if (ctx->stream) {
        cudaError_t sync_err = cudaStreamSynchronize(ctx->stream);
        if (sync_err == cudaErrorCudartUnloading ||
            sync_err == cudaErrorDeviceUninitialized ||
            sync_err == cudaErrorContextIsDestroyed) {
            ctx->stream = nullptr;
            ctx->optix_ctx = nullptr;
            delete ctx;
            return;
        }
    }

    // Reverse teardown order: denoiser -> pipeline -> program groups -> module ->
    // SBT -> IAS/GAS -> textures -> buffers -> events -> stream -> optixDeviceContextDestroy.
    ctx->free_denoiser();
    ctx->free_targets();

    if (ctx->pipeline) { optixPipelineDestroy(ctx->pipeline); ctx->pipeline = nullptr; }
    if (ctx->pg_raygen) { optixProgramGroupDestroy(ctx->pg_raygen); ctx->pg_raygen = nullptr; }
    if (ctx->pg_miss_rad) { optixProgramGroupDestroy(ctx->pg_miss_rad); ctx->pg_miss_rad = nullptr; }
    if (ctx->pg_miss_sh) { optixProgramGroupDestroy(ctx->pg_miss_sh); ctx->pg_miss_sh = nullptr; }
    if (ctx->pg_hg_opaque_rad) { optixProgramGroupDestroy(ctx->pg_hg_opaque_rad); ctx->pg_hg_opaque_rad = nullptr; }
    if (ctx->pg_hg_opaque_sh) { optixProgramGroupDestroy(ctx->pg_hg_opaque_sh); ctx->pg_hg_opaque_sh = nullptr; }
    if (ctx->pg_hg_cutout_rad) { optixProgramGroupDestroy(ctx->pg_hg_cutout_rad); ctx->pg_hg_cutout_rad = nullptr; }
    if (ctx->pg_hg_cutout_sh) { optixProgramGroupDestroy(ctx->pg_hg_cutout_sh); ctx->pg_hg_cutout_sh = nullptr; }
    if (ctx->pg_hg_trans_rad) { optixProgramGroupDestroy(ctx->pg_hg_trans_rad); ctx->pg_hg_trans_rad = nullptr; }
    if (ctx->pg_hg_trans_sh) { optixProgramGroupDestroy(ctx->pg_hg_trans_sh); ctx->pg_hg_trans_sh = nullptr; }
    if (ctx->pg_hg_entity_rad) { optixProgramGroupDestroy(ctx->pg_hg_entity_rad); ctx->pg_hg_entity_rad = nullptr; }
    if (ctx->pg_hg_entity_sh) { optixProgramGroupDestroy(ctx->pg_hg_entity_sh); ctx->pg_hg_entity_sh = nullptr; }
    if (ctx->module) { optixModuleDestroy(ctx->module); ctx->module = nullptr; }

    if (ctx->d_hitgroup_rec) { cudaFree((void*)ctx->d_hitgroup_rec); ctx->d_hitgroup_rec = 0; ctx->hitgroup_cap = 0; }
    if (ctx->d_miss_rec) { cudaFree((void*)ctx->d_miss_rec); ctx->d_miss_rec = 0; }
    if (ctx->d_raygen_rec) { cudaFree((void*)ctx->d_raygen_rec); ctx->d_raygen_rec = 0; }
    ctx->sbt = {};

    if (ctx->d_ias) { cudaFree((void*)ctx->d_ias); ctx->d_ias = 0; ctx->ias_cap = 0; }
    if (ctx->d_ias_inst) { cudaFree((void*)ctx->d_ias_inst); ctx->d_ias_inst = 0; ctx->ias_inst_cap = 0; }
    if (ctx->d_chunk_tmp) cudaFree((void*)ctx->d_chunk_tmp);
    if (ctx->d_chunk_in) cudaFree((void*)ctx->d_chunk_in);
    if (ctx->d_chunk_size) cudaFree((void*)ctx->d_chunk_size);
    for (auto& slot : ctx->builds) if (slot.host) cudaFreeHost(slot.host);
    if (ctx->d_ias_tmp) { cudaFree((void*)ctx->d_ias_tmp); ctx->d_ias_tmp = 0; ctx->ias_tmp_cap = 0; }
    ctx->ias_handle = 0;
    for (auto& kv : ctx->chunks) kv.second.free_all();
    ctx->chunks.clear();
    ctx->build_count = 0;
    ctx->static_instances.clear();
    ctx->static_hg_recs.clear();
    if (ctx->d_ent_gas) { cudaFree((void*)ctx->d_ent_gas); ctx->d_ent_gas = 0; ctx->ent_gas_cap = 0; }
    if (ctx->d_ent_gas_tmp) { cudaFree((void*)ctx->d_ent_gas_tmp); ctx->d_ent_gas_tmp = 0; ctx->ent_gas_tmp_cap = 0; }
    if (ctx->d_ent_verts) { cudaFree((void*)ctx->d_ent_verts); ctx->d_ent_verts = 0; ctx->ent_verts_cap = 0; }
    if (ctx->d_ent_inds) { cudaFree((void*)ctx->d_ent_inds); ctx->d_ent_inds = 0; ctx->ent_inds_cap = 0; }
    ctx->ent_gas_handle = 0;

    free_tex_object(ctx->d_normal_arr, ctx->atlas_normal_tex, ctx->has_normal_atlas);
    free_tex_object(ctx->d_specular_arr, ctx->atlas_specular_tex, ctx->has_specular_atlas);
    if (ctx->d_atlas) { cudaFree((void*)ctx->d_atlas); ctx->d_atlas = 0; }

    if (ctx->d_ent_skins) { cudaFree((void*)ctx->d_ent_skins); ctx->d_ent_skins = 0; ctx->ent_skins_cap = 0; }
    if (ctx->d_emissives) { cudaFree((void*)ctx->d_emissives); ctx->d_emissives = 0; }
    if (ctx->d_emissive_cdf) { cudaFree((void*)ctx->d_emissive_cdf); ctx->d_emissive_cdf = 0; }
    if (ctx->d_den_intensity) { cudaFree((void*)ctx->d_den_intensity); ctx->d_den_intensity = 0; }
    if (ctx->d_params) { cudaFree((void*)ctx->d_params); ctx->d_params = 0; }
    if (ctx->h_out_pinned) { cudaFreeHost(ctx->h_out_pinned); ctx->h_out_pinned = nullptr; ctx->h_out_cap = 0; }

    if (ctx->ev_start) { cudaEventDestroy(ctx->ev_start); ctx->ev_start = nullptr; }
    if (ctx->ev_after_trace) { cudaEventDestroy(ctx->ev_after_trace); ctx->ev_after_trace = nullptr; }
    if (ctx->ev_after_denoise) { cudaEventDestroy(ctx->ev_after_denoise); ctx->ev_after_denoise = nullptr; }
    if (ctx->ev_end) { cudaEventDestroy(ctx->ev_end); ctx->ev_end = nullptr; }
    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }
    if (ctx->optix_ctx) { optixDeviceContextDestroy(ctx->optix_ctx); ctx->optix_ctx = nullptr; }
    ctx->cu_ctx = nullptr;
    delete ctx;
}

extern "C" int32_t nv_pt_upload_atlas(
    StageNvPtContext* ctx,
    const uint8_t* rgba8,
    const uint8_t* normal_rgba8,
    const uint8_t* specular_rgba8,
    uint32_t width,
    uint32_t height,
    float tile_size,
    float tile_stride,
    uint32_t cols,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx || !rgba8 || width == 0 || height == 0) {
        write_err(err_buf, err_cap, "invalid atlas upload");
        return -1;
    }
    if (ctx->d_atlas) { cudaFree((void*)ctx->d_atlas); ctx->d_atlas = 0; }
    size_t bytes = (size_t)width * height * 4;
    CHECK_CUDA(cudaMalloc((void**)&ctx->d_atlas, bytes));
    CHECK_CUDA(cudaMemcpy((void*)ctx->d_atlas, rgba8, bytes, cudaMemcpyHostToDevice));
    if (upload_rgba8_tex_object(
            normal_rgba8, width, height,
            ctx->d_normal_arr, ctx->atlas_normal_tex, ctx->has_normal_atlas,
            err_buf, err_cap) != 0) {
        return -1;
    }
    if (upload_rgba8_tex_object(
            specular_rgba8, width, height,
            ctx->d_specular_arr, ctx->atlas_specular_tex, ctx->has_specular_atlas,
            err_buf, err_cap) != 0) {
        return -1;
    }
    ctx->atlas_w = width;
    ctx->atlas_h = height;
    ctx->tile_size = tile_size;
    ctx->tile_stride = tile_stride;
    ctx->atlas_cols = std::max(1u, cols);
    return 0;
}

extern "C" int32_t nv_pt_upload_entities(
    StageNvPtContext* ctx,
    const void* verts,
    uint32_t vcount,
    const uint32_t* inds,
    uint32_t icount,
    const uint8_t* skin_rgba8,
    uint32_t skin_count,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx) return -1;
    static_assert(sizeof(PtEntityVertex) == 60, "PtEntityVertex must match EntityVertex (60 bytes)");

    if (skin_rgba8 && skin_count > 0) {
        const size_t sbytes = (size_t)skin_count * 64 * 64 * 4;
        if (ensure_cap(ctx->d_ent_skins, ctx->ent_skins_cap, sbytes, err_buf, err_cap) != 0) {
            return -1;
        }
        CHECK_CUDA(cudaMemcpyAsync((void*)ctx->d_ent_skins, skin_rgba8, sbytes, cudaMemcpyHostToDevice, ctx->stream));
        ctx->ent_skin_count = skin_count;
    }

    if (!verts || !inds || vcount == 0 || icount < 3) {
        if (ctx->ent_gas_handle != 0) {
            ctx->ent_gas_handle = 0;
            ctx->ent_vcount = 0;
            ctx->ent_icount = 0;
            ctx->ent_dirty = true;
            ctx->ias_dirty = true;
        }
        return 0;
    }

    const size_t vbytes = (size_t)vcount * sizeof(PtEntityVertex);
    const size_t ibytes = (size_t)icount * sizeof(uint32_t);
    if (ensure_cap(ctx->d_ent_verts, ctx->ent_verts_cap, vbytes, err_buf, err_cap) != 0) return -1;
    if (ensure_cap(ctx->d_ent_inds, ctx->ent_inds_cap, ibytes, err_buf, err_cap) != 0) return -1;
    CHECK_CUDA(cudaMemcpyAsync((void*)ctx->d_ent_verts, verts, vbytes, cudaMemcpyHostToDevice, ctx->stream));
    CHECK_CUDA(cudaMemcpyAsync((void*)ctx->d_ent_inds, inds, ibytes, cudaMemcpyHostToDevice, ctx->stream));

    uint32_t flags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexBuffers = &ctx->d_ent_verts;
    input.triangleArray.numVertices = vcount;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = sizeof(PtEntityVertex);
    input.triangleArray.indexBuffer = ctx->d_ent_inds;
    input.triangleArray.numIndexTriplets = icount / 3;
    input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    input.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
    input.triangleArray.flags = flags;
    input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions opts{};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    CHECK_OPTIX(optixAccelComputeMemoryUsage(ctx->optix_ctx, &opts, &input, 1, &sizes));
    if (ensure_cap(ctx->d_ent_gas_tmp, ctx->ent_gas_tmp_cap, sizes.tempSizeInBytes, err_buf, err_cap) != 0) return -1;
    if (ensure_cap(ctx->d_ent_gas, ctx->ent_gas_cap, sizes.outputSizeInBytes, err_buf, err_cap) != 0) return -1;

    CHECK_OPTIX(optixAccelBuild(
        ctx->optix_ctx,
        ctx->stream,
        &opts,
        &input,
        1,
        ctx->d_ent_gas_tmp,
        ctx->ent_gas_tmp_cap,
        ctx->d_ent_gas,
        ctx->ent_gas_cap,
        &ctx->ent_gas_handle,
        nullptr,
        0));

    ctx->ent_vcount = vcount;
    ctx->ent_icount = icount;
    ctx->ent_dirty = true;
    ctx->ias_dirty = true;
    return 0;
}

extern "C" void nv_pt_clear_entities(StageNvPtContext* ctx) {
    if (!ctx) return;
    if (ctx->ent_gas_handle != 0) {
        ctx->ent_gas_handle = 0;
        ctx->ent_vcount = 0;
        ctx->ent_icount = 0;
        ctx->ent_dirty = true;
        ctx->ias_dirty = true;
    }
}

extern "C" int32_t nv_pt_upsert_chunk(
    StageNvPtContext* ctx,
    int32_t cx,
    int32_t cz,
    const PtFaceMeshView* layers, // opaque, cutout, translucent
    char* err_buf,
    size_t err_cap)
{
    if (!ctx) return -1;
    auto& entry = ctx->chunks[{cx, cz}];
    entry.free_all();

    // A failed replacement must never leave the cached IAS referring to
    // freed geometry, or retain partially allocated vertex/index buffers.
    if (build_layer_gas(ctx, layers[0], entry.layers[0], err_buf, err_cap) != 0 ||
        build_layer_gas(ctx, layers[1], entry.layers[1], err_buf, err_cap) != 0 ||
        build_layer_gas(ctx, layers[2], entry.layers[2], err_buf, err_cap) != 0) {
        cudaStreamSynchronize(ctx->stream); // Retire any outstanding host copies on error.
        nv_pt_remove_chunk(ctx, cx, cz);
        return -1;
    }

    // Extract emissive triangles from BOTH opaque and cutout layers (torches, lanterns, campfires, candles, glow lichen).
    auto extract_layer_emissives = [&](const PtFaceMeshView& mesh) {
        for (uint32_t i = 0; i < mesh.face_count * 6; i += 3) {
            const PtFace& face = mesh.faces[i / 6];
            // Distant coarse LOD faces must never hijack the global emissive CDF.
            if (((face.material >> 24) & PT_MAT_LOD) != 0u) continue;
            const uint32_t tint = face.tint_emissive;
            uint32_t em_u = tint >> 24;
            if (em_u < 16u) continue;
            const float* a = mesh.positions[mesh.indices[i]];
            const float* b = mesh.positions[mesh.indices[i + 1]];
            const float* c = mesh.positions[mesh.indices[i + 2]];
            float em = float(em_u) / 255.0f;
            float ax = b[0] - a[0], ay = b[1] - a[1], az = b[2] - a[2];
            float bx = c[0] - a[0], by = c[1] - a[1], bz = c[2] - a[2];
            float nx = ay * bz - az * by;
            float ny = az * bx - ax * bz;
            float nz = ax * by - ay * bx;
            float area2 = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (area2 < 1e-6f) continue;

            PtEmissiveTri tri{};
            std::memcpy(tri.v0, a, 12);
            std::memcpy(tri.v1, b, 12);
            std::memcpy(tri.v2, c, 12);
            float r = srgb_to_lin(float(tint & 255u) / 255.0f);
            float g = srgb_to_lin(float((tint >> 8) & 255u) / 255.0f);
            float bl = srgb_to_lin(float((tint >> 16) & 255u) / 255.0f);
            tri.emission[0] = r * em * 8.0f;
            tri.emission[1] = g * em * 8.0f;
            tri.emission[2] = bl * em * 8.0f;
            tri.area = area2 * 0.5f;
            tri.normal[0] = nx / area2;
            tri.normal[1] = ny / area2;
            tri.normal[2] = nz / area2;
            float lum = 0.2126f * tri.emission[0] + 0.7152f * tri.emission[1] + 0.0722f * tri.emission[2];
            tri.power = std::max(tri.area * lum, 1e-5f);
            tri.light_source = mesh.faces[i / 6].emitter & 15u;
            entry.emissives.push_back(tri);
        }
    };
    extract_layer_emissives(layers[0]);
    extract_layer_emissives(layers[1]);

    ctx->chunks_dirty = true;
    ctx->ias_dirty = true;
    ctx->emissives_dirty = true;
    return 0;
}

extern "C" void nv_pt_remove_chunk(StageNvPtContext* ctx, int32_t cx, int32_t cz) {
    if (!ctx) return;
    auto it = ctx->chunks.find({cx, cz});
    if (it != ctx->chunks.end()) {
        it->second.free_all();
        ctx->chunks.erase(it);
        ctx->chunks_dirty = true;
        ctx->ias_dirty = true;
        ctx->emissives_dirty = true;
        ctx->accum_samples = 0;
    }
}

extern "C" int32_t nv_pt_memory(StageNvPtContext* ctx, uint64_t* out_geometry, uint64_t* out_free) {
    if (!ctx || !out_geometry || !out_free) return -1;
    uint64_t geometry = 0;
    for (const auto& kv : ctx->chunks)
        for (const auto& layer : kv.second.layers) geometry += layer.face_bytes + layer.gas_bytes;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    // The pool keeps freed chunks for the next upload, so they count as free.
    int device = 0;
    cudaMemPool_t pool = nullptr;
    uint64_t reserved = 0, used = 0;
    if (ctx->use_pool && cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetMemPool(&pool, device) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess &&
        reserved > used)
        free_b += (size_t)(reserved - used);
    *out_geometry = geometry;
    *out_free = free_b;
    return 0;
}

extern "C" void nv_pt_clear_chunks(StageNvPtContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    for (auto& kv : ctx->chunks) kv.second.free_all();
    ctx->chunks.clear();
    ctx->build_count = 0;
    ctx->static_instances.clear();
    ctx->static_hg_recs.clear();
    if (ctx->d_ias) { cudaFree((void*)ctx->d_ias); ctx->d_ias = 0; ctx->ias_cap = 0; }
    ctx->ias_handle = 0;
    ctx->chunks_dirty = true;
    ctx->ias_dirty = (ctx->ent_gas_handle != 0 && ctx->ent_icount >= 3);
    ctx->had_ent_in_ias = false;
    if (ctx->d_emissives) { cudaFree((void*)ctx->d_emissives); ctx->d_emissives = 0; }
    if (ctx->d_emissive_cdf) { cudaFree((void*)ctx->d_emissive_cdf); ctx->d_emissive_cdf = 0; }
    ctx->emissive_count = 0;
    ctx->emissive_total_power = 0.0f;
    ctx->emissives_dirty = false;
    ctx->has_prev_frame = false;
    ctx->has_prev_denoised = false;
    ctx->accum_samples = 0;
}

extern "C" int32_t nv_pt_build_ias(StageNvPtContext* ctx, char* err_buf, size_t err_cap) {
    if (!ctx) return -1;

    if (finish_builds(ctx, err_buf, err_cap) != 0) return -1;
    const auto t_ias_start = std::chrono::steady_clock::now();
    const bool has_ent = (ctx->ent_gas_handle != 0 && ctx->ent_icount >= 3);

    // Fast skip: if only entities changed and entity count stayed 0, nothing changed in the IAS.
    if (!ctx->chunks_dirty && ctx->ent_dirty && !has_ent && !ctx->had_ent_in_ias && ctx->ias_handle != 0) {
        ctx->ent_dirty = false;
        ctx->ias_dirty = false;
        ctx->last_ias_ms = 0.0f;
        return 0;
    }

    const float identity[12] = {1,0,0,0, 0,1,0,0, 0,0,1,0};
    bool need_full_upload = ctx->chunks_dirty;

    if (ctx->chunks_dirty) {
        ctx->static_instances.clear();
        ctx->static_hg_recs.clear();
        uint32_t sbt_offset = 0;

        for (auto& kv : ctx->chunks) {
            for (uint32_t layer = 0; layer < 3; ++layer) {
                const ChunkLayerGas& g = kv.second.layers[layer];
                if (!g.handle) continue;

                OptixInstance inst{};
                std::memcpy(inst.transform, identity, sizeof(identity));
                inst.instanceId = sbt_offset / 2;
                inst.sbtOffset = sbt_offset;
                inst.visibilityMask = 0xff;
                inst.flags = OPTIX_INSTANCE_FLAG_NONE;
                inst.traversableHandle = g.handle;
                ctx->static_instances.push_back(inst);

                SbtRecord<PtHitGroupData> r_rad{}, r_sh{};
                OptixProgramGroup pg_rad = layer == 0 ? ctx->pg_hg_opaque_rad : (layer == 1 ? ctx->pg_hg_cutout_rad : ctx->pg_hg_trans_rad);
                OptixProgramGroup pg_sh  = layer == 0 ? ctx->pg_hg_opaque_sh  : (layer == 1 ? ctx->pg_hg_cutout_sh  : ctx->pg_hg_trans_sh);
                optixSbtRecordPackHeader(pg_rad, &r_rad);
                optixSbtRecordPackHeader(pg_sh, &r_sh);
                PtHitGroupData data{};
                data.faces = reinterpret_cast<const PtFace*>(g.d_faces);
                data.indices = nullptr;
                data.entity_verts = nullptr;
                data.layer = layer;
                r_rad.data = data;
                r_sh.data = data;
                ctx->static_hg_recs.push_back(r_rad);
                ctx->static_hg_recs.push_back(r_sh);
                sbt_offset += 2;
            }
        }
        ctx->chunks_dirty = false;
    }

    const size_t static_inst_count = ctx->static_instances.size();
    const size_t static_hg_count = ctx->static_hg_recs.size();
    const size_t total_inst_count = static_inst_count + (has_ent ? 1u : 0u);
    const size_t total_hg_count = static_hg_count + (has_ent ? 2u : 0u);

    ctx->ias_handle = 0;
    if (total_inst_count > 0u) {
        // Reserve 1 extra slot for the dynamic entity instance & 2 SBT records so toggling
        // entities on/off never forces a full static chunk re-upload.
        const size_t hg_cap_bytes = (static_hg_count + 2u) * sizeof(SbtRecord<PtHitGroupData>);
        const size_t inst_cap_bytes = (static_inst_count + 1u) * sizeof(OptixInstance);

        if (hg_cap_bytes > ctx->hitgroup_cap) {
            if (ctx->d_hitgroup_rec) cudaFree((void*)ctx->d_hitgroup_rec);
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_hitgroup_rec, hg_cap_bytes));
            ctx->hitgroup_cap = hg_cap_bytes;
            need_full_upload = true;
        }
        if (inst_cap_bytes > ctx->ias_inst_cap) {
            if (ctx->d_ias_inst) cudaFree((void*)ctx->d_ias_inst);
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_ias_inst, inst_cap_bytes));
            ctx->ias_inst_cap = inst_cap_bytes;
            need_full_upload = true;
        }

        if (need_full_upload) {
            if (static_hg_count > 0u) {
                CHECK_CUDA(cudaMemcpyAsync(
                    (void*)ctx->d_hitgroup_rec,
                    ctx->static_hg_recs.data(),
                    static_hg_count * sizeof(SbtRecord<PtHitGroupData>),
                    cudaMemcpyHostToDevice,
                    ctx->stream));
            }
            if (static_inst_count > 0u) {
                CHECK_CUDA(cudaMemcpyAsync(
                    (void*)ctx->d_ias_inst,
                    ctx->static_instances.data(),
                    static_inst_count * sizeof(OptixInstance),
                    cudaMemcpyHostToDevice,
                    ctx->stream));
            }
        }

        if (has_ent) {
            const uint32_t ent_sbt_offset = (uint32_t)static_hg_count;
            OptixInstance ent_inst{};
            std::memcpy(ent_inst.transform, identity, sizeof(identity));
            ent_inst.instanceId = ent_sbt_offset / 2;
            ent_inst.sbtOffset = ent_sbt_offset;
            ent_inst.visibilityMask = 0xff;
            ent_inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            ent_inst.traversableHandle = ctx->ent_gas_handle;

            SbtRecord<PtHitGroupData> ent_recs[2]{};
            optixSbtRecordPackHeader(ctx->pg_hg_entity_rad, &ent_recs[0]);
            optixSbtRecordPackHeader(ctx->pg_hg_entity_sh, &ent_recs[1]);
            PtHitGroupData data{};
            data.faces = nullptr;
            data.indices = reinterpret_cast<const uint32_t*>(ctx->d_ent_inds);
            data.entity_verts = reinterpret_cast<const PtEntityVertex*>(ctx->d_ent_verts);
            data.layer = 3;
            ent_recs[0].data = data;
            ent_recs[1].data = data;

            CHECK_CUDA(cudaMemcpyAsync(
                (void*)(ctx->d_ias_inst + static_inst_count * sizeof(OptixInstance)),
                &ent_inst,
                sizeof(OptixInstance),
                cudaMemcpyHostToDevice,
                ctx->stream));
            CHECK_CUDA(cudaMemcpyAsync(
                (void*)(ctx->d_hitgroup_rec + static_hg_count * sizeof(SbtRecord<PtHitGroupData>)),
                ent_recs,
                sizeof(ent_recs),
                cudaMemcpyHostToDevice,
                ctx->stream));
        }

        ctx->sbt.hitgroupRecordBase = ctx->d_hitgroup_rec;
        ctx->sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord<PtHitGroupData>);
        ctx->sbt.hitgroupRecordCount = (unsigned int)total_hg_count;

        OptixBuildInput input{};
        input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        input.instanceArray.instances = ctx->d_ias_inst;
        input.instanceArray.numInstances = (unsigned int)total_inst_count;

        OptixAccelBuildOptions opts{};
        opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        opts.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes sizes{};
        CHECK_OPTIX(optixAccelComputeMemoryUsage(ctx->optix_ctx, &opts, &input, 1, &sizes));
        if (ensure_cap(ctx->d_ias_tmp, ctx->ias_tmp_cap, sizes.tempSizeInBytes, err_buf, err_cap) != 0) return -1;
        if (ensure_cap(ctx->d_ias, ctx->ias_cap, sizes.outputSizeInBytes, err_buf, err_cap) != 0) return -1;
        CHECK_OPTIX(optixAccelBuild(
            ctx->optix_ctx, ctx->stream, &opts, &input, 1,
            ctx->d_ias_tmp, ctx->ias_tmp_cap, ctx->d_ias, ctx->ias_cap,
            &ctx->ias_handle, nullptr, 0));
    }

    ctx->had_ent_in_ias = has_ent;
    ctx->ent_dirty = false;

    if (ctx->emissives_dirty) {
        std::vector<PtEmissiveTri> all_em;
        for (auto& kv : ctx->chunks) {
            all_em.insert(all_em.end(), kv.second.emissives.begin(), kv.second.emissives.end());
        }
        if (ctx->d_emissives) { cudaFree((void*)ctx->d_emissives); ctx->d_emissives = 0; }
        if (ctx->d_emissive_cdf) { cudaFree((void*)ctx->d_emissive_cdf); ctx->d_emissive_cdf = 0; }
        ctx->emissive_count = (uint32_t)all_em.size();
        ctx->emissive_total_power = 0.0f;
        if (!all_em.empty()) {
            std::vector<float> cdf(all_em.size());
            double running = 0.0;
            for (size_t i = 0; i < all_em.size(); ++i) {
                running += double(all_em[i].power);
                cdf[i] = float(running);
            }
            ctx->emissive_total_power = float(std::max(running, 1e-6));
            const size_t eb = all_em.size() * sizeof(PtEmissiveTri);
            const size_t cb = cdf.size() * sizeof(float);
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_emissives, eb));
            CHECK_CUDA(cudaMemcpy((void*)ctx->d_emissives, all_em.data(), eb, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc((void**)&ctx->d_emissive_cdf, cb));
            CHECK_CUDA(cudaMemcpy((void*)ctx->d_emissive_cdf, cdf.data(), cb, cudaMemcpyHostToDevice));
        }
        ctx->emissives_dirty = false;
    }

    ctx->ias_dirty = false;
    const auto t_ias_end = std::chrono::steady_clock::now();
    ctx->last_ias_ms = std::chrono::duration<float, std::milli>(t_ias_end - t_ias_start).count();
    return 0;
}

extern "C" int32_t nv_pt_render(
    StageNvPtContext* ctx,
    const StageNvPtFrameParams* frame,
    const StageNvPtConfig* cfg,
    uint16_t* out_rgba16f,
    size_t out_rgba16f_len,
    StageNvPtStats* out_stats,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx || !frame || !cfg) {
        write_err(err_buf, err_cap, "null arg in nv_pt_render");
        return -1;
    }
    const bool do_readback = (out_rgba16f != nullptr);
    const size_t expected_u16 = (size_t)cfg->out_width * cfg->out_height * 4;
    if (do_readback && out_rgba16f_len < expected_u16) {
        write_err(err_buf, err_cap, "output buffer too small");
        return -1;
    }
    if (ctx->ias_dirty) {
        if (nv_pt_build_ias(ctx, err_buf, err_cap) != 0) return -1;
    }
    if (!ctx->ias_handle) {
        write_err(err_buf, err_cap, "no geometry in path tracer scene");
        return -1;
    }
    if (ensure_targets_and_denoiser(ctx, cfg, err_buf, err_cap) != 0) {
        return -1;
    }

    PtLaunchParams lp{};
    lp.scene = ctx->ias_handle;
    lp.beauty_out = reinterpret_cast<float4*>(ctx->d_beauty);
    lp.albedo_out = reinterpret_cast<float4*>(ctx->d_albedo);
    lp.normal_out = reinterpret_cast<float4*>(ctx->d_normal);
    lp.flow_out = reinterpret_cast<float2*>(ctx->d_flow);
    lp.accum_var = reinterpret_cast<float4*>(ctx->d_accum_var);
    lp.atlas_rgba = reinterpret_cast<const uchar4*>(ctx->d_atlas);
    lp.atlas_normal_tex = ctx->atlas_normal_tex;
    lp.atlas_specular_tex = ctx->atlas_specular_tex;
    lp.has_normal_atlas = ctx->has_normal_atlas ? 1u : 0u;
    lp.has_specular_atlas = ctx->has_specular_atlas ? 1u : 0u;
    lp.atlas_width = ctx->atlas_w;
    lp.atlas_height = ctx->atlas_h;
    lp.tile_size = ctx->tile_size;
    lp.tile_stride = ctx->tile_stride;
    lp.atlas_cols = ctx->atlas_cols;
    lp.entity_skins_rgba = reinterpret_cast<const uchar4*>(ctx->d_ent_skins);
    lp.entity_skin_count = ctx->ent_skin_count;
    lp.emissives = reinterpret_cast<const PtEmissiveTri*>(ctx->d_emissives);
    lp.emissive_cdf = reinterpret_cast<const float*>(ctx->d_emissive_cdf);
    lp.emissive_count = ctx->emissive_count;
    lp.emissive_total_power = ctx->emissive_total_power;
    std::memcpy(lp.inv_view_proj, frame->inv_view_proj, sizeof(lp.inv_view_proj));
    std::memcpy(lp.prev_view_proj, frame->prev_view_proj, sizeof(lp.prev_view_proj));
    std::memcpy(lp.prev_inv_view_proj, frame->prev_inv_view_proj, sizeof(lp.prev_inv_view_proj));
    std::memcpy(lp.camera_pos, frame->camera_pos, sizeof(lp.camera_pos));
    lp.time_secs = frame->time_secs;
    std::memcpy(lp.prev_camera_pos, frame->prev_camera_pos, sizeof(lp.prev_camera_pos));
    lp.sun_intensity = frame->sun_intensity;
    std::memcpy(lp.sun_dir, frame->sun_dir, sizeof(lp.sun_dir));
    lp.weather_rain = frame->weather_rain;
    std::memcpy(lp.sun_color, frame->sun_color, sizeof(lp.sun_color));
    lp.fog_density = frame->fog_density;
    std::memcpy(lp.sky_zenith, frame->sky_zenith, sizeof(lp.sky_zenith));
    lp.exposure_ev = frame->exposure_ev;
    std::memcpy(lp.sky_horizon, frame->sky_horizon, sizeof(lp.sky_horizon));
    lp.water_reflection = frame->water_reflection;
    lp.water_caustics = frame->water_caustics;
    lp.vanilla = frame->vanilla;
    lp.cloud_coverage = frame->cloud_coverage;
    lp.cloud_density = frame->cloud_density;
    lp.caustics_strength = frame->caustics_strength;
    lp.volumetric_fog_steps = std::min(frame->volumetric_fog_steps, 16u);
    lp.god_rays = frame->god_rays;
    lp.dof_enabled = frame->dof_enabled;
    lp.dof_f_stop = frame->dof_f_stop;
    lp.dof_focal_distance = frame->dof_focal_distance;
    lp.dof_aperture_blades = frame->dof_aperture_blades;
    lp.adaptive_sampling = frame->adaptive_sampling;
    lp.adaptive_threshold = frame->adaptive_threshold;
    lp.motion_blur_shutter = frame->motion_blur_shutter;
    lp.accum_samples = cfg->reset_history ? 0u : ctx->accum_samples;
    lp.weather_kind = frame->weather_kind;
    lp.weather_intensity = frame->weather_intensity;
    lp.wetness = frame->wetness;
    lp.puddle_coverage = frame->puddle_coverage;
    lp.wave_height = frame->wave_height;
    lp.wave_choppiness = frame->wave_choppiness;
    lp.wave_speed = frame->wave_speed;
    lp.wind_strength = frame->wind_strength;
    lp.wind_direction_deg = frame->wind_direction_deg;
    lp.wind_gustiness = frame->wind_gustiness;
    std::memcpy(lp.light_mix, frame->light_mix, sizeof(lp.light_mix));
    static_assert(sizeof(lp.sky) == sizeof(frame->sky), "both hold every sky row");
    std::memcpy(lp.sky, frame->sky, sizeof(lp.sky));
    lp.render_width = ctx->render_w;
    lp.render_height = ctx->render_h;
    lp.spp = std::max(1u, cfg->spp);
    lp.max_bounces = std::max(1u, cfg->max_bounces);
    lp.frame_index = cfg->frame_index;
    lp.reset_history = (cfg->reset_history || !ctx->has_prev_frame) ? 1u : 0u;

    CHECK_CUDA(cudaMemcpyAsync((void*)ctx->d_params, &lp, sizeof(lp), cudaMemcpyHostToDevice, ctx->stream));

    CHECK_CUDA(cudaEventRecord(ctx->ev_start, ctx->stream));
    CHECK_OPTIX(optixLaunch(
        ctx->pipeline,
        ctx->stream,
        ctx->d_params,
        sizeof(PtLaunchParams),
        &ctx->sbt,
        ctx->render_w,
        ctx->render_h,
        1));
    CHECK_CUDA(cudaEventRecord(ctx->ev_after_trace, ctx->stream));

    if (cfg->reset_history) {
        ctx->accum_samples = 0;
    }

    const uint32_t render_pixels = ctx->render_w * ctx->render_h;
    CUdeviceptr d_beauty_or_accum = ctx->d_beauty;
    if (cfg->accumulate && ctx->d_accum) {
        CHECK_CUDA(launch_accum_blend(
            reinterpret_cast<const float4*>(ctx->d_beauty),
            reinterpret_cast<float4*>(ctx->d_accum),
            reinterpret_cast<float4*>(ctx->d_accum_var),
            ctx->accum_samples,
            lp.spp,
            render_pixels,
            ctx->stream));
        ctx->accum_samples += lp.spp;
        d_beauty_or_accum = ctx->d_accum;
    } else {
        ctx->accum_samples = 0;
    }

    const float4* final_hdr = reinterpret_cast<const float4*>(d_beauty_or_accum);
    if (cfg->denoise && ctx->denoiser) {
        OptixImage2D in_beauty{};
        in_beauty.data = d_beauty_or_accum;
        in_beauty.width = ctx->render_w;
        in_beauty.height = ctx->render_h;
        in_beauty.rowStrideInBytes = ctx->render_w * sizeof(float4);
        in_beauty.pixelStrideInBytes = sizeof(float4);
        in_beauty.format = OPTIX_PIXEL_FORMAT_FLOAT4;

        OptixImage2D in_albedo = in_beauty;
        in_albedo.data = ctx->d_albedo;

        OptixImage2D in_normal = in_beauty;
        in_normal.data = ctx->d_normal;

        OptixImage2D in_flow{};
        in_flow.data = ctx->d_flow;
        in_flow.width = ctx->render_w;
        in_flow.height = ctx->render_h;
        in_flow.rowStrideInBytes = ctx->render_w * sizeof(float2);
        in_flow.pixelStrideInBytes = sizeof(float2);
        in_flow.format = OPTIX_PIXEL_FORMAT_FLOAT2;

        OptixImage2D out_img{};
        out_img.data = ctx->d_denoised;
        out_img.width = ctx->out_w;
        out_img.height = ctx->out_h;
        out_img.rowStrideInBytes = ctx->out_w * sizeof(float4);
        out_img.pixelStrideInBytes = sizeof(float4);
        out_img.format = OPTIX_PIXEL_FORMAT_FLOAT4;

        OptixImage2D prev_img = out_img;
        prev_img.data = ctx->d_prev_denoised;

        OptixDenoiserGuideLayer guide{};
        guide.albedo = in_albedo;
        guide.normal = in_normal;
        if (cfg->temporal) {
            guide.flow = in_flow;
            if (ctx->internal_guide_bytes > 0 && ctx->internal_guide_w > 0 && ctx->internal_guide_h > 0) {
                guide.previousOutputInternalGuideLayer.data = ctx->d_internal_prev;
                guide.previousOutputInternalGuideLayer.width = ctx->internal_guide_w;
                guide.previousOutputInternalGuideLayer.height = ctx->internal_guide_h;
                guide.previousOutputInternalGuideLayer.pixelStrideInBytes = (unsigned int)(ctx->internal_guide_bytes / ((size_t)ctx->internal_guide_w * ctx->internal_guide_h));
                guide.previousOutputInternalGuideLayer.rowStrideInBytes = guide.previousOutputInternalGuideLayer.pixelStrideInBytes * ctx->internal_guide_w;
                guide.previousOutputInternalGuideLayer.format = OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER;

                guide.outputInternalGuideLayer = guide.previousOutputInternalGuideLayer;
                guide.outputInternalGuideLayer.data = ctx->d_internal_curr;
            }
        }

        OptixDenoiserLayer layer{};
        layer.input = in_beauty;
        layer.output = out_img;
        if (cfg->temporal) {
            layer.previousOutput = prev_img;
        }
        layer.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;

        CHECK_OPTIX(optixDenoiserComputeIntensity(
            ctx->denoiser,
            ctx->stream,
            &in_beauty,
            ctx->d_den_intensity,
            ctx->d_den_scratch,
            ctx->den_scratch_bytes));

        OptixDenoiserParams dparams{};
        dparams.hdrIntensity = ctx->d_den_intensity;
        dparams.blendFactor = 0.0f;
        dparams.temporalModeUsePreviousLayers = (cfg->temporal && ctx->has_prev_denoised && !cfg->reset_history) ? 1u : 0u;

        CHECK_OPTIX(optixDenoiserInvoke(
            ctx->denoiser,
            ctx->stream,
            &dparams,
            ctx->d_den_state,
            ctx->den_state_bytes,
            &guide,
            &layer,
            1,
            0,
            0,
            ctx->d_den_scratch,
            ctx->den_scratch_bytes));

        if (cfg->temporal) {
            std::swap(ctx->d_denoised, ctx->d_prev_denoised);
            std::swap(ctx->d_internal_prev, ctx->d_internal_curr);
            final_hdr = reinterpret_cast<const float4*>(ctx->d_prev_denoised);
            ctx->has_prev_denoised = true;
        } else {
            final_hdr = reinterpret_cast<const float4*>(ctx->d_denoised);
            ctx->has_prev_denoised = false;
        }
    } else {
        ctx->has_prev_denoised = false;
    }
    CHECK_CUDA(cudaEventRecord(ctx->ev_after_denoise, ctx->stream));

    if (do_readback) {
        if (frame->bloom_intensity > 1e-4f && ctx->d_bloom_a && ctx->d_bloom_b) {
            CHECK_CUDA(launch_bloom_and_half4(
                final_hdr,
                reinterpret_cast<float4*>(ctx->d_bloom_a),
                reinterpret_cast<float4*>(ctx->d_bloom_b),
                reinterpret_cast<uint16_t*>(ctx->d_out_half),
                ctx->out_w,
                ctx->out_h,
                ctx->bloom_w,
                ctx->bloom_h,
                frame->bloom_threshold,
                frame->bloom_intensity,
                ctx->stream));
        } else {
            const uint32_t out_pixels = ctx->out_w * ctx->out_h;
            CHECK_CUDA(launch_float4_to_half4(final_hdr, reinterpret_cast<uint16_t*>(ctx->d_out_half), out_pixels, ctx->stream));
        }
        CHECK_CUDA(cudaMemcpyAsync(ctx->h_out_pinned, (void*)ctx->d_out_half, expected_u16 * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream));
    }
    CHECK_CUDA(cudaEventRecord(ctx->ev_end, ctx->stream));
    CHECK_CUDA(cudaStreamSynchronize(ctx->stream));
    ctx->has_prev_frame = true;

    if (do_readback) {
        std::memcpy(out_rgba16f, ctx->h_out_pinned, expected_u16 * sizeof(uint16_t));
    }

    if (out_stats) {
        float t_trace = 0.0f, t_den = 0.0f, t_tot = 0.0f;
        cudaEventElapsedTime(&t_trace, ctx->ev_start, ctx->ev_after_trace);
        cudaEventElapsedTime(&t_den, ctx->ev_after_trace, ctx->ev_after_denoise);
        cudaEventElapsedTime(&t_tot, ctx->ev_start, ctx->ev_end);
        ctx->last_trace_ms = t_trace;
        ctx->last_denoise_ms = t_den;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        out_stats->ias_ms = ctx->last_ias_ms;
        out_stats->trace_ms = t_trace;
        out_stats->denoise_ms = t_den;
        out_stats->total_ms = t_tot;
        out_stats->render_width = ctx->render_w;
        out_stats->render_height = ctx->render_h;
        out_stats->out_width = ctx->out_w;
        out_stats->out_height = ctx->out_h;
        out_stats->vram_used_bytes = (uint64_t)(total_b > free_b ? total_b - free_b : 0);
    }

    return 0;
}
