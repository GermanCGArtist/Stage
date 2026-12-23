#include "nvidia_bridge.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

extern "C" cudaError_t stage_launch_colorspace(
    cudaStream_t stream,
    cudaSurfaceObject_t hdr_surf,
    const uint16_t* hdr_buf,
    bool use_surface,
    uint32_t* out_words,
    StageNvColorspaceParams cfg,
    uint32_t format);

namespace {

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

bool check_cuda(cudaError_t err, const char* what, char* err_buf, size_t err_cap) {
    if (err == cudaSuccess) return true;
    write_err(err_buf, err_cap, std::string(what) + ": " + cudaGetErrorString(err));
    return false;
}

bool check_cu(CUresult err, const char* what, char* err_buf, size_t err_cap) {
    if (err == CUDA_SUCCESS) return true;
    const char* s = nullptr;
    cuGetErrorString(err, &s);
    write_err(err_buf, err_cap, std::string(what) + ": " + (s ? s : "unknown CUDA driver error"));
    return false;
}

bool check_optix(OptixResult err, const char* what, char* err_buf, size_t err_cap) {
    if (err == OPTIX_SUCCESS) return true;
    write_err(err_buf, err_cap, std::string(what) + ": " + optixGetErrorString(err));
    return false;
}

void optix_log_cb(unsigned int /*level*/, const char* /*tag*/, const char* /*msg*/, void* /*data*/) {}

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) EmptySbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct RayLightingLaunchParams {
    OptixTraversableHandle scene;
    cudaSurfaceObject_t depth;
    cudaSurfaceObject_t visibility;
    float inv_view_proj[16];
    float camera_pos_time[4];
    float sun_dir_tod[4];
    float lens_style[4];
    uint32_t depth_width;
    uint32_t depth_height;
    uint32_t vis_width;
    uint32_t vis_height;
};

struct ChunkGas {
    CUdeviceptr d_gas = 0;
    OptixTraversableHandle handle = 0;
};

} // namespace

struct StageNvExternalTex {
    cudaExternalMemory_t ext_mem = nullptr;
    cudaMipmappedArray_t mip_array = nullptr;
    cudaArray_t level0 = nullptr;
    cudaSurfaceObject_t surface = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct StageNvExternalFence {
    cudaExternalSemaphore_t ext_sem = nullptr;
};

struct StageNvContext {
    int cuda_device = 0;
    CUcontext cu_ctx = nullptr;
    cudaStream_t stream = nullptr;

    OptixDeviceContext optix_ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup pg_raygen = nullptr;
    OptixProgramGroup pg_miss = nullptr;
    OptixPipeline pipeline = nullptr;
    OptixShaderBindingTable sbt{};
    CUdeviceptr d_raygen_sbt = 0;
    CUdeviceptr d_miss_sbt = 0;
    CUdeviceptr d_launch_params = 0;

    std::map<std::pair<int32_t, int32_t>, ChunkGas> chunk_gas;
    CUdeviceptr d_ias = 0;
    OptixTraversableHandle ias_handle = 0;

    // Double-buffered CUDA colorspace output + pinned host staging ring.
    uint32_t cs_width = 0;
    uint32_t cs_height = 0;
    uint32_t cs_format = 0;
    size_t cs_frame_bytes = 0;
    void* d_cs_out = nullptr;
    void* d_hdr_host_tmp = nullptr;
    size_t d_hdr_host_tmp_bytes = 0;
    std::array<uint8_t*, 2> h_pinned = {nullptr, nullptr};
    std::array<cudaEvent_t, 2> cs_start = {nullptr, nullptr};
    std::array<cudaEvent_t, 2> cs_kernel_done = {nullptr, nullptr};
    std::array<cudaEvent_t, 2> cs_copy_done = {nullptr, nullptr};
    cudaEvent_t rt_start = nullptr;
    cudaEvent_t rt_done = nullptr;
};

extern "C" {

StageNvContext* nv_context_create(
    const uint8_t adapter_luid[8],
    const char* optix_ptx,
    size_t optix_ptx_len,
    char* err_buf,
    size_t err_cap) {
    int count = 0;
    if (!check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err_buf, err_cap) || count <= 0) {
        return nullptr;
    }

    int chosen = 0;
    if (adapter_luid) {
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
                std::memcmp(prop.luid, adapter_luid, 8) == 0) {
                chosen = i;
                break;
            }
        }
    }

    auto ctx = std::make_unique<StageNvContext>();
    ctx->cuda_device = chosen;
    if (!check_cuda(cudaSetDevice(chosen), "cudaSetDevice", err_buf, err_cap)) return nullptr;
    if (!check_cuda(cudaFree(nullptr), "cudaFree(init)", err_buf, err_cap)) return nullptr;
    if (!check_cu(cuCtxGetCurrent(&ctx->cu_ctx), "cuCtxGetCurrent", err_buf, err_cap)) return nullptr;
    if (!check_cuda(cudaStreamCreate(&ctx->stream), "cudaStreamCreate", err_buf, err_cap)) return nullptr;

    cudaEventCreate(&ctx->rt_start);
    cudaEventCreate(&ctx->rt_done);
    for (int i = 0; i < 2; ++i) {
        cudaEventCreate(&ctx->cs_start[i]);
        cudaEventCreate(&ctx->cs_kernel_done[i]);
        cudaEventCreate(&ctx->cs_copy_done[i]);
    }

    if (!check_optix(optixInit(), "optixInit", err_buf, err_cap)) return nullptr;
    OptixDeviceContextOptions opts{};
    opts.logCallbackFunction = &optix_log_cb;
    opts.logCallbackLevel = 2;
    if (!check_optix(
            optixDeviceContextCreate(ctx->cu_ctx, &opts, &ctx->optix_ctx),
            "optixDeviceContextCreate", err_buf, err_cap)) {
        return nullptr;
    }

    OptixModuleCompileOptions mod_opts{};
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts{};
    pipe_opts.usesMotionBlur = false;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipe_opts.numPayloadValues = 1;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";

    char log[2048];
    size_t log_size = sizeof(log);
    if (!check_optix(
            optixModuleCreate(
                ctx->optix_ctx,
                &mod_opts,
                &pipe_opts,
                optix_ptx,
                optix_ptx_len,
                log,
                &log_size,
                &ctx->module),
            "optixModuleCreate", err_buf, err_cap)) {
        return nullptr;
    }

    OptixProgramGroupOptions pg_opts{};
    OptixProgramGroupDesc rg_desc{};
    rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module = ctx->module;
    rg_desc.raygen.entryFunctionName = "__raygen__trace_lighting";
    log_size = sizeof(log);
    if (!check_optix(
            optixProgramGroupCreate(ctx->optix_ctx, &rg_desc, 1, &pg_opts, log, &log_size, &ctx->pg_raygen),
            "optixProgramGroupCreate(raygen)", err_buf, err_cap)) {
        return nullptr;
    }

    OptixProgramGroupDesc ms_desc{};
    ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_desc.miss.module = ctx->module;
    ms_desc.miss.entryFunctionName = "__miss__visibility";
    log_size = sizeof(log);
    if (!check_optix(
            optixProgramGroupCreate(ctx->optix_ctx, &ms_desc, 1, &pg_opts, log, &log_size, &ctx->pg_miss),
            "optixProgramGroupCreate(miss)", err_buf, err_cap)) {
        return nullptr;
    }

    OptixProgramGroup groups[] = {ctx->pg_raygen, ctx->pg_miss};
    OptixPipelineLinkOptions link_opts{};
    link_opts.maxTraceDepth = 1;
    log_size = sizeof(log);
    if (!check_optix(
            optixPipelineCreate(
                ctx->optix_ctx, &pipe_opts, &link_opts, groups, 2, log, &log_size, &ctx->pipeline),
            "optixPipelineCreate", err_buf, err_cap)) {
        return nullptr;
    }

    EmptySbtRecord rg_rec{};
    EmptySbtRecord ms_rec{};
    optixSbtRecordPackHeader(ctx->pg_raygen, &rg_rec);
    optixSbtRecordPackHeader(ctx->pg_miss, &ms_rec);
    cudaMalloc(reinterpret_cast<void**>(&ctx->d_raygen_sbt), sizeof(rg_rec));
    cudaMalloc(reinterpret_cast<void**>(&ctx->d_miss_sbt), sizeof(ms_rec));
    cudaMemcpy(reinterpret_cast<void*>(ctx->d_raygen_sbt), &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(ctx->d_miss_sbt), &ms_rec, sizeof(ms_rec), cudaMemcpyHostToDevice);
    cudaMalloc(reinterpret_cast<void**>(&ctx->d_launch_params), sizeof(RayLightingLaunchParams));

    ctx->sbt.raygenRecord = ctx->d_raygen_sbt;
    ctx->sbt.missRecordBase = ctx->d_miss_sbt;
    ctx->sbt.missRecordStrideInBytes = sizeof(EmptySbtRecord);
    ctx->sbt.missRecordCount = 1;

    return ctx.release();
}

void nv_context_destroy(StageNvContext* ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->cuda_device);
    if (ctx->d_ias) cudaFree(reinterpret_cast<void*>(ctx->d_ias));
    for (auto& kv : ctx->chunk_gas) {
        if (kv.second.d_gas) cudaFree(reinterpret_cast<void*>(kv.second.d_gas));
    }
    if (ctx->d_launch_params) cudaFree(reinterpret_cast<void*>(ctx->d_launch_params));
    if (ctx->d_miss_sbt) cudaFree(reinterpret_cast<void*>(ctx->d_miss_sbt));
    if (ctx->d_raygen_sbt) cudaFree(reinterpret_cast<void*>(ctx->d_raygen_sbt));
    if (ctx->d_cs_out) cudaFree(ctx->d_cs_out);
    if (ctx->d_hdr_host_tmp) cudaFree(ctx->d_hdr_host_tmp);
    for (int i = 0; i < 2; ++i) {
        if (ctx->h_pinned[i]) cudaFreeHost(ctx->h_pinned[i]);
        if (ctx->cs_start[i]) cudaEventDestroy(ctx->cs_start[i]);
        if (ctx->cs_kernel_done[i]) cudaEventDestroy(ctx->cs_kernel_done[i]);
        if (ctx->cs_copy_done[i]) cudaEventDestroy(ctx->cs_copy_done[i]);
    }
    if (ctx->rt_start) cudaEventDestroy(ctx->rt_start);
    if (ctx->rt_done) cudaEventDestroy(ctx->rt_done);
    if (ctx->pipeline) optixPipelineDestroy(ctx->pipeline);
    if (ctx->pg_miss) optixProgramGroupDestroy(ctx->pg_miss);
    if (ctx->pg_raygen) optixProgramGroupDestroy(ctx->pg_raygen);
    if (ctx->module) optixModuleDestroy(ctx->module);
    if (ctx->optix_ctx) optixDeviceContextDestroy(ctx->optix_ctx);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

StageNvExternalTex* nv_import_dx12_texture(
    StageNvContext* ctx,
    void* win32_handle,
    uint64_t allocation_size,
    uint32_t width,
    uint32_t height,
    uint32_t format,
    char* err_buf,
    size_t err_cap) {
    if (!ctx || !win32_handle) {
        write_err(err_buf, err_cap, "Invalid context or DX12 handle");
        return nullptr;
    }
    auto tex = std::make_unique<StageNvExternalTex>();
    tex->width = width;
    tex->height = height;

    cudaExternalMemoryHandleDesc mem_desc{};
    mem_desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    mem_desc.handle.win32.handle = win32_handle;
    mem_desc.size = allocation_size;
    mem_desc.flags = cudaExternalMemoryDedicated;
    if (!check_cuda(
            cudaImportExternalMemory(&tex->ext_mem, &mem_desc),
            "cudaImportExternalMemory", err_buf, err_cap)) {
        return nullptr;
    }

    cudaExternalMemoryMipmappedArrayDesc arr_desc{};
    arr_desc.offset = 0;
    arr_desc.extent = make_cudaExtent(width, height, 0);
    arr_desc.numLevels = 1;
    arr_desc.flags = cudaArraySurfaceLoadStore;
    if (format == 0u) {
        arr_desc.formatDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    } else {
        arr_desc.formatDesc = cudaCreateChannelDescHalf4();
    }
    if (!check_cuda(
            cudaExternalMemoryGetMappedMipmappedArray(&tex->mip_array, tex->ext_mem, &arr_desc),
            "cudaExternalMemoryGetMappedMipmappedArray", err_buf, err_cap)) {
        cudaDestroyExternalMemory(tex->ext_mem);
        return nullptr;
    }
    if (!check_cuda(
            cudaGetMipmappedArrayLevel(&tex->level0, tex->mip_array, 0),
            "cudaGetMipmappedArrayLevel", err_buf, err_cap)) {
        cudaFreeMipmappedArray(tex->mip_array);
        cudaDestroyExternalMemory(tex->ext_mem);
        return nullptr;
    }

    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = tex->level0;
    if (!check_cuda(
            cudaCreateSurfaceObject(&tex->surface, &res_desc),
            "cudaCreateSurfaceObject", err_buf, err_cap)) {
        cudaFreeMipmappedArray(tex->mip_array);
        cudaDestroyExternalMemory(tex->ext_mem);
        return nullptr;
    }
    return tex.release();
}

void nv_destroy_external_tex(StageNvExternalTex* tex) {
    if (!tex) return;
    if (tex->surface) cudaDestroySurfaceObject(tex->surface);
    if (tex->mip_array) cudaFreeMipmappedArray(tex->mip_array);
    if (tex->ext_mem) cudaDestroyExternalMemory(tex->ext_mem);
    delete tex;
}

StageNvExternalFence* nv_import_dx12_fence(
    StageNvContext* /*ctx*/,
    void* win32_handle,
    char* err_buf,
    size_t err_cap) {
    auto fence = std::make_unique<StageNvExternalFence>();
    cudaExternalSemaphoreHandleDesc desc{};
    desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.handle = win32_handle;
    if (!check_cuda(
            cudaImportExternalSemaphore(&fence->ext_sem, &desc),
            "cudaImportExternalSemaphore", err_buf, err_cap)) {
        return nullptr;
    }
    return fence.release();
}

void nv_destroy_external_fence(StageNvExternalFence* fence) {
    if (!fence) return;
    if (fence->ext_sem) cudaDestroyExternalSemaphore(fence->ext_sem);
    delete fence;
}

int32_t nv_wait_fence(StageNvContext* ctx, StageNvExternalFence* fence, uint64_t value) {
    cudaExternalSemaphoreWaitParams p{};
    p.params.fence.value = value;
    return cudaWaitExternalSemaphoresAsync(&fence->ext_sem, &p, 1, ctx->stream) == cudaSuccess ? 0 : -1;
}

int32_t nv_signal_fence(StageNvContext* ctx, StageNvExternalFence* fence, uint64_t value) {
    cudaExternalSemaphoreSignalParams p{};
    p.params.fence.value = value;
    return cudaSignalExternalSemaphoresAsync(&fence->ext_sem, &p, 1, ctx->stream) == cudaSuccess ? 0 : -1;
}

int32_t nv_ray_scene_upsert_chunk(
    StageNvContext* ctx,
    int32_t cx,
    int32_t cz,
    const void* vertices,
    uint32_t vertex_count,
    uint32_t vertex_stride,
    const uint32_t* indices,
    uint32_t index_count,
    double* out_build_ms,
    char* err_buf,
    size_t err_cap) {
    auto t0 = std::chrono::steady_clock::now();
    size_t vbytes = (size_t)vertex_count * vertex_stride;
    size_t ibytes = (size_t)index_count * sizeof(uint32_t);
    CUdeviceptr d_verts = 0;
    CUdeviceptr d_inds = 0;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_verts), vbytes), "cudaMalloc(verts)", err_buf, err_cap))
        return -1;
    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_inds), ibytes), "cudaMalloc(inds)", err_buf, err_cap)) {
        cudaFree(reinterpret_cast<void*>(d_verts));
        return -1;
    }
    cudaMemcpy(reinterpret_cast<void*>(d_verts), vertices, vbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(reinterpret_cast<void*>(d_inds), indices, ibytes, cudaMemcpyHostToDevice);

    uint32_t flags[1] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT};
    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = vertex_stride;
    input.triangleArray.numVertices = vertex_count;
    input.triangleArray.vertexBuffers = &d_verts;
    input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    input.triangleArray.indexStrideInBytes = sizeof(uint32_t) * 3;
    input.triangleArray.numIndexTriplets = index_count / 3;
    input.triangleArray.indexBuffer = d_inds;
    input.triangleArray.flags = flags;
    input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions opts{};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!check_optix(
            optixAccelComputeMemoryUsage(ctx->optix_ctx, &opts, &input, 1, &sizes),
            "optixAccelComputeMemoryUsage(GAS)", err_buf, err_cap)) {
        cudaFree(reinterpret_cast<void*>(d_verts));
        cudaFree(reinterpret_cast<void*>(d_inds));
        return -1;
    }

    CUdeviceptr d_tmp = 0;
    CUdeviceptr d_gas = 0;
    cudaMalloc(reinterpret_cast<void**>(&d_tmp), sizes.tempSizeInBytes);
    cudaMalloc(reinterpret_cast<void**>(&d_gas), sizes.outputSizeInBytes);

    OptixTraversableHandle handle = 0;
    OptixResult res = optixAccelBuild(
        ctx->optix_ctx,
        ctx->stream,
        &opts,
        &input,
        1,
        d_tmp,
        sizes.tempSizeInBytes,
        d_gas,
        sizes.outputSizeInBytes,
        &handle,
        nullptr,
        0);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(reinterpret_cast<void*>(d_tmp));
    cudaFree(reinterpret_cast<void*>(d_verts));
    cudaFree(reinterpret_cast<void*>(d_inds));

    if (!check_optix(res, "optixAccelBuild(GAS)", err_buf, err_cap)) {
        cudaFree(reinterpret_cast<void*>(d_gas));
        return -1;
    }

    auto key = std::make_pair(cx, cz);
    auto it = ctx->chunk_gas.find(key);
    if (it != ctx->chunk_gas.end() && it->second.d_gas) {
        cudaFree(reinterpret_cast<void*>(it->second.d_gas));
    }
    ctx->chunk_gas[key] = ChunkGas{d_gas, handle};
    if (out_build_ms) {
        *out_build_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    }
    return 0;
}

void nv_ray_scene_remove_chunk(StageNvContext* ctx, int32_t cx, int32_t cz) {
    if (!ctx) return;
    auto it = ctx->chunk_gas.find(std::make_pair(cx, cz));
    if (it != ctx->chunk_gas.end()) {
        if (it->second.d_gas) cudaFree(reinterpret_cast<void*>(it->second.d_gas));
        ctx->chunk_gas.erase(it);
    }
}

int32_t nv_ray_scene_build_ias(
    StageNvContext* ctx,
    double* out_build_ms,
    char* err_buf,
    size_t err_cap) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<OptixInstance> instances;
    instances.reserve(ctx->chunk_gas.size());
    uint32_t id = 0;
    for (const auto& kv : ctx->chunk_gas) {
        OptixInstance inst{};
        inst.transform[0] = 1.0f;
        inst.transform[5] = 1.0f;
        inst.transform[10] = 1.0f;
        inst.instanceId = id++;
        inst.visibilityMask = 0xff;
        inst.flags = OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;
        inst.traversableHandle = kv.second.handle;
        instances.push_back(inst);
    }
    if (instances.empty()) {
        ctx->ias_handle = 0;
        return 0;
    }

    size_t inst_bytes = instances.size() * sizeof(OptixInstance);
    CUdeviceptr d_inst = 0;
    cudaMalloc(reinterpret_cast<void**>(&d_inst), inst_bytes);
    cudaMemcpy(reinterpret_cast<void*>(d_inst), instances.data(), inst_bytes, cudaMemcpyHostToDevice);

    OptixBuildInput input{};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances = d_inst;
    input.instanceArray.numInstances = static_cast<uint32_t>(instances.size());

    OptixAccelBuildOptions opts{};
    opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    if (!check_optix(
            optixAccelComputeMemoryUsage(ctx->optix_ctx, &opts, &input, 1, &sizes),
            "optixAccelComputeMemoryUsage(IAS)", err_buf, err_cap)) {
        cudaFree(reinterpret_cast<void*>(d_inst));
        return -1;
    }
    if (ctx->d_ias) cudaFree(reinterpret_cast<void*>(ctx->d_ias));
    CUdeviceptr d_tmp = 0;
    cudaMalloc(reinterpret_cast<void**>(&d_tmp), sizes.tempSizeInBytes);
    cudaMalloc(reinterpret_cast<void**>(&ctx->d_ias), sizes.outputSizeInBytes);

    OptixResult res = optixAccelBuild(
        ctx->optix_ctx,
        ctx->stream,
        &opts,
        &input,
        1,
        d_tmp,
        sizes.tempSizeInBytes,
        ctx->d_ias,
        sizes.outputSizeInBytes,
        &ctx->ias_handle,
        nullptr,
        0);
    cudaStreamSynchronize(ctx->stream);
    cudaFree(reinterpret_cast<void*>(d_tmp));
    cudaFree(reinterpret_cast<void*>(d_inst));

    if (!check_optix(res, "optixAccelBuild(IAS)", err_buf, err_cap)) return -1;
    if (out_build_ms) {
        *out_build_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    }
    return 0;
}

int32_t nv_trace_lighting(
    StageNvContext* ctx,
    const StageNvExternalTex* depth_tex,
    const StageNvExternalTex* vis_tex,
    const StageNvRayFrameParams* p,
    float* out_gpu_ms,
    char* err_buf,
    size_t err_cap) {
    if (!ctx->ias_handle) {
        write_err(err_buf, err_cap, "OptiX IAS has not been built");
        return -1;
    }
    RayLightingLaunchParams lp{};
    lp.scene = ctx->ias_handle;
    lp.depth = depth_tex->surface;
    lp.visibility = vis_tex->surface;
    std::memcpy(lp.inv_view_proj, p->inv_view_proj, sizeof(lp.inv_view_proj));
    std::memcpy(lp.camera_pos_time, p->camera_pos_time, sizeof(lp.camera_pos_time));
    std::memcpy(lp.sun_dir_tod, p->sun_dir_tod, sizeof(lp.sun_dir_tod));
    std::memcpy(lp.lens_style, p->lens_style, sizeof(lp.lens_style));
    lp.depth_width = p->depth_width;
    lp.depth_height = p->depth_height;
    lp.vis_width = p->vis_width;
    lp.vis_height = p->vis_height;

    cudaMemcpyAsync(
        reinterpret_cast<void*>(ctx->d_launch_params),
        &lp,
        sizeof(lp),
        cudaMemcpyHostToDevice,
        ctx->stream);
    cudaEventRecord(ctx->rt_start, ctx->stream);
    OptixResult res = optixLaunch(
        ctx->pipeline,
        ctx->stream,
        ctx->d_launch_params,
        sizeof(lp),
        &ctx->sbt,
        p->vis_width,
        p->vis_height,
        1);
    cudaEventRecord(ctx->rt_done, ctx->stream);
    if (!check_optix(res, "optixLaunch", err_buf, err_cap)) return -1;
    if (out_gpu_ms) {
        cudaEventSynchronize(ctx->rt_done);
        cudaEventElapsedTime(out_gpu_ms, ctx->rt_start, ctx->rt_done);
    }
    return 0;
}

int32_t nv_colorspace_configure(
    StageNvContext* ctx,
    uint32_t width,
    uint32_t height,
    uint32_t format,
    size_t frame_bytes,
    char* err_buf,
    size_t err_cap) {
    if (ctx->d_cs_out) {
        cudaFree(ctx->d_cs_out);
        ctx->d_cs_out = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (ctx->h_pinned[i]) {
            cudaFreeHost(ctx->h_pinned[i]);
            ctx->h_pinned[i] = nullptr;
        }
    }
    if (!check_cuda(cudaMalloc(&ctx->d_cs_out, frame_bytes), "cudaMalloc(cs_out)", err_buf, err_cap))
        return -1;
    for (int i = 0; i < 2; ++i) {
        if (!check_cuda(
                cudaHostAlloc(reinterpret_cast<void**>(&ctx->h_pinned[i]), frame_bytes, cudaHostAllocDefault),
                "cudaHostAlloc(pinned)", err_buf, err_cap)) {
            return -1;
        }
    }
    ctx->cs_width = width;
    ctx->cs_height = height;
    ctx->cs_format = format;
    ctx->cs_frame_bytes = frame_bytes;
    return 0;
}

int32_t nv_colorspace_convert_async(
    StageNvContext* ctx,
    const StageNvExternalTex* hdr_tex,
    const StageNvColorspaceParams* params,
    uint32_t format,
    uint32_t slot,
    float* out_kernel_ms,
    char* err_buf,
    size_t err_cap) {
    uint32_t s = slot & 1u;
    cudaEventRecord(ctx->cs_start[s], ctx->stream);
    cudaError_t err = stage_launch_colorspace(
        ctx->stream,
        hdr_tex->surface,
        nullptr,
        true,
        reinterpret_cast<uint32_t*>(ctx->d_cs_out),
        *params,
        format);
    if (!check_cuda(err, "stage_launch_colorspace", err_buf, err_cap)) return -1;
    cudaEventRecord(ctx->cs_kernel_done[s], ctx->stream);
    if (!check_cuda(
            cudaMemcpyAsync(
                ctx->h_pinned[s], ctx->d_cs_out, ctx->cs_frame_bytes, cudaMemcpyDeviceToHost, ctx->stream),
            "cudaMemcpyAsync(D2H)", err_buf, err_cap)) {
        return -1;
    }
    cudaEventRecord(ctx->cs_copy_done[s], ctx->stream);
    if (out_kernel_ms) {
        cudaEventSynchronize(ctx->cs_kernel_done[s]);
        cudaEventElapsedTime(out_kernel_ms, ctx->cs_start[s], ctx->cs_kernel_done[s]);
    }
    return 0;
}

int32_t nv_colorspace_wait_slot(
    StageNvContext* ctx,
    uint32_t slot,
    const uint8_t** out_ptr,
    size_t* out_len,
    float* out_total_ms,
    char* err_buf,
    size_t err_cap) {
    uint32_t s = slot & 1u;
    if (!check_cuda(cudaEventSynchronize(ctx->cs_copy_done[s]), "cudaEventSynchronize", err_buf, err_cap))
        return -1;
    if (out_total_ms) {
        cudaEventElapsedTime(out_total_ms, ctx->cs_start[s], ctx->cs_copy_done[s]);
    }
    *out_ptr = ctx->h_pinned[s];
    *out_len = ctx->cs_frame_bytes;
    return 0;
}

int32_t nv_colorspace_convert_rgba16f_host(
    StageNvContext* ctx,
    const uint16_t* rgba16f_pixels,
    const StageNvColorspaceParams* params,
    uint32_t format,
    uint8_t* out_bytes,
    size_t out_len,
    float* out_kernel_ms,
    char* err_buf,
    size_t err_cap) {
    size_t in_bytes = (size_t)params->width * params->height * 4u * sizeof(uint16_t);
    if (ctx->d_hdr_host_tmp_bytes < in_bytes) {
        if (ctx->d_hdr_host_tmp) cudaFree(ctx->d_hdr_host_tmp);
        if (!check_cuda(cudaMalloc(&ctx->d_hdr_host_tmp, in_bytes), "cudaMalloc(hdr_tmp)", err_buf, err_cap))
            return -1;
        ctx->d_hdr_host_tmp_bytes = in_bytes;
    }
    cudaMemcpyAsync(ctx->d_hdr_host_tmp, rgba16f_pixels, in_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaEventRecord(ctx->cs_start[0], ctx->stream);
    cudaError_t err = stage_launch_colorspace(
        ctx->stream,
        0,
        reinterpret_cast<const uint16_t*>(ctx->d_hdr_host_tmp),
        false,
        reinterpret_cast<uint32_t*>(ctx->d_cs_out),
        *params,
        format);
    if (!check_cuda(err, "stage_launch_colorspace(host)", err_buf, err_cap)) return -1;
    cudaEventRecord(ctx->cs_kernel_done[0], ctx->stream);
    cudaMemcpyAsync(out_bytes, ctx->d_cs_out, out_len, cudaMemcpyDeviceToHost, ctx->stream);
    cudaEventRecord(ctx->cs_copy_done[0], ctx->stream);
    if (!check_cuda(cudaEventSynchronize(ctx->cs_copy_done[0]), "cudaEventSynchronize", err_buf, err_cap))
        return -1;
    if (out_kernel_ms) {
        cudaEventElapsedTime(out_kernel_ms, ctx->cs_start[0], ctx->cs_kernel_done[0]);
    }
    return 0;
}

int32_t nv_trace_lighting_depth_host(
    StageNvContext* ctx,
    const float* depth_r32f,
    const StageNvRayFrameParams* p,
    uint32_t iterations,
    float* out_mean_gpu_ms,
    float* out_p95_gpu_ms,
    char* err_buf,
    size_t err_cap) {
    if (!ctx->ias_handle) {
        write_err(err_buf, err_cap, "OptiX IAS has not been built");
        return -1;
    }

    cudaChannelFormatDesc depth_desc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    cudaChannelFormatDesc vis_desc = cudaCreateChannelDescHalf4();
    cudaArray_t d_depth_arr = nullptr;
    cudaArray_t d_vis_arr = nullptr;
    if (!check_cuda(
            cudaMallocArray(&d_depth_arr, &depth_desc, p->depth_width, p->depth_height, cudaArraySurfaceLoadStore),
            "cudaMallocArray(depth)", err_buf, err_cap))
        return -1;
    if (!check_cuda(
            cudaMallocArray(&d_vis_arr, &vis_desc, p->vis_width, p->vis_height, cudaArraySurfaceLoadStore),
            "cudaMallocArray(vis)", err_buf, err_cap)) {
        cudaFreeArray(d_depth_arr);
        return -1;
    }

    size_t row_bytes = (size_t)p->depth_width * sizeof(float);
    cudaMemcpy2DToArray(d_depth_arr, 0, 0, depth_r32f, row_bytes, row_bytes, p->depth_height, cudaMemcpyHostToDevice);

    cudaResourceDesc depth_res{};
    depth_res.resType = cudaResourceTypeArray;
    depth_res.res.array.array = d_depth_arr;
    cudaSurfaceObject_t depth_surf = 0;
    cudaCreateSurfaceObject(&depth_surf, &depth_res);

    cudaResourceDesc vis_res{};
    vis_res.resType = cudaResourceTypeArray;
    vis_res.res.array.array = d_vis_arr;
    cudaSurfaceObject_t vis_surf = 0;
    cudaCreateSurfaceObject(&vis_surf, &vis_res);

    RayLightingLaunchParams lp{};
    lp.scene = ctx->ias_handle;
    lp.depth = depth_surf;
    lp.visibility = vis_surf;
    std::memcpy(lp.inv_view_proj, p->inv_view_proj, sizeof(lp.inv_view_proj));
    std::memcpy(lp.camera_pos_time, p->camera_pos_time, sizeof(lp.camera_pos_time));
    std::memcpy(lp.sun_dir_tod, p->sun_dir_tod, sizeof(lp.sun_dir_tod));
    std::memcpy(lp.lens_style, p->lens_style, sizeof(lp.lens_style));
    lp.depth_width = p->depth_width;
    lp.depth_height = p->depth_height;
    lp.vis_width = p->vis_width;
    lp.vis_height = p->vis_height;

    cudaMemcpyAsync(
        reinterpret_cast<void*>(ctx->d_launch_params), &lp, sizeof(lp), cudaMemcpyHostToDevice, ctx->stream);

    // Warmup launch.
    optixLaunch(ctx->pipeline, ctx->stream, ctx->d_launch_params, sizeof(lp), &ctx->sbt, p->vis_width, p->vis_height, 1);
    cudaStreamSynchronize(ctx->stream);

    std::vector<float> times;
    times.reserve(iterations);
    for (uint32_t i = 0; i < iterations; ++i) {
        cudaEventRecord(ctx->rt_start, ctx->stream);
        OptixResult res = optixLaunch(
            ctx->pipeline, ctx->stream, ctx->d_launch_params, sizeof(lp), &ctx->sbt, p->vis_width, p->vis_height, 1);
        cudaEventRecord(ctx->rt_done, ctx->stream);
        if (!check_optix(res, "optixLaunch(bench)", err_buf, err_cap)) {
            cudaDestroySurfaceObject(depth_surf);
            cudaDestroySurfaceObject(vis_surf);
            cudaFreeArray(d_depth_arr);
            cudaFreeArray(d_vis_arr);
            return -1;
        }
        cudaEventSynchronize(ctx->rt_done);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->rt_start, ctx->rt_done);
        times.push_back(ms);
    }

    cudaDestroySurfaceObject(depth_surf);
    cudaDestroySurfaceObject(vis_surf);
    cudaFreeArray(d_depth_arr);
    cudaFreeArray(d_vis_arr);

    if (!times.empty()) {
        double sum = 0.0;
        for (float t : times) sum += t;
        if (out_mean_gpu_ms) *out_mean_gpu_ms = static_cast<float>(sum / times.size());
        std::sort(times.begin(), times.end());
        size_t idx = static_cast<size_t>(times.size() * 0.95);
        if (idx >= times.size()) idx = times.size() - 1;
        if (out_p95_gpu_ms) *out_p95_gpu_ms = times[idx];
    }
    return 0;
}

} // extern "C"
