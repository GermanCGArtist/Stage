#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "metal_pt.h"
#include "metal_pt_bridge.h"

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

inline simd_float4x4 load_mat4(const float m[16]) {
    simd_float4x4 out;
    out.columns[0] = simd_make_float4(m[0],  m[1],  m[2],  m[3]);
    out.columns[1] = simd_make_float4(m[4],  m[5],  m[6],  m[7]);
    out.columns[2] = simd_make_float4(m[8],  m[9],  m[10], m[11]);
    out.columns[3] = simd_make_float4(m[12], m[13], m[14], m[15]);
    return out;
}

inline MTLPackedFloat4x3 identity_4x3() {
    MTLPackedFloat4x3 t{};
    t.columns[0] = MTLPackedFloat3Make(1.0f, 0.0f, 0.0f);
    t.columns[1] = MTLPackedFloat3Make(0.0f, 1.0f, 0.0f);
    t.columns[2] = MTLPackedFloat3Make(0.0f, 0.0f, 1.0f);
    t.columns[3] = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
    return t;
}

inline MTLSize make_grid_2d(uint32_t w, uint32_t h) {
    return MTLSizeMake(w, h, 1);
}

inline MTLSize make_tg_2d(id<MTLComputePipelineState> pso) {
    NSUInteger tw = std::min<NSUInteger>(pso.threadExecutionWidth, 16);
    NSUInteger th = std::max<NSUInteger>(1, std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup / tw, 16));
    if (tw == 0) tw = 8;
    return MTLSizeMake(tw, th, 1);
}

struct ChunkLayerBlas {
    id<MTLBuffer> faces = nil;
    id<MTLAccelerationStructure> blas = nil;
    bool built = false;

    void reset() {
        faces = nil;
        blas = nil;
        built = false;
    }
};

struct ChunkPtEntry {
    ChunkLayerBlas layers[3]; // 0=opaque, 1=cutout, 2=translucent
    std::vector<PtEmissiveTri> emissives;

    void reset() {
        for (auto& l : layers) l.reset();
        emissives.clear();
    }
};

id<MTLTexture> make_dummy_1x1(id<MTLDevice> device) {
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                    width:1
                                                                                   height:1
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    uint8_t px[4] = {128, 128, 255, 255};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
    return tex;
}

id<MTLTexture> make_private_tex(
    id<MTLDevice> device,
    MTLPixelFormat fmt,
    uint32_t w,
    uint32_t h,
    MTLTextureUsage extra_usage)
{
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:w
                                                                                   height:h
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | extra_usage;
    return [device newTextureWithDescriptor:desc];
}

} // namespace

struct PendingBlasBuild {
    id<MTLAccelerationStructure> blas = nil;
    MTLPrimitiveAccelerationStructureDescriptor* desc = nil;
    size_t scratch_size = 0;
};

struct StageMetalPtContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLResidencySet> residency_set API_AVAILABLE(macos(15.0)) = nil;
    bool use_residency_set = false;

    id<MTLComputePipelineState> pso_pathtrace = nil;
    id<MTLComputePipelineState> pso_accum = nil;
    id<MTLComputePipelineState> pso_copy_accum = nil;
    id<MTLComputePipelineState> pso_bloom_thresh_buf = nil;
    id<MTLComputePipelineState> pso_bloom_thresh_tex = nil;
    id<MTLComputePipelineState> pso_bloom_blur = nil;
    id<MTLComputePipelineState> pso_comp_buf = nil;
    id<MTLComputePipelineState> pso_comp_tex = nil;

    // Scene chunks
    std::map<std::pair<int32_t, int32_t>, ChunkPtEntry> chunks;
    id<MTLBuffer> instance_desc_buf = nil;
    id<MTLBuffer> instance_data_buf = nil;
    id<MTLAccelerationStructure> tlas = nil;
    id<MTLBuffer> tlas_scratch = nil;
    id<MTLBuffer> blas_scratch = nil;
    std::vector<id<MTLResource>> resident_resources;
    std::vector<PtInstanceData> static_instance_data;
    std::vector<MTLAccelerationStructureInstanceDescriptor> static_instance_descs;
    std::vector<id<MTLAccelerationStructure>> blas_table;
    std::vector<PendingBlasBuild> pending_builds;
    bool chunks_dirty = true;
    bool ias_dirty = false;
    bool ent_dirty = false;
    bool had_ent_in_ias = false;
    bool residency_dirty = false;

    // Dynamic entity BLAS & skins
    id<MTLBuffer> ent_verts = nil;
    id<MTLBuffer> ent_inds = nil;
    id<MTLAccelerationStructure> ent_blas = nil;
    id<MTLBuffer> ent_blas_scratch = nil;
    uint32_t ent_vcount = 0;
    uint32_t ent_icount = 0;
    id<MTLBuffer> ent_skins = nil;
    uint32_t ent_skin_count = 0;

    // Emissives + power CDF
    id<MTLBuffer> emissives_buf = nil;
    id<MTLBuffer> emissive_cdf_buf = nil;
    uint32_t emissive_count = 0;
    float emissive_total_power = 0.0f;
    bool emissives_dirty = false;

    // Texture atlas (albedo in shared buffer for crisp nearest-neighbor fetch; LabPBR maps as textures)
    id<MTLBuffer> atlas_buf = nil;
    id<MTLTexture> atlas_normal_tex = nil;
    id<MTLTexture> atlas_specular_tex = nil;
    id<MTLTexture> dummy_tex = nil;
    bool has_normal_atlas = false;
    bool has_specular_atlas = false;
    uint32_t atlas_w = 0;
    uint32_t atlas_h = 0;
    float tile_size = 16.0f;
    float tile_stride = 16.0f;
    uint32_t atlas_cols = 1;

    // Working targets
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    uint32_t bloom_w = 0;
    uint32_t bloom_h = 0;
    id<MTLBuffer> beauty_buf = nil;
    id<MTLBuffer> accum_buf = nil;
    id<MTLBuffer> accum_var_buf = nil;
    id<MTLBuffer> bloom_a = nil;
    id<MTLBuffer> bloom_b = nil;
    id<MTLBuffer> out_half_buf = nil;
    id<MTLBuffer> params_buf = nil;
    uint32_t accum_samples = 0;

    // MetalFX Temporal Denoised Scaler (macOS 26+)
    bool mfx_supported = false;
    id mfx_scaler = nil; // id<MTLFXTemporalDenoisedScaler>
    uint32_t mfx_render_w = 0;
    uint32_t mfx_render_h = 0;
    uint32_t mfx_out_w = 0;
    uint32_t mfx_out_h = 0;
    id<MTLTexture> mfx_color_tex = nil;
    id<MTLTexture> mfx_diffuse_albedo_tex = nil;
    id<MTLTexture> mfx_specular_albedo_tex = nil;
    id<MTLTexture> mfx_normal_tex = nil;
    id<MTLTexture> mfx_roughness_tex = nil;
    id<MTLTexture> mfx_depth_tex = nil;
    id<MTLTexture> mfx_motion_tex = nil;
    id<MTLTexture> mfx_output_tex = nil;
    bool has_prev_frame = false;
    bool has_prev_denoised = false;

    float last_ias_ms = 0.0f;
    float last_trace_ms = 0.0f;
    float last_denoise_ms = 0.0f;

    id<MTLComputePipelineState> make_pso(const char* name, char* err_buf, size_t err_cap) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            write_err(err_buf, err_cap, std::string("missing MSL function: ") + name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = std::string("failed to create PSO for ") + name;
            if (err) msg += std::string(": ") + [[err localizedDescription] UTF8String];
            write_err(err_buf, err_cap, msg);
            return nil;
        }
        return pso;
    }

    bool ensure_scratch(__strong id<MTLBuffer>& buf, size_t needed) {
        if (needed == 0) return true;
        if (buf && buf.length >= needed) return true;
        size_t alloc = std::max<size_t>(needed, buf ? buf.length * 2 : 1024 * 1024);
        buf = [device newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
        return buf != nil;
    }

    int32_t flush_pending_builds(char* err_buf, size_t err_cap) {
        if (pending_builds.empty()) return 0;
        size_t total_scratch = 0;
        std::vector<size_t> offsets(pending_builds.size());
        for (size_t i = 0; i < pending_builds.size(); ++i) {
            total_scratch = (total_scratch + 255u) & ~size_t(255u);
            offsets[i] = total_scratch;
            total_scratch += pending_builds[i].scratch_size;
        }
        if (!ensure_scratch(blas_scratch, std::max<size_t>(total_scratch, 256))) {
            pending_builds.clear();
            write_err(err_buf, err_cap, "failed to allocate batched BLAS scratch buffer");
            return -1;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            for (size_t i = 0; i < pending_builds.size(); ++i) {
                [enc buildAccelerationStructure:pending_builds[i].blas
                                     descriptor:pending_builds[i].desc
                                  scratchBuffer:blas_scratch
                            scratchBufferOffset:offsets[i]];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            pending_builds.clear();
            if (cb.status == MTLCommandBufferStatusError) {
                std::string msg = "batched BLAS build failed";
                if (cb.error) msg += std::string(": ") + [[cb.error localizedDescription] UTF8String];
                write_err(err_buf, err_cap, msg);
                return -1;
            }
        }
        return 0;
    }

    void free_mfx() {
        mfx_scaler = nil;
        mfx_render_w = 0;
        mfx_render_h = 0;
        mfx_out_w = 0;
        mfx_out_h = 0;
        mfx_color_tex = nil;
        mfx_diffuse_albedo_tex = nil;
        mfx_specular_albedo_tex = nil;
        mfx_normal_tex = nil;
        mfx_roughness_tex = nil;
        mfx_depth_tex = nil;
        mfx_motion_tex = nil;
        mfx_output_tex = nil;
        has_prev_frame = false;
        has_prev_denoised = false;
    }

    void rebuild_residency() {
        resident_resources.clear();
        for (auto& kv : chunks) {
            for (int i = 0; i < 3; ++i) {
                auto& l = kv.second.layers[i];
                if (!l.built) continue;
                if (l.faces) resident_resources.push_back(l.faces);
                if (l.blas) resident_resources.push_back(l.blas);
            }
        }
        if (ent_blas && ent_verts && ent_inds) {
            resident_resources.push_back(ent_verts);
            resident_resources.push_back(ent_inds);
            resident_resources.push_back(ent_blas);
        }
        if (use_residency_set) {
            if (@available(macOS 15.0, *)) {
                [residency_set removeAllAllocations];
                if (!resident_resources.empty()) {
                    [residency_set addAllocations:(id<MTLAllocation> const*)resident_resources.data()
                                            count:resident_resources.size()];
                }
                [residency_set commit];
            }
        }
        residency_dirty = false;
    }
};

namespace {

int32_t build_layer_blas(
    StageMetalPtContext* ctx,
    const PtFaceMeshView& mesh,
    bool is_opaque,
    ChunkLayerBlas& out,
    char* err_buf,
    size_t err_cap)
{
    out.reset();
    if (mesh.face_count == 0) return 0;

    // MTLResourceStorageModeShared -> zero-copy unified memory on Apple Silicon.
    id<MTLBuffer> faces = [ctx->device newBufferWithBytes:mesh.faces
                                                   length:mesh.face_count * sizeof(PtFace)
                                                  options:MTLResourceStorageModeShared];
    // Only the pending build keeps these two alive.
    id<MTLBuffer> vb = [ctx->device newBufferWithBytes:mesh.positions
                                                length:mesh.face_count * 4 * sizeof(mesh.positions[0])
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> ib = [ctx->device newBufferWithBytes:mesh.indices
                                                length:mesh.face_count * 6 * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    if (!faces || !vb || !ib) {
        write_err(err_buf, err_cap, "failed to allocate shared chunk buffers");
        return -1;
    }

    MTLAccelerationStructureTriangleGeometryDescriptor* geo =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geo.vertexBuffer = vb;
    geo.vertexStride = sizeof(mesh.positions[0]);
    geo.vertexFormat = MTLAttributeFormatFloat3;
    geo.indexBuffer = ib;
    geo.indexType = MTLIndexTypeUInt32;
    geo.triangleCount = mesh.face_count * 2;
    geo.opaque = is_opaque ? YES : NO;
    geo.allowDuplicateIntersectionFunctionInvocation = NO;

    MTLPrimitiveAccelerationStructureDescriptor* desc =
        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors = @[geo];
    desc.usage = MTLAccelerationStructureUsageNone;

    MTLAccelerationStructureSizes sizes = [ctx->device accelerationStructureSizesWithDescriptor:desc];
    id<MTLAccelerationStructure> blas =
        [ctx->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    if (!blas) {
        write_err(err_buf, err_cap, "failed to allocate chunk BLAS");
        return -1;
    }

    PendingBlasBuild pb{};
    pb.blas = blas;
    pb.desc = desc;
    pb.scratch_size = sizes.buildScratchBufferSize;
    ctx->pending_builds.push_back(std::move(pb));
    if (ctx->pending_builds.size() >= 64) {
        if (ctx->flush_pending_builds(err_buf, err_cap) != 0) return -1;
    }

    out.faces = faces;
    out.blas = blas;
    out.built = true;
    return 0;
}

int32_t ensure_targets_and_mfx(
    StageMetalPtContext* ctx,
    const StageMetalPtConfig* cfg,
    char* err_buf,
    size_t err_cap)
{
    const uint32_t ow = std::max<uint32_t>(1u, cfg->out_width);
    const uint32_t oh = std::max<uint32_t>(1u, cfg->out_height);
    const bool want_upscale = (cfg->upscale_2x != 0u) && (cfg->denoise != 0u) && ctx->mfx_supported && ow >= 64u && oh >= 64u;
    const uint32_t rw = want_upscale ? std::max<uint32_t>(1u, (ow + 1u) / 2u) : ow;
    const uint32_t rh = want_upscale ? std::max<uint32_t>(1u, (oh + 1u) / 2u) : oh;
    const uint32_t bw = std::max<uint32_t>(1u, (ow + 1u) / 2u);
    const uint32_t bh = std::max<uint32_t>(1u, (oh + 1u) / 2u);

    const bool dims_changed = (rw != ctx->render_w || rh != ctx->render_h || ow != ctx->out_w || oh != ctx->out_h);
    if (dims_changed) {
        const size_t r_px = size_t(rw) * size_t(rh);
        const size_t o_px = size_t(ow) * size_t(oh);
        const size_t b_px = size_t(bw) * size_t(bh);

        ctx->beauty_buf = [ctx->device newBufferWithLength:r_px * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
        ctx->accum_buf = [ctx->device newBufferWithLength:r_px * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
        ctx->accum_var_buf = [ctx->device newBufferWithLength:r_px * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
        ctx->bloom_a = [ctx->device newBufferWithLength:b_px * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
        ctx->bloom_b = [ctx->device newBufferWithLength:b_px * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
        // Shared output buffer: zero-copy readback on unified memory.
        ctx->out_half_buf = [ctx->device newBufferWithLength:o_px * sizeof(uint16_t) * 4 options:MTLResourceStorageModeShared];

        ctx->render_w = rw;
        ctx->render_h = rh;
        ctx->out_w = ow;
        ctx->out_h = oh;
        ctx->bloom_w = bw;
        ctx->bloom_h = bh;
        ctx->accum_samples = 0;
        ctx->has_prev_frame = false;
        ctx->has_prev_denoised = false;
    }

    if (!ctx->params_buf) {
        ctx->params_buf = [ctx->device newBufferWithLength:sizeof(PtLaunchParams)
                                                   options:MTLResourceStorageModeShared];
    }

    if (cfg->denoise != 0u && ctx->mfx_supported) {
        const bool mfx_changed = (ctx->mfx_scaler == nil ||
                                  ctx->mfx_render_w != rw || ctx->mfx_render_h != rh ||
                                  ctx->mfx_out_w != ow || ctx->mfx_out_h != oh);
        if (mfx_changed) {
            ctx->free_mfx();
            if (@available(macOS 26.0, *)) {
                MTLFXTemporalDenoisedScalerDescriptor* desc =
                    [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
                desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
                desc.depthTextureFormat = MTLPixelFormatR32Float;
                desc.motionTextureFormat = MTLPixelFormatRG16Float;
                desc.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
                desc.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
                desc.normalTextureFormat = MTLPixelFormatRGBA16Float;
                desc.roughnessTextureFormat = MTLPixelFormatR16Float;
                desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
                desc.inputWidth = rw;
                desc.inputHeight = rh;
                desc.outputWidth = ow;
                desc.outputHeight = oh;
                desc.autoExposureEnabled = YES;
                desc.requiresSynchronousInitialization = YES;
                desc.reactiveMaskTextureEnabled = NO;
                desc.specularHitDistanceTextureEnabled = NO;
                desc.denoiseStrengthMaskTextureEnabled = NO;
                desc.transparencyOverlayTextureEnabled = NO;

                id<MTLFXTemporalDenoisedScaler> scaler =
                    [desc newTemporalDenoisedScalerWithDevice:ctx->device];
                if (scaler) {
                    ctx->mfx_scaler = scaler;
                    ctx->mfx_color_tex = make_private_tex(ctx->device, MTLPixelFormatRGBA16Float, rw, rh, scaler.colorTextureUsage);
                    ctx->mfx_depth_tex = make_private_tex(ctx->device, MTLPixelFormatR32Float, rw, rh, scaler.depthTextureUsage);
                    ctx->mfx_motion_tex = make_private_tex(ctx->device, MTLPixelFormatRG16Float, rw, rh, scaler.motionTextureUsage);
                    ctx->mfx_diffuse_albedo_tex = make_private_tex(ctx->device, MTLPixelFormatRGBA16Float, rw, rh, scaler.diffuseAlbedoTextureUsage);
                    ctx->mfx_specular_albedo_tex = make_private_tex(ctx->device, MTLPixelFormatRGBA16Float, rw, rh, scaler.specularAlbedoTextureUsage);
                    ctx->mfx_normal_tex = make_private_tex(ctx->device, MTLPixelFormatRGBA16Float, rw, rh, scaler.normalTextureUsage);
                    ctx->mfx_roughness_tex = make_private_tex(ctx->device, MTLPixelFormatR16Float, rw, rh, scaler.roughnessTextureUsage);
                    ctx->mfx_output_tex = make_private_tex(ctx->device, MTLPixelFormatRGBA16Float, ow, oh, scaler.outputTextureUsage);
                    ctx->mfx_render_w = rw;
                    ctx->mfx_render_h = rh;
                    ctx->mfx_out_w = ow;
                    ctx->mfx_out_h = oh;
                }
            }
        }
    }

    if (!ctx->beauty_buf || !ctx->accum_buf || !ctx->accum_var_buf || !ctx->out_half_buf) {
        write_err(err_buf, err_cap, "failed to allocate Metal path tracer render targets");
        return -1;
    }
    return 0;
}

} // namespace

extern "C" StageMetalPtContext* metal_pt_create(
    const uint8_t* metallib_bytes,
    size_t metallib_len,
    char* err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        if (!metallib_bytes || metallib_len == 0) {
            write_err(err_buf, err_cap, "empty metallib bytes");
            return nullptr;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            write_err(err_buf, err_cap, "no Metal GPU device available");
            return nullptr;
        }
        if (!device.supportsRaytracing) {
            write_err(err_buf, err_cap, "Metal device does not support hardware ray tracing");
            return nullptr;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            write_err(err_buf, err_cap, "failed to create Metal command queue");
            return nullptr;
        }

        dispatch_data_t data = dispatch_data_create(
            metallib_bytes,
            metallib_len,
            dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NSError* lib_err = nil;
        id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
        if (!lib) {
            std::string msg = "failed to load Metal path tracer library";
            if (lib_err) msg += std::string(": ") + [[lib_err localizedDescription] UTF8String];
            write_err(err_buf, err_cap, msg);
            return nullptr;
        }

        auto* ctx = new StageMetalPtContext();
        ctx->device = device;
        ctx->queue = queue;
        ctx->library = lib;
        ctx->dummy_tex = make_dummy_1x1(device);
        ctx->atlas_normal_tex = ctx->dummy_tex;
        ctx->atlas_specular_tex = ctx->dummy_tex;

        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.label = @"stage_metal_pt_residency";
            rdesc.initialCapacity = 1024;
            NSError* rerr = nil;
            id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rdesc error:&rerr];
            if (rset) {
                [queue addResidencySet:rset];
                ctx->residency_set = rset;
                ctx->use_residency_set = true;
            }
        }

        if (@available(macOS 26.0, *)) {
            ctx->mfx_supported = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:device];
        } else {
            ctx->mfx_supported = false;
        }

        ctx->pso_pathtrace = ctx->make_pso("stage_pathtrace_kernel", err_buf, err_cap);
        ctx->pso_accum = ctx->make_pso("stage_accum_blend_kernel", err_buf, err_cap);
        ctx->pso_copy_accum = ctx->make_pso("stage_copy_accum_to_mfx_kernel", err_buf, err_cap);
        ctx->pso_bloom_thresh_buf = ctx->make_pso("stage_bloom_threshold_buf_kernel", err_buf, err_cap);
        ctx->pso_bloom_thresh_tex = ctx->make_pso("stage_bloom_threshold_tex_kernel", err_buf, err_cap);
        ctx->pso_bloom_blur = ctx->make_pso("stage_bloom_blur_1d_kernel", err_buf, err_cap);
        ctx->pso_comp_buf = ctx->make_pso("stage_composite_buf_to_half4_kernel", err_buf, err_cap);
        ctx->pso_comp_tex = ctx->make_pso("stage_composite_tex_to_half4_kernel", err_buf, err_cap);

        if (!ctx->pso_pathtrace || !ctx->pso_accum || !ctx->pso_copy_accum ||
            !ctx->pso_bloom_thresh_buf || !ctx->pso_bloom_thresh_tex ||
            !ctx->pso_bloom_blur || !ctx->pso_comp_buf || !ctx->pso_comp_tex) {
            metal_pt_destroy(ctx);
            return nullptr;
        }
        return ctx;
    }
}

extern "C" void metal_pt_destroy(StageMetalPtContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->use_residency_set) {
            if (@available(macOS 15.0, *)) {
                if (ctx->residency_set && ctx->queue) {
                    [ctx->queue removeResidencySet:ctx->residency_set];
                }
                ctx->residency_set = nil;
            }
        }
        delete ctx;
    }
}

extern "C" int32_t metal_pt_has_mfx_denoiser(const StageMetalPtContext* ctx) {
    return (ctx && ctx->mfx_supported) ? 1 : 0;
}

extern "C" int32_t metal_pt_device_name(
    const StageMetalPtContext* ctx,
    char* out_buf,
    size_t out_cap)
{
    if (!ctx || !out_buf || out_cap == 0) return -1;
    const char* name = ctx->device.name.UTF8String;
    if (!name) name = "Apple GPU";
    size_t n = std::min(out_cap - 1, std::strlen(name));
    std::memcpy(out_buf, name, n);
    out_buf[n] = '\0';
    return 0;
}

extern "C" int32_t metal_pt_upload_atlas(
    StageMetalPtContext* ctx,
    const uint8_t* albedo_rgba,
    const uint8_t* normal_rgba,
    const uint8_t* specular_rgba,
    uint32_t width,
    uint32_t height,
    float tile_size,
    float tile_stride,
    uint32_t cols,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx || !albedo_rgba || width == 0 || height == 0) {
        write_err(err_buf, err_cap, "invalid atlas arguments");
        return -1;
    }
    @autoreleasepool {
        const size_t bytes = size_t(width) * size_t(height) * 4u;
        ctx->atlas_buf = [ctx->device newBufferWithBytes:albedo_rgba
                                                 length:bytes
                                                options:MTLResourceStorageModeShared];
        if (!ctx->atlas_buf) {
            write_err(err_buf, err_cap, "failed to allocate atlas buffer");
            return -1;
        }

        auto upload_map = [&](const uint8_t* src) -> id<MTLTexture> {
            MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                            width:width
                                                                                           height:height
                                                                                        mipmapped:NO];
            desc.storageMode = MTLStorageModeShared;
            desc.usage = MTLTextureUsageShaderRead;
            id<MTLTexture> tex = [ctx->device newTextureWithDescriptor:desc];
            if (tex) {
                [tex replaceRegion:MTLRegionMake2D(0, 0, width, height)
                       mipmapLevel:0
                         withBytes:src
                       bytesPerRow:width * 4u];
            }
            return tex;
        };

        if (normal_rgba) {
            ctx->atlas_normal_tex = upload_map(normal_rgba);
            ctx->has_normal_atlas = (ctx->atlas_normal_tex != nil);
        } else {
            ctx->atlas_normal_tex = ctx->dummy_tex;
            ctx->has_normal_atlas = false;
        }

        if (specular_rgba) {
            ctx->atlas_specular_tex = upload_map(specular_rgba);
            ctx->has_specular_atlas = (ctx->atlas_specular_tex != nil);
        } else {
            ctx->atlas_specular_tex = ctx->dummy_tex;
            ctx->has_specular_atlas = false;
        }

        ctx->atlas_w = width;
        ctx->atlas_h = height;
        ctx->tile_size = tile_size;
        ctx->tile_stride = tile_stride;
        ctx->atlas_cols = std::max<uint32_t>(1u, cols);
        return 0;
    }
}

extern "C" int32_t metal_pt_upload_entities(
    StageMetalPtContext* ctx,
    const void* verts,
    uint32_t vcount,
    const uint32_t* inds,
    uint32_t icount,
    const uint8_t* skin_atlas_rgba,
    uint32_t skin_count,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx) return -1;
    @autoreleasepool {
        if (skin_atlas_rgba && skin_count > 0) {
            const size_t sbytes = size_t(skin_count) * 64u * 64u * 4u;
            ctx->ent_skins = [ctx->device newBufferWithBytes:skin_atlas_rgba
                                                      length:sbytes
                                                     options:MTLResourceStorageModeShared];
            ctx->ent_skin_count = skin_count;
        }

        if (!verts || !inds || vcount == 0 || icount < 3) {
            metal_pt_clear_entities(ctx);
            return 0;
        }

        const size_t vbytes = size_t(vcount) * sizeof(PtEntityVertex);
        const size_t ibytes = size_t(icount) * sizeof(uint32_t);
        ctx->ent_verts = [ctx->device newBufferWithBytes:verts
                                                  length:vbytes
                                                 options:MTLResourceStorageModeShared];
        ctx->ent_inds = [ctx->device newBufferWithBytes:inds
                                                 length:ibytes
                                                options:MTLResourceStorageModeShared];

        MTLAccelerationStructureTriangleGeometryDescriptor* geo =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geo.vertexBuffer = ctx->ent_verts;
        geo.vertexStride = sizeof(PtEntityVertex);
        geo.vertexFormat = MTLAttributeFormatFloat3;
        geo.indexBuffer = ctx->ent_inds;
        geo.indexType = MTLIndexTypeUInt32;
        geo.triangleCount = icount / 3u;
        geo.opaque = NO;

        MTLPrimitiveAccelerationStructureDescriptor* desc =
            [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = @[geo];
        desc.usage = MTLAccelerationStructureUsagePreferFastBuild;

        MTLAccelerationStructureSizes sizes = [ctx->device accelerationStructureSizesWithDescriptor:desc];
        ctx->ent_blas = [ctx->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (!ctx->ent_blas || !ctx->ensure_scratch(ctx->ent_blas_scratch, sizes.buildScratchBufferSize)) {
            write_err(err_buf, err_cap, "failed to allocate entity BLAS");
            return -1;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
        [enc buildAccelerationStructure:ctx->ent_blas
                             descriptor:desc
                          scratchBuffer:ctx->ent_blas_scratch
                    scratchBufferOffset:0];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            write_err(err_buf, err_cap, "entity BLAS build failed");
            return -1;
        }

        ctx->ent_vcount = vcount;
        ctx->ent_icount = icount;
        ctx->ent_dirty = true;
        ctx->ias_dirty = true;
        ctx->residency_dirty = true;
        return 0;
    }
}

extern "C" void metal_pt_clear_entities(StageMetalPtContext* ctx) {
    if (!ctx) return;
    if (ctx->ent_blas) {
        ctx->ent_blas = nil;
        ctx->ent_verts = nil;
        ctx->ent_inds = nil;
        ctx->ent_vcount = 0;
        ctx->ent_icount = 0;
        ctx->ent_dirty = true;
        ctx->ias_dirty = true;
        ctx->residency_dirty = true;
    }
}

extern "C" int32_t metal_pt_upsert_chunk(
    StageMetalPtContext* ctx,
    int32_t cx,
    int32_t cz,
    const PtFaceMeshView* layers, // opaque, cutout, translucent
    char* err_buf,
    size_t err_cap)
{
    if (!ctx) return -1;
    @autoreleasepool {
        // Flush before replacing an existing chunk so pending builds never reference freed buffers.
        if (ctx->chunks.find({cx, cz}) != ctx->chunks.end()) {
            if (ctx->flush_pending_builds(err_buf, err_cap) != 0) return -1;
        }
        auto& entry = ctx->chunks[{cx, cz}];
        entry.reset();

        if (build_layer_blas(ctx, layers[0], true,  entry.layers[0], err_buf, err_cap) != 0 ||
            build_layer_blas(ctx, layers[1], false, entry.layers[1], err_buf, err_cap) != 0 ||
            build_layer_blas(ctx, layers[2], false, entry.layers[2], err_buf, err_cap) != 0) {
            metal_pt_remove_chunk(ctx, cx, cz);
            return -1;
        }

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
        ctx->residency_dirty = true;
        return 0;
    }
}

extern "C" void metal_pt_remove_chunk(StageMetalPtContext* ctx, int32_t cx, int32_t cz) {
    if (!ctx) return;
    auto it = ctx->chunks.find({cx, cz});
    if (it != ctx->chunks.end()) {
        ctx->flush_pending_builds(nullptr, 0);
        ctx->chunks.erase(it);
        ctx->chunks_dirty = true;
        ctx->ias_dirty = true;
        ctx->emissives_dirty = true;
        ctx->residency_dirty = true;
        ctx->accum_samples = 0;
    }
}

extern "C" int32_t metal_pt_memory(
    StageMetalPtContext* ctx,
    uint64_t* out_geometry,
    uint64_t* out_free)
{
    if (!ctx || !out_geometry || !out_free) return -1;
    uint64_t geometry = 0;
    for (const auto& kv : ctx->chunks) {
        for (const auto& layer : kv.second.layers) {
            if (layer.faces) geometry += layer.faces.length;
            if (layer.blas) geometry += layer.blas.size;
        }
    }
    const uint64_t limit = ctx->device.recommendedMaxWorkingSetSize;
    const uint64_t used = ctx->device.currentAllocatedSize;
    *out_geometry = geometry;
    *out_free = limit > used ? limit - used : 0;
    return 0;
}

extern "C" void metal_pt_clear_chunks(StageMetalPtContext* ctx) {
    if (!ctx) return;
    ctx->pending_builds.clear();
    ctx->chunks.clear();
    ctx->static_instance_data.clear();
    ctx->static_instance_descs.clear();
    ctx->blas_table.clear();
    ctx->tlas = nil;
    ctx->instance_desc_buf = nil;
    ctx->instance_data_buf = nil;
    ctx->emissives_buf = nil;
    ctx->emissive_cdf_buf = nil;
    ctx->emissive_count = 0;
    ctx->emissive_total_power = 0.0f;
    ctx->chunks_dirty = true;
    ctx->ias_dirty = (ctx->ent_blas != nil && ctx->ent_icount >= 3);
    ctx->emissives_dirty = false;
    ctx->had_ent_in_ias = false;
    ctx->has_prev_frame = false;
    ctx->has_prev_denoised = false;
    ctx->residency_dirty = true;
    ctx->accum_samples = 0;
}

extern "C" int32_t metal_pt_build_ias(
    StageMetalPtContext* ctx,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx) return -1;
    @autoreleasepool {
        if (ctx->flush_pending_builds(err_buf, err_cap) != 0) return -1;
        const auto t0 = std::chrono::steady_clock::now();
        const bool has_ent = (ctx->ent_blas != nil && ctx->ent_icount >= 3);

        if (!ctx->chunks_dirty && ctx->ent_dirty && !has_ent && !ctx->had_ent_in_ias && ctx->tlas != nil) {
            ctx->ent_dirty = false;
            ctx->ias_dirty = false;
            ctx->last_ias_ms = 0.0f;
            return 0;
        }

        if (ctx->chunks_dirty) {
            ctx->static_instance_data.clear();
            ctx->static_instance_descs.clear();
            ctx->blas_table.clear();
            uint32_t idx = 0;
            for (auto& kv : ctx->chunks) {
                for (uint32_t layer = 0; layer < 3; ++layer) {
                    const ChunkLayerBlas& l = kv.second.layers[layer];
                    if (!l.built || !l.blas) continue;

                    MTLAccelerationStructureInstanceDescriptor inst{};
                    inst.transformationMatrix = identity_4x3();
                    inst.options = (layer == 0)
                        ? MTLAccelerationStructureInstanceOptionOpaque
                        : MTLAccelerationStructureInstanceOptionNonOpaque;
                    inst.mask = 0xff;
                    inst.intersectionFunctionTableOffset = 0;
                    inst.accelerationStructureIndex = idx;
                    ctx->static_instance_descs.push_back(inst);

                    PtInstanceData data{};
                    data.geometry_addr = [l.faces gpuAddress];
                    data.indices_addr = 0;
                    data.layer = layer;
                    data.pad = 0;
                    ctx->static_instance_data.push_back(data);

                    ctx->blas_table.push_back(l.blas);
                    ++idx;
                }
            }
            ctx->chunks_dirty = false;
        }

        const size_t total_inst = ctx->static_instance_descs.size() + (has_ent ? 1u : 0u);
        ctx->tlas = nil;

        if (total_inst > 0) {
            std::vector<MTLAccelerationStructureInstanceDescriptor> all_descs = ctx->static_instance_descs;
            std::vector<PtInstanceData> all_data = ctx->static_instance_data;
            NSMutableArray<id<MTLAccelerationStructure>>* inst_array =
                [NSMutableArray arrayWithCapacity:total_inst];
            for (id<MTLAccelerationStructure> b : ctx->blas_table) {
                [inst_array addObject:b];
            }

            if (has_ent) {
                MTLAccelerationStructureInstanceDescriptor ent_inst{};
                ent_inst.transformationMatrix = identity_4x3();
                ent_inst.options = MTLAccelerationStructureInstanceOptionNonOpaque;
                ent_inst.mask = 0xff;
                ent_inst.intersectionFunctionTableOffset = 0;
                ent_inst.accelerationStructureIndex = uint32_t(all_descs.size());
                all_descs.push_back(ent_inst);

                PtInstanceData data{};
                data.geometry_addr = [ctx->ent_verts gpuAddress];
                data.indices_addr = [ctx->ent_inds gpuAddress];
                data.layer = 3;
                data.pad = 0;
                all_data.push_back(data);
                [inst_array addObject:ctx->ent_blas];
            }

            ctx->instance_desc_buf = [ctx->device newBufferWithBytes:all_descs.data()
                                                              length:all_descs.size() * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                             options:MTLResourceStorageModeShared];
            ctx->instance_data_buf = [ctx->device newBufferWithBytes:all_data.data()
                                                              length:all_data.size() * sizeof(PtInstanceData)
                                                             options:MTLResourceStorageModeShared];

            MTLInstanceAccelerationStructureDescriptor* tdesc =
                [MTLInstanceAccelerationStructureDescriptor descriptor];
            tdesc.instancedAccelerationStructures = inst_array;
            tdesc.instanceCount = total_inst;
            tdesc.instanceDescriptorBuffer = ctx->instance_desc_buf;
            tdesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
            tdesc.usage = MTLAccelerationStructureUsageNone;

            MTLAccelerationStructureSizes sizes = [ctx->device accelerationStructureSizesWithDescriptor:tdesc];
            ctx->tlas = [ctx->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (!ctx->tlas || !ctx->ensure_scratch(ctx->tlas_scratch, sizes.buildScratchBufferSize)) {
                write_err(err_buf, err_cap, "failed to allocate TLAS");
                return -1;
            }

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            [enc buildAccelerationStructure:ctx->tlas
                                 descriptor:tdesc
                              scratchBuffer:ctx->tlas_scratch
                        scratchBufferOffset:0];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                std::string msg = "TLAS build failed";
                if (cb.error) msg += std::string(": ") + [[cb.error localizedDescription] UTF8String];
                write_err(err_buf, err_cap, msg);
                return -1;
            }
        }

        ctx->had_ent_in_ias = has_ent;
        ctx->ent_dirty = false;

        if (ctx->emissives_dirty) {
            std::vector<PtEmissiveTri> all_em;
            for (auto& kv : ctx->chunks) {
                all_em.insert(all_em.end(), kv.second.emissives.begin(), kv.second.emissives.end());
            }
            ctx->emissives_buf = nil;
            ctx->emissive_cdf_buf = nil;
            ctx->emissive_count = uint32_t(all_em.size());
            ctx->emissive_total_power = 0.0f;
            if (!all_em.empty()) {
                std::vector<float> cdf(all_em.size());
                double running = 0.0;
                for (size_t i = 0; i < all_em.size(); ++i) {
                    running += double(all_em[i].power);
                    cdf[i] = float(running);
                }
                ctx->emissive_total_power = float(std::max(running, 1e-6));
                ctx->emissives_buf = [ctx->device newBufferWithBytes:all_em.data()
                                                              length:all_em.size() * sizeof(PtEmissiveTri)
                                                             options:MTLResourceStorageModeShared];
                ctx->emissive_cdf_buf = [ctx->device newBufferWithBytes:cdf.data()
                                                                 length:cdf.size() * sizeof(float)
                                                                options:MTLResourceStorageModeShared];
            }
            ctx->emissives_dirty = false;
        }

        if (ctx->residency_dirty) {
            ctx->rebuild_residency();
        }

        ctx->ias_dirty = false;
        const auto t1 = std::chrono::steady_clock::now();
        ctx->last_ias_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        return 0;
    }
}

extern "C" int32_t metal_pt_render(
    StageMetalPtContext* ctx,
    const StageMetalPtFrameParams* frame,
    const StageMetalPtConfig* cfg,
    uint16_t* out_rgba16f,
    size_t out_rgba16f_len,
    StageMetalPtStats* out_stats,
    char* err_buf,
    size_t err_cap)
{
    if (!ctx || !frame || !cfg) {
        write_err(err_buf, err_cap, "null arg in metal_pt_render");
        return -1;
    }
    const bool do_readback = (out_rgba16f != nullptr);
    const size_t expected_u16 = size_t(cfg->out_width) * size_t(cfg->out_height) * 4u;
    if (do_readback && out_rgba16f_len < expected_u16) {
        write_err(err_buf, err_cap, "output buffer too small");
        return -1;
    }
    if (ctx->ias_dirty) {
        if (metal_pt_build_ias(ctx, err_buf, err_cap) != 0) return -1;
    }
    if (!ctx->tlas) {
        write_err(err_buf, err_cap, "no geometry in Metal path tracer scene");
        return -1;
    }
    if (ensure_targets_and_mfx(ctx, cfg, err_buf, err_cap) != 0) return -1;

    @autoreleasepool {
        const auto t_cpu_start = std::chrono::steady_clock::now();
        const bool use_mfx = (cfg->denoise != 0u && ctx->mfx_scaler != nil);

        PtLaunchParams lp{};
        lp.has_normal_atlas = ctx->has_normal_atlas ? 1u : 0u;
        lp.has_specular_atlas = ctx->has_specular_atlas ? 1u : 0u;
        lp.atlas_width = ctx->atlas_w;
        lp.atlas_height = ctx->atlas_h;
        lp.tile_size = ctx->tile_size;
        lp.tile_stride = ctx->tile_stride;
        lp.atlas_cols = ctx->atlas_cols;
        lp.entity_skin_count = ctx->ent_skin_count;
        lp.emissive_count = ctx->emissive_count;
        lp.emissive_total_power = ctx->emissive_total_power;
        std::memcpy(lp.view_proj, frame->view_proj, sizeof(lp.view_proj));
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
        lp.volumetric_fog_steps = std::min<uint32_t>(frame->volumetric_fog_steps, 16u);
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
        lp.spp = std::max<uint32_t>(1u, cfg->spp);
        lp.max_bounces = std::max<uint32_t>(1u, cfg->max_bounces);
        lp.frame_index = cfg->frame_index;
        lp.reset_history = (cfg->reset_history || !ctx->has_prev_frame) ? 1u : 0u;
        lp.write_mfx_guides = use_mfx ? 1u : 0u;
        std::memcpy(ctx->params_buf.contents, &lp, sizeof(lp));

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];

        // 1. Path trace pass
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->pso_pathtrace];
            [enc setAccelerationStructure:ctx->tlas atBufferIndex:0];
            [enc setBuffer:ctx->instance_data_buf offset:0 atIndex:1];
            [enc setBuffer:ctx->params_buf offset:0 atIndex:2];
            [enc setBuffer:ctx->atlas_buf offset:0 atIndex:3];
            [enc setBuffer:ctx->ent_skins offset:0 atIndex:4];
            [enc setBuffer:ctx->emissives_buf offset:0 atIndex:5];
            [enc setBuffer:ctx->emissive_cdf_buf offset:0 atIndex:6];
            [enc setBuffer:ctx->beauty_buf offset:0 atIndex:7];
            [enc setBuffer:ctx->accum_var_buf offset:0 atIndex:8];
            [enc setTexture:ctx->atlas_normal_tex atIndex:0];
            [enc setTexture:ctx->atlas_specular_tex atIndex:1];
            if (use_mfx) {
                [enc setTexture:ctx->mfx_color_tex atIndex:2];
                [enc setTexture:ctx->mfx_diffuse_albedo_tex atIndex:3];
                [enc setTexture:ctx->mfx_specular_albedo_tex atIndex:4];
                [enc setTexture:ctx->mfx_normal_tex atIndex:5];
                [enc setTexture:ctx->mfx_roughness_tex atIndex:6];
                [enc setTexture:ctx->mfx_depth_tex atIndex:7];
                [enc setTexture:ctx->mfx_motion_tex atIndex:8];
            } else {
                [enc setTexture:ctx->dummy_tex atIndex:2];
                [enc setTexture:ctx->dummy_tex atIndex:3];
                [enc setTexture:ctx->dummy_tex atIndex:4];
                [enc setTexture:ctx->dummy_tex atIndex:5];
                [enc setTexture:ctx->dummy_tex atIndex:6];
                [enc setTexture:ctx->dummy_tex atIndex:7];
                [enc setTexture:ctx->dummy_tex atIndex:8];
            }
            if (!ctx->use_residency_set && !ctx->resident_resources.empty()) {
                [enc useResources:ctx->resident_resources.data()
                            count:ctx->resident_resources.size()
                            usage:MTLResourceUsageRead];
            }
            [enc dispatchThreads:make_grid_2d(ctx->render_w, ctx->render_h)
                threadsPerThreadgroup:make_tg_2d(ctx->pso_pathtrace)];
            [enc endEncoding];
        }

        if (cfg->reset_history) {
            ctx->accum_samples = 0;
        }

        // 2. Progressive FP32 accumulation pass (optional)
        id<MTLBuffer> final_buf = ctx->beauty_buf;
        if (cfg->accumulate != 0u) {
            PtPostParams pp{};
            pp.src_w = ctx->render_w;
            pp.src_h = ctx->render_h;
            pp.prev_samples = ctx->accum_samples;
            pp.added_samples = lp.spp;
            pp.reset = (ctx->accum_samples == 0u) ? 1u : 0u;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->pso_accum];
            [enc setBuffer:ctx->beauty_buf offset:0 atIndex:0];
            [enc setBuffer:ctx->accum_buf offset:0 atIndex:1];
            [enc setBuffer:ctx->accum_var_buf offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            uint32_t total = ctx->render_w * ctx->render_h;
            NSUInteger tg = std::min<NSUInteger>(ctx->pso_accum.maxTotalThreadsPerThreadgroup, 256);
            [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
            ctx->accum_samples += lp.spp;
            final_buf = ctx->accum_buf;

            if (use_mfx) {
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:ctx->pso_copy_accum];
                [cenc setBuffer:ctx->accum_buf offset:0 atIndex:0];
                [cenc setBytes:&pp length:sizeof(pp) atIndex:1];
                [cenc setTexture:ctx->mfx_color_tex atIndex:0];
                [cenc dispatchThreads:make_grid_2d(ctx->render_w, ctx->render_h)
                    threadsPerThreadgroup:make_tg_2d(ctx->pso_copy_accum)];
                [cenc endEncoding];
            }
        } else {
            ctx->accum_samples = 0;
        }

        // 3. MetalFX Temporal Denoised Scaler (macOS 26+)
        const auto t_pre_den = std::chrono::steady_clock::now();
        bool denoised_to_tex = false;
        if (use_mfx) {
            if (@available(macOS 26.0, *)) {
                id<MTLFXTemporalDenoisedScaler> scaler = (id<MTLFXTemporalDenoisedScaler>)ctx->mfx_scaler;
                scaler.colorTexture = ctx->mfx_color_tex;
                scaler.depthTexture = ctx->mfx_depth_tex;
                scaler.motionTexture = ctx->mfx_motion_tex;
                scaler.diffuseAlbedoTexture = ctx->mfx_diffuse_albedo_tex;
                scaler.specularAlbedoTexture = ctx->mfx_specular_albedo_tex;
                scaler.normalTexture = ctx->mfx_normal_tex;
                scaler.roughnessTexture = ctx->mfx_roughness_tex;
                scaler.outputTexture = ctx->mfx_output_tex;
                scaler.depthReversed = YES;
                scaler.motionVectorScaleX = 1.0f;
                scaler.motionVectorScaleY = 1.0f;
                scaler.jitterOffsetX = 0.0f;
                scaler.jitterOffsetY = 0.0f;
                scaler.shouldResetHistory = (cfg->reset_history != 0u || cfg->temporal == 0u || !ctx->has_prev_denoised) ? YES : NO;
                scaler.worldToViewMatrix = load_mat4(frame->view_proj);
                scaler.viewToClipMatrix = matrix_identity_float4x4;
                [scaler encodeToCommandBuffer:cb];
                denoised_to_tex = true;
                ctx->has_prev_denoised = (cfg->temporal != 0u);
            }
        } else {
            ctx->has_prev_denoised = false;
        }

        // 4. Optional Bloom + Pack into shared RGBA16F buffer
        const bool do_bloom = do_readback && (frame->bloom_intensity > 1e-4f && ctx->bloom_a && ctx->bloom_b);
        if (do_bloom) {
            PtPostParams bp{};
            bp.src_w = ctx->out_w;
            bp.src_h = ctx->out_h;
            bp.dst_w = ctx->bloom_w;
            bp.dst_h = ctx->bloom_h;
            bp.threshold = frame->bloom_threshold;
            bp.intensity = frame->bloom_intensity;

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (denoised_to_tex) {
                [enc setComputePipelineState:ctx->pso_bloom_thresh_tex];
                [enc setTexture:ctx->mfx_output_tex atIndex:0];
                [enc setBuffer:ctx->bloom_a offset:0 atIndex:0];
                [enc setBytes:&bp length:sizeof(bp) atIndex:1];
                [enc dispatchThreads:make_grid_2d(ctx->bloom_w, ctx->bloom_h)
                    threadsPerThreadgroup:make_tg_2d(ctx->pso_bloom_thresh_tex)];
            } else {
                [enc setComputePipelineState:ctx->pso_bloom_thresh_buf];
                [enc setBuffer:final_buf offset:0 atIndex:0];
                [enc setBuffer:ctx->bloom_a offset:0 atIndex:1];
                [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                [enc dispatchThreads:make_grid_2d(ctx->bloom_w, ctx->bloom_h)
                    threadsPerThreadgroup:make_tg_2d(ctx->pso_bloom_thresh_buf)];
            }

            PtPostParams blur_p{};
            blur_p.src_w = ctx->bloom_w;
            blur_p.src_h = ctx->bloom_h;
            blur_p.dir_x = 1;
            blur_p.dir_y = 0;
            [enc setComputePipelineState:ctx->pso_bloom_blur];
            [enc setBuffer:ctx->bloom_a offset:0 atIndex:0];
            [enc setBuffer:ctx->bloom_b offset:0 atIndex:1];
            [enc setBytes:&blur_p length:sizeof(blur_p) atIndex:2];
            [enc dispatchThreads:make_grid_2d(ctx->bloom_w, ctx->bloom_h)
                threadsPerThreadgroup:make_tg_2d(ctx->pso_bloom_blur)];

            blur_p.dir_x = 0;
            blur_p.dir_y = 1;
            [enc setBuffer:ctx->bloom_b offset:0 atIndex:0];
            [enc setBuffer:ctx->bloom_a offset:0 atIndex:1];
            [enc setBytes:&blur_p length:sizeof(blur_p) atIndex:2];
            [enc dispatchThreads:make_grid_2d(ctx->bloom_w, ctx->bloom_h)
                threadsPerThreadgroup:make_tg_2d(ctx->pso_bloom_blur)];
            [enc endEncoding];
        }

        if (do_readback) {
            PtPostParams cp{};
            cp.src_w = ctx->bloom_w;
            cp.src_h = ctx->bloom_h;
            cp.dst_w = ctx->out_w;
            cp.dst_h = ctx->out_h;
            cp.intensity = do_bloom ? frame->bloom_intensity : 0.0f;

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (denoised_to_tex) {
                [enc setComputePipelineState:ctx->pso_comp_tex];
                [enc setTexture:ctx->mfx_output_tex atIndex:0];
                [enc setBuffer:(do_bloom ? ctx->bloom_a : nil) offset:0 atIndex:0];
                [enc setBuffer:ctx->out_half_buf offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:make_grid_2d(ctx->out_w, ctx->out_h)
                    threadsPerThreadgroup:make_tg_2d(ctx->pso_comp_tex)];
            } else {
                [enc setComputePipelineState:ctx->pso_comp_buf];
                [enc setBuffer:final_buf offset:0 atIndex:0];
                [enc setBuffer:(do_bloom ? ctx->bloom_a : nil) offset:0 atIndex:1];
                [enc setBuffer:ctx->out_half_buf offset:0 atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                [enc dispatchThreads:make_grid_2d(ctx->out_w, ctx->out_h)
                    threadsPerThreadgroup:make_tg_2d(ctx->pso_comp_buf)];
            }
            [enc endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            std::string msg = "Metal path trace command buffer failed";
            if (cb.error) msg += std::string(": ") + [[cb.error localizedDescription] UTF8String];
            write_err(err_buf, err_cap, msg);
            return -1;
        }
        ctx->has_prev_frame = true;

        if (do_readback) {
            std::memcpy(out_rgba16f, ctx->out_half_buf.contents, expected_u16 * sizeof(uint16_t));
        }

        const auto t_cpu_end = std::chrono::steady_clock::now();
        const float wall_ms = std::chrono::duration<float, std::milli>(t_cpu_end - t_cpu_start).count();
        float gpu_ms = wall_ms;
        if (cb.GPUEndTime > cb.GPUStartTime) {
            gpu_ms = float((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
        }
        (void)t_pre_den;
        ctx->last_trace_ms = gpu_ms;
        ctx->last_denoise_ms = denoised_to_tex ? 0.0f : 0.0f;

        if (out_stats) {
            out_stats->ias_ms = ctx->last_ias_ms;
            out_stats->trace_ms = gpu_ms;
            out_stats->denoise_ms = ctx->last_denoise_ms;
            out_stats->total_ms = wall_ms;
            out_stats->render_width = ctx->render_w;
            out_stats->render_height = ctx->render_h;
            out_stats->out_width = ctx->out_w;
            out_stats->out_height = ctx->out_h;
            out_stats->vram_used_bytes = uint64_t(ctx->device.currentAllocatedSize);
        }
        return 0;
    }
}
