// Embree layer of the path tracer: scenes, ray queries and hit lookup on the CPU.
// Sampling, materials, sky and the bounce loop are in stage-render/native/pt/pt_core.h.
// Threads, accumulation and bloom are in src/lib.rs.
#include <embree4/rtcore.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pt/pt_types.h"

struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct uchar4 { uint8_t x, y, z, w; };

inline float2 f2(float x, float y) { return {x, y}; }
inline float3 f3(float x, float y, float z) { return {x, y, z}; }
inline float4 f4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline float3 operator*(float3 a, float3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float3 operator*(float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float3 operator/(float3 a, float s) { return a * (1.0f / s); }
inline float3 operator-(float3 a) { return {-a.x, -a.y, -a.z}; }
inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float3 cross3(float3 a, float3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline int max(int a, int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline uint32_t max(uint32_t a, uint32_t b) { return a > b ? a : b; }
inline uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }
// Like the GPU versions, these return the other value for a NaN.
inline float pt_fminf(float a, float b) { return (a < b || b != b) ? a : b; }
inline float pt_fmaxf(float a, float b) { return (a > b || b != b) ? a : b; }
#define fminf pt_fminf
#define fmaxf pt_fmaxf
inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
inline float3 clamp3(float3 v, float lo, float hi) {
    return {clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}
inline float3 lerp3(float3 a, float3 b, float t) { return a + (b - a) * t; }
inline float3 reflect3(float3 i, float3 n) { return i - n * (2.0f * dot3(i, n)); }

inline int32_t pt_float_as_int(float x) {
    int32_t i;
    std::memcpy(&i, &x, 4);
    return i;
}
inline float pt_int_as_float(int32_t i) {
    float x;
    std::memcpy(&x, &i, 4);
    return x;
}
inline float pt_half(uint16_t h) {
    // Moves the exponent by a multiplication, which also handles subnormal numbers. Faces hold no
    // infinities.
    const float x = pt_int_as_float(int32_t(h & 0x7fffu) << 13) * 5.192296858534828e33f; // 2^112
    return (h & 0x8000u) ? -x : x;
}

struct PtEmissiveTri {
    float v0[3];
    float v1[3];
    float v2[3];
    float emission[3];
    float area;
    float normal[3];
    float power; // area * luminance(emission) for CDF importance sampling
    uint32_t light_source;
};

// Matches FrameFields in src/lib.rs.
struct CpuPtFrame {
    PT_FRAME_FIELDS
};

struct Chunk;

struct PtLaunchParams : CpuPtFrame {
    RTCScene scene;
    const Chunk* const* instances;
    const float4* accum_var;
    const uchar4* atlas_rgba;
    const uchar4* atlas_normal;
    const uchar4* atlas_specular;
    uint32_t has_normal_atlas;
    uint32_t has_specular_atlas;
    uint32_t atlas_width;
    uint32_t atlas_height;
    float tile_size;
    float tile_stride;
    uint32_t atlas_cols;
    const uchar4* entity_skins_rgba;
    uint32_t entity_skin_count;
    const PtEmissiveTri* emissives;
    const float* emissive_cdf;
    uint32_t emissive_count;
    float emissive_total_power;
};

inline float4 pt_fetch_texel(const uchar4* texels, float2 px, const PtLaunchParams& p) {
    const int x = min(max(int(px.x), 0), int(p.atlas_width) - 1);
    const int y = min(max(int(px.y), 0), int(p.atlas_height) - 1);
    const uchar4 c = texels[size_t(y) * p.atlas_width + x];
    const float s = 1.0f / 255.0f;
    return {c.x * s, c.y * s, c.z * s, c.w * s};
}

#define PT_FN inline
#define PT_CONST static constexpr
#define PT_OUT(T) T&
#define PT_LOCAL_REF(T) const T&
#define PT_GLOBAL
#define PT_CONSTANT const
#define PT_PARAMS const PtLaunchParams&
#define PT_SCENE_PARAMS const PtLaunchParams& p
#define PT_SCENE_ARGS p
#define PT_ATLAS_RGBA p.atlas_rgba
#define PT_SKINS_RGBA p.entity_skins_rgba
#define PT_EMISSIVES p.emissives
#define PT_EMISSIVE_CDF p.emissive_cdf
#define PT_ACCUM_VAR p.accum_var
#define PT_FETCH_NORMAL(px) pt_fetch_texel(p.atlas_normal, px, p)
#define PT_FETCH_SPECULAR(px) pt_fetch_texel(p.atlas_specular, px, p)
#define PT_FLOAT_AS_INT(x) pt_float_as_int(x)
#define PT_INT_AS_FLOAT(x) pt_int_as_float(x)
#define PT_HALF(x) pt_half(x)

#include "pt/pt_core.h"

namespace {

enum Layer : uint32_t { OPAQUE_LAYER, CUTOUT_LAYER, TRANSLUCENT_LAYER, ENTITY_LAYER };

struct Mesh {
    std::vector<PtFace> faces;          // terrain layers
    std::vector<PtEntityVertex> verts;  // entities
    std::vector<uint32_t> indices;      // entities
};

struct SceneDeleter {
    void operator()(RTCScene scene) const { rtcReleaseScene(scene); }
};
using Scene = std::unique_ptr<std::remove_pointer_t<RTCScene>, SceneDeleter>;

} // namespace

// Terrain of one chunk, or all entities. Geometry IDs are layers.
struct Chunk {
    Mesh layers[4];
    std::vector<PtEmissiveTri> emissives;
    Scene scene;
    size_t face_bytes = 0;
};

namespace {

struct Query {
    RTCRayQueryContext context; // has to come first
    const PtLaunchParams* params;
    float3 light; // what is left of a shadow ray
};

bool entity_hole(const PtLaunchParams& p, const Mesh& mesh, uint32_t prim, float2 bary) {
    const uint32_t* tri = &mesh.indices[size_t(prim) * 3];
    return pt_entity_hole(p, mesh.verts[tri[0]], mesh.verts[tri[1]], mesh.verts[tri[2]], bary);
}

bool terrain_hole(const PtLaunchParams& p, const Mesh& mesh, uint32_t prim, float2 bary) {
    const PtFace& face = mesh.faces[prim >> 1];
    return pt_terrain_hole(
        p, pt_face_vertex(face, prim, 0u), pt_face_vertex(face, prim, 1u), pt_face_vertex(face, prim, 2u), bary);
}

// Only single rays are traced, so N is always 1.
template <bool (*HOLE)(const PtLaunchParams&, const Mesh&, uint32_t, float2)>
void skip_holes(const RTCFilterFunctionNArguments* args) {
    const auto* query = reinterpret_cast<const Query*>(args->context);
    const auto* hit = reinterpret_cast<const RTCHit*>(args->hit);
    const auto& mesh = *static_cast<const Mesh*>(args->geometryUserPtr);
    if (HOLE(*query->params, mesh, hit->primID, {hit->u, hit->v})) args->valid[0] = 0;
}

void tint_shadow(const RTCFilterFunctionNArguments* args) {
    auto* query = reinterpret_cast<Query*>(args->context);
    const auto* hit = reinterpret_cast<const RTCHit*>(args->hit);
    const auto& mesh = *static_cast<const Mesh*>(args->geometryUserPtr);
    const PtFace& face = mesh.faces[hit->primID >> 1];
    query->light = query->light * pt_translucent_tint(
        *query->params,
        pt_face_vertex(face, hit->primID, 0u),
        pt_face_vertex(face, hit->primID, 1u),
        pt_face_vertex(face, hit->primID, 2u),
        {hit->u, hit->v});
    args->valid[0] = 0;
}

void set_ray(RTCRay& ray, float3 origin, float3 dir, float tmin, float tmax) {
    ray.org_x = origin.x;
    ray.org_y = origin.y;
    ray.org_z = origin.z;
    ray.dir_x = dir.x;
    ray.dir_y = dir.y;
    ray.dir_z = dir.z;
    ray.tnear = tmin;
    ray.tfar = tmax;
    ray.time = 0.0f;
    ray.mask = 0xffffffffu;
    ray.id = 0;
    ray.flags = 0;
}

float srgb_to_lin(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// The same triangles and weights as in stage-nvidia/native/path_tracer_bridge.cpp.
void collect_emissives(const PtFaceMeshView& mesh, std::vector<PtEmissiveTri>& out) {
    for (size_t i = 0; i < size_t(mesh.face_count) * 6; i += 3) {
        const PtFace& face = mesh.faces[i / 6];
        // Distant coarse LOD faces must never hijack the global emissive CDF.
        if (((face.material >> 24) & PT_MAT_LOD) != 0u) continue;
        const uint32_t tint = face.tint_emissive;
        const uint32_t strength = tint >> 24;
        if (strength < 16u) continue;
        const float* a = mesh.positions[mesh.indices[i]];
        const float* b = mesh.positions[mesh.indices[i + 1]];
        const float* c = mesh.positions[mesh.indices[i + 2]];
        const float3 n = cross3(f3(b[0] - a[0], b[1] - a[1], b[2] - a[2]), f3(c[0] - a[0], c[1] - a[1], c[2] - a[2]));
        const float area2 = sqrtf(dot3(n, n));
        if (area2 < 1e-6f) continue;
        PtEmissiveTri tri{};
        std::memcpy(tri.v0, a, 12);
        std::memcpy(tri.v1, b, 12);
        std::memcpy(tri.v2, c, 12);
        for (int k = 0; k < 3; ++k) {
            tri.emission[k] = srgb_to_lin(float((tint >> (8 * k)) & 255u) / 255.0f) * (float(strength) / 255.0f) * 8.0f;
        }
        tri.area = area2 * 0.5f;
        tri.normal[0] = n.x / area2;
        tri.normal[1] = n.y / area2;
        tri.normal[2] = n.z / area2;
        tri.power = std::max(tri.area * luminance3(f3(tri.emission[0], tri.emission[1], tri.emission[2])), 1e-5f);
        tri.light_source = mesh.faces[i / 6].emitter & 15u;
        out.push_back(tri);
    }
}

} // namespace

PT_FN void trace_radiance_ray(
    PT_SCENE_PARAMS, float3 origin, float3 dir, float tmin, float tmax, RadiancePayload& pay)
{
    Query query;
    rtcInitRayQueryContext(&query.context);
    query.params = &p;
    RTCIntersectArguments args;
    rtcInitIntersectArguments(&args);
    args.context = &query.context;
    RTCRayHit ray;
    set_ray(ray.ray, origin, dir, tmin, tmax);
    ray.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    ray.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(p.scene, &ray, &args);
    pay.hit = 0u;
    if (ray.hit.geomID == RTC_INVALID_GEOMETRY_ID) return;

    const uint32_t prim = ray.hit.primID;
    const float2 bary = {ray.hit.u, ray.hit.v};
    const Mesh& mesh = p.instances[ray.hit.instID[0]]->layers[ray.hit.geomID];
    if (ray.hit.geomID == ENTITY_LAYER) {
        const uint32_t* tri = &mesh.indices[size_t(prim) * 3];
        pt_shade_entity(p, mesh.verts[tri[0]], mesh.verts[tri[1]], mesh.verts[tri[2]], bary, ray.ray.tfar, pay);
    } else {
        const PtFace& face = mesh.faces[prim >> 1];
        pt_shade_terrain(
            p, pt_face_vertex(face, prim, 0u), pt_face_vertex(face, prim, 1u), pt_face_vertex(face, prim, 2u),
            bary, ray.ray.tfar, pay);
    }
}

PT_FN float3 trace_shadow_transmittance(PT_SCENE_PARAMS, float3 origin, float3 dir, float tmax) {
    Query query;
    rtcInitRayQueryContext(&query.context);
    query.params = &p;
    query.light = f3(1.0f, 1.0f, 1.0f);
    RTCOccludedArguments args;
    rtcInitOccludedArguments(&args);
    args.context = &query.context;
    RTCRay ray;
    set_ray(ray, origin, dir, 1e-4f, fmaxf(tmax, 1e-3f));
    rtcOccluded1(p.scene, &ray, &args);
    return ray.tfar < 0.0f ? f3(0.0f, 0.0f, 0.0f) : query.light;
}

struct StageCpuPt {
    std::atomic<int64_t> bvh_bytes{0};
    RTCDevice device = nullptr;
    std::map<std::pair<int32_t, int32_t>, std::unique_ptr<Chunk>> chunks;
    std::unique_ptr<Chunk> entities;
    size_t face_bytes = 0;

    Scene scene;
    std::vector<const Chunk*> instances;
    std::vector<PtEmissiveTri> emissives;
    std::vector<float> emissive_cdf;
    bool scene_dirty = true;
    bool emissives_dirty = true;

    std::vector<uchar4> atlas, atlas_normal, atlas_specular, skins;
    PtLaunchParams params{};

    ~StageCpuPt() {
        scene.reset();
        entities.reset();
        chunks.clear();
        if (device) rtcReleaseDevice(device);
    }

    void check() const {
        const RTCError code = rtcGetDeviceError(device);
        if (code == RTC_ERROR_NONE) return;
        const char* text = rtcGetDeviceLastErrorMessage(device);
        throw std::runtime_error(std::string("Embree: ") + (text && *text ? text : rtcGetErrorString(code)));
    }

    Scene new_scene(RTCBuildQuality quality) const {
        Scene made(rtcNewScene(device));
        check();
        // Without this flag, rays can slip through the edges between blocks.
        rtcSetSceneFlags(made.get(), RTC_SCENE_FLAG_ROBUST);
        rtcSetSceneBuildQuality(made.get(), quality);
        return made;
    }

    void attach(const Scene& to, uint32_t layer, Mesh& mesh, const void* positions, size_t stride, size_t vertices,
                const uint32_t* indices, size_t triangles) const {
        if (triangles == 0) return;
        RTCGeometry geometry = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
        auto* pos = static_cast<uint8_t*>(rtcSetNewGeometryBuffer(
            geometry, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 12, vertices));
        void* index = rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, triangles);
        if (pos && index) {
            for (size_t i = 0; i < vertices; ++i) {
                std::memcpy(pos + i * 12, static_cast<const uint8_t*>(positions) + i * stride, 12);
            }
            std::memcpy(index, indices, triangles * 12);
            rtcSetGeometryUserData(geometry, &mesh);
            if (layer == CUTOUT_LAYER) {
                rtcSetGeometryIntersectFilterFunction(geometry, skip_holes<terrain_hole>);
                rtcSetGeometryOccludedFilterFunction(geometry, skip_holes<terrain_hole>);
            } else if (layer == TRANSLUCENT_LAYER) {
                rtcSetGeometryOccludedFilterFunction(geometry, tint_shadow);
            } else if (layer == ENTITY_LAYER) {
                rtcSetGeometryIntersectFilterFunction(geometry, skip_holes<entity_hole>);
                rtcSetGeometryOccludedFilterFunction(geometry, skip_holes<entity_hole>);
            }
            rtcCommitGeometry(geometry);
            rtcAttachGeometryByID(to.get(), geometry, layer);
        }
        rtcReleaseGeometry(geometry);
        check();
    }

    void remove_chunk(std::pair<int32_t, int32_t> key) {
        const auto found = chunks.find(key);
        if (found == chunks.end()) return;
        face_bytes -= found->second->face_bytes;
        emissives_dirty |= !found->second->emissives.empty();
        scene_dirty = true;
        scene.reset(); // it points to the chunk
        chunks.erase(found);
    }

    void upsert_chunk(std::pair<int32_t, int32_t> key, const PtFaceMeshView* views) {
        auto chunk = std::make_unique<Chunk>();
        size_t faces = 0;
        for (uint32_t i = 0; i < 3; ++i) faces += views[i].face_count;
        if (faces == 0) return remove_chunk(key);
        chunk->scene = new_scene(RTC_BUILD_QUALITY_MEDIUM);
        for (uint32_t i = 0; i < 3; ++i) {
            const PtFaceMeshView& view = views[i];
            Mesh& mesh = chunk->layers[i];
            mesh.faces.assign(view.faces, view.faces + view.face_count);
            attach(chunk->scene, i, mesh, view.positions, 12, size_t(view.face_count) * 4, view.indices,
                   size_t(view.face_count) * 2);
        }
        rtcCommitScene(chunk->scene.get());
        check();
        collect_emissives(views[OPAQUE_LAYER], chunk->emissives);
        collect_emissives(views[CUTOUT_LAYER], chunk->emissives);
        chunk->face_bytes = faces * sizeof(PtFace);
        remove_chunk(key);
        face_bytes += chunk->face_bytes;
        emissives_dirty |= !chunk->emissives.empty();
        scene_dirty = true;
        chunks[key] = std::move(chunk);
    }

    void clear_entities() {
        if (!entities) return;
        scene.reset();
        entities.reset();
        scene_dirty = true;
    }

    void upload_entities(const PtEntityVertex* verts, size_t vertex_count, const uint32_t* indices, size_t index_count) {
        clear_entities();
        if (vertex_count == 0 || index_count < 3) return;
        auto made = std::make_unique<Chunk>();
        Mesh& mesh = made->layers[ENTITY_LAYER];
        mesh.verts.assign(verts, verts + vertex_count);
        mesh.indices.assign(indices, indices + index_count / 3 * 3);
        made->scene = new_scene(RTC_BUILD_QUALITY_LOW);
        attach(made->scene, ENTITY_LAYER, mesh, verts, sizeof(PtEntityVertex), vertex_count, indices, index_count / 3);
        rtcCommitScene(made->scene.get());
        check();
        entities = std::move(made);
        scene_dirty = true;
    }

    void build() {
        if (scene_dirty || !scene) {
            scene.reset();
            instances.clear();
            for (const auto& entry : chunks) instances.push_back(entry.second.get());
            if (entities) instances.push_back(entities.get());
            Scene top = new_scene(RTC_BUILD_QUALITY_MEDIUM);
            for (size_t i = 0; i < instances.size(); ++i) {
                RTCGeometry instance = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE);
                rtcSetGeometryInstancedScene(instance, instances[i]->scene.get());
                rtcCommitGeometry(instance);
                rtcAttachGeometryByID(top.get(), instance, uint32_t(i));
                rtcReleaseGeometry(instance);
            }
            rtcCommitScene(top.get());
            check();
            scene = std::move(top);
            scene_dirty = false;
        }
        if (emissives_dirty) {
            emissives.clear();
            emissive_cdf.clear();
            double running = 0.0;
            for (const auto& entry : chunks) {
                for (const PtEmissiveTri& tri : entry.second->emissives) {
                    emissives.push_back(tri);
                    running += double(tri.power);
                    emissive_cdf.push_back(float(running));
                }
            }
            params.emissive_total_power = emissives.empty() ? 0.0f : float(std::max(running, 1e-6));
            emissives_dirty = false;
        }
    }
};

namespace {

// Runs `work` and turns exceptions into an error text.
template <class F>
int32_t guarded(char* err, size_t err_len, F work) {
    try {
        work();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(err, err_len, "%s", e.what());
    } catch (...) {
        std::snprintf(err, err_len, "unknown error");
    }
    return -1;
}

std::vector<uchar4> texels(const uint8_t* rgba, size_t count) {
    std::vector<uchar4> out;
    if (rgba) {
        out.resize(count);
        std::memcpy(out.data(), rgba, count * 4);
    }
    return out;
}

} // namespace

extern "C" {

size_t cpu_pt_frame_size() { return sizeof(CpuPtFrame); }

StageCpuPt* cpu_pt_create(char* err, size_t err_len) {
    std::unique_ptr<StageCpuPt> made;
    const int32_t rc = guarded(err, err_len, [&] {
        made = std::make_unique<StageCpuPt>();
        made->device = rtcNewDevice(nullptr);
        if (!made->device) throw std::runtime_error("Embree does not support this processor");
        rtcSetDeviceMemoryMonitorFunction(
            made->device,
            [](void* user, ssize_t bytes, bool) {
                static_cast<StageCpuPt*>(user)->bvh_bytes += bytes;
                return true;
            },
            made.get());
        made->check();
    });
    return rc == 0 ? made.release() : nullptr;
}

void cpu_pt_destroy(StageCpuPt* pt) { delete pt; }

int32_t cpu_pt_upload_atlas(StageCpuPt* pt, const uint8_t* albedo, const uint8_t* normal, const uint8_t* specular,
                            uint32_t width, uint32_t height, float tile_size, float tile_stride, uint32_t cols,
                            char* err, size_t err_len) {
    return guarded(err, err_len, [&] {
        const size_t count = size_t(width) * height;
        pt->atlas = texels(albedo, count);
        pt->atlas_normal = texels(normal, count);
        pt->atlas_specular = texels(specular, count);
        pt->params.atlas_width = width;
        pt->params.atlas_height = height;
        pt->params.tile_size = tile_size;
        pt->params.tile_stride = tile_stride;
        pt->params.atlas_cols = cols;
    });
}

int32_t cpu_pt_upsert_chunk(StageCpuPt* pt, int32_t cx, int32_t cz, const PtFaceMeshView* layers, char* err, size_t err_len) {
    return guarded(err, err_len, [&] { pt->upsert_chunk({cx, cz}, layers); });
}

void cpu_pt_remove_chunk(StageCpuPt* pt, int32_t cx, int32_t cz) { pt->remove_chunk({cx, cz}); }

void cpu_pt_clear_chunks(StageCpuPt* pt) {
    pt->scene.reset();
    pt->chunks.clear();
    pt->face_bytes = 0;
    pt->scene_dirty = pt->emissives_dirty = true;
}

// Null `skins` keeps the current ones.
int32_t cpu_pt_upload_entities(StageCpuPt* pt, const PtEntityVertex* verts, size_t vertex_count, const uint32_t* indices,
                               size_t index_count, const uint8_t* skins, uint32_t skin_count, char* err, size_t err_len) {
    return guarded(err, err_len, [&] {
        pt->upload_entities(verts, vertex_count, indices, index_count);
        if (skins) {
            pt->skins = texels(skins, size_t(skin_count) * 64 * 64);
            pt->params.entity_skin_count = skin_count;
        }
    });
}

void cpu_pt_clear_entities(StageCpuPt* pt) { pt->clear_entities(); }

uint64_t cpu_pt_geometry_bytes(const StageCpuPt* pt) {
    return uint64_t(std::max<int64_t>(pt->bvh_bytes, 0)) + pt->face_bytes;
}

// Builds what changed. `accum_var` may be null and has to live until the last cpu_pt_render_row.
int32_t cpu_pt_begin(StageCpuPt* pt, const CpuPtFrame* frame, const float4* accum_var, char* err, size_t err_len) {
    return guarded(err, err_len, [&] {
        if (pt->chunks.empty() && !pt->entities) throw std::runtime_error("no geometry in path tracer scene");
        pt->build();
        PtLaunchParams& p = pt->params;
        static_cast<CpuPtFrame&>(p) = *frame;
        p.scene = pt->scene.get();
        p.instances = pt->instances.data();
        p.accum_var = accum_var;
        const auto data = [](const std::vector<uchar4>& v) { return v.empty() ? nullptr : v.data(); };
        p.atlas_rgba = data(pt->atlas);
        p.atlas_normal = data(pt->atlas_normal);
        p.atlas_specular = data(pt->atlas_specular);
        p.has_normal_atlas = p.atlas_normal != nullptr;
        p.has_specular_atlas = p.atlas_specular != nullptr;
        p.entity_skins_rgba = data(pt->skins);
        p.emissives = pt->emissives.empty() ? nullptr : pt->emissives.data();
        p.emissive_cdf = pt->emissive_cdf.empty() ? nullptr : pt->emissive_cdf.data();
        p.emissive_count = uint32_t(pt->emissives.size());
    });
}

// Can run on several threads at once. A pixel that adaptive sampling skipped gets w = 0.
void cpu_pt_render_row(const StageCpuPt* pt, uint32_t y, float4* out) {
    const PtLaunchParams& p = pt->params;
    for (uint32_t x = 0; x < p.render_width; ++x) {
        PtPixel px;
        if (pt_render_pixel(p, x, y, px)) {
            out[x] = f4(px.radiance.x, px.radiance.y, px.radiance.z, 1.0f);
        } else {
            out[x] = f4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

} // extern "C"
