//! `StageRenderer`: unified wgpu 24 HDR PBR + Atmospheric renderer for both
//! embedded `egui_wgpu::CallbackTrait` viewports and offscreen `Rgba16Float` video export.
//!
//! Phase 2 upgrades:
//! - Three texel-snapped directional shadow cascades with stable PCF
//! - Per-Tile Linear-Light Mipmapped Atlas (5 mips) + 8x Anisotropic Filtering
//! - FXAA 3.11 Quality Anti-Aliasing on SDR viewport & offscreen SDR output
//! - 64x64 Skinned Player Models (`D2Array` skin bank + procedural Steve/Alex fallback)

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use anyhow::{Context as _, Result};
use glam::{Mat4, Quat, Vec3};
use hashbrown::HashMap;
use parking_lot::Mutex;
use stage_types::{CameraPose, Lut, RenderMode, TonemapperKind};
use wgpu::util::DeviceExt;

use crate::arena::ChunkGpuArena;
use crate::entities::{
    EntityVertex, build_entity_geometry, generate_procedural_alex_skin,
    generate_procedural_steve_skin,
};
use crate::particles::{ParticleContext, build_particle_mesh_with_context};
use crate::path_tracing::{
    PathTracerBackend, PathTracerConfig, PathTracerFrameParams, PathTracerStats,
};
use crate::pt_worker::{PtRenderRequest, PtUsage, PtWorker};
use crate::ray_tracing::{self, RayScene};
use crate::shaders::{
    FrameUniforms, PostBlurUniforms, ShadowPassUniforms, entity_shadow_wgsl, entity_wgsl,
    gizmo_wgsl, post_wgsl, ray_mask_wgsl, shadow_wgsl, sky_wgsl, terrain_wgsl,
};
use crate::sky::sky_frame;
use crate::types::{
    AtlasUpload, ChunkMeshUpload, EntityRenderInstance, EntityVisualKind, Frustum, GizmoVertex,
    LiveBackends, MeshKind, PlayerSkinUpload, RenderFrameParams, RendererStats, TerrainVertex,
    reversed_camera_projection,
};

const DEFAULT_SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_EXTENTS: [f32; 3] = [56.0, 160.0, 360.0];
const SHADOW_CASCADE_COUNT: usize = SHADOW_EXTENTS.len();
const ATLAS_MIP_LEVELS: u32 = 5;
/// Most samples per pixel that offscreen rendering accepts.
pub const MAX_FRAME_SAMPLES: u32 = 64;
/// Depth of field may need more than that.
const MAX_LENS_SAMPLES: u32 = 160;
const BLOOM_LEVELS: usize = 8;
/// The coarsest bloom level is about this many pixels high at every output size.
const BLOOM_COARSEST_HEIGHT: u32 = 16;

struct ThreadWaker(std::thread::Thread);
impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// Minimal zero-dependency blocking executor for headless wgpu adapter/device creation and readback.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = Box::pin(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match Pin::as_mut(&mut future).poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Standalone headless wgpu 24 context for offscreen video rendering and GPU unit tests.
pub struct HeadlessGpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
}

impl HeadlessGpuContext {
    pub fn new() -> Result<Self> {
        Self::for_mode(RenderMode::Raster)
    }

    pub fn for_mode(mode: RenderMode) -> Result<Self> {
        let default_backends = if cfg!(target_os = "windows") {
            wgpu::Backends::DX12 | wgpu::Backends::VULKAN
        } else {
            wgpu::Backends::PRIMARY
        };
        let backends = wgpu::Backends::from_env().unwrap_or(default_backends);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let ray_adapter = (mode == RenderMode::RayTracing)
            .then(|| ray_tracing::preferred_adapter(&instance.enumerate_adapters(backends), None))
            .flatten();
        let request_adapter = |instance: &wgpu::Instance, fallback| {
            block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: if fallback {
                    wgpu::PowerPreference::LowPower
                } else {
                    wgpu::PowerPreference::HighPerformance
                },
                compatible_surface: None,
                force_fallback_adapter: fallback,
            }))
        };
        let dx12 = if ray_adapter.is_none()
            && cfg!(target_os = "windows")
            && std::env::var_os("WGPU_BACKEND").is_none()
        {
            let dx12_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::DX12,
                ..Default::default()
            });
            request_adapter(&dx12_instance, false).map(|adapter| (dx12_instance, adapter))
        } else {
            None
        };
        let (instance, adapter) = if let Some(pair) = dx12 {
            pair
        } else {
            let adapter = ray_adapter
                .or_else(|| request_adapter(&instance, false))
                .or_else(|| request_adapter(&instance, true))
                .context("No compatible wgpu adapter found for headless rendering")?;
            (instance, adapter)
        };

        let adapter_info = adapter.get_info();
        let (device, queue) = block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("stage_headless_device"),
                required_features: if mode == RenderMode::RayTracing {
                    adapter.features() & ray_tracing::FEATURES
                } else {
                    wgpu::Features::empty()
                },
                required_limits:
                    wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("Failed to request headless wgpu device")?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
        })
    }
}

struct AtlasGpuResources {
    _albedo_tex: wgpu::Texture,
    _normal_tex: wgpu::Texture,
    _specular_tex: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    atlas_info: [f32; 4],
    atlas_grid: [f32; 4],
}

struct SkinBankGpuResources {
    skin_array_tex: wgpu::Texture,
    capacity: u32,
    bind_group: wgpu::BindGroup,
    lookup: HashMap<String, u32>,
    next_layer: u32,
    cpu_layers: Vec<u8>,
    cpu_dirty: bool,
}

struct RenderTargets {
    width: u32,
    height: u32,
    _hdr_scene_tex: wgpu::Texture,
    hdr_scene_view: wgpu::TextureView,
    hdr_composite_tex: wgpu::Texture,
    hdr_composite_view: wgpu::TextureView,
    _sdr_tonemapped_tex: wgpu::Texture,
    sdr_tonemapped_view: wgpu::TextureView,
    sdr_offscreen_tex: wgpu::Texture,
    sdr_offscreen_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    scene_depth_bg: wgpu::BindGroup,
    ray_mask: Option<RayMaskTargets>,
    /// Running sum of a multi-sample frame, created when first needed.
    accumulation: Option<Accumulation>,
    /// Depth and masks, created when first needed.
    passes: Option<PassTargets>,
    /// Finest level first.
    bloom: Vec<BloomLevel>,
    bg_scene: wgpu::BindGroup,
    bg_composite: wgpu::BindGroup,
    bg_fxaa: wgpu::BindGroup,
}

struct PassTargets {
    depth: wgpu::Texture,
    masks: wgpu::Texture,
    masks_view: wgpu::TextureView,
    distance: [f32; 2],
}

/// Pictures for compositing that belong to the frame that was rendered last.
pub struct FramePasses<'a> {
    /// `Depth32Float` at the middle of every pixel, without blur. Near is 1 and far is 0.
    pub depth: &'a wgpu::Texture,
    /// Distance along the view direction is `distance[1] / (depth + distance[0])`.
    pub distance: [f32; 2],
    /// `Rgba16Float` with the share of players in red and of mobs in green, as smooth and
    /// blurred as in the picture.
    pub masks: &'a wgpu::Texture,
}

struct Accumulation {
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

struct BloomLevel {
    view: wgpu::TextureView,
    /// Samples this level.
    bind_group: wgpu::BindGroup,
    height: u32,
}

/// Low-discrepancy sequence in `0..1`, starting at index 1.
fn halton(mut index: u32, base: u32) -> f32 {
    let (mut result, mut fraction) = (0.0, 1.0);
    while index > 0 {
        fraction /= base as f32;
        result += fraction * (index % base) as f32;
        index /= base;
    }
    result
}

/// Evenly spread points in a round lens opening.
fn lens_point(index: u32, radius: f32) -> [f32; 2] {
    let distance = radius * halton(index + 1, 5).sqrt();
    let (sin, cos) = (std::f32::consts::TAU * halton(index + 1, 7)).sin_cos();
    [distance * cos, distance * sin]
}

/// Samples for a blur without separate ghosts of the far distance. `spread` is how far the lens
/// moves it, as the tangent of the angle.
fn lens_samples(spread: f32, fov_deg: f32, height: u32) -> u32 {
    let radius = spread * height as f32 * 0.5 / (fov_deg.to_radians() * 0.5).tan();
    // About three pixels between two samples.
    let wanted = std::f32::consts::PI * radius * radius / 9.0;
    (wanted as u32).clamp(8, MAX_LENS_SAMPLES)
}

/// Moves the camera to a point of the lens opening while the focus plane stays where it is.
fn lens_shift([right, up]: [f32; 2], focus: f32) -> Mat4 {
    let mut shift = Mat4::from_translation(Vec3::new(-right, -up, 0.0));
    shift.z_axis.x = -right / focus;
    shift.z_axis.y = -up / focus;
    shift
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod lens_tests {
    use super::*;

    #[test]
    fn a_stronger_blur_gets_more_samples() {
        assert_eq!(lens_samples(0.0001, 68.0, 1080), 8);
        let medium = lens_samples(0.35 / 2.8 / 18.0, 68.0, 1080);
        assert!((9..MAX_LENS_SAMPLES).contains(&medium), "{medium}");
        assert!(lens_samples(0.35 / 2.8 / 18.0, 68.0, 2160) > medium);
        assert_eq!(lens_samples(0.1, 68.0, 1080), MAX_LENS_SAMPLES);
    }

    #[test]
    fn only_the_focus_plane_stays_sharp() {
        let mut blur = [0.0f32; 3];
        for index in 0..64 {
            let point = lens_point(index, 0.2);
            assert!(point[0].hypot(point[1]) <= 0.2001);
            let shift = lens_shift(point, 10.0);
            for (blur, depth) in blur.iter_mut().zip([10.0, 2.0, 200.0]) {
                let start = Vec3::new(1.0, -2.0, -depth);
                let seen = shift.transform_point3(start);
                let moved = (seen - start).truncate().length() / depth;
                *blur = blur.max(moved);
            }
        }
        assert!(blur[0] < 1e-5, "{blur:?}");
        assert!(blur[1] > 0.05 && blur[2] > 0.01, "{blur:?}");
    }
}

/// One camera sample of a frame.
struct SceneSample {
    camera: CameraPose,
    time_secs: f32,
    /// Offset in pixels, from -0.5 to 0.5.
    jitter: [f32; 2],
    /// Position in the lens opening, in blocks to the right and up.
    lens: [f32; 2],
    texture_footprint: f32,
    /// The first sample also draws the shadows and builds per-frame geometry.
    first: bool,
    /// Its weight in the masks, or nothing when they are not wanted.
    mask_weight: Option<f64>,
    /// Starts new masks.
    first_mask: bool,
}

/// Returns a cached 256-entry sRGB u8 -> linear f32 lookup table (avoids per-texel `powf(2.4)`).
#[inline]
fn srgb_to_linear_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0_f32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        t
    })
}

#[inline]
fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Generates a bleed-free per-tile mipmap chain (`mip 0..mip_count`) for an atlas image.
/// Uses a 256-entry sRGB LUT and Rayon parallelism across tiles and mip reconstruction rows.
pub fn generate_per_tile_atlas_mips(
    atlas: &AtlasUpload,
    src_rgba: &[u8],
    is_srgb: bool,
    mip_count: u32,
) -> Vec<(u32, u32, Vec<u8>)> {
    use rayon::prelude::*;

    let w0 = atlas.width.max(1);
    let h0 = atlas.height.max(1);
    let ts = atlas.tile_size.max(1) as usize;
    let pad = atlas.padding as usize;
    let stride = atlas.tile_stride.max(atlas.tile_size).max(1) as usize;
    let cols = atlas.cols.max(1) as usize;
    let rows = atlas.rows.max(1) as usize;

    let mut out = Vec::with_capacity(mip_count as usize);
    out.push((w0, h0, src_rgba.to_vec()));
    if mip_count <= 1 {
        return out;
    }

    let srgb_lut = srgb_to_linear_lut();

    // Build clean per-tile mip pyramids in parallel strictly within each tile's inner texels.
    let tile_count = cols * rows;
    let tile_mips: Vec<Vec<(usize, Vec<[f32; 4]>)>> = (0..tile_count)
        .into_par_iter()
        .map(|tile_idx| {
            let tr = tile_idx / cols;
            let tc = tile_idx % cols;
            let mut base = vec![[0.0_f32; 4]; ts * ts];
            for ly in 0..ts {
                let gy = (tr * stride + pad + ly).min(h0 as usize - 1);
                for lx in 0..ts {
                    let gx = (tc * stride + pad + lx).min(w0 as usize - 1);
                    let idx = (gy * w0 as usize + gx) * 4;
                    let r = src_rgba.get(idx).copied().unwrap_or(255);
                    let g = src_rgba.get(idx + 1).copied().unwrap_or(255);
                    let b = src_rgba.get(idx + 2).copied().unwrap_or(255);
                    let a = src_rgba.get(idx + 3).copied().unwrap_or(255) as f32 / 255.0;
                    base[ly * ts + lx] = if is_srgb {
                        [
                            srgb_lut[r as usize],
                            srgb_lut[g as usize],
                            srgb_lut[b as usize],
                            a,
                        ]
                    } else {
                        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a]
                    };
                }
            }

            let mut chain = Vec::with_capacity(mip_count as usize);
            chain.push((ts, base));
            for _m in 1..mip_count {
                let (prev_s, prev) = chain.last().unwrap();
                let next_s = (prev_s / 2).max(1);
                let mut next = vec![[0.0_f32; 4]; next_s * next_s];
                for y in 0..next_s {
                    for x in 0..next_s {
                        let mut sum_rgb = [0.0_f32; 3];
                        let mut sum_a = 0.0_f32;
                        let mut weight_sum = 0.0_f32;
                        let mut raw_rgb = [0.0_f32; 3];
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let sx = (x * 2 + dx).min(prev_s - 1);
                                let sy = (y * 2 + dy).min(prev_s - 1);
                                let p = prev[sy * prev_s + sx];
                                let w = if is_srgb { p[3].max(0.001) } else { 1.0 };
                                sum_rgb[0] += p[0] * w;
                                sum_rgb[1] += p[1] * w;
                                sum_rgb[2] += p[2] * w;
                                raw_rgb[0] += p[0];
                                raw_rgb[1] += p[1];
                                raw_rgb[2] += p[2];
                                sum_a += p[3];
                                weight_sum += w;
                            }
                        }
                        let avg_a = sum_a * 0.25;
                        let rgb = if weight_sum > 0.01 {
                            [
                                sum_rgb[0] / weight_sum,
                                sum_rgb[1] / weight_sum,
                                sum_rgb[2] / weight_sum,
                            ]
                        } else {
                            [raw_rgb[0] * 0.25, raw_rgb[1] * 0.25, raw_rgb[2] * 0.25]
                        };
                        next[y * next_s + x] = [rgb[0], rgb[1], rgb[2], avg_a];
                    }
                }
                chain.push((next_s, next));
            }
            chain
        })
        .collect();

    // Reconstruct each mip level at exact wgpu (w0 >> m, h0 >> m) in parallel by rows.
    for m in 1..mip_count {
        let mw = (w0 >> m).max(1);
        let mh = (h0 >> m).max(1);
        let mut buf = vec![255u8; (mw * mh * 4) as usize];
        let row_bytes = (mw * 4) as usize;
        buf.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(gy, row)| {
                let ay = ((gy as f32 + 0.5) / mh as f32) * h0 as f32;
                let tr = ((ay / stride as f32).floor() as usize).min(rows - 1);
                let local_y_px = (ay - (tr * stride + pad) as f32).clamp(0.0, (ts - 1) as f32);
                let v_norm = local_y_px / ts as f32;

                for gx in 0..mw as usize {
                    let ax = ((gx as f32 + 0.5) / mw as f32) * w0 as f32;
                    let tc = ((ax / stride as f32).floor() as usize).min(cols - 1);
                    let local_x_px = (ax - (tc * stride + pad) as f32).clamp(0.0, (ts - 1) as f32);
                    let u_norm = local_x_px / ts as f32;

                    let (ms, mip_pixels) = &tile_mips[tr * cols + tc][m as usize];
                    let tx = ((u_norm * *ms as f32).floor() as usize).min(ms - 1);
                    let ty = ((v_norm * *ms as f32).floor() as usize).min(ms - 1);
                    let p = mip_pixels[ty * ms + tx];

                    let dst = gx * 4;
                    if is_srgb {
                        row[dst] = linear_to_srgb_u8(p[0]);
                        row[dst + 1] = linear_to_srgb_u8(p[1]);
                        row[dst + 2] = linear_to_srgb_u8(p[2]);
                        row[dst + 3] = (p[3] * 255.0).round().clamp(0.0, 255.0) as u8;
                    } else {
                        row[dst] = (p[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                        row[dst + 1] = (p[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                        row[dst + 2] = (p[2] * 255.0).round().clamp(0.0, 255.0) as u8;
                        row[dst + 3] = (p[3] * 255.0).round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        out.push((mw, mh, buf));
    }

    out
}

/// Computes a world-origin (`Vec3::ZERO`) texel-snapped directional light View-Projection matrix
/// for a shadow cascade of `half_extent` meters centered near `cam_pos`.
/// Because snapping is anchored to `Vec3::ZERO` in light space, every block vertex stays locked
/// to the exact same shadow texel as the camera moves, eliminating shadow swimming & flickering.
pub fn compute_world_snapped_cascade_vp(
    cam_pos: Vec3,
    sun_dir: Vec3,
    half_extent: f32,
    map_size: u32,
) -> (Mat4, f32) {
    let dir = Vec3::new(sun_dir.x, sun_dir.y.max(0.06), sun_dir.z).normalize();
    // Transport the light's up vector continuously through high sun angles.
    let up = Quat::from_rotation_arc(Vec3::Y, dir) * Vec3::Z;
    let light_basis = Mat4::look_to_rh(Vec3::ZERO, -dir, up);
    let ls_cam = light_basis.transform_point3(cam_pos);

    let texel_world = (half_extent * 2.0) / map_size as f32;
    let snapped_x = (ls_cam.x / texel_world).floor() * texel_world;
    let snapped_y = (ls_cam.y / texel_world).floor() * texel_world;
    let snapped_z = (ls_cam.z / 4.0).floor() * 4.0;

    let z_span = (half_extent * 2.2).max(280.0);
    // In RH view space forward (-dir) is -Z, so z_view in [snapped_z - z_span, snapped_z + z_span]
    // maps to near = -(snapped_z + z_span), far = -(snapped_z - z_span).
    let proj = Mat4::orthographic_rh(
        snapped_x - half_extent,
        snapped_x + half_extent,
        snapped_y - half_extent,
        snapped_y + half_extent,
        -snapped_z - z_span,
        -snapped_z + z_span,
    );
    (proj * light_basis, texel_world)
}

/// Core Stage wgpu 24 renderer supporting both live interactive `egui_wgpu` viewport callbacks
/// and high-precision offscreen `Rgba16Float` HDR rendering for video export.
struct ScenePipelines {
    opaque: wgpu::RenderPipeline,
    cutout: wgpu::RenderPipeline,
    translucent: wgpu::RenderPipeline,
    entity: wgpu::RenderPipeline,
}

struct RayRenderer {
    frame_layout: wgpu::BindGroupLayout,
    pipelines: ScenePipelines,
    depth_opaque: wgpu::RenderPipeline,
    depth_cutout: wgpu::RenderPipeline,
    trace: wgpu::ComputePipeline,
    trace_layout: wgpu::BindGroupLayout,
    scene: Option<RayScene>,
    /// Cached `stage_trace_lighting_bg` keyed by `(width, height)`. Cleared on resize or TLAS change.
    cached_trace_bg: Option<(u32, u32, wgpu::BindGroup)>,
}

struct RayMaskTargets {
    view: wgpu::TextureView,
    frame: wgpu::BindGroup,
}

fn draw_solid_chunks(
    pass: &mut wgpu::RenderPass<'_>,
    arena: &ChunkGpuArena,
    cutout: bool,
    max_distance_squared: f32,
) {
    let mut bound_page: Option<u32> = None;
    for &(distance_squared, draw_ref) in arena.opaque_draw_list() {
        if distance_squared > max_distance_squared {
            break;
        }
        let mesh = arena.get_entry(draw_ref).and_then(|chunk| {
            if cutout {
                chunk.cutout.as_ref()
            } else {
                chunk.opaque.as_ref()
            }
        });
        if let Some(mesh) = mesh {
            let need_bind = mesh.page_id == crate::arena::STANDALONE_PAGE_ID
                || bound_page != Some(mesh.page_id);
            if need_bind {
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                bound_page =
                    (mesh.page_id != crate::arena::STANDALONE_PAGE_ID).then_some(mesh.page_id);
            }
            pass.draw_indexed(
                mesh.first_index..mesh.first_index + mesh.index_count,
                mesh.first_vertex as i32,
                0..1,
            );
        }
    }
}

/// Draws one full-screen triangle. `blend` is the constant used by blending pipelines.
/// Without a table, a single texel tells the shader to leave colors alone.
fn lut_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    lut: Option<&Lut>,
) -> wgpu::BindGroup {
    let size = lut.map_or(1, Lut::size) as u32;
    let texels = lut.map_or_else(|| vec![[0; 4]], Lut::texels);
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("stage_lut"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&texels),
    );
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("stage_lut_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &texture.create_view(&Default::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    pipeline: &wgpu::RenderPipeline,
    bind_groups: &[&wgpu::BindGroup],
    blend: f64,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(pipeline);
    for (index, bind_group) in bind_groups.iter().enumerate() {
        pass.set_bind_group(index as u32, *bind_group, &[]);
    }
    pass.set_blend_constant(wgpu::Color {
        r: blend,
        g: blend,
        b: blend,
        a: blend,
    });
    pass.draw(0..3, 0..1);
}

struct ShadowMap {
    size: u32,
    layer_views: [wgpu::TextureView; SHADOW_CASCADE_COUNT],
    array_view: wgpu::TextureView,
}

impl ShadowMap {
    fn new(device: &wgpu::Device, size: u32) -> Self {
        // One depth layer per shadow cascade
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stage_csm_shadow_array"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: SHADOW_CASCADE_COUNT as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            size,
            array_view: texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("stage_csm_array_view"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                array_layer_count: Some(SHADOW_CASCADE_COUNT as u32),
                ..Default::default()
            }),
            layer_views: std::array::from_fn(|layer| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("stage_csm_layer"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            }),
        }
    }

    fn frame_bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage_frame_shadow_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }
}

pub struct StageRenderer {
    sdr_surface_format: wgpu::TextureFormat,
    arena: ChunkGpuArena,
    stats: RendererStats,

    frame_uniform_buf: wgpu::Buffer,
    shadow_pass_bufs: [wgpu::Buffer; SHADOW_CASCADE_COUNT],
    shadow_pass_bgs: [wgpu::BindGroup; SHADOW_CASCADE_COUNT],
    blur_bright_buf: wgpu::Buffer,

    shadow_map: ShadowMap,
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    atlas_sampler: wgpu::Sampler,
    skin_sampler: wgpu::Sampler,

    frame_shadow_bgl: wgpu::BindGroupLayout,
    frame_shadow_bg: wgpu::BindGroup,
    atlas_bgl: wgpu::BindGroupLayout,
    skin_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    atlas_gpu: AtlasGpuResources,
    skin_gpu: SkinBankGpuResources,

    shadow_opaque_pipeline: wgpu::RenderPipeline,
    shadow_cutout_pipeline: wgpu::RenderPipeline,
    shadow_entity_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    raster_pipelines: ScenePipelines,
    ray_renderer: Option<RayRenderer>,
    ray_active: bool,
    ray_build_pending: bool,
    /// Per-chunk particle anchor summary for context-aware leaves, embers, and fireflies.
    particle_anchors: HashMap<(i32, i32), ChunkParticleAnchors>,
    pt_worker: Option<PtWorker>,
    /// Active mesh tier last sent to the path tracer at each coordinate so retiring an older
    /// LOD/Full tier never deletes a newer replacement already uploaded there.
    pt_chunk_kinds: HashMap<(i32, i32), MeshKind>,
    pt_prev_view_proj: Option<Mat4>,
    pt_prev_inv_view_proj: Option<Mat4>,
    pt_prev_camera_pos: Option<Vec3>,
    pt_frame_index: u32,
    pt_upload_buf: Vec<u16>,
    pt_accum_frames: u32,
    pt_accum_samples: u32,
    pt_target_samples: u32,
    pt_accum_key: u64,
    pt_accum_size: (u32, u32),
    pt_scene_rev: u64,
    pt_displayed: Option<u64>,
    /// The last viewport frame was path traced.
    pt_on_screen: bool,
    pt_submitted: u64,
    pt_generation: u64,
    pt_in_flight: bool,
    pt_entities_cleared: bool,
    pt_last_stats: Option<PathTracerStats>,
    pt_last_render_ms: f32,
    pt_last_launch: Option<std::time::Instant>,
    last_render_ms: f32,
    scene_depth_bgl: wgpu::BindGroupLayout,
    gizmo_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    mask_pipeline: wgpu::RenderPipeline,

    bloom_bright_pipeline: wgpu::RenderPipeline,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    accumulate_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    hdr_composite_pipeline: wgpu::RenderPipeline,
    sdr_tonemap_pipeline: wgpu::RenderPipeline,
    lut_bgl: wgpu::BindGroupLayout,
    lut_bind_group: wgpu::BindGroup,
    /// The color table in `lut_bind_group`.
    lut: Option<Arc<Lut>>,
    fxaa_viewport_pipeline: wgpu::RenderPipeline,
    fxaa_offscreen_pipeline: wgpu::RenderPipeline,

    entity_vb: Option<wgpu::Buffer>,
    entity_vb_cap: u64,
    entity_ib: Option<wgpu::Buffer>,
    entity_ib_cap: u64,
    entity_index_count: u32,
    /// Players and mobs come first in the index buffer. Where each of them ends.
    entity_group_ends: [u32; 2],
    particle_vb: Option<wgpu::Buffer>,
    particle_vb_cap: u64,
    particle_ib: Option<wgpu::Buffer>,
    particle_ib_cap: u64,
    particle_index_count: u32,
    gizmo_vb: Option<wgpu::Buffer>,
    gizmo_vb_cap: u64,
    gizmo_vert_count: u32,

    targets: Option<RenderTargets>,
}

impl StageRenderer {
    /// Initializes all WGSL shaders, three-cascade shadow map, mipmapped procedural atlas,
    /// procedural Steve/Alex skin bank, and FXAA pipelines on the shared `wgpu::Device`/`Queue`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sdr_surface_format: wgpu::TextureFormat,
    ) -> Self {
        let frame_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stage_frame_uniforms"),
            contents: bytemuck::bytes_of(&FrameUniforms::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shadow_pass_bufs = std::array::from_fn(|_| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stage_shadow_pass_uniforms"),
                contents: bytemuck::bytes_of(&ShadowPassUniforms::default()),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        });
        let blur_bright_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stage_blur_bright_u"),
            contents: bytemuck::bytes_of(&PostBlurUniforms {
                params: [0.0, 0.0, 1.25, 0.65],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shadow_map = ShadowMap::new(device, DEFAULT_SHADOW_MAP_SIZE);

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("stage_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("stage_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Per-tile mipmapped + 8x anisotropic filtering (WebGPU requires Linear mag/min/mip when aniso > 1;
        // terrain_wgsl applies crisp sub-pixel pixel-art magnification sharpening up close!)
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("stage_atlas_sampler_aniso8"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });

        let skin_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("stage_skin_sampler_nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let frame_entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ];
        let frame_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_frame_shadow_bgl"),
            entries: &frame_entries,
        });

        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_shadow_pass_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let shadow_pass_bgs = std::array::from_fn(|layer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stage_shadow_pass_bg"),
                layout: &shadow_pass_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_pass_bufs[layer].as_entire_binding(),
                }],
            })
        });

        let frame_shadow_bg = shadow_map.frame_bind_group(
            device,
            &frame_shadow_bgl,
            &frame_uniform_buf,
            &shadow_sampler,
        );

        let atlas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_atlas_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_skin_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_post_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_shadow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(shadow_wgsl().into()),
        });
        let sky_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_sky_wgsl"),
            source: wgpu::ShaderSource::Wgsl(sky_wgsl().into()),
        });
        let gizmo_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_gizmo_wgsl"),
            source: wgpu::ShaderSource::Wgsl(gizmo_wgsl().into()),
        });
        let post_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_post_wgsl"),
            source: wgpu::ShaderSource::Wgsl(post_wgsl().into()),
        });

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_shadow_pl"),
            bind_group_layouts: &[&shadow_pass_bgl, &atlas_bgl],
            push_constant_ranges: &[],
        });

        let shadow_opaque_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_shadow_opaque"),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_mod,
                    entry_point: Some("vs_shadow"),
                    buffers: &[TerrainVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

        let shadow_cutout_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_shadow_cutout"),
                layout: Some(&shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shadow_mod,
                    entry_point: Some("vs_shadow"),
                    buffers: &[TerrainVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shadow_mod,
                    entry_point: Some("fs_shadow_cutout"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

        let entity_shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_entity_shadow_wgsl"),
            source: wgpu::ShaderSource::Wgsl(entity_shadow_wgsl().into()),
        });
        let entity_shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_entity_shadow_pl"),
            bind_group_layouts: &[&shadow_pass_bgl, &skin_bgl],
            push_constant_ranges: &[],
        });
        let shadow_entity_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_shadow_entity"),
                layout: Some(&entity_shadow_layout),
                vertex: wgpu::VertexState {
                    module: &entity_shadow_mod,
                    entry_point: Some("vs_entity_shadow"),
                    buffers: &[EntityVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &entity_shadow_mod,
                    entry_point: Some("fs_entity_shadow"),
                    targets: &[],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState {
                        constant: 2,
                        slope_scale: 2.0,
                        clamp: 0.0,
                    },
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_sky_pl"),
            bind_group_layouts: &[&frame_shadow_bgl],
            push_constant_ranges: &[],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stage_sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &sky_mod,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_mod,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let scene_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_scene_depth_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let terrain_vertex = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_terrain_wgsl"),
            source: wgpu::ShaderSource::Wgsl(terrain_wgsl(false).into()),
        });
        let entity_vertex = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_entity_wgsl"),
            source: wgpu::ShaderSource::Wgsl(entity_wgsl(false).into()),
        });
        let create_scene_pipelines = |frame_layout: &wgpu::BindGroupLayout, ray_tracing: bool| {
            let terrain_ray = ray_tracing.then(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("stage_ray_terrain_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(terrain_wgsl(true).into()),
                })
            });
            let entity_ray = ray_tracing.then(|| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("stage_ray_entity_wgsl"),
                    source: wgpu::ShaderSource::Wgsl(entity_wgsl(true).into()),
                })
            });
            let terrain_mod = terrain_ray.as_ref().unwrap_or(&terrain_vertex);
            let entity_mod = entity_ray.as_ref().unwrap_or(&entity_vertex);

            let terrain_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("stage_terrain_pl"),
                bind_group_layouts: &[frame_layout, &atlas_bgl],
                push_constant_ranges: &[],
            });

            let opaque = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_terrain_opaque"),
                layout: Some(&terrain_layout),
                vertex: wgpu::VertexState {
                    module: &terrain_vertex,
                    entry_point: Some("vs_terrain"),
                    buffers: &[TerrainVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: terrain_mod,
                    entry_point: Some("fs_opaque"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

            let cutout = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_terrain_cutout"),
                layout: Some(&terrain_layout),
                vertex: wgpu::VertexState {
                    module: &terrain_vertex,
                    entry_point: Some("vs_terrain"),
                    buffers: &[TerrainVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: terrain_mod,
                    entry_point: Some("fs_cutout"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

            let translucent_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("stage_translucent_pl"),
                    bind_group_layouts: &[frame_layout, &atlas_bgl, &scene_depth_bgl],
                    push_constant_ranges: &[],
                });

            let translucent = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_terrain_translucent"),
                layout: Some(&translucent_layout),
                vertex: wgpu::VertexState {
                    module: &terrain_vertex,
                    entry_point: Some("vs_terrain"),
                    buffers: &[TerrainVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: terrain_mod,
                    entry_point: Some("fs_translucent"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::GreaterEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

            // 64x64 Skinned Entity pipeline (group 0 = frame+CSM, group 1 = player skin array)
            let entity_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("stage_entity_pl"),
                bind_group_layouts: &[frame_layout, &skin_bgl],
                push_constant_ranges: &[],
            });
            let entity = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("stage_entity_pipeline"),
                layout: Some(&entity_layout),
                vertex: wgpu::VertexState {
                    module: &entity_vertex,
                    entry_point: Some("vs_entity"),
                    buffers: &[EntityVertex::buffer_layout()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: entity_mod,
                    entry_point: Some("fs_entity"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None, // Overlay layers visible from slight angles cleanly
                    front_face: wgpu::FrontFace::Ccw,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            });

            ScenePipelines {
                opaque,
                cutout,
                translucent,
                entity,
            }
        };
        let raster_pipelines = create_scene_pipelines(&frame_shadow_bgl, false);
        let ray_renderer = if ray_tracing::supported(device.features()) {
            device.push_error_scope(wgpu::ErrorFilter::Validation);
            let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("stage_ray_frame_bgl"),
                entries: &[
                    frame_entries[0],
                    frame_entries[1],
                    frame_entries[2],
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let pipelines = create_scene_pipelines(&frame_layout, true);
            let depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("stage_ray_depth_layout"),
                bind_group_layouts: &[&frame_shadow_bgl, &atlas_bgl],
                push_constant_ranges: &[],
            });
            let depth_pipeline = |cutout: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("stage_ray_depth"),
                    layout: Some(&depth_layout),
                    vertex: wgpu::VertexState {
                        module: &terrain_vertex,
                        entry_point: Some("vs_terrain"),
                        buffers: &[TerrainVertex::buffer_layout()],
                        compilation_options: Default::default(),
                    },
                    fragment: cutout.then_some(wgpu::FragmentState {
                        module: &terrain_vertex,
                        entry_point: Some("fs_depth_cutout"),
                        targets: &[],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: if cutout { None } else { Some(wgpu::Face::Back) },
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: true,
                        depth_compare: wgpu::CompareFunction::Greater,
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview: None,
                    cache: None,
                })
            };
            let trace_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("stage_ray_mask_wgsl"),
                source: wgpu::ShaderSource::Wgsl(ray_mask_wgsl().into()),
            });
            let trace = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("stage_trace_lighting"),
                layout: None,
                module: &trace_mod,
                entry_point: Some("trace_lighting"),
                compilation_options: Default::default(),
                cache: None,
            });
            let trace_layout = trace.get_bind_group_layout(0);
            let depth_opaque = depth_pipeline(false);
            let depth_cutout = depth_pipeline(true);
            let renderer = RayRenderer {
                frame_layout,
                pipelines,
                depth_opaque,
                depth_cutout,
                trace,
                trace_layout,
                scene: None,
                cached_trace_bg: None,
            };
            if let Some(error) = block_on(device.pop_error_scope()) {
                tracing::warn!(%error, "Hardware ray tracing pipeline unavailable");
                None
            } else {
                Some(renderer)
            }
        } else {
            None
        };

        let gizmo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stage_gizmo_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &gizmo_mod,
                entry_point: Some("vs_gizmo"),
                buffers: &[GizmoVertex::buffer_layout()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &gizmo_mod,
                entry_point: Some("fs_gizmo"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let particle_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_particle_pl"),
            bind_group_layouts: &[&frame_shadow_bgl, &skin_bgl],
            push_constant_ranges: &[],
        });
        let add_share = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let mask_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stage_mask_pipeline"),
            layout: Some(&particle_layout),
            vertex: wgpu::VertexState {
                module: &entity_vertex,
                entry_point: Some("vs_entity"),
                buffers: &[EntityVertex::buffer_layout()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &entity_vertex,
                entry_point: Some("fs_entity_mask"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: add_share,
                        alpha: add_share,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Equal,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stage_particle_pipeline"),
            layout: Some(&particle_layout),
            vertex: wgpu::VertexState {
                module: &entity_vertex,
                entry_point: Some("vs_entity"),
                buffers: &[EntityVertex::buffer_layout()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &entity_vertex,
                entry_point: Some("fs_entity"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Greater,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_post_pl"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });

        let lut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_lut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let lut_bind_group = lut_bind_group(device, queue, &lut_bgl, &linear_sampler, None);
        let lut_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_tonemap_pl"),
            bind_group_layouts: &[&post_bgl, &lut_bgl],
            push_constant_ranges: &[],
        });

        let make_blended_post = |label: &str,
                                 entry: &str,
                                 format: wgpu::TextureFormat,
                                 blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(if entry == "fs_tonemap_sdr" {
                    &lut_layout
                } else {
                    &post_layout
                }),
                vertex: wgpu::VertexState {
                    module: &post_mod,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_mod,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        let make_post = |label: &str, entry: &str, format: wgpu::TextureFormat| {
            make_blended_post(label, entry, format, None)
        };

        let bloom_bright_pipeline = make_post(
            "stage_bloom_bright",
            "fs_bloom_bright",
            wgpu::TextureFormat::Rgba16Float,
        );
        let bloom_down_pipeline = make_post(
            "stage_bloom_down",
            "fs_bloom_down",
            wgpu::TextureFormat::Rgba16Float,
        );
        let blend = |src_factor, dst_factor| {
            let component = wgpu::BlendComponent {
                src_factor,
                dst_factor,
                operation: wgpu::BlendOperation::Add,
            };
            Some(wgpu::BlendState {
                color: component,
                alpha: component,
            })
        };
        let bloom_up_pipeline = make_blended_post(
            "stage_bloom_up",
            "fs_bloom_up",
            wgpu::TextureFormat::Rgba16Float,
            blend(
                wgpu::BlendFactor::Constant,
                wgpu::BlendFactor::OneMinusConstant,
            ),
        );
        let accumulate_pipeline = make_blended_post(
            "stage_accumulate",
            "fs_accumulate",
            wgpu::TextureFormat::Rgba16Float,
            blend(wgpu::BlendFactor::One, wgpu::BlendFactor::One),
        );
        let resolve_pipeline = make_post(
            "stage_resolve_samples",
            "fs_resolve",
            wgpu::TextureFormat::Rgba16Float,
        );
        let hdr_composite_pipeline = make_post(
            "stage_hdr_composite",
            "fs_composite_hdr",
            wgpu::TextureFormat::Rgba16Float,
        );
        let sdr_tonemap_pipeline = make_post(
            "stage_sdr_tonemap",
            "fs_tonemap_sdr",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let fxaa_viewport_pipeline =
            make_post("stage_fxaa_viewport", "fs_fxaa", sdr_surface_format);
        let fxaa_offscreen_pipeline = make_post(
            "stage_fxaa_offscreen",
            "fs_fxaa",
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let default_atlas = AtlasUpload::default_procedural();
        let atlas_gpu =
            Self::build_atlas_gpu(device, queue, &atlas_bgl, &atlas_sampler, &default_atlas);
        let skin_gpu = Self::build_skin_bank_gpu(device, queue, &skin_bgl, &skin_sampler, &[]);

        let mut this = Self {
            sdr_surface_format,
            arena: ChunkGpuArena::new(4096),
            stats: RendererStats::default(),
            frame_uniform_buf,
            shadow_pass_bufs,
            shadow_pass_bgs,
            blur_bright_buf,
            shadow_map,
            shadow_sampler,
            linear_sampler,
            atlas_sampler,
            skin_sampler,
            frame_shadow_bgl,
            frame_shadow_bg,
            atlas_bgl,
            skin_bgl,
            post_bgl,
            atlas_gpu,
            skin_gpu,
            shadow_opaque_pipeline,
            shadow_cutout_pipeline,
            shadow_entity_pipeline,
            sky_pipeline,
            raster_pipelines,
            ray_renderer,
            ray_active: false,
            ray_build_pending: false,
            particle_anchors: HashMap::new(),
            pt_worker: None,
            pt_chunk_kinds: HashMap::new(),
            pt_prev_view_proj: None,
            pt_prev_inv_view_proj: None,
            pt_prev_camera_pos: None,
            pt_frame_index: 0,
            pt_upload_buf: Vec::new(),
            pt_accum_frames: 0,
            pt_accum_samples: 0,
            pt_target_samples: 64,
            pt_accum_key: 0,
            pt_accum_size: (0, 0),
            pt_scene_rev: 0,
            pt_displayed: None,
            pt_on_screen: false,
            pt_submitted: 0,
            pt_generation: 0,
            pt_in_flight: false,
            pt_entities_cleared: true,
            pt_last_stats: None,
            pt_last_render_ms: 0.0,
            pt_last_launch: None,
            last_render_ms: 0.0,
            scene_depth_bgl,
            gizmo_pipeline,
            particle_pipeline,
            mask_pipeline,
            bloom_bright_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            accumulate_pipeline,
            resolve_pipeline,
            hdr_composite_pipeline,
            sdr_tonemap_pipeline,
            lut_bgl,
            lut_bind_group,
            lut: None,
            fxaa_viewport_pipeline,
            fxaa_offscreen_pipeline,
            entity_vb: None,
            entity_vb_cap: 0,
            entity_ib: None,
            entity_ib_cap: 0,
            entity_index_count: 0,
            entity_group_ends: [0; 2],
            particle_vb: None,
            particle_vb_cap: 0,
            particle_ib: None,
            particle_ib_cap: 0,
            particle_index_count: 0,
            gizmo_vb: None,
            gizmo_vb_cap: 0,
            gizmo_vert_count: 0,
            targets: None,
        };
        this.ensure_targets(device, 64, 64);
        this
    }

    fn upload_mipmapped_rgba_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        format: wgpu::TextureFormat,
        mips: &[(u32, u32, Vec<u8>)],
    ) -> wgpu::Texture {
        let (w0, h0, _) = mips[0];
        let mip_count = mips.len().max(1) as u32;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w0.max(1),
                height: h0.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (lvl, (mw, mh, data)) in mips.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: lvl as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * (*mw).max(1)),
                    rows_per_image: Some((*mh).max(1)),
                },
                wgpu::Extent3d {
                    width: (*mw).max(1),
                    height: (*mh).max(1),
                    depth_or_array_layers: 1,
                },
            );
        }
        tex
    }

    fn build_atlas_gpu(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas_bgl: &wgpu::BindGroupLayout,
        atlas_sampler: &wgpu::Sampler,
        atlas: &AtlasUpload,
    ) -> AtlasGpuResources {
        let max_dim_mips = (atlas.width.min(atlas.height).max(1).ilog2() + 1).min(ATLAS_MIP_LEVELS);
        let mip_count = max_dim_mips.max(1);

        let albedo_mips = generate_per_tile_atlas_mips(atlas, &atlas.albedo_rgba, true, mip_count);
        let albedo_tex = Self::upload_mipmapped_rgba_tex(
            device,
            queue,
            "stage_atlas_albedo_mips",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &albedo_mips,
        );

        let (normal_tex, has_normal) = if let Some(norm) = &atlas.normal_rgba {
            let norm_mips = generate_per_tile_atlas_mips(atlas, norm, false, mip_count);
            (
                Self::upload_mipmapped_rgba_tex(
                    device,
                    queue,
                    "stage_atlas_normal_mips",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &norm_mips,
                ),
                1.0_f32,
            )
        } else {
            let flat = vec![(1u32, 1u32, vec![128u8, 128, 255, 255])];
            (
                Self::upload_mipmapped_rgba_tex(
                    device,
                    queue,
                    "stage_atlas_normal_dummy",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &flat,
                ),
                0.0_f32,
            )
        };

        let (specular_tex, has_spec) = if let Some(spec) = &atlas.specular_rgba {
            let spec_mips = generate_per_tile_atlas_mips(atlas, spec, false, mip_count);
            (
                Self::upload_mipmapped_rgba_tex(
                    device,
                    queue,
                    "stage_atlas_specular_mips",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &spec_mips,
                ),
                1.0_f32,
            )
        } else {
            let dummy = vec![(1u32, 1u32, vec![48u8, 0, 0, 255])];
            (
                Self::upload_mipmapped_rgba_tex(
                    device,
                    queue,
                    "stage_atlas_spec_dummy",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &dummy,
                ),
                0.0_f32,
            )
        };

        let albedo_view = albedo_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let normal_view = normal_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let specular_view = specular_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage_atlas_bg"),
            layout: atlas_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(atlas_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&specular_view),
                },
            ],
        });

        AtlasGpuResources {
            _albedo_tex: albedo_tex,
            _normal_tex: normal_tex,
            _specular_tex: specular_tex,
            bind_group,
            atlas_info: [
                atlas.width as f32,
                atlas.height as f32,
                atlas.tile_size as f32,
                atlas.padding as f32,
            ],
            atlas_grid: [
                atlas.tile_stride as f32,
                atlas.cols.max(1) as f32,
                has_normal,
                has_spec,
            ],
        }
    }

    fn build_skin_bank_gpu(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        skin_bgl: &wgpu::BindGroupLayout,
        skin_sampler: &wgpu::Sampler,
        skins: &[PlayerSkinUpload],
    ) -> SkinBankGpuResources {
        const SKIN_BYTES: usize = 64 * 64 * 4;
        let mut layers: Vec<Vec<u8>> = vec![
            generate_procedural_steve_skin(),
            generate_procedural_alex_skin(),
        ];
        let mut lookup: HashMap<String, u32> = HashMap::new();
        lookup.insert("steve".into(), 0);
        lookup.insert("alex".into(), 1);

        for s in skins {
            if s.rgba.len() != SKIN_BYTES {
                continue;
            }
            let k = s.key.to_ascii_lowercase();
            if k == "steve" {
                layers[0] = s.rgba.clone();
            } else if k == "alex" {
                layers[1] = s.rgba.clone();
            } else if let Some(&existing) = lookup.get(&k) {
                layers[existing as usize] = s.rgba.clone();
            } else {
                let idx = layers.len() as u32;
                layers.push(s.rgba.clone());
                lookup.insert(k, idx);
            }
        }

        let next_layer = layers.len() as u32;
        // Pre-allocate headroom in the skin array texture so new player skins upload incrementally.
        let capacity = next_layer.max(64).next_power_of_two();
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stage_player_skins_array"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: capacity,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        for (i, rgba) in layers.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(64 * 4),
                    rows_per_image: Some(64),
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
            );
        }

        let view = tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("stage_player_skins_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(capacity),
            ..Default::default()
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage_player_skins_bg"),
            layout: skin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(skin_sampler),
                },
            ],
        });

        let mut cpu_layers = Vec::with_capacity(layers.len() * SKIN_BYTES);
        for rgba in &layers {
            cpu_layers.extend_from_slice(rgba);
        }

        SkinBankGpuResources {
            skin_array_tex: tex,
            capacity,
            bind_group,
            lookup,
            next_layer,
            cpu_layers,
            cpu_dirty: true,
        }
    }

    /// Replaces the GPU texture atlas (regenerating bleed-free 5-level per-tile mipmaps).
    pub fn upload_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        atlas: &AtlasUpload,
    ) {
        self.atlas_gpu =
            Self::build_atlas_gpu(device, queue, &self.atlas_bgl, &self.atlas_sampler, atlas);
        if let Some(worker) = &self.pt_worker {
            worker.upload_atlas(atlas.clone());
        }
        self.pt_scene_rev = self.pt_scene_rev.wrapping_add(1);
    }

    /// Uploads 64x64 player skin textures (`"steve"`, `"alex"`, and any custom player skin hashes).
    /// Incrementally writes new/updated skins into the pre-allocated array texture without
    /// rebuilding the entire texture array until capacity is exceeded.
    pub fn upload_player_skins(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        skins: &[PlayerSkinUpload],
    ) {
        const SKIN_BYTES: usize = 64 * 64 * 4;
        let new_count = skins
            .iter()
            .filter(|s| s.rgba.len() == SKIN_BYTES)
            .filter(|s| {
                let k = s.key.to_ascii_lowercase();
                !self.skin_gpu.lookup.contains_key(&k)
            })
            .count() as u32;

        if self.skin_gpu.next_layer + new_count > self.skin_gpu.capacity {
            self.skin_gpu =
                Self::build_skin_bank_gpu(device, queue, &self.skin_bgl, &self.skin_sampler, skins);
            return;
        }

        for s in skins {
            if s.rgba.len() != SKIN_BYTES {
                continue;
            }
            let k = s.key.to_ascii_lowercase();
            let layer_idx = if let Some(&existing) = self.skin_gpu.lookup.get(&k) {
                existing
            } else {
                let idx = self.skin_gpu.next_layer;
                self.skin_gpu.next_layer += 1;
                self.skin_gpu.lookup.insert(k, idx);
                idx
            };
            let byte_off = (layer_idx as usize) * SKIN_BYTES;
            if byte_off + SKIN_BYTES > self.skin_gpu.cpu_layers.len() {
                self.skin_gpu.cpu_layers.resize(byte_off + SKIN_BYTES, 0);
            }
            self.skin_gpu.cpu_layers[byte_off..byte_off + SKIN_BYTES].copy_from_slice(&s.rgba);
            self.skin_gpu.cpu_dirty = true;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.skin_gpu.skin_array_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer_idx,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &s.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(64 * 4),
                    rows_per_image: Some(64),
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    pub fn upload_chunk(&mut self, device: &wgpu::Device, upload: ChunkMeshUpload, cam_pos: Vec3) {
        self.arena.upload_ref(device, &upload, cam_pos);
        self.upload_traced_chunk(upload);
    }

    /// Uploads to the renderers that the live viewport uses.
    pub fn upload_live_chunk(
        &mut self,
        device: &wgpu::Device,
        upload: ChunkMeshUpload,
        cam_pos: Vec3,
        backends: LiveBackends,
    ) {
        let traced = backends.path_tracer && self.pt_worker.is_some();
        if backends.raster || !traced {
            self.arena.upload_ref(device, &upload, cam_pos);
        }
        if traced {
            self.upload_traced_chunk(upload);
        } else {
            self.update_anchors(&upload);
        }
    }

    fn update_anchors(&mut self, upload: &ChunkMeshUpload) {
        if matches!(upload.kind, MeshKind::Full) {
            self.particle_anchors.insert(
                (upload.cx, upload.cz),
                extract_chunk_particle_anchors(upload),
            );
        }
    }

    fn upload_traced_chunk(&mut self, upload: ChunkMeshUpload) {
        self.update_anchors(&upload);
        if let Some(worker) = &self.pt_worker {
            self.pt_chunk_kinds
                .insert((upload.cx, upload.cz), upload.kind);
            worker.upsert_chunk(upload);
            self.pt_scene_rev = self.pt_scene_rev.wrapping_add(1);
        }
    }

    /// Current scene revision, revision last displayed, and worker counters.
    pub fn viewport_profile(&self) -> (u64, Option<u64>, [usize; 5]) {
        (
            self.pt_scene_rev,
            self.pt_displayed,
            self.pt_worker.as_ref().map_or([0; 5], PtWorker::profile),
        )
    }

    pub fn pending_pt_bytes(&self) -> usize {
        self.pt_worker.as_ref().map_or(0, PtWorker::pending_bytes)
    }

    pub fn remove_chunk(&mut self, cx: i32, cz: i32) {
        self.particle_anchors.remove(&(cx, cz));
        self.pt_chunk_kinds.remove(&(cx, cz));
        if let Some(worker) = &self.pt_worker {
            worker.remove_chunk(cx, cz);
            self.pt_scene_rev = self.pt_scene_rev.wrapping_add(1);
        }
        self.arena.remove_chunk(cx, cz);
    }

    /// Removes only the specified mesh tier (`Full` or `Lod`) at `(cx, cz)`.
    pub fn remove_chunk_kind(&mut self, cx: i32, cz: i32, kind: MeshKind) {
        if matches!(kind, MeshKind::Full) {
            self.particle_anchors.remove(&(cx, cz));
        }
        // Only remove from the path tracer when this tier is the one currently stored there;
        // otherwise a newer replacement already atomically superseded it.
        if let Some(worker) = &self.pt_worker
            && self.pt_chunk_kinds.get(&(cx, cz)) == Some(&kind)
        {
            self.pt_chunk_kinds.remove(&(cx, cz));
            worker.remove_chunk(cx, cz);
            self.pt_scene_rev = self.pt_scene_rev.wrapping_add(1);
        }
        self.arena.remove_chunk_kind(cx, cz, kind);
    }

    pub fn clear_chunks(&mut self) {
        self.particle_anchors.clear();
        self.clear_backends(LiveBackends {
            raster: true,
            path_tracer: true,
        });
    }

    /// Frees the terrain of one or both renderers.
    pub fn clear_backends(&mut self, backends: LiveBackends) {
        if backends.raster {
            self.arena.clear();
            if let Some(renderer) = &mut self.ray_renderer {
                renderer.scene = None;
                renderer.cached_trace_bg = None;
            }
        }
        if !backends.path_tracer {
            return;
        }
        if let Some(worker) = &self.pt_worker {
            worker.clear_chunks();
        }
        self.pt_chunk_kinds.clear();
        self.pt_scene_rev = self.pt_scene_rev.wrapping_add(1);
        self.pt_generation = self.pt_generation.wrapping_add(1);
        // A previous render may still be queued. Keep its slot until we
        // receive and discard its old-generation result.
        self.pt_prev_view_proj = None;
        self.pt_prev_inv_view_proj = None;
        self.pt_prev_camera_pos = None;
        self.pt_accum_frames = 0;
        self.pt_accum_samples = 0;
        self.pt_accum_key = 0;
        self.pt_accum_size = (0, 0);
        self.pt_entities_cleared = true;
        self.pt_displayed = None;
        self.pt_last_stats = None;
        self.pt_last_launch = None;
    }

    pub fn supports_ray_tracing(&self) -> bool {
        self.ray_renderer.is_some()
    }

    /// Attaches an external hardware path tracer backend (e.g. `stage_nvidia::OptixPathTracer`)
    /// running on a dedicated background worker thread.
    pub fn set_path_tracer(&mut self, backend: Option<Box<dyn PathTracerBackend>>) {
        if let Some(old) = self.pt_worker.take() {
            old.shutdown();
        }
        self.pt_worker = backend.map(PtWorker::spawn);
        self.pt_chunk_kinds.clear();
        self.pt_generation = self.pt_generation.wrapping_add(1);
        self.pt_in_flight = false;
        self.pt_prev_view_proj = None;
        self.pt_prev_inv_view_proj = None;
        self.pt_prev_camera_pos = None;
        self.pt_frame_index = 0;
        self.pt_accum_frames = 0;
        self.pt_accum_samples = 0;
        self.pt_accum_key = 0;
        self.pt_accum_size = (0, 0);
        self.pt_entities_cleared = true;
        self.pt_displayed = None;
        self.pt_last_stats = None;
        self.pt_last_render_ms = 0.0;
        self.pt_last_launch = None;
        self.skin_gpu.cpu_dirty = true;
    }

    /// Cleanly shuts down and joins the background path tracer worker thread so OptiX
    /// tears down safely before the wgpu device and window context exit.
    pub fn detach_path_tracer(&mut self) {
        if let Some(worker) = self.pt_worker.take() {
            worker.shutdown();
        }
        self.pt_generation = self.pt_generation.wrapping_add(1);
        self.pt_in_flight = false;
        self.pt_prev_view_proj = None;
        self.pt_prev_inv_view_proj = None;
        self.pt_prev_camera_pos = None;
        self.pt_frame_index = 0;
        self.pt_accum_frames = 0;
        self.pt_accum_samples = 0;
        self.pt_accum_key = 0;
        self.pt_accum_size = (0, 0);
        self.pt_entities_cleared = true;
        self.pt_displayed = None;
        self.pt_last_stats = None;
        self.pt_last_render_ms = 0.0;
        self.pt_last_launch = None;
    }

    /// Time spent rendering the most recent viewport frame (milliseconds).
    pub fn last_render_ms(&self) -> f32 {
        self.last_render_ms
    }

    /// Stats reported by the most recent hardware path-traced frame, if any.
    pub fn pt_stats(&self) -> Option<PathTracerStats> {
        self.pt_last_stats
    }

    pub fn supports_path_tracing(&self) -> bool {
        self.pt_worker.is_some()
    }

    /// Returns `true` while the viewport path tracer is progressively refining a still frame.
    pub fn pt_is_converging(&self) -> bool {
        self.pt_worker.is_some()
            && (self.pt_in_flight
                || (self.pt_accum_frames > 0
                    && self.pt_accum_samples < self.pt_target_samples.max(1)))
    }

    /// Returns `(current_samples, target_samples)` for the Blender-style sample progress HUD.
    pub fn pt_progress(&self) -> Option<(u32, u32)> {
        if self.pt_worker.is_some() && self.pt_target_samples > 0 {
            Some((
                self.pt_accum_samples.min(self.pt_target_samples),
                self.pt_target_samples,
            ))
        } else {
            None
        }
    }

    /// Builds a lightweight `ParticleContext` from loaded chunks near `cam_pos`.
    fn build_particle_context(&self, cam_pos: Vec3) -> ParticleContext {
        let mut ctx = ParticleContext::default();
        if self.particle_anchors.is_empty() {
            return ctx;
        }
        let cam_cx = (cam_pos.x / 16.0).floor() as i32;
        let cam_cz = (cam_pos.z / 16.0).floor() as i32;
        const RADIUS_CHUNKS: i32 = 4;
        for dz in -RADIUS_CHUNKS..=RADIUS_CHUNKS {
            for dx in -RADIUS_CHUNKS..=RADIUS_CHUNKS {
                if let Some(a) = self.particle_anchors.get(&(cam_cx + dx, cam_cz + dz)) {
                    ctx.has_land |= a.has_land;
                    ctx.has_water |= a.has_water;
                    ctx.leaf_anchors.extend_from_slice(&a.leaf_anchors);
                    ctx.emissive_anchors.extend_from_slice(&a.emissive_anchors);
                    ctx.land_anchors.extend_from_slice(&a.land_anchors);
                }
            }
        }
        ctx
    }

    /// Builds a `PtRenderRequest` snapshot on the UI thread for the background worker.
    fn build_pt_render_request(
        &mut self,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
        config: &mut PathTracerConfig,
        generation: u64,
    ) -> PtRenderRequest {
        let particle_ctx = self.build_particle_context(frame.camera.position);
        let particles = build_particle_mesh_with_context(
            frame.camera.position.to_array(),
            frame.camera.right().to_array(),
            frame.camera.up().to_array(),
            frame.time_secs,
            &frame.look.weather,
            &frame.look.wind,
            &frame.look.particles,
            Some(&particle_ctx),
        );

        let has_entities = !(frame.entities.is_empty() && particles.is_empty());
        let (mut ent_verts, mut ent_inds) = if !has_entities || frame.entities.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            build_entity_geometry(&frame.entities, frame.time_secs, &self.skin_gpu.lookup)
        };
        if !particles.is_empty() {
            let base_v = ent_verts.len() as u32;
            ent_verts.extend_from_slice(&particles.vertices);
            ent_inds.extend(particles.indices.iter().map(|&idx| idx + base_v));
        }
        let skin_atlas_rgba =
            if has_entities && self.skin_gpu.cpu_dirty && self.skin_gpu.next_layer > 0 {
                self.skin_gpu.cpu_dirty = false;
                Some(self.skin_gpu.cpu_layers.clone())
            } else {
                None
            };
        let skin_count = if skin_atlas_rgba.is_some() {
            self.skin_gpu.next_layer
        } else {
            0
        };

        let aspect = width as f32 / height.max(1) as f32;
        let view = frame.camera.view_matrix();
        let proj = reversed_camera_projection(
            frame.camera.fov_deg,
            aspect,
            frame.near_plane,
            frame.far_plane,
        );
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let prev_vp = self.pt_prev_view_proj.unwrap_or(view_proj);
        let prev_inv_vp = self.pt_prev_inv_view_proj.unwrap_or(inv_view_proj);
        let prev_cam_pos = self.pt_prev_camera_pos.unwrap_or(frame.camera.position);
        if self.pt_prev_view_proj.is_none() {
            config.reset_history = true;
        }
        config.frame_index = self.pt_frame_index;

        let sky = sky_frame(&frame.look, frame.sky_time);
        let pt_cfg = &frame.look.path_tracer;
        let weather_kind = match frame.look.weather.kind {
            stage_types::WeatherKind::Clear => 0u32,
            stage_types::WeatherKind::Rain => 1u32,
            stage_types::WeatherKind::Storm => 2u32,
            stage_types::WeatherKind::Snow => 3u32,
        };
        let params = PathTracerFrameParams {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            prev_inv_view_proj: prev_inv_vp.to_cols_array_2d(),
            camera_pos: frame.camera.position.to_array(),
            prev_camera_pos: prev_cam_pos.to_array(),
            time_secs: frame.time_secs,
            sun_dir: sky.light_dir.to_array(),
            sun_intensity: sky.light_intensity,
            sun_color: sky.light_color,
            sky: sky.rows,
            weather_rain: frame.look.weather_rain,
            sky_zenith: sky.zenith,
            fog_density: frame.look.fog_density,
            sky_horizon: sky.horizon,
            exposure_ev: frame.look.exposure_ev,
            water_reflection: frame.look.water_reflection,
            water_caustics: frame.look.water_caustics,
            vanilla: frame.look.style == stage_types::VisualStyle::Vanilla,
            light_mix: std::array::from_fn(|i| frame.look.lights.strength[i].clamp(0.0, 16.0)),
            cloud_coverage: frame.look.cloud_coverage,
            cloud_density: frame.look.cloud_density,
            dof_enabled: pt_cfg.dof_enabled,
            dof_f_stop: pt_cfg.dof_f_stop,
            dof_focal_distance: pt_cfg.dof_focal_distance,
            dof_aperture_blades: pt_cfg.dof_aperture_blades,
            adaptive_sampling: pt_cfg.adaptive_sampling,
            adaptive_threshold: pt_cfg.adaptive_threshold,
            bloom_intensity: 0.0, // Applied once by wgpu's encode_bloom (skipped in Vanilla).
            bloom_threshold: pt_cfg.bloom_threshold,
            caustics_strength: pt_cfg.caustics_strength,
            volumetric_fog_steps: pt_cfg.volumetric_fog_steps,
            god_rays: frame.look.god_rays,
            motion_blur_shutter: pt_cfg.motion_blur_shutter,
            weather_kind,
            weather_intensity: frame.look.weather.intensity,
            wetness: frame.look.weather.wetness,
            puddle_coverage: frame.look.weather.puddle_coverage,
            wave_height: frame.look.waves.height,
            wave_choppiness: frame.look.waves.choppiness,
            wave_speed: frame.look.waves.speed,
            wind_strength: frame.look.wind.strength,
            wind_direction_deg: frame.look.wind.direction_deg,
            wind_gustiness: frame.look.wind.gustiness,
        };

        self.pt_prev_view_proj = Some(view_proj);
        self.pt_prev_inv_view_proj = Some(inv_view_proj);
        self.pt_prev_camera_pos = Some(frame.camera.position);
        self.pt_frame_index = self.pt_frame_index.wrapping_add(1);
        self.pt_last_launch = Some(std::time::Instant::now());
        self.pt_entities_cleared = !has_entities;

        PtRenderRequest {
            generation,
            width,
            height,
            params,
            config: *config,
            entities: ent_verts,
            entity_indices: ent_inds,
            skin_atlas_rgba,
            skin_count,
            has_entities,
            added_samples: config.spp,
            progressive: config.accumulate,
            readback: true,
        }
    }

    /// Renders a frame synchronously using the background path tracer worker into `out_rgba16f`
    /// (`width * height * 4` IEEE 754 f16 bits). Pass an empty slice to accumulate without
    /// converting or copying the intermediate image back to the CPU.
    pub fn render_path_traced_rgba16f(
        &mut self,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
        config: &mut PathTracerConfig,
        out_rgba16f: &mut [u16],
    ) -> Result<PathTracerStats> {
        if self.pt_worker.is_none() {
            anyhow::bail!("No path tracer backend attached");
        }
        self.pt_generation = self.pt_generation.wrapping_add(1);
        let req_gen = self.pt_generation;
        let mut req = self.build_pt_render_request(width, height, frame, config, req_gen);
        req.readback = !out_rgba16f.is_empty();
        let res = self.pt_worker.as_ref().unwrap().render_sync(req)?;
        if let Some(err) = res.err {
            anyhow::bail!("{err}");
        }
        let stats = res.stats.unwrap_or_default();
        self.pt_last_render_ms = res.render_ms;
        self.last_render_ms = res.render_ms;
        self.pt_last_stats = Some(stats);
        let copy_len = out_rgba16f.len().min(res.buf.len());
        out_rgba16f[..copy_len].copy_from_slice(&res.buf[..copy_len]);
        Ok(stats)
    }

    #[cfg(test)]
    pub(crate) fn ray_tracing_active(&self) -> bool {
        self.ray_active
    }

    pub fn ray_build_pending(&self) -> bool {
        self.ray_build_pending
    }

    pub fn set_vram_budget_mb(&mut self, mb: u32) {
        self.arena.set_vram_budget_mb(mb);
    }

    /// Terrain memory of the attached path tracer.
    pub fn pt_usage(&self) -> Option<PtUsage> {
        self.pt_worker.as_ref().map(PtWorker::usage)
    }

    /// Converts the VRAM setting into a size of uploaded meshes that fits every given renderer.
    pub fn mesh_budget_bytes(&self, backends: LiveBackends) -> usize {
        let budget = self.arena.vram_budget_bytes();
        // The arena drops chunks at its budget. Stay below while old and new detail overlap.
        let raster = (budget / 20 * 17) as usize;
        match self.pt_usage().filter(|_| backends.path_tracer) {
            Some(usage) if backends.raster => usage.mesh_budget(budget).min(raster),
            Some(usage) => usage.mesh_budget(budget),
            None => raster,
        }
    }

    /// Chunks the given renderers could not keep since the last call.
    pub fn take_lost_chunks(&mut self, backends: LiveBackends) -> Vec<(i32, i32, MeshKind)> {
        let mut lost = self.arena.take_evicted();
        if let Some(worker) = self.pt_worker.as_ref().filter(|_| backends.path_tracer) {
            // Path traced exports fill the arena only as a fallback. Restoring what it drops
            // would mesh and upload the same chunks again for every frame.
            if !backends.raster {
                lost.clear();
            }
            for chunk in worker.take_lost() {
                if !lost.contains(&chunk) {
                    lost.push(chunk);
                }
            }
        }
        lost
    }

    /// Sets the width of each shadow cascade in texels, clamped to what the GPU supports.
    pub fn set_shadow_resolution(&mut self, device: &wgpu::Device, texels: u32) {
        let limit = device.limits().max_texture_dimension_2d.min(8192);
        let size = texels.clamp(1024.min(limit), limit);
        if size == self.shadow_map.size {
            return;
        }
        self.shadow_map = ShadowMap::new(device, size);
        self.frame_shadow_bg = self.shadow_map.frame_bind_group(
            device,
            &self.frame_shadow_bgl,
            &self.frame_uniform_buf,
            &self.shadow_sampler,
        );
        // The ray-tracing bind group also refers to the shadow map.
        self.targets = None;
    }

    pub fn stats(&self) -> RendererStats {
        self.stats
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(16);
        let h = height.max(16);
        if let Some(t) = &self.targets
            && t.width == w
            && t.height == h
        {
            return;
        }

        let make_tex = |label: &str,
                        tw: u32,
                        th: u32,
                        format: wgpu::TextureFormat,
                        extra: wgpu::TextureUsages| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: tw.max(1),
                    height: th.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | extra,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (hdr_scene_tex, hdr_scene_view) = make_tex(
            "stage_hdr_scene",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        );
        let (hdr_composite_tex, hdr_composite_view) = make_tex(
            "stage_hdr_composite",
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::COPY_SRC,
        );
        let (sdr_tonemapped_tex, sdr_tonemapped_view) = make_tex(
            "stage_sdr_tonemapped",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::empty(),
        );
        let (sdr_offscreen_tex, sdr_offscreen_view) = make_tex(
            "stage_sdr_offscreen",
            w,
            h,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::COPY_SRC,
        );
        let (depth_tex, depth_view) = make_tex(
            "stage_scene_depth",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::COPY_SRC,
        );

        let scene_depth_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage_scene_depth_bg"),
            layout: &self.scene_depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            }],
        });
        let ray_mask = self.ray_renderer.as_ref().map(|renderer| {
            let (_, view) = make_tex(
                "stage_ray_mask",
                w.div_ceil(2),
                h.div_ceil(2),
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING,
            );
            let frame = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stage_ray_frame"),
                layout: &renderer.frame_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_map.array_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            });
            RayMaskTargets { view, frame }
        });

        let make_post_bg = |label: &str,
                            blur_buf: &wgpu::Buffer,
                            primary: &wgpu::TextureView,
                            secondary: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.post_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: blur_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(primary),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(secondary),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            })
        };

        let bg_scene = make_post_bg(
            "stage_bg_scene",
            &self.blur_bright_buf,
            &hdr_scene_view,
            &hdr_scene_view,
        );
        let mut bloom = Vec::with_capacity(BLOOM_LEVELS);
        let (mut level_w, mut level_h) = ((w / 2).max(8), (h / 2).max(8));
        loop {
            let (_, view) = make_tex(
                "stage_bloom_level",
                level_w,
                level_h,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::empty(),
            );
            let bind_group =
                make_post_bg("stage_bg_bloom_level", &self.blur_bright_buf, &view, &view);
            bloom.push(BloomLevel {
                view,
                bind_group,
                height: level_h,
            });
            if bloom.len() >= BLOOM_LEVELS || level_h.min(level_w) / 2 < BLOOM_COARSEST_HEIGHT {
                break;
            }
            level_w /= 2;
            level_h /= 2;
        }
        let bg_composite = make_post_bg(
            "stage_bg_composite",
            &self.blur_bright_buf,
            &hdr_scene_view,
            &bloom[0].view,
        );
        let bg_fxaa = make_post_bg(
            "stage_bg_fxaa",
            &self.blur_bright_buf,
            &sdr_tonemapped_view,
            &sdr_tonemapped_view,
        );

        self.targets = Some(RenderTargets {
            width: w,
            height: h,
            _hdr_scene_tex: hdr_scene_tex,
            hdr_scene_view,
            hdr_composite_tex,
            hdr_composite_view,
            _sdr_tonemapped_tex: sdr_tonemapped_tex,
            sdr_tonemapped_view,
            sdr_offscreen_tex,
            sdr_offscreen_view,
            _depth_tex: depth_tex,
            depth_view,
            scene_depth_bg,
            ray_mask,
            accumulation: None,
            passes: None,
            bloom,
            bg_scene,
            bg_composite,
            bg_fxaa,
        });
    }

    /// Encodes one frame for the viewport: shadows, the HDR scene, bloom, and SDR tone mapping.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_viewport(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
        fxaa_convert_to_linear: bool,
    ) {
        let sample = SceneSample {
            camera: frame.camera,
            time_secs: frame.time_secs,
            jitter: [0.0; 2],
            lens: [0.0; 2],
            texture_footprint: 1.0,
            first: true,
            mask_weight: None,
            first_mask: false,
        };
        if frame.look.renderer == RenderMode::PathTracing && self.pt_worker.is_some() {
            self.ensure_targets(device, width, height);
            let w = self.targets.as_ref().unwrap().width;
            let h = self.targets.as_ref().unwrap().height;

            // 1. Non-blocking harvest of any completed HDR buffer from the background PT worker.
            let maybe_res = self.pt_worker.as_ref().and_then(|wk| wk.try_recv_latest());
            if let Some(res) = maybe_res {
                self.pt_in_flight = false;
                if res.generation == self.pt_generation && res.width == w && res.height == h {
                    if let Some(err) = res.err {
                        tracing::warn!("Viewport path trace failed: {err}");
                    } else if res.buf.len() == (w as usize) * (h as usize) * 4 {
                        let targets = self.targets.as_ref().unwrap();
                        queue.write_texture(
                            targets._hdr_scene_tex.as_image_copy(),
                            bytemuck::cast_slice(&res.buf),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(w * 8),
                                rows_per_image: Some(h),
                            },
                            wgpu::Extent3d {
                                width: w,
                                height: h,
                                depth_or_array_layers: 1,
                            },
                        );
                        // The preview is not accumulated by OptiX. Start the
                        // count at the first progressive pass, then include
                        // every pass even when each one adds just one sample.
                        self.pt_accum_samples = if res.progressive && self.pt_accum_frames > 1 {
                            self.pt_accum_samples.saturating_add(res.added_samples)
                        } else {
                            res.added_samples
                        };
                        self.pt_accum_frames = self.pt_accum_frames.saturating_add(1);
                        self.pt_displayed = Some(self.pt_submitted);
                        self.pt_last_stats = res.stats;
                        self.pt_last_render_ms = res.render_ms;
                        self.last_render_ms = res.render_ms;
                    }
                }
            }

            // 2. Hash EVERY camera, look, PT, weather, wave, wind, particle, and entity parameter
            //    so any Inspector slider change immediately cancels stale accumulation.
            let pt_cfg = frame.look.path_tracer;
            let sky = sky_frame(&frame.look, frame.sky_time);
            let max_samples = pt_cfg.max_samples.clamp(4, 512);
            let spp_per_pass = pt_cfg.spp_per_pass.clamp(1, 16);
            let max_bounces = pt_cfg.max_bounces.clamp(1, 8);
            self.pt_target_samples = max_samples;

            // A partial terrain preview is still useful at the same camera.
            // Track scene revisions separately so only camera/look changes
            // discard the frame, while any geometry change resets sampling.
            let mut key = 0u64;
            let mix = |k: &mut u64, bits: u64| {
                *k = k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(bits);
            };
            mix(&mut key, (w as u64) << 32 | h as u64);
            for v in [
                frame.camera.position.x,
                frame.camera.position.y,
                frame.camera.position.z,
                frame.camera.yaw_deg,
                frame.camera.pitch_deg,
                frame.camera.roll_deg,
                frame.camera.fov_deg,
                frame.look.time_of_day,
                frame.look.sun_elevation_deg,
                frame.look.sun_azimuth_deg,
                frame.look.weather_rain,
                frame.look.exposure_ev,
                frame.look.fog_density,
                frame.look.god_rays,
                frame.look.cloud_coverage,
                frame.look.cloud_density,
                frame.look.water_reflection,
                frame.look.water_caustics,
                pt_cfg.dof_f_stop,
                pt_cfg.dof_focal_distance,
                pt_cfg.adaptive_threshold,
                pt_cfg.bloom_intensity,
                pt_cfg.bloom_threshold,
                pt_cfg.caustics_strength,
                pt_cfg.motion_blur_shutter,
                frame.look.weather.intensity,
                frame.look.weather.wetness,
                frame.look.weather.puddle_coverage,
                frame.look.waves.height,
                frame.look.waves.choppiness,
                frame.look.waves.speed,
                frame.look.wind.strength,
                frame.look.wind.direction_deg,
                frame.look.wind.gustiness,
                frame.look.particles.density,
                frame.look.particles.rain,
                frame.look.particles.snow,
                frame.look.particles.embers,
                frame.look.particles.fireflies,
                frame.look.particles.dust,
                frame.look.particles.leaves,
                frame.look.particles.splashes,
            ] {
                mix(&mut key, v.to_bits() as u64);
            }
            for value in sky.rows.iter().flatten().chain(&sky.zenith) {
                mix(&mut key, value.to_bits() as u64);
            }
            for &s in &frame.look.lights.strength {
                mix(&mut key, s.to_bits() as u64);
            }
            mix(&mut key, u64::from(frame.look.custom_sun));
            mix(&mut key, frame.look.style as u64);
            mix(&mut key, u64::from(pt_cfg.denoiser));
            mix(&mut key, u64::from(pt_cfg.upscale_2x));
            mix(&mut key, u64::from(pt_cfg.denoise_still));
            mix(&mut key, u64::from(pt_cfg.adaptive_sampling));
            mix(&mut key, u64::from(max_bounces));
            mix(&mut key, u64::from(spp_per_pass));
            mix(&mut key, u64::from(max_samples));
            mix(&mut key, u64::from(pt_cfg.dof_enabled));
            mix(&mut key, u64::from(pt_cfg.dof_aperture_blades));
            mix(&mut key, u64::from(pt_cfg.volumetric_fog_steps));
            mix(&mut key, frame.look.weather.kind as u64);
            mix(&mut key, u64::from(frame.look.particles.enabled));
            mix(&mut key, u64::from(frame.look.particles.max_particles));
            mix(&mut key, frame.entities.len() as u64);
            for ent in &frame.entities {
                mix(&mut key, ent.id as u32 as u64);
                for c in ent.position {
                    mix(&mut key, c.to_bits() as u64);
                }
                mix(&mut key, ent.yaw_rad.to_bits() as u64);
                mix(&mut key, ent.pitch_rad.to_bits() as u64);
                mix(&mut key, u64::from(ent.sneaking));
                for part in &ent.parts {
                    mix(&mut key, Arc::as_ptr(&part.shape) as u64);
                    for value in part.transform.to_cols_array() {
                        mix(&mut key, value.to_bits() as u64);
                    }
                }
            }

            // After raster frames the picture on screen is not a path-traced one.
            let resumed = !std::mem::replace(&mut self.pt_on_screen, true);
            if resumed {
                self.pt_displayed = None;
            }
            let view_changed = resumed || key != self.pt_accum_key || self.pt_accum_size != (w, h);
            let moved = view_changed || self.pt_submitted != self.pt_scene_rev;
            if view_changed {
                self.pt_accum_key = key;
                self.pt_accum_size = (w, h);
                self.pt_generation = self.pt_generation.wrapping_add(1);
            }
            if moved {
                self.pt_accum_frames = 0;
                self.pt_accum_samples = 0;
            }

            // 3. Submit next async PT pass if the background worker is free and not yet converged.
            let converged = !moved && self.pt_accum_samples >= max_samples;
            // Limit intermediate IAS builds during heavy streaming. As soon
            // as the upload queue drains, render the complete scene immediately.
            let defer_preview = !view_changed
                && self.pt_displayed.is_some()
                && self.pending_pt_bytes() > 0
                && self
                    .pt_last_launch
                    .is_some_and(|t| t.elapsed().as_millis() < 600);
            if !self.pt_in_flight && !converged && !defer_preview {
                let progressive = !moved && self.pt_accum_frames >= 1;
                let can_upscale = pt_cfg.upscale_2x
                    && w >= 640
                    && h >= 360
                    && w.is_multiple_of(2)
                    && h.is_multiple_of(2);
                let use_denoise = if progressive {
                    pt_cfg.denoise_still && pt_cfg.denoiser
                } else {
                    pt_cfg.denoiser
                };
                let mut cfg = PathTracerConfig {
                    spp: if progressive { spp_per_pass } else { 1 },
                    max_bounces,
                    denoise: use_denoise,
                    temporal: !progressive && use_denoise,
                    upscale_2x: !progressive && use_denoise && can_upscale,
                    reset_history: !progressive,
                    frame_index: self.pt_frame_index,
                    accumulate: progressive,
                };
                let req = self.build_pt_render_request(w, h, frame, &mut cfg, self.pt_generation);
                if self
                    .pt_worker
                    .as_ref()
                    .is_some_and(|wk| wk.submit_render(req))
                {
                    self.pt_submitted = self.pt_scene_rev;
                    self.pt_in_flight = true;
                }
            }

            // 4. Always run the fast wgpu bloom/lens/tonemap pass on the latest completed HDR
            //    texture immediately so the egui UI runs smoothly at 60–144 FPS.
            self.write_pt_post_uniforms(queue, w, h, frame, fxaa_convert_to_linear);
            self.encode_bloom(encoder, frame);
            self.update_lut(device, queue, frame.lut.as_ref());
            self.encode_sdr_tonemap(encoder);
            return;
        }
        self.pt_on_screen = false;
        let raster_t0 = std::time::Instant::now();
        self.encode_scene(
            device,
            queue,
            encoder,
            width,
            height,
            frame,
            &sample,
            fxaa_convert_to_linear,
            true,
        );
        self.encode_bloom(encoder, frame);
        self.update_lut(device, queue, frame.lut.as_ref());
        self.encode_sdr_tonemap(encoder);
        self.last_render_ms = raster_t0.elapsed().as_secs_f32() * 1000.0;
    }

    /// Writes `frame_uniform_buf` for Path Tracing post-processing so bloom, lens effects
    /// (streaks, flares, vignette, chromatic aberration), color grading, exposure, tonemapper,
    /// and FXAA sRGB conversion match Raster mode identically.
    fn write_pt_post_uniforms(
        &self,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        frame: &RenderFrameParams,
        fxaa_convert_to_linear: bool,
    ) {
        let aspect = w as f32 / h.max(1) as f32;
        let sky = sky_frame(&frame.look, frame.sky_time);
        let vanilla = frame.look.style == stage_types::VisualStyle::Vanilla;
        let (zen, hor, sun_col, sun_int) = (
            sky.zenith,
            sky.horizon,
            sky.light_color,
            sky.light_intensity,
        );
        let sun_dir = sky.light_dir;
        let lens = frame.look.lens;
        let (streak_y, streak_x) = lens.streak_angle_deg.to_radians().sin_cos();
        let tm_id = match frame.look.tonemapper {
            TonemapperKind::AgxPunchy => 0.0,
            TonemapperKind::AcesFilmic => 1.0,
            TonemapperKind::KhronosPbrNeutral => 2.0,
            TonemapperKind::ReinhardExtended => 3.0,
            TonemapperKind::AgX => 4.0,
        };
        let uniforms = FrameUniforms {
            camera_pos_time: [
                frame.camera.position.x,
                frame.camera.position.y,
                frame.camera.position.z,
                frame.time_secs,
            ],
            sun_dir_tod: [sun_dir.x, sun_dir.y, sun_dir.z, frame.look.time_of_day],
            sun_color_intensity: [sun_col[0], sun_col[1], sun_col[2], sun_int],
            sky_zenith_rain: [zen[0], zen[1], zen[2], frame.look.weather_rain],
            sky_horizon_fog: [hor[0], hor[1], hor[2], frame.look.fog_density],
            grade_params: [
                frame.look.exposure_ev,
                frame.look.vibrance,
                frame.look.saturation,
                frame.look.contrast,
            ],
            post_params: [
                frame.look.bloom_intensity,
                tm_id,
                if fxaa_convert_to_linear { 1.0 } else { 0.0 },
                (frame.render_distance_chunks.max(8) as f32) * 16.0,
            ],
            viewport_depth: [1.0 / w as f32, 1.0 / h as f32, 0.0, 0.0],
            lens_effects: [
                lens.streaks.clamp(0.0, 1.0),
                lens.flares.clamp(0.0, 1.0),
                lens.vignette.clamp(0.0, 1.0),
                lens.chromatic_aberration.clamp(0.0, 1.0),
            ],
            lens_style: [
                streak_x / aspect.max(0.05),
                streak_y,
                f32::from(vanilla),
                1.0,
            ],
            ..FrameUniforms::default()
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Draws every sample of an offscreen frame and leaves the averaged scene in the HDR target.
    fn render_samples(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
    ) {
        let lens = frame.look.path_tracer.lens_radius();
        let count = (frame.samples.clamp(1, MAX_FRAME_SAMPLES)).max(lens.map_or(1, |radius| {
            let focus = frame.look.path_tracer.dof_focal_distance;
            lens_samples(radius / focus, frame.camera.fov_deg, height)
        }));
        if frame.passes {
            self.ensure_passes(device, width, height);
        }
        let mask_weight = frame.passes.then(|| 1.0 / f64::from(count));
        // Depth must not be blurred, so it needs a clean picture of its own.
        let clean = frame.passes && count > 1;
        if clean {
            let sample = SceneSample {
                camera: frame.camera,
                time_secs: frame.time_secs,
                jitter: [0.0; 2],
                lens: [0.0; 2],
                texture_footprint: 1.0,
                first: true,
                mask_weight: None,
                first_mask: false,
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            self.encode_scene(
                device,
                queue,
                &mut encoder,
                width,
                height,
                frame,
                &sample,
                false,
                false,
            );
            self.copy_depth(&mut encoder);
            queue.submit(Some(encoder.finish()));
        }
        // Shadows and rays are made once, so the middle of the shutter comes first.
        for (index, step) in (0..count).map(|index| (index, (index + count / 2) % count)) {
            let moment = frame
                .shutter
                .get(step as usize * frame.shutter.len() / count as usize);
            if let Some(entities) = moment.and_then(|moment| moment.entities.as_ref()) {
                self.upload_entities(device, queue, entities, frame.time_secs);
            }
            let sample = SceneSample {
                camera: moment.map_or(frame.camera, |moment| moment.camera),
                time_secs: moment.map_or(frame.time_secs, |moment| moment.time_secs),
                jitter: if count == 1 {
                    [0.0; 2]
                } else {
                    [halton(index + 1, 2) - 0.5, halton(index + 1, 3) - 0.5]
                },
                lens: match lens {
                    Some(radius) if count > 1 => lens_point(index, radius),
                    _ => [0.0; 2],
                },
                texture_footprint: (1.0 / (count as f32).sqrt()).max(0.3),
                first: index == 0 && !clean,
                mask_weight,
                first_mask: index == 0,
            };
            // Each sample needs its own uniforms, so each is submitted on its own.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stage_scene_sample_enc"),
            });
            self.encode_scene(
                device,
                queue,
                &mut encoder,
                width,
                height,
                frame,
                &sample,
                false,
                false,
            );
            if frame.passes && !clean {
                self.copy_depth(&mut encoder);
            }
            if count > 1 {
                self.ensure_accumulation(device);
                let targets = self.targets.as_ref().unwrap();
                let accumulation = targets.accumulation.as_ref().unwrap();
                let load = if index == 0 {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                } else {
                    wgpu::LoadOp::Load
                };
                fullscreen_pass(
                    &mut encoder,
                    "stage_accumulate_pass",
                    &accumulation.view,
                    load,
                    &self.accumulate_pipeline,
                    &[&targets.bg_scene],
                    0.0,
                );
                if index + 1 == count {
                    fullscreen_pass(
                        &mut encoder,
                        "stage_resolve_pass",
                        &targets.hdr_scene_view,
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        &self.resolve_pipeline,
                        &[&accumulation.bind_group],
                        0.0,
                    );
                }
            }
            queue.submit(Some(encoder.finish()));
        }
    }

    /// Depth and masks of the last frame, when its [`RenderFrameParams::passes`] was set.
    pub fn frame_passes(&self) -> Option<FramePasses<'_>> {
        let passes = self.targets.as_ref()?.passes.as_ref()?;
        Some(FramePasses {
            depth: &passes.depth,
            distance: passes.distance,
            masks: &passes.masks,
        })
    }

    fn ensure_passes(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.ensure_targets(device, width, height);
        let Some(targets) = &mut self.targets else {
            return;
        };
        if targets.passes.is_some() {
            return;
        }
        let make = |label, format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: targets._depth_tex.size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let depth = make(
            "stage_pass_depth",
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::COPY_DST,
        );
        let masks = make(
            "stage_pass_masks",
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        targets.passes = Some(PassTargets {
            depth,
            masks_view: masks.create_view(&Default::default()),
            masks,
            distance: [0.0, 1.0],
        });
    }

    fn copy_depth(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(targets) = &self.targets
            && let Some(passes) = &targets.passes
        {
            encoder.copy_texture_to_texture(
                targets._depth_tex.as_image_copy(),
                passes.depth.as_image_copy(),
                passes.depth.size(),
            );
        }
    }

    /// Adds the visible parts of players and mobs in the depth buffer to the masks.
    fn encode_masks(&self, encoder: &mut wgpu::CommandEncoder, weight: f64, clear: bool) {
        let Some(targets) = &self.targets else {
            return;
        };
        let Some(passes) = &targets.passes else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("stage_mask_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &passes.masks_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if clear {
                        wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let [players, mobs] = self.entity_group_ends;
        let (Some(vb), Some(ib)) = (&self.entity_vb, &self.entity_ib) else {
            return;
        };
        if self.entity_index_count == 0 {
            return;
        }
        pass.set_pipeline(&self.mask_pipeline);
        pass.set_bind_group(0, &self.frame_shadow_bg, &[]);
        pass.set_bind_group(1, &self.skin_gpu.bind_group, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        for (indices, share) in [(0..players, [weight, 0.0]), (players..mobs, [0.0, weight])] {
            if !indices.is_empty() {
                pass.set_blend_constant(wgpu::Color {
                    r: share[0],
                    g: share[1],
                    b: 0.0,
                    a: 0.0,
                });
                pass.draw_indexed(indices, 0, 0..1);
            }
        }
    }

    fn ensure_accumulation(&mut self, device: &wgpu::Device) {
        let Some(targets) = &mut self.targets else {
            return;
        };
        if targets.accumulation.is_some() {
            return;
        }
        let view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("stage_accumulation"),
                size: wgpu::Extent3d {
                    width: targets.width,
                    height: targets.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage_bg_accumulation"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.frame_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.blur_bright_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });
        targets.accumulation = Some(Accumulation { view, bind_group });
    }

    /// Encodes cascaded shadows and the HDR scene as seen by one sample.
    #[allow(clippy::too_many_arguments)]
    fn encode_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
        sample: &SceneSample,
        fxaa_convert_to_linear: bool,
        interactive: bool,
    ) {
        self.ensure_targets(device, width, height);
        if sample.first {
            self.ray_active = false;
            self.ray_build_pending = false;
        }
        if let Some(renderer) = self.ray_renderer.as_mut().filter(|_| sample.first) {
            if matches!(
                frame.look.renderer,
                RenderMode::RayTracing | RenderMode::PathTracing
            ) {
                let scene = renderer.scene.get_or_insert_with(|| RayScene::new(device));
                let (ready, pending) = scene.prepare(
                    device,
                    encoder,
                    &self.arena,
                    frame.camera.position,
                    frame.render_distance_chunks,
                    interactive,
                );
                self.ray_build_pending = pending;
                self.ray_active = ready;
                if pending || !ready {
                    renderer.cached_trace_bg = None;
                }
            } else {
                renderer.scene = None;
                renderer.cached_trace_bg = None;
            }
        }
        let w = self.targets.as_ref().unwrap().width;
        let h = self.targets.as_ref().unwrap().height;

        let aspect = w as f32 / h as f32;
        let camera = &sample.camera;
        let view = camera.view_matrix();
        let proj = if let Some(height) = frame.orthographic_height {
            let half_height = height * 0.5;
            let half_width = half_height * aspect;
            // Swapping the depth planes maps near to 1 and far to 0.
            Mat4::orthographic_rh(
                -half_width,
                half_width,
                -half_height,
                half_height,
                frame.far_plane,
                frame.near_plane,
            )
        } else {
            reversed_camera_projection(camera.fov_deg, aspect, frame.near_plane, frame.far_plane)
        };
        let proj = Mat4::from_translation(Vec3::new(
            sample.jitter[0] * 2.0 / w as f32,
            sample.jitter[1] * 2.0 / h as f32,
            0.0,
        )) * proj;
        if let Some(passes) = self.targets.as_mut().and_then(|t| t.passes.as_mut()) {
            passes.distance = [proj.z_axis.z, proj.w_axis.z];
        }
        let focus = frame.look.path_tracer.dof_focal_distance.max(0.1);
        let view_proj = proj * lens_shift(sample.lens, focus) * view;
        let inv_view_proj = view_proj.inverse();
        let frustum = Frustum::from_view_proj(view_proj);

        let sky = sky_frame(&frame.look, frame.sky_time);
        let vanilla = frame.look.style == stage_types::VisualStyle::Vanilla;
        let (zen, hor, sun_col, sun_int) = (
            sky.zenith,
            sky.horizon,
            sky.light_color,
            sky.light_intensity,
        );
        let sun_dir = sky.light_dir;
        let lens = frame.look.lens;
        let (streak_y, streak_x) = lens.streak_angle_deg.to_radians().sin_cos();

        let cascades = SHADOW_EXTENTS.map(|extent| {
            compute_world_snapped_cascade_vp(
                frame.camera.position,
                sun_dir,
                extent,
                self.shadow_map.size,
            )
        });

        let tm_id = match frame.look.tonemapper {
            TonemapperKind::AgxPunchy => 0.0,
            TonemapperKind::AcesFilmic => 1.0,
            TonemapperKind::KhronosPbrNeutral => 2.0,
            TonemapperKind::ReinhardExtended => 3.0,
            TonemapperKind::AgX => 4.0,
        };

        let uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            shadow_vp: cascades.map(|(vp, _)| vp.to_cols_array_2d()),
            camera_pos_time: [
                camera.position.x,
                camera.position.y,
                camera.position.z,
                sample.time_secs,
            ],
            sun_dir_tod: [sun_dir.x, sun_dir.y, sun_dir.z, frame.look.time_of_day],
            sun_color_intensity: [sun_col[0], sun_col[1], sun_col[2], sun_int],
            sky_zenith_rain: [zen[0], zen[1], zen[2], frame.look.weather_rain],
            sky_horizon_fog: [hor[0], hor[1], hor[2], frame.look.fog_density],
            cloud_water: [
                frame.look.cloud_coverage,
                frame.look.cloud_density,
                frame.look.water_reflection,
                frame.look.water_caustics,
            ],
            atlas_info: self.atlas_gpu.atlas_info,
            atlas_grid: self.atlas_gpu.atlas_grid,
            grade_params: [
                frame.look.exposure_ev,
                frame.look.vibrance,
                frame.look.saturation,
                frame.look.contrast,
            ],
            post_params: [
                frame.look.bloom_intensity,
                tm_id,
                if fxaa_convert_to_linear { 1.0 } else { 0.0 },
                (frame.render_distance_chunks.max(8) as f32) * 16.0,
            ],
            shadow_texel: [
                cascades[0].1,
                cascades[1].1,
                cascades[2].1,
                1.0 / self.shadow_map.size as f32,
            ],
            viewport_depth: [1.0 / w as f32, 1.0 / h as f32, proj.z_axis.z, proj.w_axis.z],
            orthographic_view: if frame.orthographic_height.is_some() {
                camera.forward().extend(1.0).to_array()
            } else {
                [0.0; 4]
            },
            lens_effects: [
                lens.streaks.clamp(0.0, 1.0),
                lens.flares.clamp(0.0, 1.0),
                lens.vignette.clamp(0.0, 1.0),
                lens.chromatic_aberration.clamp(0.0, 1.0),
            ],
            lens_style: [
                streak_x / aspect.max(0.05),
                streak_y,
                f32::from(vanilla),
                sample.texture_footprint,
            ],
            light_mix: std::array::from_fn(|row| {
                std::array::from_fn(|col| {
                    frame.look.lights.strength[row * 4 + col].clamp(0.0, 16.0)
                })
            }),
            wave_weather: [
                frame.look.waves.height,
                frame.look.waves.choppiness,
                frame.look.waves.speed,
                match frame.look.weather.kind {
                    stage_types::WeatherKind::Clear => 0.0,
                    stage_types::WeatherKind::Rain => 1.0,
                    stage_types::WeatherKind::Storm => 2.0,
                    stage_types::WeatherKind::Snow => 3.0,
                },
            ],
            wind_params: [
                frame.look.wind.strength,
                frame.look.wind.direction_deg.to_radians(),
                frame.look.wind.gustiness,
                frame.look.weather.intensity,
            ],
            surface_weather: [
                frame.look.weather.wetness,
                frame.look.weather.puddle_coverage,
                match frame.look.weather.kind {
                    stage_types::WeatherKind::Rain => frame.look.weather.intensity,
                    stage_types::WeatherKind::Storm => {
                        (frame.look.weather.intensity * 1.35).min(1.0)
                    }
                    _ => frame.look.weather_rain * 0.65,
                },
                sample.jitter[0] + 0.5,
            ],
            god_rays_params: {
                let strength = if vanilla {
                    0.0
                } else {
                    frame.look.god_rays.clamp(0.0, 2.0)
                };
                if strength > 0.001 {
                    let far_sun = camera.position + sun_dir * 500.0;
                    let sun_clip = view_proj * far_sun.extend(1.0);
                    let sun_elev = ((sun_dir.y + 0.06) / 0.18).clamp(0.0, 1.0);
                    let fwd_dot = camera.forward().dot(sun_dir);
                    let facing = ((fwd_dot + 0.15) / 0.55).clamp(0.0, 1.0);
                    let rain_att = 1.0 - 0.72 * frame.look.weather_rain.clamp(0.0, 1.0);
                    let (su, sv, vis) = if sun_clip.w > 1e-4 {
                        let ndc_x = sun_clip.x / sun_clip.w;
                        let ndc_y = sun_clip.y / sun_clip.w;
                        let u = (ndc_x * 0.5 + 0.5).clamp(-0.5, 1.5);
                        let v = (0.5 - ndc_y * 0.5).clamp(-0.5, 1.5);
                        (u, v, sun_elev * facing * rain_att)
                    } else {
                        (0.5, 0.5, 0.0)
                    };
                    [strength, su, sv, vis]
                } else {
                    [0.0; 4]
                }
            },
            sky: sky.rows,
        };
        queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if sample.first {
            self.prepare_frame_geometry(device, queue, frame, &cascades);
            if !vanilla && sun_dir.y > -0.08 {
                self.encode_shadows(encoder, &cascades);
            }
        }

        // ------------------------------------------------------------------
        // HDR Scene Pass (Rgba16Float + Depth32Float)
        // ------------------------------------------------------------------
        let targets = self.targets.as_ref().unwrap();
        let cull_summary = self.arena.cull_visible_into_scratch(
            &frustum,
            camera.position,
            frame.render_distance_chunks,
        );

        let (pipelines, scene_bg) = if self.ray_active
            && let Some(renderer) = &mut self.ray_renderer
            && let Some(scene) = &renderer.scene
            && let Some(mask) = &targets.ray_mask
        {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("stage_ray_depth"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_bind_group(0, &self.frame_shadow_bg, &[]);
                pass.set_bind_group(1, &self.atlas_gpu.bind_group, &[]);
                // Include the full screen-space receiver radius, including diagonal chunks.
                let receiver_distance_squared = 220.0_f32.powi(2);
                pass.set_pipeline(&renderer.depth_opaque);
                draw_solid_chunks(&mut pass, &self.arena, false, receiver_distance_squared);
                pass.set_pipeline(&renderer.depth_cutout);
                draw_solid_chunks(&mut pass, &self.arena, true, receiver_distance_squared);
            }
            let trace_bg = if let Some((cw, ch, ref bg)) = renderer.cached_trace_bg
                && cw == w
                && ch == h
            {
                bg
            } else {
                let new_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("stage_trace_lighting_bg"),
                    layout: &renderer.trace_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.frame_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&targets.depth_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: scene.binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&mask.view),
                        },
                    ],
                });
                renderer.cached_trace_bg = Some((w, h, new_bg));
                &renderer.cached_trace_bg.as_ref().unwrap().2
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stage_trace_lighting"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&renderer.trace);
            pass.set_bind_group(0, trace_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            (&renderer.pipelines, &mask.frame)
        } else {
            (&self.raster_pipelines, &self.frame_shadow_bg)
        };

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage_hdr_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr_scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.frame_shadow_bg, &[]);
            rpass.draw(0..3, 0..1);

            rpass.set_pipeline(&pipelines.opaque);
            rpass.set_bind_group(0, scene_bg, &[]);
            rpass.set_bind_group(1, &self.atlas_gpu.bind_group, &[]);
            draw_solid_chunks(&mut rpass, &self.arena, false, f32::INFINITY);

            rpass.set_pipeline(&pipelines.cutout);
            rpass.set_bind_group(0, scene_bg, &[]);
            rpass.set_bind_group(1, &self.atlas_gpu.bind_group, &[]);
            draw_solid_chunks(&mut rpass, &self.arena, true, f32::INFINITY);

            if self.entity_index_count > 0
                && let (Some(vb), Some(ib)) = (&self.entity_vb, &self.entity_ib)
            {
                rpass.set_pipeline(&pipelines.entity);
                rpass.set_bind_group(0, scene_bg, &[]);
                rpass.set_bind_group(1, &self.skin_gpu.bind_group, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.entity_index_count, 0, 0..1);
            }
        }

        if !self.arena.translucent_draw_list().is_empty()
            || self.particle_index_count > 0
            || self.gizmo_vert_count > 0
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage_translucent_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr_scene_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&pipelines.translucent);
            rpass.set_bind_group(0, scene_bg, &[]);
            rpass.set_bind_group(1, &self.atlas_gpu.bind_group, &[]);
            rpass.set_bind_group(2, &targets.scene_depth_bg, &[]);
            let mut bound_page: Option<u32> = None;
            for &(_, draw_ref) in self.arena.translucent_draw_list() {
                if let Some(chunk) = self.arena.get_entry(draw_ref)
                    && let Some(tr) = &chunk.translucent
                {
                    let need_bind = tr.page_id == crate::arena::STANDALONE_PAGE_ID
                        || bound_page != Some(tr.page_id);
                    if need_bind {
                        rpass.set_vertex_buffer(0, tr.vertex_buffer.slice(..));
                        rpass
                            .set_index_buffer(tr.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        bound_page =
                            (tr.page_id != crate::arena::STANDALONE_PAGE_ID).then_some(tr.page_id);
                    }
                    rpass.draw_indexed(
                        tr.first_index..tr.first_index + tr.index_count,
                        tr.first_vertex as i32,
                        0..1,
                    );
                }
            }

            if self.particle_index_count > 0
                && let (Some(vb), Some(ib)) = (&self.particle_vb, &self.particle_ib)
            {
                rpass.set_pipeline(&self.particle_pipeline);
                rpass.set_bind_group(0, &self.frame_shadow_bg, &[]);
                rpass.set_bind_group(1, &self.skin_gpu.bind_group, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.particle_index_count, 0, 0..1);
            }

            if self.gizmo_vert_count > 0
                && let Some(vb) = &self.gizmo_vb
            {
                rpass.set_pipeline(&self.gizmo_pipeline);
                rpass.set_bind_group(0, &self.frame_shadow_bg, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.draw(0..self.gizmo_vert_count, 0..1);
            }
        }

        if let Some(weight) = sample.mask_weight {
            self.encode_masks(encoder, weight, sample.first_mask);
        }
        self.stats = self.arena.stats(cull_summary);
    }

    /// Uploads shadow matrices, entity models and gizmo lines, which all samples share.
    fn prepare_frame_geometry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &RenderFrameParams,
        cascades: &[(Mat4, f32); SHADOW_CASCADE_COUNT],
    ) {
        self.arena.flush_pending_writes(queue);
        for (i, (svp, _)) in cascades.iter().enumerate() {
            let su = ShadowPassUniforms {
                light_vp: svp.to_cols_array_2d(),
                atlas_info: self.atlas_gpu.atlas_info,
                atlas_grid: self.atlas_gpu.atlas_grid,
            };
            queue.write_buffer(&self.shadow_pass_bufs[i], 0, bytemuck::bytes_of(&su));
        }

        self.upload_entities(device, queue, &frame.entities, frame.time_secs);

        // Build per-frame context-aware particle billboards (rain, snow, embers, fireflies, dust, leaves, splashes)
        let particle_ctx = self.build_particle_context(frame.camera.position);
        let particles = build_particle_mesh_with_context(
            frame.camera.position.to_array(),
            frame.camera.right().to_array(),
            frame.camera.up().to_array(),
            frame.time_secs,
            &frame.look.weather,
            &frame.look.wind,
            &frame.look.particles,
            Some(&particle_ctx),
        );
        if !particles.is_empty() {
            let v_bytes = bytemuck::cast_slice(&particles.vertices);
            let i_bytes = bytemuck::cast_slice(&particles.indices);
            let v_len = v_bytes.len() as u64;
            let i_len = i_bytes.len() as u64;

            if v_len > self.particle_vb_cap || self.particle_vb.is_none() {
                let cap = v_len.next_power_of_two().max(4096);
                self.particle_vb = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("stage_particle_vb"),
                    size: cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.particle_vb_cap = cap;
            }
            if i_len > self.particle_ib_cap || self.particle_ib.is_none() {
                let cap = i_len.next_power_of_two().max(2048);
                self.particle_ib = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("stage_particle_ib"),
                    size: cap,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.particle_ib_cap = cap;
            }
            if let (Some(vb), Some(ib)) = (&self.particle_vb, &self.particle_ib) {
                queue.write_buffer(vb, 0, v_bytes);
                queue.write_buffer(ib, 0, i_bytes);
            }
            self.particle_index_count = particles.indices.len() as u32;
        } else {
            self.particle_index_count = 0;
        }

        if frame.show_gizmos && !frame.gizmos.is_empty() {
            let g_bytes = bytemuck::cast_slice(&frame.gizmos);
            let g_len = g_bytes.len() as u64;
            if g_len > self.gizmo_vb_cap || self.gizmo_vb.is_none() {
                let cap = g_len.next_power_of_two().max(2048);
                self.gizmo_vb = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("stage_gizmo_vb"),
                    size: cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.gizmo_vb_cap = cap;
            }
            if let Some(vb) = &self.gizmo_vb {
                queue.write_buffer(vb, 0, g_bytes);
            }
            self.gizmo_vert_count = frame.gizmos.len() as u32;
        } else {
            self.gizmo_vert_count = 0;
        }
    }

    fn upload_entities(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entities: &[EntityRenderInstance],
        time_secs: f32,
    ) {
        // Build per-frame dynamic 64x64 skinned entity buffers (reusing capacity-grown GPU buffers!)
        if !entities.is_empty() {
            let lookup = &self.skin_gpu.lookup;
            let group = |player: bool, mob: bool| {
                let chosen = entities.iter().filter(move |entity| {
                    let is_player = entity.kind == EntityVisualKind::Player;
                    is_player == player && (is_player || entity.is_mob == mob)
                });
                build_entity_geometry(chosen, time_secs, lookup)
            };
            let (mut e_verts, mut e_indices) = group(true, false);
            self.entity_group_ends = [e_indices.len() as u32; 2];
            for mob in [true, false] {
                let (verts, indices) = group(false, mob);
                let base = e_verts.len() as u32;
                e_verts.extend(verts);
                e_indices.extend(indices.iter().map(|index| index + base));
                if mob {
                    self.entity_group_ends[1] = e_indices.len() as u32;
                }
            }
            if !e_verts.is_empty() && !e_indices.is_empty() {
                let v_bytes = bytemuck::cast_slice(&e_verts);
                let i_bytes = bytemuck::cast_slice(&e_indices);
                let v_len = v_bytes.len() as u64;
                let i_len = i_bytes.len() as u64;

                if v_len > self.entity_vb_cap || self.entity_vb.is_none() {
                    let cap = v_len.next_power_of_two().max(4096);
                    self.entity_vb = Some(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("stage_entity_vb"),
                        size: cap,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                    self.entity_vb_cap = cap;
                }
                if i_len > self.entity_ib_cap || self.entity_ib.is_none() {
                    let cap = i_len.next_power_of_two().max(2048);
                    self.entity_ib = Some(device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("stage_entity_ib"),
                        size: cap,
                        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                    self.entity_ib_cap = cap;
                }
                if let (Some(vb), Some(ib)) = (&self.entity_vb, &self.entity_ib) {
                    queue.write_buffer(vb, 0, v_bytes);
                    queue.write_buffer(ib, 0, i_bytes);
                }
                self.entity_index_count = e_indices.len() as u32;
            } else {
                self.entity_index_count = 0;
            }
        } else {
            self.entity_index_count = 0;
        }
    }

    /// Draws terrain and entities into every shadow cascade.
    fn encode_shadows(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cascades: &[(Mat4, f32); SHADOW_CASCADE_COUNT],
    ) {
        for (cascade_idx, (light_vp, _)) in cascades.iter().enumerate() {
            self.arena
                .collect_shadow_casters_into_scratch(&Frustum::from_view_proj(*light_vp));
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage_csm_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_map.layer_views[cascade_idx],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            rpass.set_bind_group(0, &self.shadow_pass_bgs[cascade_idx], &[]);
            rpass.set_bind_group(1, &self.atlas_gpu.bind_group, &[]);

            rpass.set_pipeline(&self.shadow_opaque_pipeline);
            let mut bound_page: Option<u32> = None;
            for &draw_ref in self.arena.shadow_draw_list() {
                if let Some(chunk) = self.arena.get_entry(draw_ref)
                    && let Some(op) = &chunk.opaque
                {
                    let need_bind = op.page_id == crate::arena::STANDALONE_PAGE_ID
                        || bound_page != Some(op.page_id);
                    if need_bind {
                        rpass.set_vertex_buffer(0, op.vertex_buffer.slice(..));
                        rpass
                            .set_index_buffer(op.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                        bound_page =
                            (op.page_id != crate::arena::STANDALONE_PAGE_ID).then_some(op.page_id);
                    }
                    rpass.draw_indexed(
                        op.first_index..op.first_index + op.index_count,
                        op.first_vertex as i32,
                        0..1,
                    );
                }
            }

            rpass.set_pipeline(&self.shadow_cutout_pipeline);
            let mut bound_cut_page: Option<u32> = None;
            for &draw_ref in self.arena.shadow_draw_list() {
                if let Some(chunk) = self.arena.get_entry(draw_ref)
                    && let Some(cut) = &chunk.cutout
                {
                    let need_bind = cut.page_id == crate::arena::STANDALONE_PAGE_ID
                        || bound_cut_page != Some(cut.page_id);
                    if need_bind {
                        rpass.set_vertex_buffer(0, cut.vertex_buffer.slice(..));
                        rpass.set_index_buffer(
                            cut.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        bound_cut_page = (cut.page_id != crate::arena::STANDALONE_PAGE_ID)
                            .then_some(cut.page_id);
                    }
                    rpass.draw_indexed(
                        cut.first_index..cut.first_index + cut.index_count,
                        cut.first_vertex as i32,
                        0..1,
                    );
                }
            }

            if self.entity_index_count > 0
                && let (Some(vb), Some(ib)) = (&self.entity_vb, &self.entity_ib)
            {
                rpass.set_pipeline(&self.shadow_entity_pipeline);
                rpass.set_bind_group(1, &self.skin_gpu.bind_group, &[]);
                rpass.set_vertex_buffer(0, vb.slice(..));
                rpass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.entity_index_count, 0, 0..1);
            }
        }
    }

    /// Spreads bright light over a pyramid of ever smaller images. Its reach is a fixed share of
    /// the picture, so a preview and a 4K export glow alike.
    fn encode_bloom(&self, encoder: &mut wgpu::CommandEncoder, frame: &RenderFrameParams) {
        let lens = frame.look.lens;
        if frame.look.style == stage_types::VisualStyle::Vanilla
            || (frame.look.bloom_intensity <= 0.0 && lens.streaks <= 0.0 && lens.flares <= 0.0)
        {
            return;
        }
        let targets = self.targets.as_ref().unwrap();
        let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        fullscreen_pass(
            encoder,
            "stage_bloom_bright_pass",
            &targets.bloom[0].view,
            clear,
            &self.bloom_bright_pipeline,
            &[&targets.bg_scene],
            0.0,
        );
        for pair in targets.bloom.windows(2) {
            fullscreen_pass(
                encoder,
                "stage_bloom_down_pass",
                &pair[1].view,
                clear,
                &self.bloom_down_pipeline,
                &[&pair[0].bind_group],
                0.0,
            );
        }
        // A level's weight depends on its height alone, so another size changes only the finest.
        let weight = |level: &BloomLevel| (level.height as f64).powf(-0.35);
        let mut coarser = targets.bloom.last().map_or(0.0, weight);
        for pair in targets.bloom.windows(2).rev() {
            let total = coarser + weight(&pair[0]);
            fullscreen_pass(
                encoder,
                "stage_bloom_up_pass",
                &pair[0].view,
                wgpu::LoadOp::Load,
                &self.bloom_up_pipeline,
                &[&pair[1].bind_group],
                coarser / total,
            );
            coarser = total;
        }
    }

    /// Keeps the color table of the frame on the graphics card.
    fn update_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lut: Option<&Arc<Lut>>) {
        let same = match (&self.lut, lut) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.lut = lut.cloned();
            self.lut_bind_group = lut_bind_group(
                device,
                queue,
                &self.lut_bgl,
                &self.linear_sampler,
                lut.map(|lut| &**lut),
            );
        }
    }

    /// Tone maps into `sdr_tonemapped_tex` (sRGB + luma in alpha), the input of FXAA 3.11.
    fn encode_sdr_tonemap(&self, encoder: &mut wgpu::CommandEncoder) {
        let targets = self.targets.as_ref().unwrap();
        fullscreen_pass(
            encoder,
            "stage_sdr_tonemap_pre_fxaa",
            &targets.sdr_tonemapped_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.sdr_tonemap_pipeline,
            &[&targets.bg_composite, &self.lut_bind_group],
            0.0,
        );
    }

    /// Runs FXAA 3.11 directly into the active `egui_wgpu` `RenderPass`.
    pub fn paint_viewport_sdr(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        if let Some(targets) = &self.targets {
            render_pass.set_pipeline(&self.fxaa_viewport_pipeline);
            render_pass.set_bind_group(0, &targets.bg_fxaa, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }

    /// Renders a full frame offscreen and returns the raw linear `Rgba16Float` HDR texture
    /// (scene + bloom + exposure/vibrance grade, un-tonemapped for HDR10 PQ / HLG video encode).
    pub fn render_offscreen_hdr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
    ) -> &wgpu::Texture {
        let w = width.max(16);
        let h = height.max(16);
        let use_optix =
            frame.look.renderer == stage_types::RenderMode::PathTracing && self.pt_worker.is_some();
        if use_optix {
            if frame.passes {
                let mut plain = frame.clone();
                plain.look.renderer = RenderMode::Raster;
                self.render_samples(device, queue, w, h, &plain);
            }
            self.ensure_targets(device, w, h);
            let mut moment = frame.clone();
            let needed = (w as usize) * (h as usize) * 4;
            let mut buf = std::mem::take(&mut self.pt_upload_buf);
            buf.resize(needed, 0);

            let pt_cfg = &frame.look.path_tracer;
            let max_samples = pt_cfg.max_samples.max(1);
            let spp_per_pass = pt_cfg.spp_per_pass.max(1);
            let max_bounces = pt_cfg.max_bounces.clamp(1, 8);
            let can_upscale = pt_cfg.upscale_2x
                && w >= 640
                && h >= 360
                && w.is_multiple_of(2)
                && h.is_multiple_of(2);

            let mut accumulated = 0u32;
            let mut pass = 0u32;
            let mut ok = true;
            while accumulated < max_samples {
                let remaining = max_samples - accumulated;
                let spp = spp_per_pass.min(remaining);
                let is_last = accumulated + spp >= max_samples;
                let mut cfg = PathTracerConfig {
                    spp,
                    max_bounces,
                    denoise: is_last && pt_cfg.denoiser,
                    temporal: false,
                    // Keep render dimensions consistent across all passes so AI upscale
                    // doesn't free and discard accumulated samples on the final pass.
                    upscale_2x: pt_cfg.denoiser && can_upscale,
                    reset_history: pass == 0,
                    frame_index: self.pt_frame_index,
                    // Accumulate pass 0 as well when multiple passes run.
                    accumulate: max_samples > spp_per_pass,
                };
                // Players and mobs move between the passes, which adds up to motion blur.
                let step = accumulated as usize * frame.shutter.len() / max_samples as usize;
                if let Some(entities) = frame.shutter.get(step).and_then(|at| at.entities.as_ref())
                {
                    moment.entities.clone_from(entities);
                }
                let out_slice: &mut [u16] = if is_last { &mut buf } else { &mut [] };
                match self.render_path_traced_rgba16f(w, h, &moment, &mut cfg, out_slice) {
                    Ok(_) => {
                        accumulated += spp;
                        pass += 1;
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Offscreen OptiX path trace failed: {err:#}; falling back to raster."
                        );
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let targets = self.targets.as_ref().unwrap();
                queue.write_texture(
                    targets._hdr_scene_tex.as_image_copy(),
                    bytemuck::cast_slice(&buf),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 8),
                        rows_per_image: Some(h),
                    },
                    wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                );
            }
            self.pt_upload_buf = buf;
            if ok {
                self.write_pt_post_uniforms(queue, w, h, frame, false);
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("stage_offscreen_pt_hdr_enc"),
                });
                self.encode_bloom(&mut encoder, frame);
                let targets = self.targets.as_ref().unwrap();
                fullscreen_pass(
                    &mut encoder,
                    "stage_hdr_composite_pass",
                    &targets.hdr_composite_view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    &self.hdr_composite_pipeline,
                    &[&targets.bg_composite],
                    0.0,
                );
                queue.submit(Some(encoder.finish()));
                return &self.targets.as_ref().unwrap().hdr_composite_tex;
            }
        }

        self.render_samples(device, queue, width, height, frame);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stage_offscreen_hdr_enc"),
        });
        self.encode_bloom(&mut encoder, frame);
        let targets = self.targets.as_ref().unwrap();
        fullscreen_pass(
            &mut encoder,
            "stage_hdr_composite_pass",
            &targets.hdr_composite_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.hdr_composite_pipeline,
            &[&targets.bg_composite],
            0.0,
        );

        queue.submit(Some(encoder.finish()));
        &self.targets.as_ref().unwrap().hdr_composite_tex
    }

    /// Renders a full frame offscreen into an FXAA-antialiased sRGB `Rgba8Unorm` texture.
    pub fn render_offscreen_sdr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        frame: &RenderFrameParams,
    ) -> &wgpu::Texture {
        self.render_samples(device, queue, width, height, frame);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stage_offscreen_sdr_enc"),
        });
        self.encode_bloom(&mut encoder, frame);
        self.update_lut(device, queue, frame.lut.as_ref());
        self.encode_sdr_tonemap(&mut encoder);
        let targets = self.targets.as_ref().unwrap();
        fullscreen_pass(
            &mut encoder,
            "stage_sdr_fxaa_offscreen_pass",
            &targets.sdr_offscreen_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            &self.fxaa_offscreen_pipeline,
            &[&targets.bg_fxaa],
            0.0,
        );

        queue.submit(Some(encoder.finish()));
        &self.targets.as_ref().unwrap().sdr_offscreen_tex
    }
}

/// Embedded `egui_wgpu::CallbackTrait` rendering Stage's live 3D HDR+FXAA viewport inside `egui`.
pub struct StageViewportCallback {
    pub renderer: Arc<Mutex<StageRenderer>>,
    pub rect: egui::Rect,
    frame: RenderFrameParams,
}

impl egui_wgpu::CallbackTrait for StageViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        _callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let ppp = screen_descriptor.pixels_per_point.max(0.5);
        let max_w = screen_descriptor.size_in_pixels[0].max(16);
        let max_h = screen_descriptor.size_in_pixels[1].max(16);
        let w = ((self.rect.width() * ppp).round() as u32).clamp(16, max_w);
        let h = ((self.rect.height() * ppp).round() as u32).clamp(16, max_h);

        let mut renderer = self.renderer.lock();
        // When writing into a hardware sRGB surface, FXAA converts its sRGB output to linear
        // so the swapchain hardware encodes exact sRGB without double-gamma!
        let fxaa_to_linear = renderer.sdr_surface_format.is_srgb();
        renderer.prepare_viewport(
            device,
            queue,
            egui_encoder,
            w,
            h,
            &self.frame,
            fxaa_to_linear,
        );
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let renderer = self.renderer.lock();
        renderer.paint_viewport_sdr(render_pass);
    }
}

/// Convenience helper for `stage-gui` to embed a live interactive 3D viewport inside an `egui::Ui` rect.
pub fn paint_callback(
    rect: egui::Rect,
    renderer: Arc<Mutex<StageRenderer>>,
    frame: RenderFrameParams,
) -> egui::PaintCallback {
    egui_wgpu::Callback::new_paint_callback(
        rect,
        StageViewportCallback {
            renderer,
            rect,
            frame,
        },
    )
}

#[derive(Debug, Clone, Default)]
struct ChunkParticleAnchors {
    leaf_anchors: Vec<[f32; 3]>,
    emissive_anchors: Vec<[f32; 3]>,
    land_anchors: Vec<[f32; 3]>,
    has_land: bool,
    has_water: bool,
}

/// Samples a compact set of world-space leaf, emissive, and land/water anchors from a chunk mesh
/// so particles only spawn where they belong (leaves near trees, embers near torches/lava,
/// fireflies over land/foliage instead of open ocean).
fn extract_chunk_particle_anchors(upload: &ChunkMeshUpload) -> ChunkParticleAnchors {
    use crate::types::{MAT_FLAG_FOLIAGE, MAT_FLAG_LOD, MAT_FLAG_WATER};

    const MAX_PER_BUCKET: usize = 24;
    let mut out = ChunkParticleAnchors::default();

    // Sample cutout vertices for foliage (leaves) and emissive blocks (torches/lanterns)
    let cutout_step = (upload.cutout.vertices.len() / (MAX_PER_BUCKET * 4)).max(4);
    for v in upload.cutout.vertices.iter().step_by(cutout_step) {
        let flags = ((v.normal_ao_light >> 24) & 0xff) as u8;
        let emissive = ((v.tint_emissive >> 24) & 0xff) as u8;
        if (flags & MAT_FLAG_FOLIAGE) != 0 && out.leaf_anchors.len() < MAX_PER_BUCKET {
            out.leaf_anchors.push(v.pos);
            out.has_land = true;
        }
        if emissive >= 128 && out.emissive_anchors.len() < MAX_PER_BUCKET {
            out.emissive_anchors.push(v.pos);
        }
    }

    // Sample opaque vertices for emissive blocks (lava/glowstone/sea lanterns) and solid land
    let opaque_step = (upload.opaque.vertices.len() / (MAX_PER_BUCKET * 8)).max(4);
    for v in upload.opaque.vertices.iter().step_by(opaque_step) {
        let flags = ((v.normal_ao_light >> 24) & 0xff) as u8;
        let emissive = ((v.tint_emissive >> 24) & 0xff) as u8;
        if (flags & MAT_FLAG_LOD) == 0 && (flags & MAT_FLAG_WATER) == 0 {
            let normal_id = v.normal_ao_light & 7;
            if normal_id == 0 {
                out.has_land = true;
                if out.land_anchors.len() < MAX_PER_BUCKET {
                    out.land_anchors.push(v.pos);
                }
            }
        }
        if emissive >= 128 && out.emissive_anchors.len() < MAX_PER_BUCKET {
            out.emissive_anchors.push(v.pos);
        }
    }

    // Check translucent mesh for water
    if upload.translucent.vertices.iter().any(|v| {
        let flags = ((v.normal_ao_light >> 24) & 0xff) as u8;
        (flags & MAT_FLAG_WATER) != 0
    }) {
        out.has_water = true;
    }

    out
}
