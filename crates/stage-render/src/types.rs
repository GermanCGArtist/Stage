//! Shared GPU-facing render types, vertex layouts, frustum culling, and camera gizmo builders.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;

use stage_types::shape::TexturedShape;
use stage_types::{
    CameraPose, EvaluatedCamera, LookSettings, Lut, StageProject, evaluate_camera_track,
};

/// Normal face IDs encoded in `TerrainVertex::normal_ao_light` bits `0..3`.
pub const NORMAL_POS_Y: u32 = 0;
pub const NORMAL_NEG_Y: u32 = 1;
pub const NORMAL_POS_X: u32 = 2;
pub const NORMAL_NEG_X: u32 = 3;
pub const NORMAL_POS_Z: u32 = 4;
pub const NORMAL_NEG_Z: u32 = 5;
pub const NORMAL_UP_FOLIAGE: u32 = 6;

/// Material flag bits encoded in `TerrainVertex::normal_ao_light` bits `24..32`.
pub const MAT_FLAG_WATER: u8 = 1 << 0;
pub const MAT_FLAG_FOLIAGE: u8 = 1 << 1;
pub const MAT_FLAG_LOD: u8 = 1 << 2;
pub const MAT_FLAG_GLASS: u8 = 1 << 3;

/// Compact 32-byte terrain vertex shared identically with `stage-world` (`#[repr(C)]`, `Pod + Zeroable`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct TerrainVertex {
    /// World-space XYZ position in blocks.
    pub pos: [f32; 3],
    /// Bit-packed shading attributes:
    /// - bits `0..3`: `normal_id` (`0=+Y, 1=-Y, 2=+X, 3=-X, 4=+Z, 5=-Z, 6=up-foliage`)
    /// - bits `8..16`: `ao` (`0..=255`, 255 = unoccluded)
    /// - bits `16..20`: `block_light` (`0..=15`)
    /// - bits `20..24`: `sky_light` (`0..=15`)
    /// - bits `24..32`: `flags` (`bit0=water, bit1=foliage, bit2=lod, bit3=glass`)
    pub normal_ao_light: u32,
    /// `[u, v, tile_id as f32]`. `u, v` are local repeating block UVs (`fract(uv)` in shader);
    /// `tile_id` indexes the uniform `TextureAtlas` grid (tile 0 = solid white).
    pub uv_tile: [f32; 3],
    /// Packed `R | (G << 8) | (B << 16) | (emissive << 24)`.
    /// RGB is biome tint (or direct albedo for LODs); `emissive` (`0..=255`) drives HDR > 1.0 glow.
    pub tint_emissive: u32,
}

impl TerrainVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Uint32,
        2 => Float32x3,
        3 => Uint32,
    ];

    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }

    #[inline]
    pub fn pack_normal_ao_light(
        normal_id: u32,
        ao: u8,
        block_light: u8,
        sky_light: u8,
        flags: u8,
    ) -> u32 {
        (normal_id & 0x7)
            | ((ao as u32) << 8)
            | (((block_light.min(15)) as u32) << 16)
            | (((sky_light.min(15)) as u32) << 20)
            | ((flags as u32) << 24)
    }

    #[inline]
    pub fn pack_tint_emissive(r: u8, g: u8, b: u8, emissive: u8) -> u32 {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((emissive as u32) << 24)
    }
}

/// Resolution tier of an uploaded chunk mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshKind {
    Full,
    Lod(u8),
}

/// CPU-side geometry buffers for one render layer of a chunk.
#[derive(Debug, Clone, Default)]
pub struct MeshBufferData {
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

impl MeshBufferData {
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }
}

/// Batched upload payload emitted by `stage-world` and consumed by `StageRenderer`.
#[derive(Debug, Clone)]
pub struct ChunkMeshUpload {
    pub cx: i32,
    pub cz: i32,
    pub kind: MeshKind,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub opaque: MeshBufferData,
    pub cutout: MeshBufferData,
    pub translucent: MeshBufferData,
}

impl ChunkMeshUpload {
    pub fn mesh_bytes(&self) -> usize {
        [&self.opaque, &self.cutout, &self.translucent]
            .into_iter()
            .map(|b| std::mem::size_of_val(&b.vertices[..]) + std::mem::size_of_val(&b.indices[..]))
            .sum()
    }
}

/// Uniform-grid GPU texture atlas upload (with optional LabPBR normal & specular companions).
/// Tile 0 MUST be solid white (used by untextured LOD faces and fallback blocks).
#[derive(Debug, Clone)]
pub struct AtlasUpload {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub padding: u32,
    pub tile_stride: u32,
    pub cols: u32,
    pub rows: u32,
    pub albedo_rgba: Vec<u8>,
    pub normal_rgba: Option<Vec<u8>>,
    pub specular_rgba: Option<Vec<u8>>,
}

impl AtlasUpload {
    /// Generates a crisp procedural fallback atlas (8x8 grid of 16px tiles with 2px padding)
    /// so demo worlds and headless tests render richly even without a Minecraft client JAR.
    pub fn default_procedural() -> Self {
        let tile_size = 16u32;
        let padding = 2u32;
        let tile_stride = tile_size + 2 * padding; // 20
        let cols = 8u32;
        let rows = 8u32;
        let width = cols * tile_stride;
        let height = rows * tile_stride;
        let mut albedo = vec![255u8; (width * height * 4) as usize];

        let hash2 = |x: u32, y: u32, seed: u32| -> u32 {
            let mut n = x.wrapping_mul(374_761_393)
                ^ y.wrapping_mul(668_265_263)
                ^ seed.wrapping_mul(2_246_822_519);
            n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
            n ^ (n >> 16)
        };

        for tile_id in 0..(cols * rows) {
            let tc = tile_id % cols;
            let tr = tile_id / cols;
            for py in 0..tile_stride {
                for px in 0..tile_stride {
                    let tx = px.saturating_sub(padding).min(tile_size - 1);
                    let ty = py.saturating_sub(padding).min(tile_size - 1);
                    let h = (hash2(tx, ty, tile_id + 17) & 0xFF) as i32;
                    let noise = (h - 128) / 14;

                    let rgba: [u8; 4] = match tile_id {
                        0 => [255, 255, 255, 255], // Solid white (LOD / untextured)
                        1 => {
                            // Stone brick
                            let mortar =
                                ty == 0 || ty == 8 || (ty < 8 && tx == 0) || (ty >= 8 && tx == 8);
                            let base = if mortar { 104 } else { 142 + noise };
                            [
                                base.clamp(60, 220) as u8,
                                base.clamp(60, 220) as u8,
                                (base + 4).clamp(60, 225) as u8,
                                255,
                            ]
                        }
                        2 => {
                            // Grass top (tinted by biome, so neutral bright green-white)
                            let g = (196 + noise * 2).clamp(150, 240) as u8;
                            [
                                (g as i32 - 28).max(80) as u8,
                                g,
                                (g as i32 - 42).max(60) as u8,
                                255,
                            ]
                        }
                        3 => {
                            // Dirt
                            let r = (134 + noise).clamp(80, 180) as u8;
                            let g = (96 + noise).clamp(55, 140) as u8;
                            let b = (67 + noise).clamp(38, 105) as u8;
                            [r, g, b, 255]
                        }
                        4 => {
                            // Oak planks
                            let seam = ty % 4 == 0;
                            let d = if seam { -28 } else { noise / 2 };
                            [
                                (176 + d).clamp(80, 220) as u8,
                                (140 + d).clamp(60, 190) as u8,
                                (92 + d).clamp(40, 140) as u8,
                                255,
                            ]
                        }
                        5 => {
                            // Water
                            let w = (180 + noise).clamp(140, 235) as u8;
                            [42, (132 + noise / 2).clamp(90, 200) as u8, w, 178]
                        }
                        6 => {
                            // Warm glowing lantern / sea lantern core
                            let border = tx == 0 || tx == 15 || ty == 0 || ty == 15;
                            if border {
                                [62, 54, 48, 255]
                            } else {
                                [
                                    255,
                                    (216 + noise).clamp(190, 255) as u8,
                                    (130 + noise).clamp(90, 200) as u8,
                                    255,
                                ]
                            }
                        }
                        7 => {
                            // Glass pane
                            let border = tx == 0 || tx == 15 || ty == 0 || ty == 15;
                            let glint = (tx + ty == 6 || tx + ty == 7) && tx > 2 && tx < 7;
                            if border {
                                [195, 225, 240, 210]
                            } else if glint {
                                [235, 248, 255, 165]
                            } else {
                                [170, 215, 235, 72]
                            }
                        }
                        8 => {
                            // Deep slate roof tile
                            let ridge = ty % 4 == 0;
                            let b = if ridge { 52 } else { 68 + noise };
                            [
                                b.clamp(35, 110) as u8,
                                (b + 6).clamp(40, 120) as u8,
                                (b + 18).clamp(50, 138) as u8,
                                255,
                            ]
                        }
                        9 => {
                            // Foliage leaves (cutout alpha)
                            let hole = (h & 3) == 0 && (tx + ty) % 3 == 0;
                            let g = (158 + noise * 2).clamp(95, 220) as u8;
                            [72, g, 64, if hole { 0 } else { 255 }]
                        }
                        10 => {
                            // Gold trim block
                            let bevel = tx == 0 || ty == 0 || tx == 15 || ty == 15;
                            let d = if bevel { -20 } else { noise };
                            [
                                (242 + d).clamp(180, 255) as u8,
                                (198 + d).clamp(140, 245) as u8,
                                (76 + d).clamp(40, 140) as u8,
                                255,
                            ]
                        }
                        _ => {
                            let c = (165 + noise).clamp(100, 230) as u8;
                            [c, c, c, 255]
                        }
                    };

                    let gx = tc * tile_stride + px;
                    let gy = tr * tile_stride + py;
                    let idx = ((gy * width + gx) * 4) as usize;
                    albedo[idx..idx + 4].copy_from_slice(&rgba);
                }
            }
        }

        Self {
            width,
            height,
            tile_size,
            padding,
            tile_stride,
            cols,
            rows,
            albedo_rgba: albedo,
            normal_rgba: None,
            specular_rgba: None,
        }
    }
}

/// 64x64 Minecraft player skin upload (RGBA8, 16,384 bytes).
/// Keys `"steve"` and `"alex"` override the default wide/slim fallback skins;
/// any other key (skin hash or username) is looked up via `EntityRenderInstance::skin_hash`.
#[derive(Debug, Clone)]
pub struct PlayerSkinUpload {
    pub key: String,
    pub rgba: Vec<u8>,
}

/// Visual archetype for articulated 3D entity, mob, and vehicle box rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityVisualKind {
    Player,
    Biped,
    Villager,
    Zombie,
    Skeleton,
    Creeper,
    Quadruped,
    Minecart,
    Boat,
    Item,
    /// Nothing but [`EntityRenderInstance::parts`], such as an item frame.
    Model,
    GenericBox,
}

/// A model with its place relative to the entity.
#[derive(Debug, Clone)]
pub struct ModelPart {
    pub shape: Arc<TexturedShape>,
    pub transform: Mat4,
}

/// Per-frame entity instance to render as crisp 3D Minecraft box models (with 64x64 skins for players).
#[derive(Debug, Clone)]
pub struct EntityRenderInstance {
    pub id: i32,
    pub kind: EntityVisualKind,
    pub position: [f32; 3],
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub body_yaw_rad: f32,
    pub limb_swing: f32,
    pub limb_swing_amount: f32,
    pub scale: f32,
    pub color_rgba: [u8; 4],
    pub sneaking: bool,
    pub skin_hash: Option<String>,
    pub slim_arms: bool,
    pub username: Option<String>,
    /// Belongs to the mask of mobs.
    pub is_mob: bool,
    /// Models around the position, for items and item frames.
    pub parts: Vec<ModelPart>,
    /// Block light and sky light around it, from 0 to 1.
    pub light: [f32; 2],
}

impl Default for EntityRenderInstance {
    fn default() -> Self {
        Self {
            id: 0,
            kind: EntityVisualKind::Player,
            position: [0.0, 64.0, 0.0],
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            body_yaw_rad: 0.0,
            limb_swing: 0.0,
            limb_swing_amount: 0.0,
            scale: 1.0,
            color_rgba: [72, 188, 240, 255],
            sneaking: false,
            skin_hash: None,
            slim_arms: false,
            username: None,
            is_mob: false,
            parts: Vec::new(),
            light: crate::entities::DAYLIGHT,
        }
    }
}

/// Vertex for 3D wireframe gizmos (camera splines, keyframe diamonds, camera frustums).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GizmoVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

impl GizmoVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x4,
    ];

    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Builds 3D camera spline paths, keyframe diamonds, and active camera frustum wireframe lines.
/// A camera that follows a player is drawn where its shot really goes.
pub fn build_camera_gizmos(
    project: &StageProject,
    active_cam: Option<&EvaluatedCamera>,
    show_splines: bool,
    show_frustum: bool,
) -> Vec<GizmoVertex> {
    let mut verts = Vec::new();
    let track_palette: [[f32; 4]; 4] = [
        [0.10, 0.92, 0.78, 1.0], // Cyan
        [1.00, 0.68, 0.22, 1.0], // Amber
        [0.95, 0.34, 0.76, 1.0], // Magenta
        [0.52, 0.94, 0.34, 1.0], // Lime
    ];

    let push_line = |out: &mut Vec<GizmoVertex>, a: Vec3, b: Vec3, col: [f32; 4]| {
        out.push(GizmoVertex {
            pos: a.to_array(),
            color: col,
        });
        out.push(GizmoVertex {
            pos: b.to_array(),
            color: col,
        });
    };

    if show_splines {
        for track in &project.camera_tracks {
            if !track.visible || track.keyframes.is_empty() {
                continue;
            }
            let col = track_palette[(track.color_slot as usize) % track_palette.len()];
            let mut min_t = f64::MAX;
            let mut max_t = f64::MIN;
            for kf in &track.keyframes {
                min_t = min_t.min(kf.time_secs);
                max_t = max_t.max(kf.time_secs);

                // Keyframe 3D diamond marker
                let c = match &track.follow {
                    Some(_) => match project.camera_shot(track, kf.time_secs) {
                        Some(shot) => shot.position,
                        None => kf.position,
                    },
                    None => kf.position,
                };
                let r = 1.6_f32;
                let top = c + Vec3::Y * r;
                let bot = c - Vec3::Y * r;
                let px = c + Vec3::X * r;
                let nx = c - Vec3::X * r;
                let pz = c + Vec3::Z * r;
                let nz = c - Vec3::Z * r;
                let bright = [col[0] * 1.4, col[1] * 1.4, col[2] * 1.4, 1.0];
                for p in [px, nx, pz, nz] {
                    push_line(&mut verts, top, p, bright);
                    push_line(&mut verts, bot, p, bright);
                }
                push_line(&mut verts, px, pz, bright);
                push_line(&mut verts, pz, nx, bright);
                push_line(&mut verts, nx, nz, bright);
                push_line(&mut verts, nz, px, bright);
            }

            if track.keyframes.len() >= 2 && max_t > min_t {
                let steps = (track.keyframes.len() * 24).clamp(32, 160);
                let mut prev: Option<Vec3> = None;
                for i in 0..=steps {
                    let t = min_t + (max_t - min_t) * (i as f64 / steps as f64);
                    let eval = if track.follow.is_some() {
                        project.camera_shot(track, t)
                    } else {
                        evaluate_camera_track(track, t)
                    };
                    if let Some(eval) = eval {
                        if let Some(p0) = prev {
                            push_line(&mut verts, p0, eval.position, col);
                        }
                        prev = Some(eval.position);
                    }
                }
            }
        }
    }

    if show_frustum && let Some(cam) = active_cam {
        let pose = CameraPose::from(*cam);
        let fwd = pose.forward();
        let right = pose.right();
        let up = pose.up();
        let dist = 12.0_f32;
        let half_h = dist * (pose.fov_deg.clamp(20.0, 120.0).to_radians() * 0.5).tan();
        let half_w = half_h * (16.0 / 9.0);
        let center = pose.position + fwd * dist;
        let tl = center + up * half_h - right * half_w;
        let tr = center + up * half_h + right * half_w;
        let bl = center - up * half_h - right * half_w;
        let br = center - up * half_h + right * half_w;
        let fcol = [1.0, 0.92, 0.42, 1.0];
        for corner in [tl, tr, bl, br] {
            push_line(&mut verts, pose.position, corner, fcol);
        }
        push_line(&mut verts, tl, tr, fcol);
        push_line(&mut verts, tr, br, fcol);
        push_line(&mut verts, br, bl, fcol);
        push_line(&mut verts, bl, tl, fcol);
    }

    verts
}

/// Complete per-frame scene parameters passed into `StageRenderer`.
#[derive(Debug, Clone)]
pub struct RenderFrameParams {
    pub camera: CameraPose,
    /// Visible world-space height in an orthographic viewport.
    pub orthographic_height: Option<f32>,
    pub look: LookSettings,
    pub time_secs: f32,
    /// Moment on the timeline that clouds, the aurora and shooting stars are drawn at, so the
    /// viewport shows them where the export does.
    pub sky_time: f32,
    pub render_distance_chunks: u32,
    pub entities: Vec<EntityRenderInstance>,
    pub gizmos: Vec<GizmoVertex>,
    pub show_gizmos: bool,
    pub near_plane: f32,
    pub far_plane: f32,
    /// Anti-aliasing samples per pixel for offscreen frames. The viewport always uses one.
    pub samples: u32,
    /// Even steps while the shutter is open. Empty means no motion blur.
    pub shutter: Vec<ShutterMoment>,
    /// Also draws what [`crate::StageRenderer::frame_passes`] returns.
    pub passes: bool,
    /// Color table of the viewport and of SDR pictures.
    pub lut: Option<Arc<Lut>>,
}

/// What the camera sees at one moment while the shutter is open.
#[derive(Debug, Clone)]
pub struct ShutterMoment {
    pub camera: CameraPose,
    pub time_secs: f32,
    /// `None` when nothing moves, so that all moments share [`RenderFrameParams::entities`].
    pub entities: Option<Vec<EntityRenderInstance>>,
}

impl Default for RenderFrameParams {
    fn default() -> Self {
        Self {
            camera: CameraPose {
                position: Vec3::new(0.0, 80.0, 64.0),
                yaw_deg: 0.0,
                pitch_deg: -18.0,
                roll_deg: 0.0,
                fov_deg: 70.0,
            },
            orthographic_height: None,
            look: LookSettings::from_preset(stage_types::LookPresetKind::CinematicVibrant),
            time_secs: 0.0,
            sky_time: 0.0,
            render_distance_chunks: 64,
            entities: Vec::new(),
            gizmos: Vec::new(),
            show_gizmos: true,
            near_plane: 0.15,
            far_plane: 4096.0,
            samples: 1,
            shutter: Vec::new(),
            passes: false,
            lut: None,
        }
    }
}

/// Live telemetry snapshot from `StageRenderer`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RendererStats {
    pub vram_bytes: u64,
    pub vram_budget_bytes: u64,
    pub chunks_full: u32,
    pub chunks_lod: u32,
    pub drawn_chunks: u32,
    pub culled_chunks: u32,
    pub drawn_triangles: u64,
}

/// 6-plane view frustum extracted from a wgpu `[0, 1]` clip-space View-Projection matrix.
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    /// Planes `(nx, ny, nz, d)` pointing inward; point is inside if `n.dot(p) + d >= 0`.
    pub planes: [Vec4; 6],
}

impl Frustum {
    /// Extracts the 6 frustum planes using Gribb-Hartmann for right-handed wgpu `[0, 1]` Z range.
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        let raw = [
            r3 + r0, // Left:   x >= -w
            r3 - r0, // Right:  x <=  w
            r3 + r1, // Bottom: y >= -w
            r3 - r1, // Top:    y <=  w
            r2,      // Near:   z >=  0  (wgpu NDC z in [0, 1])
            r3 - r2, // Far:    z <=  w
        ];

        let mut planes = [Vec4::ZERO; 6];
        for (dst, p) in planes.iter_mut().zip(raw.iter()) {
            let len = p.truncate().length();
            *dst = if len > 1e-7 { *p / len } else { *p };
        }
        Self { planes }
    }

    /// Returns true if the world-space AABB `[min, max]` intersects or lies inside the frustum.
    #[inline]
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        for p in &self.planes {
            let px = if p.x >= 0.0 { max[0] } else { min[0] };
            let py = if p.y >= 0.0 { max[1] } else { min[1] };
            let pz = if p.z >= 0.0 { max[2] } else { min[2] };
            if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Computes the camera's perspective projection matrix for wgpu (`[0, 1]` Z depth, RH).
pub fn camera_projection(fov_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let fov_rad = fov_deg.clamp(15.0, 130.0).to_radians();
    Mat4::perspective_rh(
        fov_rad,
        aspect.max(0.05),
        near.max(0.05),
        far.max(near + 1.0),
    )
}

/// Maps near to 1 and far to 0, preserving floating-point depth precision at distance.
pub(crate) fn reversed_camera_projection(fov_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let near = near.max(0.05);
    let far = far.max(near + 1.0);
    let mut proj = camera_projection(fov_deg, aspect, near, far);
    let depth_scale = near / (far - near);
    proj.z_axis.z = depth_scale;
    proj.w_axis.z = far * depth_scale;
    proj
}

/// Computes normalized sun direction vector from `LookSettings` (time of day or explicit angles).
pub fn compute_sun_direction(look: &LookSettings) -> Vec3 {
    let (elev_deg, azim_deg) = if look.custom_sun && look.style == stage_types::VisualStyle::Vibrant
    {
        (look.sun_elevation_deg, look.sun_azimuth_deg)
    } else {
        // Compute natural solar arc from time_of_day (6h = sunrise 0 deg, 12h = zenith 68 deg, 18h = sunset 0 deg)
        let h = look.time_of_day.rem_euclid(24.0);
        let day_angle = ((h - 6.0) / 24.0) * std::f32::consts::TAU;
        let elev = day_angle.sin() * 68.0;
        let azim = 90.0 + ((h - 6.0) / 12.0) * 180.0;
        (elev, azim)
    };

    let elev = elev_deg.to_radians();
    let azim = azim_deg.to_radians();
    let ce = elev.cos();
    Vec3::new(ce * azim.sin(), elev.sin(), -ce * azim.cos()).normalize_or_zero()
}

/// Renderers that hold the terrain of the live viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveBackends {
    /// Rasterization and hardware ray tracing, which share their geometry.
    pub raster: bool,
    pub path_tracer: bool,
}
