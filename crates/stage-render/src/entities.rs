//! Articulated 3D Minecraft box model generator with full 64x64 player skin UV mapping,
//! 3D outer overlay layers (Hat, Jacket, Sleeves, Pants), wide/slim arms, and procedural Steve/Alex skins.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use hashbrown::HashMap;

use crate::types::{EntityRenderInstance, EntityVisualKind};

/// Sentinel `skin_layer` value indicating untextured vertex-colored geometry (mobs/items/boxes).
pub const ENTITY_UNTEXTURED_LAYER: u32 = u32::MAX;

/// Open sky and no lamp.
pub const DAYLIGHT: [f32; 2] = [0.0, 1.0];

/// Vertex for articulated 3D entity box meshes (60 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct EntityVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub skin_layer: u32,
    /// Block light and sky light at the entity, from 0 to 1.
    pub light: [f32; 2],
}

impl EntityVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Uint32,
        5 => Float32x2,
    ];

    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Generates a classic 64x64 RGBA8 procedural Steve fallback skin.
pub fn generate_procedural_steve_skin() -> Vec<u8> {
    generate_procedural_skin(false)
}

/// Generates a classic 64x64 RGBA8 procedural Alex fallback skin (slim 3px arms).
pub fn generate_procedural_alex_skin() -> Vec<u8> {
    generate_procedural_skin(true)
}

fn fill_rect(img: &mut [u8], x0: u32, y0: u32, w: u32, h: u32, rgba: [u8; 4]) {
    for y in y0..(y0 + h).min(64) {
        for x in x0..(x0 + w).min(64) {
            let idx = ((y * 64 + x) * 4) as usize;
            img[idx..idx + 4].copy_from_slice(&rgba);
        }
    }
}

fn set_px(img: &mut [u8], x: u32, y: u32, rgba: [u8; 4]) {
    if x < 64 && y < 64 {
        let idx = ((y * 64 + x) * 4) as usize;
        img[idx..idx + 4].copy_from_slice(&rgba);
    }
}

fn generate_procedural_skin(is_alex: bool) -> Vec<u8> {
    // Transparent by default so overlay layers only show where painted
    let mut img = vec![0u8; 64 * 64 * 4];

    let (skin, skin_shade, hair, shirt, shirt_dark, pants, shoe, eye_col) = if is_alex {
        (
            [236, 194, 162, 255],
            [218, 172, 140, 255],
            [184, 98, 42, 255],
            [102, 164, 72, 255],
            [78, 134, 54, 255],
            [92, 74, 58, 255],
            [72, 68, 66, 255],
            [68, 128, 56, 255],
        )
    } else {
        (
            [198, 152, 118, 255],
            [178, 132, 98, 255],
            [62, 42, 28, 255],
            [38, 166, 174, 255],
            [28, 132, 142, 255],
            [62, 62, 126, 255],
            [94, 94, 98, 255],
            [68, 56, 132, 255],
        )
    };

    // Head base (0,0 -> 32x16)
    fill_rect(&mut img, 0, 0, 32, 16, skin);
    fill_rect(&mut img, 8, 0, 8, 8, hair); // top
    fill_rect(&mut img, 24, 8, 8, 8, hair); // back
    fill_rect(&mut img, 0, 8, 8, 4, hair); // right side hair
    fill_rect(&mut img, 16, 8, 8, 4, hair); // left side hair
    fill_rect(&mut img, 8, 8, 8, 2, hair); // forehead fringe
    // Eyes & nose/mouth on front face (8..16, 8..16)
    set_px(&mut img, 9, 11, [245, 245, 250, 255]);
    set_px(&mut img, 10, 11, eye_col);
    set_px(&mut img, 13, 11, eye_col);
    set_px(&mut img, 14, 11, [245, 245, 250, 255]);
    fill_rect(&mut img, 11, 12, 2, 1, skin_shade);
    fill_rect(
        &mut img,
        10,
        13,
        4,
        2,
        if is_alex {
            [214, 146, 122, 255]
        } else {
            [112, 74, 54, 255]
        },
    );

    // Subtle 3D Hat overlay accent (32,0 -> 32x16)
    fill_rect(&mut img, 40, 0, 8, 8, [hair[0], hair[1], hair[2], 220]);
    fill_rect(&mut img, 40, 8, 8, 2, [hair[0], hair[1], hair[2], 220]);

    // Torso base (16,16 -> 24x16)
    fill_rect(&mut img, 16, 16, 24, 16, shirt);
    fill_rect(&mut img, 20, 29, 8, 3, shirt_dark);
    fill_rect(&mut img, 22, 20, 4, 2, skin); // V-neck collar

    // Jacket overlay belt (16,32 -> 24x16)
    fill_rect(&mut img, 20, 44, 8, 2, [74, 54, 38, 245]);
    fill_rect(&mut img, 23, 44, 2, 2, [215, 185, 92, 255]); // belt buckle

    // Right Arm (40,16) + Left Arm (32,48)
    let arm_w = if is_alex { 3 } else { 4 };
    fill_rect(&mut img, 40, 16, 16, 16, skin);
    fill_rect(&mut img, 40, 16, 16, 8, shirt);
    fill_rect(&mut img, 32, 48, 16, 16, skin);
    fill_rect(&mut img, 32, 48, 16, 8, shirt);
    // Sleeve cuff overlay
    fill_rect(
        &mut img,
        44,
        39,
        arm_w,
        2,
        [shirt_dark[0], shirt_dark[1], shirt_dark[2], 230],
    );
    fill_rect(
        &mut img,
        60,
        55,
        arm_w,
        2,
        [shirt_dark[0], shirt_dark[1], shirt_dark[2], 230],
    );

    // Right Leg (0,16) + Left Leg (16,48)
    fill_rect(&mut img, 0, 16, 16, 16, pants);
    fill_rect(&mut img, 0, 29, 16, 3, shoe);
    fill_rect(&mut img, 16, 48, 16, 16, pants);
    fill_rect(&mut img, 16, 61, 16, 3, shoe);

    img
}

/// Appends an untextured solid-color 3D box (for non-player mobs/items/generic boxes).
#[allow(clippy::too_many_arguments)]
fn append_solid_box(
    verts: &mut Vec<EntityVertex>,
    indices: &mut Vec<u32>,
    world_origin: Vec3,
    body_rot: Mat3,
    pivot_local: Vec3,
    part_rot: Mat3,
    box_min: Vec3,
    box_max: Vec3,
    color: [f32; 4],
) {
    let corners = [
        Vec3::new(box_min.x, box_min.y, box_min.z),
        Vec3::new(box_max.x, box_min.y, box_min.z),
        Vec3::new(box_max.x, box_max.y, box_min.z),
        Vec3::new(box_min.x, box_max.y, box_min.z),
        Vec3::new(box_min.x, box_min.y, box_max.z),
        Vec3::new(box_max.x, box_min.y, box_max.z),
        Vec3::new(box_max.x, box_max.y, box_max.z),
        Vec3::new(box_min.x, box_max.y, box_max.z),
    ];

    let xform = |p: Vec3| -> Vec3 { world_origin + body_rot * (pivot_local + part_rot * p) };
    let n_rot = body_rot * part_rot;

    let faces: [([usize; 4], Vec3); 6] = [
        ([3, 2, 6, 7], Vec3::Y),
        ([0, 4, 5, 1], -Vec3::Y),
        ([1, 5, 6, 2], Vec3::X),
        ([4, 0, 3, 7], -Vec3::X),
        ([4, 7, 6, 5], Vec3::Z),
        ([0, 1, 2, 3], -Vec3::Z),
    ];

    for (quad, n_local) in faces {
        let base = verts.len() as u32;
        let n_world = (n_rot * n_local).normalize_or_zero();
        for idx in quad {
            let p = xform(corners[idx]);
            verts.push(EntityVertex {
                pos: p.to_array(),
                normal: n_world.to_array(),
                uv: [0.0, 0.0],
                color,
                skin_layer: ENTITY_UNTEXTURED_LAYER,
                light: DAYLIGHT,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Appends a Minecraft 64x64 UV-mapped box part (facing +Z in local entity space).
/// `(u0, v0)` is the top-left origin in 64x64 skin texels; `(tw, th, td)` are pixel dimensions.
#[allow(clippy::too_many_arguments)]
fn append_mc_uv_box(
    verts: &mut Vec<EntityVertex>,
    indices: &mut Vec<u32>,
    world_origin: Vec3,
    body_rot: Mat3,
    pivot_local: Vec3,
    part_rot: Mat3,
    box_min: Vec3,
    box_max: Vec3,
    u0: f32,
    v0: f32,
    tw: f32,
    th: f32,
    td: f32,
    skin_layer: u32,
) {
    let c = [
        Vec3::new(box_min.x, box_min.y, box_min.z), // 0: minX, minY, minZ
        Vec3::new(box_max.x, box_min.y, box_min.z), // 1: maxX, minY, minZ
        Vec3::new(box_max.x, box_max.y, box_min.z), // 2: maxX, maxY, minZ
        Vec3::new(box_min.x, box_max.y, box_min.z), // 3: minX, maxY, minZ
        Vec3::new(box_min.x, box_min.y, box_max.z), // 4: minX, minY, maxZ
        Vec3::new(box_max.x, box_min.y, box_max.z), // 5: maxX, minY, maxZ
        Vec3::new(box_max.x, box_max.y, box_max.z), // 6: maxX, maxY, maxZ
        Vec3::new(box_min.x, box_max.y, box_max.z), // 7: minX, maxY, maxZ
    ];

    let xform = |p: Vec3| -> Vec3 { world_origin + body_rot * (pivot_local + part_rot * p) };
    let n_rot = body_rot * part_rot;
    let inv = 1.0 / 64.0;
    let uv = |u: f32, v: f32| -> [f32; 2] { [u * inv, v * inv] };

    // Standard Minecraft 64x64 skin net (front faces +Z in local entity space):
    // Top (+Y):    u=[u0+td .. u0+td+tw],         v=[v0 .. v0+td]
    // Bottom (-Y): u=[u0+td+tw .. u0+td+2*tw],    v=[v0 .. v0+td]
    // Right (-X):  u=[u0 .. u0+td],               v=[v0+td .. v0+td+th]
    // Front (+Z):  u=[u0+td .. u0+td+tw],         v=[v0+td .. v0+td+th]
    // Left (+X):   u=[u0+td+tw .. u0+2*td+tw],    v=[v0+td .. v0+td+th]
    // Back (-Z):   u=[u0+2*td+tw .. u0+2*td+2*tw],v=[v0+td .. v0+td+th]
    let face_specs: [([usize; 4], [[f32; 2]; 4], Vec3); 6] = [
        // Top (+Y): CCW when viewed from +Y -> [3, 7, 6, 2]
        (
            [3, 7, 6, 2],
            [
                uv(u0 + td, v0),
                uv(u0 + td, v0 + td),
                uv(u0 + td + tw, v0 + td),
                uv(u0 + td + tw, v0),
            ],
            Vec3::Y,
        ),
        // Bottom (-Y): CCW when viewed from -Y -> [4, 0, 1, 5]
        (
            [4, 0, 1, 5],
            [
                uv(u0 + td + tw, v0),
                uv(u0 + td + tw, v0 + td),
                uv(u0 + td + 2.0 * tw, v0 + td),
                uv(u0 + td + 2.0 * tw, v0),
            ],
            -Vec3::Y,
        ),
        // Front (+Z): CCW when viewed from +Z -> [4, 5, 6, 7] (bottom-left, bottom-right, top-right, top-left)
        (
            [4, 5, 6, 7],
            [
                uv(u0 + td, v0 + td + th),
                uv(u0 + td + tw, v0 + td + th),
                uv(u0 + td + tw, v0 + td),
                uv(u0 + td, v0 + td),
            ],
            Vec3::Z,
        ),
        // Back (-Z): CCW when viewed from -Z -> [1, 0, 3, 2]
        (
            [1, 0, 3, 2],
            [
                uv(u0 + 2.0 * td + tw, v0 + td + th),
                uv(u0 + 2.0 * td + 2.0 * tw, v0 + td + th),
                uv(u0 + 2.0 * td + 2.0 * tw, v0 + td),
                uv(u0 + 2.0 * td + tw, v0 + td),
            ],
            -Vec3::Z,
        ),
        // Right side of entity (-X): CCW when viewed from -X -> [0, 4, 7, 3]
        (
            [0, 4, 7, 3],
            [
                uv(u0, v0 + td + th),
                uv(u0 + td, v0 + td + th),
                uv(u0 + td, v0 + td),
                uv(u0, v0 + td),
            ],
            -Vec3::X,
        ),
        // Left side of entity (+X): CCW when viewed from +X -> [5, 1, 2, 6]
        (
            [5, 1, 2, 6],
            [
                uv(u0 + td + tw, v0 + td + th),
                uv(u0 + 2.0 * td + tw, v0 + td + th),
                uv(u0 + 2.0 * td + tw, v0 + td),
                uv(u0 + td + tw, v0 + td),
            ],
            Vec3::X,
        ),
    ];

    for (quad, uvs, n_local) in face_specs {
        let base = verts.len() as u32;
        let n_world = (n_rot * n_local).normalize_or_zero();
        for i in 0..4 {
            verts.push(EntityVertex {
                pos: xform(c[quad[i]]).to_array(),
                normal: n_world.to_array(),
                uv: uvs[i],
                color: [1.0, 1.0, 1.0, 1.0],
                skin_layer,
                light: DAYLIGHT,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn append_parts(
    verts: &mut Vec<EntityVertex>,
    indices: &mut Vec<u32>,
    ent: &EntityRenderInstance,
    motion: Mat4,
    skin_lookup: &HashMap<String, u32>,
) {
    let place = Mat4::from_translation(Vec3::from_array(ent.position)) * motion;
    for part in &ent.parts {
        let transform = place * part.transform;
        let mut texture = None;
        for face in &part.shape.faces {
            // Neighbouring faces mostly share their picture.
            let skin_layer = match texture {
                Some((key, layer)) if Arc::ptr_eq(key, &face.texture) => layer,
                _ => match skin_lookup.get(&*face.texture) {
                    Some(&layer) => {
                        texture = Some((&face.texture, layer));
                        layer
                    }
                    None => continue,
                },
            };
            let corners = face
                .corners
                .map(|corner| transform.transform_point3(Vec3::from_array(corner)));
            let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
            let base = verts.len() as u32;
            for (corner, uv) in corners.iter().zip(face.uvs) {
                verts.push(EntityVertex {
                    pos: corner.to_array(),
                    normal: normal.normalize_or_zero().to_array(),
                    uv,
                    color: [1.0; 4],
                    skin_layer,
                    light: DAYLIGHT,
                });
            }
            indices.extend([0, 1, 2, 0, 2, 3].map(|corner| base + corner));
        }
    }
}

/// Resolves which 64x64 skin texture layer to use for a player entity.
fn resolve_skin_layer(ent: &EntityRenderInstance, skin_lookup: &HashMap<String, u32>) -> u32 {
    if let Some(hash) = &ent.skin_hash
        && let Some(&layer) = skin_lookup.get(&hash.to_ascii_lowercase())
    {
        return layer;
    }
    if let Some(name) = &ent.username
        && let Some(&layer) = skin_lookup.get(&name.to_ascii_lowercase())
    {
        return layer;
    }
    if ent.slim_arms { 1 } else { 0 }
}

/// Builds articulated 3D Minecraft box meshes (with 64x64 skins + 3D overlays for players)
/// for all active entities in the current frame.
pub fn build_entity_geometry<'a>(
    entities: impl IntoIterator<Item = &'a EntityRenderInstance>,
    time_secs: f32,
    skin_lookup: &HashMap<String, u32>,
) -> (Vec<EntityVertex>, Vec<u32>) {
    let entities = entities.into_iter();
    let count = entities.size_hint().1.unwrap_or(0);
    let mut verts = Vec::with_capacity(count * 288);
    let mut indices = Vec::with_capacity(count * 432);

    for ent in entities {
        let first_vertex = verts.len();
        let s = ent.scale.clamp(0.15, 6.0);
        let px = s / 16.0; // 1 Minecraft skin pixel = 1/16 block
        let origin = Vec3::from_array(ent.position);
        let base_rgb = [
            ent.color_rgba[0] as f32 / 255.0,
            ent.color_rgba[1] as f32 / 255.0,
            ent.color_rgba[2] as f32 / 255.0,
        ];
        let alpha = (ent.color_rgba[3] as f32 / 255.0).max(0.2);

        // Minecraft entity yaw: 0 faces +Z, +90 faces -X, 180 faces -Z, -90 faces +X.
        let body_rot = Mat3::from_rotation_y(-ent.body_yaw_rad);
        let swing = (ent.limb_swing * 0.6662).cos() * 1.15 * ent.limb_swing_amount.clamp(0.0, 1.0);

        match ent.kind {
            EntityVisualKind::Player => {
                let skin_layer = resolve_skin_layer(ent, skin_lookup);
                let crouch_y = if ent.sneaking { -2.2 * px } else { 0.0 };
                let torso_tilt = if ent.sneaking { 0.46 } else { 0.0 };
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.35, 1.35));

                // 1. Head (8x8x8) @ (0, 0) + Hat overlay (+0.5px) @ (32, 0)
                let head_pivot = Vec3::new(0.0, 24.0 * px + crouch_y, 0.0);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-4.0 * px, 0.0, -4.0 * px),
                    Vec3::new(4.0 * px, 8.0 * px, 4.0 * px),
                    0.0,
                    0.0,
                    8.0,
                    8.0,
                    8.0,
                    skin_layer,
                );
                let hat_inf = 0.5 * px;
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-4.0 * px - hat_inf, -hat_inf, -4.0 * px - hat_inf),
                    Vec3::new(4.0 * px + hat_inf, 8.0 * px + hat_inf, 4.0 * px + hat_inf),
                    32.0,
                    0.0,
                    8.0,
                    8.0,
                    8.0,
                    skin_layer,
                );

                // 2. Body (8x12x4) @ (16, 16) + Jacket overlay (+0.25px) @ (16, 32)
                let body_pivot = Vec3::new(0.0, 12.0 * px + crouch_y, 0.0);
                let torso_rot = Mat3::from_rotation_x(torso_tilt);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    body_pivot,
                    torso_rot,
                    Vec3::new(-4.0 * px, 0.0, -2.0 * px),
                    Vec3::new(4.0 * px, 12.0 * px, 2.0 * px),
                    16.0,
                    16.0,
                    8.0,
                    12.0,
                    4.0,
                    skin_layer,
                );
                let ov = 0.25 * px;
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    body_pivot,
                    torso_rot,
                    Vec3::new(-4.0 * px - ov, -ov, -2.0 * px - ov),
                    Vec3::new(4.0 * px + ov, 12.0 * px + ov, 2.0 * px + ov),
                    16.0,
                    32.0,
                    8.0,
                    12.0,
                    4.0,
                    skin_layer,
                );

                // 3. Arms: wide 4px or slim 3px + 3D Sleeves
                let arm_tw = if ent.slim_arms { 3.0_f32 } else { 4.0_f32 };
                let arm_hw = (arm_tw * 0.5) * px;
                let arm_x_off = (4.0 + arm_tw * 0.5) * px;
                let arm_y = 22.0 * px + crouch_y;

                // Right Arm (-X in entity space) @ (40, 16) + Right Sleeve @ (40, 32)
                let arm_r_pivot = Vec3::new(-arm_x_off, arm_y, 0.0);
                let arm_r_rot = Mat3::from_rotation_x(-swing * 0.85 + torso_tilt * 0.5)
                    * Mat3::from_rotation_z(-0.04);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    arm_r_pivot,
                    arm_r_rot,
                    Vec3::new(-arm_hw, -10.0 * px, -2.0 * px),
                    Vec3::new(arm_hw, 2.0 * px, 2.0 * px),
                    40.0,
                    16.0,
                    arm_tw,
                    12.0,
                    4.0,
                    skin_layer,
                );
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    arm_r_pivot,
                    arm_r_rot,
                    Vec3::new(-arm_hw - ov, -10.0 * px - ov, -2.0 * px - ov),
                    Vec3::new(arm_hw + ov, 2.0 * px + ov, 2.0 * px + ov),
                    40.0,
                    32.0,
                    arm_tw,
                    12.0,
                    4.0,
                    skin_layer,
                );

                // Left Arm (+X in entity space) @ (32, 48) + Left Sleeve @ (48, 48)
                let arm_l_pivot = Vec3::new(arm_x_off, arm_y, 0.0);
                let arm_l_rot = Mat3::from_rotation_x(swing * 0.85 + torso_tilt * 0.5)
                    * Mat3::from_rotation_z(0.04);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    arm_l_pivot,
                    arm_l_rot,
                    Vec3::new(-arm_hw, -10.0 * px, -2.0 * px),
                    Vec3::new(arm_hw, 2.0 * px, 2.0 * px),
                    32.0,
                    48.0,
                    arm_tw,
                    12.0,
                    4.0,
                    skin_layer,
                );
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    arm_l_pivot,
                    arm_l_rot,
                    Vec3::new(-arm_hw - ov, -10.0 * px - ov, -2.0 * px - ov),
                    Vec3::new(arm_hw + ov, 2.0 * px + ov, 2.0 * px + ov),
                    48.0,
                    48.0,
                    arm_tw,
                    12.0,
                    4.0,
                    skin_layer,
                );

                // 4. Right Leg (-X) @ (0, 16) + Right Pants @ (0, 32)
                let leg_z = if ent.sneaking { -3.0 * px } else { 0.0 };
                let leg_r_pivot = Vec3::new(-2.0 * px, 12.0 * px, leg_z);
                let leg_r_rot = Mat3::from_rotation_x(swing);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    leg_r_pivot,
                    leg_r_rot,
                    Vec3::new(-2.0 * px, -12.0 * px, -2.0 * px),
                    Vec3::new(2.0 * px, 0.0, 2.0 * px),
                    0.0,
                    16.0,
                    4.0,
                    12.0,
                    4.0,
                    skin_layer,
                );
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    leg_r_pivot,
                    leg_r_rot,
                    Vec3::new(-2.0 * px - ov, -12.0 * px - ov, -2.0 * px - ov),
                    Vec3::new(2.0 * px + ov, ov, 2.0 * px + ov),
                    0.0,
                    32.0,
                    4.0,
                    12.0,
                    4.0,
                    skin_layer,
                );

                // 5. Left Leg (+X) @ (16, 48) + Left Pants @ (0, 48)
                let leg_l_pivot = Vec3::new(2.0 * px, 12.0 * px, leg_z);
                let leg_l_rot = Mat3::from_rotation_x(-swing);
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    leg_l_pivot,
                    leg_l_rot,
                    Vec3::new(-2.0 * px, -12.0 * px, -2.0 * px),
                    Vec3::new(2.0 * px, 0.0, 2.0 * px),
                    16.0,
                    48.0,
                    4.0,
                    12.0,
                    4.0,
                    skin_layer,
                );
                append_mc_uv_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    leg_l_pivot,
                    leg_l_rot,
                    Vec3::new(-2.0 * px - ov, -12.0 * px - ov, -2.0 * px - ov),
                    Vec3::new(2.0 * px + ov, ov, 2.0 * px + ov),
                    0.0,
                    48.0,
                    4.0,
                    12.0,
                    4.0,
                    skin_layer,
                );
            }
            EntityVisualKind::Villager => {
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.1, 1.1));
                let skin = [0.74, 0.54, 0.42, alpha];
                let nose_col = [0.68, 0.48, 0.36, alpha];
                let robe = [
                    (base_rgb[0] * 0.65 + 0.20).min(1.0),
                    (base_rgb[1] * 0.55 + 0.14).min(1.0),
                    (base_rgb[2] * 0.45 + 0.10).min(1.0),
                    alpha,
                ];
                let robe_dark = [robe[0] * 0.72, robe[1] * 0.72, robe[2] * 0.72, alpha];

                // Tall Villager Head (8x10x8 px) + Iconic Nose (2x4x2 px)
                let head_pivot = Vec3::new(0.0, 24.0 * px, 0.0);
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-4.0 * px, 0.0, -4.0 * px),
                    Vec3::new(4.0 * px, 10.0 * px, 4.0 * px),
                    skin,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-px, -px, 4.0 * px),
                    Vec3::new(1.0 * px, 3.0 * px, 6.0 * px),
                    nose_col,
                );
                // Long Robe Coat (8x18x6 px)
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 6.0 * px, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-4.5 * px, 0.0, -3.0 * px),
                    Vec3::new(4.5 * px, 18.0 * px, 3.0 * px),
                    robe,
                );
                // Crossed folded villager arms across chest
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 17.0 * px, 3.0 * px),
                    Mat3::from_rotation_x(-0.65),
                    Vec3::new(-6.0 * px, -2.0 * px, -2.0 * px),
                    Vec3::new(6.0 * px, 2.0 * px, 2.0 * px),
                    robe_dark,
                );
                // Lower legs beneath robe
                for (lx, sw) in [(-2.0 * px, swing * 0.75), (2.0 * px, -swing * 0.75)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 12.0 * px, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-1.9 * px, -12.0 * px, -1.9 * px),
                        Vec3::new(1.9 * px, 0.0, 1.9 * px),
                        robe_dark,
                    );
                }
            }
            EntityVisualKind::Zombie => {
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.2, 1.2));
                let z_skin = [0.34, 0.56, 0.28, alpha];
                let z_shirt = [0.18, 0.58, 0.62, alpha];
                let z_pants = [0.28, 0.26, 0.52, alpha];
                let arm_bob = (time_secs * 2.4 + ent.id as f32).sin() * 0.07;

                // Head
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 24.0 * px, 0.0),
                    head_rot,
                    Vec3::new(-4.0 * px, 0.0, -4.0 * px),
                    Vec3::new(4.0 * px, 8.0 * px, 4.0 * px),
                    z_skin,
                );
                // Torso
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 12.0 * px, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-4.0 * px, 0.0, -2.0 * px),
                    Vec3::new(4.0 * px, 12.0 * px, 2.0 * px),
                    z_shirt,
                );
                // Raised outstretched horizontal Zombie arms (-PI/2 pitch + subtle bob)
                let raised_l = Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2 + arm_bob);
                let raised_r = Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2 - arm_bob);
                for (ax, rot) in [(-6.0 * px, raised_r), (6.0 * px, raised_l)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(ax, 22.0 * px, 0.0),
                        rot,
                        Vec3::new(-2.0 * px, -10.0 * px, -2.0 * px),
                        Vec3::new(2.0 * px, 2.0 * px, 2.0 * px),
                        z_skin,
                    );
                }
                // Legs
                for (lx, sw) in [(-2.0 * px, swing), (2.0 * px, -swing)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 12.0 * px, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-2.0 * px, -12.0 * px, -2.0 * px),
                        Vec3::new(2.0 * px, 0.0, 2.0 * px),
                        z_pants,
                    );
                }
            }
            EntityVisualKind::Skeleton => {
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.2, 1.2));
                let bone = [0.84, 0.84, 0.80, alpha];
                let bone_dark = [0.64, 0.64, 0.60, alpha];

                // Skull
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 24.0 * px, 0.0),
                    head_rot,
                    Vec3::new(-4.0 * px, 0.0, -4.0 * px),
                    Vec3::new(4.0 * px, 8.0 * px, 4.0 * px),
                    bone,
                );
                // Narrow ribcage torso
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 12.0 * px, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-3.8 * px, 0.0, -1.8 * px),
                    Vec3::new(3.8 * px, 12.0 * px, 1.8 * px),
                    bone_dark,
                );
                // Thin 2px skeletal arms (2x12x2 px)
                for (ax, sw) in [
                    (-5.0 * px, -0.35 - swing * 0.5),
                    (5.0 * px, -0.35 + swing * 0.5),
                ] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(ax, 22.0 * px, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-px, -10.0 * px, -px),
                        Vec3::new(1.0 * px, 2.0 * px, 1.0 * px),
                        bone,
                    );
                }
                // Thin 2px skeletal legs (2x12x2 px)
                for (lx, sw) in [(-2.0 * px, swing), (2.0 * px, -swing)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 12.0 * px, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-px, -12.0 * px, -px),
                        Vec3::new(1.0 * px, 0.0, 1.0 * px),
                        bone,
                    );
                }
            }
            EntityVisualKind::Creeper => {
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.0, 1.0));
                let c_green = [0.26, 0.68, 0.24, alpha];
                let c_dark = [0.16, 0.46, 0.16, alpha];
                let c_face = [0.06, 0.10, 0.06, alpha];

                // Head (8x8x8) @ y = 18px + iconic dark Creeper face detail
                let head_pivot = Vec3::new(0.0, 18.0 * px, 0.0);
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-4.0 * px, 0.0, -4.0 * px),
                    Vec3::new(4.0 * px, 8.0 * px, 4.0 * px),
                    c_green,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-2.8 * px, 4.0 * px, 3.9 * px),
                    Vec3::new(-px, 5.8 * px, 4.2 * px),
                    c_face,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(1.0 * px, 4.0 * px, 3.9 * px),
                    Vec3::new(2.8 * px, 5.8 * px, 4.2 * px),
                    c_face,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    head_pivot,
                    head_rot,
                    Vec3::new(-1.5 * px, 1.5 * px, 3.9 * px),
                    Vec3::new(1.5 * px, 3.8 * px, 4.2 * px),
                    c_face,
                );
                // Tall narrow upright body (8x12x4) @ y = 6..18px
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 6.0 * px, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-4.0 * px, 0.0, -2.0 * px),
                    Vec3::new(4.0 * px, 12.0 * px, 2.0 * px),
                    c_green,
                );
                // 4 short stubby animated Creeper legs (4x6x4) in front & back pairs
                for (lx, lz, phase) in [
                    (-2.0 * px, 4.0 * px, swing * 1.15),
                    (2.0 * px, 4.0 * px, -swing * 1.15),
                    (-2.0 * px, -4.0 * px, -swing * 1.15),
                    (2.0 * px, -4.0 * px, swing * 1.15),
                ] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 6.0 * px, lz),
                        Mat3::from_rotation_x(phase),
                        Vec3::new(-2.0 * px, -6.0 * px, -2.0 * px),
                        Vec3::new(2.0 * px, 0.0, 2.0 * px),
                        c_dark,
                    );
                }
            }
            EntityVisualKind::Minecart => {
                // Open hollow metallic tub (20x10x16 px)
                let metal = [0.46, 0.48, 0.52, alpha];
                let metal_dark = [0.24, 0.25, 0.28, alpha];
                let hw = 8.0 * px;
                let hd = 10.0 * px;
                let h = 10.0 * px;
                let wall = 1.6 * px;
                // Bottom floor plate
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw, 0.0, -hd),
                    Vec3::new(hw, wall, hd),
                    metal_dark,
                );
                // Left & Right walls
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw, wall, -hd),
                    Vec3::new(-hw + wall, h, hd),
                    metal,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(hw - wall, wall, -hd),
                    Vec3::new(hw, h, hd),
                    metal,
                );
                // Front & Back walls
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw + wall, wall, hd - wall),
                    Vec3::new(hw - wall, h, hd),
                    metal,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw + wall, wall, -hd),
                    Vec3::new(hw - wall, h, -hd + wall),
                    metal,
                );
            }
            EntityVisualKind::Boat => {
                // Open hollow wooden hull (28x9x16 px) + twin animated oars
                let wood = [0.62, 0.46, 0.28, alpha];
                let wood_dark = [0.44, 0.31, 0.18, alpha];
                let hw = 10.0 * px;
                let hd = 14.0 * px;
                let h = 8.5 * px;
                let wall = 1.8 * px;
                // Keel floor
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw, 0.0, -hd),
                    Vec3::new(hw, wall, hd),
                    wood_dark,
                );
                // 4 Hollow side planks
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw, wall, -hd),
                    Vec3::new(-hw + wall, h, hd),
                    wood,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(hw - wall, wall, -hd),
                    Vec3::new(hw, h, hd),
                    wood,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw + wall, wall, hd - wall),
                    Vec3::new(hw - wall, h, hd),
                    wood,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-hw + wall, wall, -hd),
                    Vec3::new(hw - wall, h, -hd + wall),
                    wood,
                );
                // Left & Right rowing oars
                let oar_sweep = (ent.limb_swing * 0.8 + time_secs * 1.4).sin()
                    * 0.45
                    * ent.limb_swing_amount.max(0.15);
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(-hw, h, 0.0),
                    Mat3::from_rotation_y(oar_sweep) * Mat3::from_rotation_z(0.35),
                    Vec3::new(-12.0 * px, -px, -px),
                    Vec3::new(0.0, 1.0 * px, 1.0 * px),
                    wood_dark,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(hw, h, 0.0),
                    Mat3::from_rotation_y(-oar_sweep) * Mat3::from_rotation_z(-0.35),
                    Vec3::new(0.0, -px, -px),
                    Vec3::new(12.0 * px, 1.0 * px, 1.0 * px),
                    wood_dark,
                );
            }
            EntityVisualKind::Biped => {
                let crouch_y = if ent.sneaking { -0.15 * s } else { 0.0 };
                let head_rel_yaw = -(ent.yaw_rad - ent.body_yaw_rad);
                let head_rot = Mat3::from_rotation_y(head_rel_yaw)
                    * Mat3::from_rotation_x(ent.pitch_rad.clamp(-1.3, 1.3));
                let shirt = [base_rgb[0], base_rgb[1], base_rgb[2], alpha];
                let pants = [
                    base_rgb[0] * 0.65,
                    base_rgb[1] * 0.65,
                    base_rgb[2] * 0.72,
                    alpha,
                ];

                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 1.5 * s + crouch_y, 0.0),
                    head_rot,
                    Vec3::new(-0.25 * s, 0.0, -0.25 * s),
                    Vec3::new(0.25 * s, 0.50 * s, 0.25 * s),
                    shirt,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 0.75 * s + crouch_y, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-0.25 * s, 0.0, -0.125 * s),
                    Vec3::new(0.25 * s, 0.75 * s, 0.125 * s),
                    shirt,
                );
                for (ax, sw) in [(-0.375 * s, -swing * 0.8), (0.375 * s, swing * 0.8)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(ax, 1.42 * s + crouch_y, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-0.125 * s, -0.67 * s, -0.125 * s),
                        Vec3::new(0.125 * s, 0.08 * s, 0.125 * s),
                        shirt,
                    );
                }
                for (lx, sw) in [(-0.125 * s, swing), (0.125 * s, -swing)] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 0.75 * s, 0.0),
                        Mat3::from_rotation_x(sw),
                        Vec3::new(-0.12 * s, -0.75 * s, -0.12 * s),
                        Vec3::new(0.12 * s, 0.0, 0.12 * s),
                        pants,
                    );
                }
            }
            EntityVisualKind::Quadruped => {
                let col = [base_rgb[0], base_rgb[1], base_rgb[2], alpha];
                let leg_col = [
                    base_rgb[0] * 0.78,
                    base_rgb[1] * 0.78,
                    base_rgb[2] * 0.78,
                    alpha,
                ];
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 0.65 * s, 0.0),
                    Mat3::IDENTITY,
                    Vec3::new(-0.32 * s, -0.22 * s, -0.52 * s),
                    Vec3::new(0.32 * s, 0.22 * s, 0.52 * s),
                    col,
                );
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::new(0.0, 0.80 * s, 0.60 * s),
                    Mat3::from_rotation_x(ent.pitch_rad.clamp(-0.8, 0.8)),
                    Vec3::new(-0.22 * s, -0.20 * s, -0.16 * s),
                    Vec3::new(0.22 * s, 0.20 * s, 0.24 * s),
                    col,
                );
                for (lx, lz, phase) in [
                    (-0.20 * s, 0.34 * s, swing),
                    (0.20 * s, 0.34 * s, -swing),
                    (-0.20 * s, -0.34 * s, -swing),
                    (0.20 * s, -0.34 * s, swing),
                ] {
                    append_solid_box(
                        &mut verts,
                        &mut indices,
                        origin,
                        body_rot,
                        Vec3::new(lx, 0.45 * s, lz),
                        Mat3::from_rotation_x(phase),
                        Vec3::new(-0.09 * s, -0.45 * s, -0.09 * s),
                        Vec3::new(0.09 * s, 0.0, 0.09 * s),
                        leg_col,
                    );
                }
            }
            EntityVisualKind::Model => {
                append_parts(&mut verts, &mut indices, ent, Mat4::IDENTITY, skin_lookup);
            }
            EntityVisualKind::Item if !ent.parts.is_empty() => {
                let phase = ent.id as f32;
                let bob = (time_secs * 2.0 + phase).sin() * 0.1 + 0.1;
                let motion = Mat4::from_translation(Vec3::Y * bob)
                    * Mat4::from_rotation_y(time_secs + phase * 0.7);
                append_parts(&mut verts, &mut indices, ent, motion, skin_lookup);
            }
            EntityVisualKind::Item => {
                let bob = (time_secs * 2.5 + ent.id as f32).sin() * 0.08 * s;
                let spin = Mat3::from_rotation_y(time_secs * 1.6 + ent.id as f32 * 0.7);
                let col = [base_rgb[0], base_rgb[1], base_rgb[2], alpha];
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    Mat3::IDENTITY,
                    Vec3::new(0.0, 0.28 * s + bob, 0.0),
                    spin,
                    Vec3::splat(-0.15 * s),
                    Vec3::splat(0.15 * s),
                    col,
                );
            }
            EntityVisualKind::GenericBox => {
                let col = [base_rgb[0], base_rgb[1], base_rgb[2], alpha];
                append_solid_box(
                    &mut verts,
                    &mut indices,
                    origin,
                    body_rot,
                    Vec3::ZERO,
                    Mat3::IDENTITY,
                    Vec3::new(-0.35 * s, 0.0, -0.35 * s),
                    Vec3::new(0.35 * s, 0.9 * s, 0.35 * s),
                    col,
                );
            }
        }
        for vertex in &mut verts[first_vertex..] {
            vertex.light = ent.light;
        }
    }

    (verts, indices)
}
