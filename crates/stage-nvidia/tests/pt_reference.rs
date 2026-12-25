//! Fixed scenes that reach every branch of the shared path tracing core.
//!
//! Set `STAGE_PT_DUMP` to a folder to save the raw RGBA16F frames, then set
//! `STAGE_PT_COMPARE` to that folder on another build to compare against them.
#![cfg(feature = "optix-cuda")]

use std::path::PathBuf;

use glam::{Mat4, Vec3};
use stage_nvidia::OptixPathTracer;
use stage_render::entities::EntityVertex;
use stage_render::path_tracing::EntityUpload;
use stage_render::{
    AtlasUpload, ChunkMeshUpload, MeshBufferData, MeshKind, PathTracerBackend, PathTracerConfig,
    PathTracerFrameParams, TerrainVertex, build_demo_citadel_chunks,
};

const W: u32 = 640;
const H: u32 = 360;
const WATER: u32 = 1;
const FOLIAGE: u32 = 2;
const LOD: u32 = 4;
const GLASS: u32 = 8;

fn quad(
    mesh: &mut MeshBufferData,
    p: [[f32; 3]; 4],
    normal: u32,
    flags: u32,
    tile: f32,
    tint: u32,
) {
    let base = mesh.vertices.len() as u32;
    let uv = [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]];
    for (pos, [u, v]) in p.into_iter().zip(uv) {
        mesh.vertices.push(TerrainVertex {
            pos,
            normal_ao_light: normal | (9 << 16) | (flags << 24),
            uv_tile: [u, v, tile],
            tint_emissive: tint,
        });
    }
    mesh.indices
        .extend([0, 1, 2, 0, 2, 3].map(|i: u32| base + i));
}

fn wall(z: f32, x: f32) -> [[f32; 3]; 4] {
    [
        [x, 72.0, z],
        [x + 5.0, 72.0, z],
        [x + 5.0, 80.0, z],
        [x, 80.0, z],
    ]
}

fn floor(y: f32, x: f32, z: f32, s: f32) -> [[f32; 3]; 4] {
    [[x, y, z], [x, y, z + s], [x + s, y, z + s], [x + s, y, z]]
}

/// Water, glass, foliage, LOD and light quads in front of the demo citadel.
fn material_chunk() -> ChunkMeshUpload {
    let mut c = ChunkMeshUpload {
        cx: 500,
        cz: 500,
        kind: MeshKind::Full,
        aabb_min: [-40.0, 60.0, 0.0],
        aabb_max: [40.0, 90.0, 60.0],
        opaque: Default::default(),
        cutout: Default::default(),
        translucent: Default::default(),
    };
    quad(
        &mut c.opaque,
        floor(70.0, -30.0, 5.0, 45.0),
        0,
        0,
        3.0,
        0x00C8_D8E8,
    );
    quad(
        &mut c.opaque,
        floor(70.5, 16.0, 20.0, 12.0),
        0,
        LOD,
        0.0,
        0x0050_A060,
    );
    quad(&mut c.opaque, wall(26.0, 2.0), 4, 0, 2.0, 0xE040_A0FF);
    quad(
        &mut c.cutout,
        wall(34.0, -18.0),
        4,
        FOLIAGE,
        4.0,
        0x0040_C060,
    );
    quad(&mut c.cutout, wall(30.0, 8.0), 4, 0, 5.0, 0x00FF_FFFF);
    quad(
        &mut c.translucent,
        wall(36.0, -8.0),
        4,
        GLASS,
        6.0,
        0x00E0_8040,
    );
    quad(
        &mut c.translucent,
        floor(72.0, -14.0, 36.0, 14.0),
        0,
        WATER,
        7.0,
        0x00FF_9040,
    );
    c
}

/// Albedo atlas with holes in some tiles, plus normal and specular companions.
fn atlas(maps: bool) -> AtlasUpload {
    let mut a = AtlasUpload::default_procedural();
    let n = (a.width * a.height) as usize;
    let (mut normal, mut specular) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
    for i in 0..n {
        let (x, y) = (i as u32 % a.width, i as u32 / a.width);
        let tile = x / a.tile_stride + (y / a.tile_stride) * a.cols;
        if (tile == 4 || tile == 5) && (x / 3 + y / 3) % 2 == 0 {
            a.albedo_rgba[i * 4 + 3] = 0;
        }
        let h = (x.wrapping_mul(73) ^ y.wrapping_mul(151)) as u8;
        normal.extend([112 + h % 32, 112 + (h >> 3), 255, 255]);
        specular.extend([
            h,
            if h > 200 { 240 } else { 30 },
            h / 2,
            if h > 245 { 90 } else { 255 },
        ]);
    }
    if maps {
        a.normal_rgba = Some(normal);
        a.specular_rgba = Some(specular);
    }
    a
}

fn entity_quad(x: f32, skin_layer: u32, color: [f32; 4]) -> [EntityVertex; 4] {
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let pos = [
        [x, 72.0, 40.0],
        [x + 3.0, 72.0, 40.0],
        [x + 3.0, 77.0, 40.0],
        [x, 77.0, 40.0],
    ];
    std::array::from_fn(|i| EntityVertex {
        pos: pos[i],
        normal: [0.0, 0.0, 1.0],
        uv: uv[i],
        color,
        skin_layer,
        light: [1.0; 2],
    })
}

fn params(wet: bool) -> PathTracerFrameParams {
    let eye = Vec3::new(2.0, 80.0, 62.0);
    let proj = Mat4::perspective_infinite_reverse_rh(1.1, W as f32 / H as f32, 0.2);
    let vp = proj * Mat4::look_at_rh(eye, Vec3::new(0.0, 73.0, 20.0), Vec3::Y);
    let prev_eye = eye + Vec3::new(0.3, 0.0, 0.1);
    let prev = proj * Mat4::look_at_rh(prev_eye, Vec3::new(0.0, 73.0, 20.0), Vec3::Y);
    PathTracerFrameParams {
        view_proj: vp.to_cols_array_2d(),
        inv_view_proj: vp.inverse().to_cols_array_2d(),
        prev_view_proj: prev.to_cols_array_2d(),
        prev_inv_view_proj: prev.inverse().to_cols_array_2d(),
        camera_pos: eye.into(),
        prev_camera_pos: prev_eye.into(),
        time_secs: 3.7,
        fog_density: if wet { 0.6 } else { 0.002 },
        weather_rain: if wet { 0.7 } else { 0.0 },
        weather_intensity: if wet { 0.8 } else { 0.0 },
        wetness: if wet { 0.9 } else { 0.0 },
        vanilla: wet,
        dof_enabled: wet,
        adaptive_sampling: false,
        ..Default::default()
    }
}

fn hash(buf: &[u16]) -> u64 {
    buf.iter().fold(0xcbf2_9ce4_8422_2325, |h, &v| {
        (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn half_to_f32(bits: u16) -> f32 {
    let mantissa = f32::from(bits & 0x3ff);
    let magnitude = match (bits >> 10) & 0x1f {
        0 => mantissa * 2f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f32.powi(i32::from(e) - 15),
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// Counts pixels where any colour channel moved by more than 1%.
fn changed_pixels(old: &[u16], new: &[u16]) -> usize {
    old.as_chunks::<4>()
        .0
        .iter()
        .zip(new.as_chunks::<4>().0)
        .filter(|(a, b)| {
            (0..3).any(|c| {
                let (a, b) = (half_to_f32(a[c]), half_to_f32(b[c]));
                (a - b).abs() > 0.01 * (a.max(b) + 0.01) || a.is_nan() != b.is_nan()
            })
        })
        .count()
}

#[test]
fn reference_scenes_are_deterministic() {
    let env = |k| std::env::var_os(k).map(PathBuf::from);
    let (dump, compare) = (env("STAGE_PT_DUMP"), env("STAGE_PT_COMPARE"));
    let mut entities = Vec::new();
    entities.extend(entity_quad(-3.0, 0, [1.0; 4]));
    entities.extend(entity_quad(4.0, u32::MAX, [0.8, 0.3, 0.2, 1.0]));
    entities.extend(entity_quad(12.0, u32::MAX, [3.0, 1.5, 0.5, 1.0]));
    let entity_indices: Vec<u32> = (0..3)
        .flat_map(|q| [0, 1, 2, 0, 2, 3].map(|i| q * 4 + i))
        .collect();
    let skin: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            [
                200,
                (i % 64) as u8 * 3,
                90,
                if (i / 8) % 3 == 0 { 0 } else { 255 },
            ]
        })
        .collect();

    let mut failed = Vec::new();
    for (name, maps, wet) in [
        ("plain", false, false),
        ("maps", true, false),
        ("wet", true, true),
    ] {
        let mut pt = OptixPathTracer::new().expect("OptiX device");
        pt.upload_atlas(&atlas(maps)).unwrap();
        for chunk in build_demo_citadel_chunks() {
            pt.upsert_chunk(&chunk).unwrap();
        }
        pt.upsert_chunk(&material_chunk()).unwrap();
        pt.upload_entities(&EntityUpload {
            vertices: &entities,
            indices: &entity_indices,
            skin_atlas_rgba: Some(&skin),
            skin_count: 1,
        })
        .unwrap();

        let mut render = |frame_index, denoise| {
            let mut out = vec![0u16; (W * H * 4) as usize];
            let cfg = PathTracerConfig {
                spp: 4,
                max_bounces: 6,
                denoise,
                temporal: false,
                upscale_2x: false,
                reset_history: false,
                frame_index,
                accumulate: false,
            };
            let st = pt.render_frame(W, H, &params(wet), &cfg, &mut out).unwrap();
            (out, st.trace_ms)
        };
        render(0, false);
        let (raw, ms) = render(1, false);
        assert_eq!(
            hash(&raw),
            hash(&render(1, false).0),
            "{name} is not deterministic"
        );
        // The denoised frame also covers the albedo, normal and motion guides.
        let (denoised, _) = render(1, true);
        for (kind, buf) in [("raw", raw), ("denoised", denoised)] {
            println!("{name}-{kind}: {:016x} trace {ms:.2} ms", hash(&buf));
            let file = format!("{name}-{kind}.rgba16f");
            if let Some(dir) = &dump {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(dir.join(&file), bytemuck::cast_slice(&buf)).unwrap();
            }
            if let Some(dir) = &compare {
                let old = std::fs::read(dir.join(&file)).unwrap();
                let old: Vec<u16> = bytemuck::pod_collect_to_vec(&old);
                assert_eq!(old.len(), buf.len(), "{file} has another size");
                let changed = changed_pixels(&old, &buf);
                println!("  {changed} of {} pixels changed by over 1%", W * H);
                // Compilers round differently, and the denoiser spreads that
                // to neighbours. A real change moves far more pixels.
                let limit = if kind == "raw" { 1000 } else { 200 };
                if changed > (W * H) as usize / limit {
                    failed.push(file);
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "frames differ from the reference: {failed:?}"
    );
}
