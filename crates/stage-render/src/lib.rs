//! Stage wgpu 24 HDR PBR + Atmospheric Renderer (`Vulkan` + `Metal` + `DX12`).
//!
//! Usable both embedded inside `egui_wgpu::CallbackTrait` (live studio viewport)
//! and offscreen into linear `Rgba16Float` targets for HDR10/HLG/SDR video export.

pub mod arena;
pub mod demo_world;
pub mod entities;
pub mod gpu_mesher;
pub mod particles;
pub mod path_tracing;
pub mod pt_faces;
pub mod pt_worker;
pub mod ray_tracing;
pub mod renderer;
pub mod shaders;
pub mod sky;
pub mod types;
#[cfg(test)]
mod wgsl_to_cpp;

pub use arena::ChunkGpuArena;
pub use demo_world::build_demo_citadel_chunks;
pub use entities::{generate_procedural_alex_skin, generate_procedural_steve_skin};
pub use particles::ParticleContext;
pub use path_tracing::{
    PathTracerBackend, PathTracerConfig, PathTracerFrameParams, PathTracerStats,
};
pub use renderer::{
    FramePasses, HeadlessGpuContext, MAX_FRAME_SAMPLES, StageRenderer, StageViewportCallback,
    block_on, compute_world_snapped_cascade_vp, generate_per_tile_atlas_mips, paint_callback,
};
pub use types::{
    AtlasUpload, ChunkMeshUpload, EntityRenderInstance, EntityVisualKind, Frustum, GizmoVertex,
    LiveBackends, MAT_FLAG_FOLIAGE, MAT_FLAG_GLASS, MAT_FLAG_LOD, MAT_FLAG_WATER, MeshBufferData,
    MeshKind, ModelPart, NORMAL_NEG_X, NORMAL_NEG_Y, NORMAL_NEG_Z, NORMAL_POS_X, NORMAL_POS_Y,
    NORMAL_POS_Z, NORMAL_UP_FOLIAGE, PlayerSkinUpload, RenderFrameParams, RendererStats,
    ShutterMoment, TerrainVertex, build_camera_gizmos, camera_projection, compute_sun_direction,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use stage_types::{CameraPose, StageProject};

    #[test]
    fn terrain_vertex_is_32_bytes_and_bitpacking_roundtrips() {
        assert_eq!(std::mem::size_of::<TerrainVertex>(), 32);
        let packed = TerrainVertex::pack_normal_ao_light(
            NORMAL_POS_Z,
            210,
            14,
            12,
            MAT_FLAG_WATER | MAT_FLAG_FOLIAGE,
        );
        assert_eq!(packed & 7, NORMAL_POS_Z);
        assert_eq!((packed >> 8) & 255, 210);
        assert_eq!((packed >> 16) & 15, 14);
        assert_eq!((packed >> 20) & 15, 12);
        assert_eq!(
            ((packed >> 24) & 255) as u8,
            MAT_FLAG_WATER | MAT_FLAG_FOLIAGE
        );

        let te = TerrainVertex::pack_tint_emissive(120, 200, 90, 240);
        assert_eq!(te & 255, 120);
        assert_eq!((te >> 8) & 255, 200);
        assert_eq!((te >> 16) & 255, 90);
        assert_eq!((te >> 24) & 255, 240);
    }

    #[test]
    fn frustum_culling_accepts_front_and_rejects_behind() {
        let cam = CameraPose {
            position: Vec3::new(0.0, 70.0, 50.0),
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 70.0,
        };
        use crate::types::reversed_camera_projection;

        let reversed = reversed_camera_projection(cam.fov_deg, 16.0 / 9.0, 0.2, 1000.0);
        assert!((reversed.project_point3(Vec3::new(0.0, 0.0, -0.2)).z - 1.0).abs() < 1e-6);
        assert!(
            reversed
                .project_point3(Vec3::new(0.0, 0.0, -1000.0))
                .z
                .abs()
                < 1e-6
        );

        for proj in [
            camera_projection(cam.fov_deg, 16.0 / 9.0, 0.2, 1000.0),
            reversed,
        ] {
            let frustum = Frustum::from_view_proj(proj * cam.view_matrix());
            assert!(frustum.intersects_aabb([-8.0, 62.0, -8.0], [8.0, 78.0, 8.0]));
            assert!(!frustum.intersects_aabb([-8.0, 62.0, 110.0], [8.0, 78.0, 130.0]));
            assert!(!frustum.intersects_aabb([-400.0, 62.0, 35.0], [-380.0, 78.0, 45.0]));
            assert!(!frustum.intersects_aabb([-8.0, 62.0, -1050.0], [8.0, 78.0, -1000.0]));
        }
    }

    #[test]
    fn csm_world_origin_texel_snapping_eliminates_subtexel_swim() {
        let sun = Vec3::new(0.5, 0.72, -0.48).normalize();
        let (vp_a, _) =
            compute_world_snapped_cascade_vp(Vec3::new(10.13, 72.0, -4.27), sun, 56.0, 2048);
        let (vp_b, _) =
            compute_world_snapped_cascade_vp(Vec3::new(10.48, 72.0, -4.11), sun, 56.0, 2048);

        // World origin projected into shadow texels MUST move by an exact integer number of texels!
        let p_a = vp_a.project_point3(Vec3::ZERO);
        let p_b = vp_b.project_point3(Vec3::ZERO);
        let delta_texels_x = (p_b.x - p_a.x) * 1024.0;
        let delta_texels_y = (p_b.y - p_a.y) * 1024.0;
        assert!(
            (delta_texels_x - delta_texels_x.round()).abs() < 1e-3,
            "Shadow X swam by non-integer texels: {delta_texels_x}"
        );
        assert!(
            (delta_texels_y - delta_texels_y.round()).abs() < 1e-3,
            "Shadow Y swam by non-integer texels: {delta_texels_y}"
        );
    }

    #[test]
    fn per_tile_atlas_mipmaps_have_5_levels_and_zero_tile_bleed() {
        let atlas = AtlasUpload::default_procedural();
        let mips = generate_per_tile_atlas_mips(&atlas, &atlas.albedo_rgba, true, 5);
        assert_eq!(mips.len(), 5);
        assert_eq!((mips[0].0, mips[0].1), (atlas.width, atlas.height));
        assert_eq!(
            (mips[1].0, mips[1].1),
            (atlas.width >> 1, atlas.height >> 1)
        );
        assert_eq!(
            (mips[4].0, mips[4].1),
            (atlas.width >> 4, atlas.height >> 4)
        );
        // Tile 0 (top-left) is pure solid white at every mip level (no bleed from neighbor stone tile 1)
        for (lvl, (_, _, data)) in mips.iter().enumerate() {
            assert_eq!(
                &data[0..4],
                &[255, 255, 255, 255],
                "Tile 0 pixel bled at mip level {lvl}"
            );
        }
    }

    #[test]
    fn hardware_ray_tracing_renders_a_streamed_scene() {
        use stage_types::RenderMode;

        let Ok(ctx) = HeadlessGpuContext::for_mode(RenderMode::RayTracing) else {
            eprintln!("Skipping hardware ray tracing test: no wgpu adapter");
            return;
        };
        if !ray_tracing::supported(ctx.device.features()) {
            eprintln!(
                "Skipping hardware ray tracing test: {:?} has no ray queries",
                ctx.adapter_info
            );
            return;
        }
        eprintln!("Hardware ray tracing on {:?}", ctx.adapter_info);
        let mut renderer =
            StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Bgra8UnormSrgb);
        let project = StageProject::demo_citadel();
        let mut frame = RenderFrameParams {
            camera: project.active_camera_at(0.0).unwrap().1.into(),
            look: project.look,
            ..Default::default()
        };
        frame.look.renderer = RenderMode::RayTracing;
        for chunk in build_demo_citadel_chunks() {
            renderer.upload_chunk(&ctx.device, chunk, frame.camera.position);
        }
        let capture = |renderer: &mut StageRenderer, frame: &RenderFrameParams| {
            const WIDTH: u32 = 320;
            const HEIGHT: u32 = 192;
            let texture =
                renderer.render_offscreen_sdr(&ctx.device, &ctx.queue, WIDTH, HEIGHT, frame);
            let pixels = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ray tracing test readback"),
                size: u64::from(WIDTH * HEIGHT * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &pixels,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(WIDTH * 4),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                texture.size(),
            );
            ctx.queue.submit([encoder.finish()]);
            let (send, receive) = std::sync::mpsc::channel();
            let slice = pixels.slice(..);
            slice.map_async(wgpu::MapMode::Read, move |result| {
                send.send(result).unwrap();
            });
            ctx.device.poll(wgpu::Maintain::Wait);
            receive.recv().unwrap().unwrap();
            slice.get_mapped_range().to_vec()
        };
        let traced = capture(&mut renderer, &frame);
        assert!(renderer.ray_tracing_active());
        let lantern = stage_types::SceneLight::Lantern as usize;
        frame.look.lights.strength[lantern] = 0.0;
        let dimmed = capture(&mut renderer, &frame);
        assert!(
            traced != dimmed,
            "the block light mixer should affect ray-traced frames"
        );
        frame.look.lights.strength[lantern] = 1.0;
        frame.look.renderer = RenderMode::Raster;
        let raster = capture(&mut renderer, &frame);
        assert!(
            traced != raster,
            "hardware rays should change scene lighting"
        );
        frame.look.renderer = RenderMode::RayTracing;
        renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, 320, 192, &frame);
        assert!(renderer.ray_tracing_active());
        renderer.remove_chunk(0, 0);
        renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, 320, 192, &frame);
        assert!(!renderer.ray_tracing_active());
        ctx.device.poll(wgpu::Maintain::Wait);
    }

    #[test]
    fn headless_csm_mipmap_fxaa_skinned_player_and_chunk_kind_removal() {
        let Ok(ctx) = HeadlessGpuContext::new() else {
            eprintln!("Skipping headless GPU test: no wgpu adapter available");
            return;
        };

        let mut renderer =
            StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Bgra8UnormSrgb);

        // Upload custom 64x64 player skin alongside default Steve/Alex
        let custom_skin = generate_procedural_alex_skin();
        renderer.upload_player_skins(
            &ctx.device,
            &ctx.queue,
            &[PlayerSkinUpload {
                key: "deadbeef_skin".into(),
                rgba: custom_skin,
            }],
        );

        let chunks = build_demo_citadel_chunks();
        let mut lod_copy = chunks[0].clone();
        lod_copy.kind = MeshKind::Lod(2);
        assert!(!chunks[0].translucent.indices.is_empty());
        renderer.upload_chunk(&ctx.device, chunks[0].clone(), Vec3::new(0.0, 90.0, 90.0));
        renderer.upload_chunk(&ctx.device, lod_copy, Vec3::new(0.0, 90.0, 90.0));
        // Removing Lod must NOT delete Full!
        renderer.remove_chunk_kind(0, 0, MeshKind::Lod(2));

        let proj = StageProject::demo_citadel();
        let gizmos = build_camera_gizmos(
            &proj,
            proj.active_camera_at(10.0).map(|(_, e)| e).as_ref(),
            true,
            true,
        );

        let mut look = proj.look;
        look.lens = stage_types::LensEffects {
            streaks: 0.8,
            streak_angle_deg: 27.0,
            flares: 0.6,
            vignette: 0.5,
            chromatic_aberration: 0.4,
        };
        look.time_of_day = 12.0;
        assert!(compute_sun_direction(&look).y > 0.8);
        look.time_of_day = 0.0;
        assert!(compute_sun_direction(&look).y < -0.8);
        look.time_of_day = 10.0;

        let frame = RenderFrameParams {
            camera: CameraPose {
                position: Vec3::new(-45.0, 96.0, 68.0),
                yaw_deg: 34.0,
                pitch_deg: -18.0,
                roll_deg: 0.0,
                fov_deg: 68.0,
            },
            orthographic_height: None,
            look,
            time_secs: 1.5,
            render_distance_chunks: 32,
            entities: vec![
                EntityRenderInstance {
                    id: 1,
                    kind: EntityVisualKind::Player,
                    position: [0.0, 68.0, 20.0],
                    limb_swing: 2.2,
                    limb_swing_amount: 0.8,
                    slim_arms: false,
                    username: Some("SteveBuilder".into()),
                    ..Default::default()
                },
                EntityRenderInstance {
                    id: 2,
                    kind: EntityVisualKind::Player,
                    position: [4.0, 68.0, 20.0],
                    limb_swing: 1.4,
                    limb_swing_amount: 0.6,
                    skin_hash: Some("deadbeef_skin".into()),
                    slim_arms: true,
                    sneaking: true,
                    username: Some("AlexScout".into()),
                    ..Default::default()
                },
            ],
            gizmos,
            show_gizmos: true,
            near_plane: 0.2,
            far_plane: 1024.0,
            ..Default::default()
        };

        let hdr_tex = renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, 320, 180, &frame);
        assert_eq!(hdr_tex.format(), wgpu::TextureFormat::Rgba16Float);

        let sdr_tex = renderer.render_offscreen_sdr(&ctx.device, &ctx.queue, 320, 180, &frame);
        assert_eq!(sdr_tex.format(), wgpu::TextureFormat::Rgba8Unorm);

        let mut ortho = RenderFrameParams {
            orthographic_height: Some(125.0),
            ..frame
        };
        ortho.look.style = stage_types::VisualStyle::Vanilla;
        let ortho_tex = renderer.render_offscreen_sdr(&ctx.device, &ctx.queue, 256, 192, &ortho);
        assert_eq!(ortho_tex.format(), wgpu::TextureFormat::Rgba8Unorm);

        let stats = renderer.stats();
        assert_eq!(stats.chunks_full, 1);
        assert_eq!(stats.chunks_lod, 0);
        assert!(stats.drawn_triangles > 100);
        assert!(stats.vram_bytes > 0);
    }

    #[test]
    fn all_mob_and_vehicle_entity_models_generate_valid_geometry() {
        let kinds = [
            (EntityVisualKind::Player, 288usize), // 6 base + 6 3D overlay boxes
            (EntityVisualKind::Villager, 144),    // head + nose + robe + folded arms + 2 legs
            (EntityVisualKind::Zombie, 144),      // head + torso + 2 raised arms + 2 legs
            (EntityVisualKind::Skeleton, 144),    // skull + ribcage + 2 thin arms + 2 thin legs
            (EntityVisualKind::Creeper, 216),     // head + 3 face parts + body + 4 short legs
            (EntityVisualKind::Quadruped, 144),   // body + head + 4 legs
            (EntityVisualKind::Minecart, 120),    // floor + 4 hollow walls
            (EntityVisualKind::Boat, 168),        // keel + 4 hollow walls + 2 rowing oars
            (EntityVisualKind::Item, 24),         // spinning bobbing cube
            (EntityVisualKind::Biped, 144),
            (EntityVisualKind::GenericBox, 24),
        ];
        let lookup = hashbrown::HashMap::new();
        for (kind, expected_verts) in kinds {
            let inst = EntityRenderInstance {
                id: 42,
                kind,
                position: [10.0, 64.0, -5.0],
                yaw_rad: 0.4,
                pitch_rad: -0.1,
                body_yaw_rad: 0.3,
                limb_swing: 3.1,
                limb_swing_amount: 0.85,
                scale: 1.0,
                color_rgba: [180, 140, 90, 255],
                sneaking: false,
                skin_hash: None,
                slim_arms: false,
                username: None,
                is_mob: false,
                parts: Vec::new(),
                light: [0.0, 1.0],
            };
            let (verts, indices) = entities::build_entity_geometry(&[inst], 1.25, &lookup);
            assert_eq!(
                verts.len(),
                expected_verts,
                "Unexpected vertex count for {:?}",
                kind
            );
            assert_eq!(indices.len(), (expected_verts / 4) * 6);
            assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        }
    }

    #[test]
    fn arena_shadow_culling_includes_distant_lod_and_prefers_full_meshes() {
        let Ok(ctx) = HeadlessGpuContext::new() else {
            return;
        };
        let mut arena = ChunkGpuArena::new(512);
        let base_chunk = build_demo_citadel_chunks().into_iter().next().unwrap();

        let make_chunk = |cx: i32, cz: i32, kind: MeshKind| -> ChunkMeshUpload {
            let mut c = base_chunk.clone();
            c.cx = cx;
            c.cz = cz;
            c.kind = kind;
            let x0 = (cx * 16) as f32;
            let z0 = (cz * 16) as f32;
            c.aabb_min = [x0, 0.0, z0];
            c.aabb_max = [x0 + 16.0, 128.0, z0 + 16.0];
            c
        };

        let cam = Vec3::new(0.0, 80.0, 0.0);
        arena.upload_chunk(&ctx.device, make_chunk(1, 0, MeshKind::Full), cam);
        arena.upload_chunk(&ctx.device, make_chunk(1, 0, MeshKind::Lod(2)), cam);
        arena.upload_chunk(&ctx.device, make_chunk(18, 0, MeshKind::Lod(8)), cam);
        arena.upload_chunk(&ctx.device, make_chunk(24, 0, MeshKind::Full), cam);

        let (near, _) = compute_world_snapped_cascade_vp(cam, Vec3::Y, 56.0, 2048);
        arena.collect_shadow_casters_into_scratch(&Frustum::from_view_proj(near));
        assert_eq!(arena.shadow_draw_list().len(), 1);
        assert_eq!(arena.shadow_draw_list()[0].key, (1, 0));
        assert!(arena.shadow_draw_list()[0].is_full);

        let (far, _) = compute_world_snapped_cascade_vp(cam, Vec3::Y, 360.0, 2048);
        arena.collect_shadow_casters_into_scratch(&Frustum::from_view_proj(far));
        assert_eq!(arena.shadow_draw_list().len(), 2);
        assert!(
            arena
                .shadow_draw_list()
                .iter()
                .any(|r| r.key == (18, 0) && !r.is_full)
        );
    }
}
