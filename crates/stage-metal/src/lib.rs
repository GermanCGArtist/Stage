//! Native Apple Silicon Metal hardware path tracer with MetalFX Temporal Denoised Scaler
//! (`MTLFXTemporalDenoisedScaler`, macOS 26+) and zero-copy unified memory buffers.

pub mod ffi;

/// Returns whether this build was compiled with the `metal-pt` backend enabled on macOS.
pub const fn metal_pt_enabled() -> bool {
    cfg!(all(target_os = "macos", feature = "metal-pt"))
}

#[cfg(all(target_os = "macos", feature = "metal-pt"))]
mod backend {
    use anyhow::Result;

    use crate::ffi;

    const METALLIB_BYTES: &[u8] = include_bytes!(env!("STAGE_METAL_PT_METALLIB"));

    fn err_str(buf: &[u8]) -> String {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }

    fn flatten_mat4(m: [[f32; 4]; 4]) -> [f32; 16] {
        [
            m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0],
            m[2][1], m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3],
        ]
    }

    /// Safe wrapper over the Metal hardware ray-tracing path tracer + MetalFX denoiser/upscaler.
    pub struct MetalPathTracer {
        ptr: *mut ffi::StageMetalPtContext,
        backend_name: String,
        /// Upload buffers for the opaque, cutout and translucent layers.
        faces: [stage_render::pt_faces::PtFaceMesh; 3],
    }

    unsafe impl Send for MetalPathTracer {}

    impl MetalPathTracer {
        pub fn new() -> Result<Self> {
            let mut err = [0u8; 512];
            let ptr = unsafe {
                ffi::metal_pt_create(
                    METALLIB_BYTES.as_ptr(),
                    METALLIB_BYTES.len(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            anyhow::ensure!(!ptr.is_null(), "metal_pt_create failed: {}", err_str(&err));

            let mut name_buf = [0u8; 256];
            let device_name = unsafe {
                if ffi::metal_pt_device_name(ptr, name_buf.as_mut_ptr(), name_buf.len()) == 0 {
                    err_str(&name_buf)
                } else {
                    "Apple GPU".to_owned()
                }
            };
            let has_mfx = unsafe { ffi::metal_pt_has_mfx_denoiser(ptr) != 0 };
            let backend_name = if has_mfx {
                format!("Metal Path Tracer + MetalFX Denoiser ({device_name})")
            } else {
                format!("Metal Path Tracer ({device_name})")
            };
            Ok(Self {
                ptr,
                backend_name,
                faces: Default::default(),
            })
        }

        pub fn has_metalfx_denoiser(&self) -> bool {
            unsafe { ffi::metal_pt_has_mfx_denoiser(self.ptr) != 0 }
        }

        pub fn build_ias(&mut self) -> Result<()> {
            let mut err = [0u8; 512];
            let rc = unsafe { ffi::metal_pt_build_ias(self.ptr, err.as_mut_ptr(), err.len()) };
            anyhow::ensure!(rc == 0, "metal_pt_build_ias failed: {}", err_str(&err));
            Ok(())
        }
    }

    impl Drop for MetalPathTracer {
        fn drop(&mut self) {
            let ptr = self.ptr;
            self.ptr = std::ptr::null_mut();
            if !ptr.is_null() {
                unsafe { ffi::metal_pt_destroy(ptr) };
            }
        }
    }

    impl stage_render::PathTracerBackend for MetalPathTracer {
        fn name(&self) -> &str {
            &self.backend_name
        }

        fn upload_atlas(&mut self, atlas: &stage_render::AtlasUpload) -> Result<()> {
            let expected_len = (atlas.width as usize) * (atlas.height as usize) * 4;
            let normal_ptr = atlas
                .normal_rgba
                .as_ref()
                .filter(|v| v.len() == expected_len)
                .map_or(std::ptr::null(), |v| v.as_ptr());
            let spec_ptr = atlas
                .specular_rgba
                .as_ref()
                .filter(|v| v.len() == expected_len)
                .map_or(std::ptr::null(), |v| v.as_ptr());
            let mut err = [0u8; 512];
            let rc = unsafe {
                ffi::metal_pt_upload_atlas(
                    self.ptr,
                    atlas.albedo_rgba.as_ptr(),
                    normal_ptr,
                    spec_ptr,
                    atlas.width,
                    atlas.height,
                    atlas.tile_size as f32,
                    atlas.tile_stride as f32,
                    atlas.cols.max(1),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            anyhow::ensure!(rc == 0, "metal_pt_upload_atlas failed: {}", err_str(&err));
            Ok(())
        }

        fn upsert_chunk(&mut self, upload: &stage_render::ChunkMeshUpload) -> Result<()> {
            let layers = [&upload.opaque, &upload.cutout, &upload.translucent];
            for (faces, mesh) in self.faces.iter_mut().zip(layers) {
                faces.fill(mesh)?;
            }
            let views = self.faces.each_ref().map(|m| m.view());
            let mut err = [0u8; 512];
            let rc = unsafe {
                ffi::metal_pt_upsert_chunk(
                    self.ptr,
                    upload.cx,
                    upload.cz,
                    views.as_ptr(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            anyhow::ensure!(rc == 0, "metal_pt_upsert_chunk failed: {}", err_str(&err));
            Ok(())
        }

        fn remove_chunk(&mut self, cx: i32, cz: i32) {
            unsafe { ffi::metal_pt_remove_chunk(self.ptr, cx, cz) };
        }

        fn clear_chunks(&mut self) {
            unsafe { ffi::metal_pt_clear_chunks(self.ptr) };
        }

        fn memory(&mut self) -> Option<stage_render::path_tracing::PtMemory> {
            let mut m = stage_render::path_tracing::PtMemory::default();
            let rc =
                unsafe { ffi::metal_pt_memory(self.ptr, &mut m.geometry_bytes, &mut m.free_bytes) };
            (rc == 0).then_some(m)
        }

        fn upload_entities(
            &mut self,
            entities: &stage_render::path_tracing::EntityUpload<'_>,
        ) -> Result<()> {
            const SKIN_BYTES: usize = 64 * 64 * 4;
            let (skin_ptr, skin_count) = match entities.skin_atlas_rgba {
                Some(bytes)
                    if entities.skin_count > 0
                        && bytes.len() >= (entities.skin_count as usize) * SKIN_BYTES =>
                {
                    (bytes.as_ptr(), entities.skin_count)
                }
                _ => (std::ptr::null(), 0),
            };
            let mut err = [0u8; 512];
            let rc = unsafe {
                ffi::metal_pt_upload_entities(
                    self.ptr,
                    entities.vertices.as_ptr().cast(),
                    entities.vertices.len() as u32,
                    entities.indices.as_ptr(),
                    entities.indices.len() as u32,
                    skin_ptr,
                    skin_count,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            anyhow::ensure!(
                rc == 0,
                "metal_pt_upload_entities failed: {}",
                err_str(&err)
            );
            Ok(())
        }

        fn clear_entities(&mut self) {
            unsafe { ffi::metal_pt_clear_entities(self.ptr) };
        }

        fn render_frame(
            &mut self,
            out_width: u32,
            out_height: u32,
            params: &stage_render::PathTracerFrameParams,
            config: &stage_render::PathTracerConfig,
            out_rgba16f: &mut [u16],
        ) -> Result<stage_render::PathTracerStats> {
            let fp = ffi::StageMetalPtFrameParams {
                view_proj: flatten_mat4(params.view_proj),
                inv_view_proj: flatten_mat4(params.inv_view_proj),
                prev_view_proj: flatten_mat4(params.prev_view_proj),
                prev_inv_view_proj: flatten_mat4(params.prev_inv_view_proj),
                camera_pos: params.camera_pos,
                time_secs: params.time_secs,
                prev_camera_pos: params.prev_camera_pos,
                sun_intensity: params.sun_intensity,
                sun_dir: params.sun_dir,
                weather_rain: params.weather_rain,
                sun_color: params.sun_color,
                fog_density: params.fog_density,
                sky_zenith: params.sky_zenith,
                exposure_ev: params.exposure_ev,
                sky_horizon: params.sky_horizon,
                water_reflection: params.water_reflection,
                water_caustics: params.water_caustics,
                vanilla: u32::from(params.vanilla),
                cloud_coverage: params.cloud_coverage,
                cloud_density: params.cloud_density,
                dof_enabled: u32::from(params.dof_enabled),
                dof_f_stop: params.dof_f_stop,
                dof_focal_distance: params.dof_focal_distance,
                dof_aperture_blades: params.dof_aperture_blades,
                adaptive_sampling: u32::from(params.adaptive_sampling),
                adaptive_threshold: params.adaptive_threshold,
                bloom_intensity: params.bloom_intensity,
                bloom_threshold: params.bloom_threshold,
                caustics_strength: params.caustics_strength,
                volumetric_fog_steps: params.volumetric_fog_steps,
                motion_blur_shutter: params.motion_blur_shutter,
                weather_kind: params.weather_kind,
                weather_intensity: params.weather_intensity,
                wetness: params.wetness,
                puddle_coverage: params.puddle_coverage,
                wave_height: params.wave_height,
                wave_choppiness: params.wave_choppiness,
                wave_speed: params.wave_speed,
                wind_strength: params.wind_strength,
                wind_direction_deg: params.wind_direction_deg,
                wind_gustiness: params.wind_gustiness,
                god_rays: params.god_rays,
                light_mix: params.light_mix,
                sky: params.sky,
            };
            let cfg = ffi::StageMetalPtConfig {
                out_width,
                out_height,
                spp: config.spp,
                max_bounces: config.max_bounces,
                denoise: u32::from(config.denoise),
                temporal: u32::from(config.temporal),
                upscale_2x: u32::from(config.upscale_2x),
                reset_history: u32::from(config.reset_history),
                frame_index: config.frame_index,
                accumulate: u32::from(config.accumulate),
            };
            let mut st = ffi::StageMetalPtStats::default();
            let mut err = [0u8; 512];
            let (out_ptr, out_len) = if out_rgba16f.is_empty() {
                (std::ptr::null_mut(), 0)
            } else {
                (out_rgba16f.as_mut_ptr(), out_rgba16f.len())
            };
            let rc = unsafe {
                ffi::metal_pt_render(
                    self.ptr,
                    &fp,
                    &cfg,
                    out_ptr,
                    out_len,
                    &mut st,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            anyhow::ensure!(rc == 0, "metal_pt_render failed: {}", err_str(&err));
            Ok(stage_render::PathTracerStats {
                ias_ms: st.ias_ms,
                trace_ms: st.trace_ms,
                denoise_ms: st.denoise_ms,
                total_ms: st.total_ms,
                render_width: st.render_width,
                render_height: st.render_height,
                out_width: st.out_width,
                out_height: st.out_height,
                vram_used_bytes: st.vram_used_bytes,
            })
        }
    }
}

#[cfg(all(target_os = "macos", feature = "metal-pt"))]
pub use backend::MetalPathTracer;

#[cfg(all(test, target_os = "macos", feature = "metal-pt"))]
mod tests {
    use super::*;
    use stage_render::{AtlasUpload, PathTracerBackend, PathTracerConfig, PathTracerFrameParams};
    use std::time::Instant;

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1f) as i32;
        let mant = (h & 0x3ff) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign << 31);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            let bits = (sign << 31) | (((e + 127) as u32) << 23) | (m << 13);
            f32::from_bits(bits)
        } else if exp == 31 {
            f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13))
        } else {
            let bits = (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
            f32::from_bits(bits)
        }
    }

    fn save_tonemapped_png(path: &str, w: u32, h: u32, rgba16f: &[u16]) {
        let mut img = image::RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let tonemap = |v: f32| -> u8 {
                    let c = (v.max(0.0) / (1.0 + v.max(0.0))).powf(1.0 / 2.2);
                    (c.clamp(0.0, 1.0) * 255.0) as u8
                };
                img.put_pixel(
                    x,
                    y,
                    image::Rgba([
                        tonemap(f16_to_f32(rgba16f[i])),
                        tonemap(f16_to_f32(rgba16f[i + 1])),
                        tonemap(f16_to_f32(rgba16f[i + 2])),
                        255,
                    ]),
                );
            }
        }
        img.save(path).expect("save preview PNG");
    }

    #[test]
    fn metal_pt_renders_demo_citadel_with_metalfx_and_accum() {
        let mut pt = MetalPathTracer::new().expect("MetalPathTracer::new");
        eprintln!("backend: {}", pt.name());
        eprintln!("metalfx denoiser supported: {}", pt.has_metalfx_denoiser());

        let atlas = AtlasUpload::default_procedural();
        pt.upload_atlas(&atlas).expect("upload_atlas");

        let chunks = stage_render::build_demo_citadel_chunks();
        let t_up = Instant::now();
        for chunk in &chunks {
            pt.upsert_chunk(chunk).expect("upsert_chunk");
        }
        eprintln!("upsert {} demo chunks: {:?}", chunks.len(), t_up.elapsed());

        let particles = stage_render::particles::build_particle_mesh(
            [40.0, 88.0, 48.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            &stage_types::WeatherSettings::default(),
            &stage_types::WindSettings::default(),
            &stage_types::ParticleSettings::default(),
        );
        pt.upload_entities(&stage_render::path_tracing::EntityUpload {
            vertices: &particles.vertices,
            indices: &particles.indices,
            skin_atlas_rgba: None,
            skin_count: 0,
        })
        .expect("upload_entities");

        let t_ias = Instant::now();
        pt.build_ias().expect("build_ias");
        eprintln!("build_ias: {:?}", t_ias.elapsed());

        let w = 1280u32;
        let h = 720u32;
        let mut out = vec![0u16; (w * h * 4) as usize];
        let proj = glam::Mat4::perspective_infinite_reverse_rh(
            60f32.to_radians(),
            w as f32 / h as f32,
            0.2,
        );
        let view = glam::Mat4::look_at_rh(
            glam::Vec3::new(40.0, 88.0, 48.0),
            glam::Vec3::new(0.0, 66.0, 0.0),
            glam::Vec3::Y,
        );
        let vp = proj * view;
        let inv_vp = vp.inverse();

        let params = PathTracerFrameParams {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            prev_view_proj: vp.to_cols_array_2d(),
            prev_inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [40.0, 88.0, 48.0],
            prev_camera_pos: [40.0, 88.0, 48.0],
            ..Default::default()
        };

        // 1x denoised frame
        let st_1x = pt
            .render_frame(
                w,
                h,
                &params,
                &PathTracerConfig {
                    spp: 2,
                    max_bounces: 4,
                    denoise: true,
                    temporal: true,
                    upscale_2x: false,
                    reset_history: true,
                    frame_index: 0,
                    accumulate: false,
                },
                &mut out,
            )
            .expect("render 1x denoised");
        eprintln!("1x denoised stats: {st_1x:?}");
        assert_eq!(st_1x.render_width, w);
        assert_eq!(st_1x.out_width, w);
        assert!(st_1x.vram_used_bytes > 0);
        let non_black_1x = out
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| f16_to_f32(px[0]) + f16_to_f32(px[1]) + f16_to_f32(px[2]) > 1e-4)
            .count();
        assert!(
            non_black_1x > (w * h) as usize / 2,
            "1x denoised had too many black pixels: {non_black_1x}"
        );
        assert!(out.iter().all(|&h| f16_to_f32(h).is_finite()));
        save_tonemapped_png(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../target/metal_pt_1x_denoised.png"
            ),
            w,
            h,
            &out,
        );

        // 2x MetalFX denoised upscale
        let st_2x = pt
            .render_frame(
                w,
                h,
                &params,
                &PathTracerConfig {
                    spp: 2,
                    max_bounces: 4,
                    denoise: true,
                    temporal: true,
                    upscale_2x: true,
                    reset_history: true,
                    frame_index: 1,
                    accumulate: false,
                },
                &mut out,
            )
            .expect("render 2x denoised upscale");
        eprintln!("2x upscaled stats: {st_2x:?}");
        if pt.has_metalfx_denoiser() {
            assert_eq!(st_2x.render_width, w / 2);
            assert_eq!(st_2x.render_height, h / 2);
        }
        assert_eq!(st_2x.out_width, w);
        assert_eq!(st_2x.out_height, h);
        assert!(out.iter().all(|&h| f16_to_f32(h).is_finite()));
        save_tonemapped_png(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../target/metal_pt_2x_upscaled.png"
            ),
            w,
            h,
            &out,
        );

        // Multi-frame progressive accumulation
        for f in 0..3 {
            let st_acc = pt
                .render_frame(
                    w,
                    h,
                    &params,
                    &PathTracerConfig {
                        spp: 2,
                        max_bounces: 4,
                        denoise: false,
                        temporal: false,
                        upscale_2x: false,
                        reset_history: f == 0,
                        frame_index: 10 + f,
                        accumulate: true,
                    },
                    &mut out,
                )
                .expect("render accum frame");
            eprintln!("accum frame {f} stats: {st_acc:?}");
        }
        let non_black_acc = out
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| f16_to_f32(px[0]) + f16_to_f32(px[1]) + f16_to_f32(px[2]) > 1e-4)
            .count();
        assert!(
            non_black_acc > (w * h) as usize / 2,
            "accum frame had too many black pixels: {non_black_acc}"
        );

        let preview_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/metal_pt_test.png"
        );
        save_tonemapped_png(preview_path, w, h, &out);
        eprintln!("saved preview to {preview_path}");
    }

    #[test]
    fn metal_pt_renders_1255_chunks_with_emissives() {
        let mut pt = MetalPathTracer::new().expect("MetalPathTracer::new");
        let atlas = AtlasUpload::default_procedural();
        pt.upload_atlas(&atlas).expect("upload_atlas");

        let t_up = Instant::now();
        let mut count = 0;
        for cz in -17..19 {
            for cx in -17..18 {
                if count >= 1255 {
                    break;
                }
                let ox = (cx * 16) as f32;
                let oz = (cz * 16) as f32;
                let verts = vec![
                    stage_render::TerrainVertex {
                        pos: [ox, 64.0, oz],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 0.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 16.0, 64.0, oz],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 0.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 16.0, 64.0, oz + 16.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 1.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox, 64.0, oz + 16.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 1.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 4.0, 66.0, oz + 4.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 0.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 5.0, 66.0, oz + 4.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 0.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 5.0, 66.0, oz + 5.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 1.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    stage_render::TerrainVertex {
                        pos: [ox + 4.0, 66.0, oz + 5.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 1.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                ];
                let inds = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
                let upload = stage_render::ChunkMeshUpload {
                    cx,
                    cz,
                    kind: stage_render::MeshKind::Full,
                    aabb_min: [ox, 64.0, oz],
                    aabb_max: [ox + 16.0, 66.0, oz + 16.0],
                    opaque: stage_render::MeshBufferData {
                        vertices: verts,
                        indices: inds,
                    },
                    cutout: Default::default(),
                    translucent: Default::default(),
                };
                if count == 0 {
                    pt.upsert_chunk(&upload).unwrap();
                    pt.upsert_chunk(&upload).unwrap();
                    pt.remove_chunk(cx, cz);
                    pt.upsert_chunk(&upload).unwrap();
                    pt.clear_chunks();
                }
                pt.upsert_chunk(&upload).expect("upsert_chunk");
                count += 1;
            }
        }
        eprintln!("batched upsert 1255 chunks: {:?}", t_up.elapsed());
        let t_ias = Instant::now();
        pt.build_ias().expect("build_ias");
        eprintln!("build_ias 1255 chunks: {:?}", t_ias.elapsed());

        let w = 1280u32;
        let h = 720u32;
        let mut out = vec![0u16; (w * h * 4) as usize];
        let proj = glam::Mat4::perspective_infinite_reverse_rh(
            60f32.to_radians(),
            w as f32 / h as f32,
            0.2,
        );
        let view = glam::Mat4::look_at_rh(
            glam::Vec3::new(0.0, 88.0, 48.0),
            glam::Vec3::new(0.0, 64.0, 0.0),
            glam::Vec3::Y,
        );
        let vp = proj * view;
        let params = PathTracerFrameParams {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: vp.inverse().to_cols_array_2d(),
            prev_view_proj: vp.to_cols_array_2d(),
            prev_inv_view_proj: vp.inverse().to_cols_array_2d(),
            camera_pos: [0.0, 88.0, 48.0],
            prev_camera_pos: [0.0, 88.0, 48.0],
            ..Default::default()
        };
        let st = pt
            .render_frame(
                w,
                h,
                &params,
                &PathTracerConfig {
                    spp: 1,
                    max_bounces: 4,
                    denoise: true,
                    temporal: true,
                    upscale_2x: true,
                    reset_history: true,
                    frame_index: 0,
                    accumulate: false,
                },
                &mut out,
            )
            .expect("render 1255 chunks");
        eprintln!("1255 chunks (2x MetalFX): {st:?}");
        let nonzero = out.iter().filter(|&&v| v != 0).count();
        assert!(nonzero > out.len() / 2);
    }

    #[test]
    fn metal_pt_fog_softens_distant_horizon_at_sunset() {
        let mut pt = MetalPathTracer::new().expect("MetalPathTracer::new");
        pt.upload_atlas(&AtlasUpload::default_procedural())
            .expect("upload_atlas");

        let push_box = |verts: &mut Vec<stage_render::TerrainVertex>,
                        inds: &mut Vec<u32>,
                        x0: f32,
                        x1: f32,
                        y0: f32,
                        y1: f32,
                        z0: f32,
                        z1: f32,
                        tint: u32| {
            let faces = [
                // +Z front face (normal index 4)
                (
                    [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                    4u32,
                ),
                // +Y top face (normal index 0)
                (
                    [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
                    0u32,
                ),
                // -X side face (normal index 3)
                (
                    [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                    3u32,
                ),
                // +X side face (normal index 2)
                (
                    [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
                    2u32,
                ),
            ];
            for (corners, n) in faces {
                let base = verts.len() as u32;
                let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                for (pos, uv) in corners.into_iter().zip(uvs) {
                    verts.push(stage_render::TerrainVertex {
                        pos,
                        normal_ao_light: n | (15 << 16),
                        uv_tile: [uv[0], uv[1], 1.0],
                        tint_emissive: tint,
                    });
                }
                inds.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
            }
        };

        let mut verts = Vec::new();
        let mut inds = Vec::new();
        // Flat terrain extending past 1200 blocks
        push_box(
            &mut verts,
            &mut inds,
            -1200.0,
            1200.0,
            62.0,
            64.0,
            -1400.0,
            100.0,
            0x0040_5240,
        );
        // Dark towers receding toward the sunset horizon
        let towers = [
            (-18.0, -80.0, 108.0),
            (-10.0, -180.0, 118.0),
            (0.0, -340.0, 130.0),
            (16.0, -600.0, 145.0),
            (40.0, -950.0, 165.0),
        ];
        for (tx, tz, top_y) in towers {
            push_box(
                &mut verts,
                &mut inds,
                tx - 8.0,
                tx + 8.0,
                64.0,
                top_y,
                tz - 8.0,
                tz + 8.0,
                0x0048_4448,
            );
        }
        // Distant horizon ridge
        push_box(
            &mut verts,
            &mut inds,
            -1200.0,
            1200.0,
            64.0,
            132.0,
            -1100.0,
            -1060.0,
            0x002c_302c,
        );

        pt.upsert_chunk(&stage_render::ChunkMeshUpload {
            cx: 0,
            cz: 0,
            kind: stage_render::MeshKind::Full,
            aabb_min: [-1200.0, 62.0, -1400.0],
            aabb_max: [1200.0, 170.0, 100.0],
            opaque: stage_render::MeshBufferData {
                vertices: verts,
                indices: inds,
            },
            cutout: Default::default(),
            translucent: Default::default(),
        })
        .expect("upsert fog test world");
        pt.build_ias().expect("build_ias fog test");

        let w = 640u32;
        let h = 360u32;
        let cam = glam::Vec3::new(0.0, 120.0, 20.0);
        let target = glam::Vec3::new(10.0, 104.0, -400.0);
        let proj = glam::Mat4::perspective_infinite_reverse_rh(
            55f32.to_radians(),
            w as f32 / h as f32,
            0.2,
        );
        let vp = proj * glam::Mat4::look_at_rh(cam, target, glam::Vec3::Y);
        let az = 65f32.to_radians();
        let sun_dir = glam::Vec3::new(az.sin(), 0.0, -az.cos()).normalize();
        let sky_horizon = [0.62, 0.2275, 0.0825];
        let sky_zenith = [0.02275, 0.0755, 0.2285];

        let mut render = |fog_density: f32, fog_steps: u32, save_as: Option<&str>| {
            let mut out = vec![0u16; (w * h * 4) as usize];
            let params = PathTracerFrameParams {
                view_proj: vp.to_cols_array_2d(),
                inv_view_proj: vp.inverse().to_cols_array_2d(),
                prev_view_proj: vp.to_cols_array_2d(),
                prev_inv_view_proj: vp.inverse().to_cols_array_2d(),
                camera_pos: cam.to_array(),
                prev_camera_pos: cam.to_array(),
                sun_dir: sun_dir.to_array(),
                sun_color: [1.0, 0.465, 0.20],
                sun_intensity: 1.85,
                sky_zenith,
                sky_horizon,
                fog_density,
                volumetric_fog_steps: fog_steps,
                ..Default::default()
            };
            pt.render_frame(
                w,
                h,
                &params,
                &PathTracerConfig {
                    spp: 4,
                    max_bounces: 3,
                    denoise: false,
                    temporal: false,
                    upscale_2x: false,
                    reset_history: true,
                    frame_index: 1,
                    accumulate: false,
                },
                &mut out,
            )
            .expect("render fog frame");
            if let Some(path) = save_as {
                save_tonemapped_png(path, w, h, &out);
            }
            // Sample a band right across the distant horizon ridge (just below horizon line)
            let mut sum = [0.0f32; 3];
            let mut count = 0u32;
            for x in (w / 4)..(3 * w / 4) {
                let y = h / 2 - 4;
                let idx = ((y * w + x) * 4) as usize;
                sum[0] += f16_to_f32(out[idx]);
                sum[1] += f16_to_f32(out[idx + 1]);
                sum[2] += f16_to_f32(out[idx + 2]);
                count += 1;
            }
            sum.map(|c| c / count as f32)
        };

        let dist_to_horizon = |rgb: [f32; 3]| {
            ((rgb[0] - sky_horizon[0]).powi(2)
                + (rgb[1] - sky_horizon[1]).powi(2)
                + (rgb[2] - sky_horizon[2]).powi(2))
            .sqrt()
        };

        let off = render(
            0.0,
            6,
            Some(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../target/metal_pt_fog_off.png"
            )),
        );
        let mid = render(
            0.24,
            6,
            Some(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../target/metal_pt_fog_024.png"
            )),
        );
        let mid_analytic = render(0.24, 0, None);
        let dense = render(
            0.58,
            6,
            Some(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../target/metal_pt_fog_058.png"
            )),
        );
        eprintln!(
            "horizon ridge rgb: off={off:?} fog024={mid:?} analytic024={mid_analytic:?} fog058={dense:?}"
        );
        assert!(
            dist_to_horizon(mid) < dist_to_horizon(off) * 0.65,
            "fog_density=0.24 should noticeably blend the distant ridge toward the horizon: off={off:?}, mid={mid:?}"
        );
        assert!(
            dist_to_horizon(mid_analytic) < dist_to_horizon(off) * 0.65,
            "analytic aerial perspective should still apply with fog_steps=0: off={off:?}, mid_analytic={mid_analytic:?}"
        );
        assert!(
            dist_to_horizon(dense) < dist_to_horizon(mid),
            "fog_density=0.58 should be foggier than 0.24: mid={mid:?}, dense={dense:?}"
        );
    }
}
