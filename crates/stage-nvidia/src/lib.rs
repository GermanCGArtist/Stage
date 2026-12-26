//! Optional NVIDIA OptiX (ray-lighting) + CUDA (colorspace & pinned readback) backend
//! for side-by-side benchmarking against Stage's `wgpu` DX12 pipeline.

pub mod ffi;

#[cfg(feature = "optix-cuda")]
use anyhow::Result;
use stage_encode::{ConversionParams, PixelOutputFormat};
#[cfg(feature = "optix-cuda")]
use stage_render::TerrainVertex;
use stage_types::{HdrMode, TonemapperKind};

/// Pixel format ID matching `native/nvidia_bridge.h`.
pub fn format_id(fmt: PixelOutputFormat) -> u32 {
    match fmt {
        PixelOutputFormat::Rgba8Sdr => 0,
        PixelOutputFormat::Yuv420P10Le => 1,
        PixelOutputFormat::P010Le => 2,
        PixelOutputFormat::Rgba64Le => 3,
        PixelOutputFormat::Nv12 => 4,
    }
}

pub fn to_nv_colorspace_params(
    width: u32,
    height: u32,
    params: ConversionParams,
) -> ffi::StageNvColorspaceParams {
    ffi::StageNvColorspaceParams {
        width,
        height,
        hdr_mode: match params.hdr_mode {
            HdrMode::SdrRec709 => 0,
            HdrMode::Hdr10Pq => 1,
            HdrMode::Hlg => 2,
        },
        tonemapper_id: match params.tonemapper {
            TonemapperKind::AgxPunchy => 0,
            TonemapperKind::AcesFilmic => 1,
            TonemapperKind::KhronosPbrNeutral => 2,
            TonemapperKind::ReinhardExtended => 3,
            TonemapperKind::AgX => 4,
        },
        peak_nits: params.peak_nits,
        sdr_white_nits: params.sdr_white_nits,
        contrast: params.contrast,
        vanilla: u32::from(params.vanilla),
    }
}

#[cfg(feature = "optix-cuda")]
fn ensure_cuda_driver_present() -> Result<()> {
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        static NVCUDA_OK: OnceLock<bool> = OnceLock::new();
        let ok = *NVCUDA_OK.get_or_init(|| {
            unsafe extern "system" {
                fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut core::ffi::c_void;
                fn FreeLibrary(h_lib_module: *mut core::ffi::c_void) -> i32;
            }
            // "nvcuda.dll\0" in UTF-16
            const NVCUDA_W: [u16; 11] = [
                b'n' as u16,
                b'v' as u16,
                b'c' as u16,
                b'u' as u16,
                b'd' as u16,
                b'a' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ];
            let h = unsafe { LoadLibraryW(NVCUDA_W.as_ptr()) };
            if h.is_null() {
                false
            } else {
                unsafe { FreeLibrary(h) };
                true
            }
        });
        anyhow::ensure!(
            ok,
            "NVIDIA CUDA driver (nvcuda.dll) is not available on this system"
        );
    }
    Ok(())
}

#[cfg(feature = "optix-cuda")]
fn err_str(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Safe wrapper over the CUDA + OptiX native context.
#[cfg(feature = "optix-cuda")]
pub struct NvidiaContext {
    ptr: *mut ffi::StageNvContext,
}

#[cfg(feature = "optix-cuda")]
unsafe impl Send for NvidiaContext {}

#[cfg(feature = "optix-cuda")]
impl NvidiaContext {
    pub fn new(adapter_luid: Option<[u8; 8]>) -> Result<Self> {
        ensure_cuda_driver_present()?;
        let ptx = std::fs::read(env!("STAGE_OPTIX_PTX"))?;
        let mut err = [0u8; 512];
        let luid_ptr = adapter_luid
            .as_ref()
            .map_or(std::ptr::null(), |l| l.as_ptr());
        let ptr = unsafe {
            ffi::nv_context_create(
                luid_ptr,
                ptx.as_ptr(),
                ptx.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(
            !ptr.is_null(),
            "nv_context_create failed: {}",
            err_str(&err)
        );
        Ok(Self { ptr })
    }

    pub fn upsert_chunk(
        &mut self,
        cx: i32,
        cz: i32,
        vertices: &[TerrainVertex],
        indices: &[u32],
    ) -> Result<f64> {
        let mut ms = 0.0;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ffi::nv_ray_scene_upsert_chunk(
                self.ptr,
                cx,
                cz,
                vertices.as_ptr().cast(),
                vertices.len() as u32,
                std::mem::size_of::<TerrainVertex>() as u32,
                indices.as_ptr(),
                indices.len() as u32,
                &mut ms,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(
            rc == 0,
            "nv_ray_scene_upsert_chunk failed: {}",
            err_str(&err)
        );
        Ok(ms)
    }

    pub fn build_ias(&mut self) -> Result<f64> {
        let mut ms = 0.0;
        let mut err = [0u8; 512];
        let rc =
            unsafe { ffi::nv_ray_scene_build_ias(self.ptr, &mut ms, err.as_mut_ptr(), err.len()) };
        anyhow::ensure!(rc == 0, "nv_ray_scene_build_ias failed: {}", err_str(&err));
        Ok(ms)
    }

    pub fn configure_colorspace(
        &mut self,
        width: u32,
        height: u32,
        format: PixelOutputFormat,
    ) -> Result<()> {
        let mut err = [0u8; 512];
        let rc = unsafe {
            ffi::nv_colorspace_configure(
                self.ptr,
                width,
                height,
                format_id(format),
                format.frame_byte_len(width, height),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(rc == 0, "nv_colorspace_configure failed: {}", err_str(&err));
        Ok(())
    }

    pub fn convert_rgba16f_host(
        &mut self,
        rgba16f_pixels: &[u16],
        width: u32,
        height: u32,
        format: PixelOutputFormat,
        params: ConversionParams,
        out: &mut [u8],
    ) -> Result<f32> {
        let nv_params = to_nv_colorspace_params(width, height, params);
        let mut kernel_ms = 0.0f32;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ffi::nv_colorspace_convert_rgba16f_host(
                self.ptr,
                rgba16f_pixels.as_ptr(),
                &nv_params,
                format_id(format),
                out.as_mut_ptr(),
                out.len(),
                &mut kernel_ms,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(
            rc == 0,
            "nv_colorspace_convert_rgba16f_host failed: {}",
            err_str(&err)
        );
        Ok(kernel_ms)
    }

    pub fn bench_trace_lighting_depth_host(
        &mut self,
        depth_r32f: &[f32],
        params: &ffi::StageNvRayFrameParams,
        iterations: u32,
    ) -> Result<(f32, f32)> {
        let mut mean_ms = 0.0f32;
        let mut p95_ms = 0.0f32;
        let mut err = [0u8; 512];
        let rc = unsafe {
            ffi::nv_trace_lighting_depth_host(
                self.ptr,
                depth_r32f.as_ptr(),
                params,
                iterations,
                &mut mean_ms,
                &mut p95_ms,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(
            rc == 0,
            "nv_trace_lighting_depth_host failed: {}",
            err_str(&err)
        );
        Ok((mean_ms, p95_ms))
    }
}

#[cfg(feature = "optix-cuda")]
impl Drop for NvidiaContext {
    fn drop(&mut self) {
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        if !ptr.is_null() {
            unsafe { ffi::nv_context_destroy(ptr) };
        }
    }
}

/// Returns whether this build was compiled with the `optix-cuda` backend enabled.
pub const fn optix_cuda_enabled() -> bool {
    cfg!(feature = "optix-cuda")
}

/// Safe wrapper over the OptiX 9.1 full path tracer + AI denoiser context.
#[cfg(feature = "optix-cuda")]
pub struct OptixPathTracer {
    ptr: *mut ffi::StageNvPtContext,
    /// Upload buffers for the opaque, cutout and translucent layers.
    faces: [stage_render::pt_faces::PtFaceMesh; 3],
}

#[cfg(feature = "optix-cuda")]
unsafe impl Send for OptixPathTracer {}

#[cfg(feature = "optix-cuda")]
impl OptixPathTracer {
    pub fn new() -> Result<Self> {
        ensure_cuda_driver_present()?;
        let ptx = std::fs::read(env!("STAGE_OPTIX_PT_PTX"))?;
        let mut err = [0u8; 512];
        let ptr =
            unsafe { ffi::nv_pt_create(ptx.as_ptr(), ptx.len(), err.as_mut_ptr(), err.len()) };
        anyhow::ensure!(!ptr.is_null(), "nv_pt_create failed: {}", err_str(&err));
        Ok(Self {
            ptr,
            faces: Default::default(),
        })
    }

    pub fn build_ias(&mut self) -> Result<()> {
        let mut err = [0u8; 512];
        let rc = unsafe { ffi::nv_pt_build_ias(self.ptr, err.as_mut_ptr(), err.len()) };
        anyhow::ensure!(rc == 0, "nv_pt_build_ias failed: {}", err_str(&err));
        Ok(())
    }
}

#[cfg(feature = "optix-cuda")]
impl Drop for OptixPathTracer {
    fn drop(&mut self) {
        let ptr = self.ptr;
        self.ptr = std::ptr::null_mut();
        if !ptr.is_null() {
            unsafe { ffi::nv_pt_destroy(ptr) };
        }
    }
}

#[cfg(feature = "optix-cuda")]
fn flatten_mat4(m: [[f32; 4]; 4]) -> [f32; 16] {
    [
        m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1],
        m[2][2], m[2][3], m[3][0], m[3][1], m[3][2], m[3][3],
    ]
}

#[cfg(feature = "optix-cuda")]
impl stage_render::PathTracerBackend for OptixPathTracer {
    fn name(&self) -> &str {
        "OptiX 9.1 Path Tracer + AI Denoiser"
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
            ffi::nv_pt_upload_atlas(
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
        anyhow::ensure!(rc == 0, "nv_pt_upload_atlas failed: {}", err_str(&err));
        Ok(())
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
            ffi::nv_pt_upload_entities(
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
        anyhow::ensure!(rc == 0, "nv_pt_upload_entities failed: {}", err_str(&err));
        Ok(())
    }

    fn clear_entities(&mut self) {
        unsafe { ffi::nv_pt_clear_entities(self.ptr) };
    }

    fn upsert_chunk(&mut self, upload: &stage_render::ChunkMeshUpload) -> Result<()> {
        let layers = [&upload.opaque, &upload.cutout, &upload.translucent];
        for (faces, mesh) in self.faces.iter_mut().zip(layers) {
            faces.fill(mesh)?;
        }
        let views = self.faces.each_ref().map(|m| m.view());
        let mut err = [0u8; 512];
        let rc = unsafe {
            ffi::nv_pt_upsert_chunk(
                self.ptr,
                upload.cx,
                upload.cz,
                views.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        anyhow::ensure!(rc == 0, "nv_pt_upsert_chunk failed: {}", err_str(&err));
        Ok(())
    }

    fn remove_chunk(&mut self, cx: i32, cz: i32) {
        unsafe { ffi::nv_pt_remove_chunk(self.ptr, cx, cz) };
    }

    fn clear_chunks(&mut self) {
        unsafe { ffi::nv_pt_clear_chunks(self.ptr) };
    }

    fn memory(&mut self) -> Option<stage_render::path_tracing::PtMemory> {
        let mut m = stage_render::path_tracing::PtMemory::default();
        let rc = unsafe { ffi::nv_pt_memory(self.ptr, &mut m.geometry_bytes, &mut m.free_bytes) };
        (rc == 0).then_some(m)
    }

    fn render_frame(
        &mut self,
        out_width: u32,
        out_height: u32,
        params: &stage_render::PathTracerFrameParams,
        config: &stage_render::PathTracerConfig,
        out_rgba16f: &mut [u16],
    ) -> Result<stage_render::PathTracerStats> {
        let fp = ffi::StageNvPtFrameParams {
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
        let cfg = ffi::StageNvPtConfig {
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
        let mut st = ffi::StageNvPtStats::default();
        let mut err = [0u8; 512];
        let (out_ptr, out_len) = if out_rgba16f.is_empty() {
            (std::ptr::null_mut(), 0)
        } else {
            (out_rgba16f.as_mut_ptr(), out_rgba16f.len())
        };
        let rc = unsafe {
            ffi::nv_pt_render(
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
        anyhow::ensure!(rc == 0, "nv_pt_render failed: {}", err_str(&err));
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

#[cfg(all(test, feature = "optix-cuda"))]
mod pt_tests {
    use super::*;
    use stage_render::{
        AtlasUpload, ChunkMeshUpload, MeshKind, PathTracerBackend, PathTracerConfig, TerrainVertex,
    };
    use std::time::Instant;

    #[test]
    fn memory_follows_chunk_uploads_and_removals() {
        let mut pt = OptixPathTracer::new().expect("OptixPathTracer::new");
        assert_eq!(pt.memory().unwrap().geometry_bytes, 0);
        let chunks = stage_render::build_demo_citadel_chunks();
        let mut faces = 0;
        for chunk in &chunks {
            pt.upsert_chunk(chunk).unwrap();
            faces += [&chunk.opaque, &chunk.cutout, &chunk.translucent]
                .map(|m| m.indices.len() / 6)
                .iter()
                .sum::<usize>();
        }
        let built = pt.memory().unwrap();
        assert!(built.geometry_bytes >= (faces * 44) as u64);
        assert!(built.free_bytes > 0);
        // Finishing the builds compacts them.
        pt.build_ias().unwrap();
        let compacted = pt.memory().unwrap().geometry_bytes;
        assert!(compacted < built.geometry_bytes && compacted >= (faces * 44) as u64);
        pt.remove_chunk(chunks[0].cx, chunks[0].cz);
        assert!(pt.memory().unwrap().geometry_bytes < compacted);
        pt.clear_chunks();
        assert_eq!(pt.memory().unwrap().geometry_bytes, 0);
    }

    #[test]
    fn pt_renders_1255_chunks_with_emissives_and_progressive_transition() {
        let mut pt = OptixPathTracer::new().expect("OptixPathTracer::new");
        let atlas = AtlasUpload::default_procedural();
        pt.upload_atlas(&atlas).expect("upload_atlas");

        // Build 1255 chunks arranged in a 35x36 grid, each with opaque + emissive geometry.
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
                    TerrainVertex {
                        pos: [ox, 64.0, oz],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 0.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    TerrainVertex {
                        pos: [ox + 16.0, 64.0, oz],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 0.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    TerrainVertex {
                        pos: [ox + 16.0, 64.0, oz + 16.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 1.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    TerrainVertex {
                        pos: [ox, 64.0, oz + 16.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 1.0, 1.0],
                        tint_emissive: 0x00FF_FFFF,
                    },
                    // Emissive quad
                    TerrainVertex {
                        pos: [ox + 4.0, 66.0, oz + 4.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 0.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    TerrainVertex {
                        pos: [ox + 5.0, 66.0, oz + 4.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 0.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    TerrainVertex {
                        pos: [ox + 5.0, 66.0, oz + 5.0],
                        normal_ao_light: 0,
                        uv_tile: [1.0, 1.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                    TerrainVertex {
                        pos: [ox + 4.0, 66.0, oz + 5.0],
                        normal_ao_light: 0,
                        uv_tile: [0.0, 1.0, 2.0],
                        tint_emissive: 0xFFFF_AA44,
                    },
                ];
                let inds = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
                let upload = ChunkMeshUpload {
                    cx,
                    cz,
                    kind: MeshKind::Full,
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
                    // Invalidate queued builds before their compaction fence.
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
        eprintln!("upsert 1255 chunks: {:?}", t_up.elapsed());

        // Also upload dynamic entity/particle geometry (simulating stage.exe default ParticleSettings).
        let particles = stage_render::particles::build_particle_mesh(
            [0.0, 88.0, 48.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            &stage_types::WeatherSettings::default(),
            &stage_types::WindSettings::default(),
            &stage_types::ParticleSettings::default(),
        );
        eprintln!(
            "particle mesh: {} quads ({} verts, {} inds)",
            particles.particle_count,
            particles.vertices.len(),
            particles.indices.len()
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
        eprintln!("build_ias 1255 chunks + entities: {:?}", t_ias.elapsed());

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
        let inv_vp = vp.inverse();

        let params = stage_render::PathTracerFrameParams {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            prev_view_proj: vp.to_cols_array_2d(),
            prev_inv_view_proj: inv_vp.to_cols_array_2d(),
            camera_pos: [0.0, 88.0, 48.0],
            prev_camera_pos: [0.0, 88.0, 48.0],
            time_secs: 1.0,
            sun_dir: [0.4, 0.8, 0.45],
            sun_intensity: 2.0,
            sun_color: [1.0, 0.95, 0.85],
            weather_rain: 0.0,
            sky_zenith: [0.2, 0.45, 0.9],
            fog_density: 0.002,
            sky_horizon: [0.65, 0.78, 0.92],
            exposure_ev: 0.0,
            water_reflection: 1.0,
            water_caustics: 1.0,
            vanilla: false,
            light_mix: [1.0; 12],
            cloud_coverage: 0.4,
            cloud_density: 0.6,
            dof_enabled: false,
            dof_f_stop: 2.8,
            dof_focal_distance: 18.0,
            dof_aperture_blades: 6,
            adaptive_sampling: true,
            adaptive_threshold: 0.015,
            bloom_intensity: 0.25,
            bloom_threshold: 1.2,
            caustics_strength: 0.75,
            volumetric_fog_steps: 6,
            motion_blur_shutter: 0.5,
            weather_kind: 0,
            weather_intensity: 0.0,
            wetness: 0.0,
            puddle_coverage: 0.0,
            wave_height: 0.3,
            wave_choppiness: 0.5,
            wave_speed: 1.0,
            wind_strength: 0.4,
            wind_direction_deg: 45.0,
            wind_gustiness: 0.2,
            ..Default::default()
        };

        // Frame 0: interactive moved frame (upscale_2x + temporal + denoise)
        let cfg0 = PathTracerConfig {
            spp: 1,
            max_bounces: 4,
            denoise: true,
            temporal: true,
            upscale_2x: true,
            reset_history: true,
            frame_index: 0,
            accumulate: false,
        };
        let t0 = Instant::now();
        let st0 = pt
            .render_frame(w, h, &params, &cfg0, &mut out)
            .expect("frame 0");
        eprintln!(
            "frame 0 (upscale2x+temporal): {:?} stats={st0:?}",
            t0.elapsed()
        );

        // Frame 1: progressive accumulation frame (full-res, accumulate=true, denoise=false)
        let cfg1 = PathTracerConfig {
            spp: 2,
            max_bounces: 4,
            denoise: false,
            temporal: false,
            upscale_2x: false,
            reset_history: false,
            frame_index: 1,
            accumulate: true,
        };
        let t1 = Instant::now();
        let st1 = pt
            .render_frame(w, h, &params, &cfg1, &mut out)
            .expect("frame 1");
        eprintln!(
            "frame 1 (progressive accum): {:?} stats={st1:?}",
            t1.elapsed()
        );

        // Frame 2: progressive accumulation frame 2
        let cfg2 = PathTracerConfig {
            spp: 2,
            max_bounces: 4,
            denoise: false,
            temporal: false,
            upscale_2x: false,
            reset_history: false,
            frame_index: 2,
            accumulate: true,
        };
        let t2 = Instant::now();
        let st2 = pt
            .render_frame(w, h, &params, &cfg2, &mut out)
            .expect("frame 2");
        eprintln!(
            "frame 2 (progressive accum): {:?} stats={st2:?}",
            t2.elapsed()
        );

        let nonzero = out.iter().filter(|&&v| v != 0).count();
        assert!(
            nonzero > out.len() / 2,
            "expected mostly non-zero pixels, got {nonzero}/{}",
            out.len()
        );
    }
}
