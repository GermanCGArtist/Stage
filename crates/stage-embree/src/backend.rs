use std::time::Instant;

use anyhow::{Result, ensure};
use rayon::prelude::*;
use stage_render::path_tracing::{EntityUpload, PtMemory};
use stage_render::pt_faces::{PtFaceMesh, PtFaceMeshView};
use stage_render::{
    AtlasUpload, ChunkMeshUpload, PathTracerBackend, PathTracerConfig, PathTracerFrameParams,
    PathTracerStats,
};

use crate::post::{self, Accumulation, Pixel};

/// `PT_FRAME_FIELDS` of `stage-render/native/pt/pt_types.h`.
#[repr(C)]
struct FrameFields {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    prev_inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time_secs: f32,
    prev_camera_pos: [f32; 3],
    sun_intensity: f32,
    sun_dir: [f32; 3],
    weather_rain: f32,
    sun_color: [f32; 3],
    fog_density: f32,
    sky_zenith: [f32; 3],
    exposure_ev: f32,
    sky_horizon: [f32; 3],
    water_reflection: f32,
    water_caustics: f32,
    vanilla: u32,
    cloud_coverage: f32,
    cloud_density: f32,
    caustics_strength: f32,
    volumetric_fog_steps: u32,
    god_rays: f32,
    dof_enabled: u32,
    dof_f_stop: f32,
    dof_focal_distance: f32,
    dof_aperture_blades: u32,
    adaptive_sampling: u32,
    adaptive_threshold: f32,
    motion_blur_shutter: f32,
    accum_samples: u32,
    weather_kind: u32,
    weather_intensity: f32,
    wetness: f32,
    puddle_coverage: f32,
    wave_height: f32,
    wave_choppiness: f32,
    wave_speed: f32,
    wind_strength: f32,
    wind_direction_deg: f32,
    wind_gustiness: f32,
    light_mix: [f32; 12],
    sky: stage_render::sky::SkyRows,
    render_width: u32,
    render_height: u32,
    spp: u32,
    max_bounces: u32,
    frame_index: u32,
    reset_history: u32,
}

mod ffi {
    use super::{FrameFields, Pixel, PtFaceMeshView};

    #[repr(C)]
    pub struct StageCpuPt {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn cpu_pt_frame_size() -> usize;
        pub fn cpu_pt_create(err: *mut u8, err_len: usize) -> *mut StageCpuPt;
        pub fn cpu_pt_destroy(pt: *mut StageCpuPt);
        pub fn cpu_pt_upload_atlas(
            pt: *mut StageCpuPt,
            albedo: *const u8,
            normal: *const u8,
            specular: *const u8,
            width: u32,
            height: u32,
            tile_size: f32,
            tile_stride: f32,
            cols: u32,
            err: *mut u8,
            err_len: usize,
        ) -> i32;
        pub fn cpu_pt_upsert_chunk(
            pt: *mut StageCpuPt,
            cx: i32,
            cz: i32,
            layers: *const PtFaceMeshView,
            err: *mut u8,
            err_len: usize,
        ) -> i32;
        pub fn cpu_pt_remove_chunk(pt: *mut StageCpuPt, cx: i32, cz: i32);
        pub fn cpu_pt_clear_chunks(pt: *mut StageCpuPt);
        pub fn cpu_pt_upload_entities(
            pt: *mut StageCpuPt,
            vertices: *const core::ffi::c_void,
            vertex_count: usize,
            indices: *const u32,
            index_count: usize,
            skins: *const u8,
            skin_count: u32,
            err: *mut u8,
            err_len: usize,
        ) -> i32;
        pub fn cpu_pt_clear_entities(pt: *mut StageCpuPt);
        pub fn cpu_pt_geometry_bytes(pt: *const StageCpuPt) -> u64;
        pub fn cpu_pt_begin(
            pt: *mut StageCpuPt,
            frame: *const FrameFields,
            accum_var: *const Pixel,
            err: *mut u8,
            err_len: usize,
        ) -> i32;
        pub fn cpu_pt_render_row(pt: *const StageCpuPt, y: u32, out: *mut Pixel);
    }
}

/// Calls native code that reports errors as text.
fn call(work: impl FnOnce(*mut u8, usize) -> i32) -> Result<()> {
    let mut err = [0u8; 512];
    let rc = work(err.as_mut_ptr(), err.len());
    ensure!(rc == 0, "{}", text(&err));
    Ok(())
}

fn text(err: &[u8]) -> String {
    let end = err.iter().position(|&b| b == 0).unwrap_or(err.len());
    String::from_utf8_lossy(&err[..end]).into_owned()
}

/// Path tracer that runs on all processor cores.
pub struct EmbreePathTracer {
    ptr: *mut ffi::StageCpuPt,
    /// Upload buffers for the opaque, cutout and translucent layers.
    faces: [PtFaceMesh; 3],
    traced: Vec<Pixel>,
    accumulation: Accumulation,
    has_prev_frame: bool,
}

// The native side has no ties to the thread that created it.
unsafe impl Send for EmbreePathTracer {}

/// Lets the render threads share the scene, which does not change while they run.
#[derive(Clone, Copy)]
struct Shared(*const ffi::StageCpuPt);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    fn render_row(&self, y: usize, out: &mut [Pixel]) {
        unsafe { ffi::cpu_pt_render_row(self.0, y as u32, out.as_mut_ptr()) }
    }
}

impl EmbreePathTracer {
    pub fn new() -> Result<Self> {
        ensure!(
            unsafe { ffi::cpu_pt_frame_size() } == size_of::<FrameFields>(),
            "FrameFields does not match PT_FRAME_FIELDS"
        );
        let mut err = [0u8; 512];
        let ptr = unsafe { ffi::cpu_pt_create(err.as_mut_ptr(), err.len()) };
        ensure!(!ptr.is_null(), "{}", text(&err));
        Ok(Self {
            ptr,
            faces: Default::default(),
            traced: Vec::new(),
            accumulation: Accumulation::default(),
            has_prev_frame: false,
        })
    }
}

impl Drop for EmbreePathTracer {
    fn drop(&mut self) {
        unsafe { ffi::cpu_pt_destroy(self.ptr) }
    }
}

impl PathTracerBackend for EmbreePathTracer {
    fn name(&self) -> &str {
        "Embree CPU Path Tracer"
    }

    fn upload_atlas(&mut self, atlas: &AtlasUpload) -> Result<()> {
        let len = atlas.width as usize * atlas.height as usize * 4;
        ensure!(atlas.albedo_rgba.len() == len, "the atlas has a wrong size");
        let companion = |map: &Option<Vec<u8>>| {
            map.as_ref()
                .filter(|v| v.len() == len)
                .map_or(std::ptr::null(), |v| v.as_ptr())
        };
        call(|err, err_len| unsafe {
            ffi::cpu_pt_upload_atlas(
                self.ptr,
                atlas.albedo_rgba.as_ptr(),
                companion(&atlas.normal_rgba),
                companion(&atlas.specular_rgba),
                atlas.width,
                atlas.height,
                atlas.tile_size as f32,
                atlas.tile_stride as f32,
                atlas.cols.max(1),
                err,
                err_len,
            )
        })
    }

    fn upsert_chunk(&mut self, upload: &ChunkMeshUpload) -> Result<()> {
        let layers = [&upload.opaque, &upload.cutout, &upload.translucent];
        for (faces, mesh) in self.faces.iter_mut().zip(layers) {
            faces.fill(mesh)?;
        }
        let views = self.faces.each_ref().map(PtFaceMesh::view);
        call(|err, err_len| unsafe {
            ffi::cpu_pt_upsert_chunk(self.ptr, upload.cx, upload.cz, views.as_ptr(), err, err_len)
        })
    }

    fn remove_chunk(&mut self, cx: i32, cz: i32) {
        unsafe { ffi::cpu_pt_remove_chunk(self.ptr, cx, cz) }
    }

    fn clear_chunks(&mut self) {
        unsafe { ffi::cpu_pt_clear_chunks(self.ptr) }
    }

    fn memory(&mut self) -> Option<PtMemory> {
        Some(PtMemory {
            geometry_bytes: unsafe { ffi::cpu_pt_geometry_bytes(self.ptr) },
            free_bytes: free_memory()?,
        })
    }

    fn upload_entities(&mut self, entities: &EntityUpload<'_>) -> Result<()> {
        const SKIN_BYTES: usize = 64 * 64 * 4;
        let count = entities.vertices.len() as u32;
        ensure!(
            entities.indices.iter().all(|&i| i < count),
            "an entity index is out of range"
        );
        let skins = entities.skin_atlas_rgba.filter(|bytes| {
            entities.skin_count > 0 && bytes.len() >= entities.skin_count as usize * SKIN_BYTES
        });
        call(|err, err_len| unsafe {
            ffi::cpu_pt_upload_entities(
                self.ptr,
                entities.vertices.as_ptr().cast(),
                entities.vertices.len(),
                entities.indices.as_ptr(),
                entities.indices.len(),
                skins.map_or(std::ptr::null(), <[u8]>::as_ptr),
                skins.map_or(0, |_| entities.skin_count),
                err,
                err_len,
            )
        })
    }

    fn clear_entities(&mut self) {
        unsafe { ffi::cpu_pt_clear_entities(self.ptr) }
    }

    fn render_frame(
        &mut self,
        out_width: u32,
        out_height: u32,
        params: &PathTracerFrameParams,
        config: &PathTracerConfig,
        out_rgba16f: &mut [u16],
    ) -> Result<PathTracerStats> {
        let (width, height) = (out_width as usize, out_height as usize);
        let len = width * height;
        ensure!(len > 0, "the picture has no pixels");
        let do_readback = !out_rgba16f.is_empty();
        ensure!(
            !do_readback || out_rgba16f.len() >= len * 4,
            "output buffer too small"
        );
        let start = Instant::now();
        if self.traced.len() != len {
            self.traced = vec![[0.0; 4]; len];
            self.has_prev_frame = false;
        }
        let reset = config.reset_history || !self.has_prev_frame;
        if reset || !config.accumulate {
            self.accumulation.samples = 0;
        }
        let spp = config.spp.max(1);
        let frame = frame_fields(params, config, out_width, out_height, spp, reset)
            .with_samples(self.accumulation.samples);
        let variance = if self.accumulation.variance.len() == len {
            self.accumulation.variance.as_ptr()
        } else {
            std::ptr::null()
        };
        call(|err, err_len| unsafe {
            ffi::cpu_pt_begin(self.ptr, &frame, variance, err, err_len)
        })?;
        let built = Instant::now();

        let scene = Shared(self.ptr);
        self.traced
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| scene.render_row(y, row));
        let traced = Instant::now();

        let picture = if config.accumulate {
            self.accumulation.add(&self.traced, spp);
            &self.accumulation.pixels
        } else {
            &self.traced
        };
        if do_readback {
            post::finish(
                picture,
                width,
                params.bloom_threshold,
                params.bloom_intensity,
                &mut out_rgba16f[..len * 4],
            );
        }
        self.has_prev_frame = true;
        let ms = |from: Instant, to: Instant| (to - from).as_secs_f32() * 1000.0;
        Ok(PathTracerStats {
            ias_ms: ms(start, built),
            trace_ms: ms(built, traced),
            denoise_ms: 0.0,
            total_ms: ms(start, Instant::now()),
            render_width: out_width,
            render_height: out_height,
            out_width,
            out_height,
            vram_used_bytes: 0,
        })
    }
}

impl FrameFields {
    fn with_samples(self, accum_samples: u32) -> Self {
        Self {
            accum_samples,
            ..self
        }
    }
}

fn frame_fields(
    p: &PathTracerFrameParams,
    config: &PathTracerConfig,
    render_width: u32,
    render_height: u32,
    spp: u32,
    reset: bool,
) -> FrameFields {
    FrameFields {
        inv_view_proj: p.inv_view_proj,
        prev_view_proj: p.prev_view_proj,
        prev_inv_view_proj: p.prev_inv_view_proj,
        camera_pos: p.camera_pos,
        time_secs: p.time_secs,
        prev_camera_pos: p.prev_camera_pos,
        sun_intensity: p.sun_intensity,
        sun_dir: p.sun_dir,
        weather_rain: p.weather_rain,
        sun_color: p.sun_color,
        fog_density: p.fog_density,
        sky_zenith: p.sky_zenith,
        exposure_ev: p.exposure_ev,
        sky_horizon: p.sky_horizon,
        water_reflection: p.water_reflection,
        water_caustics: p.water_caustics,
        vanilla: u32::from(p.vanilla),
        cloud_coverage: p.cloud_coverage,
        cloud_density: p.cloud_density,
        caustics_strength: p.caustics_strength,
        volumetric_fog_steps: p.volumetric_fog_steps,
        god_rays: p.god_rays,
        dof_enabled: u32::from(p.dof_enabled),
        dof_f_stop: p.dof_f_stop,
        dof_focal_distance: p.dof_focal_distance,
        dof_aperture_blades: p.dof_aperture_blades,
        adaptive_sampling: u32::from(p.adaptive_sampling),
        adaptive_threshold: p.adaptive_threshold,
        motion_blur_shutter: p.motion_blur_shutter,
        accum_samples: 0,
        weather_kind: p.weather_kind,
        weather_intensity: p.weather_intensity,
        wetness: p.wetness,
        puddle_coverage: p.puddle_coverage,
        wave_height: p.wave_height,
        wave_choppiness: p.wave_choppiness,
        wave_speed: p.wave_speed,
        wind_strength: p.wind_strength,
        wind_direction_deg: p.wind_direction_deg,
        wind_gustiness: p.wind_gustiness,
        light_mix: p.light_mix,
        sky: p.sky,
        render_width,
        render_height,
        spp,
        max_bounces: config.max_bounces.max(1),
        frame_index: config.frame_index,
        reset_history: u32::from(reset),
    }
}

/// Memory that programs can still use without swapping.
#[cfg(windows)]
fn free_memory() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        /// Total and available: physical, page file, virtual. Then an unused value.
        sizes: [u64; 7],
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        ..Default::default()
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.sizes[1])
}

#[cfg(not(windows))]
fn free_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}
