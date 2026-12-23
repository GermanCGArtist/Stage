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
        },
        peak_nits: params.peak_nits,
        sdr_white_nits: params.sdr_white_nits,
        contrast: params.contrast,
        vanilla: u32::from(params.vanilla),
    }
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
        let ptx = std::fs::read(env!("STAGE_OPTIX_PTX"))?;
        let mut err = [0u8; 512];
        let luid_ptr = adapter_luid.as_ref().map_or(std::ptr::null(), |l| l.as_ptr());
        let ptr = unsafe {
            ffi::nv_context_create(luid_ptr, ptx.as_ptr(), ptx.len(), err.as_mut_ptr(), err.len())
        };
        anyhow::ensure!(!ptr.is_null(), "nv_context_create failed: {}", err_str(&err));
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
        anyhow::ensure!(rc == 0, "nv_ray_scene_upsert_chunk failed: {}", err_str(&err));
        Ok(ms)
    }

    pub fn build_ias(&mut self) -> Result<f64> {
        let mut ms = 0.0;
        let mut err = [0u8; 512];
        let rc = unsafe { ffi::nv_ray_scene_build_ias(self.ptr, &mut ms, err.as_mut_ptr(), err.len()) };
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
        if !self.ptr.is_null() {
            unsafe { ffi::nv_context_destroy(self.ptr) };
        }
    }
}

/// Returns whether this build was compiled with the `optix-cuda` backend enabled.
pub const fn optix_cuda_enabled() -> bool {
    cfg!(feature = "optix-cuda")
}
