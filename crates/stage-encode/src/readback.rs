//! GPU colorspace conversion compute pipeline (`colorspace.wgsl`) + double-buffered
//! async `wgpu` staging readback ring, plus CPU colorspace reference math.

use std::sync::mpsc;

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use stage_types::{HdrMode, Lut, OverlayPicture, TonemapperKind};
use wgpu::util::DeviceExt;

const COLORSPACE_WGSL: &str = include_str!("colorspace.wgsl");

/// Raw pixel layout produced by `colorspace.wgsl` and piped straight into FFmpeg stdin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelOutputFormat {
    /// 8-bit sRGB RGBA (`rgba`, 4 bytes/px).
    Rgba8Sdr,
    /// Semi-planar 8-bit 4:2:0 BT.709 (`nv12`, 1.5 bytes/px) — fast SDR export path.
    Nv12,
    /// Planar 10-bit 4:2:0 little-endian (`yuv420p10le`, 3 bytes/px effective).
    Yuv420P10Le,
    /// Semi-planar 10-bit 4:2:0 (`p010le`, MSBs in bits 6..15, 3 bytes/px effective).
    P010Le,
    /// 16-bit per channel RGBA (`rgba64le`, 8 bytes/px) for ProRes 4444.
    Rgba64Le,
}

impl PixelOutputFormat {
    pub const fn ffmpeg_pix_fmt(self) -> &'static str {
        match self {
            Self::Rgba8Sdr => "rgba",
            Self::Nv12 => "nv12",
            Self::Yuv420P10Le => "yuv420p10le",
            Self::P010Le => "p010le",
            Self::Rgba64Le => "rgba64le",
        }
    }

    /// Exact byte size of one converted frame at `(width, height)`.
    pub fn frame_byte_len(self, width: u32, height: u32) -> usize {
        let w = width as usize;
        let h = height as usize;
        match self {
            Self::Rgba8Sdr => w * h * 4,
            Self::Nv12 => (w * h * 3) / 2,
            Self::Yuv420P10Le | Self::P010Le => w * h * 3, // Y: 2*w*h + UV: w*h
            Self::Rgba64Le => w * h * 8,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ColorspaceUniforms {
    width: u32,
    height: u32,
    hdr_mode: u32,
    tonemapper_id: u32,
    peak_nits: f32,
    sdr_white_nits: f32,
    contrast: f32,
    vanilla: u32,
    overlay: [u32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct ConversionParams {
    pub hdr_mode: HdrMode,
    pub tonemapper: TonemapperKind,
    pub peak_nits: f32,
    pub sdr_white_nits: f32,
    pub contrast: f32,
    pub vanilla: bool,
}

impl Default for ConversionParams {
    fn default() -> Self {
        Self {
            hdr_mode: HdrMode::SdrRec709,
            tonemapper: TonemapperKind::AgxPunchy,
            peak_nits: 1000.0,
            sdr_white_nits: 203.0,
            contrast: 1.05,
            vanilla: false,
        }
    }
}

fn overlay_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stage_encode_overlay"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn lut_texture(device: &wgpu::Device, size: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stage_encode_lut"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Fills a corner of the texture.
fn write_texture(queue: &wgpu::Queue, texture: &wgpu::Texture, bytes: &[u8], size: [u32; 3]) {
    let [width, height, depth_or_array_layers] = size;
    let row = bytes.len() as u32 / height / depth_or_array_layers;
    queue.write_texture(
        texture.as_image_copy(),
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers,
        },
    );
}

/// Double-buffered async `wgpu` GPU-to-CPU conversion and staging readback ring.
pub struct GpuReadbackRing {
    width: u32,
    height: u32,
    format: PixelOutputFormat,
    frame_bytes: usize,

    uniform_buf: wgpu::Buffer,
    gpu_out_buf: wgpu::Buffer,
    staging: [wgpu::Buffer; 2],
    in_flight: [bool; 2],
    next_slot: usize,

    bgl: wgpu::BindGroupLayout,
    cached_bg: Option<(wgpu::Texture, wgpu::BindGroup)>,
    overlay: wgpu::Texture,
    overlay_area: [u32; 4],
    lut: wgpu::Texture,
    lut_sampler: wgpu::Sampler,
    pipeline_rgba8: wgpu::ComputePipeline,
    pipeline_nv12: wgpu::ComputePipeline,
    pipeline_yuv420p10: wgpu::ComputePipeline,
    pipeline_p010: wgpu::ComputePipeline,
    pipeline_rgba64: wgpu::ComputePipeline,
}

impl GpuReadbackRing {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: PixelOutputFormat,
    ) -> Result<Self> {
        ensure!(width >= 4 && height >= 2, "Dimensions must be at least 4x2");
        if matches!(
            format,
            PixelOutputFormat::Yuv420P10Le | PixelOutputFormat::Nv12
        ) {
            ensure!(
                width.is_multiple_of(4) && height.is_multiple_of(2),
                "{format:?} requires width % 4 == 0 and height % 2 == 0 (got {width}x{height})"
            );
        } else if matches!(format, PixelOutputFormat::P010Le) {
            ensure!(
                width.is_multiple_of(2) && height.is_multiple_of(2),
                "P010LE requires even width and height (got {width}x{height})"
            );
        }

        let frame_bytes = format.frame_byte_len(width, height);
        let buf_size = (frame_bytes as u64).max(16);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stage_encode_cs_uniform"),
            contents: bytemuck::bytes_of(&ColorspaceUniforms {
                width,
                height,
                hdr_mode: 0,
                tonemapper_id: 0,
                peak_nits: 1000.0,
                sdr_white_nits: 203.0,
                contrast: 1.0,
                vanilla: 0,
                overlay: [0; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let gpu_out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage_encode_cs_out"),
            size: buf_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let make_staging = |idx: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("stage_encode_staging_{idx}")),
                size: buf_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let staging = [make_staging(0), make_staging(1)];

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage_encode_cs_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage_encode_colorspace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{COLORSPACE_WGSL}", stage_types::TONEMAP_WGSL).into(),
            ),
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage_encode_cs_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let make_cp = |label: &str, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Ok(Self {
            width,
            height,
            format,
            frame_bytes,
            uniform_buf,
            gpu_out_buf,
            staging,
            in_flight: [false, false],
            next_slot: 0,
            bgl,
            cached_bg: None,
            overlay: overlay_texture(device, 1, 1),
            overlay_area: [0; 4],
            lut: lut_texture(device, 1),
            lut_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("stage_encode_lut_sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            pipeline_rgba8: make_cp("stage_cs_rgba8", "cs_hdr_to_rgba8"),
            pipeline_nv12: make_cp("stage_cs_nv12", "cs_hdr_to_nv12"),
            pipeline_yuv420p10: make_cp("stage_cs_yuv420p10", "cs_hdr_to_yuv420p10"),
            pipeline_p010: make_cp("stage_cs_p010", "cs_hdr_to_p010"),
            pipeline_rgba64: make_cp("stage_cs_rgba64", "cs_hdr_to_rgba64"),
        })
    }

    pub fn format(&self) -> PixelOutputFormat {
        self.format
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Text over the frames that are enqueued from now on.
    pub fn set_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: Option<&OverlayPicture>,
    ) {
        let Some(overlay) = overlay.filter(|overlay| overlay.width > 0 && overlay.height > 0)
        else {
            self.overlay_area = [0; 4];
            return;
        };
        let (width, height) = (overlay.width, overlay.height);
        self.overlay_area = [overlay.x, overlay.y, width, height];
        if self.overlay.width() < width || self.overlay.height() < height {
            // Text that moves changes its size often, so the texture only ever grows.
            self.overlay = overlay_texture(
                device,
                width.max(self.overlay.width()),
                height.max(self.overlay.height()),
            );
            self.cached_bg = None;
        }
        write_texture(queue, &self.overlay, &overlay.rgba, [width, height, 1]);
    }

    /// The color table for SDR frames that are enqueued from now on.
    pub fn set_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lut: Option<&Lut>) {
        self.lut = lut_texture(device, lut.map_or(1, Lut::size) as u32);
        self.cached_bg = None;
        if let Some(lut) = lut {
            let size = lut.size() as u32;
            let texels = lut.texels();
            write_texture(queue, &self.lut, bytemuck::cast_slice(&texels), [size; 3]);
        }
    }

    /// Dispatches the colorspace compute pass on `hdr_texture` (`Rgba16Float`) and copies into
    /// the next staging buffer slot in the double-buffered ring. Returns the slot index (`0` or `1`).
    pub fn enqueue_convert(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_texture: &wgpu::Texture,
        params: ConversionParams,
    ) -> usize {
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % 2;

        let hdr_mode_u = match params.hdr_mode {
            HdrMode::SdrRec709 => 0,
            HdrMode::Hdr10Pq => 1,
            HdrMode::Hlg => 2,
        };
        let tm_u = match params.tonemapper {
            TonemapperKind::AgxPunchy => 0,
            TonemapperKind::AcesFilmic => 1,
            TonemapperKind::KhronosPbrNeutral => 2,
            TonemapperKind::ReinhardExtended => 3,
            TonemapperKind::AgX => 4,
        };

        let uni = ColorspaceUniforms {
            width: self.width,
            height: self.height,
            hdr_mode: hdr_mode_u,
            tonemapper_id: tm_u,
            peak_nits: params.peak_nits,
            sdr_white_nits: params.sdr_white_nits,
            contrast: params.contrast,
            vanilla: u32::from(params.vanilla),
            overlay: self.overlay_area,
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));

        let bg = if let Some((ref cached_tex, ref bg)) = self.cached_bg
            && cached_tex == hdr_texture
        {
            bg
        } else {
            let view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let overlay = self.overlay.create_view(&Default::default());
            let lut = self.lut.create_view(&Default::default());
            let new_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stage_encode_cs_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.gpu_out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&overlay),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&lut),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.lut_sampler),
                    },
                ],
            });
            self.cached_bg = Some((hdr_texture.clone(), new_bg));
            &self.cached_bg.as_ref().unwrap().1
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stage_encode_cs_enc"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stage_encode_colorspace_pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, bg, &[]);
            match self.format {
                PixelOutputFormat::Rgba8Sdr => {
                    cpass.set_pipeline(&self.pipeline_rgba8);
                    cpass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
                }
                PixelOutputFormat::Nv12 => {
                    cpass.set_pipeline(&self.pipeline_nv12);
                    let blocks_x = self.width / 4;
                    let blocks_y = self.height / 2;
                    cpass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
                }
                PixelOutputFormat::Yuv420P10Le => {
                    cpass.set_pipeline(&self.pipeline_yuv420p10);
                    let blocks_x = self.width / 4;
                    let blocks_y = self.height / 2;
                    cpass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
                }
                PixelOutputFormat::P010Le => {
                    cpass.set_pipeline(&self.pipeline_p010);
                    let blocks_x = self.width / 2;
                    let blocks_y = self.height / 2;
                    cpass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
                }
                PixelOutputFormat::Rgba64Le => {
                    cpass.set_pipeline(&self.pipeline_rgba64);
                    cpass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
                }
            }
        }

        encoder.copy_buffer_to_buffer(
            &self.gpu_out_buf,
            0,
            &self.staging[slot],
            0,
            self.frame_bytes as u64,
        );
        queue.submit(Some(encoder.finish()));
        self.in_flight[slot] = true;
        slot
    }

    /// Maps a previously enqueued slot and passes its byte slice directly to `f`, avoiding an
    /// extra full-frame CPU copy before writing to FFmpeg stdin.
    pub fn read_slot_with<R>(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        ensure!(
            slot < 2 && self.in_flight[slot],
            "Staging slot {slot} is not in flight"
        );
        let slice = self.staging[slot].slice(0..self.frame_bytes as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("GPU readback channel dropped")?
            .context("Failed to map staging readback buffer")?;

        let result = {
            let view = slice.get_mapped_range();
            f(&view)
        };
        self.staging[slot].unmap();
        self.in_flight[slot] = false;
        Ok(result)
    }

    /// Reads back a previously enqueued slot into `dst`, blocking until the GPU copy finishes.
    pub fn read_slot_into(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        self.read_slot_with(device, slot, |view| {
            dst.clear();
            dst.extend_from_slice(view);
        })
    }

    /// Convenience single-frame synchronous convert + readback into `Vec<u8>`.
    pub fn convert_and_read(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_texture: &wgpu::Texture,
        params: ConversionParams,
    ) -> Result<Vec<u8>> {
        let slot = self.enqueue_convert(device, queue, hdr_texture, params);
        let mut out = Vec::with_capacity(self.frame_bytes);
        self.read_slot_into(device, slot, &mut out)?;
        Ok(out)
    }
}

// ============================================================================
// Pure Rust CPU Reference Colorspace Math (matching `colorspace.wgsl` 1:1)
// ============================================================================

/// Exact ITU-R BT.709 linear RGB to BT.2020 linear RGB gamut matrix.
pub fn rec709_to_rec2020(rgb: [f32; 3]) -> [f32; 3] {
    [
        (0.6274039 * rgb[0] + 0.329_283 * rgb[1] + 0.0433131 * rgb[2]).max(0.0),
        (0.0690973 * rgb[0] + 0.9195404 * rgb[1] + 0.0113623 * rgb[2]).max(0.0),
        (0.0163914 * rgb[0] + 0.0880133 * rgb[1] + 0.8955953 * rgb[2]).max(0.0),
    ]
}

/// SMPTE ST.2084 PQ OETF (`linear_norm` in `[0, 1]` where `1.0 == 10,000 nits`).
pub fn pq_oetf(linear_norm: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 32.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 128.0;
    const C3: f64 = 2392.0 / 128.0;
    let y = linear_norm.clamp(0.0, 1.0);
    let ym1 = y.powf(M1);
    ((C1 + C2 * ym1) / (1.0 + C3 * ym1)).powf(M2)
}

/// Inverse SMPTE ST.2084 PQ EOTF (`signal` in `[0, 1]` -> linear normalized to 10,000 nits).
pub fn pq_eotf(signal: f64) -> f64 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 32.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 128.0;
    const C3: f64 = 2392.0 / 128.0;
    let e = signal.clamp(0.0, 1.0);
    let ep = e.powf(1.0 / M2);
    let num = (ep - C1).max(0.0);
    let den = (C2 - C3 * ep).max(1e-12);
    (num / den).powf(1.0 / M1)
}

/// ARIB STD-B67 / ITU-R BT.2100 HLG OETF (`e` in `[0, 1]`).
pub fn hlg_oetf(e: f64) -> f64 {
    const A: f64 = 0.17883277;
    const B: f64 = 0.28466892;
    const C: f64 = 0.55991073;
    let e = e.clamp(0.0, 1.0);
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        A * (12.0 * e - B).ln() + C
    }
}

/// BT.2020 NCL RGB' `[0,1]` -> limited-range 10-bit `(Y, Cb, Cr)` (`64..=940`, `64..=960`).
pub fn rgb_to_ycbcr_bt2020_10bit(rgb: [f32; 3]) -> (u16, u16, u16) {
    let kr = 0.2627_f64;
    let kb = 0.0593_f64;
    let kg = 1.0 - kr - kb;
    let y = kr * rgb[0] as f64 + kg * rgb[1] as f64 + kb * rgb[2] as f64;
    let cb = (rgb[2] as f64 - y) / (2.0 * (1.0 - kb));
    let cr = (rgb[0] as f64 - y) / (2.0 * (1.0 - kr));
    let y10 = (64.0 + y * 876.0).round().clamp(64.0, 940.0) as u16;
    let cb10 = (512.0 + cb * 896.0).round().clamp(64.0, 960.0) as u16;
    let cr10 = (512.0 + cr * 896.0).round().clamp(64.0, 960.0) as u16;
    (y10, cb10, cr10)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: u32 = 16;

    /// Converts an evenly colored picture and returns its pixels as 8-bit RGBA.
    fn convert(
        gpu: &stage_render::HeadlessGpuContext,
        overlay: Option<&OverlayPicture>,
        lut: Option<&Lut>,
    ) -> Vec<u8> {
        let (device, queue) = (&gpu.device, &gpu.queue);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_input"),
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let gray = [0.2, 0.2, 0.2, 1.0].map(stage_types::lut::f32_to_half);
        let pixels = vec![gray; (SIZE * SIZE) as usize];
        write_texture(
            queue,
            &texture,
            bytemuck::cast_slice(&pixels),
            [SIZE, SIZE, 1],
        );
        let format = PixelOutputFormat::Rgba8Sdr;
        let mut ring = GpuReadbackRing::new(device, SIZE, SIZE, format).unwrap();
        ring.set_overlay(device, queue, overlay);
        ring.set_lut(device, queue, lut);
        ring.convert_and_read(device, queue, &texture, ConversionParams::default())
            .unwrap()
    }

    #[test]
    fn text_and_color_tables_change_the_exported_picture() {
        let Ok(gpu) = stage_render::HeadlessGpuContext::new() else {
            eprintln!("Skipped: no graphics adapter");
            return;
        };
        let at = |pixels: &[u8], x: u32, y: u32| {
            let start = ((y * SIZE + x) * 4) as usize;
            [pixels[start], pixels[start + 1], pixels[start + 2]].map(i32::from)
        };
        let plain = convert(&gpu, None, None);
        let gray = at(&plain, 5, 5)[0];
        assert!((40..220).contains(&gray), "{gray}");

        // Two pixels at 4, 6: solid red and half transparent green.
        let overlay = OverlayPicture {
            x: 4,
            y: 6,
            width: 2,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 128, 0, 128],
        };
        let text = convert(&gpu, Some(&overlay), None);
        assert_eq!(at(&text, 4, 6), [255, 0, 0]);
        let half = at(&text, 5, 6);
        assert!((half[0] - gray / 2).abs() <= 2, "{half:?} over {gray}");
        assert!(
            (half[1] - gray / 2 - 128).abs() <= 2,
            "{half:?} over {gray}"
        );
        for (x, y) in [(3, 6), (6, 6), (4, 5), (4, 7)] {
            assert_eq!(at(&text, x, y), at(&plain, x, y));
        }

        // A table that swaps dark and bright. It leaves text alone.
        let mut table = String::from("LUT_3D_SIZE 2\n");
        for index in 0..8 {
            let [r, g, b] = [index & 1, index >> 1 & 1, index >> 2].map(|on| 1 - on);
            table += &format!("{r} {g} {b}\n");
        }
        let lut = Lut::parse(&table).unwrap();
        let swapped = convert(&gpu, Some(&overlay), Some(&lut));
        assert!((at(&swapped, 0, 0)[0] - (255 - gray)).abs() <= 2);
        assert_eq!(at(&swapped, 4, 6), [255, 0, 0]);
    }
}
