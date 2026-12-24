//! Side-by-side comparison of Stage's three rendering pipelines at 1080p & 4K:
//! 1. Raster (`wgpu` DX12)
//! 2. Hybrid RayTracing (`wgpu` DX12 + half-res ray-query shadow/AO)
//! 3. OptiX 9.1 Full Path Tracer (raw, AI-denoised temporal, and 2x AI-upscaled)
//!
//! Saves tonemapped PNG renders and prints a Markdown timing / FPS / VRAM table.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use glam::Vec3;
#[cfg(feature = "optix-cuda")]
use stage_render::{AtlasUpload, PathTracerBackend, PathTracerConfig};
use stage_render::{
    HeadlessGpuContext, RenderFrameParams, StageRenderer, build_demo_citadel_chunks,
};
use stage_types::{CameraPose, LookPresetKind, LookSettings, RenderMode};

struct Row {
    res: String,
    mode: String,
    render_res: String,
    trace_ms: f64,
    denoise_ms: f64,
    mean_ms: f64,
    p95_ms: f64,
    fps: f64,
    vram_mib: f64,
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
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
        let f_exp = (e + 127) as u32;
        return f32::from_bits((sign << 31) | (f_exp << 23) | (m << 13));
    } else if exp == 31 {
        return f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13));
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits((sign << 31) | (f_exp << 23) | (mant << 13))
}

/// Filmic ACES-like tonemap + sRGB encode for side-by-side PNG inspection.
fn tonemap_aces(x: f32) -> f32 {
    let v = x.max(0.0);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((v * (a * v + b)) / (v * (c * v + d) + e)).clamp(0.0, 1.0)
}

fn linear_to_srgb_u8(c: f32) -> u8 {
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn save_hdr_rgba16f_png(
    path: &Path,
    width: u32,
    height: u32,
    hdr_u16: &[u16],
    exposure_ev: f32,
) -> Result<()> {
    let gain = exposure_ev.exp2();
    let mut rgb = vec![0u8; (width * height * 3) as usize];
    for i in 0..(width * height) as usize {
        let r = f16_to_f32(hdr_u16[i * 4]) * gain;
        let g = f16_to_f32(hdr_u16[i * 4 + 1]) * gain;
        let b = f16_to_f32(hdr_u16[i * 4 + 2]) * gain;
        rgb[i * 3] = linear_to_srgb_u8(tonemap_aces(r));
        rgb[i * 3 + 1] = linear_to_srgb_u8(tonemap_aces(g));
        rgb[i * 3 + 2] = linear_to_srgb_u8(tonemap_aces(b));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(path, &rgb, width, height, image::ColorType::Rgb8)?;
    Ok(())
}

fn p95(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((v.len() as f64) * 0.95).ceil() as usize;
    v[idx.saturating_sub(1).min(v.len() - 1)]
}

fn make_frame(f: u32, frames: u32, look: &LookSettings) -> RenderFrameParams {
    let t = f as f32 / frames.max(1) as f32;
    let angle = -0.35 + t * 0.12; // slow cinematic orbit for fair temporal comparison
    let cam_pos = Vec3::new(
        angle.sin() * 68.0,
        88.0 + (t * std::f32::consts::PI).sin() * 1.5,
        angle.cos() * 68.0,
    );
    let dir = (Vec3::new(0.0, 74.0, 0.0) - cam_pos).normalize();
    let yaw_deg = dir.x.atan2(-dir.z).to_degrees();
    let pitch_deg = dir.y.clamp(-0.99, 0.99).asin().to_degrees();

    RenderFrameParams {
        camera: CameraPose {
            position: cam_pos,
            yaw_deg,
            pitch_deg,
            roll_deg: 0.0,
            fov_deg: 64.0,
        },
        orthographic_height: None,
        look: look.clone(),
        time_secs: t,
        render_distance_chunks: 24,
        entities: Vec::new(),
        gizmos: Vec::new(),
        show_gizmos: false,
        near_plane: 0.2,
        far_plane: 1024.0,
        ..Default::default()
    }
}

fn read_hdr_tex(
    ctx: &HeadlessGpuContext,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u16>> {
    let bytes_per_row = width * 8;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_compare_readback"),
        size: (bytes_per_row as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        tex.size(),
    );
    ctx.queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()??;
    let data = {
        let view = buf.slice(..).get_mapped_range();
        bytemuck::cast_slice(&view).to_vec()
    };
    buf.unmap();
    Ok(data)
}

fn run_wgpu(
    mode: RenderMode,
    label: &str,
    width: u32,
    height: u32,
    frames: u32,
    out_dir: &Path,
) -> Result<Row> {
    let ctx = HeadlessGpuContext::for_mode(mode)?;
    let mut renderer = StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Rgba8Unorm);
    for chunk in build_demo_citadel_chunks() {
        renderer.upload_chunk(&ctx.device, chunk, Vec3::new(0.0, 88.0, 68.0));
    }
    let mut look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);
    look.renderer = mode;

    // Warmup
    let warm = make_frame(0, frames, &look);
    let _ = renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, width, height, &warm);
    ctx.device.poll(wgpu::Maintain::Wait);

    let mut times = Vec::with_capacity(frames as usize);
    for f in 0..frames {
        let frame = make_frame(f, frames, &look);
        let t0 = Instant::now();
        let tex = renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, width, height, &frame);
        ctx.device.poll(wgpu::Maintain::Wait);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        if f + 1 == frames {
            let hdr = read_hdr_tex(&ctx, tex, width, height)?;
            let fname = format!("{label}_{width}x{height}.png");
            save_hdr_rgba16f_png(&out_dir.join(fname), width, height, &hdr, look.exposure_ev)?;
        }
    }
    let mean = times.iter().sum::<f64>() / times.len().max(1) as f64;
    Ok(Row {
        res: format!("{width}x{height}"),
        mode: label.to_string(),
        render_res: format!("{width}x{height}"),
        trace_ms: mean,
        denoise_ms: 0.0,
        mean_ms: mean,
        p95_ms: p95(times),
        fps: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
        vram_mib: 0.0,
    })
}

fn main() -> Result<()> {
    let mut frames = 16u32;
    let mut out_dir = PathBuf::from("captures/pt_compare");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--frames" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    frames = v;
                }
            }
            "--out-dir" => {
                if let Some(v) = it.next() {
                    out_dir = PathBuf::from(v);
                }
            }
            _ => {}
        }
    }

    std::fs::create_dir_all(&out_dir)?;
    let resolutions = [(1920u32, 1080u32), (3840u32, 2160u32)];
    let mut rows = Vec::new();

    for &(w, h) in &resolutions {
        println!("=== Resolution {w}x{h} ({frames} frames) ===");
        rows.push(run_wgpu(
            RenderMode::Raster,
            "raster",
            w,
            h,
            frames,
            &out_dir,
        )?);
        if let Ok(r) = run_wgpu(RenderMode::RayTracing, "hybrid_rt", w, h, frames, &out_dir) {
            rows.push(r);
        }

        #[cfg(feature = "optix-cuda")]
        {
            let ctx = HeadlessGpuContext::for_mode(RenderMode::Raster)?;
            let mut renderer =
                StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Rgba8Unorm);
            let mut pt = stage_nvidia::OptixPathTracer::new()?;
            let atlas = AtlasUpload::default_procedural();
            pt.upload_atlas(&atlas)?;
            for chunk in build_demo_citadel_chunks() {
                pt.upsert_chunk(&chunk)?;
            }
            pt.build_ias()?;
            renderer.set_path_tracer(Some(Box::new(pt)));

            let mut look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);
            look.renderer = RenderMode::PathTracing;
            let mut hdr_u16 = vec![0u16; (w * h * 4) as usize];

            let pt_configs: [(&str, u32, u32, bool, bool, bool); 3] = [
                ("pt_raw_4spp", 4, 4, false, false, false),
                ("pt_denoised_2spp", 2, 4, true, true, false),
                ("pt_upscale2x_2spp", 2, 4, true, true, true),
            ];
            for &(label, spp, bounces, denoise, temporal, upscale_2x) in &pt_configs {
                let mut cfg = PathTracerConfig {
                    spp,
                    max_bounces: bounces,
                    denoise,
                    temporal,
                    upscale_2x,
                    reset_history: true,
                    frame_index: 0,
                    accumulate: false,
                };
                // Warmup + history reset for clean timing
                let warm = make_frame(0, frames, &look);
                let _ = renderer.render_path_traced_rgba16f(w, h, &warm, &mut cfg, &mut hdr_u16)?;

                let mut totals = Vec::with_capacity(frames as usize);
                let mut trace_sum = 0.0;
                let mut den_sum = 0.0;
                let mut last_rw = w;
                let mut last_rh = h;
                let mut last_vram = 0u64;
                for f in 0..frames {
                    cfg.reset_history = f == 0;
                    let frame = make_frame(f, frames, &look);
                    let st = renderer.render_path_traced_rgba16f(
                        w,
                        h,
                        &frame,
                        &mut cfg,
                        &mut hdr_u16,
                    )?;
                    totals.push(st.total_ms as f64);
                    trace_sum += st.trace_ms as f64;
                    den_sum += st.denoise_ms as f64;
                    last_rw = st.render_width;
                    last_rh = st.render_height;
                    last_vram = st.vram_used_bytes;
                }
                let fname = format!("{label}_{w}x{h}.png");
                save_hdr_rgba16f_png(&out_dir.join(fname), w, h, &hdr_u16, look.exposure_ev)?;
                let mean = totals.iter().sum::<f64>() / totals.len().max(1) as f64;
                rows.push(Row {
                    res: format!("{w}x{h}"),
                    mode: label.to_string(),
                    render_res: format!("{last_rw}x{last_rh}"),
                    trace_ms: trace_sum / frames.max(1) as f64,
                    denoise_ms: den_sum / frames.max(1) as f64,
                    mean_ms: mean,
                    p95_ms: p95(totals),
                    fps: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
                    vram_mib: last_vram as f64 / (1024.0 * 1024.0),
                });
            }
        }
    }

    println!();
    println!(
        "| Resolution | Mode | Internal Res | Trace (ms) | Denoise (ms) | Total mean (ms) | p95 (ms) | FPS | VRAM (MiB) |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|---:|");
    for r in &rows {
        println!(
            "| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.0} |",
            r.res,
            r.mode,
            r.render_res,
            r.trace_ms,
            r.denoise_ms,
            r.mean_ms,
            r.p95_ms,
            r.fps,
            r.vram_mib
        );
    }
    println!("\nSaved comparison PNGs to {}", out_dir.display());
    Ok(())
}
