//! Side-by-side 4K (3840x2160) benchmark comparing Stage's `wgpu` DX12 pipeline
//! against the optional NVIDIA OptiX + CUDA backend (`--features optix-cuda`).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result};
use glam::Vec3;
use stage_encode::{
    ConversionParams, ExportJobConfig, GpuReadbackRing, PixelOutputFormat, VideoExporter,
    probe_capabilities,
};
use stage_render::{
    HeadlessGpuContext, RenderFrameParams, StageRenderer, build_demo_citadel_chunks, ray_tracing,
};
use stage_types::{
    CameraPose, EncodeBackend, ExportSettings, HdrMode, LookPresetKind, LookSettings, RenderMode,
    ResolutionPreset, VideoCodec,
};

struct Args {
    width: u32,
    height: u32,
    frames: u32,
    out_dir: PathBuf,
}

fn parse_args() -> Args {
    let mut args = Args {
        width: 3840,
        height: 2160,
        frames: 60,
        out_dir: std::env::temp_dir().join("stage_nvidia_bench"),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--width" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    args.width = v;
                }
            }
            "--height" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    args.height = v;
                }
            }
            "--frames" => {
                if let Some(v) = it.next().and_then(|s| s.parse().ok()) {
                    args.frames = v;
                }
            }
            "--out-dir" => {
                if let Some(v) = it.next() {
                    args.out_dir = PathBuf::from(v);
                }
            }
            _ => {}
        }
    }
    args
}

struct BenchResult {
    label: &'static str,
    mode: &'static str,
    encoder: String,
    mean_render_ms: f64,
    p95_render_ms: f64,
    mean_readback_ms: f64,
    total_secs: f64,
    fps: f64,
    output_mb: f64,
}

fn p95(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() as f64) * 0.95).ceil() as usize;
    samples[idx.saturating_sub(1).min(samples.len() - 1)]
}

fn make_frame(f: u32, frames: u32, look: &LookSettings) -> RenderFrameParams {
    let t = f as f32 / frames.max(1) as f32;
    let angle = -0.5 + t * 0.8;
    let cam_pos = Vec3::new(
        angle.sin() * 76.0,
        92.0 + (t * std::f32::consts::PI).sin() * 4.0,
        angle.cos() * 76.0,
    );
    let dir = (Vec3::new(0.0, 78.0, 0.0) - cam_pos).normalize();
    let yaw_deg = dir.x.atan2(-dir.z).to_degrees();
    let pitch_deg = dir.y.clamp(-0.99, 0.99).asin().to_degrees();

    RenderFrameParams {
        camera: CameraPose {
            position: cam_pos,
            yaw_deg,
            pitch_deg,
            roll_deg: 0.0,
            fov_deg: 68.0,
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

fn run_wgpu_bench(
    label: &'static str,
    render_mode: RenderMode,
    args: &Args,
    report: &stage_encode::EncoderCapabilityReport,
) -> Result<(BenchResult, Option<Vec<u8>>)> {
    let ctx = HeadlessGpuContext::for_mode(render_mode)?;
    if render_mode == RenderMode::RayTracing && !ray_tracing::supported(ctx.device.features()) {
        anyhow::bail!(
            "Adapter {:?} does not support hardware ray queries",
            ctx.adapter_info
        );
    }

    let mut renderer = StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Rgba8Unorm);
    let chunks = build_demo_citadel_chunks();
    for chunk in chunks {
        renderer.upload_chunk(&ctx.device, chunk, Vec3::new(0.0, 90.0, 90.0));
    }

    let mut look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);
    look.renderer = render_mode;

    // Warmup frame (builds TLAS/BLAS for RayTracing).
    let warmup = make_frame(0, args.frames, &look);
    let _ =
        renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, args.width, args.height, &warmup);
    ctx.device.poll(wgpu::Maintain::Wait);

    // Measure first converted frame (NV12) for pixel-diff reference.
    let mut ring = GpuReadbackRing::new(
        &ctx.device,
        args.width,
        args.height,
        PixelOutputFormat::Nv12,
    )?;
    let conv_params = ConversionParams {
        hdr_mode: HdrMode::SdrRec709,
        tonemapper: look.tonemapper,
        peak_nits: look.peak_nits,
        sdr_white_nits: 203.0,
        contrast: look.contrast,
        vanilla: false,
    };
    let ref_hdr =
        renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, args.width, args.height, &warmup);
    let ref_rgba = ring.convert_and_read(&ctx.device, &ctx.queue, ref_hdr, conv_params)?;

    std::fs::create_dir_all(&args.out_dir)?;
    let out_path = args.out_dir.join(format!("{label}.mp4"));
    let _ = std::fs::remove_file(&out_path);

    let mut render_ms = Vec::with_capacity(args.frames as usize);
    let mut readback_ms = Vec::with_capacity(args.frames as usize);

    let use_ffmpeg = report.ffmpeg_found;
    let mut encoder_name = "none (no ffmpeg)".to_string();
    let total_t0 = Instant::now();

    if use_ffmpeg {
        let job = ExportJobConfig {
            settings: ExportSettings {
                resolution: ResolutionPreset::Custom,
                custom_width: args.width,
                custom_height: args.height,
                fps: 60,
                codec: VideoCodec::H264,
                backend: EncodeBackend::Auto,
                hdr_mode: HdrMode::SdrRec709,
                crf_or_cq: 20,
                bitrate_mbps: 45,
                audio_enabled: false,
                output_path: out_path.to_string_lossy().into_owned(),
                samples: 1,
                shutter_degrees: 0.0,
                depth_pass: false,
                mask_pass: false,
            },
            total_frames: args.frames as u64,
            peak_nits: look.peak_nits,
            tonemapper: look.tonemapper,
            contrast: look.contrast,
            vanilla: false,
            custom_ffmpeg_path: None,
            lut: None,
        };
        let mut exporter = VideoExporter::begin(
            (&ctx.device, &ctx.queue),
            &job,
            report,
            None,
            Arc::new(AtomicBool::new(false)),
        )
        .context("VideoExporter::begin")?;
        encoder_name = exporter
            .command_spec()
            .selected_encoder
            .ffmpeg_encoder
            .clone();

        for f in 0..args.frames {
            let frame = make_frame(f, args.frames, &look);
            let t0 = Instant::now();
            let hdr_tex = renderer.render_offscreen_hdr(
                &ctx.device,
                &ctx.queue,
                args.width,
                args.height,
                &frame,
            );
            ctx.device.poll(wgpu::Maintain::Wait);
            render_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            exporter.submit_hdr_frame(&ctx.device, &ctx.queue, hdr_tex, None)?;
            readback_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        exporter.finish(&ctx.device)?;
    } else {
        for f in 0..args.frames {
            let frame = make_frame(f, args.frames, &look);
            let t0 = Instant::now();
            let hdr_tex = renderer.render_offscreen_hdr(
                &ctx.device,
                &ctx.queue,
                args.width,
                args.height,
                &frame,
            );
            ctx.device.poll(wgpu::Maintain::Wait);
            render_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t1 = Instant::now();
            let _ = ring.convert_and_read(&ctx.device, &ctx.queue, hdr_tex, conv_params)?;
            readback_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let total_secs = total_t0.elapsed().as_secs_f64();
    let output_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);

    let mean_r = render_ms.iter().sum::<f64>() / render_ms.len().max(1) as f64;
    let p95_r = p95(&mut render_ms);
    let mean_rb = readback_ms.iter().sum::<f64>() / readback_ms.len().max(1) as f64;

    Ok((
        BenchResult {
            label,
            mode: match render_mode {
                RenderMode::Raster => "Raster",
                RenderMode::RayTracing => "RayTracing",
                RenderMode::PathTracing => "PathTracing",
            },
            encoder: encoder_name,
            mean_render_ms: mean_r,
            p95_render_ms: p95_r,
            mean_readback_ms: mean_rb,
            total_secs,
            fps: args.frames as f64 / total_secs.max(1e-6),
            output_mb,
        },
        Some(ref_rgba),
    ))
}

fn main() -> Result<()> {
    let args = parse_args();
    let report = probe_capabilities(None);
    println!("Stage Backend Benchmark");
    println!(
        "- Workload: {}x{}, {} frames, Demo Citadel",
        args.width, args.height, args.frames
    );
    println!(
        "- GPU: {:?} | FFmpeg: {} ({:?})",
        report.gpu_name, report.ffmpeg_path, report.ffmpeg_version
    );
    println!(
        "- optix-cuda feature compiled: {}",
        stage_nvidia::optix_cuda_enabled()
    );
    println!();

    let mut results = Vec::new();
    let (raster, _ref_rgba_opt) =
        run_wgpu_bench("wgpu_raster", RenderMode::Raster, &args, &report)?;
    results.push(raster);

    match run_wgpu_bench("wgpu_raytracing", RenderMode::RayTracing, &args, &report) {
        Ok((rt, _)) => results.push(rt),
        Err(err) => println!("Skipping wgpu_raytracing: {err}"),
    }

    #[cfg(feature = "optix-cuda")]
    {
        let mut nv = stage_nvidia::NvidiaContext::new(None)?;
        let chunks = build_demo_citadel_chunks();
        let mut gas_ms = 0.0;
        for c in &chunks {
            if !c.opaque.vertices.is_empty() && !c.opaque.indices.is_empty() {
                gas_ms += nv.upsert_chunk(c.cx, c.cz, &c.opaque.vertices, &c.opaque.indices)?;
            }
        }
        let ias_ms = nv.build_ias()?;

        // Read back one real 4K HDR Rgba16Float frame from wgpu for CUDA colorspace timing + pixel diff.
        let ctx = HeadlessGpuContext::for_mode(RenderMode::Raster)?;
        let mut renderer =
            StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Rgba8Unorm);
        for chunk in build_demo_citadel_chunks() {
            renderer.upload_chunk(&ctx.device, chunk, Vec3::new(0.0, 90.0, 90.0));
        }
        let look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);
        let frame = make_frame(0, args.frames, &look);
        let hdr_tex =
            renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, args.width, args.height, &frame);
        let hdr_bytes_len = (args.width as usize) * (args.height as usize) * 8;
        let readback_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_hdr_readback"),
            size: hdr_bytes_len as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            hdr_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(args.width * 8),
                    rows_per_image: Some(args.height),
                },
            },
            hdr_tex.size(),
        );
        ctx.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let hdr_u16: Vec<u16> = {
            let mapped = readback_buf.slice(..).get_mapped_range();
            bytemuck::cast_slice(&mapped).to_vec()
        };
        readback_buf.unmap();

        nv.configure_colorspace(args.width, args.height, PixelOutputFormat::Nv12)?;
        let conv_params = ConversionParams {
            hdr_mode: HdrMode::SdrRec709,
            tonemapper: look.tonemapper,
            peak_nits: look.peak_nits,
            sdr_white_nits: 203.0,
            contrast: look.contrast,
            vanilla: false,
        };
        let mut cuda_nv12 =
            vec![0u8; PixelOutputFormat::Nv12.frame_byte_len(args.width, args.height)];
        // Warmup CUDA colorspace kernel.
        let _ = nv.convert_rgba16f_host(
            &hdr_u16,
            args.width,
            args.height,
            PixelOutputFormat::Nv12,
            conv_params,
            &mut cuda_nv12,
        )?;
        let mut cs_times = Vec::with_capacity(args.frames as usize);
        for _ in 0..args.frames {
            let ms = nv.convert_rgba16f_host(
                &hdr_u16,
                args.width,
                args.height,
                PixelOutputFormat::Nv12,
                conv_params,
                &mut cuda_nv12,
            )?;
            cs_times.push(ms as f64);
        }
        let cs_mean = cs_times.iter().sum::<f64>() / cs_times.len().max(1) as f64;
        let cs_p95 = p95(&mut cs_times);

        let (mae, max_diff) = if let Some(ref_nv12) = &_ref_rgba_opt {
            let mut sum_err = 0u64;
            let mut max_e = 0u8;
            for (&a, &b) in ref_nv12.iter().zip(cuda_nv12.iter()) {
                let d = a.abs_diff(b);
                sum_err += d as u64;
                max_e = max_e.max(d);
            }
            (sum_err as f64 / ref_nv12.len().max(1) as f64, max_e)
        } else {
            (0.0, 0)
        };

        // Benchmark OptiX ray-lighting pass (half-res 1920x1080 rays for 4K frame).
        let vis_w = args.width.div_ceil(2);
        let vis_h = args.height.div_ceil(2);
        let depth_r32f = vec![0.45f32; (args.width as usize) * (args.height as usize)];
        let view_proj = stage_render::camera_projection(
            frame.camera.fov_deg,
            args.width as f32 / args.height as f32,
            frame.near_plane,
            frame.far_plane,
        ) * frame.camera.view_matrix();
        let inv_vp = view_proj.inverse();
        let sun = stage_render::compute_sun_direction(&look);
        let ray_params = stage_nvidia::ffi::StageNvRayFrameParams {
            inv_view_proj: inv_vp.to_cols_array(),
            camera_pos_time: [
                frame.camera.position.x,
                frame.camera.position.y,
                frame.camera.position.z,
                frame.time_secs,
            ],
            sun_dir_tod: [sun.x, sun.y, sun.z, look.time_of_day],
            lens_style: [0.0, 0.0, 0.0, 1.0],
            depth_width: args.width,
            depth_height: args.height,
            vis_width: vis_w,
            vis_height: vis_h,
        };
        let (optix_mean_ms, optix_p95_ms) =
            nv.bench_trace_lighting_depth_host(&depth_r32f, &ray_params, args.frames)?;

        println!(
            "OptiX + CUDA Native Kernel Results ({}x{}, {} iterations):",
            args.width, args.height, args.frames
        );
        println!(
            "- OptiX AS build: GAS={gas_ms:.2} ms ({} chunks), IAS={ias_ms:.2} ms",
            chunks.len()
        );
        println!(
            "- OptiX `trace_lighting` ({}x{} rays): mean={optix_mean_ms:.3} ms, p95={optix_p95_ms:.3} ms",
            vis_w, vis_h
        );
        println!("- CUDA `cs_hdr_to_nv12` kernel only: mean={cs_mean:.3} ms, p95={cs_p95:.3} ms");
        println!("- CUDA vs wgpu NV12 pixel-diff: MAE={mae:.4} / 255, max_delta={max_diff}");
        println!();
    }

    #[cfg(not(feature = "optix-cuda"))]
    {
        println!(
            "Note: Built without `--features optix-cuda`. Install CUDA Toolkit + OptiX SDK and rerun with:"
        );
        println!(
            "  cargo run --release -p stage-nvidia --features optix-cuda --bin bench_compare -- --width {} --height {} --frames {}",
            args.width, args.height, args.frames
        );
        println!();
    }

    println!(
        "| Benchmark | Mode | Encoder | Render mean (ms) | Render p95 (ms) | Colorspace+Readback+Pipe (ms) | Total (s) | FPS | Size (MB) |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|---:|");
    for r in &results {
        println!(
            "| {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
            r.label,
            r.mode,
            r.encoder,
            r.mean_render_ms,
            r.p95_render_ms,
            r.mean_readback_ms,
            r.total_secs,
            r.fps,
            r.output_mb
        );
    }

    Ok(())
}
