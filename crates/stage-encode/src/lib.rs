//! Stage GPU colorspace conversion, hardware/software FFmpeg probing, and video exporter.

pub mod exr;
pub mod ffmpeg;
pub mod probe;
pub mod readback;
pub mod sequence;

pub use ffmpeg::{
    ExportJobConfig, ExportProgress, ExportStatus, FfmpegCommandSpec, FfmpegSession, VideoExporter,
    align_dimensions, build_ffmpeg_command, normalize_output_path, select_input_pixel_format,
};
pub use probe::{
    CodecCapability, EncoderCapabilityReport, ResolvedBackend, SelectedEncoder,
    discover_ffmpeg_candidates, nvidia_gpu_supports_av1_nvenc, parse_ffmpeg_version,
    parse_ffmpeg_video_encoders, probe_capabilities, probe_capabilities_with_cache, select_encoder,
};
pub use readback::{
    ConversionParams, GpuReadbackRing, PixelOutputFormat, hlg_oetf, pq_eotf, pq_oetf,
    rec709_to_rec2020, rgb_to_ycbcr_bt2020_10bit,
};
pub use sequence::{FramePasses, SequenceExporter};

fn background_command(program: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
    let command = std::process::Command::new(program);
    #[cfg(target_os = "windows")]
    let command = {
        use std::os::windows::process::CommandExt;

        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut command = command;
        command.creation_flags(CREATE_NO_WINDOW);
        command
    };
    command
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use crossbeam_channel::unbounded;
    use glam::Vec3;
    use stage_types::{
        CameraPose, EncodeBackend, ExportSettings, HdrMode, LookPresetKind, LookSettings,
        ResolutionPreset, TonemapperKind, VideoCodec,
    };

    use super::*;

    #[test]
    fn colorspace_pq_hlg_and_rec2020_math_accuracy() {
        let w2020 = rec709_to_rec2020([1.0, 1.0, 1.0]);
        assert!((w2020[0] - 1.0).abs() < 1e-4);
        assert!((w2020[1] - 1.0).abs() < 1e-4);
        assert!((w2020[2] - 1.0).abs() < 1e-4);

        for &l in &[0.0, 0.001, 0.01, 0.0203, 0.1, 0.4, 1.0] {
            let sig = pq_oetf(l);
            let back = pq_eotf(sig);
            assert!(
                (back - l).abs() < 1e-6,
                "PQ roundtrip failed for {l}: sig={sig}, back={back}"
            );
        }
        assert!((pq_oetf(0.01) - 0.508078).abs() < 0.001);
        assert!((pq_oetf(0.10) - 0.751827).abs() < 0.001);

        assert!((hlg_oetf(0.0) - 0.0).abs() < 1e-6);
        assert!((hlg_oetf(1.0 / 12.0) - 0.5).abs() < 1e-4);
        assert!((hlg_oetf(1.0) - 1.0).abs() < 1e-3);

        assert_eq!(rgb_to_ycbcr_bt2020_10bit([0.0, 0.0, 0.0]), (64, 512, 512));
        assert_eq!(rgb_to_ycbcr_bt2020_10bit([1.0, 1.0, 1.0]), (940, 512, 512));
    }

    #[test]
    fn ffmpeg_version_encoder_parsing_and_prores_command_builder() {
        let (v, maj, min) =
            parse_ffmpeg_version("ffmpeg version 7.1.1-essentials Copyright (c) 2000-2024");
        assert_eq!(v.as_deref(), Some("7.1.1-essentials"));
        assert_eq!((maj, min), (7, 1));

        let (_, gmaj, gmin) =
            parse_ffmpeg_version("ffmpeg version N-112974-gd324415563 Copyright (c) 2000-2023");
        assert_eq!((gmaj, gmin), (6, 1));

        let sample_enc = "\
Encoders:
 V..... = Video
 ------
 V..... libx264              libx264 H.264 / AVC
 V..... libx265              libx265 H.265 / HEVC
 V..... hevc_nvenc           NVIDIA NVENC hevc encoder
 V..... prores_ks            Apple ProRes
 V..... libsvtav1            SVT-AV1
 A..... aac                  AAC
";
        let encs = parse_ffmpeg_video_encoders(sample_enc);
        assert!(encs.contains(&"hevc_nvenc".to_string()));
        assert!(encs.contains(&"prores_ks".to_string()));
        assert!(!encs.contains(&"aac".to_string()));

        assert!(!nvidia_gpu_supports_av1_nvenc("NVIDIA GeForce RTX 3060"));
        assert!(nvidia_gpu_supports_av1_nvenc("NVIDIA GeForce RTX 4090"));

        let report = EncoderCapabilityReport {
            platform: "windows".into(),
            gpu_name: Some("NVIDIA GeForce RTX 3060".into()),
            gpu_vram_mb: Some(12288),
            has_nvidia_gpu: true,
            has_nvenc_av1_hw: false,
            ffmpeg_path: "ffmpeg".into(),
            ffmpeg_found: true,
            ffmpeg_version: Some("7.1.1".into()),
            ffmpeg_major: 7,
            ffmpeg_minor: 1,
            ffmpeg_gte_7: true,
            available_encoders: encs,
            codecs: vec![
                CodecCapability {
                    codec: VideoCodec::Hevc,
                    best_backend: ResolvedBackend::Nvenc,
                    best_encoder: Some("hevc_nvenc".into()),
                    hw_encoder: Some("hevc_nvenc".into()),
                    sw_encoder: Some("libx265".into()),
                    hdr10_supported: true,
                    note: "HW NVENC READY".into(),
                },
                CodecCapability {
                    codec: VideoCodec::ProRes422,
                    best_backend: ResolvedBackend::Software,
                    best_encoder: Some("prores_ks".into()),
                    hw_encoder: None,
                    sw_encoder: Some("prores_ks".into()),
                    hdr10_supported: true,
                    note: "ProRes 422 HQ".into(),
                },
            ],
        };

        let job = ExportJobConfig {
            settings: ExportSettings {
                resolution: ResolutionPreset::Uhd4k,
                custom_width: 3840,
                custom_height: 2160,
                fps: 60,
                codec: VideoCodec::Hevc,
                backend: EncodeBackend::Auto,
                hdr_mode: HdrMode::Hdr10Pq,
                crf_or_cq: 18,
                bitrate_mbps: 65,
                audio_enabled: false,
                output_path: "out_hdr10.mp4".into(),
                samples: 1,
                shutter_degrees: 0.0,
                depth_pass: false,
                mask_pass: false,
            },
            total_frames: 300,
            peak_nits: 1000.0,
            tonemapper: TonemapperKind::AgxPunchy,
            contrast: 1.08,
            vanilla: false,
            custom_ffmpeg_path: None,
            lut: None,
        };

        let spec = build_ffmpeg_command(&job, &report).expect("build cmd");
        assert_eq!(spec.selected_encoder.ffmpeg_encoder, "hevc_nvenc");
        assert_eq!(spec.input_pixel_format, PixelOutputFormat::P010Le);
        assert!(spec.args.contains(&"smpte2084".to_string()));
        assert!(spec.args.contains(&"bt2020".to_string()));
        assert!(spec.args.contains(&"main10".to_string()));
        assert!(spec.args.contains(&"+faststart".to_string()));

        // The GPU already converts HDR10 to YUV.
        assert!(!spec.args.contains(&"-vf".to_string()));

        let converts = |spec: &FfmpegCommandSpec, matrix: &str| {
            let filter = format!("scale=out_color_matrix={matrix}:out_range=tv");
            spec.args
                .windows(2)
                .any(|w| w[0] == "-vf" && w[1] == filter)
        };
        let mut sdr_job = job.clone();
        sdr_job.settings.hdr_mode = HdrMode::SdrRec709;
        let sdr_spec = build_ffmpeg_command(&sdr_job, &report).expect("build SDR");
        assert_eq!(sdr_spec.input_pixel_format, PixelOutputFormat::Nv12);
        assert!(!sdr_spec.args.contains(&"-vf".to_string()));

        // ProRes 422 HQ enforces -f mov, .mov extension, and omits -movflags +faststart
        let mut prores_job = job;
        prores_job.settings.codec = VideoCodec::ProRes422;
        prores_job.settings.output_path = "master_out.mp4".into();
        let prores_spec = build_ffmpeg_command(&prores_job, &report).expect("build prores");
        assert_eq!(prores_spec.input_pixel_format, PixelOutputFormat::Rgba64Le);
        assert!(converts(&prores_spec, "bt2020"));
        assert!(prores_spec.resolved_output_path.ends_with(".mov"));
        assert!(prores_spec.args.windows(2).any(|w| w == ["-f", "mov"]));
        assert!(!prores_spec.args.contains(&"+faststart".to_string()));
    }

    #[test]
    fn p010le_pixel_format_selection_for_hw_hdr() {
        assert_eq!(
            select_input_pixel_format(VideoCodec::Hevc, HdrMode::Hdr10Pq, ResolvedBackend::Nvenc),
            PixelOutputFormat::P010Le
        );
        assert_eq!(
            select_input_pixel_format(
                VideoCodec::Hevc,
                HdrMode::Hlg,
                ResolvedBackend::VideoToolbox
            ),
            PixelOutputFormat::P010Le
        );
        assert_eq!(
            select_input_pixel_format(VideoCodec::Av1, HdrMode::Hdr10Pq, ResolvedBackend::Nvenc),
            PixelOutputFormat::P010Le
        );
        assert_eq!(
            select_input_pixel_format(
                VideoCodec::Hevc,
                HdrMode::Hdr10Pq,
                ResolvedBackend::Software
            ),
            PixelOutputFormat::Yuv420P10Le
        );
        assert_eq!(
            select_input_pixel_format(VideoCodec::H264, HdrMode::SdrRec709, ResolvedBackend::Nvenc),
            PixelOutputFormat::Nv12
        );
        assert_eq!(
            select_input_pixel_format(
                VideoCodec::ProRes422,
                HdrMode::Hdr10Pq,
                ResolvedBackend::VideoToolbox
            ),
            PixelOutputFormat::Rgba64Le
        );
    }

    #[test]
    fn ffmpeg_probe_disk_cache_persists_and_reuses_entry() {
        let cache_file = std::env::temp_dir().join(format!(
            "stage_probe_cache_test_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&cache_file);

        let first = probe_capabilities_with_cache(None, Some(&cache_file));
        if first.ffmpeg_found {
            // Second call with the same cache path must succeed and match the first probe.
            let second = probe_capabilities_with_cache(None, Some(&cache_file));
            assert_eq!(second.ffmpeg_path, first.ffmpeg_path);
            assert_eq!(second.ffmpeg_version, first.ffmpeg_version);
            assert_eq!(second.available_encoders, first.available_encoders);
            if std::path::Path::new(&first.ffmpeg_path).is_file() {
                assert!(
                    cache_file.is_file(),
                    "expected probe cache file to be written for {}",
                    first.ffmpeg_path
                );
            }
        }
        let _ = std::fs::remove_file(&cache_file);
    }

    #[test]
    fn offscreen_nvenc_prores_mov_and_live_preview_smoke_tests() {
        let report = probe_capabilities(None);
        if !report.ffmpeg_found {
            eprintln!("Skipping encode smoke tests: ffmpeg not found");
            return;
        }
        eprintln!(
            "[probe] ffmpeg={} ver={:?} gpu={:?}",
            report.ffmpeg_path, report.ffmpeg_version, report.gpu_name
        );

        let Ok(ctx) = stage_render::HeadlessGpuContext::new() else {
            eprintln!("Skipping encode smoke tests: no wgpu adapter available");
            return;
        };

        let mut renderer = stage_render::StageRenderer::new(
            &ctx.device,
            &ctx.queue,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        for chunk in stage_render::build_demo_citadel_chunks() {
            renderer.upload_chunk(&ctx.device, chunk, Vec3::new(0.0, 90.0, 90.0));
        }

        let look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);

        let run_export = |renderer: &mut stage_render::StageRenderer,
                          filename: &str,
                          codec: VideoCodec,
                          hdr_mode: HdrMode,
                          frames: u32|
         -> (u64, Vec<ExportProgress>, FfmpegCommandSpec) {
            let out_path = std::env::temp_dir().join(filename);
            let _ = std::fs::remove_file(&out_path);
            let job = ExportJobConfig {
                settings: ExportSettings {
                    resolution: ResolutionPreset::Custom,
                    custom_width: 320,
                    custom_height: 180,
                    fps: 30,
                    codec,
                    backend: EncodeBackend::Auto,
                    hdr_mode,
                    crf_or_cq: 22,
                    bitrate_mbps: 10,
                    audio_enabled: false,
                    output_path: out_path.to_string_lossy().into_owned(),
                    samples: 1,
                    shutter_degrees: 0.0,
                    depth_pass: false,
                    mask_pass: false,
                },
                total_frames: frames as u64,
                peak_nits: look.peak_nits,
                tonemapper: look.tonemapper,
                contrast: look.contrast,
                vanilla: false,
                custom_ffmpeg_path: None,
                lut: None,
            };

            let (tx, rx) = unbounded();
            let cancel = Arc::new(AtomicBool::new(false));
            let mut exporter =
                VideoExporter::begin((&ctx.device, &ctx.queue), &job, &report, Some(tx), cancel)
                    .expect("spawn VideoExporter");
            let spec = exporter.command_spec().clone();
            let (w, h) = exporter.dimensions();

            for f in 0..frames {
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

                let frame = stage_render::RenderFrameParams {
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
                    entities: vec![stage_render::EntityRenderInstance {
                        id: 7,
                        kind: stage_render::EntityVisualKind::Player,
                        position: [0.0, 68.0, 18.0 + t * 6.0],
                        limb_swing: t * 14.0,
                        limb_swing_amount: 0.9,
                        ..Default::default()
                    }],
                    gizmos: Vec::new(),
                    show_gizmos: false,
                    near_plane: 0.2,
                    far_plane: 1024.0,
                    ..Default::default()
                };

                let hdr_tex = renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, w, h, &frame);
                exporter
                    .submit_hdr_frame(&ctx.device, &ctx.queue, hdr_tex, None)
                    .expect("submit_hdr_frame");
            }

            exporter.finish(&ctx.device).expect("finish export");
            let actual_path = std::path::PathBuf::from(&spec.resolved_output_path);
            let meta = std::fs::metadata(&actual_path).expect("output file must exist");
            let size = meta.len();
            let _ = std::fs::remove_file(&actual_path);
            let updates: Vec<ExportProgress> = rx.try_iter().collect();
            (size, updates, spec)
        };

        // 1. H.264 SDR 16-frame smoke test (verifies HW h264_nvenc on RTX 3060 + live preview_rgba!)
        let (h264_bytes, h264_updates, h264_spec) = run_export(
            &mut renderer,
            "stage_p2_h264.mp4",
            VideoCodec::H264,
            HdrMode::SdrRec709,
            16,
        );
        eprintln!(
            "[smoke] H264 encoder={} backend={:?} bytes={h264_bytes}",
            h264_spec.selected_encoder.ffmpeg_encoder, h264_spec.selected_encoder.backend
        );
        assert!(h264_bytes > 2048);
        assert!(
            h264_updates
                .iter()
                .any(|u| u.status == ExportStatus::Completed)
        );
        let previews: Vec<_> = h264_updates
            .iter()
            .filter_map(|u| u.preview_rgba.as_ref())
            .collect();
        assert!(
            !previews.is_empty(),
            "Expected at least one 320x180 preview_rgba thumbnail during export"
        );
        assert_eq!(previews[0].0, 320);
        assert_eq!(previews[0].1, 180);
        assert_eq!(previews[0].2.len(), 320 * 180 * 4);

        // If an RTX GPU + modern FFmpeg is present on this host, assert HW NVENC was actually selected!
        if report.has_nvidia_gpu && report.ffmpeg_major >= 5 {
            assert_eq!(h264_spec.selected_encoder.ffmpeg_encoder, "h264_nvenc");
            assert_eq!(h264_spec.selected_encoder.backend, ResolvedBackend::Nvenc);
        }

        // 2. HEVC HDR10 PQ 10-bit smoke test (verifies HW hevc_nvenc on RTX 3060 + YUV420P10LE preview!)
        let (hevc_bytes, hevc_updates, hevc_spec) = run_export(
            &mut renderer,
            "stage_p2_hevc_hdr10.mp4",
            VideoCodec::Hevc,
            HdrMode::Hdr10Pq,
            12,
        );
        eprintln!(
            "[smoke] HEVC HDR10 encoder={} backend={:?} bytes={hevc_bytes}",
            hevc_spec.selected_encoder.ffmpeg_encoder, hevc_spec.selected_encoder.backend
        );
        assert!(hevc_bytes > 2048);
        assert!(hevc_updates.iter().any(|u| u.preview_rgba.is_some()));
        if report.has_nvidia_gpu && report.ffmpeg_major >= 5 {
            assert_eq!(hevc_spec.selected_encoder.ffmpeg_encoder, "hevc_nvenc");
            assert_eq!(hevc_spec.selected_encoder.backend, ResolvedBackend::Nvenc);
        }

        // 3. ProRes 422 HQ `.mov` smoke test!
        if report.has_encoder("prores_ks") || report.has_encoder("prores_videotoolbox") {
            let (prores_bytes, prores_updates, prores_spec) = run_export(
                &mut renderer,
                "stage_p2_prores422.mov",
                VideoCodec::ProRes422,
                HdrMode::SdrRec709,
                10,
            );
            eprintln!(
                "[smoke] ProRes 422 HQ encoder={} path={} bytes={prores_bytes}",
                prores_spec.selected_encoder.ffmpeg_encoder, prores_spec.resolved_output_path
            );
            assert!(prores_spec.resolved_output_path.ends_with(".mov"));
            assert!(prores_bytes > 4096);
            assert!(
                prores_updates
                    .iter()
                    .any(|u| u.status == ExportStatus::Completed)
            );
        }
    }
}
