//! FFmpeg command builder, hardware/software encoder session runner, and pipelined `VideoExporter`
//! with ProRes `.mov` enforcement and live `320x180` SDR preview thumbnail emission.

use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::Sender;
use stage_types::{ExportSettings, HdrMode, Lut, OverlayPicture, TonemapperKind, VideoCodec};

use crate::background_command;
use crate::probe::{EncoderCapabilityReport, ResolvedBackend, SelectedEncoder, select_encoder};
use crate::readback::{ConversionParams, GpuReadbackRing, PixelOutputFormat};

const PREVIEW_W: u32 = 320;
const PREVIEW_H: u32 = 180;

#[derive(Debug, Clone)]
pub struct ExportJobConfig {
    pub settings: ExportSettings,
    pub total_frames: u64,
    pub peak_nits: f32,
    pub tonemapper: TonemapperKind,
    pub contrast: f32,
    pub vanilla: bool,
    pub custom_ffmpeg_path: Option<String>,
    /// Color table for SDR videos and PNG files.
    pub lut: Option<Arc<Lut>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportStatus {
    Preparing,
    Encoding,
    Finalizing,
    Completed,
    Cancelled,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct ExportProgress {
    pub frame: u64,
    pub total_frames: u64,
    pub fps: f32,
    pub eta_secs: f32,
    pub encoder_name: String,
    pub backend: ResolvedBackend,
    pub status: ExportStatus,
    /// Downsampled `320x180` tonemapped SDR RGBA8 thumbnail emitted every ~4th frame / 150ms.
    pub preview_rgba: Option<(u32, u32, Vec<u8>)>,
}

#[derive(Debug, Clone)]
pub struct FfmpegCommandSpec {
    pub program: String,
    pub args: Vec<String>,
    pub input_pixel_format: PixelOutputFormat,
    pub selected_encoder: SelectedEncoder,
    pub width: u32,
    pub height: u32,
    pub resolved_output_path: String,
}

/// Aligns output dimensions so YUV 4:2:0 / 10-bit encoders always receive valid even multiples.
pub fn align_dimensions(width: u32, height: u32, pix_fmt: PixelOutputFormat) -> (u32, u32) {
    let w_align = match pix_fmt {
        PixelOutputFormat::Yuv420P10Le | PixelOutputFormat::Nv12 => 4,
        _ => 2,
    };
    let w = (width.max(16) / w_align) * w_align;
    let h = (height.max(16) / 2) * 2;
    (w.max(16), h.max(16))
}

/// Normalizes output path extension for container compatibility (`.mov` for ProRes, `.mp4` otherwise).
pub fn normalize_output_path(raw_path: &str, codec: VideoCodec) -> String {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let is_prores = matches!(codec, VideoCodec::ProRes422 | VideoCodec::ProRes4444);
    if is_prores && !trimmed.to_ascii_lowercase().ends_with(".mov") {
        let mut pb = PathBuf::from(trimmed);
        pb.set_extension("mov");
        return pb.to_string_lossy().into_owned();
    }
    if codec.is_image_sequence() {
        // The name of a folder.
        let known = VideoCodec::ALL.map(VideoCodec::extension);
        let path = PathBuf::from(trimmed);
        let extension = path.extension().unwrap_or_default().to_string_lossy();
        if known
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
        {
            return path.with_extension("").to_string_lossy().into_owned();
        }
    }
    trimmed.to_string()
}

/// Selects the optimal raw pixel format produced by the GPU colorspace compute shader.
/// Hardware NVENC / VideoToolbox HDR exports emit `P010Le` directly to avoid an FFmpeg CPU swscale repack.
pub fn select_input_pixel_format(
    codec: VideoCodec,
    hdr_mode: HdrMode,
    backend: ResolvedBackend,
) -> PixelOutputFormat {
    match (codec, hdr_mode, backend) {
        // Both ProRes tiers are 10-bit+ with more colour resolution than 4:2:0.
        (VideoCodec::ProRes422 | VideoCodec::ProRes4444, _, _) => PixelOutputFormat::Rgba64Le,
        // NVENC & VideoToolbox consume P010LE natively for HDR10/HLG — skip CPU swscale repack.
        (
            _,
            HdrMode::Hdr10Pq | HdrMode::Hlg,
            ResolvedBackend::Nvenc | ResolvedBackend::VideoToolbox,
        ) => PixelOutputFormat::P010Le,
        // Software x265/SVT-AV1/aom consume planar yuv420p10le natively.
        (_, HdrMode::Hdr10Pq | HdrMode::Hlg, _) => PixelOutputFormat::Yuv420P10Le,
        // GPU outputs NV12 directly (1.5 B/px vs 4 B/px RGBA) and skips FFmpeg CPU swscale.
        (_, HdrMode::SdrRec709, _) => PixelOutputFormat::Nv12,
    }
}

/// Builds the complete FFmpeg invocation for NVENC, VideoToolbox, or software fallback
/// with full SDR Rec.709 / HDR10 PQ (ST.2084) / HLG (Rec.2100) color metadata and ProRes `.mov` enforcement.
pub fn build_ffmpeg_command(
    cfg: &ExportJobConfig,
    report: &EncoderCapabilityReport,
) -> Result<FfmpegCommandSpec> {
    let s = &cfg.settings;
    let selected = select_encoder(s.codec, s.backend, s.hdr_mode, report)?;

    let input_pixel_format = select_input_pixel_format(s.codec, s.hdr_mode, selected.backend);

    let (raw_w, raw_h) = s.dimensions();
    let (width, height) = align_dimensions(raw_w, raw_h, input_pixel_format);
    let fps = s.fps.clamp(1, 240);
    let cq = s.crf_or_cq.clamp(0, 51);
    let mbps = s.bitrate_mbps.clamp(2, 1000);
    let max_mbps = ((mbps as f32) * 1.5).round() as u32;
    let peak_nits = cfg.peak_nits.clamp(200.0, 10_000.0).round() as u32;

    let mut args: Vec<String> = vec![
        "-y".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "warning".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pixel_format".into(),
        input_pixel_format.ffmpeg_pix_fmt().into(),
        "-video_size".into(),
        format!("{width}x{height}"),
        "-framerate".into(),
        fps.to_string(),
        "-i".into(),
        "pipe:0".into(),
        "-an".into(),
    ];
    if !matches!(
        input_pixel_format,
        PixelOutputFormat::Yuv420P10Le | PixelOutputFormat::P010Le | PixelOutputFormat::Nv12
    ) {
        // FFmpeg converts RGB with the BT.601 matrix unless told otherwise, whatever the tags say.
        let matrix = if s.hdr_mode == HdrMode::SdrRec709 {
            "bt709"
        } else {
            "bt2020"
        };
        args.extend([
            "-vf".into(),
            format!("scale=out_color_matrix={matrix}:out_range=tv"),
        ]);
    }
    args.extend(["-c:v".into(), selected.ffmpeg_encoder.clone()]);

    let is_hdr = s.hdr_mode != HdrMode::SdrRec709;
    let is_prores = matches!(s.codec, VideoCodec::ProRes422 | VideoCodec::ProRes4444);
    let enc = selected.ffmpeg_encoder.as_str();

    match enc {
        "h264_nvenc" | "hevc_nvenc" | "av1_nvenc" => {
            if report.ffmpeg_major >= 5 {
                args.extend(["-preset".into(), "p5".into(), "-tune".into(), "hq".into()]);
                args.extend(["-rc".into(), "vbr".into()]);
            } else {
                args.extend(["-preset".into(), "hq".into(), "-rc".into(), "vbr_hq".into()]);
            }
            args.extend([
                "-cq".into(),
                cq.to_string(),
                "-b:v".into(),
                format!("{mbps}M"),
                "-maxrate".into(),
                format!("{max_mbps}M"),
            ]);
            if enc == "hevc_nvenc" && is_hdr {
                args.extend([
                    "-profile:v".into(),
                    "main10".into(),
                    "-pix_fmt".into(),
                    "p010le".into(),
                    "-tag:v".into(),
                    "hvc1".into(),
                ]);
            } else if enc == "av1_nvenc" && is_hdr {
                args.extend(["-pix_fmt".into(), "p010le".into()]);
            } else if enc == "hevc_nvenc" {
                args.extend([
                    "-pix_fmt".into(),
                    if input_pixel_format == PixelOutputFormat::Nv12 {
                        "nv12"
                    } else {
                        "yuv420p"
                    }
                    .into(),
                    "-tag:v".into(),
                    "hvc1".into(),
                ]);
            } else {
                args.extend([
                    "-pix_fmt".into(),
                    if input_pixel_format == PixelOutputFormat::Nv12 {
                        "nv12"
                    } else {
                        "yuv420p"
                    }
                    .into(),
                ]);
            }
        }
        "h264_videotoolbox" | "hevc_videotoolbox" => {
            args.extend(["-b:v".into(), format!("{mbps}M")]);
            if enc == "hevc_videotoolbox" && is_hdr {
                args.extend([
                    "-profile:v".into(),
                    "main10".into(),
                    "-pix_fmt".into(),
                    "p010le".into(),
                    "-tag:v".into(),
                    "hvc1".into(),
                ]);
            } else if enc == "hevc_videotoolbox" {
                args.extend([
                    "-pix_fmt".into(),
                    "yuv420p".into(),
                    "-tag:v".into(),
                    "hvc1".into(),
                ]);
            } else {
                args.extend(["-pix_fmt".into(), "yuv420p".into()]);
            }
        }
        "prores_videotoolbox" | "prores_ks" => {
            let (profile, pix_fmt) = match s.codec {
                VideoCodec::ProRes4444 => ("4", "yuva444p10le"),
                _ => ("3", "yuv422p10le"),
            };
            args.extend([
                "-profile:v".into(),
                profile.into(),
                "-pix_fmt".into(),
                pix_fmt.into(),
            ]);
            if enc == "prores_ks" {
                args.extend(["-vendor".into(), "apl0".into()]);
            }
        }
        "libx264" => {
            args.extend([
                "-preset".into(),
                "medium".into(),
                "-crf".into(),
                cq.to_string(),
                "-pix_fmt".into(),
                "yuv420p".into(),
            ]);
        }
        "libx265" => {
            args.extend([
                "-preset".into(),
                "medium".into(),
                "-crf".into(),
                cq.to_string(),
                "-tag:v".into(),
                "hvc1".into(),
            ]);
            if is_hdr {
                args.extend(["-pix_fmt".into(), "yuv420p10le".into()]);
                let x265_params = match s.hdr_mode {
                    HdrMode::Hdr10Pq => format!(
                        "hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L({},50):max-cll={},400",
                        peak_nits * 10_000,
                        peak_nits
                    ),
                    HdrMode::Hlg => {
                        "repeat-headers=1:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"
                            .into()
                    }
                    HdrMode::SdrRec709 => String::new(),
                };
                if !x265_params.is_empty() {
                    args.extend(["-x265-params".into(), x265_params]);
                }
            } else {
                args.extend(["-pix_fmt".into(), "yuv420p".into()]);
            }
        }
        "libsvtav1" => {
            args.extend([
                "-preset".into(),
                "6".into(),
                "-crf".into(),
                cq.to_string(),
                "-pix_fmt".into(),
                if is_hdr { "yuv420p10le" } else { "yuv420p" }.into(),
            ]);
        }
        "libaom-av1" => {
            args.extend([
                "-cpu-used".into(),
                "6".into(),
                "-crf".into(),
                cq.to_string(),
                "-b:v".into(),
                "0".into(),
                "-pix_fmt".into(),
                if is_hdr { "yuv420p10le" } else { "yuv420p" }.into(),
            ]);
        }
        _ => {
            args.extend(["-pix_fmt".into(), "yuv420p".into()]);
        }
    }

    match s.hdr_mode {
        HdrMode::Hdr10Pq => {
            args.extend([
                "-color_primaries".into(),
                "bt2020".into(),
                "-color_trc".into(),
                "smpte2084".into(),
                "-colorspace".into(),
                "bt2020nc".into(),
                "-color_range".into(),
                "tv".into(),
            ]);
        }
        HdrMode::Hlg => {
            args.extend([
                "-color_primaries".into(),
                "bt2020".into(),
                "-color_trc".into(),
                "arib-std-b67".into(),
                "-colorspace".into(),
                "bt2020nc".into(),
                "-color_range".into(),
                "tv".into(),
            ]);
        }
        HdrMode::SdrRec709 => {
            args.extend([
                "-color_primaries".into(),
                "bt709".into(),
                "-color_trc".into(),
                "bt709".into(),
                "-colorspace".into(),
                "bt709".into(),
                "-color_range".into(),
                "tv".into(),
            ]);
        }
    }

    let resolved_output_path = normalize_output_path(&s.output_path, s.codec);
    ensure!(
        !resolved_output_path.is_empty(),
        "Export output path cannot be empty"
    );

    if is_prores {
        // ProRes MUST use QuickTime `.mov` muxer (never MP4-only flags like `-movflags +faststart`)
        args.extend(["-f".into(), "mov".into()]);
    } else if resolved_output_path.to_ascii_lowercase().ends_with(".mp4") {
        args.extend(["-movflags".into(), "+faststart".into()]);
    }
    args.push(resolved_output_path.clone());

    Ok(FfmpegCommandSpec {
        program: report.ffmpeg_path.clone(),
        args,
        input_pixel_format,
        selected_encoder: selected,
        width,
        height,
        resolved_output_path,
    })
}

/// Downsamples an already-converted raw frame buffer into a `320x180` SDR RGBA8 live preview thumbnail.
pub(crate) fn build_preview_thumbnail(
    raw: &[u8],
    src_w: u32,
    src_h: u32,
    fmt: PixelOutputFormat,
) -> (u32, u32, Vec<u8>) {
    let pw = PREVIEW_W;
    let ph = PREVIEW_H;
    let mut out = vec![255u8; (pw * ph * 4) as usize];
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;

    match fmt {
        PixelOutputFormat::Rgba8Sdr => {
            for dy in 0..ph as usize {
                let sy = (dy * sh) / ph as usize;
                let row = sy * sw;
                for dx in 0..pw as usize {
                    let sx = (dx * sw) / pw as usize;
                    let src_idx = (row + sx) * 4;
                    let dst_idx = (dy * pw as usize + dx) * 4;
                    if src_idx + 4 <= raw.len() {
                        out[dst_idx..dst_idx + 4].copy_from_slice(&raw[src_idx..src_idx + 4]);
                    }
                }
            }
        }
        PixelOutputFormat::Nv12 => {
            let y_bytes = sw * sh;
            let ch = sh / 2;
            for dy in 0..ph as usize {
                let sy = (dy * sh) / ph as usize;
                let cy = (sy / 2).min(ch.saturating_sub(1));
                for dx in 0..pw as usize {
                    let sx = (dx * sw) / pw as usize;
                    let cx = (sx / 2) * 2;
                    let y8 = raw.get(sy * sw + sx).copied().unwrap_or(16);
                    let uv_idx = y_bytes + cy * sw + cx;
                    let (u8v, v8v) = if uv_idx + 1 < raw.len() {
                        (raw[uv_idx], raw[uv_idx + 1])
                    } else {
                        (128, 128)
                    };
                    let y = ((y8 as f32 - 16.0) / 219.0).clamp(0.0, 1.0);
                    let cb = (u8v as f32 - 128.0) / 224.0;
                    let cr = (v8v as f32 - 128.0) / 224.0;
                    let r = (y + 1.5748 * cr).clamp(0.0, 1.0);
                    let g = (y - 0.1873 * cb - 0.4681 * cr).clamp(0.0, 1.0);
                    let b = (y + 1.8556 * cb).clamp(0.0, 1.0);
                    let dst_idx = (dy * pw as usize + dx) * 4;
                    out[dst_idx] = (r * 255.0).round() as u8;
                    out[dst_idx + 1] = (g * 255.0).round() as u8;
                    out[dst_idx + 2] = (b * 255.0).round() as u8;
                    out[dst_idx + 3] = 255;
                }
            }
        }
        PixelOutputFormat::Yuv420P10Le | PixelOutputFormat::P010Le => {
            let y_bytes = sw * sh * 2;
            let cw = sw / 2;
            let ch = sh / 2;
            let u_off = y_bytes;
            let v_off = y_bytes + cw * ch * 2;
            let shift = matches!(fmt, PixelOutputFormat::P010Le);

            for dy in 0..ph as usize {
                let sy = (dy * sh) / ph as usize;
                let cy = (sy / 2).min(ch.saturating_sub(1));
                for dx in 0..pw as usize {
                    let sx = (dx * sw) / pw as usize;
                    let cx = (sx / 2).min(cw.saturating_sub(1));

                    let y_idx = (sy * sw + sx) * 2;
                    let y10 = if y_idx + 2 <= raw.len() {
                        let raw16 = u16::from_le_bytes([raw[y_idx], raw[y_idx + 1]]);
                        if shift { raw16 >> 6 } else { raw16 }
                    } else {
                        64
                    };

                    let (cb10, cr10) = if shift {
                        let uv_idx = u_off + (cy * sw + cx * 2) * 2;
                        if uv_idx + 4 <= raw.len() {
                            (
                                u16::from_le_bytes([raw[uv_idx], raw[uv_idx + 1]]) >> 6,
                                u16::from_le_bytes([raw[uv_idx + 2], raw[uv_idx + 3]]) >> 6,
                            )
                        } else {
                            (512, 512)
                        }
                    } else {
                        let u_idx = u_off + (cy * cw + cx) * 2;
                        let v_idx = v_off + (cy * cw + cx) * 2;
                        let u = if u_idx + 2 <= raw.len() {
                            u16::from_le_bytes([raw[u_idx], raw[u_idx + 1]])
                        } else {
                            512
                        };
                        let v = if v_idx + 2 <= raw.len() {
                            u16::from_le_bytes([raw[v_idx], raw[v_idx + 1]])
                        } else {
                            512
                        };
                        (u, v)
                    };

                    let y = ((y10 as f32 - 64.0) / 876.0).clamp(0.0, 1.0);
                    let cb = (cb10 as f32 - 512.0) / 896.0;
                    let cr = (cr10 as f32 - 512.0) / 896.0;
                    // BT.2020 YCbCr -> display-referred preview RGB
                    let r = (y + 1.4746 * cr).clamp(0.0, 1.0);
                    let g = (y - 0.16455 * cb - 0.57135 * cr).clamp(0.0, 1.0);
                    let b = (y + 1.8814 * cb).clamp(0.0, 1.0);

                    let dst_idx = (dy * pw as usize + dx) * 4;
                    out[dst_idx] = (r * 255.0).round() as u8;
                    out[dst_idx + 1] = (g * 255.0).round() as u8;
                    out[dst_idx + 2] = (b * 255.0).round() as u8;
                    out[dst_idx + 3] = 255;
                }
            }
        }
        PixelOutputFormat::Rgba64Le => {
            for dy in 0..ph as usize {
                let sy = (dy * sh) / ph as usize;
                let row = sy * sw;
                for dx in 0..pw as usize {
                    let sx = (dx * sw) / pw as usize;
                    let src_idx = (row + sx) * 8;
                    let dst_idx = (dy * pw as usize + dx) * 4;
                    if src_idx + 8 <= raw.len() {
                        out[dst_idx] = raw[src_idx + 1];
                        out[dst_idx + 1] = raw[src_idx + 3];
                        out[dst_idx + 2] = raw[src_idx + 5];
                        out[dst_idx + 3] = 255;
                    }
                }
            }
        }
    }

    (pw, ph, out)
}

/// Active spawned FFmpeg child process consuming raw converted video frames over stdin.
pub struct FfmpegSession {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stderr_thread: Option<JoinHandle<String>>,
    expected_frame_bytes: usize,
}

impl FfmpegSession {
    pub fn spawn(spec: &FfmpegCommandSpec) -> Result<Self> {
        if let Some(out_arg) = spec.args.last()
            && let Some(parent) = Path::new(out_arg).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create output directory '{}'", parent.display())
            })?;
        }

        let mut child = background_command(&spec.program)
            .args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("Failed to spawn FFmpeg binary '{}'", spec.program))?;

        let stdin = child
            .stdin
            .take()
            .context("Failed to capture FFmpeg stdin pipe")?;
        let stderr = child.stderr.take();
        let stderr_thread = stderr.map(|mut s| {
            thread::spawn(move || {
                let mut buf = String::new();
                let _ = s.read_to_string(&mut buf);
                buf
            })
        });

        let expected_frame_bytes = spec
            .input_pixel_format
            .frame_byte_len(spec.width, spec.height);

        Ok(Self {
            child,
            stdin: Some(BufWriter::with_capacity(
                expected_frame_bytes.clamp(65536, 8 * 1024 * 1024),
                stdin,
            )),
            stderr_thread,
            expected_frame_bytes,
        })
    }

    pub fn write_frame(&mut self, bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() == self.expected_frame_bytes,
            "Frame byte size mismatch: got {}, expected {}",
            bytes.len(),
            self.expected_frame_bytes
        );
        let write_res = {
            let stdin = self.stdin.as_mut().context("FFmpeg stdin already closed")?;
            stdin.write_all(bytes)
        };
        if let Err(err) = write_res {
            self.stdin.take();
            let _ = self.child.wait();
            let stderr_log = self
                .stderr_thread
                .take()
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            bail!(
                "Failed writing raw video frame to FFmpeg stdin ({err}). FFmpeg stderr:\n{}",
                stderr_log.trim()
            );
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush();
            drop(stdin);
        }
        let status = self
            .child
            .wait()
            .context("Failed waiting for FFmpeg process to finish")?;
        let stderr_log = self
            .stderr_thread
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if !status.success() {
            bail!(
                "FFmpeg exited with status {status}. Details:\n{}",
                stderr_log.trim()
            );
        }
        Ok(())
    }

    pub fn abort(mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}

struct WriterFrame {
    bytes: Vec<u8>,
    frame_idx: u64,
    want_preview: bool,
}

struct AsyncFfmpegWriter {
    tx: Option<crossbeam_channel::Sender<WriterFrame>>,
    recycle_rx: crossbeam_channel::Receiver<Vec<u8>>,
    handle: Option<JoinHandle<Result<()>>>,
}

impl AsyncFfmpegWriter {
    fn spawn(
        mut session: FfmpegSession,
        spec: &FfmpegCommandSpec,
        total_frames: u64,
        started_at: Instant,
        progress_tx: Option<Sender<ExportProgress>>,
    ) -> Self {
        let (width, height) = (spec.width, spec.height);
        let fmt = spec.input_pixel_format;
        let encoder_name = spec.selected_encoder.ffmpeg_encoder.clone();
        let backend = spec.selected_encoder.backend;
        let frame_bytes = fmt.frame_byte_len(width, height);
        let (tx, rx) = crossbeam_channel::bounded::<WriterFrame>(2);
        let (recycle_tx, recycle_rx) = crossbeam_channel::bounded::<Vec<u8>>(3);
        // Pre-allocate 2 reusable frame buffers to eliminate per-frame allocations.
        for _ in 0..2 {
            let _ = recycle_tx.try_send(Vec::with_capacity(frame_bytes));
        }

        let handle = thread::Builder::new()
            .name("stage-ffmpeg-writer".into())
            .spawn(move || {
                let mut write_err: Option<anyhow::Error> = None;
                while let Ok(frame) = rx.recv() {
                    if write_err.is_none()
                        && let Err(e) = session.write_frame(&frame.bytes)
                    {
                        write_err = Some(e);
                    }
                    let preview = if frame.want_preview && progress_tx.is_some() {
                        Some(build_preview_thumbnail(&frame.bytes, width, height, fmt))
                    } else {
                        None
                    };
                    let _ = recycle_tx.try_send(frame.bytes);
                    if let Some(ref ptx) = progress_tx {
                        let elapsed = started_at.elapsed().as_secs_f32().max(0.001);
                        let fps = frame.frame_idx as f32 / elapsed;
                        let rem = total_frames.saturating_sub(frame.frame_idx);
                        let eta_secs = if fps > 0.05 { rem as f32 / fps } else { 0.0 };
                        let _ = ptx.try_send(ExportProgress {
                            frame: frame.frame_idx,
                            total_frames,
                            fps,
                            eta_secs,
                            encoder_name: encoder_name.clone(),
                            backend,
                            status: ExportStatus::Encoding,
                            preview_rgba: preview,
                        });
                    }
                }
                if let Some(e) = write_err {
                    session.abort();
                    return Err(e);
                }
                session.finish()
            })
            .expect("failed to spawn stage-ffmpeg-writer thread");

        Self {
            tx: Some(tx),
            recycle_rx,
            handle: Some(handle),
        }
    }

    fn take_buffer(&self, expected_len: usize) -> Vec<u8> {
        self.recycle_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(expected_len))
    }

    fn send(&self, frame: WriterFrame) -> Result<()> {
        let Some(tx) = &self.tx else {
            bail!("FFmpeg writer thread already closed");
        };
        tx.send(frame)
            .map_err(|_| anyhow::anyhow!("FFmpeg writer thread exited unexpectedly"))
    }

    fn finish(mut self) -> Result<()> {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            return h
                .join()
                .map_err(|_| anyhow::anyhow!("FFmpeg writer thread panicked"))?;
        }
        Ok(())
    }

    fn abort(mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// High-level pipelined GPU-to-FFmpeg exporter combining `GpuReadbackRing` (double-buffered),
/// dedicated bounded `AsyncFfmpegWriter` thread (stdin writes + preview thumbnails),
/// live `crossbeam_channel` progress updates, and `AtomicBool` cancellation.
pub struct VideoExporter {
    spec: FfmpegCommandSpec,
    ring: GpuReadbackRing,
    writer: Option<AsyncFfmpegWriter>,
    conv_params: ConversionParams,
    total_frames: u64,
    frames_written: u64,
    pending_slot: Option<usize>,
    started_at: Instant,
    last_preview_at: Option<Instant>,
    progress_tx: Option<Sender<ExportProgress>>,
    cancel: Arc<AtomicBool>,
}

impl VideoExporter {
    pub fn begin(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        cfg: &ExportJobConfig,
        report: &EncoderCapabilityReport,
        progress_tx: Option<Sender<ExportProgress>>,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        let spec = build_ffmpeg_command(cfg, report)?;
        let mut ring =
            GpuReadbackRing::new(device, spec.width, spec.height, spec.input_pixel_format)?;
        if let Some(lut) = &cfg.lut {
            ring.set_lut(device, queue, Some(lut));
        }
        let session = FfmpegSession::spawn(&spec)?;
        let started_at = Instant::now();
        let total_frames = cfg.total_frames.max(1);
        let writer = AsyncFfmpegWriter::spawn(
            session,
            &spec,
            total_frames,
            started_at,
            progress_tx.clone(),
        );

        let exporter = Self {
            conv_params: ConversionParams {
                hdr_mode: cfg.settings.hdr_mode,
                tonemapper: cfg.tonemapper,
                peak_nits: cfg.peak_nits,
                sdr_white_nits: 203.0,
                contrast: cfg.contrast,
                vanilla: cfg.vanilla,
            },
            spec,
            ring,
            writer: Some(writer),
            total_frames,
            frames_written: 0,
            pending_slot: None,
            started_at,
            last_preview_at: None,
            progress_tx,
            cancel,
        };

        exporter.emit_progress(ExportStatus::Preparing, None);
        Ok(exporter)
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.spec.width, self.spec.height)
    }

    pub fn command_spec(&self) -> &FfmpegCommandSpec {
        &self.spec
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn should_emit_preview(&self) -> bool {
        if self.progress_tx.is_none() {
            return false;
        }
        if self.frames_written == 1 || self.frames_written.is_multiple_of(4) {
            return true;
        }
        self.last_preview_at
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(150))
    }

    fn emit_progress(&self, status: ExportStatus, preview_rgba: Option<(u32, u32, Vec<u8>)>) {
        let Some(tx) = &self.progress_tx else {
            return;
        };
        let elapsed = self.started_at.elapsed().as_secs_f32().max(0.001);
        let fps = self.frames_written as f32 / elapsed;
        let rem = self.total_frames.saturating_sub(self.frames_written);
        let eta_secs = if fps > 0.05 { rem as f32 / fps } else { 0.0 };
        let _ = tx.try_send(ExportProgress {
            frame: self.frames_written,
            total_frames: self.total_frames,
            fps,
            eta_secs,
            encoder_name: self.spec.selected_encoder.ffmpeg_encoder.clone(),
            backend: self.spec.selected_encoder.backend,
            status,
            preview_rgba,
        });
    }

    /// Submits one rendered linear `Rgba16Float` HDR texture to the double-buffered GPU compute
    /// conversion + staging ring and hands the previous completed frame to the bounded writer thread.
    pub fn submit_hdr_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_texture: &wgpu::Texture,
        overlay: Option<&OverlayPicture>,
    ) -> Result<()> {
        if self.is_cancelled() {
            if let Some(writer) = self.writer.take() {
                writer.abort();
            }
            self.emit_progress(ExportStatus::Cancelled, None);
            bail!("Export cancelled by user");
        }

        self.ring.set_overlay(device, queue, overlay);
        let new_slot = self
            .ring
            .enqueue_convert(device, queue, hdr_texture, self.conv_params);

        if let Some(prev_slot) = self.pending_slot.replace(new_slot) {
            let want_preview = self.should_emit_preview();
            let frame_bytes = self.ring.frame_bytes();
            let mut buf = self
                .writer
                .as_ref()
                .map(|w| w.take_buffer(frame_bytes))
                .unwrap_or_else(|| Vec::with_capacity(frame_bytes));
            self.ring.read_slot_into(device, prev_slot, &mut buf)?;
            self.frames_written += 1;
            if want_preview {
                self.last_preview_at = Some(Instant::now());
            }
            if let Some(writer) = self.writer.as_ref() {
                writer.send(WriterFrame {
                    bytes: buf,
                    frame_idx: self.frames_written,
                    want_preview,
                })?;
            }
        }

        Ok(())
    }

    /// Drains the last in-flight GPU frame, flushes FFmpeg, and finalizes the output file.
    pub fn finish(mut self, device: &wgpu::Device) -> Result<()> {
        if self.is_cancelled() {
            if let Some(writer) = self.writer.take() {
                writer.abort();
            }
            self.emit_progress(ExportStatus::Cancelled, None);
            bail!("Export cancelled by user");
        }

        if let Some(last_slot) = self.pending_slot.take() {
            let frame_bytes = self.ring.frame_bytes();
            let mut buf = self
                .writer
                .as_ref()
                .map(|w| w.take_buffer(frame_bytes))
                .unwrap_or_else(|| Vec::with_capacity(frame_bytes));
            self.ring.read_slot_into(device, last_slot, &mut buf)?;
            self.frames_written += 1;
            if let Some(writer) = self.writer.as_ref() {
                writer.send(WriterFrame {
                    bytes: buf,
                    frame_idx: self.frames_written,
                    want_preview: self.progress_tx.is_some(),
                })?;
            }
        }

        self.emit_progress(ExportStatus::Finalizing, None);
        if let Some(writer) = self.writer.take()
            && let Err(err) = writer.finish()
        {
            self.emit_progress(ExportStatus::Failed(err.to_string()), None);
            return Err(err);
        }
        self.emit_progress(ExportStatus::Completed, None);
        Ok(())
    }
}
