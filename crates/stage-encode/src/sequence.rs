//! Writes every frame as an image of its own, with depth and masks for compositing.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use crossbeam_channel::{Receiver, Sender, bounded};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use stage_types::lut::f32_to_half;
use stage_types::{HdrMode, OverlayPicture, VideoCodec};

use crate::exr::{Channel, Samples, write_exr};
use crate::ffmpeg::build_preview_thumbnail;
use crate::{
    ConversionParams, ExportJobConfig, ExportProgress, ExportStatus, GpuReadbackRing,
    PixelOutputFormat, ResolvedBackend,
};

/// Steps of a PNG depth picture per block. 16 bits reach 2047 blocks far.
pub const PNG_DEPTH_STEPS: f32 = 32.0;

/// Extra pictures of a frame, in the size of the frame.
pub struct FramePasses<'a> {
    /// `Depth32Float`, near is 1 and far is 0.
    pub depth: &'a wgpu::Texture,
    /// Distance along the view direction is `distance[1] / (depth + distance[0])`.
    pub distance: [f32; 2],
    /// `Rgba16Float` with the share of players in red and of mobs in green.
    pub masks: &'a wgpu::Texture,
}

struct Frame {
    number: u64,
    /// `Rgba16Float` in linear light for EXR, 16-bit display values for PNG. Four per pixel.
    color: Vec<u16>,
    depth: Option<Vec<f32>>,
    masks: Option<Vec<u16>>,
}

/// What the writing threads share.
struct Target {
    exr: bool,
    folder: PathBuf,
    name: String,
    width: u32,
    height: u32,
    total_frames: u64,
    written: AtomicU64,
    failed: AtomicBool,
    started: Instant,
    progress: Option<Sender<ExportProgress>>,
}

pub struct SequenceExporter {
    target: Arc<Target>,
    /// Converts to display colours for PNG.
    ring: Option<GpuReadbackRing>,
    conversion: ConversionParams,
    depth: bool,
    masks: bool,
    frames: Option<Sender<Frame>>,
    writers: Vec<JoinHandle<Result<()>>>,
    submitted: u64,
    cancel: Arc<AtomicBool>,
}

impl SequenceExporter {
    /// Writes into `folder`, which is created. The files are called `name` and a number.
    pub fn begin(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        config: &ExportJobConfig,
        folder: &Path,
        name: &str,
        progress: Option<Sender<ExportProgress>>,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        let settings = &config.settings;
        ensure!(
            settings.codec.is_image_sequence(),
            "{} is not an image sequence",
            settings.codec.label()
        );
        std::fs::create_dir_all(folder)
            .with_context(|| format!("Cannot create the folder {}", folder.display()))?;
        let (width, height) = settings.dimensions();
        let exr = settings.codec == VideoCodec::ExrSequence;
        let mut ring = (!exr)
            .then(|| GpuReadbackRing::new(device, width, height, PixelOutputFormat::Rgba64Le))
            .transpose()?;
        if let (Some(ring), Some(lut)) = (&mut ring, &config.lut) {
            ring.set_lut(device, queue, Some(lut));
        }
        let target = Arc::new(Target {
            exr,
            folder: folder.to_owned(),
            name: name.to_owned(),
            width,
            height,
            total_frames: config.total_frames.max(1),
            written: AtomicU64::new(0),
            failed: AtomicBool::new(false),
            started: Instant::now(),
            progress,
        });
        // Frames are large, so only a few wait in memory.
        let threads = std::thread::available_parallelism().map_or(2, |count| count.get() / 2);
        let (send, receive) = bounded(1);
        let writers = (0..threads.clamp(1, 6))
            .map(|_| {
                let (target, frames) = (Arc::clone(&target), receive.clone());
                std::thread::Builder::new()
                    .name("stage-image-writer".into())
                    .spawn(move || target.write_all(&frames))
                    .context("Could not start writing images")
            })
            .collect::<Result<_>>()?;
        target.report(ExportStatus::Preparing, None);
        Ok(Self {
            target,
            ring,
            conversion: ConversionParams {
                // Image viewers would show HDR values in a PNG file as grey.
                hdr_mode: HdrMode::SdrRec709,
                tonemapper: config.tonemapper,
                peak_nits: config.peak_nits,
                contrast: config.contrast,
                vanilla: config.vanilla,
                ..Default::default()
            },
            depth: settings.depth_pass,
            masks: settings.mask_pass,
            frames: Some(send),
            writers,
            submitted: 0,
            cancel,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.target.width, self.target.height)
    }

    /// Takes a linear `Rgba16Float` picture and its passes.
    pub fn submit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color: &wgpu::Texture,
        passes: Option<FramePasses>,
        overlay: Option<&OverlayPicture>,
    ) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!("Export cancelled by user");
        }
        if self.target.failed.load(Ordering::Relaxed) {
            return self.close();
        }
        let color = match &mut self.ring {
            Some(ring) => {
                ring.set_overlay(device, queue, overlay);
                let bytes = ring.convert_and_read(device, queue, color, self.conversion)?;
                bytemuck::pod_collect_to_vec(&bytes)
            }
            None => {
                let mut pixels = read_texture(device, queue, color)?;
                if let Some(overlay) = overlay {
                    add_overlay(&mut pixels, self.target.width as usize, overlay);
                }
                pixels
            }
        };
        let (mut depth, mut masks) = (None, None);
        if let Some(passes) = passes {
            if self.depth {
                let mut values: Vec<f32> = read_texture(device, queue, passes.depth)?;
                let [offset, scale] = passes.distance;
                for value in &mut values {
                    *value = scale / (*value + offset);
                }
                depth = Some(values);
            }
            if self.masks {
                masks = Some(read_texture(device, queue, passes.masks)?);
            }
        }
        self.submitted += 1;
        let frame = Frame {
            number: self.submitted,
            color,
            depth,
            masks,
        };
        let sent = self.frames.as_ref().map(|frames| frames.send(frame));
        match sent {
            Some(Ok(())) => Ok(()),
            _ => self.close(),
        }
    }

    /// Waits for the writers and returns their first error.
    fn close(&mut self) -> Result<()> {
        self.frames = None;
        let mut result = Ok(());
        for writer in self.writers.drain(..) {
            let ended = writer
                .join()
                .unwrap_or_else(|_| bail!("An image writer stopped unexpectedly"));
            result = result.and(ended);
        }
        result
    }

    pub fn finish(mut self) -> Result<()> {
        self.target.report(ExportStatus::Finalizing, None);
        self.close()?;
        if self.cancel.load(Ordering::Relaxed) {
            bail!("Export cancelled by user");
        }
        self.target.report(ExportStatus::Completed, None);
        Ok(())
    }
}

impl Drop for SequenceExporter {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl Target {
    fn write_all(&self, frames: &Receiver<Frame>) -> Result<()> {
        // Keeps taking frames after an error, so that nobody waits for a full queue.
        let mut result = Ok(());
        for frame in frames {
            if self.failed.load(Ordering::Relaxed) {
                continue;
            }
            if let Err(error) = self.write(&frame) {
                self.failed.store(true, Ordering::Relaxed);
                result = Err(error);
                continue;
            }
            let written = self.written.fetch_add(1, Ordering::Relaxed) + 1;
            let picture = (written == 1 || written.is_multiple_of(4)).then(|| self.preview(&frame));
            self.report(ExportStatus::Encoding, picture);
        }
        result
    }

    fn write(&self, frame: &Frame) -> Result<()> {
        let half = |bits, first| Samples::Half {
            bits,
            first,
            step: 4,
        };
        if self.exr {
            let mut channels: Vec<Channel> = ["R", "G", "B"]
                .into_iter()
                .enumerate()
                .map(|(first, name)| Channel {
                    name,
                    samples: half(&frame.color, first),
                })
                .collect();
            if let Some(depth) = &frame.depth {
                channels.push(Channel {
                    name: "Z",
                    samples: Samples::Float(depth),
                });
            }
            if let Some(masks) = &frame.masks {
                for (first, name) in ["mask.players", "mask.mobs"].into_iter().enumerate() {
                    channels.push(Channel {
                        name,
                        samples: half(masks, first),
                    });
                }
            }
            return self.save("", frame.number, |out| {
                Ok(write_exr(out, self.width, self.height, channels)?)
            });
        }

        let rgb: Vec<u16> = frame
            .color
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect();
        self.png("", frame.number, &rgb, ExtendedColorType::Rgb16)?;
        if let Some(depth) = &frame.depth {
            let gray: Vec<u16> = depth
                .iter()
                .map(|blocks| (blocks * PNG_DEPTH_STEPS).round() as u16)
                .collect();
            self.png("depth_", frame.number, &gray, ExtendedColorType::L16)?;
        }
        if let Some(masks) = &frame.masks {
            for (channel, part) in ["players_", "mobs_"].into_iter().enumerate() {
                let gray: Vec<u16> = masks
                    .iter()
                    .skip(channel)
                    .step_by(4)
                    .map(|bits| (half_to_f32(*bits).clamp(0.0, 1.0) * 65535.0).round() as u16)
                    .collect();
                self.png(part, frame.number, &gray, ExtendedColorType::L16)?;
            }
        }
        Ok(())
    }

    fn png(&self, part: &str, number: u64, values: &[u16], color: ExtendedColorType) -> Result<()> {
        self.save(part, number, |out| {
            PngEncoder::new_with_quality(out, CompressionType::Fast, FilterType::Adaptive)
                .write_image(bytemuck::cast_slice(values), self.width, self.height, color)?;
            Ok(())
        })
    }

    fn save(
        &self,
        part: &str,
        number: u64,
        write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<()> {
        let extension = if self.exr { "exr" } else { "png" };
        let file = format!("{}_{part}{number:05}.{extension}", self.name);
        let path = self.folder.join(file);
        let saved = File::create(&path)
            .map_err(anyhow::Error::from)
            .and_then(|file| {
                let mut out = BufWriter::with_capacity(1 << 20, file);
                write(&mut out)?;
                Ok(out.flush()?)
            });
        saved.with_context(|| format!("Could not write {}", path.display()))
    }

    fn preview(&self, frame: &Frame) -> (u32, u32, Vec<u8>) {
        let format = PixelOutputFormat::Rgba64Le;
        let (width, height) = (self.width, self.height);
        if !self.exr {
            let bytes = bytemuck::cast_slice(&frame.color);
            return build_preview_thumbnail(bytes, width, height, format);
        }
        let display: Vec<u16> = frame
            .color
            .iter()
            .map(|bits| {
                let light = half_to_f32(*bits).max(0.0);
                ((light / (1.0 + light)).powf(1.0 / 2.2) * 65535.0) as u16
            })
            .collect();
        build_preview_thumbnail(bytemuck::cast_slice(&display), width, height, format)
    }

    fn report(&self, status: ExportStatus, preview_rgba: Option<(u32, u32, Vec<u8>)>) {
        let Some(progress) = &self.progress else {
            return;
        };
        let frame = self.written.load(Ordering::Relaxed);
        let fps = frame as f32 / self.started.elapsed().as_secs_f32().max(0.001);
        let left = self.total_frames.saturating_sub(frame) as f32;
        let _ = progress.try_send(ExportProgress {
            frame,
            total_frames: self.total_frames,
            fps,
            eta_secs: if fps > 0.05 { left / fps } else { 0.0 },
            encoder_name: if self.exr { "OpenEXR" } else { "PNG" }.into(),
            backend: ResolvedBackend::Software,
            status,
            preview_rgba,
        });
    }
}

/// Value of an IEEE 754 half float.
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from(bits >> 10 & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => fraction * 2.0_f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

/// Puts text over linear light, where white is 1.
fn add_overlay(pixels: &mut [u16], width: usize, overlay: &OverlayPicture) {
    let linear = |srgb: f32| {
        if srgb <= 0.04045 {
            srgb / 12.92
        } else {
            ((srgb + 0.055) / 1.055).powf(2.4)
        }
    };
    let row = overlay.width as usize * 4;
    for (y, line) in overlay.rgba.chunks_exact(row).enumerate() {
        let start = (overlay.y as usize + y) * width + overlay.x as usize;
        for (x, text) in line.as_chunks::<4>().0.iter().enumerate() {
            if text[3] == 0 {
                continue;
            }
            let alpha = f32::from(text[3]) / 255.0;
            let pixel = &mut pixels[(start + x) * 4..][..3];
            for (value, color) in pixel.iter_mut().zip(text) {
                let color = linear((f32::from(*color) / 255.0 / alpha).min(1.0));
                let mixed = half_to_f32(*value) * (1.0 - alpha) + color * alpha;
                *value = f32_to_half(mixed);
            }
        }
    }
}

/// Reads all pixels, without the padding that graphics cards want between rows.
fn read_texture<T: bytemuck::AnyBitPattern + bytemuck::NoUninit>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> Result<Vec<T>> {
    let format = texture.format();
    let pixel = format
        .block_copy_size(Some(wgpu::TextureAspect::All))
        .context("This picture format cannot be read")?;
    let row = texture.width() * pixel;
    let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage_image_readback"),
        size: u64::from(padded) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit(Some(encoder.finish()));
    let (send, receive) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
    device.poll(wgpu::Maintain::Wait);
    receive
        .recv()
        .context("The graphics card did not answer")?
        .context("Could not read the rendered picture")?;
    let mapped = buffer.slice(..).get_mapped_range();
    let mut values = vec![T::zeroed(); (row * texture.height()) as usize / size_of::<T>()];
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut values);
    for (target, source) in bytes
        .chunks_exact_mut(row as usize)
        .zip(mapped.chunks_exact(padded as usize))
    {
        target.copy_from_slice(&source[..row as usize]);
    }
    Ok(values)
}
