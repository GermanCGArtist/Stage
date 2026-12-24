//! Renders the skies Stage can show into one picture, with the rasterizer on the left and, when
//! built with `optix-cuda`, the path tracer on the right.
//!
//! `cargo run -p stage-nvidia --features optix-cuda --example sky_gallery -- sky.png [name [width]]`

use std::time::Instant;

use anyhow::Result;
use glam::Vec3;
use stage_encode::{ConversionParams, GpuReadbackRing, PixelOutputFormat};
use stage_render::{
    HeadlessGpuContext, RenderFrameParams, StageRenderer, build_demo_citadel_chunks,
};
use stage_types::{
    CameraPose, LookPresetKind, LookSettings, RenderMode, SkyPreset, SkySettings, VisualStyle,
};

struct Scene {
    name: &'static str,
    look: LookSettings,
    yaw: f32,
    pitch: f32,
    time: f32,
}

fn scenes() -> Vec<Scene> {
    let base = |hours: f32, sky: SkySettings| {
        let mut look = LookSettings::from_preset(LookPresetKind::CinematicVibrant);
        look.time_of_day = hours;
        look.cloud_coverage = 0.0;
        look.exposure_ev = 0.0;
        look.sky = sky;
        look
    };
    let scene = |name, look, yaw, pitch| Scene {
        name,
        look,
        yaw,
        pitch,
        time: 3.0,
    };
    let clouds = |mut look: LookSettings, coverage| {
        look.cloud_coverage = coverage;
        look
    };
    let plain = SkySettings::default();
    let preset = |preset: SkyPreset| preset.settings();
    let night = |sky| {
        let mut look = base(23.0, sky);
        look.exposure_ev = 1.2;
        look
    };
    let mut storm = clouds(base(19.0, preset(SkyPreset::Thunderstorm)), 0.8);
    storm.weather_rain = 0.6;
    storm.exposure_ev = 0.8;
    // The brightest moment of a strike in the first minute.
    let brightest = (0..6000)
        .map(|step| step as f32 * 0.01)
        .max_by(|a, b| {
            let flash = |time| stage_render::sky::sky_frame(&storm, time).rows[19][0];
            flash(*a).total_cmp(&flash(*b))
        })
        .unwrap_or(0.0);
    let bolt = stage_render::sky::sky_frame(&storm, brightest).rows[19][1].to_degrees();
    let shower = night(preset(SkyPreset::MeteorShower));
    let meteor = |time| stage_render::sky::sky_frame(&shower, time).rows[12];
    let shower_time = (0..6000)
        .map(|step| step as f32 * 0.01)
        .max_by(|a, b| meteor(*a)[3].total_cmp(&meteor(*b)[3]))
        .unwrap_or(0.0);
    let star = meteor(shower_time);
    let mut vanilla = night(SkySettings {
        moon_phase: 0.35,
        ..plain
    });
    vanilla.style = VisualStyle::Vanilla;
    let mut vanilla_day = clouds(base(10.0, plain), 0.5);
    vanilla_day.style = VisualStyle::Vanilla;
    let halo = SkySettings {
        halo: 1.0,
        cirrus: 0.6,
        ..plain
    };
    // The sun and the moon stand where `compute_sun_direction` puts them at these hours.
    vec![
        scene("clouds", clouds(base(10.0, plain), 0.5), 30.0, 14.0),
        scene("sunset", clouds(base(17.7, plain), 0.45), 268.0, 10.0),
        scene("dusk", clouds(base(18.8, plain), 0.35), 275.0, 12.0),
        scene(
            "milky_way",
            night(preset(SkyPreset::StarryNight)),
            200.0,
            34.0,
        ),
        scene("aurora", night(preset(SkyPreset::Aurora)), 0.0, 20.0),
        scene("full_moon", clouds(night(plain), 0.35), 165.0, 60.0),
        scene(
            "blood_moon",
            night(preset(SkyPreset::BloodMoon)),
            165.0,
            60.0,
        ),
        Scene {
            time: shower_time,
            ..scene(
                "meteors",
                shower,
                star[0].atan2(-star[2]).to_degrees(),
                star[1].asin().to_degrees(),
            )
        },
        scene(
            "eclipse",
            base(11.0, preset(SkyPreset::Eclipse)),
            165.0,
            60.0,
        ),
        scene(
            "rainbow",
            clouds(base(16.6, preset(SkyPreset::Rainbow)), 0.3),
            69.0,
            12.0,
        ),
        scene("halo", base(8.5, halo), 127.0, 38.0),
        Scene {
            time: brightest,
            ..scene("storm", storm, bolt, 12.0)
        },
        scene("vanilla_night", vanilla, 165.0, 55.0),
        scene("vanilla_day", vanilla_day, 30.0, 18.0),
    ]
}

fn frame(scene: &Scene, mode: RenderMode) -> RenderFrameParams {
    let mut look = scene.look.clone();
    look.renderer = mode;
    look.path_tracer.max_samples = 32;
    look.path_tracer.spp_per_pass = 32;
    look.path_tracer.upscale_2x = false;
    RenderFrameParams {
        camera: CameraPose {
            position: Vec3::new(-20.0, 92.0, 60.0),
            yaw_deg: scene.yaw,
            pitch_deg: scene.pitch,
            roll_deg: 0.0,
            fov_deg: 64.0,
        },
        look,
        time_secs: scene.time,
        sky_time: scene.time,
        render_distance_chunks: 24,
        show_gizmos: false,
        near_plane: 0.2,
        far_plane: 1024.0,
        ..Default::default()
    }
}

fn place(sheet: &mut image::RgbImage, pixels: &[u8], (x, y): (u32, u32), width: u32) -> f32 {
    let mut sum = 0.0;
    for (index, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
        let index = index as u32;
        sum += pixel[..3].iter().map(|v| f32::from(*v)).sum::<f32>() / 3.0;
        sheet.put_pixel(
            x + index % width,
            y + index / width,
            image::Rgb([pixel[0], pixel[1], pixel[2]]),
        );
    }
    sum / (pixels.len() / 4) as f32
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "sky.png".into());
    let only = args.next();
    let width: u32 = args.next().map_or(Ok(640), |text| text.parse())?;
    let height = width * 9 / 16;
    let scenes: Vec<_> = scenes()
        .into_iter()
        .filter(|scene| only.as_ref().is_none_or(|name| name == scene.name))
        .collect();
    let columns = if cfg!(feature = "optix-cuda") { 2 } else { 1 };
    // Pairs of scenes share a row, so the sheet stays readable.
    let across = if scenes.len() > 1 { 2 } else { 1 };
    let rows = (scenes.len() as u32).div_ceil(across);
    let mut sheet = image::RgbImage::new(width * columns * across, height * rows);

    let ctx = HeadlessGpuContext::for_mode(RenderMode::Raster)?;
    let mut renderer = StageRenderer::new(&ctx.device, &ctx.queue, wgpu::TextureFormat::Rgba8Unorm);
    for chunk in build_demo_citadel_chunks() {
        renderer.upload_chunk(&ctx.device, chunk, Vec3::new(0.0, 88.0, 68.0));
    }
    #[cfg(feature = "optix-cuda")]
    {
        use stage_render::PathTracerBackend;
        let mut tracer = stage_nvidia::OptixPathTracer::new()?;
        tracer.upload_atlas(&stage_render::AtlasUpload::default_procedural())?;
        for chunk in build_demo_citadel_chunks() {
            tracer.upsert_chunk(&chunk)?;
        }
        tracer.build_ias()?;
        renderer.set_path_tracer(Some(Box::new(tracer)));
    }

    let mut ring = GpuReadbackRing::new(&ctx.device, width, height, PixelOutputFormat::Rgba8Sdr)?;
    for (index, scene) in scenes.iter().enumerate() {
        let index = index as u32;
        let (x, y) = (
            (index % across) * width * columns,
            (index / across) * height,
        );
        print!("{:14}", scene.name);
        let modes = [RenderMode::Raster, RenderMode::PathTracing];
        for (column, mode) in modes.into_iter().take(columns as usize).enumerate() {
            let params = frame(scene, mode);
            // The first pictures pay for the buffers and wake the GPU up.
            let count = if mode == RenderMode::Raster { 60 } else { 2 };
            let mut millis: Vec<f32> = (0..count)
                .map(|_| {
                    let start = Instant::now();
                    renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, width, height, &params);
                    ctx.device.poll(wgpu::Maintain::Wait);
                    start.elapsed().as_secs_f32() * 1000.0
                })
                .skip(count / 3)
                .collect();
            millis.sort_by(f32::total_cmp);
            let millis = millis[millis.len() / 2];
            let texture =
                renderer.render_offscreen_hdr(&ctx.device, &ctx.queue, width, height, &params);
            // The same conversion as for exported stills.
            let look = &params.look;
            let conversion = ConversionParams {
                tonemapper: look.tonemapper,
                peak_nits: look.peak_nits,
                contrast: look.contrast,
                vanilla: look.style == VisualStyle::Vanilla,
                ..Default::default()
            };
            let pixels = ring.convert_and_read(&ctx.device, &ctx.queue, texture, conversion)?;
            let mean = place(&mut sheet, &pixels, (x + width * column as u32, y), width);
            print!("  {mode:?} {millis:6.1} ms, mean {mean:5.1}");
        }
        println!();
    }
    sheet.save(path)?;
    Ok(())
}
