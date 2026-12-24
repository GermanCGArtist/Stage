//! Renders real videos, so it needs a graphics card and FFmpeg:
//! `cargo test -p stage-session --test export -- --ignored --nocapture`

use std::process::Command;
use std::time::{Duration, Instant};

use stage_assets::PlayerSkinBank;
use stage_session::render_queue::{JobState, RenderQueue};
use stage_session::still::render_still;
use stage_session::video_export::ExportInput;
use stage_types::{HdrMode, RenderMode, ResolutionPreset, StageProject, Title, VideoCodec};

const SIZE: (u32, u32) = (640, 360);
const FRAME: usize = 12;

fn project(renderer: RenderMode, output: &std::path::Path) -> StageProject {
    let mut project = StageProject::demo_citadel();
    project.timeline.target_duration_secs = 1.0;
    let export = &mut project.export;
    export.output_path = output.display().to_string();
    export.resolution = ResolutionPreset::Custom;
    (export.custom_width, export.custom_height) = SIZE;
    export.fps = 24;
    export.codec = VideoCodec::H264;
    export.hdr_mode = HdrMode::SdrRec709;
    export.crf_or_cq = 12;
    export.samples = 4;
    project.titles.push(Title {
        id: "title_1".into(),
        text: "Stage".into(),
        end_secs: 2.0,
        y: 0.88,
        size: 0.15,
        color: [0, 255, 0],
        fade_secs: 0.0,
        ..Title::default()
    });
    project.look.renderer = renderer;
    project.look.path_tracer.max_samples = 64;
    project
}

/// Peak signal-to-noise ratio in dB over red, green and blue.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for channel in 0..3 {
            sum += (f64::from(a[channel]) - f64::from(b[channel])).powi(2);
        }
    }
    let mean = sum / (a.len() as f64 * 0.75);
    10.0 * (255.0 * 255.0 / mean.max(1e-9)).log10()
}

#[test]
#[ignore = "needs a graphics card and FFmpeg"]
fn the_final_preview_matches_the_exported_video() {
    let dir = tempfile::tempdir().unwrap();
    let encoders = stage_session::video_tools::probe(None);
    assert!(encoders.ffmpeg_found, "FFmpeg is missing");
    let mut queue = RenderQueue::open_at(&dir.path().join("queue"), "test");
    let modes = [
        RenderMode::Raster,
        RenderMode::RayTracing,
        RenderMode::PathTracing,
    ];
    let mut projects = Vec::new();
    for mode in modes {
        let project = project(mode, &dir.path().join(format!("{mode:?}.mp4")));
        queue.add(&project, None).unwrap();
        projects.push(project);
    }
    let deadline = Instant::now() + Duration::from_secs(120);
    while queue.is_busy() {
        assert!(Instant::now() < deadline);
        queue.poll(|_| ExportInput {
            encoders: Some(encoders.clone()),
            ..ExportInput::new(None)
        });
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut worst = f64::MAX;
    for (job, project) in queue.jobs().iter().zip(&projects) {
        assert_eq!(job.state, JobState::Completed, "{:?}", job.message);
        let decoded = Command::new(&encoders.ffmpeg_path)
            .args(["-v", "error", "-i"])
            .arg(&job.output)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .unwrap();
        let bytes = SIZE.0 as usize * SIZE.1 as usize * 4;
        assert_eq!(decoded.stdout.len(), bytes * 24, "24 frames were asked for");
        let exported = &decoded.stdout[bytes * FRAME..bytes * (FRAME + 1)];
        let still = render_still(
            project,
            None,
            PlayerSkinBank::new_procedural(),
            FRAME as f64 / 24.0,
            None,
            || false,
            |_| {},
        )
        .unwrap()
        .unwrap();
        let quality = psnr(&still.rgba, exported);
        worst = worst.min(quality);
        println!(
            "{} (rendered as {}) {}: {quality:.1} dB",
            job.renderer.label(),
            still.renderer.label(),
            job.progress.encoder
        );
    }
    assert!(worst > 30.0, "{worst:.1} dB");
}

/// `ffmpeg` knows both formats from its own implementation.
fn decode(ffmpeg: &str, file: &std::path::Path, format: &str) -> Vec<u8> {
    let decoded = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(file)
        .args(["-f", "rawvideo", "-pix_fmt", format, "-"])
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&decoded.stderr);
    assert!(decoded.status.success() && errors.is_empty(), "{errors}");
    decoded.stdout
}

#[test]
#[ignore = "needs a graphics card and FFmpeg"]
fn image_sequences_hold_the_picture_depth_and_masks() {
    let dir = tempfile::tempdir().unwrap();
    let encoders = stage_session::video_tools::probe(None);
    let mut queue = RenderQueue::open_at(&dir.path().join("queue"), "test");
    for (codec, name) in [
        (VideoCodec::PngSequence, "png"),
        (VideoCodec::ExrSequence, "exr"),
    ] {
        let mut project = project(RenderMode::Raster, &dir.path().join(name));
        // In front of the player of the demo, at (0, 68, 26).
        project.camera_cuts.clear();
        project.camera_tracks.truncate(1);
        let track = &mut project.camera_tracks[0];
        track.keyframes.truncate(1);
        let key = &mut track.keyframes[0];
        key.position = glam::Vec3::new(0.0, 69.0, 32.0);
        (key.yaw_deg, key.pitch_deg, key.roll_deg) = (0.0, 0.0, 0.0);
        project.timeline.target_duration_secs = 0.25;
        project.export.codec = codec;
        project.export.depth_pass = true;
        project.export.mask_pass = true;
        // Images have no HDR, whatever the project says.
        project.export.hdr_mode = HdrMode::Hdr10Pq;
        queue.add(&project, None).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while queue.is_busy() {
        assert!(Instant::now() < deadline);
        queue.poll(|_| ExportInput::new(None));
        std::thread::sleep(Duration::from_millis(20));
    }
    for job in queue.jobs() {
        assert_eq!(job.state, JobState::Completed, "{:?}", job.message);
    }
    let files = |name: &str| std::fs::read_dir(dir.path().join(name)).unwrap().count();
    assert_eq!((files("png"), files("exr")), (6 * 4, 6));

    let ffmpeg = &encoders.ffmpeg_path;
    let gray = |part: &str| -> Vec<u16> {
        let file = dir.path().join(format!("png/png_{part}_00003.png"));
        let bytes = decode(ffmpeg, &file, "gray16le");
        bytes
            .as_chunks()
            .0
            .iter()
            .map(|value| u16::from_le_bytes(*value))
            .collect()
    };
    let (depth, players, mobs) = (gray("depth"), gray("players"), gray("mobs"));
    let middle = (SIZE.1 / 2 * SIZE.0 + SIZE.0 / 2) as usize;
    assert_eq!(depth.len(), (SIZE.0 * SIZE.1) as usize);
    // The chest of the player is 2 pixels of a sixteenth of a block closer than their middle.
    let blocks = f32::from(depth[middle]) / 32.0;
    assert!((blocks - 5.86).abs() < 0.05, "{blocks} blocks");
    assert_eq!(players[middle], u16::MAX);
    let covered = players.iter().filter(|value| **value > 0).count();
    let partly = players
        .iter()
        .filter(|value| (1..u16::MAX).contains(*value))
        .count();
    assert!(
        covered < players.len() / 3 && partly > 20,
        "{covered} {partly}"
    );
    assert!(mobs.iter().all(|value| *value == 0));

    // Linear light in the EXR file is brighter where the PNG file is.
    let picture = |file: &str| {
        let bytes = decode(ffmpeg, &dir.path().join(file), "gbrpf32le");
        let light: Vec<f32> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        assert_eq!(light.len(), (SIZE.0 * SIZE.1 * 3) as usize);
        light
    };
    let light = picture("exr/exr_00003.exr");
    let shown = decode(ffmpeg, &dir.path().join("png/png_00003.png"), "gbrp");
    // Both have the title at the same place. The planes are green, blue and red.
    let plane = (SIZE.0 * SIZE.1) as usize;
    let mut letters = 0;
    for pixel in 0..plane {
        let [g, b, r] = [0, 1, 2].map(|channel| pixel + channel * plane);
        if [shown[g], shown[b], shown[r]] == [255, 0, 0] {
            letters += 1;
            let green = (light[g] - 1.0).abs() < 0.01;
            assert!(green && light[b] == 0.0 && light[r] == 0.0);
        }
    }
    assert!((500..20_000).contains(&letters), "{letters} pixels of text");
    let pairs: Vec<(f64, f64)> = light
        .iter()
        .zip(&shown)
        .map(|(light, shown)| (f64::from(light.max(0.0)).powf(0.45), f64::from(*shown)))
        .collect();
    let mean =
        |pick: fn(&(f64, f64)) -> f64| pairs.iter().map(pick).sum::<f64>() / pairs.len() as f64;
    let (a, b) = (mean(|pair| pair.0), mean(|pair| pair.1));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in &pairs {
        ab += (x - a) * (y - b);
        aa += (x - a).powi(2);
        bb += (y - b).powi(2);
    }
    let alike = ab / (aa * bb).sqrt();
    assert!(alike > 0.9, "correlation {alike}");
}
