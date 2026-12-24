//! Renders real videos, so it needs a graphics card and FFmpeg:
//! `cargo test -p stage-session --test export -- --ignored --nocapture`

use std::process::Command;
use std::time::{Duration, Instant};

use stage_assets::PlayerSkinBank;
use stage_session::render_queue::{JobState, RenderQueue};
use stage_session::still::render_still;
use stage_session::video_export::ExportInput;
use stage_types::{HdrMode, RenderMode, ResolutionPreset, StageProject, VideoCodec};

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
