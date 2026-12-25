//! Renders the fixed scenes of the shared core on the CPU.
//!
//! Set `STAGE_PT_COMPARE` to a folder that the `pt_reference` test of `stage-nvidia` filled through
//! `STAGE_PT_DUMP` to compare against OptiX, and `STAGE_PT_DUMP` to save the frames of this test.
#![cfg(feature = "embree-cpu")]

use std::path::PathBuf;

use stage_embree::EmbreePathTracer;
use stage_render::{PathTracerBackend, PathTracerConfig, PathTracerFrameParams};

#[path = "../../stage-render/tests/pt_scenes/mod.rs"]
mod pt_scenes;
use pt_scenes::{H, SCENES, W, changed_pixels, half_to_f32, params};

fn render(
    pt: &mut EmbreePathTracer,
    params: &PathTracerFrameParams,
    frame_index: u32,
) -> (Vec<u16>, f32) {
    let mut out = vec![0u16; (W * H * 4) as usize];
    let cfg = PathTracerConfig {
        spp: 4,
        max_bounces: 6,
        denoise: false,
        temporal: false,
        upscale_2x: false,
        reset_history: true,
        frame_index,
        accumulate: false,
    };
    let stats = pt.render_frame(W, H, params, &cfg, &mut out).unwrap();
    (out, stats.trace_ms)
}

fn mean(frame: &[u16]) -> f32 {
    let colors = frame.as_chunks::<4>().0.iter();
    let sum: f64 = colors
        .map(|c| f64::from(half_to_f32(c[0]) + half_to_f32(c[1]) + half_to_f32(c[2])))
        .sum();
    (sum / f64::from(W * H * 3)) as f32
}

#[test]
fn scenes_are_deterministic_and_match_other_backends() {
    let env = |k| std::env::var_os(k).map(PathBuf::from);
    for (name, maps, wet) in SCENES {
        let mut pt = EmbreePathTracer::new().unwrap();
        pt_scenes::upload(&mut pt, maps);
        let (frame, ms) = render(&mut pt, &params(wet), 1);
        assert!(frame == render(&mut pt, &params(wet), 1).0, "{name}");
        println!("{name}: mean {:.4}, trace {ms:.0} ms", mean(&frame));
        assert!(mean(&frame) > 0.01, "{name} is black");
        let file = format!("{name}-raw.rgba16f");
        if let Some(dir) = env("STAGE_PT_DUMP") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(&file), bytemuck::cast_slice(&frame)).unwrap();
        }
        if let Some(dir) = env("STAGE_PT_COMPARE") {
            let other: Vec<u16> =
                bytemuck::pod_collect_to_vec(&std::fs::read(dir.join(&file)).unwrap());
            let changed = changed_pixels(&other, &frame) as f32 / (W * H) as f32;
            let brightness = mean(&frame) / mean(&other) - 1.0;
            println!(
                "  {:.2}% of the pixels differ by over 1%, brightness by {:.3}%",
                changed * 100.0,
                brightness * 100.0
            );
            assert!(brightness.abs() < 0.01, "{name} has another brightness");
        }
    }
}

#[test]
fn chunks_and_entities_can_be_replaced_and_removed() {
    let mut pt = EmbreePathTracer::new().unwrap();
    assert_eq!(pt.memory().unwrap().geometry_bytes, 0);
    let mut out = vec![0u16; (W * H * 4) as usize];
    let cfg = PathTracerConfig::default();
    assert!(
        pt.render_frame(W, H, &params(false), &cfg, &mut out)
            .is_err()
    );
    pt_scenes::upload(&mut pt, false);
    let all = render(&mut pt, &params(false), 1).0;
    let used = pt.memory().unwrap();
    assert!(used.geometry_bytes > 0 && used.free_bytes > 0);

    pt_scenes::upload(&mut pt, false);
    assert!(all == render(&mut pt, &params(false), 1).0);
    pt.clear_entities();
    assert!(all != render(&mut pt, &params(false), 1).0);
    pt.remove_chunk(500, 500);
    assert!(pt.memory().unwrap().geometry_bytes < used.geometry_bytes);
    render(&mut pt, &params(false), 1);
    pt.clear_chunks();
    assert!(
        pt.render_frame(W, H, &params(false), &cfg, &mut out)
            .is_err()
    );
}
