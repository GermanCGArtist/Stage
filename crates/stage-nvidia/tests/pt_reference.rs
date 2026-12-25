//! Fixed scenes that reach every branch of the shared path tracing core.
//!
//! Set `STAGE_PT_DUMP` to a folder to save the raw RGBA16F frames, then set
//! `STAGE_PT_COMPARE` to that folder on another build to compare against them.
#![cfg(feature = "optix-cuda")]

use std::path::PathBuf;

use stage_nvidia::OptixPathTracer;
use stage_render::{PathTracerBackend, PathTracerConfig};

#[path = "../../stage-render/tests/pt_scenes/mod.rs"]
mod pt_scenes;
use pt_scenes::{H, SCENES, W, changed_pixels, params};

fn hash(buf: &[u16]) -> u64 {
    buf.iter().fold(0xcbf2_9ce4_8422_2325, |h, &v| {
        (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn reference_scenes_are_deterministic() {
    let env = |k| std::env::var_os(k).map(PathBuf::from);
    let (dump, compare) = (env("STAGE_PT_DUMP"), env("STAGE_PT_COMPARE"));
    let mut failed = Vec::new();
    for (name, maps, wet) in SCENES {
        let mut pt = OptixPathTracer::new().expect("OptiX device");
        pt_scenes::upload(&mut pt, maps);

        let mut render = |frame_index, denoise| {
            let mut out = vec![0u16; (W * H * 4) as usize];
            let cfg = PathTracerConfig {
                spp: 4,
                max_bounces: 6,
                denoise,
                temporal: false,
                upscale_2x: false,
                reset_history: false,
                frame_index,
                accumulate: false,
            };
            let st = pt.render_frame(W, H, &params(wet), &cfg, &mut out).unwrap();
            (out, st.trace_ms)
        };
        render(0, false);
        let (raw, ms) = render(1, false);
        assert_eq!(
            hash(&raw),
            hash(&render(1, false).0),
            "{name} is not deterministic"
        );
        // The denoised frame also covers the albedo, normal and motion guides.
        let (denoised, _) = render(1, true);
        for (kind, buf) in [("raw", raw), ("denoised", denoised)] {
            println!("{name}-{kind}: {:016x} trace {ms:.2} ms", hash(&buf));
            let file = format!("{name}-{kind}.rgba16f");
            if let Some(dir) = &dump {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(dir.join(&file), bytemuck::cast_slice(&buf)).unwrap();
            }
            if let Some(dir) = &compare {
                let old = std::fs::read(dir.join(&file)).unwrap();
                let old: Vec<u16> = bytemuck::pod_collect_to_vec(&old);
                assert_eq!(old.len(), buf.len(), "{file} has another size");
                let changed = changed_pixels(&old, &buf);
                println!("  {changed} of {} pixels changed by over 1%", W * H);
                // Compilers round differently, and the denoiser spreads that
                // to neighbours. A real change moves far more pixels.
                let limit = if kind == "raw" { 1000 } else { 200 };
                if changed > (W * H) as usize / limit {
                    failed.push(file);
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "frames differ from the reference: {failed:?}"
    );
}
