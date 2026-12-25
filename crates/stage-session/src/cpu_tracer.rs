//! The path tracer for computers without a supported graphics card.

use stage_embree::EmbreePathTracer;
use stage_render::{AtlasUpload, PathTracerBackend, StageRenderer, build_demo_citadel_chunks};

/// Attaches the CPU path tracer if no other one is available, or if the environment variable
/// `STAGE_PATH_TRACER` is `cpu`. `demo` fills it with the scene of a new project.
pub fn attach_cpu_path_tracer(renderer: &mut StageRenderer, demo: bool) {
    let forced = std::env::var("STAGE_PATH_TRACER").is_ok_and(|v| v.eq_ignore_ascii_case("cpu"));
    if renderer.supports_path_tracing() && !forced {
        return;
    }
    let made = EmbreePathTracer::new().and_then(|mut pt| {
        if demo {
            pt.upload_atlas(&AtlasUpload::default_procedural())?;
            for chunk in build_demo_citadel_chunks() {
                pt.upsert_chunk(&chunk)?;
            }
        }
        Ok(pt)
    });
    match made {
        Ok(pt) => {
            tracing::info!("Attached {}", pt.name());
            renderer.set_path_tracer(Some(Box::new(pt)));
        }
        Err(err) => tracing::warn!("CPU path tracer unavailable: {err:#}"),
    }
}
