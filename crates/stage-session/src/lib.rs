//! Headless Stage session engine, offscreen scene renderer, replay feeder,
//! and bundled FFmpeg helper shared by `stage-gui` and `stage-resolve-worker`.

#[cfg(feature = "embree-cpu")]
mod cpu_tracer;
mod live_faces;
mod live_preview;
mod live_world;
mod loader;
mod lut_cache;
pub mod offscreen_scene;
mod overlay;
pub mod recordings;
pub mod render_queue;
mod replay_feed;
pub mod session;
pub mod still;
pub mod video_export;
pub mod video_tools;

#[cfg(feature = "embree-cpu")]
pub use cpu_tracer::attach_cpu_path_tracer;
pub use loader::{LoadEvent, LoadPhase, LoadedScene, SceneAssets, SceneLoad};
pub use overlay::{Canvas, OverlayPainter};
pub use recordings::{Reading, Recordings};
pub use session::{SessionEngine, enabled_extra_pack_paths};
pub use stage_assets::TextPainter;
pub use stage_replay::survey::{PlayerTrail, Survey};
pub use still::{CachedAssets, StillEvent, StillImage, StillJob, StillPhase, render_still};
