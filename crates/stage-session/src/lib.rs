//! Headless Stage session engine, offscreen scene renderer, replay feeder,
//! and bundled FFmpeg helper shared by `stage-gui` and `stage-resolve-worker`.

mod live_faces;
mod live_preview;
mod live_world;
mod loader;
pub mod offscreen_scene;
mod replay_feed;
pub mod session;
mod still;
pub mod video_tools;

pub use loader::{LoadEvent, LoadPhase, LoadedScene, SceneAssets, SceneLoad};
pub use session::{SessionEngine, enabled_extra_pack_paths};
pub use still::{CachedAssets, StillEvent, StillImage, StillJob, StillPhase, render_still};
