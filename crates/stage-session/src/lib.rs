//! Headless Stage session engine, offscreen scene renderer, replay feeder,
//! and bundled FFmpeg helper shared by `stage-gui` and `stage-resolve-worker`.

mod live_faces;
mod live_world;
pub mod offscreen_scene;
mod replay_feed;
pub mod session;
pub mod video_tools;

pub use session::{SessionEngine, enabled_extra_pack_paths};
