//! Path tracer for the processor, built on Intel Embree. It works without any particular graphics
//! card and shares its look with the other backends through `stage-render/native/pt/pt_core.h`.
//!
//! It has no denoiser and always renders at full size, so `PathTracerConfig::denoise`, `temporal`
//! and `upscale_2x` have no effect.

#[cfg(feature = "embree-cpu")]
mod backend;
#[cfg(feature = "embree-cpu")]
mod post;

#[cfg(feature = "embree-cpu")]
pub use backend::EmbreePathTracer;
