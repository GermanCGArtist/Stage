//! How the viewport shows a project while it is edited. Exports never read these settings.

use serde::{Deserialize, Serialize};

use crate::{LookSettings, PathTracerSettings, RenderMode, StageProject, WorldRenderSettings};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PreviewMode {
    /// Raster while the camera moves, path tracing once it stops.
    #[default]
    Automatic,
    PathTracing,
    /// Always the renderer chosen in [`PreviewSettings::renderer`].
    Manual,
}

impl PreviewMode {
    pub const ALL: [(Self, &'static str, &'static str); 3] = [
        (
            Self::Automatic,
            "Automatic",
            "Raster while the camera moves, path tracing when it stops",
        ),
        (
            Self::PathTracing,
            "Always path trace",
            "Path tracing even while the camera moves",
        ),
        (Self::Manual, "Manual", "Keep the renderer chosen below"),
    ];
}

/// The part of the path tracer that trades speed for noise. How the picture looks, such as depth
/// of field, stays in [`LookSettings::path_tracer`] and is the same in the export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TraceQuality {
    pub denoiser: bool,
    pub upscale_2x: bool,
    pub denoise_still: bool,
    pub max_bounces: u32,
    pub spp_per_pass: u32,
    pub max_samples: u32,
    pub adaptive_sampling: bool,
    pub adaptive_threshold: f32,
    pub volumetric_fog_steps: u32,
}

impl From<PathTracerSettings> for TraceQuality {
    fn from(settings: PathTracerSettings) -> Self {
        Self {
            denoiser: settings.denoiser,
            upscale_2x: settings.upscale_2x,
            denoise_still: settings.denoise_still,
            max_bounces: settings.max_bounces,
            spp_per_pass: settings.spp_per_pass,
            max_samples: settings.max_samples,
            adaptive_sampling: settings.adaptive_sampling,
            adaptive_threshold: settings.adaptive_threshold,
            volumetric_fog_steps: settings.volumetric_fog_steps,
        }
    }
}

impl Default for TraceQuality {
    fn default() -> Self {
        PathTracerSettings::default().into()
    }
}

impl TraceQuality {
    pub fn apply_to(self, settings: &mut PathTracerSettings) {
        *settings = PathTracerSettings {
            denoiser: self.denoiser,
            upscale_2x: self.upscale_2x,
            denoise_still: self.denoise_still,
            max_bounces: self.max_bounces,
            spp_per_pass: self.spp_per_pass,
            max_samples: self.max_samples,
            adaptive_sampling: self.adaptive_sampling,
            adaptive_threshold: self.adaptive_threshold,
            volumetric_fog_steps: self.volumetric_fog_steps,
            ..*settings
        };
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PreviewSettings {
    pub mode: PreviewMode,
    /// Used when `mode` is manual.
    pub renderer: RenderMode,
    pub path_tracer: TraceQuality,
    /// Terrain distances, detail and memory of the viewport.
    pub world: WorldRenderSettings,
}

impl PreviewSettings {
    /// A preview that starts out with the quality of the export.
    pub fn like_export(look: &LookSettings, world: &WorldRenderSettings) -> Self {
        Self {
            mode: PreviewMode::default(),
            renderer: look.renderer,
            path_tracer: look.path_tracer.into(),
            world: world.clone(),
        }
    }
}

impl StageProject {
    /// Gives the export the renderer quality and terrain detail of the preview.
    pub fn export_like_preview(&mut self) {
        self.look.renderer = match self.preview.mode {
            PreviewMode::Manual => self.preview.renderer,
            _ => RenderMode::PathTracing,
        };
        self.preview
            .path_tracer
            .apply_to(&mut self.look.path_tracer);
        self.world.clone_from(&self.preview.world);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_from_before_the_split_preview_like_they_export() {
        let dir = std::env::temp_dir().join(format!("stage-preview-{}", std::process::id()));
        let path = dir.join("old.stage.json");
        let mut project = StageProject::demo_citadel();
        project.look.renderer = RenderMode::RayTracing;
        project.look.path_tracer.max_samples = 32;
        project.world.render_distance_chunks = 77;
        let mut json = serde_json::to_value(&project).unwrap();
        json.as_object_mut().unwrap().remove("preview").unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, json.to_string()).unwrap();

        let mut loaded = StageProject::load_from_file(&path).unwrap();
        assert_eq!(loaded.preview.mode, PreviewMode::Automatic);
        assert_eq!(loaded.preview.renderer, RenderMode::RayTracing);
        assert_eq!(loaded.preview.path_tracer.max_samples, 32);
        assert_eq!(loaded.preview.world.render_distance_chunks, 77);

        // From here on they are separate, also after saving.
        loaded.preview.world.render_distance_chunks = 12;
        loaded.preview.mode = PreviewMode::Manual;
        loaded.save_to_file(&path).unwrap();
        let again = StageProject::load_from_file(&path).unwrap();
        assert_eq!(again.preview, loaded.preview);
        assert_eq!(again.world, project.world);
        assert_eq!(again.look, project.look);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn preview_quality_leaves_the_look_of_the_path_tracer_alone() {
        let mut settings = PathTracerSettings {
            dof_enabled: true,
            caustics_strength: 1.5,
            ..Default::default()
        };
        let quality = TraceQuality {
            max_bounces: 1,
            ..Default::default()
        };
        quality.apply_to(&mut settings);
        assert_eq!(settings.max_bounces, 1);
        assert!(settings.dof_enabled);
        assert_eq!(settings.caustics_strength, 1.5);
    }
}
