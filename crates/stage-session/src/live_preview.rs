//! Chooses the renderer of each viewport frame.

use std::time::{Duration, Instant};

use stage_render::LiveBackends;
use stage_types::{CameraPose, PreviewMode, PreviewSettings, RenderMode};

/// How long the view has to rest before the path tracer takes over.
const STILL: Duration = Duration::from_millis(250);

/// Filling a renderer with terrain takes at least this long to show up as work.
const FILL: Duration = Duration::from_millis(600);

pub(crate) struct LivePreview {
    /// Renderers whose geometry is kept up to date, once terrain is loaded.
    backends: Option<LiveBackends>,
    /// A renderer that is still getting the terrain the other one already has.
    filling: Option<(RenderMode, Instant)>,
    view: Option<(CameraPose, f64)>,
    moved: Instant,
    renderer: RenderMode,
    waiting: bool,
}

/// What has to happen before the next uploads.
#[derive(Debug, PartialEq)]
pub(crate) struct BackendChange {
    pub clear: LiveBackends,
    /// All terrain has to be sent again, because a renderer starts out empty.
    pub refill: bool,
}

impl Default for LivePreview {
    fn default() -> Self {
        Self {
            backends: None,
            filling: None,
            view: None,
            moved: Instant::now(),
            renderer: RenderMode::Raster,
            waiting: false,
        }
    }
}

impl LivePreview {
    /// The renderer of the last frame.
    pub fn renderer(&self) -> RenderMode {
        self.renderer
    }

    /// The path tracer takes over soon without any input.
    pub fn waiting(&self) -> bool {
        self.waiting
    }

    pub fn forget_terrain(&mut self) {
        self.backends = None;
        self.filling = None;
    }

    pub fn backends(&self) -> LiveBackends {
        self.backends.unwrap_or(LiveBackends {
            raster: true,
            path_tracer: true,
        })
    }

    /// Terrain is only kept in the renderers that the settings can bring on screen.
    pub fn update_backends(
        &mut self,
        settings: &PreviewSettings,
        can_trace: bool,
        now: Instant,
    ) -> Option<BackendChange> {
        let automatic = settings.mode == PreviewMode::Automatic;
        let traced = can_trace && (automatic || wanted(settings) == RenderMode::PathTracing);
        let next = LiveBackends {
            raster: automatic || !traced,
            path_tracer: traced,
        };
        let old = self.backends.replace(next)?;
        if old == next {
            return None;
        }
        let added = LiveBackends {
            raster: next.raster && !old.raster,
            path_tracer: next.path_tracer && !old.path_tracer,
        };
        self.filling = match (automatic, added.raster, added.path_tracer) {
            (true, true, false) => Some((RenderMode::Raster, now)),
            (true, false, true) => Some((RenderMode::PathTracing, now)),
            _ => None,
        };
        Some(BackendChange {
            clear: LiveBackends {
                raster: !next.raster,
                path_tracer: !next.path_tracer,
            },
            refill: added.raster || added.path_tracer,
        })
    }

    /// `streaming` tells whether terrain is still on its way to the graphics card.
    pub fn choose(
        &mut self,
        settings: &PreviewSettings,
        can_trace: bool,
        view: (CameraPose, f64),
        streaming: bool,
        now: Instant,
    ) -> RenderMode {
        if self.view.replace(view) != Some(view) {
            self.moved = now;
        }
        if self
            .filling
            .is_some_and(|(_, since)| !streaming && now.duration_since(since) >= FILL)
        {
            self.filling = None;
        }
        self.waiting = false;
        self.renderer = match settings.mode {
            PreviewMode::Automatic if can_trace => {
                let still = now.duration_since(self.moved) >= STILL;
                self.waiting = !still;
                match self.filling {
                    Some((RenderMode::Raster, _)) => RenderMode::PathTracing,
                    Some(_) => RenderMode::Raster,
                    None if still => RenderMode::PathTracing,
                    None => RenderMode::Raster,
                }
            }
            PreviewMode::Automatic => RenderMode::Raster,
            _ => match wanted(settings) {
                RenderMode::PathTracing if !can_trace => RenderMode::Raster,
                renderer => renderer,
            },
        };
        self.renderer
    }
}

fn wanted(settings: &PreviewSettings) -> RenderMode {
    match settings.mode {
        PreviewMode::Manual => settings.renderer,
        _ => RenderMode::PathTracing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_types::FlyCamState;

    fn settings(mode: PreviewMode, renderer: RenderMode) -> PreviewSettings {
        PreviewSettings {
            mode,
            renderer,
            ..Default::default()
        }
    }

    fn view(yaw_deg: f32) -> (CameraPose, f64) {
        let pose = FlyCamState::default().pose();
        (CameraPose { yaw_deg, ..pose }, 0.0)
    }

    #[test]
    fn automatic_traces_only_while_the_view_rests() {
        let auto = settings(PreviewMode::Automatic, RenderMode::RayTracing);
        let mut live = LivePreview::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut show = |view, ms, can| live.choose(&auto, can, view, false, at(ms));
        assert_eq!(show(view(0.0), 0, true), RenderMode::Raster);
        assert_eq!(show(view(1.0), 200, true), RenderMode::Raster);
        assert_eq!(show(view(1.0), 400, true), RenderMode::Raster);
        assert_eq!(show(view(1.0), 460, true), RenderMode::PathTracing);
        // Playing moves the view too.
        assert_eq!(show((view(1.0).0, 0.1), 470, true), RenderMode::Raster);
        // Nothing to switch to without a path tracer.
        assert_eq!(show((view(1.0).0, 0.1), 9000, false), RenderMode::Raster);
    }

    #[test]
    fn the_other_modes_ignore_movement() {
        let mut live = LivePreview::default();
        let now = Instant::now();
        let always = settings(PreviewMode::PathTracing, RenderMode::Raster);
        assert_eq!(
            live.choose(&always, true, view(0.0), false, now),
            RenderMode::PathTracing
        );
        assert_eq!(
            live.choose(&always, false, view(1.0), false, now),
            RenderMode::Raster
        );
        for renderer in [
            RenderMode::Raster,
            RenderMode::RayTracing,
            RenderMode::PathTracing,
        ] {
            let manual = settings(PreviewMode::Manual, renderer);
            assert_eq!(live.choose(&manual, true, view(2.0), false, now), renderer);
            assert!(!live.waiting());
        }
    }

    #[test]
    fn switching_to_automatic_keeps_the_old_picture_until_the_new_renderer_has_terrain() {
        let mut live = LivePreview::default();
        let now = Instant::now();
        let later = |ms| now + Duration::from_millis(ms);
        let always = settings(PreviewMode::PathTracing, RenderMode::Raster);
        let auto = settings(PreviewMode::Automatic, RenderMode::Raster);
        assert_eq!(live.update_backends(&always, true, now), None);
        let change = live.update_backends(&auto, true, now).unwrap();
        assert!(change.refill && !change.clear.raster && !change.clear.path_tracer);
        for (ms, streaming, expected) in [
            (10, false, RenderMode::PathTracing),
            (900, true, RenderMode::PathTracing),
            (1000, false, RenderMode::Raster),
        ] {
            let moving = view(ms as f32);
            assert_eq!(
                live.choose(&auto, true, moving, streaming, later(ms)),
                expected
            );
        }
        // Going back only frees memory.
        let change = live.update_backends(&always, true, later(1100)).unwrap();
        assert!(change.clear.raster && !change.refill);
    }
}
