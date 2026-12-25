//! Command-line argument parsing for Stage.

use stage_types::{PreviewMode, RenderMode};
use std::path::PathBuf;

use stage_ui::ThemePreset;
use stage_ui_inspector::InspectorTab;
use stage_ui_left_rail::LeftTab;

/// When `--screenshot` takes its picture.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum CaptureWhen {
    /// While the project can be edited but its scene is still loading.
    Loading,
    #[default]
    Ready,
    /// Once all terrain has reached the graphics card.
    Settled,
}

#[derive(Default)]
pub(crate) struct CliArgs {
    /// Overrides the saved theme for this run.
    pub theme: Option<ThemePreset>,
    pub open_export_modal: bool,
    pub open_render_queue: bool,
    /// Lets agents and scripts connect during this run.
    pub automation: bool,
    pub open_mub_modal: bool,
    pub open_preferences: bool,
    /// Overrides how the viewport renders, for this run.
    pub preview: Option<(PreviewMode, RenderMode)>,
    pub final_preview: bool,
    pub jump_player: bool,
    pub export_codec: Option<stage_types::VideoCodec>,
    pub screenshot_path: Option<PathBuf>,
    pub capture_when: CaptureWhen,
    pub left_tab: Option<LeftTab>,
    pub inspector_tab: Option<InspectorTab>,
    pub open_zip: Option<PathBuf>,
    pub open_dir: Option<PathBuf>,
    pub open_project: Option<PathBuf>,
    pub benchmark: Option<PathBuf>,
    pub benchmark_radius: u32,
    pub benchmark_vram_mb: Option<u32>,
    pub open_world: Option<PathBuf>,
    /// Fixed window size in points, for repeatable screenshots.
    pub window_size: Option<[f32; 2]>,
    pub ui_scale: Option<f32>,
}

pub(crate) fn parse_cli_args() -> CliArgs {
    let mut theme = None;
    let mut open_export_modal = false;
    let mut open_render_queue = false;
    let mut automation = false;
    let mut open_mub_modal = false;
    let mut open_preferences = false;
    let mut preview = None;
    let mut final_preview = false;
    let mut jump_player = false;
    let mut export_codec = None;
    let mut screenshot_path = None;
    let mut capture_when = CaptureWhen::default();
    let mut left_tab = None;
    let mut inspector_tab = None;
    let mut open_zip = None;
    let mut open_dir = None;
    let mut open_project = None;
    let mut benchmark = None;
    let mut benchmark_radius = 64;
    let mut benchmark_vram_mb = None;
    let mut open_world = None;
    let mut window_size = None;
    let mut ui_scale = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--theme" => {
                if let Some(val) = args.next() {
                    theme = Some(ThemePreset::from_id(&val));
                }
            }
            "--automation" => automation = true,
            "--modal" => {
                if let Some(val) = args.next() {
                    if val.eq_ignore_ascii_case("export") {
                        open_export_modal = true;
                    } else if val.eq_ignore_ascii_case("queue") {
                        open_render_queue = true;
                    } else if val.eq_ignore_ascii_case("mub") || val.eq_ignore_ascii_case("import")
                    {
                        open_mub_modal = true;
                    } else if val.eq_ignore_ascii_case("preferences") {
                        open_preferences = true;
                    }
                }
            }
            "--preview" => {
                preview = match args.next().as_deref() {
                    Some("auto") => Some((PreviewMode::Automatic, RenderMode::Raster)),
                    Some("trace") => Some((PreviewMode::PathTracing, RenderMode::PathTracing)),
                    Some("raster") => Some((PreviewMode::Manual, RenderMode::Raster)),
                    Some("rays") => Some((PreviewMode::Manual, RenderMode::RayTracing)),
                    _ => None,
                };
            }
            "--final-preview" => final_preview = true,
            "--jump-player" => {
                jump_player = true;
            }
            "--codec" => {
                if let Some(val) = args.next() {
                    export_codec = match val.to_ascii_lowercase().as_str() {
                        "h264" => Some(stage_types::VideoCodec::H264),
                        "hevc" | "h265" => Some(stage_types::VideoCodec::Hevc),
                        "av1" => Some(stage_types::VideoCodec::Av1),
                        "prores" | "prores422" => Some(stage_types::VideoCodec::ProRes422),
                        "prores4444" => Some(stage_types::VideoCodec::ProRes4444),
                        "png" => Some(stage_types::VideoCodec::PngSequence),
                        "exr" => Some(stage_types::VideoCodec::ExrSequence),
                        _ => None,
                    };
                }
            }
            "--screenshot" => {
                if let Some(val) = args.next() {
                    screenshot_path = Some(PathBuf::from(val));
                }
            }
            "--tab" => {
                // Tab names are unique apart from "Look" and "Looks".
                let name = args.next().unwrap_or_default();
                let matches = |label: &str| label.eq_ignore_ascii_case(&name);
                left_tab = LeftTab::ALL
                    .into_iter()
                    .find_map(|(tab, label, _)| matches(label).then_some(tab))
                    .or(left_tab);
                inspector_tab = InspectorTab::ALL_TABS
                    .into_iter()
                    .find_map(|(tab, label, _)| matches(label).then_some(tab))
                    .or(inspector_tab);
            }
            "--capture" => {
                capture_when = match args.next().as_deref() {
                    Some("loading") => CaptureWhen::Loading,
                    Some("settled") => CaptureWhen::Settled,
                    _ => CaptureWhen::Ready,
                };
            }
            "--open" => {
                if let Some(val) = args.next() {
                    open_zip = Some(PathBuf::from(val));
                }
            }
            "--open-dir" => {
                if let Some(val) = args.next() {
                    open_dir = Some(PathBuf::from(val));
                }
            }
            "--project" => {
                if let Some(val) = args.next() {
                    open_project = Some(PathBuf::from(val));
                }
            }
            "--benchmark-radius" => {
                benchmark_radius = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(64)
                    .max(1);
            }
            "--benchmark-vram" => benchmark_vram_mb = args.next().and_then(|v| v.parse().ok()),
            "--benchmark-viewport" => benchmark = args.next().map(PathBuf::from),
            "--world" => {
                open_world = args.next().map(PathBuf::from);
            }
            "--size" => window_size = args.next().and_then(|val| parse_size(&val)),
            "--ui-scale" => {
                ui_scale = args
                    .next()
                    .and_then(|val| val.parse().ok())
                    .filter(|scale| (0.5..=4.0).contains(scale));
            }
            _ => {}
        }
    }

    CliArgs {
        theme,
        open_export_modal,
        open_render_queue,
        automation,
        open_mub_modal,
        open_preferences,
        preview,
        final_preview,
        jump_player,
        export_codec,
        screenshot_path,
        capture_when,
        left_tab,
        inspector_tab,
        open_zip,
        open_dir,
        open_project,
        benchmark,
        benchmark_radius,
        benchmark_vram_mb,
        open_world,
        window_size,
        ui_scale,
    }
}

fn parse_size(text: &str) -> Option<[f32; 2]> {
    let (width, height) = text.split_once(['x', 'X'])?;
    let size = [width.trim().parse().ok()?, height.trim().parse().ok()?];
    size.iter()
        .all(|side: &f32| (320.0..=16384.0).contains(side))
        .then_some(size)
}

#[cfg(test)]
mod tests {
    use super::parse_size;

    #[test]
    fn window_sizes_are_parsed_and_checked() {
        assert_eq!(parse_size("1280x720"), Some([1280.0, 720.0]));
        assert_eq!(parse_size("1280"), None);
        assert_eq!(parse_size("NaNx720"), None);
        assert_eq!(parse_size("1x1"), None);
    }
}
