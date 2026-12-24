//! Command-line argument parsing for Stage.

use std::path::PathBuf;

use stage_ui::ThemePreset;

pub(crate) struct CliArgs {
    pub theme: ThemePreset,
    pub open_export_modal: bool,
    pub open_mub_modal: bool,
    pub jump_player: bool,
    pub export_codec: Option<stage_types::VideoCodec>,
    pub screenshot_path: Option<PathBuf>,
    pub open_zip: Option<PathBuf>,
    pub open_dir: Option<PathBuf>,
    pub open_project: Option<PathBuf>,
    pub benchmark: Option<PathBuf>,
    pub benchmark_radius: u32,
    pub benchmark_vram_mb: Option<u32>,
    pub open_world: Option<PathBuf>,
}

pub(crate) fn parse_cli_args() -> CliArgs {
    let mut theme = ThemePreset::SynthTerminal;
    let mut open_export_modal = false;
    let mut open_mub_modal = false;
    let mut jump_player = false;
    let mut export_codec = None;
    let mut screenshot_path = None;
    let mut open_zip = None;
    let mut open_dir = None;
    let mut open_project = None;
    let mut benchmark = None;
    let mut benchmark_radius = 64;
    let mut benchmark_vram_mb = None;
    let mut open_world = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--theme" => {
                if let Some(val) = args.next() {
                    theme = ThemePreset::from_id(&val);
                }
            }
            "--modal" => {
                if let Some(val) = args.next() {
                    if val.eq_ignore_ascii_case("export") {
                        open_export_modal = true;
                    } else if val.eq_ignore_ascii_case("mub") || val.eq_ignore_ascii_case("import")
                    {
                        open_mub_modal = true;
                    }
                }
            }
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
                        _ => None,
                    };
                }
            }
            "--screenshot" => {
                if let Some(val) = args.next() {
                    screenshot_path = Some(PathBuf::from(val));
                }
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
            _ => {}
        }
    }

    CliArgs {
        theme,
        open_export_modal,
        open_mub_modal,
        jump_player,
        export_codec,
        screenshot_path,
        open_zip,
        open_dir,
        open_project,
        benchmark,
        benchmark_radius,
        benchmark_vram_mb,
        open_world,
    }
}
