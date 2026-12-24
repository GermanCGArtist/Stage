//! ModsUndBots-matched 4-theme terminal design system adapted for Stage.
//! Zero-radius sharp 1px borders, monospace typography, GPU-tiled 16x16 dot-grid,
//! semantic color roles, discrete pixel meters, and custom Stage aperture pixel emblem.

use std::sync::Arc;

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily, IconData, Id,
    Margin, Pos2, Rect, Response, Sense, Shadow, Shape, Stroke, StrokeKind, TextureFilter,
    TextureHandle, TextureOptions, TextureWrapMode, Vec2, epaint::RectShape,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemePreset {
    #[default]
    SynthTerminal,
    GruvboxPixel,
    TokyoNight,
    DraftingPaper,
}

impl ThemePreset {
    pub const ALL: [Self; 4] = [
        Self::SynthTerminal,
        Self::GruvboxPixel,
        Self::TokyoNight,
        Self::DraftingPaper,
    ];

    #[allow(dead_code)]
    pub const fn id(self) -> &'static str {
        match self {
            Self::SynthTerminal => "synth_terminal",
            Self::GruvboxPixel => "gruvbox_pixel",
            Self::TokyoNight => "tokyo_night",
            Self::DraftingPaper => "drafting_paper",
        }
    }

    pub fn from_id(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "gruvbox_pixel" | "gruvbox" => Self::GruvboxPixel,
            "tokyo_night" | "tokyo" => Self::TokyoNight,
            "drafting_paper" | "paper" => Self::DraftingPaper,
            _ => Self::SynthTerminal,
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::SynthTerminal => "SYNTH",
            Self::GruvboxPixel => "GRUV",
            Self::TokyoNight => "TOKYO",
            Self::DraftingPaper => "PAPER",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::SynthTerminal => "SYNTH TERMINAL",
            Self::GruvboxPixel => "GRUVBOX PIXEL",
            Self::TokyoNight => "TOKYO NIGHT",
            Self::DraftingPaper => "DRAFTING PAPER",
        }
    }

    pub const fn is_light(self) -> bool {
        matches!(self, Self::DraftingPaper)
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonTone {
    Cta,
    Secondary,
    Subtle,
    Focus,
    Mr,
    Cf,
    Meta,
    Bot,
    Player,
    Warn,
    Danger,
}

#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub preset: ThemePreset,

    // Surfaces & structural lines
    pub bg: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub raised: Color32,
    pub hover: Color32,
    pub border: Color32,
    pub border_hi: Color32,
    pub dot: Color32,

    // Ink / typography
    pub ink: Color32,
    pub ink_dim: Color32,
    pub ink_muted: Color32,

    // 8 Semantic Roles (+ *_bg)
    pub focus: Color32,
    pub focus_bg: Color32,
    pub on_focus: Color32,

    pub cta_bg: Color32,
    pub cta_fg: Color32,

    pub bot: Color32,
    pub bot_bg: Color32,

    pub player: Color32,
    pub player_bg: Color32,

    pub mr: Color32,
    pub mr_bg: Color32,

    pub cf: Color32,
    pub cf_bg: Color32,

    pub warn: Color32,
    pub warn_bg: Color32,

    pub meta: Color32,
    pub meta_bg: Color32,

    pub danger: Color32,
    pub danger_bg: Color32,
}

pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let pr = ((r as u16 * a as u16) / 255) as u8;
    let pg = ((g as u16 * a as u16) / 255) as u8;
    let pb = ((b as u16 * a as u16) / 255) as u8;
    Color32::from_rgba_premultiplied(pr, pg, pb, a)
}

pub fn with_alpha(c: Color32, a: u8) -> Color32 {
    rgba(c.r(), c.g(), c.b(), a)
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    Color32::from_rgba_premultiplied(
        (a.r() as f32 * inv + b.r() as f32 * t).round() as u8,
        (a.g() as f32 * inv + b.g() as f32 * t).round() as u8,
        (a.b() as f32 * inv + b.b() as f32 * t).round() as u8,
        (a.a() as f32 * inv + b.a() as f32 * t).round() as u8,
    )
}

impl Palette {
    pub const fn for_preset(preset: ThemePreset) -> Self {
        match preset {
            ThemePreset::SynthTerminal => Self {
                preset,
                bg: Color32::from_rgb(12, 14, 20),
                panel: Color32::from_rgb(17, 20, 29),
                surface: Color32::from_rgb(22, 27, 38),
                raised: Color32::from_rgb(29, 36, 51),
                hover: Color32::from_rgb(37, 46, 66),
                border: Color32::from_rgb(39, 48, 67),
                border_hi: Color32::from_rgb(59, 72, 99),
                dot: rgba(165, 180, 210, 20),

                ink: Color32::from_rgb(237, 241, 248),
                ink_dim: Color32::from_rgb(168, 179, 199),
                ink_muted: Color32::from_rgb(125, 138, 161),

                focus: Color32::from_rgb(129, 140, 248),
                focus_bg: rgba(129, 140, 248, 31),
                on_focus: Color32::from_rgb(11, 14, 23),

                cta_bg: Color32::from_rgb(237, 241, 248),
                cta_fg: Color32::from_rgb(12, 14, 20),

                bot: Color32::from_rgb(192, 132, 252),
                bot_bg: rgba(192, 132, 252, 31),

                player: Color32::from_rgb(56, 189, 248),
                player_bg: rgba(56, 189, 248, 31),

                mr: Color32::from_rgb(34, 211, 126),
                mr_bg: rgba(34, 211, 126, 28),

                cf: Color32::from_rgb(249, 115, 22),
                cf_bg: rgba(249, 115, 22, 31),

                warn: Color32::from_rgb(245, 183, 49),
                warn_bg: rgba(245, 183, 49, 31),

                meta: Color32::from_rgb(226, 188, 122),
                meta_bg: rgba(226, 188, 122, 28),

                danger: Color32::from_rgb(244, 91, 105),
                danger_bg: rgba(244, 91, 105, 31),
            },
            ThemePreset::GruvboxPixel => Self {
                preset,
                bg: Color32::from_rgb(22, 20, 18),
                panel: Color32::from_rgb(29, 27, 24),
                surface: Color32::from_rgb(37, 34, 30),
                raised: Color32::from_rgb(48, 43, 38),
                hover: Color32::from_rgb(60, 54, 48),
                border: Color32::from_rgb(60, 53, 46),
                border_hi: Color32::from_rgb(87, 77, 67),
                dot: rgba(235, 219, 178, 18),

                ink: Color32::from_rgb(242, 229, 188),
                ink_dim: Color32::from_rgb(199, 184, 153),
                ink_muted: Color32::from_rgb(155, 141, 118),

                focus: Color32::from_rgb(131, 165, 152),
                focus_bg: rgba(131, 165, 152, 33),
                on_focus: Color32::from_rgb(22, 20, 18),

                cta_bg: Color32::from_rgb(242, 229, 188),
                cta_fg: Color32::from_rgb(22, 20, 18),

                bot: Color32::from_rgb(211, 134, 155),
                bot_bg: rgba(211, 134, 155, 33),

                player: Color32::from_rgb(108, 182, 200),
                player_bg: rgba(108, 182, 200, 33),

                mr: Color32::from_rgb(169, 182, 101),
                mr_bg: rgba(169, 182, 101, 33),

                cf: Color32::from_rgb(254, 128, 25),
                cf_bg: rgba(254, 128, 25, 33),

                warn: Color32::from_rgb(250, 189, 47),
                warn_bg: rgba(250, 189, 47, 33),

                meta: Color32::from_rgb(216, 166, 87),
                meta_bg: rgba(216, 166, 87, 31),

                danger: Color32::from_rgb(251, 73, 52),
                danger_bg: rgba(251, 73, 52, 33),
            },
            ThemePreset::TokyoNight => Self {
                preset,
                bg: Color32::from_rgb(14, 17, 27),
                panel: Color32::from_rgb(19, 23, 36),
                surface: Color32::from_rgb(24, 29, 46),
                raised: Color32::from_rgb(32, 39, 61),
                hover: Color32::from_rgb(41, 50, 78),
                border: Color32::from_rgb(41, 49, 74),
                border_hi: Color32::from_rgb(62, 74, 110),
                dot: rgba(122, 162, 247, 20),

                ink: Color32::from_rgb(228, 236, 250),
                ink_dim: Color32::from_rgb(164, 177, 208),
                ink_muted: Color32::from_rgb(122, 136, 168),

                focus: Color32::from_rgb(122, 162, 247),
                focus_bg: rgba(122, 162, 247, 33),
                on_focus: Color32::from_rgb(11, 15, 26),

                cta_bg: Color32::from_rgb(122, 162, 247),
                cta_fg: Color32::from_rgb(11, 15, 26),

                bot: Color32::from_rgb(187, 154, 247),
                bot_bg: rgba(187, 154, 247, 33),

                player: Color32::from_rgb(125, 207, 255),
                player_bg: rgba(125, 207, 255, 31),

                mr: Color32::from_rgb(79, 214, 190),
                mr_bg: rgba(79, 214, 190, 31),

                cf: Color32::from_rgb(255, 158, 100),
                cf_bg: rgba(255, 158, 100, 33),

                warn: Color32::from_rgb(224, 175, 104),
                warn_bg: rgba(224, 175, 104, 33),

                meta: Color32::from_rgb(207, 201, 194),
                meta_bg: rgba(207, 201, 194, 26),

                danger: Color32::from_rgb(247, 118, 142),
                danger_bg: rgba(247, 118, 142, 33),
            },
            ThemePreset::DraftingPaper => Self {
                preset,
                bg: Color32::from_rgb(243, 241, 234),
                panel: Color32::from_rgb(234, 230, 220),
                surface: Color32::from_rgb(250, 248, 243),
                raised: Color32::from_rgb(228, 223, 211),
                hover: Color32::from_rgb(218, 212, 197),
                border: Color32::from_rgb(206, 199, 183),
                border_hi: Color32::from_rgb(171, 162, 142),
                dot: rgba(23, 26, 33, 20),

                ink: Color32::from_rgb(23, 26, 33),
                ink_dim: Color32::from_rgb(68, 77, 92),
                ink_muted: Color32::from_rgb(98, 107, 123),

                focus: Color32::from_rgb(59, 91, 219),
                focus_bg: rgba(59, 91, 219, 26),
                on_focus: Color32::from_rgb(250, 248, 243),

                cta_bg: Color32::from_rgb(23, 26, 33),
                cta_fg: Color32::from_rgb(250, 248, 243),

                bot: Color32::from_rgb(142, 60, 224),
                bot_bg: rgba(142, 60, 224, 26),

                player: Color32::from_rgb(2, 132, 199),
                player_bg: rgba(2, 132, 199, 26),

                mr: Color32::from_rgb(15, 140, 88),
                mr_bg: rgba(15, 140, 88, 26),

                cf: Color32::from_rgb(217, 83, 30),
                cf_bg: rgba(217, 83, 30, 26),

                warn: Color32::from_rgb(176, 109, 0),
                warn_bg: rgba(176, 109, 0, 28),

                meta: Color32::from_rgb(138, 101, 38),
                meta_bg: rgba(138, 101, 38, 26),

                danger: Color32::from_rgb(201, 42, 56),
                danger_bg: rgba(201, 42, 56, 26),
            },
        }
    }

    pub const fn on_solid(self) -> Color32 {
        if self.preset.is_light() {
            Color32::from_rgb(250, 248, 243)
        } else {
            Color32::from_rgb(9, 11, 14)
        }
    }

    /// Semantic accent color for clip/camera color slots.
    pub const fn slot_color(self, slot: u8) -> (Color32, Color32) {
        match slot % 4 {
            0 => (self.player, self.player_bg),
            1 => (self.bot, self.bot_bg),
            2 => (self.mr, self.mr_bg),
            _ => (self.cf, self.cf_bg),
        }
    }
}

fn install_terminal_fonts_once(ctx: &egui::Context) {
    let key = Id::new("stage_terminal_fonts_installed_v1");
    if ctx.data(|d| d.get_temp::<bool>(key)).unwrap_or(false) {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(key, true));

    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\JetBrainsMono-Regular.ttf",
            r"C:\Windows\Fonts\CascadiaMono.ttf",
            r"C:\Windows\Fonts\consola.ttf",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/Library/Fonts/JetBrainsMono-Regular.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ]
    };

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = FontDefinitions::default();
            fonts.font_data.insert(
                "stage_mono".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                fam.insert(0, "stage_mono".to_owned());
            }
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                fam.insert(0, "stage_mono".to_owned());
            }
            ctx.set_fonts(fonts);
            break;
        }
    }
}

pub fn apply_theme(ctx: &egui::Context, preset: ThemePreset) {
    install_terminal_fonts_once(ctx);

    let p = Palette::for_preset(preset);
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
    style.spacing.interact_size.y = 22.0;
    style.spacing.combo_height = 220.0;
    style.spacing.scroll.bar_width = 7.0;
    style.spacing.scroll.handle_min_length = 24.0;
    style.spacing.slider_width = 110.0;
    style.animation_time = 0.08;

    let mut visuals = if preset.is_light() {
        egui::Visuals::light()
    } else {
        egui::Visuals::dark()
    };

    visuals.dark_mode = !preset.is_light();
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = p.raised;
    visuals.extreme_bg_color = p.bg;
    visuals.faint_bg_color = p.surface;
    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.window_stroke = Stroke::new(1.0_f32, p.border_hi);
    visuals.window_shadow = Shadow::NONE;
    visuals.popup_shadow = Shadow::NONE;
    visuals.hyperlink_color = p.player;
    visuals.slider_trailing_fill = true;

    visuals.widgets.noninteractive.bg_fill = p.surface;
    visuals.widgets.noninteractive.weak_bg_fill = p.bg;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::ZERO;

    visuals.widgets.inactive.bg_fill = p.raised;
    visuals.widgets.inactive.weak_bg_fill = p.raised;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, p.border_hi);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.inactive.corner_radius = CornerRadius::ZERO;

    visuals.widgets.hovered.bg_fill = p.hover;
    visuals.widgets.hovered.weak_bg_fill = p.hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, p.ink_dim);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.hovered.corner_radius = CornerRadius::ZERO;

    visuals.widgets.active.bg_fill = p.focus_bg;
    visuals.widgets.active.weak_bg_fill = p.focus_bg;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, p.focus);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.active.corner_radius = CornerRadius::ZERO;

    visuals.widgets.open.bg_fill = p.raised;
    visuals.widgets.open.weak_bg_fill = p.raised;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, p.focus);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.open.corner_radius = CornerRadius::ZERO;

    visuals.selection.bg_fill = p.focus_bg;
    visuals.selection.stroke = Stroke::new(1.0_f32, p.focus);

    style.visuals = visuals;
    ctx.set_style(style);
}

fn dot_grid_texture(ctx: &egui::Context) -> TextureHandle {
    let key = Id::new("stage_dot_grid_tex_16x16_v1");
    if let Some(tex) = ctx.data(|d| d.get_temp::<TextureHandle>(key)) {
        return tex;
    }

    const N: usize = 16;
    let mut pixels = vec![Color32::TRANSPARENT; N * N];
    pixels[0] = Color32::WHITE;

    let img = ColorImage {
        size: [N, N],
        pixels,
    };
    let opts = TextureOptions {
        magnification: TextureFilter::Nearest,
        minification: TextureFilter::Nearest,
        wrap_mode: TextureWrapMode::Repeat,
        mipmap_mode: None,
    };
    let tex = ctx.load_texture("stage_dot_grid_16", img, opts);
    ctx.data_mut(|d| d.insert_temp(key, tex.clone()));
    tex
}

/// Paints the solid terminal background and a single GPU-tiled 16x16 dot-grid pattern.
pub fn paint_dot_grid_backdrop(ctx: &egui::Context, palette: &Palette) {
    let rect = ctx.screen_rect();
    let painter = ctx.layer_painter(egui::LayerId::background());
    painter.rect_filled(rect, CornerRadius::ZERO, palette.bg);

    let tex = dot_grid_texture(ctx);
    let uv = Rect::from_min_max(
        Pos2::ZERO,
        Pos2::new(rect.width() / 16.0, rect.height() / 16.0),
    );
    let dot_rect =
        RectShape::filled(rect, CornerRadius::ZERO, palette.dot).with_texture(tex.id(), uv);
    painter.add(Shape::Rect(dot_rect));
}

/// Sharp 0px-radius terminal box with 1px inside border.
pub fn term_box<R>(
    ui: &mut egui::Ui,
    bg: Color32,
    border: Color32,
    margin: Margin,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(margin)
        .show(ui, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), add_contents)
                .inner
        })
}

/// Standard terminal button.
pub fn term_button(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    tone: ButtonTone,
) -> Response {
    term_button_sized(ui, palette, label, tone, 24.0, 11.5, 14.0)
}

/// Compact terminal button (e.g. transport bar, inline row actions).
pub fn term_button_compact(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    tone: ButtonTone,
) -> Response {
    term_button_sized(ui, palette, label, tone, 21.0, 10.5, 10.0)
}

fn term_button_sized(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    tone: ButtonTone,
    height: f32,
    font_size: f32,
    pad_x: f32,
) -> Response {
    let solid_fg = palette.on_solid();
    let (fill, hover_fill, stroke, hover_stroke, fg, hover_fg) = match tone {
        ButtonTone::Cta => (
            palette.cta_bg,
            lerp_color(palette.cta_bg, palette.bg, 0.14),
            palette.cta_bg,
            palette.cta_bg,
            palette.cta_fg,
            palette.cta_fg,
        ),
        ButtonTone::Secondary => (
            palette.raised,
            palette.hover,
            palette.border_hi,
            palette.ink_dim,
            palette.ink,
            palette.ink,
        ),
        ButtonTone::Subtle => (
            Color32::TRANSPARENT,
            palette.surface,
            palette.border,
            palette.border_hi,
            palette.ink_dim,
            palette.ink,
        ),
        ButtonTone::Focus => (
            palette.focus_bg,
            palette.focus,
            palette.focus,
            palette.focus,
            palette.focus,
            palette.on_focus,
        ),
        ButtonTone::Mr => (
            palette.mr_bg,
            palette.mr,
            palette.mr,
            palette.mr,
            palette.mr,
            solid_fg,
        ),
        ButtonTone::Cf => (
            palette.cf_bg,
            palette.cf,
            palette.cf,
            palette.cf,
            palette.cf,
            solid_fg,
        ),
        ButtonTone::Meta => (
            palette.meta_bg,
            palette.meta,
            palette.meta,
            palette.meta,
            palette.meta,
            solid_fg,
        ),
        ButtonTone::Bot => (
            palette.bot_bg,
            palette.bot,
            palette.bot,
            palette.bot,
            palette.bot,
            solid_fg,
        ),
        ButtonTone::Player => (
            palette.player_bg,
            palette.player,
            palette.player,
            palette.player,
            palette.player,
            solid_fg,
        ),
        ButtonTone::Warn => (
            palette.warn_bg,
            palette.warn,
            palette.warn,
            palette.warn,
            palette.warn,
            solid_fg,
        ),
        ButtonTone::Danger => (
            palette.danger_bg,
            palette.danger,
            palette.danger,
            palette.danger,
            palette.danger,
            solid_fg,
        ),
    };

    let font_id = egui::FontId::monospace(font_size);
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id.clone(), fg);
    let desired = Vec2::new((measure.size().x + pad_x).max(24.0), height);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let active = resp.hovered() || resp.is_pointer_button_down_on();
        let bg = if active { hover_fill } else { fill };
        let brd = if active { hover_stroke } else { stroke };
        let txt_col = if active { hover_fg } else { fg };

        let p = ui.painter();
        if bg.a() > 0 {
            p.rect_filled(rect, CornerRadius::ZERO, bg);
        }
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, brd),
            StrokeKind::Inside,
        );

        let galley = p.layout_no_wrap(label.to_string(), font_id, txt_col);
        p.galley(
            Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            txt_col,
        );
    }

    resp
}

/// Sharp 1px rectangular tag badge.
pub fn term_badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    term_badge_bordered(ui, text, fg, bg, fg);
}

/// Sharp 1px rectangular tag badge with explicit border color.
pub fn term_badge_bordered(
    ui: &mut egui::Ui,
    text: &str,
    fg: Color32,
    bg: Color32,
    border: Color32,
) {
    let font_id = egui::FontId::monospace(10.0);
    let measure = ui
        .painter()
        .layout_no_wrap(text.to_string(), font_id.clone(), fg);
    let desired = Vec2::new(measure.size().x + 10.0, (measure.size().y + 4.0).max(17.0));
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if bg.a() > 0 {
            p.rect_filled(rect, CornerRadius::ZERO, bg);
        }
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );
        let galley = p.layout_no_wrap(text.to_string(), font_id, fg);
        p.galley(
            Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
    }
}

/// Terminal tab button with hard 2px bottom `palette.focus` bar when active.
pub fn term_tab(ui: &mut egui::Ui, palette: &Palette, label: &str, active: bool) -> Response {
    let font_id = egui::FontId::monospace(11.0);
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id.clone(), palette.ink);
    let desired = Vec2::new(measure.size().x + 8.0, 24.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let col = if active {
            palette.focus
        } else if resp.hovered() {
            palette.ink
        } else {
            palette.ink_muted
        };
        let galley = p.layout_no_wrap(label.to_string(), font_id, col);
        p.galley(
            Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5 - 1.0,
            ),
            galley,
            col,
        );
        if active {
            let bar = Rect::from_min_max(
                Pos2::new(rect.left(), rect.bottom() - 2.0),
                Pos2::new(rect.right(), rect.bottom()),
            );
            p.rect_filled(bar, CornerRadius::ZERO, palette.focus);
        }
    }

    resp
}

/// Crisp terminal checkbox toggle `[x] label` / `[ ] label`.
pub fn term_toggle(
    ui: &mut egui::Ui,
    palette: &Palette,
    on: &mut bool,
    label: &str,
    accent: Color32,
) -> Response {
    let text = if label.is_empty() {
        if *on {
            "[x]".to_string()
        } else {
            "[ ]".to_string()
        }
    } else if *on {
        format!("[x] {label}")
    } else {
        format!("[ ] {label}")
    };

    let font_id = egui::FontId::monospace(11.0);
    let fg = if *on { accent } else { palette.ink_dim };
    let measure = ui.painter().layout_no_wrap(text, font_id.clone(), fg);
    let desired = Vec2::new(measure.size().x + 12.0, 22.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());

    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if *on {
            with_alpha(accent, 28)
        } else if resp.hovered() {
            palette.surface
        } else {
            Color32::TRANSPARENT
        };
        let border = if *on {
            accent
        } else if resp.hovered() {
            palette.border_hi
        } else {
            palette.border
        };
        let draw_fg = if *on {
            accent
        } else if resp.hovered() {
            palette.ink
        } else {
            palette.ink_muted
        };

        if bg.a() > 0 {
            p.rect_filled(rect, CornerRadius::ZERO, bg);
        }
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let draw_text = if label.is_empty() {
            if *on {
                "[x]".to_string()
            } else {
                "[ ]".to_string()
            }
        } else if *on {
            format!("[x] {label}")
        } else {
            format!("[ ] {label}")
        };
        let galley = p.layout_no_wrap(draw_text, font_id, draw_fg);
        p.galley(
            Pos2::new(rect.left() + 6.0, rect.center().y - galley.size().y * 0.5),
            galley,
            draw_fg,
        );
    }

    resp
}

/// Terminal menu button matching `term_button_compact` height (21px) and zero-radius style.
pub fn term_menu_button<R>(
    ui: &mut egui::Ui,
    palette: &Palette,
    label: &str,
    tone: ButtonTone,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let solid_fg = palette.on_solid();
    let (fill, hover_fill, stroke, hover_stroke, fg, hover_fg) = match tone {
        ButtonTone::Cta => (
            palette.cta_bg,
            lerp_color(palette.cta_bg, palette.bg, 0.14),
            palette.cta_bg,
            palette.cta_bg,
            palette.cta_fg,
            palette.cta_fg,
        ),
        ButtonTone::Secondary => (
            palette.raised,
            palette.hover,
            palette.border_hi,
            palette.ink_dim,
            palette.ink,
            palette.ink,
        ),
        ButtonTone::Subtle => (
            Color32::TRANSPARENT,
            palette.surface,
            palette.border,
            palette.border_hi,
            palette.ink_dim,
            palette.ink,
        ),
        ButtonTone::Focus => (
            palette.focus_bg,
            palette.focus,
            palette.focus,
            palette.focus,
            palette.focus,
            palette.on_focus,
        ),
        ButtonTone::Mr => (
            palette.mr_bg,
            palette.mr,
            palette.mr,
            palette.mr,
            palette.mr,
            solid_fg,
        ),
        ButtonTone::Cf => (
            palette.cf_bg,
            palette.cf,
            palette.cf,
            palette.cf,
            palette.cf,
            solid_fg,
        ),
        ButtonTone::Meta => (
            palette.meta_bg,
            palette.meta,
            palette.meta,
            palette.meta,
            palette.meta,
            solid_fg,
        ),
        ButtonTone::Bot => (
            palette.bot_bg,
            palette.bot,
            palette.bot,
            palette.bot,
            palette.bot,
            solid_fg,
        ),
        ButtonTone::Player => (
            palette.player_bg,
            palette.player,
            palette.player,
            palette.player,
            palette.player,
            solid_fg,
        ),
        ButtonTone::Warn => (
            palette.warn_bg,
            palette.warn,
            palette.warn,
            palette.warn,
            palette.warn,
            solid_fg,
        ),
        ButtonTone::Danger => (
            palette.danger_bg,
            palette.danger,
            palette.danger,
            palette.danger,
            palette.danger,
            solid_fg,
        ),
    };

    ui.scope(|ui| {
        let s = ui.style_mut();
        s.spacing.interact_size.y = 21.0;
        s.spacing.button_padding = Vec2::new(6.0, 2.0);
        s.visuals.widgets.inactive.bg_fill = fill;
        s.visuals.widgets.inactive.weak_bg_fill = fill;
        s.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, stroke);
        s.visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, fg);
        s.visuals.widgets.hovered.bg_fill = hover_fill;
        s.visuals.widgets.hovered.weak_bg_fill = hover_fill;
        s.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, hover_stroke);
        s.visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, hover_fg);
        s.visuals.widgets.open.bg_fill = hover_fill;
        s.visuals.widgets.open.weak_bg_fill = hover_fill;
        s.visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, palette.focus);
        s.visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, hover_fg);
        ui.menu_button(
            egui::RichText::new(label).monospace().size(10.5),
            add_contents,
        )
    })
    .inner
}

/// Discrete segmented pixel meter bar (used for VRAM/RAM and export render progress).
pub fn paint_pixel_meter_in_rect(
    painter: &egui::Painter,
    rect: Rect,
    segments: usize,
    frac: f32,
    fill_col: Color32,
    empty_col: Color32,
) {
    let gap = 2.0_f32;
    let max_segs = ((rect.width() + gap) / (2.0 + gap)).floor().max(1.0) as usize;
    let segs = segments.max(1).min(max_segs);
    let seg_w = ((rect.width() - gap * (segs as f32 - 1.0)) / segs as f32).max(2.0);
    let filled = ((frac.clamp(0.0, 1.0) * segs as f32).round() as usize).min(segs);
    for i in 0..segs {
        let x0 = rect.left() + i as f32 * (seg_w + gap);
        let seg_rect =
            Rect::from_min_size(Pos2::new(x0, rect.top()), Vec2::new(seg_w, rect.height()));
        let col = if i < filled { fill_col } else { empty_col };
        painter.rect_filled(seg_rect, CornerRadius::ZERO, col);
    }
}

/// Allocated discrete pixel meter widget.
pub fn term_pixel_meter(
    ui: &mut egui::Ui,
    palette: &Palette,
    segments: usize,
    frac: f32,
    fill_col: Color32,
    width: f32,
    height: f32,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width.max(40.0), height), Sense::hover());
    if ui.is_rect_visible(rect) {
        paint_pixel_meter_in_rect(ui.painter(), rect, segments, frac, fill_col, palette.border);
    }
}

/// Clean themed sharp-bordered progress bar with optional inline label text.
/// Pass `frac` in `0.0..=1.0`, or `None` for an indeterminate animated pulse bar.
pub fn progress_bar(
    ui: &mut egui::Ui,
    palette: &Palette,
    frac: Option<f32>,
    label: &str,
    accent: Color32,
    width: f32,
    height: f32,
) -> Response {
    let (rect, resp) =
        ui.allocate_exact_size(Vec2::new(width.max(48.0), height.max(12.0)), Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::ZERO, palette.bg);
        match frac {
            Some(f) => {
                let f = f.clamp(0.0, 1.0);
                let fill_w = ((rect.width() - 2.0) * f).max(0.0);
                if fill_w > 0.0 {
                    let fill_rect = Rect::from_min_size(
                        Pos2::new(rect.left() + 1.0, rect.top() + 1.0),
                        Vec2::new(fill_w, (rect.height() - 2.0).max(1.0)),
                    );
                    p.rect_filled(fill_rect, CornerRadius::ZERO, with_alpha(accent, 90));
                    let lead_x = fill_rect.right().min(rect.right() - 1.0);
                    p.line_segment(
                        [
                            Pos2::new(lead_x, fill_rect.top()),
                            Pos2::new(lead_x, fill_rect.bottom()),
                        ],
                        Stroke::new(1.5_f32, accent),
                    );
                }
            }
            None => {
                let t = ui.input(|i| i.time) as f32;
                let span = (rect.width() * 0.28).max(12.0);
                let travel = (rect.width() - 2.0 - span).max(0.0);
                let phase = ((t * 0.9).fract() * 2.0 - 1.0).abs();
                let x0 = rect.left() + 1.0 + travel * phase;
                let fill_rect = Rect::from_min_size(
                    Pos2::new(x0, rect.top() + 1.0),
                    Vec2::new(span.min(rect.width() - 2.0), (rect.height() - 2.0).max(1.0)),
                );
                p.rect_filled(fill_rect, CornerRadius::ZERO, with_alpha(accent, 110));
                ui.ctx().request_repaint();
            }
        }
        p.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, with_alpha(accent, 180)),
            StrokeKind::Inside,
        );
        if !label.is_empty() {
            let font_id = egui::FontId::monospace(9.5);
            let galley = p.layout_no_wrap(label.to_string(), font_id, palette.ink);
            p.galley(
                Pos2::new(
                    rect.center().x - galley.size().x * 0.5,
                    rect.center().y - galley.size().y * 0.5,
                ),
                galley,
                palette.ink,
            );
        }
    }
    resp
}

/// Terminal section header: `── TITLE` in uppercase bold monospace.
pub fn section_header(ui: &mut egui::Ui, title: &str, accent: Color32) {
    ui.label(
        egui::RichText::new(format!("── {}", title.to_uppercase()))
            .monospace()
            .size(11.0)
            .strong()
            .color(accent),
    );
}

/// Crisp 1px horizontal terminal divider.
pub fn term_divider(ui: &mut egui::Ui, palette: &Palette) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, palette.border);
    ui.add_space(3.0);
}

/// Draw the application logo in the title area.
pub fn paint_stage_emblem(ui: &mut egui::Ui, _palette: &Palette, size: f32) {
    let id = Id::new("application-logo");
    let existing = ui.ctx().data(|data| data.get_temp::<TextureHandle>(id));
    let texture = existing.unwrap_or_else(|| {
        let icon = build_window_icon();
        let image = ColorImage::from_rgba_unmultiplied(
            [icon.width as usize, icon.height as usize],
            &icon.rgba,
        );
        let texture = ui
            .ctx()
            .load_texture("application-logo", image, TextureOptions::LINEAR);
        ui.ctx()
            .data_mut(|data| data.insert_temp(id, texture.clone()));
        texture
    });
    ui.image((texture.id(), Vec2::splat(size)));
}

/// The application mark used in the title area and for the native window.
pub fn build_window_icon() -> IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../../stage-gui/assets/icon.png"))
        .expect("the application logo must be a valid PNG")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn themes_and_stage_icon_valid() {
        assert_eq!(ThemePreset::ALL.len(), 4);
        for preset in ThemePreset::ALL {
            assert_eq!(ThemePreset::from_id(preset.id()), preset);
            let _ = Palette::for_preset(preset);
        }
        let icon = build_window_icon();
        assert_eq!(icon.width, 512);
        assert_eq!(icon.height, 512);
        assert_eq!(icon.rgba.len(), 512 * 512 * 4);
    }
}
