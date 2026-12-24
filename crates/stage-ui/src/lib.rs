//! Themes, colours and widgets shared by all panels: the graphite default and four alternatives.

pub mod icons;

use std::sync::Arc;

pub use icons::{
    Icon, icon_button, icon_button_sized, icon_menu_button, icon_text_button, paint_icon,
};

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily, IconData, Id,
    Margin, Pos2, Rect, Response, Sense, Shadow, Shape, Stroke, StrokeKind, TextureFilter,
    TextureHandle, TextureOptions, TextureWrapMode, Vec2, epaint::RectShape,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemePreset {
    #[default]
    Graphite,
    SynthTerminal,
    GruvboxPixel,
    TokyoNight,
    DraftingPaper,
}

impl ThemePreset {
    pub const ALL: [Self; 5] = [
        Self::Graphite,
        Self::SynthTerminal,
        Self::GruvboxPixel,
        Self::TokyoNight,
        Self::DraftingPaper,
    ];

    #[allow(dead_code)]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Graphite => "graphite",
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
            "synth_terminal" | "synth" => Self::SynthTerminal,
            _ => Self::Graphite,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Graphite => "Graphite",
            Self::SynthTerminal => "Synth Terminal",
            Self::GruvboxPixel => "Gruvbox Pixel",
            Self::TokyoNight => "Tokyo Night",
            Self::DraftingPaper => "Drafting Paper",
        }
    }

    /// Themes with a monospace font, sharp corners and upper-case section titles.
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Self::Graphite)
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
    /// No box until hovered, for toolbars.
    Quiet,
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
            ThemePreset::Graphite => Self {
                preset,
                bg: Color32::from_rgb(20, 20, 21),
                panel: Color32::from_rgb(29, 29, 30),
                surface: Color32::from_rgb(36, 36, 37),
                raised: Color32::from_rgb(45, 45, 47),
                hover: Color32::from_rgb(58, 58, 60),
                border: Color32::from_rgb(47, 47, 49),
                border_hi: Color32::from_rgb(68, 68, 71),
                dot: Color32::TRANSPARENT,

                ink: Color32::from_rgb(234, 233, 230),
                ink_dim: Color32::from_rgb(184, 182, 178),
                ink_muted: Color32::from_rgb(146, 144, 140),

                focus: Color32::from_rgb(236, 170, 78),
                focus_bg: rgba(236, 170, 78, 34),
                on_focus: Color32::from_rgb(28, 20, 8),

                cta_bg: Color32::from_rgb(236, 170, 78),
                cta_fg: Color32::from_rgb(28, 20, 8),

                bot: Color32::from_rgb(178, 156, 204),
                bot_bg: rgba(178, 156, 204, 30),

                player: Color32::from_rgb(124, 172, 204),
                player_bg: rgba(124, 172, 204, 30),

                mr: Color32::from_rgb(138, 186, 140),
                mr_bg: rgba(138, 186, 140, 30),

                cf: Color32::from_rgb(216, 136, 98),
                cf_bg: rgba(216, 136, 98, 30),

                warn: Color32::from_rgb(226, 194, 116),
                warn_bg: rgba(226, 194, 116, 30),

                meta: Color32::from_rgb(192, 180, 158),
                meta_bg: rgba(192, 180, 158, 26),

                danger: Color32::from_rgb(230, 110, 100),
                danger_bg: rgba(230, 110, 100, 32),
            },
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

/// Loads the first font that exists for the theme: a mono font for the terminal themes, the
/// system's interface font otherwise.
fn install_fonts(ctx: &egui::Context, preset: ThemePreset) {
    let key = Id::new("stage_font_style");
    if ctx.data(|d| d.get_temp::<bool>(key)) == Some(preset.is_terminal()) {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(key, preset.is_terminal()));

    let candidates: &[&str] = match (preset.is_terminal(), std::env::consts::OS) {
        (true, "windows") => &[
            r"C:\Windows\Fonts\JetBrainsMono-Regular.ttf",
            r"C:\Windows\Fonts\CascadiaMono.ttf",
            r"C:\Windows\Fonts\consola.ttf",
        ],
        (true, "macos") => &[
            "/Library/Fonts/JetBrainsMono-Regular.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ],
        (true, _) => &[
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ],
        (false, "windows") => &[r"C:\Windows\Fonts\segoeui.ttf"],
        (false, "macos") => &["/System/Library/Fonts/SFNS.ttf"],
        (false, _) => &[
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
    };

    let mut fonts = FontDefinitions::default();
    let found = candidates.iter().find_map(|path| std::fs::read(path).ok());
    let first = if let Some(bytes) = found {
        fonts
            .font_data
            .insert("stage".to_owned(), Arc::new(FontData::from_owned(bytes)));
        "stage".to_owned()
    } else if preset.is_terminal() {
        "Hack".to_owned()
    } else {
        "Ubuntu-Light".to_owned()
    };
    // Widgets ask for either family, so the theme decides for both.
    for family in [FontFamily::Proportional, FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, first.clone());
    }
    ctx.set_fonts(fonts);
}

pub fn apply_theme(ctx: &egui::Context, preset: ThemePreset) {
    install_fonts(ctx, preset);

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

    let radius = CornerRadius::same(if preset.is_terminal() { 0 } else { 4 });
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
    visuals.window_corner_radius = radius;
    visuals.menu_corner_radius = radius;
    visuals.window_stroke = Stroke::new(1.0_f32, p.border_hi);
    visuals.window_shadow = Shadow::NONE;
    visuals.popup_shadow = Shadow::NONE;
    visuals.hyperlink_color = p.player;
    visuals.slider_trailing_fill = true;

    visuals.widgets.noninteractive.bg_fill = p.surface;
    visuals.widgets.noninteractive.weak_bg_fill = p.bg;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, p.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.noninteractive.corner_radius = radius;

    visuals.widgets.inactive.bg_fill = p.raised;
    visuals.widgets.inactive.weak_bg_fill = p.raised;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, p.border_hi);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.inactive.corner_radius = radius;

    visuals.widgets.hovered.bg_fill = p.hover;
    visuals.widgets.hovered.weak_bg_fill = p.hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, p.ink_dim);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.hovered.corner_radius = radius;

    visuals.widgets.active.bg_fill = p.focus_bg;
    visuals.widgets.active.weak_bg_fill = p.focus_bg;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, p.focus);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.active.corner_radius = radius;

    visuals.widgets.open.bg_fill = p.raised;
    visuals.widgets.open.weak_bg_fill = p.raised;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, p.focus);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, p.ink);
    visuals.widgets.open.corner_radius = radius;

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

/// Corner radius of the current theme.
pub fn radius(ui: &egui::Ui) -> CornerRadius {
    ui.visuals().widgets.inactive.corner_radius
}

/// Box with a 1px inside border.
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
        .corner_radius(radius(ui))
        .inner_margin(margin)
        .show(ui, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::Min), add_contents)
                .inner
        })
}

/// A dialog over the whole window. Its contents scroll when the window is too short, while the
/// title and `footer` stay in view. False once it was dismissed.
pub fn dialog(
    ctx: &egui::Context,
    palette: &Palette,
    id: &str,
    title: &str,
    width: f32,
    body: impl FnOnce(&mut egui::Ui),
    footer: impl FnOnce(&mut egui::Ui),
) -> bool {
    let screen = ctx.screen_rect().size();
    let width = width.min(screen.x - 48.0).max(200.0);
    let mut close = false;
    let modal = egui::Modal::new(Id::new(id))
        .backdrop_color(rgba(0, 0, 0, 150))
        .frame(
            egui::Frame::new()
                .fill(palette.panel)
                .stroke(Stroke::new(1.0_f32, palette.border_hi))
                .corner_radius(ctx.style().visuals.window_corner_radius)
                .inner_margin(Margin::same(14)),
        )
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    close =
                        icon_button(ui, palette, Icon::Close, "Close", "Esc", ButtonTone::Quiet)
                            .clicked();
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(
                            egui::Label::new(egui::RichText::new(title).size(15.0).strong())
                                .truncate(),
                        );
                    });
                });
            });
            term_divider(ui, palette);
            egui::ScrollArea::vertical()
                .id_salt("dialog_body")
                .max_height((screen.y - 150.0).max(80.0))
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    // Keeps the scroll bar off the contents.
                    ui.set_width(width - 10.0);
                    body(ui);
                });
            ui.add_space(6.0);
            term_divider(ui, palette);
            footer(ui);
        });
    !(close || modal.should_close())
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

#[derive(Clone, Copy)]
pub(crate) struct ToneColors {
    pub fill: Color32,
    pub hover_fill: Color32,
    pub stroke: Color32,
    pub hover_stroke: Color32,
    pub ink: Color32,
    pub hover_ink: Color32,
}

pub(crate) fn tone_colors(palette: &Palette, tone: ButtonTone) -> ToneColors {
    let accent = |color, tint, on_color| ToneColors {
        fill: tint,
        hover_fill: color,
        stroke: color,
        hover_stroke: color,
        ink: color,
        hover_ink: on_color,
    };
    let solid = palette.on_solid();
    match tone {
        ButtonTone::Cta => ToneColors {
            fill: palette.cta_bg,
            hover_fill: lerp_color(palette.cta_bg, palette.bg, 0.14),
            stroke: palette.cta_bg,
            hover_stroke: palette.cta_bg,
            ink: palette.cta_fg,
            hover_ink: palette.cta_fg,
        },
        ButtonTone::Secondary => ToneColors {
            fill: palette.raised,
            hover_fill: palette.hover,
            stroke: palette.border_hi,
            hover_stroke: palette.ink_dim,
            ink: palette.ink,
            hover_ink: palette.ink,
        },
        ButtonTone::Subtle => ToneColors {
            fill: Color32::TRANSPARENT,
            hover_fill: palette.surface,
            stroke: palette.border,
            hover_stroke: palette.border_hi,
            ink: palette.ink_dim,
            hover_ink: palette.ink,
        },
        ButtonTone::Quiet => ToneColors {
            fill: Color32::TRANSPARENT,
            hover_fill: palette.hover,
            stroke: Color32::TRANSPARENT,
            hover_stroke: Color32::TRANSPARENT,
            ink: palette.ink_dim,
            hover_ink: palette.ink,
        },
        ButtonTone::Focus => accent(palette.focus, palette.focus_bg, palette.on_focus),
        ButtonTone::Mr => accent(palette.mr, palette.mr_bg, solid),
        ButtonTone::Cf => accent(palette.cf, palette.cf_bg, solid),
        ButtonTone::Meta => accent(palette.meta, palette.meta_bg, solid),
        ButtonTone::Bot => accent(palette.bot, palette.bot_bg, solid),
        ButtonTone::Player => accent(palette.player, palette.player_bg, solid),
        ButtonTone::Warn => accent(palette.warn, palette.warn_bg, solid),
        ButtonTone::Danger => accent(palette.danger, palette.danger_bg, solid),
    }
}

/// Paints a button's box and returns the colour for its contents.
pub(crate) fn paint_button_frame(
    ui: &egui::Ui,
    palette: &Palette,
    rect: Rect,
    response: &Response,
    colors: ToneColors,
) -> Color32 {
    let active = ui.is_enabled() && (response.hovered() || response.is_pointer_button_down_on());
    let (fill, stroke, ink) = if active {
        (colors.hover_fill, colors.hover_stroke, colors.hover_ink)
    } else {
        (colors.fill, colors.stroke, colors.ink)
    };
    let stroke = if response.has_focus() {
        palette.focus
    } else {
        stroke
    };
    ui.painter().rect(
        rect,
        radius(ui),
        fill,
        Stroke::new(1.0_f32, stroke),
        StrokeKind::Inside,
    );
    ink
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
    let font_id = egui::FontId::monospace(font_size);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id, Color32::PLACEHOLDER);
    let desired = Vec2::new((galley.size().x + pad_x).max(24.0), height);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let enabled = ui.is_enabled();
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, label));

    if ui.is_rect_visible(rect) {
        let ink = paint_button_frame(ui, palette, rect, &resp, tone_colors(palette, tone));
        ui.painter()
            .galley(rect.center() - galley.size() * 0.5, galley, ink);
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
            p.rect_filled(rect, radius(ui), bg);
        }
        p.rect_stroke(
            rect,
            radius(ui),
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
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, active, label)
    });

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let col = if active || resp.has_focus() {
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

/// Checkbox with a label in the accent colour.
pub fn term_toggle(
    ui: &mut egui::Ui,
    palette: &Palette,
    on: &mut bool,
    label: &str,
    accent: Color32,
) -> Response {
    const BOX: f32 = 14.0;
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        egui::FontId::monospace(11.0),
        Color32::PLACEHOLDER,
    );
    let desired = Vec2::new(BOX + 6.0 + galley.size().x, 22.0);
    let (rect, mut resp) = ui.allocate_exact_size(desired, Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let enabled = ui.is_enabled();
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Checkbox, enabled, *on, label)
    });

    if ui.is_rect_visible(rect) {
        let square = Rect::from_center_size(
            Pos2::new(rect.left() + BOX * 0.5, rect.center().y),
            Vec2::splat(BOX),
        );
        let lit = resp.hovered() || resp.has_focus();
        let (fill, stroke) = match (*on, lit) {
            (true, _) => (with_alpha(accent, 40), accent),
            (false, true) => (palette.hover, palette.ink_dim),
            (false, false) => (palette.bg, palette.border_hi),
        };
        ui.painter().rect(
            square,
            radius(ui),
            fill,
            Stroke::new(1.0_f32, stroke),
            StrokeKind::Inside,
        );
        if *on {
            paint_icon(ui.painter(), square.shrink(1.0), Icon::Check, accent);
        }
        let ink = if *on || lit {
            palette.ink
        } else {
            palette.ink_dim
        };
        let text = Pos2::new(
            square.right() + 6.0,
            rect.center().y - galley.size().y * 0.5,
        );
        ui.painter().galley(text, galley, ink);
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
    let ToneColors {
        fill,
        hover_fill,
        stroke,
        hover_stroke,
        ink: fg,
        hover_ink: hover_fg,
    } = tone_colors(palette, tone);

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
        p.rect_filled(rect, radius(ui), palette.bg);
        match frac {
            Some(f) => {
                let f = f.clamp(0.0, 1.0);
                let fill_w = ((rect.width() - 2.0) * f).max(0.0);
                if fill_w > 0.0 {
                    let fill_rect = Rect::from_min_size(
                        Pos2::new(rect.left() + 1.0, rect.top() + 1.0),
                        Vec2::new(fill_w, (rect.height() - 2.0).max(1.0)),
                    );
                    p.rect_filled(fill_rect, radius(ui), with_alpha(accent, 90));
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
                p.rect_filled(fill_rect, radius(ui), with_alpha(accent, 110));
                ui.ctx().request_repaint();
            }
        }
        p.rect_stroke(
            rect,
            radius(ui),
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

/// Section title: `── TITLE` in the terminal themes, plain text otherwise.
pub fn section_header(ui: &mut egui::Ui, title: &str, accent: Color32) {
    // The palette is not at hand here, and only terminal themes have sharp corners.
    let text = if radius(ui) == CornerRadius::ZERO {
        egui::RichText::new(format!("── {}", title.to_uppercase())).color(accent)
    } else {
        egui::RichText::new(title)
    };
    ui.label(text.monospace().size(11.5).strong());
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
        assert_eq!(ThemePreset::ALL.len(), 5);
        assert_eq!(ThemePreset::from_id("unknown"), ThemePreset::Graphite);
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
