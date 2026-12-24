//! Line icons drawn with the painter, so they stay sharp at every display scale.

use eframe::egui::{
    self, Color32, CornerRadius, Painter, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind,
    Vec2, WidgetInfo, WidgetType,
};

use crate::{ButtonTone, Palette, tone_colors};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Play,
    Pause,
    SkipStart,
    SkipEnd,
    StepBack,
    StepForward,
    Loop,
    Undo,
    Redo,
    Plus,
    Minus,
    Trash,
    Key,
    Cut,
    Camera,
    Clapper,
    Film,
    Package,
    Sun,
    Globe,
    Eye,
    EyeOff,
    Map,
    Gauge,
    PanelLeft,
    PanelRight,
    PanelBottom,
    Pin,
    Gear,
    Menu,
    More,
    Close,
    Save,
    Folder,
    Check,
    Warning,
    ChevronLeft,
    ChevronRight,
    ChevronUp,
    ChevronDown,
    Fit,
    Person,
    Thirds,
    Aspect,
    Gizmo,
    Queue,
    Export,
    Preview,
    Path,
    Text,
}

impl Icon {
    pub const ALL: [Self; 50] = [
        Self::Play,
        Self::Pause,
        Self::SkipStart,
        Self::SkipEnd,
        Self::StepBack,
        Self::StepForward,
        Self::Loop,
        Self::Undo,
        Self::Redo,
        Self::Plus,
        Self::Minus,
        Self::Trash,
        Self::Key,
        Self::Cut,
        Self::Camera,
        Self::Clapper,
        Self::Film,
        Self::Package,
        Self::Sun,
        Self::Globe,
        Self::Eye,
        Self::EyeOff,
        Self::Map,
        Self::Gauge,
        Self::PanelLeft,
        Self::PanelRight,
        Self::PanelBottom,
        Self::Pin,
        Self::Gear,
        Self::Menu,
        Self::More,
        Self::Close,
        Self::Save,
        Self::Folder,
        Self::Check,
        Self::Warning,
        Self::ChevronLeft,
        Self::ChevronRight,
        Self::ChevronUp,
        Self::ChevronDown,
        Self::Fit,
        Self::Person,
        Self::Thirds,
        Self::Aspect,
        Self::Gizmo,
        Self::Queue,
        Self::Export,
        Self::Preview,
        Self::Path,
        Self::Text,
    ];
}

/// Draws on a 16 by 16 grid centred in `rect`.
struct Pen<'a> {
    painter: &'a Painter,
    origin: Pos2,
    scale: f32,
    color: Color32,
}

impl Pen<'_> {
    fn at(&self, x: f32, y: f32) -> Pos2 {
        self.origin + Vec2::new(x, y) * self.scale
    }

    fn stroke(&self) -> Stroke {
        Stroke::new((1.35 * self.scale).max(1.0), self.color)
    }

    fn line(&self, points: &[(f32, f32)]) {
        let points = points.iter().map(|&(x, y)| self.at(x, y)).collect();
        self.painter.add(Shape::line(points, self.stroke()));
    }

    fn outline(&self, points: &[(f32, f32)]) {
        let points = points.iter().map(|&(x, y)| self.at(x, y)).collect();
        self.painter.add(Shape::closed_line(points, self.stroke()));
    }

    fn solid(&self, points: &[(f32, f32)]) {
        let points = points.iter().map(|&(x, y)| self.at(x, y)).collect();
        self.painter
            .add(Shape::convex_polygon(points, self.color, Stroke::NONE));
    }

    fn rect(&self, min: (f32, f32), max: (f32, f32)) {
        self.painter.rect_stroke(
            Rect::from_min_max(self.at(min.0, min.1), self.at(max.0, max.1)),
            CornerRadius::same((1.5 * self.scale) as u8),
            self.stroke(),
            StrokeKind::Middle,
        );
    }

    fn block(&self, min: (f32, f32), max: (f32, f32)) {
        self.painter.rect_filled(
            Rect::from_min_max(self.at(min.0, min.1), self.at(max.0, max.1)),
            CornerRadius::ZERO,
            self.color,
        );
    }

    fn ring(&self, x: f32, y: f32, radius: f32) {
        self.painter
            .circle_stroke(self.at(x, y), radius * self.scale, self.stroke());
    }

    fn dot(&self, x: f32, y: f32, radius: f32) {
        self.painter
            .circle_filled(self.at(x, y), radius * self.scale, self.color);
    }

    /// Arc from `start` to `end` degrees, clockwise on screen from the positive x axis.
    fn arc(&self, center: (f32, f32), radius: f32, start: f32, end: f32) {
        let points: Vec<(f32, f32)> = (0..=14)
            .map(|step| {
                let angle = (start + (end - start) * step as f32 / 14.0).to_radians();
                (
                    center.0 + radius * angle.cos(),
                    center.1 + radius * angle.sin(),
                )
            })
            .collect();
        self.line(&points);
    }
}

pub fn paint_icon(painter: &Painter, rect: Rect, icon: Icon, color: Color32) {
    let side = rect.width().min(rect.height());
    let pen = Pen {
        painter,
        origin: rect.center() - Vec2::splat(side * 0.5),
        scale: side / 16.0,
        color,
    };
    match icon {
        Icon::Play => pen.solid(&[(4.5, 2.5), (13.5, 8.0), (4.5, 13.5)]),
        Icon::Pause => {
            pen.block((4.0, 3.0), (6.7, 13.0));
            pen.block((9.3, 3.0), (12.0, 13.0));
        }
        Icon::SkipStart => {
            pen.block((3.0, 3.5), (4.6, 12.5));
            pen.solid(&[(13.0, 3.5), (13.0, 12.5), (5.5, 8.0)]);
        }
        Icon::SkipEnd => {
            pen.block((11.4, 3.5), (13.0, 12.5));
            pen.solid(&[(3.0, 3.5), (10.5, 8.0), (3.0, 12.5)]);
        }
        Icon::StepBack => {
            pen.solid(&[(9.0, 4.0), (9.0, 12.0), (3.0, 8.0)]);
            pen.block((11.0, 4.0), (12.4, 12.0));
        }
        Icon::StepForward => {
            pen.solid(&[(7.0, 4.0), (13.0, 8.0), (7.0, 12.0)]);
            pen.block((3.6, 4.0), (5.0, 12.0));
        }
        Icon::Loop => {
            pen.line(&[(2.5, 8.5), (2.5, 5.0), (12.5, 5.0)]);
            pen.line(&[(10.2, 2.6), (12.7, 5.0), (10.2, 7.4)]);
            pen.line(&[(13.5, 7.5), (13.5, 11.0), (3.5, 11.0)]);
            pen.line(&[(5.8, 8.6), (3.3, 11.0), (5.8, 13.4)]);
        }
        Icon::Undo => {
            pen.line(&[(6.0, 2.8), (2.8, 6.0), (6.0, 9.2)]);
            pen.line(&[(2.8, 6.0), (9.5, 6.0)]);
            pen.arc((9.5, 9.5), 3.5, -90.0, 90.0);
            pen.line(&[(9.5, 13.0), (6.0, 13.0)]);
        }
        Icon::Redo => {
            pen.line(&[(10.0, 2.8), (13.2, 6.0), (10.0, 9.2)]);
            pen.line(&[(13.2, 6.0), (6.5, 6.0)]);
            pen.arc((6.5, 9.5), 3.5, -90.0, -270.0);
            pen.line(&[(6.5, 13.0), (10.0, 13.0)]);
        }
        Icon::Plus => {
            pen.line(&[(8.0, 3.0), (8.0, 13.0)]);
            pen.line(&[(3.0, 8.0), (13.0, 8.0)]);
        }
        Icon::Minus => pen.line(&[(3.0, 8.0), (13.0, 8.0)]),
        Icon::Trash => {
            pen.line(&[(2.5, 4.3), (13.5, 4.3)]);
            pen.line(&[(6.0, 4.0), (6.0, 2.3), (10.0, 2.3), (10.0, 4.0)]);
            pen.line(&[(4.0, 4.5), (4.7, 13.7), (11.3, 13.7), (12.0, 4.5)]);
            pen.line(&[(6.7, 7.0), (6.9, 11.3)]);
            pen.line(&[(9.3, 7.0), (9.1, 11.3)]);
        }
        Icon::Key => pen.outline(&[(8.0, 2.6), (13.4, 8.0), (8.0, 13.4), (2.6, 8.0)]),
        Icon::Cut => {
            pen.ring(4.2, 4.2, 1.9);
            pen.ring(4.2, 11.8, 1.9);
            pen.line(&[(5.8, 5.3), (13.8, 11.8)]);
            pen.line(&[(5.8, 10.7), (13.8, 4.2)]);
        }
        Icon::Camera => {
            pen.rect((1.8, 4.5), (10.5, 12.0));
            pen.outline(&[(10.8, 7.2), (14.3, 5.0), (14.3, 11.5), (10.8, 9.3)]);
        }
        Icon::Clapper => {
            pen.rect((2.2, 6.6), (13.8, 13.4));
            pen.outline(&[(2.2, 6.4), (1.9, 4.2), (13.2, 2.4), (13.6, 4.6)]);
            pen.line(&[(5.6, 3.7), (6.8, 5.6)]);
            pen.line(&[(9.3, 3.1), (10.5, 5.0)]);
        }
        Icon::Film => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.line(&[(5.0, 3.0), (5.0, 13.0)]);
            pen.line(&[(11.0, 3.0), (11.0, 13.0)]);
            for y in [5.5, 8.0, 10.5] {
                pen.line(&[(2.0, y), (5.0, y)]);
                pen.line(&[(11.0, y), (14.0, y)]);
            }
        }
        Icon::Package => {
            pen.outline(&[
                (8.0, 1.9),
                (13.6, 4.9),
                (13.6, 11.1),
                (8.0, 14.1),
                (2.4, 11.1),
                (2.4, 4.9),
            ]);
            pen.line(&[(2.4, 4.9), (8.0, 7.9), (13.6, 4.9)]);
            pen.line(&[(8.0, 7.9), (8.0, 14.1)]);
        }
        Icon::Sun => {
            pen.ring(8.0, 8.0, 2.9);
            for step in 0..8 {
                let (sin, cos) = (std::f32::consts::FRAC_PI_4 * step as f32).sin_cos();
                pen.line(&[
                    (8.0 + 4.7 * cos, 8.0 + 4.7 * sin),
                    (8.0 + 6.5 * cos, 8.0 + 6.5 * sin),
                ]);
            }
        }
        Icon::Globe => {
            pen.ring(8.0, 8.0, 5.8);
            pen.line(&[(2.2, 8.0), (13.8, 8.0)]);
            pen.arc((13.2, 8.0), 7.8, 133.0, 227.0);
            pen.arc((2.8, 8.0), 7.8, -47.0, 47.0);
        }
        Icon::Eye => {
            pen.arc((8.0, 13.2), 8.2, 219.0, 321.0);
            pen.arc((8.0, 2.8), 8.2, 39.0, 141.0);
            pen.dot(8.0, 8.0, 2.0);
        }
        Icon::EyeOff => {
            pen.arc((8.0, 13.2), 8.2, 219.0, 321.0);
            pen.arc((8.0, 2.8), 8.2, 39.0, 141.0);
            pen.line(&[(3.0, 13.0), (13.0, 3.0)]);
        }
        Icon::Map => {
            pen.outline(&[
                (2.0, 4.0),
                (6.0, 2.5),
                (10.0, 4.0),
                (14.0, 2.5),
                (14.0, 12.0),
                (10.0, 13.5),
                (6.0, 12.0),
                (2.0, 13.5),
            ]);
            pen.line(&[(6.0, 2.5), (6.0, 12.0)]);
            pen.line(&[(10.0, 4.0), (10.0, 13.5)]);
        }
        Icon::Gauge => {
            pen.arc((8.0, 9.5), 6.0, 160.0, 380.0);
            pen.line(&[(8.0, 9.5), (11.2, 6.0)]);
            pen.dot(8.0, 9.5, 1.2);
        }
        Icon::PanelLeft => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.block((2.6, 3.6), (6.2, 12.4));
        }
        Icon::PanelRight => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.block((9.8, 3.6), (13.4, 12.4));
        }
        Icon::PanelBottom => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.block((2.6, 8.8), (13.4, 12.4));
        }
        Icon::Pin => {
            pen.line(&[(5.0, 2.5), (11.0, 2.5)]);
            pen.outline(&[
                (6.0, 2.5),
                (10.0, 2.5),
                (10.4, 7.0),
                (12.3, 9.4),
                (3.7, 9.4),
                (5.6, 7.0),
            ]);
            pen.line(&[(8.0, 9.4), (8.0, 14.0)]);
        }
        Icon::Gear => {
            pen.ring(8.0, 8.0, 4.2);
            pen.ring(8.0, 8.0, 1.6);
            for step in 0..8 {
                let (sin, cos) = (std::f32::consts::FRAC_PI_4 * step as f32).sin_cos();
                pen.line(&[
                    (8.0 + 4.4 * cos, 8.0 + 4.4 * sin),
                    (8.0 + 6.3 * cos, 8.0 + 6.3 * sin),
                ]);
            }
        }
        Icon::Menu => {
            for y in [4.0, 8.0, 12.0] {
                pen.line(&[(2.5, y), (13.5, y)]);
            }
        }
        Icon::More => {
            for x in [3.5, 8.0, 12.5] {
                pen.dot(x, 8.0, 1.3);
            }
        }
        Icon::Close => {
            pen.line(&[(3.8, 3.8), (12.2, 12.2)]);
            pen.line(&[(12.2, 3.8), (3.8, 12.2)]);
        }
        Icon::Save => {
            pen.outline(&[
                (2.5, 2.5),
                (11.0, 2.5),
                (13.5, 5.0),
                (13.5, 13.5),
                (2.5, 13.5),
            ]);
            pen.line(&[(5.0, 2.5), (5.0, 6.0), (10.0, 6.0), (10.0, 2.5)]);
            pen.line(&[(4.8, 13.5), (4.8, 9.0), (11.2, 9.0), (11.2, 13.5)]);
        }
        Icon::Folder => pen.outline(&[
            (2.0, 12.8),
            (2.0, 3.5),
            (6.3, 3.5),
            (7.8, 5.3),
            (14.0, 5.3),
            (14.0, 12.8),
        ]),
        Icon::Check => pen.line(&[(3.0, 8.4), (6.6, 12.0), (13.2, 4.4)]),
        Icon::Warning => {
            pen.outline(&[(8.0, 2.4), (14.2, 13.4), (1.8, 13.4)]);
            pen.line(&[(8.0, 6.4), (8.0, 9.6)]);
            pen.dot(8.0, 11.5, 0.9);
        }
        Icon::ChevronLeft => pen.line(&[(10.0, 3.5), (5.5, 8.0), (10.0, 12.5)]),
        Icon::ChevronRight => pen.line(&[(6.0, 3.5), (10.5, 8.0), (6.0, 12.5)]),
        Icon::ChevronUp => pen.line(&[(3.5, 10.0), (8.0, 5.5), (12.5, 10.0)]),
        Icon::ChevronDown => pen.line(&[(3.5, 6.0), (8.0, 10.5), (12.5, 6.0)]),
        Icon::Fit => {
            pen.line(&[(2.5, 6.0), (2.5, 2.5), (6.0, 2.5)]);
            pen.line(&[(10.0, 2.5), (13.5, 2.5), (13.5, 6.0)]);
            pen.line(&[(13.5, 10.0), (13.5, 13.5), (10.0, 13.5)]);
            pen.line(&[(6.0, 13.5), (2.5, 13.5), (2.5, 10.0)]);
        }
        Icon::Person => {
            pen.ring(8.0, 5.0, 2.6);
            pen.arc((8.0, 14.0), 5.2, 180.0, 360.0);
        }
        Icon::Thirds => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.line(&[(6.0, 3.0), (6.0, 13.0)]);
            pen.line(&[(10.0, 3.0), (10.0, 13.0)]);
            pen.line(&[(2.0, 6.3), (14.0, 6.3)]);
            pen.line(&[(2.0, 9.7), (14.0, 9.7)]);
        }
        Icon::Aspect => {
            pen.rect((1.8, 3.0), (14.2, 13.0));
            pen.block((1.8, 3.0), (14.2, 5.2));
            pen.block((1.8, 10.8), (14.2, 13.0));
        }
        Icon::Gizmo => {
            pen.line(&[(5.5, 10.5), (5.5, 2.5)]);
            pen.line(&[(5.5, 10.5), (13.5, 10.5)]);
            pen.line(&[(5.5, 10.5), (2.2, 13.8)]);
            pen.line(&[(3.7, 4.2), (5.5, 2.4), (7.3, 4.2)]);
            pen.line(&[(11.8, 8.7), (13.6, 10.5), (11.8, 12.3)]);
        }
        Icon::Queue => {
            pen.solid(&[(2.2, 2.6), (6.2, 5.0), (2.2, 7.4)]);
            pen.line(&[(8.0, 5.0), (13.8, 5.0)]);
            pen.line(&[(2.2, 9.6), (13.8, 9.6)]);
            pen.line(&[(2.2, 13.0), (13.8, 13.0)]);
        }
        Icon::Export => {
            pen.line(&[(8.0, 10.0), (8.0, 2.4)]);
            pen.line(&[(5.0, 5.2), (8.0, 2.2), (11.0, 5.2)]);
            pen.line(&[(2.6, 9.0), (2.6, 13.4), (13.4, 13.4), (13.4, 9.0)]);
        }
        Icon::Preview => {
            pen.rect((2.0, 3.0), (14.0, 13.0));
            pen.solid(&[(6.4, 5.4), (10.8, 8.0), (6.4, 10.6)]);
        }
        Icon::Text => {
            pen.line(&[(3.0, 5.2), (3.0, 3.0), (13.0, 3.0), (13.0, 5.2)]);
            pen.line(&[(8.0, 3.0), (8.0, 13.0)]);
            pen.line(&[(6.0, 13.0), (10.0, 13.0)]);
        }
        Icon::Path => {
            pen.dot(3.3, 12.2, 1.5);
            pen.dot(12.7, 3.8, 1.5);
            pen.line(&[
                (3.6, 11.6),
                (5.2, 7.4),
                (8.0, 8.4),
                (10.4, 8.8),
                (12.4, 4.8),
            ]);
        }
    }
}

/// `name`, plus the shortcut in brackets when there is one.
pub fn hint(name: &str, shortcut: &str) -> String {
    if shortcut.is_empty() {
        name.to_owned()
    } else {
        format!("{name} [{shortcut}]")
    }
}

/// Square icon button. `name` is its accessible name and, with `shortcut`, its tooltip.
pub fn icon_button(
    ui: &mut egui::Ui,
    palette: &Palette,
    icon: Icon,
    name: &str,
    shortcut: &str,
    tone: ButtonTone,
) -> Response {
    icon_button_sized(ui, palette, icon, name, shortcut, tone, 24.0)
}

pub fn icon_button_sized(
    ui: &mut egui::Ui,
    palette: &Palette,
    icon: Icon,
    name: &str,
    shortcut: &str,
    tone: ButtonTone,
    side: f32,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
    let enabled = ui.is_enabled();
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, name));
    if ui.is_rect_visible(rect) {
        let ink =
            crate::paint_button_frame(ui, palette, rect, &response, tone_colors(palette, tone));
        paint_icon(
            ui.painter(),
            Rect::from_center_size(rect.center(), Vec2::splat((side * 0.62).round())),
            icon,
            ink,
        );
    }
    response
        .on_hover_text(hint(name, shortcut))
        .on_disabled_hover_text(hint(name, shortcut))
}

/// Button with an icon and a visible label.
pub fn icon_text_button(
    ui: &mut egui::Ui,
    palette: &Palette,
    icon: Icon,
    label: &str,
    tone: ButtonTone,
) -> Response {
    let font = egui::FontId::monospace(11.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let size = Vec2::new(galley.size().x + 32.0, 24.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let enabled = ui.is_enabled();
    response.widget_info(|| WidgetInfo::labeled(WidgetType::Button, enabled, label));
    if ui.is_rect_visible(rect) {
        let ink =
            crate::paint_button_frame(ui, palette, rect, &response, tone_colors(palette, tone));
        let icon_rect =
            Rect::from_center_size(rect.left_center() + Vec2::new(14.0, 0.0), Vec2::splat(14.0));
        paint_icon(ui.painter(), icon_rect, icon, ink);
        let pos = Pos2::new(rect.left() + 25.0, rect.center().y - galley.size().y * 0.5);
        ui.painter().galley(pos, galley, ink);
    }
    response
}

/// Icon button that opens a menu.
pub fn icon_menu_button<R>(
    ui: &mut egui::Ui,
    palette: &Palette,
    icon: Icon,
    name: &str,
    tone: ButtonTone,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    const SIDE: f32 = 24.0;
    let colors = tone_colors(palette, tone);
    let style = ui.style().clone();
    let menu = ui
        .scope(|ui| {
            let widgets = &mut ui.visuals_mut().widgets;
            for (state, fill, stroke) in [
                (&mut widgets.inactive, colors.fill, colors.stroke),
                (&mut widgets.hovered, colors.hover_fill, colors.hover_stroke),
                (&mut widgets.active, colors.hover_fill, colors.hover_stroke),
                (&mut widgets.open, colors.hover_fill, palette.focus),
            ] {
                state.weak_bg_fill = fill;
                state.bg_stroke = Stroke::new(1.0_f32, stroke);
                state.expansion = 0.0;
            }
            ui.spacing_mut().button_padding = Vec2::ZERO;
            egui::menu::menu_custom_button(
                ui,
                egui::Button::new("").min_size(Vec2::splat(SIDE)),
                |ui| {
                    ui.set_style(style);
                    add_contents(ui)
                },
            )
        })
        .inner;
    menu.response
        .widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, name));
    let ink = if menu.response.hovered() {
        colors.hover_ink
    } else {
        colors.ink
    };
    let rect = Rect::from_center_size(menu.response.rect.center(), Vec2::splat(15.0));
    paint_icon(ui.painter(), rect, icon, ink);
    let response = if menu.inner.is_none() {
        menu.response.on_hover_text(name)
    } else {
        menu.response
    };
    egui::InnerResponse::new(menu.inner, response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_icon_draws_something() {
        let ctx = egui::Context::default();
        for icon in Icon::ALL {
            let output = ctx.run(egui::RawInput::default(), |ctx| {
                let painter = ctx.layer_painter(egui::LayerId::background());
                let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(16.0));
                paint_icon(&painter, rect, icon, Color32::WHITE);
            });
            assert!(!output.shapes.is_empty(), "{icon:?} is blank");
        }
    }

    #[test]
    fn hints_name_the_shortcut_only_when_there_is_one() {
        assert_eq!(hint("Play", "Space"), "Play [Space]");
        assert_eq!(hint("Fit", ""), "Fit");
    }
}
