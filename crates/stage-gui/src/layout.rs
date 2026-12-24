//! Decides how much room each panel gets.
//!
//! The viewport has priority. Panels first shrink, then fold away, until the viewport has a
//! comfortable size. Pinned panels never fold by themselves, and a preferred size is kept while a
//! panel is squeezed, so it returns when the window grows again.

use eframe::egui::{self, Rect, Sense, Vec2};
use serde::{Deserialize, Serialize};

/// Width of the icon strip that replaces a folded side panel.
pub(crate) const STRIP: f32 = 40.0;
/// Height of the transport row that replaces a folded timeline.
pub(crate) const TRANSPORT: f32 = 44.0;
const VIEW_COMFORT: Vec2 = Vec2::new(460.0, 260.0);
const VIEW_MIN: Vec2 = Vec2::new(200.0, 140.0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PanelId {
    Rail,
    Inspector,
    Timeline,
}

struct Limits {
    default: f32,
    /// Smallest size that shows every control without scrolling sideways.
    min: f32,
    /// Smallest size a pinned panel can be squeezed to.
    hard_min: f32,
    max: f32,
}

impl PanelId {
    const fn limits(self) -> Limits {
        match self {
            Self::Rail => Limits {
                default: 268.0,
                min: 236.0,
                hard_min: 180.0,
                max: 460.0,
            },
            Self::Inspector => Limits {
                default: 296.0,
                min: 264.0,
                hard_min: 180.0,
                max: 520.0,
            },
            Self::Timeline => Limits {
                default: 308.0,
                min: 200.0,
                hard_min: 120.0,
                max: 900.0,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct PanelPrefs {
    pub open: bool,
    /// Stays open even when the viewport gets cramped.
    pub pinned: bool,
    /// Preferred width, or height for the timeline.
    pub size: f32,
}

impl Default for PanelPrefs {
    fn default() -> Self {
        Self {
            open: true,
            pinned: false,
            size: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct LayoutPrefs {
    pub rail: PanelPrefs,
    pub inspector: PanelPrefs,
    pub timeline: PanelPrefs,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Slot {
    pub open: bool,
    /// Folded to make room, not because the user closed it.
    pub auto_folded: bool,
    pub size: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Solved {
    pub rail: Slot,
    pub inspector: Slot,
    pub timeline: Slot,
}

#[derive(Debug, Default)]
pub(crate) struct Workspace {
    pub prefs: LayoutPrefs,
    /// Panels the user opened although there is no room for them. Cleared once they fit again.
    forced: [bool; 3],
    available: Vec2,
}

impl Workspace {
    pub fn new(prefs: LayoutPrefs) -> Self {
        Self {
            prefs,
            ..Self::default()
        }
    }

    pub fn panel_mut(&mut self, id: PanelId) -> &mut PanelPrefs {
        match id {
            PanelId::Rail => &mut self.prefs.rail,
            PanelId::Inspector => &mut self.prefs.inspector,
            PanelId::Timeline => &mut self.prefs.timeline,
        }
    }

    pub fn is_pinned(&self, id: PanelId) -> bool {
        self.panel(id).pinned
    }

    fn panel(&self, id: PanelId) -> &PanelPrefs {
        match id {
            PanelId::Rail => &self.prefs.rail,
            PanelId::Inspector => &self.prefs.inspector,
            PanelId::Timeline => &self.prefs.timeline,
        }
    }

    /// Lays out the panels in the area below the toolbars.
    pub fn solve(&mut self, available: Vec2) -> Solved {
        self.available = available;
        let free = solve(&self.prefs, [false; 3], available);
        for (forced, slot) in self
            .forced
            .iter_mut()
            .zip([free.rail, free.inspector, free.timeline])
        {
            *forced &= slot.auto_folded;
        }
        solve(&self.prefs, self.forced, available)
    }

    fn slot(&self, id: PanelId) -> Slot {
        let solved = solve(&self.prefs, self.forced, self.available);
        match id {
            PanelId::Rail => solved.rail,
            PanelId::Inspector => solved.inspector,
            PanelId::Timeline => solved.timeline,
        }
    }

    pub fn is_open(&self, id: PanelId) -> bool {
        self.slot(id).open
    }

    pub fn toggle(&mut self, id: PanelId) {
        if self.is_open(id) {
            let panel = self.panel_mut(id);
            panel.open = false;
            panel.pinned = false;
            self.forced[id as usize] = false;
        } else {
            self.show(id);
        }
    }

    /// Opens a panel even if it was folded to make room.
    pub fn show(&mut self, id: PanelId) {
        self.panel_mut(id).open = true;
        if !self.is_open(id) {
            // The panel asked for last wins the room between the two side panels.
            match id {
                PanelId::Rail => self.forced[PanelId::Inspector as usize] = false,
                PanelId::Inspector => self.forced[PanelId::Rail as usize] = false,
                PanelId::Timeline => {}
            }
            self.forced[id as usize] = true;
        }
    }

    pub fn toggle_pin(&mut self, id: PanelId) {
        let panel = self.panel_mut(id);
        panel.pinned = !panel.pinned;
        panel.open |= panel.pinned;
    }

    pub fn reset(&mut self) {
        self.prefs = LayoutPrefs::default();
        self.forced = [false; 3];
    }

    /// Lets the user drag the inner edge of a panel. Call at the end of the panel's contents.
    pub fn splitter(&mut self, ui: &egui::Ui, panel: Rect, id: PanelId, slot: Slot) {
        const GRAB: f32 = 6.0;
        let limits = id.limits();
        let (edge, cursor) = match id {
            PanelId::Rail => (
                Rect::from_min_max(egui::pos2(panel.right() - GRAB, panel.top()), panel.max),
                egui::CursorIcon::ResizeHorizontal,
            ),
            PanelId::Inspector => (
                Rect::from_min_max(panel.min, egui::pos2(panel.left() + GRAB, panel.bottom())),
                egui::CursorIcon::ResizeHorizontal,
            ),
            PanelId::Timeline => (
                Rect::from_min_max(panel.min, egui::pos2(panel.right(), panel.top() + GRAB)),
                egui::CursorIcon::ResizeVertical,
            ),
        };
        let response = ui
            .interact(edge, ui.id().with("splitter"), Sense::click_and_drag())
            .on_hover_cursor(cursor);
        if response.hovered() || response.dragged() {
            let stroke = egui::Stroke::new(2.0_f32, ui.visuals().selection.stroke.color);
            let (from, to) = match id {
                PanelId::Rail => (panel.right_top(), panel.right_bottom()),
                PanelId::Inspector => (panel.left_top(), panel.left_bottom()),
                PanelId::Timeline => (panel.left_top(), panel.right_top()),
            };
            ui.painter().line_segment([from, to], stroke);
        }
        if response.double_clicked() {
            self.panel_mut(id).size = 0.0;
        } else if response.dragged()
            && let Some(pointer) = response.interact_pointer_pos()
        {
            let wanted = match id {
                PanelId::Rail => pointer.x - panel.left(),
                PanelId::Inspector => panel.right() - pointer.x,
                PanelId::Timeline => panel.bottom() - pointer.y,
            };
            let room = match id {
                PanelId::Timeline => self.available.y - VIEW_MIN.y,
                _ => self.available.x - self.other_side(id) - VIEW_MIN.x,
            };
            let max = limits.max.min(room.max(limits.hard_min));
            // A drag that the solver had to refuse must not leave a preference behind.
            if (wanted - slot.size).abs() > 0.5 {
                let previous = self.panel(id).size;
                self.panel_mut(id).size = wanted.clamp(limits.min.min(max), max);
                if !self.is_open(id) {
                    self.panel_mut(id).size = previous;
                }
            }
        }
        response.on_hover_text("Drag to resize, double-click to reset");
    }

    fn other_side(&self, id: PanelId) -> f32 {
        let other = if id == PanelId::Rail {
            PanelId::Inspector
        } else {
            PanelId::Rail
        };
        self.slot(other).size
    }
}

fn preferred(prefs: &PanelPrefs, limits: &Limits) -> f32 {
    if prefs.size > 0.0 && prefs.size.is_finite() {
        prefs.size.clamp(limits.min, limits.max)
    } else {
        limits.default
    }
}

fn solve(prefs: &LayoutPrefs, forced: [bool; 3], available: Vec2) -> Solved {
    let rail_limits = PanelId::Rail.limits();
    let inspector_limits = PanelId::Inspector.limits();
    let keep_rail = prefs.rail.pinned || forced[PanelId::Rail as usize];
    let keep_inspector = prefs.inspector.pinned || forced[PanelId::Inspector as usize];
    let mut rail = prefs.rail.open;
    let mut inspector = prefs.inspector.open;

    let budget = available.x - VIEW_COMFORT.x;
    let fits = |rail: bool, inspector: bool| {
        let side = |open, limits: &Limits| if open { limits.min } else { STRIP };
        side(rail, &rail_limits) + side(inspector, &inspector_limits) <= budget
    };
    // The inspector follows the selection, so it is the last side panel to go.
    if rail && !keep_rail && !fits(rail, inspector) {
        rail = false;
    }
    if inspector && !keep_inspector && !fits(rail, inspector) {
        inspector = false;
    }

    let mut widths = [
        if rail {
            preferred(&prefs.rail, &rail_limits)
        } else {
            STRIP
        },
        if inspector {
            preferred(&prefs.inspector, &inspector_limits)
        } else {
            STRIP
        },
    ];
    // Shrink towards the minimum, then towards the hard minimum if pinned panels compete.
    for (floor, budget) in [
        ([rail_limits.min, inspector_limits.min], budget),
        (
            [rail_limits.hard_min, inspector_limits.hard_min],
            available.x - VIEW_MIN.x,
        ),
    ] {
        let floor = [floor[0].min(widths[0]), floor[1].min(widths[1])];
        let excess = widths[0] + widths[1] - budget;
        let slack = widths[0] + widths[1] - floor[0] - floor[1];
        if excess > 0.0 && slack > 0.0 {
            let share = (excess / slack).min(1.0);
            widths[0] -= (widths[0] - floor[0]) * share;
            widths[1] -= (widths[1] - floor[1]) * share;
        }
    }

    let limits = PanelId::Timeline.limits();
    let keep_timeline = prefs.timeline.pinned || forced[PanelId::Timeline as usize];
    let comfort = available.y - VIEW_COMFORT.y;
    let timeline = prefs.timeline.open && (keep_timeline || comfort >= limits.min);
    let height = if timeline {
        let room = if keep_timeline {
            comfort.max(limits.min).min(available.y - VIEW_MIN.y)
        } else {
            comfort
        };
        preferred(&prefs.timeline, &limits)
            .min(room)
            .max(limits.hard_min)
    } else {
        TRANSPORT
    };

    let slot = |open: bool, wanted: bool, size: f32| Slot {
        open,
        auto_folded: wanted && !open,
        size: size.round(),
    };
    Solved {
        rail: slot(rail, prefs.rail.open, widths[0]),
        inspector: slot(inspector, prefs.inspector.open, widths[1]),
        timeline: slot(timeline, prefs.timeline.open, height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL_HD: Vec2 = Vec2::new(1920.0, 1038.0);
    const HD: Vec2 = Vec2::new(1280.0, 678.0);

    fn view(solved: &Solved, available: Vec2) -> Vec2 {
        Vec2::new(
            available.x - solved.rail.size - solved.inspector.size,
            available.y - solved.timeline.size,
        )
    }

    #[test]
    fn everything_is_open_at_common_desktop_sizes() {
        for size in [FULL_HD, HD] {
            let solved = Workspace::default().solve(size);
            assert!(solved.rail.open && solved.inspector.open && solved.timeline.open);
            assert_eq!(solved.rail.size, 268.0);
            let view = view(&solved, size);
            assert!(view.x >= VIEW_COMFORT.x && view.y >= VIEW_COMFORT.y);
        }
    }

    #[test]
    fn the_viewport_stays_comfortable_at_every_window_and_display_scale() {
        for width in (400..2600).step_by(20) {
            for height in (300..1500).step_by(50) {
                let size = Vec2::new(width as f32, height as f32);
                let solved = Workspace::default().solve(size);
                let view = view(&solved, size);
                // Two icon strips and the transport row are all that remains when space runs out.
                assert!(
                    view.x >= VIEW_COMFORT.x.min(size.x - 2.0 * STRIP) - 1.0,
                    "{size:?} {solved:?}"
                );
                assert!(
                    view.y >= VIEW_COMFORT.y.min(size.y - TRANSPORT) - 1.0,
                    "{size:?} {solved:?}"
                );
            }
        }
    }

    #[test]
    fn preferred_sizes_come_back_when_the_window_grows() {
        let mut workspace = Workspace::default();
        workspace.prefs.rail.size = 400.0;
        workspace.prefs.inspector.size = 420.0;
        workspace.prefs.timeline.size = 500.0;
        assert_eq!(workspace.solve(FULL_HD).rail.size, 400.0);

        let small = workspace.solve(Vec2::new(1200.0, 678.0));
        assert!(small.rail.open && small.rail.size < 400.0);
        assert!(small.timeline.size < 500.0);
        let tiny = workspace.solve(Vec2::new(700.0, 400.0));
        assert!(tiny.rail.auto_folded && tiny.inspector.auto_folded && tiny.timeline.auto_folded);

        let restored = workspace.solve(FULL_HD);
        assert_eq!(restored.rail.size, 400.0);
        assert_eq!(restored.inspector.size, 420.0);
        assert_eq!(restored.timeline.size, 500.0);
    }

    #[test]
    fn the_rail_folds_before_the_inspector() {
        let solved = Workspace::default().solve(Vec2::new(853.0, 678.0));
        assert!(solved.rail.auto_folded);
        assert!(solved.inspector.open);
    }

    #[test]
    fn pinned_panels_stay_open_and_leave_a_viewport() {
        let mut workspace = Workspace::default();
        workspace.toggle_pin(PanelId::Rail);
        workspace.toggle_pin(PanelId::Inspector);
        workspace.toggle_pin(PanelId::Timeline);
        let size = Vec2::new(640.0, 400.0);
        let solved = workspace.solve(size);
        assert!(solved.rail.open && solved.inspector.open && solved.timeline.open);
        let view = view(&solved, size);
        assert!(view.x >= VIEW_MIN.x && view.y >= VIEW_MIN.y, "{view:?}");
    }

    #[test]
    fn opening_a_folded_panel_overrides_the_automatic_choice_until_it_fits() {
        let narrow = Vec2::new(700.0, 678.0);
        let mut workspace = Workspace::default();
        assert!(workspace.solve(narrow).inspector.auto_folded);
        workspace.toggle(PanelId::Inspector);
        assert!(workspace.solve(narrow).inspector.open);
        // The rail takes the room when it is asked for last.
        workspace.toggle(PanelId::Rail);
        let solved = workspace.solve(narrow);
        assert!(solved.rail.open && !solved.inspector.open);

        assert!(workspace.solve(FULL_HD).rail.open);
        assert!(workspace.solve(narrow).rail.auto_folded);
    }

    #[test]
    fn a_closed_panel_stays_closed_when_space_returns() {
        let mut workspace = Workspace::default();
        workspace.solve(FULL_HD);
        workspace.toggle(PanelId::Rail);
        let solved = workspace.solve(FULL_HD);
        assert!(!solved.rail.open && !solved.rail.auto_folded);
    }

    #[test]
    fn dragging_an_edge_changes_the_remembered_size() {
        let ctx = egui::Context::default();
        let mut workspace = Workspace::default();
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, FULL_HD)),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                let solved = workspace.solve(ctx.available_rect().size());
                egui::SidePanel::left("rail")
                    .exact_width(solved.rail.size)
                    .resizable(false)
                    .frame(egui::Frame::new().inner_margin(8.0))
                    .show(ctx, |ui| {
                        let panel = ui.max_rect().expand(8.0);
                        workspace.splitter(ui, panel, PanelId::Rail, solved.rail);
                    });
            });
        };
        let at = |x: f32| egui::pos2(x, 300.0);
        let press = |x: f32, pressed: bool| egui::Event::PointerButton {
            pos: at(x),
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        frame(vec![egui::Event::PointerMoved(at(265.0))]);
        frame(vec![press(265.0, true)]);
        frame(vec![egui::Event::PointerMoved(at(330.0))]);
        frame(vec![egui::Event::PointerMoved(at(380.0))]);
        frame(vec![press(380.0, false)]);
        frame(vec![egui::Event::PointerMoved(at(500.0))]);
        assert!(
            (workspace.prefs.rail.size - 380.0).abs() < 1.0,
            "{:?}",
            workspace.prefs
        );
    }

    #[test]
    fn damaged_sizes_fall_back_to_the_default() {
        let mut workspace = Workspace::default();
        workspace.prefs.rail.size = f32::NAN;
        workspace.prefs.inspector.size = 1.0e9;
        let solved = workspace.solve(Vec2::new(3000.0, 1500.0));
        assert_eq!(solved.rail.size, 268.0);
        assert_eq!(solved.inspector.size, 520.0);
    }
}
