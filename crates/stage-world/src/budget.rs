//! Fits the loaded world into a GPU memory limit by scaling its detail rings.
//!
//! Level 0 is the detail chosen in the settings. Every level treats terrain as if it were
//! `2^(1/4)` times farther away, so distant terrain gets coarser first and the full-detail
//! ring shrinks toward the camera. Nothing disappears while LODs are enabled.

pub(crate) const MAX_LEVEL: u8 = 16;
/// Smallest radius of full-detail chunks the budget may choose.
const MIN_NEAR: u32 = 2;
/// Below this change a new limit is measurement noise.
const NOISE: f64 = 0.05;

fn scale(level: u8) -> f64 {
    2f64.powf(f64::from(level) / 4.0)
}

/// Distance used to pick the detail of terrain `distance` chunks away.
pub(crate) fn detail_distance(distance: u32, level: u8) -> u32 {
    (f64::from(distance) * scale(level)) as u32
}

/// A settings radius after the budget moved it toward the camera.
pub(crate) fn scaled_radius(radius: u32, level: u8) -> u32 {
    ((f64::from(radius) / scale(level)).round() as u32).max(MIN_NEAR.min(radius))
}

/// Size of a mesh built at `from` when it is rebuilt at `to`. Faces per area halve every
/// two levels because the cell size doubles every four.
pub(crate) fn rescaled(bytes: usize, from: u8, to: u8) -> usize {
    (bytes as f64 * 2f64.powf((f64::from(from) - f64::from(to)) / 2.0)) as usize
}

#[derive(Default)]
pub(crate) struct DetailBudget {
    limit: Option<usize>,
    level: u8,
    /// Camera chunk and limit of the last raise. Detail stays down until one of them changes,
    /// otherwise a wrong size estimate would switch between two levels forever.
    hold: Option<((i32, i32), usize)>,
}

impl DetailBudget {
    pub fn level(&self) -> u8 {
        self.level
    }

    /// Returns true when the limit changed enough to matter.
    pub fn set_limit(&mut self, limit: usize) -> bool {
        let changed = self
            .limit
            .is_none_or(|old| old.abs_diff(limit) as f64 > old as f64 * NOISE);
        if changed {
            self.limit = Some(limit);
        }
        changed
    }

    /// Raises the level until `projected` fits. Returns true when the level changed.
    pub fn raise(&mut self, camera: (i32, i32), projected: impl Fn(u8) -> usize) -> bool {
        let Some(limit) = self.limit else {
            return false;
        };
        if self.level >= MAX_LEVEL || projected(self.level) <= limit {
            return false;
        }
        while self.level < MAX_LEVEL {
            self.level += 1;
            if projected(self.level) <= limit / 10 * 9 {
                break;
            }
        }
        self.hold = Some((camera, limit));
        true
    }

    /// Lowers the level while `projected` leaves room. Call only when nothing is loading.
    pub fn lower(
        &mut self,
        camera: (i32, i32),
        near: u32,
        projected: impl Fn(u8) -> usize,
    ) -> bool {
        let Some(limit) = self.limit else {
            return false;
        };
        if let Some((from, old)) = self.hold {
            let moved = from.0.abs_diff(camera.0).max(from.1.abs_diff(camera.1));
            if moved < near.max(4) && limit <= old / 4 * 5 {
                return false;
            }
        }
        let before = self.level;
        while self.level > 0 && projected(self.level - 1) <= limit / 10 * 8 {
            self.level -= 1;
        }
        self.level != before
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_keeps_the_settings() {
        for d in [0, 1, 16, 33, 4096, 4_000_000] {
            assert_eq!(detail_distance(d, 0), d);
            assert_eq!(scaled_radius(d, 0), d);
        }
        assert_eq!(scaled_radius(32, 4), 16);
        assert_eq!(scaled_radius(32, MAX_LEVEL), 2);
        assert_eq!(scaled_radius(1, MAX_LEVEL), 1);
    }

    #[test]
    fn raises_until_it_fits_and_does_not_flip_back() {
        let size = |level| rescaled(1000, 0, level);
        let mut b = DetailBudget::default();
        assert!(!b.raise((0, 0), size), "no limit, no change");
        assert!(b.set_limit(400));
        assert!(b.raise((0, 0), size));
        let level = b.level();
        assert!(size(level) <= 360 && size(level - 1) > 360);
        assert!(!b.raise((0, 0), size));
        // An estimate that promises too much must not undo the raise on the spot.
        assert!(!b.lower((1, 0), 8, |_| 0));
        assert!(b.lower((8, 0), 8, |_| 0));
        assert_eq!(b.level(), 0);
    }

    #[test]
    fn a_larger_limit_restores_detail() {
        let size = |level| rescaled(1000, 0, level);
        let mut b = DetailBudget::default();
        b.set_limit(200);
        b.raise((0, 0), size);
        assert!(!b.set_limit(205), "noise is ignored");
        assert!(b.set_limit(2000));
        assert!(b.lower((0, 0), 8, size));
        assert_eq!(b.level(), 0);
    }

    #[test]
    fn an_impossible_limit_stops_at_the_last_level() {
        let mut b = DetailBudget::default();
        b.set_limit(1);
        assert!(b.raise((0, 0), |_| 1000));
        assert_eq!(b.level(), MAX_LEVEL);
        assert!(!b.raise((0, 0), |_| 1000));
    }
}
