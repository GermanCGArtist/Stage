//! Time curves that hurry through the parts of a recording in which nothing happens.

use serde::{Deserialize, Serialize};

use crate::{EasingKind, StageProject, TICKS_PER_SECOND, TimeRemapPoint};

/// What happened in one second of a recording.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Moment {
    /// The furthest way that a player went, in blocks.
    pub moved: f32,
    /// Blocks that changed close to a player.
    pub edits: u32,
}

/// The seconds of one untrimmed recording.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClipActivity {
    pub clip: String,
    pub seconds: Vec<Moment>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TimelapseSettings {
    /// How many times faster idle time passes than building.
    pub idle_speed: f32,
    /// How many times faster walking around passes than building.
    pub walk_speed: f32,
}

impl Default for TimelapseSettings {
    fn default() -> Self {
        Self {
            idle_speed: 20.0,
            walk_speed: 2.0,
        }
    }
}

/// Shares of the recorded time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct TimelapseSummary {
    pub building: f32,
    pub walking: f32,
    pub idle: f32,
}

/// Shorter pauses than this belong to the work around them.
const SHORT_PAUSE_SECS: usize = 6;
/// The curve stays easy to edit by hand.
const MAX_POINTS: usize = 200;

#[derive(Clone, Copy, PartialEq)]
enum Doing {
    Building,
    Walking,
    Idle,
}

fn classify(seconds: &[Moment]) -> Vec<Doing> {
    let mut doing: Vec<Doing> = seconds
        .iter()
        .map(|moment| match moment {
            Moment { edits: 1.., .. } => Doing::Building,
            Moment { moved, .. } if *moved > 0.5 => Doing::Walking,
            _ => Doing::Idle,
        })
        .collect();
    // Between two placed blocks a player often walks or thinks for a moment.
    let mut last_building: Option<usize> = None;
    for index in 0..doing.len() {
        if doing[index] == Doing::Building {
            if let Some(last) = last_building
                && index - last <= SHORT_PAUSE_SECS
            {
                doing[last..index].fill(Doing::Building);
            }
            last_building = Some(index);
        }
    }
    let mut index = 0;
    while index < doing.len() {
        let run = doing[index..]
            .iter()
            .take_while(|other| **other == doing[index])
            .count();
        if doing[index] == Doing::Idle && run < SHORT_PAUSE_SECS {
            doing[index..index + run].fill(Doing::Walking);
        }
        index += run;
    }
    doing
}

impl StageProject {
    /// Lays the curve from video time to replay time so that idle time passes quickly. The
    /// length of the video stays. Returns `None` when nothing is known about the clips.
    pub fn skip_idle_time(
        &mut self,
        activity: &[ClipActivity],
        settings: TimelapseSettings,
    ) -> Option<TimelapseSummary> {
        let ticks_per_second = TICKS_PER_SECOND as u64;
        // Length in ticks and share of the video per replay tick.
        let mut parts: Vec<(f64, f64)> = Vec::new();
        let mut spent = [0.0_f64; 3];
        let mut known = false;
        for clip in self.clips.iter().filter(|clip| clip.enabled) {
            let end = clip.trim_out_ticks.min(clip.total_ticks);
            let mut tick = clip.trim_in_ticks.min(end);
            let seconds = activity.iter().find(|other| other.clip == clip.id);
            known |= seconds.is_some();
            let doing = classify(seconds.map_or(&[], |clip| &clip.seconds));
            while tick < end {
                let second = tick / ticks_per_second;
                let until = ((second + 1) * ticks_per_second).min(end);
                let now = doing
                    .get(second as usize)
                    .copied()
                    // Nothing is known about it, so it keeps its place.
                    .unwrap_or(Doing::Building);
                let length = (until - tick) as f64;
                spent[now as usize] += length;
                let speed = match now {
                    Doing::Building => 1.0,
                    Doing::Walking => settings.walk_speed,
                    Doing::Idle => settings.idle_speed,
                };
                parts.push((length, 1.0 / f64::from(speed.clamp(1.0, 10_000.0))));
                tick = until;
            }
        }
        let total: f64 = parts.iter().map(|part| part.0).sum();
        if !known || total <= 0.0 {
            return None;
        }
        // Speeds up and slows down over a few seconds.
        let shares: Vec<f64> = (0..parts.len())
            .map(|index| {
                let near = &parts[index.saturating_sub(2)..(index + 3).min(parts.len())];
                let logs: f64 = near.iter().map(|part| part.1.ln()).sum();
                (logs / near.len() as f64).exp()
            })
            .collect();
        let mut curve = vec![(0.0, 0.0)];
        let (mut video, mut replay) = (0.0, 0.0);
        for ((length, _), share) in parts.iter().zip(&shares) {
            video += length * share;
            replay += length;
            curve.push((video, replay));
        }
        for point in &mut curve {
            *point = (point.0 / video, point.1 / total);
        }
        let mut tolerance =
            0.5 * self.timeline.frame_duration() / self.timeline.target_duration_secs;
        let kept = loop {
            let kept = simplify(&curve, tolerance);
            if kept.len() <= MAX_POINTS {
                break kept;
            }
            tolerance *= 1.5;
        };
        self.timeline.time_remap = kept
            .into_iter()
            .map(|(output_norm, replay_norm)| TimeRemapPoint {
                output_norm,
                replay_norm,
                easing: EasingKind::Linear,
            })
            .collect();
        let share = |doing: Doing| (spent[doing as usize] / total) as f32;
        Some(TimelapseSummary {
            building: share(Doing::Building),
            walking: share(Doing::Walking),
            idle: share(Doing::Idle),
        })
    }
}

/// Leaves out points that lie within `tolerance` of video time of the line between the others.
fn simplify(curve: &[(f64, f64)], tolerance: f64) -> Vec<(f64, f64)> {
    let mut keep = vec![false; curve.len()];
    let last = curve.len() - 1;
    (keep[0], keep[last]) = (true, true);
    let mut open = vec![(0, last)];
    while let Some((from, to)) = open.pop() {
        let (a, b) = (curve[from], curve[to]);
        let far = (from + 1..to)
            .map(|index| {
                let t = (curve[index].1 - a.1) / (b.1 - a.1).max(1e-12);
                (index, (a.0 + (b.0 - a.0) * t - curve[index].0).abs())
            })
            .max_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((index, error)) = far
            && error > tolerance
        {
            keep[index] = true;
            open.extend([(from, index), (index, to)]);
        }
    }
    (curve.iter().zip(keep))
        .filter_map(|(point, keep)| keep.then_some(*point))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{effective_speed_multiplier, output_time_to_replay_tick};

    #[test]
    fn idle_time_passes_quickly_and_building_slowly() {
        let mut project = StageProject::demo_citadel();
        project.clips.truncate(1);
        let clip = &mut project.clips[0];
        (clip.total_ticks, clip.trim_in_ticks, clip.trim_out_ticks) = (60_000, 0, 60_000);
        project.set_target_duration(60.0);
        // Builds for 1000 s with short pauses, is away for 1000 s, then walks for 1000 s.
        let seconds = (0..3000)
            .map(|second| match second {
                0..1000 => Moment {
                    edits: u32::from(second % 4 == 0),
                    moved: 0.0,
                },
                1000..2000 => Moment::default(),
                _ => Moment {
                    moved: 4.0,
                    edits: 0,
                },
            })
            .collect();
        let activity = [ClipActivity {
            clip: project.clips[0].id.clone(),
            seconds,
        }];
        let settings = TimelapseSettings::default();
        let summary = project.skip_idle_time(&activity, settings).unwrap();
        for share in [summary.building, summary.walking, summary.idle] {
            assert!((share - 1.0 / 3.0).abs() < 0.01, "{summary:?}");
        }
        let speed = |time| effective_speed_multiplier(time, &project.timeline, 60_000);
        // 1000 + 50 + 500 parts in 60 seconds.
        let building = 1550.0 / 60.0;
        assert!(
            (speed(20.0) / building - 1.0).abs() < 0.03,
            "{}",
            speed(20.0)
        );
        assert!(
            (speed(39.6) / building - 20.0).abs() < 1.5,
            "{}",
            speed(39.6)
        );
        assert!(
            (speed(50.0) / building - 2.0).abs() < 0.06,
            "{}",
            speed(50.0)
        );
        let points = &project.timeline.time_remap;
        assert!(points.len() < 30, "{} points", points.len());
        assert!(points.is_sorted_by(|a, b| {
            a.output_norm < b.output_norm && a.replay_norm < b.replay_norm
        }));
        assert_eq!(
            output_time_to_replay_tick(60.0, &project.timeline, 60_000),
            60_000.0
        );
        // Without any knowledge the curve stays as it is.
        let before = project.clone();
        assert!(project.skip_idle_time(&[], settings).is_none());
        assert_eq!(project, before);
    }
}
