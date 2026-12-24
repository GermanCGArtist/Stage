//! Looks and camera paths that a person keeps for other projects.

use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{
    CameraInterpolation, CameraKeyframe, CameraMotion, CameraPose, CameraTrack, EasingKind,
    LookPresetKind, LookSettings, StageProject,
};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UserPresets {
    pub looks: Vec<SavedLook>,
    pub cameras: Vec<SavedCamera>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedLook {
    pub name: String,
    pub look: LookSettings,
}

/// The path of a camera as seen from its first keyframe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedCamera {
    pub name: String,
    pub interpolation: CameraInterpolation,
    #[serde(default)]
    pub motion: CameraMotion,
    pub steps: Vec<SavedStep>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SavedStep {
    /// Seconds after the first keyframe.
    pub after_secs: f64,
    /// Blocks to the right, up and ahead.
    pub moved: [f32; 3],
    pub turned_deg: f32,
    pub pitch_deg: f32,
    pub roll_deg: f32,
    pub fov_deg: f32,
    pub focal_length_mm: f32,
    pub focus_distance: f32,
    pub aperture_fstop: f32,
    pub easing: EasingKind,
}

impl SavedLook {
    /// Changes the picture, but neither the renderer nor what drives the clock.
    pub fn apply(&self, project: &mut StageProject) {
        project.look = LookSettings {
            renderer: project.look.renderer,
            clock: project.look.clock,
            preset: LookPresetKind::Custom,
            ..self.look.clone()
        };
    }
}

fn level(yaw_deg: f32) -> CameraPose {
    CameraPose {
        position: glam::Vec3::ZERO,
        yaw_deg,
        pitch_deg: 0.0,
        roll_deg: 0.0,
        fov_deg: 70.0,
    }
}

impl SavedCamera {
    /// `None` for a camera without keyframes.
    pub fn of(project: &StageProject, track: &CameraTrack, name: String) -> Option<Self> {
        // The keyframes of a following camera are offsets, so the shots are what counts.
        let shots: Vec<_> = track
            .keyframes
            .iter()
            .filter_map(|key| Some((key, project.camera_shot(track, key.time_secs)?)))
            .collect();
        let (first_key, first) = shots.first()?;
        let view = level(first.yaw_deg);
        let mut last_turn = 0.0;
        let steps = shots
            .iter()
            .map(|(key, shot)| {
                let way = shot.position - first.position;
                // Keeps turns of more than half a circle.
                let turn = shot.yaw_deg - first.yaw_deg;
                let turn = turn - 360.0 * ((turn - last_turn) / 360.0).round();
                last_turn = turn;
                SavedStep {
                    after_secs: key.time_secs - first_key.time_secs,
                    moved: [way.dot(view.right()), way.y, way.dot(view.forward())],
                    turned_deg: turn,
                    pitch_deg: shot.pitch_deg,
                    roll_deg: shot.roll_deg,
                    fov_deg: shot.fov_deg,
                    focal_length_mm: shot.focal_length_mm,
                    focus_distance: shot.focus_distance,
                    aperture_fstop: shot.aperture_fstop,
                    easing: key.easing,
                }
            })
            .collect();
        Some(Self {
            name,
            interpolation: track.interpolation,
            motion: CameraMotion {
                // A place in one world means nothing in another.
                look_at: None,
                ..track.motion
            },
            steps,
        })
    }

    /// Adds a camera that starts at the playhead with this position and direction. The path is
    /// shortened to what is left of the video. `None` if even that is too short.
    pub fn add_to(&self, project: &mut StageProject, start: CameraPose) -> Option<usize> {
        let length = self.steps.last()?.after_secs.max(0.0);
        let frame = project.timeline.frame_duration();
        let from = project.timeline.snap_time(project.timeline.playhead_secs);
        let left = project.timeline.target_duration_secs - from;
        if left < frame * (self.steps.len() - 1) as f64 {
            return None;
        }
        let pace = if length > left { left / length } else { 1.0 };
        let view = level(start.yaw_deg);
        let keyframes = self.steps.iter().enumerate().map(|(index, step)| {
            let [right, up, ahead] = step.moved;
            CameraKeyframe {
                id: format!("key_{}", index + 1),
                time_secs: from + step.after_secs * pace,
                position: start.position
                    + view.right() * right
                    + glam::Vec3::Y * up
                    + view.forward() * ahead,
                yaw_deg: start.yaw_deg + step.turned_deg,
                pitch_deg: step.pitch_deg,
                roll_deg: step.roll_deg,
                fov_deg: step.fov_deg,
                focal_length_mm: step.focal_length_mm,
                focus_distance: step.focus_distance,
                aperture_fstop: step.aperture_fstop,
                easing: step.easing,
            }
        });
        let keyframes = keyframes.collect();
        let index = project.create_camera(start);
        let track = &mut project.camera_tracks[index];
        track.name.clone_from(&self.name);
        track.interpolation = self.interpolation;
        track.motion = self.motion;
        track.keyframes = keyframes;
        Some(index)
    }
}

impl UserPresets {
    pub fn default_path() -> Option<PathBuf> {
        crate::paths::config_dir().map(|dir| dir.join("presets.json"))
    }

    /// A missing file holds no presets.
    pub fn load(path: &Path) -> io::Result<Self> {
        match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error),
        }
    }

    /// Changes the file. Reads it again first, so that presets from another window survive, and
    /// leaves a file alone that it cannot read.
    pub fn edit(path: &Path, change: impl FnOnce(&mut Self)) -> io::Result<Self> {
        let mut presets = Self::load(path)?;
        change(&mut presets);
        let bytes = serde_json::to_vec_pretty(&presets).map_err(io::Error::other)?;
        crate::paths::write_atomic(path, &bytes)?;
        Ok(presets)
    }

    /// Replaces the look with the same name.
    pub fn keep_look(&mut self, saved: SavedLook) {
        self.looks.retain(|other| other.name != saved.name);
        self.looks.push(saved);
    }

    /// Replaces the camera with the same name.
    pub fn keep_camera(&mut self, saved: SavedCamera) {
        self.cameras.retain(|other| other.name != saved.name);
        self.cameras.push(saved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn a_saved_camera_path_starts_at_the_new_view() {
        let mut project = StageProject::demo_citadel();
        project.set_target_duration(60.0);
        project.timeline.playhead_secs = 10.0;
        let mut start = level(30.0);
        start.position = Vec3::new(5.0, 70.0, 5.0);
        let first = project.create_camera(start);
        let mut second = project.camera_tracks[first].keyframes[0].clone();
        second.id = "later".into();
        second.time_secs = 14.0;
        second.position += start.forward() * 8.0 + start.right() * 2.0 + Vec3::Y * 3.0;
        second.yaw_deg += 45.0;
        project.camera_tracks[first].keyframes.push(second);

        let track = &project.camera_tracks[first];
        let saved = SavedCamera::of(&project, track, "Rise".into()).unwrap();
        let mut elsewhere = level(-100.0);
        elsewhere.position = Vec3::new(-400.0, 20.0, 90.0);
        project.timeline.playhead_secs = 40.0;
        let added = saved.add_to(&mut project, elsewhere).unwrap();
        let track = &project.camera_tracks[added];
        assert_eq!(track.name, "Rise");
        let [a, b] = &track.keyframes[..] else {
            panic!("two keyframes")
        };
        assert_eq!((a.time_secs, b.time_secs), (40.0, 44.0));
        assert!(a.position.distance(elsewhere.position) < 1e-3);
        let end = elsewhere.position
            + elsewhere.forward() * 8.0
            + elsewhere.right() * 2.0
            + Vec3::Y * 3.0;
        assert!(b.position.distance(end) < 1e-3);
        assert!((b.yaw_deg - -55.0).abs() < 1e-3);

        // Near the end it plays faster, and at the end there is no room.
        project.timeline.playhead_secs = 58.0;
        let added = saved.add_to(&mut project, elsewhere).unwrap();
        assert_eq!(project.camera_tracks[added].keyframes[1].time_secs, 60.0);
        project.timeline.playhead_secs = 60.0;
        let cameras = project.camera_tracks.len();
        assert!(saved.add_to(&mut project, elsewhere).is_none());
        assert_eq!(project.camera_tracks.len(), cameras);
    }

    #[test]
    fn presets_survive_and_damaged_files_are_left_alone() {
        let dir = std::env::temp_dir().join(format!("stage-presets-{}", std::process::id()));
        let file = dir.join("presets.json");
        let mut project = StageProject::demo_citadel();
        project.look.exposure_ev = 1.25;
        let look = SavedLook {
            name: "Mine".into(),
            look: project.look.clone(),
        };
        for _ in 0..2 {
            let look = look.clone();
            UserPresets::edit(&file, |presets| presets.keep_look(look)).unwrap();
        }
        let again = UserPresets::load(&file).unwrap();
        assert_eq!(again.looks, [look]);
        project.look = LookSettings::from_preset(LookPresetKind::NeonNight);
        again.looks[0].apply(&mut project);
        assert_eq!(project.look.exposure_ev, 1.25);

        std::fs::write(&file, b"{ broken").unwrap();
        assert!(UserPresets::edit(&file, |_| {}).is_err());
        assert_eq!(std::fs::read(&file).unwrap(), b"{ broken");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
