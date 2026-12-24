//! Cameras that move along with a player, and ready-made camera moves.

use std::sync::Arc;

use glam::{Quat, Vec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    CameraKeyframe, CameraPose, CameraTrack, EasingKind, EvaluatedCamera, StageProject,
    evaluate_camera_track, output_time_to_replay_tick, shortest_angle_delta_deg,
};

/// Height above the feet that a camera aims at.
const AIM_HEIGHT: f32 = 1.2;

/// Where a player was at one tick of a recording.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathPoint {
    /// Counted from the start of the untrimmed recording.
    pub tick: u32,
    pub position: Vec3,
    pub yaw_deg: f32,
}

/// The way of a player through one recording, with only as many points as its shape needs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipPath {
    pub clip: String,
    #[serde(serialize_with = "write_points", deserialize_with = "read_points")]
    pub points: Vec<PathPoint>,
}

fn write_points<S: Serializer>(points: &[PathPoint], to: S) -> Result<S::Ok, S::Error> {
    to.collect_seq(points.iter().map(|point| {
        let [x, y, z] = point.position.to_array();
        (point.tick, x, y, z, point.yaw_deg)
    }))
}

fn read_points<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<PathPoint>, D::Error> {
    let raw = Vec::<(u32, f32, f32, f32, f32)>::deserialize(from)?;
    Ok(raw
        .into_iter()
        .map(|(tick, x, y, z, yaw_deg)| PathPoint {
            tick,
            position: Vec3::new(x, y, z),
            yaw_deg,
        })
        .collect())
}

impl ClipPath {
    fn at(&self, tick: f64) -> Option<(Vec3, f32)> {
        let next = self
            .points
            .partition_point(|point| f64::from(point.tick) <= tick);
        let after = self.points.get(next).or(self.points.last())?;
        let before = &self.points[next.saturating_sub(1)];
        let span = f64::from(after.tick.saturating_sub(before.tick)).max(1.0);
        let t = ((tick - f64::from(before.tick)) / span).clamp(0.0, 1.0) as f32;
        let turn = shortest_angle_delta_deg(before.yaw_deg, after.yaw_deg);
        Some((
            before.position.lerp(after.position, t),
            before.yaw_deg + turn * t,
        ))
    }
}

/// Paths of one player through the recordings of a project. Shared, because they can be long.
#[derive(Debug, Clone, Default)]
pub struct PlayerPath(pub Arc<Vec<ClipPath>>);

impl PartialEq for PlayerPath {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl Serialize for PlayerPath {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        self.0.as_ref().serialize(to)
    }
}

impl<'de> Deserialize<'de> for PlayerPath {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        Ok(Self(Arc::new(Vec::deserialize(from)?)))
    }
}

/// Carries a camera along with a player. Its keyframes stay where they were set, next to
/// `anchor`, and are moved by the way the player has gone from there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraFollow {
    pub player: String,
    /// Where the player stood when the camera began to follow.
    pub anchor: Vec3,
    #[serde(default)]
    pub anchor_yaw_deg: f32,
    /// Seconds of the video over which the way of the player is evened out.
    #[serde(default = "default_smoothing")]
    pub smoothing_secs: f32,
    /// Swings around with the player instead of keeping its compass direction.
    #[serde(default)]
    pub turns: bool,
    /// Keeps the player in the middle and in focus.
    #[serde(default)]
    pub aims: bool,
    pub path: PlayerPath,
}

const fn default_smoothing() -> f32 {
    1.0
}

impl CameraFollow {
    /// Starts to follow at `time`, without a jump in the picture.
    pub fn starting_at(
        project: &StageProject,
        time: f64,
        player: String,
        path: PlayerPath,
    ) -> Option<Self> {
        let mut follow = Self {
            player,
            anchor: Vec3::ZERO,
            anchor_yaw_deg: 0.0,
            smoothing_secs: default_smoothing(),
            turns: false,
            aims: true,
            path,
        };
        (follow.anchor, follow.anchor_yaw_deg) = follow.player_at(project, time)?;
        Some(follow)
    }

    /// The point that the camera aims at, in the space of the keyframes.
    pub fn target(&self) -> Vec3 {
        self.anchor + Vec3::Y * AIM_HEIGHT
    }

    /// Clips of the project that were not there when the path was read.
    pub fn misses_clips(&self, project: &StageProject) -> bool {
        project
            .clips
            .iter()
            .filter(|clip| clip.enabled)
            .any(|clip| !self.path.0.iter().any(|path| path.clip == clip.id))
    }

    fn sample(&self, project: &StageProject, time: f64) -> Option<(usize, Vec3, f32)> {
        let ticks = project.total_replay_ticks();
        let time = time.clamp(0.0, project.timeline.target_duration_secs);
        let tick = output_time_to_replay_tick(time, &project.timeline, ticks);
        let (index, local) = project.locate_clip_at_tick(tick)?;
        let clip = &project.clips[index];
        let known = |id: &str| {
            self.path
                .0
                .iter()
                .find(|path| path.clip == id && !path.points.is_empty())
        };
        if let Some(path) = known(&clip.id) {
            let (position, yaw) = path.at(local + clip.trim_in_ticks as f64)?;
            return Some((index, position, yaw));
        }
        // The player is not in this recording. Wait where they were last seen, or appear first.
        let enabled = |clip: &&crate::FlashbackClipRef| clip.enabled;
        let before = project.clips[..index].iter().rev().filter(enabled);
        let earlier = before.map(|clip| (clip, known(&clip.id)));
        for (clip, path) in earlier {
            if let Some((position, yaw)) = path.and_then(|p| p.at(clip.trim_out_ticks as f64)) {
                return Some((index, position, yaw));
            }
        }
        for clip in project.clips[index..].iter().filter(enabled) {
            if let Some((position, yaw)) =
                known(&clip.id).and_then(|p| p.at(clip.trim_in_ticks as f64))
            {
                return Some((index, position, yaw));
            }
        }
        None
    }

    /// The evened out position and direction of the player at a time of the video.
    pub fn player_at(&self, project: &StageProject, time: f64) -> Option<(Vec3, f32)> {
        self.evened_out(project, time, self.smoothing_secs)
    }

    fn evened_out(
        &self,
        project: &StageProject,
        time: f64,
        smoothing_secs: f32,
    ) -> Option<(Vec3, f32)> {
        let (clip, position, yaw) = self.sample(project, time)?;
        let spread = f64::from(smoothing_secs) * 0.5;
        if spread < 1e-3 {
            return Some((position, yaw));
        }
        // The samples lie on a fixed grid. They stay the same from frame to frame and only their
        // weights change, so that fast timelapses do not flicker.
        let step = spread / 4.0;
        let first = ((time - spread * 3.0) / step).ceil() as i64;
        let last = ((time + spread * 3.0) / step).floor() as i64;
        let (mut sum, mut heading, mut total) = (Vec3::ZERO, Vec3::ZERO, 0.0);
        for index in first..=last {
            let moment = index as f64 * step;
            if let Some((other, place, yaw)) = self.sample(project, moment)
                && other == clip
            {
                let weight = (-0.5 * ((moment - time) / spread).powi(2)).exp() as f32;
                let (sin, cos) = yaw.to_radians().sin_cos();
                // Relative to the middle, because coordinates can be large.
                sum += (place - position) * weight;
                heading += Vec3::new(sin, 0.0, cos) * weight;
                total += weight;
            }
        }
        if total <= 0.0 {
            return Some((position, yaw));
        }
        let turned = if heading.length_squared() > 1e-6 {
            heading.x.atan2(heading.z).to_degrees()
        } else {
            yaw
        };
        Some((position + sum / total, turned))
    }

    fn turn(&self, yaw_deg: f32) -> f32 {
        if self.turns {
            shortest_angle_delta_deg(self.anchor_yaw_deg, yaw_deg)
        } else {
            0.0
        }
    }

    pub(crate) fn apply(&self, project: &StageProject, camera: &mut EvaluatedCamera, time: f64) {
        let Some((player, yaw)) = self.player_at(project, time) else {
            return;
        };
        let turn = self.turn(yaw);
        let offset = camera.position - self.anchor;
        camera.position = player + Quat::from_rotation_y(-turn.to_radians()) * offset;
        camera.yaw_deg += turn;
        if self.aims {
            // The camera turns faster than it moves, or fast players would run out of the picture.
            let seen = self.evened_out(project, time, self.smoothing_secs * 0.25);
            let player = seen.map_or(player, |(position, _)| position);
            let way = player + Vec3::Y * AIM_HEIGHT - camera.position;
            camera.aim(way);
            camera.focus_distance = way.length().max(0.5);
        }
    }

    /// Turns a pose in the world into the keyframe that shows it at `time`.
    pub(crate) fn keyframe_pose(
        &self,
        project: &StageProject,
        mut pose: CameraPose,
        time: f64,
    ) -> CameraPose {
        if let Some((player, yaw)) = self.player_at(project, time) {
            let turn = self.turn(yaw);
            let offset = pose.position - player;
            pose.position = self.anchor + Quat::from_rotation_y(turn.to_radians()) * offset;
            pose.yaw_deg -= turn;
        }
        pose
    }
}

impl EvaluatedCamera {
    /// Looks along `way`.
    pub(crate) fn aim(&mut self, way: Vec3) {
        let Some(way) = way.try_normalize() else {
            return;
        };
        // Straight up or down has no direction, so the camera keeps its own.
        if way.x.hypot(way.z) > 1e-4 {
            self.yaw_deg = way.x.atan2(-way.z).to_degrees();
        }
        self.pitch_deg = way.y.clamp(-1.0, 1.0).asin().to_degrees();
    }
}

/// A ready-made camera move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMove {
    Orbit,
    HalfOrbit,
    DollyIn,
    PullBack,
    CraneUp,
    CraneDown,
    SlideLeft,
    SlideRight,
}

impl CameraMove {
    pub const ALL: [Self; 8] = [
        Self::Orbit,
        Self::HalfOrbit,
        Self::DollyIn,
        Self::PullBack,
        Self::CraneUp,
        Self::CraneDown,
        Self::SlideLeft,
        Self::SlideRight,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::HalfOrbit => "Half orbit",
            Self::DollyIn => "Dolly in",
            Self::PullBack => "Pull back",
            Self::CraneUp => "Crane up",
            Self::CraneDown => "Crane down",
            Self::SlideLeft => "Slide left",
            Self::SlideRight => "Slide right",
        }
    }

    /// The camera after the part `t` of the move that starts at `start` and stays on `centre`.
    fn at(self, start: CameraPose, centre: Vec3, t: f32) -> CameraPose {
        let offset = start.position - centre;
        let reach = offset.length().max(1.0);
        let around = |angle: f32| Quat::from_rotation_y(angle) * offset;
        let moved = match self {
            Self::Orbit => around(std::f32::consts::TAU * t),
            Self::HalfOrbit => around(std::f32::consts::PI * t),
            Self::DollyIn => offset * (1.0 - 0.65 * t),
            Self::PullBack => offset * (1.0 + 1.5 * t),
            Self::CraneUp => offset + Vec3::Y * reach * 0.9 * t,
            Self::CraneDown => offset - Vec3::Y * reach * 0.6 * t,
            Self::SlideLeft => offset - start.right() * reach * 0.8 * t,
            Self::SlideRight => offset + start.right() * reach * 0.8 * t,
        };
        let mut camera = EvaluatedCamera {
            position: centre + moved,
            yaw_deg: start.yaw_deg,
            pitch_deg: start.pitch_deg,
            roll_deg: start.roll_deg,
            fov_deg: start.fov_deg,
            focal_length_mm: 0.0,
            focus_distance: 0.0,
            aperture_fstop: 0.0,
        };
        // A slide keeps its direction, everything else keeps its subject in the middle.
        if !matches!(self, Self::SlideLeft | Self::SlideRight) {
            camera.aim(-moved);
        }
        camera.into()
    }

    /// Keyframes that the move needs. The path between them is smooth.
    const fn steps(self) -> usize {
        match self {
            Self::Orbit => 8,
            Self::HalfOrbit | Self::CraneUp | Self::CraneDown => 4,
            _ => 1,
        }
    }
}

impl StageProject {
    /// What a camera shows: its path, carried along by the player it follows, with
    /// [`crate::CameraMotion`] on top.
    pub fn camera_shot(&self, track: &CameraTrack, time_secs: f64) -> Option<EvaluatedCamera> {
        let mut camera = evaluate_camera_track(track, time_secs)?;
        if let Some(follow) = &track.follow {
            follow.apply(self, &mut camera, time_secs);
        }
        track.motion.apply(&mut camera, time_secs);
        Some(camera)
    }

    /// Replaces the keyframes from the playhead on with a move of `duration` seconds that starts
    /// at `pose` and circles, approaches or leaves `centre`, both in the world. A camera that
    /// follows a player moves around that player instead.
    pub fn add_camera_move(
        &mut self,
        track_index: usize,
        kind: CameraMove,
        pose: CameraPose,
        centre: Vec3,
        duration: f64,
    ) -> bool {
        let start = self.timeline.snap_time(self.timeline.playhead_secs);
        let end = self.timeline.snap_time(start + duration.max(0.0));
        let steps = kind.steps();
        if end - start < self.timeline.frame_duration() * steps as f64 {
            return false;
        }
        let Some(track) = self.camera_tracks.get(track_index) else {
            return false;
        };
        if track.locked {
            return false;
        }
        let (pose, centre) = match &track.follow {
            Some(follow) => (follow.keyframe_pose(self, pose, start), follow.target()),
            None => (pose, centre),
        };
        let lens = evaluate_camera_track(track, start);
        let half_frame = self.timeline.frame_duration() * 0.5;
        let track = &mut self.camera_tracks[track_index];
        track
            .keyframes
            .retain(|key| key.time_secs < start - half_frame || key.time_secs > end + half_frame);
        let mut number = 0;
        for step in 0..=steps {
            let t = step as f64 / steps as f64;
            // An orbit runs evenly, other moves start and stop gently.
            let eased = match kind {
                CameraMove::Orbit | CameraMove::HalfOrbit => t,
                _ => EasingKind::EaseInOut.apply(t),
            };
            let moved = kind.at(pose, centre, eased as f32);
            let id = loop {
                number += 1;
                let id = format!("key_{number}");
                if !track.keyframes.iter().any(|key| key.id == id) {
                    break id;
                }
            };
            track.keyframes.push(CameraKeyframe {
                id,
                time_secs: start + (end - start) * t,
                position: moved.position,
                yaw_deg: moved.yaw_deg,
                pitch_deg: moved.pitch_deg,
                roll_deg: moved.roll_deg,
                fov_deg: moved.fov_deg,
                focal_length_mm: lens.map_or(35.0, |lens| lens.focal_length_mm),
                focus_distance: moved.position.distance(centre).max(0.5),
                aperture_fstop: lens.map_or(2.8, |lens| lens.aperture_fstop),
                easing: if steps == 1 {
                    EasingKind::EaseInOut
                } else {
                    EasingKind::Linear
                },
            });
        }
        track
            .keyframes
            .sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CameraInterpolation;

    /// One recording in which the player walks 1 block per second along X and turns.
    fn walking() -> (StageProject, PlayerPath) {
        let mut project = StageProject::demo_citadel();
        project.clips.truncate(1);
        project.timeline.time_remap.clear();
        project.timeline.fps = 10;
        project.set_target_duration(project.total_replay_secs());
        let ticks = project.clips[0].total_ticks as u32;
        let points = [0, ticks]
            .map(|tick| PathPoint {
                tick,
                position: Vec3::new(tick as f32 / 20.0, 64.0, 0.0),
                yaw_deg: 0.0,
            })
            .to_vec();
        let clip = project.clips[0].id.clone();
        (
            project,
            PlayerPath(Arc::new(vec![ClipPath { clip, points }])),
        )
    }

    fn pose(position: Vec3) -> CameraPose {
        CameraPose {
            position,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 60.0,
        }
    }

    #[test]
    fn a_camera_goes_along_with_the_player() {
        let (mut project, path) = walking();
        let start = project.clips[0].trim_in_ticks as f32 / 20.0;
        project.timeline.playhead_secs = 10.0;
        let track = project.create_camera(pose(Vec3::new(start + 10.0, 70.0, 8.0)));
        let follow = CameraFollow::starting_at(&project, 10.0, "Bob".into(), path).unwrap();
        project.camera_tracks[track].follow = Some(follow);
        let shot = |project: &StageProject, time| {
            project
                .camera_shot(&project.camera_tracks[track], time)
                .unwrap()
        };
        let (at_10, at_30) = (shot(&project, 10.0), shot(&project, 30.0));
        assert!(at_10.position.distance(Vec3::new(start + 10.0, 70.0, 8.0)) < 0.01);
        assert!((at_30.position - at_10.position).distance(Vec3::X * 20.0) < 0.01);
        assert!(at_10.yaw_deg.abs() < 0.1 && at_10.pitch_deg < -20.0);

        // A keyframe set in the viewport shows what the viewport showed.
        project.timeline.playhead_secs = 30.0;
        let wanted = Vec3::new(start + 33.0, 66.0, 5.0);
        project.capture_camera_key(track, pose(wanted));
        assert!(shot(&project, 30.0).position.distance(wanted) < 0.01);

        // The file keeps all of it.
        let json = serde_json::to_string(&project).unwrap();
        let read: StageProject = serde_json::from_str(&json).unwrap();
        assert_eq!(
            read.camera_tracks[track].follow,
            project.camera_tracks[track].follow
        );
    }

    #[test]
    fn a_turning_camera_stays_behind_the_player() {
        let (mut project, path) = walking();
        let mut clip = path.0[0].clone();
        clip.points[1].yaw_deg = 90.0;
        clip.points[1].position = clip.points[0].position;
        let path = PlayerPath(Arc::new(vec![clip]));
        // Looks along +Z like the player, from behind.
        let behind = CameraPose {
            yaw_deg: 180.0,
            ..pose(Vec3::new(0.0, 65.2, -5.0))
        };
        project.timeline.playhead_secs = 0.0;
        project.clips[0].trim_in_ticks = 0;
        project.clips[0].trim_out_ticks = project.clips[0].total_ticks;
        let track = project.create_camera(behind);
        let mut follow = CameraFollow::starting_at(&project, 0.0, "Bob".into(), path).unwrap();
        (follow.turns, follow.smoothing_secs, follow.anchor_yaw_deg) = (true, 0.0, 0.0);
        project.camera_tracks[track].follow = Some(follow);
        let end = project.timeline.target_duration_secs;
        let shot = project.camera_shot(&project.camera_tracks[track], end);
        // Minecraft's 90 degrees face -X, so behind the player is +X.
        let position = shot.unwrap().position;
        assert!(
            position.distance(Vec3::new(5.0, 65.2, 0.0)) < 0.01,
            "{position}"
        );
    }

    #[test]
    fn smoothing_removes_jitter_without_flicker() {
        let (project, path) = walking();
        let ticks = project.clips[0].total_ticks as u32;
        let points = (0..ticks / 5)
            .map(|index| PathPoint {
                tick: index * 5,
                position: Vec3::X * if index % 2 == 0 { 3.0 } else { -3.0 },
                yaw_deg: 0.0,
            })
            .collect();
        let clip = path.0[0].clip.clone();
        let path = PlayerPath(Arc::new(vec![ClipPath { clip, points }]));
        let mut follow = CameraFollow::starting_at(&project, 5.0, "Bob".into(), path).unwrap();
        follow.smoothing_secs = 4.0;
        let mut last = follow.player_at(&project, 5.0).unwrap().0.x;
        for frame in 1..120 {
            let time = 5.0 + f64::from(frame) / 30.0;
            let x = follow.player_at(&project, time).unwrap().0.x;
            assert!((x - last).abs() < 0.12, "jumped from {last} to {x}");
            last = x;
        }
    }

    #[test]
    fn moves_start_at_the_view_and_keep_their_subject() {
        let mut project = StageProject::demo_citadel();
        project.set_target_duration(60.0);
        project.timeline.playhead_secs = 10.0;
        let centre = Vec3::new(4.0, 64.0, 4.0);
        let mut start = EvaluatedCamera::from(&project.camera_tracks[0].keyframes[0]);
        start.position = Vec3::new(4.0, 70.0, 20.0);
        start.aim(centre - start.position);
        for kind in CameraMove::ALL {
            let track = project.create_camera(pose(Vec3::ZERO));
            assert!(project.add_camera_move(track, kind, start.into(), centre, 8.0));
            let track = &project.camera_tracks[track];
            assert_eq!(track.interpolation, CameraInterpolation::CatmullRom);
            let shot = |time| project.camera_shot(track, time).unwrap();
            assert!(
                shot(10.0).position.distance(start.position) < 0.01,
                "{kind:?}"
            );
            if matches!(kind, CameraMove::SlideLeft | CameraMove::SlideRight) {
                continue;
            }
            for step in 0..=16 {
                let camera = shot(10.0 + f64::from(step) * 0.5);
                let way = (centre - camera.position).normalize();
                let shown = CameraPose::from(camera).forward();
                assert!(
                    way.dot(shown) > 0.99,
                    "{kind:?} loses its subject at {step}"
                );
                if matches!(kind, CameraMove::Orbit) {
                    let reach = camera.position.distance(centre);
                    let wanted = start.position.distance(centre);
                    assert!((reach - wanted).abs() < wanted * 0.05, "{reach} {wanted}");
                }
            }
        }
        // It does not fit behind the end.
        project.timeline.playhead_secs = 60.0;
        assert!(!project.add_camera_move(0, CameraMove::Orbit, start.into(), centre, 8.0));
    }
}
