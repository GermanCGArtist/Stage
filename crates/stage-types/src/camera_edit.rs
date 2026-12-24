use crate::{
    CameraCut, CameraInterpolation, CameraKeyframe, CameraMotion, CameraPose, CameraTrack,
    ClipMarker, EasingKind, StageProject, TimelineConfig, eval_time_remap_norm,
    evaluate_camera_track,
};

impl TimelineConfig {
    pub fn frame_duration(&self) -> f64 {
        1.0 / f64::from(self.fps.max(1))
    }

    pub fn snap_time(&self, time: f64) -> f64 {
        let frame = self.frame_duration();
        ((time / frame).round() * frame).clamp(0.0, self.target_duration_secs)
    }

    /// Finds where a replay boundary lands on the output timeline after time remapping.
    pub fn output_time_for_replay_fraction(&self, replay_fraction: f64) -> f64 {
        if replay_fraction <= 0.0 || replay_fraction >= 1.0 {
            return self.target_duration_secs * replay_fraction.clamp(0.0, 1.0);
        }
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..28 {
            let mid = (low + high) * 0.5;
            if eval_time_remap_norm(&self.time_remap, mid) < replay_fraction {
                low = mid;
            } else {
                high = mid;
            }
        }
        high * self.target_duration_secs
    }
}

impl StageProject {
    /// Recorded markers inside the trimmed clips, with their time in the video.
    pub fn marker_times(&self) -> Vec<(f64, &ClipMarker)> {
        let total = self.total_replay_ticks().max(1) as f64;
        let mut start = 0;
        let mut found = Vec::new();
        for clip in self.clips.iter().filter(|clip| clip.enabled) {
            let end = clip.trim_in_ticks + clip.effective_ticks();
            for marker in &clip.markers {
                if (clip.trim_in_ticks..end).contains(&marker.tick) {
                    let tick = start + marker.tick - clip.trim_in_ticks;
                    let time = self
                        .timeline
                        .output_time_for_replay_fraction(tick as f64 / total);
                    found.push((time, marker));
                }
            }
            start += clip.effective_ticks();
        }
        found
    }

    /// The frame of the nearest marker within `reach` seconds, or else the frame at `time`.
    pub fn snap_to_marker(&self, time: f64, reach: f64) -> f64 {
        let nearest = (self.marker_times().into_iter())
            .map(|(marker, _)| marker)
            .min_by(|a, b| (a - time).abs().total_cmp(&(b - time).abs()))
            .filter(|marker| (marker - time).abs() <= reach);
        self.timeline.snap_time(nearest.unwrap_or(time))
    }

    pub fn create_camera(&mut self, pose: CameraPose) -> usize {
        let number = (1..)
            .find(|n| {
                !self
                    .camera_tracks
                    .iter()
                    .any(|t| t.id == format!("cam_{n:02}"))
            })
            .unwrap();
        let index = self.camera_tracks.len();
        self.camera_tracks.push(CameraTrack {
            id: format!("cam_{number:02}"),
            name: format!("Camera {number}"),
            color_slot: (index % 4) as u8,
            visible: true,
            locked: false,
            interpolation: CameraInterpolation::CatmullRom,
            motion: CameraMotion::default(),
            follow: None,
            keyframes: Vec::new(),
        });
        self.capture_camera_key(index, pose);
        index
    }

    pub fn capture_camera_key(
        &mut self,
        track_index: usize,
        mut pose: CameraPose,
    ) -> Option<usize> {
        let time_secs = self.timeline.snap_time(self.timeline.playhead_secs);
        let tolerance = self.timeline.frame_duration() * 0.5;
        let track = self.camera_tracks.get(track_index)?;
        if track.locked {
            return None;
        }
        // Someone who watches the shot keeps its path, without the shake of this moment.
        if (!track.motion.is_still() || track.follow.is_some())
            && let Some(shot) = self.camera_shot(track, time_secs).map(CameraPose::from)
            && shot.position.distance(pose.position) < 1e-3
            && (shot.yaw_deg - pose.yaw_deg).abs() < 1e-2
            && (shot.pitch_deg - pose.pitch_deg).abs() < 1e-2
            && let Some(path) = evaluate_camera_track(track, time_secs)
        {
            pose = CameraPose {
                fov_deg: pose.fov_deg,
                ..path.into()
            };
        } else if let Some(follow) = &track.follow {
            pose = follow.keyframe_pose(self, pose, time_secs);
        }
        let track = &mut self.camera_tracks[track_index];

        if let Some((index, key)) = track
            .keyframes
            .iter_mut()
            .enumerate()
            .find(|(_, key)| (key.time_secs - time_secs).abs() < tolerance)
        {
            key.position = pose.position;
            key.yaw_deg = pose.yaw_deg;
            key.pitch_deg = pose.pitch_deg;
            key.roll_deg = pose.roll_deg;
            key.fov_deg = pose.fov_deg;
            return Some(index);
        }

        let lens = evaluate_camera_track(track, time_secs);
        let number = (1..)
            .find(|n| {
                !track
                    .keyframes
                    .iter()
                    .any(|key| key.id == format!("key_{n}"))
            })
            .unwrap();
        let index = track
            .keyframes
            .partition_point(|key| key.time_secs < time_secs);
        track.keyframes.insert(
            index,
            CameraKeyframe {
                id: format!("key_{number}"),
                time_secs,
                position: pose.position,
                yaw_deg: pose.yaw_deg,
                pitch_deg: pose.pitch_deg,
                roll_deg: pose.roll_deg,
                fov_deg: pose.fov_deg,
                focal_length_mm: lens.map_or(35.0, |value| value.focal_length_mm),
                focus_distance: lens.map_or(120.0, |value| value.focus_distance),
                aperture_fstop: lens.map_or(2.8, |value| value.aperture_fstop),
                easing: EasingKind::EaseInOut,
            },
        );
        Some(index)
    }

    pub fn move_camera_key(
        &mut self,
        track_index: usize,
        key_id: &str,
        time: f64,
    ) -> Option<usize> {
        let time = self.timeline.snap_time(time);
        let tolerance = self.timeline.frame_duration() * 0.5;
        let track = self.camera_tracks.get_mut(track_index)?;
        let index = track.keyframes.iter().position(|key| key.id == key_id)?;
        if track.locked
            || track
                .keyframes
                .iter()
                .any(|key| key.id != key_id && (key.time_secs - time).abs() < tolerance)
        {
            return None;
        }
        let mut key = track.keyframes.remove(index);
        key.time_secs = time;
        let index = track
            .keyframes
            .partition_point(|other| other.time_secs < time);
        track.keyframes.insert(index, key);
        Some(index)
    }

    pub fn duplicate_camera_key(
        &mut self,
        track_index: usize,
        key_index: usize,
        time: f64,
    ) -> Option<usize> {
        let time = self.timeline.snap_time(time);
        let tolerance = self.timeline.frame_duration() * 0.5;
        let track = self.camera_tracks.get_mut(track_index)?;
        if track.locked
            || track
                .keyframes
                .iter()
                .any(|key| (key.time_secs - time).abs() < tolerance)
        {
            return None;
        }
        let mut key = track.keyframes.get(key_index)?.clone();
        let number = (1..)
            .find(|n| {
                !track
                    .keyframes
                    .iter()
                    .any(|key| key.id == format!("key_{n}"))
            })
            .unwrap();
        key.id = format!("key_{number}");
        key.time_secs = time;
        let index = track
            .keyframes
            .partition_point(|other| other.time_secs < time);
        track.keyframes.insert(index, key);
        Some(index)
    }

    pub fn delete_camera_key(&mut self, track_index: usize, key_index: usize) -> bool {
        let Some(track) = self.camera_tracks.get_mut(track_index) else {
            return false;
        };
        if track.locked || key_index >= track.keyframes.len() {
            return false;
        }
        track.keyframes.remove(key_index);
        true
    }

    pub fn delete_camera(&mut self, track_index: usize) -> bool {
        let Some(track) = self.camera_tracks.get(track_index) else {
            return false;
        };
        if track.locked {
            return false;
        }
        let removed = self.camera_tracks.remove(track_index);
        let Some(fallback) = self
            .camera_tracks
            .iter()
            .find(|track| !track.keyframes.is_empty())
        else {
            self.camera_cuts.clear();
            return true;
        };
        for cut in &mut self.camera_cuts {
            if cut.track_id == removed.id {
                cut.track_id.clone_from(&fallback.id);
                cut.label.clone_from(&fallback.name);
            }
        }
        true
    }

    /// Director segments are half-open, except that the last shot also owns the timeline end.
    pub fn camera_cut_index_at(&self, time: f64) -> Option<usize> {
        self.camera_cuts
            .iter()
            .enumerate()
            .filter(|(_, cut)| {
                time >= cut.start_secs
                    && (time < cut.end_secs
                        || (time == cut.end_secs && time == self.timeline.target_duration_secs))
            })
            .max_by(|(_, a), (_, b)| a.start_secs.total_cmp(&b.start_secs))
            .map(|(index, _)| index)
    }

    /// Switches to the selected camera at the playhead until the next director boundary.
    pub fn assign_director_camera(&mut self, track_index: usize) -> Option<usize> {
        let time = self.timeline.snap_time(self.timeline.playhead_secs);
        let duration = self.timeline.target_duration_secs;
        let track = self.camera_tracks.get(track_index)?;
        if time >= duration || track.keyframes.is_empty() {
            return None;
        }
        let track_id = track.id.clone();
        let label = track.name.clone();
        let end = if let Some(index) = self.camera_cut_index_at(time) {
            let cut = &mut self.camera_cuts[index];
            if cut.track_id == track_id {
                return Some(index);
            }
            if time <= cut.start_secs + self.timeline.frame_duration() * 0.5 {
                cut.track_id = track_id;
                cut.label = label;
                return Some(index);
            }
            let end = cut.end_secs;
            cut.end_secs = time;
            end
        } else {
            if time > 0.0
                && self.camera_cuts.is_empty()
                && let Some(fallback) = self
                    .camera_tracks
                    .iter()
                    .find(|track| !track.keyframes.is_empty())
            {
                self.camera_cuts.push(CameraCut {
                    id: "cut_01".into(),
                    track_id: fallback.id.clone(),
                    start_secs: 0.0,
                    end_secs: time,
                    label: fallback.name.clone(),
                });
            }
            self.camera_cuts
                .iter()
                .filter(|cut| cut.start_secs > time)
                .map(|cut| cut.start_secs)
                .min_by(f64::total_cmp)
                .unwrap_or(duration)
        };
        let number = (1..)
            .find(|n| {
                !self
                    .camera_cuts
                    .iter()
                    .any(|cut| cut.id == format!("cut_{n:02}"))
            })
            .unwrap();
        let index = self
            .camera_cuts
            .partition_point(|cut| cut.start_secs < time);
        self.camera_cuts.insert(
            index,
            CameraCut {
                id: format!("cut_{number:02}"),
                track_id,
                start_secs: time,
                end_secs: end,
                label,
            },
        );
        Some(index)
    }

    pub fn move_director_boundary(&mut self, index: usize, time: f64) -> Option<f64> {
        let left = self.camera_cuts.get(index.checked_sub(1)?)?;
        let right = self.camera_cuts.get(index)?;
        let frame = self.timeline.frame_duration();
        if (left.end_secs - right.start_secs).abs() > 0.001
            || right.end_secs - left.start_secs < frame * 2.0
        {
            return None;
        }
        let time = self
            .timeline
            .snap_time(time)
            .clamp(left.start_secs + frame, right.end_secs - frame);
        self.camera_cuts[index - 1].end_secs = time;
        self.camera_cuts[index].start_secs = time;
        Some(time)
    }

    pub fn delete_director_cut(&mut self, index: usize) -> bool {
        if index >= self.camera_cuts.len() {
            return false;
        }
        let removed = self.camera_cuts.remove(index);
        if index > 0 {
            self.camera_cuts[index - 1].end_secs = removed.end_secs;
        } else if let Some(next) = self.camera_cuts.first_mut() {
            next.start_secs = removed.start_secs;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn pose(x: f32) -> CameraPose {
        CameraPose {
            position: Vec3::new(x, 90.0, 40.0),
            yaw_deg: 20.0,
            pitch_deg: -10.0,
            roll_deg: 0.0,
            fov_deg: 68.0,
        }
    }

    #[test]
    fn markers_follow_trims_and_attract_the_playhead() {
        let mut project = StageProject::demo_citadel();
        project.timeline.time_remap.clear();
        project.timeline.target_duration_secs = 100.0;
        project.clips.truncate(2);
        for clip in &mut project.clips {
            clip.total_ticks = 1000;
            clip.trim_in_ticks = 0;
            clip.trim_out_ticks = 1000;
        }
        let marker = |tick| ClipMarker {
            tick,
            label: String::new(),
            color: [255; 3],
        };
        project.clips[1].trim_in_ticks = 500;
        project.clips[1].markers = vec![marker(100), marker(750)];
        // 1000 ticks of the first clip and 250 of the 500 left of the second one.
        let times: Vec<f64> = project.marker_times().iter().map(|found| found.0).collect();
        assert_eq!(times.len(), 1, "the other marker is trimmed away");
        assert!((times[0] - 100.0 * 1250.0 / 1500.0).abs() < 1e-3);
        let frame = project.timeline.snap_time(times[0]);
        assert_eq!(project.snap_to_marker(times[0] + 0.4, 0.5), frame);
        assert_eq!(project.snap_to_marker(90.0, 0.5), 90.0);
        project.clips[1].enabled = false;
        assert!(project.marker_times().is_empty());
    }

    #[test]
    fn a_shaking_camera_looks_at_its_point_and_keeps_its_path() {
        let mut project = StageProject::demo_citadel();
        project.camera_cuts.clear();
        project.timeline.playhead_secs = 7.0;
        let target = glam::Vec3::new(0.0, 74.0, 0.0);
        project.camera_tracks[0].motion.look_at = Some(target);
        let camera = project.active_camera_at(7.0).unwrap().1;
        let forward = (camera.focus_point() - camera.position).normalize();
        assert!(forward.dot((target - camera.position).normalize()) > 0.9999);

        project.camera_tracks[0].motion.shake = 1.0;
        let before = evaluate_camera_track(&project.camera_tracks[0], 7.0).unwrap();
        let shot = project.active_camera_at(7.0).unwrap().1;
        assert_ne!(shot.position, before.position);
        let key = project.capture_camera_key(0, shot.into()).unwrap();
        let saved = &project.camera_tracks[0].keyframes[key];
        assert_eq!(saved.position, before.position);
        assert_eq!(saved.yaw_deg, before.yaw_deg);
    }

    #[test]
    fn captures_moves_and_persists_camera_keys() {
        let mut project = StageProject::demo_citadel();
        project.timeline.playhead_secs = 2.003;
        let track = project.create_camera(pose(1.0));
        assert_eq!(project.capture_camera_key(track, pose(2.0)), Some(0));
        assert_eq!(project.camera_tracks[track].keyframes.len(), 1);
        assert_eq!(project.camera_tracks[track].keyframes[0].position.x, 2.0);

        project.timeline.playhead_secs = 4.0;
        assert_eq!(project.capture_camera_key(track, pose(4.0)), Some(1));
        let key = project.camera_tracks[track].keyframes[1].id.clone();
        assert_eq!(project.move_camera_key(track, &key, 2.0), None);
        assert_eq!(project.move_camera_key(track, &key, 1.0), Some(0));
        assert_eq!(project.camera_tracks[track].keyframes[0].id, key);
        assert_eq!(project.camera_tracks[track].keyframes[0].time_secs, 1.0);

        let encoded = serde_json::to_string(&project).unwrap();
        let restored: StageProject = serde_json::from_str(&encoded).unwrap();
        assert_eq!(restored.camera_tracks[track].keyframes[0].id, key);
        assert_eq!(restored.camera_tracks[track].keyframes[0].position.x, 4.0);
    }

    #[test]
    fn director_owns_the_first_frame_of_each_cut_and_keeps_adjacent_shots_connected() {
        let mut project = StageProject::demo_citadel();
        project.timeline.playhead_secs = 3.0;
        let track = project.create_camera(pose(42.0));
        let id = project.camera_tracks[track].id.clone();
        let cut = project.assign_director_camera(track).unwrap();
        assert_ne!(project.active_camera_at(2.99).unwrap().0.id, id);
        assert_eq!(project.active_camera_at(3.0).unwrap().0.id, id);
        assert_eq!(project.move_director_boundary(cut, 4.0), Some(4.0));
        assert_eq!(project.camera_cuts[cut - 1].end_secs, 4.0);
        assert_eq!(project.camera_cuts[cut].start_secs, 4.0);
        assert_eq!(project.active_camera_at(4.0).unwrap().0.id, id);
        let end = project.camera_cuts[cut].end_secs;
        assert!(project.delete_director_cut(cut));
        assert_eq!(project.camera_cuts[cut - 1].end_secs, end);
        assert_ne!(project.active_camera_at(4.0).unwrap().0.id, id);
    }

    #[test]
    fn replay_boundary_is_positioned_in_remapped_output_time() {
        let project = StageProject::demo_citadel();
        let timeline = &project.timeline;
        let fraction = 0.38;
        let time = timeline.output_time_for_replay_fraction(fraction);
        let progress =
            eval_time_remap_norm(&timeline.time_remap, time / timeline.target_duration_secs);
        assert!((progress - fraction).abs() < 1e-6);
    }

    #[test]
    fn a_timeline_can_delete_its_last_key_cut_and_camera() {
        let mut project = StageProject::demo_citadel();
        project.camera_tracks.clear();
        project.camera_cuts.clear();
        project.timeline.playhead_secs = 0.0;
        let track = project.create_camera(pose(42.0));
        assert_eq!(project.assign_director_camera(track), Some(0));
        assert_eq!(project.duplicate_camera_key(track, 0, 3.0), Some(1));
        assert_ne!(
            project.camera_tracks[track].keyframes[0].id,
            project.camera_tracks[track].keyframes[1].id
        );
        assert!(project.delete_camera_key(track, 0));
        assert!(project.delete_camera_key(track, 0));
        assert!(project.active_camera_at(3.0).is_none());
        assert!(project.delete_director_cut(0));
        assert!(project.delete_camera(track));
        assert!(project.camera_tracks.is_empty());
        assert!(project.camera_cuts.is_empty());
    }

    #[test]
    fn manual_replay_and_keyed_clocks_resolve_independently() {
        let mut project = StageProject::demo_citadel();
        project.look_keyframes.clear();
        project.timeline.playhead_secs = 2.0;
        project.capture_sky_cue(22.0, 0.0);
        project.timeline.playhead_secs = 6.0;
        project.capture_sky_cue(2.0, 1.0);
        project.look.clock = Some(crate::ClockSource::Timeline);
        let look = project.effective_look_at(4.0, Some((12.0, 0.0)));
        assert_eq!(look.time_of_day, 0.0);
        assert_eq!(look.weather_rain, 0.5);
        project.look.clock = Some(crate::ClockSource::Replay);
        assert_eq!(
            project
                .effective_look_at(4.0, Some((12.0, 0.0)))
                .time_of_day,
            12.0
        );
        project.look.clock = Some(crate::ClockSource::Manual);
        project.look.time_of_day = 6.25;
        assert_eq!(
            project
                .effective_look_at(4.0, Some((12.0, 0.0)))
                .time_of_day,
            6.25
        );
    }
}
