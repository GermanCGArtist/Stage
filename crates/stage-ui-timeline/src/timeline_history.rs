use std::collections::VecDeque;

use stage_types::{
    CameraCut, CameraTrack, FlashbackClipRef, LookKeyframe, StageProject, TimeRemapPoint,
};

const HISTORY_LIMIT: usize = 64;

struct TimelineEdit {
    duration: f64,
    clips: Vec<FlashbackClipRef>,
    tracks: Vec<CameraTrack>,
    cuts: Vec<CameraCut>,
    remap: Vec<TimeRemapPoint>,
    sky: Vec<LookKeyframe>,
}

impl TimelineEdit {
    fn capture(project: &StageProject) -> Self {
        Self {
            duration: project.timeline.target_duration_secs,
            clips: project.clips.clone(),
            tracks: project.camera_tracks.clone(),
            cuts: project.camera_cuts.clone(),
            remap: project.timeline.time_remap.clone(),
            sky: project.look_keyframes.clone(),
        }
    }

    fn matches(&self, project: &StageProject) -> bool {
        self.duration == project.timeline.target_duration_secs
            && self.clips == project.clips
            && self.tracks == project.camera_tracks
            && self.cuts == project.camera_cuts
            && self.remap == project.timeline.time_remap
            && self.sky == project.look_keyframes
    }

    fn restore(&self, project: &mut StageProject) {
        project.timeline.target_duration_secs = self.duration;
        project.timeline.playhead_secs = project.timeline.playhead_secs.clamp(0.0, self.duration);
        project.clips.clone_from(&self.clips);
        project.camera_tracks.clone_from(&self.tracks);
        project.camera_cuts.clone_from(&self.cuts);
        project.timeline.time_remap.clone_from(&self.remap);
        project.look_keyframes.clone_from(&self.sky);
    }
}

#[derive(Default)]
pub struct TimelineHistory {
    current: Option<TimelineEdit>,
    undo: VecDeque<TimelineEdit>,
    redo: Vec<TimelineEdit>,
    in_drag: bool,
}

impl TimelineHistory {
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn reset(&mut self, project: &StageProject) {
        *self = Self {
            current: Some(TimelineEdit::capture(project)),
            ..Self::default()
        };
    }

    pub fn observe(&mut self, project: &StageProject, dragging: bool) -> bool {
        if let Some(current) = &self.current
            && current.matches(project)
        {
            self.in_drag &= dragging;
            return false;
        }
        let previous = self.current.replace(TimelineEdit::capture(project));
        if let Some(previous) = previous
            && !self.in_drag
        {
            if self.undo.len() == HISTORY_LIMIT {
                self.undo.pop_front();
            }
            self.undo.push_back(previous);
            self.redo.clear();
        }
        self.in_drag = dragging;
        true
    }

    pub fn undo(&mut self, project: &mut StageProject) -> bool {
        let Some(previous) = self.undo.pop_back() else {
            return false;
        };
        previous.restore(project);
        if let Some(current) = self.current.replace(previous) {
            self.redo.push(current);
        }
        self.in_drag = false;
        true
    }

    pub fn redo(&mut self, project: &mut StageProject) -> bool {
        let Some(next) = self.redo.pop() else {
            return false;
        };
        next.restore(project);
        if let Some(current) = self.current.replace(next) {
            self.undo.push_back(current);
        }
        self.in_drag = false;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keyframe_drag_is_one_edit_and_scrubbing_does_not_add_history() {
        let mut project = StageProject::demo_citadel();
        let mut history = TimelineHistory::default();
        history.reset(&project);
        project.timeline.playhead_secs = 20.0;
        history.observe(&project, false);
        assert!(!history.can_undo());

        let id = project.camera_tracks[0].keyframes[1].id.clone();
        let original = project.camera_tracks[0].keyframes[1].time_secs;
        project.move_camera_key(0, &id, 28.0).unwrap();
        history.observe(&project, true);
        project.move_camera_key(0, &id, 30.0).unwrap();
        history.observe(&project, true);
        history.observe(&project, false);
        assert!(history.undo(&mut project));
        assert_eq!(project.camera_tracks[0].keyframes[1].time_secs, original);
        assert!(!history.can_undo());
        assert!(history.redo(&mut project));
        assert_eq!(project.camera_tracks[0].keyframes[1].time_secs, 30.0);
    }
}
