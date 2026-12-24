//! Edits that need to know what happened in the recordings: following players and skipping
//! idle time.

use std::time::Duration;

use stage_edit::EditCommand;
use stage_session::{Reading, Survey};
use stage_types::{CameraFollow, CameraMove, EasingKind, TimeRemapPoint, TimelapseSettings};

use crate::*;

/// What to do as soon as the recordings are read.
pub(crate) enum AfterSurvey {
    SkipIdleTime(TimelapseSettings),
    /// Reads the way of this player for this camera again.
    UpdateFollow(String, String),
}

impl StageApp {
    pub(crate) fn known_players(&mut self) -> KnownPlayers {
        match self.recordings.known(&self.project.clips) {
            None => KnownPlayers::Unread,
            Some(Reading::Busy(done, total)) => KnownPlayers::Reading(done, total),
            Some(Reading::Ready(survey)) => KnownPlayers::Names(
                survey
                    .players
                    .iter()
                    .map(|player| player.name.clone())
                    .collect(),
            ),
        }
    }

    pub(crate) fn poll_recordings(&mut self, ctx: &egui::Context) {
        if self.after_survey.is_none() {
            return;
        }
        match self.recordings.read(&self.project.clips) {
            Reading::Busy(done, total) => {
                self.status_notice = Some(format!("Reading recordings, {done} of {total}"));
                ctx.request_repaint_after(Duration::from_millis(200));
            }
            Reading::Ready(survey) => match self.after_survey.take() {
                Some(AfterSurvey::SkipIdleTime(settings)) => {
                    self.apply_timelapse(&survey, settings);
                }
                Some(AfterSurvey::UpdateFollow(camera, player)) => {
                    self.refresh_follow(&survey, camera, &player);
                }
                None => {}
            },
        }
    }

    pub(crate) fn skip_idle_time(&mut self, settings: TimelapseSettings) {
        self.after_survey = Some(AfterSurvey::SkipIdleTime(settings));
    }

    fn apply_timelapse(&mut self, survey: &Survey, settings: TimelapseSettings) {
        let mut changed = self.project.clone();
        let Some(spent) = changed.skip_idle_time(&survey.activity, settings) else {
            self.status_notice = Some("There are no recordings to look through".into());
            return;
        };
        let points = changed.timeline.time_remap;
        if self
            .command("skip idle time", EditCommand::SetTimeRemap { points })
            .is_some()
        {
            self.status_notice = Some(format!(
                "Skipping idle time: {:.0}% building, {:.0}% walking, {:.0}% idle",
                spent.building * 100.0,
                spent.walking * 100.0,
                spent.idle * 100.0
            ));
        }
    }

    pub(crate) fn constant_speed(&mut self) {
        self.after_survey = None;
        let points = [0.0, 1.0]
            .map(|place| TimeRemapPoint {
                output_norm: place,
                replay_norm: place,
                easing: EasingKind::Linear,
            })
            .to_vec();
        self.command("constant speed", EditCommand::SetTimeRemap { points });
    }

    pub(crate) fn follow_player(&mut self, player: Option<String>) {
        let camera = self.camera_id(self.selected_camera_idx);
        let Some(player) = player else {
            let follow = None;
            self.command("stop following", EditCommand::SetFollow { camera, follow });
            return;
        };
        let Some(Reading::Ready(survey)) = self.recordings.known(&self.project.clips) else {
            return;
        };
        let found = survey.players.iter().find(|other| other.name == player);
        let playhead = self.project.timeline.playhead_secs;
        let follow = found.and_then(|found| {
            CameraFollow::starting_at(&self.project, playhead, player.clone(), found.path.clone())
        });
        let Some(follow) = follow else {
            self.status_notice = Some(format!("{player} is not in the enabled clips"));
            return;
        };
        let has_keys = self
            .project
            .camera_tracks
            .get(self.selected_camera_idx)
            .is_some_and(|track| !track.keyframes.is_empty());
        let follow = Some(Box::new(follow));
        if self
            .command("follow player", EditCommand::SetFollow { camera, follow })
            .is_some()
        {
            self.status_notice = Some(if has_keys {
                format!("The camera keeps the distance it has to {player} now")
            } else {
                format!("Save a keyframe with {player} in view to finish the shot")
            });
        }
    }

    pub(crate) fn update_follow(&mut self, player: String) {
        let camera = self.camera_id(self.selected_camera_idx);
        self.after_survey = Some(AfterSurvey::UpdateFollow(camera, player));
    }

    fn refresh_follow(&mut self, survey: &Survey, camera: String, player: &str) {
        let path = survey.players.iter().find(|other| other.name == player);
        let track = self
            .project
            .camera_tracks
            .iter()
            .find(|track| track.id == camera);
        let (Some(found), Some(follow)) = (path, track.and_then(|track| track.follow.clone()))
        else {
            self.status_notice = Some(format!("{player} is not in the enabled clips"));
            return;
        };
        let follow = Some(Box::new(CameraFollow {
            path: found.path.clone(),
            ..follow
        }));
        self.command("update path", EditCommand::SetFollow { camera, follow });
    }

    pub(crate) fn add_move(&mut self, kind: CameraMove, duration_secs: f64) {
        self.playing = false;
        let command = EditCommand::AddCameraMove {
            camera: self.camera_id(self.selected_camera_idx),
            kind,
            time_secs: self.project.timeline.playhead_secs,
            duration_secs,
            centre: Some(self.viewport.subject(&self.project).to_array()),
            from: Some(self.viewport.current_camera_pose(&self.project).into()),
        };
        if let Some(applied) = self.command("camera move", command) {
            let first = applied.results[0].keyframes.first();
            let key = first.map_or(0, |id| self.key_index(self.selected_camera_idx, id));
            self.select_camera(self.selected_camera_idx, key, true);
            self.status_notice = Some(format!("Added {}. Press play to see it", kind.label()));
        }
    }
}
