use serde_json::{Value, json};
use stage_edit::{EditCommand, EditError, EditGroup, History, USER};
use stage_types::StageProject;

const CLIENT: u64 = 7;

fn start() -> (StageProject, History) {
    let project = StageProject::demo_citadel();
    let mut history = History::default();
    history.reset(&project);
    (project, history)
}

fn group(base: Option<u64>, commands: Value) -> EditGroup {
    serde_json::from_value(json!({
        "label": "Test edit", "base_revision": base, "commands": commands
    }))
    .unwrap()
}

fn json(project: &StageProject) -> Value {
    serde_json::to_value(project).unwrap()
}

#[test]
fn moving_a_keyframe_is_one_step_that_undo_and_redo_cross() {
    let (mut project, mut history) = start();
    let key = project.camera_tracks[0].keyframes[1].clone();
    let before = json(&project);
    let edit = group(
        None,
        json!([{"type": "move_keyframe", "camera": "cam_01", "key": key.id, "time_secs": 30.004}]),
    );
    let applied = history.apply(&mut project, &edit, CLIENT).unwrap();
    assert_eq!(applied.results[0].time_secs, Some(30.0));
    assert_eq!(project.camera_tracks[0].keyframes[1].time_secs, 30.0);
    let after = json(&project);
    assert_eq!(history.undo_label(), Some("Test edit"));

    assert!(history.undo(&mut project));
    assert_eq!(json(&project), before);
    assert!(!history.can_undo());
    assert!(history.redo(&mut project));
    assert_eq!(json(&project), after);
}

#[test]
fn a_camera_with_its_keyframes_cuts_and_settings_is_one_step() {
    let (mut project, mut history) = start();
    let before = json(&project);
    let edit = group(
        None,
        json!([
            {"type": "add_camera", "name": "Flyover", "keyframes": [
                {"time_secs": 1.0, "position": [0.0, 90.0, 0.0], "yaw_deg": 10.0},
                {"time_secs": 5.0, "position": [40.0, 95.0, 0.0], "fov_deg": 40.0},
                {"time_secs": 3.0, "yaw_deg": 20.0},
            ]},
            {"type": "cut_to_camera", "camera": "Flyover", "time_secs": 1.0},
            {"type": "update_settings", "section": "export", "values": {"fps": 24}},
            {"type": "rename_project", "name": "Flyover test"},
        ]),
    );
    let applied = history.apply(&mut project, &edit, CLIENT).unwrap();
    let track = project.camera_tracks.last().unwrap();
    assert_eq!(track.name, "Flyover");
    assert_eq!(applied.results[0].camera.as_ref(), Some(&track.id));
    let times: Vec<f64> = track.keyframes.iter().map(|key| key.time_secs).collect();
    assert_eq!(times, [1.0, 3.0, 5.0]);
    // The key in the middle follows the path for everything it does not name.
    let middle = &track.keyframes[1];
    assert!(middle.position.x > 1.0 && middle.position.x < 39.0);
    assert_eq!(middle.yaw_deg, 20.0);
    assert_eq!(project.active_camera_at(1.0).unwrap().0.name, "Flyover");
    assert_eq!(project.export.fps, 24);

    assert!(history.undo(&mut project));
    assert_eq!(json(&project), before);
    assert!(!history.can_undo());
    assert!(history.redo(&mut project));
    assert_eq!(project.camera_tracks.last().unwrap().keyframes.len(), 3);
}

#[test]
fn a_stale_edit_keeps_the_newer_manual_change() {
    let (mut project, mut history) = start();
    let base = history.revision();
    let key = project.camera_tracks[0].keyframes[1].id.clone();

    // The user moves the keyframe, and the history has not even seen it yet.
    project.move_camera_key(0, &key, 28.0).unwrap();
    let manual = json(&project);
    let same_key =
        json!([{"type": "move_keyframe", "camera": "cam_01", "key": key, "time_secs": 12.0}]);
    let error = history
        .apply(&mut project, &group(Some(base), same_key.clone()), CLIENT)
        .unwrap_err();
    let path = format!("camera_tracks/cam_01/keyframes/{key}/time_secs");
    assert_eq!(
        error,
        EditError::Conflict {
            revision: history.revision(),
            paths: vec![path]
        }
    );
    assert_eq!(json(&project), manual);

    // Other parts of the project are free to change, even based on the old revision.
    let other =
        json!([{"type": "update_keyframe", "camera": "cam_01", "key": key, "fov_deg": 33.0}]);
    history
        .apply(&mut project, &group(Some(base), other), CLIENT)
        .unwrap();
    assert_eq!(project.camera_tracks[0].keyframes[1].fov_deg, 33.0);

    // After reading the project again the same edit goes through.
    let base = Some(history.revision());
    history
        .apply(&mut project, &group(base, same_key), CLIENT)
        .unwrap();
}

#[test]
fn an_edit_to_something_the_user_removed_is_a_conflict() {
    let (mut project, mut history) = start();
    let base = history.revision();
    project.delete_camera(1);
    let edit = json!([{"type": "update_camera", "camera": "cam_02", "name": "Late"}]);
    assert!(matches!(
        history.apply(&mut project, &group(Some(base), edit.clone()), CLIENT),
        Err(EditError::Conflict { .. })
    ));
    // It never existed for someone who read the project after the removal.
    let base = Some(history.revision());
    assert!(matches!(
        history.apply(&mut project, &group(base, edit), CLIENT),
        Err(EditError::Invalid { index: 0, .. })
    ));
}

#[test]
fn a_group_with_one_bad_command_changes_nothing() {
    let (mut project, mut history) = start();
    let before = json(&project);
    for bad in [
        json!({"type": "remove_keyframe", "camera": "cam_01", "key": "nope"}),
        json!({"type": "update_settings", "section": "export", "values": {"fsp": 30}}),
        json!({"type": "update_settings", "section": "export", "values": {"fps": 0}}),
        json!({"type": "update_settings", "section": "look", "values": {"renderer": "Magic"}}),
        json!({"type": "set_timeline", "duration_secs": -4.0}),
        json!({"type": "set_time_remap", "points": []}),
        json!({"type": "add_camera", "name": "Empty"}),
    ] {
        let edit = group(
            None,
            json!([{"type": "rename_project", "name": "Changed"}, bad]),
        );
        let error = history.apply(&mut project, &edit, CLIENT).unwrap_err();
        assert!(
            matches!(error, EditError::Invalid { index: 1, .. }),
            "{bad}"
        );
        assert_eq!(json(&project), before);
        assert!(!history.can_undo());
    }
}

#[test]
fn a_manual_drag_is_one_step_and_an_automatic_edit_inside_it_is_another() {
    let (mut project, mut history) = start();
    let original = project.look.exposure_ev;
    for value in [0.5, 0.6, 0.7] {
        project.look.exposure_ev = value;
        history.observe(&project, true);
    }
    let edit = group(None, json!([{"type": "rename_project", "name": "Renamed"}]));
    history.apply(&mut project, &edit, CLIENT).unwrap();
    project.look.exposure_ev = 0.9;
    history.observe(&project, true);
    history.observe(&project, false);

    assert_eq!(history.undo_label(), Some("look change"));
    history.undo(&mut project);
    assert_eq!(
        (project.look.exposure_ev, project.name.as_str()),
        (0.7, "Renamed")
    );
    history.undo(&mut project);
    assert_ne!(project.name, "Renamed");
    history.undo(&mut project);
    assert_eq!(project.look.exposure_ev, original);
    assert!(!history.can_undo());
}

#[test]
fn playing_and_measuring_are_not_edits_and_survive_undo() {
    let (mut project, mut history) = start();
    let revision = history.revision();
    project.timeline.playhead_secs = 20.0;
    project.timeline.looping = !project.timeline.looping;
    project.telemetry.fps = 12.0;
    assert!(!history.observe(&project, false));
    assert_eq!(history.revision(), revision);

    project.name = "Other".into();
    history.observe(&project, false);
    history.undo(&mut project);
    assert_eq!(project.timeline.playhead_secs, 20.0);
    assert_eq!(project.telemetry.fps, 12.0);
}

#[test]
fn reordering_clips_conflicts_only_with_another_order() {
    let (mut project, mut history) = start();
    let base = Some(history.revision());
    project.clips.swap(0, 1);
    history.observe(&project, false);
    let first = project.clips[0].id.clone();
    let trim = json!([{"type": "update_clip", "clip": first, "trim_in_ticks": 40}]);
    history
        .apply(&mut project, &group(base, trim), CLIENT)
        .unwrap();
    let order = json!([{"type": "move_clip", "clip": first, "index": 3}]);
    assert!(matches!(
        history.apply(&mut project, &group(base, order), CLIENT),
        Err(EditError::Conflict { .. })
    ));
}

#[test]
fn commands_survive_a_round_trip_as_json() {
    let text = json!([
        {"type": "set_keyframe", "camera": "cam_01", "time_secs": 2.0, "roll_deg": 4.0},
        {"type": "add_camera", "keyframes": [{"time_secs": 0.0, "position": [1.0, 2.0, 3.0]}]},
        {"type": "set_sky_cue", "time_secs": 3.0, "time_of_day": 18.5},
    ]);
    let commands: Vec<EditCommand> = serde_json::from_value(text).unwrap();
    let again: Vec<EditCommand> =
        serde_json::from_value(serde_json::to_value(&commands).unwrap()).unwrap();
    assert_eq!(commands, again);

    for typo in [
        json!({"type": "set_keyframe", "camera": "cam_01", "time_secs": 2.0, "rol_deg": 4.0}),
        json!({"type": "add_camera", "keyframes": [{"time_secs": 0.0, "pos": [1.0, 2.0, 3.0]}]}),
        json!({"type": "add_camera", "nam": "A", "keyframes": []}),
        json!({"type": "move_cut", "cut": "cut_01", "time_secs": 1.0, "x": 1}),
    ] {
        assert!(
            serde_json::from_value::<EditCommand>(typo.clone()).is_err(),
            "{typo}"
        );
    }
}

#[test]
fn a_client_is_in_conflict_with_others_but_not_with_itself() {
    let (mut project, mut history) = start();
    let base = Some(history.revision());
    let rename = |name: &str| group(base, json!([{"type": "rename_project", "name": name}]));
    history.apply(&mut project, &rename("One"), CLIENT).unwrap();
    history.apply(&mut project, &rename("Two"), CLIENT).unwrap();
    assert_eq!(history.undo_author(), Some(CLIENT));
    let error = history.apply(&mut project, &rename("Three"), CLIENT + 1);
    assert!(matches!(error, Err(EditError::Conflict { .. })));

    // Typed by the user.
    project.name = "Mine".into();
    history.observe(&project, false);
    assert_eq!(history.undo_author(), Some(USER));
    let error = history.apply(&mut project, &rename("Three"), CLIENT);
    assert!(matches!(error, Err(EditError::Conflict { .. })));
    assert_eq!(project.name, "Mine");

    let document = history.document();
    history.reset(&project);
    assert_ne!(history.document(), document);
}

#[test]
fn a_new_length_moves_everything_along_like_in_the_editor() {
    let (mut project, mut history) = start();
    let mut expected = project.clone();
    expected.set_target_duration(2.0);
    let shorter = group(
        None,
        json!([{"type": "set_timeline", "duration_secs": 2.0}]),
    );
    history.apply(&mut project, &shorter, CLIENT).unwrap();
    assert_eq!(json(&project), json(&expected));
    let last = project.camera_tracks[0].keyframes.last().unwrap();
    assert_eq!(last.time_secs, 2.0);
    assert!(project.camera_tracks[0].keyframes[1].time_secs < 1.0);
}

#[test]
fn titles_can_be_added_changed_and_removed() {
    let (mut project, mut history) = start();
    let mut run = |project: &mut StageProject, command: Value| {
        history.apply(project, &group(None, json!([command])), CLIENT)
    };
    let add =
        json!({"type": "add_title", "values": {"text": "Day 1", "start_secs": 2.0, "y": 0.8}});
    let applied = run(&mut project, add).unwrap();
    let id = applied.results[0].title.clone().unwrap();
    assert_eq!(project.titles[0].id, id);
    assert_eq!(project.titles[0].end_secs, 6.0);

    let change =
        json!({"type": "update_title", "title": id, "values": {"text": "Day 2", "end_secs": 9.0}});
    run(&mut project, change).unwrap();
    assert_eq!(project.titles[0].text, "Day 2");
    assert_eq!(project.titles[0].y, 0.8);
    for bad in [
        json!({"type": "update_title", "title": id, "values": {"end_secs": 1.0}}),
        json!({"type": "update_title", "title": id, "values": {"id": "other"}}),
        json!({"type": "update_title", "title": id, "values": {"font": "file"}}),
        json!({"type": "update_title", "title": id, "values": {"colour": [0, 0, 0]}}),
        json!({"type": "remove_title", "title": "nobody"}),
    ] {
        assert!(run(&mut project, bad.clone()).is_err(), "{bad}");
    }
    let remove = json!({"type": "remove_title", "title": id});
    run(&mut project, remove).unwrap();
    assert!(project.titles.is_empty());
    assert!(history.undo(&mut project));
    assert_eq!(project.titles[0].text, "Day 2");
}
