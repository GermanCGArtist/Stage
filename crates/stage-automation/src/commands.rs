//! Describes the edit commands for people and agents, with an example of each.

/// Example and explanation of every command.
pub const COMMANDS: &[(&str, &str)] = &[
    (
        r#"{"type":"add_camera","name":"Flyover","interpolation":"CatmullRom","keyframes":[{"time_secs":0,"position":[10,80,-20],"yaw_deg":45,"pitch_deg":-15,"fov_deg":60}]}"#,
        "Adds a camera with its keyframes. interpolation is Linear, CatmullRom or CubicBezier.",
    ),
    (
        r#"{"type":"update_camera","camera":"Flyover","name":"Opening","visible":true,"locked":false,"motion":{"shake":0.4,"look_at":[0,74,0]}}"#,
        "Changes a camera. Also takes interpolation and color_slot.",
    ),
    (
        r#"{"type":"remove_camera","camera":"Opening"}"#,
        "Deletes a camera with its keyframes and cuts.",
    ),
    (
        r#"{"type":"add_camera_move","camera":"Flyover","move":"orbit","time_secs":0,"duration_secs":8,"centre":[0,70,0]}"#,
        "Replaces the keyframes in this span with a ready-made move that starts at what the camera \
         shows then. move is orbit, half_orbit, dolly_in, pull_back, crane_up, crane_down, \
         slide_left or slide_right. Without centre it is about the player that the camera follows, \
         or what is in focus.",
    ),
    (
        r#"{"type":"set_follow","camera":"Flyover","follow":null}"#,
        "Stops following a player. Use the tool follow_player to start.",
    ),
    (
        r#"{"type":"set_keyframe","camera":"cam_01","time_secs":4.5,"position":[12,82,-18],"roll_deg":0,"focal_length_mm":35,"focus_distance":20,"aperture_fstop":2.8,"easing":"EaseInOut"}"#,
        "Adds a keyframe or changes the one at this time. Values that are left out follow the \
         camera's path.",
    ),
    (
        r#"{"type":"update_keyframe","camera":"cam_01","key":"KEY_ID","yaw_deg":90}"#,
        "Changes values of a keyframe.",
    ),
    (
        r#"{"type":"move_keyframe","camera":"cam_01","key":"KEY_ID","time_secs":6}"#,
        "Moves a keyframe to a free time.",
    ),
    (
        r#"{"type":"duplicate_keyframe","camera":"cam_01","key":"KEY_ID","time_secs":8}"#,
        "Copies a keyframe to a free time.",
    ),
    (
        r#"{"type":"remove_keyframe","camera":"cam_01","key":"KEY_ID"}"#,
        "Deletes a keyframe.",
    ),
    (
        r#"{"type":"cut_to_camera","camera":"cam_02","time_secs":10}"#,
        "Shows a camera from this time until the next cut.",
    ),
    (
        r#"{"type":"move_cut","cut":"CUT_ID","time_secs":12}"#,
        "Moves the start of a cut.",
    ),
    (
        r#"{"type":"remove_cut","cut":"CUT_ID"}"#,
        "Deletes a cut. The one before it continues.",
    ),
    (
        r#"{"type":"set_timeline","duration_secs":60,"fps":60}"#,
        "Changes the length or the frame grid of the timeline. Keyframes, cuts and cues move along \
         in proportion.",
    ),
    (
        r#"{"type":"set_time_remap","points":[{"output_norm":0,"replay_norm":0,"easing":"Linear"},{"output_norm":0.5,"replay_norm":0.2,"easing":"EaseInOut"},{"output_norm":1,"replay_norm":1,"easing":"Linear"}]}"#,
        "Replaces the curve from video time to replay time. Both go from 0 (start) to 1 (end). \
         easing is Linear, EaseIn, EaseOut, EaseInOut or Hold.",
    ),
    (
        r#"{"type":"set_sky_cue","time_secs":20,"time_of_day":18.5,"rain":0,"label":"Sunset","capture_look":true}"#,
        "Adds or changes a time of day (hours) and weather cue.",
    ),
    (
        r#"{"type":"move_sky_cue","cue":"CUE_ID","time_secs":25}"#,
        "Moves a sky cue.",
    ),
    (
        r#"{"type":"remove_sky_cue","cue":"CUE_ID"}"#,
        "Deletes a sky cue.",
    ),
    (
        r##"{"type":"add_title","values":{"text":"Day 1","start_secs":2,"end_secs":6,"x":0.5,"y":0.85,"size":0.1,"color":[255,255,255],"font":"minecraft","fade_secs":0.5,"shadow":true}}"##,
        "Shows text over the picture. x and y are the middle of the text and size is the height of a line, all as shares of the picture. font is minecraft, plain or file with a font_file.",
    ),
    (
        r#"{"type":"update_title","title":"TITLE_ID","values":{"text":"Day 2","end_secs":8}}"#,
        "Changes the named values of a title.",
    ),
    (
        r#"{"type":"remove_title","title":"TITLE_ID"}"#,
        "Deletes a title.",
    ),
    (
        r#"{"type":"update_clip","clip":"CLIP_ID","enabled":true,"trim_in_ticks":0,"trim_out_ticks":1200}"#,
        "Turns a replay clip on or off, or trims it. 20 ticks are a second.",
    ),
    (
        r#"{"type":"move_clip","clip":"CLIP_ID","index":0}"#,
        "Changes the order of the clips.",
    ),
    (
        r#"{"type":"remove_clip","clip":"CLIP_ID"}"#,
        "Takes a clip out of the project. The file stays.",
    ),
    (
        r#"{"type":"rename_project","name":"Airport timelapse"}"#,
        "Renames the project.",
    ),
    (
        r#"{"type":"update_settings","section":"export","values":{"fps":30,"output_path":"D:/Renders/take 2.mp4"}}"#,
        "Changes values of one section: export (video file), look (picture and export renderer), \
         world (terrain of exports), preview (viewport only) or visibility. The names are those \
         that get_project returns.",
    ),
];

/// All commands as text for a tool description.
pub fn reference() -> String {
    let mut text = String::new();
    for (example, explanation) in COMMANDS {
        text.push_str(explanation);
        text.push('\n');
        text.push_str(example);
        text.push('\n');
    }
    text
}

/// The names of the commands.
pub fn names() -> Vec<String> {
    COMMANDS
        .iter()
        .filter_map(|(example, _)| {
            let value: serde_json::Value = serde_json::from_str(example).ok()?;
            Some(value["type"].as_str()?.to_owned())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_edit::EditCommand;

    #[test]
    fn every_command_has_an_example_that_works() {
        for (example, _) in COMMANDS {
            if let Err(error) = serde_json::from_str::<EditCommand>(example) {
                panic!("{example}: {error}");
            }
        }
        // The error lists all commands there are.
        let error = serde_json::from_str::<EditCommand>(r#"{"type":"?"}"#).unwrap_err();
        let mut known: Vec<String> = error
            .to_string()
            .split('`')
            .skip(3)
            .step_by(2)
            .map(str::to_owned)
            .collect();
        let mut documented = names();
        known.sort();
        documented.sort();
        assert_eq!(documented, known);
    }
}
