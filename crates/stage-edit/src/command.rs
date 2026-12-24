use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};
use stage_types::{
    CameraFollow, CameraInterpolation, CameraKeyframe, CameraMotion, CameraMove, CameraPose,
    CueLook, EasingKind, EvaluatedCamera, LookKeyframe, LookPresetKind, StageProject,
    TimeRemapPoint, Title, TitleFont, TraceQuality, evaluate_camera_track,
};

/// One change to a project. Cameras are named by id or by their exact name, everything else by id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum EditCommand {
    RenameProject {
        name: String,
    },
    /// Creates a camera together with its keyframes.
    AddCamera {
        #[serde(flatten)]
        camera: CameraSpec,
    },
    UpdateCamera {
        camera: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        visible: Option<bool>,
        #[serde(default)]
        locked: Option<bool>,
        #[serde(default)]
        interpolation: Option<CameraInterpolation>,
        #[serde(default)]
        color_slot: Option<u8>,
        /// Handheld shake and the point to look at. Values left out go back to their defaults.
        #[serde(default)]
        motion: Option<CameraMotion>,
    },
    RemoveCamera {
        camera: String,
    },
    /// Lets a player carry the camera along, or stops that. The keyframes stay.
    SetFollow {
        camera: String,
        follow: Option<Box<CameraFollow>>,
    },
    /// Replaces the keyframes in a span of time with a ready-made move. It starts at what the
    /// camera shows then, or at `from`, and is about `centre`, the player it follows, or what is
    /// in focus.
    AddCameraMove {
        camera: String,
        #[serde(rename = "move")]
        kind: CameraMove,
        time_secs: f64,
        duration_secs: f64,
        #[serde(default)]
        centre: Option<[f32; 3]>,
        #[serde(default)]
        from: Option<KeyValues>,
    },
    /// Adds a keyframe, or changes the one already at that time. Values left out keep following
    /// the camera's path.
    SetKeyframe {
        camera: String,
        time_secs: f64,
        #[serde(flatten)]
        values: KeyValues,
    },
    UpdateKeyframe {
        camera: String,
        key: String,
        #[serde(flatten)]
        values: KeyValues,
    },
    MoveKeyframe {
        camera: String,
        key: String,
        time_secs: f64,
    },
    DuplicateKeyframe {
        camera: String,
        key: String,
        time_secs: f64,
    },
    RemoveKeyframe {
        camera: String,
        key: String,
    },
    /// Shows a camera from this time until the next cut.
    CutToCamera {
        camera: String,
        time_secs: f64,
    },
    MoveCut {
        cut: String,
        time_secs: f64,
    },
    RemoveCut {
        cut: String,
    },
    /// Keyframes, cuts and cues keep their place relative to the length.
    SetTimeline {
        #[serde(default)]
        duration_secs: Option<f64>,
        #[serde(default)]
        fps: Option<u32>,
    },
    SetTimeRemap {
        points: Vec<TimeRemapPoint>,
    },
    /// Adds a time of day and weather cue, or changes the one already at that time.
    SetSkyCue {
        time_secs: f64,
        time_of_day: f32,
        #[serde(default)]
        rain: f32,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        preset: Option<LookPresetKind>,
        /// Also stores the project's current colors, clouds and sky in the cue, which blend
        /// from cue to cue.
        #[serde(default)]
        capture_look: bool,
    },
    MoveSkyCue {
        cue: String,
        time_secs: f64,
    },
    RemoveSkyCue {
        cue: String,
    },
    /// Shows text. The values are those of a title in the project file.
    AddTitle {
        values: Map<String, Value>,
    },
    UpdateTitle {
        title: String,
        values: Map<String, Value>,
    },
    RemoveTitle {
        title: String,
    },
    UpdateClip {
        clip: String,
        #[serde(default)]
        enabled: Option<bool>,
        #[serde(default)]
        trim_in_ticks: Option<u64>,
        #[serde(default)]
        trim_out_ticks: Option<u64>,
    },
    MoveClip {
        clip: String,
        index: usize,
    },
    RemoveClip {
        clip: String,
    },
    /// Changes the named values of one settings section. The names are those of the project file.
    UpdateSettings {
        section: Section,
        values: Map<String, Value>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Section {
    /// Picture settings, including the renderer that exports use.
    Look,
    /// How the viewport renders while editing. Exports are not affected.
    Preview,
    /// Terrain distances and detail of exports.
    World,
    Export,
    Visibility,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub interpolation: Option<CameraInterpolation>,
    #[serde(default)]
    pub keyframes: Vec<KeySpec>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KeySpec {
    pub time_secs: f64,
    #[serde(flatten)]
    pub values: KeyValues,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KeyValues {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_length_mm: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture_fstop: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub easing: Option<EasingKind>,
}

impl From<CameraPose> for KeyValues {
    fn from(pose: CameraPose) -> Self {
        Self {
            position: Some(pose.position.to_array()),
            yaw_deg: Some(pose.yaw_deg),
            pitch_deg: Some(pose.pitch_deg),
            roll_deg: Some(pose.roll_deg),
            fov_deg: Some(pose.fov_deg),
            ..Self::default()
        }
    }
}

/// The item a command created or changed.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Selected {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keyframes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cut: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cue: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Times snap to whole frames, so this can differ from the requested one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_secs: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommandError {
    pub message: String,
    /// Path of an item the command needs and did not find.
    pub missing: Option<String>,
}

type Result<T> = std::result::Result<T, CommandError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(CommandError {
        message: message.into(),
        missing: None,
    })
}

fn missing<T>(what: &str, path: String) -> Result<T> {
    Err(CommandError {
        message: format!("there is no {what} at {path}"),
        missing: Some(path),
    })
}

fn check(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { invalid(message) }
}

fn find_camera(project: &StageProject, name: &str) -> Result<usize> {
    let tracks = &project.camera_tracks;
    if let Some(index) = tracks.iter().position(|track| track.id == name) {
        return Ok(index);
    }
    let mut named = tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| track.name == name);
    match (named.next(), named.next()) {
        (Some((index, _)), None) => Ok(index),
        (Some(_), Some(_)) => invalid(format!("several cameras are called {name}, use the id")),
        _ => missing("camera", format!("camera_tracks/{name}")),
    }
}

fn unlocked_camera(project: &StageProject, name: &str) -> Result<usize> {
    let index = find_camera(project, name)?;
    let track = &project.camera_tracks[index];
    check(!track.locked, &format!("camera {} is locked", track.name))?;
    Ok(index)
}

fn find_key(project: &StageProject, camera: usize, key: &str) -> Result<usize> {
    let track = &project.camera_tracks[camera];
    match track.keyframes.iter().position(|other| other.id == key) {
        Some(index) => Ok(index),
        None => missing(
            "keyframe",
            format!("camera_tracks/{}/keyframes/{key}", track.id),
        ),
    }
}

fn find<T>(items: &[T], list: &str, what: &str, id: &str, get: fn(&T) -> &str) -> Result<usize> {
    match items.iter().position(|item| get(item) == id) {
        Some(index) => Ok(index),
        None => missing(what, format!("{list}/{id}")),
    }
}

fn valid_time(project: &StageProject, time: f64) -> Result<f64> {
    let duration = project.timeline.target_duration_secs;
    check(
        time.is_finite() && (0.0..=duration).contains(&time),
        &format!("the time must be between 0 and {duration} seconds"),
    )?;
    Ok(project.timeline.snap_time(time))
}

/// Runs `edit` with the playhead at `time`, for the operations that work at the playhead.
fn at<T>(project: &mut StageProject, time: f64, edit: impl FnOnce(&mut StageProject) -> T) -> T {
    let playhead = std::mem::replace(&mut project.timeline.playhead_secs, time);
    let result = edit(project);
    project.timeline.playhead_secs = playhead;
    result
}

fn key_of(camera: &EvaluatedCamera) -> CameraKeyframe {
    CameraKeyframe {
        id: String::new(),
        time_secs: 0.0,
        position: camera.position,
        yaw_deg: camera.yaw_deg,
        pitch_deg: camera.pitch_deg,
        roll_deg: camera.roll_deg,
        fov_deg: camera.fov_deg,
        focal_length_mm: camera.focal_length_mm,
        focus_distance: camera.focus_distance,
        aperture_fstop: camera.aperture_fstop,
        easing: EasingKind::EaseInOut,
    }
}

fn set_values(key: &mut CameraKeyframe, values: &KeyValues) -> Result<()> {
    let numbers = [
        values.yaw_deg,
        values.pitch_deg,
        values.roll_deg,
        values.fov_deg,
        values.focal_length_mm,
        values.focus_distance,
        values.aperture_fstop,
    ];
    let position = values.position.unwrap_or_default();
    check(
        numbers
            .iter()
            .flatten()
            .chain(&position)
            .all(|n| n.is_finite()),
        "camera values must be finite numbers",
    )?;
    let within = |value: Option<f32>, min: f32, max: f32, name: &str| {
        check(
            value.is_none_or(|value| (min..=max).contains(&value)),
            &format!("{name} must be between {min} and {max}"),
        )
    };
    within(values.fov_deg, 1.0, 179.0, "fov_deg")?;
    within(values.pitch_deg, -90.0, 90.0, "pitch_deg")?;
    within(values.focal_length_mm, 1.0, 2000.0, "focal_length_mm")?;
    within(values.focus_distance, 0.01, 1.0e6, "focus_distance")?;
    within(values.aperture_fstop, 0.1, 128.0, "aperture_fstop")?;
    if let Some(position) = values.position {
        key.position = position.into();
    }
    for (target, value) in [
        (&mut key.yaw_deg, values.yaw_deg),
        (&mut key.pitch_deg, values.pitch_deg),
        (&mut key.roll_deg, values.roll_deg),
        (&mut key.fov_deg, values.fov_deg),
        (&mut key.focal_length_mm, values.focal_length_mm),
        (&mut key.focus_distance, values.focus_distance),
        (&mut key.aperture_fstop, values.aperture_fstop),
    ] {
        if let Some(value) = value {
            *target = value;
        }
    }
    if let Some(easing) = values.easing {
        key.easing = easing;
    }
    Ok(())
}

fn set_key(
    project: &mut StageProject,
    camera: usize,
    time: f64,
    values: &KeyValues,
) -> Result<usize> {
    let time = valid_time(project, time)?;
    let track = &project.camera_tracks[camera];
    let pose = match evaluate_camera_track(track, time) {
        Some(camera) => CameraPose::from(camera),
        None if values.position.is_some() => CameraPose {
            position: glam::Vec3::ZERO,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            fov_deg: 68.0,
        },
        None => return invalid("the first keyframe of a camera needs a position"),
    };
    let Some(index) = at(project, time, |project| {
        project.capture_camera_key(camera, pose)
    }) else {
        return invalid("the camera is locked");
    };
    set_values(&mut project.camera_tracks[camera].keyframes[index], values)?;
    Ok(index)
}

fn selected_key(project: &StageProject, camera: usize, key: usize) -> Selected {
    let track = &project.camera_tracks[camera];
    Selected {
        camera: Some(track.id.clone()),
        keyframes: vec![track.keyframes[key].id.clone()],
        time_secs: Some(track.keyframes[key].time_secs),
        ..Selected::default()
    }
}

/// Replaces the values that `patch` names and leaves the others alone.
fn patch<T: Serialize + DeserializeOwned>(
    target: &mut T,
    values: &Map<String, Value>,
) -> Result<()> {
    fn merge(path: &str, into: &mut Map<String, Value>, values: &Map<String, Value>) -> Result<()> {
        for (name, value) in values {
            let known: Vec<String> = into.keys().cloned().collect();
            let Some(old) = into.get_mut(name) else {
                return invalid(format!(
                    "there is no setting {path}{name}, choose from {}",
                    known.join(", ")
                ));
            };
            match (old, value) {
                (Value::Object(old), Value::Object(new)) => {
                    merge(&format!("{path}{name}."), old, new)?;
                }
                (old, new) => *old = new.clone(),
            }
        }
        Ok(())
    }
    let mut json = serde_json::to_value(&*target).unwrap_or_default();
    if let Some(object) = json.as_object_mut() {
        merge("", object, values)?;
    }
    match serde_json::from_value(json) {
        Ok(value) => {
            *target = value;
            Ok(())
        }
        Err(error) => invalid(error.to_string()),
    }
}

fn check_title(title: &Title, values: &Map<String, Value>) -> Result<()> {
    check(
        !values.contains_key("id"),
        "the id of a title cannot change",
    )?;
    check(
        title.is_valid(),
        "a title must end after it starts, x and y must be between 0 and 1, and size between \
         0.005 and 1",
    )?;
    check(
        title.font != TitleFont::File || title.font_file.is_some(),
        "the font \"file\" needs a font_file",
    )
}

/// Rejects settings that the renderer or the encoder cannot work with.
fn check_settings(project: &StageProject) -> Result<()> {
    let export = &project.export;
    let (width, height) = export.dimensions();
    check(
        (16..=16384).contains(&width) && (16..=16384).contains(&height),
        "the export size must be between 16 and 16384 pixels",
    )?;
    check(
        (1..=1000).contains(&export.fps),
        "export fps must be between 1 and 1000",
    )?;
    check(
        (1..=1024).contains(&export.samples),
        "export samples must be between 1 and 1024",
    )?;
    check(
        (0.0..=360.0).contains(&export.shutter_degrees),
        "shutter_degrees must be between 0 and 360",
    )?;
    for world in [&project.world, &project.preview.world] {
        check(
            world.render_distance_chunks >= 1
                && (1..=world.render_distance_chunks).contains(&world.near_detail_chunks),
            "near_detail_chunks must be between 1 and render_distance_chunks",
        )?;
        check(
            [1024, 2048, 4096, 8192].contains(&world.shadow_resolution),
            "shadow_resolution must be 1024, 2048, 4096 or 8192",
        )?;
    }
    let export = TraceQuality::from(project.look.path_tracer);
    for quality in [export, project.preview.path_tracer] {
        check(
            (1..=8).contains(&quality.max_bounces)
                && (1..=16).contains(&quality.spp_per_pass)
                && (1..=4096).contains(&quality.max_samples),
            "path tracing takes 1 to 8 bounces, 1 to 16 samples per pass and at least one sample",
        )?;
    }
    Ok(())
}

impl EditCommand {
    pub(crate) fn apply(&self, project: &mut StageProject) -> Result<Selected> {
        let mut selected = Selected::default();
        match self {
            Self::RenameProject { name } => {
                check(!name.trim().is_empty(), "the name is empty")?;
                project.name.clone_from(name);
            }
            Self::AddCamera { camera: spec } => {
                let Some(first) = spec.keyframes.first() else {
                    return invalid("a camera needs at least one keyframe");
                };
                let Some(position) = first.values.position else {
                    return invalid("the first keyframe of a camera needs a position");
                };
                let time = valid_time(project, first.time_secs)?;
                let pose = CameraPose {
                    position: position.into(),
                    yaw_deg: 0.0,
                    pitch_deg: 0.0,
                    roll_deg: 0.0,
                    fov_deg: 68.0,
                };
                let index = at(project, time, |project| project.create_camera(pose));
                if let Some(name) = &spec.name {
                    project.camera_tracks[index].name.clone_from(name);
                }
                if let Some(interpolation) = spec.interpolation {
                    project.camera_tracks[index].interpolation = interpolation;
                }
                for key in &spec.keyframes {
                    set_key(project, index, key.time_secs, &key.values)?;
                }
                let track = &project.camera_tracks[index];
                selected.camera = Some(track.id.clone());
                selected.keyframes = track.keyframes.iter().map(|key| key.id.clone()).collect();
            }
            Self::UpdateCamera {
                camera,
                name,
                visible,
                locked,
                interpolation,
                color_slot,
                motion,
            } => {
                let index = find_camera(project, camera)?;
                let track = &mut project.camera_tracks[index];
                check(
                    !track.locked
                        || *locked == Some(false)
                        || (interpolation.is_none() && motion.is_none()),
                    "the camera is locked",
                )?;
                if let Some(motion) = motion {
                    let finite = motion.look_at.is_none_or(|point| point.is_finite());
                    check(
                        finite
                            && (0.0..=10.0).contains(&motion.shake)
                            && (0.0..=20.0).contains(&motion.shake_speed),
                        "shake must be between 0 and 10, and its speed between 0 and 20",
                    )?;
                    track.motion = *motion;
                }
                if let Some(name) = name {
                    check(!name.trim().is_empty(), "the name is empty")?;
                    track.name.clone_from(name);
                }
                track.visible = visible.unwrap_or(track.visible);
                track.locked = locked.unwrap_or(track.locked);
                track.interpolation = interpolation.unwrap_or(track.interpolation);
                track.color_slot = color_slot.unwrap_or(track.color_slot);
                selected.camera = Some(track.id.clone());
            }
            Self::RemoveCamera { camera } => {
                let index = unlocked_camera(project, camera)?;
                project.delete_camera(index);
            }
            Self::SetFollow { camera, follow } => {
                let index = unlocked_camera(project, camera)?;
                if let Some(follow) = follow {
                    check(
                        (0.0..=60.0).contains(&follow.smoothing_secs)
                            && follow.anchor.is_finite()
                            && follow.anchor_yaw_deg.is_finite(),
                        "smoothing_secs must be between 0 and 60",
                    )?;
                }
                project.camera_tracks[index].follow = follow.as_deref().cloned();
                selected.camera = Some(project.camera_tracks[index].id.clone());
            }
            Self::AddCameraMove {
                camera,
                kind,
                time_secs,
                duration_secs,
                centre,
                from,
            } => {
                let index = unlocked_camera(project, camera)?;
                let time = valid_time(project, *time_secs)?;
                let end = valid_time(project, *time_secs + *duration_secs)?;
                let shot = project.camera_shot(&project.camera_tracks[index], time);
                let mut key = match shot {
                    Some(shot) => key_of(&shot),
                    None => {
                        check(
                            from.as_ref().is_some_and(|from| from.position.is_some()),
                            "the camera has no keyframe to start from",
                        )?;
                        CameraKeyframe {
                            focus_distance: 20.0,
                            ..key_of(&EvaluatedCamera::default())
                        }
                    }
                };
                if let Some(from) = from {
                    set_values(&mut key, from)?;
                }
                let start = EvaluatedCamera::from(&key);
                let centre = centre.map_or_else(|| start.focus_point(), Into::into);
                check(centre.is_finite(), "centre must be finite")?;
                let added = at(project, time, |project| {
                    project.add_camera_move(index, *kind, start.into(), centre, end - time)
                });
                check(added, "the move needs more time")?;
                let track = &project.camera_tracks[index];
                selected.camera = Some(track.id.clone());
                selected.keyframes = (track.keyframes.iter())
                    .filter(|key| (time - 1e-6..=end + 1e-6).contains(&key.time_secs))
                    .map(|key| key.id.clone())
                    .collect();
                selected.time_secs = Some(time);
            }
            Self::SetKeyframe {
                camera,
                time_secs,
                values,
            } => {
                let camera = unlocked_camera(project, camera)?;
                let key = set_key(project, camera, *time_secs, values)?;
                selected = selected_key(project, camera, key);
            }
            Self::UpdateKeyframe {
                camera,
                key,
                values,
            } => {
                let camera = unlocked_camera(project, camera)?;
                let key = find_key(project, camera, key)?;
                set_values(&mut project.camera_tracks[camera].keyframes[key], values)?;
                selected = selected_key(project, camera, key);
            }
            Self::MoveKeyframe {
                camera,
                key,
                time_secs,
            } => {
                let camera = unlocked_camera(project, camera)?;
                find_key(project, camera, key)?;
                let time = valid_time(project, *time_secs)?;
                let Some(key) = project.move_camera_key(camera, key, time) else {
                    return invalid("another keyframe is already at that time");
                };
                selected = selected_key(project, camera, key);
            }
            Self::DuplicateKeyframe {
                camera,
                key,
                time_secs,
            } => {
                let camera = unlocked_camera(project, camera)?;
                let key = find_key(project, camera, key)?;
                let time = valid_time(project, *time_secs)?;
                let Some(key) = project.duplicate_camera_key(camera, key, time) else {
                    return invalid("another keyframe is already at that time");
                };
                selected = selected_key(project, camera, key);
            }
            Self::RemoveKeyframe { camera, key } => {
                let camera = unlocked_camera(project, camera)?;
                let key = find_key(project, camera, key)?;
                project.delete_camera_key(camera, key);
            }
            Self::CutToCamera { camera, time_secs } => {
                let camera = find_camera(project, camera)?;
                let time = valid_time(project, *time_secs)?;
                let Some(cut) = at(project, time, |project| {
                    project.assign_director_camera(camera)
                }) else {
                    return invalid(
                        "a cut needs a camera with keyframes and a time before the end",
                    );
                };
                selected.cut = Some(project.camera_cuts[cut].id.clone());
                selected.time_secs = Some(project.camera_cuts[cut].start_secs);
            }
            Self::MoveCut { cut, time_secs } => {
                let index = find(&project.camera_cuts, "camera_cuts", "cut", cut, |c| &c.id)?;
                let time = valid_time(project, *time_secs)?;
                let Some(time) = project.move_director_boundary(index, time) else {
                    return invalid("this cut has no earlier shot next to it, or no room to move");
                };
                selected.cut = Some(cut.clone());
                selected.time_secs = Some(time);
            }
            Self::RemoveCut { cut } => {
                let index = find(&project.camera_cuts, "camera_cuts", "cut", cut, |c| &c.id)?;
                project.delete_director_cut(index);
            }
            Self::SetTimeline { duration_secs, fps } => {
                if let Some(duration) = *duration_secs {
                    check(
                        duration.is_finite() && (0.1..=86_400.0).contains(&duration),
                        "the duration must be between 0.1 and 86400 seconds",
                    )?;
                    project.set_target_duration(duration);
                }
                if let Some(fps) = *fps {
                    check((1..=1000).contains(&fps), "fps must be between 1 and 1000")?;
                    project.timeline.fps = fps;
                }
            }
            Self::SetTimeRemap { points } => {
                let rising = points.windows(2).all(|pair| {
                    pair[0].output_norm < pair[1].output_norm
                        && pair[0].replay_norm <= pair[1].replay_norm
                });
                let inside = points.iter().all(|point| {
                    (0.0..=1.0).contains(&point.output_norm)
                        && (0.0..=1.0).contains(&point.replay_norm)
                });
                let whole = points.first().is_some_and(|point| point.output_norm == 0.0)
                    && points.last().is_some_and(|point| point.output_norm == 1.0);
                check(
                    points.len() >= 2 && rising && inside && whole,
                    "time remap points must rise from output 0 to output 1",
                )?;
                project.timeline.time_remap.clone_from(points);
            }
            Self::SetSkyCue {
                time_secs,
                time_of_day,
                rain,
                label,
                preset,
                capture_look,
            } => {
                let time = valid_time(project, *time_secs)?;
                check(
                    time_of_day.is_finite() && (0.0..=1.0).contains(rain),
                    "rain must be between 0 and 1, and the time of day a number of hours",
                )?;
                let index = at(project, time, |project| {
                    project.capture_sky_cue(*time_of_day, *rain)
                });
                let look = CueLook::of(&project.look);
                let cue = &mut project.look_keyframes[index];
                if *capture_look {
                    cue.look = Some(look);
                }
                if let Some(label) = label {
                    cue.label.clone_from(label);
                }
                cue.preset = preset.unwrap_or(cue.preset);
                selected.cue = Some(cue.id.clone());
                selected.time_secs = Some(cue.time_secs);
            }
            Self::MoveSkyCue { cue, time_secs } => {
                let index = find_cue(project, cue)?;
                let time = valid_time(project, *time_secs)?;
                let tolerance = project.timeline.frame_duration() * 0.5;
                let cues = &mut project.look_keyframes;
                check(
                    !cues.iter().enumerate().any(|(other, cue)| {
                        other != index && (cue.time_secs - time).abs() < tolerance
                    }),
                    "another cue is already at that time",
                )?;
                let mut moved = cues.remove(index);
                moved.time_secs = time;
                let index = cues.partition_point(|other| other.time_secs < time);
                cues.insert(index, moved);
                selected.cue = Some(cue.clone());
                selected.time_secs = Some(time);
            }
            Self::RemoveSkyCue { cue } => {
                let index = find_cue(project, cue)?;
                project.look_keyframes.remove(index);
            }
            Self::AddTitle { values } => {
                let mut title = Title::default();
                patch(&mut title, values)?;
                if !values.contains_key("end_secs") {
                    title.end_secs =
                        (title.start_secs + 4.0).min(project.timeline.target_duration_secs);
                }
                check_title(&title, values)?;
                title.id = project.new_title_id();
                selected.title = Some(title.id.clone());
                selected.time_secs = Some(title.start_secs);
                project.titles.push(title);
            }
            Self::UpdateTitle { title, values } => {
                let index = find(&project.titles, "titles", "title", title, |title| &title.id)?;
                let mut changed = project.titles[index].clone();
                patch(&mut changed, values)?;
                check_title(&changed, values)?;
                project.titles[index] = changed;
                selected.title = Some(title.clone());
            }
            Self::RemoveTitle { title } => {
                let index = find(&project.titles, "titles", "title", title, |title| &title.id)?;
                project.titles.remove(index);
            }
            Self::UpdateClip {
                clip,
                enabled,
                trim_in_ticks,
                trim_out_ticks,
            } => {
                let index = find(&project.clips, "clips", "clip", clip, |clip| &clip.id)?;
                let clip = &mut project.clips[index];
                let trim_in = trim_in_ticks.unwrap_or(clip.trim_in_ticks);
                let trim_out = trim_out_ticks.unwrap_or(clip.trim_out_ticks);
                check(
                    trim_in < trim_out && trim_out <= clip.total_ticks,
                    &format!(
                        "the trim must start before it ends, within {} ticks",
                        clip.total_ticks
                    ),
                )?;
                clip.trim_in_ticks = trim_in;
                clip.trim_out_ticks = trim_out;
                clip.enabled = enabled.unwrap_or(clip.enabled);
            }
            Self::MoveClip { clip, index } => {
                let from = find(&project.clips, "clips", "clip", clip, |clip| &clip.id)?;
                check(
                    *index < project.clips.len(),
                    "there is no such clip position",
                )?;
                let clip = project.clips.remove(from);
                project.clips.insert(*index, clip);
            }
            Self::RemoveClip { clip } => {
                let index = find(&project.clips, "clips", "clip", clip, |clip| &clip.id)?;
                project.clips.remove(index);
            }
            Self::UpdateSettings { section, values } => {
                match section {
                    Section::Look => patch(&mut project.look, values)?,
                    Section::Preview => patch(&mut project.preview, values)?,
                    Section::World => patch(&mut project.world, values)?,
                    Section::Export => patch(&mut project.export, values)?,
                    Section::Visibility => patch(&mut project.visibility, values)?,
                }
                check_settings(project)?;
            }
        }
        Ok(selected)
    }
}

fn find_cue(project: &StageProject, cue: &str) -> Result<usize> {
    let id = |cue: &LookKeyframe| cue.id.clone();
    match project
        .look_keyframes
        .iter()
        .position(|other| id(other) == cue)
    {
        Some(index) => Ok(index),
        None => missing("sky cue", format!("look_keyframes/{cue}")),
    }
}
