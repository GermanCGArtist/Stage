use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use stage_types::StageProject;

use crate::command::{EditCommand, Selected};
use crate::diff::{changed_paths, overlaps};

const LIMIT: usize = 100;

/// Commands that belong together: all of them apply, or none.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditGroup {
    /// Shown next to Undo.
    #[serde(default)]
    pub label: String,
    /// The revision the edit was prepared against. Newer changes to the same parts of the project
    /// make it fail. Without it the edit applies to whatever is there now.
    #[serde(default)]
    pub base_revision: Option<u64>,
    pub commands: Vec<EditCommand>,
}

impl EditGroup {
    pub fn new(label: impl Into<String>, commands: Vec<EditCommand>) -> Self {
        Self {
            label: label.into(),
            base_revision: None,
            commands,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Applied {
    pub revision: u64,
    /// What each command created or changed, in order.
    pub results: Vec<Selected>,
    pub changed: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum EditError {
    #[error("newer changes to {} were kept", paths.join(", "))]
    Conflict { revision: u64, paths: Vec<String> },
    #[error("command {}: {message}", index + 1)]
    Invalid { index: usize, message: String },
}

/// Who made a change. Changes of others are the ones a client can be in conflict with.
pub type Author = u64;

/// The person at the editor.
pub const USER: Author = 0;

struct Step {
    label: String,
    author: Author,
    project: StageProject,
}

/// Every opened project gets a number of its own, so that a client notices a switch.
static DOCUMENTS: AtomicU64 = AtomicU64::new(1);

/// Undo steps of one project.
#[derive(Default)]
pub struct History {
    current: Option<(StageProject, Value)>,
    undo: VecDeque<Step>,
    redo: Vec<Step>,
    in_drag: bool,
    revision: u64,
    changed: BTreeMap<String, (u64, Author)>,
    document: u64,
}

/// Where the playhead is and how the scene performs are not edits.
fn settle(mut project: StageProject, current: &StageProject) -> StageProject {
    project.telemetry = current.telemetry.clone();
    project.timeline.playhead_secs = current
        .timeline
        .playhead_secs
        .min(project.timeline.target_duration_secs);
    project.timeline.looping = current.timeline.looping;
    project
}

fn same(a: &StageProject, b: &StageProject) -> bool {
    // Named one by one so that a new field has to be considered here.
    let StageProject {
        name,
        mc_version,
        clips,
        saved_world,
        timeline,
        camera_tracks,
        camera_cuts,
        look_keyframes,
        titles,
        look,
        preview,
        visibility,
        world,
        resource_packs,
        export,
        telemetry: _,
    } = a;
    *name == b.name
        && *mc_version == b.mc_version
        && *clips == b.clips
        && *saved_world == b.saved_world
        && timeline.target_duration_secs == b.timeline.target_duration_secs
        && timeline.fps == b.timeline.fps
        && timeline.time_remap == b.timeline.time_remap
        && *camera_tracks == b.camera_tracks
        && *camera_cuts == b.camera_cuts
        && *look_keyframes == b.look_keyframes
        && *titles == b.titles
        && *look == b.look
        && *preview == b.preview
        && *visibility == b.visibility
        && *world == b.world
        && *resource_packs == b.resource_packs
        && *export == b.export
}

fn to_json(project: &StageProject) -> Value {
    let mut value = serde_json::to_value(project).unwrap_or_default();
    if let Some(project) = value.as_object_mut() {
        project.remove("telemetry");
        if let Some(timeline) = project.get_mut("timeline").and_then(Value::as_object_mut) {
            timeline.remove("playhead_secs");
            timeline.remove("looping");
        }
    }
    value
}

/// Parts of the project that differ, apart from the playhead and measurements.
pub fn changes(old: &StageProject, new: &StageProject) -> Vec<String> {
    changed_paths(&to_json(old), &to_json(new))
        .into_iter()
        .collect()
}

fn describe(paths: &BTreeSet<String>) -> &'static str {
    let part = |path: &String| path.split('/').next().unwrap_or_default().to_owned();
    let mut parts = paths.iter().map(part);
    let first = parts.next().unwrap_or_default();
    if parts.any(|other| other != first) {
        return "changes";
    }
    match first.as_str() {
        "camera_tracks" => "camera change",
        "camera_cuts" => "cut change",
        "clips" | "saved_world" => "clip change",
        "timeline" => "timeline change",
        "look_keyframes" => "sky change",
        "titles" => "title change",
        "look" => "look change",
        "world" => "world change",
        "preview" => "preview change",
        "export" => "export settings",
        "resource_packs" => "resource pack change",
        _ => "change",
    }
}

impl History {
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo_label(&self) -> Option<&str> {
        self.undo.back().map(|step| step.label.as_str())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|step| step.label.as_str())
    }

    /// Grows with every change, including undo and redo.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Stays the same until [`Self::reset`] starts another project.
    pub fn document(&self) -> u64 {
        self.document
    }

    /// Who made the change that Undo takes back.
    pub fn undo_author(&self) -> Option<Author> {
        self.undo.back().map(|step| step.author)
    }

    pub fn redo_author(&self) -> Option<Author> {
        self.redo.last().map(|step| step.author)
    }

    /// Starts over with another project. The revision keeps growing.
    pub fn reset(&mut self, project: &StageProject) {
        *self = Self {
            current: Some((project.clone(), to_json(project))),
            revision: self.revision + 1,
            document: DOCUMENTS.fetch_add(1, Ordering::Relaxed),
            ..Self::default()
        };
    }

    /// Makes `project` the current state and returns the previous one with the changed paths.
    fn advance(
        &mut self,
        project: &StageProject,
        author: Author,
    ) -> (Option<StageProject>, BTreeSet<String>) {
        let json = to_json(project);
        self.revision += 1;
        let Some((previous, old)) = self.current.replace((project.clone(), json)) else {
            return (None, BTreeSet::new());
        };
        let new = &self.current.as_ref().expect("the state was just set").1;
        let paths = changed_paths(&old, new);
        for path in &paths {
            self.changed.insert(path.clone(), (self.revision, author));
        }
        (Some(previous), paths)
    }

    fn push(&mut self, label: String, author: Author, project: StageProject) {
        if self.undo.len() == LIMIT {
            self.undo.pop_front();
        }
        self.undo.push_back(Step {
            label,
            author,
            project,
        });
        self.redo.clear();
    }

    /// Records what the user changed directly. Everything during one drag is a single step.
    pub fn observe(&mut self, project: &StageProject, dragging: bool) -> bool {
        if let Some((current, _)) = &self.current
            && same(current, project)
        {
            self.in_drag &= dragging;
            return false;
        }
        let (previous, paths) = self.advance(project, USER);
        if let Some(previous) = previous
            && !self.in_drag
        {
            self.push(describe(&paths).to_owned(), USER, previous);
        }
        self.in_drag = dragging;
        true
    }

    /// Takes over changes that are not edits, such as the length of a clip that was just read.
    pub fn absorb(&mut self, project: &StageProject) {
        if self
            .current
            .as_ref()
            .is_none_or(|(current, _)| !same(current, project))
        {
            self.advance(project, USER);
        }
    }

    /// Applies a group as one undo step. On an error the project stays as it was. The author's
    /// own changes since the base revision are not a conflict.
    pub fn apply(
        &mut self,
        project: &mut StageProject,
        group: &EditGroup,
        author: Author,
    ) -> Result<Applied, EditError> {
        // A change the user is making right now counts as newer.
        self.observe(project, self.in_drag);
        let base = group.base_revision.unwrap_or(self.revision);
        let mut edited = project.clone();
        let mut results = Vec::with_capacity(group.commands.len());
        for (index, command) in group.commands.iter().enumerate() {
            match command.apply(&mut edited) {
                Ok(result) => results.push(result),
                Err(error) => {
                    // An item that is gone because of a newer change is a conflict.
                    if let Some(path) = &error.missing
                        && let Some(paths) = self.newer(base, author, [path.as_str()])
                    {
                        return Err(EditError::Conflict {
                            revision: self.revision,
                            paths,
                        });
                    }
                    return Err(EditError::Invalid {
                        index,
                        message: error.message,
                    });
                }
            }
        }
        let current = self.current.as_ref().expect("observe sets the state");
        let paths = changed_paths(&current.1, &to_json(&edited));
        if let Some(paths) = self.newer(base, author, paths.iter().map(String::as_str)) {
            return Err(EditError::Conflict {
                revision: self.revision,
                paths,
            });
        }
        if !paths.is_empty() {
            let (previous, _) = self.advance(&edited, author);
            if let Some(previous) = previous {
                let label = if group.label.trim().is_empty() {
                    describe(&paths).to_owned()
                } else {
                    group.label.trim().to_owned()
                };
                self.push(label, author, previous);
            }
            self.in_drag = false;
        }
        *project = edited;
        Ok(Applied {
            revision: self.revision,
            results,
            changed: paths.into_iter().collect(),
        })
    }

    /// Parts of `paths` that somebody else changed after `base`.
    fn newer<'a>(
        &self,
        base: u64,
        author: Author,
        paths: impl IntoIterator<Item = &'a str>,
    ) -> Option<Vec<String>> {
        let recent: Vec<&String> = self
            .changed
            .iter()
            .filter(|(_, (revision, by))| *revision > base && *by != author)
            .map(|(path, _)| path)
            .collect();
        let hits: Vec<String> = paths
            .into_iter()
            .filter(|path| recent.iter().any(|other| overlaps(path, other)))
            .map(str::to_owned)
            .collect();
        (!hits.is_empty()).then_some(hits)
    }

    pub fn undo(&mut self, project: &mut StageProject) -> bool {
        let Some(step) = self.undo.pop_back() else {
            return false;
        };
        *project = settle(step.project, project);
        let (previous, _) = self.advance(project, step.author);
        if let Some(project) = previous {
            self.redo.push(Step {
                label: step.label,
                author: step.author,
                project,
            });
        }
        self.in_drag = false;
        true
    }

    pub fn redo(&mut self, project: &mut StageProject) -> bool {
        let Some(step) = self.redo.pop() else {
            return false;
        };
        *project = settle(step.project, project);
        let (previous, _) = self.advance(project, step.author);
        if let Some(project) = previous {
            self.undo.push_back(Step {
                label: step.label,
                author: step.author,
                project,
            });
        }
        self.in_drag = false;
        true
    }
}
