//! The tools an MCP client sees. Their names are the methods of a session.

use serde_json::{Value, json};
use stage_automation::commands;

struct Tool {
    name: &'static str,
    title: &'static str,
    description: String,
    properties: Value,
    required: &'static [&'static str],
    /// Changes nothing.
    reads: bool,
    /// Can lose something that is not in the undo history.
    destroys: bool,
}

fn tool(name: &'static str, title: &'static str, description: &str) -> Tool {
    Tool {
        name,
        title,
        description: description.to_owned(),
        properties: json!({}),
        required: &[],
        reads: false,
        destroys: false,
    }
}

impl Tool {
    fn takes(mut self, properties: Value, required: &'static [&'static str]) -> Self {
        self.properties = properties;
        self.required = required;
        self
    }

    fn reads(mut self) -> Self {
        self.reads = true;
        self
    }

    fn destroys(mut self) -> Self {
        self.destroys = true;
        self
    }
}

fn tools() -> Vec<Tool> {
    let job = || json!({ "job": { "type": "integer", "description": "The id from queue_list" } });
    let edit = format!(
        "Applies commands to the project as one undo step. If one command fails, nothing changes. \
         Cameras are named by id or name, everything else by the ids that project_info and \
         get_project return. Times are seconds of the finished video and snap to whole frames. \
         Positions are Minecraft coordinates. The result lists the ids of what was created.\n\n\
         Commands with examples:\n{}",
        commands::reference()
    );
    vec![
        tool(
            "project_info",
            "Project overview",
            "Shows the open project: cameras with their keyframes, cuts, sky cues, length, export \
             settings, undo steps and the render queue. Also tells you about changes the user made \
             since you last looked.",
        )
        .reads(),
        tool(
            "get_project",
            "Read project data",
            "Returns the project as it is saved in its file, with all values. Name the parts you \
             need, because projects with many clips are large.",
        )
        .takes(
            json!({ "parts": {
                "type": "array",
                "items": { "type": "string" },
                "description": "For example camera_tracks, timeline, export, look, preview, world, clips",
            }}),
            &[],
        )
        .reads(),
        tool("edit_project", "Edit project", &edit).takes(
            json!({
                "commands": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": { "type": "string", "enum": commands::names() },
                        },
                        "required": ["type"],
                    },
                },
                "label": {
                    "type": "string",
                    "description": "A few words for the undo history, for example: raise camera",
                },
                "base_revision": {
                    "type": "integer",
                    "description": "The revision the edit is based on. The one you read last if \
                                    left out.",
                },
            }),
            &["commands"],
        ),
        tool(
            "list_players",
            "List players",
            "Lists the players in the recordings of the project, those that are there the longest \
             first. Reads all recordings, which takes a while the first time.",
        )
        .reads(),
        tool(
            "follow_player",
            "Follow a player",
            "Lets a player carry a camera along. The camera keeps the distance it has to the player \
             at time_secs, and its keyframes move with the player. Replaces what it followed before.",
        )
        .takes(
            json!({
                "camera": { "type": "string", "description": "Id or name" },
                "player": { "type": "string" },
                "time_secs": { "type": "number", "description": "0 if left out" },
                "smoothing_secs": {
                    "type": "number",
                    "description": "Seconds of video over which the way is evened out, 0 to 60. 1 \
                                    if left out, timelapses need more",
                },
                "turns": { "type": "boolean", "description": "Swing around with the player" },
                "aims": {
                    "type": "boolean",
                    "description": "Keep the player in the middle and in focus. True if left out",
                },
            }),
            &["camera", "player"],
        ),
        tool(
            "skip_idle_time",
            "Skip idle time",
            "Replaces the time curve so that the video hurries through parts in which nobody builds \
             or moves. The length of the video stays. Also tells how the recorded time was spent.",
        )
        .takes(
            json!({
                "idle_speed": {
                    "type": "number",
                    "description": "How many times faster idle time passes than building. 20 if left out",
                },
                "walk_speed": {
                    "type": "number",
                    "description": "The same for walking around. 2 if left out",
                },
            }),
            &[],
        ),
        tool(
            "undo",
            "Undo",
            "Takes back your latest edit. Fails when the user changed something after it.",
        ),
        tool("redo", "Redo", "Repeats the edit you took back last."),
        tool(
            "save_project",
            "Save project",
            "Saves the project to its file, or to another one.",
        )
        .takes(
            json!({
                "path": { "type": "string", "description": "A file that ends in .stage.json" },
                "overwrite": {
                    "type": "boolean",
                    "description": "Replace another file, or one that changed on disk",
                },
            }),
            &[],
        )
        .destroys(),
        tool(
            "render_preview",
            "Render a preview",
            "Renders one frame with the export settings and shows the picture. A large world takes \
             a while. 1280 pixels wide unless you ask for another size.",
        )
        .takes(
            json!({
                "time_secs": { "type": "number", "description": "The playhead if left out" },
                "width": { "type": "integer" },
                "height": { "type": "integer" },
            }),
            &[],
        )
        .reads(),
        tool(
            "queue_list",
            "List exports",
            "Lists the exports with their state and progress.",
        )
        .reads(),
        tool(
            "queue_add",
            "Export video",
            "Adds the project as it is now to the render queue, which works through its jobs in \
             the background. Later edits do not reach the job. An existing file is never replaced: \
             the video gets another name, see output in the result. If the queue is paused, it \
             waits for queue_resume.",
        )
        .takes(
            json!({ "output_path": {
                "type": "string",
                "description": "Where to save the video. The path in the export settings if left out.",
            }}),
            &[],
        ),
        tool(
            "queue_cancel",
            "Cancel export",
            "Stops an export that waits or renders. It can be restarted from its first frame.",
        )
        .takes(job(), &["job"])
        .destroys(),
        tool(
            "queue_restart",
            "Restart export",
            "Puts an export that failed, was cancelled or was interrupted back in the queue.",
        )
        .takes(job(), &["job"]),
        tool(
            "queue_remove",
            "Remove export",
            "Removes an export that is not rendering from the list. Its video stays.",
        )
        .takes(job(), &["job"])
        .destroys(),
        tool(
            "queue_pause",
            "Pause exports",
            "Lets the current export finish and starts no other.",
        ),
        tool("queue_resume", "Resume exports", "Starts the waiting exports."),
        tool(
            "list_editors",
            "List editors",
            "Lists the open Stage editors that allow connections.",
        )
        .reads(),
        tool(
            "connect_editor",
            "Connect to an editor",
            "Works with the project of an open editor. Only needed when several are open or after \
             open_file.",
        )
        .takes(
            json!({ "pid": { "type": "integer", "description": "From list_editors" } }),
            &[],
        ),
        tool(
            "open_file",
            "Open a project file",
            "Works with a project file without the editor. Edits stay in memory until \
             save_project. Do not use it for a project that is open in the editor.",
        )
        .takes(
            json!({
                "path": { "type": "string", "description": "A .stage.json file" },
                "discard_edits": {
                    "type": "boolean",
                    "description": "Drop unsaved edits of the file that was open before",
                },
            }),
            &["path"],
        ),
    ]
}

pub fn exists(name: &str) -> bool {
    tools().iter().any(|tool| tool.name == name)
}

pub fn list() -> Vec<Value> {
    tools()
        .into_iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "title": tool.title,
                "description": tool.description,
                "inputSchema": {
                    "type": "object",
                    "properties": tool.properties,
                    "required": tool.required,
                    "additionalProperties": false,
                },
                "annotations": {
                    "readOnlyHint": tool.reads,
                    "destructiveHint": tool.destroys,
                    "openWorldHint": false,
                },
            })
        })
        .collect()
}
