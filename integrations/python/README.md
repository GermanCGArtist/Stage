# Control Stage from agents and Python

Agents and scripts can inspect a Stage project, edit cameras, the timeline and settings, render preview pictures, and add exports to the render queue. They work in two ways:

- **With the open editor.** Changes appear right away and include work that is not saved yet. Each edit is one step in Stage's undo history.
- **Without the editor.** They open a `.stage.json` file. Nothing is written until the project is saved.

Both use the `stage-mcp` program. Build it once from the Stage checkout:

```powershell
cargo build --locked --release -p stage-automation
```

Add `--features optix-cuda` to use the OptiX path tracer for previews and exports without the editor.

## Allow connections to the editor

Open **Preferences** in Stage and turn on **Let agents and scripts connect**. It is off by default. To allow it for one run only, start Stage with `--automation`.

Stage accepts programs on this computer that can read your user profile. It does not listen on the network. A program that connected keeps working with the project it started with. If you open another one, it is told so and has to ask for the new project first.

## Claude Code

```powershell
claude mcp add stage -- "C:\path\to\Stage\target\release\stage-mcp.exe"
```

To work on a file without the editor, add `--project "D:\Videos\copy.stage.json"` at the end. Other MCP clients use the same program and arguments over standard input and output.

Ask for something like "Raise the camera at 4 seconds by 10 blocks, show me the frame and export it as take2.mp4".

## Python

Python 3.9 or newer is enough. There are no other dependencies.

```powershell
pip install ./integrations/python
```

```powershell
$env:STAGE_MCP = "C:\path\to\Stage\target\release\stage-mcp.exe"
```

```python
import stage_sdk

with stage_sdk.connect() as stage:                       # the open editor
    info = stage.info()
    camera = info["cameras"][0]["name"]
    with stage.edit("raise camera") as edit:             # one undo step
        edit.set_keyframe(camera, 4.0, position=(10, 90, -20), pitch_deg=-25)
        edit.update_settings("export", fps=30)
    stage.preview(time_secs=4.0).save("frame.png")
    job = stage.queue_export("take2.mp4")
    print(stage.wait(job)["output"])
```

Use `stage_sdk.open_project("copy.stage.json")` instead of `connect()` to work without the editor, and `stage.save()` to keep the edits. [examples/flyover.py](examples/flyover.py) is a complete script for both.

`Edit.add("name", ...)` sends any command, also those without a method of their own. The tool description of `edit_project` lists them all with examples.

## What to know

- **Your work wins.** An edit fails with a conflict when you changed the same part after the client last read the project. Nothing is changed in that case. In Python that is a `ConflictError`. `stage.info()` reads the project again.
- **Undo** of a client takes back only its own latest edit.
- **Existing videos are never replaced.** The new one gets a number. The job's `output` has the name.
- **Previews** use the export settings, so they look like the video. In projects with many clips, terrain comes from up to 12 earlier clips, so distant parts can differ slightly and a picture can take a while. They are 1280 pixels wide unless you ask for another size.
- **Exports without the editor** run inside `stage-mcp`. They stop when the script or agent ends and can be restarted from the first frame. Use `stage.wait(job)`. Exports added to the editor continue there.
- **Do not edit a file on both sides.** Saving fails when the file changed since it was opened, unless you set `overwrite`.

Run the tests with a built `stage-mcp`:

```powershell
python -m unittest discover integrations/python/tests
```
