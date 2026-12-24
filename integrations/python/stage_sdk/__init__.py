"""Edit Stage projects, capture previews and queue exports.

    import stage_sdk

    with stage_sdk.connect() as stage:                  # the open editor
        with stage.edit("raise camera") as edit:        # one undo step
            edit.set_keyframe("CAM-01 ORBIT", 4.0, position=(10, 90, -20))
        stage.preview(time_secs=4.0).save("frame.png")

    with stage_sdk.open_project("a.stage.json") as stage:   # without the editor
        job = stage.queue_export("a.mp4")
        stage.wait(job)

The work is done by the ``stage-mcp`` program that comes with Stage.
"""

from .client import (
    ConflictError,
    Edit,
    NotConnectedError,
    Preview,
    ProjectChangedError,
    Stage,
    StageError,
    connect,
    list_editors,
    open_project,
)

__all__ = [
    "ConflictError",
    "Edit",
    "NotConnectedError",
    "Preview",
    "ProjectChangedError",
    "Stage",
    "StageError",
    "connect",
    "list_editors",
    "open_project",
]
