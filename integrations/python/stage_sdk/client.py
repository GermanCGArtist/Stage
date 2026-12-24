"""Talks to the ``stage-mcp`` program over its standard input and output."""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

PathLike = Union[str, "os.PathLike[str]"]

#: Names the ``stage-mcp`` program when it is not on the PATH.
PROGRAM_ENV = "STAGE_MCP"


class StageError(Exception):
    """A request failed. ``code`` says why and ``data`` may hold details."""

    def __init__(self, code: str, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class ConflictError(StageError):
    """Somebody else changed the same part. Their change was kept and nothing was done."""


class ProjectChangedError(StageError):
    """The editor shows another project now. ``info()`` continues with that one."""


class NotConnectedError(StageError):
    """No editor allows connections, or it was closed."""


_ERRORS = {
    "conflict": ConflictError,
    "project_changed": ProjectChangedError,
    "not_connected": NotConnectedError,
}


def _program(program: Optional[PathLike]) -> str:
    chosen = program or os.environ.get(PROGRAM_ENV) or shutil.which("stage-mcp")
    if not chosen:
        raise StageError(
            "not_connected",
            f"stage-mcp was not found. Add its folder to PATH or set {PROGRAM_ENV}.",
        )
    return os.fspath(chosen)


class Preview:
    """A rendered frame."""

    def __init__(self, result: Dict[str, Any]) -> None:
        self.png: bytes = base64.b64decode(result["png_base64"])
        self.width: int = result["width"]
        self.height: int = result["height"]
        self.time_secs: float = result["time_secs"]
        #: What rendered it. Differs from ``export_renderer`` when that is not available here.
        self.renderer: str = result["renderer"]
        self.export_renderer: str = result["export_renderer"]
        self.revision: int = result["revision"]

    def save(self, path: PathLike) -> Path:
        path = Path(path)
        path.write_bytes(self.png)
        return path


class Edit:
    """Collects commands. They are applied together when the ``with`` block ends.

    An exception inside the block drops them. Afterwards ``result`` holds the answer, with the
    ids of new items in ``result["results"]``.
    """

    def __init__(self, stage: "Stage", label: str, base_revision: Optional[int]) -> None:
        self._stage = stage
        self._label = label
        self._base_revision = base_revision
        self.commands: List[Dict[str, Any]] = []
        self.result: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "Edit":
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        if kind is None and self.commands:
            self.result = self._stage.apply(self.commands, self._label, self._base_revision)

    def add(self, type: str, **values: Any) -> "Edit":
        """Adds any command by its name. Values that are None are left out."""
        command = {name: value for name, value in values.items() if value is not None}
        self.commands.append({"type": type, **command})
        return self

    def rename_project(self, name: str) -> "Edit":
        return self.add("rename_project", name=name)

    def add_camera(
        self,
        name: Optional[str],
        keyframes: Sequence[Dict[str, Any]],
        interpolation: Optional[str] = None,
    ) -> "Edit":
        """Each keyframe has a time_secs and takes the values of :meth:`set_keyframe`.

        ``interpolation`` is Linear, CatmullRom or CubicBezier.
        """
        return self.add(
            "add_camera", name=name, keyframes=list(keyframes), interpolation=interpolation
        )

    def update_camera(self, camera: str, **values: Any) -> "Edit":
        """Takes name, visible, locked, interpolation and color_slot."""
        return self.add("update_camera", camera=camera, **values)

    def remove_camera(self, camera: str) -> "Edit":
        return self.add("remove_camera", camera=camera)

    def set_keyframe(self, camera: str, time_secs: float, **values: Any) -> "Edit":
        """Adds a keyframe or changes the one at this time.

        Takes position, yaw_deg, pitch_deg, roll_deg, fov_deg, focal_length_mm, focus_distance,
        aperture_fstop and easing. Values that are left out follow the camera's path.
        """
        return self.add("set_keyframe", camera=camera, time_secs=time_secs, **values)

    def update_keyframe(self, camera: str, key: str, **values: Any) -> "Edit":
        return self.add("update_keyframe", camera=camera, key=key, **values)

    def move_keyframe(self, camera: str, key: str, time_secs: float) -> "Edit":
        return self.add("move_keyframe", camera=camera, key=key, time_secs=time_secs)

    def remove_keyframe(self, camera: str, key: str) -> "Edit":
        return self.add("remove_keyframe", camera=camera, key=key)

    def cut_to_camera(self, camera: str, time_secs: float) -> "Edit":
        return self.add("cut_to_camera", camera=camera, time_secs=time_secs)

    def set_timeline(
        self, duration_secs: Optional[float] = None, fps: Optional[int] = None
    ) -> "Edit":
        """Keyframes, cuts and cues move along in proportion to the length."""
        return self.add("set_timeline", duration_secs=duration_secs, fps=fps)

    def set_sky_cue(self, time_secs: float, time_of_day: float, **values: Any) -> "Edit":
        """Takes rain, label and preset."""
        return self.add("set_sky_cue", time_secs=time_secs, time_of_day=time_of_day, **values)

    def add_title(self, text: str, start_secs: float, **values: Any) -> "Edit":
        """Shows text over the picture, for four seconds unless there is an end_secs.

        Takes end_secs, x, y, size, color, font, font_file, fade_secs and shadow. x, y and size are
        shares of the picture.
        """
        values = {"text": text, "start_secs": start_secs, **values}
        return self.add("add_title", values=values)

    def update_title(self, title: str, **values: Any) -> "Edit":
        return self.add("update_title", title=title, values=values)

    def remove_title(self, title: str) -> "Edit":
        return self.add("remove_title", title=title)

    def update_settings(self, section: str, **values: Any) -> "Edit":
        """Changes values of export, look, world, preview or visibility."""
        return self.add("update_settings", section=section, values=values)


class Stage:
    """A connection to a project. Use :func:`connect` or :func:`open_project` to make one."""

    def __init__(self, arguments: Sequence[str], program: Optional[PathLike] = None) -> None:
        # Without a window of its own when the script has none.
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(
            [_program(program), "--rpc", *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=flags,
        )
        self._lock = threading.Lock()
        self._next_id = 1
        self._messages: List[str] = []
        self._reader = threading.Thread(target=self._read_messages, daemon=True)
        self._reader.start()

    def _read_messages(self) -> None:
        assert self._process.stderr is not None
        for line in self._process.stderr:
            self._messages.append(line.rstrip())
            del self._messages[:-50]

    def __enter__(self) -> "Stage":
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        self.close()

    def close(self) -> None:
        """Ends the connection. Exports of a project without the editor stop, too."""
        if self._process.stdin and not self._process.stdin.closed:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._reader.join(timeout=5)
        for stream in (self._process.stdout, self._process.stderr):
            if stream:
                stream.close()

    def call(self, method: str, **params: Any) -> Any:
        """Sends any request. The methods have the same names as the MCP tools."""
        params = {name: value for name, value in params.items() if value is not None}
        with self._lock:
            request = {"id": self._next_id, "method": method, "params": params}
            self._next_id += 1
            assert self._process.stdin is not None and self._process.stdout is not None
            try:
                self._process.stdin.write(json.dumps(request) + "\n")
                self._process.stdin.flush()
                line = self._process.stdout.readline()
            except (OSError, ValueError):
                line = ""
        if not line:
            self._reader.join(timeout=2)
            reason = "\n".join(self._messages) or "stage-mcp ended"
            raise NotConnectedError("not_connected", reason)
        answer = json.loads(line)
        if "error" in answer:
            error = answer["error"]
            kind = _ERRORS.get(error["code"], StageError)
            raise kind(error["code"], error["message"], error.get("data"))
        return answer["result"]

    # Project

    def info(self) -> Dict[str, Any]:
        """Cameras, cuts, length, settings and undo steps. Edits are checked against this state."""
        return self.call("project_info")

    def project(self, *parts: str) -> Dict[str, Any]:
        """The data of the project file, or only the named parts such as ``"export"``."""
        return self.call("get_project", parts=list(parts))["project"]

    def edit(self, label: str = "", base_revision: Optional[int] = None) -> Edit:
        """Starts a group of commands that becomes one undo step."""
        return Edit(self, label, base_revision)

    def apply(
        self,
        commands: Sequence[Dict[str, Any]],
        label: str = "",
        base_revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.call(
            "edit_project", commands=list(commands), label=label, base_revision=base_revision
        )

    def undo(self) -> Dict[str, Any]:
        """Takes back the latest edit of this connection."""
        return self.call("undo")

    def redo(self) -> Dict[str, Any]:
        return self.call("redo")

    def save(self, path: Optional[PathLike] = None, overwrite: bool = False) -> Path:
        target = None if path is None else os.path.abspath(path)
        return Path(self.call("save_project", path=target, overwrite=overwrite)["file"])

    def preview(
        self,
        time_secs: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Preview:
        """Renders one frame with the export settings, 1280 pixels wide by default."""
        return Preview(
            self.call("render_preview", time_secs=time_secs, width=width, height=height)
        )

    # Render queue

    def jobs(self) -> List[Dict[str, Any]]:
        return self.call("queue_list")["jobs"]

    def job(self, job: int) -> Dict[str, Any]:
        for entry in self.jobs():
            if entry["id"] == job:
                return entry
        raise StageError("not_found", f"there is no render job {job}")

    def queue_export(self, output_path: Optional[PathLike] = None) -> int:
        """Adds the project as it is now to the render queue and returns the id of the job."""
        target = None if output_path is None else os.path.abspath(output_path)
        return self.call("queue_add", output_path=target)["job"]["id"]

    def cancel(self, job: int) -> None:
        self.call("queue_cancel", job=job)

    def restart(self, job: int) -> None:
        self.call("queue_restart", job=job)

    def remove(self, job: int) -> None:
        self.call("queue_remove", job=job)

    def pause_queue(self) -> None:
        self.call("queue_pause")

    def resume_queue(self) -> None:
        self.call("queue_resume")

    def wait(
        self,
        job: int,
        timeout: Optional[float] = None,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Waits until a job is over and returns it. Raises when it did not complete.

        ``progress`` is called with the job about twice a second.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            queue = self.call("queue_list")
            entry = next((entry for entry in queue["jobs"] if entry["id"] == job), None)
            if entry is None:
                raise StageError("not_found", f"render job {job} was removed")
            if progress:
                progress(entry)
            if entry["state"] == "completed":
                return entry
            if entry["state"] == "pending" and queue["paused"]:
                raise StageError("busy", "the render queue is paused, call resume_queue()", entry)
            if entry["state"] not in ("pending", "running"):
                message = entry.get("message") or f"the job was {entry['state']}"
                raise StageError("failed", message, entry)
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"render job {job} is still {entry['state']}")
            time.sleep(0.5)


def _started(stage: Stage) -> Stage:
    try:
        stage.info()
    except BaseException:
        stage.close()
        raise
    return stage


def connect(editor: Optional[int] = None, program: Optional[PathLike] = None) -> Stage:
    """Works with the project in the open editor, including edits that are not saved.

    ``editor`` is a pid from :func:`list_editors` and only needed when several are open.
    """
    arguments = [] if editor is None else ["--editor", str(editor)]
    return _started(Stage(arguments, program))


def open_project(path: PathLike, program: Optional[PathLike] = None) -> Stage:
    """Works with a project file without the editor. Nothing is written before ``save()``."""
    return _started(Stage(["--project", os.path.abspath(path)], program))


def list_editors(program: Optional[PathLike] = None) -> List[Dict[str, Any]]:
    """The open editors that allow connections."""
    with Stage([], program) as stage:
        return stage.call("list_editors")["editors"]
