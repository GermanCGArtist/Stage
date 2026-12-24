"""python -m unittest discover integrations/python/tests

Needs a built stage-mcp, found through STAGE_MCP or target/debug.
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "integrations" / "python"))

import stage_sdk

PROGRAM = Path(
    os.environ.get("STAGE_MCP")
    or ROOT / "target" / "debug" / ("stage-mcp.exe" if os.name == "nt" else "stage-mcp")
)
PROJECT = Path(__file__).with_name("demo.stage.json")


@unittest.skipUnless(PROGRAM.exists(), "stage-mcp is not built")
class HeadlessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        previous = os.environ.get("STAGE_CONFIG_DIR")
        os.environ["STAGE_CONFIG_DIR"] = str(self.folder / "config")
        self.addCleanup(
            lambda: os.environ.pop("STAGE_CONFIG_DIR")
            if previous is None
            else os.environ.__setitem__("STAGE_CONFIG_DIR", previous)
        )
        self.file = self.folder / "Größe.stage.json"
        shutil.copy(PROJECT, self.file)

    def open(self) -> stage_sdk.Stage:
        return stage_sdk.open_project(self.file, program=PROGRAM)

    def test_titles(self) -> None:
        with self.open() as stage:
            with stage.edit("title") as edit:
                edit.add_title("Day 1", 2, y=0.8)
            title = edit.result["results"][0]["title"]
            with stage.edit("other text") as edit:
                edit.update_title(title, text="Day 2")
            shown = stage.info()["titles"]
            self.assertEqual([(t["text"], t["end_secs"]) for t in shown], [("Day 2", 6.0)])
            with stage.edit("no title") as edit:
                edit.remove_title(title)
            self.assertEqual(stage.info()["titles"], [])

    def test_an_edit_is_one_undo_step_and_is_saved_on_request(self) -> None:
        with self.open() as stage:
            count = len(stage.info()["cameras"])
            with stage.edit("two cameras") as edit:
                edit.add_camera("Ä", [{"time_secs": 0, "position": [1, 2, 3]}])
                edit.add_camera("B", [{"time_secs": 1, "position": [4, 5, 6]}])
            self.assertEqual(len(edit.result["results"]), 2)
            self.assertEqual(len(stage.info()["cameras"]), count + 2)
            self.assertEqual(stage.undo()["label"], "two cameras")
            self.assertEqual(len(stage.info()["cameras"]), count)
            stage.redo()
            self.assertEqual(stage.save(), self.file)
        with self.open() as stage:
            self.assertIn("Ä", [camera["name"] for camera in stage.info()["cameras"]])

    def test_an_exception_drops_the_edit(self) -> None:
        with self.open() as stage:
            with self.assertRaises(ZeroDivisionError):
                with stage.edit() as edit:
                    edit.rename_project("No")
                    1 / 0
            self.assertNotEqual(stage.info()["name"], "No")

    def test_failures_become_exceptions(self) -> None:
        with self.open() as stage:
            with self.assertRaises(stage_sdk.StageError) as caught:
                stage.apply([{"type": "remove_camera", "camera": "nobody"}])
            self.assertEqual(caught.exception.code, "invalid_edit")
            copy = self.folder / "copy.stage.json"
            shutil.copy(PROJECT, copy)
            with self.assertRaises(stage_sdk.ConflictError):
                stage.save(copy)
        with self.assertRaises(stage_sdk.NotConnectedError) as missing:
            stage_sdk.open_project(self.folder / "none.stage.json", program=PROGRAM)
        self.assertIn("none.stage.json", str(missing.exception))
        with self.assertRaises(stage_sdk.NotConnectedError):
            stage_sdk.connect(program=PROGRAM)
        self.assertEqual(stage_sdk.list_editors(program=PROGRAM), [])


if __name__ == "__main__":
    unittest.main()
