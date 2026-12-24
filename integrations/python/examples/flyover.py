"""Adds a camera flight, saves a picture of it and exports the video.

    python flyover.py                        # the project in the open editor
    python flyover.py copy.stage.json        # a project file, without the editor
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stage_sdk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", nargs="?", help="a .stage.json file")
    parser.add_argument("--output", default="flyover.mp4")
    parser.add_argument("--picture", default="flyover.png")
    options = parser.parse_args()

    if options.project:
        stage = stage_sdk.open_project(options.project)
    else:
        stage = stage_sdk.connect()
    with stage:
        info = stage.info()
        print(f"{info['name']}: {len(info['cameras'])} cameras, {info['duration_secs']:.0f} s")

        # Fly over the place the first camera starts at.
        first = stage.project("camera_tracks")["camera_tracks"][0]["keyframes"][0]
        x, y, z = first["position"]
        end = min(4.0, info["duration_secs"])
        with stage.edit("add flyover") as edit:
            edit.add_camera(
                "Flyover",
                interpolation="CatmullRom",
                keyframes=[
                    {"time_secs": 0, "position": [x, y, z], "yaw_deg": first["yaw_deg"],
                     "pitch_deg": first["pitch_deg"]},
                    {"time_secs": end, "position": [x, y + 20, z], "yaw_deg": first["yaw_deg"],
                     "pitch_deg": first["pitch_deg"] - 15},
                ],
            )
            edit.cut_to_camera("Flyover", 0)
        print("Added", edit.result["results"][0]["camera"])

        picture = stage.preview(time_secs=end / 2)
        print("Saved", picture.save(options.picture), f"({picture.renderer})")

        job = stage.queue_export(options.output)
        done = stage.wait(
            job,
            progress=lambda job: print(
                f"\r{job['state']} {job['progress']['frame']}/{job['total_frames']}", end=""
            ),
        )
        print("\nExported", done["output"])


if __name__ == "__main__":
    main()
