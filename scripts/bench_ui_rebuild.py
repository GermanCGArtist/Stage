"""Time warm incremental builds of stage-gui after small visible UI edits.

    python scripts/bench_ui_rebuild.py FILE LABEL [--runs 3] [--json OUT]

LABEL must occur exactly once in FILE. Each run toggles one letter of it, so the
compiler cannot reuse the last result. FILE is always restored byte for byte.
"""

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", type=pathlib.Path)
parser.add_argument("label")
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--json", type=pathlib.Path)
parser.add_argument("--features", default="")
args = parser.parse_args()

command = ["cargo", "build", "--locked", "-p", "stage-gui"]
if args.features:
    command += ["--features", args.features]


def build():
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise SystemExit(result.stderr)
    return elapsed, re.findall(r"Compiling (\S+)", result.stderr)


original = args.file.read_bytes()
label = args.label.encode()
if original.count(label) != 1:
    raise SystemExit(f"{args.label!r} must occur exactly once in {args.file}")
edited = original.replace(label, label + b".")

build()  # Warm the cache.
runs = []
try:
    for index in range(args.runs):
        args.file.write_bytes(edited if index % 2 == 0 else original)
        seconds, crates = build()
        runs.append({"seconds": round(seconds, 2), "crates": crates})
        print(f"run {index + 1}: {seconds:.2f}s  rebuilt {', '.join(crates)}", flush=True)
finally:
    args.file.write_bytes(original)
build()  # Leave the cache matching the restored source.

report = {
    "command": " ".join(command),
    "file": args.file.as_posix(),
    "median_seconds": round(statistics.median(r["seconds"] for r in runs), 2),
    "runs": runs,
}
print(f"median: {report['median_seconds']:.2f}s")
if args.json:
    args.json.write_text(json.dumps(report, indent=2))
