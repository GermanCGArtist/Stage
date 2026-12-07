"""Package a native Stage binary for the GitHub release and in-app updater."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def package(binary: Path, platform: str, arch: str, version: str, output: Path,
            ffmpeg_bundle: Path | None) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / f"Stage-{platform}-{arch}.zip"
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        if platform == "macos":
            bundle = root / "Stage.app" / "Contents"
            executable = bundle / "MacOS" / "stage"
            executable.parent.mkdir(parents=True)
            resources = bundle / "Resources"
            resources.mkdir()
            shutil.copy2(ROOT / "crates/stage-gui/assets/AppIcon.icns", resources / "AppIcon.icns")
            (bundle / "Info.plist").write_bytes(plistlib.dumps({
                "CFBundleName": "Stage",
                "CFBundleDisplayName": "Stage",
                "CFBundleIdentifier": "com.germancgartist.stage",
                "CFBundleExecutable": "stage",
                "CFBundlePackageType": "APPL",
                "CFBundleIconFile": "AppIcon.icns",
                "CFBundleShortVersionString": version,
                "CFBundleVersion": version,
                "LSMinimumSystemVersion": "11.0",
                "NSHighResolutionCapable": True,
            }))
        else:
            executable = root / ("stage.exe" if platform == "windows" else "stage")
        shutil.copy2(binary, executable)
        if platform != "windows":
            os.chmod(executable, 0o755)
        if platform == "macos":
            # Sign the binary independently so the existing in-app updater can replace it.
            subprocess.run(["codesign", "--force", "--sign", "-", executable], check=True)
            subprocess.run(["codesign", "--verify", executable], check=True)
        shutil.copy2(ROOT / "LICENSE", root / "LICENSE")
        shutil.copy2(ROOT / "README.md", root / "README.md")
        if ffmpeg_bundle is not None:
            notices = root / "ThirdParty" / "FFmpeg"
            (notices / "sources").mkdir(parents=True)
            for name in ("COPYING.GPLv2", "build-info.txt"):
                shutil.copy2(ffmpeg_bundle / name, notices / name)
            manifest = ROOT / "scripts" / "ffmpeg-sources.txt"
            shutil.copy2(manifest, notices / manifest.name)
            shutil.copy2(ROOT / "scripts" / "build_ffmpeg.sh", notices / "build_ffmpeg.sh")
            for line in manifest.read_text(encoding="utf-8").splitlines():
                _, name, _ = line.split()
                shutil.copy2(ffmpeg_bundle / "sources" / name, notices / "sources" / name)
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for entry in sorted(root.rglob("*")):
                if entry.is_file():
                    archive.write(entry, entry.relative_to(root).as_posix())
    return archive_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--platform", choices=("windows", "linux", "macos"), required=True)
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg-bundle", type=Path)
    args = parser.parse_args()
    print(package(args.binary, args.platform, args.arch, args.version, args.output, args.ffmpeg_bundle))


if __name__ == "__main__":
    main()
