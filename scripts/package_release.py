"""Package a native Stage binary for the GitHub release and in-app updater."""

import argparse
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def package(binary: Path, platform: str, arch: str, version: str, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / f"Stage-{platform}-{arch}.zip"
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        if platform == "macos":
            bundle = root / "Stage.app" / "Contents"
            executable = bundle / "MacOS" / "stage"
            executable.parent.mkdir(parents=True)
            (bundle / "Info.plist").write_bytes(plistlib.dumps({
                "CFBundleName": "Stage",
                "CFBundleDisplayName": "Stage",
                "CFBundleIdentifier": "com.germancgartist.stage",
                "CFBundleExecutable": "stage",
                "CFBundlePackageType": "APPL",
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
            # Sign the Mach-O ad hoc on its native runner. The bundle stays portable.
            subprocess.run(["codesign", "--force", "--sign", "-", executable], check=True)
            subprocess.run(["codesign", "--verify", executable], check=True)
        shutil.copy2(ROOT / "LICENSE", root / "LICENSE")
        shutil.copy2(ROOT / "README.md", root / "README.md")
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
    args = parser.parse_args()
    print(package(args.binary, args.platform, args.arch, args.version, args.output))


if __name__ == "__main__":
    main()
