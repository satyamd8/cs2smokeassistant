"""Import top-level Mirage lineup images named <spawn number>-<name>.<ext>."""

from pathlib import Path
import re
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_DIRECTORY = PROJECT_ROOT / "database" / "lineups" / "mirage"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
IMAGE_NAME_PATTERN = re.compile(r"(?P<spawn>\d+)-(?P<name>.+)")


def main() -> int:
    images = sorted(
        (
            path
            for path in IMAGE_DIRECTORY.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    if not images:
        raise SystemExit(f"No lineup images found in {IMAGE_DIRECTORY}")

    imports: list[tuple[Path, str, str]] = []
    for image in images:
        match = IMAGE_NAME_PATTERN.fullmatch(image.stem)
        if match is None:
            raise SystemExit(
                f"Expected an image name like '<spawn number>-<name>.<ext>': {image.name}"
            )
        spawn = f"t_spawn_{int(match['spawn'])}"
        name = match["name"].replace("_", " ").replace("-", " ").title()
        if not name:
            raise SystemExit(f"Lineup name is empty in {image.name}")
        imports.append((image, spawn, name))

    for image, spawn, name in imports:
        command = [
            sys.executable,
            "-m",
            "cs2_smoke_assistant",
            "--import-lineup",
            "--map",
            "mirage",
            "--spawn",
            spawn,
            "--name",
            name,
            "--image",
            str(image),
        ]
        print(f"Running: {subprocess.list2cmdline(command)}", flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
