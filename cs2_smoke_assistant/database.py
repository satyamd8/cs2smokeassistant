"""Discovery and preprocessing of the local reference image database."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ImageSettings
from .images import load_bgr_image, preprocess_image

LOGGER = logging.getLogger(__name__)
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ReferenceImage:
    """A preprocessed reference screenshot and its map/spawn identity."""

    map_name: str
    spawn_id: str
    path: Path
    image: np.ndarray


def load_reference_database(
    root: str | Path,
    image_settings: ImageSettings,
) -> list[ReferenceImage]:
    """Load images from ``<root>/<map>/<spawn>/<image>``.

    A missing or empty reference root is valid. Invalid images are skipped with
    a warning so one damaged reference does not prevent other comparisons.
    """
    reference_root = Path(root)
    if not reference_root.is_dir():
        return []

    references: list[ReferenceImage] = []
    for map_directory in sorted(path for path in reference_root.iterdir() if path.is_dir()):
        for spawn_directory in sorted(
            path for path in map_directory.iterdir() if path.is_dir()
        ):
            for image_path in sorted(spawn_directory.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                try:
                    image = preprocess_image(load_bgr_image(image_path), image_settings)
                except (OSError, ValueError) as exc:
                    LOGGER.warning("Skipping reference image %s: %s", image_path, exc)
                    continue
                references.append(
                    ReferenceImage(
                        map_name=map_directory.name,
                        spawn_id=spawn_directory.name,
                        path=image_path,
                        image=image,
                    )
                )
    return references
