"""Image decoding and shared OpenCV preprocessing."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import ImageSettings

ImageSource = str | Path | np.ndarray


def load_bgr_image(path: str | Path) -> np.ndarray:
    """Load an image through Pillow and return an 8-bit OpenCV BGR array."""
    image_path = Path(path)
    try:
        with Image.open(image_path) as source:
            rgb_image = source.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError(f"Could not read image '{image_path}': {exc}") from exc


def preprocess_image(image: np.ndarray, settings: ImageSettings) -> np.ndarray:
    """Crop, resize, and optionally grayscale a BGR or grayscale image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image must be a non-empty NumPy array.")
    if image.dtype != np.uint8:
        raise ValueError("Image must use 8-bit unsigned pixel values.")
    if image.ndim == 2:
        prepared = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        prepared = image[:, :, :3]
    else:
        raise ValueError("Image must be grayscale, BGR, or BGRA.")

    if settings.crop is not None:
        x, y, crop_width, crop_height = settings.crop
        image_height, image_width = prepared.shape[:2]
        if x + crop_width > image_width or y + crop_height > image_height:
            raise ValueError(
                f"Crop {settings.crop} exceeds image size "
                f"{image_width}x{image_height}."
            )
        prepared = prepared[y : y + crop_height, x : x + crop_width]

    if prepared.ndim == 3 and settings.grayscale:
        prepared = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)

    interpolation = (
        cv2.INTER_AREA
        if prepared.shape[1] > settings.width or prepared.shape[0] > settings.height
        else cv2.INTER_LINEAR
    )
    return cv2.resize(prepared, (settings.width, settings.height), interpolation=interpolation)


def prepare_source(source: ImageSource, settings: ImageSettings) -> np.ndarray:
    """Decode a path or preprocess an already-decoded BGR image."""
    image = load_bgr_image(source) if isinstance(source, (str, Path)) else source
    return preprocess_image(image, settings)
