"""Configuration models for image preprocessing and recognition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageSettings:
    """Image operations shared by reference images and query screenshots.

    Crop coordinates are ``(x, y, width, height)`` pixels in the original
    image. Resizing is performed after cropping.
    """

    width: int = 640
    height: int = 360
    grayscale: bool = False
    crop: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Resize width and height must be positive.")
        if self.crop is not None:
            if len(self.crop) != 4:
                raise ValueError("Crop must contain exactly four values.")
            x, y, crop_width, crop_height = self.crop
            if x < 0 or y < 0 or crop_width <= 0 or crop_height <= 0:
                raise ValueError("Crop must have non-negative origin and positive size.")


@dataclass(frozen=True)
class RecognitionSettings:
    """Acceptance thresholds and ambiguity margins for both algorithms."""

    phash_max_distance: int = 12
    phash_min_margin: float = 2.0
    orb_min_score: float = 0.05
    orb_min_margin: float = 0.02

    def __post_init__(self) -> None:
        if not 0 <= self.phash_max_distance <= 64:
            raise ValueError("pHash maximum distance must be between 0 and 64.")
        if not 0.0 <= self.phash_min_margin <= 64.0:
            raise ValueError("pHash minimum margin must be between 0 and 64.")
        if not 0.0 <= self.orb_min_score <= 1.0:
            raise ValueError("ORB minimum score must be between 0 and 1.")
        if not 0.0 <= self.orb_min_margin <= 1.0:
            raise ValueError("ORB minimum margin must be between 0 and 1.")
