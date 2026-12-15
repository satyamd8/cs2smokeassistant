"""Local screenshot-based CS2 spawn recognition."""

from .config import ImageSettings, RecognitionSettings
from .recognition import RecognitionResult, identify_spawn

__all__ = [
    "ImageSettings",
    "RecognitionResult",
    "RecognitionSettings",
    "identify_spawn",
]
