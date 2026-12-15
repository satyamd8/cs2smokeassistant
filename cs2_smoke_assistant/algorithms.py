"""Independent pHash and ORB screenshot comparison algorithms."""

from dataclasses import dataclass
from typing import Protocol

import cv2
import imagehash
import numpy as np
from PIL import Image


class Recognizer(Protocol):
    """Comparison strategy interface used by spawn ranking."""

    name: str
    higher_is_better: bool

    def compare(self, query: np.ndarray, reference: np.ndarray) -> float:
        """Return a comparable score for a query/reference image pair."""


@dataclass(frozen=True)
class PHashRecognizer:
    """Perceptual-hash recognizer; lower Hamming distances are better."""

    name: str = "phash"
    higher_is_better: bool = False

    def compare(self, query: np.ndarray, reference: np.ndarray) -> float:
        query_hash = imagehash.phash(_to_pil_image(query))
        reference_hash = imagehash.phash(_to_pil_image(reference))
        return float(query_hash - reference_hash)


@dataclass(frozen=True)
class OrbRecognizer:
    """ORB feature recognizer with ratio filtering and normalized match score."""

    name: str = "orb"
    higher_is_better: bool = True
    ratio_threshold: float = 0.75
    max_features: int = 1200
    minimum_matches: int = 4

    def __post_init__(self) -> None:
        if not 0.0 < self.ratio_threshold < 1.0:
            raise ValueError("ORB ratio threshold must be between 0 and 1.")
        if self.max_features <= 0 or self.minimum_matches <= 0:
            raise ValueError("ORB feature and match counts must be positive.")

    def compare(self, query: np.ndarray, reference: np.ndarray) -> float:
        detector = cv2.ORB_create(nfeatures=self.max_features)
        query_keypoints, query_descriptors = detector.detectAndCompute(
            _to_grayscale(query), None
        )
        reference_keypoints, reference_descriptors = detector.detectAndCompute(
            _to_grayscale(reference), None
        )
        if (
            query_descriptors is None
            or reference_descriptors is None
            or len(query_descriptors) < 2
            or len(reference_descriptors) < 2
        ):
            return 0.0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        pairs = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
        ratio_matches = [
            pair[0]
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < self.ratio_threshold * pair[1].distance
        ]

        unique_matches = []
        seen_query: set[int] = set()
        seen_reference: set[int] = set()
        for match in sorted(ratio_matches, key=lambda item: item.distance):
            if match.queryIdx in seen_query or match.trainIdx in seen_reference:
                continue
            unique_matches.append(match)
            seen_query.add(match.queryIdx)
            seen_reference.add(match.trainIdx)

        if len(unique_matches) < self.minimum_matches:
            return 0.0
        denominator = min(len(query_keypoints), len(reference_keypoints))
        return len(unique_matches) / denominator if denominator else 0.0


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)


def _to_pil_image(image: np.ndarray) -> Image.Image:
    if image.ndim == 2:
        return Image.fromarray(image)
    rgb_image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_image)
