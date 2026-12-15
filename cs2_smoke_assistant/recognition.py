"""Spawn-level ranking and confidence handling."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Sequence

from .algorithms import Recognizer
from .config import ImageSettings, RecognitionSettings
from .database import ReferenceImage
from .images import ImageSource, prepare_source


@dataclass(frozen=True)
class SpawnCandidate:
    """Aggregated score and strongest individual reference for one spawn."""

    map_name: str
    spawn_id: str
    score: float
    best_reference: Path
    best_reference_score: float
    reference_count: int
    passes_threshold: bool


@dataclass(frozen=True)
class RecognitionResult:
    """Recognition outcome; map/spawn are unset when the result is unknown."""

    algorithm: str
    map_name: str | None
    spawn_id: str | None
    best_reference: Path | None
    score: float | None
    confident: bool
    ambiguous: bool
    score_margin: float | None
    candidates: tuple[SpawnCandidate, ...]


def identify_spawn(
    screenshot: ImageSource,
    references: Sequence[ReferenceImage],
    recognizer: Recognizer,
    image_settings: ImageSettings | None = None,
    recognition_settings: RecognitionSettings | None = None,
) -> RecognitionResult:
    """Identify a screenshot's spawn using one comparison strategy.

    Reference images must already be preprocessed with matching image settings.
    A result is unknown if the best spawn fails its threshold or is too close
    to the runner-up according to the configured algorithm-specific margin.
    """
    image_settings = image_settings or ImageSettings()
    recognition_settings = recognition_settings or RecognitionSettings()
    query = prepare_source(screenshot, image_settings)
    if not references:
        return RecognitionResult(
            algorithm=recognizer.name,
            map_name=None,
            spawn_id=None,
            best_reference=None,
            score=None,
            confident=False,
            ambiguous=False,
            score_margin=None,
            candidates=(),
        )

    grouped: dict[tuple[str, str], list[tuple[ReferenceImage, float]]] = defaultdict(list)
    for reference in references:
        grouped[(reference.map_name, reference.spawn_id)].append(
            (reference, recognizer.compare(query, reference.image))
        )

    threshold = _threshold_for(recognizer, recognition_settings)
    candidates = []
    for (map_name, spawn_id), comparisons in grouped.items():
        scores = [score for _, score in comparisons]
        if recognizer.higher_is_better:
            best_reference, best_score = max(comparisons, key=lambda item: item[1])
        else:
            best_reference, best_score = min(comparisons, key=lambda item: item[1])
        aggregate_score = float(median(scores))
        candidates.append(
            SpawnCandidate(
                map_name=map_name,
                spawn_id=spawn_id,
                score=aggregate_score,
                best_reference=best_reference.path,
                best_reference_score=best_score,
                reference_count=len(comparisons),
                passes_threshold=_passes_threshold(recognizer, aggregate_score, threshold),
            )
        )

    candidates.sort(
        key=lambda candidate: (
            -candidate.score if recognizer.higher_is_better else candidate.score,
            candidate.map_name,
            candidate.spawn_id,
        )
    )
    best_candidate = candidates[0]
    score_margin = None
    if len(candidates) > 1:
        runner_up_score = candidates[1].score
        score_margin = (
            best_candidate.score - runner_up_score
            if recognizer.higher_is_better
            else runner_up_score - best_candidate.score
        )
    minimum_margin = _minimum_margin_for(recognizer, recognition_settings)
    ambiguous = (
        best_candidate.passes_threshold
        and score_margin is not None
        and score_margin < minimum_margin
    )
    confident = best_candidate.passes_threshold and not ambiguous
    return RecognitionResult(
        algorithm=recognizer.name,
        map_name=best_candidate.map_name if confident else None,
        spawn_id=best_candidate.spawn_id if confident else None,
        best_reference=best_candidate.best_reference,
        score=best_candidate.score,
        confident=confident,
        ambiguous=ambiguous,
        score_margin=score_margin,
        candidates=tuple(candidates),
    )


def _threshold_for(recognizer: Recognizer, settings: RecognitionSettings) -> float:
    if recognizer.name == "phash":
        return float(settings.phash_max_distance)
    if recognizer.name == "orb":
        return settings.orb_min_score
    raise ValueError(f"No confidence threshold is configured for '{recognizer.name}'.")


def _passes_threshold(recognizer: Recognizer, score: float, threshold: float) -> bool:
    return score >= threshold if recognizer.higher_is_better else score <= threshold


def _minimum_margin_for(recognizer: Recognizer, settings: RecognitionSettings) -> float:
    if recognizer.name == "phash":
        return settings.phash_min_margin
    if recognizer.name == "orb":
        return settings.orb_min_margin
    raise ValueError(f"No confidence margin is configured for '{recognizer.name}'.")
