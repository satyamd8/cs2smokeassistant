"""Command-line interface for testing screenshot recognition."""

from __future__ import annotations

import argparse
import logging
import queue
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from .algorithms import OrbRecognizer, PHashRecognizer, Recognizer
from .config import ImageSettings, RecognitionSettings
from .database import ReferenceImage, load_reference_database
from .images import load_bgr_image
from .recognition import RecognitionResult, identify_spawn

if TYPE_CHECKING:
    from .obs_capture import CaptureResult, OBSCapture


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for screenshot recognition."""
    parser = argparse.ArgumentParser(
        description="Recognize a CS2 spawn from a screenshot or OBS capture."
    )
    parser.add_argument(
        "screenshot",
        type=Path,
        nargs="?",
        help="Input screenshot image path (existing file-based mode).",
    )
    obs_modes = parser.add_mutually_exclusive_group()
    obs_modes.add_argument(
        "--obs-test",
        action="store_true",
        help="Capture one OBS source screenshot without running recognition.",
    )
    obs_modes.add_argument(
        "--listen",
        action="store_true",
        help="Wait for the configured global hotkey to capture and recognize.",
    )
    parser.add_argument(
        "--references",
        type=Path,
        default=Path("database") / "references",
        help="Reference root (default: database/references).",
    )
    parser.add_argument(
        "--algorithm",
        choices=("both", "phash", "orb"),
        default="both",
        help="Recognizer to run (default: both).",
    )
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Crop rectangle in source-image pixels, before resizing.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        nargs=2,
        default=(640, 360),
        metavar=("WIDTH", "HEIGHT"),
        help="Output image dimensions (default: 640 360).",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert preprocessed images to grayscale.",
    )
    parser.add_argument(
        "--phash-max-distance",
        type=int,
        default=12,
        help="Largest accepted pHash Hamming distance (0-64; lower is stricter).",
    )
    parser.add_argument(
        "--phash-min-margin",
        type=float,
        default=2.0,
        help="Required pHash distance gap from the runner-up (higher is stricter).",
    )
    parser.add_argument(
        "--orb-min-score",
        type=float,
        default=0.05,
        help="Smallest accepted normalized ORB match score (0-1; higher is stricter).",
    )
    parser.add_argument(
        "--orb-min-margin",
        type=float,
        default=0.02,
        help="Required ORB score gap from the runner-up (higher is stricter).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of ranked candidates to display (default: 3).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run file recognition, one-shot OBS capture, or hotkey listener mode."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top <= 0:
        parser.error("--top must be positive.")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    if args.obs_test or args.listen:
        if args.screenshot is not None:
            parser.error("Do not provide a screenshot path with an OBS mode.")
        try:
            _load_obs_environment()
            from .obs_capture import OBSCapture, OBSSettings
        except ImportError as exc:
            parser.error(
                "OBS support is unavailable; install dependencies from requirements.txt. "
                f"Details: {exc}"
            )
        try:
            obs_settings = OBSSettings.from_environment()
            capture = OBSCapture(obs_settings)
        except ValueError as exc:
            parser.error(str(exc))

        if args.obs_test:
            return _run_obs_test(capture)

        try:
            image_settings = _image_settings_from_args(args)
            recognition_settings = _recognition_settings_from_args(args)
            references = load_reference_database(args.references, image_settings)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not references:
            print(
                f"No usable references found in '{args.references}'; "
                "captures will be reported as unknown."
            )
        return _run_hotkey_listener(
            capture,
            obs_settings.hotkey,
            references,
            image_settings,
            recognition_settings,
            args.algorithm,
            args.top,
        )

    if args.screenshot is None:
        parser.error("Provide a screenshot path, --obs-test, or --listen.")

    try:
        image_settings = _image_settings_from_args(args)
        recognition_settings = _recognition_settings_from_args(args)
        screenshot = load_bgr_image(args.screenshot)
        references = load_reference_database(args.references, image_settings)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if not references:
        print(f"No usable reference images found in '{args.references}'.")
        print("Add images under database/references/<map>/<spawn>/ and try again.")
        return 0

    _run_recognition(
        screenshot,
        references,
        image_settings,
        recognition_settings,
        args.algorithm,
        args.top,
    )
    return 0


def _load_obs_environment() -> None:
    """Load project-local OBS settings before reading OBS environment values."""
    from dotenv import load_dotenv

    env_file = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_file, override=True)


def _image_settings_from_args(args: argparse.Namespace) -> ImageSettings:
    crop = None
    if args.crop is not None:
        crop = (args.crop[0], args.crop[1], args.crop[2], args.crop[3])
    return ImageSettings(
        width=args.resize[0],
        height=args.resize[1],
        grayscale=args.grayscale,
        crop=crop,
    )


def _recognition_settings_from_args(
    args: argparse.Namespace,
) -> RecognitionSettings:
    return RecognitionSettings(
        phash_max_distance=args.phash_max_distance,
        phash_min_margin=args.phash_min_margin,
        orb_min_score=args.orb_min_score,
        orb_min_margin=args.orb_min_margin,
    )


def _run_recognition(
    screenshot: np.ndarray,
    references: Sequence[ReferenceImage],
    image_settings: ImageSettings,
    recognition_settings: RecognitionSettings,
    algorithm: str,
    top: int,
) -> None:
    recognizers = _select_recognizers(algorithm)
    for index, recognizer in enumerate(recognizers):
        if index:
            print()
        result = identify_spawn(
            screenshot,
            references,
            recognizer,
            image_settings,
            recognition_settings,
        )
        _print_result(result, recognizer, top)


def _run_obs_test(capture: OBSCapture) -> int:
    try:
        result = capture.capture_source()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"OBS capture failed: {exc}", file=sys.stderr)
        return 2
    _print_capture(result)
    return 0


def _run_hotkey_listener(
    capture: OBSCapture,
    hotkey: str,
    references: Sequence[ReferenceImage],
    image_settings: ImageSettings,
    recognition_settings: RecognitionSettings,
    algorithm: str,
    top: int,
) -> int:
    try:
        from pynput.keyboard import GlobalHotKeys
    except ImportError as exc:
        print(
            f"Hotkey support is unavailable; install pynput: {exc}",
            file=sys.stderr,
        )
        return 2

    capture_requests: queue.Queue[None] = queue.Queue(maxsize=1)

    def request_capture() -> None:
        try:
            capture_requests.put_nowait(None)
        except queue.Full:
            print("A capture is already pending; ignoring this hotkey press.")

    try:
        listener = GlobalHotKeys({hotkey: request_capture})
        listener.start()
        listener.wait()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Could not register global hotkey '{hotkey}': {exc}", file=sys.stderr)
        return 2

    print(
        f"Listening for {hotkey} to capture OBS source "
        f"'{capture.settings.source_name}'. Press Ctrl+C to stop."
    )
    try:
        while True:
            capture_requests.get()
            try:
                result = capture.capture_source()
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"OBS capture failed: {exc}", file=sys.stderr)
                continue
            _print_capture(result)
            try:
                _run_recognition(
                    result.image,
                    references,
                    image_settings,
                    recognition_settings,
                    algorithm,
                    top,
                )
            except (ValueError, cv2.error) as exc:
                print(f"Recognition failed: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopping OBS hotkey listener.")
    finally:
        listener.stop()
    return 0


def _print_capture(result: CaptureResult) -> None:
    image_height, image_width = result.image.shape[:2]
    print(
        f"Captured {image_width}x{image_height} screenshot from OBS source "
        f"'{result.source_name}'."
    )
    if result.saved_path is not None:
        print(f"Saved screenshot: {result.saved_path}")


def _select_recognizers(algorithm: str) -> list[Recognizer]:
    if algorithm == "phash":
        return [PHashRecognizer()]
    if algorithm == "orb":
        return [OrbRecognizer()]
    return [PHashRecognizer(), OrbRecognizer()]


def _print_result(result: RecognitionResult, recognizer: Recognizer, top: int) -> None:
    direction = "higher is better" if recognizer.higher_is_better else "lower is better"
    print(f"{result.algorithm.upper()} (score: {direction})")
    if result.confident:
        print(f"Identified: {result.map_name} / {result.spawn_id}")
    elif result.ambiguous:
        print("Identified: unknown (the top candidates are too close)")
    else:
        print("Identified: unknown (no candidate passed the confidence threshold)")
    if result.score is not None:
        print(f"Spawn score: {result.score:.4f}")
    if result.score_margin is not None:
        print(f"Gap from runner-up: {result.score_margin:.4f}")
    if result.best_reference is not None:
        print(f"Best reference: {result.best_reference}")

    print(f"Top {min(top, len(result.candidates))} spawn candidates:")
    for rank, candidate in enumerate(result.candidates[:top], start=1):
        print(
            f"  {rank}. {candidate.map_name} / {candidate.spawn_id}: "
            f"aggregate={candidate.score:.4f}, "
            f"best-reference={candidate.best_reference_score:.4f}, "
            f"references={candidate.reference_count}, "
            f"threshold={'pass' if candidate.passes_threshold else 'fail'}"
        )
        print(f"     {candidate.best_reference}")


if __name__ == "__main__":
    raise SystemExit(main())
