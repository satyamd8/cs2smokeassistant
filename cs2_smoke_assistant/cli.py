"""Command-line interface for testing screenshot recognition."""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from .algorithms import OrbRecognizer, PHashRecognizer, Recognizer
from .config import ImageSettings, RecognitionSettings
from .database import ReferenceImage, load_reference_database
from .images import load_bgr_image
from .lineups import (
    Lineup,
    LineupDatabase,
    LineupDatabaseError,
    import_lineup,
    load_lineup_database,
)
from .lineup_retrieval import retrieve_lineups
from .recognition import RecognitionResult, identify_spawn

if TYPE_CHECKING:
    from .lineup_viewer import LineupViewer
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
        "--lineups",
        type=Path,
        default=Path("database") / "lineups",
        help="Lineup image root (default: database/lineups).",
    )
    parser.add_argument(
        "--lineup-database",
        type=Path,
        default=Path("database") / "lineups.json",
        help="Lineup metadata JSON (default: database/lineups.json).",
    )
    parser.add_argument(
        "--import-lineup",
        action="store_true",
        help="Import a lineup image and add its metadata to the lineup database.",
    )
    parser.add_argument("--map", dest="lineup_map", help="Map identifier for importing.")
    parser.add_argument("--spawn", dest="lineup_spawn", help="Spawn identifier for importing.")
    parser.add_argument("--name", dest="lineup_name", help="Lineup display name.")
    parser.add_argument("--image", dest="lineup_image", type=Path, help="Existing lineup image.")
    parser.add_argument(
        "--instructions",
        dest="lineup_instructions",
        help="Optional throwing instructions.",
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

    if args.import_lineup:
        if args.screenshot is not None or args.obs_test or args.listen:
            parser.error("--import-lineup cannot be combined with a screenshot or OBS mode.")
        if not all(
            (args.lineup_map, args.lineup_spawn, args.lineup_name, args.lineup_image)
        ):
            parser.error(
                "--import-lineup requires --map, --spawn, --name, and --image."
            )
        try:
            lineup = import_lineup(
                args.lineup_database,
                args.lineups,
                args.lineup_map,
                args.lineup_spawn,
                args.lineup_name,
                args.lineup_image,
                args.lineup_instructions,
            )
        except LineupDatabaseError as exc:
            parser.error(str(exc))
        print(f"Imported {lineup.name}: {lineup.image_path}")
        return 0
    if any(
        value is not None
        for value in (
            args.lineup_map,
            args.lineup_spawn,
            args.lineup_name,
            args.lineup_image,
            args.lineup_instructions,
        )
    ):
        parser.error("Lineup import options require --import-lineup.")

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
        try:
            lineups = load_lineup_database(args.lineup_database, args.lineups)
        except LineupDatabaseError as exc:
            parser.error(str(exc))
        return _run_hotkey_listener(
            capture,
            obs_settings.hotkey,
            obs_settings.previous_hotkey,
            obs_settings.next_hotkey,
            references,
            lineups,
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
) -> list[RecognitionResult]:
    recognizers = _select_recognizers(algorithm)
    results: list[RecognitionResult] = []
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
        results.append(result)
        _print_result(result, recognizer, top)
    return results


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
    previous_hotkey: str,
    next_hotkey: str,
    references: Sequence[ReferenceImage],
    lineups: LineupDatabase,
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

    try:
        import tkinter
    except ImportError as exc:
        print(f"Tkinter is unavailable; cannot open the lineup viewer: {exc}", file=sys.stderr)
        return 2
    try:
        from .lineup_viewer import LineupViewer

        viewer = LineupViewer()
    except (ImportError, RuntimeError, tkinter.TclError) as exc:
        print(f"Could not open the lineup image viewer: {exc}", file=sys.stderr)
        return 2

    capture_requests: queue.Queue[None] = queue.Queue(maxsize=1)
    navigation_requests: queue.Queue[int] = queue.Queue()
    viewer_updates: queue.Queue[_ViewerUpdate] = queue.Queue()
    stop_worker = threading.Event()

    def request_capture() -> None:
        try:
            capture_requests.put_nowait(None)
        except queue.Full:
            print("A capture is already pending; ignoring this hotkey press.")

    def request_navigation(offset: int) -> None:
        navigation_requests.put_nowait(offset)

    try:
        listener = GlobalHotKeys(
            {
                hotkey: request_capture,
                previous_hotkey: lambda: request_navigation(-1),
                next_hotkey: lambda: request_navigation(1),
            }
        )
        listener.start()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        viewer.root.destroy()
        print(f"Could not register global hotkeys: {exc}", file=sys.stderr)
        return 2

    def capture_worker() -> None:
        while not stop_worker.is_set():
            try:
                capture_requests.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                capture_result = capture.capture_source()
                _print_capture(capture_result)
                recognition_results = _run_recognition(
                    capture_result.image,
                    references,
                    image_settings,
                    recognition_settings,
                    algorithm,
                    top,
                )
                viewer_updates.put(_lineup_update_for_results(recognition_results, lineups))
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                message = f"Capture or recognition failed: {exc}"
                print(message, file=sys.stderr)
                viewer_updates.put(_ViewerUpdate(message=message))

    worker = threading.Thread(target=capture_worker, name="obs-capture-worker", daemon=True)

    def poll_viewer_updates() -> None:
        while True:
            try:
                offset = navigation_requests.get_nowait()
            except queue.Empty:
                break
            if offset < 0:
                viewer.previous_lineup()
            else:
                viewer.next_lineup()
        while True:
            try:
                update = viewer_updates.get_nowait()
            except queue.Empty:
                break
            _display_viewer_update(viewer, update)
        if not stop_worker.is_set():
            viewer.root.after(100, poll_viewer_updates)

    def close_viewer() -> None:
        stop_worker.set()
        listener.stop()
        viewer.root.destroy()

    viewer.root.protocol("WM_DELETE_WINDOW", close_viewer)
    viewer.show_status(
        f"Capture: {hotkey} | Previous: {previous_hotkey} | Next: {next_hotkey}. "
        "Waiting for a confident spawn recognition."
    )
    worker.start()
    print(
        f"Listening for {hotkey} to capture OBS source '{capture.settings.source_name}', "
        f"{previous_hotkey} for previous lineup, and {next_hotkey} for next lineup. "
        "Close the viewer or press Ctrl+C to stop."
    )
    viewer.root.after(100, poll_viewer_updates)
    try:
        viewer.mainloop()
    except KeyboardInterrupt:
        print("\nStopping OBS hotkey listener.")
    finally:
        stop_worker.set()
        listener.stop()
        try:
            capture_requests.put_nowait(None)
        except queue.Full:
            pass
        worker.join(timeout=1.0)
    return 0


@dataclass(frozen=True)
class _ViewerUpdate:
    map_name: str | None = None
    spawn_id: str | None = None
    lineups: tuple[Lineup, ...] = ()
    message: str | None = None


def _lineup_update_for_results(
    results: Sequence[RecognitionResult],
    lineup_database: LineupDatabase,
) -> _ViewerUpdate:
    confident_spawns = {
        (result.map_name, result.spawn_id)
        for result in results
        if result.confident and result.map_name is not None and result.spawn_id is not None
    }
    if not confident_spawns:
        return _ViewerUpdate(message="No confident spawn recognized; lineup lookup skipped.")
    if len(confident_spawns) > 1:
        return _ViewerUpdate(
            message="Recognition algorithms disagree; lineup lookup skipped."
        )
    map_name, spawn_id = next(iter(confident_spawns))
    if map_name is None or spawn_id is None:
        return _ViewerUpdate(message="No confident spawn recognized; lineup lookup skipped.")
    recognition = next(
        result
        for result in results
        if result.confident
        and result.map_name == map_name
        and result.spawn_id == spawn_id
    )
    return _ViewerUpdate(
        map_name=map_name,
        spawn_id=spawn_id,
        lineups=retrieve_lineups(lineup_database, recognition),
    )


def _display_viewer_update(viewer: LineupViewer, update: _ViewerUpdate) -> None:
    if update.map_name is not None and update.spawn_id is not None:
        viewer.show_spawn(update.map_name, update.spawn_id, update.lineups)
    else:
        viewer.show_status(update.message or "No confident spawn recognized.")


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
