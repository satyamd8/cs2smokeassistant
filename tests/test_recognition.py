import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image

from cs2_smoke_assistant.algorithms import OrbRecognizer, PHashRecognizer
from cs2_smoke_assistant.cli import main
from cs2_smoke_assistant.config import ImageSettings, RecognitionSettings
from cs2_smoke_assistant.database import ReferenceImage, load_reference_database
from cs2_smoke_assistant.images import load_bgr_image, preprocess_image
from cs2_smoke_assistant.recognition import identify_spawn


class ImagePreprocessingTests(unittest.TestCase):
    def test_crop_and_resize_apply_shared_dimensions(self) -> None:
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        settings = ImageSettings(width=8, height=6, crop=(5, 4, 10, 8))

        result = preprocess_image(image, settings)

        self.assertEqual(result.shape, (6, 8, 3))

    def test_crop_outside_image_is_rejected(self) -> None:
        image = np.zeros((10, 10, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "exceeds image size"):
            preprocess_image(image, ImageSettings(crop=(8, 8, 4, 4)))

    def test_pillow_image_load_returns_bgr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "color.png"
            Image.new("RGB", (2, 2), (255, 0, 0)).save(path)

            result = load_bgr_image(path)

        self.assertEqual(result[0, 0].tolist(), [0, 0, 255])


class ReferenceDatabaseTests(unittest.TestCase):
    def test_missing_database_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            references = load_reference_database(
                Path(directory) / "missing",
                ImageSettings(),
            )

        self.assertEqual(references, [])

    def test_database_reads_supported_images_and_ignores_unknown_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            spawn_directory = Path(directory) / "mirage" / "ct_spawn_1"
            spawn_directory.mkdir(parents=True)
            Image.new("RGB", (32, 24), (20, 80, 120)).save(spawn_directory / "ref.png")
            (spawn_directory / "notes.txt").write_text("not an image", encoding="utf-8")

            references = load_reference_database(directory, ImageSettings(width=16, height=12))

        self.assertEqual(len(references), 1)
        self.assertEqual(
            (references[0].map_name, references[0].spawn_id),
            ("mirage", "ct_spawn_1"),
        )
        self.assertEqual(references[0].image.shape, (12, 16, 3))


class RecognitionTests(unittest.TestCase):
    def test_cli_still_accepts_file_screenshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            screenshot_path = root / "query.png"
            spawn_directory = root / "references" / "dust2" / "ct_spawn_1"
            spawn_directory.mkdir(parents=True)
            image = np.random.default_rng(31).integers(
                0,
                256,
                (360, 640, 3),
                dtype=np.uint8,
            )
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(screenshot_path)
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(
                spawn_directory / "reference.png"
            )
            output = StringIO()
            with redirect_stdout(output):
                exit_code = main(
                    [
                        str(screenshot_path),
                        "--references",
                        str(spawn_directory.parents[1]),
                        "--algorithm",
                        "phash",
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertIn("Identified: dust2 / ct_spawn_1", output.getvalue())

    def test_phash_identifies_exact_reference_and_reports_unknown_past_threshold(self) -> None:
        image = np.random.default_rng(42).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        reference = ReferenceImage("dust2", "ct_spawn_1", Path("ref.png"), image)
        settings = RecognitionSettings(phash_max_distance=0)

        exact = identify_spawn(
            image,
            [reference],
            PHashRecognizer(),
            recognition_settings=settings,
        )
        unknown = identify_spawn(
            np.zeros_like(image),
            [reference],
            PHashRecognizer(),
            recognition_settings=settings,
        )

        self.assertTrue(exact.confident)
        self.assertEqual((exact.map_name, exact.spawn_id), ("dust2", "ct_spawn_1"))
        self.assertFalse(unknown.confident)
        self.assertIsNone(unknown.map_name)
        self.assertIsNone(unknown.spawn_id)

    def test_empty_reference_list_returns_unknown(self) -> None:
        result = identify_spawn(
            np.zeros((360, 640, 3), dtype=np.uint8),
            [],
            PHashRecognizer(),
        )

        self.assertFalse(result.confident)
        self.assertIsNone(result.score)
        self.assertEqual(result.candidates, ())

    def test_spawn_scores_use_median_and_keep_best_reference(self) -> None:
        query = np.random.default_rng(7).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        other = np.random.default_rng(8).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        references = [
            ReferenceImage("mirage", "t_spawn_1", Path("exact.png"), query),
            ReferenceImage("mirage", "t_spawn_1", Path("different.png"), other),
        ]

        result = identify_spawn(
            query,
            references,
            PHashRecognizer(),
            recognition_settings=RecognitionSettings(
                phash_max_distance=64,
                phash_min_margin=0,
            ),
        )
        candidate = result.candidates[0]
        expected_scores = [
            PHashRecognizer().compare(query, reference.image)
            for reference in references
        ]

        self.assertEqual(candidate.reference_count, 2)
        self.assertEqual(candidate.best_reference, Path("exact.png"))
        self.assertEqual(candidate.score, median(expected_scores))

    def test_close_candidates_are_reported_as_ambiguous(self) -> None:
        image = np.random.default_rng(21).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        references = [
            ReferenceImage("dust2", "ct_spawn_1", Path("one.png"), image),
            ReferenceImage("dust2", "ct_spawn_2", Path("two.png"), image),
        ]

        result = identify_spawn(
            image,
            references,
            PHashRecognizer(),
            recognition_settings=RecognitionSettings(phash_max_distance=0),
        )

        self.assertTrue(all(candidate.passes_threshold for candidate in result.candidates))
        self.assertTrue(result.ambiguous)
        self.assertFalse(result.confident)
        self.assertIsNone(result.spawn_id)

    def test_orb_blank_images_return_unknown_without_descriptors(self) -> None:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        reference = ReferenceImage("dust2", "t_spawn_1", Path("blank.png"), blank)

        result = identify_spawn(blank, [reference], OrbRecognizer())

        self.assertFalse(result.confident)
        self.assertEqual(result.score, 0.0)
        self.assertIsNone(result.spawn_id)

    def test_orb_recognizes_an_identical_feature_rich_image(self) -> None:
        generator = np.random.default_rng(12)
        image = generator.integers(0, 20, (360, 640, 3), dtype=np.uint8)
        for _ in range(50):
            x = int(generator.integers(20, 620))
            y = int(generator.integers(20, 340))
            radius = int(generator.integers(3, 12))
            cv2.circle(image, (x, y), radius, (255, 255, 255), -1)
            cv2.line(
                image,
                (x - radius, y - radius),
                (x + radius, y + radius),
                (100, 180, 240),
                2,
            )
        reference = ReferenceImage("mirage", "ct_spawn_1", Path("features.png"), image)

        result = identify_spawn(image, [reference], OrbRecognizer())

        self.assertTrue(result.confident)
        self.assertEqual(result.spawn_id, "ct_spawn_1")
        assert result.score is not None
        self.assertGreater(result.score, 0.05)

    def test_cli_reports_missing_reference_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            screenshot_path = Path(directory) / "query.png"
            references_path = Path(directory) / "references"
            Image.new("RGB", (20, 20), (10, 20, 30)).save(screenshot_path)
            output = StringIO()
            with redirect_stdout(output):
                exit_code = main(
                    [str(screenshot_path), "--references", str(references_path)]
                )

        self.assertEqual(exit_code, 0)
        self.assertIn("No usable reference images found", output.getvalue())

    def test_cli_rejects_out_of_range_confidence_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            screenshot_path = Path(directory) / "query.png"
            Image.new("RGB", (20, 20), (10, 20, 30)).save(screenshot_path)
            with redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main([str(screenshot_path), "--orb-min-score", "1.1"])

        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
