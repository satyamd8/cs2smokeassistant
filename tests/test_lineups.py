import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from cs2_smoke_assistant.cli import (
    _display_viewer_update,
    _lineup_update_for_results,
    main,
)
from cs2_smoke_assistant.lineups import (
    Lineup,
    LineupDatabaseError,
    import_lineup,
    load_lineup_database,
)
from cs2_smoke_assistant.recognition import RecognitionResult


class LineupDatabaseTests(unittest.TestCase):
    def test_import_copies_image_and_writes_relative_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "manual-image.png"
            Image.new("RGB", (20, 12), (220, 30, 40)).save(source)

            lineup = import_lineup(
                root / "lineups.json",
                root / "lineups",
                "mirage",
                "t_spawn_1",
                "A Site Smoke",
                source,
                "Stand by the wall and throw.",
            )

            self.assertEqual(lineup.id, "a_site_smoke")
            self.assertEqual(
                lineup.image_path,
                root / "lineups" / "mirage" / "t_spawn_1" / "a_site_smoke.png",
            )
            data = json.loads((root / "lineups.json").read_text(encoding="utf-8"))
            entry = data["mirage"]["t_spawn_1"]["lineups"][0]
            self.assertEqual(entry["image"], "mirage/t_spawn_1/a_site_smoke.png")
            self.assertEqual(entry["instructions"], "Stand by the wall and throw.")

            database = load_lineup_database(root / "lineups.json", root / "lineups")
            loaded = database.get_lineups("mirage", "t_spawn_1")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].image_path, lineup.image_path)

    def test_duplicate_name_gets_unique_id_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_image = root / "first.png"
            second_image = root / "second.png"
            Image.new("RGB", (10, 10), (255, 0, 0)).save(first_image)
            Image.new("RGB", (10, 10), (0, 0, 255)).save(second_image)

            first = import_lineup(
                root / "lineups.json", root / "lineups", "mirage", "t_spawn_1",
                "Window Smoke", first_image,
            )
            second = import_lineup(
                root / "lineups.json", root / "lineups", "mirage", "t_spawn_1",
                "Window Smoke", second_image,
            )

            self.assertEqual(first.id, "window_smoke")
            self.assertEqual(second.id, "window_smoke_2")
            with Image.open(first.image_path) as first_saved:
                self.assertEqual(first_saved.getpixel((0, 0)), (255, 0, 0))
            with Image.open(second.image_path) as second_saved:
                self.assertEqual(second_saved.getpixel((0, 0)), (0, 0, 255))

    def test_invalid_images_and_unsafe_paths_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_root = root / "lineups"
            spawn_directory = image_root / "mirage" / "t_spawn_1"
            spawn_directory.mkdir(parents=True)
            (spawn_directory / "corrupt.png").write_bytes(b"not an image")
            document = {
                "mirage": {
                    "t_spawn_1": {
                        "lineups": [
                            {
                                "id": "bad_image",
                                "name": "Corrupt",
                                "image": "mirage/t_spawn_1/corrupt.png",
                            },
                            {
                                "id": "unsafe_path",
                                "name": "Unsafe",
                                "image": "../outside.png",
                            },
                        ]
                    }
                }
            }
            metadata = root / "lineups.json"
            metadata.write_text(json.dumps(document), encoding="utf-8")

            database = load_lineup_database(metadata, image_root)

        self.assertEqual(database.get_lineups("mirage", "t_spawn_1"), ())

    def test_invalid_json_is_reported_and_missing_json_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(
                load_lineup_database(root / "missing.json", root / "lineups").get_lineups(
                    "mirage", "t_spawn_1"
                ),
                (),
            )
            invalid = root / "invalid.json"
            invalid.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(LineupDatabaseError, "invalid JSON"):
                load_lineup_database(invalid, root / "lineups")

    def test_import_rejects_corrupted_source_without_creating_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "broken.png"
            source.write_bytes(b"broken")

            with self.assertRaisesRegex(LineupDatabaseError, "invalid or corrupted"):
                import_lineup(
                    root / "lineups.json",
                    root / "lineups",
                    "mirage",
                    "t_spawn_1",
                    "Broken",
                    source,
                )
            self.assertFalse((root / "lineups.json").exists())


class LineupWorkflowTests(unittest.TestCase):
    @staticmethod
    def _recognition(confident: bool) -> RecognitionResult:
        return RecognitionResult(
            algorithm="phash",
            map_name="mirage" if confident else None,
            spawn_id="t_spawn_1" if confident else None,
            best_reference=None,
            score=0.0,
            confident=confident,
            ambiguous=not confident,
            score_margin=None,
            candidates=(),
        )

    def test_simulated_recognition_routes_test_image_to_viewer_update(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "test-lineup.png"
            Image.new("RGB", (24, 16), (20, 180, 90)).save(source)
            import_lineup(
                root / "lineups.json",
                root / "lineups",
                "mirage",
                "t_spawn_1",
                "A Site Smoke",
                source,
            )
            database = load_lineup_database(root / "lineups.json", root / "lineups")

            update = _lineup_update_for_results(
                [self._recognition(confident=True)],
                database,
            )
            displayed: list[tuple[str, str, tuple[Path, ...]]] = []

            class FakeViewer:
                def show_spawn(
                    self,
                    map_name: str,
                    spawn_id: str,
                    lineups: tuple[Lineup, ...],
                ) -> None:
                    displayed.append(
                        (map_name, spawn_id, tuple(lineup.image_path for lineup in lineups))
                    )

                def show_status(self, message: str) -> None:
                    raise AssertionError(f"Unexpected viewer status: {message}")

            _display_viewer_update(FakeViewer(), update)

            self.assertEqual(
                (update.map_name, update.spawn_id),
                ("mirage", "t_spawn_1"),
            )
            self.assertEqual(len(update.lineups), 1)
            self.assertTrue(update.lineups[0].image_path.is_file())
            self.assertEqual(update.lineups[0].name, "A Site Smoke")
            self.assertEqual(
                displayed,
                [("mirage", "t_spawn_1", (update.lineups[0].image_path,))],
            )

    def test_uncertain_recognition_does_not_query_lineup_database(self) -> None:
        database = Mock()
        update = _lineup_update_for_results(
            [self._recognition(confident=False)],
            database,
        )

        database.get_lineups.assert_not_called()
        self.assertIsNone(update.map_name)
        self.assertIn("lookup skipped", update.message)

    def test_import_cli_adds_lineup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "lineup.png"
            Image.new("RGB", (8, 8), (20, 30, 40)).save(source)
            exit_code = main(
                [
                    "--import-lineup",
                    "--map",
                    "mirage",
                    "--spawn",
                    "t_spawn_1",
                    "--name",
                    "Connector Smoke",
                    "--image",
                    str(source),
                    "--lineups",
                    str(root / "lineups"),
                    "--lineup-database",
                    str(root / "lineups.json"),
                ]
            )

            self.assertEqual(exit_code, 0)
            data = json.loads((root / "lineups.json").read_text(encoding="utf-8"))
            self.assertEqual(
                data["mirage"]["t_spawn_1"]["lineups"][0]["id"],
                "connector_smoke",
            )


if __name__ == "__main__":
    unittest.main()
