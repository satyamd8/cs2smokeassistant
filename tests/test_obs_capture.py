import base64
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from unittest.mock import Mock, patch

import cv2
import numpy as np
from obsws_python.error import OBSSDKRequestError

from cs2_smoke_assistant.config import ImageSettings, RecognitionSettings
from cs2_smoke_assistant.lineups import LineupDatabase
from cs2_smoke_assistant.obs_capture import (
    CaptureResult,
    OBSCapture,
    OBSConfigurationError,
    OBSImageError,
    OBSSourceError,
    OBSSettings,
    decode_screenshot,
)


def _encoded_test_image() -> str:
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    image[:, :] = (10, 80, 200)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise AssertionError("Could not encode test image.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


class FakeClient:
    def __init__(self, response: object = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.request_args: tuple[object, ...] | None = None

    def __enter__(self) -> "FakeClient":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        return None

    def get_source_screenshot(
        self,
        name: str,
        img_format: str,
        width: int | None,
        height: int | None,
        quality: int,
    ) -> object:
        self.request_args = (name, img_format, width, height, quality)
        if self.error is not None:
            raise self.error
        return self.response


class ObsSettingsTests(unittest.TestCase):
    def test_environment_settings_include_source_connection_and_hotkey(self) -> None:
        settings = OBSSettings.from_environment(
            {
                "OBS_HOST": "localhost",
                "OBS_PORT": "4456",
                "OBS_PASSWORD": "local-secret",
                "OBS_SOURCE": "CS2 Capture",
                "OBS_SAVE_DIR": "captures",
                "CS2SA_HOTKEY": "<f8>",
                "CS2SA_PREVIOUS_HOTKEY": "<alt>+<f9>",
                "CS2SA_NEXT_HOTKEY": "<alt>+<f10>",
            }
        )

        self.assertEqual(settings.host, "localhost")
        self.assertEqual(settings.port, 4456)
        self.assertEqual(settings.password, "local-secret")
        self.assertEqual(settings.source_name, "CS2 Capture")
        self.assertEqual(settings.save_dir, Path("captures"))
        self.assertEqual(settings.hotkey, "<f8>")
        self.assertEqual(settings.previous_hotkey, "<alt>+<f9>")
        self.assertEqual(settings.next_hotkey, "<alt>+<f10>")
        self.assertNotIn("local-secret", repr(settings))

    def test_navigation_hotkeys_reject_ctrl_space_and_movement_keys(self) -> None:
        for hotkey in (
            "<ctrl>+<alt>+<f6>",
            "<alt>+<space>",
            "<alt>+w",
            "<alt>+<left>",
            "<alt>+<page_up>",
        ):
            with self.subTest(hotkey=hotkey):
                with self.assertRaisesRegex(OBSConfigurationError, "must not use"):
                    OBSSettings(source_name="Game Capture", previous_hotkey=hotkey)

    def test_capture_and_navigation_hotkeys_must_be_unique(self) -> None:
        with self.assertRaisesRegex(OBSConfigurationError, "must be unique"):
            OBSSettings(
                source_name="Game Capture",
                hotkey="<alt>+<f6>",
            )

    def test_missing_source_and_invalid_port_are_rejected(self) -> None:
        with self.assertRaisesRegex(OBSConfigurationError, "OBS_SOURCE"):
            OBSSettings.from_environment({})
        with self.assertRaisesRegex(OBSConfigurationError, "OBS_PORT"):
            OBSSettings.from_environment({"OBS_SOURCE": "Game Capture", "OBS_PORT": "bad"})


class ObsCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image_data = _encoded_test_image()
        self.response = SimpleNamespace(image_data=self.image_data)
        self.settings = OBSSettings(
            host="127.0.0.1",
            port=4455,
            password="secret",
            source_name="Game Capture",
            retry_attempts=0,
        )

    def test_capture_requests_configured_source_and_decodes_to_bgr(self) -> None:
        client = FakeClient(response=self.response)
        factory_calls: list[dict[str, object]] = []

        def client_factory(**kwargs: object) -> FakeClient:
            factory_calls.append(kwargs)
            return client

        result = OBSCapture(self.settings, client_factory=client_factory).capture_source()

        self.assertEqual(
            client.request_args,
            ("Game Capture", "png", None, None, -1),
        )
        self.assertEqual(factory_calls[0]["host"], "127.0.0.1")
        self.assertEqual(result.source_name, "Game Capture")
        self.assertEqual(result.image.shape, (12, 16, 3))
        self.assertEqual(result.image[0, 0].tolist(), [10, 80, 200])
        self.assertIsNone(result.saved_path)

    def test_transient_connection_error_reconnects_once(self) -> None:
        clients = [ConnectionRefusedError("OBS is starting"), FakeClient(self.response)]
        sleeps: list[float] = []

        def client_factory(**kwargs: object) -> FakeClient:
            next_client = clients.pop(0)
            if isinstance(next_client, Exception):
                raise next_client
            return next_client

        settings = OBSSettings(
            source_name="Game Capture",
            retry_attempts=1,
            retry_delay_seconds=0.25,
        )
        result = OBSCapture(
            settings,
            client_factory=client_factory,
            sleeper=sleeps.append,
        ).capture_source()

        self.assertEqual(result.source_name, "Game Capture")
        self.assertEqual(sleeps, [0.25])

    def test_missing_source_request_is_not_retried(self) -> None:
        client = FakeClient(
            error=OBSSDKRequestError("GetSourceScreenshot", 600, "source not found")
        )
        factory_calls = 0

        def client_factory(**kwargs: object) -> FakeClient:
            nonlocal factory_calls
            factory_calls += 1
            return client

        settings = OBSSettings(source_name="Wrong name", retry_attempts=2)
        with self.assertRaisesRegex(OBSSourceError, "Wrong name"):
            OBSCapture(settings, client_factory=client_factory).capture_source()
        self.assertEqual(factory_calls, 1)

    def test_invalid_base64_or_image_data_is_reported(self) -> None:
        with self.assertRaises(OBSImageError):
            decode_screenshot("data:image/png;base64,not base64")
        with self.assertRaises(OBSImageError):
            decode_screenshot(base64.b64encode(b"not an image").decode("ascii"))

    def test_debug_capture_is_saved_to_configured_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = OBSSettings(
                source_name="Game Capture",
                save_dir=Path(directory),
                retry_attempts=0,
            )
            result = OBSCapture(
                settings,
                client_factory=lambda **kwargs: FakeClient(self.response),
            ).capture_source()

            self.assertIsNotNone(result.saved_path)
            self.assertTrue(result.saved_path.is_file())
            self.assertEqual(cv2.imread(str(result.saved_path)).shape, (12, 16, 3))

    def test_obs_test_mode_captures_without_loading_references_or_recognizing(self) -> None:
        from cs2_smoke_assistant import cli

        image = np.zeros((12, 16, 3), dtype=np.uint8)
        capture_result = CaptureResult("Game Capture", image, None)
        output = StringIO()
        dotenv = SimpleNamespace(load_dotenv=Mock())
        with (
            patch.dict(os.environ, {"OBS_SOURCE": "Game Capture"}, clear=True),
            patch.dict(sys.modules, {"dotenv": dotenv}),
            patch.object(OBSCapture, "capture_source", return_value=capture_result),
            patch.object(cli, "load_reference_database") as load_references,
            patch.object(cli, "identify_spawn") as identify,
            redirect_stdout(output),
        ):
            exit_code = cli.main(["--obs-test"])

        self.assertEqual(exit_code, 0)
        self.assertIn("Captured 16x12 screenshot", output.getvalue())
        dotenv.load_dotenv.assert_called_once_with(
            Path(cli.__file__).resolve().parents[1] / ".env",
            override=True,
        )
        load_references.assert_not_called()
        identify.assert_not_called()

    def test_hotkey_listener_serializes_capture_and_recognition(self) -> None:
        from cs2_smoke_assistant import cli

        image = np.zeros((12, 16, 3), dtype=np.uint8)
        capture_result = CaptureResult("Game Capture", image, None)
        recognition_finished = threading.Event()
        operations: list[str] = []

        class FakeCapture:
            settings = SimpleNamespace(source_name="Game Capture")

            def __init__(self) -> None:
                self.calls = 0

            def capture_source(self) -> CaptureResult:
                self.calls += 1
                operations.append("capture")
                return capture_result

        class FakeListener:
            instance: "FakeListener"

            def __init__(self, hotkeys: dict[str, Callable[[], None]]) -> None:
                self.hotkeys = hotkeys
                self.stopped = False
                FakeListener.instance = self

            def start(self) -> None:
                self.hotkeys["<alt>+<f6>"]()
                self.hotkeys["<alt>+<f7>"]()
                self.hotkeys["<ctrl>+<alt>+s"]()

            def stop(self) -> None:
                self.stopped = True

        class FakeRoot:
            def __init__(self, owner: "FakeViewer") -> None:
                self.owner = owner
                self.poll_callback: Callable[[], None] | None = None
                self.close_callback: Callable[[], None] | None = None
                self.destroyed = False

            def protocol(self, _name: str, callback: Callable[[], None]) -> None:
                self.close_callback = callback

            def after(self, _delay: int, callback: Callable[[], None]) -> None:
                self.poll_callback = callback

            def mainloop(self) -> None:
                deadline = time.monotonic() + 2.0
                while not self.destroyed and time.monotonic() < deadline:
                    if self.poll_callback is not None:
                        self.poll_callback()
                    if recognition_finished.is_set() and len(self.owner.statuses) > 1:
                        assert self.close_callback is not None
                        self.close_callback()
                    time.sleep(0.01)
                if not self.destroyed:
                    raise AssertionError("Viewer did not process the recognition update.")

            def destroy(self) -> None:
                self.destroyed = True

        class FakeViewer:
            instance: "FakeViewer"

            def __init__(self) -> None:
                self.statuses: list[str] = []
                self.navigation: list[str] = []
                self.root = FakeRoot(self)
                FakeViewer.instance = self

            def previous_lineup(self) -> None:
                self.navigation.append("previous")

            def next_lineup(self) -> None:
                self.navigation.append("next")

            def show_status(self, message: str) -> None:
                self.statuses.append(message)

            def show_spawn(self, map_name: str, spawn_id: str, lineups: object) -> None:
                return None

            def mainloop(self) -> None:
                self.root.mainloop()

        fake_capture = FakeCapture()

        def finish_recognition(*args: object) -> list[object]:
            operations.append("recognition")
            recognition_finished.set()
            return []

        output = StringIO()
        with (
            patch("pynput.keyboard.GlobalHotKeys", FakeListener),
            patch("cs2_smoke_assistant.lineup_viewer.LineupViewer", FakeViewer),
            patch.object(cli, "_run_recognition", side_effect=finish_recognition) as recognize,
            redirect_stdout(output),
        ):
            exit_code = cli._run_hotkey_listener(
                fake_capture,
                "<ctrl>+<alt>+s",
                "<alt>+<f6>",
                "<alt>+<f7>",
                [],
                LineupDatabase({}),
                ImageSettings(),
                RecognitionSettings(),
                "phash",
                3,
            )

        self.assertEqual(exit_code, 0)
        self.assertGreaterEqual(fake_capture.calls, 1)
        self.assertEqual(fake_capture.calls, recognize.call_count)
        self.assertEqual(operations, ["capture", "recognition"] * fake_capture.calls)
        self.assertTrue(FakeListener.instance.stopped)
        self.assertEqual(
            set(FakeListener.instance.hotkeys),
            {"<ctrl>+<alt>+s", "<alt>+<f6>", "<alt>+<f7>"},
        )
        self.assertEqual(FakeViewer.instance.navigation, ["previous", "next"])
        self.assertIn("No confident spawn recognized", FakeViewer.instance.statuses[-1])


if __name__ == "__main__":
    unittest.main()
