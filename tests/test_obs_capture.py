import base64
import os
import sys
import tempfile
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
            }
        )

        self.assertEqual(settings.host, "localhost")
        self.assertEqual(settings.port, 4456)
        self.assertEqual(settings.password, "local-secret")
        self.assertEqual(settings.source_name, "CS2 Capture")
        self.assertEqual(settings.save_dir, Path("captures"))
        self.assertEqual(settings.hotkey, "<f8>")
        self.assertNotIn("local-secret", repr(settings))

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

        class FakeCapture:
            settings = SimpleNamespace(source_name="Game Capture")

            def __init__(self) -> None:
                self.calls = 0

            def capture_source(self) -> CaptureResult:
                self.calls += 1
                if self.calls == 1:
                    return capture_result
                raise KeyboardInterrupt

        class FakeListener:
            instance: "FakeListener"

            def __init__(self, hotkeys: dict[str, Callable[[], None]]) -> None:
                self.callback = next(iter(hotkeys.values()))
                self.stopped = False
                FakeListener.instance = self

            def start(self) -> None:
                self.callback()
                self.callback()

            def wait(self) -> None:
                return None

            def stop(self) -> None:
                self.stopped = True

        fake_capture = FakeCapture()

        def request_next_capture(*args: object) -> None:
            FakeListener.instance.callback()

        output = StringIO()
        with (
            patch("pynput.keyboard.GlobalHotKeys", FakeListener),
            patch.object(cli, "_run_recognition", side_effect=request_next_capture) as recognize,
            redirect_stdout(output),
        ):
            exit_code = cli._run_hotkey_listener(
                fake_capture,
                "<ctrl>+<alt>+s",
                [],
                ImageSettings(),
                RecognitionSettings(),
                "phash",
                3,
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(fake_capture.calls, 2)
        self.assertEqual(recognize.call_count, 1)
        self.assertTrue(FakeListener.instance.stopped)
        self.assertIn("A capture is already pending", output.getvalue())


if __name__ == "__main__":
    unittest.main()
