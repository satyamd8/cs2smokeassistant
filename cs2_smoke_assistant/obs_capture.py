"""OBS WebSocket source screenshot capture."""

import base64
import binascii
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Protocol

import cv2
import numpy as np
from obsws_python.error import OBSSDKError, OBSSDKRequestError
from websocket import WebSocketException

LOGGER = logging.getLogger(__name__)
DEFAULT_HOTKEY = "<ctrl>+<alt>+s"
DEFAULT_PREVIOUS_HOTKEY = "<alt>+<f6>"
DEFAULT_NEXT_HOTKEY = "<alt>+<f7>"
_FORBIDDEN_NAVIGATION_KEYS = {
    "a",
    "control",
    "control_l",
    "control_r",
    "ctrl",
    "ctrl_l",
    "ctrl_r",
    "d",
    "down",
    "end",
    "home",
    "left",
    "page_down",
    "page_up",
    "right",
    "s",
    "space",
    "up",
    "w",
}


def _validate_navigation_hotkey(hotkey: str, setting_name: str) -> None:
    if not hotkey.strip():
        raise OBSConfigurationError(f"{setting_name} must not be empty.")
    keys = {
        part.strip().strip("<>").casefold()
        for part in hotkey.split("+")
    }
    if keys & _FORBIDDEN_NAVIGATION_KEYS:
        raise OBSConfigurationError(
            f"{setting_name} must not use Ctrl, Space, WASD, or navigation keys."
        )


def _normalize_hotkey(hotkey: str) -> tuple[str, ...]:
    return tuple(
        sorted(part.strip().strip("<>").casefold() for part in hotkey.split("+"))
    )


class OBSConfigurationError(ValueError):
    """OBS connection or source configuration is invalid."""


class OBSCaptureError(RuntimeError):
    """Base error for a failed OBS screenshot operation."""


class OBSConnectionError(OBSCaptureError):
    """OBS could not be reached or the WebSocket session failed."""


class OBSSourceError(OBSCaptureError):
    """OBS rejected a screenshot request for the configured source."""


class OBSImageError(OBSCaptureError):
    """OBS returned image data that could not be decoded or saved."""


@dataclass(frozen=True)
class OBSSettings:
    """OBS WebSocket connection, source, and optional debug-save settings."""

    host: str = "127.0.0.1"
    port: int = 4455
    password: str = field(default="", repr=False)
    source_name: str = ""
    save_dir: Path | None = None
    hotkey: str = DEFAULT_HOTKEY
    retry_attempts: int = 1
    retry_delay_seconds: float = 0.5
    previous_hotkey: str = DEFAULT_PREVIOUS_HOTKEY
    next_hotkey: str = DEFAULT_NEXT_HOTKEY

    def __post_init__(self) -> None:
        if not self.host.strip():
            raise OBSConfigurationError("OBS_HOST must not be empty.")
        if not 1 <= self.port <= 65535:
            raise OBSConfigurationError("OBS_PORT must be between 1 and 65535.")
        if not self.source_name.strip():
            raise OBSConfigurationError(
                "OBS_SOURCE is required; set it to the exact OBS source name."
            )
        if not self.hotkey.strip():
            raise OBSConfigurationError("CS2SA_HOTKEY must not be empty.")
        _validate_navigation_hotkey(
            self.previous_hotkey,
            "CS2SA_PREVIOUS_HOTKEY",
        )
        _validate_navigation_hotkey(self.next_hotkey, "CS2SA_NEXT_HOTKEY")
        configured_hotkeys = {
            _normalize_hotkey(self.hotkey),
            _normalize_hotkey(self.previous_hotkey),
            _normalize_hotkey(self.next_hotkey),
        }
        if len(configured_hotkeys) != 3:
            raise OBSConfigurationError("OBS capture and lineup hotkeys must be unique.")
        if self.retry_attempts < 0:
            raise OBSConfigurationError("Retry attempts cannot be negative.")
        if self.retry_delay_seconds < 0:
            raise OBSConfigurationError("Retry delay cannot be negative.")

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> "OBSSettings":
        """Create settings from OBS_* and CS2SA_* environment variables."""
        values = os.environ if environ is None else environ
        try:
            port = int(values.get("OBS_PORT", "4455"))
        except ValueError as exc:
            raise OBSConfigurationError("OBS_PORT must be an integer.") from exc

        save_dir_value = values.get("OBS_SAVE_DIR", "").strip()
        return cls(
            host=values.get("OBS_HOST", "127.0.0.1").strip(),
            port=port,
            password=values.get("OBS_PASSWORD", ""),
            source_name=values.get("OBS_SOURCE", "").strip(),
            save_dir=Path(save_dir_value) if save_dir_value else None,
            hotkey=values.get("CS2SA_HOTKEY", DEFAULT_HOTKEY).strip(),
            previous_hotkey=values.get(
                "CS2SA_PREVIOUS_HOTKEY",
                DEFAULT_PREVIOUS_HOTKEY,
            ).strip(),
            next_hotkey=values.get(
                "CS2SA_NEXT_HOTKEY",
                DEFAULT_NEXT_HOTKEY,
            ).strip(),
        )


@dataclass(frozen=True)
class CaptureResult:
    """Decoded BGR frame captured from OBS, with an optional saved path."""

    source_name: str
    image: np.ndarray
    saved_path: Path | None


class OBSRequestClient(Protocol):
    """Subset of obsws-python's request client used by this module."""

    def __enter__(self) -> "OBSRequestClient": ...

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None: ...

    def get_source_screenshot(
        self,
        name: str,
        img_format: str,
        width: int | None,
        height: int | None,
        quality: int,
    ) -> object: ...


ClientFactory = Callable[..., OBSRequestClient]


class OBSCapture:
    """Connect to OBS, request source screenshots, decode, and optionally save."""

    def __init__(
        self,
        settings: OBSSettings,
        client_factory: ClientFactory | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._client_factory = client_factory or _create_request_client
        self._sleeper = sleeper

    def capture_source(self) -> CaptureResult:
        """Capture the configured OBS source, retrying transient connection errors."""
        for attempt in range(self.settings.retry_attempts + 1):
            try:
                image = self._capture_once()
                saved_path = self._save_image(image) if self.settings.save_dir else None
                return CaptureResult(self.settings.source_name, image, saved_path)
            except OBSSourceError:
                raise
            except OBSConnectionError:
                if attempt >= self.settings.retry_attempts:
                    raise
                LOGGER.warning(
                    "OBS connection failed; retrying capture (%s/%s).",
                    attempt + 1,
                    self.settings.retry_attempts,
                )
                self._sleeper(self.settings.retry_delay_seconds)

        raise OBSConnectionError("OBS screenshot capture failed after retries.")

    def _capture_once(self) -> np.ndarray:
        try:
            with self._client_factory(
                host=self.settings.host,
                port=self.settings.port,
                password=self.settings.password,
                timeout=5,
            ) as client:
                response = client.get_source_screenshot(
                    self.settings.source_name,
                    "png",
                    None,
                    None,
                    -1,
                )
        except OBSSDKRequestError as exc:
            raise OBSSourceError(
                f"OBS could not capture source '{self.settings.source_name}'. "
                f"Check OBS_SOURCE and the OBS request error: {exc}"
            ) from exc
        except (OBSSDKError, OSError, TimeoutError, WebSocketException) as exc:
            raise OBSConnectionError(
                f"Could not connect to OBS WebSocket at "
                f"{self.settings.host}:{self.settings.port}: {exc}. "
                "Check that OBS is running, its WebSocket server is enabled, "
                "and the host, port, and password are correct."
            ) from exc

        image_data = getattr(response, "image_data", None)
        if not isinstance(image_data, str) or not image_data:
            raise OBSImageError(
                f"OBS returned no screenshot data for source "
                f"'{self.settings.source_name}'."
            )
        return decode_screenshot(image_data)

    def _save_image(self, image: np.ndarray) -> Path:
        save_dir = self.settings.save_dir
        if save_dir is None:
            raise OBSConfigurationError("No OBS screenshot save directory is configured.")
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
            filename = datetime.now().strftime("obs_capture_%Y%m%d_%H%M%S_%f.png")
            save_path = save_dir / filename
            if not cv2.imwrite(str(save_path), image):
                raise OBSImageError(f"Could not save OBS screenshot to '{save_path}'.")
        except (OSError, cv2.error) as exc:
            raise OBSImageError(
                f"Could not save OBS screenshot in '{save_dir}': {exc}"
            ) from exc
        return save_path


def decode_screenshot(image_data: str) -> np.ndarray:
    """Decode OBS Base64 image data (optionally with a data-URI prefix) to BGR."""
    encoded = image_data.strip()
    if encoded.startswith("data:"):
        header, separator, encoded = encoded.partition(",")
        if not separator or ";base64" not in header:
            raise OBSImageError("OBS screenshot has an invalid data-URI header.")
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise OBSImageError("OBS screenshot contains invalid Base64 data.") from exc

    try:
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise OBSImageError(f"OpenCV could not decode the OBS screenshot: {exc}") from exc
    if image is None or image.size == 0:
        raise OBSImageError("OBS returned image data that is not a valid screenshot.")
    return image


def _create_request_client(**kwargs: object) -> OBSRequestClient:
    """Create an obsws-python client lazily so file-only CLI use stays decoupled."""
    try:
        import obsws_python
    except ImportError as exc:
        raise OBSConfigurationError(
            "OBS support is not installed; run `python -m pip install -r requirements.txt`."
        ) from exc
    return obsws_python.ReqClient(**kwargs)
