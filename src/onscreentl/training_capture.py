from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import app_data_dir


def project_training_screenshot_directory() -> Path:
    """Return the repository image folder used by local detector training."""

    return Path(__file__).resolve().parents[2] / "image"


def training_screenshot_directory(
    dataset_name: str,
    root: Path | None = None,
) -> Path:
    """Return the local folder used for a training screenshot collection."""

    safe_name = _safe_component(dataset_name) or "general"
    return (root or app_data_dir()) / "training-screenshots" / safe_name


def save_training_screenshot(
    frame: Any,
    dataset_name: str,
    *,
    root: Path | None = None,
    output_directory: Path | None = None,
    captured_at: datetime | None = None,
) -> Path:
    """Encode one BGR/BGRA frame as a lossless PNG and return its path."""

    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("The captured training frame is empty.")
    cv2 = _opencv()
    image = frame[:, :, :3] if getattr(frame, "ndim", 0) == 3 else frame
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("OpenCV could not encode the training screenshot.")

    output_dir = (
        Path(output_directory)
        if output_directory is not None
        else training_screenshot_directory(dataset_name, root)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = (captured_at or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S_%f")
    prefix = f"{_safe_component(dataset_name)}_" if output_directory is not None else ""
    output = output_dir / f"{prefix}{timestamp}.png"
    output.write_bytes(encoded.tobytes())
    return output


def _safe_component(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().casefold())
    return normalized.strip("._-")[:80]


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is unavailable. Run Install.bat to install project dependencies."
        ) from error
    return cv2
