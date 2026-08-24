from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_UI_MODEL = "game-ui-detection-cjldj/1"
_MODEL_ID = re.compile(r"^[a-zA-Z0-9_-]+/[1-9][0-9]*$")


@dataclass(frozen=True, slots=True)
class UiDetection:
    box: tuple[int, int, int, int]
    label: str
    confidence: float


class UiDetectionError(RuntimeError):
    pass


def parse_roboflow_detections(
    response: dict[str, Any], image_width: int, image_height: int
) -> list[UiDetection]:
    detections: list[UiDetection] = []
    predictions = response.get("predictions", [])
    if not isinstance(predictions, list):
        return detections
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        try:
            center_x = float(prediction["x"])
            center_y = float(prediction["y"])
            width = float(prediction["width"])
            height = float(prediction["height"])
            confidence = float(prediction["confidence"])
            label = str(prediction["class"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        left = max(0, min(image_width, round(center_x - width / 2)))
        top = max(0, min(image_height, round(center_y - height / 2)))
        right = max(0, min(image_width, round(center_x + width / 2)))
        bottom = max(0, min(image_height, round(center_y + height / 2)))
        if not label or right <= left or bottom <= top:
            continue
        detections.append(UiDetection((left, top, right, bottom), label, confidence))
    return sorted(detections, key=lambda item: item.confidence, reverse=True)


class RoboflowUiDetector:
    """Small hosted-inference adapter used only by the opt-in evaluation tool."""

    def __init__(
        self,
        api_key: str,
        model_id: str = DEFAULT_UI_MODEL,
        confidence: float = 0.4,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A Roboflow API key is required.")
        if not _MODEL_ID.fullmatch(model_id.strip()):
            raise ValueError("Model ID must use the format project-slug/version.")
        self.api_key = api_key.strip()
        self.model_id = model_id.strip()
        self.confidence = max(0.01, min(0.99, float(confidence)))
        self.timeout_seconds = max(1.0, float(timeout_seconds))

    def detect(self, frame: Any) -> list[UiDetection]:
        cv2 = _opencv()
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("Expected a BGR or BGRA image.")
        image = frame[:, :, :3]
        success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not success:
            raise UiDetectionError("Could not encode the screenshot.")
        project, version = self.model_id.rsplit("/", 1)
        query = urllib.parse.urlencode(
            {"api_key": self.api_key, "confidence": self.confidence, "format": "json"}
        )
        request = urllib.request.Request(
            f"https://detect.roboflow.com/{project}/{version}?{query}",
            data=base64.b64encode(encoded.tobytes()),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise UiDetectionError(
                f"Roboflow returned HTTP {error.code}: {detail or error.reason}"
            ) from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise UiDetectionError(f"Roboflow inference failed: {error}") from error
        if not isinstance(payload, dict):
            raise UiDetectionError("Roboflow returned an unexpected response.")
        return parse_roboflow_detections(payload, image.shape[1], image.shape[0])


def draw_ui_detections(frame: Any, detections: list[UiDetection]) -> Any:
    cv2 = _opencv()
    annotated = frame.copy()
    for detection in detections:
        left, top, right, bottom = detection.box
        cv2.rectangle(annotated, (left, top), (right, bottom), (36, 220, 120), 2)
        caption = f"{detection.label} {detection.confidence:.0%}"
        cv2.putText(
            annotated,
            caption,
            (left, max(18, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (36, 220, 120),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise UiDetectionError(
            "OpenCV is unavailable. Run Install.bat to install the project dependencies."
        ) from error
    return cv2
