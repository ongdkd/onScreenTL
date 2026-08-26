from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from statistics import median
from typing import Any

from .area_detection import AreaSuggestion
from .models import OcrLine

DEFAULT_UI_MODEL = "lord-of-mysteries-ui-detector/4"
_MODEL_ID = re.compile(r"^[a-zA-Z0-9_-]+/[1-9][0-9]*$")
_SUPPORTED_CLASS_MODES = {
    "dialogue": "dialogue",
    "menu_ui": "ui",
    "paragraph": "paragraph",
    "quest_list": "quest",
}
_CLASS_CONFIDENCE = {
    "dialogue": 0.45,
    "menu_ui": 0.50,
    "paragraph": 0.48,
    "quest_list": 0.45,
}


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


def ui_detections_to_suggestions(
    detections: list[UiDetection],
    frame_width: int,
    frame_height: int,
    max_areas: int = 8,
    ocr_lines: list[OcrLine] | None = None,
) -> list[AreaSuggestion]:
    """Filter learned UI boxes and remove boxes that substantially overlap.

    When OCR results are available they act as a second opinion.  The object
    detector is good at finding likely UI shapes but can mistake isolated NPC
    nameplates for a paragraph, or call a dense quest list a menu.  Text
    geometry is a much stronger signal for those two cases.
    """

    accepted: list[tuple[UiDetection, str, str]] = []
    for detection in sorted(
        detections, key=lambda item: item.confidence, reverse=True
    ):
        label = _normalized_label(detection.label)
        mode = _SUPPORTED_CLASS_MODES.get(label)
        if mode is None or detection.confidence < _CLASS_CONFIDENCE[label]:
            continue
        left, top, right, bottom = detection.box
        if (
            right - left < 20
            or bottom - top < 20
            or right <= 0
            or bottom <= 0
            or left >= frame_width
            or top >= frame_height
        ):
            continue
        if ocr_lines is not None:
            contained = _contained_ocr_lines(detection.box, ocr_lines)
            if not contained:
                continue
            if mode == "paragraph" and _looks_like_sparse_labels(
                detection.box, contained
            ):
                continue
            if mode == "ui" and _looks_like_dense_text_panel(contained):
                label = "quest_list"
                mode = "quest"
        candidate = (detection, label, mode)
        if any(_boxes_duplicate(detection.box, item[0].box) for item in accepted):
            continue
        accepted.append(candidate)
        if len(accepted) >= max_areas:
            break

    accepted.sort(key=lambda item: (item[0].box[1], item[0].box[0]))
    return [
        AreaSuggestion(
            detection.box,
            mode,
            0,
            label,
            detection.confidence * 100.0,
        )
        for detection, label, mode in accepted
    ]


def _contained_ocr_lines(
    box: tuple[int, int, int, int], lines: list[OcrLine]
) -> list[OcrLine]:
    """Return complete OCR boxes whose centre lies in a learned region."""

    left, top, right, bottom = box
    return [
        line
        for line in lines
        if line.text.strip()
        and left <= (line.box[0] + line.box[2]) / 2 <= right
        and top <= (line.box[1] + line.box[3]) / 2 <= bottom
    ]


def _looks_like_sparse_labels(
    box: tuple[int, int, int, int], lines: list[OcrLine]
) -> bool:
    """Detect a large false paragraph containing only isolated nameplates."""

    if not lines or len(lines) > 2:
        return False
    if any(len("".join(line.text.split())) > 8 for line in lines):
        return False
    heights = [max(1, line.box[3] - line.box[1]) for line in lines]
    text_area = sum(
        max(1, line.box[2] - line.box[0]) * max(1, line.box[3] - line.box[1])
        for line in lines
    )
    region_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    if len(lines) == 1:
        return text_area / region_area < 0.08
    ordered = sorted(lines, key=lambda line: (line.box[1], line.box[0]))
    vertical_gap = ordered[1].box[1] - ordered[0].box[3]
    return vertical_gap > median(heights) * 2.5 or text_area / region_area < 0.025


def _looks_like_dense_text_panel(lines: list[OcrLine]) -> bool:
    """Recognise quest/help prose that the detector labelled as menu UI."""

    if len(lines) < 4:
        return False
    ordered = sorted(lines, key=lambda line: (line.box[1], line.box[0]))
    heights = [max(1, line.box[3] - line.box[1]) for line in ordered]
    typical_height = float(median(heights))
    lengths = [len("".join(line.text.split())) for line in ordered]
    if sum(length >= 10 for length in lengths) < 2 and median(lengths) < 8:
        return False

    typical_left = float(median(line.box[0] for line in ordered))
    aligned = sum(
        abs(line.box[0] - typical_left) <= typical_height * 1.75
        for line in ordered
    )
    if aligned / len(ordered) < 0.65:
        return False

    close_gaps = sum(
        following.box[1] - previous.box[3] <= typical_height * 1.75
        for previous, following in zip(ordered, ordered[1:])
    )
    return close_gaps / max(1, len(ordered) - 1) >= 0.6


def _normalized_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.strip().casefold()).strip("_")


def _boxes_duplicate(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    if intersection <= 0:
        return False
    first_area = max(1, (first[2] - first[0]) * (first[3] - first[1]))
    second_area = max(1, (second[2] - second[0]) * (second[3] - second[1]))
    union = first_area + second_area - intersection
    return intersection / union >= 0.45 or intersection / min(
        first_area, second_area
    ) >= 0.80


class RoboflowUiDetector:
    """Small hosted-inference adapter for confirmed scans and evaluation."""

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
