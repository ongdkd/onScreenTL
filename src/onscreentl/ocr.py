from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

import numpy as np

from .models import OcrLine


class PaddleOcrEngine:
    PROFILES = {
        # Tiny detection is quick; small recognition keeps Japanese kana/kanji accurate.
        "fast": ("PP-OCRv6_tiny_det", "PP-OCRv6_small_rec", 640),
        "balanced": ("PP-OCRv6_small_det", "PP-OCRv6_small_rec", 960),
        "accurate": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec", 1280),
    }

    def __init__(
        self,
        language: str,
        min_confidence: float = 0.55,
        profile: str = "fast",
    ) -> None:
        from paddleocr import PaddleOCR

        self.min_confidence = min_confidence
        detection_model, recognition_model, side_limit = self.PROFILES.get(
            profile, self.PROFILES["fast"]
        )
        self._ocr = PaddleOCR(
            lang=language,
            text_detection_model_name=detection_model,
            text_recognition_model_name=recognition_model,
            text_recognition_batch_size=8,
            text_det_limit_side_len=side_limit,
            text_det_limit_type="max",
            text_rec_score_thresh=min_confidence,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            # Four inference threads keep games responsive on typical desktop
            # CPUs. Paddle can otherwise occupy eight cores continuously when
            # several large translation zones are active.
            cpu_threads=max(2, min(4, os.cpu_count() or 4)),
        )

    def recognize(self, frame: np.ndarray) -> list[OcrLine]:
        if hasattr(self._ocr, "predict"):
            raw = self._ocr.predict(frame)
            lines = parse_paddle_v3(raw)
        else:
            raw = self._ocr.ocr(frame, cls=False)
            lines = parse_paddle_v2(raw)
        return [
            line
            for line in lines
            if line.confidence >= self.min_confidence and contains_cjk(line.text)
        ]


def contains_cjk(text: str) -> bool:
    return any(
        "\u3040" <= char <= "\u30ff"
        or "\u3400" <= char <= "\u4dbf"
        or "\u4e00" <= char <= "\u9fff"
        or "\uf900" <= char <= "\ufaff"
        for char in text
    )


def parse_paddle_v3(raw_results: Iterable[Any]) -> list[OcrLine]:
    lines: list[OcrLine] = []
    for result in raw_results:
        data = _result_to_dict(result)
        payload = data.get("res", data)
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores", [])
        boxes = payload.get("rec_boxes")
        polygons = payload.get("rec_polys")
        if polygons is None:
            polygons = payload.get("dt_polys")
        for index, text in enumerate(texts):
            score = _at(scores, index, 0.0)
            shape = _at(boxes, index, None) if boxes is not None else _at(polygons, index, None)
            box = _to_box(shape)
            if box is not None and str(text).strip():
                lines.append(OcrLine(box, str(text).strip(), float(score)))
    return sorted(lines, key=lambda line: (line.box[1], line.box[0]))


def parse_paddle_v2(raw_results: Any) -> list[OcrLine]:
    lines: list[OcrLine] = []
    pages = raw_results or []
    for page in pages:
        for item in page or []:
            try:
                polygon, recognition = item
                text, score = recognition
            except (TypeError, ValueError):
                continue
            box = _to_box(polygon)
            if box is not None and str(text).strip():
                lines.append(OcrLine(box, str(text).strip(), float(score)))
    return sorted(lines, key=lambda line: (line.box[1], line.box[0]))


def _result_to_dict(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _at(values: Any, index: int, default: Any) -> Any:
    try:
        return values[index]
    except (IndexError, KeyError, TypeError):
        return default


def _to_box(shape: Any) -> tuple[int, int, int, int] | None:
    if shape is None:
        return None
    points = np.asarray(shape)
    if points.size < 4:
        return None
    if points.ndim == 1 and points.size >= 4:
        left, top, right, bottom = points[:4]
    else:
        left = points[:, 0].min()
        top = points[:, 1].min()
        right = points[:, 0].max()
        bottom = points[:, 1].max()
    return (int(left), int(top), int(right), int(bottom))
