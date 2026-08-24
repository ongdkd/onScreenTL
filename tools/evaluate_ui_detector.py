from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from onscreentl.ui_detection import (
    DEFAULT_UI_MODEL,
    RoboflowUiDetector,
    UiDetectionError,
    draw_ui_detections,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the experimental Roboflow game UI detector on one screenshot."
    )
    parser.add_argument("image", type=Path, help="Game screenshot to analyze")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ROBOFLOW_API_KEY", ""),
        help="Roboflow API key (prefer the ROBOFLOW_API_KEY environment variable)",
    )
    parser.add_argument("--model", default=DEFAULT_UI_MODEL)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()

    frame = cv2.imread(str(arguments.image), cv2.IMREAD_COLOR)
    if frame is None:
        parser.error(f"Could not read image: {arguments.image}")
    if not arguments.api_key:
        parser.error("Set ROBOFLOW_API_KEY or pass --api-key.")

    try:
        detector = RoboflowUiDetector(
            arguments.api_key, arguments.model, arguments.confidence
        )
        started = time.perf_counter()
        detections = detector.detect(frame)
        elapsed_ms = round((time.perf_counter() - started) * 1000)
    except (ValueError, UiDetectionError) as error:
        print(f"UI detection failed: {error}", file=sys.stderr)
        return 1

    output = arguments.output or arguments.image.with_name(
        f"{arguments.image.stem}.ui-detected.jpg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), draw_ui_detections(frame, detections)):
        print(f"Could not write annotation: {output}", file=sys.stderr)
        return 1
    report_path = output.with_suffix(".json")
    report_path.write_text(
        json.dumps(
            {
                "model": arguments.model,
                "elapsed_ms": elapsed_ms,
                "image_width": frame.shape[1],
                "image_height": frame.shape[0],
                "detections": [asdict(item) for item in detections],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Detected {len(detections)} UI element(s) in {elapsed_ms} ms.")
    print(f"Annotated image: {output}")
    print(f"JSON report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
