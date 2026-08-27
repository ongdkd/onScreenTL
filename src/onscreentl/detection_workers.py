"""Background workers used by MainWindow for area and training capture."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from .area_detection import propose_translation_areas, suggestions_to_zones
from .capture import ScreenCapture
from .models import CaptureRegion, TranslationZone
from .ocr import PaddleOcrEngine
from .training_capture import save_training_screenshot
from .ui_detection import (
    DEFAULT_UI_MODEL,
    RoboflowUiDetector,
    UiDetectionError,
    ui_detections_to_suggestions,
)

class AreaDetectionWorker(QThread):
    """Capture once and propose local OCR-based areas away from the UI thread."""

    captured = Signal()
    status = Signal(str)
    detected = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        region: CaptureRegion,
        language: str,
        min_confidence: float,
        ocr_profile: str,
        roboflow_api_key: str = "",
        roboflow_model: str = DEFAULT_UI_MODEL,
    ) -> None:
        super().__init__()
        self.region = region
        self.language = language
        self.min_confidence = min_confidence
        self.ocr_profile = ocr_profile
        self.roboflow_api_key = roboflow_api_key.strip()
        self.roboflow_model = roboflow_model.strip() or DEFAULT_UI_MODEL

    def run(self) -> None:
        capture: ScreenCapture | None = None
        ocr: PaddleOcrEngine | None = None
        lines = None
        try:
            self.status.emit("Capturing the game screen once...")
            capture = ScreenCapture(self.region.monitor_index)
            frame = capture.grab(self.region.capture_tuple)
            if frame is None or frame.size == 0:
                raise RuntimeError("Windows could not capture the selected game display.")
            capture.close()
            capture = None
            self.captured.emit()
            if self.isInterruptionRequested():
                return
            if self.roboflow_api_key:
                self.status.emit("Detecting learned LOTM interface areas...")
                try:
                    detector = RoboflowUiDetector(
                        self.roboflow_api_key,
                        self.roboflow_model,
                        timeout_seconds=12.0,
                    )
                    detections = detector.detect(frame)
                    if detections:
                        self.status.emit(
                            "Checking learned areas against detected screen text..."
                        )
                        ocr = PaddleOcrEngine(
                            self.language,
                            self.min_confidence,
                            self.ocr_profile,
                        )
                        lines = ocr.recognize(frame)
                    learned = ui_detections_to_suggestions(
                        detections,
                        frame.shape[1],
                        frame.shape[0],
                        ocr_lines=lines,
                    )
                    if learned:
                        self.detected.emit(
                            suggestions_to_zones(
                                learned,
                                self.region,
                                frame.shape[1],
                                frame.shape[0],
                            )
                        )
                        return
                    self.status.emit(
                        "No reliable learned areas found; trying local OCR..."
                    )
                except (ValueError, UiDetectionError) as error:
                    self.status.emit(
                        f"Learned detector unavailable ({error}); trying local OCR..."
                    )
            self.status.emit("Loading OCR and detecting translation areas...")
            if ocr is None:
                ocr = PaddleOcrEngine(
                    self.language,
                    self.min_confidence,
                    self.ocr_profile,
                )
            if lines is None:
                lines = ocr.recognize(frame)
            if self.isInterruptionRequested():
                return
            suggestions = propose_translation_areas(
                lines,
                frame.shape[1],
                frame.shape[0],
            )
            zones = suggestions_to_zones(
                suggestions,
                self.region,
                frame.shape[1],
                frame.shape[0],
            )
            self.detected.emit(zones)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.close()


class AutomaticAreaDetectionWorker(QThread):
    """Periodically refresh temporary Roboflow areas while translation runs."""

    status = Signal(str)
    detected = Signal(object)

    def __init__(
        self,
        region: CaptureRegion,
        language: str,
        min_confidence: float,
        ocr_profile: str,
        roboflow_api_key: str,
        roboflow_model: str,
        interval_seconds: int,
    ) -> None:
        super().__init__()
        self.region = region
        self.language = language
        self.min_confidence = min_confidence
        self.ocr_profile = ocr_profile
        self.roboflow_api_key = roboflow_api_key.strip()
        self.roboflow_model = roboflow_model.strip() or DEFAULT_UI_MODEL
        self.interval_seconds = max(10, min(300, int(interval_seconds)))

    def run(self) -> None:
        capture: ScreenCapture | None = None
        ocr: PaddleOcrEngine | None = None
        try:
            detector = RoboflowUiDetector(
                self.roboflow_api_key,
                self.roboflow_model,
                timeout_seconds=12.0,
            )
            capture = ScreenCapture(self.region.monitor_index)
            while not self.isInterruptionRequested():
                frame = capture.grab(self.region.capture_tuple)
                if frame is None or frame.size == 0:
                    self.status.emit("Automatic UI scan could not capture the game.")
                else:
                    try:
                        detections = detector.detect(frame)
                        lines = None
                        if detections:
                            if ocr is None:
                                ocr = PaddleOcrEngine(
                                    self.language,
                                    self.min_confidence,
                                    self.ocr_profile,
                                )
                            lines = ocr.recognize(frame)
                        suggestions = ui_detections_to_suggestions(
                            detections,
                            frame.shape[1],
                            frame.shape[0],
                            ocr_lines=lines,
                        )
                        zones = suggestions_to_zones(
                            suggestions,
                            self.region,
                            frame.shape[1],
                            frame.shape[0],
                        )
                        automatic = [
                            replace(
                                zone,
                                name=zone.name.replace("Detected", "Auto", 1),
                                fixed=False,
                            )
                            for zone in zones
                        ]
                        self.detected.emit(automatic)
                        self.status.emit(
                            f"Automatic UI scan found {len(automatic)} area(s)."
                        )
                    except Exception as error:
                        self.status.emit(f"Automatic UI scan unavailable: {error}")
                self._wait_for_next_scan()
        except Exception as error:
            self.status.emit(f"Automatic UI scan unavailable: {error}")
        finally:
            if capture is not None:
                capture.close()

    def stop(self) -> None:
        self.requestInterruption()

    def _wait_for_next_scan(self) -> None:
        deadline = time.monotonic() + self.interval_seconds
        while not self.isInterruptionRequested():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.msleep(max(1, min(200, round(remaining * 1000))))


def _zone_signatures(zones: list[TranslationZone]) -> tuple[object, ...]:
    return tuple(
        (
            zone.region.capture_tuple,
            zone.region.monitor_index,
            zone.mode,
            zone.name,
            zone.enabled,
            zone.fixed,
        )
        for zone in zones
    )


class TrainingCaptureWorker(QThread):
    """Capture a clean frame and encode it without blocking the UI thread."""

    captured = Signal()
    saved = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        region: CaptureRegion,
        dataset_name: str,
        output_directory: Path | None = None,
    ) -> None:
        super().__init__()
        self.region = region
        self.dataset_name = dataset_name
        self.output_directory = output_directory

    def run(self) -> None:
        capture: ScreenCapture | None = None
        try:
            capture = ScreenCapture(self.region.monitor_index)
            frame = capture.grab(self.region.capture_tuple)
            if frame is None or frame.size == 0:
                raise RuntimeError(
                    "Windows could not capture the selected game display."
                )
            capture.close()
            capture = None
            self.captured.emit()
            if self.isInterruptionRequested():
                return
            path = save_training_screenshot(
                frame,
                self.dataset_name,
                output_directory=self.output_directory,
            )
            self.saved.emit(str(path))
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.close()



