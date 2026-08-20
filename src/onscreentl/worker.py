from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QThread, Signal

from .capture import ScreenCapture, frame_difference
from .config import AppConfig
from .models import OcrLine, OverlayLine, TranslationZone
from .ocr import PaddleOcrEngine
from .translation import TranslationError, Translator


class TranslationWorker(QThread):
    status = Signal(str)
    translated = Signal(int, object, str, str)
    failed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._stop_event = threading.Event()
        self._scan_event = threading.Event()
        self._zone_state_lock = threading.Lock()
        self._enabled_zones = [zone.enabled for zone in config.zones]

    def stop(self) -> None:
        self._stop_event.set()

    def scan_now(self) -> None:
        self._scan_event.set()

    def set_zone_enabled(self, zone_index: int, enabled: bool) -> None:
        with self._zone_state_lock:
            if 0 <= zone_index < len(self._enabled_zones):
                self._enabled_zones[zone_index] = bool(enabled)
        if enabled:
            self.scan_now()

    def _zone_enabled(self, zone_index: int) -> bool:
        with self._zone_state_lock:
            return (
                0 <= zone_index < len(self._enabled_zones)
                and self._enabled_zones[zone_index]
            )

    def run(self) -> None:
        if not self.config.zones:
            self.failed.emit("Add at least one translation area first.")
            return

        captures: dict[int, ScreenCapture] = {}
        translator = None
        try:
            self.status.emit("Loading OCR model (the first run downloads it)...")
            ocr = PaddleOcrEngine(
                self.config.source_language,
                self.config.min_confidence,
                self.config.ocr_profile,
            )
            translator = Translator(
                self.config.translator,
                self.config.source_language,
                self.config.deepl_api_key,
            )
            for monitor_index in {zone.region.monitor_index for zone in self.config.zones}:
                captures[monitor_index] = ScreenCapture(monitor_index)
            self.status.emit(f"Watching {len(self.config.zones)} translation area(s)")
            previous_frames: list[object | None] = [None] * len(self.config.zones)

            while not self._stop_event.is_set():
                force = self._scan_event.is_set()
                self._scan_event.clear()
                for zone_index, zone in enumerate(self.config.zones):
                    if self._stop_event.is_set():
                        break
                    if not self._zone_enabled(zone_index):
                        continue
                    capture = captures[zone.region.monitor_index]
                    frame = capture.grab(zone.region.capture_tuple)
                    if frame is not None:
                        difference = frame_difference(previous_frames[zone_index], frame)
                        previous_frames[zone_index] = frame.copy()
                        if force or difference >= self.config.change_threshold:
                            self._process_frame(zone_index, zone, ocr, translator, frame)
                self._stop_event.wait(self.config.scan_interval_ms / 1000)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            for capture in captures.values():
                capture.close()
            if translator is not None:
                translator.close()
            self.status.emit("Stopped")

    def _process_frame(
        self,
        zone_index: int,
        zone: TranslationZone,
        ocr: PaddleOcrEngine,
        translator: Translator,
        frame: object,
    ) -> None:
        self.status.emit("Reading changed text...")
        lines = ocr.recognize(frame)  # type: ignore[arg-type]
        if not lines:
            self.translated.emit(zone_index, [], "", "")
            self.status.emit(f"Watching — no text found in {zone.name}")
            return

        try:
            if zone.mode == "dialogue":
                overlay, source, english = self._translate_dialogue(lines, translator)
            else:
                overlay, source, english = self._translate_ui(lines, translator)
        except TranslationError as exc:
            self.failed.emit(str(exc))
            return
        self.translated.emit(zone_index, overlay, source, english)
        self.status.emit(f"Watching — translated {len(lines)} line(s) in {zone.name}")

    def _translate_dialogue(
        self, lines: list[OcrLine], translator: Translator
    ) -> tuple[list[OverlayLine], str, str]:
        source = "\n".join(line.text for line in lines)
        english = translator.translate(source)
        left = min(line.box[0] for line in lines)
        top = min(line.box[1] for line in lines)
        right = max(line.box[2] for line in lines)
        bottom = max(line.box[3] for line in lines)
        return [OverlayLine((left, top, right, bottom), english)], source, english

    def _translate_ui(
        self, lines: list[OcrLine], translator: Translator
    ) -> tuple[list[OverlayLine], str, str]:
        unique_texts = list(dict.fromkeys(line.text for line in lines))
        with ThreadPoolExecutor(max_workers=min(4, len(unique_texts))) as pool:
            translations = dict(zip(unique_texts, pool.map(translator.translate, unique_texts)))
        overlay: list[OverlayLine] = []
        english_lines: list[str] = []
        for line in lines:
            english = translations.get(line.text, "")
            if english:
                overlay.append(OverlayLine(line.box, english))
                english_lines.append(english)
        return overlay, "\n".join(line.text for line in lines), "\n".join(english_lines)
