"""Interchangeable sources of spoken dialogue text."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Protocol

from .audio import VoiceCaptionService
from .capture import frame_difference
from .models import OcrLine
from .ocr import PaddleOcrEngine
from .windows_live_captions import (
    LiveCaptionTextTracker,
    WindowsLiveCaptionsCapture,
    caption_text_from_lines,
)


@dataclass(frozen=True, slots=True)
class DialogueTranscript:
    text: str
    role: str
    label: str


class DialogueSource(Protocol):
    def start(self) -> None: ...

    def poll(self, now: float) -> DialogueTranscript | None: ...

    def stop(self) -> None: ...


class WhisperDialogueSource:
    """Translate direct WASAPI loopback audio into local Whisper text."""

    def __init__(
        self,
        language: str,
        model: str,
        status_callback: Callable[[str], None],
    ) -> None:
        self._service = VoiceCaptionService(
            language,
            model,
            status_callback=status_callback,
        )

    def start(self) -> None:
        self._service.start()

    def poll(self, now: float) -> DialogueTranscript | None:
        del now
        transcript = self._service.take_next()
        if transcript is None:
            return None
        return DialogueTranscript(transcript.text, "voice", "voice")

    def stop(self) -> None:
        self._service.stop()


class WindowsLiveCaptionsSource:
    """Read only new phrases from the visible Windows caption strip."""

    def __init__(
        self,
        ocr: PaddleOcrEngine,
        ocr_executor: ThreadPoolExecutor,
        status_callback: Callable[[str], None],
    ) -> None:
        self._ocr = ocr
        self._ocr_executor = ocr_executor
        self._status = status_callback
        self._capture = WindowsLiveCaptionsCapture()
        self._tracker = LiveCaptionTextTracker()
        self._ocr_future: Future[list[OcrLine]] | None = None
        self._text = ""
        self._reference: object | None = None
        self._last_ocr_at = float("-inf")
        self._next_scan_at = 0.0
        self._missing_announced = False

    def start(self) -> None:
        self._next_scan_at = time.monotonic()

    def poll(self, now: float) -> DialogueTranscript | None:
        self._collect_finished_ocr()
        spoken = self._tracker.observe(self._text, now)
        self._capture_if_due(now)
        if not spoken:
            return None
        return DialogueTranscript(spoken, "windows-caption", "Windows captions")

    def stop(self) -> None:
        self._ocr_future = None

    def _collect_finished_ocr(self) -> None:
        if self._ocr_future is None or not self._ocr_future.done():
            return
        try:
            self._text = caption_text_from_lines(self._ocr_future.result())
        except Exception:
            logging.exception("Windows Live Captions OCR failed")
        self._ocr_future = None

    def _capture_if_due(self, now: float) -> None:
        if self._ocr_future is not None or now < self._next_scan_at:
            return
        self._next_scan_at = now + 0.20
        frame = self._capture.grab()
        if frame is None:
            if not self._missing_announced:
                self._status(
                    "Windows Live Captions not found — press Win+Ctrl+L; "
                    "dialogue OCR is still active."
                )
                self._missing_announced = True
            self._next_scan_at = now + 1.0
            return
        if self._missing_announced:
            self._status("Windows Live Captions connected.")
        self._missing_announced = False
        difference = frame_difference(
            self._reference,
            frame,  # type: ignore[arg-type]
        )
        if difference < 1.0 and now - self._last_ocr_at < 2.0:
            return
        self._reference = frame.copy()
        self._last_ocr_at = now
        self._ocr_future = self._ocr_executor.submit(self._ocr.recognize, frame)
