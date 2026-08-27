"""Read Windows 11 Live Captions without opening another audio stream."""

from __future__ import annotations

import ctypes
import os
import re
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np

from .models import OcrLine


_LIVE_CAPTION_PROCESSES = {"livecaptions.exe"}
_LIVE_CAPTION_HOST_PROCESSES = {
    "applicationframehost.exe",
    "cbsapp.exe",
    "shellexperiencehost.exe",
}
_LIVE_CAPTION_TITLES = (
    "live captions",
    "live caption",
    "实时字幕",
    "即時字幕",
    "ライブ キャプション",
    "라이브 캡션",
)
_CAPTION_UI_LABELS = {
    "live captions",
    "live caption",
    "实时字幕",
    "即時字幕",
    "ライブキャプション",
    "ライブ キャプション",
    "라이브 캡션",
}


@dataclass(frozen=True, slots=True)
class LiveCaptionsWindow:
    hwnd: int
    title: str
    process_name: str
    rect: tuple[int, int, int, int]


def find_live_captions_window() -> LiveCaptionsWindow | None:
    """Return the visible Windows Live Captions window, if it is open."""

    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32
    matches: list[LiveCaptionsWindow] = []
    enum_proc_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HWND,
        wintypes.LPARAM,
    )

    @enum_proc_type
    def visit(hwnd: int, _parameter: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title_length = user32.GetWindowTextLengthW(hwnd)
        title_buffer = ctypes.create_unicode_buffer(max(1, title_length + 1))
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        title = title_buffer.value.strip()

        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        process_name = _process_name(process_id.value)
        folded_title = title.casefold()
        title_matches = folded_title in _LIVE_CAPTION_TITLES
        folded_process = process_name.casefold()
        if folded_process not in _LIVE_CAPTION_PROCESSES and not (
            title_matches and folded_process in _LIVE_CAPTION_HOST_PROCESSES
        ):
            return True

        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        bounds = (rect.left, rect.top, rect.right, rect.bottom)
        if bounds[2] - bounds[0] < 240 or bounds[3] - bounds[1] < 48:
            return True
        matches.append(
            LiveCaptionsWindow(int(hwnd), title, process_name, bounds)
        )
        return True

    user32.EnumWindows(visit, 0)
    return matches[0] if matches else None


class WindowsLiveCaptionsCapture:
    """Capture only the text portion of the Live Captions window."""

    def __init__(self) -> None:
        self._window: LiveCaptionsWindow | None = None
        self.last_error = ""

    @property
    def window_found(self) -> bool:
        return self._window is not None

    def grab(self) -> np.ndarray | None:
        self.last_error = ""
        window = self._current_window()
        if window is None:
            self.last_error = "Windows Live Captions is not open"
            return None
        try:
            from PIL import ImageGrab

            image = ImageGrab.grab(bbox=window.rect, all_screens=True)
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            self._window = None
            self.last_error = str(exc)
            return None

        left, top, right, bottom = caption_content_box(
            rgb.shape[1],
            rgb.shape[0],
        )
        content = rgb[top:bottom, left:right]
        if content.size == 0:
            self.last_error = "Live Captions text area is empty"
            return None
        return np.ascontiguousarray(content[:, :, ::-1])

    def _current_window(self) -> LiveCaptionsWindow | None:
        if self._window is not None and os.name == "nt":
            user32 = ctypes.windll.user32
            if user32.IsWindow(self._window.hwnd) and user32.IsWindowVisible(
                self._window.hwnd
            ):
                rect = wintypes.RECT()
                if user32.GetWindowRect(self._window.hwnd, ctypes.byref(rect)):
                    self._window = LiveCaptionsWindow(
                        self._window.hwnd,
                        self._window.title,
                        self._window.process_name,
                        (rect.left, rect.top, rect.right, rect.bottom),
                    )
                    return self._window
        self._window = find_live_captions_window()
        return self._window


def caption_content_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Exclude Live Captions window chrome while retaining wrapped text."""

    left = min(max(10, round(width * 0.035)), max(10, width // 5))
    right_margin = min(max(72, round(width * 0.14)), max(72, width // 3))
    top = min(max(4, round(height * 0.08)), max(4, height // 4))
    bottom_margin = min(max(4, round(height * 0.06)), max(4, height // 5))
    return (
        left,
        top,
        max(left + 20, width - right_margin),
        max(top + 20, height - bottom_margin),
    )


def caption_text_from_lines(lines: list[OcrLine]) -> str:
    """Combine caption OCR rows and remove Windows caption-window labels."""

    parts: list[str] = []
    for line in sorted(lines, key=lambda item: (item.box[1], item.box[0])):
        text = re.sub(r"\s+", " ", line.text).strip()
        if not text or text.casefold() in _CAPTION_UI_LABELS:
            continue
        if not parts or parts[-1] != text:
            parts.append(text)
    return " ".join(parts)


class LiveCaptionTextTracker:
    """Wait briefly for partial captions and emit only newly spoken text."""

    def __init__(self, settle_seconds: float = 0.22) -> None:
        self.settle_seconds = max(0.0, settle_seconds)
        self._candidate = ""
        self._candidate_since = 0.0
        self._last_full_text = ""
        self._last_emitted = ""

    def observe(self, text: str, now: float) -> str | None:
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            if self._candidate:
                self._candidate = ""
                self._candidate_since = now
            elif now - self._candidate_since >= self.settle_seconds:
                self._last_full_text = ""
                self._last_emitted = ""
            return None
        if normalized != self._candidate:
            self._candidate = normalized
            self._candidate_since = now
            return None
        if now - self._candidate_since < self.settle_seconds:
            return None

        spoken = caption_delta(self._last_full_text, normalized)
        self._last_full_text = normalized
        if not spoken or spoken == self._last_emitted:
            return None
        self._last_emitted = spoken
        return spoken


def caption_delta(previous: str, current: str) -> str:
    """Return the newly added portion of a rolling Live Captions buffer."""

    previous = previous.strip()
    current = current.strip()
    if not current or current == previous:
        return ""
    if not previous:
        return current
    if current.startswith(previous):
        return current[len(previous) :].strip()

    maximum = min(len(previous), len(current))
    for overlap in range(maximum, 1, -1):
        if previous[-overlap:] == current[:overlap]:
            return current[overlap:].strip()
    return current


def _process_name(process_id: int) -> str:
    if not process_id or os.name != "nt":
        return ""
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    process = kernel32.OpenProcess(0x1000, False, process_id)
    if not process:
        return ""
    try:
        path_buffer = ctypes.create_unicode_buffer(32768)
        path_length = wintypes.DWORD(len(path_buffer))
        if kernel32.QueryFullProcessImageNameW(
            process,
            0,
            path_buffer,
            ctypes.byref(path_length),
        ):
            return os.path.basename(path_buffer.value)
        return ""
    finally:
        kernel32.CloseHandle(process)
