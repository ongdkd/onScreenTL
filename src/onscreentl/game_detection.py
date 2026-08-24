from __future__ import annotations

import ctypes
import os
import re
from ctypes import wintypes
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameWindow:
    hwnd: int
    title: str
    process_name: str
    executable: str
    client_rect: tuple[int, int, int, int]

    @property
    def label(self) -> str:
        return f"{self.title} — {self.process_name}" if self.process_name else self.title


_GAME_SIGNATURES = {
    "lotm": (
        "lord of mysteries",
        "lordofmysteries",
        "lotm",
        "诡秘之主",
        "诡秘",
    ),
}


def detect_foreground_game_profile() -> str:
    """Return a known glossary profile from the foreground window on Windows."""

    if os.name != "nt":
        return "general"
    window_title, process_name = _foreground_window_identity()
    return profile_for_window_identity(window_title, process_name)


def list_game_windows() -> list[GameWindow]:
    """Return visible, non-minimized application windows suitable for capture."""

    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    current_process_id = os.getpid()
    windows: list[GameWindow] = []

    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @enum_proc_type
    def visit(hwnd: int, _parameter: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title_length = user32.GetWindowTextLengthW(hwnd)
        if title_length <= 0:
            return True
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        title = title_buffer.value.strip()
        if not title:
            return True

        process_id = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
        if not process_id.value or process_id.value == current_process_id:
            return True

        client = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        if not user32.GetClientRect(hwnd, ctypes.byref(client)):
            return True
        if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return True
        width = client.right - client.left
        height = client.bottom - client.top
        if width < 160 or height < 120:
            return True

        executable = _process_executable(process_id.value)
        process_name = os.path.basename(executable) if executable else ""
        windows.append(
            GameWindow(
                int(hwnd),
                title,
                process_name,
                executable,
                (origin.x, origin.y, origin.x + width, origin.y + height),
            )
        )
        return True

    user32.EnumWindows(visit, 0)
    return sorted(windows, key=lambda window: (window.title.casefold(), window.process_name.casefold()))


def find_game_window(
    windows: list[GameWindow], executable: str, title: str = ""
) -> GameWindow | None:
    """Find a saved game target, preferring its full executable path."""

    normalized_executable = os.path.normcase(os.path.normpath(executable)) if executable else ""
    if normalized_executable:
        for window in windows:
            if window.executable and os.path.normcase(os.path.normpath(window.executable)) == normalized_executable:
                return window
        saved_name = os.path.basename(normalized_executable).casefold()
        for window in windows:
            if window.process_name.casefold() == saved_name:
                return window
    folded_title = title.strip().casefold()
    if folded_title:
        for window in windows:
            if window.title.casefold() == folded_title:
                return window
    return None


def profile_for_window_identity(window_title: str, process_name: str = "") -> str:
    identity = f"{window_title}\n{process_name}".casefold()
    for profile, signatures in _GAME_SIGNATURES.items():
        for signature in signatures:
            folded = signature.casefold()
            if folded == "lotm":
                if re.search(r"(?<![a-z0-9])lotm(?![a-z0-9])", identity):
                    return profile
            elif folded in identity:
                return profile
    return "general"


def _foreground_window_identity() -> tuple[str, str]:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetForegroundWindow.restype = wintypes.HWND
    kernel32.OpenProcess.restype = wintypes.HANDLE
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return "", ""

    title_length = user32.GetWindowTextLengthW(hwnd)
    title_buffer = ctypes.create_unicode_buffer(max(1, title_length + 1))
    user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))

    process_id = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
    if not process_id.value:
        return title_buffer.value, ""

    return title_buffer.value, os.path.basename(_process_executable(process_id.value))


def _process_executable(process_id: int) -> str:
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    process = kernel32.OpenProcess(0x1000, False, process_id)
    if not process:
        return ""
    try:
        path_buffer = ctypes.create_unicode_buffer(32768)
        path_length = wintypes.DWORD(len(path_buffer))
        if kernel32.QueryFullProcessImageNameW(
            process, 0, path_buffer, ctypes.byref(path_length)
        ):
            return path_buffer.value
        return ""
    finally:
        kernel32.CloseHandle(process)
