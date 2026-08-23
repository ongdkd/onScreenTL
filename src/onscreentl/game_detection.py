from __future__ import annotations

import ctypes
import os
import re
from ctypes import wintypes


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

    process_query_limited_information = 0x1000
    process = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id.value,
    )
    if not process:
        return title_buffer.value, ""
    try:
        path_buffer = ctypes.create_unicode_buffer(32768)
        path_length = wintypes.DWORD(len(path_buffer))
        if kernel32.QueryFullProcessImageNameW(
            process,
            0,
            path_buffer,
            ctypes.byref(path_length),
        ):
            process_name = os.path.basename(path_buffer.value)
        else:
            process_name = ""
    finally:
        kernel32.CloseHandle(process)
    return title_buffer.value, process_name