from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal


WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000
MOD_SHIFT = 0x0004
MOD_CONTROL = 0x0002
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79
VK_F11 = 0x7A
VK_F12 = 0x7B
VK_UP = 0x26
VK_DOWN = 0x28


class _HotkeySignals(QObject):
    toggle_requested = Signal()
    select_requested = Signal()
    scan_requested = Signal()
    preset_requested = Signal()
    previous_preset_requested = Signal()
    training_capture_requested = Signal()


class GlobalHotkeys(QAbstractNativeEventFilter):
    def __init__(self) -> None:
        super().__init__()
        self._signals = _HotkeySignals()
        self._registered: list[int] = []
        self.failed_shortcuts: list[str] = []

    @property
    def toggle_requested(self):
        return self._signals.toggle_requested

    @property
    def select_requested(self):
        return self._signals.select_requested

    @property
    def scan_requested(self):
        return self._signals.scan_requested

    @property
    def preset_requested(self):
        return self._signals.preset_requested

    @property
    def previous_preset_requested(self):
        return self._signals.previous_preset_requested

    @property
    def training_capture_requested(self):
        return self._signals.training_capture_requested

    def register(self) -> bool:
        user32 = ctypes.windll.user32
        mappings = (
            (1, MOD_NOREPEAT, VK_F8, "F8"),
            (2, MOD_NOREPEAT, VK_F9, "F9"),
            (3, MOD_NOREPEAT, VK_F10, "F10"),
            (4, MOD_NOREPEAT, VK_F11, "F11"),
            (
                5,
                MOD_NOREPEAT | MOD_CONTROL | MOD_SHIFT,
                VK_UP,
                "Ctrl+Shift+Up",
            ),
            (
                6,
                MOD_NOREPEAT | MOD_CONTROL | MOD_SHIFT,
                VK_DOWN,
                "Ctrl+Shift+Down",
            ),
            (
                7,
                MOD_NOREPEAT | MOD_CONTROL | MOD_SHIFT,
                VK_F12,
                "Ctrl+Shift+F12",
            ),
        )
        self.failed_shortcuts = []
        for hotkey_id, modifiers, virtual_key, label in mappings:
            if user32.RegisterHotKey(None, hotkey_id, modifiers, virtual_key):
                self._registered.append(hotkey_id)
            else:
                self.failed_shortcuts.append(label)
        return not self.failed_shortcuts

    def unregister(self) -> None:
        user32 = ctypes.windll.user32
        for hotkey_id in self._registered:
            user32.UnregisterHotKey(None, hotkey_id)
        self._registered.clear()

    def nativeEventFilter(self, event_type: bytes, message: int) -> tuple[bool, int]:
        try:
            msg = wintypes.MSG.from_address(int(message))
        except (TypeError, ValueError):
            return False, 0
        if msg.message != WM_HOTKEY:
            return False, 0
        if msg.wParam == 1:
            self._signals.toggle_requested.emit()
        elif msg.wParam == 2:
            self._signals.select_requested.emit()
        elif msg.wParam == 3:
            self._signals.scan_requested.emit()
        elif msg.wParam == 4:
            self._signals.preset_requested.emit()
        elif msg.wParam == 5:
            self._signals.previous_preset_requested.emit()
        elif msg.wParam == 6:
            self._signals.preset_requested.emit()
        elif msg.wParam == 7:
            self._signals.training_capture_requested.emit()
        return True, 0
