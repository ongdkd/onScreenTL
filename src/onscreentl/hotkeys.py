from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal


WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79


class GlobalHotkeys(QObject, QAbstractNativeEventFilter):
    toggle_requested = Signal()
    select_requested = Signal()
    scan_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._registered: list[int] = []

    def register(self) -> bool:
        user32 = ctypes.windll.user32
        mappings = ((1, VK_F8), (2, VK_F9), (3, VK_F10))
        for hotkey_id, virtual_key in mappings:
            if user32.RegisterHotKey(None, hotkey_id, MOD_NOREPEAT, virtual_key):
                self._registered.append(hotkey_id)
        return len(self._registered) == len(mappings)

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
            self.toggle_requested.emit()
        elif msg.wParam == 2:
            self.select_requested.emit()
        elif msg.wParam == 3:
            self.scan_requested.emit()
        return True, 0
