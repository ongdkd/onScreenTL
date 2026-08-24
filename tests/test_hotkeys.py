from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QWidget

from onscreentl.hotkeys import GlobalHotkeys, WM_HOTKEY
import onscreentl.hotkeys as hotkeys_module


def test_registration_reports_exact_shortcut_failures(monkeypatch) -> None:
    class FakeUser32:
        registered: list[int] = []
        unregistered: list[int] = []

        def RegisterHotKey(
            self,
            _window: object,
            hotkey_id: int,
            _modifiers: int,
            _virtual_key: int,
        ) -> bool:
            if hotkey_id in {2, 5}:
                return False
            self.registered.append(hotkey_id)
            return True

        def UnregisterHotKey(self, _window: object, hotkey_id: int) -> None:
            self.unregistered.append(hotkey_id)

    user32 = FakeUser32()
    monkeypatch.setattr(
        hotkeys_module.ctypes,
        "windll",
        SimpleNamespace(user32=user32),
    )
    hotkeys = GlobalHotkeys()

    assert not hotkeys.register()
    assert hotkeys.failed_shortcuts == ["F9", "Ctrl+Shift+Up"]
    hotkeys.unregister()
    assert user32.unregistered == [1, 3, 4, 6, 7]


def test_native_hotkey_messages_emit_the_expected_actions() -> None:
    hotkeys = GlobalHotkeys()
    actions: list[str] = []
    hotkeys.toggle_requested.connect(lambda: actions.append("toggle"))
    hotkeys.select_requested.connect(lambda: actions.append("select"))
    hotkeys.scan_requested.connect(lambda: actions.append("scan"))
    hotkeys.preset_requested.connect(lambda: actions.append("next"))
    hotkeys.previous_preset_requested.connect(lambda: actions.append("previous"))
    hotkeys.training_capture_requested.connect(lambda: actions.append("capture"))

    for hotkey_id in (1, 2, 3, 4, 5, 6, 7):
        message = wintypes.MSG()
        message.message = WM_HOTKEY
        message.wParam = hotkey_id
        handled, _result = hotkeys.nativeEventFilter(
            b"windows_dispatcher_MSG",
            ctypes.addressof(message),
        )
        assert handled

    assert actions == [
        "toggle",
        "select",
        "scan",
        "next",
        "previous",
        "next",
        "capture",
    ]


def test_qt_native_event_filter_receives_windows_hotkey_message() -> None:
    app = QApplication.instance() or QApplication([])
    hotkeys = GlobalHotkeys()
    actions: list[str] = []
    hotkeys.toggle_requested.connect(lambda: actions.append("toggle"))
    app.installNativeEventFilter(hotkeys)
    window = QWidget()
    window.show()
    loop = QEventLoop()

    QTimer.singleShot(
        20,
        lambda: ctypes.windll.user32.PostThreadMessageW(
            ctypes.windll.kernel32.GetCurrentThreadId(),
            WM_HOTKEY,
            1,
            0,
        ),
    )
    QTimer.singleShot(200, loop.quit)
    loop.exec()

    app.removeNativeEventFilter(hotkeys)
    window.close()
    assert actions == ["toggle"]
