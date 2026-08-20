from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from .config import AppConfig, app_data_dir
from .hotkeys import GlobalHotkeys
from .ui import MainWindow


STYLE = """
QWidget { color: #e5e7eb; font-family: "Segoe UI"; font-size: 10pt; }
QMainWindow, QWidget#centralwidget { background: #0b1020; }
QDialog { background: #0b1020; }
QLabel#title { font-size: 25pt; font-weight: 700; color: #f8fafc; }
QLabel#dialogTitle { font-size: 18pt; font-weight: 700; color: #f8fafc; }
QLabel#muted { color: #94a3b8; }
QLabel#fieldLabel { color: #cbd5e1; font-size: 9pt; }
QLabel#section { font-size: 12pt; font-weight: 600; color: #f8fafc; }
QFrame#card { border: 1px solid #26334f; border-radius: 12px; background: #11182a; }
QComboBox, QLineEdit, QSpinBox, QTextEdit, QTableWidget {
    background: #080d19; border: 1px solid #334155; border-radius: 7px; padding: 7px;
    selection-background-color: #2563eb;
}
QTableWidget { padding: 0; gridline-color: transparent; }
QTableWidget::item { padding: 7px 9px; border-bottom: 1px solid #172033; }
QTableWidget::item:selected { background: #173b78; color: #f8fafc; }
QTableWidget::indicator:unchecked {
    background: #080d19; border: 1px solid #64748b; border-radius: 2px;
}
QHeaderView::section {
    background: #11182a; color: #94a3b8; border: 0; border-bottom: 1px solid #334155;
    padding: 7px 9px; font-size: 9pt; font-weight: 600;
}
QFrame#liveControl { background: #0c1425; border: 1px solid #26334f; border-radius: 8px; }
QSlider::groove:horizontal { height: 5px; border-radius: 2px; background: #26334f; }
QSlider::sub-page:horizontal { border-radius: 2px; background: #3b82f6; }
QSlider::handle:horizontal {
    width: 16px; margin: -6px 0; border: 2px solid #93c5fd;
    border-radius: 8px; background: #2563eb;
}
QLabel#opacityValue { color: #bfdbfe; font-weight: 600; }
QCheckBox { color: #dbeafe; spacing: 7px; font-weight: 600; }
QComboBox:focus, QLineEdit:focus, QSpinBox:focus { border-color: #60a5fa; }
QPushButton { background: #1e293b; border: 1px solid #475569; border-radius: 8px; padding: 9px 13px; }
QPushButton:hover { background: #334155; }
QPushButton:disabled { color: #64748b; background: #172033; border-color: #243047; }
QPushButton#primary { background: #2563eb; border-color: #3b82f6; color: white; font-weight: 600; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#modeToggle {
    background: #17243a; border: 1px solid #3b82f6; border-radius: 10px;
    color: #bfdbfe; padding: 5px 10px; font-size: 9pt; font-weight: 600;
}
QPushButton#modeToggle:hover { background: #1e3352; }
QPushButton#modeToggle:checked {
    background: #123a36; border-color: #2dd4bf; color: #99f6e4;
}
"""


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass


def _load_ui_fonts() -> None:
    """Load the UI typeface explicitly for portable and headless Qt runtimes."""

    font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf"):
        path = font_dir / filename
        if path.exists():
            QFontDatabase.addApplicationFont(str(path))


def main() -> int:
    _enable_dpi_awareness()
    log_dir = app_data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_dir / "onscreentl.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    app = QApplication(sys.argv)
    _load_ui_fonts()
    app.setApplicationName("OnScreenTL")
    app.setOrganizationName("OnScreenTL")
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#0b1020"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e5e7eb"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#080d19"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e5e7eb"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)

    window = MainWindow(AppConfig.load())
    hotkeys = GlobalHotkeys()
    app.installNativeEventFilter(hotkeys)
    hotkeys.toggle_requested.connect(window.toggle_translation)
    hotkeys.select_requested.connect(window.select_region)
    hotkeys.scan_requested.connect(window.scan_now)
    registered = hotkeys.register()
    if not registered:
        window.status_label.setText(
            "Ready — one or more F8/F9/F10 shortcuts are already used by another app."
        )
    app.aboutToQuit.connect(hotkeys.unregister)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
