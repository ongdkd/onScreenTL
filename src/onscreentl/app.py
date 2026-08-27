from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QFontDatabase, QPalette
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from .config import AppConfig, app_data_dir
from .hotkeys import GlobalHotkeys
from .ui import MainWindow


STYLE = """
QWidget { color: #e5e7eb; font-family: "Segoe UI"; font-size: 10pt; }
QMainWindow, QWidget#centralwidget { background: #0b1020; }
QDialog { background: #0b1020; }
QScrollArea#contentScroll, QScrollArea#settingsScroll, QWidget#scrollContent {
    background: transparent; border: 0;
}
QScrollBar:vertical {
    width: 10px; margin: 0; background: #0b1020; border: 0;
}
QScrollBar::handle:vertical {
    min-height: 28px; background: #334155; border-radius: 5px;
}
QScrollBar::handle:vertical:hover { background: #475569; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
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
QFrame#utilityPanel { background: #0c1425; border: 1px solid #26334f; border-radius: 8px; }
QTabWidget::pane { border: 0; background: transparent; top: -1px; }
QTabBar::tab {
    background: #11182a; color: #94a3b8; border: 1px solid #26334f;
    padding: 9px 16px; margin-right: 4px; border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}
QTabBar::tab:selected { background: #173b78; color: #f8fafc; border-color: #3b82f6; }
QTabBar::tab:hover:!selected { background: #1e293b; color: #dbeafe; }
QLabel#status {
    color: #bfdbfe; background: #0c1425; border: 1px solid #26334f;
    border-radius: 8px; padding: 8px 11px;
}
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
QPushButton#danger { background: #7f1d1d; border-color: #b91c1c; color: white; font-weight: 600; }
QPushButton#danger:hover { background: #991b1b; }
QComboBox#modeChoice {
    background: #17243a; border-color: #3b82f6; color: #bfdbfe;
    padding: 5px 8px; font-size: 9pt; font-weight: 600;
}
"""

INSTANCE_SERVER_NAME = "OnScreenTL-single-instance"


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


def _another_instance_is_running() -> bool:
    socket = QLocalSocket()
    socket.connectToServer(INSTANCE_SERVER_NAME)
    if not socket.waitForConnected(300):
        return False
    socket.write(b"activate")
    socket.waitForBytesWritten(200)
    socket.disconnectFromServer()
    return True


def _listen_for_second_instance(window: MainWindow) -> QLocalServer | None:
    server = QLocalServer(window)
    if not server.listen(INSTANCE_SERVER_NAME):
        if _another_instance_is_running():
            return None
        # A crashed process can leave a stale local-server endpoint.
        QLocalServer.removeServer(INSTANCE_SERVER_NAME)
        if not server.listen(INSTANCE_SERVER_NAME):
            logging.warning("Could not create the single-instance server.")
            return server

    def activate_window() -> None:
        while server.hasPendingConnections():
            connection = server.nextPendingConnection()
            connection.readAll()
            connection.disconnectFromServer()
        window.showNormal()
        window.raise_()
        window.activateWindow()

    server.newConnection.connect(activate_window)
    return server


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

    if _another_instance_is_running():
        return 0

    window = MainWindow(AppConfig.load())
    instance_server = _listen_for_second_instance(window)
    if instance_server is None:
        window.close()
        return 0
    hotkeys = GlobalHotkeys()
    app.installNativeEventFilter(hotkeys)
    hotkeys.toggle_requested.connect(window.toggle_translation)
    hotkeys.select_requested.connect(window.select_region)
    hotkeys.scan_requested.connect(window.scan_now)
    hotkeys.preset_requested.connect(window.cycle_preset)
    hotkeys.previous_preset_requested.connect(window.previous_preset)
    hotkeys.training_capture_requested.connect(window.capture_training_screenshot)
    registered = hotkeys.register()
    if not registered:
        failed = ", ".join(hotkeys.failed_shortcuts)
        logging.warning("Global shortcuts unavailable: %s", failed)
        window.show()
        QMessageBox.warning(
            window,
            "Shortcuts unavailable",
            "Windows could not register these shortcuts:\n\n"
            f"{failed}\n\n"
            "Close another copy of OnScreenTL or any app using those shortcuts, "
            "then restart OnScreenTL.",
        )
    app.aboutToQuit.connect(hotkeys.unregister)
    window.show()
    # Keep the server alive for the full application lifetime.
    window._instance_server = instance_server  # type: ignore[attr-defined]
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
