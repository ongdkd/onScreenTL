from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median

from PySide6.QtCore import QPoint, QRect, QThread, QTimer, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPen,
    QScreen,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .area_detection import propose_translation_areas, suggestions_to_zones
from .capture import ScreenCapture
from .config import AppConfig
from .overlay.cards import Card, CardTarget, CardTracker
from .overlay.layout import clamp_to_bounds, resolve_collisions
from .game_detection import GameWindow, find_game_window, list_game_windows
from .glossaries import GLOSSARY_PROFILE_CHOICES
from .models import CaptureRegion, OverlayLine, TranslationZone
from .ocr import PaddleOcrEngine
from .translation import TranslationCache
from .training_capture import (
    project_training_screenshot_directory,
    save_training_screenshot,
)
from .ui_detection import (
    DEFAULT_UI_MODEL,
    RoboflowUiDetector,
    UiDetectionError,
    ui_detections_to_suggestions,
)
from .worker import TranslationWorker


LANGUAGES = (
    ("Japanese", "japan"),
    ("Chinese (Simplified)", "ch"),
    ("Chinese (Traditional)", "chinese_cht"),
)

TARGET_LANGUAGES = (
    ("English", "en"),
    ("Thai", "th"),
)

MODE_CHOICES = (
    ("Auto", "auto"),
    ("Dialogue", "dialogue"),
    ("Quest list", "quest"),
    ("Menu / UI", "ui"),
    ("Paragraph / Chat", "paragraph"),
)


class AreaDetectionWorker(QThread):
    """Capture once and propose local OCR-based areas away from the UI thread."""

    captured = Signal()
    status = Signal(str)
    detected = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        region: CaptureRegion,
        language: str,
        min_confidence: float,
        ocr_profile: str,
        roboflow_api_key: str = "",
        roboflow_model: str = DEFAULT_UI_MODEL,
    ) -> None:
        super().__init__()
        self.region = region
        self.language = language
        self.min_confidence = min_confidence
        self.ocr_profile = ocr_profile
        self.roboflow_api_key = roboflow_api_key.strip()
        self.roboflow_model = roboflow_model.strip() or DEFAULT_UI_MODEL

    def run(self) -> None:
        capture: ScreenCapture | None = None
        ocr: PaddleOcrEngine | None = None
        lines = None
        try:
            self.status.emit("Capturing the game screen once...")
            capture = ScreenCapture(self.region.monitor_index)
            frame = capture.grab(self.region.capture_tuple)
            if frame is None or frame.size == 0:
                raise RuntimeError("Windows could not capture the selected game display.")
            capture.close()
            capture = None
            self.captured.emit()
            if self.isInterruptionRequested():
                return
            if self.roboflow_api_key:
                self.status.emit("Detecting learned LOTM interface areas...")
                try:
                    detector = RoboflowUiDetector(
                        self.roboflow_api_key,
                        self.roboflow_model,
                        timeout_seconds=12.0,
                    )
                    detections = detector.detect(frame)
                    if detections:
                        self.status.emit(
                            "Checking learned areas against detected screen text..."
                        )
                        ocr = PaddleOcrEngine(
                            self.language,
                            self.min_confidence,
                            self.ocr_profile,
                        )
                        lines = ocr.recognize(frame)
                    learned = ui_detections_to_suggestions(
                        detections,
                        frame.shape[1],
                        frame.shape[0],
                        ocr_lines=lines,
                    )
                    if learned:
                        self.detected.emit(
                            suggestions_to_zones(
                                learned,
                                self.region,
                                frame.shape[1],
                                frame.shape[0],
                            )
                        )
                        return
                    self.status.emit(
                        "No reliable learned areas found; trying local OCR..."
                    )
                except (ValueError, UiDetectionError) as error:
                    self.status.emit(
                        f"Learned detector unavailable ({error}); trying local OCR..."
                    )
            self.status.emit("Loading OCR and detecting translation areas...")
            if ocr is None:
                ocr = PaddleOcrEngine(
                    self.language,
                    self.min_confidence,
                    self.ocr_profile,
                )
            if lines is None:
                lines = ocr.recognize(frame)
            if self.isInterruptionRequested():
                return
            suggestions = propose_translation_areas(
                lines,
                frame.shape[1],
                frame.shape[0],
            )
            zones = suggestions_to_zones(
                suggestions,
                self.region,
                frame.shape[1],
                frame.shape[0],
            )
            self.detected.emit(zones)
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.close()


class AutomaticAreaDetectionWorker(QThread):
    """Periodically refresh temporary Roboflow areas while translation runs."""

    status = Signal(str)
    detected = Signal(object)

    def __init__(
        self,
        region: CaptureRegion,
        language: str,
        min_confidence: float,
        ocr_profile: str,
        roboflow_api_key: str,
        roboflow_model: str,
        interval_seconds: int,
    ) -> None:
        super().__init__()
        self.region = region
        self.language = language
        self.min_confidence = min_confidence
        self.ocr_profile = ocr_profile
        self.roboflow_api_key = roboflow_api_key.strip()
        self.roboflow_model = roboflow_model.strip() or DEFAULT_UI_MODEL
        self.interval_seconds = max(10, min(300, int(interval_seconds)))

    def run(self) -> None:
        capture: ScreenCapture | None = None
        ocr: PaddleOcrEngine | None = None
        try:
            detector = RoboflowUiDetector(
                self.roboflow_api_key,
                self.roboflow_model,
                timeout_seconds=12.0,
            )
            capture = ScreenCapture(self.region.monitor_index)
            while not self.isInterruptionRequested():
                frame = capture.grab(self.region.capture_tuple)
                if frame is None or frame.size == 0:
                    self.status.emit("Automatic UI scan could not capture the game.")
                else:
                    try:
                        detections = detector.detect(frame)
                        lines = None
                        if detections:
                            if ocr is None:
                                ocr = PaddleOcrEngine(
                                    self.language,
                                    self.min_confidence,
                                    self.ocr_profile,
                                )
                            lines = ocr.recognize(frame)
                        suggestions = ui_detections_to_suggestions(
                            detections,
                            frame.shape[1],
                            frame.shape[0],
                            ocr_lines=lines,
                        )
                        zones = suggestions_to_zones(
                            suggestions,
                            self.region,
                            frame.shape[1],
                            frame.shape[0],
                        )
                        automatic = [
                            replace(
                                zone,
                                name=zone.name.replace("Detected", "Auto", 1),
                                fixed=False,
                            )
                            for zone in zones
                        ]
                        self.detected.emit(automatic)
                        self.status.emit(
                            f"Automatic UI scan found {len(automatic)} area(s)."
                        )
                    except Exception as error:
                        self.status.emit(f"Automatic UI scan unavailable: {error}")
                self._wait_for_next_scan()
        except Exception as error:
            self.status.emit(f"Automatic UI scan unavailable: {error}")
        finally:
            if capture is not None:
                capture.close()

    def stop(self) -> None:
        self.requestInterruption()

    def _wait_for_next_scan(self) -> None:
        deadline = time.monotonic() + self.interval_seconds
        while not self.isInterruptionRequested():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.msleep(max(1, min(200, round(remaining * 1000))))


def _merge_fixed_and_automatic_zones(
    current: list[TranslationZone], detected: list[TranslationZone]
) -> list[TranslationZone]:
    """Keep preset areas and replace only the last learned observations."""

    fixed = [zone for zone in current if zone.fixed]
    automatic: list[TranslationZone] = []
    for zone in detected:
        candidate = replace(zone, fixed=False)
        if any(_zones_substantially_overlap(candidate, saved) for saved in fixed):
            continue
        automatic.append(candidate)
    return [*fixed, *automatic]


def _zones_substantially_overlap(
    first: TranslationZone, second: TranslationZone
) -> bool:
    if first.region.monitor_index != second.region.monitor_index:
        return False
    # A fixed whole-window Auto area is deliberately broad; learned UI boxes
    # are meant to refine it, not be rejected merely because they sit inside.
    if second.mode == "auto":
        return False
    first_box = first.region.capture_tuple
    second_box = second.region.capture_tuple
    intersection = max(
        0, min(first_box[2], second_box[2]) - max(first_box[0], second_box[0])
    ) * max(
        0, min(first_box[3], second_box[3]) - max(first_box[1], second_box[1])
    )
    if intersection <= 0:
        return False
    first_area = max(1, first.region.width * first.region.height)
    second_area = max(1, second.region.width * second.region.height)
    return intersection / min(first_area, second_area) >= 0.65


def _zone_signatures(zones: list[TranslationZone]) -> tuple[object, ...]:
    return tuple(
        (
            zone.region.capture_tuple,
            zone.region.monitor_index,
            zone.mode,
            zone.name,
            zone.enabled,
            zone.fixed,
        )
        for zone in zones
    )


class TrainingCaptureWorker(QThread):
    """Capture a clean frame and encode it without blocking the UI thread."""

    captured = Signal()
    saved = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        region: CaptureRegion,
        dataset_name: str,
        output_directory: Path | None = None,
    ) -> None:
        super().__init__()
        self.region = region
        self.dataset_name = dataset_name
        self.output_directory = output_directory

    def run(self) -> None:
        capture: ScreenCapture | None = None
        try:
            capture = ScreenCapture(self.region.monitor_index)
            frame = capture.grab(self.region.capture_tuple)
            if frame is None or frame.size == 0:
                raise RuntimeError(
                    "Windows could not capture the selected game display."
                )
            capture.close()
            capture = None
            self.captured.emit()
            if self.isInterruptionRequested():
                return
            path = save_training_screenshot(
                frame,
                self.dataset_name,
                output_directory=self.output_directory,
            )
            self.saved.emit(str(path))
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if capture is not None:
                capture.close()


class RegionSelector(QWidget):
    selected = Signal(object)
    cancelled = Signal()

    def __init__(self, screen: QScreen) -> None:
        super().__init__()
        self._screen = screen
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(self._screen.geometry())

    def showEvent(self, event: object) -> None:
        super().showEvent(event)  # type: ignore[arg-type]
        self.activateWindow()
        self.raise_()

    def mousePressEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            self._origin = event.position().toPoint()  # type: ignore[attr-defined]
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, event: object) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()  # type: ignore[attr-defined]
            self.update()

    def mouseReleaseEvent(self, event: object) -> None:
        if (
            event.button() != Qt.MouseButton.LeftButton  # type: ignore[attr-defined]
            or self._origin is None
        ):
            return
        self._current = event.position().toPoint()  # type: ignore[attr-defined]
        rectangle = self._selection_rect()
        if rectangle.width() < 20 or rectangle.height() < 20:
            self._origin = None
            self._current = None
            self.update()
            return

        ratio = self._screen.devicePixelRatio()
        global_top_left = self.mapToGlobal(rectangle.topLeft())
        screens = list(QGuiApplication.screens())
        try:
            monitor_index = screens.index(self._screen)
        except ValueError:
            monitor_index = 0
        region = CaptureRegion(
            display_x=global_top_left.x(),
            display_y=global_top_left.y(),
            display_width=rectangle.width(),
            display_height=rectangle.height(),
            capture_left=round(rectangle.x() * ratio),
            capture_top=round(rectangle.y() * ratio),
            capture_right=round((rectangle.x() + rectangle.width()) * ratio),
            capture_bottom=round((rectangle.y() + rectangle.height()) * ratio),
            monitor_index=monitor_index,
        )
        self.hide()
        self.selected.emit(region)
        self.deleteLater()

    def keyPressEvent(self, event: object) -> None:
        if event.key() == Qt.Key.Key_Escape:  # type: ignore[attr-defined]
            self.hide()
            self.cancelled.emit()
            self.deleteLater()
            return
        super().keyPressEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(3, 8, 20, 178))

        rectangle = self._selection_rect()
        if not rectangle.isNull():
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(rectangle, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setPen(QPen(QColor("#60a5fa"), 3))
            painter.drawRoundedRect(rectangle, 6, 6)

        painter.setPen(QColor("white"))
        painter.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
        screens = list(QGuiApplication.screens())
        try:
            display_number = screens.index(self._screen) + 1
        except ValueError:
            display_number = 1
        painter.drawText(
            self.rect().adjusted(24, 24, -24, -24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            f"Display {display_number} — drag around dialogue or menu text  •  Esc to cancel",
        )

    def _selection_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized().intersected(self.rect())


def capture_region_from_display_rect(display_rect: QRect) -> CaptureRegion | None:
    """Convert a global Qt rectangle to capture pixels on its best matching display."""

    screens = list(QGuiApplication.screens())
    if not screens or display_rect.isEmpty():
        return None
    screen = QGuiApplication.screenAt(display_rect.center())
    if screen is None:
        screen = max(
            screens,
            key=lambda candidate: (
                candidate.geometry().intersected(display_rect).width()
                * candidate.geometry().intersected(display_rect).height()
            ),
        )
    screen_geometry = screen.geometry()
    width = min(display_rect.width(), screen_geometry.width())
    height = min(display_rect.height(), screen_geometry.height())
    left = max(
        screen_geometry.left(),
        min(display_rect.left(), screen_geometry.right() - width + 1),
    )
    top = max(
        screen_geometry.top(),
        min(display_rect.top(), screen_geometry.bottom() - height + 1),
    )
    ratio = screen.devicePixelRatio()
    local_left = left - screen_geometry.left()
    local_top = top - screen_geometry.top()
    try:
        monitor_index = screens.index(screen)
    except ValueError:
        monitor_index = 0
    return CaptureRegion(
        display_x=left,
        display_y=top,
        display_width=width,
        display_height=height,
        capture_left=round(local_left * ratio),
        capture_top=round(local_top * ratio),
        capture_right=round((local_left + width) * ratio),
        capture_bottom=round((local_top + height) * ratio),
        monitor_index=monitor_index,
    )


class AreaEditor(QWidget):
    """Persistent stopped-mode editor for one capture area."""

    save_requested = Signal(int, object)
    remove_requested = Signal(int)
    selected = Signal(int)

    _EDGE = 8
    _MINIMUM_WIDTH = 72
    _MINIMUM_HEIGHT = 44

    def __init__(self, index: int, zone: TranslationZone) -> None:
        super().__init__()
        self.index = index
        self._zone = zone
        self._saved_geometry = self._region_geometry(zone.region)
        self._press_global: QPoint | None = None
        self._press_geometry = QRect()
        self._resize_edges = (False, False, False, False)
        self._moving = False
        self._dirty = False
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)

        self.save_button = QPushButton("Save", self)
        self.undo_button = QPushButton("Undo", self)
        self.remove_button = QPushButton("Remove", self)
        for button in (self.save_button, self.undo_button, self.remove_button):
            button.setFixedHeight(24)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setStyleSheet(
                "QPushButton { background: rgba(3, 8, 18, 220); color: white; "
                "border: 1px solid rgba(148, 163, 184, 180); border-radius: 4px; "
                "padding: 1px 5px; font-size: 9px; } "
                "QPushButton:hover { border-color: #60a5fa; } "
                "QPushButton:disabled { color: #64748b; border-color: #334155; }"
            )
        self.save_button.setToolTip("Save this area's position and size")
        self.undo_button.setToolTip("Undo unsaved movement or resizing")
        self.remove_button.setToolTip("Remove this translation area")
        self.save_button.clicked.connect(self._save_clicked)
        self.undo_button.clicked.connect(self._undo_clicked)
        self.remove_button.clicked.connect(
            lambda: self.remove_requested.emit(self.index)
        )
        self.setGeometry(self._saved_geometry)
        self._layout_buttons()
        self._update_dirty_state()

    @staticmethod
    def _region_geometry(region: CaptureRegion) -> QRect:
        return QRect(
            region.display_x,
            region.display_y,
            region.display_width,
            region.display_height,
        )

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def commit(self, zone: TranslationZone) -> None:
        self._zone = zone
        self._saved_geometry = self._region_geometry(zone.region)
        if self.geometry() != self._saved_geometry:
            self.setGeometry(self._saved_geometry)
        self._update_dirty_state()
        self.update()

    def _save_clicked(self) -> None:
        self.save_requested.emit(self.index, QRect(self.geometry()))

    def _undo_clicked(self) -> None:
        self.setGeometry(self._saved_geometry)
        self._update_dirty_state()

    def _layout_buttons(self) -> None:
        compact = self.width() < 205
        if compact:
            labels = (
                (self.save_button, "✓", "Save"),
                (self.undo_button, "↶", "Undo"),
                (self.remove_button, "×", "Remove"),
            )
            widths = (18, 18, 18)
        else:
            labels = (
                (self.save_button, "Save", "Save"),
                (self.undo_button, "Undo", "Undo"),
                (self.remove_button, "Remove", "Remove"),
            )
            widths = (46, 46, 58)
        left = 7
        for (button, text, accessible_name), width in zip(labels, widths):
            button.setText(text)
            button.setAccessibleName(accessible_name)
            button.setGeometry(left, 6, width, 24)
            left += width + 4

    def _update_dirty_state(self) -> None:
        self._dirty = self.geometry() != self._saved_geometry
        self.save_button.setEnabled(self._dirty)
        self.undo_button.setEnabled(self._dirty)
        self.update()

    def moveEvent(self, event: object) -> None:
        super().moveEvent(event)  # type: ignore[arg-type]
        self._update_dirty_state()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._layout_buttons()
        self._update_dirty_state()

    def mousePressEvent(self, event: object) -> None:
        if event.button() != Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            return
        self.selected.emit(self.index)
        self._press_global = event.globalPosition().toPoint()  # type: ignore[attr-defined]
        self._press_geometry = QRect(self.geometry())
        self._resize_edges = self._edges_at(event.position().toPoint())  # type: ignore[attr-defined]
        self._moving = not any(self._resize_edges)
        self.raise_()

    def mouseMoveEvent(self, event: object) -> None:
        position = event.position().toPoint()  # type: ignore[attr-defined]
        if self._press_global is None:
            self._set_hover_cursor(position)
            return
        delta = event.globalPosition().toPoint() - self._press_global  # type: ignore[attr-defined]
        if self._moving:
            rectangle = QRect(self._press_geometry)
            rectangle.moveTopLeft(rectangle.topLeft() + delta)
        else:
            rectangle = self._resized_geometry(delta)
        self.setGeometry(rectangle)

    def mouseReleaseEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            self._press_global = None
            self._moving = False
            self._resize_edges = (False, False, False, False)
            self._update_dirty_state()
            self._set_hover_cursor(event.position().toPoint())  # type: ignore[attr-defined]

    def leaveEvent(self, event: object) -> None:
        if self._press_global is None:
            self.unsetCursor()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def _edges_at(self, position: QPoint) -> tuple[bool, bool, bool, bool]:
        return (
            position.x() <= self._EDGE,
            position.x() >= self.width() - self._EDGE - 1,
            position.y() <= self._EDGE,
            position.y() >= self.height() - self._EDGE - 1,
        )

    def _set_hover_cursor(self, position: QPoint) -> None:
        left, right, top, bottom = self._edges_at(position)
        if (left and top) or (right and bottom):
            cursor = Qt.CursorShape.SizeFDiagCursor
        elif (right and top) or (left and bottom):
            cursor = Qt.CursorShape.SizeBDiagCursor
        elif left or right:
            cursor = Qt.CursorShape.SizeHorCursor
        elif top or bottom:
            cursor = Qt.CursorShape.SizeVerCursor
        else:
            cursor = Qt.CursorShape.SizeAllCursor
        self.setCursor(cursor)

    def _resized_geometry(self, delta: QPoint) -> QRect:
        left_edge, right_edge, top_edge, bottom_edge = self._resize_edges
        rectangle = QRect(self._press_geometry)
        left = rectangle.left() + (delta.x() if left_edge else 0)
        right = rectangle.right() + (delta.x() if right_edge else 0)
        top = rectangle.top() + (delta.y() if top_edge else 0)
        bottom = rectangle.bottom() + (delta.y() if bottom_edge else 0)
        if left_edge and right - left + 1 < self._MINIMUM_WIDTH:
            left = right - self._MINIMUM_WIDTH + 1
        if right_edge and right - left + 1 < self._MINIMUM_WIDTH:
            right = left + self._MINIMUM_WIDTH - 1
        if top_edge and bottom - top + 1 < self._MINIMUM_HEIGHT:
            top = bottom - self._MINIMUM_HEIGHT + 1
        if bottom_edge and bottom - top + 1 < self._MINIMUM_HEIGHT:
            bottom = top + self._MINIMUM_HEIGHT - 1
        return QRect(QPoint(left, top), QPoint(right, bottom))

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        border = QColor("#f59e0b") if self._dirty else QColor("#60a5fa")
        if not self._zone.enabled:
            border = QColor("#64748b")
        painter.fillRect(self.rect(), QColor(border.red(), border.green(), border.blue(), 22))
        pen = QPen(border, 2, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.rect().adjusted(2, 2, -3, -3))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(border)
        for point in (
            QPoint(3, 3),
            QPoint(self.width() - 4, 3),
            QPoint(3, self.height() - 4),
            QPoint(self.width() - 4, self.height() - 4),
        ):
            painter.drawRect(QRect(point.x() - 2, point.y() - 2, 5, 5))
        if self.height() >= 58:
            label = (
                f"{self._zone.name}  •  {self.width()} × {self.height()}"
                + ("  •  Unsaved" if self._dirty else "")
            )
            label_rect = QRect(7, self.height() - 25, max(1, self.width() - 14), 19)
            painter.setBrush(QColor(3, 8, 18, 210))
            painter.drawRoundedRect(label_rect, 4, 4)
            painter.setPen(QColor("white"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            painter.drawText(
                label_rect.adjusted(5, 0, -5, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )


class PresetIndicator(QWidget):
    """Small click-through label identifying the active preset."""

    def __init__(self, preset_name: str, screen: QScreen) -> None:
        super().__init__()
        self.preset_name = preset_name
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        screen_geometry = screen.geometry()
        width = max(120, min(340, 78 + len(preset_name) * 7))
        self.setGeometry(
            screen_geometry.left() + 12,
            screen_geometry.top() + 12,
            width,
            28,
        )

    def show_indicator(self) -> None:
        self.show()
        self.raise_()
        self.update()
        QTimer.singleShot(0, self._apply_windows_overlay_flags)

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(3, 8, 18, 185))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)
        painter.setPen(QColor("#dbeafe"))
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        painter.drawText(
            self.rect().adjusted(9, 0, -9, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Preset: {self.preset_name}",
        )

    def _apply_windows_overlay_flags(self) -> None:
        if not self.isVisible():
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
            user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
        except (AttributeError, OSError, TypeError, ValueError):
            pass


def _as_box(rect: QRect) -> tuple[int, int, int, int]:
    return (rect.left(), rect.top(), rect.left() + rect.width(), rect.top() + rect.height())


def _as_rect(box: tuple[int, int, int, int]) -> QRect:
    return QRect(box[0], box[1], box[2] - box[0], box[3] - box[1])


def _clamp(rect: QRect, bounds: QRect) -> QRect:
    if rect.isEmpty() or bounds.isEmpty():
        return QRect()
    return _as_rect(clamp_to_bounds(_as_box(rect), _as_box(bounds)))


class TranslationOverlay(QWidget):
    """Draws one zone's translations close to the area that produced them.

    English and Thai often need more room than Chinese or Japanese, so the
    overlay permits a small amount of overflow. Keeping that overflow bounded
    prevents a correct OCR result from looking detached from its source.
    """

    FADE_SECONDS = 0.10
    HOLD_SECONDS = 0.25
    OVERFLOW_MARGIN = 96
    PARAGRAPH_OVERFLOW_MARGIN = 150

    def __init__(self) -> None:
        super().__init__()
        self._zone: TranslationZone | None = None
        self._lines: list[OverlayLine] = []
        self._cards: list[Card] = []
        self._tracker = CardTracker(
            hold_seconds=self.HOLD_SECONDS, fade_seconds=self.FADE_SECONDS
        )
        self._origin = QPoint(0, 0)
        self._font_size = 14
        self._display_enabled = True
        self._capture_visible = False
        self._background_alpha = round(255 * 0.28)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._animation = QTimer(self)
        self._animation.setInterval(33)
        self._animation.timeout.connect(self._animate)

    # --- configuration ---------------------------------------------------

    def configure(
        self,
        zone: TranslationZone,
        background_opacity: int = 28,
        capture_visible: bool = False,
    ) -> None:
        self._zone = zone
        self.set_background_opacity(background_opacity)
        self.set_capture_visible(capture_visible)
        geometry = self._overlay_geometry(zone)
        self._origin = geometry.topLeft()
        self.setGeometry(geometry)
        self._tracker.clear()
        self._cards = []
        self.update()

    @classmethod
    def _overlay_geometry(cls, zone: TranslationZone) -> QRect:
        region = zone.region
        margin = cls._overflow_margin(zone)
        selected = QRect(
            region.display_x,
            region.display_y,
            region.display_width,
            region.display_height,
        )
        screens = list(QGuiApplication.screens())
        index = region.monitor_index
        screen = screens[index] if 0 <= index < len(screens) else None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        if screen is None:
            return selected.adjusted(
                -margin,
                -margin,
                margin,
                margin,
            )
        expanded = selected.adjusted(
            -margin,
            -margin,
            margin,
            margin,
        )
        screen_geometry = screen.geometry()
        width = min(expanded.width(), screen_geometry.width())
        height = min(expanded.height(), screen_geometry.height())
        if width <= 0 or height <= 0:
            return screen_geometry
        left = max(
            screen_geometry.left(),
            min(expanded.left(), screen_geometry.right() - width + 1),
        )
        top = max(
            screen_geometry.top(),
            min(expanded.top(), screen_geometry.bottom() - height + 1),
        )
        return QRect(left, top, width, height)

    @classmethod
    def _overflow_margin(cls, zone: TranslationZone) -> int:
        return (
            cls.PARAGRAPH_OVERFLOW_MARGIN
            if zone.mode in {"paragraph", "quest"}
            else cls.OVERFLOW_MARGIN
        )

    def set_background_opacity(self, opacity: int) -> None:
        opacity = max(0, min(80, int(opacity)))
        self._background_alpha = round(255 * opacity / 100)
        self.update()

    def set_capture_visible(self, visible: bool) -> None:
        self._capture_visible = bool(visible)
        self._apply_windows_overlay_flags()

    def _windows_display_affinity(self) -> int:
        return 0x00000000 if self._capture_visible else 0x00000011

    def set_display_enabled(self, enabled: bool) -> None:
        self._display_enabled = bool(enabled)
        if not self._display_enabled or not self._cards:
            self._animation.stop()
            self.hide()
            return
        self._show_translation()

    # --- content ---------------------------------------------------------

    def set_lines(self, lines: list[OverlayLine]) -> None:
        self._lines = list(lines)
        self._font_size = self._type_scale()
        self._cards = self._track_cards()
        if not self._display_enabled or not self._cards:
            self._animation.stop()
            self.hide()
            return
        self._show_translation()
        self._animation.start()

    def clear(self) -> None:
        self._lines.clear()
        self._cards = []
        self._tracker.clear()
        self._animation.stop()
        self.hide()

    def _show_translation(self) -> None:
        self.show()
        self.raise_()
        self.update()
        QTimer.singleShot(0, self._apply_windows_overlay_flags)

    def _animate(self) -> None:
        """Repaint while anything is fading, then go quiet again."""

        now = time.monotonic()
        if not self._cards:
            self._animation.stop()
            self.hide()
            return
        if all(self._opacity(card, now) <= 0 for card in self._cards):
            self._cards = []
            self._animation.stop()
            self.hide()
            return
        self.update()
        settled = all(
            card.missing_since is None and now - card.first_seen >= self.FADE_SECONDS
            for card in self._cards
        )
        if settled:
            self._animation.stop()

    def _opacity(self, card: Card, now: float) -> float:
        return card.opacity(now, self.FADE_SECONDS, self.HOLD_SECONDS)

    # --- layout ----------------------------------------------------------

    def _track_cards(self) -> list[Card]:
        """Fold this payload into the cards already on screen, then place them."""

        font = self._font()
        targets: list[CardTarget] = []
        for text, source, role in self._nameplates():
            desired = self._desired_rect(text, source, font)
            if desired.isEmpty():
                continue
            targets.append(
                CardTarget(
                    text=text,
                    source_box=_as_box(source),
                    desired_rect=_as_box(desired),
                    role=role,
                )
            )

        previous = {card.identity: card.rect for card in self._tracker.cards}
        now = time.monotonic()
        cards = self._tracker.update(targets, now)
        bounds = _as_box(self.rect().adjusted(2, 2, -2, -2))
        # Cards that stayed put hold their place. Anything new, moved, or
        # grown looks for room again - a card that grew where it stood would
        # otherwise settle on top of its neighbour.
        settled = [
            card.rect for card in cards if previous.get(card.identity) == card.rect
        ]
        for card in cards:
            if previous.get(card.identity) != card.rect:
                card.rect = resolve_collisions(card.rect, settled, bounds)
                settled.append(card.rect)
        return cards

    def _font(self) -> QFont:
        return QFont("Segoe UI", self._font_size, QFont.Weight.DemiBold)

    def _type_scale(self) -> int:
        """One size for every card on this screen.

        The starting point is the game's own text height, measured on the
        lines as OCR read them - not on a folded nameplate, whose box spans
        the speaker and everything they said and would read far too large.
        The size then steps down until no single card would blanket the
        screen, so one long sentence cannot swallow the scene.
        """

        heights = [
            self._source_rect(line).height()
            for line in self._lines
            if line.text.strip()
        ]
        heights = [height for height in heights if height > 0]
        if not heights:
            return 14
        size = max(11, min(24, round(median(heights) * 0.62)))
        bounds = self.rect().adjusted(2, 2, -2, -2)
        if bounds.isEmpty():
            return size
        budget = max(90, round(bounds.height() * 0.32))
        while size > 11 and self._tallest_card(size, bounds) > budget:
            size -= 1
        return size

    def _tallest_card(self, size: int, bounds: QRect) -> int:
        """Height of the biggest card, were everything set at ``size``."""

        metrics = QFontMetrics(QFont("Segoe UI", size, QFont.Weight.DemiBold))
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        tallest = 0
        for text, source, _ in self._nameplates():
            width = self._card_width(text, source, metrics, bounds)
            measured = metrics.boundingRect(
                QRect(0, 0, max(20, width - 12), 10000), flags, text
            )
            tallest = max(tallest, measured.height() + 10)
        return tallest

    def _nameplates(self) -> list[tuple[str, QRect, str]]:
        """Resolve lines to drawable text, joining a speaker title to its name.

        A dialogue speaker whose title sits directly above their name reads as
        one nameplate, so the two are combined before anything is tracked and
        the pair keeps a single identity from frame to frame.
        """

        resolved: list[tuple[str, QRect, str, bool]] = []
        for line in self._lines:
            text = line.text.strip()
            if not text:
                continue
            source = self._source_rect(line)
            if source.isEmpty():
                continue
            compact = self._is_compact_speaker(line, source)
            if compact and resolved and resolved[-1][3]:
                previous_text, previous_rect, previous_role, _ = resolved[-1]
                if self._stacked(previous_rect, source):
                    resolved[-1] = (
                        previous_text + "\n" + text,
                        previous_rect.united(source),
                        previous_role,
                        True,
                    )
                    continue
            resolved.append((text, source, line.role, compact))
        return [
            (text, rect, role)
            for text, rect, role, _ in self._fold_speakers(resolved)
        ]

    def _fold_speakers(
        self, resolved: list[tuple[str, QRect, str, bool]]
    ) -> list[tuple[str, QRect, str, bool]]:
        """Put a speaker's name inside the box holding what they said.

        The game draws the nameplate as its own element above the dialogue,
        so it arrived as its own card floating over the scene. Read together
        they are one thing, and one box is both tidier and less to cover.
        """

        if self._zone is None or self._zone.mode != "dialogue":
            return resolved
        folded: list[tuple[str, QRect, str, bool]] = []
        index = 0
        while index < len(resolved):
            text, rect, role, compact = resolved[index]
            if role == "speaker" and index + 1 < len(resolved):
                spoken, spoken_rect, spoken_role, _ = resolved[index + 1]
                if spoken_role != "speaker" and self._speaks(rect, spoken_rect):
                    folded.append(
                        (
                            text + chr(10) + spoken,
                            rect.united(spoken_rect),
                            "text",
                            False,
                        )
                    )
                    index += 2
                    continue
            folded.append((text, rect, role, compact))
            index += 1
        return folded

    @staticmethod
    def _speaks(nameplate: QRect, spoken: QRect) -> bool:
        gap = spoken.top() - nameplate.bottom()
        return -nameplate.height() * 0.4 <= gap <= max(48, nameplate.height() * 2.5)

    def _is_compact_speaker(self, line: OverlayLine, source: QRect) -> bool:
        if self._zone is None or self._zone.mode != "dialogue":
            return False
        text = " ".join(line.text.split())
        return bool(
            line.role == "speaker"
            and text
            and "\n" not in line.text
            and len(text) <= 32
            and source.width() <= self._zone.region.display_width * 0.55
        )

    @staticmethod
    def _stacked(previous: QRect, current: QRect) -> bool:
        vertical = current.center().y() - previous.center().y()
        horizontal = abs(current.center().x() - previous.center().x())
        return (
            vertical >= min(current.height(), previous.height()) * 0.5
            and vertical <= max(current.height(), previous.height()) * 2.5
            and horizontal <= max(current.width(), previous.width()) * 0.75
        )

    @staticmethod
    def _card_width(
        text: str, source: QRect, metrics: QFontMetrics, bounds: QRect
    ) -> int:
        """Choose a width that spreads the text sideways before stacking it.

        A subtitle held to half the screen wraps into a tall block that covers
        the scene. Given room to run wide it lands in one or two lines, which
        is both easier to read and less of the game hidden.
        """

        widest = max(
            (metrics.horizontalAdvance(part) for part in text.split(chr(10)) if part),
            default=0,
        )
        limit = max(200, round(bounds.width() * 0.75))
        padding = 24
        rows = max(1, -(-(widest + padding) // limit))
        wanted = -(-widest // rows) + padding
        return max(180, min(limit, max(source.width(), wanted)))

    def _desired_rect(self, text: str, source: QRect, font: QFont) -> QRect:
        """Where this translation wants to sit, sized by real text metrics."""

        if source.isEmpty():
            return QRect()
        bounds = self.rect().adjusted(2, 2, -2, -2)
        if bounds.isEmpty():
            return QRect()
        metrics = QFontMetrics(font)
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        width = self._card_width(text, source, metrics, bounds)
        measured = metrics.boundingRect(
            QRect(0, 0, max(20, width - 12), 10000), flags, text
        )
        height = max(source.height(), measured.height() + 10)
        rect = QRect(0, 0, width, min(height, bounds.height()))
        rect.moveCenter(source.center())
        return _clamp(rect, bounds)

    def _source_rect(self, line: OverlayLine) -> QRect:
        """Map a zone-local OCR box onto this screen."""

        if self._zone is None:
            return QRect()
        region = self._zone.region
        if region.width <= 0 or region.height <= 0:
            return QRect()
        x_scale = region.display_width / region.width
        y_scale = region.display_height / region.height
        left, top, right, bottom = line.box
        rect = QRect(
            round(region.display_x - self._origin.x() + left * x_scale),
            round(region.display_y - self._origin.y() + top * y_scale),
            max(1, round((right - left) * x_scale)),
            max(1, round((bottom - top) * y_scale)),
        )
        return _clamp(rect, self.rect().adjusted(2, 2, -2, -2))

    def _layout_targets(self) -> list[tuple[QRect, str]]:
        """Every card and where it sits, regardless of how far its fade has run."""

        return [(_as_rect(card.rect), card.text) for card in self._cards]

    # --- painting --------------------------------------------------------

    def paintEvent(self, event: object) -> None:
        del event
        if self._zone is None or not self._cards:
            return
        now = time.monotonic()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(self._font())
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        for card in self._cards:
            alpha = self._opacity(card, now)
            if alpha <= 0:
                continue
            painter.setOpacity(alpha)
            target = _as_rect(card.rect)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(3, 8, 18, self._background_alpha))
            painter.drawRoundedRect(target, 6, 6)
            text_rect = target.adjusted(6, 3, -6, -3)
            painter.setPen(QColor(0, 0, 0, 210))
            painter.drawText(text_rect.translated(1, 1), flags, card.text)
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(text_rect, flags, card.text)
        painter.setOpacity(1.0)

    def _apply_windows_overlay_flags(self) -> None:
        if not self.isVisible():
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            # Keep the overlay above borderless games without activating it.
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
            # WDA_NONE exposes translations to Display Capture/screen sharing. The
            # default WDA_EXCLUDEFROMCAPTURE avoids feeding translations back to OCR.
            user32.SetWindowDisplayAffinity(hwnd, self._windows_display_affinity())
        except (AttributeError, OSError, TypeError, ValueError):
            pass


class ObsTranslationOutput(QWidget):
    """Capture-safe chroma-key translation canvas for OBS Window Capture."""

    closed = Signal()
    CHROMA_COLOR = QColor(0, 255, 0)

    def __init__(self) -> None:
        super().__init__()
        self._zones: list[TranslationZone] = []
        self._overlays: list[TranslationOverlay] = []
        self._monitor_index = 0
        self.setWindowTitle("OnScreenTL OBS Output")
        self.setMinimumSize(640, 360)
        self.resize(960, 540)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def configure(
        self,
        zones: list[TranslationZone],
        overlays: list[TranslationOverlay],
        monitor_index: int,
    ) -> None:
        self._zones = list(zones)
        self._overlays = list(overlays)
        self._monitor_index = monitor_index
        self.update()

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.CHROMA_COLOR)
        screens = list(QGuiApplication.screens())
        if not 0 <= self._monitor_index < len(screens):
            return
        screen_geometry = screens[self._monitor_index].geometry()
        if screen_geometry.width() <= 0 or screen_geometry.height() <= 0:
            return
        x_scale = self.width() / screen_geometry.width()
        y_scale = self.height() / screen_geometry.height()
        for zone, overlay in zip(self._zones, self._overlays):
            if (
                zone.region.monitor_index != self._monitor_index
                or not zone.enabled
                or not overlay._display_enabled
                or not overlay._cards
            ):
                continue
            overlay_geometry = overlay.geometry()
            target = QRect(
                round((overlay_geometry.left() - screen_geometry.left()) * x_scale),
                round((overlay_geometry.top() - screen_geometry.top()) * y_scale),
                max(1, round(overlay_geometry.width() * x_scale)),
                max(1, round(overlay_geometry.height() * y_scale)),
            )
            painter.drawPixmap(target, overlay.grab())

    def closeEvent(self, event: object) -> None:
        self.closed.emit()
        event.accept()  # type: ignore[attr-defined]


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — OnScreenTL")
        self.setModal(True)
        self.setMinimumWidth(500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        title = QLabel("Translation settings")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)
        description = QLabel(
            "Tune recognition for this preset and choose how translated text is delivered."
        )
        description.setObjectName("muted")
        description.setWordWrap(True)
        layout.addWidget(description)

        card = QFrame()
        card.setObjectName("card")
        form = QFormLayout(card)
        form.setContentsMargins(16, 16, 16, 16)
        form.setHorizontalSpacing(22)
        form.setVerticalSpacing(12)

        self.speed_combo = QComboBox()
        self.speed_combo.addItem("Fast — best for real-time play", "fast")
        self.speed_combo.addItem("Balanced — clearer small text", "balanced")
        self.speed_combo.addItem("Accurate — slower", "accurate")
        self.translator_combo = QComboBox()
        self.translator_combo.addItem("Google (no API key, experimental)", "google")
        self.translator_combo.addItem("DeepL API", "deepl")
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("Required only for DeepL")
        self.roboflow_api_key_edit = QLineEdit()
        self.roboflow_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.roboflow_api_key_edit.setPlaceholderText(
            "Optional — enables learned Detect areas"
        )
        self.roboflow_model_edit = QLineEdit()
        self.roboflow_model_edit.setPlaceholderText(DEFAULT_UI_MODEL)
        self.automatic_ui_detection_checkbox = QCheckBox(
            "Refresh temporary UI areas while translating"
        )
        self.automatic_ui_detection_checkbox.setChecked(
            config.automatic_ui_detection_enabled
        )
        self.automatic_ui_detection_checkbox.setToolTip(
            "Periodically send the selected game screen to Roboflow. Fixed areas "
            "such as dialogue remain unchanged. This uses Roboflow inference credits."
        )
        self.automatic_ui_detection_interval_spin = QSpinBox()
        self.automatic_ui_detection_interval_spin.setRange(10, 300)
        self.automatic_ui_detection_interval_spin.setSuffix(" sec")
        self.automatic_ui_detection_interval_spin.setValue(
            config.automatic_ui_detection_interval_seconds
        )
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(150, 5000)
        self.interval_spin.setSingleStep(50)
        self.interval_spin.setSuffix(" ms")
        self.ui_interval_spin = QSpinBox()
        self.ui_interval_spin.setRange(150, 5000)
        self.ui_interval_spin.setSingleStep(50)
        self.ui_interval_spin.setSuffix(" ms")
        grouping_widget = QWidget()
        grouping_layout = QHBoxLayout(grouping_widget)
        grouping_layout.setContentsMargins(0, 0, 0, 0)
        grouping_layout.setSpacing(10)
        self.grouping_slider = QSlider(Qt.Orientation.Horizontal)
        self.grouping_slider.setRange(0, 100)
        self.grouping_slider.setSingleStep(5)
        self.grouping_slider.setPageStep(10)
        self.grouping_slider.setValue(config.grouping_distance)
        self.grouping_slider.setToolTip(
            "Tight creates more boxes; Loose combines lines across larger gaps"
        )
        self.grouping_value_label = QLabel(self._grouping_label(config.grouping_distance))
        self.grouping_value_label.setObjectName("opacityValue")
        self.grouping_value_label.setMinimumWidth(78)
        self.grouping_value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        grouping_layout.addWidget(self.grouping_slider, 1)
        grouping_layout.addWidget(self.grouping_value_label)
        self.ignore_blue_names_checkbox = QCheckBox(
            "Ignore blue/cyan character names"
        )
        self.ignore_blue_names_checkbox.setChecked(config.ignore_blue_names)
        self.ignore_blue_names_checkbox.setToolTip(
            "Skip OCR text whose detected glyphs are predominantly blue or cyan"
        )
        self.wait_for_text_settle_checkbox = QCheckBox(
            "Wait for typewriter dialogue to finish"
        )
        self.wait_for_text_settle_checkbox.setChecked(config.wait_for_text_settle)
        self.wait_for_text_settle_checkbox.setToolTip(
            "Reduce partial translations in games that reveal dialogue one character "
            "at a time. This can delay a new line by up to 1.5 seconds."
        )
        self.capture_visible_checkbox = QCheckBox(
            "Visible in OBS Display Capture / screen sharing"
        )
        self.capture_visible_checkbox.setChecked(config.overlay_capture_visible)
        self.capture_visible_checkbox.setToolTip(
            "Allow Display Capture, screenshots, and screen sharing to see the live "
            "translation overlay. This may reduce OCR stability if translated text "
            "covers the original text."
        )

        self._select_data(self.speed_combo, config.ocr_profile)
        self._select_data(self.translator_combo, config.translator)
        self.api_key_edit.setText(config.deepl_api_key)
        self.roboflow_api_key_edit.setText(config.roboflow_api_key)
        self.roboflow_model_edit.setText(config.roboflow_model)
        self.interval_spin.setValue(config.scan_interval_ms)
        self.ui_interval_spin.setValue(config.ui_scan_interval_ms)
        form.addRow("OCR quality (this preset)", self.speed_combo)
        form.addRow("Translator", self.translator_combo)
        form.addRow("DeepL key", self.api_key_edit)
        form.addRow("Roboflow key", self.roboflow_api_key_edit)
        form.addRow("Roboflow model", self.roboflow_model_edit)
        form.addRow("Live UI detection", self.automatic_ui_detection_checkbox)
        form.addRow(
            "Detection refresh", self.automatic_ui_detection_interval_spin
        )
        form.addRow("Dialogue scan", self.interval_spin)
        form.addRow("Menu / UI scan", self.ui_interval_spin)
        form.addRow("Grouping distance", grouping_widget)
        form.addRow("Name filtering", self.ignore_blue_names_checkbox)
        form.addRow("Dialogue timing", self.wait_for_text_settle_checkbox)
        form.addRow("Screen capture", self.capture_visible_checkbox)
        layout.addWidget(card)

        note = QLabel(
            "OCR quality is remembered separately for each preset. Fast is recommended "
            "during gameplay. DeepL requires an API key; "
            "Google is keyless but may be rate-limited. A saved Roboflow key enables "
            "learned Detect areas after confirmation; environment variables override "
            "the saved key and model. Live UI detection is opt-in because it sends "
            "a game screenshot and uses Roboflow credits on every refresh. Fixed areas "
            "are never replaced. Grouping distance affects Auto, Quest, and Paragraph "
            "/ Chat modes. Typewriter waiting is optional and "
            "off by default for immediate translation. Blue-name filtering is useful "
            "for games that render other players or characters in blue. Capture-visible "
            "overlays work with OBS Display Capture but may be seen by OCR."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.translator_combo.currentIndexChanged.connect(self._provider_changed)
        self.grouping_slider.valueChanged.connect(
            lambda value: self.grouping_value_label.setText(
                self._grouping_label(value)
            )
        )
        self._provider_changed()

    def apply_to(self, config: AppConfig) -> None:
        config.ocr_profile = str(self.speed_combo.currentData() or "fast")
        config.translator = str(self.translator_combo.currentData() or "google")
        config.deepl_api_key = self.api_key_edit.text().strip()
        config.scan_interval_ms = self.interval_spin.value()
        config.roboflow_api_key = self.roboflow_api_key_edit.text().strip()
        config.roboflow_model = (
            self.roboflow_model_edit.text().strip() or DEFAULT_UI_MODEL
        )
        config.automatic_ui_detection_enabled = (
            self.automatic_ui_detection_checkbox.isChecked()
        )
        config.automatic_ui_detection_interval_seconds = (
            self.automatic_ui_detection_interval_spin.value()
        )
        config.ui_scan_interval_ms = self.ui_interval_spin.value()
        config.grouping_distance = self.grouping_slider.value()
        config.ignore_blue_names = self.ignore_blue_names_checkbox.isChecked()
        config.wait_for_text_settle = (
            self.wait_for_text_settle_checkbox.isChecked()
        )
        config.overlay_capture_visible = self.capture_visible_checkbox.isChecked()

    def _provider_changed(self) -> None:
        self.api_key_edit.setEnabled(self.translator_combo.currentData() == "deepl")

    @staticmethod
    def _grouping_label(value: int) -> str:
        if value < 35:
            return f"Tight ({value})"
        if value > 65:
            return f"Loose ({value})"
        return f"Normal ({value})"

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)


class LatestTranslationDialog(QDialog):
    correction_requested = Signal(int, str, str)
    glossary_requested = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._zone_index = -1
        self._source = ""
        self._original_translation = ""
        self.setWindowTitle("Latest translation — OnScreenTL")
        self.resize(680, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)
        self.context_label = QLabel("Latest translation")
        self.context_label.setObjectName("dialogTitle")
        layout.addWidget(self.context_label)

        source_label = QLabel("Source (select a term to copy it into the glossary)")
        source_label.setObjectName("fieldLabel")
        layout.addWidget(source_label)
        self.source_view = QTextEdit()
        self.source_view.setReadOnly(True)
        self.source_view.setMaximumHeight(150)
        layout.addWidget(self.source_view)

        translation_label = QLabel("Corrected translation")
        translation_label.setObjectName("fieldLabel")
        layout.addWidget(translation_label)
        self.translation_edit = QTextEdit()
        self.translation_edit.setPlaceholderText("Edit the translation here")
        layout.addWidget(self.translation_edit, 1)

        correction_row = QHBoxLayout()
        self.apply_correction_button = QPushButton("Apply correction")
        self.reset_button = QPushButton("Reset")
        correction_row.addWidget(self.apply_correction_button)
        correction_row.addWidget(self.reset_button)
        correction_row.addStretch()
        layout.addLayout(correction_row)

        glossary_card = QFrame()
        glossary_card.setObjectName("card")
        glossary_layout = QFormLayout(glossary_card)
        glossary_layout.setContentsMargins(12, 12, 12, 12)
        glossary_layout.setSpacing(8)
        self.source_term_edit = QLineEdit()
        self.source_term_edit.setPlaceholderText("Example: 通灵")
        self.target_term_edit = QLineEdit()
        self.target_term_edit.setPlaceholderText("Preferred translation")
        self.save_glossary_button = QPushButton("Save glossary term")
        glossary_layout.addRow("Source term", self.source_term_edit)
        glossary_layout.addRow("Preferred term", self.target_term_edit)
        glossary_layout.addRow("", self.save_glossary_button)
        layout.addWidget(glossary_card)

        self.status_label = QLabel(
            "Corrections update the current overlay and are reused from the cache. "
            "Glossary terms affect future matching text."
        )
        self.status_label.setObjectName("muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        self.apply_correction_button.clicked.connect(self._request_correction)
        self.reset_button.clicked.connect(self._reset_translation)
        self.save_glossary_button.clicked.connect(self._request_glossary)
        self.source_view.selectionChanged.connect(self._copy_source_selection)
        self.translation_edit.selectionChanged.connect(self._copy_target_selection)

    def set_latest(
        self,
        zone_index: int,
        zone_name: str,
        source: str,
        translated: str,
        target_name: str,
        force: bool = False,
    ) -> bool:
        document = self.translation_edit.document()
        if (
            not force
            and self.isVisible()
            and document.isModified()
            and (zone_index != self._zone_index or source != self._source)
        ):
            self.status_label.setText(
                "A newer translation arrived. Your unsaved edit is being kept; "
                "apply it or press Reset before loading another item."
            )
            return False
        if not force and document.isModified():
            return False
        self._zone_index = zone_index
        self._source = source
        self._original_translation = translated
        self.context_label.setText(f"{zone_name} — {target_name}")
        self.source_view.setPlainText(source)
        self.translation_edit.setPlainText(translated)
        self.translation_edit.document().setModified(False)
        self.status_label.setText(
            "Edit the complete translation and apply it live, or select/type a term "
            "to save a reusable glossary entry."
        )
        return True

    def correction_saved(self, translated: str) -> None:
        self._original_translation = translated
        self.translation_edit.document().setModified(False)
        self.status_label.setText("Correction saved and applied to the overlay.")

    def glossary_saved(self, source_term: str, target_term: str) -> None:
        self.status_label.setText(
            f'Glossary saved: "{source_term}" → "{target_term}". '
            "Matching translations will refresh automatically."
        )

    def _request_correction(self) -> None:
        translated = self.translation_edit.toPlainText().strip()
        if self._zone_index < 0 or not self._source.strip() or not translated:
            self.status_label.setText("Source and corrected translation cannot be empty.")
            return
        self.correction_requested.emit(self._zone_index, self._source, translated)

    def _request_glossary(self) -> None:
        source_term = self.source_term_edit.text().strip()
        target_term = self.target_term_edit.text().strip()
        if not source_term or not target_term:
            self.status_label.setText("Enter both the source term and preferred term.")
            return
        self.glossary_requested.emit(source_term, target_term)

    def _reset_translation(self) -> None:
        self.translation_edit.setPlainText(self._original_translation)
        self.translation_edit.document().setModified(False)
        self.status_label.setText("Edit reset to the last displayed translation.")

    def _copy_source_selection(self) -> None:
        selected = self.source_view.textCursor().selectedText().strip()
        if selected:
            self.source_term_edit.setText(selected)

    def _copy_target_selection(self) -> None:
        selected = self.translation_edit.textCursor().selectedText().strip()
        if selected:
            self.target_term_edit.setText(selected)


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.worker: TranslationWorker | None = None
        self.area_detection_worker: AreaDetectionWorker | None = None
        self.automatic_area_detection_worker: (
            AutomaticAreaDetectionWorker | None
        ) = None
        self._automatic_detection_restart_requested = False
        self.training_capture_worker: TrainingCaptureWorker | None = None
        self._training_capture_is_automatic = False
        self._area_detection_was_visible = False
        self._training_capture_main_was_active = False
        self._training_capture_overlay_states: list[
            tuple[TranslationOverlay, bool]
        ] = []
        self._training_capture_visible_indicators: list[PresetIndicator] = []
        self._training_capture_visible_editors: list[AreaEditor] = []
        self._training_capture_obs_was_visible = False
        self._stopping = False
        self._selection_after_stop_requested = False
        self._selection_after_stop_index: int | None = None
        self._resume_after_selection = False
        self._restart_after_stop = False
        self.selectors: list[RegionSelector] = []
        self.overlays: list[TranslationOverlay] = []
        self.area_editors: list[AreaEditor] = []
        self.preset_indicators: list[PresetIndicator] = []
        self.obs_output: ObsTranslationOutput | None = None
        self._pending_replace_index: int | None = None
        self._opacity_save_timer = QTimer(self)
        self._opacity_save_timer.setSingleShot(True)
        self._opacity_save_timer.setInterval(250)
        self._opacity_save_timer.timeout.connect(self.config.save)
        self._auto_training_capture_timer = QTimer(self)
        self._auto_training_capture_timer.setSingleShot(True)
        self._auto_training_capture_timer.setInterval(5000)
        self._auto_training_capture_timer.timeout.connect(
            self._capture_automatic_training_screenshot
        )
        self.latest_translation = ""
        self._latest_zone_index = -1
        self._latest_source = ""
        self._latest_translated = ""
        self._latest_lines: list[OverlayLine] = []
        self._latest_dialog: LatestTranslationDialog | None = None
        self._active_glossary_profile = (
            "general"
            if self.config.glossary_profile == "auto"
            else self.config.glossary_profile
        )
        self.setWindowTitle("OnScreenTL")
        self.setMinimumSize(700, 540)
        self.resize(780, 580)
        self._build_ui()
        self._load_config_into_ui()
        self._refresh_zone_list()
        self._rebuild_overlays()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralwidget")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title_stack = QVBoxLayout()
        title_stack.setSpacing(2)
        title = QLabel("OnScreenTL")
        title.setObjectName("title")
        title_stack.addWidget(title)
        header.addLayout(title_stack)
        header.addStretch()
        self.latest_button = QPushButton("Latest")
        self.latest_button.setEnabled(False)
        self.copy_screen_button = QPushButton("Copy screen")
        self.copy_screen_button.setToolTip(
            "Copy the selected game monitor with current translations included"
        )
        self.obs_output_button = QPushButton("OBS output")
        self.obs_output_button.setCheckable(True)
        self.obs_output_button.setToolTip(
            "Open a chroma-key translation window for OBS Window Capture"
        )
        self.settings_button = QPushButton("Settings")
        self.training_capture_button = QPushButton("Training shot")
        self.training_capture_button.setToolTip(
            "Save one clean game screenshot locally (Ctrl+Shift+F12)"
        )
        header.addWidget(self.copy_screen_button)
        header.addWidget(self.training_capture_button)
        header.addWidget(self.obs_output_button)
        header.addWidget(self.latest_button)
        header.addWidget(self.settings_button)
        layout.addLayout(header)

        zone_card = QFrame()
        zone_card.setObjectName("card")
        zone_layout = QVBoxLayout(zone_card)
        zone_layout.setContentsMargins(16, 14, 16, 14)
        zone_layout.setSpacing(9)
        zone_header = QHBoxLayout()
        zone_header.addWidget(self._section("Translation areas"))
        zone_header.addStretch()
        zone_hint = QLabel("Drag or resize dashed areas while stopped")
        zone_hint.setObjectName("muted")
        zone_header.addWidget(zone_hint)
        self.select_button = QPushButton("+ Add area")
        self.select_button.setToolTip("Draw a new translation area on any display")
        self.detect_areas_button = QPushButton("Detect areas")
        self.detect_areas_button.setToolTip(
            "Capture once and suggest local OCR-based translation areas"
        )
        self.auto_game_button = QPushButton("Use game window")
        self.auto_game_button.setToolTip(
            "Choose a running game and automatically translate its whole window"
        )
        zone_header.addWidget(self.auto_game_button)
        zone_header.addWidget(self.detect_areas_button)
        zone_header.addWidget(self.select_button)
        zone_layout.addLayout(zone_header)

        preset_row = QHBoxLayout()
        preset_label = QLabel("Area preset")
        preset_label.setObjectName("fieldLabel")
        self.preset_combo = QComboBox()
        self.new_preset_button = QPushButton("New")
        self.rename_preset_button = QPushButton("Rename")
        self.delete_preset_button = QPushButton("Delete")
        preset_row.addWidget(preset_label)
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.new_preset_button)
        preset_row.addWidget(self.rename_preset_button)
        preset_row.addWidget(self.delete_preset_button)
        zone_layout.addLayout(preset_row)

        language_row = QHBoxLayout()
        language_label = QLabel("Game language")
        language_label.setObjectName("fieldLabel")
        self.language_combo = QComboBox()
        for label, value in LANGUAGES:
            self.language_combo.addItem(label, value)
        language_arrow = QLabel("→")
        language_arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        target_language_label = QLabel("Translated language")
        target_language_label.setObjectName("fieldLabel")
        self.target_language_combo = QComboBox()
        for label, value in TARGET_LANGUAGES:
            self.target_language_combo.addItem(label, value)
        language_row.addWidget(language_label)
        language_row.addWidget(self.language_combo, 1)
        language_row.addWidget(language_arrow)
        language_row.addWidget(target_language_label)
        language_row.addWidget(self.target_language_combo, 1)
        zone_layout.addLayout(language_row)

        glossary_row = QHBoxLayout()
        glossary_label = QLabel("Game glossary")
        glossary_label.setObjectName("fieldLabel")
        self.glossary_profile_combo = QComboBox()
        for label, value in GLOSSARY_PROFILE_CHOICES:
            self.glossary_profile_combo.addItem(label, value)
        self.glossary_profile_combo.setToolTip(
            "Choose a game glossary manually or detect it from the foreground "
            "window title and process name"
        )
        self.glossary_status_label = QLabel("General")
        self.glossary_status_label.setObjectName("muted")
        self.glossary_status_label.setMinimumWidth(112)
        glossary_row.addWidget(glossary_label)
        glossary_row.addWidget(self.glossary_profile_combo, 1)
        glossary_row.addWidget(self.glossary_status_label)
        zone_layout.addLayout(glossary_row)

        self.zone_table = QTableWidget(0, 4)
        self.zone_table.setObjectName("zoneTable")
        self.zone_table.setHorizontalHeaderLabels(("On", "Area name", "Mode", "Size"))
        self.zone_table.horizontalHeaderItem(0).setToolTip(
            "Enable or disable this area, including while translation is running"
        )
        self.zone_table.horizontalHeaderItem(1).setToolTip("Double-click an area name to edit it")
        self.zone_table.verticalHeader().hide()
        self.zone_table.setShowGrid(False)
        self.zone_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.zone_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.zone_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.zone_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.zone_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.zone_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.zone_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.zone_table.setColumnWidth(0, 44)
        self.zone_table.setColumnWidth(2, 170)
        self.zone_table.setMinimumHeight(175)
        zone_layout.addWidget(self.zone_table, 1)

        opacity_control = QFrame()
        opacity_control.setObjectName("liveControl")
        opacity_row = QHBoxLayout(opacity_control)
        opacity_row.setContentsMargins(11, 7, 11, 7)
        opacity_row.setSpacing(10)
        opacity_label = QLabel("Text background")
        opacity_label.setObjectName("fieldLabel")
        self.overlay_enabled_checkbox = QCheckBox("Show translation")
        self.overlay_enabled_checkbox.setChecked(self.config.overlay_enabled)
        self.overlay_enabled_checkbox.setToolTip(
            "Hide or restore translation overlays. While stopped, this also "
            "controls the area previews."
        )
        self.live_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.live_opacity_slider.setRange(0, 80)
        self.live_opacity_slider.setSingleStep(1)
        self.live_opacity_slider.setPageStep(5)
        self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
        self.live_opacity_slider.setToolTip(
            "Adjust overlay background while translation is running. Set 0% for text only."
        )
        self.live_opacity_value = QLabel(f"{self.live_opacity_slider.value()}%")
        self.live_opacity_value.setObjectName("opacityValue")
        self.live_opacity_value.setMinimumWidth(38)
        self.live_opacity_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        opacity_row.addWidget(self.overlay_enabled_checkbox)
        opacity_row.addSpacing(7)
        opacity_row.addWidget(opacity_label)
        opacity_row.addWidget(self.live_opacity_slider, 1)
        opacity_row.addWidget(self.live_opacity_value)
        zone_layout.addWidget(opacity_control)
        layout.addWidget(zone_card, 1)

        run_buttons = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        run_buttons.addWidget(self.start_button, 3)
        self.auto_training_capture_button = QPushButton("Auto shots: Off")
        self.auto_training_capture_button.setCheckable(True)
        self.auto_training_capture_button.setToolTip(
            "Save a clean detector-training screenshot every 5 seconds in the "
            "project image folder"
        )
        run_buttons.addWidget(self.stop_button, 1)
        run_buttons.addWidget(self.auto_training_capture_button, 1)
        layout.addLayout(run_buttons)

        # Keep a status sink for worker and hotkey messages without occupying
        # permanent space in the compact control window.
        self.status_label = QLabel("Ready", root)
        self.status_label.hide()
        help_label = QLabel(
            "F8 start/stop  •  F9 add area  •  F10 scan  •  "
            "Ctrl+Shift+F12 training shot  •  "
            "Ctrl+Shift+↑/↓ presets  •  "
            "Use borderless-windowed mode"
        )
        help_label.setObjectName("muted")
        help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(help_label)

        self.setCentralWidget(root)
        self.select_button.clicked.connect(self.select_region)
        self.detect_areas_button.clicked.connect(self.detect_areas)
        self.auto_game_button.clicked.connect(self.select_game_window)
        self.start_button.clicked.connect(self.start_translation)
        self.stop_button.clicked.connect(self.stop_translation)
        self.settings_button.clicked.connect(self.open_settings)
        self.copy_screen_button.clicked.connect(self.copy_screen_with_translations)
        self.training_capture_button.clicked.connect(
            lambda: self.capture_training_screenshot(automatic=False)
        )
        self.auto_training_capture_button.toggled.connect(
            self.toggle_automatic_training_capture
        )
        self.obs_output_button.toggled.connect(self.toggle_obs_output)
        self.latest_button.clicked.connect(self.show_latest_translation)
        self.zone_table.currentCellChanged.connect(
            lambda row, _column, _old_row, _old_column: self._zone_selection_changed(row)
        )
        self.zone_table.itemChanged.connect(self._zone_item_changed)
        self.overlay_enabled_checkbox.toggled.connect(self._overlay_visibility_changed)
        self.live_opacity_slider.valueChanged.connect(self._overlay_opacity_changed)
        self.glossary_profile_combo.currentIndexChanged.connect(
            self._glossary_profile_selection_changed
        )
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        self.new_preset_button.clicked.connect(self._create_preset)
        self.rename_preset_button.clicked.connect(self._rename_preset)
        self.delete_preset_button.clicked.connect(self._delete_preset)

    @staticmethod
    def _section(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("section")
        return label

    def _load_config_into_ui(self) -> None:
        self._select_data(self.language_combo, self.config.source_language)
        self._select_data(self.target_language_combo, self.config.target_language)
        self._select_data(self.glossary_profile_combo, self.config.glossary_profile)
        self._update_glossary_status()
        self._refresh_preset_combo()
        self.live_opacity_slider.blockSignals(True)
        self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
        self.live_opacity_slider.blockSignals(False)
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        self.overlay_enabled_checkbox.blockSignals(True)
        self.overlay_enabled_checkbox.setChecked(self.config.overlay_enabled)
        self.overlay_enabled_checkbox.blockSignals(False)

    def _refresh_preset_combo(self) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItems(self.config.preset_names())
        index = self.preset_combo.findText(self.config.active_preset)
        self.preset_combo.setCurrentIndex(max(0, index))
        self.preset_combo.blockSignals(False)
        self.delete_preset_button.setEnabled(
            self.worker is None and len(self.config.preset_names()) > 1
        )

    def _preset_changed(self) -> None:
        name = self.preset_combo.currentText()
        if not name or name == self.config.active_preset:
            return
        self._save_all_area_editor_changes()
        if self.config.switch_preset(name):
            self.config.save()
            self._refresh_zone_list()
            self._rebuild_overlays()
            if self.worker is not None:
                self._show_preset_indicators()
                self._restart_after_stop = True
                self.stop_translation()
            self.status_label.setText(f"Preset: {self.config.active_preset}")

    def _create_preset(self) -> None:
        if self.worker is not None:
            return
        suggestion = f"Preset {len(self.config.preset_names()) + 1}"
        name, accepted = QInputDialog.getText(
            self,
            "New area preset",
            "Preset name:",
            text=suggestion,
        )
        if not accepted:
            return
        if not self.config.create_preset(name):
            QMessageBox.information(
                self, "Preset not created", "Enter a unique preset name."
            )
            return
        self.config.save()
        self._refresh_preset_combo()
        self._refresh_zone_list()
        self._rebuild_overlays()

    def _rename_preset(self) -> None:
        if self.worker is not None:
            return
        name, accepted = QInputDialog.getText(
            self,
            "Rename area preset",
            "Preset name:",
            text=self.config.active_preset,
        )
        if not accepted:
            return
        if not self.config.rename_active_preset(name):
            QMessageBox.information(
                self, "Preset not renamed", "Enter a unique preset name."
            )
            return
        self.config.save()
        self._refresh_preset_combo()

    def _delete_preset(self) -> None:
        if self.worker is not None or len(self.config.preset_names()) <= 1:
            return
        answer = QMessageBox.question(
            self,
            "Delete area preset",
            f'Delete "{self.config.active_preset}" and all of its saved areas?',
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.config.delete_active_preset():
            self.config.save()
            self._refresh_preset_combo()
            self._refresh_zone_list()
            self._rebuild_overlays()

    def open_settings(self) -> None:
        if self.worker is not None:
            return
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            dialog.apply_to(self.config)
            self.config.save()
            self._rebuild_overlays()
            provider = "DeepL" if self.config.translator == "deepl" else "Google"
            quality = self.config.ocr_profile.capitalize()
            self.status_label.setText(f"Settings saved — {quality} OCR, {provider} translation.")

    def toggle_obs_output(self, enabled: bool) -> None:
        if not enabled:
            if self.obs_output is not None:
                output = self.obs_output
                self.obs_output = None
                output.close()
            self.status_label.setText("OBS output closed.")
            return
        if not self.config.zones:
            self.obs_output_button.blockSignals(True)
            self.obs_output_button.setChecked(False)
            self.obs_output_button.blockSignals(False)
            self.status_label.setText("Add a translation area before opening OBS output.")
            return
        if self.obs_output is None:
            self.obs_output = ObsTranslationOutput()
            self.obs_output.closed.connect(self._obs_output_closed)
        self._refresh_obs_output()
        self.obs_output.show()
        self.obs_output.raise_()
        self.status_label.setText(
            "OBS output ready — add Window Capture, then apply a green Chroma Key."
        )

    def _obs_output_closed(self) -> None:
        self.obs_output = None
        self.obs_output_button.blockSignals(True)
        self.obs_output_button.setChecked(False)
        self.obs_output_button.blockSignals(False)

    def _refresh_obs_output(self) -> None:
        if self.obs_output is None or not self.config.zones:
            return
        selected = self.zone_table.currentRow()
        if not 0 <= selected < len(self.config.zones):
            selected = 0
        monitor_index = self.config.zones[selected].region.monitor_index
        self.obs_output.configure(self.config.zones, self.overlays, monitor_index)

    def copy_screen_with_translations(self) -> None:
        if not self.config.zones:
            self.status_label.setText("Add a translation area before copying the screen.")
            return
        selected = self.zone_table.currentRow()
        if not 0 <= selected < len(self.config.zones):
            selected = 0
        monitor_index = self.config.zones[selected].region.monitor_index
        screens = list(QGuiApplication.screens())
        if not 0 <= monitor_index < len(screens):
            self.status_label.setText("The selected display is no longer connected.")
            return
        screen = screens[monitor_index]
        screenshot = screen.grabWindow(0)
        if screenshot.isNull():
            self.status_label.setText("Windows could not capture the selected display.")
            return

        painter = QPainter(screenshot)
        origin = screen.geometry().topLeft()
        for zone, overlay in zip(self.config.zones, self.overlays):
            if (
                zone.region.monitor_index != monitor_index
                or not zone.enabled
                or not overlay._display_enabled
                or not overlay._cards
            ):
                continue
            painter.drawPixmap(overlay.geometry().topLeft() - origin, overlay.grab())
        painter.end()
        QGuiApplication.clipboard().setPixmap(screenshot)
        self.status_label.setText(
            "Screen copied with translations — paste it into chat or an image editor."
        )

    def capture_training_screenshot(self, automatic: bool = False) -> None:
        """Save a clean game-window/display frame for later model training."""

        if self.area_detection_worker is not None or self.selectors:
            self.status_label.setText(
                "Finish area detection or selection before taking a training shot."
            )
            return
        if self.training_capture_worker is not None:
            self.status_label.setText("A training screenshot is already being saved.")
            return
        region = self._training_capture_region()
        if region is None:
            self.status_label.setText(
                "Choose a game window or add an area before taking a training shot."
            )
            return

        self._training_capture_overlay_states = [
            (overlay, overlay._display_enabled)
            for overlay in self.overlays
        ]
        self._training_capture_visible_indicators = [
            indicator for indicator in self.preset_indicators if indicator.isVisible()
        ]
        self._training_capture_visible_editors = [
            editor for editor in self.area_editors if editor.isVisible()
        ]
        for overlay, _enabled in self._training_capture_overlay_states:
            overlay.set_display_enabled(False)
        for widget in (
            *self._training_capture_visible_indicators,
            *self._training_capture_visible_editors,
        ):
            widget.hide()
        self._training_capture_obs_was_visible = bool(
            self.obs_output is not None and self.obs_output.isVisible()
        )
        if self._training_capture_obs_was_visible and self.obs_output is not None:
            self.obs_output.hide()

        self._training_capture_main_was_active = self.isActiveWindow()
        if self._training_capture_main_was_active:
            self.hide()
        worker = TrainingCaptureWorker(
            region,
            self._training_capture_dataset_name(),
            project_training_screenshot_directory(),
        )
        self.training_capture_worker = worker
        self._training_capture_is_automatic = automatic
        worker.captured.connect(self._training_capture_captured)
        worker.saved.connect(self._training_capture_saved)
        worker.failed.connect(self._training_capture_failed)
        worker.finished.connect(self._training_capture_finished)
        self.training_capture_button.setEnabled(False)
        if not automatic:
            self.training_capture_button.setText("Capturing...")
            self.status_label.setText("Capturing one clean training screenshot...")
        QTimer.singleShot(160, worker.start)

    def toggle_automatic_training_capture(self, enabled: bool) -> None:
        """Start or stop periodic clean screenshots for detector training."""

        self._auto_training_capture_timer.stop()
        if not enabled:
            self.auto_training_capture_button.setText("Auto shots: Off")
            self.status_label.setText("Automatic training screenshots stopped.")
            return
        if self._training_capture_region() is None:
            self.auto_training_capture_button.blockSignals(True)
            self.auto_training_capture_button.setChecked(False)
            self.auto_training_capture_button.blockSignals(False)
            self.auto_training_capture_button.setText("Auto shots: Off")
            self.status_label.setText(
                "Choose a game window or add an area before enabling automatic shots."
            )
            return
        self.auto_training_capture_button.setText("Auto shots: On")
        self.status_label.setText(
            f"Automatic training screenshots enabled: "
            f"{project_training_screenshot_directory()}"
        )
        self._capture_automatic_training_screenshot()

    def _capture_automatic_training_screenshot(self) -> None:
        if not self.auto_training_capture_button.isChecked():
            return
        if self.training_capture_worker is not None:
            self._auto_training_capture_timer.start()
            return
        self.capture_training_screenshot(automatic=True)
        if self.training_capture_worker is None:
            self._auto_training_capture_timer.start()

    def _training_capture_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is not None:
                left, top, right, bottom = target.client_rect
                return capture_region_from_display_rect(
                    QRect(left, top, right - left, bottom - top)
                )

        screens = list(QGuiApplication.screens())
        if not screens:
            return None
        selected = self.zone_table.currentRow()
        candidates = (
            [self.config.zones[selected]]
            if 0 <= selected < len(self.config.zones)
            else list(self.config.zones)
        )
        monitor_index = next(
            (
                zone.region.monitor_index
                for zone in candidates
                if 0 <= zone.region.monitor_index < len(screens)
            ),
            None,
        )
        if monitor_index is None:
            return None
        return capture_region_from_display_rect(QRect(screens[monitor_index].geometry()))

    def _training_capture_dataset_name(self) -> str:
        profile = self._active_glossary_profile.strip()
        if profile and profile not in {"auto", "general"}:
            return profile
        return self.config.active_preset.strip() or "general"

    def _training_capture_captured(self) -> None:
        for overlay, enabled in self._training_capture_overlay_states:
            overlay.set_display_enabled(enabled)
        for indicator in self._training_capture_visible_indicators:
            indicator.show_indicator()
        for editor in self._training_capture_visible_editors:
            editor.show()
            editor.raise_()
        self._training_capture_overlay_states = []
        self._training_capture_visible_indicators = []
        self._training_capture_visible_editors = []
        if self._training_capture_obs_was_visible and self.obs_output is not None:
            self.obs_output.show()
            self.obs_output.raise_()
        self._training_capture_obs_was_visible = False
        if self._training_capture_main_was_active:
            self.show()
            self.raise_()
            self.activateWindow()
        self._training_capture_main_was_active = False

    def _training_capture_saved(self, path: str) -> None:
        self.status_label.setText(f"Training screenshot saved: {path}")
        if not self._training_capture_is_automatic:
            self.training_capture_button.setText("Saved ✓")
            QTimer.singleShot(1400, self._reset_training_capture_button)

    def _training_capture_failed(self, message: str) -> None:
        self._training_capture_captured()
        self.status_label.setText(f"Training screenshot failed: {message}")

    def _training_capture_finished(self) -> None:
        worker = self.training_capture_worker
        self.training_capture_worker = None
        if worker is not None:
            worker.deleteLater()
        self.training_capture_button.setEnabled(True)
        if self.training_capture_button.text() == "Capturing...":
            self._reset_training_capture_button()
        self._training_capture_is_automatic = False
        if self.auto_training_capture_button.isChecked():
            self._auto_training_capture_timer.start()

    def _reset_training_capture_button(self) -> None:
        if self.training_capture_worker is None:
            self.training_capture_button.setText("Training shot")

    def show_latest_translation(self) -> None:
        if not self.latest_translation:
            return
        if self._latest_dialog is None:
            self._latest_dialog = LatestTranslationDialog(self)
            self._latest_dialog.correction_requested.connect(
                self._apply_latest_correction
            )
            self._latest_dialog.glossary_requested.connect(self._save_glossary_term)
        self._latest_dialog.set_latest(
            self._latest_zone_index,
            self._latest_zone_name(),
            self._latest_source,
            self._latest_translated,
            self._target_language_name(),
            force=not self._latest_dialog.isVisible(),
        )
        self._latest_dialog.show()
        self._latest_dialog.raise_()
        self._latest_dialog.activateWindow()

    def _target_language_name(self) -> str:
        return next(
            (
                label
                for label, value in TARGET_LANGUAGES
                if value == self.config.target_language
            ),
            "Translation",
        )

    def _latest_zone_name(self) -> str:
        if 0 <= self._latest_zone_index < len(self.config.zones):
            return self.config.zones[self._latest_zone_index].name
        return f"Area {self._latest_zone_index + 1}"

    def _format_latest_translation(self) -> str:
        return (
            f"{self._latest_zone_name()}\n\nSOURCE\n{self._latest_source}\n\n"
            f"{self._target_language_name().upper()}\n{self._latest_translated}"
        )

    def _apply_latest_correction(
        self,
        zone_index: int,
        source: str,
        translated: str,
    ) -> None:
        cache = TranslationCache()
        try:
            cache.put_correction(
                self.config.translator,
                self.config.source_language,
                self.config.target_language,
                source,
                translated,
                self._current_glossary_profile(),
            )
        finally:
            cache.close()

        if zone_index == self._latest_zone_index and source == self._latest_source:
            self._latest_translated = translated
            if self._latest_lines:
                left = min(line.box[0] for line in self._latest_lines)
                top = min(line.box[1] for line in self._latest_lines)
                right = max(line.box[2] for line in self._latest_lines)
                bottom = max(line.box[3] for line in self._latest_lines)
                self._latest_lines = [OverlayLine((left, top, right, bottom), translated)]
                if 0 <= zone_index < len(self.overlays):
                    self.overlays[zone_index].set_lines(self._latest_lines)
            self.latest_translation = self._format_latest_translation()
        if self._latest_dialog is not None:
            self._latest_dialog.correction_saved(translated)
        if self.worker is not None:
            refresh = getattr(self.worker, "refresh_translation", None)
            if callable(refresh):
                refresh(zone_index)
        self.status_label.setText("Translation correction saved and applied live.")

    def _save_glossary_term(self, source_term: str, target_term: str) -> None:
        cache = TranslationCache()
        try:
            cache.put_glossary(
                self.config.source_language,
                self.config.target_language,
                source_term,
                target_term,
                self._current_glossary_profile(),
            )
        finally:
            cache.close()
        if self._latest_dialog is not None:
            self._latest_dialog.glossary_saved(source_term, target_term)
        if self.worker is not None:
            refresh = getattr(self.worker, "refresh_translation", None)
            if callable(refresh):
                refresh()
        self.status_label.setText("Glossary term saved; matching translations are refreshing.")

    def _current_glossary_profile(self) -> str:
        return (
            self._active_glossary_profile
            if self.config.glossary_profile == "auto"
            else self.config.glossary_profile
        )

    def _update_glossary_status(self) -> None:
        profile = self._current_glossary_profile()
        name = "LOTM" if profile == "lotm" else "General"
        prefix = "Detected" if self.config.glossary_profile == "auto" else "Using"
        self.glossary_status_label.setText(f"{prefix}: {name}")

    def _glossary_profile_selection_changed(self) -> None:
        profile = str(self.glossary_profile_combo.currentData() or "general")
        self.config.glossary_profile = profile
        if profile != "auto":
            self._active_glossary_profile = profile
        self._update_glossary_status()
        self.config.save()
        if self.worker is not None:
            setter = getattr(self.worker, "set_glossary_profile", None)
            if callable(setter):
                setter(profile)

    def _glossary_profile_detected(self, profile: str) -> None:
        self._active_glossary_profile = profile
        self._update_glossary_status()

    def detect_areas(self) -> None:
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Translation is running",
                "Stop translation before detecting new areas.",
            )
            return
        if self.area_detection_worker is not None:
            return
        region = self._area_detection_source_region()
        if region is None:
            QMessageBox.information(
                self,
                "Display unavailable",
                "Open the game and select its window or an area on the correct display.",
            )
            return

        roboflow_api_key = os.environ.get(
            "ROBOFLOW_API_KEY", self.config.roboflow_api_key
        ).strip()
        roboflow_model = os.environ.get(
            "ROBOFLOW_UI_MODEL", self.config.roboflow_model
        ).strip() or DEFAULT_UI_MODEL
        if roboflow_api_key:
            answer = QMessageBox.question(
                self,
                "Send screenshot to Roboflow?",
                "Detect areas will send one captured gameplay screenshot to "
                "Roboflow for LOTM interface detection. The image may include "
                "anything visible inside the selected game window.\n\n"
                "Choose No to use local PaddleOCR only.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                roboflow_api_key = ""

        self._save_all_area_editor_changes()
        self._hide_area_editors()
        self._area_detection_was_visible = self.isVisible()
        self._set_area_detection_busy(True)
        worker = AreaDetectionWorker(
            region,
            str(self.language_combo.currentData() or self.config.source_language),
            self.config.min_confidence,
            self.config.ocr_profile,
            roboflow_api_key,
            roboflow_model,
        )
        self.area_detection_worker = worker
        worker.status.connect(self.status_label.setText)
        worker.captured.connect(self._area_detection_captured)
        worker.detected.connect(self._area_detection_ready)
        worker.failed.connect(self._area_detection_failed)
        worker.finished.connect(self._area_detection_finished)
        self.status_label.setText("Preparing one screen scan...")
        if self._area_detection_was_visible:
            self.hide()
        QTimer.singleShot(180, worker.start)

    def _area_detection_source_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is None:
                return None
            left, top, right, bottom = target.client_rect
            return capture_region_from_display_rect(
                QRect(left, top, right - left, bottom - top)
            )

        screens = list(QGuiApplication.screens())
        if not screens:
            return None
        monitor_index: int | None = None
        selected = self.zone_table.currentRow()
        if 0 <= selected < len(self.config.zones):
            candidate = self.config.zones[selected].region.monitor_index
            if 0 <= candidate < len(screens):
                monitor_index = candidate
        if monitor_index is None and len(screens) > 1:
            labels = [
                f"Display {index + 1} — {screen.geometry().width()} × "
                f"{screen.geometry().height()}"
                for index, screen in enumerate(screens)
            ]
            label, accepted = QInputDialog.getItem(
                self,
                "Detect translation areas",
                "Game display",
                labels,
                0,
                False,
            )
            if not accepted:
                return None
            monitor_index = labels.index(label)
        if monitor_index is None:
            screen = QGuiApplication.screenAt(self.frameGeometry().center())
            try:
                monitor_index = screens.index(screen) if screen is not None else 0
            except ValueError:
                monitor_index = 0
        return capture_region_from_display_rect(QRect(screens[monitor_index].geometry()))

    def _area_detection_captured(self) -> None:
        if self._area_detection_was_visible and self.isHidden():
            self.show()
            self.raise_()
            self.activateWindow()
        self.status_label.setText("Analyzing the captured game screen...")

    def _area_detection_ready(self, zones: list[TranslationZone]) -> None:
        self._area_detection_captured()
        if not zones:
            self._rebuild_area_editors()
            QMessageBox.information(
                self,
                "No translation areas detected",
                "No complete Japanese or Chinese text groups were found. Show the "
                "dialogue or menu you want to translate, then try again.",
            )
            self.status_label.setText("No translation areas detected.")
            return
        if self.config.zones:
            answer = QMessageBox.question(
                self,
                "Replace current areas?",
                f"Detected {len(zones)} suggested area(s). Replace the "
                f"{len(self.config.zones)} area(s) in this preset?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._rebuild_area_editors()
                self.status_label.setText("Detected areas were not applied.")
                return

        self.config.auto_game_enabled = False
        self.config.zones = list(zones)
        self._save_ui_config()
        self._refresh_zone_list(0)
        self._rebuild_overlays()
        self.status_label.setText(
            f"Detected {len(zones)} suggested area(s). Review the dashed boxes before Start."
        )
        QMessageBox.information(
            self,
            "Translation areas detected",
            f"Created {len(zones)} editable suggestion(s). Drag or resize the dashed "
            "boxes, remove unwanted areas, and change a mode if needed before Start.",
        )

    def _area_detection_failed(self, message: str) -> None:
        self._area_detection_captured()
        self._rebuild_area_editors()
        self.status_label.setText(f"Area detection failed: {message}")
        QMessageBox.warning(self, "Area detection failed", message)

    def _area_detection_finished(self) -> None:
        worker = self.area_detection_worker
        self.area_detection_worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_area_detection_busy(False)

    def _set_area_detection_busy(self, busy: bool) -> None:
        self.detect_areas_button.setText("Detecting..." if busy else "Detect areas")
        self.detect_areas_button.setEnabled(not busy)
        for control in (
            self.select_button,
            self.auto_game_button,
            self.settings_button,
            self.language_combo,
            self.target_language_combo,
            self.preset_combo,
            self.new_preset_button,
            self.rename_preset_button,
            self.zone_table,
            self.start_button,
        ):
            control.setEnabled(not busy)
        self.delete_preset_button.setEnabled(
            not busy and len(self.config.preset_names()) > 1
        )

    def select_region(self) -> None:
        self.config.auto_game_enabled = False
        self._begin_selection(None)

    def select_game_window(self) -> None:
        if self.worker is not None:
            QMessageBox.information(
                self, "Translation is running", "Stop translation before changing the game window."
            )
            return
        windows = list_game_windows()
        if not windows:
            QMessageBox.information(
                self,
                "No game windows found",
                "Open the game in windowed or borderless-windowed mode, then try again.",
            )
            return
        labels = [window.label for window in windows]
        selected_label, accepted = QInputDialog.getItem(
            self,
            "Choose game window",
            "Running window",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        try:
            selected = windows[labels.index(selected_label)]
        except ValueError:
            return
        self._apply_game_window(selected)

    def _apply_game_window(self, window: GameWindow, save: bool = True) -> bool:
        left, top, right, bottom = window.client_rect
        region = capture_region_from_display_rect(
            QRect(left, top, right - left, bottom - top)
        )
        if region is None:
            if save:
                QMessageBox.warning(
                    self, "Game window unavailable", "The selected game window is outside available displays."
                )
            return False
        self.config.auto_game_enabled = True
        self.config.auto_game_executable = window.executable
        self.config.auto_game_title = window.title
        self.config.zones = [TranslationZone(region, "auto", window.title or "Game window")]
        if save:
            self._save_ui_config()
            self._refresh_zone_list(0)
            self._rebuild_overlays()
            self.status_label.setText(f"Auto Game Mode: {window.title}")
        return True

    def _refresh_auto_game_window(self) -> bool:
        if not self.config.auto_game_enabled:
            return True
        target = find_game_window(
            list_game_windows(),
            self.config.auto_game_executable,
            self.config.auto_game_title,
        )
        if target is None:
            return False
        return self._apply_game_window(target, save=False)

    def _begin_selection(self, replace_index: int | None) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._selection_after_stop_requested = True
            self._selection_after_stop_index = replace_index
            self._resume_after_selection = True
            self._restart_after_stop = False
            self.stop_translation()
            return
        self._open_selection(replace_index)

    def _open_selection(self, replace_index: int | None) -> None:
        self._save_all_area_editor_changes()
        self._hide_area_editors()
        self._close_selectors()
        self._pending_replace_index = replace_index
        screens = list(QGuiApplication.screens())
        if not screens:
            QMessageBox.warning(self, "No displays found", "Windows did not report an available display.")
            return
        for screen in screens:
            selector = RegionSelector(screen)
            selector.selected.connect(self._region_selected)
            selector.cancelled.connect(self._selection_cancelled)
            self.selectors.append(selector)
            selector.show()
        action = "Reselecting area" if replace_index is not None else "Adding area"
        self.status_label.setText(
            f"{action} — drag on any of the {len(screens)} available display(s)."
        )

    def _region_selected(self, region: CaptureRegion) -> None:
        self._close_selectors()
        zones = list(self.config.zones)
        valid_modes = {value for _label, value in MODE_CHOICES}
        mode = self.config.display_mode if self.config.display_mode in valid_modes else "auto"
        index = self._pending_replace_index
        if index is not None and 0 <= index < len(zones):
            existing = zones[index]
            zones[index] = TranslationZone(
                region, existing.mode, existing.name, existing.enabled
            )
            selected_index = index
        else:
            selected_index = len(zones)
            zones.append(TranslationZone(region, mode, f"Area {selected_index + 1}"))
        self.config.zones = zones
        self._pending_replace_index = None
        self._save_ui_config()
        self._refresh_zone_list(selected_index)
        self._rebuild_overlays()
        self.status_label.setText("Area saved. Add another area or start translating.")
        self._resume_translation_after_selection()

    def _selection_cancelled(self) -> None:
        self._close_selectors()
        self._pending_replace_index = None
        self.status_label.setText("Area selection cancelled.")
        self._rebuild_area_editors()
        self._resume_translation_after_selection()

    def _resume_translation_after_selection(self) -> None:
        if not self._resume_after_selection:
            return
        self._resume_after_selection = False
        if self.config.zones and any(zone.enabled for zone in self.config.zones):
            QTimer.singleShot(0, self.start_translation)

    def _close_selectors(self) -> None:
        selectors = self.selectors
        self.selectors = []
        for selector in selectors:
            selector.close()
            selector.deleteLater()

    def _remove_area_from_editor(self, row: int) -> None:
        if self.worker is not None:
            return
        zones = list(self.config.zones)
        if not (0 <= row < len(zones)):
            return
        zones.pop(row)
        self.config.zones = zones
        self._save_ui_config()
        self._refresh_zone_list(min(row, len(zones) - 1))
        self._rebuild_overlays()
        self.status_label.setText("Area removed." if zones else "Add a screen area to begin.")

    def _zone_selection_changed(self, row: int) -> None:
        valid = 0 <= row < len(self.config.zones)
        if not valid:
            self._update_region_label()
            return
        if self.worker is None and 0 <= row < len(self.area_editors):
            self.area_editors[row].raise_()
        self._update_region_label()

    def _zone_mode_changed(self, row: int, mode: str) -> None:
        valid_modes = {value for _label, value in MODE_CHOICES}
        if mode not in valid_modes or not (0 <= row < len(self.config.zones)):
            return
        if self.config.zones[row].mode == mode:
            return
        self._save_all_area_editor_changes()
        self.zone_table.setCurrentCell(row, 1)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], mode=mode)
        self.config.zones = zones
        self.config.display_mode = zones[row].mode
        self._save_ui_config()
        self._refresh_zone_list(row)
        self._rebuild_overlays()
        if self.worker is not None:
            self._restart_after_stop = True
            self.stop_translation()

    def _zone_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._zone_enabled_changed(item)
        elif item.column() == 1:
            self._zone_name_changed(item)

    def _zone_enabled_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if not (0 <= row < len(self.config.zones)):
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self._save_all_area_editor_changes()
        zones = list(self.config.zones)
        if zones[row].enabled == enabled:
            return
        zones[row] = replace(zones[row], enabled=enabled)
        self.config.zones = zones
        if 0 <= row < len(self.overlays):
            if enabled:
                self.overlays[row].set_display_enabled(self.config.overlay_enabled)
            else:
                self.overlays[row].clear()
        if self.worker is not None:
            self.worker.set_zone_enabled(row, enabled)
            self._show_preset_indicators()
        self._save_ui_config()
        state = "enabled" if enabled else "disabled"
        self.status_label.setText(f"{zones[row].name} {state}.")
        self._refresh_zone_list(row)
        self._rebuild_area_editors()

    def _zone_name_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if self.worker is not None or not (0 <= row < len(self.config.zones)):
            return
        name = item.text().strip() or f"Area {row + 1}"
        self._save_all_area_editor_changes()
        if item.text() != name:
            self.zone_table.blockSignals(True)
            item.setText(name)
            self.zone_table.blockSignals(False)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], name=name)
        self.config.zones = zones
        self._save_ui_config()
        self._rebuild_area_editors()

    def _overlay_opacity_changed(self, opacity: int) -> None:
        self.config.overlay_background_opacity = max(0, min(80, int(opacity)))
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        for overlay in self.overlays:
            overlay.set_background_opacity(self.config.overlay_background_opacity)
        self._refresh_obs_output()
        self._opacity_save_timer.start()

    def _overlay_visibility_changed(self, enabled: bool) -> None:
        self.config.overlay_enabled = bool(enabled)
        for zone, overlay in zip(self.config.zones, self.overlays):
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
        if self.worker is None:
            for editor in self.area_editors:
                editor.setVisible(self.config.overlay_enabled)
                if self.config.overlay_enabled:
                    editor.raise_()
        if enabled and self.worker is not None:
            self._show_preset_indicators()
        else:
            self._hide_preset_indicators()
        self._refresh_obs_output()
        self._opacity_save_timer.start()

    def start_translation(self) -> None:
        if self.worker is not None:
            return
        if self.config.auto_game_enabled:
            if not self._refresh_auto_game_window():
                QMessageBox.information(
                    self,
                    "Game is not running",
                    f'Open "{self.config.auto_game_title or "the selected game"}" in '
                    "windowed or borderless-windowed mode, then press Start again.",
                )
                return
            self._refresh_zone_list(0)
            self._rebuild_overlays()
        if not self.config.zones:
            QMessageBox.information(self, "No translation areas", "Add at least one screen area first.")
            return
        if not any(zone.enabled for zone in self.config.zones):
            QMessageBox.information(
                self,
                "No enabled areas",
                "Enable at least one translation area before starting.",
            )
            return
        self._save_all_area_editor_changes()
        self._hide_area_editors()
        self._show_preset_indicators()
        self._save_ui_config()
        worker_config = replace(self.config, zones=list(self.config.zones))
        self._stopping = False
        self.worker = TranslationWorker(worker_config)
        self.worker.status.connect(self.status_label.setText)
        self.worker.translated.connect(self._show_translation)
        profile_signal = getattr(self.worker, "glossary_profile_changed", None)
        if profile_signal is not None:
            profile_signal.connect(self._glossary_profile_detected)
        self.worker.failed.connect(self._show_error)
        self.worker.finished.connect(self._worker_finished)
        self._set_settings_enabled(False)
        self.worker.start()
        self._start_automatic_area_detection()

    def stop_translation(self) -> None:
        if self.worker is None:
            return
        self._stopping = True
        self._stop_automatic_area_detection()
        self._clear_overlays()
        if not self._restart_after_stop:
            self._hide_preset_indicators()
        self.status_label.setText("Stopping...")
        self.worker.stop()
        self.stop_button.setEnabled(False)

    def toggle_translation(self) -> None:
        if self.worker is not None:
            self.stop_translation()
        else:
            self.start_translation()

    def scan_now(self) -> None:
        if self.worker is None:
            self.status_label.setText("Start translation before requesting a scan.")
            return
        self.worker.scan_now()
        self.status_label.setText("Scanning now...")

    def cycle_preset(self, direction: int = 1) -> None:
        names = self.config.preset_names()
        if len(names) <= 1:
            self.status_label.setText("Create another preset before using F11.")
            if self.worker is not None:
                self._show_preset_indicators()
            return
        try:
            current_index = names.index(self.config.active_preset)
        except ValueError:
            current_index = -1
        step = -1 if direction < 0 else 1
        next_name = names[(current_index + step) % len(names)]
        self.preset_combo.setCurrentText(next_name)

    def previous_preset(self) -> None:
        self.cycle_preset(-1)

    def _show_translation(
        self,
        zone_index: int,
        lines: list[OverlayLine],
        source: str,
        translated: str,
    ) -> None:
        if self._stopping:
            return
        if not (0 <= zone_index < len(self.config.zones)) or not self.config.zones[zone_index].enabled:
            return
        if 0 <= zone_index < len(self.overlays):
            self.overlays[zone_index].set_lines(lines)
        self._refresh_obs_output()
        zone_name = (
            self.config.zones[zone_index].name
            if 0 <= zone_index < len(self.config.zones)
            else f"Area {zone_index + 1}"
        )
        if source or translated:
            self._latest_zone_index = zone_index
            self._latest_source = source
            self._latest_translated = translated
            self._latest_lines = list(lines)
            self.latest_translation = self._format_latest_translation()
            self.latest_button.setEnabled(True)
            if self._latest_dialog is not None and self._latest_dialog.isVisible():
                self._latest_dialog.set_latest(
                    zone_index,
                    zone_name,
                    source,
                    translated,
                    self._target_language_name(),
                )

    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)

    def _worker_finished(self) -> None:
        self._clear_overlays()
        self.worker = None
        self._stopping = False
        self._remove_automatic_zones()
        self._set_settings_enabled(True)
        if self._selection_after_stop_requested:
            self._hide_preset_indicators()
            replace_index = self._selection_after_stop_index
            self._selection_after_stop_requested = False
            self._selection_after_stop_index = None
            self._restart_after_stop = False
            self.status_label.setText("Ready to select an area...")
            QTimer.singleShot(0, lambda: self._open_selection(replace_index))
            return
        if self._restart_after_stop:
            self._restart_after_stop = False
            if self.config.zones and any(zone.enabled for zone in self.config.zones):
                self.status_label.setText("Applying area changes...")
                QTimer.singleShot(0, self.start_translation)
            else:
                self.status_label.setText("Preset has no enabled areas.")
                self._hide_preset_indicators()
                self._rebuild_area_editors()
            return
        self.status_label.setText("Stopped")
        self._hide_preset_indicators()
        self._rebuild_area_editors()

    def _clear_overlays(self) -> None:
        for overlay in self.overlays:
            overlay.clear()
        self._refresh_obs_output()

    def _start_automatic_area_detection(self) -> None:
        if not self.config.automatic_ui_detection_enabled or self.worker is None:
            return
        if self.automatic_area_detection_worker is not None:
            self._automatic_detection_restart_requested = True
            return
        api_key = os.environ.get(
            "ROBOFLOW_API_KEY", self.config.roboflow_api_key
        ).strip()
        if not api_key:
            self.status_label.setText(
                "Live UI detection needs a Roboflow API key in Settings."
            )
            return
        region = self._automatic_area_source_region()
        if region is None:
            self.status_label.setText(
                "Live UI detection could not find the game display."
            )
            return
        model = os.environ.get(
            "ROBOFLOW_UI_MODEL", self.config.roboflow_model
        ).strip() or DEFAULT_UI_MODEL
        detector = AutomaticAreaDetectionWorker(
            region,
            self.config.source_language,
            self.config.min_confidence,
            self.config.ocr_profile,
            api_key,
            model,
            self.config.automatic_ui_detection_interval_seconds,
        )
        self.automatic_area_detection_worker = detector
        detector.status.connect(self.status_label.setText)
        detector.detected.connect(self._automatic_areas_ready)
        detector.finished.connect(self._automatic_area_detection_finished)
        detector.start()

    def _stop_automatic_area_detection(self) -> None:
        detector = self.automatic_area_detection_worker
        if detector is not None:
            detector.stop()

    def _automatic_area_detection_finished(self) -> None:
        detector = self.automatic_area_detection_worker
        self.automatic_area_detection_worker = None
        if detector is not None:
            detector.deleteLater()
        restart = self._automatic_detection_restart_requested
        self._automatic_detection_restart_requested = False
        if (
            restart
            and self.worker is not None
            and not self._stopping
            and self.config.automatic_ui_detection_enabled
        ):
            QTimer.singleShot(0, self._start_automatic_area_detection)

    def _automatic_area_source_region(self) -> CaptureRegion | None:
        if self.config.auto_game_enabled:
            target = find_game_window(
                list_game_windows(),
                self.config.auto_game_executable,
                self.config.auto_game_title,
            )
            if target is not None:
                left, top, right, bottom = target.client_rect
                return capture_region_from_display_rect(
                    QRect(left, top, right - left, bottom - top)
                )
        screens = list(QGuiApplication.screens())
        fixed = next(
            (zone for zone in self.config.zones if zone.fixed and zone.enabled),
            None,
        )
        monitor_index = fixed.region.monitor_index if fixed is not None else 0
        if not 0 <= monitor_index < len(screens):
            return None
        return capture_region_from_display_rect(screens[monitor_index].geometry())

    def _automatic_areas_ready(self, detected: list[TranslationZone]) -> None:
        if self.worker is None or self._stopping:
            return
        merged = _merge_fixed_and_automatic_zones(self.config.zones, detected)
        if _zone_signatures(merged) == _zone_signatures(self.config.zones):
            return
        self.config.zones = merged
        self._refresh_zone_list(0)
        self._rebuild_overlays()
        self.worker.set_zones(merged)

    def _remove_automatic_zones(self) -> None:
        fixed = [zone for zone in self.config.zones if zone.fixed]
        if len(fixed) == len(self.config.zones):
            return
        self.config.zones = fixed
        self._refresh_zone_list(0)
        self._rebuild_overlays()


    def _save_ui_config(self) -> None:
        self.config.source_language = str(self.language_combo.currentData() or "japan")
        self.config.target_language = str(
            self.target_language_combo.currentData() or "en"
        )
        self.config.glossary_profile = str(
            self.glossary_profile_combo.currentData() or "general"
        )
        self.config.save()

    def _set_settings_enabled(self, enabled: bool) -> None:
        self.language_combo.setEnabled(enabled)
        self.target_language_combo.setEnabled(enabled)
        self.glossary_profile_combo.setEnabled(True)
        self.settings_button.setEnabled(enabled)
        self.detect_areas_button.setEnabled(
            enabled and self.area_detection_worker is None
        )
        self.select_button.setEnabled(True)
        self.auto_game_button.setEnabled(enabled)
        self.preset_combo.setEnabled(True)
        self.new_preset_button.setEnabled(enabled)
        self.rename_preset_button.setEnabled(enabled)
        self.delete_preset_button.setEnabled(
            enabled and len(self.config.preset_names()) > 1
        )
        self.start_button.setEnabled(enabled)
        self.stop_button.setEnabled(not enabled)
        self.zone_table.setEnabled(True)
        self.zone_table.setEditTriggers(
            (
                QAbstractItemView.EditTrigger.DoubleClicked
                | QAbstractItemView.EditTrigger.EditKeyPressed
            )
            if enabled
            else QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._refresh_zone_list(self.zone_table.currentRow())
        self._zone_selection_changed(self.zone_table.currentRow())

    def _refresh_zone_list(self, selected_index: int | None = None) -> None:
        if selected_index is None:
            selected_index = self.zone_table.currentRow()
        self.zone_table.blockSignals(True)
        self.zone_table.clearContents()
        self.zone_table.setRowCount(len(self.config.zones))
        for index, zone in enumerate(self.config.zones):
            region = zone.region
            enabled_item = QTableWidgetItem()
            enabled_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if zone.fixed:
                enabled_flags |= Qt.ItemFlag.ItemIsUserCheckable
            enabled_item.setFlags(enabled_flags)
            enabled_item.setCheckState(
                Qt.CheckState.Checked if zone.enabled else Qt.CheckState.Unchecked
            )
            enabled_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            enabled_item.setToolTip(
                "Click to enable or disable this area. This stays available while translating."
            )
            self.zone_table.setItem(index, 0, enabled_item)

            name_item = QTableWidgetItem(zone.name)
            name_item.setToolTip(
                "Fixed preset area — double-click to rename"
                if zone.fixed
                else "Temporary Roboflow area — refreshed automatically"
            )
            if not zone.fixed:
                name_item.setForeground(QBrush(QColor("#60a5fa")))
            if not zone.enabled:
                name_item.setForeground(QBrush(QColor("#64748b")))
            self.zone_table.setItem(index, 1, name_item)

            mode_combo = QComboBox()
            mode_combo.setObjectName("modeChoice")
            for label, value in MODE_CHOICES:
                mode_combo.addItem(label, value)
            self._select_data(mode_combo, zone.mode)
            mode_combo.setToolTip(
                "Auto groups text naturally; manual modes override the grouping"
            )
            mode_combo.setEnabled(zone.enabled and zone.fixed)
            mode_combo.currentIndexChanged.connect(
                lambda _choice, combo=mode_combo, row=index: self._zone_mode_changed(
                    row, str(combo.currentData() or "auto")
                )
            )
            self.zone_table.setCellWidget(index, 2, mode_combo)

            size_item = QTableWidgetItem(
                f"{region.display_width} × {region.display_height}"
            )
            size_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            size_item.setFlags(size_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            size_item.setToolTip(
                "Fixed" if zone.fixed else "Automatic — not saved in the preset"
            )
            if not zone.enabled:
                size_item.setForeground(QBrush(QColor("#64748b")))
            self.zone_table.setItem(index, 3, size_item)
            self.zone_table.setRowHeight(index, 40)
        self.zone_table.blockSignals(False)
        if self.config.zones:
            selected_index = max(0, min(selected_index, len(self.config.zones) - 1))
            self.zone_table.setCurrentCell(selected_index, 1)
        else:
            self._zone_selection_changed(-1)

    def _rebuild_overlays(self) -> None:
        for overlay in self.overlays:
            overlay.close()
        self.overlays = []
        for zone in self.config.zones:
            overlay = TranslationOverlay()
            overlay.configure(
                zone,
                self.config.overlay_background_opacity,
                self.config.overlay_capture_visible,
            )
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
            self.overlays.append(overlay)
        self._refresh_obs_output()
        self._rebuild_area_editors()

    def _rebuild_area_editors(self) -> None:
        self._close_area_editors()
        if self.worker is not None or self.selectors:
            return
        for index, zone in enumerate(self.config.zones):
            editor = AreaEditor(index, zone)
            editor.save_requested.connect(self._save_area_editor)
            editor.remove_requested.connect(self._remove_area_from_editor)
            editor.selected.connect(
                lambda row: self.zone_table.setCurrentCell(row, 1)
            )
            self.area_editors.append(editor)
            editor.setVisible(self.config.overlay_enabled)
            if self.config.overlay_enabled:
                editor.raise_()

    def _hide_area_editors(self) -> None:
        for editor in self.area_editors:
            editor.hide()

    def _close_area_editors(self) -> None:
        editors = self.area_editors
        self.area_editors = []
        for editor in editors:
            editor.close()
            editor.deleteLater()

    def _show_preset_indicators(self) -> None:
        self._hide_preset_indicators()
        if not self.config.overlay_enabled:
            return
        screens = list(QGuiApplication.screens())
        if not screens:
            return
        monitor_indices = sorted(
            {
                zone.region.monitor_index
                for zone in self.config.zones
                if zone.enabled and 0 <= zone.region.monitor_index < len(screens)
            }
        )
        if not monitor_indices:
            monitor_indices = [0]
        for monitor_index in monitor_indices:
            indicator = PresetIndicator(
                self.config.active_preset,
                screens[monitor_index],
            )
            self.preset_indicators.append(indicator)
            indicator.show_indicator()

    def _hide_preset_indicators(self) -> None:
        indicators = self.preset_indicators
        self.preset_indicators = []
        for indicator in indicators:
            indicator.close()
            indicator.deleteLater()

    def _save_area_editor(self, index: int, display_rect: QRect) -> None:
        if self.worker is not None or not (0 <= index < len(self.config.zones)):
            return
        region = capture_region_from_display_rect(display_rect)
        if region is None:
            return
        zones = list(self.config.zones)
        zones[index] = replace(zones[index], region=region)
        self.config.zones = zones
        self._save_ui_config()
        if 0 <= index < len(self.area_editors):
            self.area_editors[index].commit(zones[index])
        if 0 <= index < len(self.overlays):
            self.overlays[index].configure(
                zones[index],
                self.config.overlay_background_opacity,
                self.config.overlay_capture_visible,
            )
        self._refresh_zone_list(index)
        self.status_label.setText(
            f"{zones[index].name} saved — {region.display_width} × "
            f"{region.display_height}."
        )

    def _save_all_area_editor_changes(self) -> None:
        if self.worker is not None or not self.area_editors:
            return
        zones = list(self.config.zones)
        changed: list[int] = []
        for editor in self.area_editors:
            if not editor.is_dirty or not (0 <= editor.index < len(zones)):
                continue
            region = capture_region_from_display_rect(editor.geometry())
            if region is None:
                continue
            zones[editor.index] = replace(zones[editor.index], region=region)
            changed.append(editor.index)
        if not changed:
            return
        self.config.zones = zones
        self._save_ui_config()
        for index in changed:
            if 0 <= index < len(self.area_editors):
                self.area_editors[index].commit(zones[index])
            if 0 <= index < len(self.overlays):
                self.overlays[index].configure(
                    zones[index],
                    self.config.overlay_background_opacity,
                    self.config.overlay_capture_visible,
                )

    def _update_region_label(self) -> None:
        row = self.zone_table.currentRow()
        if not (0 <= row < len(self.config.zones)):
            self.zone_table.setToolTip("Click Add to select a dialogue box or menu area.")
            return
        region = self.config.zones[row].region
        self.zone_table.setToolTip(
            f"Display {region.monitor_index + 1}  •  {region.display_width} × "
            f"{region.display_height} pixels  •  position {region.display_x}, {region.display_y}"
        )

    def closeEvent(self, event: object) -> None:
        self._save_all_area_editor_changes()
        self._auto_training_capture_timer.stop()
        self._save_ui_config()
        self._close_selectors()
        self._close_area_editors()
        self._hide_preset_indicators()
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        if self.area_detection_worker is not None:
            self.area_detection_worker.requestInterruption()
            self.area_detection_worker.wait(3000)
        if self.automatic_area_detection_worker is not None:
            self.automatic_area_detection_worker.stop()
            self.automatic_area_detection_worker.wait(3000)
        if self.training_capture_worker is not None:
            self.training_capture_worker.requestInterruption()
            self.training_capture_worker.wait(3000)
        if self.obs_output is not None:
            output = self.obs_output
            self.obs_output = None
            output.close()
        for overlay in self.overlays:
            overlay.close()
        event.accept()  # type: ignore[attr-defined]

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)
