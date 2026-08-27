"""Stopped-mode region selection and persistent area editors."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QScreen
from PySide6.QtWidgets import QPushButton, QWidget

from .models import CaptureRegion, TranslationZone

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



