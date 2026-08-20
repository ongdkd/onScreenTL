from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace

from PySide6.QtCore import QPoint, QRect, QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QPainter, QPen, QScreen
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

from .config import AppConfig
from .models import CaptureRegion, OverlayLine, TranslationZone
from .worker import TranslationWorker


LANGUAGES = (
    ("Japanese", "japan"),
    ("Chinese (Simplified)", "ch"),
    ("Chinese (Traditional)", "chinese_cht"),
)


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


@dataclass(slots=True)
class _OverlayCardLine:
    order: int
    text: str


@dataclass(slots=True)
class _OverlayCard:
    rectangle: QRect
    lines: list[_OverlayCardLine]


class TranslationOverlay(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._zone: TranslationZone | None = None
        self._lines: list[OverlayLine] = []
        self._display_enabled = True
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

    def configure(self, zone: TranslationZone, background_opacity: int = 28) -> None:
        self._zone = zone
        self.set_background_opacity(background_opacity)
        region = zone.region
        self.setGeometry(
            region.display_x,
            region.display_y,
            region.display_width,
            region.display_height,
        )
        self.update()

    def set_background_opacity(self, opacity: int) -> None:
        opacity = max(0, min(80, int(opacity)))
        self._background_alpha = round(255 * opacity / 100)
        self.update()

    def set_display_enabled(self, enabled: bool) -> None:
        self._display_enabled = bool(enabled)
        if not self._display_enabled or not self._lines:
            self.hide()
            return
        self._show_translation()

    def set_lines(self, lines: list[OverlayLine]) -> None:
        self._lines = list(lines)
        if not self._lines:
            self.hide()
            return
        if not self._display_enabled:
            self.hide()
            return
        self._show_translation()

    def _show_translation(self) -> None:
        self.show()
        self.raise_()
        self.update()
        QTimer.singleShot(0, self._apply_windows_overlay_flags)

    def clear(self) -> None:
        self._lines.clear()
        self.hide()

    def paintEvent(self, event: object) -> None:
        del event
        if self._zone is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        text_flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap

        cards = self._layout_cards()
        for card in cards:
            target = card.rectangle
            text = self._card_text(card.lines)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(3, 8, 18, self._background_alpha))
            painter.drawRoundedRect(target, 6, 6)

            text_rect = target.adjusted(6, 3, -6, -3)
            font = self._fit_font(painter, text_rect, text)
            painter.setFont(font)
            painter.setPen(QColor(0, 0, 0, 210))
            painter.drawText(text_rect.translated(1, 1), text_flags, text)
            painter.setPen(QColor("#f8fafc"))
            painter.drawText(text_rect, text_flags, text)

    def _layout_targets(self) -> list[tuple[QRect, str]]:
        return [
            (card.rectangle, self._card_text(card.lines))
            for card in self._layout_cards()
        ]

    def _layout_cards(self) -> list[_OverlayCard]:
        entries: list[_OverlayCard] = []
        for index, line in enumerate(self._lines):
            target = self._target_rect(line)
            if target.isEmpty() or not line.text.strip():
                continue
            target = self._ensure_text_height(target, line.text)
            entries.append(
                _OverlayCard(
                    target,
                    [_OverlayCardLine(index, line.text.strip())],
                )
            )

        # Keep every translation independent. Each card starts at its source
        # position and moves only as far as needed to clear cards already laid
        # out in reading order.
        bounds = self.rect().adjusted(2, 2, -2, -2)
        placed: list[_OverlayCard] = []
        for card in sorted(
            entries, key=lambda item: (item.rectangle.top(), item.rectangle.left())
        ):
            rectangle = self._nearest_free_rect(
                card.rectangle,
                [item.rectangle for item in placed],
                bounds,
            )
            placed.append(_OverlayCard(rectangle, card.lines))
        return placed

    @staticmethod
    def _card_text(lines: list[_OverlayCardLine]) -> str:
        ordered = sorted(lines, key=lambda line: line.order)
        return "\n".join(line.text for line in ordered)

    def _nearest_free_rect(
        self,
        desired: QRect,
        occupied: list[QRect],
        bounds: QRect,
    ) -> QRect:
        desired = self._clamp_rect(desired, bounds)
        gap = 4

        def is_free(candidate: QRect) -> bool:
            padded = candidate.adjusted(-gap, -gap, gap, gap)
            return all(not padded.intersects(rectangle) for rectangle in occupied)

        if is_free(desired):
            return desired

        candidates: dict[tuple[int, int], QRect] = {}

        def add_candidate(left: int, top: int) -> None:
            candidate = QRect(left, top, desired.width(), desired.height())
            candidate = self._clamp_rect(candidate, bounds)
            candidates[(candidate.left(), candidate.top())] = candidate

        add_candidate(desired.left(), desired.top())
        for rectangle in occupied:
            above = rectangle.top() - desired.height() - gap
            below = rectangle.bottom() + gap + 1
            left = rectangle.left() - desired.width() - gap
            right = rectangle.right() + gap + 1
            add_candidate(desired.left(), above)
            add_candidate(desired.left(), below)
            add_candidate(left, desired.top())
            add_candidate(right, desired.top())
            add_candidate(left, above)
            add_candidate(right, above)
            add_candidate(left, below)
            add_candidate(right, below)

        def distance(candidate: QRect) -> tuple[int, int, int]:
            x_distance = candidate.center().x() - desired.center().x()
            y_distance = candidate.center().y() - desired.center().y()
            return (
                x_distance * x_distance + y_distance * y_distance,
                abs(y_distance),
                abs(x_distance),
            )

        for candidate in sorted(candidates.values(), key=distance):
            if is_free(candidate):
                return candidate

        # Dense pages occasionally need a broader search. Scan a compact grid
        # and select the available position closest to the source label.
        maximum_left = bounds.right() - desired.width() + 1
        maximum_top = bounds.bottom() - desired.height() + 1
        step = 8
        x_positions = list(range(bounds.left(), maximum_left + 1, step))
        y_positions = list(range(bounds.top(), maximum_top + 1, step))
        if not x_positions or x_positions[-1] != maximum_left:
            x_positions.append(maximum_left)
        if not y_positions or y_positions[-1] != maximum_top:
            y_positions.append(maximum_top)
        best: QRect | None = None
        best_distance: tuple[int, int, int] | None = None
        for top in y_positions:
            for left in x_positions:
                candidate = QRect(left, top, desired.width(), desired.height())
                if not is_free(candidate):
                    continue
                candidate_distance = distance(candidate)
                if best_distance is None or candidate_distance < best_distance:
                    best = candidate
                    best_distance = candidate_distance
        return best if best is not None else desired

    def _ensure_text_height(self, rectangle: QRect, text: str) -> QRect:
        bounds = self.rect().adjusted(2, 2, -2, -2)
        if bounds.isEmpty():
            return QRect()
        rectangle = self._clamp_rect(rectangle, bounds)
        usable_width = max(20, rectangle.width() - 12)
        characters_per_line = max(8, usable_width // 7)
        visual_lines = sum(
            max(1, (len(part) + characters_per_line - 1) // characters_per_line)
            for part in (text.splitlines() or [text])
        )
        needed_height = min(bounds.height(), max(rectangle.height(), visual_lines * 16 + 8))
        if needed_height > rectangle.height():
            center_y = rectangle.center().y()
            rectangle.setHeight(needed_height)
            rectangle.moveTop(center_y - needed_height // 2)
        return self._clamp_rect(rectangle, bounds)

    def _target_rect(self, line: OverlayLine) -> QRect:
        target = self._source_rect(line)
        if target.isEmpty() or self._zone is None:
            return QRect()
        if self._zone.mode == "dialogue":
            minimum_height = min(self.height(), max(40, round(self.height() * 0.34)))
            if target.height() < minimum_height:
                target.setTop(max(0, target.center().y() - minimum_height // 2))
                target.setHeight(minimum_height)
            target = target.adjusted(-5, -2, 5, 2)
        else:
            minimum_width = min(self.width(), max(72, len(line.text) * 7))
            if target.width() < minimum_width:
                center = target.center().x()
                target.setLeft(center - minimum_width // 2)
                target.setWidth(minimum_width)
            target = target.adjusted(-3, -2, 3, 2)
        return self._clamp_rect(target, self.rect().adjusted(2, 2, -2, -2))

    def _source_rect(self, line: OverlayLine) -> QRect:
        if self._zone is None:
            return QRect()
        region = self._zone.region
        if region.width <= 0 or region.height <= 0:
            return QRect()
        x_scale = self.width() / region.width
        y_scale = self.height() / region.height
        left, top, right, bottom = line.box
        target = QRect(
            round(left * x_scale),
            round(top * y_scale),
            max(1, round((right - left) * x_scale)),
            max(1, round((bottom - top) * y_scale)),
        )
        return self._clamp_rect(target, self.rect().adjusted(2, 2, -2, -2))

    @staticmethod
    def _clamp_rect(rectangle: QRect, bounds: QRect) -> QRect:
        if rectangle.isEmpty() or bounds.isEmpty():
            return QRect()
        rectangle = QRect(rectangle)
        rectangle.setWidth(min(rectangle.width(), bounds.width()))
        rectangle.setHeight(min(rectangle.height(), bounds.height()))
        rectangle.moveLeft(
            max(bounds.left(), min(rectangle.left(), bounds.right() - rectangle.width() + 1))
        )
        rectangle.moveTop(
            max(bounds.top(), min(rectangle.top(), bounds.bottom() - rectangle.height() + 1))
        )
        return rectangle

    @staticmethod
    def _fit_font(painter: QPainter, rectangle: QRect, text: str) -> QFont:
        maximum = min(26, max(11, round(rectangle.height() * 0.48)))
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        for size in range(maximum, 9, -1):
            font = QFont("Segoe UI", size, QFont.Weight.DemiBold)
            painter.setFont(font)
            measured = painter.fontMetrics().boundingRect(rectangle, flags, text)
            if measured.width() <= rectangle.width() and measured.height() <= rectangle.height():
                return font
        return QFont("Segoe UI", 9, QFont.Weight.DemiBold)

    def _apply_windows_overlay_flags(self) -> None:
        if not self.isVisible():
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32
            # Keep the overlay above borderless games without activating it.
            user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)
            # Prevent supported Windows capture APIs from feeding the overlay back to OCR.
            user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
        except (AttributeError, OSError, TypeError, ValueError):
            pass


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
            "Tune recognition speed and choose how translated text is delivered."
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
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(150, 5000)
        self.interval_spin.setSingleStep(50)
        self.interval_spin.setSuffix(" ms")
        opacity_widget = QWidget()
        opacity_layout = QHBoxLayout(opacity_widget)
        opacity_layout.setContentsMargins(0, 0, 0, 0)
        opacity_layout.setSpacing(10)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 80)
        self.opacity_slider.setSingleStep(1)
        self.opacity_slider.setPageStep(5)
        self.opacity_slider.setValue(config.overlay_background_opacity)
        self.opacity_value_label = QLabel(f"{self.opacity_slider.value()}%")
        self.opacity_value_label.setObjectName("opacityValue")
        self.opacity_value_label.setMinimumWidth(38)
        self.opacity_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        opacity_layout.addWidget(self.opacity_slider, 1)
        opacity_layout.addWidget(self.opacity_value_label)

        self._select_data(self.speed_combo, config.ocr_profile)
        self._select_data(self.translator_combo, config.translator)
        self.api_key_edit.setText(config.deepl_api_key)
        self.interval_spin.setValue(config.scan_interval_ms)
        form.addRow("OCR quality", self.speed_combo)
        form.addRow("Translator", self.translator_combo)
        form.addRow("DeepL key", self.api_key_edit)
        form.addRow("Scan interval", self.interval_spin)
        form.addRow("Overlay background", opacity_widget)
        layout.addWidget(card)

        note = QLabel(
            "Fast is recommended during gameplay. DeepL requires an API key; "
            "Google is keyless but may be rate-limited."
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
        self.opacity_slider.valueChanged.connect(
            lambda value: self.opacity_value_label.setText(f"{value}%")
        )
        self._provider_changed()

    def apply_to(self, config: AppConfig) -> None:
        config.ocr_profile = str(self.speed_combo.currentData() or "fast")
        config.translator = str(self.translator_combo.currentData() or "google")
        config.deepl_api_key = self.api_key_edit.text().strip()
        config.scan_interval_ms = self.interval_spin.value()
        config.overlay_background_opacity = self.opacity_slider.value()

    def _provider_changed(self) -> None:
        self.api_key_edit.setEnabled(self.translator_combo.currentData() == "deepl")

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.worker: TranslationWorker | None = None
        self._stopping = False
        self.selectors: list[RegionSelector] = []
        self.overlays: list[TranslationOverlay] = []
        self._pending_replace_index: int | None = None
        self._opacity_save_timer = QTimer(self)
        self._opacity_save_timer.setSingleShot(True)
        self._opacity_save_timer.setInterval(250)
        self._opacity_save_timer.timeout.connect(self.config.save)
        self.latest_translation = ""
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
        self.settings_button = QPushButton("Settings")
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
        zone_hint = QLabel("Each area translates independently")
        zone_hint.setObjectName("muted")
        zone_header.addWidget(zone_hint)
        zone_layout.addLayout(zone_header)

        language_row = QHBoxLayout()
        language_label = QLabel("Game language")
        language_label.setObjectName("fieldLabel")
        self.language_combo = QComboBox()
        for label, value in LANGUAGES:
            self.language_combo.addItem(label, value)
        language_row.addWidget(language_label)
        language_row.addWidget(self.language_combo, 1)
        zone_layout.addLayout(language_row)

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
        self.zone_table.setColumnWidth(2, 136)
        self.zone_table.setMinimumHeight(175)
        zone_layout.addWidget(self.zone_table, 1)

        zone_buttons = QHBoxLayout()
        self.select_button = QPushButton("Add")
        self.replace_button = QPushButton("Reselect")
        self.remove_button = QPushButton("Remove")
        self.preview_button = QPushButton("Preview")
        zone_buttons.addWidget(self.select_button)
        zone_buttons.addWidget(self.replace_button)
        zone_buttons.addWidget(self.remove_button)
        zone_buttons.addStretch()
        zone_buttons.addWidget(self.preview_button)
        zone_layout.addLayout(zone_buttons)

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
            "Hide or restore translation overlays without stopping translation"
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
        run_buttons.addWidget(self.stop_button, 1)
        layout.addLayout(run_buttons)

        # Keep a status sink for worker and hotkey messages without occupying
        # permanent space in the compact control window.
        self.status_label = QLabel("Ready", root)
        self.status_label.hide()
        help_label = QLabel(
            "F8 start/stop  •  F9 add area  •  F10 scan now  •  "
            "Use borderless-windowed mode"
        )
        help_label.setObjectName("muted")
        help_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(help_label)

        self.setCentralWidget(root)
        self.select_button.clicked.connect(self.select_region)
        self.replace_button.clicked.connect(self.replace_selected_region)
        self.remove_button.clicked.connect(self.remove_selected_zone)
        self.preview_button.clicked.connect(self.preview_overlay)
        self.start_button.clicked.connect(self.start_translation)
        self.stop_button.clicked.connect(self.stop_translation)
        self.settings_button.clicked.connect(self.open_settings)
        self.latest_button.clicked.connect(self.show_latest_translation)
        self.zone_table.currentCellChanged.connect(
            lambda row, _column, _old_row, _old_column: self._zone_selection_changed(row)
        )
        self.zone_table.itemChanged.connect(self._zone_item_changed)
        self.overlay_enabled_checkbox.toggled.connect(self._overlay_visibility_changed)
        self.live_opacity_slider.valueChanged.connect(self._overlay_opacity_changed)

    @staticmethod
    def _section(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("section")
        return label

    def _load_config_into_ui(self) -> None:
        self._select_data(self.language_combo, self.config.source_language)
        self.live_opacity_slider.blockSignals(True)
        self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
        self.live_opacity_slider.blockSignals(False)
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        self.overlay_enabled_checkbox.blockSignals(True)
        self.overlay_enabled_checkbox.setChecked(self.config.overlay_enabled)
        self.overlay_enabled_checkbox.blockSignals(False)

    def open_settings(self) -> None:
        if self.worker is not None:
            return
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            dialog.apply_to(self.config)
            self.config.save()
            self.live_opacity_slider.blockSignals(True)
            self.live_opacity_slider.setValue(self.config.overlay_background_opacity)
            self.live_opacity_slider.blockSignals(False)
            self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
            self._rebuild_overlays()
            provider = "DeepL" if self.config.translator == "deepl" else "Google"
            quality = self.config.ocr_profile.capitalize()
            self.status_label.setText(f"Settings saved — {quality} OCR, {provider} translation.")

    def show_latest_translation(self) -> None:
        if not self.latest_translation:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Latest translation — OnScreenTL")
        dialog.resize(620, 420)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 18, 18, 18)
        view = QTextEdit()
        view.setReadOnly(True)
        view.setPlainText(self.latest_translation)
        layout.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def select_region(self) -> None:
        self._begin_selection(None)

    def replace_selected_region(self) -> None:
        row = self.zone_table.currentRow()
        if row >= 0:
            self._begin_selection(row)

    def _begin_selection(self, replace_index: int | None) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Translation is running", "Stop translation before changing areas.")
            return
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
        mode = self.config.display_mode if self.config.display_mode in {"dialogue", "ui"} else "dialogue"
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

    def _selection_cancelled(self) -> None:
        self._close_selectors()
        self._pending_replace_index = None
        self.status_label.setText("Area selection cancelled.")

    def _close_selectors(self) -> None:
        selectors = self.selectors
        self.selectors = []
        for selector in selectors:
            selector.close()
            selector.deleteLater()

    def remove_selected_zone(self) -> None:
        row = self.zone_table.currentRow()
        if row < 0 or self.worker is not None:
            return
        zones = list(self.config.zones)
        if row >= len(zones):
            return
        zones.pop(row)
        self.config.zones = zones
        self._save_ui_config()
        self._refresh_zone_list(min(row, len(zones) - 1))
        self._rebuild_overlays()
        self.status_label.setText("Area removed." if zones else "Add a screen area to begin.")

    def _zone_selection_changed(self, row: int) -> None:
        valid = 0 <= row < len(self.config.zones)
        self.replace_button.setEnabled(valid and self.worker is None)
        self.remove_button.setEnabled(valid and self.worker is None)
        self.preview_button.setEnabled(valid and self.worker is None)
        if not valid:
            self._update_region_label()
            return
        self._update_region_label()

    def _zone_mode_toggled(self, row: int, menu_mode: bool) -> None:
        if self.worker is not None or not (0 <= row < len(self.config.zones)):
            return
        self.zone_table.setCurrentCell(row, 1)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], mode="ui" if menu_mode else "dialogue")
        self.config.zones = zones
        self.config.display_mode = zones[row].mode
        self._save_ui_config()
        self._refresh_zone_list(row)
        self._rebuild_overlays()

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
        self._save_ui_config()
        state = "enabled" if enabled else "disabled"
        self.status_label.setText(f"{zones[row].name} {state}.")
        self._refresh_zone_list(row)

    def _zone_name_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if self.worker is not None or not (0 <= row < len(self.config.zones)):
            return
        name = item.text().strip() or f"Area {row + 1}"
        if item.text() != name:
            self.zone_table.blockSignals(True)
            item.setText(name)
            self.zone_table.blockSignals(False)
        zones = list(self.config.zones)
        zones[row] = replace(zones[row], name=name)
        self.config.zones = zones
        self._save_ui_config()

    def _overlay_opacity_changed(self, opacity: int) -> None:
        self.config.overlay_background_opacity = max(0, min(80, int(opacity)))
        self.live_opacity_value.setText(f"{self.config.overlay_background_opacity}%")
        for overlay in self.overlays:
            overlay.set_background_opacity(self.config.overlay_background_opacity)
        self._opacity_save_timer.start()

    def _overlay_visibility_changed(self, enabled: bool) -> None:
        self.config.overlay_enabled = bool(enabled)
        for zone, overlay in zip(self.config.zones, self.overlays):
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
        self._opacity_save_timer.start()

    def start_translation(self) -> None:
        if self.worker is not None:
            return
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
        self._save_ui_config()
        worker_config = replace(self.config, zones=list(self.config.zones))
        self._stopping = False
        self.worker = TranslationWorker(worker_config)
        self.worker.status.connect(self.status_label.setText)
        self.worker.translated.connect(self._show_translation)
        self.worker.failed.connect(self._show_error)
        self.worker.finished.connect(self._worker_finished)
        self._set_settings_enabled(False)
        self.worker.start()

    def stop_translation(self) -> None:
        if self.worker is None:
            return
        self._stopping = True
        self._clear_overlays()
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

    def preview_overlay(self) -> None:
        row = self.zone_table.currentRow()
        if not (0 <= row < len(self.config.zones)):
            QMessageBox.information(self, "No area selected", "Select a translation area first.")
            return
        zone = self.config.zones[row]
        if not zone.enabled:
            QMessageBox.information(self, "Area disabled", "Enable this area before previewing it.")
            return
        region = zone.region
        margin_x = max(4, round(region.width * 0.06))
        margin_y = max(4, round(region.height * 0.18))
        text = "Translation overlay preview" if zone.mode == "dialogue" else "Menu label"
        line = OverlayLine(
            (margin_x, margin_y, region.width - margin_x, region.height - margin_y),
            text,
        )
        self.overlays[row].set_lines([line])
        self.status_label.setText(f"Previewing {zone.name} for three seconds.")
        QTimer.singleShot(3000, self.overlays[row].clear)

    def _show_translation(
        self,
        zone_index: int,
        lines: list[OverlayLine],
        source: str,
        english: str,
    ) -> None:
        if self._stopping:
            return
        if not (0 <= zone_index < len(self.config.zones)) or not self.config.zones[zone_index].enabled:
            return
        if 0 <= zone_index < len(self.overlays):
            self.overlays[zone_index].set_lines(lines)
        zone_name = (
            self.config.zones[zone_index].name
            if 0 <= zone_index < len(self.config.zones)
            else f"Area {zone_index + 1}"
        )
        if source or english:
            self.latest_translation = (
                f"{zone_name}\n\nSOURCE\n{source}\n\nENGLISH\n{english}"
            )
            self.latest_button.setEnabled(True)

    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)

    def _worker_finished(self) -> None:
        self._clear_overlays()
        self.worker = None
        self._stopping = False
        self._set_settings_enabled(True)
        self.status_label.setText("Stopped")

    def _clear_overlays(self) -> None:
        for overlay in self.overlays:
            overlay.clear()

    def _save_ui_config(self) -> None:
        self.config.source_language = str(self.language_combo.currentData() or "japan")
        self.config.save()

    def _set_settings_enabled(self, enabled: bool) -> None:
        self.language_combo.setEnabled(enabled)
        self.settings_button.setEnabled(enabled)
        self.select_button.setEnabled(enabled)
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
            enabled_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            enabled_item.setCheckState(
                Qt.CheckState.Checked if zone.enabled else Qt.CheckState.Unchecked
            )
            enabled_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            enabled_item.setToolTip(
                "Click to enable or disable this area. This stays available while translating."
            )
            self.zone_table.setItem(index, 0, enabled_item)

            name_item = QTableWidgetItem(zone.name)
            name_item.setToolTip("Double-click to rename this area")
            if not zone.enabled:
                name_item.setForeground(QBrush(QColor("#64748b")))
            self.zone_table.setItem(index, 1, name_item)

            mode_toggle = QPushButton()
            mode_toggle.setObjectName("modeToggle")
            mode_toggle.setCheckable(True)
            mode_toggle.setChecked(zone.mode == "ui")
            mode_toggle.setText("Menu / UI" if zone.mode == "ui" else "Dialogue")
            mode_toggle.setToolTip("Click to switch translation mode")
            mode_toggle.setEnabled(self.worker is None and zone.enabled)
            mode_toggle.clicked.connect(
                lambda checked, row=index: self._zone_mode_toggled(row, checked)
            )
            self.zone_table.setCellWidget(index, 2, mode_toggle)

            size_item = QTableWidgetItem(
                f"{region.display_width} × {region.display_height}"
            )
            size_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            size_item.setFlags(size_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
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
            overlay.configure(zone, self.config.overlay_background_opacity)
            overlay.set_display_enabled(self.config.overlay_enabled and zone.enabled)
            self.overlays.append(overlay)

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
        self._save_ui_config()
        self._close_selectors()
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
        for overlay in self.overlays:
            overlay.close()
        event.accept()  # type: ignore[attr-defined]

    @staticmethod
    def _select_data(combo: QComboBox, value: object) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)
