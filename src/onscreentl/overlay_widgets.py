"""Click-through translation overlays and OBS output widgets."""

from __future__ import annotations

import ctypes
import time
from statistics import median

from PySide6.QtCore import QPoint, QRect, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QScreen,
)
from PySide6.QtWidgets import QWidget

from .models import OverlayLine, TranslationZone
from .overlay.cards import Card, CardTarget, CardTracker
from .overlay.layout import clamp_to_bounds, resolve_collisions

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




