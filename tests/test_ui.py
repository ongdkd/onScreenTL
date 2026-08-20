from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton
from PySide6.QtCore import Qt

from onscreentl.config import AppConfig
from onscreentl.models import CaptureRegion, OverlayLine, TranslationZone
from onscreentl.ui import MainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _window(monkeypatch) -> MainWindow:
    _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    region = CaptureRegion(10, 20, 360, 120, 10, 20, 370, 140)
    return MainWindow(
        AppConfig(zones=[TranslationZone(region, "dialogue", "Dialogue box")])
    )


def test_area_table_renames_and_toggles_mode(monkeypatch) -> None:
    window = _window(monkeypatch)

    name_item = window.zone_table.item(0, 1)
    name_item.setText("Main dialogue")
    assert window.config.zones[0].name == "Main dialogue"

    mode_toggle = window.zone_table.cellWidget(0, 2)
    assert isinstance(mode_toggle, QPushButton)
    mode_toggle.click()
    assert window.config.zones[0].mode == "ui"
    assert window.zone_table.cellWidget(0, 2).text() == "Menu / UI"

    window.close()


def test_overlay_opacity_stays_live_while_running(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.worker = object()  # The live opacity control intentionally ignores the worker lock.

    window.live_opacity_slider.setValue(63)

    assert window.config.overlay_background_opacity == 63
    assert window.live_opacity_value.text() == "63%"
    assert window.overlays[0]._background_alpha == round(255 * 0.63)

    window.worker = None
    window.close()


def test_stop_immediately_clears_translation_overlays(monkeypatch) -> None:
    window = _window(monkeypatch)

    class FakeWorker:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    worker = FakeWorker()
    window.worker = worker
    window.overlays[0].set_lines([OverlayLine((0, 0, 300, 80), "Translated text")])

    window.stop_translation()

    assert worker.stopped
    assert window._stopping
    assert window.overlays[0]._lines == []
    assert window.overlays[0].isHidden()

    window.worker = None
    window.close()


def test_translation_checkbox_hides_and_restores_latest_overlay(monkeypatch) -> None:
    window = _window(monkeypatch)
    overlay = window.overlays[0]
    overlay.set_lines([OverlayLine((0, 0, 300, 80), "Translated text")])
    assert not overlay.isHidden()

    window.overlay_enabled_checkbox.setChecked(False)
    assert window.config.overlay_enabled is False
    assert overlay.isHidden()
    assert overlay._lines[0].text == "Translated text"

    # New translations continue to be retained while their overlay is hidden.
    overlay.set_lines([OverlayLine((0, 0, 300, 80), "New translation")])
    assert overlay.isHidden()

    window.overlay_enabled_checkbox.setChecked(True)
    assert window.config.overlay_enabled is True
    assert not overlay.isHidden()
    assert overlay._lines[0].text == "New translation"

    window.close()


def test_area_can_be_disabled_and_enabled_while_translating(monkeypatch) -> None:
    window = _window(monkeypatch)

    class FakeWorker:
        changes: list[tuple[int, bool]] = []

        def set_zone_enabled(self, zone_index: int, enabled: bool) -> None:
            self.changes.append((zone_index, enabled))

    worker = FakeWorker()
    window.worker = worker
    overlay = window.overlays[0]
    overlay.set_lines([OverlayLine((0, 0, 300, 80), "Translated text")])
    enabled_item = window.zone_table.item(0, 0)

    enabled_item.setCheckState(Qt.CheckState.Unchecked)
    assert window.config.zones[0].enabled is False
    assert overlay.isHidden()
    assert overlay._lines == []
    assert worker.changes == [(0, False)]

    window.zone_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    assert window.config.zones[0].enabled is True
    assert worker.changes == [(0, False), (0, True)]

    window.worker = None
    window.close()


def test_dense_overlay_labels_stay_separate_without_overlap(monkeypatch) -> None:
    window = _window(monkeypatch)
    overlay = window.overlays[0]
    overlay.set_lines(
        [
            OverlayLine((10, 10, 85, 30), "Start a new conversation"),
            OverlayLine((90, 12, 160, 32), "Official server announcements"),
            OverlayLine((12, 36, 155, 56), "Community news and scheduled events"),
            OverlayLine((220, 85, 340, 110), "Sign in"),
        ]
    )

    layout = overlay._layout_targets()

    assert "Start a new conversation" in "\n".join(text for _rect, text in layout)
    assert len(layout) == 4
    assert {text for _rectangle, text in layout} == {
        "Start a new conversation",
        "Official server announcements",
        "Community news and scheduled events",
        "Sign in",
    }
    for index, (rectangle, _text) in enumerate(layout):
        assert overlay.rect().contains(rectangle)
        for other, _other_text in layout[index + 1 :]:
            assert not rectangle.intersects(other)

    window.close()
