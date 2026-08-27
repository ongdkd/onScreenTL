from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit
from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import QColor

from onscreentl.config import AppConfig
from onscreentl.game_detection import GameWindow
from onscreentl.models import CaptureRegion, OcrLine, OverlayLine, TranslationZone
from onscreentl.ui_detection import UiDetection, UiDetectionError
from onscreentl.ui import MainWindow, SettingsDialog
import onscreentl.detection_workers as detection_workers_module
import onscreentl.ui as ui_module


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _window(monkeypatch) -> MainWindow:
    _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    region = CaptureRegion(10, 20, 360, 120, 10, 20, 370, 140)
    return MainWindow(
        AppConfig(zones=[TranslationZone(region, "dialogue", "Dialogue box")])
    )


def test_training_capture_worker_saves_the_clean_captured_frame(
    monkeypatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}

    class FakeCapture:
        def __init__(self, monitor_index: int) -> None:
            captured["monitor"] = monitor_index

        def grab(self, region):
            captured["region"] = region
            return __import__("numpy").zeros((20, 30, 3), dtype="uint8")

        def close(self) -> None:
            captured["closed"] = True

    def save(frame, dataset_name, *, output_directory=None):
        captured["frame_shape"] = frame.shape
        captured["dataset"] = dataset_name
        captured["output_directory"] = output_directory
        return tmp_path / "shot.png"

    monkeypatch.setattr(detection_workers_module, "ScreenCapture", FakeCapture)
    monkeypatch.setattr(detection_workers_module, "save_training_screenshot", save)
    region = CaptureRegion(10, 20, 360, 120, 10, 20, 370, 140, 0)
    worker = ui_module.TrainingCaptureWorker(region, "lotm", tmp_path)
    saved: list[str] = []
    worker.saved.connect(saved.append)

    worker.run()

    assert captured["monitor"] == 0
    assert captured["region"] == region.capture_tuple
    assert captured["frame_shape"] == (20, 30, 3)
    assert captured["dataset"] == "lotm"
    assert captured["output_directory"] == tmp_path
    assert captured["closed"] is True
    assert saved == [str(tmp_path / "shot.png")]


def test_auto_training_capture_starts_immediately_and_can_be_stopped(
    monkeypatch,
) -> None:
    window = _window(monkeypatch)
    requested: list[bool] = []
    monkeypatch.setattr(
        window,
        "capture_training_screenshot",
        lambda automatic=False: requested.append(automatic),
    )

    window.auto_training_capture_button.setChecked(True)

    assert window.auto_training_capture_button.text() == "Auto shots: On"
    assert requested == [True]

    window.auto_training_capture_button.setChecked(False)

    assert window.auto_training_capture_button.text() == "Auto shots: Off"
    assert not window._auto_training_capture_timer.isActive()
    window.close()


def test_area_detection_worker_prefers_supported_learned_areas(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeCapture:
        def __init__(self, monitor_index: int) -> None:
            calls["monitor"] = monitor_index

        def grab(self, region):
            calls["region"] = region
            return __import__("numpy").zeros((100, 200, 3), dtype="uint8")

        def close(self) -> None:
            calls["closed"] = True

    class FakeDetector:
        def __init__(self, api_key, model_id, timeout_seconds):
            calls["detector"] = (api_key, model_id, timeout_seconds)

        def detect(self, frame):
            calls["detected_shape"] = frame.shape
            return [
                UiDetection((10, 10, 190, 80), "quest_list", 0.96),
                UiDetection((30, 20, 100, 50), "auto_text", 0.99),
            ]

    class FakeOcr:
        def __init__(self, *args, **kwargs):
            calls["ocr"] = (args, kwargs)

        def recognize(self, frame):
            calls["ocr_shape"] = frame.shape
            return [
                OcrLine((20, 20, 180, 42), "这是一段任务说明文字", 0.99),
            ]

    monkeypatch.setattr(detection_workers_module, "ScreenCapture", FakeCapture)
    monkeypatch.setattr(detection_workers_module, "RoboflowUiDetector", FakeDetector)
    monkeypatch.setattr(detection_workers_module, "PaddleOcrEngine", FakeOcr)
    region = CaptureRegion(20, 40, 400, 200, 0, 0, 200, 100, 1)
    worker = ui_module.AreaDetectionWorker(
        region,
        "ch",
        0.55,
        "fast",
        "secret",
        "lord-of-mysteries-ui-detector/4",
    )
    detected: list[list[TranslationZone]] = []
    worker.detected.connect(detected.append)

    worker.run()

    assert calls["detector"] == (
        "secret",
        "lord-of-mysteries-ui-detector/4",
        12.0,
    )
    assert calls["closed"] is True
    assert calls["ocr_shape"] == (100, 200, 3)
    assert len(detected) == 1
    assert len(detected[0]) == 1
    assert detected[0][0].mode == "quest"
    assert detected[0][0].name == "Detected quest list 1"


def test_area_detection_worker_falls_back_to_local_ocr(monkeypatch) -> None:
    class FakeCapture:
        def __init__(self, _monitor_index: int) -> None:
            pass

        def grab(self, _region):
            return __import__("numpy").zeros((100, 200, 3), dtype="uint8")

        def close(self) -> None:
            pass

    class FailingDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, _frame):
            raise UiDetectionError("offline")

    class FakeOcr:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, _frame):
            return [OcrLine((20, 65, 180, 90), "这是一句完整的对话。", 0.99)]

    monkeypatch.setattr(detection_workers_module, "ScreenCapture", FakeCapture)
    monkeypatch.setattr(detection_workers_module, "RoboflowUiDetector", FailingDetector)
    monkeypatch.setattr(detection_workers_module, "PaddleOcrEngine", FakeOcr)
    region = CaptureRegion(0, 0, 200, 100, 0, 0, 200, 100)
    worker = ui_module.AreaDetectionWorker(
        region, "ch", 0.55, "fast", "secret", "example/4"
    )
    detected: list[list[TranslationZone]] = []
    statuses: list[str] = []
    worker.detected.connect(detected.append)
    worker.status.connect(statuses.append)

    worker.run()

    assert len(detected) == 1
    assert detected[0][0].mode == "dialogue"
    assert any("trying local OCR" in status for status in statuses)


def test_automatic_area_detection_marks_live_areas_temporary(monkeypatch) -> None:
    class FakeCapture:
        def __init__(self, _monitor_index: int) -> None:
            pass

        def grab(self, _region):
            return __import__("numpy").zeros((120, 240, 3), dtype="uint8")

        def close(self) -> None:
            pass

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, _frame):
            return [UiDetection((10, 10, 220, 100), "quest_list", 0.95)]

    class FakeOcr:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, _frame):
            return [OcrLine((20, 20, 200, 44), "时代的浪潮 主线任务", 0.99)]

    monkeypatch.setattr(detection_workers_module, "ScreenCapture", FakeCapture)
    monkeypatch.setattr(detection_workers_module, "RoboflowUiDetector", FakeDetector)
    monkeypatch.setattr(detection_workers_module, "PaddleOcrEngine", FakeOcr)
    region = CaptureRegion(0, 0, 240, 120, 0, 0, 240, 120)
    worker = ui_module.AutomaticAreaDetectionWorker(
        region, "ch", 0.55, "fast", "secret", "example/4", 10
    )
    detected: list[list[TranslationZone]] = []
    worker.detected.connect(detected.append)
    interruption_checks = {"count": 0}

    def interrupted() -> bool:
        interruption_checks["count"] += 1
        return interruption_checks["count"] > 1

    monkeypatch.setattr(worker, "isInterruptionRequested", interrupted)
    monkeypatch.setattr(worker, "_wait_for_next_scan", lambda: None)
    worker.run()
    _app().processEvents()

    assert len(detected) == 1
    assert detected[0][0].mode == "quest"
    assert detected[0][0].name == "Auto quest list 1"
    assert detected[0][0].fixed is False


def test_live_area_merge_preserves_fixed_and_replaces_old_automatic() -> None:
    fixed = TranslationZone(
        CaptureRegion(0, 0, 300, 120, 0, 0, 300, 120),
        "dialogue",
        "Fixed dialogue",
    )
    old = TranslationZone(
        CaptureRegion(400, 100, 180, 160, 400, 100, 580, 260),
        "ui",
        "Old automatic",
        fixed=False,
    )
    duplicate = TranslationZone(
        CaptureRegion(20, 10, 220, 90, 20, 10, 240, 100),
        "dialogue",
        "Auto dialogue",
        fixed=False,
    )
    quest = TranslationZone(
        CaptureRegion(500, 200, 220, 180, 500, 200, 720, 380),
        "quest",
        "Auto quest list 1",
        fixed=False,
    )

    merged = ui_module._merge_fixed_and_automatic_zones(
        [fixed, old], [duplicate, quest]
    )

    assert merged == [fixed, quest]


def test_live_area_merge_preserves_matching_automatic_zone_id() -> None:
    old = TranslationZone(
        CaptureRegion(400, 100, 180, 160, 400, 100, 580, 260),
        "ui",
        "Old automatic",
        fixed=False,
    )
    refreshed = TranslationZone(
        CaptureRegion(410, 105, 180, 160, 410, 105, 590, 265),
        "ui",
        "Detected UI 1",
        fixed=False,
    )

    merged = ui_module._merge_fixed_and_automatic_zones([old], [refreshed])

    assert len(merged) == 1
    assert merged[0].zone_id == old.zone_id
    assert merged[0].region == refreshed.region


def test_live_area_merge_refines_a_fixed_whole_window_auto_area() -> None:
    whole_window = TranslationZone(
        CaptureRegion(0, 0, 1280, 720, 0, 0, 1280, 720),
        "auto",
        "Game window",
    )
    quest = TranslationZone(
        CaptureRegion(20, 60, 260, 240, 20, 60, 280, 300),
        "quest",
        "Auto quest list 1",
        fixed=False,
    )

    assert ui_module._merge_fixed_and_automatic_zones(
        [whole_window], [quest]
    ) == [whole_window, quest]


def test_running_window_applies_live_areas_without_replacing_fixed(
    monkeypatch,
) -> None:
    window = _window(monkeypatch)
    received: list[list[TranslationZone]] = []

    class FakeWorker:
        def set_zones(self, zones: list[TranslationZone]) -> None:
            received.append(zones)

    automatic = TranslationZone(
        CaptureRegion(500, 200, 220, 180, 500, 200, 720, 380),
        "quest",
        "Auto quest list 1",
        fixed=False,
    )
    window.worker = FakeWorker()  # type: ignore[assignment]
    monkeypatch.setattr(window, "_rebuild_overlays", lambda: None)

    window._automatic_areas_ready([automatic])

    assert window.config.zones[0].fixed is True
    assert window.config.zones[1] == automatic
    assert received == [window.config.zones]
    window.worker = None
    window.close()


def test_settings_keep_scan_intervals_and_grouping_distance() -> None:
    _app()
    config = AppConfig(
        scan_interval_ms=250,
        ui_scan_interval_ms=800,
        grouping_distance=35,
        overlay_background_opacity=61,
        overlay_capture_visible=True,
        ignore_blue_names=True,
        wait_for_text_settle=True,
        dialogue_source="whisper",
        voice_model="small",
        automatic_ui_detection_enabled=True,
        automatic_ui_detection_interval_seconds=40,
        roboflow_api_key="saved-key",
        roboflow_model="lord-of-mysteries-ui-detector/4",
    )
    dialog = SettingsDialog(config)

    assert dialog.interval_spin.value() == 250
    assert dialog.ui_interval_spin.value() == 800
    assert dialog.grouping_slider.value() == 35
    assert dialog.ignore_blue_names_checkbox.isChecked()
    assert dialog.wait_for_text_settle_checkbox.isChecked()
    assert dialog.dialogue_source_combo.currentData() == "whisper"
    assert dialog.voice_model_combo.currentData() == "small"
    assert dialog.voice_model_combo.isEnabled()
    assert [
        dialog.settings_tabs.tabText(index)
        for index in range(dialog.settings_tabs.count())
    ] == ["Translation", "Dialogue", "Detection", "Display"]
    assert dialog.automatic_ui_detection_checkbox.isChecked()
    assert dialog.automatic_ui_detection_interval_spin.value() == 40
    assert dialog.capture_visible_checkbox.isChecked()
    assert dialog.roboflow_api_key_edit.text() == "saved-key"
    assert (
        dialog.roboflow_api_key_edit.echoMode()
        == QLineEdit.EchoMode.Password
    )
    assert (
        dialog.roboflow_model_edit.text()
        == "lord-of-mysteries-ui-detector/4"
    )
    assert not hasattr(dialog, "opacity_slider")

    dialog.interval_spin.setValue(300)
    dialog.ui_interval_spin.setValue(950)
    dialog.grouping_slider.setValue(75)
    dialog.ignore_blue_names_checkbox.setChecked(False)
    dialog.wait_for_text_settle_checkbox.setChecked(False)
    dialog.voice_model_combo.setCurrentIndex(
        dialog.voice_model_combo.findData("tiny")
    )
    dialog.dialogue_source_combo.setCurrentIndex(
        dialog.dialogue_source_combo.findData("ocr")
    )
    dialog.automatic_ui_detection_checkbox.setChecked(False)
    dialog.automatic_ui_detection_interval_spin.setValue(65)
    dialog.capture_visible_checkbox.setChecked(False)
    dialog.roboflow_api_key_edit.setText("updated-key")
    dialog.roboflow_model_edit.setText("custom-detector/6")
    dialog.apply_to(config)

    assert config.scan_interval_ms == 300
    assert config.ui_scan_interval_ms == 950
    assert config.grouping_distance == 75
    assert config.overlay_background_opacity == 61
    assert config.ignore_blue_names is False
    assert config.wait_for_text_settle is False
    assert config.dialogue_source == "ocr"
    assert config.voice_model == "tiny"
    assert config.automatic_ui_detection_enabled is False
    assert config.automatic_ui_detection_interval_seconds == 65
    assert config.overlay_capture_visible is False
    assert config.roboflow_api_key == "updated-key"
    assert config.roboflow_model == "custom-detector/6"
    dialog.close()


def test_settings_quality_is_saved_for_only_the_active_preset(tmp_path) -> None:
    _app()
    config = AppConfig(ocr_profile="fast")
    assert config.create_preset("Books")
    dialog = SettingsDialog(config)
    dialog.speed_combo.setCurrentIndex(dialog.speed_combo.findData("accurate"))
    dialog.apply_to(config)
    config.save(tmp_path / "preset-quality.json")

    assert config.ocr_profile == "accurate"
    assert config.switch_preset("Default")
    assert config.ocr_profile == "fast"
    assert config.switch_preset("Books")
    assert config.ocr_profile == "accurate"
    dialog.close()


def test_target_language_is_selectable_next_to_game_language(monkeypatch) -> None:
    window = _window(monkeypatch)

    assert window.target_language_combo.currentData() == "en"
    assert [
        window.target_language_combo.itemData(index)
        for index in range(window.target_language_combo.count())
    ] == ["en", "th"]

    window.target_language_combo.setCurrentIndex(
        window.target_language_combo.findData("th")
    )
    window._save_ui_config()

    assert window.config.target_language == "th"
    window._show_translation(0, [], "こんにちは", "สวัสดี")
    assert "THAI\nสวัสดี" in window.latest_translation
    window.close()


def test_area_table_renames_and_selects_all_modes(monkeypatch) -> None:
    window = _window(monkeypatch)

    name_item = window.zone_table.item(0, 1)
    name_item.setText("Main dialogue")
    assert window.config.zones[0].name == "Main dialogue"

    mode_combo = window.zone_table.cellWidget(0, 2)
    assert isinstance(mode_combo, QComboBox)
    assert [mode_combo.itemData(index) for index in range(mode_combo.count())] == [
        "auto",
        "dialogue",
        "quest",
        "ui",
        "paragraph",
    ]
    mode_combo.setCurrentIndex(mode_combo.findData("paragraph"))
    assert window.config.zones[0].mode == "paragraph"

    window.close()


def test_stopped_mode_shows_persistent_area_editor(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.show()
    _app().processEvents()

    assert len(window.area_editors) == 1
    editor = window.area_editors[0]
    assert editor.isVisible()
    assert editor.save_button.text() == "Save"
    assert editor.undo_button.text() == "Undo"
    assert editor.remove_button.text() == "Remove"
    assert window.select_button.text() == "+ Add area"
    assert window.detect_areas_button.text() == "Detect areas"
    assert window.select_button.geometry().bottom() < window.zone_table.geometry().top()
    assert not hasattr(window, "replace_button")
    assert not hasattr(window, "preview_button")
    window.close()


def test_secondary_buttons_are_collapsed_into_compact_drawers(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.show()
    _app().processEvents()

    assert not window.tools_panel.isVisible()
    assert not window.area_tools_panel.isVisible()
    assert not window.preset_tools_panel.isVisible()
    assert window.start_button.isVisible()
    assert not window.stop_button.isVisible()

    window.tools_toggle_button.setChecked(True)
    _app().processEvents()

    assert window.tools_panel.isVisible()
    assert window.tools_toggle_button.text() == "Tools ▴"
    assert window.live_monitor_button.text() == "Live monitor"
    window.close()


def test_live_monitor_tracks_voice_and_ocr_without_adjacent_duplicates(
    monkeypatch,
) -> None:
    window = _window(monkeypatch)
    window.show_live_caption_monitor()
    dialog = window._live_caption_dialog
    assert dialog is not None

    voice_lines = [OverlayLine((0, 60, 360, 120), "Good evening.", "voice")]
    window._show_translation(0, voice_lines, "晚上好。", "Good evening.")
    window._show_translation(0, voice_lines, "晚上好。", "Good evening.")
    window._show_translation(
        0,
        [OverlayLine((0, 0, 360, 60), "Open the store")],
        "打开商店",
        "Open the store",
    )
    window._show_translation(
        0,
        [OverlayLine((0, 60, 360, 120), "Welcome back.", "windows-caption")],
        "欢迎回来。",
        "Welcome back.",
    )

    history = dialog.caption_view.toPlainText()
    assert dialog.entry_count == 3
    assert "Dialogue box · Voice" in history
    assert "Source: 晚上好。" in history
    assert "English: Good evening." in history
    assert "Dialogue box · OCR" in history
    assert "English: Open the store" in history
    assert "Dialogue box · Windows captions" in history
    assert "English: Welcome back." in history

    dialog.clear_button.click()
    assert dialog.entry_count == 0
    assert dialog.caption_view.toPlainText() == ""
    window.close()


def test_expanded_tools_scroll_without_clipping_the_area_controls(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.resize(780, 560)
    window.show()
    window.tools_toggle_button.setChecked(True)
    _app().processEvents()

    viewport = window.content_scroll.viewport()
    content = window.content_scroll.widget()
    assert content is not None
    assert content.width() == viewport.width()
    assert window.content_scroll.verticalScrollBar().maximum() > 0
    assert (
        window.opacity_control.geometry().bottom()
        <= window.zone_card.contentsRect().bottom()
    )
    assert window.content_scroll.geometry().bottom() < window.start_button.geometry().top()
    window.close()


def test_settings_scroll_at_small_window_size() -> None:
    dialog = SettingsDialog(AppConfig())
    dialog.resize(600, 500)
    dialog.show()
    _app().processEvents()

    viewport = dialog.settings_scroll.viewport()
    content = dialog.settings_scroll.widget()
    assert content is not None
    assert content.width() == viewport.width()
    assert dialog.settings_scroll.verticalScrollBar().maximum() > 0
    assert dialog.settings_buttons.isVisible()
    dialog.close()


def test_detected_areas_replace_current_preset_after_confirmation(monkeypatch) -> None:
    window = _window(monkeypatch)
    first = TranslationZone(
        CaptureRegion(40, 60, 400, 120, 40, 60, 440, 180),
        "dialogue",
        "Detected dialogue 1",
    )
    second = TranslationZone(
        CaptureRegion(50, 240, 220, 90, 50, 240, 270, 330),
        "ui",
        "Detected UI 1",
    )
    monkeypatch.setattr(
        ui_module.QMessageBox,
        "question",
        lambda *args, **kwargs: ui_module.QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        ui_module.QMessageBox,
        "information",
        lambda *args, **kwargs: None,
    )

    window._area_detection_ready([first, second])

    assert window.config.zones == [first, second]
    assert window.zone_table.rowCount() == 2
    assert len(window.area_editors) == 2
    assert window.config.auto_game_enabled is False
    window.close()


def test_show_translation_controls_stopped_area_previews(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.show()
    _app().processEvents()
    editor = window.area_editors[0]
    assert editor.isVisible()

    window.overlay_enabled_checkbox.setChecked(False)
    _app().processEvents()
    assert editor.isHidden()

    window.overlay_enabled_checkbox.setChecked(True)
    _app().processEvents()
    assert editor.isVisible()
    window.close()


def test_area_editor_can_undo_and_save_geometry(monkeypatch) -> None:
    window = _window(monkeypatch)
    editor = window.area_editors[0]
    original = QRect(editor.geometry())

    editor.setGeometry(QRect(50, 60, 420, 160))
    _app().processEvents()
    assert editor.is_dirty
    assert editor.save_button.isEnabled()
    editor.undo_button.click()
    assert editor.geometry() == original
    assert not editor.is_dirty

    editor.setGeometry(QRect(50, 60, 420, 160))
    editor.save_button.click()

    region = window.config.zones[0].region
    assert (region.display_x, region.display_y) == (50, 60)
    assert (region.display_width, region.display_height) == (420, 160)
    assert not editor.is_dirty
    assert window.zone_table.item(0, 3).text() == "420 × 160"
    window.close()


def test_area_editor_remove_control_removes_area(monkeypatch) -> None:
    window = _window(monkeypatch)

    window.area_editors[0].remove_button.click()

    assert window.config.zones == []
    assert window.area_editors == []
    assert window.zone_table.rowCount() == 0
    window.close()


def test_start_saves_and_hides_editors_then_stop_restores_them(monkeypatch) -> None:
    window = _window(monkeypatch)

    class FakeWorker(QObject):
        status = Signal(str)
        translated = Signal(int, object, str, str)
        failed = Signal(str)
        finished = Signal()

        def __init__(self, config: AppConfig) -> None:
            super().__init__()
            self.config = config

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def wait(self, _milliseconds: int) -> None:
            pass

        def isRunning(self) -> bool:
            return True

    monkeypatch.setattr(ui_module, "TranslationWorker", FakeWorker)
    window.area_editors[0].setGeometry(QRect(70, 80, 400, 150))

    window.start_translation()

    assert window.config.zones[0].region.display_x == 70
    assert window.config.zones[0].region.display_y == 80
    assert all(editor.isHidden() for editor in window.area_editors)

    worker = window.worker
    assert worker is not None
    worker.finished.emit()
    _app().processEvents()

    assert window.worker is None
    assert len(window.area_editors) == 1
    assert window.area_editors[0].isVisible()
    window.close()


def test_mode_change_while_running_requests_safe_restart(monkeypatch) -> None:
    window = _window(monkeypatch)

    class FakeRunningWorker:
        stopped = False

        def isRunning(self) -> bool:
            return True

        def stop(self) -> None:
            self.stopped = True

    worker = FakeRunningWorker()
    window.worker = worker
    mode_combo = window.zone_table.cellWidget(0, 2)
    mode_combo.setCurrentIndex(mode_combo.findData("auto"))

    assert window.config.zones[0].mode == "auto"
    assert worker.stopped
    assert window._restart_after_stop
    window.worker = None
    window.close()


def test_add_area_while_running_stops_then_opens_selector(monkeypatch) -> None:
    window = _window(monkeypatch)
    opened: list[int | None] = []
    monkeypatch.setattr(window, "_open_selection", opened.append)

    class FakeRunningWorker:
        stopped = False

        def isRunning(self) -> bool:
            return True

        def stop(self) -> None:
            self.stopped = True

    worker = FakeRunningWorker()
    window.worker = worker

    window.select_region()
    assert worker.stopped
    window._worker_finished()
    _app().processEvents()

    assert opened == [None]
    assert window._resume_after_selection
    window._resume_after_selection = False
    window.close()


def test_switching_presets_while_running_requests_restart(monkeypatch) -> None:
    window = _window(monkeypatch)
    second_region = CaptureRegion(30, 40, 300, 100, 30, 40, 330, 140)
    assert window.config.create_preset("Store UI")
    window.config.ocr_profile = "balanced"
    window.config.zones = [TranslationZone(second_region, "ui", "Store")]
    assert window.config.switch_preset("Default")
    window._refresh_preset_combo()

    class FakeRunningWorker:
        stopped = False

        def stop(self) -> None:
            self.stopped = True

    worker = FakeRunningWorker()
    window.worker = worker
    window.cycle_preset()

    assert window.config.active_preset == "Store UI"
    assert window.config.ocr_profile == "balanced"
    assert window.config.zones[0].name == "Store"
    assert worker.stopped
    assert window._restart_after_stop
    assert len(window.preset_indicators) == 1
    assert window.preset_indicators[0].preset_name == "Store UI"
    assert window.preset_indicators[0].isVisible()
    window.worker = None
    window.close()


def test_f11_preset_cycle_wraps_to_first_preset(monkeypatch) -> None:
    window = _window(monkeypatch)
    assert window.config.create_preset("Books")
    window._refresh_preset_combo()

    window.cycle_preset()

    assert window.config.active_preset == "Default"
    assert window.preset_combo.currentText() == "Default"
    window.close()


def test_arrow_preset_shortcuts_move_both_directions(monkeypatch) -> None:
    window = _window(monkeypatch)
    assert window.config.create_preset("Books")
    window._refresh_preset_combo()

    window.previous_preset()
    assert window.config.active_preset == "Default"

    window.cycle_preset()
    assert window.config.active_preset == "Books"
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


def test_capture_visible_setting_selects_windows_display_affinity() -> None:
    _app()
    region = CaptureRegion(10, 20, 360, 120, 10, 20, 370, 140)
    zone = TranslationZone(region, "dialogue", "Dialogue box")
    overlay = ui_module.TranslationOverlay()

    overlay.configure(zone, 28, capture_visible=True)
    assert overlay._capture_visible is True
    assert overlay._windows_display_affinity() == 0x00000000

    overlay.set_capture_visible(False)
    assert overlay._windows_display_affinity() == 0x00000011
    overlay.close()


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


def test_translation_checkbox_also_controls_preset_indicator(monkeypatch) -> None:
    window = _window(monkeypatch)
    window.worker = object()
    window._show_preset_indicators()
    assert len(window.preset_indicators) == 1

    window.overlay_enabled_checkbox.setChecked(False)
    assert window.preset_indicators == []

    window.overlay_enabled_checkbox.setChecked(True)
    assert len(window.preset_indicators) == 1
    assert window.preset_indicators[0].preset_name == "Default"

    window.worker = None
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


def test_a_speaker_name_is_folded_into_the_dialogue_box(monkeypatch) -> None:
    """The nameplate belongs in the box, not floating above it.

    The game draws a speaker's title and name as their own elements above the
    dialogue, which arrived as separate cards over the scene. A title, a name
    and the line spoken read as one thing, so they share one box.
    """

    window = _window(monkeypatch)
    overlay = window.overlays[0]
    overlay.set_lines(
        [
            OverlayLine((150, 5, 210, 25), "Mr. 'Star'", "speaker"),
            OverlayLine((155, 28, 205, 48), "ลีโอนาร์ด", "speaker"),
            OverlayLine((20, 55, 340, 105), "นี่คือกัปตันของ Black Thorns…"),
        ]
    )

    layout = overlay._layout_targets()

    assert len(layout) == 1
    assert layout[0][1] == (
        "Mr. 'Star'\nลีโอนาร์ด\nนี่คือกัปตันของ Black Thorns…"
    )
    window.close()


def test_copy_screen_button_is_available(monkeypatch) -> None:
    window = _window(monkeypatch)

    assert window.copy_screen_button.text() == "Copy screen"
    assert "translations" in window.copy_screen_button.toolTip()
    window.close()


def test_obs_output_opens_separate_capture_window(monkeypatch) -> None:
    window = _window(monkeypatch)

    window.obs_output_button.setChecked(True)

    assert window.obs_output is not None
    assert window.obs_output.windowTitle() == "OnScreenTL OBS Output"
    assert window.obs_output.CHROMA_COLOR == QColor(0, 255, 0)
    window.obs_output_button.setChecked(False)
    assert window.obs_output is None
    window.close()


def test_latest_dialog_applies_correction_and_glossary_live(monkeypatch) -> None:
    window = _window(monkeypatch)
    saved: dict[str, tuple[object, ...]] = {}

    class FakeCache:
        def put_correction(self, *values: object) -> None:
            saved["correction"] = values

        def put_glossary(self, *values: object) -> None:
            saved["glossary"] = values

        def close(self) -> None:
            pass

    class FakeWorker:
        refreshes: list[int | None] = []

        def refresh_translation(self, zone_index: int | None = None) -> None:
            self.refreshes.append(zone_index)

    monkeypatch.setattr(ui_module, "TranslationCache", FakeCache)
    worker = FakeWorker()
    window.worker = worker
    source = "通灵，要真正开始了。"
    window._show_translation(
        0,
        [OverlayLine((10, 10, 300, 50), "Channeling is about to begin.")],
        source,
        "Channeling is about to begin.",
    )
    window.show_latest_translation()
    dialog = window._latest_dialog
    assert dialog is not None

    corrected = "The spirit-channeling ritual is about to begin."
    dialog.translation_edit.setPlainText(corrected)
    dialog.apply_correction_button.click()

    assert saved["correction"] == (
        "google", "japan", "en", source, corrected, "general"
    )
    assert window.overlays[0]._lines[0].text == corrected
    assert corrected in window.latest_translation
    assert worker.refreshes == [0]

    dialog.source_term_edit.setText("通灵")
    dialog.target_term_edit.setText("spirit-channeling ritual")
    dialog.save_glossary_button.click()

    assert saved["glossary"] == (
        "japan", "en", "通灵", "spirit-channeling ritual", "general"
    )
    assert worker.refreshes == [0, None]
    window.worker = None
    window.close()


def test_game_glossary_can_switch_live_and_show_auto_detection(monkeypatch) -> None:
    window = _window(monkeypatch)

    class FakeWorker:
        profiles: list[str] = []

        def set_glossary_profile(self, profile: str) -> None:
            self.profiles.append(profile)

    worker = FakeWorker()
    window.worker = worker
    assert [
        window.glossary_profile_combo.itemData(index)
        for index in range(window.glossary_profile_combo.count())
    ] == ["auto", "general", "lotm"]

    window.glossary_profile_combo.setCurrentIndex(
        window.glossary_profile_combo.findData("lotm")
    )
    assert window.config.glossary_profile == "lotm"
    assert worker.profiles == ["lotm"]
    assert window.glossary_status_label.text() == "Using: LOTM"

    window.glossary_profile_combo.setCurrentIndex(
        window.glossary_profile_combo.findData("auto")
    )
    window._glossary_profile_detected("lotm")
    assert window.config.glossary_profile == "auto"
    assert window.glossary_status_label.text() == "Detected: LOTM"
    assert worker.profiles == ["lotm", "auto"]

    window.worker = None
    window.close()


def test_auto_game_button_uses_selected_window(monkeypatch) -> None:
    window = _window(monkeypatch)
    game = GameWindow(
        42,
        "Example Game",
        "game.exe",
        r"C:\Games\Example\game.exe",
        (20, 30, 660, 510),
    )
    monkeypatch.setattr(ui_module, "list_game_windows", lambda: [game])
    monkeypatch.setattr(
        ui_module.QInputDialog,
        "getItem",
        lambda *args, **kwargs: (game.label, True),
    )

    window.auto_game_button.click()

    assert window.config.auto_game_enabled is True
    assert window.config.auto_game_executable == game.executable
    assert window.config.zones[0].name == "Example Game"
    assert window.config.zones[0].region.display_width == 640
    assert window.config.zones[0].region.display_height == 480
    window.close()


def test_a_crowded_quest_panel_uses_only_a_small_margin(monkeypatch) -> None:
    """Translations may leave their area without roaming across the monitor.

    The quest panel in Lord of Mysteries is about 230x178. English runs far
    longer than the Chinese it replaces, so while cards were confined to that
    box the only way to fit five of them was to shrink each one until the
    panel became an unreadable pile. They can use a bounded margin around it.
    """

    _app()
    monkeypatch.setattr(AppConfig, "save", lambda self, path=None: None)
    panel = CaptureRegion(40, 60, 230, 178, 40, 60, 270, 238)
    window = MainWindow(
        AppConfig(zones=[TranslationZone(panel, "paragraph", "Quest panel")])
    )
    overlay = window.overlays[0]
    overlay.set_lines(
        [
            OverlayLine((4, 4, 226, 24), "To be continued"),
            OverlayLine((4, 30, 226, 50), "Tip: Tingen in the mirror is fraught with danger."),
            OverlayLine((4, 56, 226, 76), "Saving Tingen will continue in the open beta."),
            OverlayLine((4, 82, 226, 102), "Dreams come true (F)"),
            OverlayLine((4, 108, 226, 128), "Tip: Use the [spirit channeling] skill"),
        ]
    )

    layout = overlay._layout_targets()
    assert len(layout) == 5, "every line must still get a card"

    # The overlay is larger than the area, but cannot expand across the monitor.
    margin = overlay._overflow_margin(window.config.zones[0])
    assert overlay.width() > panel.display_width
    assert overlay.height() > panel.display_height
    assert overlay.width() <= panel.display_width + 2 * margin
    assert overlay.height() <= panel.display_height + 2 * margin

    area = QRect(
        panel.display_x - overlay.geometry().left(),
        panel.display_y - overlay.geometry().top(),
        panel.display_width,
        panel.display_height,
    )
    assert any(
        not area.contains(rectangle) for rectangle, _ in layout
    ), "a panel this small cannot hold five English cards without spilling"
    assert all(
        overlay.rect().contains(rectangle) for rectangle, _ in layout
    ), "overflow must stay near its source area"

    for index, (rectangle, _) in enumerate(layout):
        for other, _ in layout[index + 1:]:
            assert not rectangle.intersects(other), "cards must not pile up"

    window.close()


def test_every_card_on_a_screen_shares_one_text_size(monkeypatch) -> None:
    window = _window(monkeypatch)
    overlay = window.overlays[0]
    overlay.set_lines(
        [
            OverlayLine((10, 5, 120, 25), "Short"),
            OverlayLine((10, 30, 340, 50), "A considerably longer line of dialogue than the first"),
        ]
    )

    # One scale for the whole screen, rather than each card shrinking alone.
    assert overlay._font().pointSize() == overlay._type_scale()
    assert 11 <= overlay._font().pointSize() <= 24
    window.close()
