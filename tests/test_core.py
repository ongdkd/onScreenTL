from __future__ import annotations

import json
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from onscreentl.area_detection import (
    AreaSuggestion,
    propose_translation_areas,
    suggestions_to_zones,
)
from onscreentl.capture import frame_difference
from onscreentl.config import AppConfig
from onscreentl.game_detection import GameWindow, find_game_window, profile_for_window_identity
from onscreentl.glossaries import builtin_glossary
from onscreentl.models import CaptureRegion, OcrLine, TranslationZone
from onscreentl.ocr import contains_cjk, parse_paddle_v2, parse_paddle_v3
from onscreentl.translation import TranslationCache
from onscreentl.translation import Translator
from onscreentl.ui_detection import (
    UiDetection,
    parse_roboflow_detections,
    ui_detections_to_suggestions,
)
from onscreentl.training_capture import (
    project_training_screenshot_directory,
    save_training_screenshot,
    training_screenshot_directory,
)
import onscreentl.translation as translation_module
from onscreentl.worker import (
    without_blue_name_lines,
    without_dialogue_hud_lines,
    complete_owned_lines,
    LatestFrameBuffer,
    PendingFrame,
    TranslationWorker,
    group_ocr_lines,
    ocr_layout_key,
    ocr_layout_matches,
    ocr_text_key,
    frame_needs_ocr,
    translation_parallelism,
    zone_safety_refresh_seconds,
    zone_scan_interval_seconds,
)


def test_capture_region_round_trip() -> None:
    region = CaptureRegion(10, 20, 300, 100, 20, 40, 620, 240, 0)
    assert CaptureRegion.from_dict(region.to_dict()) == region
    assert region.capture_tuple == (20, 40, 620, 240)


def test_translation_zone_id_is_generated_and_persisted() -> None:
    zone = TranslationZone(
        CaptureRegion(10, 20, 300, 100, 10, 20, 310, 120),
        "dialogue",
        "Dialogue",
    )

    loaded = TranslationZone.from_dict(zone.to_dict())

    assert zone.zone_id
    assert loaded is not None
    assert loaded.zone_id == zone.zone_id


def test_training_screenshot_uses_safe_profile_folder_and_lossless_png(
    tmp_path: Path,
) -> None:
    frame = np.zeros((8, 12, 3), dtype=np.uint8)
    frame[:, :, 1] = 180
    output = save_training_screenshot(frame, "LOTM: Main / Game", root=tmp_path)

    assert output.parent == training_screenshot_directory(
        "LOTM: Main / Game", tmp_path
    )
    assert output.parent.name == "lotm-main-game"
    assert output.suffix == ".png"
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_training_screenshot_can_save_directly_in_project_image_folder(
    tmp_path: Path,
) -> None:
    frame = np.zeros((8, 12, 3), dtype=np.uint8)
    output = save_training_screenshot(
        frame,
        "LOTM",
        output_directory=tmp_path,
    )

    assert output.parent == tmp_path
    assert output.name.startswith("lotm_")
    assert project_training_screenshot_directory().name == "image"


def test_config_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(
        source_language="ch",
        target_language="th",
        glossary_profile="lotm",
        ocr_profile="balanced",
        roboflow_api_key="saved-roboflow-key",
        roboflow_model="custom-lotm-detector/5",
        automatic_ui_detection_enabled=True,
        automatic_ui_detection_interval_seconds=45,
        scan_interval_ms=250,
        ui_scan_interval_ms=900,
        overlay_enabled=False,
        overlay_background_opacity=42,
        overlay_capture_visible=True,
        ignore_blue_names=True,
        wait_for_text_settle=True,
        dialogue_source="ocr",
        voice_model="small",
        voice_caption_hold_seconds=6.5,
        auto_game_enabled=True,
        auto_game_executable=r"C:\Games\Example\game.exe",
        auto_game_title="Example Game",
        zones=[TranslationZone(region, "dialogue", "Dialogue", False)],
    )
    config.save(path)
    loaded = AppConfig.load(path)
    assert loaded.source_language == "ch"
    assert loaded.target_language == "th"
    assert loaded.glossary_profile == "lotm"
    assert loaded.ocr_profile == "balanced"
    assert loaded.roboflow_api_key == "saved-roboflow-key"
    assert loaded.roboflow_model == "custom-lotm-detector/5"
    assert loaded.automatic_ui_detection_enabled is True
    assert loaded.automatic_ui_detection_interval_seconds == 45
    assert loaded.scan_interval_ms == 250
    assert loaded.ui_scan_interval_ms == 900
    assert loaded.overlay_enabled is False
    assert loaded.overlay_background_opacity == 42
    assert loaded.overlay_capture_visible is True
    assert loaded.ignore_blue_names is True
    assert loaded.wait_for_text_settle is True
    assert loaded.dialogue_source == "ocr"
    assert loaded.voice_model == "small"
    assert loaded.voice_caption_hold_seconds == 6.5
    assert loaded.auto_game_enabled is True
    assert loaded.auto_game_executable == r"C:\Games\Example\game.exe"
    assert loaded.auto_game_title == "Example Game"
    assert loaded.zones == config.zones
    assert loaded.zones[0].enabled is False


def test_legacy_voice_setting_migrates_to_dialogue_source(tmp_path: Path) -> None:
    path = tmp_path / "legacy-config.json"

    path.write_text(
        json.dumps({"voice_dialogue_enabled": False}),
        encoding="utf-8",
    )
    assert AppConfig.load(path).dialogue_source == "ocr"

    path.write_text(
        json.dumps({"voice_dialogue_enabled": True}),
        encoding="utf-8",
    )
    assert AppConfig.load(path).dialogue_source == "whisper"

    migrated = AppConfig.load(path)
    migrated.save(path)
    assert "voice_dialogue_enabled" not in json.loads(path.read_text(encoding="utf-8"))


def test_temporary_detected_zones_are_not_saved_in_a_preset(tmp_path: Path) -> None:
    path = tmp_path / "fixed-zones.json"
    fixed = TranslationZone(
        CaptureRegion(0, 0, 400, 120, 0, 0, 400, 120),
        "dialogue",
        "Fixed dialogue",
    )
    automatic = TranslationZone(
        CaptureRegion(40, 40, 220, 180, 40, 40, 260, 220),
        "quest",
        "Auto quest list 1",
        fixed=False,
    )
    config = AppConfig(zones=[fixed, automatic])

    config.save(path)
    loaded = AppConfig.load(path)

    assert loaded.zones == [fixed]
    assert loaded.area_presets[loaded.active_preset] == [fixed]


def test_translation_worker_accepts_live_zone_replacement() -> None:
    original = TranslationZone(
        CaptureRegion(0, 0, 300, 100, 0, 0, 300, 100), "dialogue", "Fixed"
    )
    detected = TranslationZone(
        CaptureRegion(400, 50, 220, 180, 400, 50, 620, 230),
        "quest",
        "Auto quest",
        fixed=False,
    )
    worker = TranslationWorker(AppConfig(zones=[original]))

    worker.set_zones([original, detected])

    assert worker._take_zone_update() == [original, detected]
    assert worker._enabled_zones == {
        original.zone_id: True,
        detected.zone_id: True,
    }


def test_saved_game_window_prefers_executable_then_title() -> None:
    first = GameWindow(1, "Game", "game.exe", r"C:\Games\game.exe", (0, 0, 800, 600))
    second = GameWindow(2, "Launcher", "launcher.exe", r"C:\Games\launcher.exe", (0, 0, 500, 400))
    windows = [second, first]

    assert find_game_window(windows, r"C:\Games\game.exe", "Old title") == first
    assert find_game_window(windows, "", "Launcher") == second
    assert find_game_window(windows, r"D:\Moved\game.exe") == first


def test_roboflow_ui_predictions_are_normalized_and_clamped() -> None:
    response = {
        "predictions": [
            {
                "x": 50,
                "y": 40,
                "width": 120,
                "height": 60,
                "confidence": 0.91,
                "class": "ui popup",
            },
            {"class": "invalid"},
        ]
    }

    detections = parse_roboflow_detections(response, 100, 80)

    assert len(detections) == 1
    assert detections[0].box == (0, 10, 100, 70)
    assert detections[0].label == "ui popup"
    assert detections[0].confidence == 0.91


def test_learned_ui_suggestions_filter_auto_text_and_overlapping_boxes() -> None:
    detections = [
        UiDetection((100, 700, 1800, 1000), "dialogue", 0.94),
        UiDetection((120, 720, 1780, 980), "paragraph", 0.89),
        UiDetection((50, 80, 500, 330), "quest-list", 0.96),
        UiDetection((700, 100, 900, 180), "auto_text", 0.99),
        UiDetection((1200, 100, 1500, 260), "menu ui", 0.49),
    ]

    suggestions = ui_detections_to_suggestions(detections, 1920, 1080)

    assert [(item.text, item.mode) for item in suggestions] == [
        ("quest_list", "quest"),
        ("dialogue", "dialogue"),
    ]


def test_learned_ui_suggestions_use_ocr_to_fix_quest_and_sparse_labels() -> None:
    detections = [
        UiDetection((20, 20, 280, 240), "menu_ui", 0.88),
        UiDetection((400, 100, 900, 700), "paragraph", 0.81),
    ]
    lines = [
        OcrLine((40, 40, 250, 60), "时代的浪潮 主线任务", 0.99),
        OcrLine((40, 65, 250, 85), "请继续完成当前调查", 0.99),
        OcrLine((40, 90, 250, 110), "提示：镜中廷根危机四伏", 0.99),
        OcrLine((40, 115, 250, 135), "拯救廷根仍将继续", 0.99),
        OcrLine((520, 180, 580, 202), "布莱克", 0.99),
        OcrLine((760, 560, 820, 582), "布莱克", 0.99),
    ]

    suggestions = ui_detections_to_suggestions(
        detections, 1920, 1080, ocr_lines=lines
    )

    assert [(item.text, item.mode) for item in suggestions] == [
        ("quest_list", "quest"),
    ]


def test_local_area_detection_groups_complete_dialogue_lines() -> None:
    lines = [
        OcrLine((850, 700, 1070, 738), "戴莉", 0.99),
        OcrLine(
            (400, 760, 1520, 800),
            "我不会粗暴地对待你，毕竟你不是敌人，那会让你不太舒服，",
            0.99,
        ),
        OcrLine((600, 812, 1320, 852), "甚至留下后遗症。", 0.99),
    ]

    suggestions = propose_translation_areas(lines, 1920, 1080)

    assert len(suggestions) == 1
    suggestion = suggestions[0]
    assert suggestion.mode == "dialogue"
    assert suggestion.line_count == 3
    left, top, right, bottom = suggestion.box
    assert left < 400 and top < 700
    assert right > 1520 and bottom > 852


def test_local_area_detection_separates_regions_and_ignores_numeric_hud() -> None:
    lines = [
        OcrLine((50, 60, 300, 88), "时代的浪潮 主线", 0.99),
        OcrLine((55, 100, 310, 128), "再和报童聊聊", 0.99),
        OcrLine((1520, 80, 1610, 110), "商城", 0.99),
        OcrLine((900, 500, 980, 530), "319米", 0.99),
    ]

    suggestions = propose_translation_areas(lines, 1920, 1080)

    assert len(suggestions) == 2
    assert {suggestion.mode for suggestion in suggestions} == {"auto", "ui"}
    assert all("319米" not in suggestion.text for suggestion in suggestions)
    first, second = suggestions
    assert first.box[2] <= second.box[0] or second.box[2] <= first.box[0]


def test_area_suggestions_map_back_to_monitor_and_display_coordinates() -> None:
    source = CaptureRegion(100, 50, 960, 540, 0, 0, 1920, 1080, 1)
    suggestion = AreaSuggestion(
        (100, 200, 500, 400),
        "dialogue",
        2,
        "完整句子。",
        80.0,
    )

    zones = suggestions_to_zones([suggestion], source, 1920, 1080)

    assert len(zones) == 1
    zone = zones[0]
    assert zone.mode == "dialogue"
    assert zone.name == "Detected dialogue 1"
    assert zone.region.monitor_index == 1
    assert zone.region.capture_tuple == (100, 200, 500, 400)
    assert (
        zone.region.display_x,
        zone.region.display_y,
        zone.region.display_width,
        zone.region.display_height,
    ) == (150, 150, 200, 100)


def test_multiple_translation_zones_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "zones.json"
    first = CaptureRegion(10, 20, 300, 100, 10, 20, 310, 120)
    second = CaptureRegion(40, 180, 500, 260, 40, 180, 540, 440)
    config = AppConfig(
        zones=[
            TranslationZone(first, "dialogue", "Dialogue box"),
            TranslationZone(second, "ui", "Game menu"),
        ]
    )
    config.save(path)
    assert AppConfig.load(path).zones == config.zones


def test_named_area_presets_round_trip_and_switch(tmp_path: Path) -> None:
    path = tmp_path / "presets.json"
    menu_region = CaptureRegion(10, 20, 300, 100, 10, 20, 310, 120)
    store_region = CaptureRegion(40, 180, 500, 260, 40, 180, 540, 440)
    config = AppConfig(
        ocr_profile="fast",
        zones=[TranslationZone(menu_region, "auto", "Main menu")],
    )

    assert config.create_preset("Store UI")
    config.ocr_profile = "balanced"
    config.zones = [TranslationZone(store_region, "ui", "Store prices")]
    config.save(path)

    loaded = AppConfig.load(path)
    assert loaded.active_preset == "Store UI"
    assert loaded.ocr_profile == "balanced"
    assert loaded.zones[0].name == "Store prices"
    assert loaded.switch_preset("Default")
    assert loaded.ocr_profile == "fast"
    assert loaded.zones[0].name == "Main menu"
    assert loaded.rename_active_preset("Main Menu UI")
    assert "Main Menu UI" in loaded.preset_names()
    assert loaded.preset_ocr_profiles["Main Menu UI"] == "fast"
    assert loaded.delete_active_preset()
    assert loaded.active_preset == "Store UI"
    assert loaded.ocr_profile == "balanced"


def test_old_presets_inherit_existing_global_ocr_quality(tmp_path: Path) -> None:
    path = tmp_path / "old-presets.json"
    path.write_text(
        '{"ocr_profile":"accurate","active_preset":"Books","area_presets":{"Books":[]}}',
        encoding="utf-8",
    )

    loaded = AppConfig.load(path)

    assert loaded.ocr_profile == "accurate"
    assert loaded.preset_ocr_profiles == {"Books": "accurate"}


def test_in_memory_presets_without_profile_metadata_are_safe() -> None:
    config = AppConfig(
        ocr_profile="balanced",
        active_preset="Dialogue",
        area_presets={"Dialogue": [], "Books": []},
    )

    assert config.switch_preset("Books")
    assert config.ocr_profile == "balanced"
    assert config.preset_ocr_profiles == {
        "Dialogue": "balanced",
        "Books": "balanced",
    }


def test_old_default_is_migrated_to_low_latency(tmp_path: Path) -> None:
    path = tmp_path / "old-config.json"
    path.write_text('{"scan_interval_ms": 700}', encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.ocr_profile == "fast"
    assert loaded.scan_interval_ms == 350
    assert loaded.ui_scan_interval_ms == 700


def test_scan_intervals_are_selected_independently_by_area_mode() -> None:
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(scan_interval_ms=200, ui_scan_interval_ms=850)

    assert zone_scan_interval_seconds(
        config, TranslationZone(region, "dialogue")
    ) == 0.2
    assert zone_scan_interval_seconds(config, TranslationZone(region, "ui")) == 0.85


def test_safety_refresh_forces_ocr_when_pixels_look_unchanged() -> None:
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(scan_interval_ms=350, ui_scan_interval_ms=700)
    dialogue = TranslationZone(region, "dialogue")
    menu = TranslationZone(region, "ui")

    dialogue_refresh = zone_safety_refresh_seconds(config, dialogue)
    menu_refresh = zone_safety_refresh_seconds(config, menu)
    assert dialogue_refresh < menu_refresh
    assert not frame_needs_ocr(0.0, 3.5, 10.0, 9.0, dialogue_refresh)
    assert frame_needs_ocr(
        0.0,
        3.5,
        10.0 + dialogue_refresh,
        10.0,
        dialogue_refresh,
    )


def test_latest_frame_buffer_replaces_waiting_frame_for_same_area() -> None:
    first = object()
    menu = object()
    newest = object()
    frames = LatestFrameBuffer()
    frames.put(PendingFrame(0, 1, 1.0, first))
    frames.put(PendingFrame(1, 1, 2.0, menu))
    frames.put(PendingFrame(0, 2, 3.0, newest))

    assert len(frames) == 2
    assert frames.pop_oldest() == PendingFrame(1, 1, 2.0, menu)
    assert frames.pop_oldest() == PendingFrame(0, 2, 3.0, newest)
    assert frames.pop_oldest() is None


def test_latest_frame_buffer_prioritizes_dialogue_over_older_ui_work() -> None:
    frames = LatestFrameBuffer()
    menu = object()
    dialogue = object()
    frames.put(PendingFrame(0, 1, 1.0, menu, priority=1))
    frames.put(PendingFrame(1, 1, 2.0, dialogue, priority=0))

    assert frames.pop_oldest() == PendingFrame(1, 1, 2.0, dialogue, priority=0)
    assert frames.pop_oldest() == PendingFrame(0, 1, 1.0, menu, priority=1)


def test_translation_parallelism_is_bounded_by_provider() -> None:
    assert translation_parallelism("google") == 1
    assert translation_parallelism("deepl") == 2


def test_ocr_keys_deduplicate_whitespace_and_small_box_jitter() -> None:
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    zone = TranslationZone(region, "dialogue")
    first = [OcrLine((10, 10, 90, 30), "こんにちは   世界", 0.99)]
    jittered = [OcrLine((11, 9, 91, 31), "こんにちは 世界", 0.98)]

    assert ocr_text_key(zone, first) == ocr_text_key(zone, jittered)
    assert ocr_layout_matches(ocr_layout_key(first), ocr_layout_key(jittered))


def test_auto_grouping_splits_two_chat_messages() -> None:
    lines = [
        OcrLine((10, 0, 180, 16), "最初の送信者", 0.99),
        OcrLine((10, 20, 350, 36), "最初のメッセージ本文です", 0.99),
        OcrLine((10, 40, 330, 56), "同じメッセージの次の行です", 0.99),
        OcrLine((10, 88, 190, 104), "二人目の送信者", 0.99),
        OcrLine((10, 108, 340, 124), "二番目のメッセージ本文です", 0.99),
    ]

    groups = group_ocr_lines(lines, "auto", 50)

    assert [[line.text for line in group] for group in groups] == [
        ["最初の送信者", "最初のメッセージ本文です", "同じメッセージの次の行です"],
        ["二人目の送信者", "二番目のメッセージ本文です"],
    ]


def test_auto_translation_creates_one_overlay_per_detected_block() -> None:
    region = CaptureRegion(0, 0, 400, 160, 0, 0, 400, 160)
    zone = TranslationZone(region, "auto", "Chat")
    config = AppConfig(grouping_distance=50, zones=[zone])
    worker = TranslationWorker(config)
    lines = [
        OcrLine((10, 0, 180, 16), "最初の送信者", 0.99),
        OcrLine((10, 20, 350, 36), "最初のメッセージ本文です", 0.99),
        OcrLine((10, 80, 190, 96), "二人目の送信者", 0.99),
        OcrLine((10, 100, 340, 116), "二番目のメッセージ本文です", 0.99),
    ]

    class FakeTranslator:
        calls: list[str] = []

        def translate(self, text: str) -> str:
            self.calls.append(text)
            return "First message" if "最初" in text else "Second message"

    translator = FakeTranslator()
    payload = worker._translate_lines(zone, lines, translator)

    assert len(translator.calls) == 2
    assert len(payload.overlay) == 2
    assert [line.text for line in payload.overlay] == [
        "First message",
        "Second message",
    ]


def test_grouping_distance_controls_borderline_lines() -> None:
    lines = [
        OcrLine((10, 0, 220, 10), "一つ目の長い文章です", 0.99),
        OcrLine((10, 22, 230, 32), "二つ目の長い文章です", 0.99),
    ]

    assert len(group_ocr_lines(lines, "paragraph", 10)) == 2
    assert len(group_ocr_lines(lines, "paragraph", 90)) == 1


def test_auto_keeps_short_menu_labels_separate() -> None:
    lines = [
        OcrLine((20, 0, 100, 16), "開始", 0.99),
        OcrLine((20, 30, 100, 46), "設定", 0.99),
    ]

    assert len(group_ocr_lines(lines, "auto", 50)) == 2



def test_blue_name_filter_removes_name_and_nearby_title() -> None:
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    blue_name = OcrLine((40, 10, 160, 32), "费恩·坎贝尔", 0.99)
    player_title = OcrLine((65, 34, 135, 50), "愚者的老乡", 0.99)
    white_dialogue = OcrLine((20, 80, 220, 105), "继续前进", 0.99)
    frame[10:32, 40:160] = (220, 170, 90)
    frame[34:50, 65:135] = (175, 175, 175)
    frame[80:105, 20:220] = (240, 240, 240)

    assert without_blue_name_lines(
        frame,
        [blue_name, player_title, white_dialogue],
    ) == [white_dialogue]


def test_dialogue_joins_wrapped_sentence_before_translation() -> None:
    zone = TranslationZone(
        CaptureRegion(0, 0, 900, 160, 0, 0, 900, 160),
        "dialogue",
        "Dialogue",
    )
    worker = TranslationWorker(AppConfig(zones=[zone]))
    lines = [
        OcrLine((420, 8, 480, 32), "戴莉", 0.99),
        OcrLine(
            (30, 45, 870, 72),
            "我不会粗暴地对待你，毕竟你不是敌人，那会让你不太舒服、感觉疼痛，甚至",
            0.99,
        ),
        OcrLine((350, 78, 550, 105), "留下后遗症。", 0.99),
    ]

    body = (
        "我不会粗暴地对待你，毕竟你不是敌人，那会让你不太舒服、感觉疼痛，"
        "甚至留下后遗症。"
    )

    class FakeTranslator:
        calls: list[str] = []

        def translate(self, text: str) -> str:
            self.calls.append(text)
            return "Daly" if text == "戴莉" else "I will not treat you roughly."

    translator = FakeTranslator()
    payload = worker._translate_lines(zone, lines, translator)

    assert translator.calls == ["戴莉", body]
    assert payload.source == f"戴莉\n{body}"
    assert [line.text for line in payload.overlay] == [
        "Daly",
        "I will not treat you roughly.",
    ]
    assert payload.overlay[0].box == lines[0].box
    assert payload.overlay[1].box == (30, 45, 870, 105)


def test_dialogue_separates_quoted_lotm_speaker_title() -> None:
    zone = TranslationZone(
        CaptureRegion(0, 0, 900, 140, 0, 0, 900, 140),
        "dialogue",
        "Dialogue",
    )
    worker = TranslationWorker(AppConfig(zones=[zone]))
    speaker = "“星星”先生伦纳德"
    body = "有可能，现在你来到现实，加上邪神污染的影响，嫁接的力量很可能受到干扰。"
    lines = [
        OcrLine((300, 8, 600, 34), speaker, 0.99),
        OcrLine((30, 48, 870, 82), body, 0.99),
    ]

    class FakeTranslator:
        calls: list[str] = []

        def translate(self, text: str) -> str:
            self.calls.append(text)
            if text == speaker:
                return "Mr. 'Star' ลีโอนาร์ด"
            return "เป็นไปได้ว่า พลังแห่งการต่อกิ่งอาจถูกรบกวน"

    translator = FakeTranslator()
    payload = worker._translate_lines(zone, lines, translator)

    assert translator.calls == [speaker, body]
    assert [line.text for line in payload.overlay] == [
        "Mr. 'Star' ลีโอนาร์ด",
        "เป็นไปได้ว่า พลังแห่งการต่อกิ่งอาจถูกรบกวน",
    ]
    assert [line.box for line in payload.overlay] == [lines[0].box, lines[1].box]


def test_dialogue_separates_stacked_title_name_and_body() -> None:
    zone = TranslationZone(
        CaptureRegion(0, 0, 900, 160, 0, 0, 900, 160),
        "dialogue",
        "Dialogue",
    )
    worker = TranslationWorker(AppConfig(zones=[zone]))
    title = "“星星”先生"
    name = "伦纳德"
    body = "这位就是黑荆棘的队长………"
    lines = [
        OcrLine((370, 8, 530, 32), title, 0.99),
        OcrLine((400, 38, 500, 62), name, 0.99),
        OcrLine((80, 72, 820, 108), body, 0.99),
    ]
    translations = {
        title: "Mr. 'Star'",
        name: "ลีโอนาร์ด",
        body: "นี่คือกัปตันของ Black Thorns…",
    }

    class FakeTranslator:
        calls: list[str] = []

        def translate(self, text: str) -> str:
            self.calls.append(text)
            return translations[text]

    translator = FakeTranslator()
    payload = worker._translate_lines(zone, lines, translator)

    assert translator.calls == [title, name, body]
    assert payload.source == f"{title}\n{name}\n{body}"
    assert [line.text for line in payload.overlay] == list(translations.values())
    assert [line.box for line in payload.overlay] == [line.box for line in lines]
    assert [line.role for line in payload.overlay] == ["speaker", "speaker", "text"]


def test_numeric_hud_distance_is_not_treated_as_dialogue_speaker() -> None:
    zone = TranslationZone(
        CaptureRegion(0, 0, 832, 291, 0, 0, 832, 291),
        "dialogue",
        "Dialogue",
    )
    worker = TranslationWorker(AppConfig(zones=[zone]))
    distance = "319米"
    hud_label = "灵视"
    lines = [
        OcrLine((90, 90, 155, 116), distance, 0.99),
        OcrLine((100, 210, 150, 236), hud_label, 0.99),
    ]

    class FakeTranslator:
        def translate(self, text: str) -> str:
            return {distance: "319 เมตร", hud_label: "เนตรวิญญาณ"}[text]

    payload = worker._translate_lines(zone, lines, FakeTranslator())

    assert [line.role for line in payload.overlay] == ["text", "text"]
    assert all("\n" not in line.text for line in payload.overlay)
    assert without_dialogue_hud_lines(lines) == []


def test_auto_groups_close_quest_title_and_objective() -> None:
    lines = [
        OcrLine((20, 10, 210, 30), "时代的浪潮 主线", 0.99),
        OcrLine((28, 40, 220, 60), "再和报童聊聊", 0.99),
    ]

    groups = group_ocr_lines(lines, "auto", 50)

    assert [[line.text for line in group] for group in groups] == [
        ["时代的浪潮 主线", "再和报童聊聊"]
    ]


def test_clipped_edge_fragments_are_not_translated() -> None:
    region = CaptureRegion(0, 0, 200, 100, 0, 0, 200, 100)
    zones = [TranslationZone(region, "dialogue")]
    lines = [
        OcrLine((0, 20, 18, 42), "行。", 0.99),
        OcrLine((12, 48, 188, 72), "完整的句子。", 0.99),
    ]

    assert complete_owned_lines(zones, 0, lines, 200, 100) == [lines[1]]


def test_smallest_overlapping_zone_owns_fully_covered_text() -> None:
    large = TranslationZone(
        CaptureRegion(0, 0, 400, 240, 0, 0, 400, 240),
        "auto",
        "Large",
    )
    small = TranslationZone(
        CaptureRegion(100, 50, 200, 100, 100, 50, 300, 150),
        "dialogue",
        "Quest",
    )
    large_line = OcrLine((130, 80, 270, 110), "完全覆盖的任务文本", 0.99)
    small_line = OcrLine((30, 30, 170, 60), "完全覆盖的任务文本", 0.99)

    assert complete_owned_lines([large, small], 0, [large_line], 400, 240) == []
    assert complete_owned_lines([large, small], 1, [small_line], 200, 100) == [
        small_line
    ]


def test_fixed_dialogue_owns_text_over_a_temporary_detected_area() -> None:
    fixed = TranslationZone(
        CaptureRegion(100, 100, 300, 100, 100, 100, 400, 200),
        "dialogue",
        "Fixed dialogue",
    )
    automatic = TranslationZone(
        CaptureRegion(130, 110, 180, 70, 130, 110, 310, 180),
        "paragraph",
        "Auto paragraph",
        fixed=False,
    )
    fixed_line = OcrLine((50, 20, 160, 45), "固定对话内容", 0.99)
    automatic_line = OcrLine((20, 10, 130, 35), "固定对话内容", 0.99)

    assert complete_owned_lines(
        [fixed, automatic], 0, [fixed_line], 300, 100
    ) == [fixed_line]
    assert complete_owned_lines(
        [fixed, automatic], 1, [automatic_line], 180, 70
    ) == []


def test_pipeline_does_not_retranslate_unchanged_ocr_text() -> None:
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(
        scan_interval_ms=50,
        zones=[TranslationZone(region, "dialogue", "Dialogue")],
    )
    worker = TranslationWorker(config)
    recognized_twice = threading.Event()

    class ChangingCapture:
        calls = 0

        def grab(self, _region: tuple[int, int, int, int]) -> np.ndarray:
            self.calls += 1
            return np.full((20, 30, 3), 255 if self.calls % 2 else 0, dtype=np.uint8)

    class StableOcr:
        calls = 0

        def recognize(self, _frame: np.ndarray) -> list[OcrLine]:
            self.calls += 1
            if self.calls >= 2:
                recognized_twice.set()
            return [OcrLine((2, 2, 28, 18), "こんにちは", 0.99)]

    class CountingTranslator:
        calls = 0

        def translate(self, _text: str) -> str:
            self.calls += 1
            return "Hello"

    capture = ChangingCapture()
    ocr = StableOcr()
    translator = CountingTranslator()
    with (
        ThreadPoolExecutor(max_workers=1) as ocr_executor,
        ThreadPoolExecutor(max_workers=1) as translation_executor,
    ):
        pipeline = threading.Thread(
            target=worker._run_pipeline,
            args=(
                {0: capture},
                ocr,
                translator,
                ocr_executor,
                translation_executor,
            ),
        )
        pipeline.start()
        try:
            assert recognized_twice.wait(2)
            time.sleep(0.1)
        finally:
            worker.stop()
            pipeline.join(2)

    assert not pipeline.is_alive()
    assert ocr.calls >= 2
    assert translator.calls == 1


def test_pipeline_starts_dialogue_source_when_live_zone_becomes_dialogue() -> None:
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    original = TranslationZone(region, "ui", "Menu")
    worker = TranslationWorker(AppConfig(zones=[original]))
    started = threading.Event()
    stopped = threading.Event()

    class Capture:
        def grab(self, _region: tuple[int, int, int, int]) -> np.ndarray:
            return np.zeros((20, 30, 3), dtype=np.uint8)

    class Ocr:
        def recognize(self, _frame: np.ndarray) -> list[OcrLine]:
            return []

    class TranslatorStub:
        glossary_profile = "general"

        def translate(self, text: str) -> str:
            return text

    class Source:
        def start(self) -> None:
            started.set()

        def poll(self, _now: float) -> None:
            return None

        def stop(self) -> None:
            stopped.set()

    with (
        ThreadPoolExecutor(max_workers=1) as ocr_executor,
        ThreadPoolExecutor(max_workers=1) as translation_executor,
        ThreadPoolExecutor(max_workers=1) as voice_executor,
    ):
        pipeline = threading.Thread(
            target=worker._run_pipeline,
            args=(
                {0: Capture()},
                Ocr(),
                TranslatorStub(),
                ocr_executor,
                translation_executor,
                Source(),
                voice_executor,
            ),
        )
        pipeline.start()
        try:
            worker.set_zones([replace(original, mode="dialogue")])
            assert started.wait(2)
            worker.set_zones([original])
            assert stopped.wait(2)
        finally:
            worker.stop()
            pipeline.join(2)

    assert not pipeline.is_alive()


def test_cjk_detection() -> None:
    assert contains_cjk("星界の物語")
    assert contains_cjk("开始游戏")
    assert not contains_cjk("Start game")


def test_parse_paddle_v3_dict() -> None:
    raw = [
        {
            "res": {
                "rec_texts": ["こんにちは", "開始"],
                "rec_scores": np.array([0.99, 0.88]),
                "rec_boxes": np.array([[5, 10, 105, 40], [8, 50, 90, 80]]),
            }
        }
    ]
    lines = parse_paddle_v3(raw)
    assert [line.text for line in lines] == ["こんにちは", "開始"]
    assert lines[0].box == (5, 10, 105, 40)


def test_parse_paddle_v2() -> None:
    raw = [[[[[1, 2], [8, 2], [8, 9], [1, 9]], ("日本語", 0.9)]]]
    lines = parse_paddle_v2(raw)
    assert lines[0].box == (1, 2, 8, 9)
    assert lines[0].text == "日本語"


def test_frame_difference() -> None:
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert frame_difference(None, black) == float("inf")
    assert frame_difference(black, black) == 0
    assert frame_difference(black, white) == 255


def test_frame_difference_detects_small_local_text_change() -> None:
    before = np.zeros((100, 100, 3), dtype=np.uint8)
    after = before.copy()
    after[48:52, 40:60] = 255

    assert np.abs(after.astype(np.int16) - before).mean() < 3.5
    assert frame_difference(before, after) >= 3.5


def test_translation_cache(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "cache.sqlite3")
    assert cache.get("missing") is None
    cache.put("key", "translated")
    assert cache.get("key") == "translated"
    cache.close()


def test_google_translation_uses_thai_target_code(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_request(request: object) -> object:
        captured["request"] = request
        return [[['สวัสดี']]]

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        provider="google",
        source_language="japan",
        target_language="th",
        cache=TranslationCache(tmp_path / "google-th.sqlite3"),
    )

    assert translator.translate("こんにちは") == "สวัสดี"
    request = captured["request"]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
    assert query["sl"] == ["ja"]
    assert query["tl"] == ["th"]
    translator.close()


def test_deepl_translation_uses_thai_target_code(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_request(request: object) -> object:
        captured["request"] = request
        return {"translations": [{"text": "สวัสดี"}]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        provider="deepl",
        source_language="ch",
        target_language="th",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "deepl-th.sqlite3"),
    )

    assert translator.translate("你好") == "สวัสดี"
    request = captured["request"]
    body = urllib.parse.parse_qs(request.data.decode("utf-8"))
    assert body["source_lang"] == ["ZH"]
    assert body["target_lang"] == ["TH"]
    translator.close()


def test_translation_cache_is_separate_for_each_target_language(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "target-cache.sqlite3")
    english = Translator("google", "japan", target_language="en", cache=cache)
    thai = Translator("google", "japan", target_language="th", cache=cache)
    english_calls = 0
    thai_calls = 0

    def translate_english(_text: str) -> str:
        nonlocal english_calls
        english_calls += 1
        return "Hello"

    def translate_thai(_text: str) -> str:
        nonlocal thai_calls
        thai_calls += 1
        return "สวัสดี"

    english._translate_google = translate_english
    thai._translate_google = translate_thai

    assert english.translate("こんにちは") == "Hello"
    assert thai.translate("こんにちは") == "สวัสดี"
    assert english.translate("こんにちは") == "Hello"
    assert thai.translate("こんにちは") == "สวัสดี"
    assert english_calls == 1
    assert thai_calls == 1
    cache.close()


def test_google_cache_misses_are_serialized_and_deduplicated(tmp_path: Path) -> None:
    translator = Translator(
        "google",
        "ch",
        cache=TranslationCache(tmp_path / "serialized.sqlite3"),
    )
    translator.GOOGLE_REQUEST_INTERVAL_SECONDS = 0
    calls = 0

    def fake_google(_text: str) -> str:
        nonlocal calls
        calls += 1
        time.sleep(0.02)
        return "Hello"

    translator._translate_google = fake_google
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(translator.translate, ["你好", "你好"]))

    assert results == ["Hello", "Hello"]
    assert calls == 1
    translator.close()


def test_deepl_allows_two_different_cache_misses_in_parallel(tmp_path: Path) -> None:
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "deepl-parallel.sqlite3"),
    )
    barrier = threading.Barrier(2)
    state_lock = threading.Lock()
    active = 0
    peak = 0

    def fake_deepl(text: str) -> str:
        nonlocal active, peak
        with state_lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=0.5)
            return f"translated:{text}"
        finally:
            with state_lock:
                active -= 1

    translator._translate_deepl = fake_deepl
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(translator.translate, ["甲", "乙"]))

    assert results == ["translated:甲", "translated:乙"]
    assert peak == 2
    translator.close()


def test_deepl_duplicate_cache_misses_are_still_deduplicated(tmp_path: Path) -> None:
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "deepl-deduplicated.sqlite3"),
    )
    calls = 0

    def fake_deepl(_text: str) -> str:
        nonlocal calls
        calls += 1
        time.sleep(0.02)
        return "translated"

    translator._translate_deepl = fake_deepl
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(translator.translate, ["甲", "甲"]))

    assert results == ["translated", "translated"]
    assert calls == 1
    translator.close()


def test_google_429_opens_circuit_without_more_requests(tmp_path: Path) -> None:
    translator = Translator(
        "google",
        "ch",
        cache=TranslationCache(tmp_path / "retry.sqlite3"),
    )
    translator.GOOGLE_REQUEST_INTERVAL_SECONDS = 0
    translator.GOOGLE_RATE_LIMIT_BACKOFF_SECONDS = 30
    calls = 0

    def rate_limited(_text: str) -> str:
        nonlocal calls
        calls += 1
        raise translation_module._RateLimitError(0)

    translator._translate_google = rate_limited

    messages = []
    for _ in range(2):
        try:
            translator.translate("你好")
        except translation_module.TranslationError as exc:
            messages.append(str(exc))

    assert calls == 1
    assert len(messages) == 2
    assert "paused" in messages[0]
    assert "cached translations still work" in messages[1]
    translator.close()


def test_glossary_support_keeps_legacy_cache_entries(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "legacy-cache.sqlite3")
    source = "你好"
    legacy_key = translation_module.hashlib.sha256(
        f"google\0ch\0en\0{source}".encode("utf-8")
    ).hexdigest()
    cache.put(legacy_key, "Hello from the existing cache")
    translator = Translator("google", "ch", target_language="en", cache=cache)

    def unexpected_network(_text: str) -> str:
        raise AssertionError("legacy cache entry should be reused")

    translator._translate_google = unexpected_network

    assert translator.translate(source) == "Hello from the existing cache"
    translator.close()


def test_manual_correction_overrides_provider_and_cache(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "correction.sqlite3")
    cache.put_correction("google", "ch", "th", "通灵，要真正开始了。", "พิธีสื่อวิญญาณกำลังจะเริ่มขึ้นจริง ๆ แล้ว")
    translator = Translator("google", "ch", target_language="th", cache=cache)
    calls = 0

    def fake_google(_text: str) -> str:
        nonlocal calls
        calls += 1
        return "wrong"

    translator._translate_google = fake_google

    assert translator.translate("通灵，要真正开始了。") == "พิธีสื่อวิญญาณกำลังจะเริ่มขึ้นจริง ๆ แล้ว"
    assert calls == 0
    translator.close()


def test_glossary_term_is_protected_during_translation(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "glossary.sqlite3")
    cache.put_glossary("ch", "th", "通灵", "พิธีสื่อวิญญาณ")
    translator = Translator("google", "ch", target_language="th", cache=cache)
    translator.GOOGLE_REQUEST_INTERVAL_SECONDS = 0
    captured: list[str] = []

    def fake_google(text: str) -> str:
        captured.append(text)
        return "ZXOSTL0XZ กำลังจะเริ่มขึ้นแล้ว"

    translator._translate_google = fake_google

    assert translator.translate("通灵，要真正开始了。") == "พิธีสื่อวิญญาณกำลังจะเริ่มขึ้นแล้ว"
    assert captured == ["ZXOSTL0XZ，要真正开始了。"]
    translator.close()


def test_thai_output_uses_preferred_honorifics_and_clean_punctuation() -> None:
    cleaned = translation_module._normalize_translated_text(
        "นาย ดันน์ ได้เชิญ เหยี่ยวราตรี ; เรื่องนี้ — แปลกมาก\nนาง ดาลี",
        "th",
        ["ดันน์", "เหยี่ยวราตรี", "ดาลี"],
    )

    assert cleaned == (
        "Mr. ดันน์ได้เชิญเหยี่ยวราตรี เรื่องนี้ แปลกมาก\nMs. ดาลี"
    )


def test_longer_lotm_phrase_prevents_true_god_substring_match(
    tmp_path: Path,
) -> None:
    translator = Translator(
        "google",
        "ch",
        target_language="th",
        glossary_profile="lotm",
        cache=TranslationCache(tmp_path / "longest-lotm-term.sqlite3"),
    )
    translator.GOOGLE_REQUEST_INTERVAL_SECONDS = 0
    captured: list[str] = []

    def fake_google(text: str) -> str:
        captured.append(text)
        return "ZXOSTL0XZ"

    translator._translate_google = fake_google

    assert translator.translate("真神奇啊") == "ช่างน่าอัศจรรย์จริง ๆ"
    assert captured == ["ZXOSTL0XZ"]
    translator.close()


def test_lotm_builtin_glossary_has_english_and_thai_lore_terms() -> None:
    english = dict(builtin_glossary("lotm", "en"))
    thai = dict(builtin_glossary("lotm", "th"))

    assert english["克莱恩·莫雷蒂"] == "Klein Moretti"
    assert english["非凡者"] == "Beyonder"
    assert english["秘偶大师"] == "Marionettist"
    assert english["源堡"] == "Sefirah Castle"
    assert thai["克莱恩·莫雷蒂"] == "ไคลน์ โมเร็ตติ"
    assert thai["通灵"] == "พิธีสื่อวิญญาณ"
    assert thai["秘偶大师"] == "ปรมาจารย์หุ่นเชิด"
    assert thai["线索"] == "เบาะแส"
    assert thai["安提哥努斯笔记"] == "สมุดบันทึกแอนติโกนัส"
    assert thai["转运仪式"] == "พิธีเปลี่ยนดวงชะตา"
    assert thai["灰雾空间"] == "มิติหมอกสีเทา"
    assert thai["真神奇啊"] == "ช่างน่าอัศจรรย์จริง ๆ"
    assert english["“星星”先生伦纳德"] == "Mr. 'Star' Leonard"
    assert thai["“星星”先生伦纳德"] == "Mr. 'Star' ลีโอนาร์ด"
    assert thai["伦纳德"] == "ลีโอนาร์ด"
    assert thai["邪神污染"] == "มลทินจากเทพชั่วร้าย"
    assert thai["污染"] == "มลทิน"
    assert thai["嫁接的力量"] == "พลังแห่งการต่อกิ่ง"
    assert len(english) >= 100
    assert len(thai) >= 100


def test_lotm_custom_glossary_overrides_builtin_without_leaking_to_general(
    tmp_path: Path,
) -> None:
    cache = TranslationCache(tmp_path / "profiled-glossary.sqlite3")
    cache.put_glossary("ch", "th", "通灵", "การเข้าทรง", "lotm")

    lotm = dict(cache.glossary_entries("ch", "th", "lotm"))
    general = dict(cache.glossary_entries("ch", "th", "general"))

    assert lotm["通灵"] == "การเข้าทรง"
    assert "克莱恩·莫雷蒂" in lotm
    assert "通灵" not in general
    cache.close()


def test_manual_corrections_are_scoped_to_game_profile(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "profiled-corrections.sqlite3")
    source = "通灵，要真正开始了。"
    cache.put_correction(
        "google",
        "ch",
        "th",
        source,
        "พิธีสื่อวิญญาณกำลังจะเริ่มขึ้นแล้ว",
        "lotm",
    )

    assert cache.get_correction("google", "ch", "th", source, "lotm") is not None
    assert cache.get_correction("google", "ch", "th", source, "general") is None
    cache.close()


def test_game_profile_detection_recognizes_lotm_title_and_process() -> None:
    assert profile_for_window_identity("Lord of Mysteries") == "lotm"
    assert profile_for_window_identity("诡秘之主", "game.exe") == "lotm"
    assert profile_for_window_identity("Untitled", "LOTM.exe") == "lotm"
    assert profile_for_window_identity("Another game", "game.exe") == "general"


def test_deepl_batches_distinct_texts_into_one_request(tmp_path: Path, monkeypatch) -> None:
    requests: list[dict[str, list[str]]] = []

    def fake_request(request: object) -> object:
        body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        requests.append(body)
        return {
            "translations": [{"text": f"en:{text}"} for text in body["text"]]
        }

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "batch.sqlite3"),
    )

    assert translator.translate_many(["甲", "乙", "丙"]) == ["en:甲", "en:乙", "en:丙"]
    assert len(requests) == 1, "three groups must cost one request, not three"
    assert requests[0]["text"] == ["甲", "乙", "丙"]
    translator.close()


def test_translate_many_preserves_order_and_reuses_the_cache(
    tmp_path: Path, monkeypatch
) -> None:
    sent: list[list[str]] = []

    def fake_request(request: object) -> object:
        body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        sent.append(body["text"])
        return {"translations": [{"text": f"en:{text}"} for text in body["text"]]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "batch-cache.sqlite3"),
    )

    assert translator.translate_many(["甲", "乙"]) == ["en:甲", "en:乙"]
    # 甲 is cached now, so only 丙 may leave the machine, and the returned
    # order must still line up with the texts that were asked for.
    assert translator.translate_many(["丙", "甲"]) == ["en:丙", "en:甲"]
    assert sent == [["甲", "乙"], ["丙"]]
    translator.close()


def test_translate_many_sends_repeated_text_once(tmp_path: Path, monkeypatch) -> None:
    sent: list[list[str]] = []

    def fake_request(request: object) -> object:
        body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        sent.append(body["text"])
        return {"translations": [{"text": f"en:{text}"} for text in body["text"]]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "batch-dupe.sqlite3"),
    )

    # The same label appearing in two menu blocks is one unit of work.
    assert translator.translate_many(["甲", "乙", "甲"]) == ["en:甲", "en:乙", "en:甲"]
    assert sent == [["甲", "乙"]]
    translator.close()


def test_translate_many_keeps_blank_entries_aligned(tmp_path: Path, monkeypatch) -> None:
    def fake_request(request: object) -> object:
        body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        return {"translations": [{"text": f"en:{text}"} for text in body["text"]]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "batch-blank.sqlite3"),
    )

    assert translator.translate_many(["甲", "   ", "乙"]) == ["en:甲", "", "en:乙"]
    translator.close()


def test_google_translate_many_stays_sequential(tmp_path: Path) -> None:
    translator = Translator(
        "google",
        "ch",
        cache=TranslationCache(tmp_path / "batch-google.sqlite3"),
    )
    calls: list[str] = []

    def fake_google(text: str) -> str:
        calls.append(text)
        return f"en:{text}"

    translator._translate_google = fake_google
    # The unofficial endpoint has no specified multi-text response shape, so
    # each text is still sent on its own rather than risking a shifted batch.
    assert translator.translate_many(["甲", "乙"]) == ["en:甲", "en:乙"]
    assert calls == ["甲", "乙"]
    translator.close()


def test_deepl_batch_refuses_a_mismatched_reply(tmp_path: Path, monkeypatch) -> None:
    def fake_request(_request: object) -> object:
        # Two texts went out, one came back: the pairing is unknowable.
        return {"translations": [{"text": "en:甲"}]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=TranslationCache(tmp_path / "batch-mismatch.sqlite3"),
    )

    try:
        translator.translate_many(["甲", "乙"])
    except translation_module.TranslationError as error:
        assert "1 translations for 2 texts" in str(error)
    else:
        raise AssertionError("a short DeepL reply must not be paired up silently")
    translator.close()


def test_translate_many_applies_saved_corrections_without_a_request(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_request(request: object) -> object:
        body = urllib.parse.parse_qs(request.data.decode("utf-8"))
        return {"translations": [{"text": f"en:{text}"} for text in body["text"]]}

    monkeypatch.setattr(translation_module, "_request_json", fake_request)
    cache = TranslationCache(tmp_path / "batch-correction.sqlite3")
    translator = Translator(
        "deepl",
        "ch",
        deepl_api_key="test-key",
        cache=cache,
    )
    cache.put_correction("deepl", "ch", "en", "甲", "my own wording", "general")

    assert translator.translate_many(["甲", "乙"]) == ["my own wording", "en:乙"]
    translator.close()
