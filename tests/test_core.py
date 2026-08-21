from __future__ import annotations

import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from onscreentl.capture import frame_difference
from onscreentl.config import AppConfig
from onscreentl.models import CaptureRegion, OcrLine, TranslationZone
from onscreentl.ocr import contains_cjk, parse_paddle_v2, parse_paddle_v3
from onscreentl.translation import TranslationCache
from onscreentl.translation import Translator
import onscreentl.translation as translation_module
from onscreentl.worker import (
    LatestFrameBuffer,
    PendingFrame,
    TranslationWorker,
    group_ocr_lines,
    ocr_layout_key,
    ocr_layout_matches,
    ocr_text_key,
    frame_needs_ocr,
    zone_safety_refresh_seconds,
    zone_scan_interval_seconds,
)


def test_capture_region_round_trip() -> None:
    region = CaptureRegion(10, 20, 300, 100, 20, 40, 620, 240, 0)
    assert CaptureRegion.from_dict(region.to_dict()) == region
    assert region.capture_tuple == (20, 40, 620, 240)


def test_config_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(
        source_language="ch",
        target_language="th",
        ocr_profile="balanced",
        scan_interval_ms=250,
        ui_scan_interval_ms=900,
        overlay_enabled=False,
        overlay_background_opacity=42,
        zones=[TranslationZone(region, "dialogue", "Dialogue", False)],
    )
    config.save(path)
    loaded = AppConfig.load(path)
    assert loaded.source_language == "ch"
    assert loaded.target_language == "th"
    assert loaded.ocr_profile == "balanced"
    assert loaded.scan_interval_ms == 250
    assert loaded.ui_scan_interval_ms == 900
    assert loaded.overlay_enabled is False
    assert loaded.overlay_background_opacity == 42
    assert loaded.zones == config.zones
    assert loaded.zones[0].enabled is False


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
