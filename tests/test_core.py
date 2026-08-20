from __future__ import annotations

from pathlib import Path

import numpy as np

from onscreentl.capture import frame_difference
from onscreentl.config import AppConfig
from onscreentl.models import CaptureRegion, TranslationZone
from onscreentl.ocr import contains_cjk, parse_paddle_v2, parse_paddle_v3
from onscreentl.translation import TranslationCache


def test_capture_region_round_trip() -> None:
    region = CaptureRegion(10, 20, 300, 100, 20, 40, 620, 240, 0)
    assert CaptureRegion.from_dict(region.to_dict()) == region
    assert region.capture_tuple == (20, 40, 620, 240)


def test_config_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    region = CaptureRegion(0, 0, 100, 80, 0, 0, 100, 80)
    config = AppConfig(
        source_language="ch",
        ocr_profile="balanced",
        overlay_enabled=False,
        overlay_background_opacity=42,
        zones=[TranslationZone(region, "dialogue", "Dialogue", False)],
    )
    config.save(path)
    loaded = AppConfig.load(path)
    assert loaded.source_language == "ch"
    assert loaded.ocr_profile == "balanced"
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


def test_old_default_is_migrated_to_low_latency(tmp_path: Path) -> None:
    path = tmp_path / "old-config.json"
    path.write_text('{"scan_interval_ms": 700}', encoding="utf-8")
    loaded = AppConfig.load(path)
    assert loaded.ocr_profile == "fast"
    assert loaded.scan_interval_ms == 350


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


def test_translation_cache(tmp_path: Path) -> None:
    cache = TranslationCache(tmp_path / "cache.sqlite3")
    assert cache.get("missing") is None
    cache.put("key", "translated")
    assert cache.get("key") == "translated"
    cache.close()
