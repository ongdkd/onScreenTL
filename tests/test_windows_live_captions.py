from __future__ import annotations

from onscreentl.models import OcrLine
from onscreentl.windows_live_captions import (
    LiveCaptionTextTracker,
    caption_content_box,
    caption_delta,
    caption_text_from_lines,
)


def test_caption_content_box_excludes_controls_and_stays_valid() -> None:
    left, top, right, bottom = caption_content_box(920, 90)

    assert 0 < left < right < 920
    assert 0 < top < bottom < 90
    assert right - left > 650


def test_caption_text_combines_rows_and_ignores_window_label() -> None:
    lines = [
        OcrLine((10, 4, 90, 24), "实时字幕", 0.99),
        OcrLine((20, 30, 210, 50), "找到您了，邓恩先生。", 0.96),
        OcrLine((20, 54, 360, 76), "这是尤朵拉的资料。", 0.95),
    ]

    assert caption_text_from_lines(lines) == (
        "找到您了，邓恩先生。 这是尤朵拉的资料。"
    )


def test_live_caption_tracker_waits_then_emits_only_new_text() -> None:
    tracker = LiveCaptionTextTracker(settle_seconds=0.2)

    assert tracker.observe("第一句话。", 1.0) is None
    assert tracker.observe("第一句话。", 1.19) is None
    assert tracker.observe("第一句话。", 1.21) == "第一句话。"
    assert tracker.observe("第一句话。 第二句话。", 1.3) is None
    assert tracker.observe("第一句话。 第二句话。", 1.51) == "第二句话。"
    assert tracker.observe("第一句话。 第二句话。", 1.8) is None
    assert tracker.observe("", 2.0) is None
    assert tracker.observe("", 2.21) is None
    assert tracker.observe("第一句话。", 2.3) is None
    assert tracker.observe("第一句话。", 2.51) == "第一句话。"


def test_caption_delta_handles_a_rolling_caption_window() -> None:
    assert caption_delta("甲乙丙丁旧句", "丙丁旧句新句") == "新句"
    assert caption_delta("same", "same") == ""
