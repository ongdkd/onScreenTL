from __future__ import annotations

from onscreentl.pipeline.settling import (
    TextSettler,
    flatten_key,
    is_progressive_reveal,
)


def test_flatten_key_ignores_wrapping_and_spacing() -> None:
    assert flatten_key(("他说的是真的", "吗")) == "他说的是真的吗"
    assert flatten_key(("他说的是真的吗",)) == "他说的是真的吗"
    assert flatten_key(()) == ""


def test_progressive_reveal_detects_growth_across_rewrapping() -> None:
    # The sentence wraps onto a second line as it grows; the flattened text is
    # still a prefix extension, so this must read as the same line still typing.
    assert is_progressive_reveal(("他说的是",), ("他说的是真的", "吗"))


def test_progressive_reveal_rejects_unrelated_and_shrinking_text() -> None:
    assert not is_progressive_reveal(("他说的是",), ("我不知道",))
    assert not is_progressive_reveal(("他说的是真的吗",), ("他说的是",))
    assert not is_progressive_reveal(("他说的是",), ("他说的是",))
    assert not is_progressive_reveal((), ("他说的是",))


def test_instantly_rendered_text_is_never_delayed() -> None:
    settler = TextSettler()
    assert settler.observe(0, ("完整的一句话",), 0.0) is True
    assert settler.observe(0, ("另一句完整的话",), 0.35) is True
    assert settler.observe(0, ("第三句话",), 0.70) is True
    assert settler.is_progressive(0) is False


def test_growth_is_held_until_the_text_stops_changing() -> None:
    settler = TextSettler()
    # First line of a progressive game still translates immediately - there is
    # no way to know it will grow until it does.
    assert settler.observe(0, ("他说",), 0.0) is True
    assert settler.observe(0, ("他说的是",), 0.35) is False
    assert settler.observe(0, ("他说的是真的",), 0.70) is False
    assert settler.observe(0, ("他说的是真的吗",), 1.05) is False
    # Growth stopped: the same text arrives again, so translate the whole line.
    assert settler.observe(0, ("他说的是真的吗",), 1.40) is True


def test_zone_learns_to_hold_later_lines_from_the_first_pass() -> None:
    settler = TextSettler()
    settler.observe(0, ("他说",), 0.0)
    settler.observe(0, ("他说的是",), 0.35)
    settler.observe(0, ("他说的是",), 0.70)
    assert settler.is_progressive(0) is True

    # A brand new line in a zone known to type text out is held immediately,
    # so no fragment of it is ever translated.
    assert settler.observe(0, ("我不",), 1.05) is False
    assert settler.observe(0, ("我不知道",), 1.40) is False
    assert settler.observe(0, ("我不知道",), 1.75) is True


def test_learning_is_per_zone() -> None:
    settler = TextSettler()
    settler.observe(0, ("他说",), 0.0)
    settler.observe(0, ("他说的是",), 0.35)
    assert settler.is_progressive(0) is True
    assert settler.is_progressive(1) is False
    # A menu zone in the same game is unaffected by what the dialogue zone learnt.
    assert settler.observe(1, ("开始游戏",), 0.70) is True


def test_continuously_growing_text_translates_once_the_hold_expires() -> None:
    # A chat log that keeps appending must not be starved forever.
    settler = TextSettler()
    settler.observe(0, ("第一",), 0.0)
    assert settler.observe(0, ("第一行",), 0.5) is False
    assert settler.observe(0, ("第一行第二",), 1.0) is False
    assert settler.observe(0, ("第一行第二行", "第三行"), 2.1) is True


def test_unrelated_text_replacing_pending_growth_translates_at_once() -> None:
    settler = TextSettler()
    settler.observe(0, ("他说",), 0.0)
    assert settler.observe(0, ("他说的是",), 0.35) is False
    # The speaker changed mid-reveal; nothing about the old line still applies.
    assert settler.observe(0, ("完全不同的台词",), 0.70) is False
    assert settler.observe(0, ("完全不同的台词",), 1.05) is True


def test_empty_text_clears_pending_growth_immediately() -> None:
    settler = TextSettler()
    settler.observe(0, ("他说",), 0.0)
    settler.observe(0, ("他说的是",), 0.35)
    # The dialogue box closed. The overlay must clear without waiting.
    assert settler.observe(0, (), 0.70) is True


def test_reset_drops_pending_text_but_keeps_what_the_zone_learnt() -> None:
    settler = TextSettler()
    settler.observe(0, ("他说",), 0.0)
    settler.observe(0, ("他说的是",), 0.35)
    settler.reset(0)
    assert settler.is_progressive(0) is True
    # Still held, because the zone is known to reveal text progressively.
    assert settler.observe(0, ("新的台词",), 0.70) is False


def test_worker_guard_sequence_translates_exactly_once_per_revealed_line() -> None:
    """Pin the interaction between the settler and the worker's change guard.

    ``worker.py`` checks ``text_key == last_text_key`` first and only consults
    the settler when the text differs. While a line is held, ``last_text_key``
    deliberately stays on the previously translated sentence, so the settled
    reading still looks "changed" and reaches the settler that releases it.
    """

    settler = TextSettler()
    last_text_key: tuple[str, ...] | None = None
    translated: list[tuple[str, ...]] = []

    def observe(key: tuple[str, ...], now: float) -> None:
        nonlocal last_text_key
        if key == last_text_key:
            return  # Unchanged: reposition only, never re-translate.
        if not settler.observe(0, key, now):
            return  # Still being typed out.
        last_text_key = key
        translated.append(key)

    # First line: reveals over four passes, then holds steady.
    observe(("他说",), 0.00)
    observe(("他说的是",), 0.35)
    observe(("他说的是真的",), 0.70)
    observe(("他说的是真的吗",), 1.05)
    observe(("他说的是真的吗",), 1.40)
    # Second line, now that the zone has learnt this game types text out.
    observe(("我不",), 1.75)
    observe(("我不知道",), 2.10)
    observe(("我不知道",), 2.45)
    # Text lingers on screen unchanged.
    observe(("我不知道",), 2.80)

    assert translated == [
        ("他说",),
        ("他说的是真的吗",),
        ("我不知道",),
    ]
    # Nine OCR passes, three translations - and only the first line ever paid
    # for a fragment, because the zone had not yet been seen revealing text.
    assert len(translated) == 3


# --- grouping: text split across a row, and sentences broken by wrapping ---

from onscreentl.models import OcrLine
from onscreentl.pipeline.filters import without_sparse_paragraph_labels
from onscreentl.pipeline.grouping import _group_source, group_ocr_lines


def _source(lines: list[OcrLine], mode: str) -> str:
    groups = group_ocr_lines(lines, mode, 50)
    assert len(groups) == 1, f"expected one block, got {len(groups)}"
    return _group_source(groups[0], mode)


def test_dialogue_split_across_one_row_is_read_as_one_sentence() -> None:
    # PaddleOCR reported this subtitle as two boxes on the same row. Grouping
    # only ever merged downwards, so it became two half-sentences and 迷失
    # ("become lost") was cut in half at the row break below it.
    lines = [
        OcrLine((300, 590, 700, 612), "戴莉：女孩吹着古怪的笛子，像是白骨做的，", 0.95),
        OcrLine((706, 589, 900, 611), "灵们听见声音就会迷", 0.95),
        OcrLine((300, 616, 360, 638), "失……", 0.95),
    ]
    assert _source(lines, "dialogue") == (
        "戴莉：女孩吹着古怪的笛子，像是白骨做的，灵们听见声音就会迷失……"
    )


def test_auto_mode_keeps_separate_boxes_on_the_same_row() -> None:
    lines = [
        OcrLine((100, 100, 180, 122), "任务", 0.95),
        OcrLine((230, 100, 360, 122), "角色状态", 0.95),
    ]

    assert len(group_ocr_lines(lines, "auto", 50)) == 2


def test_a_wrapped_paragraph_is_healed_before_translation() -> None:
    # 廷根 (Tingen) and 公测开启 (open beta launch) are each split by wrapping.
    lines = [
        OcrLine((20, 100, 240, 120), "提示：镜中廷根危机四伏，拯救廷", 0.9),
        OcrLine((20, 124, 240, 144), "根仍将继续，后续主线将在公测", 0.9),
        OcrLine((20, 148, 140, 168), "开启，敬请期待。", 0.9),
    ]
    assert _source(lines, "paragraph") == (
        "提示：镜中廷根危机四伏，拯救廷根仍将继续，后续主线将在公测开启，敬请期待。"
    )


def test_a_form_pairs_each_label_with_its_value_and_breaks_between_rows() -> None:
    lines = [
        OcrLine((100, 100, 150, 122), "姓名", 0.95),
        OcrLine((230, 99, 400, 121), "哈利·弗尔德", 0.95),
        OcrLine((100, 140, 150, 162), "职业", 0.95),
        OcrLine((230, 139, 350, 161), "普通市民", 0.95),
    ]
    # Each row is a complete record, so rows never run on into one another
    # even though neither ends in punctuation.
    assert _source(lines, "paragraph") == "姓名 哈利·弗尔德\n职业 普通市民"


def test_a_value_box_sitting_a_pixel_higher_still_reads_after_its_label() -> None:
    # Reading order is clustered by overlap, not by bucketing the top edge,
    # so a value whose box starts higher than its label cannot sort ahead.
    lines = [
        OcrLine((100, 100, 150, 122), "姓名", 0.95),
        OcrLine((230, 96, 400, 118), "哈利·弗尔德", 0.95),
    ]
    # One row on its own cannot prove a table, so the pieces simply join in
    # order; what matters is that the label still comes first.
    assert _source(lines, "paragraph") == "姓名哈利·弗尔德"


def test_text_far_apart_on_one_row_stays_separate() -> None:
    # Two unrelated readouts at opposite ends of a HUD row are not one phrase.
    lines = [
        OcrLine((0, 100, 60, 122), "生命", 0.95),
        OcrLine((600, 100, 660, 122), "法力", 0.95),
    ]
    assert len(group_ocr_lines(lines, "auto", 50)) == 2


def test_a_finished_sentence_still_starts_a_new_line() -> None:
    lines = [
        OcrLine((20, 100, 240, 120), "他说的是真的吗。", 0.9),
        OcrLine((20, 124, 240, 144), "我不知道。", 0.9),
    ]
    assert _source(lines, "paragraph") == "他说的是真的吗。\n我不知道。"


def test_menu_mode_keeps_every_line_on_its_own() -> None:
    lines = [
        OcrLine((100, 100, 150, 122), "开始游戏", 0.95),
        OcrLine((100, 140, 150, 162), "退出", 0.95),
    ]
    # Menu / UI never groups, so nothing is joined or rewrapped.
    assert len(group_ocr_lines(lines, "ui", 50)) == 2


def test_quest_mode_groups_each_title_with_its_detail_lines() -> None:
    lines = [
        OcrLine((35, 4, 148, 22), "廷根守护者 主线", 0.99),
        OcrLine((35, 26, 98, 45), "未完待续", 0.99),
        OcrLine((35, 52, 215, 68), "提示：镜中廷根危机四伏，拯救廷", 0.99),
        OcrLine((35, 69, 207, 84), "根仍将继续，后续主线将在公测", 0.99),
        OcrLine((34, 84, 126, 103), "开启，敬请期待。", 0.99),
        OcrLine((33, 109, 137, 131), "美梦成真（下）", 0.99),
        OcrLine((34, 134, 214, 153), "从布莱克身上获取更多信息", 0.99),
        OcrLine((37, 161, 211, 175), "提示：请灵活使用入梦技能。", 0.99),
    ]

    groups = group_ocr_lines(lines, "quest", 50)

    assert [[line.text for line in group] for group in groups] == [
        [line.text for line in lines[:5]],
        [line.text for line in lines[5:]],
    ]
    assert _group_source(groups[0], "quest") == (
        "廷根守护者 主线\n"
        "- 未完待续\n"
        "  提示：镜中廷根危机四伏，拯救廷根仍将继续，后续主线将在公测开启，敬请期待。"
    )
    assert _group_source(groups[1], "quest") == (
        "美梦成真（下）\n"
        "- 从布莱克身上获取更多信息\n"
        "  提示：请灵活使用入梦技能。"
    )


def test_sparse_paragraph_area_ignores_isolated_npc_nameplates() -> None:
    lines = [
        OcrLine((50, 104, 104, 125), "布莱克", 0.99),
        OcrLine((305, 395, 358, 417), "布莱克", 0.99),
    ]

    assert without_sparse_paragraph_labels(lines, 415, 520) == []


def test_sparse_filter_keeps_real_short_paragraph_rows() -> None:
    lines = [
        OcrLine((20, 20, 180, 42), "任务标题", 0.99),
        OcrLine((20, 47, 180, 69), "继续调查", 0.99),
    ]

    assert without_sparse_paragraph_labels(lines, 200, 90) == lines
