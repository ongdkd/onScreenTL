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
