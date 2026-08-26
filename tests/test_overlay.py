from __future__ import annotations

from onscreentl.overlay.cards import (
    Card,
    CardTarget,
    CardTracker,
    box_center,
    box_iou,
    text_similarity,
)
from onscreentl.overlay.layout import (
    boxes_clash,
    clamp_to_bounds,
    is_free,
    place_all,
    resolve_collisions,
)


# --- geometry ------------------------------------------------------------


def test_box_iou_scores_overlap_and_ignores_separated_boxes() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.1 < box_iou((0, 0, 10, 10), (5, 0, 15, 10)) < 0.5


def test_text_similarity_ignores_whitespace_differences() -> None:
    assert text_similarity("He is  telling\nthe truth", "He is telling the truth") == 1.0
    assert text_similarity("", "") == 1.0
    assert text_similarity("anything", "") == 0.0
    assert text_similarity("He is telling the truth", "I do not know") < 0.5


def test_clamp_to_bounds_slides_a_box_inside_without_resizing_it() -> None:
    assert clamp_to_bounds((90, 90, 140, 110), (0, 0, 100, 100)) == (50, 80, 100, 100)


def test_boxes_clash_accounts_for_the_gap() -> None:
    assert not boxes_clash((0, 0, 10, 10), (14, 0, 24, 10), gap=4)
    assert boxes_clash((0, 0, 10, 10), (13, 0, 23, 10), gap=4)


# --- card identity across frames -----------------------------------------


def _target(text: str, box: tuple[int, int, int, int], rect=None) -> CardTarget:
    return CardTarget(text=text, source_box=box, desired_rect=rect or box)


def test_unchanged_text_keeps_its_card_and_its_place() -> None:
    tracker = CardTracker()
    first = tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    assert len(first) == 1
    identity = first[0].identity

    # The same line read again, with the box jittering a couple of pixels.
    second = tracker.update([_target("He is telling the truth", (12, 11, 212, 41))], 0.35)
    assert len(second) == 1
    assert second[0].identity == identity, "the same line must not become a new card"
    assert second[0].rect == (10, 10, 210, 40), "a settled card must not twitch"


def test_a_matched_card_grows_around_its_own_centre() -> None:
    tracker = CardTracker()
    first = tracker.update([_target("He is telling", (10, 10, 210, 40))], 0.0)
    before = first[0].rect
    # The text needs a little more room on both sides, but its source has
    # not shifted, so there is no reason for the card to travel.
    cards = tracker.update([_target("He is telling the truth", (8, 10, 212, 40))], 0.35)

    assert len(cards) == 1
    assert cards[0].text == "He is telling the truth"
    after = cards[0].rect
    # More words need more box - holding the old size would clip them - but
    # the card must swell where it stands rather than jump somewhere new.
    assert after[2] - after[0] > before[2] - before[0]
    before_x, before_y = box_center(before)
    after_x, after_y = box_center(after)
    assert abs(after_x - before_x) <= 1
    assert abs(after_y - before_y) <= 1


def test_a_card_relocates_once_its_target_has_really_moved() -> None:
    tracker = CardTracker()
    tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    moved = tracker.update([_target("He is telling the truth", (10, 200, 210, 230))], 0.35)

    assert moved[0].rect == (10, 200, 210, 230)


def test_a_new_line_in_the_same_box_updates_that_card_in_place() -> None:
    tracker = CardTracker()
    first = tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    second = tracker.update([_target("I do not know", (10, 10, 210, 40))], 0.35)

    # The dialogue box did not move, so its card swaps text rather than fading
    # out and a new one fading in. That blink is what this design removes.
    assert len(second) == 1
    assert second[0].identity == first[0].identity
    assert second[0].text == "I do not know"


def test_text_appearing_somewhere_new_earns_its_own_card() -> None:
    tracker = CardTracker()
    first = tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    second = tracker.update(
        [
            _target("He is telling the truth", (10, 10, 210, 40)),
            _target("A quest updated", (600, 400, 800, 430)),
        ],
        0.35,
    )

    identities = {card.text: card.identity for card in second}
    assert identities["He is telling the truth"] == first[0].identity
    assert identities["A quest updated"] != first[0].identity


def test_each_box_keeps_its_own_card_when_only_one_line_changes() -> None:
    tracker = CardTracker()
    first = tracker.update(
        [
            _target("He is telling the truth", (10, 10, 210, 40)),
            _target("I do not know", (10, 60, 210, 90)),
        ],
        0.0,
    )
    identities = {card.text: card.identity for card in first}

    second = tracker.update(
        [
            _target("He is telling the truth", (10, 10, 210, 40)),
            _target("Something else entirely", (10, 60, 210, 90)),
        ],
        0.35,
    )
    by_text = {card.text: card.identity for card in second}
    # Both boxes held their place, so both cards did too - the lower one just
    # swapped its words, and neither inherited the other's identity.
    assert by_text["He is telling the truth"] == identities["He is telling the truth"]
    assert by_text["Something else entirely"] == identities["I do not know"]
    assert len(set(by_text.values())) == 2


# --- lifetime ------------------------------------------------------------


def test_a_dropped_frame_holds_the_card_instead_of_blinking() -> None:
    tracker = CardTracker(hold_seconds=0.25, fade_seconds=0.10)
    tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)

    # One OCR pass found nothing. The card must stay up.
    held = tracker.update([], 0.30)
    assert len(held) == 1
    assert held[0].opacity(0.35, fade_seconds=0.10, hold_seconds=0.25) == 1.0


def test_a_card_that_returns_mid_fade_is_the_same_card() -> None:
    tracker = CardTracker()
    first = tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    tracker.update([], 0.30)
    back = tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.40)

    assert back[0].identity == first[0].identity
    assert back[0].missing_since is None


def test_a_card_expires_after_the_hold_and_the_fade() -> None:
    tracker = CardTracker(hold_seconds=0.25, fade_seconds=0.10)
    tracker.update([_target("He is telling the truth", (10, 10, 210, 40))], 0.0)
    tracker.update([], 0.30)
    assert tracker.update([], 0.80) == []


def test_opacity_fades_in_then_holds_then_fades_out() -> None:
    card = Card(
        identity=1,
        text="He is telling the truth",
        source_box=(0, 0, 10, 10),
        rect=(0, 0, 10, 10),
        role="text",
        first_seen=0.0,
        last_seen=0.0,
    )
    assert card.opacity(0.00) == 0.0
    assert 0.4 < card.opacity(0.05) < 0.6
    assert card.opacity(0.50) == 1.0

    card.missing_since = 1.0
    assert card.opacity(1.20) == 1.0  # still inside the hold
    assert 0.4 < card.opacity(1.30) < 0.6  # fading
    assert card.opacity(1.40) == 0.0


# --- placement -----------------------------------------------------------


def test_a_card_with_room_stays_exactly_where_it_wants_to_be() -> None:
    desired = (10, 10, 110, 40)
    assert resolve_collisions(desired, [], (0, 0, 500, 500)) == desired


def test_a_clashing_card_moves_the_short_way_out() -> None:
    occupied = [(10, 10, 110, 40)]
    placed = resolve_collisions((10, 20, 110, 50), occupied, (0, 0, 500, 500), gap=4)

    assert is_free(placed, occupied, gap=4)
    # Vertical relief is preferred, so it should still sit under its source.
    assert placed[0] == 10


def test_placement_never_leaves_the_surface() -> None:
    bounds = (0, 0, 200, 200)
    placed = resolve_collisions((150, 180, 350, 220), [], bounds)

    assert placed[0] >= bounds[0] and placed[1] >= bounds[1]
    assert placed[2] <= bounds[2] and placed[3] <= bounds[3]


def test_fixed_cards_are_never_pushed_by_new_ones() -> None:
    # This is the jitter fix: a card already on screen holds its place, and
    # only the new arrival has to find room.
    settled = [(10, 10, 210, 40)]
    placed = place_all([(10, 15, 210, 45)], settled, (0, 0, 500, 500), gap=4)

    assert len(placed) == 1
    assert is_free(placed[0], settled, gap=4)
    assert settled == [(10, 10, 210, 40)]


def test_a_crowded_surface_still_finds_somewhere_free() -> None:
    bounds = (0, 0, 400, 400)
    occupied = [(0, row, 400, row + 30) for row in range(0, 300, 40)]
    placed = resolve_collisions((0, 100, 200, 130), occupied, bounds, gap=4)

    assert is_free(placed, occupied, gap=4)
    assert placed[3] <= bounds[3]


def test_a_displaced_card_prefers_to_move_down_and_keep_reading_order() -> None:
    # A stack of cards from one panel must not invert: relief downward is
    # charged less than the same distance upward.
    occupied = [(10, 100, 210, 140)]
    placed = resolve_collisions((10, 105, 210, 145), occupied, (0, 0, 500, 500), gap=4)

    assert is_free(placed, occupied, gap=4)
    assert placed[1] > occupied[0][1], "the card should settle below, not above"
