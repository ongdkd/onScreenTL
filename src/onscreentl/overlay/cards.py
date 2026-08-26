"""Translation cards that survive between frames.

The old overlay repainted from nothing on every payload, so a card's position
was re-derived four times a second and one line gaining a word could shift
every card placed after it. Nothing on screen had an identity.

A ``CardTracker`` matches each incoming translation against the cards already
being shown. Identity here is mostly positional: a box that is still in the
same place keeps its card and swaps its text, so a dialogue box moving from
one line to the next never blinks. Identical text matches too, which rescues
a subtitle whose box was repositioned. A matched card keeps the rectangle it
already occupies and only relocates once its ideal position has drifted far
enough to be worth the movement, which is what stops small OCR jitter from
becoming visible motion.

Cards also outlive the payload that created them: one dropped OCR frame used
to blink the screen, so a card that stops being reported is held briefly and
then faded rather than removed outright.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

Box = tuple[int, int, int, int]

# A candidate must clear this combined score to be considered the same card.
MINIMUM_MATCH_SCORE = 0.45
# A card is matched two ways, and either alone is enough. Strong overlap means
# the same box is still there and its text should update in place, which is what
# keeps a dialogue box from blinking between lines. Identical text means the same
# line moved, which rescues a subtitle whose box was repositioned. Neither
# holding means genuinely new text, and that earns a new card.
OVERLAP_WEIGHT = 0.5
TEXT_WEIGHT = 0.5

DEFAULT_MOVE_THRESHOLD = 12
DEFAULT_HOLD_SECONDS = 0.25
DEFAULT_FADE_SECONDS = 0.10


def box_center(box: Box) -> tuple[float, float]:
    left, top, right, bottom = box
    return ((left + right) / 2, (top + bottom) / 2)


def box_area(box: Box) -> int:
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)


def box_iou(first: Box, second: Box) -> float:
    """Intersection over union, 0.0 when the boxes do not overlap."""

    overlap_width = min(first[2], second[2]) - max(first[0], second[0])
    overlap_height = min(first[3], second[3]) - max(first[1], second[1])
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    intersection = overlap_width * overlap_height
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union > 0 else 0.0


def text_similarity(first: str, second: str) -> float:
    """How alike two translations read, from 0.0 to 1.0."""

    earlier = " ".join(first.split())
    later = " ".join(second.split())
    if not earlier and not later:
        return 1.0
    if not earlier or not later:
        return 0.0
    if earlier == later:
        return 1.0
    return SequenceMatcher(None, earlier, later).ratio()


def _outgrows(current: Box, desired: Box) -> bool:
    """Whether the desired box needs more room than the card currently has."""

    return (desired[2] - desired[0]) > (current[2] - current[0]) or (
        desired[3] - desired[1]
    ) > (current[3] - current[1])


def _grown(current: Box, desired: Box) -> Box:
    """Enlarge a card about its own centre, never shrinking it."""

    width = max(current[2] - current[0], desired[2] - desired[0])
    height = max(current[3] - current[1], desired[3] - desired[1])
    center_x, center_y = box_center(current)
    left = round(center_x - width / 2)
    top = round(center_y - height / 2)
    return (left, top, left + width, top + height)


def match_score(card: "Card", target: "CardTarget") -> float:
    return (
        box_iou(card.source_box, target.source_box) * OVERLAP_WEIGHT
        + text_similarity(card.text, target.text) * TEXT_WEIGHT
    )


@dataclass(frozen=True, slots=True)
class CardTarget:
    """One translation the renderer wants on screen this frame."""

    text: str
    source_box: Box
    desired_rect: Box
    role: str = "text"


@dataclass(slots=True)
class Card:
    """A translation currently on screen, with its own identity and lifetime."""

    identity: int
    text: str
    source_box: Box
    rect: Box
    role: str
    first_seen: float
    last_seen: float
    missing_since: float | None = None

    def opacity(
        self,
        now: float,
        fade_seconds: float = DEFAULT_FADE_SECONDS,
        hold_seconds: float = DEFAULT_HOLD_SECONDS,
    ) -> float:
        """Fade in when new, hold when dropped, then fade out."""

        if self.missing_since is not None:
            missing_for = now - self.missing_since
            if missing_for <= hold_seconds:
                return 1.0
            if fade_seconds <= 0:
                return 0.0
            fading_for = missing_for - hold_seconds
            return max(0.0, 1.0 - fading_for / fade_seconds)

        age = now - self.first_seen
        if fade_seconds > 0 and age < fade_seconds:
            return max(0.0, age / fade_seconds)
        return 1.0


@dataclass(slots=True)
class CardTracker:
    """Keeps translation cards stable from one frame to the next."""

    move_threshold: int = DEFAULT_MOVE_THRESHOLD
    hold_seconds: float = DEFAULT_HOLD_SECONDS
    fade_seconds: float = DEFAULT_FADE_SECONDS
    _cards: list[Card] = field(default_factory=list)
    _next_identity: int = 1

    def update(self, targets: list[CardTarget], now: float) -> list[Card]:
        """Fold this frame's translations into the cards already on screen."""

        pairs = self._best_pairs(targets)
        matched_targets: set[int] = set()

        for card_index, target_index in pairs.items():
            card = self._cards[card_index]
            target = targets[target_index]
            matched_targets.add(target_index)
            card.text = target.text
            card.role = target.role
            card.source_box = target.source_box
            card.last_seen = now
            if card.missing_since is not None:
                # It came back before it finished fading, so treat it as the
                # same card returning rather than a new one appearing.
                card.missing_since = None
            if self._should_move(card.rect, target.desired_rect):
                card.rect = target.desired_rect
            elif _outgrows(card.rect, target.desired_rect):
                # Longer text needs more box, but not a new position: the card
                # swells around its own centre rather than jumping to where a
                # card of that size would have been placed from scratch.
                card.rect = _grown(card.rect, target.desired_rect)

        for index, target in enumerate(targets):
            if index in matched_targets:
                continue
            self._cards.append(
                Card(
                    identity=self._next_identity,
                    text=target.text,
                    source_box=target.source_box,
                    rect=target.desired_rect,
                    role=target.role,
                    first_seen=now,
                    last_seen=now,
                )
            )
            self._next_identity += 1

        for card in self._cards:
            if card.last_seen < now and card.missing_since is None:
                card.missing_since = now

        expiry = self.hold_seconds + self.fade_seconds
        self._cards = [
            card
            for card in self._cards
            if card.missing_since is None or now - card.missing_since < expiry
        ]
        return list(self._cards)

    def clear(self) -> None:
        self._cards.clear()

    @property
    def cards(self) -> list[Card]:
        return list(self._cards)

    def _should_move(self, current: Box, desired: Box) -> bool:
        if current == desired:
            return False
        current_x, current_y = box_center(current)
        desired_x, desired_y = box_center(desired)
        drifted = max(abs(current_x - desired_x), abs(current_y - desired_y))
        if drifted >= self.move_threshold:
            return True
        # A card whose text grew still has to resize even when it barely moved.
        return (
            abs((desired[2] - desired[0]) - (current[2] - current[0]))
            >= self.move_threshold
            or abs((desired[3] - desired[1]) - (current[3] - current[1]))
            >= self.move_threshold
        )

    def _best_pairs(self, targets: list[CardTarget]) -> dict[int, int]:
        """Greedily pair existing cards with this frame's translations."""

        scored: list[tuple[float, int, int]] = []
        for card_index, card in enumerate(self._cards):
            for target_index, target in enumerate(targets):
                score = match_score(card, target)
                if score >= MINIMUM_MATCH_SCORE:
                    scored.append((score, card_index, target_index))
        scored.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

        pairs: dict[int, int] = {}
        claimed: set[int] = set()
        for _, card_index, target_index in scored:
            if card_index in pairs or target_index in claimed:
                continue
            pairs[card_index] = target_index
            claimed.add(target_index)
        return pairs
