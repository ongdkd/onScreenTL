"""Placing translation cards so they do not cover one another.

The previous overlay resolved every card's position from scratch on each
payload, in reading order, so one card growing by a word could push every
card after it to a new place. Here only cards that actually need a position
are placed, and they are placed around the ones already on screen, which
keeps a settled screen still.

Positions are integer boxes of ``(left, top, right, bottom)`` in the
coordinates of whatever surface is being drawn on.
"""

from __future__ import annotations

Box = tuple[int, int, int, int]

DEFAULT_GAP = 4
# Cards further apart than this never need collision testing against a
# candidate, so a coarse grid search can step at this size.
GRID_STEP = 8
# How much dearer an upward move is than the same move downward.
UPWARD_PENALTY = 1.8


def box_size(box: Box) -> tuple[int, int]:
    return box[2] - box[0], box[3] - box[1]


def moved_to(box: Box, left: int, top: int) -> Box:
    width, height = box_size(box)
    return (left, top, left + width, top + height)


def clamp_to_bounds(box: Box, bounds: Box) -> Box:
    """Slide a box inside ``bounds``, shrinking it only if it cannot fit."""

    width, height = box_size(box)
    bounds_width, bounds_height = box_size(bounds)
    width = min(width, bounds_width)
    height = min(height, bounds_height)
    left = min(max(box[0], bounds[0]), bounds[2] - width)
    top = min(max(box[1], bounds[1]), bounds[3] - height)
    return (left, top, left + width, top + height)


def boxes_clash(first: Box, second: Box, gap: int = DEFAULT_GAP) -> bool:
    """Whether two boxes touch, once each is padded by ``gap``."""

    return not (
        first[2] + gap <= second[0]
        or second[2] + gap <= first[0]
        or first[3] + gap <= second[1]
        or second[3] + gap <= first[1]
    )


def is_free(box: Box, occupied: list[Box], gap: int = DEFAULT_GAP) -> bool:
    return all(not boxes_clash(box, other, gap) for other in occupied)


def resolve_collisions(
    desired: Box,
    occupied: list[Box],
    bounds: Box,
    gap: int = DEFAULT_GAP,
) -> Box:
    """Return the free position closest to ``desired`` that fits in ``bounds``."""

    desired = clamp_to_bounds(desired, bounds)
    if is_free(desired, occupied, gap):
        return desired

    target_x = (desired[0] + desired[2]) / 2
    target_y = (desired[1] + desired[3]) / 2

    def distance(candidate: Box) -> tuple[float, int, int]:
        offset_x = (candidate[0] + candidate[2]) / 2 - target_x
        offset_y = (candidate[1] + candidate[3]) / 2 - target_y
        # Moving a card up past the one above it inverts the reading order of
        # a stack, so upward relief is charged more than downward.
        weighted_y = offset_y if offset_y >= 0 else offset_y * UPWARD_PENALTY
        return (
            offset_x * offset_x + weighted_y * weighted_y,
            abs(int(offset_y)),
            abs(int(offset_x)),
        )

    width, height = box_size(desired)
    candidates: dict[tuple[int, int], Box] = {}

    def offer(left: int, top: int) -> None:
        candidate = clamp_to_bounds((left, top, left + width, top + height), bounds)
        candidates[(candidate[0], candidate[1])] = candidate

    # Try the gaps immediately around everything already placed first: those
    # are where a card most often belongs, and checking them is cheap.
    for other in occupied:
        above = other[1] - height - gap
        below = other[3] + gap
        left_of = other[0] - width - gap
        right_of = other[2] + gap
        offer(desired[0], above)
        offer(desired[0], below)
        offer(left_of, desired[1])
        offer(right_of, desired[1])
        offer(left_of, above)
        offer(right_of, above)
        offer(left_of, below)
        offer(right_of, below)

    for candidate in sorted(candidates.values(), key=distance):
        if is_free(candidate, occupied, gap):
            return candidate

    return _grid_search(desired, occupied, bounds, gap, distance)


def _grid_search(
    desired: Box,
    occupied: list[Box],
    bounds: Box,
    gap: int,
    distance,
) -> Box:
    """Sweep the surface when a busy screen leaves no obvious gap."""

    width, height = box_size(desired)
    last_left = bounds[2] - width
    last_top = bounds[3] - height
    if last_left < bounds[0] or last_top < bounds[1]:
        return desired

    lefts = list(range(bounds[0], last_left + 1, GRID_STEP))
    tops = list(range(bounds[1], last_top + 1, GRID_STEP))
    if lefts[-1] != last_left:
        lefts.append(last_left)
    if tops[-1] != last_top:
        tops.append(last_top)

    best: Box | None = None
    best_distance = None
    for top in tops:
        for left in lefts:
            candidate = (left, top, left + width, top + height)
            if not is_free(candidate, occupied, gap):
                continue
            candidate_distance = distance(candidate)
            if best_distance is None or candidate_distance < best_distance:
                best = candidate
                best_distance = candidate_distance
    # Overlapping is better than vanishing, so fall back to the ideal spot.
    return best if best is not None else desired


def place_all(
    desired: list[Box],
    fixed: list[Box],
    bounds: Box,
    gap: int = DEFAULT_GAP,
) -> list[Box]:
    """Place new cards around ones that already hold a position.

    ``fixed`` boxes are never moved, so a screen where nothing changed stays
    exactly where it was and only genuinely new text has to find room.
    """

    occupied = list(fixed)
    placed: list[Box] = []
    for box in desired:
        position = resolve_collisions(box, occupied, bounds, gap)
        placed.append(position)
        occupied.append(position)
    return placed
