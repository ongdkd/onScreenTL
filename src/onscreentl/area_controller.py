"""Reconcile learned UI areas without changing an area's runtime identity."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from .models import TranslationZone


@dataclass(slots=True)
class AreaDetectionController:
    """Own the add/update/remove boundary for temporary detector zones."""

    match_iou: float = 0.30

    def reconcile(
        self,
        current: list[TranslationZone],
        detected: list[TranslationZone],
    ) -> list[TranslationZone]:
        fixed = [zone for zone in current if zone.fixed]
        previous = [zone for zone in current if not zone.fixed]
        available = {zone.zone_id: zone for zone in previous}
        automatic: list[TranslationZone] = []

        for detected_zone in detected:
            candidate = replace(detected_zone, fixed=False)
            if any(zones_substantially_overlap(candidate, saved) for saved in fixed):
                continue
            match = self._best_match(candidate, available.values())
            if match is not None:
                candidate = replace(candidate, zone_id=match.zone_id)
                available.pop(match.zone_id, None)
            automatic.append(candidate)
        return [*fixed, *automatic]

    def _best_match(
        self,
        candidate: TranslationZone,
        previous: Iterable[TranslationZone],
    ) -> TranslationZone | None:
        compatible = [
            zone
            for zone in previous
            if zone.mode == candidate.mode
            and zone.region.monitor_index == candidate.region.monitor_index
        ]
        if not compatible:
            return None
        scored = [(_zone_iou(candidate, zone), zone) for zone in compatible]
        score, match = max(scored, key=lambda item: item[0])
        return match if score >= self.match_iou else None


def merge_fixed_and_automatic_zones(
    current: list[TranslationZone],
    detected: list[TranslationZone],
) -> list[TranslationZone]:
    return AreaDetectionController().reconcile(current, detected)


def zones_substantially_overlap(
    first: TranslationZone,
    second: TranslationZone,
) -> bool:
    if first.region.monitor_index != second.region.monitor_index:
        return False
    if second.mode == "auto":
        return False
    intersection = _intersection_area(first, second)
    if intersection <= 0:
        return False
    first_area = max(1, first.region.width * first.region.height)
    second_area = max(1, second.region.width * second.region.height)
    return intersection / min(first_area, second_area) >= 0.65


def _zone_iou(first: TranslationZone, second: TranslationZone) -> float:
    intersection = _intersection_area(first, second)
    if intersection <= 0:
        return 0.0
    first_area = max(1, first.region.width * first.region.height)
    second_area = max(1, second.region.width * second.region.height)
    return intersection / max(1, first_area + second_area - intersection)


def _intersection_area(first: TranslationZone, second: TranslationZone) -> int:
    if first.region.monitor_index != second.region.monitor_index:
        return 0
    first_box = first.region.capture_tuple
    second_box = second.region.capture_tuple
    return max(
        0,
        min(first_box[2], second_box[2]) - max(first_box[0], second_box[0]),
    ) * max(
        0,
        min(first_box[3], second_box[3]) - max(first_box[1], second_box[1]),
    )
