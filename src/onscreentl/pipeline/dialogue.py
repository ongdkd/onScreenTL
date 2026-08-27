"""Priority rules shared by voice-first dialogue processing."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import TranslationZone


def preferred_dialogue_zone(
    zones: list[TranslationZone],
    enabled: list[bool] | None = None,
) -> int | None:
    """Return the most stable enabled dialogue destination.

    A manually placed fixed region wins over a temporary learned region.  This
    prevents a live Roboflow refresh from moving voice captions mid-sentence.
    """

    candidates = [
        index
        for index, zone in enumerate(zones)
        if zone.mode == "dialogue"
        and zone.enabled
        and (enabled is None or (index < len(enabled) and enabled[index]))
    ]
    return next((index for index in candidates if zones[index].fixed), None) or (
        candidates[0] if candidates else None
    )


def voice_overlay_box(zone: TranslationZone) -> tuple[int, int, int, int]:
    """A subtitle-height anchor inside the selected dialogue region."""

    width = max(20, zone.region.width)
    height = max(20, zone.region.height)
    line_height = max(24, min(48, round(height * 0.32)))
    top = max(0, height - line_height)
    return (0, top, width, height)


@dataclass(slots=True)
class DialoguePriority:
    """Keep OCR from replacing a fresh voice-first caption."""

    hold_seconds: float = 5.0
    _voice_until: dict[str | int, float] = field(default_factory=dict)

    def note_voice(self, zone_id: str | int, now: float) -> None:
        self._voice_until[zone_id] = now + max(1.0, self.hold_seconds)

    def ocr_allowed(self, zone_id: str | int, now: float) -> bool:
        return now >= self._voice_until.get(zone_id, 0.0)

    def voice_expired(self, zone_id: str | int, now: float) -> bool:
        deadline = self._voice_until.get(zone_id)
        return deadline is not None and now >= deadline

    def reset(self, zone_id: str | int) -> None:
        self._voice_until.pop(zone_id, None)
