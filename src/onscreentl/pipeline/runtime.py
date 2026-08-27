"""Mutable per-area state for the translation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import OcrLine, TranslationZone


@dataclass(slots=True)
class ZoneRuntime:
    """All transient state owned by one stable translation-area ID."""

    zone: TranslationZone
    next_scan_at: float
    enabled: bool = True
    reference_frame: object | None = None
    last_ocr_at: float = float("-inf")
    frame_sequence: int = 0
    text_revision: int = 0
    last_text_key: tuple[str, ...] | None = None
    last_layout_key: tuple[tuple[str, tuple[int, ...]], ...] | None = None
    last_payload: object | None = None
    latest_lines: list[OcrLine] = field(default_factory=list)
    holding: bool = False
    display_origin: str = ""

    @property
    def zone_id(self) -> str:
        return self.zone.zone_id

    def update_zone(self, zone: TranslationZone) -> None:
        self.zone = zone
        self.enabled = zone.enabled

    def reset(self, now: float) -> None:
        self.reference_frame = None
        self.last_ocr_at = float("-inf")
        self.last_text_key = None
        self.last_layout_key = None
        self.last_payload = None
        self.latest_lines = []
        self.holding = False
        self.display_origin = ""
        self.text_revision += 1
        self.next_scan_at = now


def reconcile_zone_runtimes(
    runtimes: dict[str, ZoneRuntime],
    zones: list[TranslationZone],
    now: float,
) -> tuple[set[str], set[str]]:
    """Update matching state, create new state, and remove vanished areas."""

    incoming = {zone.zone_id: zone for zone in zones}
    removed = set(runtimes) - set(incoming)
    added = set(incoming) - set(runtimes)
    for zone_id in removed:
        del runtimes[zone_id]
    for zone_id, zone in incoming.items():
        runtime = runtimes.get(zone_id)
        if runtime is None:
            runtimes[zone_id] = ZoneRuntime(zone, now, zone.enabled)
        else:
            runtime.update_zone(zone)
    return added, removed
