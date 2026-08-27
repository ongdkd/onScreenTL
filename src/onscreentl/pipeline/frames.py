"""Frame hand-off between capture and OCR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PendingFrame:
    zone_id: str
    sequence: int
    captured_at: float
    frame: object
    priority: int = 1


class LatestFrameBuffer:
    """Keep the newest frame per zone, with dialogue work ahead of UI work."""

    def __init__(self) -> None:
        self._frames: dict[str, PendingFrame] = {}

    def put(self, pending: PendingFrame) -> None:
        self._frames[pending.zone_id] = pending

    def pop_oldest(self) -> PendingFrame | None:
        if not self._frames:
            return None
        zone_id = min(
            self._frames,
            key=lambda index: (
                self._frames[index].priority,
                self._frames[index].captured_at,
            ),
        )
        return self._frames.pop(zone_id)

    def discard(self, zone_id: str) -> None:
        self._frames.pop(zone_id, None)

    def __len__(self) -> int:
        return len(self._frames)
