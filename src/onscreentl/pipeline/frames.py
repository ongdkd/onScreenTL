"""Frame hand-off between capture and OCR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PendingFrame:
    zone_index: int
    sequence: int
    captured_at: float
    frame: object
    priority: int = 1


class LatestFrameBuffer:
    """Keep the newest frame per zone, with dialogue work ahead of UI work."""

    def __init__(self) -> None:
        self._frames: dict[int, PendingFrame] = {}

    def put(self, pending: PendingFrame) -> None:
        self._frames[pending.zone_index] = pending

    def pop_oldest(self) -> PendingFrame | None:
        if not self._frames:
            return None
        zone_index = min(
            self._frames,
            key=lambda index: (
                self._frames[index].priority,
                self._frames[index].captured_at,
            ),
        )
        return self._frames.pop(zone_index)

    def discard(self, zone_index: int) -> None:
        self._frames.pop(zone_index, None)

    def __len__(self) -> int:
        return len(self._frames)
