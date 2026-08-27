from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class CaptureRegion:
    """A region in both Qt display coordinates and monitor-local capture pixels."""

    display_x: int
    display_y: int
    display_width: int
    display_height: int
    capture_left: int
    capture_top: int
    capture_right: int
    capture_bottom: int
    monitor_index: int = 0

    @property
    def capture_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.capture_left,
            self.capture_top,
            self.capture_right,
            self.capture_bottom,
        )

    @property
    def width(self) -> int:
        return self.capture_right - self.capture_left

    @property
    def height(self) -> int:
        return self.capture_bottom - self.capture_top

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> CaptureRegion | None:
        if not value:
            return None
        try:
            region = cls(**{key: int(value[key]) for key in cls.__dataclass_fields__})
        except (KeyError, TypeError, ValueError):
            return None
        if region.width < 20 or region.height < 20:
            return None
        return region


@dataclass(frozen=True, slots=True)
class OcrLine:
    box: tuple[int, int, int, int]
    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class OverlayLine:
    box: tuple[int, int, int, int]
    text: str
    role: str = "text"


@dataclass(frozen=True, slots=True)
class TranslationZone:
    region: CaptureRegion
    mode: str = "auto"
    name: str = "Translation area"
    enabled: bool = True
    fixed: bool = True
    zone_id: str = ""

    def __post_init__(self) -> None:
        if not self.zone_id.strip():
            object.__setattr__(self, "zone_id", uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region": self.region.to_dict(),
            "mode": self.mode,
            "name": self.name,
            "enabled": self.enabled,
            "fixed": self.fixed,
            "zone_id": self.zone_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> TranslationZone | None:
        if not value:
            return None
        region = CaptureRegion.from_dict(value.get("region"))
        if region is None:
            return None
        mode = str(value.get("mode", "auto"))
        if mode not in {"auto", "dialogue", "ui", "paragraph", "quest"}:
            mode = "auto"
        enabled_value = value.get("enabled", True)
        enabled = enabled_value if isinstance(enabled_value, bool) else True
        fixed_value = value.get("fixed", True)
        fixed = fixed_value if isinstance(fixed_value, bool) else True
        return cls(
            region,
            mode,
            str(value.get("name", "Translation area")),
            enabled,
            fixed,
            str(value.get("zone_id", "")).strip(),
        )
