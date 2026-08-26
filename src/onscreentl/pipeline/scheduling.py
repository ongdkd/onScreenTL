"""How often each zone is scanned, and how much work may run at once."""

from __future__ import annotations

from ..config import AppConfig
from ..models import TranslationZone


def zone_work_priority(zone: TranslationZone) -> int:
    """Process dialogue-like areas before lower-urgency menu/UI areas."""

    return 1 if zone.mode in {"ui", "quest"} else 0


def translation_parallelism(provider: str) -> int:
    """Keep Google serialized while allowing limited DeepL concurrency."""

    return 2 if provider == "deepl" else 1


def zone_scan_interval_seconds(config: AppConfig, zone: TranslationZone) -> float:
    interval_ms = (
        config.ui_scan_interval_ms
        if zone.mode in {"ui", "quest"}
        else config.scan_interval_ms
    )
    return max(0.05, interval_ms / 1000)


def zone_safety_refresh_seconds(config: AppConfig, zone: TranslationZone) -> float:
    """Bound how long an existing overlay can go without OCR confirmation."""

    return min(6.0, max(1.25, zone_scan_interval_seconds(config, zone) * 4))
