from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import CaptureRegion, TranslationZone


def app_data_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return base / "OnScreenTL"


@dataclass(slots=True)
class AppConfig:
    source_language: str = "japan"
    display_mode: str = "dialogue"
    ocr_profile: str = "fast"
    overlay_scale: float = 0.65
    overlay_enabled: bool = True
    overlay_background_opacity: int = 28
    translator: str = "google"
    deepl_api_key: str = ""
    scan_interval_ms: int = 350
    change_threshold: float = 3.5
    min_confidence: float = 0.55
    zones: list[TranslationZone] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        config_path = path or app_data_dir() / "config.json"
        try:
            data: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return cls()

        config = cls()
        config.source_language = str(data.get("source_language", config.source_language))
        config.display_mode = str(data.get("display_mode", config.display_mode))
        config.ocr_profile = str(data.get("ocr_profile", config.ocr_profile))
        if config.ocr_profile not in {"fast", "balanced", "accurate"}:
            config.ocr_profile = "fast"
        config.overlay_scale = _bounded_float(data.get("overlay_scale"), 0.45, 1.2, 0.65)
        config.overlay_enabled = _bounded_bool(data.get("overlay_enabled"), True)
        config.overlay_background_opacity = _bounded_int(
            data.get("overlay_background_opacity"), 0, 80, 28
        )
        config.translator = str(data.get("translator", config.translator))
        config.deepl_api_key = str(data.get("deepl_api_key", ""))
        config.scan_interval_ms = _bounded_int(data.get("scan_interval_ms"), 150, 5000, 350)
        if "ocr_profile" not in data and config.scan_interval_ms == 700:
            # Migrate the original MVP default to the lower-latency setting.
            config.scan_interval_ms = 350
        config.change_threshold = _bounded_float(data.get("change_threshold"), 0.1, 50.0, 3.5)
        config.min_confidence = _bounded_float(data.get("min_confidence"), 0.0, 1.0, 0.55)
        zones = [TranslationZone.from_dict(item) for item in data.get("zones", [])]
        config.zones = [zone for zone in zones if zone is not None]
        if not config.zones:
            # Migrate the original single-area configuration automatically.
            old_region = CaptureRegion.from_dict(data.get("region"))
            if old_region is not None:
                config.zones = [TranslationZone(old_region, config.display_mode, "Area 1")]
        return config

    def save(self, path: Path | None = None) -> None:
        config_path = path or app_data_dir() / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _bounded_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _bounded_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def _bounded_bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default
