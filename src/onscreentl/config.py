from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import CaptureRegion, TranslationZone


OCR_PROFILES = {"fast", "balanced", "accurate"}
VOICE_MODELS = {"tiny", "base", "small"}
DIALOGUE_SOURCES = {"windows", "whisper", "ocr"}


def app_data_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return base / "OnScreenTL"


@dataclass(slots=True)
class AppConfig:
    source_language: str = "japan"
    target_language: str = "en"
    glossary_profile: str = "general"
    display_mode: str = "auto"
    ocr_profile: str = "fast"
    overlay_scale: float = 0.65
    overlay_enabled: bool = True
    overlay_background_opacity: int = 28
    overlay_capture_visible: bool = False
    translator: str = "google"
    deepl_api_key: str = ""
    roboflow_api_key: str = ""
    roboflow_model: str = "lord-of-mysteries-ui-detector/4"
    automatic_ui_detection_enabled: bool = False
    automatic_ui_detection_interval_seconds: int = 20
    scan_interval_ms: int = 350
    ui_scan_interval_ms: int = 700
    grouping_distance: int = 50
    ignore_blue_names: bool = False
    wait_for_text_settle: bool = False
    dialogue_source: str = "whisper"
    voice_model: str = "base"
    voice_caption_hold_seconds: float = 5.0
    change_threshold: float = 3.5
    min_confidence: float = 0.55
    zones: list[TranslationZone] = field(default_factory=list)
    active_preset: str = "Default"
    area_presets: dict[str, list[TranslationZone]] = field(default_factory=dict)
    preset_ocr_profiles: dict[str, str] = field(default_factory=dict)
    auto_game_enabled: bool = False
    auto_game_executable: str = ""
    auto_game_title: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        config_path = path or app_data_dir() / "config.json"
        try:
            data: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return cls()

        config = cls()
        config.source_language = str(data.get("source_language", config.source_language))
        config.target_language = str(data.get("target_language", config.target_language))
        if config.target_language not in {"en", "th"}:
            config.target_language = "en"
        config.glossary_profile = str(
            data.get("glossary_profile", config.glossary_profile)
        )
        if config.glossary_profile not in {"auto", "general", "lotm"}:
            config.glossary_profile = "general"
        config.display_mode = str(data.get("display_mode", config.display_mode))
        if config.display_mode not in {
            "auto", "dialogue", "ui", "paragraph", "quest"
        }:
            config.display_mode = "auto"
        config.ocr_profile = str(data.get("ocr_profile", config.ocr_profile))
        if config.ocr_profile not in OCR_PROFILES:
            config.ocr_profile = "fast"
        config.overlay_scale = _bounded_float(data.get("overlay_scale"), 0.45, 1.2, 0.65)
        config.overlay_enabled = _bounded_bool(data.get("overlay_enabled"), True)
        config.overlay_background_opacity = _bounded_int(
            data.get("overlay_background_opacity"), 0, 80, 28
        )
        config.overlay_capture_visible = _bounded_bool(
            data.get("overlay_capture_visible"), False
        )
        config.translator = str(data.get("translator", config.translator))
        config.deepl_api_key = str(data.get("deepl_api_key", ""))
        config.roboflow_api_key = str(data.get("roboflow_api_key", ""))
        config.roboflow_model = (
            str(data.get("roboflow_model", config.roboflow_model)).strip()
            or config.roboflow_model
        )
        config.scan_interval_ms = _bounded_int(data.get("scan_interval_ms"), 150, 5000, 350)
        if "ocr_profile" not in data and config.scan_interval_ms == 700:
            # Migrate the original MVP default to the lower-latency setting.
            config.scan_interval_ms = 350
        config.ui_scan_interval_ms = _bounded_int(
            data.get("ui_scan_interval_ms"),
            150,
            5000,
            max(600, min(5000, config.scan_interval_ms * 2)),
        )
        config.grouping_distance = _bounded_int(
            data.get("grouping_distance"), 0, 100, 50
        )
        config.ignore_blue_names = _bounded_bool(
            data.get("ignore_blue_names"), False
        )
        config.automatic_ui_detection_enabled = _bounded_bool(
            data.get("automatic_ui_detection_enabled"), False
        )
        config.automatic_ui_detection_interval_seconds = _bounded_int(
            data.get("automatic_ui_detection_interval_seconds"), 10, 300, 20
        )
        config.wait_for_text_settle = _bounded_bool(
            data.get("wait_for_text_settle"), False
        )
        # One-save migration: old configs may only contain the boolean flag.
        # It is deliberately not part of AppConfig, so save() removes it after
        # dialogue_source has been written once.
        legacy_voice_enabled = _bounded_bool(data.get("voice_dialogue_enabled"), True)
        requested_dialogue_source = str(data.get("dialogue_source", ""))
        config.dialogue_source = (
            requested_dialogue_source
            if requested_dialogue_source in DIALOGUE_SOURCES
            else ("whisper" if legacy_voice_enabled else "ocr")
        )
        config.voice_model = str(data.get("voice_model", config.voice_model))
        if config.voice_model not in VOICE_MODELS:
            config.voice_model = "base"
        config.voice_caption_hold_seconds = _bounded_float(
            data.get("voice_caption_hold_seconds"), 2.0, 10.0, 5.0
        )
        config.change_threshold = _bounded_float(data.get("change_threshold"), 0.1, 50.0, 3.5)
        config.min_confidence = _bounded_float(data.get("min_confidence"), 0.0, 1.0, 0.55)
        config.auto_game_enabled = _bounded_bool(data.get("auto_game_enabled"), False)
        config.auto_game_executable = str(data.get("auto_game_executable", ""))
        config.auto_game_title = str(data.get("auto_game_title", ""))
        zones = [TranslationZone.from_dict(item) for item in data.get("zones", [])]
        config.zones = [zone for zone in zones if zone is not None]
        if not config.zones:
            # Migrate the original single-area configuration automatically.
            old_region = CaptureRegion.from_dict(data.get("region"))
            if old_region is not None:
                config.zones = [TranslationZone(old_region, config.display_mode, "Area 1")]
        raw_presets = data.get("area_presets", {})
        if isinstance(raw_presets, dict):
            for raw_name, raw_zones in raw_presets.items():
                name = str(raw_name).strip()
                if not name or not isinstance(raw_zones, list):
                    continue
                parsed = [TranslationZone.from_dict(item) for item in raw_zones]
                config.area_presets[name] = [zone for zone in parsed if zone is not None]
        raw_preset_profiles = data.get("preset_ocr_profiles", {})
        if isinstance(raw_preset_profiles, dict):
            config.preset_ocr_profiles = {
                str(name): str(profile)
                for name, profile in raw_preset_profiles.items()
                if str(name).strip() and str(profile) in OCR_PROFILES
            }
        requested_preset = str(data.get("active_preset", "Default")).strip() or "Default"
        if config.area_presets:
            config.active_preset = (
                requested_preset
                if requested_preset in config.area_presets
                else next(iter(config.area_presets))
            )
            config.zones = list(config.area_presets[config.active_preset])
        else:
            config.active_preset = requested_preset
            config.area_presets = {config.active_preset: list(config.zones)}
        config._ensure_preset_profiles()
        config.ocr_profile = config.preset_ocr_profiles[config.active_preset]
        return config

    def save(self, path: Path | None = None) -> None:
        self._sync_active_preset()
        config_path = path or app_data_dir() / "config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        # Learned live areas are temporary observations, not part of a preset.
        # Persist only the user's fixed areas so an old detection cannot return
        # on the next launch before Roboflow has inspected the current screen.
        data["zones"] = [zone.to_dict() for zone in self.zones if zone.fixed]
        data["area_presets"] = {
            name: [zone.to_dict() for zone in zones if zone.fixed]
            for name, zones in self.area_presets.items()
        }
        config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def preset_names(self) -> list[str]:
        self._ensure_preset_profiles()
        return list(self.area_presets)

    def switch_preset(self, name: str) -> bool:
        self._ensure_preset_profiles()
        if name not in self.area_presets or name == self.active_preset:
            return name == self.active_preset
        self._sync_active_preset()
        self.active_preset = name
        self.zones = list(self.area_presets[name])
        self.ocr_profile = self.preset_ocr_profiles[name]
        return True

    def create_preset(self, name: str) -> bool:
        name = name.strip()
        self._ensure_preset_profiles()
        if not name or name in self.area_presets:
            return False
        self._sync_active_preset()
        self.area_presets[name] = []
        self.preset_ocr_profiles[name] = self.ocr_profile
        self.active_preset = name
        self.zones = []
        return True

    def rename_active_preset(self, name: str) -> bool:
        name = name.strip()
        self._ensure_preset_profiles()
        if not name or (name in self.area_presets and name != self.active_preset):
            return False
        old_name = self.active_preset
        if name == old_name:
            return True
        self._sync_active_preset()
        renamed: dict[str, list[TranslationZone]] = {}
        for preset_name, zones in self.area_presets.items():
            renamed[name if preset_name == old_name else preset_name] = zones
        self.area_presets = renamed
        profiles: dict[str, str] = {}
        for preset_name, profile in self.preset_ocr_profiles.items():
            profiles[name if preset_name == old_name else preset_name] = profile
        self.preset_ocr_profiles = profiles
        self.active_preset = name
        return True

    def delete_active_preset(self) -> bool:
        self._ensure_preset_profiles()
        if len(self.area_presets) <= 1:
            return False
        del self.area_presets[self.active_preset]
        self.preset_ocr_profiles.pop(self.active_preset, None)
        self.active_preset = next(iter(self.area_presets))
        self.zones = list(self.area_presets[self.active_preset])
        self.ocr_profile = self.preset_ocr_profiles[self.active_preset]
        return True

    def _ensure_presets(self) -> None:
        if not self.area_presets:
            name = self.active_preset.strip() or "Default"
            self.active_preset = name
            self.area_presets = {name: list(self.zones)}
        elif self.active_preset not in self.area_presets:
            self.active_preset = next(iter(self.area_presets))
            self.zones = list(self.area_presets[self.active_preset])

    def _ensure_preset_profiles(self) -> None:
        self._ensure_presets()
        fallback = self.ocr_profile if self.ocr_profile in OCR_PROFILES else "fast"
        self.preset_ocr_profiles = {
            name: (
                self.preset_ocr_profiles.get(name, fallback)
                if self.preset_ocr_profiles.get(name, fallback) in OCR_PROFILES
                else fallback
            )
            for name in self.area_presets
        }

    def _sync_active_preset(self) -> None:
        self._ensure_presets()
        self._ensure_preset_profiles()
        self.area_presets[self.active_preset] = [
            zone for zone in self.zones if zone.fixed
        ]
        self.preset_ocr_profiles[self.active_preset] = (
            self.ocr_profile if self.ocr_profile in OCR_PROFILES else "fast"
        )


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
