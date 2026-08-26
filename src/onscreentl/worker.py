from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from .capture import ScreenCapture, frame_difference
from .config import AppConfig
from .game_detection import detect_foreground_game_profile
from .glossaries import GLOSSARY_PROFILES
from .models import OcrLine, OverlayLine, TranslationZone
from .ocr import PaddleOcrEngine
from .pipeline.filters import (
    complete_owned_lines,
    without_blue_name_lines,
    without_dialogue_hud_lines,
    without_sparse_paragraph_labels,
)
from .pipeline.frames import LatestFrameBuffer, PendingFrame
from .pipeline.grouping import (
    _group_box,
    _group_source,
    _normalize_text,
    _translation_group_role,
    _translation_groups,
    group_ocr_lines,
)
from .pipeline.keys import (
    frame_needs_ocr,
    ocr_layout_key,
    ocr_layout_matches,
    ocr_text_key,
)
from .pipeline.settling import TextSettler
from .pipeline.scheduling import (
    translation_parallelism,
    zone_safety_refresh_seconds,
    zone_scan_interval_seconds,
    zone_work_priority,
)
from .translation import TranslationError, Translator


@dataclass(slots=True)
class _TranslationPayload:
    overlay: list[OverlayLine]
    source: str
    english: str
    by_text: dict[str, str]


def _log_grouping(
    zone: TranslationZone,
    lines: list[OcrLine],
    grouping_distance: int,
) -> None:
    """Record what OCR read and which lines ended up translated together.

    A sentence broken across cards is almost always a grouping decision, and
    the decision depends on box geometry that a screenshot cannot show.
    """

    if not logging.getLogger().isEnabledFor(logging.INFO):
        return
    groups = group_ocr_lines(lines, zone.mode, grouping_distance)
    logging.info(
        "grouping: %s mode=%s %d line(s) -> %d block(s)",
        zone.name,
        zone.mode,
        len(lines),
        len(groups),
    )
    for number, group in enumerate(groups, start=1):
        for line in group:
            left, top, right, bottom = line.box
            logging.info(
                "  block %d  box=(%d,%d %dx%d)  %s",
                number,
                left,
                top,
                right - left,
                bottom - top,
                line.text,
            )


class TranslationWorker(QThread):
    status = Signal(str)
    translated = Signal(int, object, str, str)
    glossary_profile_changed = Signal(str)
    failed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._stop_event = threading.Event()
        self._scan_event = threading.Event()
        self._zone_state_lock = threading.Lock()
        self._glossary_profile_selection = (
            config.glossary_profile
            if config.glossary_profile in GLOSSARY_PROFILES
            else "general"
        )
        self._enabled_zones = [zone.enabled for zone in config.zones]
        self._zone_reset_requests: set[int] = set()
        self._pending_zones: list[TranslationZone] | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def scan_now(self) -> None:
        self._scan_event.set()

    def set_zones(self, zones: list[TranslationZone]) -> None:
        """Replace live zones without reloading OCR or the translator."""

        with self._zone_state_lock:
            self._pending_zones = list(zones)
            self._enabled_zones = [zone.enabled for zone in zones]
            self._zone_reset_requests = set()
        self.scan_now()

    def set_zone_enabled(self, zone_index: int, enabled: bool) -> None:
        with self._zone_state_lock:
            if 0 <= zone_index < len(self._enabled_zones):
                self._enabled_zones[zone_index] = bool(enabled)
                self._zone_reset_requests.add(zone_index)
        if enabled:
            self.scan_now()

    def refresh_translation(self, zone_index: int | None = None) -> None:
        """Forget retained payloads so a live cache/glossary edit is re-read."""

        with self._zone_state_lock:
            if zone_index is None:
                self._zone_reset_requests.update(range(len(self._enabled_zones)))
            elif 0 <= zone_index < len(self._enabled_zones):
                self._zone_reset_requests.add(zone_index)
        self.scan_now()

    def set_glossary_profile(self, profile: str) -> None:
        profile = profile if profile in GLOSSARY_PROFILES else "general"
        with self._zone_state_lock:
            self._glossary_profile_selection = profile
            self._zone_reset_requests.update(range(len(self._enabled_zones)))
        self.scan_now()

    def _selected_glossary_profile(self) -> str:
        with self._zone_state_lock:
            return self._glossary_profile_selection

    def _zone_enabled(self, zone_index: int) -> bool:
        with self._zone_state_lock:
            return (
                0 <= zone_index < len(self._enabled_zones)
                and self._enabled_zones[zone_index]
            )

    def _take_zone_reset_requests(self) -> set[int]:
        with self._zone_state_lock:
            requests = self._zone_reset_requests
            self._zone_reset_requests = set()
        return requests

    def _take_zone_update(self) -> list[TranslationZone] | None:
        with self._zone_state_lock:
            zones = self._pending_zones
            self._pending_zones = None
        return zones


    def run(self) -> None:
        if not self.config.zones:
            self.failed.emit("Add at least one translation area first.")
            return

        captures: dict[int, ScreenCapture] = {}
        translator: Translator | None = None
        ocr_executor: ThreadPoolExecutor | None = None
        translation_executor: ThreadPoolExecutor | None = None
        try:
            self.status.emit("Loading OCR model (the first run downloads it)...")
            ocr_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="onscreentl-ocr",
            )
            ocr = ocr_executor.submit(
                PaddleOcrEngine,
                self.config.source_language,
                self.config.min_confidence,
                self.config.ocr_profile,
            ).result()
            translator = Translator(
                provider=self.config.translator,
                source_language=self.config.source_language,
                target_language=self.config.target_language,
                deepl_api_key=self.config.deepl_api_key,
                glossary_profile=(
                    "general"
                    if self.config.glossary_profile == "auto"
                    else self.config.glossary_profile
                ),
            )
            translation_executor = ThreadPoolExecutor(
                max_workers=translation_parallelism(self.config.translator),
                thread_name_prefix="onscreentl-translate",
            )
            while not self._stop_event.is_set():
                for monitor_index in {
                    zone.region.monitor_index for zone in self.config.zones
                }:
                    if monitor_index not in captures:
                        captures[monitor_index] = ScreenCapture(monitor_index)
                self.status.emit(
                    f"Watching {len(self.config.zones)} translation area(s)"
                )
                zones_changed = self._run_pipeline(
                    captures,
                    ocr,
                    translator,
                    ocr_executor,
                    translation_executor,
                )
                if not zones_changed:
                    break
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self._stop_event.set()
            for capture in captures.values():
                capture.close()
            if ocr_executor is not None:
                ocr_executor.shutdown(wait=True, cancel_futures=True)
            if translation_executor is not None:
                translation_executor.shutdown(wait=True, cancel_futures=True)
            if translator is not None:
                translator.close()
            self.status.emit("Stopped")

    def _run_pipeline(
        self,
        captures: dict[int, ScreenCapture],
        ocr: PaddleOcrEngine,
        translator: Translator,
        ocr_executor: ThreadPoolExecutor,
        translation_executor: ThreadPoolExecutor,
    ) -> bool:
        zone_count = len(self.config.zones)
        now = time.monotonic()
        next_scan_at = [now] * zone_count
        reference_frames: list[object | None] = [None] * zone_count
        last_ocr_at = [float("-inf")] * zone_count
        frame_sequences = [0] * zone_count
        text_revisions = [0] * zone_count
        last_text_keys: list[tuple[str, ...] | None] = [None] * zone_count
        last_layout_keys: list[tuple[tuple[str, tuple[int, ...]], ...] | None] = [
            None
        ] * zone_count
        last_payloads: list[_TranslationPayload | None] = [None] * zone_count
        latest_lines: list[list[OcrLine]] = [[] for _ in range(zone_count)]

        pending_frames = LatestFrameBuffer()
        settler = TextSettler()
        holding = [False] * zone_count
        ocr_future: Future[list[OcrLine]] | None = None
        ocr_job: PendingFrame | None = None
        pending_translations: dict[int, tuple[int, list[OcrLine]]] = {}
        active_translations: dict[
            int, tuple[int, Future[_TranslationPayload]]
        ] = {}
        next_ocr_submit_at = now
        next_game_detection_at = now
        announced_glossary_profile = ""
        ocr_cooldown = {
            "fast": 0.08,
            "balanced": 0.12,
            "accurate": 0.18,
        }.get(self.config.ocr_profile, 0.10)

        while not self._stop_event.is_set():
            updated_zones = self._take_zone_update()
            if updated_zones is not None:
                self.config.zones = updated_zones
                return True
            now = time.monotonic()
            selected_profile = self._selected_glossary_profile()
            current_profile = getattr(translator, "glossary_profile", "general")
            desired_profile = current_profile
            if selected_profile == "auto":
                if now >= next_game_detection_at:
                    desired_profile = detect_foreground_game_profile()
                    next_game_detection_at = now + 1.0
            else:
                desired_profile = selected_profile
            if desired_profile != current_profile:
                profile_setter = getattr(translator, "set_glossary_profile", None)
                if callable(profile_setter):
                    profile_setter(desired_profile)
                    with self._zone_state_lock:
                        self._zone_reset_requests.update(range(zone_count))
            if desired_profile != announced_glossary_profile:
                announced_glossary_profile = desired_profile
                self.glossary_profile_changed.emit(desired_profile)

            force = self._scan_event.is_set()
            self._scan_event.clear()

            for zone_index in self._take_zone_reset_requests():
                if not (0 <= zone_index < zone_count):
                    continue
                pending_frames.discard(zone_index)
                pending_translations.pop(zone_index, None)
                settler.reset(zone_index)
                reference_frames[zone_index] = None
                last_ocr_at[zone_index] = float("-inf")
                last_text_keys[zone_index] = None
                last_layout_keys[zone_index] = None
                last_payloads[zone_index] = None
                latest_lines[zone_index] = []
                text_revisions[zone_index] += 1
                next_scan_at[zone_index] = now


            for zone_index, zone in enumerate(self.config.zones):
                if not self._zone_enabled(zone_index):
                    pending_frames.discard(zone_index)
                    pending_translations.pop(zone_index, None)
                    continue
                if not force and now < next_scan_at[zone_index]:
                    continue

                next_scan_at[zone_index] = now + zone_scan_interval_seconds(
                    self.config, zone
                )
                capture = captures[zone.region.monitor_index]
                frame = capture.grab(zone.region.capture_tuple)
                if frame is None:
                    continue
                difference = frame_difference(
                    reference_frames[zone_index], frame  # type: ignore[arg-type]
                )
                safety_refresh = zone_safety_refresh_seconds(self.config, zone)
                if force or frame_needs_ocr(
                    difference,
                    self.config.change_threshold,
                    now,
                    last_ocr_at[zone_index],
                    safety_refresh,
                ):
                    # Keep the last submitted image as the comparison baseline.
                    # This lets small fade animations accumulate instead of being
                    # forgotten one capture interval at a time.
                    reference_frames[zone_index] = frame.copy()
                    last_ocr_at[zone_index] = now
                    frame_sequences[zone_index] += 1
                    pending_frames.put(
                        PendingFrame(
                            zone_index,
                            frame_sequences[zone_index],
                            now,
                            frame,
                            zone_work_priority(zone),
                        )
                    )


            if ocr_future is not None and ocr_future.done():
                if ocr_job is None:
                    raise RuntimeError("OCR job metadata was lost.")
                zone_index = ocr_job.zone_index
                frame_shape = getattr(ocr_job.frame, "shape", ())
                lines = ocr_future.result()
                if self.config.ignore_blue_names:
                    lines = without_blue_name_lines(ocr_job.frame, lines)
                ocr_future = None
                ocr_job = None
                next_ocr_submit_at = time.monotonic() + ocr_cooldown
                if self._zone_enabled(zone_index):
                    zone = self.config.zones[zone_index]
                    if zone.mode == "dialogue":
                        lines = without_dialogue_hud_lines(lines)
                    if len(frame_shape) >= 2:
                        enabled = [
                            self._zone_enabled(index) for index in range(zone_count)
                        ]
                        lines = complete_owned_lines(
                            self.config.zones,
                            zone_index,
                            lines,
                            int(frame_shape[1]),
                            int(frame_shape[0]),
                            enabled,
                        )
                        if zone.mode == "paragraph":
                            lines = without_sparse_paragraph_labels(
                                lines,
                                int(frame_shape[1]),
                                int(frame_shape[0]),
                            )

                    text_key = ocr_text_key(
                        zone, lines, self.config.grouping_distance
                    )
                    layout_key = ocr_layout_key(lines)
                    latest_lines[zone_index] = lines

                    if text_key == last_text_keys[zone_index]:
                        if (
                            not ocr_layout_matches(
                                last_layout_keys[zone_index], layout_key
                            )
                            and last_payloads[zone_index] is not None
                        ):
                            payload = self._reuse_translation(
                                zone, lines, last_payloads[zone_index]
                            )
                            last_payloads[zone_index] = payload
                            last_layout_keys[zone_index] = layout_key
                            self._emit_payload(zone_index, payload)
                        self.status.emit(f"Watching — text unchanged in {zone.name}")
                    elif (
                        self.config.wait_for_text_settle
                        and not settler.observe(zone_index, text_key, now)
                    ):
                        # The line is still being typed onto the screen. Keep
                        # the previous translation visible and wait for the
                        # text to stop growing, instead of paying for a
                        # translation of every fragment along the way.
                        if not holding[zone_index]:
                            holding[zone_index] = True
                            logging.info(
                                "settle: %s is revealing text, holding", zone.name
                            )
                        self.status.emit(
                            f"Watching — {zone.name} is still revealing text"
                        )
                    else:
                        text_revisions[zone_index] += 1
                        revision = text_revisions[zone_index]
                        last_text_keys[zone_index] = text_key
                        last_layout_keys[zone_index] = layout_key
                        # The previous translation can remain visible until the
                        # new one is ready, but it must never be reused for the
                        # new source text while that translation is in flight.
                        last_payloads[zone_index] = None
                        if not lines:
                            pending_translations.pop(zone_index, None)
                            self.translated.emit(zone_index, [], "", "")
                            self.status.emit(f"Watching — no text found in {zone.name}")
                        else:
                            # Replaces an older waiting OCR result for the same zone.
                            holding[zone_index] = False
                            logging.info(
                                "translate: queued %d line(s) in %s",
                                len(lines),
                                zone.name,
                            )
                            _log_grouping(zone, lines, self.config.grouping_distance)
                            pending_translations[zone_index] = (revision, lines)

            for zone_index, (revision, future) in list(active_translations.items()):
                if not future.done():
                    continue
                del active_translations[zone_index]
                try:
                    payload = future.result()
                except TranslationError as exc:
                    if revision == text_revisions[zone_index]:
                        last_text_keys[zone_index] = None
                        self.failed.emit(str(exc))
                    continue
                if (
                    revision != text_revisions[zone_index]
                    or not self._zone_enabled(zone_index)
                ):
                    continue
                payload = self._reuse_translation(
                    self.config.zones[zone_index],
                    latest_lines[zone_index],
                    payload,
                )
                last_payloads[zone_index] = payload
                last_layout_keys[zone_index] = ocr_layout_key(latest_lines[zone_index])
                self._emit_payload(zone_index, payload)
                self.status.emit(
                    f"Watching — translated {len(latest_lines[zone_index])} "
                    f"line(s) in {self.config.zones[zone_index].name}"
                )

            max_active_translations = translation_parallelism(
                getattr(translator, "provider", "google")
            )
            reserve_dialogue_slot = max_active_translations > 1 and any(
                self._zone_enabled(index) and zone.mode not in {"ui", "quest"}
                for index, zone in enumerate(self.config.zones)
            )
            active_ui_jobs = sum(
                self.config.zones[index].mode in {"ui", "quest"}
                for index in active_translations
            )
            candidates = sorted(
                tuple(pending_translations),
                key=lambda index: zone_work_priority(self.config.zones[index]),
            )
            for zone_index in candidates:
                if len(active_translations) >= max_active_translations:
                    break
                if zone_index in active_translations:
                    continue
                revision, lines = pending_translations[zone_index]
                zone = self.config.zones[zone_index]
                if (
                    reserve_dialogue_slot
                    and zone.mode in {"ui", "quest"}
                    and active_ui_jobs >= max_active_translations - 1
                ):
                    continue
                del pending_translations[zone_index]
                if (
                    revision != text_revisions[zone_index]
                    or not self._zone_enabled(zone_index)
                ):
                    continue
                active_translations[zone_index] = (
                    revision,
                    translation_executor.submit(
                        self._translate_lines, zone, lines, translator
                    ),
                )
                if zone.mode in {"ui", "quest"}:
                    active_ui_jobs += 1

            if ocr_future is None and time.monotonic() >= next_ocr_submit_at:
                while True:
                    pending = pending_frames.pop_oldest()
                    if pending is None or self._zone_enabled(pending.zone_index):
                        break
                if pending is not None:
                    ocr_job = pending
                    zone = self.config.zones[pending.zone_index]
                    self.status.emit(f"Reading changed text in {zone.name}...")
                    ocr_future = ocr_executor.submit(ocr.recognize, pending.frame)  # type: ignore[arg-type]

            enabled_due_times = [
                next_scan_at[index]
                for index in range(zone_count)
                if self._zone_enabled(index)
            ]
            until_next_scan = (
                max(0.0, min(enabled_due_times) - time.monotonic())
                if enabled_due_times
                else 0.05
            )
            self._stop_event.wait(max(0.005, min(0.05, until_next_scan)))
        return False

    def _translate_lines(
        self,
        zone: TranslationZone,
        lines: list[OcrLine],
        translator: Translator,
    ) -> _TranslationPayload:
        groups = group_ocr_lines(
            lines,
            zone.mode,
            self.config.grouping_distance,
        )
        translation_groups = _translation_groups(groups, zone.mode)
        group_sources = list(dict.fromkeys(
            _group_source(group, zone.mode) for group in translation_groups
        ))
        combined_source = "\n".join(
            _group_source(group, zone.mode) for group in translation_groups
        )
        correction_lookup = getattr(translator, "correction_for", lambda _text: None)
        combined_correction = (
            correction_lookup(combined_source) if len(translation_groups) > 1 else None
        )
        if combined_correction is not None:
            return _TranslationPayload(
                [OverlayLine(_group_box([line for group in translation_groups for line in group]), combined_correction)],
                combined_source,
                combined_correction,
                {_normalize_text(combined_source): combined_correction},
            )
        translate_many = getattr(translator, "translate_many", None)
        if callable(translate_many):
            translations = dict(zip(group_sources, translate_many(group_sources)))
        else:
            translations = {
                source: translator.translate(source) for source in group_sources
            }
        overlay: list[OverlayLine] = []
        english_lines: list[str] = []
        by_text: dict[str, str] = {}
        for source_text, english in translations.items():
            by_text[_normalize_text(source_text)] = english
        for index, group in enumerate(translation_groups):
            english = by_text.get(_normalize_text(_group_source(group, zone.mode)), "")
            if english:
                role = _translation_group_role(
                    group, translation_groups[index + 1:], zone.mode
                )
                overlay.append(OverlayLine(_group_box(group), english, role))
                english_lines.append(english)
        return _TranslationPayload(
            overlay,
            "\n".join(_group_source(group, zone.mode) for group in translation_groups),
            "\n".join(english_lines),
            by_text,
        )

    def _reuse_translation(
        self,
        zone: TranslationZone,
        lines: list[OcrLine],
        payload: _TranslationPayload,
    ) -> _TranslationPayload:
        if not lines:
            return _TranslationPayload([], "", "", payload.by_text)
        groups = group_ocr_lines(
            lines,
            zone.mode,
            self.config.grouping_distance,
        )
        translation_groups = _translation_groups(groups, zone.mode)
        combined_source = "\n".join(
            _group_source(group, zone.mode) for group in translation_groups
        )
        combined_translation = payload.by_text.get(_normalize_text(combined_source))
        if len(translation_groups) > 1 and combined_translation:
            return _TranslationPayload(
                [OverlayLine(_group_box([line for group in translation_groups for line in group]), combined_translation)],
                combined_source,
                combined_translation,
                payload.by_text,
            )
        overlay: list[OverlayLine] = []
        english_lines: list[str] = []
        for index, group in enumerate(translation_groups):
            english = payload.by_text.get(_normalize_text(_group_source(group, zone.mode)), "")
            if english:
                role = _translation_group_role(
                    group, translation_groups[index + 1:], zone.mode
                )
                overlay.append(OverlayLine(_group_box(group), english, role))
                english_lines.append(english)
        return _TranslationPayload(
            overlay,
            "\n".join(_group_source(group, zone.mode) for group in translation_groups),
            "\n".join(english_lines),
            payload.by_text,
        )

    def _emit_payload(self, zone_index: int, payload: _TranslationPayload) -> None:
        self.translated.emit(
            zone_index,
            payload.overlay,
            payload.source,
            payload.english,
        )
