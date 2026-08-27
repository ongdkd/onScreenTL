from __future__ import annotations

import logging
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field as dataclass_field

from PySide6.QtCore import QThread, Signal

from .capture import ScreenCapture, frame_difference
from .config import AppConfig
from .dialogue_sources import (
    DialogueSource,
    WhisperDialogueSource,
    WindowsLiveCaptionsSource,
)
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
from .pipeline.dialogue import (
    DialoguePriority,
    preferred_dialogue_zone,
    voice_overlay_box,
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
from .pipeline.runtime import ZoneRuntime, reconcile_zone_runtimes


@dataclass(slots=True)
class _TranslationPayload:
    overlay: list[OverlayLine]
    source: str
    english: str
    by_text: dict[str, str]


@dataclass(slots=True)
class _PipelineState:
    runtimes: dict[str, ZoneRuntime]
    next_ocr_submit_at: float
    next_game_detection_at: float
    dialogue_priority: DialoguePriority
    ocr_cooldown: float
    pending_frames: LatestFrameBuffer = dataclass_field(
        default_factory=LatestFrameBuffer
    )
    settler: TextSettler = dataclass_field(default_factory=TextSettler)
    ocr_future: Future[list[OcrLine]] | None = None
    ocr_job: PendingFrame | None = None
    pending_translations: dict[str, tuple[int, list[OcrLine]]] = dataclass_field(
        default_factory=dict
    )
    active_translations: dict[
        str,
        tuple[int, Future[_TranslationPayload]],
    ] = dataclass_field(default_factory=dict)
    announced_glossary_profile: str = ""
    pending_dialogue: deque[tuple[str, str, str]] = dataclass_field(
        default_factory=lambda: deque(maxlen=3)
    )
    active_dialogue: tuple[str, str, str, Future[str]] | None = None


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
        self._enabled_zones = {zone.zone_id: zone.enabled for zone in config.zones}
        self._zone_reset_requests: set[str] = set()
        self._pending_zones: list[TranslationZone] | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def scan_now(self) -> None:
        self._scan_event.set()

    def set_zones(self, zones: list[TranslationZone]) -> None:
        """Replace live zones without reloading OCR or the translator."""

        with self._zone_state_lock:
            self._pending_zones = list(zones)
            self._enabled_zones = {zone.zone_id: zone.enabled for zone in zones}
        self.scan_now()

    def set_zone_enabled(self, zone_index: int, enabled: bool) -> None:
        with self._zone_state_lock:
            if 0 <= zone_index < len(self.config.zones):
                zone_id = self.config.zones[zone_index].zone_id
                self._enabled_zones[zone_id] = bool(enabled)
                self._zone_reset_requests.add(zone_id)
        if enabled:
            self.scan_now()

    def refresh_translation(self, zone_index: int | None = None) -> None:
        """Forget retained payloads so a live cache/glossary edit is re-read."""

        with self._zone_state_lock:
            if zone_index is None:
                self._zone_reset_requests.update(self._enabled_zones)
            elif 0 <= zone_index < len(self.config.zones):
                self._zone_reset_requests.add(self.config.zones[zone_index].zone_id)
        self.scan_now()

    def set_glossary_profile(self, profile: str) -> None:
        profile = profile if profile in GLOSSARY_PROFILES else "general"
        with self._zone_state_lock:
            self._glossary_profile_selection = profile
            self._zone_reset_requests.update(self._enabled_zones)
        self.scan_now()

    def _selected_glossary_profile(self) -> str:
        with self._zone_state_lock:
            return self._glossary_profile_selection

    def _zone_enabled(self, zone_id: str) -> bool:
        with self._zone_state_lock:
            return self._enabled_zones.get(zone_id, False)

    def _take_zone_reset_requests(self) -> set[str]:
        with self._zone_state_lock:
            requests = self._zone_reset_requests
            self._zone_reset_requests = set()
        return requests

    def _take_zone_update(self) -> list[TranslationZone] | None:
        with self._zone_state_lock:
            zones = self._pending_zones
            self._pending_zones = None
        return zones

    def _zone_index(self, zone_id: str) -> int | None:
        return next(
            (
                index
                for index, zone in enumerate(self.config.zones)
                if zone.zone_id == zone_id
            ),
            None,
        )


    def run(self) -> None:
        if not self.config.zones:
            self.failed.emit("Add at least one translation area first.")
            return

        captures: dict[int, ScreenCapture] = {}
        translator: Translator | None = None
        ocr_executor: ThreadPoolExecutor | None = None
        translation_executor: ThreadPoolExecutor | None = None
        voice_translation_executor: ThreadPoolExecutor | None = None
        dialogue_source: DialogueSource | None = None
        try:
            if self.config.dialogue_source == "whisper":
                dialogue_source = WhisperDialogueSource(
                    self.config.source_language,
                    self.config.voice_model,
                    self.status.emit,
                )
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
            if self.config.dialogue_source == "windows":
                dialogue_source = WindowsLiveCaptionsSource(
                    ocr,
                    ocr_executor,
                    self.status.emit,
                )
            if self.config.dialogue_source in {"windows", "whisper"}:
                voice_translation_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="onscreentl-voice-translate",
                )
            for monitor_index in {
                zone.region.monitor_index for zone in self.config.zones
            }:
                captures[monitor_index] = ScreenCapture(monitor_index)
            self.status.emit(
                f"Watching {len(self.config.zones)} translation area(s)"
            )
            self._run_pipeline(
                captures,
                ocr,
                translator,
                ocr_executor,
                translation_executor,
                dialogue_source,
                voice_translation_executor,
            )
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
            if dialogue_source is not None:
                dialogue_source.stop()
            if voice_translation_executor is not None:
                voice_translation_executor.shutdown(wait=True, cancel_futures=True)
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
        dialogue_source: DialogueSource | None = None,
        voice_translation_executor: ThreadPoolExecutor | None = None,
    ) -> bool:
        now = time.monotonic()
        state = _PipelineState(
            runtimes={
                zone.zone_id: ZoneRuntime(zone, now, zone.enabled)
                for zone in self.config.zones
            },
            next_ocr_submit_at=now,
            next_game_detection_at=now,
            dialogue_priority=DialoguePriority(
                self.config.voice_caption_hold_seconds
            ),
            ocr_cooldown={
                "fast": 0.08,
                "balanced": 0.12,
                "accurate": 0.18,
            }.get(self.config.ocr_profile, 0.10),
        )
        dialogue_source_started = False

        try:
            while not self._stop_event.is_set():
                now = time.monotonic()
                self._apply_zone_updates(state, captures, now)
                self._sync_glossary(state, translator, now)

                has_dialogue_zone = any(
                    runtime.enabled and runtime.zone.mode == "dialogue"
                    for runtime in state.runtimes.values()
                )
                if dialogue_source is not None and has_dialogue_zone:
                    if not dialogue_source_started:
                        dialogue_source.start()
                        dialogue_source_started = True
                elif dialogue_source is not None and dialogue_source_started:
                    dialogue_source.stop()
                    dialogue_source_started = False

                force = self._scan_event.is_set()
                self._scan_event.clear()

                self._process_dialogue(
                    state,
                    dialogue_source if dialogue_source_started else None,
                    translator,
                    voice_translation_executor,
                    now,
                )

                self._reset_requested_zones(state, now)
                self._capture_due_zones(state, captures, now, force)

                self._collect_finished_ocr(state, now)
                self._collect_finished_translations(state, now)
                self._submit_translations(
                    state,
                    translator,
                    translation_executor,
                )
                self._submit_ocr(state, ocr, ocr_executor)

                enabled_due_times = [
                    runtime.next_scan_at
                    for zone_id, runtime in state.runtimes.items()
                    if self._zone_enabled(zone_id)
                ]
                until_next_scan = (
                    max(0.0, min(enabled_due_times) - time.monotonic())
                    if enabled_due_times
                    else 0.05
                )
                self._stop_event.wait(max(0.005, min(0.05, until_next_scan)))
        finally:
            if dialogue_source is not None and dialogue_source_started:
                dialogue_source.stop()
        return False

    def _apply_zone_updates(
        self,
        state: _PipelineState,
        captures: dict[int, ScreenCapture],
        now: float,
    ) -> None:
        updated_zones = self._take_zone_update()
        if updated_zones is None:
            return
        self.config.zones = updated_zones
        _added, removed = reconcile_zone_runtimes(
            state.runtimes,
            updated_zones,
            now,
        )
        for zone_id in removed:
            state.pending_frames.discard(zone_id)
            state.pending_translations.pop(zone_id, None)
            state.active_translations.pop(zone_id, None)
            state.settler.reset(zone_id)
            state.dialogue_priority.reset(zone_id)
        for monitor_index in {
            zone.region.monitor_index for zone in updated_zones
        }:
            if monitor_index not in captures:
                captures[monitor_index] = ScreenCapture(monitor_index)

    def _sync_glossary(
        self,
        state: _PipelineState,
        translator: Translator,
        now: float,
    ) -> None:
        selected = self._selected_glossary_profile()
        current = getattr(translator, "glossary_profile", "general")
        desired = current
        if selected == "auto":
            if now >= state.next_game_detection_at:
                desired = detect_foreground_game_profile()
                state.next_game_detection_at = now + 1.0
        else:
            desired = selected
        if desired != current:
            setter = getattr(translator, "set_glossary_profile", None)
            if callable(setter):
                setter(desired)
                with self._zone_state_lock:
                    self._zone_reset_requests.update(state.runtimes)
        if desired != state.announced_glossary_profile:
            state.announced_glossary_profile = desired
            self.glossary_profile_changed.emit(desired)

    def _process_dialogue(
        self,
        state: _PipelineState,
        source: DialogueSource | None,
        translator: Translator,
        executor: ThreadPoolExecutor | None,
        now: float,
    ) -> None:
        transcript = source.poll(now) if source is not None else None
        if transcript is not None:
            enabled = [
                self._zone_enabled(zone.zone_id) for zone in self.config.zones
            ]
            dialogue_index = preferred_dialogue_zone(self.config.zones, enabled)
            if dialogue_index is not None:
                zone_id = self.config.zones[dialogue_index].zone_id
                state.pending_dialogue.append(
                    (zone_id, transcript.text, transcript.role)
                )
                state.dialogue_priority.note_voice(zone_id, now)
                state.pending_translations.pop(zone_id, None)
                state.runtimes[zone_id].text_revision += 1
                self.status.emit(
                    f"{transcript.label.capitalize()} heard — translating dialogue…"
                )

        self._collect_finished_dialogue(state, now)
        if (
            state.active_dialogue is None
            and state.pending_dialogue
            and executor is not None
        ):
            zone_id, source_text, role = state.pending_dialogue.popleft()
            if self._zone_enabled(zone_id):
                state.active_dialogue = (
                    zone_id,
                    source_text,
                    role,
                    executor.submit(translator.translate, source_text),
                )

        for zone_id, runtime in state.runtimes.items():
            if (
                runtime.display_origin in {"voice", "windows-caption"}
                and state.dialogue_priority.voice_expired(zone_id, now)
            ):
                runtime.display_origin = ""
                state.dialogue_priority.reset(zone_id)
                zone_index = self._zone_index(zone_id)
                if zone_index is not None:
                    self.translated.emit(zone_index, [], "", "")
                runtime.reference_frame = None
                runtime.last_text_key = None
                runtime.next_scan_at = now

    def _collect_finished_dialogue(
        self,
        state: _PipelineState,
        now: float,
    ) -> None:
        active = state.active_dialogue
        if active is None or not active[3].done():
            return
        zone_id, source_text, role, future = active
        state.active_dialogue = None
        try:
            translation = future.result()
        except TranslationError as exc:
            state.dialogue_priority.reset(zone_id)
            runtime = state.runtimes.get(zone_id)
            if runtime is not None:
                runtime.reference_frame = None
                runtime.last_text_key = None
                runtime.next_scan_at = now
            self.failed.emit(str(exc))
            return

        runtime = state.runtimes.get(zone_id)
        zone_index = self._zone_index(zone_id)
        if (
            runtime is None
            or zone_index is None
            or not self._zone_enabled(zone_id)
            or not translation
        ):
            return
        state.dialogue_priority.note_voice(zone_id, now)
        runtime.display_origin = role
        self.translated.emit(
            zone_index,
            [OverlayLine(voice_overlay_box(runtime.zone), translation, role)],
            source_text,
            translation,
        )
        label = "Windows captions" if role == "windows-caption" else "voice"
        self.status.emit(f"Watching — {label} dialogue translated")

    def _reset_requested_zones(
        self,
        state: _PipelineState,
        now: float,
    ) -> None:
        for zone_id in self._take_zone_reset_requests():
            runtime = state.runtimes.get(zone_id)
            if runtime is None:
                continue
            state.pending_frames.discard(zone_id)
            state.pending_translations.pop(zone_id, None)
            state.settler.reset(zone_id)
            state.dialogue_priority.reset(zone_id)
            runtime.reset(now)

    def _capture_due_zones(
        self,
        state: _PipelineState,
        captures: dict[int, ScreenCapture],
        now: float,
        force: bool,
    ) -> None:
        for zone in self.config.zones:
            zone_id = zone.zone_id
            runtime = state.runtimes[zone_id]
            if not self._zone_enabled(zone_id):
                state.pending_frames.discard(zone_id)
                state.pending_translations.pop(zone_id, None)
                continue
            if not force and now < runtime.next_scan_at:
                continue

            runtime.next_scan_at = now + zone_scan_interval_seconds(
                self.config,
                zone,
            )
            frame = captures[zone.region.monitor_index].grab(
                zone.region.capture_tuple
            )
            if frame is None:
                continue
            difference = frame_difference(
                runtime.reference_frame,
                frame,  # type: ignore[arg-type]
            )
            if not (
                force
                or frame_needs_ocr(
                    difference,
                    self.config.change_threshold,
                    now,
                    runtime.last_ocr_at,
                    zone_safety_refresh_seconds(self.config, zone),
                )
            ):
                continue
            runtime.reference_frame = frame.copy()
            runtime.last_ocr_at = now
            runtime.frame_sequence += 1
            state.pending_frames.put(
                PendingFrame(
                    zone_id,
                    runtime.frame_sequence,
                    now,
                    frame,
                    zone_work_priority(zone),
                )
            )

    def _collect_finished_ocr(
        self,
        state: _PipelineState,
        now: float,
    ) -> None:
        if state.ocr_future is None or not state.ocr_future.done():
            return
        if state.ocr_job is None:
            raise RuntimeError("OCR job metadata was lost.")
        job = state.ocr_job
        lines = state.ocr_future.result()
        if self.config.ignore_blue_names:
            lines = without_blue_name_lines(job.frame, lines)
        state.ocr_future = None
        state.ocr_job = None
        state.next_ocr_submit_at = time.monotonic() + state.ocr_cooldown

        runtime = state.runtimes.get(job.zone_id)
        zone_index = self._zone_index(job.zone_id)
        if (
            runtime is None
            or zone_index is None
            or not self._zone_enabled(job.zone_id)
        ):
            return
        zone = runtime.zone
        if zone.mode == "dialogue":
            lines = without_dialogue_hud_lines(lines)
        frame_shape = getattr(job.frame, "shape", ())
        if len(frame_shape) >= 2:
            enabled = [
                self._zone_enabled(candidate.zone_id)
                for candidate in self.config.zones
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
        self._accept_ocr_lines(state, runtime, zone_index, lines, now)

    def _accept_ocr_lines(
        self,
        state: _PipelineState,
        runtime: ZoneRuntime,
        zone_index: int,
        lines: list[OcrLine],
        now: float,
    ) -> None:
        zone = runtime.zone
        zone_id = zone.zone_id
        text_key = ocr_text_key(zone, lines, self.config.grouping_distance)
        layout_key = ocr_layout_key(lines)
        runtime.latest_lines = lines

        if text_key == runtime.last_text_key:
            if (
                not ocr_layout_matches(runtime.last_layout_key, layout_key)
                and isinstance(runtime.last_payload, _TranslationPayload)
            ):
                payload = self._reuse_translation(zone, lines, runtime.last_payload)
                runtime.last_payload = payload
                runtime.last_layout_key = layout_key
                if not (
                    zone.mode == "dialogue"
                    and not state.dialogue_priority.ocr_allowed(zone_id, now)
                ):
                    runtime.display_origin = "ocr"
                    self._emit_payload(zone_id, payload)
            self.status.emit(f"Watching — text unchanged in {zone.name}")
            return

        if (
            self.config.wait_for_text_settle
            and not state.settler.observe(zone_id, text_key, now)
        ):
            if not runtime.holding:
                runtime.holding = True
                logging.info("settle: %s is revealing text, holding", zone.name)
            self.status.emit(f"Watching — {zone.name} is still revealing text")
            return

        runtime.text_revision += 1
        revision = runtime.text_revision
        runtime.last_text_key = text_key
        runtime.last_layout_key = layout_key
        runtime.last_payload = None
        if not lines:
            state.pending_translations.pop(zone_id, None)
            if not (
                zone.mode == "dialogue"
                and not state.dialogue_priority.ocr_allowed(zone_id, now)
            ):
                runtime.display_origin = ""
                self.translated.emit(zone_index, [], "", "")
                self.status.emit(f"Watching — no text found in {zone.name}")
            return

        runtime.holding = False
        if (
            zone.mode == "dialogue"
            and not state.dialogue_priority.ocr_allowed(zone_id, now)
        ):
            state.pending_translations.pop(zone_id, None)
            self.status.emit("Watching — voice is primary for dialogue")
            return
        logging.info("translate: queued %d line(s) in %s", len(lines), zone.name)
        _log_grouping(zone, lines, self.config.grouping_distance)
        state.pending_translations[zone_id] = (revision, lines)

    def _collect_finished_translations(
        self,
        state: _PipelineState,
        now: float,
    ) -> None:
        for zone_id, (revision, future) in list(state.active_translations.items()):
            if not future.done():
                continue
            del state.active_translations[zone_id]
            runtime = state.runtimes.get(zone_id)
            try:
                payload = future.result()
            except TranslationError as exc:
                if runtime is not None and revision == runtime.text_revision:
                    runtime.last_text_key = None
                    self.failed.emit(str(exc))
                continue
            if (
                runtime is None
                or revision != runtime.text_revision
                or not self._zone_enabled(zone_id)
            ):
                continue
            zone = runtime.zone
            if (
                zone.mode == "dialogue"
                and not state.dialogue_priority.ocr_allowed(zone_id, now)
            ):
                continue
            payload = self._reuse_translation(zone, runtime.latest_lines, payload)
            runtime.last_payload = payload
            runtime.last_layout_key = ocr_layout_key(runtime.latest_lines)
            runtime.display_origin = "ocr"
            self._emit_payload(zone_id, payload)
            self.status.emit(
                f"Watching — translated {len(runtime.latest_lines)} "
                f"line(s) in {zone.name}"
            )

    def _submit_translations(
        self,
        state: _PipelineState,
        translator: Translator,
        executor: ThreadPoolExecutor,
    ) -> None:
        maximum = translation_parallelism(getattr(translator, "provider", "google"))
        reserve_dialogue = maximum > 1 and any(
            self._zone_enabled(zone.zone_id) and zone.mode not in {"ui", "quest"}
            for zone in self.config.zones
        )
        active_ui = sum(
            state.runtimes[zone_id].zone.mode in {"ui", "quest"}
            for zone_id in state.active_translations
            if zone_id in state.runtimes
        )
        candidates = sorted(
            tuple(state.pending_translations),
            key=lambda zone_id: zone_work_priority(state.runtimes[zone_id].zone),
        )
        for zone_id in candidates:
            if len(state.active_translations) >= maximum:
                break
            if zone_id in state.active_translations:
                continue
            runtime = state.runtimes[zone_id]
            revision, lines = state.pending_translations[zone_id]
            zone = runtime.zone
            if (
                reserve_dialogue
                and zone.mode in {"ui", "quest"}
                and active_ui >= maximum - 1
            ):
                continue
            del state.pending_translations[zone_id]
            if revision != runtime.text_revision or not self._zone_enabled(zone_id):
                continue
            state.active_translations[zone_id] = (
                revision,
                executor.submit(self._translate_lines, zone, lines, translator),
            )
            if zone.mode in {"ui", "quest"}:
                active_ui += 1

    def _submit_ocr(
        self,
        state: _PipelineState,
        ocr: PaddleOcrEngine,
        executor: ThreadPoolExecutor,
    ) -> None:
        if state.ocr_future is not None or time.monotonic() < state.next_ocr_submit_at:
            return
        while True:
            pending = state.pending_frames.pop_oldest()
            if pending is None or self._zone_enabled(pending.zone_id):
                break
        if pending is None:
            return
        runtime = state.runtimes.get(pending.zone_id)
        if runtime is None:
            return
        state.ocr_job = pending
        self.status.emit(f"Reading changed text in {runtime.zone.name}...")
        state.ocr_future = executor.submit(
            ocr.recognize,
            pending.frame,  # type: ignore[arg-type]
        )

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

    def _emit_payload(self, zone_id: str, payload: _TranslationPayload) -> None:
        zone_index = self._zone_index(zone_id)
        if zone_index is None:
            return
        self.translated.emit(
            zone_index,
            payload.overlay,
            payload.source,
            payload.english,
        )
