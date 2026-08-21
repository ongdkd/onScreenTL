from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from statistics import median

from PySide6.QtCore import QThread, Signal

from .capture import ScreenCapture, frame_difference
from .config import AppConfig
from .models import OcrLine, OverlayLine, TranslationZone
from .ocr import PaddleOcrEngine
from .translation import TranslationError, Translator


@dataclass(slots=True)
class PendingFrame:
    zone_index: int
    sequence: int
    captured_at: float
    frame: object


class LatestFrameBuffer:
    """Keep at most one waiting frame per zone and process zones fairly."""

    def __init__(self) -> None:
        self._frames: dict[int, PendingFrame] = {}

    def put(self, pending: PendingFrame) -> None:
        self._frames[pending.zone_index] = pending

    def pop_oldest(self) -> PendingFrame | None:
        if not self._frames:
            return None
        zone_index = min(
            self._frames,
            key=lambda index: self._frames[index].captured_at,
        )
        return self._frames.pop(zone_index)

    def discard(self, zone_index: int) -> None:
        self._frames.pop(zone_index, None)

    def __len__(self) -> int:
        return len(self._frames)


@dataclass(slots=True)
class _TranslationPayload:
    overlay: list[OverlayLine]
    source: str
    english: str
    by_text: dict[str, str]


def zone_scan_interval_seconds(config: AppConfig, zone: TranslationZone) -> float:
    interval_ms = (
        config.ui_scan_interval_ms if zone.mode == "ui" else config.scan_interval_ms
    )
    return max(0.05, interval_ms / 1000)


def zone_safety_refresh_seconds(config: AppConfig, zone: TranslationZone) -> float:
    """Bound how long an existing overlay can go without OCR confirmation."""

    return min(6.0, max(1.25, zone_scan_interval_seconds(config, zone) * 4))


def frame_needs_ocr(
    difference: float,
    threshold: float,
    now: float,
    last_ocr_at: float,
    safety_refresh: float,
) -> bool:
    return difference >= threshold or now - last_ocr_at >= safety_refresh


def ocr_text_key(
    zone: TranslationZone,
    lines: list[OcrLine],
    grouping_distance: int = 50,
) -> tuple[str, ...]:
    texts = tuple(_normalize_text(line.text) for line in lines if line.text.strip())
    if zone.mode in {"auto", "paragraph"}:
        return tuple(
            _normalize_text("\n".join(line.text for line in group))
            for group in group_ocr_lines(lines, zone.mode, grouping_distance)
        )
    if zone.mode == "ui":
        return texts
    return ("\n".join(texts),) if texts else ()


def ocr_layout_key(lines: list[OcrLine]) -> tuple[tuple[str, tuple[int, ...]], ...]:
    return tuple(
        (
            _normalize_text(line.text),
            tuple(line.box),
        )
        for line in lines
        if line.text.strip()
    )


def ocr_layout_matches(
    previous: tuple[tuple[str, tuple[int, ...]], ...] | None,
    current: tuple[tuple[str, tuple[int, ...]], ...],
    tolerance: int = 3,
) -> bool:
    """Treat the small bounding-box jitter produced by OCR as unchanged."""

    if previous is None or len(previous) != len(current):
        return False
    return all(
        old_text == new_text
        and len(old_box) == len(new_box)
        and all(abs(old - new) <= tolerance for old, new in zip(old_box, new_box))
        for (old_text, old_box), (new_text, new_box) in zip(previous, current)
    )


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def group_ocr_lines(
    lines: list[OcrLine],
    mode: str,
    grouping_distance: int = 50,
) -> list[list[OcrLine]]:
    """Turn OCR lines into natural translation blocks using screen geometry."""

    ordered = sorted(
        (line for line in lines if line.text.strip()),
        key=lambda line: (line.box[1], line.box[0]),
    )
    if not ordered:
        return []
    if mode == "dialogue":
        return [ordered]
    if mode == "ui":
        return [[line] for line in ordered]

    line_height = max(1.0, float(median(line.box[3] - line.box[1] for line in ordered)))
    sensitivity = max(0, min(100, int(grouping_distance)))
    maximum_gap = line_height * (0.35 + sensitivity * 0.0125)
    if mode == "paragraph":
        maximum_gap *= 1.15

    parents = list(range(len(ordered)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for lower_index, lower in enumerate(ordered):
        best_upper: tuple[float, int] | None = None
        for upper_index in range(lower_index - 1, -1, -1):
            upper = ordered[upper_index]
            if lower.box[1] <= upper.box[1] + line_height * 0.45:
                continue
            vertical_gap = lower.box[1] - upper.box[3]
            if vertical_gap > maximum_gap:
                continue
            upper_width = max(1, upper.box[2] - upper.box[0])
            lower_width = max(1, lower.box[2] - lower.box[0])
            overlap = max(
                0,
                min(upper.box[2], lower.box[2]) - max(upper.box[0], lower.box[0]),
            )
            overlap_ratio = overlap / min(upper_width, lower_width)
            left_aligned = abs(upper.box[0] - lower.box[0]) <= max(18, line_height * 1.5)
            if overlap_ratio < 0.35 and not left_aligned:
                continue
            both_short = len(_normalize_text(upper.text)) <= 12 and len(
                _normalize_text(lower.text)
            ) <= 12
            if (
                mode == "auto"
                and sensitivity < 75
                and both_short
                and vertical_gap > line_height * 0.35
            ):
                continue
            score = max(0.0, vertical_gap) + abs(upper.box[0] - lower.box[0]) * 0.08
            if best_upper is None or score < best_upper[0]:
                best_upper = (score, upper_index)
        if best_upper is not None:
            join(best_upper[1], lower_index)

    grouped: dict[int, list[OcrLine]] = {}
    for index, line in enumerate(ordered):
        grouped.setdefault(find(index), []).append(line)
    return sorted(
        grouped.values(),
        key=lambda group: (min(line.box[1] for line in group), min(line.box[0] for line in group)),
    )


def _group_box(lines: list[OcrLine]) -> tuple[int, int, int, int]:
    return (
        min(line.box[0] for line in lines),
        min(line.box[1] for line in lines),
        max(line.box[2] for line in lines),
        max(line.box[3] for line in lines),
    )


def _group_source(lines: list[OcrLine]) -> str:
    return "\n".join(line.text for line in lines)


class TranslationWorker(QThread):
    status = Signal(str)
    translated = Signal(int, object, str, str)
    failed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._stop_event = threading.Event()
        self._scan_event = threading.Event()
        self._zone_state_lock = threading.Lock()
        self._enabled_zones = [zone.enabled for zone in config.zones]
        self._zone_reset_requests: set[int] = set()

    def stop(self) -> None:
        self._stop_event.set()

    def scan_now(self) -> None:
        self._scan_event.set()

    def set_zone_enabled(self, zone_index: int, enabled: bool) -> None:
        with self._zone_state_lock:
            if 0 <= zone_index < len(self._enabled_zones):
                self._enabled_zones[zone_index] = bool(enabled)
                self._zone_reset_requests.add(zone_index)
        if enabled:
            self.scan_now()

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
            )
            translation_executor = ThreadPoolExecutor(
                max_workers=max(1, min(4, len(self.config.zones))),
                thread_name_prefix="onscreentl-translate",
            )
            for monitor_index in {zone.region.monitor_index for zone in self.config.zones}:
                captures[monitor_index] = ScreenCapture(monitor_index)
            self.status.emit(f"Watching {len(self.config.zones)} translation area(s)")
            self._run_pipeline(
                captures,
                ocr,
                translator,
                ocr_executor,
                translation_executor,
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
    ) -> None:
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
        ocr_future: Future[list[OcrLine]] | None = None
        ocr_job: PendingFrame | None = None
        pending_translations: dict[int, tuple[int, list[OcrLine]]] = {}
        active_translations: dict[
            int, tuple[int, Future[_TranslationPayload]]
        ] = {}

        while not self._stop_event.is_set():
            now = time.monotonic()
            force = self._scan_event.is_set()
            self._scan_event.clear()

            for zone_index in self._take_zone_reset_requests():
                if not (0 <= zone_index < zone_count):
                    continue
                pending_frames.discard(zone_index)
                pending_translations.pop(zone_index, None)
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
                        )
                    )

            if ocr_future is not None and ocr_future.done():
                if ocr_job is None:
                    raise RuntimeError("OCR job metadata was lost.")
                zone_index = ocr_job.zone_index
                lines = ocr_future.result()
                ocr_future = None
                ocr_job = None
                if self._zone_enabled(zone_index):
                    zone = self.config.zones[zone_index]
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

            for zone_index, (revision, lines) in list(pending_translations.items()):
                if zone_index in active_translations:
                    continue
                del pending_translations[zone_index]
                if (
                    revision != text_revisions[zone_index]
                    or not self._zone_enabled(zone_index)
                ):
                    continue
                zone = self.config.zones[zone_index]
                active_translations[zone_index] = (
                    revision,
                    translation_executor.submit(
                        self._translate_lines, zone, lines, translator
                    ),
                )

            if ocr_future is None:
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
        group_sources = list(dict.fromkeys(_group_source(group) for group in groups))
        with ThreadPoolExecutor(max_workers=min(4, len(group_sources))) as pool:
            translations = dict(
                zip(group_sources, pool.map(translator.translate, group_sources))
            )
        overlay: list[OverlayLine] = []
        english_lines: list[str] = []
        by_text: dict[str, str] = {}
        for source_text, english in translations.items():
            by_text[_normalize_text(source_text)] = english
        for group in groups:
            english = by_text.get(_normalize_text(_group_source(group)), "")
            if english:
                overlay.append(OverlayLine(_group_box(group), english))
                english_lines.append(english)
        return _TranslationPayload(
            overlay,
            "\n".join(line.text for line in lines),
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
        overlay: list[OverlayLine] = []
        english_lines: list[str] = []
        for group in groups:
            english = payload.by_text.get(_normalize_text(_group_source(group)), "")
            if english:
                overlay.append(OverlayLine(_group_box(group), english))
                english_lines.append(english)
        return _TranslationPayload(
            overlay,
            "\n".join(line.text for line in lines),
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
