from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from statistics import median

import numpy as np
from PySide6.QtCore import QThread, Signal

from .capture import ScreenCapture, frame_difference
from .config import AppConfig
from .game_detection import detect_foreground_game_profile
from .glossaries import GLOSSARY_PROFILES
from .models import CaptureRegion, OcrLine, OverlayLine, TranslationZone
from .ocr import PaddleOcrEngine
from .translation import TranslationError, Translator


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


@dataclass(slots=True)
class _TranslationPayload:
    overlay: list[OverlayLine]
    source: str
    english: str
    by_text: dict[str, str]


def zone_work_priority(zone: TranslationZone) -> int:
    """Process dialogue-like areas before lower-urgency menu/UI areas."""

    return 1 if zone.mode == "ui" else 0


def translation_parallelism(provider: str) -> int:
    """Keep Google serialized while allowing limited DeepL concurrency."""

    return 2 if provider == "deepl" else 1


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



def without_blue_name_lines(
    frame: object,
    lines: list[OcrLine],
) -> list[OcrLine]:
    """Remove blue/cyan names and a compact player title directly below."""

    if not isinstance(frame, np.ndarray) or frame.ndim < 3:
        return lines
    frame_height, frame_width = frame.shape[:2]
    blue_names: list[OcrLine] = []
    candidates: list[OcrLine] = []
    for line in lines:
        left, top, right, bottom = line.box
        left = max(0, min(frame_width, left))
        right = max(0, min(frame_width, right))
        top = max(0, min(frame_height, top))
        bottom = max(0, min(frame_height, bottom))
        if right <= left or bottom <= top:
            candidates.append(line)
            continue
        pixels = frame[top:bottom, left:right, :3].astype(np.int16, copy=False)
        blue, green, red = (pixels[:, :, channel] for channel in range(3))
        highest = pixels.max(axis=2)
        lowest = pixels.min(axis=2)
        chromatic = (highest >= 105) & ((highest - lowest) >= 22)
        blueish = (
            (blue >= 120)
            & ((blue - red) >= 28)
            & ((green - red) >= 8)
            & (blue >= green - 20)
        )
        blue_pixels = int(np.count_nonzero(blueish))
        minimum_pixels = max(8, round(blueish.size * 0.025))
        blue_share = blue_pixels / max(1, int(np.count_nonzero(chromatic)))
        if blue_pixels >= minimum_pixels and blue_share >= 0.55:
            blue_names.append(line)
        else:
            candidates.append(line)

    if not blue_names:
        return candidates
    return [
        line
        for line in candidates
        if not any(_is_nearby_player_title(line, name) for name in blue_names)
    ]


def without_dialogue_hud_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """Remove compact LOTM HUD readouts that are not spoken dialogue."""

    filtered: list[OcrLine] = []
    for line in lines:
        compact = "".join(line.text.split())
        number = compact[:-1].replace(".", "", 1).replace(",", "", 1)
        measurement = (
            len(compact) > 1
            and compact[-1:] in {"米", "m", "M"}
            and number.isdigit()
        )
        if measurement or compact in {"灵视", "靈視"}:
            continue
        filtered.append(line)
    return filtered


def _is_nearby_player_title(line: OcrLine, name: OcrLine) -> bool:
    """Return whether a short, smaller line looks like a title below a name."""

    name_left, name_top, name_right, name_bottom = name.box
    left, top, right, bottom = line.box
    name_width = max(1, name_right - name_left)
    name_height = max(1, name_bottom - name_top)
    width = max(1, right - left)
    height = max(1, bottom - top)
    vertical_gap = top - name_bottom
    overlap = max(0, min(right, name_right) - max(left, name_left))
    centers_close = abs((left + right) - (name_left + name_right)) <= max(
        name_width, width
    )
    compact_text = len("".join(line.text.split())) <= 16
    return (
        -round(name_height * 0.2) <= vertical_gap <= max(6, round(name_height * 0.75))
        and (overlap > 0 or centers_close)
        and height <= name_height * 1.1
        and width <= name_width * 1.35
        and compact_text
    )


def complete_owned_lines(
    zones: list[TranslationZone],
    zone_index: int,
    lines: list[OcrLine],
    frame_width: int,
    frame_height: int,
    enabled: list[bool] | None = None,
) -> list[OcrLine]:
    """Keep complete OCR lines and give shared text to one overlap zone."""

    if not (0 <= zone_index < len(zones)):
        return []
    current_region = zones[zone_index].region
    active = enabled if enabled is not None else [zone.enabled for zone in zones]
    kept: list[OcrLine] = []
    for line in lines:
        left, top, right, bottom = line.box
        line_height = max(1, bottom - top)
        margin = max(2, min(8, round(line_height * 0.12)))
        if (
            left < margin
            or top < margin
            or right > frame_width - margin
            or bottom > frame_height - margin
        ):
            continue
        global_box = (
            current_region.capture_left + left,
            current_region.capture_top + top,
            current_region.capture_left + right,
            current_region.capture_top + bottom,
        )
        owners = [
            candidate_index
            for candidate_index, candidate in enumerate(zones)
            if candidate_index < len(active)
            and active[candidate_index]
            and candidate.region.monitor_index == current_region.monitor_index
            and _region_contains_box(candidate.region, global_box, margin)
        ]
        if owners and min(
            owners,
            key=lambda index: (
                zones[index].region.width * zones[index].region.height,
                index,
            ),
        ) == zone_index:
            kept.append(line)
    return kept


def _region_contains_box(
    region: CaptureRegion,
    box: tuple[int, int, int, int],
    margin: int,
) -> bool:
    left, top, right, bottom = box
    return (
        left >= region.capture_left + margin
        and top >= region.capture_top + margin
        and right <= region.capture_right - margin
        and bottom <= region.capture_bottom - margin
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
    if mode == "ui":
        return [[line] for line in ordered]

    line_height = max(1.0, float(median(line.box[3] - line.box[1] for line in ordered)))
    sensitivity = max(0, min(100, int(grouping_distance)))
    maximum_gap = line_height * (0.35 + sensitivity * 0.0125)
    if mode == "dialogue":
        maximum_gap *= 1.35
    elif mode == "paragraph":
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
                and vertical_gap > line_height * 0.65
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


def _group_source(lines: list[OcrLine], mode: str = "auto") -> str:
    ordered = sorted(lines, key=lambda line: (line.box[1], line.box[0]))
    if mode != "dialogue" or len(ordered) < 2:
        return "\n".join(line.text.strip() for line in ordered)

    source = ordered[0].text.strip()
    for previous, current in zip(ordered, ordered[1:]):
        previous_text = previous.text.strip()
        current_text = current.text.strip()
        previous_width = max(1, previous.box[2] - previous.box[0])
        current_width = max(1, current.box[2] - current.box[0])
        speaker_or_label = (
            len(_normalize_text(previous_text)) <= 8
            and previous_width <= current_width * 0.6
        )
        sentence_finished = previous_text.endswith((
            "。", "！", "？", "!", "?", "…", "；"
        ))
        source += ("\n" if speaker_or_label or sentence_finished else "") + current_text
    return source


def _translation_groups(
    groups: list[list[OcrLine]], mode: str
) -> list[list[OcrLine]]:
    """Keep a dialogue speaker separate while joining wrapped body lines."""
    if mode != "dialogue":
        return groups

    translated_groups: list[list[OcrLine]] = []
    for group in groups:
        ordered = sorted(group, key=lambda line: (line.box[1], line.box[0]))
        if len(ordered) < 2:
            translated_groups.append(ordered)
            continue

        body_start = 0
        while body_start < len(ordered) - 1:
            candidate = ordered[body_start]
            speaker_like = _looks_like_speaker_line(
                candidate, ordered[body_start + 1:]
            )
            if not speaker_like:
                break
            translated_groups.append([candidate])
            body_start += 1
        translated_groups.append(ordered[body_start:])
    return translated_groups


def _translation_group_role(
    group: list[OcrLine], following: list[list[OcrLine]], mode: str
) -> str:
    if mode != "dialogue" or len(group) != 1 or not following:
        return "text"
    following_lines = [line for remaining in following for line in remaining]
    return "speaker" if _looks_like_speaker_line(group[0], following_lines) else "text"


def _looks_like_speaker_line(candidate: OcrLine, following: list[OcrLine]) -> bool:
    if not following:
        return False
    text = candidate.text.strip()
    if any(character.isdigit() for character in text):
        return False
    next_line = min(following, key=lambda line: (line.box[1], line.box[0]))
    height = max(1, candidate.box[3] - candidate.box[1])
    vertical_gap = next_line.box[1] - candidate.box[3]
    candidate_width = max(1, candidate.box[2] - candidate.box[0])
    following_width = max(max(1, line.box[2] - line.box[0]) for line in following)
    return (
        not text.endswith(("。", "！", "？", "!", "?", "…", "；"))
        and len(_normalize_text(text)) <= 16
        and candidate_width <= following_width * 0.72
        and -round(height * 0.25) <= vertical_gap <= max(24, round(height * 1.5))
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
        next_ocr_submit_at = now
        next_game_detection_at = now
        announced_glossary_profile = ""
        ocr_cooldown = {
            "fast": 0.08,
            "balanced": 0.12,
            "accurate": 0.18,
        }.get(self.config.ocr_profile, 0.10)

        while not self._stop_event.is_set():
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

            max_active_translations = translation_parallelism(
                getattr(translator, "provider", "google")
            )
            reserve_dialogue_slot = max_active_translations > 1 and any(
                self._zone_enabled(index) and zone.mode != "ui"
                for index, zone in enumerate(self.config.zones)
            )
            active_ui_jobs = sum(
                self.config.zones[index].mode == "ui"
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
                    and zone.mode == "ui"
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
                if zone.mode == "ui":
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
