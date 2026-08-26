from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from .models import CaptureRegion, OcrLine, TranslationZone


_NUMERIC_HUD = re.compile(
    r"^[\s+\-]?\d+(?:[.,:]\d+)*(?:\s*(?:米|公尺|级|級|秒|毫秒|%|％))?[\s。]*$"
)


@dataclass(frozen=True, slots=True)
class AreaSuggestion:
    box: tuple[int, int, int, int]
    mode: str
    line_count: int
    text: str
    score: float


@dataclass(slots=True)
class _Candidate:
    box: tuple[int, int, int, int]
    lines: list[OcrLine]
    mode: str
    score: float


def propose_translation_areas(
    lines: list[OcrLine], frame_width: int, frame_height: int, max_areas: int = 8
) -> list[AreaSuggestion]:
    """Group one OCR pass into a small set of editable translation areas."""

    if frame_width < 20 or frame_height < 20 or max_areas <= 0:
        return []
    usable = [
        line
        for line in lines
        if _valid_line(line, frame_width, frame_height)
    ]
    if not usable:
        return []
    usable.sort(key=lambda line: (line.box[1], line.box[0]))
    typical_height = max(
        8.0,
        float(median(max(1, line.box[3] - line.box[1]) for line in usable)),
    )

    parents = list(range(len(usable)))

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

    for first_index, first in enumerate(usable):
        for second_index in range(first_index + 1, len(usable)):
            second = usable[second_index]
            if second.box[1] - first.box[3] > typical_height * 3.0:
                break
            if _lines_belong_together(first, second, typical_height):
                join(first_index, second_index)

    groups: dict[int, list[OcrLine]] = {}
    for index, line in enumerate(usable):
        groups.setdefault(find(index), []).append(line)

    candidates: list[_Candidate] = []
    for grouped_lines in groups.values():
        box = _group_box(grouped_lines)
        mode = _infer_mode(grouped_lines, box, frame_width, frame_height)
        padded = _padded_box(
            box,
            grouped_lines,
            mode,
            frame_width,
            frame_height,
        )
        text = "".join("".join(line.text.split()) for line in grouped_lines)
        character_count = len(text)
        width_ratio = (box[2] - box[0]) / frame_width
        score = character_count * 2.0 + len(grouped_lines) * 8.0 + width_ratio * 24.0
        if mode == "dialogue":
            score += 35.0
        elif mode == "paragraph":
            score += 20.0
        elif mode == "auto":
            score += 10.0
        candidates.append(_Candidate(padded, grouped_lines, mode, score))

    candidates = _merge_overlapping_candidates(candidates)
    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    candidates = candidates[:max_areas]
    candidates.sort(key=lambda candidate: (candidate.box[1], candidate.box[0]))

    return [
        AreaSuggestion(
            candidate.box,
            candidate.mode,
            len(candidate.lines),
            "\n".join(line.text.strip() for line in candidate.lines),
            candidate.score,
        )
        for candidate in candidates
    ]


def suggestions_to_zones(
    suggestions: list[AreaSuggestion],
    source_region: CaptureRegion,
    frame_width: int,
    frame_height: int,
) -> list[TranslationZone]:
    """Map frame-local suggestions back to display and DXcam coordinates."""

    if (
        frame_width <= 0
        or frame_height <= 0
        or source_region.width <= 0
        or source_region.height <= 0
    ):
        return []
    capture_x_scale = source_region.width / frame_width
    capture_y_scale = source_region.height / frame_height
    display_x_scale = source_region.display_width / frame_width
    display_y_scale = source_region.display_height / frame_height
    counters: dict[str, int] = {}
    labels = {
        "dialogue": "Detected dialogue",
        "paragraph": "Detected paragraph",
        "quest": "Detected quest list",
        "ui": "Detected UI",
        "auto": "Detected text",
    }
    zones: list[TranslationZone] = []
    for suggestion in suggestions:
        left, top, right, bottom = suggestion.box
        left = max(0, min(frame_width, left))
        top = max(0, min(frame_height, top))
        right = max(left + 1, min(frame_width, right))
        bottom = max(top + 1, min(frame_height, bottom))
        mode = suggestion.mode if suggestion.mode in labels else "auto"
        counters[mode] = counters.get(mode, 0) + 1
        name = f"{labels[mode]} {counters[mode]}"
        region = CaptureRegion(
            display_x=source_region.display_x + round(left * display_x_scale),
            display_y=source_region.display_y + round(top * display_y_scale),
            display_width=max(20, round((right - left) * display_x_scale)),
            display_height=max(20, round((bottom - top) * display_y_scale)),
            capture_left=source_region.capture_left + round(left * capture_x_scale),
            capture_top=source_region.capture_top + round(top * capture_y_scale),
            capture_right=source_region.capture_left + round(right * capture_x_scale),
            capture_bottom=source_region.capture_top + round(bottom * capture_y_scale),
            monitor_index=source_region.monitor_index,
        )
        zones.append(TranslationZone(region, mode, name))
    return zones


def _valid_line(line: OcrLine, frame_width: int, frame_height: int) -> bool:
    text = "".join(line.text.split())
    left, top, right, bottom = line.box
    if (
        len(text) < 2
        or _NUMERIC_HUD.fullmatch(text)
        or right <= left
        or bottom <= top
        or right <= 0
        or bottom <= 0
        or left >= frame_width
        or top >= frame_height
    ):
        return False
    return (right - left) >= 6 and (bottom - top) >= 6


def _lines_belong_together(
    first: OcrLine,
    second: OcrLine,
    typical_height: float,
) -> bool:
    first_left, first_top, first_right, first_bottom = first.box
    second_left, second_top, second_right, second_bottom = second.box
    first_width = max(1, first_right - first_left)
    second_width = max(1, second_right - second_left)
    first_height = max(1, first_bottom - first_top)
    second_height = max(1, second_bottom - second_top)
    horizontal_overlap = max(
        0, min(first_right, second_right) - max(first_left, second_left)
    )
    vertical_overlap = max(
        0, min(first_bottom, second_bottom) - max(first_top, second_top)
    )
    horizontal_gap = max(0, max(first_left, second_left) - min(first_right, second_right))
    vertical_gap = max(0, max(first_top, second_top) - min(first_bottom, second_bottom))

    same_row = (
        vertical_overlap / min(first_height, second_height) >= 0.45
        and horizontal_gap <= typical_height * 1.25
    )
    if same_row:
        return True
    if vertical_gap > typical_height * 2.35:
        return False
    overlap_ratio = horizontal_overlap / min(first_width, second_width)
    left_aligned = abs(first_left - second_left) <= typical_height * 1.6
    first_center = (first_left + first_right) / 2
    second_center = (second_left + second_right) / 2
    centered = abs(first_center - second_center) <= max(first_width, second_width) * 0.28
    return overlap_ratio >= 0.25 or left_aligned or centered


def _group_box(lines: list[OcrLine]) -> tuple[int, int, int, int]:
    return (
        min(line.box[0] for line in lines),
        min(line.box[1] for line in lines),
        max(line.box[2] for line in lines),
        max(line.box[3] for line in lines),
    )


def _infer_mode(
    lines: list[OcrLine],
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> str:
    _left, _top, right, bottom = box
    compact_lengths = [len("".join(line.text.split())) for line in lines]
    total_characters = sum(compact_lengths)
    average_characters = total_characters / max(1, len(lines))
    width_ratio = (right - box[0]) / frame_width
    lower_screen = bottom >= frame_height * 0.56
    sentence_like = any(
        line.text.rstrip().endswith(("。", "！", "？", "!", "?", "…"))
        for line in lines
    )
    if lower_screen and total_characters >= 8 and (width_ratio >= 0.24 or sentence_like):
        return "dialogue"
    if len(lines) >= 3 and total_characters >= 20 and average_characters > 6:
        return "paragraph"
    if len(lines) >= 2 and total_characters >= 8:
        return "auto"
    return "ui"


def _padded_box(
    box: tuple[int, int, int, int],
    lines: list[OcrLine],
    mode: str,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    line_height = max(
        8.0,
        float(median(max(1, line.box[3] - line.box[1]) for line in lines)),
    )
    x_padding = round(line_height * (1.0 if mode == "dialogue" else 0.75))
    y_padding = round(line_height * (0.8 if mode == "dialogue" else 0.6))
    left = max(0, left - max(10, x_padding))
    top = max(0, top - max(7, y_padding))
    right = min(frame_width, right + max(10, x_padding))
    bottom = min(frame_height, bottom + max(7, y_padding))
    minimum_width = min(frame_width, 100)
    minimum_height = min(frame_height, 44)
    left, right = _expand_axis(left, right, minimum_width, frame_width)
    top, bottom = _expand_axis(top, bottom, minimum_height, frame_height)
    return left, top, right, bottom


def _expand_axis(start: int, end: int, minimum: int, limit: int) -> tuple[int, int]:
    if end - start >= minimum:
        return start, end
    missing = minimum - (end - start)
    start = max(0, start - missing // 2)
    end = min(limit, start + minimum)
    start = max(0, end - minimum)
    return start, end


def _merge_overlapping_candidates(candidates: list[_Candidate]) -> list[_Candidate]:
    merged = list(candidates)
    changed = True
    while changed:
        changed = False
        for first_index, first in enumerate(merged):
            for second_index in range(first_index + 1, len(merged)):
                second = merged[second_index]
                if _intersection_area(first.box, second.box) <= 0:
                    continue
                union = (
                    min(first.box[0], second.box[0]),
                    min(first.box[1], second.box[1]),
                    max(first.box[2], second.box[2]),
                    max(first.box[3], second.box[3]),
                )
                mode = first.mode if first.mode == second.mode else "auto"
                combined = _Candidate(
                    union,
                    sorted(
                        [*first.lines, *second.lines],
                        key=lambda line: (line.box[1], line.box[0]),
                    ),
                    mode,
                    first.score + second.score,
                )
                merged[first_index] = combined
                merged.pop(second_index)
                changed = True
                break
            if changed:
                break
    return merged


def _intersection_area(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> int:
    return max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
