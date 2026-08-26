"""Turn OCR lines into the blocks that get translated together."""

from __future__ import annotations

from statistics import median

from ..models import OcrLine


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
