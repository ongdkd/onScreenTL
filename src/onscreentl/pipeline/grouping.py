"""Turn OCR lines into the blocks that get translated together."""

from __future__ import annotations

import re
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
    if mode == "quest":
        return _group_quest_lines(ordered)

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

    # The pass above only ever looks at lines below, so text broken across a
    # single row never merged: a long subtitle that OCR split into two boxes
    # stayed two translations, and a form's label stayed separated from its
    # value. Join those left to right.
    #
    # Text sharing a row tolerates a far wider gap than the space between
    # rows, because a form or a stat block sets its columns apart on purpose.
    if mode in {"dialogue", "paragraph"}:
        row_gap_limit = line_height * (1.5 + sensitivity * 0.06)
        for index, current in enumerate(ordered):
            for other_index in range(index + 1, len(ordered)):
                other = ordered[other_index]
                if not _same_row(current, other):
                    continue
                if _horizontal_gap(current, other) <= row_gap_limit:
                    join(index, other_index)

    grouped: dict[int, list[OcrLine]] = {}
    for index, line in enumerate(ordered):
        grouped.setdefault(find(index), []).append(line)
    grouped = {key: _reading_order(value) for key, value in grouped.items()}
    return sorted(
        grouped.values(),
        key=lambda group: (min(line.box[1] for line in group), min(line.box[0] for line in group)),
    )


def _same_row(first: OcrLine, second: OcrLine) -> bool:
    """Whether two boxes sit on the same line of text."""

    overlap = min(first.box[3], second.box[3]) - max(first.box[1], second.box[1])
    if overlap <= 0:
        return False
    shorter = min(first.box[3] - first.box[1], second.box[3] - second.box[1])
    return overlap >= max(1, shorter) * 0.5


def _horizontal_gap(first: OcrLine, second: OcrLine) -> int:
    return max(
        0,
        max(first.box[0], second.box[0]) - min(first.box[2], second.box[2]),
    )


def _rows(lines: list[OcrLine]) -> list[list[OcrLine]]:
    """Cluster boxes into rows of text, each ordered left to right.

    Rows are grown by vertical overlap rather than by bucketing a coordinate,
    because two boxes on one row routinely differ by a pixel or two and any
    fixed band puts some of those pairs on opposite sides of a boundary.
    """

    rows: list[list[OcrLine]] = []
    for line in sorted(lines, key=lambda item: (item.box[1], item.box[0])):
        for row in rows:
            if any(_same_row(line, member) for member in row):
                row.append(line)
                break
        else:
            rows.append([line])
    for row in rows:
        row.sort(key=lambda item: item.box[0])
    return rows


def _reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Sort into reading order, left to right within each row of text."""

    return [line for row in _rows(lines) for line in row]


_QUEST_TYPE_MARKERS = (
    "主线",
    "支线",
    "任务",
    "委托",
    "日常",
    "活动",
    "main quest",
    "side quest",
)
_QUEST_DETAIL_PREFIXES = (
    "提示",
    "目标",
    "奖励",
    "tip",
    "objective",
    "reward",
)
_QUEST_PART_SUFFIX = re.compile(
    r"[（(][上中下前后终一二三四五六七八九十0-9ivx\s]+[）)]$",
    re.IGNORECASE,
)


def _group_quest_lines(lines: list[OcrLine]) -> list[list[OcrLine]]:
    """Build one OCR group per quest instead of one card per visual row."""

    rows = _rows(lines)
    if not rows:
        return []
    groups: list[list[OcrLine]] = []
    previous_text = ""
    for row in rows:
        text = "".join(line.text.strip() for line in row)
        if groups and _starts_new_quest(text, previous_text):
            groups.append([])
        if not groups:
            groups.append([])
        groups[-1].extend(row)
        previous_text = text
    return groups


def _starts_new_quest(text: str, previous_text: str) -> bool:
    compact = "".join(text.split())
    lowered = compact.casefold()
    if not compact or lowered.startswith(_QUEST_DETAIL_PREFIXES):
        return False
    if any(
        lowered.startswith(marker) or lowered.endswith(marker)
        for marker in _QUEST_TYPE_MARKERS
    ):
        return True
    if _QUEST_PART_SUFFIX.search(compact):
        return True
    return bool(
        previous_text.rstrip().endswith(("。", "！", "？", "!", "?", "…"))
        and len(compact) <= 18
    )


def _group_box(lines: list[OcrLine]) -> tuple[int, int, int, int]:
    return (
        min(line.box[0] for line in lines),
        min(line.box[1] for line in lines),
        max(line.box[2] for line in lines),
        max(line.box[3] for line in lines),
    )


def _group_source(lines: list[OcrLine], mode: str = "auto") -> str:
    """Rebuild a block's source text, healing sentences broken by wrapping.

    Chinese and Japanese wrap without a space or hyphen, so a line break can
    fall inside a word. Feeding the translator one visual line at a time cuts
    phrases in half and changes their meaning. A break is only real where the
    previous line finished a sentence, or where a short narrow line reads as
    a speaker or a field label. Menu / UI never groups, so it keeps the plain
    join.
    """

    rows = _rows(lines)
    if mode in {"auto", "ui"} or len(rows) < 1:
        return "\n".join(line.text.strip() for line in _reading_order(lines))

    if mode == "quest":
        texts = [_row_text(row) for row in rows]
        if len(texts) == 1:
            return texts[0]
        details = texts[1]
        for previous, current in zip(texts[1:], texts[2:]):
            detail_break = current.casefold().startswith(_QUEST_DETAIL_PREFIXES)
            sentence_finished = previous.endswith(
                ("。", "！", "？", "!", "?", "…", "；")
            )
            details += ("\n  " if detail_break or sentence_finished else "") + current
        return f"{texts[0]}\n- {details}"

    columns = _has_column_layout(rows)
    texts = [_row_text(row, columns) for row in rows]
    widths = [
        max(1, max(line.box[2] for line in row) - min(line.box[0] for line in row))
        for row in rows
    ]
    if len(rows) < 2:
        return texts[0] if texts else ""

    source = texts[0]
    for index in range(1, len(rows)):
        previous_text = texts[index - 1]
        current_text = texts[index]
        speaker_or_label = (
            len(_normalize_text(previous_text)) <= 8
            and widths[index - 1] <= widths[index] * 0.6
        )
        sentence_finished = previous_text.endswith((
            "。", "！", "？", "!", "?", "…", "；"
        ))
        # Rows of a table are complete records - a field beside its value -
        # not prose that ran out of width, so they never run on into the row
        # below however they happen to end.
        breaks = speaker_or_label or sentence_finished or columns
        source += ("\n" if breaks else "") + current_text
    return source


def _row_text(row: list[OcrLine], columns: bool = False) -> str:
    """Join the boxes of one row.

    Inside prose the pieces are one continuous line that OCR happened to cut,
    so they are rejoined with nothing: Chinese and Japanese carry no space
    there. Only in a table does a wide gap mean two separate things, and only
    there does it become a space.
    """

    if not row:
        return ""
    height = max(1, median(line.box[3] - line.box[1] for line in row))
    text = row[0].text.strip()
    for previous, current in zip(row, row[1:]):
        wide = _horizontal_gap(previous, current) > height * 0.8
        text += (" " if columns and wide else "") + current.text.strip()
    return text


def _has_column_layout(rows: list[list[OcrLine]]) -> bool:
    """Whether a block is a table rather than prose.

    A wide gap inside one row proves nothing on its own: dialogue written with
    …… ellipses breaks into pieces with gaps just as wide, and treating that
    as a table cuts the sentence in half. What marks a real table is several
    rows sharing a column edge, so that is what is looked for.
    """

    starts = [row[1].box[0] for row in rows if len(row) >= 2]
    if len(starts) < 2:
        return False
    heights = [line.box[3] - line.box[1] for row in rows for line in row]
    tolerance = max(4.0, median(heights) * 0.5)
    return any(
        sum(1 for other in starts if abs(other - anchor) <= tolerance) >= 2
        for anchor in starts
    )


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
