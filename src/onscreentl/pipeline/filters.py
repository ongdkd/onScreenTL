"""Dropping OCR lines that should not be translated."""

from __future__ import annotations

import numpy as np
from statistics import median

from ..models import CaptureRegion, OcrLine, TranslationZone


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


def without_sparse_paragraph_labels(
    lines: list[OcrLine], frame_width: int, frame_height: int
) -> list[OcrLine]:
    """Drop isolated short nameplates from a large paragraph area.

    Learned area detectors occasionally draw a broad paragraph box around a
    character or scenery.  A couple of tiny, widely separated labels inside
    such a box are not paragraph content and create detached one-word cards.
    """

    if not lines or len(lines) > 2:
        return lines
    if any(len("".join(line.text.split())) > 8 for line in lines):
        return lines
    frame_area = max(1, frame_width * frame_height)
    text_area = sum(
        max(1, line.box[2] - line.box[0]) * max(1, line.box[3] - line.box[1])
        for line in lines
    )
    if len(lines) == 1:
        return [] if text_area / frame_area < 0.08 else lines
    ordered = sorted(lines, key=lambda line: (line.box[1], line.box[0]))
    typical_height = median(max(1, line.box[3] - line.box[1]) for line in lines)
    vertical_gap = ordered[1].box[1] - ordered[0].box[3]
    if vertical_gap > typical_height * 2.5 or text_area / frame_area < 0.025:
        return []
    return lines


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
                not (zones[index].fixed and zones[index].mode != "auto"),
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
