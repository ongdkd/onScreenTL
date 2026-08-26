"""Deciding whether a frame, or the text within it, actually changed."""

from __future__ import annotations

from ..models import OcrLine, TranslationZone
from .grouping import _normalize_text, group_ocr_lines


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
    if zone.mode in {"auto", "paragraph", "quest"}:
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
