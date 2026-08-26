"""Screen-to-translation logic with no Qt or threading dependencies.

Everything in this package is a plain function or dataclass over the types in
``onscreentl.models``, so it can be exercised without a screen, a running
event loop, or a worker thread. ``onscreentl.worker`` supplies the Qt adapter
that drives it.
"""

from __future__ import annotations

from .filters import (
    complete_owned_lines,
    without_blue_name_lines,
    without_dialogue_hud_lines,
)
from .frames import LatestFrameBuffer, PendingFrame
from .grouping import group_ocr_lines
from .keys import (
    frame_needs_ocr,
    ocr_layout_key,
    ocr_layout_matches,
    ocr_text_key,
)
from .scheduling import (
    translation_parallelism,
    zone_safety_refresh_seconds,
    zone_scan_interval_seconds,
    zone_work_priority,
)

__all__ = [
    "LatestFrameBuffer",
    "PendingFrame",
    "complete_owned_lines",
    "frame_needs_ocr",
    "group_ocr_lines",
    "ocr_layout_key",
    "ocr_layout_matches",
    "ocr_text_key",
    "translation_parallelism",
    "without_blue_name_lines",
    "without_dialogue_hud_lines",
    "zone_safety_refresh_seconds",
    "zone_scan_interval_seconds",
    "zone_work_priority",
]
