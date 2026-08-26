"""Overlay rendering: what is drawn over the game, and where.

The modules here are split by whether they need a screen. ``cards`` and
``layout`` are plain geometry over integer boxes and can be tested without
Qt; the Qt widgets that paint them live alongside in ``onscreentl.ui``.
"""

from __future__ import annotations

from .cards import Card, CardTarget, CardTracker, box_iou, text_similarity
from .layout import resolve_collisions

__all__ = [
    "Card",
    "CardTarget",
    "CardTracker",
    "box_iou",
    "resolve_collisions",
    "text_similarity",
]
