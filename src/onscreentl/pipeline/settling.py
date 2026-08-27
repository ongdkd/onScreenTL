"""Avoid translating dialogue that is still being typed onto the screen.

Many games reveal a line left to right while it is spoken. Each OCR pass then
reads a longer prefix of the same sentence, and translating every pass wastes
a network call per fragment while the queue falls further behind the game.

``TextSettler`` watches for that prefix growth and holds the translation until
the text stops changing. It learns per zone: the first line of a game that
reveals text progressively is still translated immediately, but the growth it
observes marks the zone, and later lines are held from the first pass onward.
A game that renders whole lines at once never trips the check and is never
delayed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TextKey = tuple[str, ...]


def flatten_key(key: TextKey) -> str:
    """Collapse a text key to one string with no whitespace.

    Line breaks move as a sentence wraps, and CJK text carries no spaces
    worth preserving, so comparisons ignore both.
    """

    return "".join("".join(part.split()) for part in key)


def is_progressive_reveal(previous: TextKey, current: TextKey) -> bool:
    """Return whether ``current`` looks like ``previous`` still being typed."""

    if not previous or not current:
        return False
    earlier = flatten_key(previous)
    later = flatten_key(current)
    return bool(earlier) and len(later) > len(earlier) and later.startswith(earlier)


@dataclass(slots=True)
class _ZoneState:
    pending: TextKey | None = None
    pending_since: float = 0.0
    translated: TextKey | None = None
    progressive: bool = False


@dataclass(slots=True)
class TextSettler:
    """Decide whether newly read text should be translated yet."""

    max_hold_seconds: float = 1.5
    _zones: dict[str | int, _ZoneState] = field(default_factory=dict)

    def observe(self, zone_id: str | int, key: TextKey, now: float) -> bool:
        """Return ``True`` when ``key`` should be translated now.

        ``False`` means the text is still growing; the caller should keep the
        previous translation on screen and wait for the next OCR pass.
        """

        state = self._zones.setdefault(zone_id, _ZoneState())

        if not key:
            state.pending = None
            state.translated = key
            return True

        if state.pending is not None:
            if key == state.pending:
                return self._translate(state, key)
            if is_progressive_reveal(state.pending, key):
                state.progressive = True
                state.pending = key
                if now - state.pending_since >= self.max_hold_seconds:
                    return self._translate(state, key)
                return False
            # Unrelated text replaced whatever was still arriving.
            return self._start(state, key, now)

        if state.translated is not None and is_progressive_reveal(state.translated, key):
            state.progressive = True
            return self._hold(state, key, now)

        return self._start(state, key, now)

    def reset(self, zone_id: str | int) -> None:
        """Forget pending text for a zone, keeping what the zone has learned."""

        state = self._zones.get(zone_id)
        if state is None:
            return
        state.pending = None
        state.pending_since = 0.0
        state.translated = None

    def is_progressive(self, zone_id: str | int) -> bool:
        """Whether this zone has been seen revealing text progressively."""

        state = self._zones.get(zone_id)
        return bool(state and state.progressive)

    def _start(self, state: _ZoneState, key: TextKey, now: float) -> bool:
        if state.progressive:
            return self._hold(state, key, now)
        return self._translate(state, key)

    @staticmethod
    def _hold(state: _ZoneState, key: TextKey, now: float) -> bool:
        state.pending = key
        state.pending_since = now
        return False

    @staticmethod
    def _translate(state: _ZoneState, key: TextKey) -> bool:
        state.pending = None
        state.pending_since = 0.0
        state.translated = key
        return True
