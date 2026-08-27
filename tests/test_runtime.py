from __future__ import annotations

from dataclasses import replace

from onscreentl.models import CaptureRegion, TranslationZone
from onscreentl.pipeline.runtime import ZoneRuntime, reconcile_zone_runtimes


def _zone(name: str, left: int = 0) -> TranslationZone:
    return TranslationZone(
        CaptureRegion(left, 0, 200, 80, left, 0, left + 200, 80),
        "dialogue",
        name,
    )


def test_runtime_state_follows_zone_id_when_order_changes() -> None:
    first = _zone("First")
    second = _zone("Second", 300)
    runtimes = {
        first.zone_id: ZoneRuntime(first, 1.0),
        second.zone_id: ZoneRuntime(second, 1.0),
    }
    runtimes[first.zone_id].text_revision = 7

    moved = replace(first, region=_zone("Moved", 50).region)
    added, removed = reconcile_zone_runtimes(
        runtimes,
        [second, moved],
        10.0,
    )

    assert added == set()
    assert removed == set()
    assert runtimes[first.zone_id].text_revision == 7
    assert runtimes[first.zone_id].zone.region == moved.region


def test_runtime_reconciliation_adds_and_removes_by_id() -> None:
    old = _zone("Old")
    new = _zone("New", 300)
    runtimes = {old.zone_id: ZoneRuntime(old, 1.0)}

    added, removed = reconcile_zone_runtimes(runtimes, [new], 5.0)

    assert added == {new.zone_id}
    assert removed == {old.zone_id}
    assert set(runtimes) == {new.zone_id}
    assert runtimes[new.zone_id].next_scan_at == 5.0
