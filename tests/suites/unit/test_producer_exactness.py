"""AC-1 exactness by producer (spec Decisions 2026-10-09/27/29 and 2026-10-30)."""

from __future__ import annotations

from tests.utils.ramp_clips import producer_exactness


def _failed(checks: dict[str, bool]) -> list[str]:
    return [name for name, ok in checks.items() if not ok]


def _exactness(
    kind: object, *, inserts: int = 0, drops: int = 0, at_end: object = None
) -> dict[str, bool]:
    """Read at the press as `kind` and, unless `at_end` says otherwise, at the end."""
    return producer_exactness(
        kind,
        capture_kind_at_end=kind if at_end is None else at_end,
        reported_inserts=inserts,
        reported_drops=drops,
    )


def test_the_track_processor_with_nothing_reported_passes() -> None:
    assert _failed(_exactness("mstp")) == []


def test_one_insert_on_the_track_processor_fails() -> None:
    assert _failed(_exactness("mstp", inserts=1)) == ["no_inserts_on_mstp"]


def test_one_drop_on_the_track_processor_fails() -> None:
    assert _failed(_exactness("mstp", drops=1)) == ["no_drops_on_mstp"]


def test_the_ruled_allowances_still_hold_on_the_worklet() -> None:
    assert _failed(_exactness("worklet", inserts=2, drops=1)) == []


def test_an_unknown_producer_fails() -> None:
    assert _failed(_exactness(None)) == ["producer_known"]


def test_a_producer_that_changed_after_the_press_fails() -> None:
    """Recorded on the track processor, but the worklet is current at the end."""
    checks = _exactness("mstp", drops=1, at_end="worklet")
    assert _failed(checks) == ["producer_unchanged", "no_drops_on_mstp"]
