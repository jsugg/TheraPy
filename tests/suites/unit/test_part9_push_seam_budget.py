"""The worker-death carrier must reach a held send before its arm expires."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

import pytest

from tests.suites.e2e import (
    test_a_marked_push_outlives_the_worker_that_published_its_answer as carrier,
)
from tests.utils.type_contracts import EventCall, event_recorder
from therapy.voice import lifecycle_seams
from therapy.voice.lifecycle_seams import (
    SEAM_DEADLINES_S,
    Attempt,
    LifecycleSeams,
    SeamKey,
)


def _budget(name: str) -> float:
    value: object = vars(carrier)[name]
    assert isinstance(value, float)
    return value


def _push_arm_deadline() -> float:
    """Read the actual arm tuple, including the pre-fix literal, without a browser."""
    assert carrier.__file__ is not None
    tree = ast.parse(Path(carrier.__file__).read_text())
    arms = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "arms"
    ]
    assert len(arms) == 1
    arm_tuple = arms[0]
    assert isinstance(arm_tuple, ast.Tuple)
    for arm in arm_tuple.elts:
        assert isinstance(arm, ast.Tuple)
        name, deadline = arm.elts
        assert isinstance(name, ast.Constant)
        if name.value == "hold_before_push_send":
            if isinstance(deadline, ast.Name):
                return _budget(deadline.id)
            assert isinstance(deadline, ast.Constant)
            assert isinstance(deadline.value, float)
            return deadline.value
    pytest.fail("carrier no longer arms hold_before_push_send")


def test_push_arm_covers_the_carriers_publication_and_mark_windows() -> None:
    """Mutation: restore the 60 s ceiling or arm deadline, and this goes RED."""
    deadline = _push_arm_deadline()
    required = _budget("_HELD_WITHIN_S") + _budget("_RECEIPT_WITHIN_S")
    assert deadline >= required, "push seam expires before the allowed mark window"
    assert deadline < SEAM_DEADLINES_S["hold_before_push_send"], "leave arm headroom below the ceiling"
    margin = _budget("_ARM_MARGIN_S")
    assert margin > 0
    assert deadline == required + margin


@pytest.mark.parametrize("elapsed", [61.0, None], ids=["after-61s", "mark-window-end"])
def test_push_seam_still_holds_after_delayed_publication(
    monkeypatch: pytest.MonkeyPatch, elapsed: float | None
) -> None:
    """Use real loop timers and seams, advancing loop time instead of sleeping."""
    monkeypatch.setenv(lifecycle_seams.LIFECYCLE_FAULT_ENV, "1")
    calls: list[EventCall] = []
    monkeypatch.setattr(lifecycle_seams, "emit_event", event_recorder(calls))
    deadline = _push_arm_deadline()
    at = (
        _budget("_HELD_WITHIN_S") + _budget("_RECEIPT_WITHIN_S")
        if elapsed is None
        else elapsed
    )

    async def scenario() -> None:
        now = 0.0
        loop = asyncio.get_running_loop()
        seams = LifecycleSeams()
        key = SeamKey(session_id="part9")
        holding: asyncio.Task[None] | None = None
        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now)
            try:
                seams.arm("hold_before_push_send", key, deadline_s=deadline)
                now = at
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                holding = asyncio.create_task(
                    seams.hold("hold_before_push_send", Attempt("main", None, "part9"))
                )
                await asyncio.sleep(0)
                assert not holding.done(), "the send escaped an expired, unused seam"
                assert seams.armed()[0].held == ("main",)
                assert seams.release("hold_before_push_send", key) == ("main",)
                await holding

                seams.arm("hold_before_push_send", key, deadline_s=deadline)
                now = at + deadline - 0.001
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not seams.idle()
                now = at + deadline
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert seams.idle()
                event, fields = calls[-1]
                assert event == "test_seam"
                assert fields["outcome"] == "released_by_timeout"
                assert fields["count"] == 0
            finally:
                seams.close()
                if holding is not None:
                    await holding

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("outcome", "count", "incarnation", "operation", "before_wait", "expired"),
    [
        ("released_by_timeout", 0, None, "hold_before_push_send", True, True),
        ("released_by_timeout", 0, "worker", "hold_before_push_send", True, False),
        ("released_by_timeout", 1, None, "hold_before_push_send", True, False),
        ("released_by_timeout", 0, None, "hold_before_landing_report", True, False),
        ("released", 0, None, "hold_before_push_send", True, False),
        ("released_by_timeout", 0, None, "hold_before_push_send", False, False),
    ],
)
def test_missing_marked_barrier_reports_only_unused_main_expiry_before_wait(
    tmp_path: Path,
    outcome: str,
    count: int,
    incarnation: str | None,
    operation: str,
    before_wait: bool,
    expired: bool,
) -> None:
    log = tmp_path / "server.log"
    row = {
        "event.name": "test_seam",
        "operation": operation,
        "outcome": outcome,
        "count": count,
        "incarnation": incarnation,
        "pid": 123,
    }
    log.write_text(json.dumps(row) + "\n")
    before = log.stat().st_size if before_wait else 0
    message = carrier.marked_barrier_failure(log, 0, before)
    assert ("invalid boundary" in message) is expired
    if expired:
        assert "expired unused before the marked-barrier wait" in message
        assert "count=0" in message
    assert "main never marked" not in message
