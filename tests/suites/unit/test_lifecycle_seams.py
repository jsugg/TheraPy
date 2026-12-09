"""Test-only lifecycle seams: switched, keyed by page, never held past a deadline.

Spec C2 §8 H6 and step S5. A seam is armed for one page (`client_id`) or one
session, hits every attempt from it while armed, and holds nothing past its
deadline: on expiry it RELEASES what it holds, not merely disarms. Without
`THERAPY_E2E_LIFECYCLE_FAULT=1` in this process's own environment it is refused,
and an armed one does nothing.

Symbols this step adds are imported inside the tests that need them, so each
test reds on its own before the step instead of the module failing to collect.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.utils.type_contracts import EventCall, event_recorder

if TYPE_CHECKING:
    from therapy.voice.lifecycle_seams import SeamName

_ENV = "THERAPY_E2E_LIFECYCLE_FAULT"
_PAGE = "page-B"


def _outcomes(events: list[EventCall], name: str = "test_seam") -> list[str]:
    return [str(fields.get("outcome")) for event, fields in events if event == name]


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[EventCall]:
    from therapy.voice import lifecycle_seams

    calls: list[EventCall] = []
    monkeypatch.setattr(lifecycle_seams, "emit_event", event_recorder(calls))
    return calls


@pytest.mark.parametrize("value", [None, "0", "true", "yes"])
def test_arming_is_refused_unless_the_switch_reads_exactly_one(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    """Env-only, like the stall switch: only `1` switches it on."""
    from therapy.voice.lifecycle_seams import LifecycleSeams, SeamDisabled, SeamKey

    if value is None:
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, value)

    async def scenario() -> None:
        seams = LifecycleSeams()
        with pytest.raises(SeamDisabled):
            seams.arm("fail_promotion", SeamKey(client_id=_PAGE))
        with pytest.raises(SeamDisabled):
            seams.release("fail_promotion", SeamKey(client_id=_PAGE))
        assert seams.armed() == []

    asyncio.run(scenario())


def test_an_armed_seam_does_nothing_once_the_switch_is_gone(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """The hooks read the switch themselves; arming is not the only gate.

    Mutation: drop the switch check where the hooks look a seam up -> the
    attempt fails and the hold waits out its deadline -> RED.
    """
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    attempt = Attempt(pc_id="peer-B", client_id=_PAGE, session_id=None)

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("fail_promotion", SeamKey(client_id=_PAGE))
        seams.arm("barrier", SeamKey(client_id=_PAGE))
        monkeypatch.delenv(_ENV)

        assert seams.fails_promotion(attempt) is False
        await asyncio.wait_for(seams.hold("barrier", attempt), timeout=1.0)

    asyncio.run(scenario())
    assert "fired" not in _outcomes(events)
    assert "held" not in _outcomes(events)


def test_a_page_key_hits_every_attempt_from_that_page_and_no_other(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """Mutation: match any armed seam regardless of its key -> page C fails -> RED."""
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    first = Attempt(pc_id="peer-B1", client_id=_PAGE, session_id=None)
    retry = Attempt(pc_id="peer-B2", client_id=_PAGE, session_id="s-1")
    other_page = Attempt(pc_id="peer-C", client_id="page-C", session_id="s-1")
    no_page = Attempt(pc_id="peer-D", client_id=None, session_id="s-1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("fail_promotion", SeamKey(client_id=_PAGE))

        assert seams.fails_promotion(first) is True
        assert seams.fails_promotion(retry) is True
        assert seams.fails_promotion(other_page) is False
        assert seams.fails_promotion(no_page) is False

        assert seams.release("fail_promotion", SeamKey(client_id=_PAGE)) == ()
        assert seams.fails_promotion(first) is False

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "fired", "fired", "released"]


def test_a_session_key_hits_that_session_from_any_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("fail_promotion", SeamKey(session_id="s-1"))

        assert seams.fails_promotion(Attempt("peer-B", "page-B", "s-1")) is True
        assert seams.fails_promotion(Attempt("peer-C", "page-C", "s-1")) is True
        assert seams.fails_promotion(Attempt("peer-D", "page-B", "s-2")) is False
        assert seams.fails_promotion(Attempt("peer-E", "page-B", None)) is False

    asyncio.run(scenario())


def test_a_hold_lasts_until_its_seam_is_released(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    attempt = Attempt(pc_id="peer-A", client_id=_PAGE, session_id=None)

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("hold_departure_completion", SeamKey(client_id=_PAGE))
        holding = asyncio.create_task(seams.hold("hold_departure_completion", attempt))
        await asyncio.sleep(0.05)

        assert not holding.done()
        assert [seam.held for seam in seams.armed()] == [("peer-A",)]
        released = seams.release("hold_departure_completion", SeamKey(client_id=_PAGE))
        await asyncio.wait_for(holding, timeout=1.0)

        assert released == ("peer-A",)
        assert seams.armed() == []

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "held", "released"]


def test_a_deadline_releases_what_the_seam_holds(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """I11: nothing is held past the deadline, and the expiry says so (VOID).

    Mutation: expiry only disarms, leaving the hold parked -> the hold never
    returns -> RED.
    """
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    attempt = Attempt(pc_id="peer-B", client_id=_PAGE, session_id=None)

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("barrier", SeamKey(client_id=_PAGE), deadline_s=0.05)

        await asyncio.wait_for(seams.hold("barrier", attempt), timeout=2.0)

        assert seams.armed() == []

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "held", "released_by_timeout"]
    expiry = [
        fields for _, fields in events if fields.get("outcome") == "released_by_timeout"
    ]
    assert expiry[0]["operation"] == "barrier"
    assert expiry[0]["count"] == 1


def test_an_unused_seam_disarms_at_its_deadline(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("fail_promotion", SeamKey(client_id=_PAGE), deadline_s=0.05)
        await asyncio.sleep(0.2)

        assert seams.fails_promotion(Attempt("peer-B", _PAGE, None)) is False
        assert seams.release("fail_promotion", SeamKey(client_id=_PAGE)) is None

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "released_by_timeout"]


@pytest.mark.parametrize(
    ("name", "ceiling"),
    [
        ("barrier", 30.0),
        ("fail_promotion", None),
        ("hold_departure_completion", None),
        ("hold_after_canonical_commit", 300.0),
        ("hold_before_reply_obligation", 10.0),
        ("hold_before_answer", 30.0),
        ("hold_before_peer_connected", 30.0),
        ("hold_before_committed", 30.0),
        ("hold_before_voice_intake", 30.0),
        ("hold_before_intake_ack", 30.0),
        ("hold_before_decode", 300.0),
        ("hold_after_recognition", None),
        ("hold_before_audio_publication", 300.0),
        ("hold_after_audio_publication", 300.0),
        ("hold_before_landing_report", 300.0),
    ],
)
def test_every_seam_has_a_deadline_no_longer_than_its_ceiling(
    monkeypatch: pytest.MonkeyPatch, name: SeamName, ceiling: float | None
) -> None:
    """Keep both fixed and stage-derived seam caps."""
    from therapy.voice.lifecycle_seams import (
        SEAM_DEADLINES_S,
        LifecycleSeams,
        SeamKey,
        third_device_departure_hold_s,
    )
    from therapy.voice.recovery_policy import (
        delegated_recording_observation_s,
        failed_return_observation_s,
    )

    if ceiling is not None:
        limit = ceiling
    elif name == "hold_after_recognition":
        limit = 300.0 + delegated_recording_observation_s(recover=False)
    elif name == "hold_departure_completion":
        limit = third_device_departure_hold_s()
    else:
        limit = failed_return_observation_s() + 60.0

    monkeypatch.setenv(_ENV, "1")
    assert SEAM_DEADLINES_S[name] == limit

    async def scenario() -> None:
        seams = LifecycleSeams()
        with pytest.raises(ValueError, match="deadline"):
            seams.arm(name, SeamKey(client_id=_PAGE), deadline_s=limit + 1)
        with pytest.raises(ValueError, match="deadline"):
            seams.arm(name, SeamKey(client_id=_PAGE), deadline_s=0)
        assert seams.arm(name, SeamKey(client_id=_PAGE)) == limit
        [armed] = seams.armed()
        assert 0 < armed.remaining_s <= limit

    asyncio.run(scenario())


def test_a_held_record_names_the_process_to_kill_and_the_turn_it_holds(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """C3: a worker-death carrier kills the process a barrier's `held` names, so the
    record carries that process's incarnation and pid beside the turn and session it
    holds. Reddening value: `incarnation` or `pid` absent, or another process's.
    Mutation: `_emit` drops either -> RED."""
    import os

    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    incarnation = "0123456789abcdef0123456789abcdef"
    attempt = Attempt("peer-B", None, "s-1", turn_ids=("turn-U",))

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.serve_as(incarnation)
        seams.arm("hold_before_intake_ack", SeamKey(session_id="s-1"))
        holding = asyncio.create_task(seams.hold("hold_before_intake_ack", attempt))
        for _ in range(1000):
            if seams.armed()[0].held:
                break
            await asyncio.sleep(0)
        assert [seam.held for seam in seams.armed()] == [("peer-B",)]
        seams.release("hold_before_intake_ack", SeamKey(session_id="s-1"))
        await asyncio.wait_for(holding, timeout=1.0)

    asyncio.run(scenario())
    (held,) = [fields for _, fields in events if fields.get("outcome") == "held"]
    assert {key: held.get(key) for key in ("incarnation", "pid", "session_id")} == {
        "incarnation": incarnation,
        "pid": os.getpid(),
        "session_id": "s-1",
    }
    assert held.get("turn_id") == "turn-U"


def test_one_key_cannot_arm_the_same_seam_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice.lifecycle_seams import LifecycleSeams, SeamAlreadyArmed, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("barrier", SeamKey(client_id=_PAGE))
        with pytest.raises(SeamAlreadyArmed):
            seams.arm("barrier", SeamKey(client_id=_PAGE))
        seams.arm("barrier", SeamKey(client_id="page-C"))
        seams.arm("fail_promotion", SeamKey(client_id=_PAGE))
        assert len(seams.armed()) == 3

    asyncio.run(scenario())


def test_a_cancelled_hold_lets_go_of_its_attempt(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """A torn-down departure or promoter is never kept waiting by its seam."""
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("barrier", SeamKey(client_id=_PAGE))
        holding = asyncio.create_task(
            seams.hold("barrier", Attempt("peer-B", _PAGE, None))
        )
        await asyncio.sleep(0.05)
        holding.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holding

        assert [seam.held for seam in seams.armed()] == [()]

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "held", "cancelled"]


@pytest.mark.parametrize(
    ("client_id", "session_id"), [(None, None), (_PAGE, "s-1"), ("", None)]
)
def test_a_key_names_exactly_one_page_or_session(
    client_id: str | None, session_id: str | None
) -> None:
    from therapy.voice.lifecycle_seams import SeamKey

    with pytest.raises(ValueError, match="exactly one"):
        SeamKey(client_id=client_id, session_id=session_id)


# --- Review fixes: teardown, release on disable, one announcer (S5 follow-up).


def test_removing_the_switch_releases_a_seam_that_is_holding(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """Disabling never leaves an attempt parked until the original deadline.

    Mutation: the hold stops watching the switch -> it waits out its 30 s
    deadline -> RED.
    """
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("barrier", SeamKey(client_id=_PAGE))
        holding = asyncio.create_task(
            seams.hold("barrier", Attempt("peer-B", _PAGE, None))
        )
        await asyncio.sleep(0.05)
        monkeypatch.delenv(_ENV)

        await asyncio.wait_for(holding, timeout=2.0)

        assert seams.armed() == []

    asyncio.run(scenario())
    assert _outcomes(events) == ["armed", "held", "released_by_disable"]


def test_a_held_seam_is_released_on_request_after_the_switch_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Letting go is never refused: only arming needs the switch."""
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        seams = LifecycleSeams()
        seams.arm("hold_departure_completion", SeamKey(client_id=_PAGE))
        holding = asyncio.create_task(
            seams.hold("hold_departure_completion", Attempt("peer-A", _PAGE, None))
        )
        await asyncio.sleep(0.05)
        monkeypatch.delenv(_ENV)

        released = seams.release("hold_departure_completion", SeamKey(client_id=_PAGE))
        await asyncio.wait_for(holding, timeout=1.0)

        assert released == ("peer-A",)
        assert seams.armed() == []

    asyncio.run(scenario())


def test_closing_the_registry_leaves_nothing_bound_to_its_loop(
    monkeypatch: pytest.MonkeyPatch, events: list[EventCall]
) -> None:
    """Shutdown lets go of every seam, so a later loop starts from nothing.

    Mutation: `close` keeps the armed seams -> the next loop still sees the old
    barrier and its loop-bound timer -> RED.
    """
    from therapy.voice.lifecycle_seams import Attempt, LifecycleSeams, SeamKey

    monkeypatch.setenv(_ENV, "1")
    seams = LifecycleSeams()
    attempt = Attempt("peer-B", _PAGE, None)

    async def first_loop() -> None:
        seams.arm("barrier", SeamKey(client_id=_PAGE))
        seams.arm("fail_promotion", SeamKey(session_id="s-1"))
        holding = asyncio.create_task(seams.hold("barrier", attempt))
        await asyncio.sleep(0.05)
        seams.close()
        await asyncio.wait_for(holding, timeout=1.0)

    async def next_loop() -> None:
        assert seams.armed() == []
        assert seams.fails_promotion(Attempt("peer-C", None, "s-1")) is False
        seams.arm("barrier", SeamKey(client_id=_PAGE), deadline_s=0.05)
        await asyncio.wait_for(seams.hold("barrier", attempt), timeout=1.0)

    asyncio.run(first_loop())
    asyncio.run(next_loop())
    assert _outcomes(events)[:5] == [
        "armed",
        "armed",
        "held",
        "released_on_close",
        "released_on_close",
    ]


def test_importing_the_server_app_installs_and_announces_no_seam() -> None:
    """Workers import `therapy.server.app` too (telemetry's FastAPI hook), so the
    seams belong to the serving lifespan, never to an import side effect.

    Mutation: install the routes at import again -> RED.
    """
    script = """
import json, logging, os
os.environ["THERAPY_E2E_LIFECYCLE_FAULT"] = "1"
seen = []
class Keep(logging.Handler):
    def emit(self, record):
        seen.append(getattr(record, "event_name", record.getMessage()))
broad = logging.getLogger("therapy.broad")
broad.addHandler(Keep())
broad.setLevel(logging.DEBUG)
import therapy.server.app as served
paths = sorted(str(getattr(r, "path", "")) for r in served.app.routes)
print(json.dumps({
    "routes": [p for p in paths if "lifecycle-seam" in p],
    "announced": [name for name in seen if name == "test_seam.enabled"],
}))
"""
    done = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )
    found = json.loads(done.stdout.strip().splitlines()[-1])

    assert found == {"routes": [], "announced": []}
