"""Every gateway lifecycle event names the connection it is about (C2 S2).

Two conversations can be in flight at once — one leaving, one arriving — and a
lifecycle carrier has to tell from the log alone which of them a promotion or a
retirement belonged to. Asserted on the formatted line, not the call: the
broad-log allowlist drops any field it does not name. Driven through the
adapter's vendor doubles, so it needs no browser and no real peer.

Symbols this step adds are imported inside the tests that need them, so each
test reds on its own before the step instead of the module failing to collect.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from typing import cast, get_args

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
    FakeRequestHandler,
    make_gateway,
    promoted,
)
from therapy.integrations.pipecat import runtime as runtime_module
from therapy.integrations.pipecat.runtime import Connection
from therapy.voice import attention
from therapy.voice.contracts import SessionTarget, WebRTCOffer

# 32 hex digits: the log keeps a session id only when it parses as a UUID.
_SESSION = "0123456789abcdef0123456789abcdef"
_OTHER_SESSION = "fedcba9876543210fedcba9876543210"
_PROMOTION_STEPS = frozenset({"armed", "state", "promoted", "timed_out", "loop_drift"})


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


def _records(stream: io.StringIO, *, since: int = 0) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines()[since:]:
        record: object = json.loads(line)
        if isinstance(record, dict):
            found.append(cast("dict[str, object]", record))
    return found


def _named(records: list[dict[str, object]], name: str) -> list[dict[str, object]]:
    return [record for record in records if record.get("event.name") == name]


def _mark(stream: io.StringIO) -> int:
    return len(stream.getvalue().splitlines())


def _resumed(session_id: str | None) -> SessionTarget:
    return SessionTarget(session_id=session_id, new_session=session_id is None)


async def _idle_pipeline(connection: Connection, target: SessionTarget) -> None:
    del connection, target
    await asyncio.Event().wait()


def test_every_promotion_step_names_the_peer_it_watched(
    broad_log: io.StringIO, monkeypatch: pytest.MonkeyPatch
) -> None:
    """armed/state/promoted on a connect, timed_out on a reap, loop_drift on a
    promoter that found its gateway closed before its first poll."""
    watched: list[tuple[str, list[dict[str, object]]]] = []

    def steps_since(mark: int) -> list[dict[str, object]]:
        return _named(_records(broad_log, since=mark), "voice.peer_promotion")

    async def scenario() -> None:
        mark = _mark(broad_log)
        gateway = make_gateway(FakeRequestHandler(), _idle_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp="promoted", type="offer"), _resumed(_SESSION)
        )
        await promoted(gateway)
        await gateway.close()
        watched.append((live.pc_id, steps_since(mark)))

        monkeypatch.setattr(runtime_module, "_PENDING_PEER_BUDGET_S", 0.05)
        mark = _mark(broad_log)
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        reaping = make_gateway(handler, _idle_pipeline)
        reaped = await reaping.negotiate(
            WebRTCOffer(sdp="reaped", type="offer"), _resumed(None)
        )
        await promoted(reaping)
        await reaping.close()
        watched.append((reaped.pc_id, steps_since(mark)))

        mark = _mark(broad_log)
        closed = make_gateway(FakeRequestHandler(), _idle_pipeline)
        await closed.close()
        orphan = FakeConnection(pc_id="peer-orphan")
        closed._pending = cast(Connection, orphan)  # pyright: ignore[reportPrivateUsage]
        closed._pending_connected = asyncio.Event()  # pyright: ignore[reportPrivateUsage]
        await closed._promote_pending()  # pyright: ignore[reportPrivateUsage]
        watched.append((orphan.pc_id, steps_since(mark)))

    asyncio.run(scenario())

    print(f"[promotion] {watched}")
    seen: set[object] = set()
    for peer, steps in watched:
        assert steps, f"no promotion step was recorded for {peer}"
        unnamed = [step for step in steps if step.get("pc_id") != peer]
        assert not unnamed, f"promotion steps without pc_id={peer}: {unnamed}"
        seen.update(step.get("operation") for step in steps)
    assert seen == _PROMOTION_STEPS, f"never exercised: {_PROMOTION_STEPS - seen}"


@pytest.mark.parametrize(
    ("ending", "cause"),
    [
        ("disconnect", "disconnect"),
        ("owner_left", "owner_left"),
        ("shutdown", "shutdown"),
    ],
)
def test_a_retirement_names_the_conversation_and_why_it_ended(
    broad_log: io.StringIO, ending: str, cause: str
) -> None:
    async def scenario() -> str:
        gateway = make_gateway(FakeRequestHandler(), _idle_pipeline)
        live = await gateway.negotiate(
            WebRTCOffer(sdp=f"retire-{ending}", type="offer"), _resumed(_SESSION)
        )
        await promoted(gateway)
        if ending == "disconnect":
            assert await gateway.disconnect(live.pc_id)
        elif ending == "owner_left":
            assert await gateway.disconnect(None, owner_left=True)
        await gateway.close()
        return live.pc_id

    pc_id = asyncio.run(scenario())

    (retirement,) = _named(_records(broad_log), "voice.retirement")
    print(f"[retirement] {retirement}")
    assert retirement["pc_id"] == pc_id
    assert retirement["session_id"] == _SESSION
    assert retirement["cause"] == cause
    assert "replaced_by_pc_id" not in retirement, "nothing replaced this conversation"


@pytest.mark.parametrize(
    ("next_session", "cause"),
    [
        (None, "preempted"),
        (_OTHER_SESSION, "preempted"),
        (_SESSION, "same_session"),
    ],
)
def test_a_replaced_conversation_names_the_connection_that_replaced_it(
    broad_log: io.StringIO, next_session: str | None, cause: str
) -> None:
    async def scenario() -> tuple[str, str]:
        gateway = make_gateway(FakeRequestHandler(), _idle_pipeline)
        first = await gateway.negotiate(
            WebRTCOffer(sdp="first", type="offer"), _resumed(_SESSION)
        )
        await promoted(gateway)
        second = await gateway.negotiate(
            WebRTCOffer(sdp="second", type="offer"), _resumed(next_session)
        )
        await promoted(gateway)
        await gateway.close()
        return first.pc_id, second.pc_id

    first, second = asyncio.run(scenario())

    retirements = _named(_records(broad_log), "voice.retirement")
    print(f"[replacement] {retirements}")
    (replaced,) = [record for record in retirements if record.get("pc_id") == first]
    assert replaced["session_id"] == _SESSION
    assert replaced["cause"] == cause
    assert replaced["replaced_by_pc_id"] == second


def test_the_runtime_and_the_log_agree_on_every_retirement_cause() -> None:
    from therapy.integrations.pipecat.runtime import RetirementCause
    from therapy.observability.logging import RETIREMENT_CAUSES

    causes = set(cast("tuple[str, ...]", get_args(RetirementCause.__value__)))
    assert causes == RETIREMENT_CAUSES, causes ^ RETIREMENT_CAUSES


def test_readiness_counts_follow_one_conversation_through_its_lane() -> None:
    """free -> attempt -> held -> departing -> free (C2 H7)."""
    from therapy.voice.contracts import LaneCounts

    async def scenario() -> list[LaneCounts]:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
            register_owner_left_deliver,
        )

        release = asyncio.Event()

        async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
            del target

            async def deliver() -> None:
                await release.wait()

            register_owed_turns_query(
                connection,
                lambda: OwedTurns(admitting=frozenset(), answering=frozenset({"t"})),
            )
            register_owner_left_deliver(connection, deliver)
            await asyncio.Event().wait()

        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        gateway = make_gateway(handler, run_pipeline)
        seen = [gateway.lane_counts()]
        live = await gateway.negotiate(
            WebRTCOffer(sdp="lanes", type="offer"), _resumed(_SESSION)
        )
        seen.append(gateway.lane_counts())
        peer = handler.connections[live.pc_id].pc
        assert isinstance(peer, FakePeerEmits)
        peer.connect()
        await promoted(gateway)
        seen.append(gateway.lane_counts())
        assert await gateway.disconnect(live.pc_id)
        seen.append(gateway.lane_counts())
        departure = gateway._departures[live.pc_id]  # pyright: ignore[reportPrivateUsage]
        assert departure.work is not None
        release.set()
        await asyncio.wait_for(asyncio.shield(departure.work), timeout=1.0)
        seen.append(gateway.lane_counts())
        await gateway.close()
        return seen

    assert asyncio.run(scenario()) == [
        LaneCounts(held=False, attempts=0, departures=0),
        LaneCounts(held=False, attempts=1, departures=0),
        LaneCounts(held=True, attempts=0, departures=0),
        LaneCounts(held=False, attempts=0, departures=1),
        LaneCounts(held=False, attempts=0, departures=0),
    ]
