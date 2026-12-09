"""A runner that wraps `run_bot` says so, and commits as the default runner does.

C2 R1. `run_bot` inside a wrapper reads the promotion from its context and waits to
be told, so the gateway has to treat it as the default runner, which reports its
build. The real `run_bot`, in test mode, through the real gateway. Mutation: drop
the decision -> the pipeline never starts running.

Container-only, as the pipecat stack is (see `test_voice_turn_pipeline.py`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.suites.integration.test_a_failed_second_start_leaves_the_first_pipeline_its_session import (
    _Runners,  # pyright: ignore[reportPrivateUsage]
    _Transport,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_pipecat_runtime import (
    FakeRequestHandler,
    promoted,
)
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.runtime import Connection, PipecatVoiceGateway
from therapy.memory import MemoryStore
from therapy.voice import attention
from therapy.voice.contracts import SessionTarget, WebRTCOffer

_WITHIN_S = 10.0


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


def test_a_runner_wrapping_run_bot_commits_and_runs(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners()
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    store = MemoryStore()
    session_id = store.create_session()

    async def run_pipeline(connection: Connection, target: SessionTarget) -> None:
        await pipeline.run_bot(
            cast(SmallWebRTCConnection, connection),
            resume_session_id=target.session_id,
            resume_session_resolved=True,
        )

    async def scenario() -> int:
        handler = FakeRequestHandler()
        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=run_pipeline,
            runner_reports_its_build=True,
            cancel_timeout=2.0,
        )
        await gateway.negotiate(
            WebRTCOffer(sdp="wrapped", type="offer"),
            SessionTarget(session_id=session_id, new_session=False),
        )
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        runner = await asyncio.wait_for(runners.first_running(), _WITHIN_S)
        lease = await asyncio.to_thread(store.session_lease, session_id)
        runner.stop.set()
        await gateway.close()
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return lease

    lease = asyncio.run(scenario())

    print(f"[wrapped] lease={lease}")
    assert lease > 0, "the wrapped run_bot ran without its commit"
