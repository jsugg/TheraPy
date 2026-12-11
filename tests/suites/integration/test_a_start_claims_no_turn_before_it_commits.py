"""A built start waiting for its commit leaves stored turns to the conversation.

C2 R1, preflight list 2, row 3. While B waits for main, A is still LIVE: a stored
turn B claimed there would be queued for a pipeline that is not running. The real
`run_bot`, in test mode. Mutation: start the intake scheduler before the commit ->
B claims the turn while it waits -> RED, because the turn is taken, and because the
first scan, whose thread was queued before the commit's, comes first.

Container-only, as the pipecat stack is (see `test_voice_turn_pipeline.py`).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.suites.integration.test_a_failed_second_start_leaves_the_first_pipeline_its_session import (
    _Connection,  # pyright: ignore[reportPrivateUsage]
    _Runners,  # pyright: ignore[reportPrivateUsage]
    _Transport,  # pyright: ignore[reportPrivateUsage]
)
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.memory.store import VoiceIntakeRecord
from therapy.observability.model import WorkloadClass
from therapy.observability.telemetry import run_in_thread
from therapy.voice.promotion import Promotion, promoting

_WITHIN_S = 10.0
#: Enough loop turns for a scheduler that was started to have queued its first scan.
_SETTLING_TURNS = 20


def test_a_stored_turn_stays_pending_until_its_start_has_committed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners()
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    order: list[str] = []
    real_scan = MemoryStore.claim_pending_voice_intakes
    real_commit = MemoryStore.commit_session_lease

    def scan(self: MemoryStore, *args: Any, **kwargs: Any) -> list[VoiceIntakeRecord]:
        order.append("scan")
        return real_scan(self, *args, **kwargs)

    def commit(self: MemoryStore, session_id: str, lease_g: int) -> bool:
        order.append("commit")
        return real_commit(self, session_id, lease_g)

    monkeypatch.setattr(MemoryStore, "claim_pending_voice_intakes", scan)
    monkeypatch.setattr(MemoryStore, "commit_session_lease", commit)
    store = MemoryStore()
    session_id = store.create_session()
    turn_id = "stored-before-the-commit"
    store.accept_voice_intake(
        session_id, turn_id, b"\x10\x27\xf0\xd8" * 800, 16_000, persona="luna"
    )

    async def state_of_the_turn() -> str | None:
        intake = await asyncio.to_thread(
            MemoryStore().voice_intake, turn_id, include_pcm=False
        )
        return None if intake is None else intake.state

    async def scenario() -> tuple[str | None, str | None]:
        promotion = Promotion()
        with promoting(promotion):
            running = asyncio.create_task(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection("waiting-pipeline")),
                    resume_session_id=session_id,
                    resume_session_resolved=True,
                )
            )
        assert await asyncio.wait_for(promotion.until_built(), _WITHIN_S) is None
        # The scan runs on this pool, so one started by now has reached its thread.
        for _ in range(_SETTLING_TURNS):
            await asyncio.sleep(0)
        await run_in_thread(WorkloadClass.REALTIME, lambda: None)
        while_waiting = await state_of_the_turn()

        promotion.commit()
        runner = await asyncio.wait_for(runners.first_running(), _WITHIN_S)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _WITHIN_S
        while (state := await state_of_the_turn()) == "pending_transcription":
            assert loop.time() < deadline, "the committed start never claimed the turn"
            await asyncio.sleep(0.01)
        runner.stop.set()
        await asyncio.wait_for(running, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return while_waiting, state

    while_waiting, after_commit = asyncio.run(scenario())

    print(
        f"[intake] while_waiting={while_waiting} after_commit={after_commit} "
        f"order={order[:3]}"
    )
    assert while_waiting == "pending_transcription", "claimed before the commit"
    assert after_commit == "transcribing"
    assert order[:2] == ["commit", "scan"], "the first scan beat the commit"
