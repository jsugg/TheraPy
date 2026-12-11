from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from therapy.observability.model import WorkloadClass
from therapy.voice import push
from therapy.voice.push import Attendance, Landing, PushLedger


@pytest.mark.parametrize("window", ["before_send", "executor_queue"])
@pytest.mark.parametrize("unseen_answer", [False, True])
def test_a_shown_answer_is_rechecked_at_send_time(
    monkeypatch: pytest.MonkeyPatch, window: str, unseen_answer: bool
) -> None:
    sends: list[str] = []

    def notify(session: str) -> int:
        sends.append(session)
        return 1

    async def scenario() -> None:
        waiting = asyncio.Event()
        release = asyncio.Event()
        called = asyncio.Event()

        async def hold(_landing: Landing) -> None:
            waiting.set()
            await release.wait()

        async def queued(
            workload: WorkloadClass, send: Callable[[str], int | None], session: str
        ) -> int | None:
            assert workload is WorkloadClass.BACKGROUND
            waiting.set()
            await release.wait()
            result = await asyncio.to_thread(send, session)
            called.set()
            return result

        if window == "executor_queue":
            monkeypatch.setattr(push, "run_in_thread", queued)
        ledger = PushLedger(
            notify, before_send=hold if window == "before_send" else None
        )
        first = Landing("old-page", 1, "session", assistant_turn_ids=(7,))
        second = Landing("old-page", 2, "session", assistant_turn_ids=(8,))
        ledger.land(first, Attendance(showing=("page",)))
        if unseen_answer:
            ledger.land(second, Attendance(showing=("page",)))
        ledger.departing("old-page", quiet=True)
        await asyncio.wait_for(waiting.wait(), 2.0)
        assert ledger.landings("old-page")[0].pushed
        ledger.shown(first.landing_id, by="page")
        assert ledger.landings("old-page")[0].acked
        release.set()
        await asyncio.wait_for(ledger.settled("old-page"), 2.0)
        if window == "executor_queue":
            assert called.is_set(), "the executor must reach the send callback"
        assert sends == (["session"] if unseen_answer else [])
        ledger.departed("old-page")
        ledger.departing("old-page", quiet=True)
        await asyncio.wait_for(ledger.settled("old-page"), 2.0)
        assert sends == (["session"] if unseen_answer else [])
        await ledger.close(1.0)

    asyncio.run(scenario())
