"""Executor admission is not evidence about a native decode."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import Context
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, Mock

import pytest

from therapy.inference import service
from therapy.inference.decode_progress import WEDGED_NOTICE_S, decode_checkpoint
from therapy.inference.service import (
    HangSettings,
    InferenceService,
    _Connection,  # pyright: ignore[reportPrivateUsage]
    _DecodeJob,  # pyright: ignore[reportPrivateUsage]
)
from therapy.inference.types import DecodedUtterance

type Case = Literal[
    "admission", "queue_expired", "executor_expired", "progress", "replay", "total",
    "late_observation", "delivery_expired",
]


def test_executor_admission_cannot_exhaust_the_native_decode_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case="admission"))


@pytest.mark.parametrize("case", ["queue_expired", "executor_expired"])
def test_admission_expiry_proves_the_decoder_did_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case: Literal["queue_expired", "executor_expired"],
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case=case))


def test_progressing_decode_finishes_past_the_old_wall_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case="progress"))


def test_old_checkpoints_cannot_postpone_the_decode_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case="replay"))


def test_even_regular_checkpoints_cannot_postpone_the_total_attempt_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case="total"))


@pytest.mark.parametrize("case", ["late_observation", "delivery_expired"])
def test_a_timely_native_result_survives_a_late_loop_read_within_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case: Literal["late_observation", "delivery_expired"],
) -> None:
    asyncio.run(_exercise_decode(tmp_path, monkeypatch, case=case))


async def _exercise_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, case: Case
) -> None:
    loop = asyncio.get_running_loop()
    now = 0.0
    timers: list[tuple[asyncio.TimerHandle, Callable[[], None]]] = []

    def call_later(
        delay: float,
        callback: Callable[..., None],
        *args: object,
        context: Context | None = None,
    ) -> asyncio.TimerHandle:
        def call() -> None:
            callback(*args)

        handle = asyncio.TimerHandle(now + delay, call, (), loop, context=context)
        timers.append((handle, call))
        return handle

    monkeypatch.setattr(loop, "call_later", call_later)

    def acknowledge_immediately(callback: Callable[[], None]) -> asyncio.Handle:
        callback()
        return asyncio.Handle(callback, (), loop)

    monkeypatch.setattr(loop, "call_soon_threadsafe", acknowledge_immediately)
    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: now))
    hang = HangSettings()
    inference = InferenceService(tmp_path / "inference.sock", hang=hang)
    terminate = AsyncMock()
    monkeypatch.setattr(inference, "_end_wedged", terminate)
    observed: list[tuple[str, object, object]] = []

    def report(name: str, **fields: object) -> None:
        observed.append((name, fields.get("outcome"), fields.get("reason")))

    monkeypatch.setattr(service, "emit_event", report)
    connection: _Connection = Mock(spec=_Connection)
    connection.request_ids = {"request"}
    send = AsyncMock()
    monkeypatch.setattr(connection, "send", send)
    payload = bytes(2 * round(16_000 * 4.39))
    job = _DecodeJob(
        request_id="request", account_id="default", session_id=None,
        priority="live_stt", enqueued_at=now, deadline_at=240.0, attempt_s=120.0,
        connection=connection, order=1, due_at=now, waiting_since=now,
        no_speech=0.6, language=None, payload=payload,
    )
    decoder_entered = False

    def advance(to: float) -> None:
        nonlocal now
        now = to
        while True:
            ready = [entry for entry in timers if entry[0].when() <= now]
            if not ready:
                break
            for handle, invoke in ready:
                timers.remove((handle, invoke))
                if not handle.cancelled():
                    invoke()

    def decode(*_args: object) -> DecodedUtterance:
        nonlocal decoder_entered
        decoder_entered = True
        if case in ("late_observation", "delivery_expired"):
            began = now
            assert job.attempt_s is not None
            # Two timely checkpoints divide the long attempt into thirds.
            for phase in (1, 2):
                advance(began + phase * job.attempt_s / 3)
                decode_checkpoint("segment")()
            advance(job.deadline_at - WEDGED_NOTICE_S)
        elif case != "admission":
            # Window: decoder entry through a segment after the old bound.
            # RED: an inference.wedged verdict despite earlier checkpoints.
            encode_done = decode_checkpoint("encode")
            first_fallback_done = decode_checkpoint("fallback")
            advance(40.0)
            first_fallback_done()
            # This receipt is out of order; it must not renew the budget.
            encode_done()
            fallback_done = decode_checkpoint("fallback")
            advance(hang.decode_bound_s(4.39) + 1.0)
            if case == "replay":
                first_fallback_done()
                encode_done()
                # Window: the accepted receipt until its own silence limit.
                # RED: no verdict, or a transcript, after replaying stale receipts.
                advance(40.0 + hang.decode_bound_s(4.39))
            else:
                fallback_done()
                decode_checkpoint("segment")()
                if case == "total":
                    # Window: decode entry through its finite total allowance.
                    # RED: a fresh checkpoint allows output beyond the total.
                    advance(100.0)
                    decode_checkpoint("segment")()
                    advance(120.0)
        return DecodedUtterance(
            text="heard", language="en", language_probability=1.0,
            segments=1, implausible=0, rejected=False,
        )

    monkeypatch.setattr(inference, "_decoder", decode)

    async def admit[T](call: Callable[..., T], *args: object) -> T:
        # Window: submit through 1 s after the old bound, before decoder entry.
        # RED: one inference.wedged verdict in that window.
        if case == "admission":
            advance(hang.decode_bound_s(4.39) + 1.0)
            assert not decoder_entered
        elif case == "executor_expired":
            advance(job.admission_deadline_at)
        elif case in ("late_observation", "delivery_expired"):
            advance(job.admission_deadline_at - WEDGED_NOTICE_S / 2)
            result = call(*args)
            # Observation occurs after completion, on either side of delivery's limit.
            advance(job.deadline_at + WEDGED_NOTICE_S * (1 if case == "delivery_expired" else 0.25))
            return result
        return call(*args)

    monkeypatch.setattr(asyncio, "to_thread", admit)
    if case == "queue_expired":
        advance(job.admission_deadline_at)
    await inference._serve_decode(job)  # pyright: ignore[reportPrivateUsage]
    verdicts = [record for record in observed if record[0] == "inference.wedged"]
    if case in ("queue_expired", "executor_expired"):
        assert not decoder_entered
        assert verdicts == []
        assert send.await_args is not None
        assert send.await_args.args[0] == {
            "type": "error", "id": "request", "kind": "admission_deadline",
        }
        return
    assert decoder_entered
    if case in ("replay", "total"):
        reason = "progress_unobserved_deadline" if case == "replay" else "total_attempt_budget"
        assert verdicts == [("inference.wedged", "budget_exhausted", reason)], observed
        assert send.await_count == 0
        assert terminate.await_count == 1
    else:
        assert verdicts == [], observed
        if case == "delivery_expired":
            assert send.await_count == 0, "native success was rewritten as a late deadline reply"
            assert ("inference.request", "delivery_expired", None) in observed
            return
        assert send.await_args is not None
        if case == "late_observation":
            assert send.await_args.args[0]["type"] == "transcript", "loop lag misclassified native success"
        assert send.await_args.args[0]["text"] == "heard"
