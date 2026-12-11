"""An obligation stays in its slot's outbox until main acks it (C2 LD21, I13).

The outbox outlives whatever happens to the slot, so a later resync (S8) has
every unacked event to replay. Replaying them is not this step's.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import cast

import pytest

from tests.utils.control_stream import WITHIN_S, ServedWorker, served_worker
from therapy.inference.protocol import Frame, ProtocolError
from therapy.voice.workers.protocol import encode_frame, read_frame
from therapy.voice.workers.service import Admission, CommandExecutor, Reply

_ACCOUNT = "owner"


def _landed(slot: str, number: int) -> dict[str, object]:
    return {
        "slot": slot,
        "v": 1,
        "session_id": "session-1",
        "landing_id": f"{slot}:{number}",
        "sequence": number,
        "assistant_turn_ids": [number],
        "client_turn_ids": [f"t{number}"],
    }


def _emit_landing(executor: CommandExecutor, slot: str, number: int) -> None:
    executor.emit("answer_landed", account_id=_ACCOUNT, body=_landed(slot, number))


def _landing_ids(executor: CommandExecutor, slot: str) -> list[object]:
    return [
        cast(Mapping[str, object], header["body"])["landing_id"]
        for header in executor.unacked(slot)
    ]


@asynccontextmanager
async def _bound_stream(
    worker: ServedWorker,
) -> AsyncGenerator[tuple[asyncio.StreamReader, asyncio.StreamWriter], None]:
    """A control stream the worker has taken a command from, so it sends events here."""
    executor = worker.service.executor
    executor.register("close_peer", lambda _header: Admission(reply=Reply("accepted")))
    reader, writer = await asyncio.open_unix_connection(worker.socket_path)
    writer.write(
        encode_frame(
            worker.envelope.stamped(
                "close_peer",
                account_id=_ACCOUNT,
                body={"slot": "bind", "expect_v": 1},
                request_id="bind",
                deadline_ms=2000,
                trace=None,
            ),
            worker_count=1,
        )
    )
    await _next_frame(reader)
    try:
        yield reader, writer
    finally:
        writer.close()


async def _next_frame(reader: asyncio.StreamReader) -> Frame:
    return await asyncio.wait_for(read_frame(reader, worker_count=1), WITHIN_S)


def _ack(worker: ServedWorker, *event_ids: list[object]) -> bytes:
    return encode_frame(
        worker.envelope.stamped(
            "ack", account_id=None, body={"event_ids": list(event_ids)}
        ),
        worker_count=1,
    )


async def _drained(executor: CommandExecutor, slot: str, left: int) -> None:
    async def poll() -> None:
        while len(executor.unacked(slot)) != left:
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), WITHIN_S)


def test_an_obligation_waits_in_its_own_slots_outbox() -> None:
    async def scenario() -> tuple[list[object], list[object], list[object]]:
        async with served_worker() as worker, _bound_stream(worker):
            executor = worker.service.executor
            _emit_landing(executor, "a", 1)
            _emit_landing(executor, "b", 2)
            _emit_landing(executor, "a", 3)
            return (
                _landing_ids(executor, "a"),
                _landing_ids(executor, "b"),
                _landing_ids(executor, "unknown"),
            )

    assert asyncio.run(scenario()) == (["a:1", "a:3"], ["b:2"], [])


def test_a_plain_event_is_never_kept() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _bound_stream(worker):
            executor = worker.service.executor
            executor.emit(
                "pipeline_ended", account_id=_ACCOUNT, body={"slot": "a", "v": 1}
            )
            return list(executor.unacked("a"))

    assert asyncio.run(scenario()) == []


def test_an_ack_clears_only_what_it_names() -> None:
    async def scenario() -> tuple[list[object], list[object]]:
        async with served_worker() as worker, _bound_stream(worker) as (_, writer):
            executor = worker.service.executor
            for number, slot in enumerate("aba", start=1):
                _emit_landing(executor, slot, number)
            incarnation = worker.envelope.incarnation
            writer.write(_ack(worker, [incarnation, 1], [incarnation, 2]))
            await _drained(executor, "a", 1)
            await _drained(executor, "b", 0)
            return _landing_ids(executor, "a"), _landing_ids(executor, "b")

    assert asyncio.run(scenario()) == (["a:3"], [])


def test_an_ack_for_an_earlier_incarnation_clears_nothing() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _bound_stream(worker) as (_, writer):
            executor = worker.service.executor
            _emit_landing(executor, "a", 1)
            incarnation = worker.envelope.incarnation
            writer.write(_ack(worker, ["c" * 32, 1]))
            # Sent after: once this one lands, the foreign ack has been read.
            _emit_landing(executor, "b", 2)
            writer.write(_ack(worker, [incarnation, 2]))
            await _drained(executor, "b", 0)
            return _landing_ids(executor, "a")

    assert asyncio.run(scenario()) == ["a:1"]


def test_an_ack_from_another_boot_clears_nothing() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _bound_stream(worker) as (_, writer):
            executor = worker.service.executor
            _emit_landing(executor, "a", 1)
            incarnation = worker.envelope.incarnation
            foreign = worker.envelope.stamped(
                "ack", account_id=None, body={"event_ids": [[incarnation, 1]]}
            )
            writer.write(encode_frame({**foreign, "boot_id": "c" * 32}, worker_count=1))
            _emit_landing(executor, "b", 2)
            writer.write(_ack(worker, [incarnation, 2]))
            await _drained(executor, "b", 0)
            return _landing_ids(executor, "a")

    assert asyncio.run(scenario()) == ["a:1"]


def test_an_outbox_outlives_the_end_of_its_slot() -> None:
    """A slot that is RETIRED by the time of a resync still owes main its events."""

    async def scenario() -> list[object]:
        async with served_worker() as worker, _bound_stream(worker):
            executor = worker.service.executor
            _emit_landing(executor, "a", 1)
            executor.emit(
                "pipeline_ended", account_id=_ACCOUNT, body={"slot": "a", "v": 2}
            )
            return _landing_ids(executor, "a")

    assert asyncio.run(scenario()) == ["a:1"]


def test_events_share_one_gap_free_sequence_and_obligations_their_own_count() -> None:
    async def scenario() -> list[tuple[object, object, object]]:
        async with served_worker() as worker:
            async with _bound_stream(worker) as (reader, _):
                executor = worker.service.executor
                _emit_landing(executor, "a", 1)
                executor.emit(
                    "pipeline_ended", account_id=_ACCOUNT, body={"slot": "a", "v": 2}
                )
                _emit_landing(executor, "b", 2)
                frames = [await _next_frame(reader) for _ in range(3)]
                return [
                    (
                        frame.header["type"],
                        frame.header["seq"],
                        frame.header.get("event_id"),
                    )
                    for frame in frames
                ]

    outcome = asyncio.run(scenario())

    assert [(kind, seq) for kind, seq, _ in outcome] == [
        ("answer_landed", 1),
        ("pipeline_ended", 2),
        ("answer_landed", 3),
    ]
    assert [cast(list[object], outcome[0][2])[1], outcome[1][2]] == [1, None]
    assert cast(list[object], outcome[2][2])[1] == 2


def test_an_event_the_contract_refuses_takes_no_seq_and_no_outbox_place() -> None:
    async def scenario() -> tuple[list[object], object]:
        async with served_worker() as worker:
            async with _bound_stream(worker) as (reader, _):
                executor = worker.service.executor
                with pytest.raises(ProtocolError):
                    executor.emit(
                        "answer_landed", account_id=_ACCOUNT, body={"slot": "a"}
                    )
                _emit_landing(executor, "a", 1)
                sent = await _next_frame(reader)
                return _landing_ids(executor, "a"), sent.header["seq"]

    assert asyncio.run(scenario()) == (["a:1"], 1)
