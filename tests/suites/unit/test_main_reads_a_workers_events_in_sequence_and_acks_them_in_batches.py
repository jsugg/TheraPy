"""Main reads a worker's events in sequence and acks them in batches (C2 §3, LD21).

`seq` is per incarnation and gap-free, so a gap is a lost event: it is reported
once, and nothing past it is applied or acked, leaving it to the resync (S8) to
recover. An obligation is acked only once it has been applied. A frame the check
rejects counts for nothing at all, the command it answers included.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import pytest

from tests.utils.control_stream import WITHIN_S, ServedWorker, served_worker
from therapy.inference.protocol import Frame
from therapy.voice.workers.client import Intent, WorkerControl
from therapy.voice.workers.protocol import (
    MAX_EVENT_IDS,
    ControlEnvelope,
    encode_frame,
    read_frame,
)
from therapy.voice.workers.service import Admission, Reply

_ACCOUNT = "owner"
_SLOT_REPORT = {"slot": "a", "v": 1}


def _landed(number: int) -> dict[str, object]:
    return {
        **_SLOT_REPORT,
        "session_id": "session-1",
        "landing_id": f"a:{number}",
        "sequence": number,
        "assistant_turn_ids": [number],
        "client_turn_ids": [f"t{number}"],
    }


class _ScriptedWorker:
    """A peer writing exactly the frames a test gives it, and keeping what it reads."""

    def __init__(self, path: Path, envelope: ControlEnvelope) -> None:
        self.path = path
        self._envelope = envelope
        self.received: asyncio.Queue[Frame] = asyncio.Queue()
        self._writer: asyncio.StreamWriter | None = None
        self._connected = asyncio.Event()

    async def serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._writer = writer
        self._connected.set()
        while True:
            self.received.put_nowait(await read_frame(reader, worker_count=1))

    async def send(self, *frames: bytes) -> None:
        await asyncio.wait_for(self._connected.wait(), WITHIN_S)
        assert self._writer is not None
        self._writer.write(b"".join(frames))
        await self._writer.drain()

    def answering(self, command: Frame) -> bytes:
        return encode_frame(
            self._envelope.stamped(
                "accepted",
                account_id=_ACCOUNT,
                body={},
                request_id=command.header["request_id"],
            ),
            worker_count=1,
        )

    def departure(self, command: Frame, seq: int) -> bytes:
        return encode_frame(
            self._envelope.stamped(
                "departure_started",
                account_id=_ACCOUNT,
                body={**_SLOT_REPORT, "cause": "preempted", "quiet": False},
                seq=seq,
                event_id=[self._envelope.incarnation, seq],
                request_id=command.header["request_id"],
            ),
            worker_count=1,
        )

    def event(self, seq: int) -> bytes:
        return encode_frame(
            self._envelope.stamped(
                "pipeline_ended", account_id=_ACCOUNT, body=_SLOT_REPORT, seq=seq
            ),
            worker_count=1,
        )

    def obligation(self, seq: int) -> bytes:
        return encode_frame(
            self._envelope.stamped(
                "answer_landed",
                account_id=_ACCOUNT,
                body=_landed(seq),
                seq=seq,
                event_id=[self._envelope.incarnation, seq],
            ),
            worker_count=1,
        )


class _Applied:
    """What main applied, in order, and the gaps it was told about."""

    def __init__(self) -> None:
        self.seqs: list[object] = []
        self.gaps: list[tuple[int, int]] = []
        self._changed = asyncio.Event()

    def on_event(self, frame: Frame) -> None:
        self.seqs.append(frame.header["seq"])
        self._changed.set()

    def on_seq_gap(self, expected: int, received: int) -> None:
        self.gaps.append((expected, received))
        self._changed.set()

    async def reached(self, count: int) -> None:
        async def changes() -> None:
            while len(self.seqs) + len(self.gaps) < count:
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(changes(), WITHIN_S)


@asynccontextmanager
async def _scripted_stream(
    worker: ServedWorker, applied: _Applied, **overrides: object
) -> AsyncGenerator[tuple[_ScriptedWorker, WorkerControl], None]:
    path = worker.socket_path.with_name("scripted.sock")
    script = _ScriptedWorker(path, worker.envelope)
    server = await asyncio.start_unix_server(script.serve, path=str(path))
    control = WorkerControl(
        path,
        envelope=worker.envelope,
        worker_count=1,
        on_event=applied.on_event,
        on_seq_gap=applied.on_seq_gap,
        **overrides,  # pyright: ignore[reportArgumentType]
    )
    await control.connect()
    try:
        yield script, control
    finally:
        await control.close()
        server.close()


async def _next_received(script: _ScriptedWorker) -> Frame:
    return await asyncio.wait_for(script.received.get(), WITHIN_S)


async def _round_trip(script: _ScriptedWorker, control: WorkerControl) -> Frame:
    """One command there and back: on a FIFO stream, all sent before it has been read."""
    pending = control.submit(Intent("slot_status", _ACCOUNT, {"slot": "a"}))
    received = await _next_received(script)
    await script.send(script.answering(received))
    await asyncio.wait_for(pending, WITHIN_S)
    return received


def _event_ids(frame: Frame) -> object:
    assert frame.header["type"] == "ack"
    return cast(Mapping[str, object], frame.header["body"])["event_ids"]


def test_events_are_applied_in_sequence() -> None:
    async def scenario() -> tuple[list[object], list[tuple[int, int]]]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied) as (script, _):
                await script.send(*(script.event(seq) for seq in (1, 2, 3)))
                await applied.reached(3)
        return applied.seqs, applied.gaps

    assert asyncio.run(scenario()) == ([1, 2, 3], [])


def test_a_gap_is_reported_once_and_nothing_past_it_is_applied_or_acked() -> None:
    async def scenario() -> tuple[list[object], list[tuple[int, int]], object, object]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied, ack_window_s=0.0) as (
                script,
                control,
            ):
                await script.send(
                    script.obligation(1),
                    script.obligation(3),
                    script.obligation(4),
                    script.event(5),
                )
                await applied.reached(2)
                acked = _event_ids(await _next_received(script))
                await _round_trip(script, control)
                # An ack owed from the stream above would be ahead of this command.
                after_the_gap = await _round_trip(script, control)
                return applied.seqs, applied.gaps, acked, after_the_gap.header["type"]

    seqs, gaps, acked, after_the_gap = asyncio.run(scenario())

    assert seqs == [1]
    assert gaps == [(2, 3)]
    assert [
        cast(list[object], event_id)[1] for event_id in cast(list[object], acked)
    ] == [1]
    assert after_the_gap == "slot_status"


@pytest.mark.parametrize(
    ("in_sequence_first", "rejected_seq"),
    [(0, 2), (1, 1)],
    ids=["past_a_gap", "seen_before"],
)
def test_a_reply_the_sequence_check_rejects_settles_and_frees_nothing(
    in_sequence_first: int, rejected_seq: int
) -> None:
    """`departure_started` is both: rejected as an event, it answers nothing either."""

    async def scenario() -> tuple[object, bool, bool, list[object]]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied) as (script, control):
                retired = control.submit(
                    Intent(
                        "retire",
                        _ACCOUNT,
                        {
                            "slot": "a",
                            "expect_state": "committed",
                            "cause": "preempted",
                            "named_turn_ids": [],
                            "replaced_by_pc_id": None,
                        },
                    )
                )
                held = control.submit(
                    Intent(
                        "cancel",
                        _ACCOUNT,
                        {"slot": "a", "expect_state": "non_terminal"},
                    )
                )
                command = await _next_received(script)
                earlier = [script.event(seq + 1) for seq in range(in_sequence_first)]
                await script.send(*earlier, script.departure(command, rejected_seq))
                # The next command out: a drained `cancel` would be ahead of it.
                next_on_the_wire = await _round_trip(script, control)
                return (
                    next_on_the_wire.header["type"],
                    retired.done(),
                    held.done(),
                    applied.seqs,
                )

    next_on_the_wire, settled, drained, seqs = asyncio.run(scenario())

    assert next_on_the_wire == "slot_status"
    assert not settled
    assert not drained
    assert seqs == list(range(1, in_sequence_first + 1))


def test_an_event_seen_twice_is_applied_once() -> None:
    async def scenario() -> list[object]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied) as (script, _):
                await script.send(script.event(1), script.event(1), script.event(2))
                await applied.reached(2)
        return applied.seqs

    assert asyncio.run(scenario()) == [1, 2]


def test_a_burst_of_obligations_is_acked_in_one_message() -> None:
    async def scenario() -> tuple[object, list[list[object]]]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied) as (script, _):
                await script.send(*(script.obligation(seq) for seq in (1, 2, 3)))
                await applied.reached(3)
                batch = await _next_received(script)
                incarnation = worker.envelope.incarnation
                return _event_ids(batch), [[incarnation, n] for n in (1, 2, 3)]

    acked, expected = asyncio.run(scenario())

    assert acked == expected


def test_a_full_batch_goes_out_without_waiting_for_its_window() -> None:
    async def scenario() -> tuple[int, int]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied, ack_window_s=60.0) as (
                script,
                _,
            ):
                count = MAX_EVENT_IDS + 1
                await script.send(*(script.obligation(n + 1) for n in range(count)))
                await applied.reached(count)
                full = _event_ids(await _next_received(script))
                assert isinstance(full, list)
                return len(cast(list[object], full)), script.received.qsize()

    assert asyncio.run(scenario()) == (MAX_EVENT_IDS, 0)


def test_a_plain_event_is_never_acked() -> None:
    async def scenario() -> list[object]:
        applied = _Applied()
        async with served_worker() as worker:
            async with _scripted_stream(worker, applied, ack_window_s=0.0) as (
                script,
                _,
            ):
                await script.send(script.event(1), script.obligation(2))
                await applied.reached(2)
                return cast(list[object], _event_ids(await _next_received(script)))

    acked = asyncio.run(scenario())

    assert [event_id[1] for event_id in cast(list[list[object]], acked)] == [2]


def test_an_obligation_that_answers_a_command_is_applied_acked_and_answered() -> None:
    """`retire` -> `departure_started`: one frame is both the reply and the event."""

    async def scenario() -> tuple[Frame, list[object]]:
        applied = _Applied()
        async with served_worker() as worker:
            executor = worker.service.executor
            executor.register(
                "retire",
                lambda _header: Admission(
                    reply=Reply(
                        "departure_started",
                        {"slot": "a", "v": 2, "cause": "preempted", "quiet": False},
                    )
                ),
            )
            control = WorkerControl(
                worker.socket_path,
                envelope=worker.envelope,
                worker_count=1,
                on_event=applied.on_event,
                ack_window_s=0.0,
            )
            await control.connect()
            try:
                reply = await asyncio.wait_for(
                    control.submit(
                        Intent(
                            "retire",
                            _ACCOUNT,
                            {
                                "slot": "a",
                                "expect_state": "committed",
                                "cause": "preempted",
                                "named_turn_ids": [],
                                "replaced_by_pc_id": None,
                            },
                        )
                    ),
                    WITHIN_S,
                )

                async def acked() -> None:
                    while executor.unacked("a"):
                        await asyncio.sleep(0)

                await asyncio.wait_for(acked(), WITHIN_S)
            finally:
                await control.close()
            return reply, applied.seqs

    reply, seqs = asyncio.run(scenario())

    assert reply.header["type"] == "departure_started"
    assert reply.header["seq"] == 1
    assert seqs == [1]
