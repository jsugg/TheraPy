"""A command's prefix runs before any earlier command's body (C2 §3, S7c).

The worker's one FIFO executor is what lets main reason about a command as soon
as it is on the wire: its guard, version bump and fence flips run in arrival
order, whatever the commands before it are still awaiting. A body runs later, on
its slot's own queue. Mutation: yield to the loop between two commands, or await
a body before reading the next command -> RED.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import cast

from tests.utils.control_stream import BOOT_ID, WITHIN_S, ServedWorker, served_worker
from therapy.inference.protocol import Frame
from therapy.voice.workers.client import WorkerClient
from therapy.voice.workers.protocol import encode_frame, read_frame
from therapy.voice.workers.service import Admission, CommandBody, Reply

type _Stream = tuple[asyncio.StreamReader, asyncio.StreamWriter]
type _Header = Mapping[str, object]


def _body(header: _Header) -> Mapping[str, object]:
    return cast(Mapping[str, object], header["body"])


def _grant(worker: ServedWorker, request_id: str, slot: str) -> bytes:
    return encode_frame(
        worker.envelope.stamped(
            "promote_grant",
            account_id="owner",
            body={"slot": slot, "expect_v": 1, "g": 1},
            request_id=request_id,
            deadline_ms=2000,
            trace=None,
        ),
        worker_count=1,
    )


class _Trace:
    """Records prefixes and bodies; a body named in `held` waits for `release`."""

    def __init__(
        self,
        worker: ServedWorker,
        *,
        held: Sequence[str] = (),
        failing: Sequence[str] = (),
    ) -> None:
        self.steps: list[str] = []
        self.release = asyncio.Event()
        self._held = held
        self._failing = failing
        self._changed = asyncio.Event()
        worker.service.executor.register("promote_grant", self._prefix)

    def _prefix(self, header: _Header) -> Admission:
        request_id = cast(str, header["request_id"])
        self._note(f"prefix:{request_id}")

        async def run() -> Reply | None:
            self._note(f"body:{request_id}")
            if request_id in self._failing:
                raise RuntimeError("a body failed")
            if request_id in self._held:
                await self.release.wait()
            self._note(f"done:{request_id}")
            return Reply("committed", {"slot": _body(header)["slot"], "v": 2})

        return Admission(
            reply=Reply("accepted", {"slot": _body(header)["slot"], "v": 1}),
            body=cast(CommandBody, run),
        )

    def _note(self, step: str) -> None:
        self.steps.append(step)
        self._changed.set()

    async def reached(self, *steps: str) -> None:
        async def seen() -> None:
            while not all(step in self.steps for step in steps):
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(seen(), WITHIN_S)


@asynccontextmanager
async def _stream(worker: ServedWorker) -> AsyncGenerator[_Stream, None]:
    reader, writer = await asyncio.open_unix_connection(worker.socket_path)
    try:
        yield reader, writer
    finally:
        writer.close()


async def _next_frame(reader: asyncio.StreamReader) -> Frame:
    return await asyncio.wait_for(read_frame(reader, worker_count=1), WITHIN_S)


def test_the_next_commands_prefix_runs_before_an_earlier_body_starts() -> None:
    async def scenario() -> list[str]:
        async with served_worker() as worker, _stream(worker) as (_, writer):
            trace = _Trace(worker)
            # One write: both commands have arrived when the first is admitted.
            writer.write(_grant(worker, "r1", "a") + _grant(worker, "r2", "b"))
            await trace.reached("done:r1", "done:r2")
            return trace.steps

    steps = asyncio.run(scenario())

    print(f"[executor] {steps}")
    assert steps[:2] == ["prefix:r1", "prefix:r2"]


def test_a_later_prefix_is_never_held_up_by_a_body_still_running() -> None:
    async def scenario() -> list[str]:
        async with served_worker() as worker, _stream(worker) as (_, writer):
            trace = _Trace(worker, held=["r1"])
            writer.write(_grant(worker, "r1", "a"))
            await trace.reached("body:r1")
            writer.write(_grant(worker, "r2", "a"))
            await trace.reached("prefix:r2")
            steps = list(trace.steps)
            trace.release.set()
            await trace.reached("done:r2")
            return steps

    assert asyncio.run(scenario()) == ["prefix:r1", "body:r1", "prefix:r2"]


def test_prefixes_run_in_arrival_order_across_slots() -> None:
    async def scenario() -> list[str]:
        async with served_worker() as worker, _stream(worker) as (_, writer):
            trace = _Trace(worker)
            writer.write(
                b"".join(
                    _grant(worker, f"r{n}", slot)
                    for n, slot in enumerate("abab", start=1)
                )
            )
            await trace.reached("done:r1", "done:r2", "done:r3", "done:r4")
            return trace.steps

    prefixes = [step for step in asyncio.run(scenario()) if step.startswith("prefix")]

    assert prefixes == ["prefix:r1", "prefix:r2", "prefix:r3", "prefix:r4"]


def test_one_slots_bodies_run_one_at_a_time_in_order_and_another_slot_runs_on() -> None:
    async def scenario() -> list[str]:
        async with served_worker() as worker, _stream(worker) as (_, writer):
            trace = _Trace(worker, held=["r1"])
            writer.write(
                _grant(worker, "r1", "a")
                + _grant(worker, "r2", "a")
                + _grant(worker, "r3", "b")
            )
            await trace.reached("body:r1", "done:r3")
            assert "body:r2" not in trace.steps
            trace.release.set()
            await trace.reached("done:r2")
            return trace.steps

    steps = asyncio.run(scenario())

    assert steps.index("done:r1") < steps.index("body:r2")


def test_a_prefix_answers_at_once_and_a_body_answers_when_it_ends() -> None:
    async def scenario() -> tuple[str, str]:
        async with served_worker() as worker, _stream(worker) as (reader, writer):
            trace = _Trace(worker, held=["r1"])
            writer.write(_grant(worker, "r1", "a"))
            first = await _next_frame(reader)
            await trace.reached("body:r1")
            trace.release.set()
            second = await _next_frame(reader)
            return cast(str, first.header["type"]), cast(str, second.header["type"])

    assert asyncio.run(scenario()) == ("accepted", "committed")


def test_a_body_that_fails_answers_unavailable_and_its_queue_runs_on() -> None:
    async def scenario() -> tuple[object, list[str]]:
        async with served_worker() as worker, _stream(worker) as (reader, writer):
            trace = _Trace(worker, failing=["r1"])
            writer.write(_grant(worker, "r1", "a") + _grant(worker, "r2", "a"))
            await trace.reached("done:r2")
            frames = [await _next_frame(reader) for _ in range(4)]
            errors = [frame for frame in frames if frame.header["type"] == "error"]
            assert len(errors) == 1
            return _body(errors[0].header)["kind"], trace.steps

    kind, steps = asyncio.run(scenario())

    assert kind == "unavailable"
    assert "done:r1" not in steps


def test_a_prefix_that_raises_answers_unavailable_and_the_stream_lives() -> None:
    async def scenario() -> tuple[object, object]:
        async with served_worker() as worker, _stream(worker) as (reader, writer):

            def broken(_header: _Header) -> Admission:
                raise RuntimeError("a prefix failed")

            worker.service.executor.register("promote_grant", broken)
            writer.write(_grant(worker, "r1", "a"))
            refused = await _next_frame(reader)
            trace = _Trace(worker)
            writer.write(_grant(worker, "r2", "a"))
            await trace.reached("done:r2")
            return _body(refused.header)["kind"], (await _next_frame(reader)).header[
                "type"
            ]

    assert asyncio.run(scenario()) == ("unavailable", "accepted")


def test_a_reply_outside_the_contract_answers_unavailable_and_the_queue_runs_on() -> (
    None
):
    async def scenario() -> tuple[list[object], list[str]]:
        async with served_worker() as worker, _stream(worker) as (reader, writer):
            ran: list[str] = []

            def prefix(header: _Header) -> Admission:
                request_id = cast(str, header["request_id"])

                async def run() -> Reply:
                    ran.append(request_id)
                    return Reply("stale", {})

                if request_id == "r1":
                    return Admission(reply=Reply("stale", {}))
                return Admission(body=cast(CommandBody, run))

            worker.service.executor.register("promote_grant", prefix)
            writer.write(
                b"".join(_grant(worker, request, "a") for request in ("r1", "r2", "r3"))
            )
            frames = [await _next_frame(reader) for _ in range(3)]
            return [_body(frame.header)["kind"] for frame in frames], ran

    kinds, ran = asyncio.run(scenario())

    assert kinds == ["unavailable"] * 3
    assert ran == ["r2", "r3"]


def test_a_command_nothing_hosts_yet_is_refused_as_unavailable() -> None:
    """S7c hosts nothing: every command is known, and none has a prefix yet."""

    async def scenario() -> Frame:
        async with served_worker() as worker, _stream(worker) as (reader, writer):
            writer.write(_grant(worker, "r1", "a"))
            return await _next_frame(reader)

    refused = asyncio.run(scenario())

    assert refused.header["type"] == "error"
    assert refused.header["request_id"] == "r1"
    assert _body(refused.header) == {"kind": "unavailable"}


def test_a_command_from_another_boot_is_refused_before_its_prefix() -> None:
    async def scenario() -> tuple[Frame, list[str]]:
        async with served_worker(boot_id="c" * 32) as worker:
            async with _stream(worker) as (reader, writer):
                trace = _Trace(worker)
                assert worker.envelope.boot_id == BOOT_ID
                writer.write(_grant(worker, "r1", "a"))
                return await _next_frame(reader), trace.steps

    refused, steps = asyncio.run(scenario())

    assert _body(refused.header) == {"kind": "foreign_boot"}
    assert refused.header["boot_id"] == "c" * 32
    assert steps == []


def test_liveness_hello_keeps_its_own_connection_while_a_body_runs() -> None:
    async def scenario() -> dict[str, object]:
        async with served_worker() as worker, _stream(worker) as (_, writer):
            trace = _Trace(worker, held=["r1"])
            writer.write(_grant(worker, "r1", "a"))
            await trace.reached("body:r1")
            client = WorkerClient(worker.socket_path, worker_count=1)
            try:
                return await client.hello(deadline_s=WITHIN_S)
            finally:
                await client.close()

    answer = asyncio.run(scenario())

    assert answer["type"] == "hello"
    assert answer["warm"] is False


def test_a_frame_a_worker_never_takes_closes_the_connection() -> None:
    """A reply or event from main is a peer on another contract, not a command."""

    async def scenario() -> bytes:
        async with served_worker() as worker, _stream(worker) as (reader, writer):
            writer.write(
                encode_frame(
                    worker.envelope.stamped(
                        "pipeline_ended",
                        account_id="owner",
                        body={"slot": "a", "v": 1},
                        seq=1,
                    ),
                    worker_count=1,
                )
            )
            return await asyncio.wait_for(reader.read(), WITHIN_S)

    assert asyncio.run(scenario()) == b""
