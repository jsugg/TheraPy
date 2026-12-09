"""Main keeps one state-changing command outstanding per slot (C2 §3, I9).

Later intents wait, coalesce, and are re-evaluated against the reply that frees
the slot. A missed deadline frees nothing: the command may still be running, so
the slot stays held and a late reply is still applied (G4). What ends it, short of
its reply, is a `slot_state` showing the slot has moved past it (R13).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from typing import cast

import pytest

from tests.utils.control_stream import WITHIN_S, ServedWorker, served_worker
from therapy.inference.protocol import Frame
from therapy.voice.workers.client import Intent, WorkerControl, WorkerUnavailable
from therapy.voice.workers.protocol import encode_frame, read_frame
from therapy.voice.workers.service import Admission, CommandBody, Reply

_ACCOUNT = "owner"
_COMMANDS = (
    "negotiate",
    "commit",
    "cancel",
    "retire",
    "owner_left",
    "reset_delivery",
    "candidate",
    "slot_status",
)
_REPLIES = {
    "negotiate": Reply("answer", {"v": 1, "pc_id": "p", "sdp": "v=0", "type": "answer"}),
    "commit": Reply("committed", {"v": 2}),
    "cancel": Reply("retired", {"v": 3}),
    "retire": Reply("retired", {"v": 3}),
    "owner_left": Reply(
        "owner_left_applied", {"v": 3, "outcome": "departing", "quiet": True}
    ),
    "reset_delivery": Reply("accepted", {"v": 3}),
    "candidate": Reply("attached", {"v": 1, "attached": True}),
}


def _body(header: Mapping[str, object]) -> Mapping[str, object]:
    return cast(Mapping[str, object], header["body"])


def _negotiate() -> Intent:
    return Intent(
        "negotiate",
        _ACCOUNT,
        {
            "slot": "a",
            "expect_v": 0,
            "offer": {"sdp": "v=0", "type": "offer"},
            "target": {
                "session_id": None,
                "new_session": True,
                "persona": None,
                "materialization_grant": None,
                "session_personas": {},
            },
            "supersedes": [],
            "page": {"client_id": None, "seq": None, "shows_ack": False},
        },
    )


def _commit(slot: str = "a") -> Intent:
    body = {"slot": slot, "expect_v": 1, "g": 1, "lease_g": 1}
    return Intent("commit", _ACCOUNT, body)


def _cancel(slot: str = "a") -> Intent:
    return Intent("cancel", _ACCOUNT, {"slot": slot, "expect_state": "non_terminal"})


def _candidate(slot: str = "a") -> Intent:
    return Intent(
        "candidate",
        _ACCOUNT,
        {
            "slot": slot,
            "expect_v": 1,
            "candidate": {"candidate": "a=x", "sdp_mid": "0", "sdp_mline_index": None},
        },
    )


def _reset(expect_v: int = 1) -> Intent:
    return Intent("reset_delivery", _ACCOUNT, {"slot": "a", "expect_v": expect_v})


def _owner_left(turn_ids: list[str], *, route_unseen: bool) -> Intent:
    return Intent(
        "owner_left",
        _ACCOUNT,
        {
            "slot": "a",
            "expect_state": "non_terminal",
            "page_seq": None,
            "named_turn_ids": turn_ids,
            "route_unseen": route_unseen,
        },
    )


def _probe() -> Intent:
    return Intent("slot_status", _ACCOUNT, {"slot": "a"})


def _retire(cause: str) -> Intent:
    return Intent(
        "retire",
        _ACCOUNT,
        {
            "slot": "a",
            "expect_state": "committed",
            "cause": cause,
            "named_turn_ids": [],
            "replaced_by_pc_id": None,
        },
    )


class _Worker:
    """Records every command as it arrives; a `holding` one waits for `release`.

    `slot_status` is answered at once with `report`, a `(v, state)` a test can move.
    """

    def __init__(
        self,
        worker: ServedWorker,
        *,
        holding: tuple[str, ...] = ("commit", "retire"),
    ) -> None:
        self.arrived: list[Mapping[str, object]] = []
        self.release = asyncio.Event()
        self.report: tuple[int, str] = (1, "LIVE")
        self.bodies_started: asyncio.Queue[str] = asyncio.Queue()
        self.gates: dict[str, asyncio.Event] = {}
        self._holding = holding
        for message_type in _COMMANDS:
            worker.service.executor.register(message_type, self._prefix)

    @property
    def types(self) -> list[object]:
        return [header["type"] for header in self.arrived]

    def _prefix(self, header: Mapping[str, object]) -> Admission:
        self.arrived.append(header)
        message_type = cast(str, header["type"])
        slot = _body(header)["slot"]
        if message_type == "slot_status":
            version, state = self.report
            return Admission(
                reply=Reply("slot_state", {"slot": slot, "v": version, "state": state})
            )
        scripted = _REPLIES[message_type]
        reply = Reply(scripted.type, {"slot": slot, **scripted.body})

        async def run() -> Reply:
            self.bodies_started.put_nowait(message_type)
            await self.gates.get(message_type, self.release).wait()
            return reply

        if message_type in self._holding:
            return Admission(body=cast(CommandBody, run))
        return Admission(reply=reply)


@asynccontextmanager
async def _control(
    worker: ServedWorker, **overrides: object
) -> AsyncGenerator[WorkerControl, None]:
    control = WorkerControl(
        worker.socket_path,
        envelope=worker.envelope,
        worker_count=1,
        **overrides,  # pyright: ignore[reportArgumentType]
    )
    await control.connect()
    try:
        yield control
    finally:
        await control.close()


async def _within(future: asyncio.Future[Frame]) -> Frame:
    return await asyncio.wait_for(asyncio.shield(future), WITHIN_S)


async def _next_body(script: _Worker) -> str:
    return await asyncio.wait_for(script.bodies_started.get(), WITHIN_S)


async def _everything_sent_has_arrived(control: WorkerControl) -> None:
    """A command the worker answers now: the stream is FIFO, so it trails the rest."""
    await _within(control.submit(_candidate("probe")))


def test_each_reply_finds_its_own_request() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            _Worker(worker)
            pending = [control.submit(_candidate(slot)) for slot in "abc"]
            frames = [await _within(future) for future in pending]
            return [_body(frame.header)["slot"] for frame in frames]

    assert asyncio.run(scenario()) == ["a", "b", "c"]


def test_a_second_command_for_a_slot_waits_for_the_first_to_be_answered() -> None:
    async def scenario() -> tuple[list[object], list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            committed = control.submit(_commit())
            cancelled = control.submit(_cancel())
            await _everything_sent_has_arrived(control)
            while_outstanding = list(script.types)
            script.release.set()
            await _within(committed)
            await _within(cancelled)
            return while_outstanding, script.types

    while_outstanding, afterwards = asyncio.run(scenario())

    assert while_outstanding == ["commit", "candidate"]
    assert afterwards == ["commit", "candidate", "cancel"]


def test_a_command_that_changes_no_state_is_never_held() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            control.submit(_commit())
            await _within(control.submit(_candidate()))
            return script.types

    assert asyncio.run(scenario()) == ["commit", "candidate"]


def test_another_slot_is_not_held_up() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            control.submit(_commit("a"))
            await _within(control.submit(_cancel("b")))
            return script.types

    assert asyncio.run(scenario()) == ["commit", "cancel"]


def test_later_intents_of_one_kind_coalesce_owing_every_turn_either_named() -> None:
    async def scenario() -> tuple[list[object], Mapping[str, object], bool]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            committed = control.submit(_commit())
            first = control.submit(_owner_left(["t2"], route_unseen=True))
            second = control.submit(_owner_left(["t1", "t2"], route_unseen=False))
            script.release.set()
            await _within(committed)
            await _within(second)
            return script.types, _body(script.arrived[-1]), first is second

    types, body, one_future = asyncio.run(scenario())

    assert types == ["commit", "owner_left"]
    assert body["named_turn_ids"] == ["t1", "t2"]
    assert body["route_unseen"] is True
    assert one_future


def test_a_retire_coalesces_into_the_outstanding_retire_and_sends_nothing() -> None:
    """T10: a slot already RETIRING gets no second `retire`."""

    async def scenario() -> tuple[list[object], bool]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            first = control.submit(_retire("preempted"))
            second = control.submit(_retire("soft_timeout"))
            await _everything_sent_has_arrived(control)
            script.release.set()
            await _within(second)
            return script.types, first is second

    types, one_future = asyncio.run(scenario())

    assert types == ["retire", "candidate"]
    assert one_future


def test_held_intents_of_different_kinds_go_one_at_a_time_in_arrival_order() -> None:
    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            committed = control.submit(_commit())
            left = control.submit(_owner_left(["t1"], route_unseen=False))
            reset = control.submit(_reset())
            script.release.set()
            await _within(committed)
            await _within(left)
            await _within(reset)
            return script.types

    assert asyncio.run(scenario()) == ["commit", "owner_left", "reset_delivery"]


def test_only_the_newest_held_intent_absorbs_a_later_one_of_its_type() -> None:
    """R14: `owner_left` and `reset_delivery` do not commute, so nothing crosses."""

    async def scenario() -> tuple[list[object], list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            pending = [
                control.submit(_commit()),
                control.submit(_owner_left(["t1"], route_unseen=False)),
                control.submit(_reset()),
                control.submit(_owner_left(["t2"], route_unseen=False)),
                control.submit(_owner_left(["t3"], route_unseen=False)),
            ]
            script.release.set()
            for future in pending:
                await _within(future)
            return script.types, [
                _body(header).get("named_turn_ids") for header in script.arrived
            ]

    types, named = asyncio.run(scenario())

    assert types == ["commit", "owner_left", "reset_delivery", "owner_left"]
    assert named == [None, ["t1"], None, ["t2", "t3"]]


def test_a_return_behind_a_second_hide_is_never_lost() -> None:
    """R14: hide, return, hide, return while the first reply is held ends returned."""

    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker, holding=("owner_left",))
            pending = [
                control.submit(_owner_left(["t1"], route_unseen=False)),
                control.submit(_reset()),
                control.submit(_owner_left(["t2"], route_unseen=False)),
                control.submit(_reset()),
            ]
            script.release.set()
            for future in pending:
                await _within(future)
            return script.types

    assert asyncio.run(scenario()) == [
        "owner_left",
        "reset_delivery",
        "owner_left",
        "reset_delivery",
    ]


def test_a_repeat_behind_another_intent_does_not_cross_it_to_join() -> None:
    """Keeping wire order outranks joining: only an unobstructed repeat adds nothing."""

    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            pending = [
                control.submit(_retire("preempted")),
                control.submit(_reset()),
                control.submit(_retire("soft_timeout")),
            ]
            script.release.set()
            for future in pending:
                await _within(future)
            return script.types

    assert asyncio.run(scenario()) == ["retire", "reset_delivery", "retire"]


def _refreshed(intent: Intent, reply: Frame) -> Intent:
    version = cast(int, _body(reply.header)["v"])
    return Intent(intent.type, intent.account_id, {**intent.body, "expect_v": version})


def test_a_held_intent_is_re_evaluated_against_the_reply_that_frees_the_slot() -> None:
    """Its `expect_v` is stale by then: the reply is what main reads the new one from."""

    async def scenario() -> object:
        async with served_worker() as worker:
            async with _control(worker, reevaluate=_refreshed) as control:
                script = _Worker(worker)
                committed = control.submit(_commit())
                reset = control.submit(_reset(expect_v=1))
                script.release.set()
                await _within(committed)
                await _within(reset)
                return _body(script.arrived[-1])["expect_v"]

    assert asyncio.run(scenario()) == 2


def test_an_intent_re_evaluation_drops_is_never_sent_and_says_so() -> None:
    async def scenario() -> tuple[str, list[object]]:
        def dropped(_intent: Intent, _reply: Frame) -> Intent | None:
            return None

        async with served_worker() as worker:
            async with _control(worker, reevaluate=dropped) as control:
                script = _Worker(worker)
                committed = control.submit(_commit())
                cancelled = control.submit(_cancel())
                script.release.set()
                await _within(committed)
                with pytest.raises(WorkerUnavailable) as withdrawn:
                    await _within(cancelled)
                await _everything_sent_has_arrived(control)
                return withdrawn.value.kind, script.types

    kind, types = asyncio.run(scenario())

    assert kind == "withdrawn"
    assert types == ["commit", "candidate"]


def test_a_missed_deadline_holds_the_slot_and_a_late_reply_is_still_applied() -> None:
    async def scenario() -> tuple[list[object], list[object], object]:
        missed: asyncio.Queue[Intent] = asyncio.Queue()
        async with served_worker() as worker:
            async with _control(
                worker, on_deadline=missed.put_nowait, deadlines={"commit": 0.01}
            ) as control:
                script = _Worker(worker)
                committed = control.submit(_commit())
                cancelled = control.submit(_cancel())
                reported = await asyncio.wait_for(missed.get(), WITHIN_S)
                await _everything_sent_has_arrived(control)
                held = list(script.types)
                script.release.set()
                late = await _within(committed)
                await _within(cancelled)
                assert reported.type == "commit"
                return held, script.types, late.header["type"]

    held, afterwards, late = asyncio.run(scenario())

    assert held == ["commit", "candidate"]
    assert afterwards == ["commit", "candidate", "cancel"]
    assert late == "committed"


def test_a_commit_that_fails_frees_its_slot_for_the_cancel_held_behind_it() -> None:
    """R1: `promote_failed` answers `commit`, or T6's `cancel` would never go out."""

    async def scenario() -> tuple[object, list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)

            def failing_commit(header: Mapping[str, object]) -> Admission:
                script.arrived.append(header)

                async def run() -> Reply:
                    return Reply("promote_failed", {"slot": "a", "v": 1, "g": 1})

                return Admission(body=cast(CommandBody, run))

            worker.service.executor.register("commit", failing_commit)
            failed = control.submit(_commit())
            cancelled = control.submit(_cancel())
            reply = await _within(failed)
            await _within(cancelled)
            return reply.header["type"], script.types

    assert asyncio.run(scenario()) == ("promote_failed", ["commit", "cancel"])


@pytest.mark.parametrize(
    ("command", "version", "state"),
    [
        (_negotiate(), 1, "PENDING"),
        (_negotiate(), 1, "RETIRED"),
        (_commit(), 2, "LIVE"),
        (_commit(), 2, "RETIRED"),
        (_commit(), 1, "RETIRED"),
        (_retire("preempted"), 4, "DEPARTING"),
        (_retire("preempted"), 4, "RETIRED"),
        (_cancel(), 4, "RETIRED"),
        (_owner_left(["t1"], route_unseen=False), 4, "RETIRED"),
    ],
)
def test_a_probe_showing_the_slot_moved_on_ends_the_command_it_stood_in_for(
    command: Intent, version: int, state: str
) -> None:
    """R13: `slot_state` resolves the future, which is how the caller can tell."""

    async def scenario() -> tuple[object, list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker, holding=(command.type,))
            script.report = (version, state)
            lost = control.submit(command)
            behind = control.submit(_reset())
            await _within(control.submit(_probe()))
            reconciled = await _within(lost)
            await _within(behind)
            return reconciled.header["type"], script.types

    assert asyncio.run(scenario()) == (
        "slot_state",
        [command.type, "slot_status", "reset_delivery"],
    )


@pytest.mark.parametrize(
    ("command", "version", "state"),
    [
        # A prefix bumps `v` before its body runs: these two are still working (R13).
        (_negotiate(), 1, "RESERVED"),
        (_commit(), 2, "COMMITTING"),
        (_commit(), 1, "LIVE"),
        (_commit(), 1, "COMMITTING"),
        (_commit(), 0, "PROMOTING"),
        (_retire("preempted"), 4, "LIVE"),
        (_retire("preempted"), 4, "SOFT_LEFT"),
        (_cancel(), 4, "DEPARTING"),
        (_owner_left(["t1"], route_unseen=False), 4, "SOFT_LEFT"),
    ],
)
def test_a_probe_showing_no_progress_changes_nothing_and_probing_goes_on(
    command: Intent, version: int, state: str
) -> None:
    """R13, LD10: only evidence ends a command; the next report can still do it."""

    async def scenario() -> tuple[bool, list[object], object, list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker, holding=(command.type,))
            script.report = (version, state)
            lost = control.submit(command)
            behind = control.submit(_reset())
            await _within(control.submit(_probe()))
            ended, while_held = lost.done(), list(script.types)
            script.report = (9, "RETIRED")
            await _within(control.submit(_probe()))
            reconciled = await _within(lost)
            await _within(behind)
            return ended, while_held, reconciled.header["type"], script.types

    ended, while_held, reconciled, afterwards = asyncio.run(scenario())

    assert not ended
    assert while_held == [command.type, "slot_status"]
    assert reconciled == "slot_state"
    assert afterwards == [
        command.type,
        "slot_status",
        "slot_status",
        "reset_delivery",
    ]


def test_a_report_on_one_slot_ends_nothing_on_another() -> None:
    async def scenario() -> tuple[bool, list[object]]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            script.report = (9, "RETIRED")
            lost = control.submit(_commit("b"))
            await _within(control.submit(_probe()))
            return lost.done(), script.types

    assert asyncio.run(scenario()) == (False, ["commit", "slot_status"])


def test_a_held_intent_is_re_evaluated_against_the_report_that_frees_the_slot() -> None:
    async def scenario() -> object:
        async with served_worker() as worker:
            async with _control(worker, reevaluate=_refreshed) as control:
                script = _Worker(worker)
                script.report = (7, "LIVE")
                control.submit(_commit())
                behind = control.submit(_reset(expect_v=1))
                await _within(control.submit(_probe()))
                await _within(behind)
                return _body(script.arrived[-1])["expect_v"]

    assert asyncio.run(scenario()) == 7


def test_a_reply_to_a_command_already_reconciled_frees_nothing() -> None:
    """The late `committed` must not release the slot from the command after it."""

    async def scenario() -> list[object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker, holding=("commit", "owner_left"))
            script.gates["owner_left"] = asyncio.Event()
            script.report = (2, "LIVE")
            control.submit(_commit())
            control.submit(_owner_left(["t1"], route_unseen=False))
            control.submit(_cancel())
            await _within(control.submit(_probe()))
            await _everything_sent_has_arrived(control)
            script.release.set()
            started = [await _next_body(script), await _next_body(script)]
            assert started == ["commit", "owner_left"]
            # The slot's queue ran `commit`'s body out first, so its reply is ahead.
            await _everything_sent_has_arrived(control)
            return script.types

    assert asyncio.run(scenario()) == [
        "commit",
        "slot_status",
        "owner_left",
        "candidate",
        "candidate",
    ]


def test_a_command_goes_out_stamped_with_its_id_deadline_and_trace() -> None:
    async def scenario() -> Mapping[str, object]:
        async with served_worker() as worker, _control(worker) as control:
            script = _Worker(worker)
            intent = Intent("cancel", _ACCOUNT, _cancel().body, trace="00-ab-cd-01")
            await _within(control.submit(intent))
            return script.arrived[0]

    header = asyncio.run(scenario())

    assert header["deadline_ms"] == 2000
    assert header["trace"] == "00-ab-cd-01"
    assert header["account_id"] == _ACCOUNT
    assert header["request_id"]


def test_an_intent_outside_the_contract_is_refused_at_the_door() -> None:
    async def scenario() -> str:
        async with served_worker() as worker, _control(worker) as control:
            with pytest.raises(WorkerUnavailable) as refused:
                await _within(control.submit(Intent("cancel", _ACCOUNT, {"slot": "a"})))
            return refused.value.kind

    assert asyncio.run(scenario()) == "invalid_request"


def test_only_commands_can_be_submitted() -> None:
    async def scenario() -> None:
        async with served_worker() as worker, _control(worker) as control:
            with pytest.raises(ValueError, match="not a command"):
                control.submit(Intent("built", _ACCOUNT, {"slot": "a"}))

    asyncio.run(scenario())


def test_a_lost_stream_fails_what_is_outstanding_and_held_at_once() -> None:
    async def scenario() -> list[str]:
        async with served_worker() as worker:
            lost: asyncio.Event = asyncio.Event()

            async def dying_worker(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                await read_frame(reader, worker_count=1)
                await lost.wait()
                writer.close()

            path = worker.socket_path.with_name("dying.sock")
            server = await asyncio.start_unix_server(dying_worker, path=str(path))
            control = WorkerControl(path, envelope=worker.envelope, worker_count=1)
            await control.connect()
            pending = [control.submit(_commit()), control.submit(_cancel())]
            lost.set()
            kinds: list[str] = []
            for future in pending:
                with pytest.raises(WorkerUnavailable) as failed:
                    await _within(future)
                kinds.append(failed.value.kind)
            with pytest.raises(WorkerUnavailable) as afterwards:
                await _within(control.submit(_cancel("b")))
            kinds.append(afterwards.value.kind)
            await control.close()
            server.close()
            return kinds

    assert asyncio.run(scenario()) == ["socket", "socket", "socket"]


def test_a_stream_that_is_closing_refuses_with_a_future_and_wedges_nothing() -> None:
    """`submit` never raises for a stream going down: a fired command is not awaited."""

    async def scenario() -> list[str]:
        async with served_worker() as worker, _control(worker) as control:
            transport = control._writer  # pyright: ignore[reportPrivateUsage]
            assert transport is not None
            transport.close()
            kinds: list[str] = []
            for _ in range(2):
                with pytest.raises(WorkerUnavailable) as refused:
                    await _within(control.submit(_cancel()))
                kinds.append(refused.value.kind)
            return kinds

    assert asyncio.run(scenario()) == ["socket", "socket"]


def test_closing_fails_what_is_outstanding_with_closed() -> None:
    async def scenario() -> str:
        async with served_worker() as worker:
            control = WorkerControl(
                worker.socket_path, envelope=worker.envelope, worker_count=1
            )
            await control.connect()
            _Worker(worker)
            committed = control.submit(_commit())
            await control.close()
            with pytest.raises(WorkerUnavailable) as closed:
                await _within(committed)
            return closed.value.kind

    assert asyncio.run(scenario()) == "closed"


def test_a_worker_that_is_not_there_is_a_connect_failure() -> None:
    async def scenario() -> str:
        async with served_worker() as worker:
            control = WorkerControl(
                worker.socket_path.with_name("absent.sock"),
                envelope=worker.envelope,
                worker_count=1,
            )
            with pytest.raises(WorkerUnavailable) as refused:
                await control.connect()
            return refused.value.kind

    assert asyncio.run(scenario()) == "connect"


def test_a_frame_main_never_takes_ends_the_stream() -> None:
    """A command from a worker is a peer on another contract, never an event."""

    async def scenario() -> str:
        async with served_worker() as worker:

            async def confused_worker(
                _reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                writer.write(
                    encode_frame(
                        worker.envelope.stamped(
                            "cancel",
                            account_id=_ACCOUNT,
                            body=dict(_cancel().body),
                            request_id="r1",
                            deadline_ms=2000,
                            trace=None,
                        ),
                        worker_count=1,
                    )
                )
                await writer.drain()

            path = worker.socket_path.with_name("confused.sock")
            server = await asyncio.start_unix_server(confused_worker, path=str(path))
            control = WorkerControl(path, envelope=worker.envelope, worker_count=1)
            await control.connect()
            pending = control.submit(_commit())
            with pytest.raises(WorkerUnavailable) as failed:
                await _within(pending)
            await control.close()
            server.close()
            return failed.value.kind

    assert asyncio.run(scenario()) == "socket"
