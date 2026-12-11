"""A worker keeps main's last word, reports its own, and still counts its own owner.

`ArbitrationMirror` is main's arbitration as one worker process sees it (C2 §6.6,
LD22). Its executor here is the worker's real one with no stream, so every message is
checked against the catalogue as it would be on the wire, and kept. Main's word
arrives as the notices a stream would hand it.

With an arbiter, a process's own foreground still counts: a hold or a turn of its own
conversation keeps housekeeping back even before main has echoed it, because a lost
`arbitration_state` must not let a closing run through that owner's turn (D2). A
grant from main is still what admits the call (I14).

**Observation windows (G-17).** Each test reads the mirror, `floor` or `attention` at
once after the call it makes, in this process, so each window is that call. The one
report sent from another thread is read once the loop has sent it, bounded.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Final, cast

import pytest

from therapy.voice import attention, floor, foreground
from therapy.voice.workers.host import WorkerHost
from therapy.voice.workers.mirror import (
    ArbitrationMirror,
    SlotRef,
    UnattributedHousekeeping,
)
from therapy.voice.workers.protocol import ControlEnvelope
from therapy.voice.workers.service import CommandExecutor

_SLOT: Final = SlotRef("7", "owner", 1)
_WITHIN_S: Final = 5.0


@dataclass(frozen=True, slots=True)
class _Sent:
    message_type: str
    body: Mapping[str, object]
    thread: int


class _RecordingExecutor(CommandExecutor):
    """The worker's real executor with no stream: it checks each message, and keeps it."""

    def __init__(self) -> None:
        super().__init__(ControlEnvelope("b" * 32, 1, uuid.uuid4().hex), worker_count=2)
        self.sent: list[_Sent] = []

    def emit(
        self,
        message_type: str,
        *,
        account_id: str | None,
        body: Mapping[str, object],
        request_id: str | None = None,
    ) -> None:
        super().emit(
            message_type, account_id=account_id, body=body, request_id=request_id
        )
        self.sent.append(_Sent(message_type, dict(body), threading.get_ident()))


def _state(
    generation: int, *, owner_waiting: bool, holds: list[str]
) -> Mapping[str, object]:
    """`arbitration_state` as the stream hands it to the mirror."""
    return {
        "type": "arbitration_state",
        "body": {
            "owner_waiting": owner_waiting,
            "foreground_holds": holds,
            "generation": generation,
        },
    }


def _records(broad_log: io.StringIO) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(line))
        for line in broad_log.getvalue().splitlines()
    ]


async def _until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + _WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.005)


@pytest.fixture
def nobody_waits_here(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """This process's own `floor` and `attention`, empty, and put back after."""
    monkeypatch.setattr(attention, "_turns_owed_an_answer", set[str]())
    monkeypatch.setattr(attention, "_connections_coming_up", dict[str, float]())
    monkeypatch.setattr(attention, "_conversations_open", dict[str, float]())
    monkeypatch.setattr(attention, "_the_last_turn_stirred_at", None)
    floor.forget_everyone()
    yield
    floor.forget_everyone()


@pytest.mark.parametrize("generation", [1, 2], ids=["older", "repeated"])
def test_a_state_main_has_already_superseded_changes_nothing(generation: int) -> None:
    """Broadcasts can cross on the way: the mirror keeps the newest generation."""
    mirror = ArbitrationMirror(_RecordingExecutor())
    mirror.state_heard(_state(2, owner_waiting=True, holds=["hold-1"]))

    mirror.state_heard(_state(generation, owner_waiting=False, holds=[]))

    assert (mirror.owner_waiting, mirror.floor_held) == (True, True), (
        f"generation {generation} after 2 replaced main's newer word"
    )


def test_housekeeping_that_names_no_slot_is_refused_loudly_and_asks_main_nothing(
    broad_log: io.StringIO,
) -> None:
    """A call main cannot key must not pass for one it has seen (I14)."""
    executor = _RecordingExecutor()
    mirror = ArbitrationMirror(executor)

    async def scenario() -> None:
        with foreground.arbitrating(mirror.unattributed):
            with pytest.raises(UnattributedHousekeeping):
                async with attention.my_turn_at_the_machine("summary"):
                    pass

    asyncio.run(scenario())

    refused = [
        record
        for record in _records(broad_log)
        if record.get("event.name") == "worker.arbitration"
        and record.get("operation") == "admission_request"
        and record.get("outcome") == "unattributed"
    ]
    assert [record.get("severity") for record in refused] == ["ERROR"], (
        f"no single ERROR said the call named no slot: {refused}"
    )
    assert [sent.message_type for sent in executor.sent] == [], (
        "an admission_request went out for a call that names no slot"
    )


def test_a_report_made_on_another_thread_is_sent_from_the_loop_in_order() -> None:
    """`seq` is written in one order, by the stream's loop, from wherever asked."""
    executor = _RecordingExecutor()
    mirror = ArbitrationMirror(executor)

    async def scenario() -> tuple[int, int]:
        mirror.bind(asyncio.get_running_loop())
        arbiter = mirror.for_slot(_SLOT)

        def reports() -> int:
            arbiter.report("spoke", "turn-1")
            arbiter.report("answered", "turn-1")
            return threading.get_ident()

        reporter = await asyncio.to_thread(reports)
        await _until(lambda: len(executor.sent) == 2, "both reports sent")
        return threading.get_ident(), reporter

    loop_thread, reporter = asyncio.run(scenario())

    sent = [
        (sent.message_type, sent.body.get("kind"), sent.thread)
        for sent in executor.sent
    ]
    assert reporter != loop_thread, "the reports were made on the loop's own thread"
    assert sent == [
        ("activity", "spoke", loop_thread),
        ("activity", "answered", loop_thread),
    ], f"reports sent off the loop or out of order: {sent}"


@pytest.mark.usefixtures("nobody_waits_here")
def test_a_floor_held_here_counts_though_main_says_nobody_is_waiting() -> None:
    """D2: the owner waiting in this process holds a closing back before main echoes it."""
    executor = _RecordingExecutor()
    mirror = ArbitrationMirror(executor)

    with foreground.arbitrating(mirror.for_slot(_SLOT)):
        before = floor.owner_is_waiting()
        token = floor.take()
        try:
            held = floor.owner_is_waiting()
        finally:
            floor.give_back(token)
        after = floor.owner_is_waiting()

    print(
        f"[floor] main_held={mirror.floor_held} before={before} held={held} "
        f"after={after} sent={[sent.message_type for sent in executor.sent]}"
    )
    assert not mirror.floor_held, "main's word was not 'nobody is waiting'"
    assert not before, "the floor read as held before anybody took it"
    assert held, "a floor taken here did not count until main said so"
    assert not after, "the floor stayed held once given back"
    assert [sent.message_type for sent in executor.sent] == [
        "hold_acquire",
        "hold_release",
    ], "the hold was not told to main as well"


@pytest.mark.usefixtures("nobody_waits_here")
def test_a_turn_owed_here_counts_though_main_says_nobody_is_waiting() -> None:
    """D2: a turn of this process's own conversation holds housekeeping back too."""
    executor = _RecordingExecutor()
    mirror = ArbitrationMirror(executor)

    with foreground.arbitrating(mirror.for_slot(_SLOT)):
        before = attention.the_owner_is_waiting()
        attention.the_owner_spoke("turn-here")
        try:
            owed = attention.the_owner_is_waiting()
        finally:
            attention.the_owner_was_answered("turn-here")
        after = attention.the_owner_is_waiting()

    print(
        f"[attention] main_waiting={mirror.owner_waiting} before={before} "
        f"owed={owed} after={after}"
    )
    assert not mirror.owner_waiting, "main's word was not 'nobody is waiting'"
    assert not before, "the owner read as waiting before anything was said"
    assert owed, "a turn owed here did not count until main said so"
    assert not after, "the owner stayed waiting once answered"


def _arbitration_logged(broad_log: io.StringIO) -> list[tuple[object, object, object]]:
    return [
        (record.get("operation"), record.get("outcome"), record.get("severity"))
        for record in _records(broad_log)
        if record.get("event.name") == "worker.arbitration"
    ]


@pytest.mark.parametrize(
    ("closed", "logged"),
    [
        (False, ("conversation_ended", "unattributed", "ERROR")),
        (True, ("conversation_ended", "after_shutdown", "INFO")),
    ],
    ids=["before_closing", "once_closing"],
)
def test_a_report_naming_no_slot_is_an_error_until_the_host_closes(
    broad_log: io.StringIO, closed: bool, logged: tuple[str, str, str]
) -> None:
    """Once the host closes, main is stopping too: a report naming no slot is expected.

    The window is the one report, made before `close()` ran or once it has returned.
    """
    executor = _RecordingExecutor()

    async def scenario() -> None:
        host = WorkerHost(executor)
        if closed:
            await host.close()
        host.arbiter.report("conversation_ended", None)

    asyncio.run(scenario())

    assert _arbitration_logged(broad_log) == [logged], (
        f"a report naming no slot was not logged as {logged}: "
        f"{_arbitration_logged(broad_log)}"
    )
    assert [sent.message_type for sent in executor.sent] == [], (
        "a report naming no slot went to main"
    )


def test_housekeeping_that_names_no_slot_is_refused_loudly_once_the_host_closes(
    broad_log: io.StringIO,
) -> None:
    """A call is never admitted without a slot, closing or not (I14).

    The window opens once `close()` has returned and closes at the refusal.
    """
    executor = _RecordingExecutor()

    async def scenario() -> None:
        host = WorkerHost(executor)
        await host.close()
        with foreground.arbitrating(host.arbiter):
            with pytest.raises(UnattributedHousekeeping):
                async with attention.my_turn_at_the_machine("summary"):
                    pass

    asyncio.run(scenario())

    logged = _arbitration_logged(broad_log)
    assert logged == [("admission_request", "unattributed", "ERROR")], (
        f"housekeeping naming no slot was not one ERROR once closing: {logged}"
    )
    assert [sent.message_type for sent in executor.sent] == [], (
        "an admission_request went out for a call that names no slot"
    )
