"""Fixture support only: real carrier ordering over deterministic external I/O.

The virtual server has a slow but successful 64 s A preparation. The old carrier
starts that work only after B owns its finite lane hold, and therefore never
forms the overlap. No app, model, queue or clock correctness is certified here.
"""

from __future__ import annotations

import ast
import heapq
import inspect
import json
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.suites.e2e import (
    lifecycle_carriers,
    queued_voice_server,
)
from tests.suites.e2e import (
    test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice as carrier,
)
from tests.suites.e2e.inference_fault import log_offset, records
from tests.utils import gate_void
from tests.utils.gate_void import declaration_of

_A = "a" * 32
_B = "b" * 32
_TURN_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
_TURN_B1 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb1"
_TURN_B2 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbb2"
_ORIGIN = datetime(2026, 11, 21, tzinfo=UTC)
_SEAM = "hold_after_canonical_commit"


class _Page:
    """Only observable page state and browser request callbacks used by this carrier."""

    def __init__(self, world: _ExternalWorld, session: str) -> None:
        self.world = world
        self.session = session
        self.peer = ""
        self.started = False
        self.client_id = "same-page" if session == _B else "other-page"
        self.accepted_ids: set[str] = set()
        self.handlers: dict[str, list[Callable[[Any], None]]] = {}
        self.waits: list[dict[str, Any]] = []

    def goto(self, url: str) -> None:
        if url == "about:blank":
            self.world.advance(self.world.now + 0.01)
            self.world.retire(self.peer, self.session)

    def on(self, event: str, callback: Callable[[Any], None]) -> None:
        self.handlers.setdefault(event, []).append(callback)

    def evaluate(self, expression: str, arg: object = None) -> list[str]:
        del expression, arg
        return sorted(self.accepted_ids)

    def wait_for_function(
        self, expression: str, *, arg: list[str], timeout: int
    ) -> None:
        from playwright.sync_api import TimeoutError as BrowserTimeout

        self.waits.append({"expression": expression, "arg": arg, "timeout": timeout})
        deadline = self.world.now + timeout / 1000
        while not self.accepted_ids.difference(arg):
            if self.world.now >= deadline:
                raise BrowserTimeout("no newly acknowledged durable recording")
            self.world.advance(
                min(self.world.future[0][0], deadline)
                if self.world.future
                else deadline
            )


class _ExternalWorld:
    """One default-account LIVE owner; accepted work survives normal preemption."""

    def __init__(self, log: Path) -> None:
        self.log = log
        log.touch()
        self.now = 0.0
        self.sequence = 0
        self.future: list[tuple[float, int, Callable[[], object]]] = []
        self.armed: set[str] = set()
        self.held: set[str] = set()
        self.ready: set[str] = set()
        self.spoken = {_A: 0, _B: 0}
        self.b_started: float | None = None
        self.b_ended = False
        self.a_enqueued: float | None = None
        self.a_prepare_s = 64.0
        self.b_prepare_s = 40.0
        self.a_enqueue_delay_s = 0.1
        self.ack_delay_s = 0.2
        self.missing_ack = False
        self.extra_ack = False
        self.accepted: set[str] = set()
        self.completed: set[str] = set()
        self.owner_by_turn: dict[str, dict[str, Any]] = {}
        self.owner_by_session: dict[str, dict[str, Any]] = {}
        self.live: tuple[str, str] | None = None
        self.generations = {_A: 0, _B: 0}
        self.offers: list[str] = []
        self.stored_reads: list[tuple[str, int, float, str]] = []
        self.archive_observations: list[dict[str, Any]] = []
        self.steps: list[tuple[str, str, float]] = []
        self.b_page = _Page(self, _B)
        self.a_page = _Page(self, _A)

    def retire(self, peer: str, session: str) -> None:
        owing = [
            turn
            for turn in self.accepted
            if self.owner_by_turn.get(turn, {}).get("pc_id") == peer
            and turn not in self.completed
        ]
        self.emit(
            "voice.retirement",
            pc_id=peer,
            session_id=session,
            outcome="departure_pending" if owing else "stop",
            count=len(owing),
        )
        self.steps.append(("retire", peer, self.now))
        if self.live == (session, peer):
            self.live = None

    def promote(self, page: _Page, session: str) -> None:
        if self.live is not None:
            old_session, old_peer = self.live
            self.retire(old_peer, old_session)
        generation = self.generations[session]
        self.generations[session] += 1
        label = "a" if session == _A else "b"
        suffix = "" if generation == 0 else f"-{generation}"
        page.session, page.peer, page.started = session, f"peer-{label}{suffix}", True
        self.live = session, page.peer
        self.steps.append(("promote", page.peer, self.now))
        self.emit(
            "voice.peer_promotion",
            pc_id=page.peer,
            operation="promoted",
            outcome="success",
        )
        url = f"http://unit.invalid/api/offer?client_id={page.client_id}"
        url += "&new_session=1" if generation == 0 else f"&session={session}"
        self.offers.append(url)
        request = SimpleNamespace(method="POST", url=url)
        for callback in page.handlers.get("request", []):
            callback(request)
        for callback in page.handlers.get("response", []):
            callback(SimpleNamespace(request=request, status=200))

    def owner(self, page: _Page) -> dict[str, Any]:
        return {
            "pc_id": page.peer,
            "incarnation": "inc-" + page.peer,
            "service.instance.id": "worker-" + page.peer,
            "pid": 20 + sum(self.generations.values()),
        }

    def stamp(self, when: float | None = None) -> str:
        return (
            _ORIGIN + timedelta(seconds=self.now if when is None else when)
        ).isoformat()

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {"event.name": event, "timestamp": self.stamp(), **fields}
        with self.log.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return record

    def later(self, seconds: float, action: Callable[[], object]) -> None:
        self.sequence += 1
        heapq.heappush(self.future, (self.now + seconds, self.sequence, action))

    def advance(self, until: float) -> None:
        while self.future and self.future[0][0] <= until:
            self.now, _, action = heapq.heappop(self.future)
            action()
        self.now = until

    def first(
        self,
        log: Path,
        start: int,
        wanted: Callable[[dict[str, Any]], bool],
        ceiling_s: float,
        *,
        on_close: Callable[[int], None] | None = None,
        absolute_deadline: float | None = None,
    ) -> dict[str, Any] | None:
        deadline = (
            self.now + ceiling_s if absolute_deadline is None else absolute_deadline
        )
        safe_end = start
        while True:
            if absolute_deadline is not None and self.now >= deadline:
                if on_close:
                    on_close(safe_end)
                    self.archive_observations.append(
                        {"ceiling_s": ceiling_s, "found": None, "closed_at": self.now}
                    )
                return None
            end = log_offset(log)
            safe_end = end
            found = next((r for r in records(log, start, end) if wanted(r)), None)
            if found is not None or self.now >= deadline:
                if on_close:
                    on_close(end)
                    self.archive_observations.append(
                        {"ceiling_s": ceiling_s, "found": found, "closed_at": self.now}
                    )
                return found
            self.advance(min(self.future[0][0], deadline) if self.future else deadline)

    def start(self, page: _Page) -> None:
        session = (
            _A
            if page.started and page.session == _B and self.spoken[_B] >= 2
            else page.session
        )
        self.promote(page, session)

    def say(self, page: _Page) -> None:
        # A still-open preempted browser may legally offer its old session again.
        # Record that operation and preserve accepted work in its owning pipeline.
        if self.live != (page.session, page.peer):
            self.promote(page, page.session)
        session = page.session
        self.spoken[session] += 1
        turn = (
            _TURN_A if session == _A else _TURN_B1 if self.spoken[_B] == 1 else _TURN_B2
        )
        self.owner_by_turn[turn] = self.owner(page)
        self.owner_by_session[session] = self.owner_by_turn[turn]
        self.steps.append(("press", session, self.now))
        self.advance(self.now + 6.5)
        if session == _B and self.spoken[_B] == 1:
            self.accepted.add(turn)
            self.completed.add(turn)
            page.accepted_ids.add(turn)
            self.emit(
                "voice.reply_archived", turn_id=_TURN_B1, outcome="archived", count=160
            )
            return
        # This controlled schedule accepts at capture release; only the page's
        # observation is delayed. Preemption therefore preserves genuinely
        # accepted work, without claiming this timing for the native server.
        self.accepted.add(turn)
        if not self.missing_ack:

            def acknowledge() -> None:
                page.accepted_ids.add(turn)
                if self.extra_ack:
                    page.accepted_ids.add("cccccccc-cccc-4ccc-8ccc-cccccccccccc")
                self.steps.append(("ack", turn, self.now))

            self.later(self.ack_delay_s, acknowledge)
        self.later(
            self.a_prepare_s if session == _A else self.b_prepare_s,
            lambda: self.prepare(session),
        )

    def prepare(self, session: str) -> None:
        turn = _TURN_A if session == _A else _TURN_B2
        owner = self.owner_by_turn[turn]
        self.ready.add(session)
        self.emit(
            "voice.reply_committed",
            session_id=session,
            turn_id=turn,
            turn_ids=turn,
            assistant_turn_ids="6" if session == _A else "4",
            outcome="inserted",
            pc_id=owner["pc_id"],
            **{"service.instance.id": owner["service.instance.id"]},
        )
        if session in self.armed:
            self.held.add(session)
            self.steps.append(("held", session, self.now))
            self.emit(
                "test_seam",
                operation=_SEAM,
                outcome="held",
                session_id=session,
                turn_ids=turn,
                **owner,
            )
        else:
            self.later(0.1, lambda: self.synthesize(session))

    def drive(self, server: str, name: str, op: str, **fields: Any) -> dict[str, Any]:
        del server, name
        session = fields["session_id"]
        if op == "arm":
            self.armed.add(session)
            return {"outcome": "armed", "held": []}
        was_held = session in self.held
        was_armed = session in self.armed
        self.armed.discard(session)
        self.held.discard(session)
        self.steps.append(("release", session, self.now))
        if was_armed:
            owner = self.owner_by_session.get(session, {})
            self.emit(
                "test_seam",
                operation=_SEAM,
                outcome="released",
                count=int(was_held),
                incarnation=owner.get("incarnation"),
                **{"service.instance.id": owner.get("service.instance.id")},
            )
        if was_held:
            self.later(
                self.a_enqueue_delay_s if session == _A else 0.1,
                lambda: self.synthesize(session),
            )
        return {
            "outcome": "released" if was_armed else "not_armed",
            "held": [self.owner_by_session[session]["pc_id"]] if was_held else [],
        }

    def wait_held(
        self,
        log: Path,
        since: int,
        name: str,
        *,
        within_s: float,
        accept: Callable[[dict[str, Any]], bool] | None = None,
        **fields: Any,
    ) -> dict[str, Any] | None:
        return self.first(
            log,
            since,
            lambda r: (
                r.get("event.name") == "test_seam"
                and r.get("operation") == name
                and r.get("outcome") == "held"
                and all(r.get(k) == v for k, v in fields.items())
                and (accept is None or accept(r))
            ),
            within_s,
        )

    def synthesize(self, session: str) -> None:
        self.steps.append(("enqueue", session, self.now))
        if session == _B:
            self.b_started = self.now
            self.stall("started")
            self.later(18.0, self.cancel_b)
            self.later(
                60.0, lambda: self.end_b("capped") if self.a_enqueued is None else None
            )
            return
        self.a_enqueued = self.now
        if self.b_started is not None and not self.b_ended:
            self.stall("queued_behind")
            self.later(
                max(self.b_started + 53.0, self.now + 22.0) - self.now,
                lambda: self.end_b("ended"),
            )
        else:
            self.finish_a()

    def cancel_b(self) -> None:
        self.emit(
            "voice.reply_artifact_deadline",
            session_id=_B,
            outcome="retrying",
            duration_ms=20_000.0,
            waited_total_ms=0.0,
            **{"service.instance.id": self.owner_by_session[_B]["service.instance.id"]},
        )
        self.stall("cancelled")

    def stall(self, outcome: str) -> None:
        self.emit(
            "inference.synthesis_stall",
            session_id=_B,
            outcome=outcome,
            monotonic_ns=int((1000 + self.now) * 1e9),
            **{"service.instance.id": "inference"},
        )

    def end_b(self, outcome: str) -> None:
        if self.b_ended:
            return
        self.b_ended = True
        self.stall(outcome)
        started = self.b_started if self.b_started is not None else self.now
        self.emit(
            "inference.request",
            operation="synthesize",
            session_id=_B,
            outcome="cancelled",
            queue_ms=0,
            duration_ms=(self.now - started) * 1000,
            priority="live_tts",
            **{"service.instance.id": "inference"},
        )
        if self.a_enqueued is not None:
            self.finish_a()

    def finish_a(self) -> None:
        enqueued = self.a_enqueued if self.a_enqueued is not None else self.now
        queue_ms = (self.now - enqueued) * 1000
        self.later(
            2.0,
            lambda: self.emit(
                "inference.request",
                operation="synthesize",
                session_id=_A,
                outcome="success",
                queue_ms=queue_ms,
                duration_ms=2000.0,
                priority="live_tts",
                **{"service.instance.id": "inference"},
            ),
        )
        self.later(
            2.1,
            lambda: self.emit(
                "voice.reply_archived",
                turn_id=_TURN_A,
                outcome="archived",
                count=160,
            ),
        )


def _install_world(monkeypatch: pytest.MonkeyPatch, world: _ExternalWorld) -> None:
    def open_session(page: _Page, _other: str | None) -> str:
        return page.session

    def client_turn(_page: _Page, session: str, index: int) -> str:
        world.stored_reads.append((session, index, world.now, _page.session))
        return _TURN_A if session == _A else _TURN_B1 if index == 0 else _TURN_B2

    def arm_stall(*_args: object, **_kwargs: object) -> tuple[int, dict[str, object]]:
        return 200, {}

    def peer(page: _Page) -> str:
        return page.peer

    monkeypatch.setattr(carrier, "_start_a_conversation", world.start)
    monkeypatch.setattr(carrier, "_open_session", open_session)
    monkeypatch.setattr(carrier, "say_the_sentence", world.say)
    monkeypatch.setattr(carrier, "client_turn_id", client_turn)
    monkeypatch.setattr(carrier, "first_record", world.first)
    monkeypatch.setattr(carrier, "stall_the_next_synthesis_batch", arm_stall)
    monkeypatch.setattr(carrier, "drive_seam", world.drive, raising=False)
    monkeypatch.setattr(lifecycle_carriers, "drive_seam", world.drive)
    monkeypatch.setattr(carrier, "wait_for_held", world.wait_held, raising=False)
    monkeypatch.setattr(carrier, "peer_id", peer, raising=False)
    monkeypatch.setattr(carrier, "monotonic", lambda: world.now, raising=False)


def _invoke(world: _ExternalWorld) -> None:
    run = carrier.test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice
    kwargs: dict[str, Any] = {
        "speaking_page": world.b_page,
        "queued_voice_fault_server": "http://unit.invalid",
        "queued_voice_fault_server_log_path": world.log,
    }
    # Exercise the pre-repair carrier too, without making signature absence the RED.
    if "another_speaking_page" in inspect.signature(run).parameters:
        kwargs["another_speaking_page"] = world.a_page
    run(**kwargs)


def test_slow_preparation_does_not_consume_the_other_conversations_lane_hold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Window: invoke the real carrier through its final three assertions.

    RED: A is prepared after B's hold starts, its enqueue falls beyond the cap,
    and the carrier cannot evaluate its queued-clock assertions. This is unit
    evidence about fixture construction, never native or AC evidence.
    """
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)
    failure: BaseException | None = None
    try:
        _invoke(world)
    except (AssertionError, pytest.fail.Exception) as error:
        failure = error

    print("VIRTUAL_STEPS", json.dumps(world.steps))
    assert failure is None, f"slow preparation consumed B's hold: {failure}"
    requests = [
        r
        for r in records(world.log)
        if r.get("event.name") == "inference.request" and r.get("session_id") == _A
    ]
    assert len(requests) == 1
    assert requests[0]["queue_ms"] >= 19_000.0


@pytest.mark.parametrize("delay_s", [0.0, 29.5])
def test_server_held_acceptance_waits_for_a_new_id_without_requiring_ack_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    delay_s: float,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    page = world.b_page
    page.accepted_ids.add(_TURN_B1)
    # This represents any real Set-populating path, including transcript/history.
    # There is deliberately no separate ACK event to manufacture provenance.
    world.later(delay_s, lambda: page.accepted_ids.add(_TURN_B2))
    before = carrier._accepted_audio_turns(page)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    accepted = carrier._new_accepted_audio_turn(page, before)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert accepted == _TURN_B2
    assert before == {_TURN_B1}
    assert world.now == delay_s
    assert len(page.waits) == 1
    assert page.waits[0]["timeout"] == 30_000
    assert "async" not in page.waits[0]["expression"]


def test_missing_server_held_acceptance_fails_at_its_original_response_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    page = world.b_page
    page.accepted_ids.add(_TURN_B1)
    with pytest.raises(AssertionError, match="server-held acceptance") as failed:
        carrier._new_accepted_audio_turn(page, {_TURN_B1})  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert declaration_of(failed.value) is None
    assert world.now == 30.0


def test_two_new_accepted_ids_fail_immediately_instead_of_waiting_for_exactly_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    page = world.b_page
    world.later(5, lambda: page.accepted_ids.update({_TURN_B2, "unexpected-turn"}))
    with pytest.raises(AssertionError, match="gained 2 server-held ids") as failed:
        carrier._new_accepted_audio_turn(page, set())  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    assert declaration_of(failed.value) is None
    assert world.now == 5


def test_delayed_acceptance_precedes_the_single_owner_handoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    world.ack_delay_s = 29.5
    _install_world(monkeypatch, world)
    _invoke(world)
    accepted_at = next(
        at for step, turn, at in world.steps if step == "ack" and turn == _TURN_B2
    )
    retired_at = next(
        at for step, peer, at in world.steps if step == "retire" and peer == "peer-b"
    )
    assert accepted_at <= retired_at
    assert world.owner_by_turn[_TURN_B2]["pc_id"] == "peer-b"
    assert world.offers == [
        "http://unit.invalid/api/offer?client_id=same-page&new_session=1",
        "http://unit.invalid/api/offer?client_id=same-page&new_session=1",
    ]
    assert world.stored_reads[-2][0] == _A
    assert world.stored_reads[-1][:2] == (_B, 1)
    assert world.stored_reads[-1][3] == _A


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "duplicate"])
def test_unproven_acceptance_never_switches_the_owning_page(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: bool,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    world.missing_ack, world.extra_ack = missing, not missing
    _install_world(monkeypatch, world)
    with pytest.raises(AssertionError) as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert world.generations[_A] == 0
    assert world.live == (_B, "peer-b")
    assert world.armed == set()


def test_the_stored_b_identity_must_match_the_accepted_recording_after_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)
    read_turn = carrier.client_turn_id

    def wrong_b(page: Any, session: str, index: int) -> str:
        turn = read_turn(page, session, index)
        return "wrong-recognized-turn" if session == _B and index == 1 else turn

    monkeypatch.setattr(carrier, "client_turn_id", wrong_b)
    with pytest.raises(
        AssertionError, match="differs from accepted recording"
    ) as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert world.stored_reads[-1][3] == _A
    assert world.armed == set()


def test_staging_does_not_restart_the_archive_observation_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A late answer fits a fresh175s after release but misses the original budget.

    Delayed external forwarding here is a unit fixture input, not a simulated
    passing native queue. The assertion observes the carrier's actual archive
    read and requires it to close without accepting the late archive.
    """
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    world.a_enqueue_delay_s = 100.0
    _install_world(monkeypatch, world)
    try:
        _invoke(world)
    except (AssertionError, pytest.fail.Exception):
        pass
    assert len(world.archive_observations) == 1
    observed = world.archive_observations[0]
    print("ARCHIVE_OBSERVER", json.dumps(observed))
    assert observed["found"] is None, (
        "the late archive was admitted by a fresh175s budget"
    )
    a_stored_read_at = next(
        at for session, _, at, _ in world.stored_reads if session == _A
    )
    assert observed["closed_at"] <= a_stored_read_at + 175.0


def test_exhausted_staging_budget_cannot_start_a_fresh_archive_wait(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only deadline bookkeeping is modelled for this deliberately long staging.

    This double does not model the native95s claim lapse or upstream response
    bounds, so this is no evidence that such staging could be a valid stimulus.
    """
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    world.a_prepare_s, world.b_prepare_s = 210.0, 110.0
    _install_world(monkeypatch, world)
    failure: BaseException | None = None
    try:
        _invoke(world)
    except (AssertionError, pytest.fail.Exception) as error:
        failure = error
    assert isinstance(failure, AssertionError), failure
    assert "archive budget" in str(failure), failure
    assert world.archive_observations == []


def test_cleanup_errors_preserve_the_primary_failure_and_try_both_releases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)
    attempts: list[str] = []

    def missing_a(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        held = world.wait_held(*args, **kwargs)
        return None if kwargs.get("session_id") == _A else held

    def release_error(server: str, name: str, op: str, **fields: Any) -> dict[str, Any]:
        if op == "release":
            attempts.append(fields["session_id"])
            if fields["session_id"] == _A:
                raise OSError("cleanup connection lost")
        return world.drive(server, name, op, **fields)

    monkeypatch.setattr(carrier, "wait_for_held", missing_a)
    monkeypatch.setattr(carrier, "drive_seam", release_error)
    monkeypatch.setattr(lifecycle_carriers, "drive_seam", release_error)
    with pytest.raises(
        AssertionError, match="never reached its staging seam"
    ) as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert attempts == [_A, _B]
    assert _B not in world.armed


def test_a_cleanup_error_after_passing_claims_is_a_failure_not_a_void(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)
    cleanup_attempts: list[str] = []

    def cleanup_error(server: str, name: str, op: str, **fields: Any) -> dict[str, Any]:
        if op == "release" and fields["session_id"] not in world.armed:
            cleanup_attempts.append(fields["session_id"])
            if fields["session_id"] == _A:
                raise OSError("cleanup connection lost")
        return world.drive(server, name, op, **fields)

    monkeypatch.setattr(carrier, "drive_seam", cleanup_error)
    monkeypatch.setattr(lifecycle_carriers, "drive_seam", cleanup_error)
    with pytest.raises(AssertionError, match="staging cleanup failed") as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert cleanup_attempts == [_A, _B]


@pytest.mark.parametrize(
    "primary_failure", [True, False], ids=["primary-red", "otherwise-passing"]
)
@pytest.mark.parametrize(
    "failure_kind", ["network", "refused", "malformed", "unexpected"]
)
def test_the_real_cleanup_adapter_cannot_downgrade_or_mask_a_carrier_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    primary_failure: bool,
    failure_kind: str,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)
    attempts: list[str] = []

    if primary_failure:

        def missing_a(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
            held = world.wait_held(*args, **kwargs)
            return None if kwargs.get("session_id") == _A else held

        monkeypatch.setattr(carrier, "wait_for_held", missing_a)

    def cleanup_route(server: str, name: str, op: str, **fields: Any) -> Any:
        # Patch only the real adapter's route. Explicit stimulus releases still
        # use the carrier's world route and are never made to fail here.
        session = fields["session_id"]
        attempts.append(session)
        if session == _A:
            match failure_kind:
                case "network":
                    raise OSError("cleanup network failed")
                case "refused":
                    raise AssertionError("the seam route refused release")
                case "malformed":
                    return None
                case "unexpected":
                    return {"outcome": "surprising", "held": []}
                case _:
                    raise ValueError(failure_kind)
        return world.drive(server, name, op, **fields)

    monkeypatch.setattr(lifecycle_carriers, "drive_seam", cleanup_route)
    reason = (
        "never reached its staging seam"
        if primary_failure
        else "staging cleanup failed"
    )
    with pytest.raises(AssertionError, match=reason) as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert attempts == [_A, _B]
    output = capsys.readouterr().out
    assert "cleanup-errors=" in output
    if failure_kind == "network":
        assert '\\"outcome\\": \\"unanswered\\"' in output
    elif failure_kind == "unexpected":
        assert "surprising" in output


@pytest.mark.parametrize("event", ["test_seam", "voice.claim_hold_lapsed"])
@pytest.mark.parametrize(
    "during_cleanup", [False, True], ids=["observed", "cleanup-only"]
)
def test_staging_expiry_is_judged_on_observation_not_cleanup_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    event: str,
    during_cleanup: bool,
) -> None:
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)

    def expiry() -> None:
        owner = world.owner_by_session[_A]
        fields: dict[str, Any] = {
            "service.instance.id": owner["service.instance.id"],
            "incarnation": owner["incarnation"],
        }
        if event == "test_seam":
            fields.update(operation=_SEAM, outcome="released_by_timeout")
        else:
            fields.update(session_id=_A, turn_ids=_TURN_A, outcome="lapsed")
        world.emit(event, **fields)

    if during_cleanup:

        def release_then_observe_expiry(
            server: str, name: str, op: str, **fields: Any
        ) -> dict[str, Any]:
            reply = world.drive(server, name, op, **fields)
            if fields["session_id"] == _A:
                expiry()
            return reply

        monkeypatch.setattr(
            lifecycle_carriers, "drive_seam", release_then_observe_expiry
        )
        _invoke(world)
    else:
        world.later(100.0, expiry)
        reason = (
            "without explicit release"
            if event == "test_seam"
            else "staged claim lapsed"
        )
        with pytest.raises(AssertionError, match=reason) as failed:
            _invoke(world)
        assert declaration_of(failed.value) is None
    output = capsys.readouterr().out
    assert event in output, (
        "the expiry must be retained even outside the judged snapshot"
    )
    assert "cleanup-errors=[]" in output


@pytest.mark.parametrize("event", ["test_seam", "voice.claim_hold_lapsed"])
def test_another_incarnations_expiry_is_not_an_owned_staging_failure(
    event: str,
) -> None:
    sample = _staging_sample()
    sample["window"].append(
        {
            "event.name": event,
            "operation": _SEAM,
            "outcome": "released_by_timeout",
            "incarnation": "old-incarnation",
            "service.instance.id": "old-worker",
            "session_id": _A,
            "turn_ids": _TURN_A,
        }
    )
    assert carrier._staging_issues(**sample) == []  # pyright: ignore[reportPrivateUsage]


def test_failed_diagnostic_read_cannot_skip_cleanup_or_replace_the_primary_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "voids")
    world = _ExternalWorld(tmp_path / "server.log")
    _install_world(monkeypatch, world)

    def missing_a(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        held = world.wait_held(*args, **kwargs)
        return None if kwargs.get("session_id") == _A else held

    def unreadable(*args: Any, **kwargs: Any) -> Any:
        raise OSError("diagnostic log vanished")

    monkeypatch.setattr(carrier, "wait_for_held", missing_a)
    monkeypatch.setattr(carrier, "records", unreadable)
    with pytest.raises(
        AssertionError, match="never reached its staging seam"
    ) as failed:
        _invoke(world)
    assert declaration_of(failed.value) is None
    assert [
        (step, session) for step, session, _ in world.steps if step == "release"
    ] == [
        ("release", _A),
        ("release", _B),
    ]
    assert world.armed == set()


def test_the_queued_fixture_enables_both_existing_faults_without_changing_its_bound(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    launched: dict[str, Any] = {}

    def capture(*args: Any, **kwargs: Any) -> Any:
        launched.update(kwargs)
        yield "http://fixture.invalid"

    monkeypatch.setattr(queued_voice_server, "_serve_isolated", capture)
    from tests.utils.production_lanes import LANE_VOICE_WORKERS

    env = {
        "THERAPY_VOICE_WORKERS": str(LANE_VOICE_WORKERS["queued_voice_fault_server"]),
        **queued_voice_server.QUEUED_VOICE_FAULT_ENV,
    }
    launch = queued_voice_server.serve_queued_voice_fault(
        tmp_path,
        tmp_path / "server.log",
        production_env=env,
    )
    assert list(launch) == ["http://fixture.invalid"]
    assert launched["test_mode"] is False
    assert launched["supervised"] is True
    assert launched["wait_for_warm_models"] is True
    assert launched["log_path"] == tmp_path / "server.log"
    assert launched["extra_env"] is env
    assert launched["extra_env"] == {
        "THERAPY_VOICE_WORKERS": "2",
        "THERAPY_E2E_STALL_FAULT": "1",
        "THERAPY_E2E_LIFECYCLE_FAULT": "1",
        "THERAPY_INFERENCE_HANG_SYNTHESIS_S": "90",
    }


def test_the_fixture_accounts_for_its_production_kind_before_the_shared_launch() -> (
    None
):
    """Read the plugin as source, preserving its report-producing call chain.

    The executable test above checks the regular helper's actual launch. This
    contract prevents the fixture from bypassing `production_env`, whose side
    effect feeds sessionfinish. No second plugin module is imported; the helper
    lives in browser_fixtures.py so unit tests never import a conftest.
    """
    e2e = Path(__file__).parents[1] / "e2e"

    def functions_of(name: str) -> dict[str, ast.FunctionDef]:
        tree = ast.parse((e2e / name).read_text())
        return {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }

    conftest, browser_fixtures = functions_of("conftest.py"), functions_of(
        "browser_fixtures.py"
    )
    fixture = conftest["queued_voice_fault_server"]
    yields = [node for node in ast.walk(fixture) if isinstance(node, ast.YieldFrom)]
    assert len(yields) == 1
    assert ast.unparse(yields[0].value) == (
        "serve_queued_voice_fault(queued_voice_fault_server_data_dir, "
        "queued_voice_fault_server_log_path, production_env=production_env("
        "'queued_voice_fault_server', QUEUED_VOICE_FAULT_ENV))"
    )
    bookkeeping = browser_fixtures["production_env"]
    first = ast.unparse(bookkeeping.body[1])
    assert first == "started_production_kinds.append(kind)"
    assert "list(started_production_kinds)" in ast.unparse(
        conftest["pytest_sessionfinish"]
    )


def test_two_post_commit_session_keys_release_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive the actual seam registry, with held-event handshakes instead of sleeps."""
    import asyncio

    from therapy.voice import lifecycle_seams

    monkeypatch.setenv("THERAPY_E2E_LIFECYCLE_FAULT", "1")

    async def scenario() -> None:
        entered = {_A: asyncio.Event(), _B: asyncio.Event()}

        def emitted(event: str, **fields: Any) -> None:
            if event == "test_seam" and fields.get("outcome") == "held":
                entered[fields["session_id"]].set()

        monkeypatch.setattr(lifecycle_seams, "emit_event", emitted)
        seams = lifecycle_seams.LifecycleSeams()
        keys = {s: lifecycle_seams.SeamKey(session_id=s) for s in (_A, _B)}
        for key in keys.values():
            seams.arm(_SEAM, key, deadline_s=30.0)
        tasks = {
            s: asyncio.create_task(
                seams.hold(
                    _SEAM,
                    lifecycle_seams.Attempt(pc_id=s, client_id=None, session_id=s),
                )
            )
            for s in (_A, _B)
        }
        try:
            await asyncio.wait_for(
                asyncio.gather(*(e.wait() for e in entered.values())), 5.0
            )
            released_b = seams.release(_SEAM, keys[_B])
            await asyncio.wait_for(tasks[_B], 5.0)
            assert released_b == (_B,)
            assert not tasks[_A].done()
            assert [armed.key.session_id for armed in seams.armed()] == [_A]
            released_a = seams.release(_SEAM, keys[_A])
            await asyncio.wait_for(tasks[_A], 5.0)
            assert released_a == (_A,)
            assert seams.armed() == []
        finally:
            seams.close()
            await asyncio.gather(*tasks.values())

    asyncio.run(scenario())


def _staging_sample() -> dict[str, Any]:
    def record(at: float, event: str, **fields: Any) -> dict[str, Any]:
        return {
            "event.name": event,
            "timestamp": (_ORIGIN + timedelta(seconds=at)).isoformat(),
            **fields,
        }

    held_a = record(
        1,
        "test_seam",
        operation=_SEAM,
        outcome="held",
        session_id=_A,
        turn_ids=_TURN_A,
        pc_id="peer-a",
        incarnation="inc-a",
        **{"service.instance.id": "worker-a"},
    )
    held_b = record(
        2,
        "test_seam",
        operation=_SEAM,
        outcome="held",
        session_id=_B,
        turn_ids=_TURN_B2,
        pc_id="peer-b",
        incarnation="inc-b",
        **{"service.instance.id": "worker-b"},
    )
    release_b = record(
        3,
        "test_seam",
        operation=_SEAM,
        outcome="released",
        count=1,
        incarnation="inc-b",
        **{"service.instance.id": "worker-b"},
    )
    start_b = record(
        4,
        "inference.synthesis_stall",
        outcome="started",
        session_id=_B,
        **{"service.instance.id": "inference"},
    )
    cancel_b = record(
        22,
        "inference.synthesis_stall",
        outcome="cancelled",
        session_id=_B,
        **{"service.instance.id": "inference"},
    )
    release_a = record(
        23,
        "test_seam",
        operation=_SEAM,
        outcome="released",
        count=1,
        incarnation="inc-a",
        **{"service.instance.id": "worker-a"},
    )
    a_request = record(
        60.1,
        "inference.request",
        operation="synthesize",
        session_id=_A,
        outcome="success",
        queue_ms=35000,
        duration_ms=2000,
        priority="live_tts",
        **{"service.instance.id": "inference"},
    )
    b_request = record(
        57,
        "inference.request",
        operation="synthesize",
        session_id=_B,
        outcome="cancelled",
        queue_ms=0,
        duration_ms=53000,
        priority="live_tts",
        **{"service.instance.id": "inference"},
    )
    window = [
        record(
            0,
            "voice.reply_committed",
            turn_id=_TURN_A,
            session_id=_A,
            pc_id="peer-a",
            **{"service.instance.id": "worker-a"},
        ),
        record(
            0,
            "voice.reply_committed",
            turn_id=_TURN_B2,
            session_id=_B,
            pc_id="peer-b",
            **{"service.instance.id": "worker-b"},
        ),
        held_a,
        held_b,
        release_b,
        start_b,
        record(
            0.5,
            "voice.retirement",
            pc_id="peer-b",
            session_id=_B,
            outcome="departure_pending",
            count=1,
        ),
        record(
            0.7,
            "voice.peer_promotion",
            pc_id="peer-a",
            operation="promoted",
            outcome="success",
        ),
        cancel_b,
        record(
            22.1,
            "voice.reply_artifact_deadline",
            session_id=_B,
            duration_ms=20_000.0,
            waited_total_ms=0.0,
            **{"service.instance.id": "worker-b"},
        ),
        record(
            57,
            "inference.synthesis_stall",
            session_id=_B,
            outcome="ended",
            **{"service.instance.id": "inference"},
        ),
        release_a,
        a_request,
        b_request,
    ]
    return {
        "window": window,
        "a": carrier._StagedReply(_A, _TURN_A, "peer-a", held_a),  # pyright: ignore[reportPrivateUsage]
        "b": carrier._StagedReply(_B, _TURN_B2, "peer-b", held_b),  # pyright: ignore[reportPrivateUsage]
        "a_released": release_a,
        "b_released": release_b,
        "b_started": start_b,
        "b_cancelled": cancel_b,
        "a_requests": [a_request],
        "accepted_b_turn": _TURN_B2,
        "post_acceptance_window": window,
        "post_acceptance_offer_urls": [
            "http://unit.invalid/api/offer?new_session=1&client_id=same-page"
        ],
    }


def test_the_staging_witnesses_accept_a_complete_live_request_chain() -> None:
    assert carrier._staging_issues(**_staging_sample()) == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("quiet", "wait"),
    [(20_000, 0), (20_000.0, 39_999.0), (59_999.0, 0.0)],
)
def test_the_b_deadline_positive_witness_accepts_only_quiet_below_the_outer_bound(
    quiet: float,
    wait: float,
) -> None:
    sample = _staging_sample()
    deadline = next(
        r
        for r in sample["window"]
        if r.get("event.name") == "voice.reply_artifact_deadline"
    )
    deadline.update(duration_ms=quiet, waited_total_ms=wait)
    # The default deadline is AFTER cancel. Production ends claims before emit.
    assert carrier._staging_issues(**sample) == []  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "no-quiet",
        "no-wait",
        "outer-only",
        "quiet-plus-wait-outer",
        "under-quiet",
        "negative-wait",
        "bool-quiet",
        "bool-wait",
        "nan-quiet",
        "infinite-wait",
        "non-numeric",
        "wrong-worker",
        "wrong-session",
        "before-enqueue",
        "after-batch-end",
        "no-batch-end",
        "foreign-batch-end",
    ],
)
def test_a_non_quiet_or_unbound_b_deadline_cannot_prove_the_first_batch_was_slow(
    change: str,
) -> None:
    sample = _staging_sample()
    window = sample["window"]
    deadline = next(
        r for r in window if r.get("event.name") == "voice.reply_artifact_deadline"
    )
    match change:
        case "missing":
            window.remove(deadline)
        case "no-quiet":
            deadline.pop("duration_ms")
        case "no-wait":
            deadline.pop("waited_total_ms")
        case "outer-only":
            deadline["duration_ms"] = 60_000.0
        case "quiet-plus-wait-outer":
            deadline["waited_total_ms"] = 40_000.0
        case "under-quiet":
            deadline["duration_ms"] = 19_999.0
        case "negative-wait":
            deadline["waited_total_ms"] = -1.0
        case "bool-quiet":
            deadline["duration_ms"] = True
        case "bool-wait":
            deadline["waited_total_ms"] = False
        case "nan-quiet":
            deadline["duration_ms"] = float("nan")
        case "infinite-wait":
            deadline["waited_total_ms"] = float("inf")
        case "non-numeric":
            deadline["duration_ms"] = "20000"
        case "wrong-worker":
            deadline["service.instance.id"] = "replacement-worker"
        case "wrong-session":
            deadline["session_id"] = _A
        case "before-enqueue":
            deadline["timestamp"] = _ORIGIN.isoformat()
        case "after-batch-end":
            deadline["timestamp"] = (_ORIGIN + timedelta(seconds=57.1)).isoformat()
        case "no-batch-end":
            window[:] = [
                r
                for r in window
                if not (
                    r.get("event.name") == "inference.synthesis_stall"
                    and r.get("outcome") == "ended"
                )
            ]
        case "foreign-batch-end":
            next(
                r
                for r in window
                if r.get("event.name") == "inference.synthesis_stall"
                and r.get("outcome") == "ended"
            )["service.instance.id"] = "replacement-inference"
        case _:
            raise ValueError(change)
    issues = carrier._staging_issues(**sample)  # pyright: ignore[reportPrivateUsage]
    assert any("bounded quiet-deadline witness" in issue for issue in issues), issues


@pytest.mark.parametrize(
    ("outcome", "accepted"),
    [
        ("departure_pending", True),
        ("departure_deliver", True),
        ("soft", False),
        ("stop", False),
        ("explicit_signal_detach_start", False),
    ],
)
def test_the_retirement_witness_requires_preserved_accepted_work(
    outcome: str, accepted: bool
) -> None:
    sample = _staging_sample()
    departure = next(
        record
        for record in sample["window"]
        if record.get("event.name") == "voice.retirement"
    )
    departure["outcome"] = outcome
    issues = carrier._staging_issues(**sample)  # pyright: ignore[reportPrivateUsage]
    departure_missing = any("preserving retirement" in issue for issue in issues)
    assert departure_missing is not accepted, issues


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("wrong-turn", "staged identity mismatch"),
        ("wrong-commit", "canonical commit chain mismatch"),
        ("duplicate-commit", "canonical commit chain mismatch"),
        ("wrong-release", "explicit release identity mismatch"),
        ("early-release", "released after both replies"),
        ("no-departure", "preserving retirement"),
        ("zero-preserved", "preserving retirement"),
        ("wrong-retired-peer", "preserving retirement"),
        ("wrong-retired-session", "preserving retirement"),
        ("retirement-before-acceptance", "preserving retirement"),
        ("b-enqueue-before-retirement", "after retirement and release"),
        ("b-enqueue-before-release", "after retirement and release"),
        ("no-a-promotion", "positive promotion"),
        ("a-retired", "A's staged peer was retired"),
        ("old-b-reoffer", "reoffered the retired B session"),
        ("empty-offer-capture", "no captured new-session offer"),
        ("missing-a-offer", "no captured new-session offer"),
        ("wrong-accepted-id", "server-held acceptance"),
        ("expired-seam", "without explicit release"),
        ("claim-lapse", "staged claim lapsed"),
        ("voice-lapse", "staged claim lapsed"),
        ("third-session", "another session or service"),
        ("another-service", "another session or service"),
        ("early-enqueue", "before its explicit release"),
        ("background-a", "A's first request was not live"),
        ("background-b", "B's first request was not live"),
        ("cancel-another-service", "cancelled batch belonged"),
    ],
)
def test_invalid_staging_evidence_cannot_be_used_as_a_formed_overlap(
    change: str,
    reason: str,
) -> None:
    """Own-record counterexamples to every new construction check, after the window."""
    sample = _staging_sample()
    window = sample["window"]
    request = sample["a_requests"][0]
    match change:
        case "wrong-turn":
            sample["a"].held["turn_ids"] = _TURN_B2
        case "wrong-commit":
            window[0]["turn_id"] = _TURN_B2
        case "duplicate-commit":
            window.append(deepcopy(window[0]))
        case "wrong-release":
            sample["a_released"]["incarnation"] = "stale-incarnation"
        case "early-release":
            sample["a_released"]["timestamp"] = (
                _ORIGIN + timedelta(seconds=21)
            ).isoformat()
        case "no-departure":
            window[:] = [r for r in window if r["event.name"] != "voice.retirement"]
        case "zero-preserved" | "wrong-retired-peer" | "wrong-retired-session":
            retirement = next(
                r for r in window if r["event.name"] == "voice.retirement"
            )
            match change:
                case "zero-preserved":
                    retirement["count"] = 0
                case "wrong-retired-peer":
                    retirement["pc_id"] = "replacement-b-peer"
                case "wrong-retired-session":
                    retirement["session_id"] = _A
                case _:
                    raise ValueError(change)
        case "retirement-before-acceptance":
            sample["post_acceptance_window"] = [
                r for r in window if r["event.name"] != "voice.retirement"
            ]
        case "b-enqueue-before-retirement":
            window[-1]["duration_ms"] = 57000
        case "b-enqueue-before-release":
            window[-1]["duration_ms"] = 55000
        case "no-a-promotion":
            window[:] = [r for r in window if r["event.name"] != "voice.peer_promotion"]
        case "a-retired":
            window.append(
                {"event.name": "voice.retirement", "pc_id": "peer-a", "outcome": "soft"}
            )
        case "old-b-reoffer":
            sample["post_acceptance_offer_urls"].append(
                f"http://unit.invalid/api/offer?session={_B}&client_id=same-page"
            )
        case "empty-offer-capture":
            sample["post_acceptance_offer_urls"] = []
        case "missing-a-offer":
            sample["post_acceptance_offer_urls"] = [
                f"http://unit.invalid/api/offer?session={_A}&client_id=same-page"
            ]
        case "wrong-accepted-id":
            sample["accepted_b_turn"] = _TURN_B1
        case "expired-seam":
            window.append(sample["a_released"] | {"outcome": "released_by_timeout"})
        case "claim-lapse":
            window.append(
                {
                    "event.name": "voice.claim_hold_lapsed",
                    "turn_ids": _TURN_B2,
                    "service.instance.id": "worker-b",
                }
            )
        case "voice-lapse":
            window.append(
                {
                    "event.name": "voice.reply_hold_lapsed",
                    "session_id": _A,
                    "service.instance.id": "worker-a",
                }
            )
        case "third-session":
            window.append(request | {"session_id": "c" * 32})
        case "another-service":
            request["service.instance.id"] = "replacement"
        case "early-enqueue":
            request["queue_ms"] = 40000
        case "background-a":
            request["priority"] = "archive_tts"
        case "background-b":
            window[-1]["priority"] = "archive_tts"
        case "cancel-another-service":
            sample["b_cancelled"]["service.instance.id"] = "replacement"
        case _:
            raise ValueError(change)
    issues = carrier._staging_issues(**sample)  # pyright: ignore[reportPrivateUsage]
    assert any(reason in issue for issue in issues), issues
